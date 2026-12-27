"""Live embedding service handler (SV-02): wires AnalysisService, embed, VectorStore, and telemetry.

Production caller of ``AnalysisService`` (SV-01), ``OnnxEmbedder.warm_start`` (SV-02),
``service.embedder.embed`` (EM-01), ``LevelVector`` (EM-03), ``VectorStore`` (CA-01..04),
``CacheStats`` (CK-03), and ``LatencyTracker`` (AP-05).
``create_embedding_service`` itself is unwired in the Tauri desktop app shell by design until
AP-01 launches the local sidecar.

Invariants:
- I2: vectors stay tagged by ``Level``; zero cross-level comparisons.
- I8: zero aggregate quality scores.
- I9: strictly stdlib + local ``service.*`` imports at module load (no top-level
  ``onnxruntime``, ``tokenizers``, ``numpy``, or ``lmdb``); loopback-only binding enforced
  by ``AnalysisService`` and ``NetworkPolicy``.

Scale: batch memory is bounded by ``max_batch`` / ``batch_size``; batched LMDB reads via
``VectorStore.get_many`` (one read transaction per batch) and batched writes via
``VectorStore.put_many(..., skip_existing=True)`` (one write transaction per chunk), falling
back cleanly to per-key ``get``/``put`` for minimal stores; concurrent HTTP worker threads
serialize access to ``VectorStore`` and ``embedder`` via a per-handler lock.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import threading
import time
from typing import Any

from service.contract import DEFAULT_MAX_NODE_CHARS, node_hash
from service.embedder import embed
from service.network_guard import NetworkPolicy
from service.segcache import CacheStats
from service.server import AnalysisService
from service.vectors import Level, LevelVector

LATENCY_OPERATION = 'embed_batch'


class EmbeddingHandlerError(RuntimeError):
    """Raised on invalid embedding handler configuration or batch item inputs."""


def _validate_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise EmbeddingHandlerError(f'{name} must be a positive int, got {value!r}')
    return value


def _validate_embedder(embedder: Any) -> None:
    model_id = getattr(embedder, 'model_id', None)
    model_version = getattr(embedder, 'model_version', None)
    dims = getattr(embedder, 'dims', None)
    embed_fn = getattr(embedder, 'embed', None)
    if not isinstance(model_id, str) or not model_id.strip():
        raise EmbeddingHandlerError('embedder must expose a non-empty string model_id')
    if not isinstance(model_version, str) or not model_version.strip():
        raise EmbeddingHandlerError('embedder must expose a non-empty string model_version')
    if type(dims) is not int or dims <= 0:
        raise EmbeddingHandlerError('embedder must expose a positive integer dims')
    if not callable(embed_fn):
        raise EmbeddingHandlerError('embedder must expose a callable embed method')


def _resolve_item_level(raw_level: Any, default_level: Level) -> Level:
    if raw_level is None:
        return default_level
    if isinstance(raw_level, Level):
        return raw_level
    if isinstance(raw_level, str):
        try:
            return Level(raw_level)
        except ValueError as exc:
            raise EmbeddingHandlerError(f'invalid level {raw_level!r}') from exc
    raise EmbeddingHandlerError(f'level must be a Level or level string, got {raw_level!r}')


class EmbeddingServiceHandler:
    """Thread-safe, cache-backed embedding handler for ``AnalysisService``."""

    def __init__(
        self,
        embedder: Any,
        *,
        store: Any = None,
        level: Level = Level.BLOCK,
        batch_size: int = 64,
        latency_tracker: Any = None,
        latency_operation: str = LATENCY_OPERATION,
    ) -> None:
        _validate_embedder(embedder)
        if not isinstance(level, Level):
            raise EmbeddingHandlerError(f'level must be a Level, got {level!r}')
        _validate_positive_int(batch_size, 'batch_size')
        if store is not None and not (
            callable(getattr(store, 'get', None)) and callable(getattr(store, 'put', None))
        ):
            raise EmbeddingHandlerError('store must expose callable get and put methods')
        if latency_tracker is not None and not callable(getattr(latency_tracker, 'record', None)):
            raise EmbeddingHandlerError('latency_tracker must expose a callable record method')
        if not isinstance(latency_operation, str) or not latency_operation.strip():
            raise EmbeddingHandlerError(
                f'latency_operation must be a non-empty string, got {latency_operation!r}'
            )

        self._embedder = embedder
        self._store = store
        self._level = level
        self._batch_size = batch_size
        self._latency_tracker = latency_tracker
        self._latency_operation = latency_operation
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def stats(self) -> CacheStats:
        """Read-only cache counters compatible with ``service.debug_panel.snapshot_cache``."""
        with self._lock:
            size = (
                len(self._store)
                if self._store is not None and hasattr(self._store, '__len__')
                else 0
            )
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                size=size,
            )

    def warm_start(
        self,
        sample_text: str = 'Warm start probe.',
        *,
        level: Level | None = None,
    ) -> Any:
        """Warm up the underlying embedder under the handler lock."""
        if not isinstance(sample_text, str) or not sample_text.strip():
            raise EmbeddingHandlerError('sample_text must be a non-empty string')
        target_level = self._level if level is None else level
        if not isinstance(target_level, Level):
            raise EmbeddingHandlerError(f'level must be a Level, got {target_level!r}')
        with self._lock:
            warm_fn = getattr(self._embedder, 'warm_start', None)
            if callable(warm_fn):
                return warm_fn(sample_text, level=target_level)
            embed(self._embedder, [sample_text], target_level, batch_size=1)
            return None

    def _parse_items(self, items: Sequence[dict]) -> list[tuple[str, Level, str]]:
        if isinstance(items, (str, bytes, bytearray)) or not isinstance(items, Sequence):
            raise EmbeddingHandlerError('items must be a sequence of dicts')
        parsed: list[tuple[str, Level, str]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise EmbeddingHandlerError(f'items[{idx}] must be a mapping')
            text = item.get('text')
            if not isinstance(text, str):
                raise EmbeddingHandlerError(f'items[{idx}] must have string text')
            content_hash = node_hash(text)
            supplied_hash = item.get('hash')
            if supplied_hash is not None:
                if not isinstance(supplied_hash, str) or supplied_hash != content_hash:
                    raise EmbeddingHandlerError(
                        f'items[{idx}] hash does not match its text'
                    )
            item_level = _resolve_item_level(item.get('level'), self._level)
            parsed.append((text, item_level, content_hash))
        return parsed

    def __call__(self, items: Sequence[dict]) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        parsed = self._parse_items(items)

        with self._lock:
            if not parsed:
                if self._latency_tracker is not None:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self._latency_tracker.record(self._latency_operation, elapsed_ms)
                return []

            vector_key_cls = None
            if self._store is not None:
                # Lazy import keeps module load strictly stdlib + local service.* (no lmdb).
                from service.vector_store import VectorKey

                vector_key_cls = VectorKey

            model_id = self._embedder.model_id
            model_version = self._embedder.model_version
            dims = self._embedder.dims

            vectors_by_key: dict[tuple[Level, str], LevelVector] = {}
            key_by_cache_key: dict[tuple[Level, str], Any] = {}
            if self._store is not None and vector_key_cls is not None:
                unique_keys: list[Any] = []
                for _, item_level, content_hash in parsed:
                    cache_key = (item_level, content_hash)
                    if cache_key not in key_by_cache_key:
                        vk = vector_key_cls(
                            model_id=model_id,
                            model_version=model_version,
                            level=item_level,
                            content_hash=content_hash,
                            dims=dims,
                        )
                        key_by_cache_key[cache_key] = vk
                        unique_keys.append(vk)

                get_many_fn = getattr(self._store, 'get_many', None)
                if callable(get_many_fn):
                    fetched = get_many_fn(unique_keys)
                    for cache_key, vk in key_by_cache_key.items():
                        cached_vec = fetched.get(vk)
                        if cached_vec is not None:
                            vectors_by_key[cache_key] = cached_vec
                else:
                    for cache_key, vk in key_by_cache_key.items():
                        cached_vec = self._store.get(vk)
                        if cached_vec is not None:
                            vectors_by_key[cache_key] = cached_vec

            missing_by_level: dict[Level, list[tuple[str, str]]] = {}
            seen_missing: set[tuple[Level, str]] = set()
            item_plan: list[tuple[Level, str, bool]] = []

            for text, item_level, content_hash in parsed:
                cache_key = (item_level, content_hash)
                if cache_key in vectors_by_key:
                    self._hits += 1
                    item_plan.append((item_level, content_hash, True))
                    continue
                if cache_key in seen_missing:
                    self._misses += 1
                    item_plan.append((item_level, content_hash, False))
                    continue

                self._misses += 1
                seen_missing.add(cache_key)
                missing_by_level.setdefault(item_level, []).append((content_hash, text))
                item_plan.append((item_level, content_hash, False))

            new_entries: list[tuple[Any, LevelVector]] = []
            for lvl, missing_entries in missing_by_level.items():
                missing_texts = [text for _, text in missing_entries]
                computed = embed(
                    self._embedder,
                    missing_texts,
                    lvl,
                    batch_size=self._batch_size,
                )
                for (content_hash, _), vec in zip(missing_entries, computed):
                    cache_key = (lvl, content_hash)
                    vectors_by_key[cache_key] = vec
                    if self._store is not None and vector_key_cls is not None:
                        new_entries.append((key_by_cache_key[cache_key], vec))

            if self._store is not None and new_entries:
                size_before = (
                    len(self._store) if hasattr(self._store, '__len__') else None
                )
                put_many_fn = getattr(self._store, 'put_many', None)
                if callable(put_many_fn):
                    put_result = put_many_fn(new_entries, skip_existing=True)
                    raw_inserted = getattr(put_result, 'inserted', None)
                    inserted = (
                        raw_inserted
                        if type(raw_inserted) is int and raw_inserted >= 0
                        else len(new_entries)
                    )
                else:
                    for vk, vec in new_entries:
                        self._store.put(vk, vec)
                    inserted = len(new_entries)

                if size_before is not None:
                    size_after = len(self._store)
                    self._evictions += max(0, size_before + inserted - size_after)

            outputs = [
                {
                    'model_id': model_id,
                    'model_version': model_version,
                    'level': item_level.value,
                    'dims': dims,
                    'content_hash': content_hash,
                    'cached': is_cached,
                    'vector': list(vectors_by_key[(item_level, content_hash)].values),
                }
                for item_level, content_hash, is_cached in item_plan
            ]

            if self._latency_tracker is not None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._latency_tracker.record(self._latency_operation, elapsed_ms)

            return outputs


def create_embedding_service(
    embedder: Any,
    *,
    store: Any = None,
    level: Level = Level.BLOCK,
    batch_size: int = 64,
    latency_tracker: Any = None,
    latency_operation: str = LATENCY_OPERATION,
    warm_start: bool = False,
    host: str = '127.0.0.1',
    port: int = 0,
    policy: NetworkPolicy = NetworkPolicy(),
    max_batch: int = 256,
    max_body_bytes: int = 1 << 20,
    contract: bool = True,
    max_node_chars: int = DEFAULT_MAX_NODE_CHARS,
) -> tuple[AnalysisService, EmbeddingServiceHandler]:
    """Create a loopback-only ``AnalysisService`` wired to ``EmbeddingServiceHandler``."""
    if not isinstance(warm_start, bool):
        raise EmbeddingHandlerError(f'warm_start must be a bool, got {warm_start!r}')
    handler = EmbeddingServiceHandler(
        embedder,
        store=store,
        level=level,
        batch_size=batch_size,
        latency_tracker=latency_tracker,
        latency_operation=latency_operation,
    )
    service = AnalysisService(
        handler,
        host=host,
        port=port,
        policy=policy,
        max_batch=max_batch,
        max_body_bytes=max_body_bytes,
        contract=contract,
        max_node_chars=max_node_chars,
    )
    if warm_start:
        try:
            handler.warm_start()
        except BaseException:
            service.stop()
            raise
    return service, handler
