"""Candidate embedding models for G-03 and a local ONNX adapter (EM-02).

G-03 passed (operator ruling D-193, ``experiments/results/G-03.md``):
``BAAI/bge-m3`` independent sentence embeddings (``1024``-dim full, ``128``-dim
PCA for the ``EX-01`` exemplar index) is the default; alternative encoders,
contextual prefix, late chunking, ZCA whitening, and all-but-the-top were
dropped.

Production caller: ``experiments.move_discovery`` (``--embedder onnx``, MV-02)
and ``service.embed_handler`` (SV-02). Nothing is downloaded: model files come
from a local, gitignored model_dir. onnxruntime and tokenizers are imported
only inside the loader, so importing this module stays stdlib-only.
Memory per call is O(batch * max_tokens * hidden) for the session output;
service.embedder.embed bounds the batch.

Model-card facts below are LLM-recorded and not verified locally:
- BAAI/bge-m3 (huggingface.co/BAAI/bge-m3): XLM-RoBERTa based, multilingual,
  dense output 1024 dims, max sequence 8192 tokens, dense embedding is the
  normalized [CLS] hidden state, no query/passage instruction needed.
- jinaai/jina-embeddings-v3 (huggingface.co/jinaai/jina-embeddings-v3):
  multilingual, 1024 dims, Matryoshka dims 32/64/128/256/512/768/1024, max
  8194 tokens, mean pooling; task LoRA adapters are selected by a `task_id`
  ONNX input instead of a text prefix (index 4 = text-matching, unverified).
"""

from collections.abc import Sequence
from dataclasses import dataclass
import os
import time

from service.embedder import EmbedderError
from service.normalize import l2_normalize
from service.vectors import Level, LevelVector

POOLINGS = ('cls', 'mean')
DEVICES = ('cpu', 'gpu', 'auto')
CPU_PROVIDER = 'CPUExecutionProvider'
GPU_PROVIDERS = (
    'CUDAExecutionProvider',
    'ROCMExecutionProvider',
    'CoreMLExecutionProvider',
    'DmlExecutionProvider',
)


@dataclass(frozen=True)
class ProviderPlan:
    device_requested: str
    providers: tuple[str, ...]
    available_providers: tuple[str, ...]
    fell_back_to_cpu: bool
    fallback_reason: str | None


@dataclass(frozen=True)
class WarmStartResult:
    model_id: str
    model_version: str
    device_requested: str
    active_providers: tuple[str, ...]
    fell_back_to_cpu: bool
    fallback_reason: str | None
    load_ms: float
    warmup_ms: float
    already_warm: bool


def _validate_providers(providers: Sequence[str]) -> tuple[str, ...]:
    if isinstance(providers, (str, bytes)) or not isinstance(providers, Sequence):
        raise EmbedderError('providers must be a non-empty sequence of non-empty strings')
    items = tuple(providers)
    if not items or any(not isinstance(p, str) or not p.strip() for p in items):
        raise EmbedderError('providers must be a non-empty sequence of non-empty strings')
    return tuple(dict.fromkeys(items))


def _validate_thread_cap(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 1:
        raise EmbedderError(f'{name} must be a positive integer, got {value!r}')
    return value


def resolve_providers(
    device: str,
    available_providers: Sequence[str],
    *,
    providers: Sequence[str] | None = None,
    fallback_to_cpu: bool | None = None,
) -> ProviderPlan:
    """Resolve ONNX Runtime execution providers for the requested device policy."""
    if not isinstance(device, str) or device not in DEVICES:
        raise EmbedderError(f'device must be one of {DEVICES}, got {device!r}')
    if fallback_to_cpu is not None and not isinstance(fallback_to_cpu, bool):
        raise EmbedderError(f'fallback_to_cpu must be a bool or None, got {fallback_to_cpu!r}')
    available = tuple(available_providers)

    if providers is not None:
        requested = _validate_providers(providers)
        matched = tuple(p for p in requested if p in available)
        if matched:
            return ProviderPlan(
                device_requested=device,
                providers=matched,
                available_providers=available,
                fell_back_to_cpu=False,
                fallback_reason=None,
            )
        if fallback_to_cpu is True and CPU_PROVIDER in available:
            return ProviderPlan(
                device_requested=device,
                providers=(CPU_PROVIDER,),
                available_providers=available,
                fell_back_to_cpu=True,
                fallback_reason=(
                    f'requested providers {requested} unavailable; fell back to {CPU_PROVIDER}'
                ),
            )
        raise EmbedderError(
            f'requested providers {requested} unavailable (available: {available})'
        )

    if device == 'cpu':
        if CPU_PROVIDER not in available:
            raise EmbedderError(f'{CPU_PROVIDER} unavailable (available: {available})')
        return ProviderPlan(
            device_requested='cpu',
            providers=(CPU_PROVIDER,),
            available_providers=available,
            fell_back_to_cpu=False,
            fallback_reason=None,
        )

    available_gpu = tuple(p for p in GPU_PROVIDERS if p in available)
    if device == 'gpu':
        allow_fallback = False if fallback_to_cpu is None else fallback_to_cpu
        if available_gpu:
            return ProviderPlan(
                device_requested='gpu',
                providers=available_gpu,
                available_providers=available,
                fell_back_to_cpu=False,
                fallback_reason=None,
            )
        if allow_fallback and CPU_PROVIDER in available:
            return ProviderPlan(
                device_requested='gpu',
                providers=(CPU_PROVIDER,),
                available_providers=available,
                fell_back_to_cpu=True,
                fallback_reason='no GPU execution provider available',
            )
        raise EmbedderError(f'no GPU execution provider available (available: {available})')

    # device == 'auto'
    allow_fallback = True if fallback_to_cpu is None else fallback_to_cpu
    if available_gpu:
        chosen = available_gpu + ((CPU_PROVIDER,) if CPU_PROVIDER in available else ())
        return ProviderPlan(
            device_requested='auto',
            providers=chosen,
            available_providers=available,
            fell_back_to_cpu=False,
            fallback_reason=None,
        )
    if allow_fallback and CPU_PROVIDER in available:
        return ProviderPlan(
            device_requested='auto',
            providers=(CPU_PROVIDER,),
            available_providers=available,
            fell_back_to_cpu=True,
            fallback_reason='no GPU execution provider available',
        )
    raise EmbedderError(f'no suitable execution provider available (available: {available})')


@dataclass(frozen=True)
class CandidateModel:
    model_id: str
    model_version: str
    dims: int
    truncatable_dims: tuple[int, ...]
    max_tokens: int
    pooling: str
    query_prefix: str = ''
    passage_prefix: str = ''
    extra_inputs: tuple[tuple[str, int], ...] = ()
    pad_token_id: int = 0
    end_token_id: int | None = None

    def __post_init__(self):
        if self.pooling not in POOLINGS:
            raise ValueError(f'pooling must be one of {POOLINGS}')
        if type(self.dims) is not int or self.dims < 1:
            raise ValueError('dims must be a positive integer')
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError('max_tokens must be a positive integer')
        if any(type(d) is not int or not 1 <= d <= self.dims
               for d in self.truncatable_dims):
            raise ValueError('truncatable_dims must be integers within dims')


CANDIDATES: tuple[CandidateModel, ...] = (
    # XLM-R vocabulary: <pad> = 1, </s> = 2 (tokenizer.json of the bge-m3 snapshot).
    CandidateModel('BAAI/bge-m3', 'hf-unpinned', 1024, (1024,), 8192, 'cls',
                   pad_token_id=1, end_token_id=2),
    CandidateModel('jinaai/jina-embeddings-v3', 'hf-unpinned', 1024,
                   (32, 64, 128, 256, 512, 768, 1024), 8194, 'mean',
                   extra_inputs=(('task_id', 4),)),
)

# G-03 passed (D-193, experiments/results/G-03.md): BAAI/bge-m3 is the default.
DEFAULT_MODEL_ID = 'bge-m3'
_CANDIDATES_BY_SHORT_ID: dict[str, CandidateModel] = {
    'bge-m3': CANDIDATES[0],
    'jina-embeddings-v3': CANDIDATES[1],
}


def default_candidate() -> CandidateModel:
    """Return the G-03 selected default CandidateModel (BAAI/bge-m3, D-193)."""
    return _CANDIDATES_BY_SHORT_ID[DEFAULT_MODEL_ID]


class _NumpySession:
    """Feed int64 arrays to a real onnxruntime session."""

    def __init__(self, session, numpy):
        self._session, self._np = session, numpy
        self._names = {i.name for i in session.get_inputs()}

    def get_providers(self):
        return self._session.get_providers()

    def run(self, output_names, feeds):
        arrays = {k: self._np.asarray(v, dtype=self._np.int64)
                  for k, v in feeds.items() if k in self._names}
        if 'token_type_ids' in self._names and 'token_type_ids' not in arrays:
            arrays['token_type_ids'] = self._np.zeros_like(arrays['input_ids'])
        return self._session.run(output_names, arrays)


class OnnxEmbedder:
    """Embedder protocol over a local ONNX model; session/tokenizer injectable."""

    def __init__(
        self,
        candidate: CandidateModel,
        model_dir,
        *,
        session=None,
        tokenizer=None,
        device: str = 'cpu',
        providers: Sequence[str] | None = None,
        fallback_to_cpu: bool | None = None,
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
    ):
        if not isinstance(device, str) or device not in DEVICES:
            raise EmbedderError(f'device must be one of {DEVICES}, got {device!r}')
        if fallback_to_cpu is not None and not isinstance(fallback_to_cpu, bool):
            raise EmbedderError(
                f'fallback_to_cpu must be a bool or None, got {fallback_to_cpu!r}'
            )
        requested_providers = (
            _validate_providers(providers) if providers is not None else None
        )
        intra_threads = _validate_thread_cap('intra_op_num_threads', intra_op_num_threads)
        inter_threads = _validate_thread_cap('inter_op_num_threads', inter_op_num_threads)

        self.candidate = candidate
        self.model_dir = model_dir
        self.model_id = candidate.model_id
        self.model_version = candidate.model_version
        self.dims = candidate.dims
        self.truncatable_dims = candidate.truncatable_dims
        self.device = device
        self._requested_providers = requested_providers
        self._fallback_to_cpu = fallback_to_cpu
        self.intra_op_num_threads = intra_threads
        self.inter_op_num_threads = inter_threads
        self._session = session
        self._tokenizer = tokenizer
        self._warm = False
        self._provider_plan: ProviderPlan | None = None
        if session is not None:
            self._active_providers: tuple[str, ...] = (
                tuple(session.get_providers())
                if hasattr(session, 'get_providers')
                else ('injected',)
            )
        else:
            self._active_providers = ()

    @property
    def is_warm(self) -> bool:
        return self._warm

    @property
    def active_providers(self) -> tuple[str, ...]:
        return self._active_providers

    @property
    def provider_plan(self) -> ProviderPlan | None:
        return self._provider_plan

    def _load(self):
        if self._session is not None and self._tokenizer is not None:
            return
        onnxruntime = None
        if self._session is None:
            try:
                import onnxruntime
            except ImportError as exc:
                raise EmbedderError('OnnxEmbedder needs the onnxruntime package') from exc
        tokenizers = None
        if self._tokenizer is None:
            try:
                import tokenizers
            except ImportError as exc:
                raise EmbedderError('OnnxEmbedder needs the tokenizers package') from exc
        paths = {name: os.path.join(self.model_dir, name)
                 for name in ('model.onnx', 'tokenizer.json')}
        for name, path in paths.items():
            if not os.path.isfile(path):
                raise EmbedderError(f'missing {name} in model_dir {self.model_dir}')
        if self._tokenizer is None:
            self._tokenizer = tokenizers.Tokenizer.from_file(paths['tokenizer.json'])
        if self._session is None:
            plan = resolve_providers(
                self.device,
                onnxruntime.get_available_providers(),
                providers=self._requested_providers,
                fallback_to_cpu=self._fallback_to_cpu,
            )
            import numpy
            kwargs = {'providers': list(plan.providers)}
            if (
                self.intra_op_num_threads is not None
                or self.inter_op_num_threads is not None
            ):
                sess_options = onnxruntime.SessionOptions()
                if self.intra_op_num_threads is not None:
                    sess_options.intra_op_num_threads = self.intra_op_num_threads
                if self.inter_op_num_threads is not None:
                    sess_options.inter_op_num_threads = self.inter_op_num_threads
                kwargs['sess_options'] = sess_options
            raw_session = onnxruntime.InferenceSession(paths['model.onnx'], **kwargs)
            self._provider_plan = plan
            self._active_providers = (
                tuple(raw_session.get_providers())
                if hasattr(raw_session, 'get_providers')
                else plan.providers
            )
            self._session = _NumpySession(raw_session, numpy)

    def warm_start(
        self,
        sample_text: str = 'Warm start probe.',
        *,
        level: Level = Level.SENTENCE,
    ) -> WarmStartResult:
        """Eagerly load the ONNX session/tokenizer and run one warmup probe."""
        if not isinstance(sample_text, str) or not sample_text.strip():
            raise EmbedderError('sample_text must be a non-empty string')
        if not isinstance(level, Level):
            raise TypeError(f'level must be a Level, got {type(level).__name__}')
        fell_back = (
            self._provider_plan.fell_back_to_cpu
            if self._provider_plan is not None
            else False
        )
        fallback_reason = (
            self._provider_plan.fallback_reason
            if self._provider_plan is not None
            else None
        )
        if self._warm and self._session is not None and self._tokenizer is not None:
            return WarmStartResult(
                model_id=self.model_id,
                model_version=self.model_version,
                device_requested=self.device,
                active_providers=self.active_providers,
                fell_back_to_cpu=fell_back,
                fallback_reason=fallback_reason,
                load_ms=0.0,
                warmup_ms=0.0,
                already_warm=True,
            )
        t0 = time.perf_counter()
        self._load()
        load_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        vectors = self.embed([sample_text], level)
        warmup_ms = (time.perf_counter() - t1) * 1000.0
        if len(vectors) != 1 or len(vectors[0].values) != self.dims:
            raise EmbedderError('warm_start output does not match candidate dims')
        self._warm = True
        fell_back = (
            self._provider_plan.fell_back_to_cpu
            if self._provider_plan is not None
            else False
        )
        fallback_reason = (
            self._provider_plan.fallback_reason
            if self._provider_plan is not None
            else None
        )
        return WarmStartResult(
            model_id=self.model_id,
            model_version=self.model_version,
            device_requested=self.device,
            active_providers=self.active_providers,
            fell_back_to_cpu=fell_back,
            fallback_reason=fallback_reason,
            load_ms=load_ms,
            warmup_ms=warmup_ms,
            already_warm=False,
        )

    def _truncate(self, ids):
        """Cut to max_tokens; keep the end token when the candidate has one."""
        c = self.candidate
        if len(ids) <= c.max_tokens:
            return ids
        if c.end_token_id is None:
            return ids[:c.max_tokens]
        return ids[:c.max_tokens - 1] + [c.end_token_id]

    def embed(self, texts: Sequence[str], level: Level) -> list[LevelVector]:
        if not texts:
            return []
        self._load()
        c = self.candidate
        encodings = self._tokenizer.encode_batch([c.passage_prefix + t for t in texts])
        ids = [self._truncate(list(e.ids)) for e in encodings]
        masks = [list(e.attention_mask)[:c.max_tokens] for e in encodings]
        width = max(len(row) for row in ids)
        feeds = {
            'input_ids': [row + [c.pad_token_id] * (width - len(row)) for row in ids],
            'attention_mask': [row + [0] * (width - len(row)) for row in masks],
        }
        for name, value in c.extra_inputs:
            feeds[name] = [value]
        hidden = self._session.run(None, feeds)[0]
        if hasattr(hidden, 'tolist'):
            hidden = hidden.tolist()
        result = []
        for tokens, mask in zip(hidden, masks):
            if c.pooling == 'cls':
                pooled = list(tokens[0])
            else:
                kept = [tok for tok, m in zip(tokens, mask) if m]
                if not kept:
                    raise EmbedderError('input has no attended tokens')
                pooled = [sum(col) / len(kept) for col in zip(*kept)]
            if len(pooled) != self.dims:
                raise EmbedderError('session output does not match candidate dims')
            result.append(LevelVector(level, l2_normalize(pooled)))
        return result
