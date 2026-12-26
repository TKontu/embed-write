"""CA-01/CA-02/CA-03/CA-04 append-only LMDB vectors; unwired by design until SV-02.

Each put uses one write transaction; put_many commits bounded chunks in one write
transaction per chunk; get_many reads a batch in one read transaction. Calls allocate
O(dims) vector memory per entry (O(chunk_size * dims) for put_many).
Keys must fit LMDB's key-size limit. FIFO eviction retains O(1) entries.
The cap counts encoded vector keys and values, not LMDB pages or bookkeeping.
Existing pre-CA-03 stores require recreation (migration is not supported).
"""
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
import json
import math
import os
import struct
from typing import NamedTuple

import lmdb

from service.vectors import Level, LevelVector


def _keyspace_prefix(model_id: str, model_version: str) -> bytes:
    if not isinstance(model_id, str) or not isinstance(model_version, str):
        raise TypeError('model identity must be strings')
    # ASCII JSON preserves all Python strings, including Unicode and separators.
    identity = json.dumps([model_id, model_version], ensure_ascii=True,
                          separators=(',', ':')).encode('ascii')
    return struct.pack('>I', len(identity)) + identity


@dataclass(frozen=True)
class VectorKey:
    model_id: str
    model_version: str
    level: Level
    content_hash: str
    dims: int

    def __post_init__(self):
        if not all(isinstance(value, str) for value in
                   (self.model_id, self.model_version, self.content_hash)):
            raise TypeError('model identity and content hash must be strings')
        if not isinstance(self.level, Level):
            raise TypeError('level must be a Level')
        if type(self.dims) is not int or self.dims <= 0:
            raise ValueError('dims must be a positive integer')

    def encode(self) -> bytes:
        """Encode typed fields without separator collisions, including Unicode."""
        suffix = json.dumps([self.level.value, self.content_hash, self.dims],
                            ensure_ascii=True, separators=(',', ':')).encode('ascii')
        return _keyspace_prefix(self.model_id, self.model_version) + suffix


class AppendOnlyError(ValueError):
    """An existing cache key cannot be assigned a different vector."""


class CorruptEntryError(ValueError):
    """Stored cache data is malformed; unwired by design until SV-02."""


class CapacityError(ValueError):
    """A single encoded entry exceeds the configured byte cap."""


class PutManyResult(NamedTuple):
    """Counts of newly inserted and skipped entries from VectorStore.put_many."""

    inserted: int
    skipped: int


def _encode_value(key: VectorKey, vector: LevelVector) -> bytes:
    if not isinstance(key, VectorKey):
        raise TypeError('key must be a VectorKey')
    if not isinstance(vector, LevelVector):
        raise TypeError('vector must be a LevelVector')
    if vector.level is not key.level or len(vector.values) != key.dims:
        raise ValueError('vector dimensions and level must match key')
    if not all(math.isfinite(value) for value in vector.values):
        raise ValueError('vector values must be finite')
    # A newline terminates the JSON metadata; the remaining bytes are f64 LE.
    header = json.dumps([vector.level.value, len(vector.values)],
                        separators=(',', ':')).encode('ascii') + b'\n'
    return header + struct.pack(f'<{key.dims}d', *vector.values)


def _decode_value(key: VectorKey, value: bytes) -> LevelVector:
    try:
        header, payload = value.split(b'\n', 1)
        fields = json.loads(header.decode('ascii'))
        if (not isinstance(fields, list) or len(fields) != 2
                or not isinstance(fields[0], str) or type(fields[1]) is not int):
            raise ValueError('invalid header')
        level, dims = fields
        if level != key.level.value or dims != key.dims or len(payload) != key.dims * 8:
            raise ValueError('metadata or payload mismatch')
        values = struct.unpack(f'<{key.dims}d', payload)
        if not all(math.isfinite(val) for val in values):
            raise ValueError('non-finite payload')
    except (ValueError, RecursionError):
        raise CorruptEntryError(f'corrupt vector for content hash {key.content_hash}') from None
    return LevelVector(key.level, values)


class VectorStore:
    def __init__(self, path, map_size=1024 * 1024 * 1024, max_bytes=None):
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
            raise ValueError('max_bytes must be a nonnegative integer or None')
        self._max_bytes = max_bytes
        self._env = lmdb.open(os.fspath(path), map_size=map_size, max_dbs=2)
        with self._env.begin(write=True) as txn:
            self._order = self._env.open_db(b'fifo', txn=txn)
            self._meta = self._env.open_db(b'accounting', txn=txn)

    def size_bytes(self) -> int:
        """Return live encoded key/value bytes, excluding index and LMDB overhead."""
        with self._env.begin() as txn:
            raw = txn.get(b'total', db=self._meta)
        if raw is None:
            return 0
        if not raw or not raw.isdigit():
            raise CorruptEntryError('invalid accounting total')
        try:
            return int(raw)
        except ValueError:
            raise CorruptEntryError('invalid accounting total') from None

    def __len__(self) -> int:
        with self._env.begin() as txn:
            return txn.stat(db=self._order)['entries']

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        """Release the environment; repeated closes are harmless."""
        self._env.close()

    def _insert_entry(
        self,
        txn,
        encoded: bytes,
        value: bytes,
        total: int,
        sequence: int,
        *,
        skip_existing: bool = False,
    ) -> tuple[bool, int, int]:
        """Insert one encoded entry inside an open write txn; returns (inserted, total, seq)."""
        existing = txn.get(encoded)
        if existing is not None:
            if not skip_existing and existing != value:
                raise AppendOnlyError('cache key already contains a different vector')
            return False, total, sequence
        entry_size = len(encoded) + len(value)
        if self._max_bytes is not None and entry_size > self._max_bytes:
            raise CapacityError('encoded entry exceeds max_bytes')
        # Delete before inserting to avoid temporarily exceeding the map with
        # both old and new values. Any failure rolls back all these writes.
        with txn.cursor(db=self._order) as cursor:
            while self._max_bytes is not None and total + entry_size > self._max_bytes:
                if not cursor.first():
                    raise ValueError('FIFO accounting has no oldest entry')
                oldest = cursor.value()
                total -= len(oldest) + len(txn.get(oldest))
                txn.delete(oldest)
                cursor.delete()
        txn.put(encoded, value, overwrite=False)
        txn.put(sequence.to_bytes(8, 'big'), encoded, db=self._order)
        return True, total + entry_size, sequence + 1

    def put(self, key: VectorKey, vector: LevelVector) -> None:
        value = _encode_value(key, vector)
        encoded = key.encode()
        with self._env.begin(write=True) as txn:
            total = int(txn.get(b'total', db=self._meta) or b'0')
            sequence = int(txn.get(b'next', db=self._meta) or b'0')
            inserted, total, sequence = self._insert_entry(
                txn, encoded, value, total, sequence, skip_existing=False,
            )
            if inserted:
                txn.put(b'next', str(sequence).encode('ascii'), db=self._meta)
                txn.put(b'total', str(total).encode('ascii'), db=self._meta)

    def put_many(
        self,
        items: Iterable[tuple[VectorKey, LevelVector]],
        *,
        skip_existing: bool = False,
        chunk_size: int = 512,
    ) -> PutManyResult:
        """Commit (VectorKey, LevelVector) items in bounded write transactions.

        Each chunk of up to chunk_size entries is committed atomically in a single
        LMDB write transaction: any validation, AppendOnlyError, or CapacityError
        failure rolls back every entry in that chunk. When skip_existing=True,
        keys already present in the store (or earlier in the batch) are skipped
        without raising AppendOnlyError, preserving the first stored vector.
        """
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError('chunk_size must be a positive integer')
        if not isinstance(skip_existing, bool):
            raise TypeError('skip_existing must be a bool')

        total_inserted = 0
        total_skipped = 0
        iterator = iter(items)
        while True:
            raw_chunk = list(islice(iterator, chunk_size))
            if not raw_chunk:
                break
            prepared: list[tuple[bytes, bytes]] = []
            for key, vector in raw_chunk:
                value = _encode_value(key, vector)
                prepared.append((key.encode(), value))
            with self._env.begin(write=True) as txn:
                total = int(txn.get(b'total', db=self._meta) or b'0')
                sequence = int(txn.get(b'next', db=self._meta) or b'0')
                chunk_inserted = 0
                chunk_skipped = 0
                for encoded, value in prepared:
                    inserted, total, sequence = self._insert_entry(
                        txn, encoded, value, total, sequence,
                        skip_existing=skip_existing,
                    )
                    if inserted:
                        chunk_inserted += 1
                    else:
                        chunk_skipped += 1
                if chunk_inserted > 0:
                    txn.put(b'next', str(sequence).encode('ascii'), db=self._meta)
                    txn.put(b'total', str(total).encode('ascii'), db=self._meta)
            total_inserted += chunk_inserted
            total_skipped += chunk_skipped
        return PutManyResult(inserted=total_inserted, skipped=total_skipped)

    def keys(self, model_id: str, model_version: str) -> Iterator[VectorKey]:
        """Stream one keyspace in a read snapshot, retaining O(1) keys.

        Exhaust or close the iterator before closing this store. A paused iterator
        retains its read transaction, which can delay LMDB page reclamation.
        """
        prefix = _keyspace_prefix(model_id, model_version)
        with self._env.begin() as txn:
            with txn.cursor() as cursor:
                found = cursor.set_range(prefix)
                while found:
                    encoded = cursor.key()
                    if not encoded.startswith(prefix):
                        break
                    try:
                        fields = json.loads(encoded[len(prefix):].decode('ascii'))
                        if not isinstance(fields, list) or len(fields) != 3:
                            raise ValueError('invalid key triple')
                        level, content_hash, dims = fields
                        key = VectorKey(model_id, model_version, Level(level), content_hash, dims)
                    except (ValueError, TypeError, RecursionError):
                        raise CorruptEntryError('invalid stored key in requested keyspace') from None
                    yield key
                    found = cursor.next()

    def get(self, key: VectorKey) -> LevelVector | None:
        with self._env.begin() as txn:
            value = txn.get(key.encode())
        if value is None:
            return None
        return _decode_value(key, value)

    def get_many(self, keys: Iterable[VectorKey]) -> dict[VectorKey, LevelVector]:
        """Fetch existing vectors in a single read transaction, preserving first-seen order.

        Missing keys are omitted from the returned mapping. Corrupt stored entries
        raise CorruptEntryError identically to get().
        """
        result: dict[VectorKey, LevelVector] = {}
        seen: set[VectorKey] = set()
        with self._env.begin() as txn:
            for key in keys:
                if not isinstance(key, VectorKey):
                    raise TypeError('keys must contain VectorKey instances')
                if key in seen:
                    continue
                seen.add(key)
                value = txn.get(key.encode())
                if value is not None:
                    result[key] = _decode_value(key, value)
        return result
