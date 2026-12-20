"""LY-02 wires LY-04/05/06; unwired by design until LY-01/analysis service.

Optional DS-01 label_store receives one candidate per accepted fresh Signal.

Only the injected review runs outside the state lock. No LLM or corpus is loaded.
The owner must call note_edit on every relevant edit, including context changes.
Context is JSON data (string-keyed objects, finite numbers); its canonical UTF-8
JSON SHA-256 includes section identity, preventing cross-section Signal reuse.
Callers must include all review dependencies, e.g. model/prompt version, in context.

At most max_pending jobs (running plus queued), max_workers reviews and
cache_entries cached batches are retained. LY-09: each review identity (section_id)
also retains its guard hash and the signals it published last, until forget drops
it; a later publication removes what its result no longer contains. State is thus
O(identities not forgotten + signals of their last results), not O(edits), plus
entries no identity owns: those an injected reconciler held or was offered, and
those of a publication that failed part way. One publication costs O(signals of
the new result + signals the identity held), never a scan of all live entries.
forget is unwired by design until LY-01 calls it when a node is deleted.

LY-11 (D-154): a signal is stored under the hash of the text of the node it speaks
about, if the submission named that node in node_hashes, else under the hash of the
reviewed text. The mapping costs O(nodes named, i.e. the sentences of one section)
time and memory for each submission and lives as long as its review runs; its size
is not bounded here.

Text/context/signal byte sizes, signals per review and the number of identities
are not bounded; large-document latency is untested. submit hashes and copies
inputs synchronously but never waits for review or available capacity.
"""
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from threading import Lock
import time

from analysis.reconcile_layers import LayerReconciler
from analysis.signals import Signal
from analysis.slow_cache import SlowLayerCache
from analysis.staleness import StalenessGuard


def copy_node_hashes(node_hashes):
    """Return a checked copy (node id -> content hash) as a dict; None gives {}.

    Called by SlowPath.submit, TriageSession.submit_section and EditedSection.
    """
    if node_hashes is None:
        return {}
    if not isinstance(node_hashes, Mapping):
        raise TypeError('node hashes must be a mapping from node id to content hash')
    copied = dict(node_hashes)
    for item in copied.items():
        if any(not isinstance(value, str) for value in item):
            raise TypeError('node ids and content hashes must be strings')
        if not all(item):
            raise ValueError('node ids and content hashes must not be empty')
    return copied


def _json(value):
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError('context object keys must be strings')
        for item in value.values():
            _json(item)
    elif isinstance(value, list):
        for item in value:
            _json(item)
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise TypeError('context must contain only JSON data')
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False)


def _validate_section_id(section_id):
    if not isinstance(section_id, str) or not section_id:
        raise ValueError('section_id must be a nonempty string')


def _inputs(section_id, text, context):
    _validate_section_id(section_id)
    if not isinstance(text, str):
        raise TypeError('text must be a string')
    encoded = _json(context)
    content_hash = sha256(text.encode('utf-8')).hexdigest()
    context_hash = sha256(_json([section_id, json.loads(encoded)]).encode('utf-8')).hexdigest()
    return content_hash, context_hash, json.loads(encoded)


def _ready(status):
    future = Future()
    future.set_result(status)
    return future


class SlowPath:
    """Own serialized state and background reviews.

    submit returns Future[str]: accepted, stale, cached or busy. Review/validation
    exceptions are reported by Future.result()/exception(); they never escape
    submit. A busy submission still records the edit; the caller may retry later.
    Input/lifecycle errors raise synchronously. Futures cannot cancel admitted
    jobs, so tickets and capacity are always released. shutdown waits by default;
    wait=False cannot stop an already running injected review. shutdown must be
    called from the owning thread, not a review or Future callback.

    An optional reconciler must be a LayerReconciler; entries it already held are
    never removed here. It may be shared with FastPath and read or offered to from
    any thread (LY-10): each of its methods is atomic under its own lock. Lock
    order: this instance's lock, then the store's, never the other way round.
    A publication is several store calls under this instance's lock, so only
    current() here waits for a whole one; a direct reader of the store may see
    part of it. Whoever offers a result of newer text must call note_edit or
    submit for every identity whose review may cover it before that offer, as
    FastPath does; else a review of the older text is accepted and replaces it.
    """

    def __init__(self, review, *, max_workers=2, max_pending=8, cache_entries=128,
                 reconciler=None, label_store=None, model_version=None, clock=time.time):
        for name, value in [('max_workers', max_workers), ('max_pending', max_pending)]:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be an int >= 1')
        if not callable(review):
            raise TypeError('review must be callable')
        if reconciler is not None and not isinstance(reconciler, LayerReconciler):
            raise TypeError('reconciler must be a LayerReconciler')
        if label_store is not None and (not isinstance(model_version, str) or not model_version):
            raise ValueError('model_version must be a non-empty str when label_store is given')
        self._review = review
        self._label_store = label_store
        self._model_version = model_version
        self._clock = clock
        self._cache = SlowLayerCache(cache_entries)
        self._guard = StalenessGuard()
        self._reconciler = reconciler if reconciler is not None else LayerReconciler()
        # LY-09: section_id -> {key: (published signal, hash it is stored under)}
        # and the reverse key -> section_id; every key has one owner, its last
        # publisher.
        self._held = {}
        self._owner = {}
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._max_pending = max_pending
        self._pending = 0
        self._closed = False

    def note_edit(self, section_id, text, context):
        """Invalidate in-flight work for changed content or context, without review."""
        content, context_hash, _ = _inputs(section_id, text, context)
        with self._lock:
            self._guard.note_edit(section_id, content + context_hash)

    def submit(self, section_id, text, context, *, node_hashes=None):
        """Admit a review without waiting for its completion or free capacity.

        node_hashes maps nodes inside text to their content hashes, the ones the
        fast layer offers them under. A signal about a named node is stored under
        that hash, any other under the hash of text (LY-11). The mapping belongs to
        this submission alone: it is copied here, a cached answer is stored under
        the mapping of the submission that hit the cache, and it is no part of the
        revision, so it neither makes a review stale nor misses the cache.
        """
        content, context_hash, snapshot = _inputs(section_id, text, context)
        node_hashes = copy_node_hashes(node_hashes)
        with self._lock:
            if self._closed:
                raise RuntimeError('SlowPath is shut down')
            revision = content + context_hash
            self._guard.note_edit(section_id, revision)
            cached = self._cache.get(content, context_hash)
            if cached is not None:
                self._publish(section_id, cached, content, node_hashes)
                return _ready('cached')
            if self._pending >= self._max_pending:
                return _ready('busy')
            ticket = self._guard.start(section_id, revision)
            self._pending += 1
            result = Future()
            result.set_running_or_notify_cancel()
            try:
                self._executor.submit(self._run, section_id, text, snapshot, content,
                                      context_hash, node_hashes, ticket, result)
            except Exception:
                self._pending -= 1
                self._guard.accept(ticket)
                raise
            return result

    def _publish(self, section_id, signals, content, node_hashes):
        """Offer a whole result, then drop what this identity no longer has.

        content is the hash for signals about nodes that node_hashes lacks.
        Called under the lock. If an offer fails, ownership is left as it was.
        """
        published = {}
        for signal in signals:
            signal = deepcopy(signal)
            content_hash = node_hashes.get(signal.node_id, content)
            self._reconciler.offer(signal, content_hash)
            published[signal.node_id, signal.level, signal.kind] = (signal, content_hash)
        for key in published:
            owner = self._owner.get(key)
            if owner is not None and owner != section_id:
                self._disown(owner, key)
            self._owner[key] = section_id
        previous = self._held.pop(section_id, {})
        if published:
            self._held[section_id] = published
        for key, entry in previous.items():
            if key not in published:
                del self._owner[key]
                self._reconciler.remove(*entry)

    def _disown(self, section_id, key):
        held = self._held[section_id]
        del held[key]
        if not held:
            del self._held[section_id]

    def forget(self, section_id):
        """Drop a removed section: the signals it owns and its guard state.

        A review still running ends stale, unless submit or note_edit reports
        the same text and context again first. The bounded cache is kept, so the
        same submission may later be served from it. Unknown identities are a
        no-op; allowed after shutdown.
        """
        _validate_section_id(section_id)
        with self._lock:
            self._guard.forget(section_id)
            self._publish(section_id, (), None, {})

    def _store(self, signals):
        # DS-01: accepted fresh verdicts only; cached replays never reach here.
        if self._label_store is None:
            return
        for signal in signals:
            label = json.dumps([signal.level, signal.kind, signal.value], sort_keys=True,
                               separators=(',', ':'), ensure_ascii=False, allow_nan=False)
            self._label_store.append(signal.node_id, label, self._model_version, self._clock())

    def _run(self, section_id, text, context, content, context_hash, node_hashes,
             ticket, result):
        error = None
        try:
            signals = tuple(self._review(text, context))
            if any(not isinstance(signal, Signal) for signal in signals):
                raise TypeError('review must return Signals')
            signals = tuple(deepcopy(replace(signal, layer='confirmed')) for signal in signals)
        except Exception as exc:
            error = exc
        with self._lock:
            accepted = self._guard.accept(ticket)
            try:
                if error is None and accepted:
                    self._publish(section_id, signals, content, node_hashes)
                    self._store(signals)
                    self._cache.put(content, context_hash, signals)
            except Exception as exc:
                error = exc
            finally:
                self._pending -= 1
        # Callbacks may call submit/current: never invoke under the lock.
        if error is not None:
            result.set_exception(error)
        else:
            result.set_result('accepted' if accepted else 'stale')

    def current(self, node_id, level, kind):
        """Read a detached signal under the same lock used by completions."""
        with self._lock:
            return deepcopy(self._reconciler.current(node_id, level, kind))

    @property
    def discard_count(self):
        """Snapshot the guard's rejected completion count."""
        with self._lock:
            return self._guard.discard_count

    def shutdown(self, wait=True):
        """Stop accepting work; optionally wait for all admitted jobs to finish."""
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=wait)
