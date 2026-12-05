"""EP-24: the narrow D-028 sentence-direction projection exception to I2.

All public functions are unwired by design until EP-24's frozen dimension run on
frame version 3 wires them. Existing readers, freezes and files are unchanged.
There is no unit-to-unit similarity, vector averaging or transform-fitting API.
Scores are not proven calibrated across kinds. A material window/member-mean
figure difference makes that window figure unusable pending a new decision.

Encoding metadata is a caller's declaration of the full numerical path: model
file hashes, tokenizer (including settings), prefix, pooling, normalization,
output dimensions/dtype, and unit_kind. unit_kind=None explicitly declares a
kind-independent encoder; otherwise the identity is restricted to that kind.
Include any additional transforms/settings in the identity too. Pair source is
an immutable provenance reference supplied by the caller, not an inferred label.

Memory: vectors may be memory-mapped; validation/projection uses at most BLOCK
rows, with one scalar output per row. Figure comparison retains two scalar
arrays per window and visits at most three member scores at a time. The caller
bounds its statistic's memory; no corpus or model is opened here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

KINDS = ('sentence', 'window2', 'window3')
BLOCK = 8192


def _kind(kind):
    if kind not in KINDS:
        raise ValueError('only sentence, window2 and window3 are permitted')


def _identity(encoding, kind):
    _kind(kind)
    required = {'model_sha256', 'tokenizer', 'prefix', 'pooling', 'normalization',
                'dimensions', 'dtype', 'unit_kind'}
    if not isinstance(encoding, dict) or not required <= encoding.keys():
        raise ValueError('complete encoding identity required')
    hashes = encoding['model_sha256']
    if (not isinstance(hashes, dict) or not hashes or
            any(not isinstance(k, str) or not k or not isinstance(v, str) or
                len(v) != 64 or any(c not in '0123456789abcdef' for c in v)
                for k, v in hashes.items())):
        raise ValueError('model file SHA-256 hashes required')
    for key in ('tokenizer', 'pooling', 'normalization'):
        if not isinstance(encoding[key], str) or not encoding[key]:
            raise ValueError(f'encoding {key} required')
    if not isinstance(encoding['prefix'], str):
        raise ValueError('prefix must be recorded, even when empty')
    if type(encoding['dimensions']) is not int or encoding['dimensions'] <= 0:
        raise ValueError('positive encoding dimensions required')
    if encoding['dtype'] not in ('float32', 'float64'):
        raise ValueError('floating output dtype required')
    if encoding['unit_kind'] is not None and encoding['unit_kind'] != kind:
        raise ValueError('kind-sensitive encoding identity does not match unit kind')
    try:
        return json.dumps(encoding, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError('encoding identity must be finite JSON') from exc


def _vectors(vectors, encoding):
    vectors = np.asanyarray(vectors)
    if (vectors.ndim != 2 or vectors.shape[1] != encoding['dimensions'] or
            vectors.dtype != np.dtype(encoding['dtype'])):
        raise ValueError('vector shape or dtype differs from encoding identity')
    for start in range(0, len(vectors), BLOCK):
        if not np.isfinite(vectors[start:start + BLOCK]).all():
            raise ValueError('nonfinite vectors')
    return vectors


def project_sentence_direction(vectors, direction, *, unit_kind, encoding,
                               direction_encoding, direction_kind='sentence'):
    """Raw dot scores, without centring or normalization, as in epistemic_dims.

    ``direction`` is one already learned sentence direction, not a corpus unit.
    Both identities are mandatory; missing legacy metadata is not inferred.
    Direction arithmetic uses float32, matching the old projector's cast.
    """
    if direction_kind != 'sentence':
        raise ValueError('direction must be learned from sentence pairs')
    if _identity(encoding, unit_kind) != _identity(direction_encoding, direction_kind):
        raise ValueError('direction and vectors have different encoding identities')
    vectors = _vectors(vectors, encoding)
    direction = np.asarray(direction, dtype=np.float32)
    if direction.shape != (encoding['dimensions'],) or not np.isfinite(direction).all():
        raise ValueError('direction must be one finite matching vector')
    result = np.empty(len(vectors), np.float32)
    for start in range(0, len(vectors), BLOCK):
        result[start:start + BLOCK] = vectors[start:start + BLOCK] @ direction
    return result


def reuse_key(text, encoding, *, unit_kind):
    """(encoding digest, exact UTF-8 text digest), choice B, for new files only.

    Kind-independent encoders intentionally share keys across kinds. This is a
    lookup key, not permission to copy: callers must verify exact text on a hit,
    verify source vector hashes, and record source/target kinds for copied rows.
    No reuse index or unbounded collection of corpus text is built here.
    """
    identity = _identity(encoding, unit_kind)
    return (hashlib.sha256(identity.encode('utf-8')).hexdigest(),
            hashlib.sha256(text.encode('utf-8')).hexdigest())


def write_new_vectors(path, vectors, *, unit_kind, encoding, pair_source):
    """Create a new .npy and adjacent .json exclusively; never relabel old files.

    Existing either-file paths are refused. The JSON records the numerical
    file hash as well as kind, pair source and complete encoding identity.
    No resumable write or migration of historical files is offered.
    """
    identity = _identity(encoding, unit_kind)
    if not isinstance(pair_source, str) or not pair_source.strip():
        raise ValueError('pair source provenance required')
    vectors = _vectors(vectors, encoding)
    path = Path(path)
    if path.suffix != '.npy':
        raise ValueError('new vectors must use a .npy path')
    sidecar = path.with_suffix('.json')
    # Reserve metadata first: an existing legacy sidecar must never be touched.
    with sidecar.open('x', encoding='utf-8') as record:
        try:
            with path.open('xb') as target:
                np.save(target, vectors, allow_pickle=False)
        except BaseException:
            sidecar.unlink()
            raise
        digest = hashlib.sha256()
        with path.open('rb') as source:
            for block in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(block)
        meta = dict(schema=1, unit_kind=unit_kind, pair_source=pair_source,
                    encoding=json.loads(identity), rows=len(vectors), vectors_sha256=digest.hexdigest())
        json.dump(meta, record, sort_keys=True, allow_nan=False)
    return meta


def compare_window_figure(window_scores, sentence_scores, members, *, unit_kind, figure, bound):
    """Apply the SAME scalar statistic to windows and means of member scores.

    Scores are for one direction. ``members`` yields sentence row indices in
    window-score order, into the full sentence-score array (not a filtered one).
    Supply the same population/mask/markers in ``figure`` for both calls, e.g.
    a closure for marker agreement or marked-only agreement. Bound is required
    from the caller's freeze; material means absolute difference > bound.
    Undefined/nonfinite figures are refused rather than called non-material.
    """
    if unit_kind not in ('window2', 'window3'):
        raise ValueError('window figure requires window2 or window3')
    if not np.isfinite(bound) or bound < 0:
        raise ValueError('bound must be finite and nonnegative')
    windows, sentences = np.asarray(window_scores), np.asarray(sentence_scores)
    if windows.ndim != 1 or sentences.ndim != 1 or not len(windows):
        raise ValueError('nonempty one-dimensional window scores required')
    if not np.isfinite(windows).all() or not np.isfinite(sentences).all():
        raise ValueError('scores must be finite')
    means = np.empty(len(windows), float)
    count = 0
    for count, group in enumerate(members, 1):
        indices = np.asarray(group)
        if (count > len(windows) or indices.shape != (int(unit_kind[-1]),) or
                indices.dtype.kind not in 'iu' or len(set(indices.tolist())) != len(indices) or
                np.any(indices < 0) or np.any(indices >= len(sentences))):
            raise ValueError('members must be distinct valid sentence row indices of window size')
        means[count - 1] = np.mean(sentences[indices], dtype=float)
    if count != len(windows):
        raise ValueError('one member group required per window score')
    own, control = float(figure(windows)), float(figure(means))
    difference = abs(own - control)
    if not np.isfinite([own, control, difference]).all():
        raise ValueError('figure must return finite scalar statistics')
    material = bool(difference > bound)
    return dict(window_figure=own, member_mean_figure=control, difference=difference,
                bound=float(bound), material=material, usable=not material)
