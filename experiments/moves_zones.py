"""MV-10: moves and zones on contiguous whole sections, the run harness (D-043 item 3, D-040 item 1, D-034, D-029).

The specification is ``docs/discovery/moves-zones-design-r313.md`` (sections cited as "s2.3" etc.); the binding
contract is the confirmed record ``experiments/preregistration/moves_zones.json``. Every stage refuses without it.
Everything a reader produces is LLM-built; no expert judges anything; nothing here is gate evidence.

MV-15 (D-045 item 3): the stages now run the rerun under the record ``moves_zones_2`` only (``--gate``, default and
only value that calls or writes), in its own folder ``moves/zones2-r313``. The MV-10 record ``moves_zones`` and its
folder ``moves/zones-r313`` are closed: every calling or writing stage refuses them (``guard``); the read-only helpers
(``_stage_setup`` with its MV-10 defaults, ``outcomes``, ``_log``, ``freeze(write=False)``) are unchanged. MV-15 shows
items as ``n.``, calls MiniMax with thinking disabled (``SETTINGS_2``), runs a smoke step and a development stage with
moves calls and a 90 % bar, and sends every first attempt of the main draw and the re-read before any retry.

Callers, its own command line (the MV-15 rerun lane; unwired by design otherwise)::

    python -m experiments.moves_zones freeze --root ROOT --out OUT   (--counts-only --record-file DRAFT: dry check)
    python -m experiments.moves_zones smoke  --root ROOT --out OUT
    python -m experiments.moves_zones dev    --root ROOT --out OUT
    python -m experiments.moves_zones main   --root ROOT --out OUT
    OMP_NUM_THREADS=2 python -m experiments.moves_zones read --root ROOT --out OUT
    python -m experiments.moves_zones repair --root ROOT --out OUT   (only when results.json says due)

``ROOT`` is the private output folder (``epistemic-corpus-v3``, ``epistemic-dims``, ``moves``); ``OUT`` is private
(``moves/zones2-r313``). Input paths and hashes come from the record (``inputs``); a missing entry fails closed.

What the record must carry for this harness (fail closed when absent): every ``inputs`` key in ``INPUT_KEYS``, each
``{"path", "sha256"}`` (or ``"manifest_sha256"`` for the converted sources folder), its path read by its ``base``
(absolute, repository, default the output root ``ROOT``).

Scale: the membership and the frame are streamed (one row at a time; per section only ids and sizes are kept); source
texts are read for drawn sections only, one document at a time; the sentence vectors are memory-mapped and read one
drawn document's rows at a time (the document mean needs all its rows), keeping only drawn and extra training rows
(about 1,200 x 1,024 float64, under 10 MB). Resampling holds a (2,000 x documents) count matrix and per-item weights
for one item set at a time (2,000 x about 800 floats). Untested bound: the run's peak memory, stated in its results.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import threading
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_stats as es
from experiments import moves_inventory as mi
from experiments import placement_recovery as pr
from experiments.membership import norm, read_membership

GATE = 'moves_zones'
HERE = Path(__file__).resolve().parent
MODELS = mi.MODELS  # ('minimax', 'deepseek'); MiniMax is reader a and the re-reader
OTHER = mi.OTHER

# s2.1, s2.3, s3.3, s4, s4.3
MIN_SENT, MAX_SENT, MIN_PARS = 10, 40, 3
SEED_DRAW, SEED_REREAD, SEED_BOOT, SEED_FOLD = 10101, 10102, 10103, 10104
DEV_SECTIONS, DEV_AREA_MIN_DOCS, DEV_BIG_AREAS, DEV_SECOND = 10, 4, 3, 2
MAIN_SECTIONS, REREAD_SECTIONS = 40, 10
FLOOR_MAIN_DOCS, FLOOR_AREAS, FLOOR_MAIN_SECTIONS = 30, 7, 38
DRAWS, FOLDS = 2000, 5
# s3.1: (labelled sentences, zoned paragraphs) per call; MV-09's last settings (D-041, D-042)
LIMITS = {'minimax': (5, 6), 'deepseek': (10, 12)}
SETTINGS = {'minimax': {'timeout': 300.0, 'max_tokens': 4096}, 'deepseek': {}}
# s7
ATTEMPTS, PLAN_LIMIT, CAP, SMOKE_AND_PROBE = 3, 500, 700, 10
WORKERS, BACKOFF = 4, 2.0
# s4.1, s5.3, s6
KILL, KZ_PASS, KM_PASS, LO_PASS, KM_HOLD = 0.40, 0.60, 0.55, 0.40, 0.40
HEADING_MARGIN, HEADING_VARY_SHARE = 0.05, 0.25
UNANSWERED_MAX, REREAD_READABLE = 0.10, 0.5
REPAIR_KAPPA, REPAIR_SHARE = 0.30, 0.03
MAX_ZONES = 6
EP_DIMENSIONS = 4

# MV-15: the rerun under record moves_zones_2 (D-045 item 3), its own folder; the MV-10 record and folder are closed.
GATE_2, CLOSED_FOLDER = 'moves_zones_2', 'zones-r313'
SEED_DRAW_2, SEED_REREAD_2 = 10201, 10202
FLOOR_MAIN_DOCS_2, FLOOR_MAIN_SECTIONS_2 = 23, 38  # areas: every area with a remaining eligible document
DEV_BAR = 0.90  # every reader and task answers at least 90 % of its development first attempts
SMOKE_TASKS = ('moves', 'zones')
CAP_2, PLAN_LIMIT_2 = 750, 520
THINK_OFF = {'thinking': {'type': 'disabled'}}  # MiniMax only, every task (MV-14, D-045)
SETTINGS_2 = {'minimax': {**SETTINGS['minimax'], 'extra_body': THINK_OFF}, 'deepseek': {}}

REPO = HERE.parent
# record ``inputs`` keys, exactly as the confirmed record names them (rules.steps.1_inputs: every one hash-checked)
INPUT_KEYS = ('frame.jsonl', 'vectors', 'membership', 'mv09_freeze', 'inventory', 'mv09_results', 'mv09_labels',
              'converted_sources')
NOT_FILES = ('ep52_scores', 'note')  # record ``inputs`` entries that are prose, not files
# MV-15 adds MV-10's freeze (its 50 spent sections and its development draw) and the frozen zone list
INPUT_KEYS_2 = INPUT_KEYS + ('mv10_freeze', 'zones_freeze', 'zone_file')


# --- 1. inputs, hash check, eligibility, conditions ------------------------------------------------------------

def load_record(root=None, gate=GATE) -> dict:
    """The confirmed record; ``experiments.preregistration.require_confirmed`` refuses without it."""
    from experiments import preregistration
    try:
        return preregistration.require_confirmed(gate) if root is None else \
            preregistration.require_confirmed(gate, root=root)
    except preregistration.PreregistrationError as exc:
        raise SystemExit(f'refused: {exc}') from exc


def guard(out, gate=GATE_2):
    """Every calling or writing stage: the MV-10 record and its folder are closed (D-044; MV-15). Reading the MV-10
    logs (``_stage_setup``, ``outcomes``, ``_log``) is not guarded."""
    if gate != GATE_2:
        raise SystemExit('refused: the MV-10 record is closed (its one run is finished); stages run under '
                         f'{GATE_2} only')
    if CLOSED_FOLDER in Path(out).resolve().parts:
        raise SystemExit(f'refused: {CLOSED_FOLDER} is the finished MV-10 folder; nothing writes there')


def entry_path(entry: dict, root) -> Path:
    """An entry's path by its ``base``: 'absolute ...' (the path as written, must be absolute), 'repository ...'
    (relative to this checkout), else relative to the output root ``root`` (the record's default)."""
    base, path = str(entry.get('base') or ''), entry['path']
    if base.startswith('absolute'):
        if not Path(path).is_absolute():
            raise SystemExit(f'refused: input path "{path}" has base absolute but is relative')
        return Path(path)
    if base.startswith('repository'):
        return REPO / path
    return Path(root) / path


def record_input(record: dict, name: str, root) -> tuple[Path, str]:
    """(path, sha256 or manifest sha256) of one ``inputs`` entry; fails closed when the record lacks it."""
    entry = (record.get('inputs') or {}).get(name)
    if isinstance(entry, dict) and entry.get('path') and (entry.get('sha256') or entry.get('manifest_sha256')):
        return entry_path(entry, root), entry.get('sha256') or entry['manifest_sha256']
    raise SystemExit(f'refused: the record names no path and sha256 for input "{name}"')


def input_names(record: dict) -> list:
    """Every file entry of the record's ``inputs`` (prose entries left out); the harness's keys must all be there."""
    have = [k for k in (record.get('inputs') or {}) if k not in NOT_FILES]
    missing = [k for k in INPUT_KEYS if k not in have]
    if missing:
        raise SystemExit(f'refused: the record names no input {missing}')
    return have


def check_entry(name: str, entry: dict, root) -> Path:
    """Hash-check one entry: a folder with ``manifest_sha256`` by ``moves_paragraphs.sources_manifest`` (the record's
    ``manifest_rule``) and its ``files`` count; a file by its sha256. Any mismatch stops everything."""
    from experiments.moves_paragraphs import sources_manifest
    path = entry_path(entry, root)
    if entry.get('manifest_sha256'):
        if not path.is_dir():
            raise SystemExit(f'refused: input "{name}" is not a folder at {path}')
        have, want = sources_manifest(path), entry['manifest_sha256']
        files = sum(1 for _ in path.rglob('*.md'))
        if entry.get('files') is not None and files != int(entry['files']):
            raise SystemExit(f'refused: input "{name}" holds {files} *.md files, the record {entry["files"]}')
    else:
        have, want = (ec.sha256(path) if path.is_file() else None), entry.get('sha256')
    if not want or have != want:
        raise SystemExit(f'refused: input "{name}" differs from the record ({have} != {want})')
    return path


def check_inputs(record: dict, root, names=None) -> dict:
    """Hash-check the named ``inputs`` entries (default: every file entry). Returns {name: path}."""
    names = input_names(record) if names is None else names
    got = {}
    for n in names:
        record_input(record, n, root)  # fail closed on an absent or malformed entry
        got[n] = check_entry(n, record['inputs'][n], root)
    return got


def promoted_counts(record: dict) -> dict:
    """``rules.eligibility.promoted_counts`` of the record, never hard-coded here; fails closed without it."""
    c = ((record.get('rules') or {}).get('eligibility') or {}).get('promoted_counts')
    if not (isinstance(c, dict) and isinstance(c.get('eligible_sections'), int)
            and isinstance(c.get('eligible_documents'), int)):
        raise SystemExit('refused: the record carries no rules.eligibility.promoted_counts '
                         '(eligible_sections, eligible_documents)')
    return c


def ep52_files(record: dict) -> dict:
    """``rules.rivals.ep52_scores.files``: {name: entry} for the hashed files and {path: sha256} for the code."""
    f = (((record.get('rules') or {}).get('rivals') or {}).get('ep52_scores') or {}).get('files')
    if not isinstance(f, dict) or not f:
        raise SystemExit('refused: the record names no rules.rivals.ep52_scores.files')
    files = {k: v for k, v in f.items() if isinstance(v, dict) and 'path' in v}
    code = f.get('code at promotion')
    if not isinstance(code, dict) or not code:
        raise SystemExit('refused: the record names no EP-52 code at promotion')
    return {'files': files, 'code': code}


def check_pinned(record: dict, root) -> dict:
    """Every pinned hash of the record: each ``inputs`` file entry, each EP-52 file and each EP-52 code file at
    promotion (rules.steps.1_inputs). Returns {'inputs': {name: path}, 'ep52': {name: path}}."""
    paths = check_inputs(record, root)
    pinned = ep52_files(record)
    ep = {n: check_entry(n, e, root) for n, e in pinned['files'].items()}
    for rel, want in pinned['code'].items():
        have = ec.sha256(REPO / rel) if (REPO / rel).is_file() else None
        if have != want:
            raise SystemExit(f'refused: {rel} differs from the EP-52 code at promotion ({have} != {want})')
    return {'inputs': paths, 'ep52': ep}


def record_spec(record: dict, root) -> dict:
    """Every record key the stages read, parsed before any file is opened (fails closed on key drift): the input
    entries and their paths by ``base``, the promoted counts, the EP-52 files and code, MV-09's named Km and interval
    and the expected draw-2 count."""
    names = input_names(record)
    paths = {n: record_input(record, n, root)[0] for n in names}
    promoted = promoted_counts(record)
    ep = ep52_files(record)
    if 'probe_epistemic.json' not in ep['files'] or 'ep52 freeze.json' not in ep['files'] or \
            not all(f'{s} {f}' in ep['files'] for s in ('ep45', 'ep48') for f in ('sample.jsonl', 'labels.jsonl')) or \
            'units-sentence.jsonl' not in ep['files']:
        raise SystemExit('refused: rules.rivals.ep52_scores.files lacks an entry the refit reads')
    ep_paths = {n: entry_path(e, root) for n, e in ep['files'].items()}
    named = _use_numbers(record, 'mv09_results')[-3:]
    expected = re.search(r'(\d+) expected', str(record['inputs']['mv09_labels'].get('use', '')))
    if len(named) != 3 or not expected:
        raise SystemExit('refused: the record names no MV-09 Km and interval or no expected draw-2 count')
    return {'inputs': paths, 'promoted_counts': promoted, 'ep52_files': ep_paths, 'ep52_code': ep['code'],
            'mv09_named': named, 'draw2_expected': int(expected.group(1))}


def sections_of(rows, excluded=frozenset()) -> dict:
    """Section table from mapped membership rows (streamed; read_membership's mapped rows, in file order).

    Key ``(doc_id, section_key)``; per section: frame sentence ids in order, its paragraphs in order with their frame
    and source sizes, ``touched`` (holds an excluded sentence id), its source section index and whether another
    section of the document lists that index in its path (a parent of subsections)."""
    out, parents = {}, defaultdict(set)
    for r in rows:
        k = (r['doc_id'], r['section_key'])
        s = out.get(k)
        if s is None:
            s = out[k] = {'doc_id': r['doc_id'], 'section_key': r['section_key'], 'sentences': [], 'paragraphs': [],
                          'frame_size': {}, 'source_size': {}, 'touched': False,
                          'index': r.get('source_section_index')}
        s['sentences'].append(r['sentence_id'])
        p = r['paragraph']
        if p not in s['frame_size']:
            s['paragraphs'].append(p)
            s['frame_size'][p] = int(r['paragraph_size_frame'])
            s['source_size'][p] = int(r.get('paragraph_size_source') or r['paragraph_size_frame'])
        s['touched'] |= r['sentence_id'] in excluded
        for i in r.get('source_section_path') or ():
            parents[r['doc_id']].add(i)
    for s in out.values():
        s['parent'] = s['index'] is not None and s['index'] in parents[s['doc_id']]
    return out


def eligible(sections: dict) -> list:
    """Sorted keys of sections free of MV-09's draws, 10 to 40 mapped sentences and at least 3 paragraphs (s2.1)."""
    return sorted(k for k, s in sections.items()
                  if not s['touched'] and MIN_SENT <= len(s['sentences']) <= MAX_SENT
                  and len(s['paragraphs']) >= MIN_PARS)


def derive_counts(secs: dict, keys, area_of: dict, left_out: dict) -> dict:
    """Every count of ``rules.eligibility.promoted_counts`` re-derived from the population (freeze_check)."""
    per_doc = Counter(d for d, _ in keys)
    sizes = np.array([len(secs[k]['sentences']) for k in keys], float)
    pars = np.array([len(secs[k]['paragraphs']) for k in keys], float)

    def quart(x):
        if not len(x):
            return 'none'
        q = np.percentile(x, [25, 50, 75])
        return f'quartiles {q[0]:g} / {q[1]:g} / {q[2]:g}, mean {x.mean():.1f}'
    return {'sections_with_mapped_sentences': len(secs),
            'sections_free_of_mv09_draws_1_to_3': sum(not s['touched'] for s in secs.values()),
            'eligible_sections': len(keys), 'eligible_documents': len(per_doc),
            'eligible_documents_per_area': dict(Counter(area_of[d] for d in per_doc)),
            'documents_with_one_eligible_section': sum(n == 1 for n in per_doc.values()),
            'eligible_sections_in_the_8_largest_documents': sum(sorted(per_doc.values(), reverse=True)[:8]),
            'mapped_sentences': sum(len(s['sentences']) for s in secs.values()),
            'unmapped_sentences': sum(left_out.get('unmapped', {}).values()),
            'sentences_per_eligible_section': quart(sizes), 'paragraphs_per_eligible_section': quart(pars)}


def check_counts(have: dict, promoted: dict) -> list:
    """Stop, no call, when any promoted count (integers, the per-area dict, the quartile lines) differs from the
    re-derived one; a count the harness does not derive stops too. Returns the compared keys."""
    diff = {k: {'derived': have.get(k), 'record': want} for k, want in promoted.items() if have.get(k) != want}
    if diff:
        raise SystemExit(f'stopped: eligibility counts differ from the promoted counts {diff}; no call, no redraw')
    return sorted(promoted)


def conditions(dev, main, area_of: dict) -> list:
    """The floors of s2.3 that fail (empty list: all hold)."""
    failed = []
    docs = {d for d, _ in main}
    if len(docs) < FLOOR_MAIN_DOCS:
        failed.append(f'main documents {len(docs)} < {FLOOR_MAIN_DOCS}')
    if len({area_of[d] for d in docs}) < FLOOR_AREAS:
        failed.append(f'main areas {len({area_of[d] for d in docs})} < {FLOOR_AREAS}')
    if len(main) < FLOOR_MAIN_SECTIONS:
        failed.append(f'main sections {len(main)} < {FLOOR_MAIN_SECTIONS}')
    if len(dev) != DEV_SECTIONS:
        failed.append(f'development sections {len(dev)} != {DEV_SECTIONS}')
    if docs & {d for d, _ in dev}:
        failed.append('development and main draws share a document')
    return failed


def wholeness(sections: dict, keys) -> dict:
    """Counts of drawn sections with non-frame sentences, non-frame paragraphs (index gaps), child sections (s3.1)."""
    return {'non_frame_sentences': sum(any(s['source_size'][p] > s['frame_size'][p] for p in s['paragraphs'])
                                       for s in (sections[k] for k in keys)),
            'non_frame_paragraphs': sum(gaps(sections[k])['non_frame_paragraphs'] > 0 for k in keys),
            'child_sections': sum(sections[k]['parent'] for k in keys)}


def gaps(s: dict) -> dict:
    """s8 ``gaps``: non-frame source sentences per zoned paragraph, non-frame paragraphs (index gaps), children."""
    ps = sorted(s['paragraphs'])
    return {'non_frame_sentences': [max(s['source_size'][p] - s['frame_size'][p], 0) for p in s['paragraphs']],
            'non_frame_paragraphs': (ps[-1] - ps[0] + 1 - len(ps)) if ps else 0,
            'child_sections': bool(s['parent'])}


# --- 2. draws, freeze 1 ----------------------------------------------------------------------------------------

def _pick(rng, n, k, p=None):
    k = min(k, n)
    if k <= 0:
        return []
    if p is not None:
        p = np.asarray(p, float)
        p = p / p.sum()
    return sorted(int(i) for i in rng.choice(n, size=k, replace=False, p=p))


def draw(keys, area_of: dict) -> tuple[list, list]:
    """(development, main) section keys, each sorted, by s2.3 with one ``default_rng(10101)`` used in order.

    Uniform choice: ``rng.choice(n, size=k, replace=False)`` over the sorted candidates (also for one item); weighted:
    the same with ``p`` = eligible-section counts normalised. Documents are taken in sorted order for their section
    choices. A step short of candidates draws what it can; the floors then decide."""
    rng = np.random.default_rng(SEED_DRAW)
    by_doc = defaultdict(list)
    for d, s in sorted(keys):
        by_doc[d].append((d, s))
    docs = sorted(by_doc)
    areas = Counter(area_of[d] for d in docs)
    big = sorted((a for a, n in areas.items() if n >= DEV_AREA_MIN_DOCS), key=lambda a: (-areas[a], a))
    dev_docs = []
    for i, a in enumerate(big):
        cands = [d for d in docs if area_of[d] == a]
        dev_docs += [cands[j] for j in _pick(rng, len(cands), 2 if i < DEV_BIG_AREAS else 1)]
    dev_docs = sorted(dev_docs)
    chosen = {d: [by_doc[d][j] for j in _pick(rng, len(by_doc[d]), 1)] for d in dev_docs}
    two = [d for d in dev_docs if len(by_doc[d]) >= 2]
    for j in _pick(rng, len(two), DEV_SECOND, [len(by_doc[d]) for d in two]):
        d = two[j]
        rest = [k for k in by_doc[d] if k not in chosen[d]]
        chosen[d] += [rest[i] for i in _pick(rng, len(rest), 1)]
    dev = sorted(k for v in chosen.values() for k in v)
    main_docs = [d for d in docs if d not in set(dev_docs)]
    got = {d: [by_doc[d][j] for j in _pick(rng, len(by_doc[d]), 1)] for d in main_docs}
    two = [d for d in main_docs if len(by_doc[d]) >= 2]
    for j in _pick(rng, len(two), MAIN_SECTIONS - len(main_docs), [len(by_doc[d]) for d in two]):
        d = two[j]
        rest = [k for k in by_doc[d] if k not in got[d]]
        got[d] += [rest[i] for i in _pick(rng, len(rest), 1)]
    return dev, sorted(k for v in got.values() for k in v)


def reread_draw(main, seed=None) -> list:
    """The 10 MiniMax re-read sections: uniform, ``default_rng(10102)`` (MV-15: ``SEED_REREAD_2``), over the sorted
    main sections (s3.3)."""
    main = sorted(main)
    rng = np.random.default_rng(SEED_REREAD if seed is None else seed)
    return [main[i] for i in _pick(rng, len(main), REREAD_SECTIONS)]


# --- MV-15: fresh sections, the main draw and the plan (record moves_zones_2) --------------------------------------

def spent_sections(mv10_freeze) -> tuple[set, list]:
    """(the distinct sections of MV-10's development, main and re-read draws; its development sections, sorted)."""
    f = json.loads(Path(mv10_freeze).read_text(encoding='utf-8'))
    spent = {tuple(k) for w in ('development', 'main', 'reread') for k in f[w]}
    return spent, sorted(tuple(k) for k in f['development'])


def derive_counts_2(secs: dict, keys, area_of: dict, left_out: dict, spent: set) -> dict:
    """Every count of the MV-15 ``promoted_counts``: the MV-10 eligibility counts re-derived on the sections left
    once the spent ones are excluded, plus the counts before the exclusion and the sections per area."""
    rem = [k for k in keys if k not in spent]
    out = derive_counts(secs, rem, area_of, left_out)
    out.update({'eligible_sections_before_exclusion': len(keys),
                'spent_sections_excluded': len(spent & set(keys)),
                'spent_sections_not_eligible': len(spent - set(keys)),
                'eligible_sections_per_area': dict(Counter(area_of[d] for d, _ in rem))})
    return out


def draw_main_2(rem, area_of: dict) -> list:
    """The MV-15 main draw, sorted: one ``default_rng(SEED_DRAW_2)``; every remaining document gives one section
    drawn uniformly (documents sorted); then ``MAIN_SECTIONS`` minus that many further documents drawn weighted by
    their remaining eligible-section count among those with 2 or more, each giving one more section drawn uniformly
    from its remaining eligible sections (MV-10's main rule; no development barrier)."""
    rng = np.random.default_rng(SEED_DRAW_2)
    by_doc = defaultdict(list)
    for d, s in sorted(rem):
        by_doc[d].append((d, s))
    docs = sorted(by_doc)
    got = {d: [by_doc[d][j] for j in _pick(rng, len(by_doc[d]), 1)] for d in docs}
    two = [d for d in docs if len(by_doc[d]) >= 2]
    for j in _pick(rng, len(two), MAIN_SECTIONS - len(docs), [len(by_doc[d]) for d in two]):
        d = two[j]
        rest = [k for k in by_doc[d] if k not in got[d]]
        got[d] += [rest[i] for i in _pick(rng, len(rest), 1)]
    return sorted(k for v in got.values() for k in v)


def conditions_2(dev, main, rem, area_of: dict) -> list:
    """The MV-15 floors that fail (empty: all hold): main documents, main sections, every area with a remaining
    eligible document drawn, the development draw's size, no main section spent (``rem`` holds only fresh ones)."""
    failed = []
    docs = {d for d, _ in main}
    if len(docs) < FLOOR_MAIN_DOCS_2:
        failed.append(f'main documents {len(docs)} < {FLOOR_MAIN_DOCS_2}')
    if len(main) < FLOOR_MAIN_SECTIONS_2:
        failed.append(f'main sections {len(main)} < {FLOOR_MAIN_SECTIONS_2}')
    missing = sorted({area_of[d] for d, _ in rem} - {area_of[d] for d in docs})
    if missing:
        failed.append(f'main areas missing {missing}')
    if len(dev) != DEV_SECTIONS:
        failed.append(f'development sections {len(dev)} != {DEV_SECTIONS}')
    if set(main) - set(rem):
        failed.append('a main section is not a fresh eligible section')
    return failed


def planned_calls_2(dev_sizes, main_sizes, reread_sizes) -> dict:
    """MV-15 first attempts per stage and reader, in the order they are sent: smoke (one per task), development
    (moves and zones), main moves and zones, the MiniMax re-read (s7 of the MV-13 note; D-044 item 3)."""
    def calls(sizes, p, what):
        lim = LIMITS[p][0 if what == 'moves' else 1]
        return sum(math.ceil((s if what == 'moves' else q) / lim) for s, q in sizes)
    parts = {'smoke': {p: len(SMOKE_TASKS) for p in MODELS},
             'dev_moves': {p: calls(dev_sizes, p, 'moves') for p in MODELS},
             'dev_zones': {p: calls(dev_sizes, p, 'zones') for p in MODELS},
             'main_moves': {p: calls(main_sizes, p, 'moves') for p in MODELS},
             'main_zones': {p: calls(main_sizes, p, 'zones') for p in MODELS},
             'reread': {'minimax': calls(reread_sizes, 'minimax', 'moves') + calls(reread_sizes, 'minimax', 'zones'),
                        'deepseek': 0}}
    parts['total'] = sum(v for part in parts.values() for v in part.values())
    return parts


def fold_of_documents(docs) -> dict:
    """Documents sorted, shuffled by ``default_rng(10104)``, dealt round-robin into 5 folds (s4.3)."""
    names = np.array(sorted(set(docs)), dtype=object)
    np.random.default_rng(SEED_FOLD).shuffle(names)
    return {str(d): i % FOLDS for i, d in enumerate(names)}


def chunks(n: int, size: int) -> list:
    """Consecutive (start, end) chunks of at most ``size`` (the last part-filled)."""
    return [(i, min(i + size, n)) for i in range(0, n, size)]


def planned_calls(dev_sizes, main_sizes, reread_sizes) -> dict:
    """First attempts per part and reader from (sentences, paragraphs) per section (s7)."""
    def calls(sizes, p, what):
        lim = LIMITS[p][0 if what == 'moves' else 1]
        return sum(math.ceil((s if what == 'moves' else q) / lim) for s, q in sizes)
    parts = {'dev_zones': {p: calls(dev_sizes, p, 'zones') for p in MODELS},
             'main_moves': {p: calls(main_sizes, p, 'moves') for p in MODELS},
             'main_zones': {p: calls(main_sizes, p, 'zones') for p in MODELS},
             'reread': {'minimax': calls(reread_sizes, 'minimax', 'moves') + calls(reread_sizes, 'minimax', 'zones'),
                        'deepseek': 0},
             'smoke_and_probe': {p: SMOKE_AND_PROBE // 2 for p in MODELS}}
    parts['total'] = sum(v for part in parts.values() for v in part.values())
    return parts


def check_plan(planned: int, limit=PLAN_LIMIT):
    if planned > limit:
        raise SystemExit(f'stopped: {planned} planned first attempts exceed {limit}; no call')


# --- 3. what the readers see, prompts, replies, the cap ----------------------------------------------------------

SECTION_CONTEXT = ('You read one section of a document of one of many kinds: its heading and its full text in reading '
                   'order, with paragraph breaks. Unnumbered text is context only.')
# s3.1: MV-09's part-3 label prompt with its one stated change, the context sentence; no other wording changes.
PROMPT_MOVE = mi.PROMPT_CHECK.replace(mi._CONTEXT, SECTION_CONTEXT)

PROMPT_OPEN_ZONE = SECTION_CONTEXT + '''

For each numbered paragraph, say in one short phrase (at most 12 words) why the paragraph exists: what it is there \
to do for the reader at that point of the section. Describe its role, not its topic, and not whether it is true or \
certain.

Reply with one line per paragraph, in the form "<number>: <phrase>", and nothing else.

{items}'''

PROMPT_ZONE = SECTION_CONTEXT + '''

Assign each numbered paragraph exactly one zone from the list below: the role the paragraph plays for the reader at \
that point of the section. Follow the decision procedure when more than one zone seems to fit.

{zones}

Reply with one line per paragraph, in the form "<number>: <zone name>", using only the zone names above, and \
nothing else.

{items}'''


def paragraph_pieces(text: str, frame_texts) -> list:
    """Split one source paragraph into ('context', text) and ('frame', i) pieces in reading order.

    Matching as MV-11 (``norm``, in order from the end of the previous match). A frame sentence not found in the
    paragraph (one crossing a paragraph break) is appended at the end, so every frame sentence is shown once."""
    para, at, out, missing = norm(text), 0, [], []
    for i, ft in enumerate(frame_texts):
        want = norm(ft)
        k = para.find(want, at) if want else -1
        if k < 0:
            missing.append(i)
            continue
        if para[at:k].strip():
            out.append(('context', para[at:k].strip()))
        out.append(('frame', i))
        at = k + len(want)
    if para[at:].strip():
        out.append(('context', para[at:].strip()))
    return out + [('frame', i) for i in missing]


def render_section(view: dict, task: str, chunk: tuple, dot=False) -> str:
    """The section as a reader sees it (s3.1). ``view``: heading, paragraphs [{text, frame: [texts]}] (zoned and
    context paragraphs in reading order; a paragraph with no frame text is context). ``task`` 'moves' numbers the
    frame sentences of ``chunk`` (section-wide sentence positions [start, end)) as 1..k; 'zones' numbers the zoned
    paragraphs of ``chunk`` (zoned-paragraph positions). Everything else is shown unnumbered as context. Items are
    shown as ``[n]`` (MV-10) or, with ``dot`` (MV-15, MV-09's display), as ``n.``."""
    mark = (lambda n: f'{n}. ') if dot else (lambda n: f'[{n}] ')
    lines = [f'Heading: {" ".join(str(view.get("heading") or "(none)").split())}', '']
    s_pos = z_pos = 0
    for para in view['paragraphs']:
        texts = para['frame']
        zoned = bool(texts)
        bits = []
        for kind, x in paragraph_pieces(para['text'], texts):
            if kind == 'context':
                bits.append(x)
                continue
            pos = s_pos + x
            label = task == 'moves' and chunk[0] <= pos < chunk[1]
            bits.append(f'{mark(pos - chunk[0] + 1)}{norm(texts[x])}' if label else norm(texts[x]))
        s_pos += len(texts)
        head = ''
        if zoned and task == 'zones' and chunk[0] <= z_pos < chunk[1]:
            head = mark(z_pos - chunk[0] + 1)
        z_pos += zoned
        lines += [head + ' '.join(bits), '']
    return '\n'.join(lines).rstrip() + '\n'


def section_prompt(template, view, task, chunk, labels_text=None, dot=False) -> str:
    text = template.replace('{inventory}', labels_text or '') if '{inventory}' in template else template
    text = text.replace('{zones}', labels_text or '') if '{zones}' in text else text
    return text.replace('{items}', render_section(view, task, chunk, dot))


def parse_labels(reply: str, n: int, names) -> list:
    """Labels 1..n from the frozen list (``other`` always allowed); an unknown, missing or doubled answer is None."""
    return mi.parse_moves(reply, n, names)


def parse_phrases(reply: str, n: int) -> list:
    return mi.parse_phrases(reply, n)


class CallCounter:
    """Every attempt counts towards the cap, failed attempts included (s7). Thread-safe."""

    def __init__(self, cap=CAP, used=0):
        self.cap, self.used, self.capped, self._lock = cap, used, False, threading.Lock()

    def take(self) -> bool:
        with self._lock:
            if self.used >= self.cap:
                self.capped = True
                return False
            self.used += 1
            return True


def call_with_retries(model, prompt: str, parse, n: int, counter: CallCounter, attempts=ATTEMPTS, log=None,
                      sleep=time.sleep, first=1, info=None):
    """One job: attempts ``first`` to ``attempts``; a malformed reply or any off-list label is a failed attempt.

    An error line also carries ``model.last_failure_meta`` (the client's whitelisted dict), read right after this
    call from this call object; ``info`` (a dict, optional) gets ``retryable`` False after a non-retryable error.

    Returns (labels, attempts made). After ``attempts`` failed attempts every label of the job is unanswered (None),
    including any that parsed in the last reply (rules.readers: a malformed reply is a failed attempt; s6.1); a
    transport failure or the cap leaves all unanswered."""
    from experiments.trial_provider import TrialProviderError
    log = log or (lambda rec: None)
    got = [None] * n
    for a in range(first, attempts + 1):
        if not counter.take():
            log({'event': 'capped', 'attempt': a})
            return [None] * n, a - 1
        log({'event': 'sent', 'attempt': a, 'at': _now()})
        try:
            reply = model(prompt)
        except TrialProviderError as exc:
            log({'event': 'error', 'attempt': a, 'error': str(exc),
                 'failure_meta': getattr(model, 'last_failure_meta', None)})
            if not getattr(exc, 'retryable', True):
                if info is not None:
                    info['retryable'] = False
                return [None] * n, a
            sleep(BACKOFF * a)
            continue
        got = parse(reply, n)
        ok = all(g is not None for g in got)
        log({'event': 'reply' if ok else 'failed', 'attempt': a, 'reply': reply, 'labels': got, 'at': _now()})
        if ok:
            return got, a
    return [None] * n, attempts


# --- 4. freeze 2 ----------------------------------------------------------------------------------------------------

def validate_zone_file(z: dict) -> list:
    """Zone names; raises SystemExit unless at most 6 zones plus ``other``, each with name, definition and "not"
    line, an ``other`` definition and a nonempty ordered decision procedure (s3.2)."""
    zones = z.get('zones') if isinstance(z, dict) else None
    if not isinstance(zones, list) or not 1 <= len(zones) <= MAX_ZONES:
        raise SystemExit(f'refused: the zone file needs 1 to {MAX_ZONES} zones besides other')
    names = []
    for e in zones:
        if not isinstance(e, dict) or not all(isinstance(e.get(f), str) and e[f].strip()
                                              for f in ('name', 'definition', 'not')):
            raise SystemExit('refused: every zone needs a name, a definition and a "not" line')
        if mi._norm(e['name']) == OTHER or mi._norm(e['name']) in {mi._norm(n) for n in names}:
            raise SystemExit(f'refused: zone name "{e["name"]}" is other or repeated')
        names.append(e['name'])
    if not (isinstance(z.get('other'), str) and z['other'].strip()):
        raise SystemExit('refused: the zone file needs a definition of other')
    proc = z.get('procedure')
    if not isinstance(proc, list) or not proc or not all(isinstance(q, str) and q.strip() for q in proc):
        raise SystemExit('refused: the zone file needs an ordered decision procedure')
    return names


def render_zones(z: dict) -> str:
    lines = ['Zones (zone name: definition; what it is not):']
    lines += [f'- {e["name"]}: {e["definition"]} Not: {e["not"]}' for e in z['zones']]
    lines.append(f'- {OTHER}: {z["other"]}')
    lines.append('Decision procedure (ask in order; take the first zone whose question is answered yes):')
    lines += [f'{i}. {q}' for i, q in enumerate(z['procedure'], 1)]
    return '\n'.join(lines)


def freeze_zones(out, zone_path, name='zones_freeze.json') -> dict:
    """Write the zone file's sha256 and the filled zone-assignment prompt; once only."""
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json')
    if (out / name).exists():
        raise SystemExit(f'refused: {name} exists; the zone list is frozen once')
    z = json.loads(Path(zone_path).read_text(encoding='utf-8'))
    names = validate_zone_file(z)
    rendered = render_zones(z)
    rec = {'zone_file': str(zone_path), 'zone_sha256': ec.sha256(zone_path), 'zones': names,
           'prompt_zone': PROMPT_ZONE.replace('{zones}', rendered), 'rendered': rendered,
           'freeze_sha256': ec.sha256(out / 'freeze.json'), 'at': _now()}
    _write(out, name, rec)
    return rec


def require_zones_freeze(out, name='zones_freeze.json') -> tuple[dict, dict]:
    """(freeze record, zone file); refuses any main-draw call before freeze 2 or when the zone file changed."""
    path = Path(out) / name
    if not path.exists():
        raise SystemExit(f'refused: no {name}; no main-draw call before the zone freeze')
    rec = json.loads(path.read_text(encoding='utf-8'))
    zp = Path(rec['zone_file'])
    if not zp.exists() or ec.sha256(zp) != rec['zone_sha256']:
        raise SystemExit('refused: the zone file differs from its freeze')
    return rec, json.loads(zp.read_text(encoding='utf-8'))


# --- 5. readings ----------------------------------------------------------------------------------------------------

def k0(x) -> float:
    """A kappa that cannot be computed counts as 0 (s6.1)."""
    return 0.0 if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def resample_counts(n_docs: int, draws=DRAWS, seed=SEED_BOOT) -> np.ndarray:
    """(draws x n_docs) multiplicity of each document in each resample; documents dense over the main draw."""
    D = es.document_draws(n_docs, draws, seed)
    return np.stack([np.bincount(d, minlength=n_docs) for d in D]).astype(float)


def kappa_with_ci(a, b, doc, C) -> dict:
    """Cohen kappa (0 when not computable) and its interval; ``doc`` dense indices into the columns of ``C``."""
    doc = np.asarray(doc, int)
    vals = np.array([k0(mi.kappa(a, b, C[r, doc])) for r in range(len(C))]) if len(a) else np.zeros(len(C))
    point = k0(mi.kappa(a, b)) if len(a) else 0.0
    return {'kappa': point, 'ci': list(es.interval(vals)), 'n': len(a), '_draws': vals}


def agreement(a, b, doc, labels, C) -> dict:
    """Overall and one-against-rest kappas, each reader's share per label, intervals by document resamples."""
    out = kappa_with_ci(a, b, doc, C)
    out['per_label'], out['share_a'], out['share_b'] = {}, {}, {}
    A, B = np.asarray(a, object), np.asarray(b, object)
    for m in labels:
        r = kappa_with_ci([x == m for x in a], [x == m for x in b], doc, C)
        out['per_label'][m] = {'kappa': r['kappa'], 'ci': r['ci']}
        out['share_a'][m] = float((A == m).mean()) if len(a) else 0.0
        out['share_b'][m] = float((B == m).mean()) if len(b) else 0.0
    return out


def diff_ci(x: dict, y: dict) -> dict:
    """Point and interval of x minus y, taken within each resample (both from kappa_with_ci on the same C)."""
    d = x['_draws'] - y['_draws']
    return {'point': x['kappa'] - y['kappa'], 'ci': list(es.interval(d))}


def strip(o):
    """Drop resample arrays before writing results."""
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith('_')}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def ami(a, b) -> float:
    """Adjusted mutual information (arithmetic normalisation, expected MI under the permutation model)."""
    _, ai = np.unique(np.asarray(a, object).astype(str), return_inverse=True)
    _, bi = np.unique(np.asarray(b, object).astype(str), return_inverse=True)
    n = len(ai)
    if n == 0:
        return 0.0
    T = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(T, (ai, bi), 1)
    r, c = T.sum(1), T.sum(0)

    def h(x):
        p = x[x > 0] / n
        return float(-(p * np.log(p)).sum())

    nz = T > 0
    mi_ = float((T[nz] / n * np.log(n * T[nz] / np.outer(r, c)[nz])).sum())
    emi = 0.0
    lg = math.lgamma
    for x in r:
        for y in c:
            for k in range(max(1, int(x + y - n)), int(min(x, y)) + 1):
                logp = (lg(x + 1) + lg(y + 1) + lg(n - x + 1) + lg(n - y + 1) - lg(n + 1) - lg(k + 1)
                        - lg(x - k + 1) - lg(y - k + 1) - lg(n - x - y + k + 1))
                emi += k / n * math.log(n * k / (x * y)) * math.exp(logp)
    hu, hv = h(r), h(c)
    den = (hu + hv) / 2 - emi
    if abs(den) < 1e-12:
        return 0.0 if abs(mi_ - emi) < 1e-12 else 1.0
    return float((mi_ - emi) / den)


def _fallback(y, i, order):
    """Most frequent agreed label among all other items, ties to the label first in the frozen list."""
    cnt = Counter(y[:i] + y[i + 1:])
    if not cnt:
        return order[0]
    top = max(cnt.values())
    return next(m for m in order if cnt.get(m) == top)


def loo_majority(y, unit, order) -> list:
    """Leave-one-out majority of the item's own unit (s5.2); a tie or no other item falls back to ``_fallback``."""
    y, unit = list(y), list(unit)
    by = defaultdict(list)
    for i, u in enumerate(unit):
        by[u].append(i)
    out = []
    for i, u in enumerate(unit):
        cnt = Counter(y[j] for j in by[u] if j != i)
        best = cnt.most_common(2)
        if not best or (len(best) > 1 and best[0][1] == best[1][1]):
            out.append(_fallback(y, i, order))
        else:
            out.append(best[0][0])
    return out


def insample_majority(y, unit, order) -> list:
    """The unit's most frequent agreed label, the item included (the upper bound; ties to the frozen list order)."""
    y, unit = list(y), list(unit)
    cnt = defaultdict(Counter)
    for lab, u in zip(y, unit):
        cnt[u][lab] += 1
    pick = {u: next(m for m in order if c.get(m) == max(c.values())) for u, c in cnt.items()}
    return [pick[u] for u in unit]


def one_hot(columns) -> np.ndarray:
    """Columns of categorical values to one indicator matrix (the rival's bins entering jointly)."""
    parts = []
    for col in columns:
        vals, inv = np.unique(np.asarray(col, object).astype(str), return_inverse=True)
        parts.append(np.eye(len(vals))[inv])
    return np.hstack(parts) if parts else np.zeros((0, 0))


def fold_predict(X, y, doc, fold_of: dict, order, extra=None) -> list:
    """Each item predicted by the multinomial logistic regression (``placement_recovery._fit_softmax``, L2 0.01, 400
    steps, standardised per fold) trained without its document's fold. ``extra`` (X, y, doc): training-only rows,
    left out of a fold whose test set holds their document."""
    X = np.asarray(X, float)
    idx = {m: i for i, m in enumerate(order)}
    yi = np.array([idx[m] for m in y], int)
    f = np.array([fold_of[str(d)] for d in doc])
    if extra is not None and len(extra[1]):
        EX, ey, ed = np.asarray(extra[0], float), np.array([idx[m] for m in extra[1]], int), list(extra[2])
    else:
        EX, ey, ed = np.zeros((0, X.shape[1])), np.zeros(0, int), []
    pred = np.empty(len(y), int)
    for k in range(FOLDS):
        te = f == k
        if not te.any():
            continue
        test_docs = {str(d) for d, t in zip(doc, te) if t}
        ek = np.array([str(d) not in test_docs for d in ed], bool)
        Xt = np.vstack([X[~te], EX[ek]]) if len(ek) else X[~te]
        yt = np.concatenate([yi[~te], ey[ek]]) if len(ek) else yi[~te]
        if len(yt) == 0:
            pred[te] = 0
            continue
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
        W, b = pr._fit_softmax((Xt - mu) / sd, yt, classes=len(order))
        pred[te] = np.argmax(((X[te] - mu) / sd) @ W + b, axis=1)
    return [order[i] for i in pred]


def quantile_bins(x, q=5) -> list:
    """Quintile bin of each value over the given items (0..q-1)."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return []
    edges = np.quantile(x, np.linspace(0, 1, q + 1)[1:-1])
    return np.searchsorted(edges, x, side='right').tolist()


def ordinal_bin(i: int, n: int, k: int) -> int:
    """Position ``i`` of ``n`` as a k-th part (fifths for sentences, thirds for paragraphs)."""
    return min(int(i * k / max(n, 1)), k - 1)


def paragraph_length_bin(frame_sentences: int) -> str:
    return '1' if frame_sentences <= 1 else '2' if frame_sentences == 2 else '3-4' if frame_sentences <= 4 else '5+'


def only_headings(section_of, agreed, kz: float, heading_kappa: float) -> dict:
    """s5.3 on agreed items: (a) under 25 % of sections with 2+ agreed items take 2+ values (or no such section);
    (b) heading leave-one-out kappa at least Kz minus 0.05 (point estimates)."""
    vals = defaultdict(list)
    for s, z in zip(section_of, agreed):
        vals[s].append(z)
    counted = [v for v in vals.values() if len(v) >= 2]
    share = (sum(len(set(v)) >= 2 for v in counted) / len(counted)) if counted else None
    a = share is None or share < HEADING_VARY_SHARE
    b = heading_kappa >= kz - HEADING_MARGIN
    return {'holds': bool(a or b), 'a': bool(a), 'b': bool(b), 'varying_share': share,
            'sections_counted': len(counted)}


def unanswered_share(labels) -> float:
    labels = list(labels)
    return sum(x is None for x in labels) / len(labels) if labels else 0.0


def reread_reading(first, second, other, doc, labels, C) -> dict:
    """MiniMax re-read on the re-read items of one level: re-read kappa (both MiniMax readings answered), the
    cross-model kappa on the same items, "not readable" (under half answered in both), "unsteady" (s6.1)."""
    n = len(first)
    both = [i for i in range(n) if first[i] is not None and second[i] is not None]
    cross = [i for i in range(n) if first[i] is not None and other[i] is not None]
    rr = agreement([first[i] for i in both], [second[i] for i in both], [doc[i] for i in both], labels, C)
    cr = agreement([first[i] for i in cross], [other[i] for i in cross], [doc[i] for i in cross], labels, C)
    readable = n > 0 and len(both) >= REREAD_READABLE * n
    unsteady = (not readable) or rr['ci'][1] < cr['kappa']
    return {'items': n, 'both_minimax': len(both), 'readable': readable, 'reread': rr, 'cross': cr,
            'unsteady': bool(unsteady)}


def rival_kappas(y, doc, C, preds: dict, extra_bounds: dict) -> dict:
    """Kappa of each rival's prediction against the agreed label, with resample draws for differences."""
    out = {name: kappa_with_ci(list(p), list(y), doc, C) for name, p in preds.items()}
    for name, p in extra_bounds.items():
        out[name] = kappa_with_ci(list(p), list(y), doc, C)
    return out


def level_readings(items: dict, labels, C, fold_of: dict, rivals: dict, probe_X=None, probe_extra=None,
                   level='zones') -> dict:
    """Readings of one level (zones or moves) on the main draw.

    ``items``: lists aligned per item: ``a``, ``b`` (reader labels or None), ``doc`` (dense index into ``C``),
    ``doc_id``, ``section``. ``rivals``: {name: list of feature columns aligned with items} for the logistic
    rivals (position, area, length, ep52); heading and document are the leave-one-out majorities. ``probe_X``:
    probe features aligned with items (or None)."""
    a, b = items['a'], items['b']
    n = len(a)
    both = [i for i in range(n) if a[i] is not None and b[i] is not None]
    agree = [i for i in both if a[i] == b[i]]
    pick = (lambda xs, ix: [xs[i] for i in ix])
    main = agreement(pick(a, both), pick(b, both), pick(items['doc'], both), labels, C)
    y = pick(a, agree)
    ad, aid, asec = pick(items['doc'], agree), pick(items['doc_id'], agree), pick(items['section'], agree)
    preds = {}
    order = list(labels)
    for name, cols in rivals.items():
        X = one_hot([pick(c, agree) for c in cols])
        preds[name] = fold_predict(X, y, aid, fold_of, order) if len(y) else []
    preds['heading'] = loo_majority(y, asec, order)
    preds['document'] = loo_majority(y, aid, order)
    bounds = {'heading_insample': insample_majority(y, asec, order),
              'document_insample': insample_majority(y, aid, order)}
    rk = rival_kappas(y, ad, C, preds, bounds)
    beyond = {}
    for name in preds:
        d = diff_ci(main, rk[name])
        beyond[name] = {**d, 'beaten': bool(d['point'] > 0 and d['ci'][0] > 0)}
    amis = {name: ami(y, cols[0] if len(cols) == 1 else ['|'.join(map(str, t)) for t in zip(*cols)])
            for name, cols in ((k, [pick(c, agree) for c in v]) for k, v in rivals.items())}
    amis['heading'], amis['document'] = ami(y, asec), ami(y, aid)
    res = {'answered': {'minimax': n - sum(x is None for x in a), 'deepseek': n - sum(x is None for x in b)},
           'unanswered_share': {'minimax': unanswered_share(a), 'deepseek': unanswered_share(b)},
           'items': n, 'both_answered': len(both), 'agreed': len(agree), 'readers': main,
           'rivals': {k: {'kappa': v['kappa'], 'ci': v['ci']} for k, v in rk.items()},
           'reader_beyond_rival': beyond, 'ami': amis,
           'rivals_not_beaten': [k for k, v in beyond.items() if not v['beaten']],
           '_heading': rk['heading']}
    if probe_X is not None and len(y):
        Xp = np.asarray(probe_X, float)[agree]
        pp = fold_predict(Xp, y, aid, fold_of, order, extra=probe_extra)
        pk = kappa_with_ci(pp, y, ad, C)
        all_pred = dict(zip(agree, pp))
        per_reader = {}
        for r, lab in (('minimax', a), ('deepseek', b)):
            ix = [i for i in agree if lab[i] is not None]
            per_reader[r] = k0(mi.kappa([all_pred[i] for i in ix], [lab[i] for i in ix])) if ix else 0.0
        best = max(preds, key=lambda k: rk[k]['kappa'])
        gaps_ = {k: diff_ci(pk, rk[k]) for k in preds}
        res['probe'] = {'kappa': pk['kappa'], 'ci': pk['ci'], 'per_reader': per_reader, 'best_rival': best,
                        'minus_best_rival': gaps_[best],
                        'line': probe_line(pk['ci'][0], all(g['point'] > 0 and g['ci'][0] > 0 for g in gaps_.values()),
                                         level)}
    return res


def probe_line(lo: float, beyond_every_rival: bool, level: str) -> str:
    """rules.readings.probe: 'probe recovers zones' / 'probe recovers moves' (beyond every rival), 'probe partial'
    (above chance only) or 'probe does not recover'; reported beside the verdict, never changes it."""
    if level not in ('zones', 'moves'):
        raise ValueError(f'unknown level {level}')
    if lo > 0 and beyond_every_rival:
        return f'probe recovers {level}'
    return 'probe partial' if lo > 0 else 'probe does not recover'


# --- 6. the ordered reading rule ------------------------------------------------------------------------------------

def reading_rule(f: dict) -> dict:
    """s6.2, the first matching step is the verdict; steps 2 and 3 together. ``f`` keys:
    ``unanswered_max`` (largest share unanswered of any reader at either level), ``zones_unsteady``,
    ``moves_unsteady``, ``kz``, ``kz_lo``, ``km``, ``km_lo``, ``only_headings`` (bool), ``zone_rivals_not_beaten``,
    ``move_rivals_not_beaten`` (lists of rival names). Returns {verdict, parts, line}."""
    parts = []
    if f['unanswered_max'] > UNANSWERED_MAX or f['zones_unsteady']:
        if f['unanswered_max'] > UNANSWERED_MAX:
            parts.append('more than 10 % unanswered')
        if f['zones_unsteady']:
            parts.append('zones unsteady')
        return {'verdict': 'instrument unsteady', 'parts': parts, 'line': 'instrument unsteady: ' + '; '.join(parts)}
    killed, headings = f['kz'] < KILL, bool(f['only_headings'])
    if killed or headings:
        if killed:
            parts.append('zones killed')
        if headings:
            parts.append('zones are only headings')
        if f['moves_unsteady']:
            parts.append('moves unsteady')
        return {'verdict': 'FAIL', 'parts': parts, 'line': 'FAIL: ' + '; '.join(parts)}
    if f['kz'] < KZ_PASS:
        parts.append('Kz under 0.60')
    if f['kz_lo'] < LO_PASS:
        parts.append('Kz low end under 0.40')
    if f['km'] < KM_PASS:
        parts.append('Km under 0.55')
    if f['km_lo'] < LO_PASS:
        parts.append('Km low end under 0.40')
    zr, mr = list(f['zone_rivals_not_beaten']), list(f['move_rivals_not_beaten'])
    if 'heading' in zr:
        parts.append('heading not excluded')
    if [r for r in zr if r != 'heading']:
        parts.append('zone rivals not beaten: ' + ', '.join(r for r in zr if r != 'heading'))
    if mr:
        parts.append('move rivals not beaten: ' + ', '.join(mr))
    if f['moves_unsteady']:
        parts.append('moves unsteady')
    if not parts:
        return {'verdict': 'PASS', 'parts': [], 'line': 'PASS'}
    line = 'WEAK: moves do not hold on whole sections' if f['km'] < KM_HOLD else 'WEAK'
    return {'verdict': 'WEAK', 'parts': parts, 'line': line + ' (' + '; '.join(parts) + ')'}


# --- 7. the one repair ----------------------------------------------------------------------------------------------

def repair_trigger(verdict: str, per_zone_kappa: dict, share_a: dict, share_b: dict, zones) -> dict:
    """s6.4 trigger on the first reading: {low_share: [...], low_kappa: [...]} in list order; empty unless the
    verdict is neither FAIL nor instrument unsteady."""
    if verdict in ('FAIL', 'instrument unsteady'):
        return {'low_share': [], 'low_kappa': []}
    low_share = [z for z in zones if share_a.get(z, 0) < REPAIR_SHARE and share_b.get(z, 0) < REPAIR_SHARE]
    low_kappa = [z for z in zones if z not in low_share and k0(per_zone_kappa.get(z)) < REPAIR_KAPPA]
    return {'low_share': low_share, 'low_kappa': low_kappa}


def confusions(a, b, zones) -> dict:
    """{(z, w): paragraphs where one reader gave z and the other w}, both answered, on the first reading, z != w."""
    out = Counter()
    for x, y in zip(a, b):
        if x is None or y is None or x == y:
            continue
        out[(x, y)] += 1
        out[(y, x)] += 1
    return out


def repair_plan(zones, trigger: dict, conf: dict, share: dict) -> dict:
    """Mandatory merge map, no free choice (s6.4 and promotion item N2). Low-share zones fold into ``other``; then
    each low-kappa zone in list order merges into the non-``other`` zone it is most confused with (counts from the
    first reading, before any merge; ties to the zone first in the list); a zone confused with no non-``other`` zone
    folds into ``other``. A merged group keeps the name of the member with the larger share (``share``: the two
    readers' shares summed; ties to the list order). Returns {zone: final name or 'other'} for every zone."""
    group = {z: z for z in zones}  # zone -> representative

    def find(z):
        while group[z] != z:
            z = group[z]
        return z

    gshare = {z: share.get(z, 0.0) for z in zones}
    for z in trigger['low_share']:
        group[z] = OTHER
        group.setdefault(OTHER, OTHER)
    for z in trigger['low_kappa']:
        if find(z) == OTHER:
            continue
        cands = [(conf.get((z, w), 0), -zones.index(w), w) for w in zones if w != z and find(w) != OTHER
                 and find(w) != find(z)]
        cands = [c for c in cands if c[0] > 0]
        if not cands:
            group[find(z)] = OTHER
            group.setdefault(OTHER, OTHER)
            continue
        w = max(cands)[2]
        rz, rw = find(z), find(w)
        keep, drop = (rz, rw) if (gshare[rz], -zones.index(rz)) > (gshare[rw], -zones.index(rw)) else (rw, rz)
        group[drop] = keep
        gshare[keep] += gshare[drop]
    return {z: find(z) for z in zones}


def repaired_zone_file(z: dict, plan: dict) -> dict:
    """The refrozen list: merged zones carry both definitions; folded zones are gone; procedure unchanged."""
    keep = []
    for e in z['zones']:
        if plan[e['name']] != e['name']:
            continue
        members = [m for m in z['zones'] if plan[m['name']] == e['name']]
        if len(members) == 1:
            keep.append(dict(e))
        else:
            keep.append({'name': e['name'], 'definition': ' Or: '.join(m['definition'] for m in members),
                         'not': ' '.join(m['not'] for m in members),
                         'merged': [m['name'] for m in members]})
    folded = [n for n, t in plan.items() if t == OTHER]
    return {'zones': keep, 'other': z['other'], 'procedure': list(z['procedure']),
            'repair': {'plan': plan, 'folded_into_other': folded}}


def cap_repaired(verdict: str) -> str:
    """The repaired reading reads at most WEAK; the first reading's verdict stands."""
    return 'WEAK' if verdict == 'PASS' else verdict


# --- 8. hand-off -----------------------------------------------------------------------------------------------------

def doc_key(doc_id: str) -> str:
    return hashlib.sha256(doc_id.encode('utf-8')).hexdigest()


def hashed_section_key(doc_id: str, section_key: str) -> str:
    return hashlib.sha256(f'{doc_id}\n{section_key}'.encode('utf-8')).hexdigest()


def agreed_labels(a, b) -> list:
    """None when a reader did not answer, ``"disagree"`` when they differ, else the label."""
    return [None if x is None or y is None else x if x == y else 'disagree' for x, y in zip(a, b)]


def sequence_line(section: dict, area: str, moves: dict, zones: dict, zones_repaired=None) -> dict:
    """One line of ``sequences.jsonl`` (s8). ``moves``/``zones``: {'minimax': [...], 'deepseek': [...]}."""
    line = {'doc_key': doc_key(section['doc_id']),
            'section_key': hashed_section_key(section['doc_id'], section['section_key']), 'area': area,
            'paragraph_sizes': [section['frame_size'][p] for p in section['paragraphs']], 'gaps': gaps(section)}
    for r in MODELS:
        line[r] = {'moves': list(moves[r]), 'zones': list(zones[r])}
    line['agreed'] = {'moves': agreed_labels(moves['minimax'], moves['deepseek']),
                      'zones': agreed_labels(zones['minimax'], zones['deepseek'])}
    if zones_repaired is not None:
        line['zones_repaired'] = {r: list(zones_repaired[r]) for r in MODELS}
        line['zones_repaired']['agreed'] = agreed_labels(zones_repaired['minimax'], zones_repaired['deepseek'])
    return line


def write_sequences(out, header: dict, lines, key_map) -> str:
    """Header line then one line per section; the plain keys go to a private map beside it. Returns the sha256."""
    out = Path(out)
    path = out / 'sequences.jsonl'
    with path.open('w', encoding='utf-8') as fh:
        fh.write(json.dumps({'header': header}, ensure_ascii=False) + '\n')
        for line in lines:
            fh.write(json.dumps(line, ensure_ascii=False) + '\n')
    (out / 'sequences-keys.private.json').write_text(json.dumps(key_map, indent=1), encoding='utf-8')
    return ec.sha256(path)


# --- data and stages --------------------------------------------------------------------------------------------------

def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def _write(out, name, obj):
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding='utf-8')


def _load(out, name):
    return json.loads((Path(out) / name).read_text(encoding='utf-8'))


def areas_of(frame) -> dict:
    """doc_id -> area, streamed from the frame."""
    out = {}
    for r in ec.read_jsonl(frame):
        out.setdefault(r['doc_id'], r['area'])
    return out


def mv09_excluded(mv09_freeze) -> set:
    f = json.loads(Path(mv09_freeze).read_text(encoding='utf-8'))
    return {i for k in ('1', '2', '3') for i in f['draws'][k]}


def population(paths: dict) -> tuple[dict, list, dict, dict]:
    """(sections, eligible keys, area per document, membership left-out counts)."""
    m = read_membership(paths['membership'])
    secs = sections_of(m, mv09_excluded(paths['mv09_freeze']))
    return secs, eligible(secs), areas_of(paths['frame.jsonl']), {'rows': m.rows, 'unmapped': dict(m.unmapped)}


CODE = ('moves_zones.py', 'moves_inventory.py', 'placement_recovery.py', 'membership.py', 'epistemic_stats.py',
        'trial_provider.py', 'annotation_sample.py', 'moves_paragraphs.py', 'preregistration.py', 'probe_gate_run.py',
        'epistemic_support.py', 'epistemic_anchor.py', 'epistemic_probe_vs_direction.py', 'epistemic_dims.py')


def _code_hashes() -> dict:
    """sha256 of this harness, the modules it names and every experiments module loaded in this process."""
    files = {HERE / f for f in CODE}
    files |= {Path(m.__file__).resolve() for n, m in list(sys.modules.items())
              if n.startswith('experiments.') and getattr(m, '__file__', None)
              and Path(m.__file__).resolve().parent == HERE}
    return {str(p.relative_to(REPO)): ec.sha256(p) for p in sorted(files)}


def record_path(record_root=None, gate=GATE) -> Path:
    return Path(record_root or HERE / 'preregistration') / f'{gate}.json'


def freeze(root, out, record_root=None, write=True) -> dict:
    """MV-10 freeze 1 (s2, s10 item 2): checks, draws, plan. The MV-10 record is closed: ``write=False`` only
    (counts, nothing written); writing refuses (MV-15)."""
    if write:
        guard(out, GATE)
    record = load_record(record_root)
    out = Path(out)
    if write and (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; one freeze only')
    record_spec(record, root)
    pinned = check_pinned(record, root)
    paths = pinned['inputs']
    promoted = promoted_counts(record)
    secs, keys, area_of, left_out = population(paths)
    derived = derive_counts(secs, keys, area_of, left_out)
    compared = check_counts(derived, promoted)
    mv09_ref = mv09_reference(record, paths['mv09_results'])
    draw2 = len(draw2_agreed(record, paths['mv09_labels'], paths['mv09_freeze'])[0])
    dev, main = draw(keys, area_of)
    failed = conditions(dev, main, area_of)
    if failed:
        raise SystemExit('stopped: ' + '; '.join(failed) + '; no call, no redraw')
    rr = reread_draw(main)
    size = (lambda k: (len(secs[k]['sentences']), len(secs[k]['paragraphs'])))
    plan = planned_calls([size(k) for k in dev], [size(k) for k in main], [size(k) for k in rr])
    check_plan(plan['total'])
    rec = {'row': 'MV-10', 'record_sha256': ec.sha256(record_path(record_root)),
           'harness_sha256': ec.sha256(Path(__file__).resolve()),
           'eligible': derived, 'eligibility_check': compared, 'mv09_reference': mv09_ref,
           'draw2_agreed': draw2, 'membership_left_out': left_out,
           'development': [list(k) for k in dev], 'main': [list(k) for k in main], 'reread': [list(k) for k in rr],
           'summary': {w: {'sections': len(ks), 'documents': len({d for d, _ in ks}),
                           'areas': dict(Counter(area_of[d] for d in {d for d, _ in ks})),
                           'sentences': sum(len(secs[k]['sentences']) for k in ks),
                           'paragraphs': sum(len(secs[k]['paragraphs']) for k in ks),
                           'wholeness': wholeness(secs, ks)}
                       for w, ks in (('development', dev), ('main', main), ('reread', rr))},
           'folds': fold_of_documents(d for d, _ in main),
           'seeds': {'draws': SEED_DRAW, 'reread': SEED_REREAD, 'bootstrap': SEED_BOOT, 'folds': SEED_FOLD},
           'readers': {p: {'settings': SETTINGS[p], 'sentences_per_call': LIMITS[p][0],
                           'paragraphs_per_call': LIMITS[p][1]} for p in MODELS},
           'prompts': {'move': PROMPT_MOVE, 'open_zone': PROMPT_OPEN_ZONE, 'zone': PROMPT_ZONE},
           'prompt_sha256': {k: hashlib.sha256(v.encode()).hexdigest() for k, v in
                             (('move', PROMPT_MOVE), ('open_zone', PROMPT_OPEN_ZONE), ('zone', PROMPT_ZONE))},
           'planned_first_attempts': plan, 'plan_limit': PLAN_LIMIT, 'cap': CAP, 'attempts': ATTEMPTS,
           'thresholds': {'kill': KILL, 'kz_pass': KZ_PASS, 'km_pass': KM_PASS, 'lo_pass': LO_PASS,
                          'km_hold': KM_HOLD, 'heading_margin': HEADING_MARGIN,
                          'heading_vary_share': HEADING_VARY_SHARE, 'unanswered_max': UNANSWERED_MAX,
                          'reread_readable': REREAD_READABLE, 'repair_kappa': REPAIR_KAPPA,
                          'repair_share': REPAIR_SHARE, 'max_zones': MAX_ZONES},
           'inputs_sha256': {n: record_input(record, n, root)[1] for n in paths},
           'ep52_files_sha256': {n: e['sha256'] for n, e in ep52_files(record)['files'].items()},
           'code_sha256': _code_hashes(), 'frozen_at': _now()}
    if write:
        _write(out, 'freeze.json', rec)
    return rec


def _frozen(out, record_root=None, gate=GATE) -> dict:
    """freeze.json; refuses when the harness, any frozen code file or the record differs from the freeze."""
    if not (Path(out) / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json')
    f = _load(out, 'freeze.json')
    if ec.sha256(Path(__file__).resolve()) != f.get('harness_sha256'):
        raise SystemExit('refused: this script differs from the freeze')
    bad = [k for k, v in f['code_sha256'].items() if not (REPO / k).is_file() or ec.sha256(REPO / k) != v]
    if bad:
        raise SystemExit(f'refused: code differs from the freeze: {bad}')
    if ec.sha256(record_path(record_root, gate)) != f['record_sha256']:
        raise SystemExit('refused: the record differs from the freeze')
    return f


def section_views(root, record, secs, keys) -> dict:
    """Readers' view per drawn section: heading and source paragraphs (s3.1), one document at a time."""
    from experiments.annotation_sample import _sections
    conv = entry_path(record['inputs']['converted_sources'], root)
    frame = entry_path(record['inputs']['frame.jsonl'], root)
    want = {i for k in keys for i in secs[k]['sentences']}
    text = {r['sentence_id']: r['text'] for r in ec.read_jsonl(frame) if r['sentence_id'] in want}
    by_doc = defaultdict(list)
    for k in keys:
        by_doc[k[0]].append(k)
    views = {}
    for d, ks in sorted(by_doc.items()):
        paras = list(_sections((Path(conv) / d).read_text(encoding='utf-8'), {}))
        for k in ks:
            s = secs[k]
            frame_by_par = defaultdict(list)  # membership 'paragraph' indexes the _sections paragraphs
            heading, mine = None, []
            for pi, (_, head, index, ptext) in enumerate(paras):
                if index == s['index']:
                    heading = head if heading is None else heading
                    mine.append((pi, ptext))
            sids = iter(s['sentences'])
            for p in s['paragraphs']:
                for _ in range(s['frame_size'][p]):
                    frame_by_par[p].append(text[next(sids)])
            views[k] = {'heading': heading, 'paragraphs': [{'text': t, 'frame': frame_by_par.get(pi, [])}
                                                           for pi, t in mine]}
    return views


def jobs_for(view, key, provider, task, n_items, kind):
    """(job key, provider, chunk) per chunk of one section for one task. The key names the reader: both readers'
    chunks can start at the same item, and a resumed stage skips jobs by key."""
    lim = LIMITS[provider][0 if task == 'moves' else 1]
    return [(f'{kind}:{task}:{provider}:{key[0]}#{key[1]}:{c[0]}', provider, task, key, c) for c in chunks(n_items, lim)]


def fresh_factory(settings) -> callable:
    """Real readers, one ``trial_provider.cloud_model`` call object per job: a job's attempts run in one worker, so
    ``last_failure_meta`` read after a call is that call's own, whatever the other workers do (MV-15)."""
    from experiments import trial_provider as tp

    def factory(p):
        m = tp.cloud_model(p, **settings[p])

        def call(prompt):
            try:
                return m(prompt, temperature=0)
            finally:
                call.last_failure_meta = m.last_failure_meta
        call.last_failure_meta = None
        return call
    return factory


def run_ordered(out, parts, make_prompt, parse, counter, model_factory=None, sleep=time.sleep) -> dict:
    """MV-15 order under the cap (D-044 item 3): the first attempt of every job of every part (in part order, e.g.
    main then re-read), and only then the retries (attempts 2 and 3, part by part). ``parts``: [(log name, jobs)].
    One call object per job and attempt phase; no resume (one run only). Writes one outcome line per job."""
    model_factory = model_factory or fresh_factory(SETTINGS_2)
    lock = threading.Lock()
    files = {name: (Path(out) / name).open('a', encoding='utf-8') for name, _ in parts}
    state = {}

    def write(name, rec):
        with lock:
            files[name].write(json.dumps(rec, ensure_ascii=False) + '\n')
            files[name].flush()

    def job(name, j, first, last):
        key, p, task, sk, c = j
        n = c[1] - c[0]
        info = {'retryable': True}
        labels, tries = call_with_retries(model_factory(p), make_prompt(j), lambda r, k: parse(j, r, k), n, counter,
                                          attempts=last, first=first, sleep=sleep, info=info,
                                          log=lambda rec: write(name, {'key': key, 'provider': p, **rec}))
        made = tries if tries >= first else first - 1  # capped before this phase's first attempt
        state[key] = (labels, made, info['retryable'] and not counter.capped)
        if all(x is not None for x in labels) or last == ATTEMPTS or not state[key][2]:
            write(name, {'event': 'outcome', 'key': key, 'provider': p, 'task': task, 'section': list(sk),
                         'chunk': list(c), 'labels': labels, 'attempts': made})

    try:
        with ThreadPoolExecutor(WORKERS) as pool:
            for name, jobs in parts:
                list(pool.map(lambda j: job(name, j, 1, 1), jobs))
            for name, jobs in parts:
                again = [j for j in jobs if j[0] in state and any(x is None for x in state[j[0]][0])
                         and state[j[0]][2] and state[j[0]][1] == 1]
                list(pool.map(lambda j: job(name, j, 2, ATTEMPTS), again))
    finally:
        for fh in files.values():
            fh.close()
    return {'calls_total': counter.used, 'capped': counter.capped, 'jobs': sum(len(js) for _, js in parts)}


def run_jobs(out, logname, jobs, make_prompt, parse, counter, model_factory=None) -> dict:
    """Run jobs (resuming those with a stored outcome) under the shared counter; log every attempt."""
    path = Path(out) / logname
    done = {r['key'] for r in _log(path) if r.get('event') == 'outcome'}
    model_factory = model_factory or fresh_factory(SETTINGS_2)
    lock = threading.Lock()
    fh = path.open('a', encoding='utf-8')

    def write(rec):
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()

    def job(j):
        key, p, task, sk, c = j
        n = c[1] - c[0]
        labels, tries = call_with_retries(model_factory(p), make_prompt(j), lambda r, k: parse(j, r, k), n, counter,
                                          log=lambda rec: write({'key': key, 'provider': p, **rec}))
        write({'event': 'outcome', 'key': key, 'provider': p, 'task': task, 'section': list(sk), 'chunk': list(c),
               'labels': labels, 'attempts': tries})

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(job, [j for j in jobs if j[0] not in done]))
    fh.close()
    return {'calls_total': counter.used, 'capped': counter.capped, 'jobs': len(jobs)}


def _log(path):
    if Path(path).exists():
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


LOGS = ('dev.jsonl', 'main.jsonl', 'reread.jsonl', 'repair.jsonl', 'reread-repair.jsonl', 'smoke.jsonl')


def calls_so_far(out) -> int:
    return sum(r.get('event') == 'sent' for n in LOGS for r in _log(Path(out) / n))


def outcomes(out, logname) -> dict:
    """{(kind, task, provider, section key): {chunk start: labels}}, from the outcome lines."""
    got = defaultdict(dict)
    for r in _log(Path(out) / logname):
        if r.get('event') == 'outcome':
            kind = r['key'].split(':')[0]
            got[(kind, r['task'], r['provider'], tuple(r['section']))][int(r['chunk'][0])] = r['labels']
    return dict(got)


def section_labels(chunks_by_start, n: int) -> list:
    """The section's n labels: each chunk's labels placed at its start, so a missing chunk leaves its items None and
    cannot shift later labels; labels past n are dropped."""
    out = [None] * n
    for start, labels in (chunks_by_start or {}).items():
        for j, x in enumerate(labels):
            if 0 <= start + j < n:
                out[start + j] = x
    return out


def _stage_setup(root, out, record_root, gate=GATE):
    record = load_record(record_root, gate)
    record_spec(record, root)
    f = _frozen(out, record_root, gate)
    paths = check_pinned(record, root)['inputs']
    secs, keys, _, _ = population(paths)
    return record, f, secs, paths


# --- MV-15 stages: freeze, smoke, dev, main (record moves_zones_2; read and repair below take ``gate``) -------------

def _record_figure(record, name, want):
    got = ((record.get('rules') or {}).get('calls') or {}).get(name)
    if got != want:
        raise SystemExit(f'refused: the record\'s rules.calls.{name} {got} differs from the harness {want}')


def freeze_rerun(root, out, record_root=None, write=True, record_file=None) -> dict:
    """MV-15 freeze: the record moves_zones_2 (or, with ``record_file`` and ``write=False``, the unconfirmed draft:
    the dry check), every pinned hash, the counts re-derived on the fresh sections (stop on any difference), MV-10's
    10 development sections, the main draw (``SEED_DRAW_2``) and its floors, the re-read (``SEED_REREAD_2``), the
    planned first attempts (stop over ``PLAN_LIMIT_2``), the cap; writes ``freeze.json`` and ``zones_freeze.json``
    (the pinned MV-10 zone freeze's list and prompt, its zone file the tracked one). No call."""
    if record_file is not None:
        if write:
            raise SystemExit('refused: a draft record is for the dry check only (write=False)')
        record, rpath = json.loads(Path(record_file).read_text(encoding='utf-8')), Path(record_file)
    else:
        guard(out) if write else None
        record, rpath = load_record(record_root, GATE_2), record_path(record_root, GATE_2)
    out = Path(out)
    if write and (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; one freeze only')
    if record.get('gate') != GATE_2 or not set(INPUT_KEYS_2) <= set(record.get('inputs') or {}):
        raise SystemExit(f'refused: the record is not {GATE_2} or names no input {list(INPUT_KEYS_2)}')
    for name, want in (('max', CAP_2), ('planned_first_attempts_max', PLAN_LIMIT_2), ('development_bar', DEV_BAR)):
        _record_figure(record, name, want)
    record_spec(record, root)
    paths = check_pinned(record, root)['inputs']
    secs, keys, area_of, left_out = population(paths)
    spent, dev = spent_sections(paths['mv10_freeze'])
    derived = derive_counts_2(secs, keys, area_of, left_out, spent)
    compared = check_counts(derived, promoted_counts(record))
    rem = [k for k in keys if k not in spent]
    mv09_ref = mv09_reference(record, paths['mv09_results'])
    draw2 = len(draw2_agreed(record, paths['mv09_labels'], paths['mv09_freeze'])[0])
    main = draw_main_2(rem, area_of)
    failed = conditions_2(dev, main, rem, area_of)
    if failed:
        raise SystemExit('stopped: ' + '; '.join(failed) + '; no call, no redraw')
    rr = reread_draw(main, seed=SEED_REREAD_2)
    size = (lambda k: (len(secs[k]['sentences']), len(secs[k]['paragraphs'])))
    plan = planned_calls_2([size(k) for k in dev], [size(k) for k in main], [size(k) for k in rr])
    check_plan(plan['total'], PLAN_LIMIT_2)
    zsrc = json.loads(paths['zones_freeze'].read_text(encoding='utf-8'))
    zfile = json.loads(paths['zone_file'].read_text(encoding='utf-8'))
    if zsrc.get('zone_sha256') != ec.sha256(paths['zone_file']) or \
            validate_zone_file(zfile) != zsrc.get('zones') or render_zones(zfile) != zsrc.get('rendered') or \
            PROMPT_ZONE.replace('{zones}', zsrc['rendered']) != zsrc.get('prompt_zone'):
        raise SystemExit('refused: the pinned zones_freeze.json and zone file do not match each other')
    summary = {w: {'sections': len(ks), 'documents': len({d for d, _ in ks}),
                   'areas': dict(Counter(area_of[d] for d in {d for d, _ in ks})),
                   'sentences': sum(len(secs[k]['sentences']) for k in ks),
                   'paragraphs': sum(len(secs[k]['paragraphs']) for k in ks), 'wholeness': wholeness(secs, ks)}
               for w, ks in (('development', dev), ('main', main), ('reread', rr))}
    summary['main']['documents_shared_with_development'] = len({d for d, _ in main} & {d for d, _ in dev})
    rec = {'row': 'MV-15', 'gate': GATE_2, 'record_sha256': ec.sha256(rpath),
           'harness_sha256': ec.sha256(Path(__file__).resolve()),
           'eligible': derived, 'eligibility_check': compared, 'mv09_reference': mv09_ref, 'draw2_agreed': draw2,
           'membership_left_out': left_out, 'development': [list(k) for k in dev], 'main': [list(k) for k in main],
           'reread': [list(k) for k in rr], 'summary': summary, 'folds': fold_of_documents(d for d, _ in main),
           'seeds': {'draws': SEED_DRAW_2, 'reread': SEED_REREAD_2, 'bootstrap': SEED_BOOT, 'folds': SEED_FOLD},
           'display': 'n.',
           'readers': {p: {'settings': SETTINGS_2[p], 'sentences_per_call': LIMITS[p][0],
                           'paragraphs_per_call': LIMITS[p][1]} for p in MODELS},
           'prompts': {'move': PROMPT_MOVE, 'zone': PROMPT_ZONE},
           'prompt_sha256': {k: hashlib.sha256(v.encode()).hexdigest() for k, v in
                             (('move', PROMPT_MOVE), ('zone', PROMPT_ZONE))},
           'planned_first_attempts': plan, 'plan_limit': PLAN_LIMIT_2, 'cap': CAP_2, 'attempts': ATTEMPTS,
           'development_bar': DEV_BAR, 'smoke_tasks': list(SMOKE_TASKS),
           'thresholds': {'kill': KILL, 'kz_pass': KZ_PASS, 'km_pass': KM_PASS, 'lo_pass': LO_PASS,
                          'km_hold': KM_HOLD, 'heading_margin': HEADING_MARGIN,
                          'heading_vary_share': HEADING_VARY_SHARE, 'unanswered_max': UNANSWERED_MAX,
                          'reread_readable': REREAD_READABLE, 'repair_kappa': REPAIR_KAPPA,
                          'repair_share': REPAIR_SHARE, 'max_zones': MAX_ZONES},
           'inputs_sha256': {n: record_input(record, n, root)[1] for n in paths},
           'ep52_files_sha256': {n: e['sha256'] for n, e in ep52_files(record)['files'].items()},
           'code_sha256': _code_hashes(), 'frozen_at': _now()}
    if write:
        _write(out, 'freeze.json', rec)
        _write(out, 'zones_freeze.json', {
            'zone_file': str(paths['zone_file']), 'zone_sha256': zsrc['zone_sha256'], 'zones': zsrc['zones'],
            'prompt_zone': zsrc['prompt_zone'], 'rendered': zsrc['rendered'],
            'freeze_sha256': ec.sha256(out / 'freeze.json'), 'source_sha256': ec.sha256(paths['zones_freeze']),
            'at': _now()})
    return rec


def _setup_2(root, out, record_root):
    guard(out)
    record, f, secs, paths = _stage_setup(root, out, record_root, GATE_2)
    zf, _ = require_zones_freeze(out)
    if zf.get('source_sha256') != record_input(record, 'zones_freeze', root)[1]:
        raise SystemExit('refused: zones_freeze.json is not the pinned MV-10 zone freeze')
    inv = json.loads(paths['inventory'].read_text(encoding='utf-8'))
    return record, f, secs, paths, zf, inv


def _labels_of(inv, zf):
    move_names, zone_names = [m['name'] for m in inv['moves']], zf['zones']
    return (lambda j, r, k: parse_labels(r, k, move_names if j[2] == 'moves' else zone_names))


def _prompts_of(views, inv, zf):
    inv_text, zone_text = mi.render_inventory(inv), zf['rendered']

    def prompt(j):
        tmpl, lab = (PROMPT_MOVE, inv_text) if j[2] == 'moves' else (PROMPT_ZONE, zone_text)
        return section_prompt(tmpl, views[j[3]], j[2], j[4], lab, dot=True)
    return prompt


def _make_jobs(views, secs, keys, providers, kind, tasks=('moves', 'zones')):
    return [j for k in keys for p in providers for t in tasks
            for j in jobs_for(views[k], k, p, t, len(secs[k]['sentences' if t == 'moves' else 'paragraphs']), kind)]


def _has_lines(out, name) -> bool:
    return any(True for _ in _log(Path(out) / name))


def _check_planned(jobs, plan, parts):
    want = sum(plan[part][p] for part in parts for p in MODELS)
    if len(jobs) != want:
        raise SystemExit(f'refused: {len(jobs)} jobs differ from the {want} planned first attempts of {parts}')


def smoke_stage(root, out, record_root=None, model_factory=None) -> dict:
    """MV-15 smoke step: before the development stage, one counted real call of each task (moves, zones) for each
    reader (the first chunk of the first development section) must parse within 3 attempts; else the run stops here
    with a named reason and no further call. Writes ``smoke.json``; once only."""
    record, f, secs, paths, zf, inv = _setup_2(root, out, record_root)
    out = Path(out)
    if (out / 'smoke.json').exists() or _has_lines(out, 'smoke.jsonl'):
        raise SystemExit('refused: the smoke step has run; once only')
    key = tuple(f['development'][0])
    views = section_views(root, record, secs, [key])
    jobs = [_make_jobs(views, secs, [key], (p,), 'smoke', (t,))[0] for p in MODELS for t in SMOKE_TASKS]
    prompt, parse = _prompts_of(views, inv, zf), _labels_of(inv, zf)
    counter = CallCounter(f['cap'], calls_so_far(out))
    model_factory = model_factory or fresh_factory(SETTINGS_2)
    res = {'passed': True, 'jobs': []}
    with (out / 'smoke.jsonl').open('a', encoding='utf-8') as fh:
        def write(rec):
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()
        for j in jobs:
            labels, tries = call_with_retries(model_factory(j[1]), prompt(j), lambda r, k: parse(j, r, k),
                                              j[4][1] - j[4][0], counter,
                                              log=lambda rec: write({'key': j[0], 'provider': j[1], **rec}))
            ok = all(x is not None for x in labels)
            write({'event': 'outcome', 'key': j[0], 'provider': j[1], 'task': j[2], 'section': list(j[3]),
                   'chunk': list(j[4]), 'labels': labels, 'attempts': tries})
            res['jobs'].append({'provider': j[1], 'task': j[2], 'attempts': tries, 'parsed': ok})
            if not ok:
                res.update(passed=False, reason=f'smoke: {j[1]} {j[2]} reply did not parse after {tries} attempts'
                           + (' (cap reached)' if counter.capped else ''))
                break
    res['calls_total'] = calls_so_far(out)
    _write(out, 'smoke.json', res)
    if not res['passed']:
        raise SystemExit(f'stopped: {res["reason"]}; no further call')
    return res


def _kind(rec) -> str:
    ev = rec.get('event')
    if ev == 'reply':
        return 'answered'
    if ev == 'failed':
        return 'refused'
    if ev == 'capped':
        return 'capped'
    return 'truncated or empty' if 'truncated or empty' in rec.get('error', '') else 'request failed'


def dev_report(out) -> dict:
    """Per reader and task, from ``dev.jsonl``: first attempts, parsed replies, failure kinds, the answered share."""
    rep = {p: {t: {'attempts': 0, 'parsed': 0, 'kinds': Counter()} for t in SMOKE_TASKS} for p in MODELS}
    for r in _log(Path(out) / 'dev.jsonl'):
        if r.get('event') in ('reply', 'failed', 'error', 'capped'):
            e = rep[r['provider']][r['key'].split(':')[1]]
            e['attempts'] += 1
            e['parsed'] += r['event'] == 'reply'
            if r['event'] != 'reply':
                e['kinds'][_kind(r)] += 1
    for p in MODELS:
        for t in SMOKE_TASKS:
            e = rep[p][t]
            e['kinds'] = dict(e['kinds'])
            e['answered_share'] = e['parsed'] / e['attempts'] if e['attempts'] else 0.0
    return rep


def dev_short(rep) -> list:
    return [f'{p} {t}' for p in MODELS for t in SMOKE_TASKS if rep[p][t]['answered_share'] < DEV_BAR]


def dev_stage(root, out, record_root=None, model_factory=None) -> dict:
    """MV-15 development stage: moves and zones calls (the frozen zone list) to both readers on MV-10's development
    sections, one attempt per job (first attempts only; no figure of the reading comes from them); reports per reader
    and task attempts, parsed replies and failure kinds, and whether each answered at least 90 %. Once only."""
    record, f, secs, paths, zf, inv = _setup_2(root, out, record_root)
    out = Path(out)
    smoke = _load(out, 'smoke.json') if (out / 'smoke.json').exists() else {}
    if not smoke.get('passed'):
        raise SystemExit('refused: the smoke step has not passed; no development call')
    if _has_lines(out, 'dev.jsonl'):
        raise SystemExit('refused: dev.jsonl holds lines; the development stage runs once')
    dev = [tuple(k) for k in f['development']]
    views = section_views(root, record, secs, dev)
    jobs = _make_jobs(views, secs, dev, MODELS, 'dev')
    _check_planned(jobs, f['planned_first_attempts'], ('dev_moves', 'dev_zones'))
    counter = CallCounter(f['cap'], calls_so_far(out))
    model_factory = model_factory or fresh_factory(SETTINGS_2)
    lock = threading.Lock()
    with (out / 'dev.jsonl').open('a', encoding='utf-8') as fh:
        def write(rec):
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
                fh.flush()
        prompt, parse = _prompts_of(views, inv, zf), _labels_of(inv, zf)

        def job(j):
            labels, tries = call_with_retries(model_factory(j[1]), prompt(j), lambda r, k: parse(j, r, k),
                                              j[4][1] - j[4][0], counter, attempts=1,
                                              log=lambda rec: write({'key': j[0], 'provider': j[1], **rec}))
            write({'event': 'outcome', 'key': j[0], 'provider': j[1], 'task': j[2], 'section': list(j[3]),
                   'chunk': list(j[4]), 'labels': labels, 'attempts': tries})
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(job, jobs))
    rep = dev_report(out)
    res = {'report': rep, 'bar': DEV_BAR, 'short': dev_short(rep), 'bar_met': not dev_short(rep),
           'capped': counter.capped, 'calls_total': calls_so_far(out)}
    _write(out, 'dev.json', res)
    return res


def main_stage(root, out, record_root=None, model_factory=None) -> dict:
    """MV-15 main stage: refuses unless the development stage finished (dev.json, and its logged first attempts match
    the frozen plan) and every reader and task answered at least 90 % of its development first
    attempts; then main first attempts, the MiniMax re-read's first attempts, and only then the retries (main, then
    re-read), at most 3 attempts per job, under the frozen cap (D-044 item 3). One run: refuses when main lines exist."""
    record, f, secs, paths, zf, inv = _setup_2(root, out, record_root)
    out = Path(out)
    if not _has_lines(out, 'dev.jsonl'):
        raise SystemExit('refused: no development stage; no main-draw call')
    if not (out / 'dev.json').exists():
        raise SystemExit('refused: the development stage did not finish (no dev.json); no main-draw call')
    rep = dev_report(out)
    got = sum(rep[p][t]['attempts'] for p in MODELS for t in SMOKE_TASKS)
    want = sum(f['planned_first_attempts'][part][p] for part in ('dev_moves', 'dev_zones') for p in MODELS)
    if got != want:
        raise SystemExit(f'refused: {got} development first attempts in the log differ from the {want} planned; '
                         'no main-draw call')
    short = dev_short(rep)
    if short:
        raise SystemExit(f'refused: under {DEV_BAR:.0%} answered on the development first attempts: '
                         f'{", ".join(short)}'.replace('90%', '90 %'))
    if _has_lines(out, 'main.jsonl') or _has_lines(out, 'reread.jsonl'):
        raise SystemExit('refused: the folder already holds main lines; one run only')
    main, rr = [tuple(k) for k in f['main']], [tuple(k) for k in f['reread']]
    views = section_views(root, record, secs, main)
    jm, jr = _make_jobs(views, secs, main, MODELS, 'main'), _make_jobs(views, secs, rr, ('minimax',), 'reread')
    _check_planned(jm, f['planned_first_attempts'], ('main_moves', 'main_zones'))
    _check_planned(jr, f['planned_first_attempts'], ('reread',))
    counter = CallCounter(f['cap'], calls_so_far(out))
    return run_ordered(out, [('main.jsonl', jm), ('reread.jsonl', jr)], _prompts_of(views, inv, zf),
                       _labels_of(inv, zf), counter, model_factory)


def _sentence_meta(frame, wanted: set) -> dict:
    return {r['sentence_id']: {'row': i, 'pos': float(r['pos']), 'chars': len(r['text']), 'area': r['area']}
            for i, r in enumerate(ec.read_jsonl(frame)) if r['sentence_id'] in wanted}


def centred_vectors(vectors, frame, wanted: set) -> dict:
    """{sentence id: vector minus its document's mean over all its frame rows}; memory-mapped, one document at a
    time, only documents holding a wanted id."""
    X = np.load(vectors, mmap_mode='r')
    out = {}
    for d, rows in pr._documents(frame):
        ids = [r['sentence_id'] for _, r in rows]
        if not wanted.intersection(ids):
            continue
        dX = np.asarray(X[rows[0][0]:rows[-1][0] + 1], dtype=np.float64)
        mean = dX.mean(0)
        for j, sid in enumerate(ids):
            if sid in wanted:
                out[sid] = dX[j] - mean
    return out


# --- MV-09 reference and draw 2 (inputs.mv09_results, inputs.mv09_labels) ----------------------------------------

def _use_numbers(record: dict, name: str) -> list:
    return [float(x) for x in re.findall(r'\d+(?:\.\d+)?', str(((record.get('inputs') or {}).get(name) or {})
                                                                  .get('use', '')))]


def mv09_reference(record: dict, path) -> dict:
    """MV-09's Km and interval read from the hashed results file (``between_models``), checked against the figures
    the record's ``inputs.mv09_results.use`` names (to its 3 decimals); any difference refuses."""
    bm = json.loads(Path(path).read_text(encoding='utf-8'))['between_models']
    km, ci = float(bm['kappa']), [float(x) for x in bm['kappa_ci']]
    named = _use_numbers(record, 'mv09_results')[-3:]
    if len(named) != 3 or [round(x, 3) for x in (km, *ci)] != named:
        raise SystemExit(f'refused: MV-09 Km {km:.3f} {ci} differs from the record ({named})')
    return {'km': km, 'ci': ci, 'n': bm.get('n')}


def draw2_agreed(record: dict, labels_path, mv09_freeze) -> tuple[list, dict]:
    """(sentence ids, {id: move}) of MV-09 draw 2 both models labelled the same, main pass (not the re-read), read as
    ``moves_inventory.read_labels`` reads it (the later reply of a key wins); the count the record expects
    (``inputs.mv09_labels.use``, '<n> expected') must hold, else refuse."""
    expected = re.search(r'(\d+) expected', str(record['inputs']['mv09_labels'].get('use', '')))
    if not expected:
        raise SystemExit('refused: the record names no expected count of draw-2 agreed sentences')
    labels_path = Path(labels_path)
    lab = mi.read_labels(labels_path.parent, labels_path.name)
    draw = json.loads(Path(mv09_freeze).read_text(encoding='utf-8'))['draws']['2']
    ids = [i for i in draw if lab.get(('main', 'minimax', i)) is not None
           and lab.get(('main', 'minimax', i)) == lab.get(('main', 'deepseek', i))]
    if len(ids) != int(expected.group(1)):
        raise SystemExit(f'refused: {len(ids)} draw-2 agreed sentences, the record expects {expected.group(1)}')
    return ids, {i: lab[('main', 'minimax', i)] for i in ids}


# --- EP-52 rival scores, computed (rules.rivals.ep52_scores) ------------------------------------------------------

def ep52_store_rows(units, sentence_ids) -> dict:
    """{sentence id: (store row, document number)} through ``units-sentence.jsonl`` (a unit row lists its frame
    sentence ids in ``members``; its line number is the store row; the document number is the row's ``doc``)."""
    want, out = set(sentence_ids), {}
    for i, u in enumerate(ec.read_jsonl(units)):
        for m in u.get('members') or ():
            if m in want and m not in out:
                out[m] = (i, int(u['doc']))
    return out


def ep52_training(items, labels, dims, models=MODELS) -> dict:
    """{dimension: (item positions, y)}: EP-45 and EP-48 sample items of the dimension whose two models both answered
    yes or both no (as ``probe_gate_run.run`` builds its agreed probe); y = yes. ``labels``: {(src, item, model)}."""
    out = {}
    for d in dims:
        idx, y = [], []
        for i, it in enumerate(items):
            if it['dimension'] != d:
                continue
            a, b = (labels.get((it['src'], it['item'], m)) for m in models)
            if a in ('yes', 'no') and a == b:
                idx.append(i)
                y.append(a == 'yes')
        out[d] = (np.array(idx, int), np.array(y, bool))
    return out


def ep52_heldout(X_old, doc_old, training: dict, X_new, doc_new, fold: dict, dims) -> np.ndarray:
    """(drawn x dimensions) scores: per dimension ``probe_gate_run.heldout_scores`` (``epistemic_support
    .choose_penalty`` on the grid in force, then ``_fit`` unweighted), each drawn row scored by the probe trained
    without its document's fold."""
    from experiments import probe_gate_run as pg
    out = np.full((len(doc_new), len(dims)), np.nan)
    if not len(doc_new):
        return out
    for k, d in enumerate(dims):
        idx, y = training[d]
        out[:, k], _, _ = pg.heldout_scores(X_old[idx], y, doc_old[idx], X_new, doc_new, fold)
    return out


def ep52_scores(record: dict, root, sentence_ids) -> tuple[dict, dict]:
    """({sentence id: [four scores]}, counts) by the EP-52 code's own procedure; no EP-52 fresh label enters.

    Files hash-checked first (rules.rivals.ep52_scores.files and the code at promotion); the grid set by
    ``probe_gate_run.use_grid`` and checked against EP-52's freeze; dimensions in probe_epistemic.json order. A drawn
    sentence without a store row gets no score and is counted."""
    from experiments import epistemic_probe_vs_direction as pv
    from experiments import epistemic_support as su
    from experiments import probe_gate_run as pg
    pinned = ep52_files(record)
    paths = {n: check_entry(n, e, root) for n, e in pinned['files'].items()}
    for rel, want in pinned['code'].items():
        if not (REPO / rel).is_file() or ec.sha256(REPO / rel) != want:
            raise SystemExit(f'refused: {rel} differs from the EP-52 code at promotion')
    dims = tuple(json.loads(paths['probe_epistemic.json'].read_text(encoding='utf-8'))['rules']['dimensions']['value'])
    if dims != tuple(pv.DIMENSIONS) or len(dims) != EP_DIMENSIONS:
        raise SystemExit(f'refused: EP-52 dimensions {dims} differ from the code')
    pg.use_grid()
    ep52_freeze = json.loads(paths['ep52 freeze.json'].read_text(encoding='utf-8'))
    if tuple(float(x) for x in ep52_freeze['grid']) != tuple(su.PENALTIES):
        raise SystemExit('refused: the penalty grid differs from EP-52 freeze')
    items, labels = [], {}
    for src in ('ep45', 'ep48'):
        folder = paths[f'{src} sample.jsonl'].parent
        if paths[f'{src} labels.jsonl'].parent != folder:
            raise SystemExit(f'refused: {src} sample and labels are not in one folder')
        its = list(ec.read_jsonl(paths[f'{src} sample.jsonl']))
        for it in its:
            it['src'] = src
        items += its
        labels.update({(src, k[0], k[1]): v for k, v in pv.read_labels(folder).items()})
    training = ep52_training(items, labels, dims)
    X_old, _ = pv.stored_scores(root, [it['row'] for it in items])
    doc_old = np.array([it['doc'] for it in items], int)
    fold = pg.fold_of(pv._numbers(root)['doc'])
    ids = list(dict.fromkeys(sentence_ids))
    rows = ep52_store_rows(paths['units-sentence.jsonl'], ids)
    have = [i for i in ids if i in rows]
    X_new = pv.stored_scores(root, [rows[i][0] for i in have])[0] if have else np.zeros((0, X_old.shape[1]))
    S = ep52_heldout(X_old, doc_old, training, X_new, np.array([rows[i][1] for i in have], int), fold, dims)
    counts = {'drawn': len(ids), 'scored': len(have), 'without_store_row': len(ids) - len(have),
              'dimensions': list(dims), 'grid': list(su.PENALTIES),
              'training': {d: {'labels': int(len(training[d][1])), 'positives': int(training[d][1].sum())}
                           for d in dims}}
    return {i: [float(x) for x in S[j]] for j, i in enumerate(have)}, counts


def ep52_bins(scores) -> list:
    """Quintile bins of each of the four scores over the given items; an item with no score (None) gets bin 'none'
    in every column (a needs-a-decision point: the record counts such sentences but names no bin)."""
    present = [i for i, r in enumerate(scores) if r is not None]
    cols = []
    for d in range(EP_DIMENSIONS):
        col = ['none'] * len(scores)
        for i, b in zip(present, quantile_bins([scores[i][d] for i in present])):
            col[i] = b
        cols.append(col)
    return cols


FIRST = {'zones': ('main.jsonl', 'main'), 'zones_reread': ('reread.jsonl', 'reread')}
REPAIRED = {'zones': ('repair.jsonl', 'repair'), 'zones_reread': ('reread-repair.jsonl', 'rereadrepair')}


def per_section(out, secs, main, area_of: dict, zone_src=FIRST) -> dict:
    """{section key: moves and zones per reader, padded by chunk start, and its area} for the hand-off."""
    mv, zn = outcomes(out, 'main.jsonl'), outcomes(out, zone_src['zones'][0])
    return {k: {'moves': {p: section_labels(mv.get(('main', 'moves', p, k)), len(secs[k]['sentences']))
                          for p in MODELS},
                'zones': {p: section_labels(zn.get((zone_src['zones'][1], 'zones', p, k)),
                                            len(secs[k]['paragraphs'])) for p in MODELS},
                'area': area_of[k[0]]} for k in main}


def reading(record, root, out, f, secs, paths, zone_names, zone_src=FIRST) -> dict:
    """One reading of the main draw (s4, s5, s6.2): moves from ``main.jsonl`` / ``reread.jsonl``; zones from the logs
    ``zone_src`` names (the first reading, or the repaired list's calls). Returns figures, the rule's verdict and the
    per-section labels for the hand-off."""
    out = Path(out)
    inv = json.loads(paths['inventory'].read_text(encoding='utf-8'))
    move_labels, zone_labels = [m['name'] for m in inv['moves']] + [OTHER], list(zone_names) + [OTHER]
    main, rr = [tuple(k) for k in f['main']], [tuple(k) for k in f['reread']]
    logs = {'moves': outcomes(out, 'main.jsonl'), 'moves_reread': outcomes(out, 'reread.jsonl'),
            'zones': outcomes(out, zone_src['zones'][0]), 'zones_reread': outcomes(out, zone_src['zones_reread'][0])}
    kinds = {'moves': 'main', 'moves_reread': 'reread', 'zones': zone_src['zones'][1],
             'zones_reread': zone_src['zones_reread'][1]}
    docs = sorted({d for d, _ in main})
    dense = {d: i for i, d in enumerate(docs)}
    C = resample_counts(len(docs))
    wanted = {i for k in main for i in secs[k]['sentences']}
    extra_ids, extra_lab = draw2_agreed(record, paths['mv09_labels'], paths['mv09_freeze'])
    mv09_ref = mv09_reference(record, paths['mv09_results'])
    meta = _sentence_meta(paths['frame.jsonl'], wanted | set(extra_ids))
    vec = centred_vectors(paths['vectors'], paths['frame.jsonl'], wanted | set(extra_ids))
    ep, ep_counts = ep52_scores(record, root, sorted(wanted))

    def lab(which, p, k):
        task = which.split('_')[0]
        n = len(secs[k]['sentences' if task == 'moves' else 'paragraphs'])
        return section_labels(logs[which].get((kinds[which], task, p, k)), n)

    M = defaultdict(list)
    Z = defaultdict(list)
    for k in main:
        s = secs[k]
        ns, npar = len(s['sentences']), len(s['paragraphs'])
        ma, mb = lab('moves', 'minimax', k), lab('moves', 'deepseek', k)
        za, zb = lab('zones', 'minimax', k), lab('zones', 'deepseek', k)
        for j, sid in enumerate(s['sentences']):
            m = meta[sid]
            M['a'].append(ma[j]), M['b'].append(mb[j]), M['doc'].append(dense[k[0]]), M['doc_id'].append(k[0])
            M['section'].append(k[1]), M['sid'].append(sid)
            M['position'].append((ordinal_bin(j, ns, 5), min(int(m['pos'] * 10), 9)))
            M['area'].append(m['area']), M['chars'].append(m['chars']), M['ep'].append(ep.get(sid))
            M['X'].append(vec[sid])
        start = 0
        for j, p in enumerate(s['paragraphs']):
            size = s['frame_size'][p]
            rows = s['sentences'][start:start + size]
            start += size
            Z['a'].append(za[j]), Z['b'].append(zb[j]), Z['doc'].append(dense[k[0]]), Z['doc_id'].append(k[0])
            Z['section'].append(k[1])
            Z['position'].append((ordinal_bin(j, npar, 3), min(int(np.mean([meta[i]['pos'] for i in rows]) * 10), 9)))
            Z['area'].append(meta[rows[0]]['area']), Z['length'].append(paragraph_length_bin(size))
            got_ep = [ep[i] for i in rows if i in ep]
            Z['ep'].append(np.mean(got_ep, axis=0).tolist() if got_ep else None)
            Z['X'].append(np.mean([vec[i] for i in rows], axis=0))
            Z['size'].append(size)

    m_rivals = {'position': [[p[0] for p in M['position']], [p[1] for p in M['position']]], 'area': [M['area']],
                'length': [quantile_bins(M['chars'])], 'ep52': ep52_bins(M['ep'])}
    z_rivals = {'position': [[p[0] for p in Z['position']], [p[1] for p in Z['position']]], 'area': [Z['area']],
                'length': [Z['length']], 'ep52': ep52_bins(Z['ep'])}
    folds = {str(k): v for k, v in f['folds'].items()}
    extra = (np.array([vec[i] for i in extra_ids]), [extra_lab[i] for i in extra_ids],
             [i.rsplit(':', 1)[0] for i in extra_ids])
    moves = level_readings(M, move_labels, C, folds, m_rivals, probe_X=M['X'], probe_extra=extra,
                           level='moves')
    zones = level_readings(Z, zone_labels, C, folds, z_rivals, probe_X=Z['X'], level='zones')
    big = [i for i, s in enumerate(Z['size']) if s >= 2]
    zb2 = [i for i in big if Z['a'][i] is not None and Z['b'][i] is not None]
    zones['kappa_paragraphs_2plus'] = strip(kappa_with_ci([Z['a'][i] for i in zb2], [Z['b'][i] for i in zb2],
                                                          [Z['doc'][i] for i in zb2], C))
    agree_z = [i for i in range(len(Z['a'])) if Z['a'][i] is not None and Z['a'][i] == Z['b'][i]]
    oh = only_headings([Z['section'][i] for i in agree_z], [Z['a'][i] for i in agree_z],
                       zones['readers']['kappa'], zones['_heading']['kappa'])
    rereads = {}
    for task, labels in (('moves', move_labels), ('zones', zone_labels)):
        first, second, other, dd = [], [], [], []
        for k in rr:
            a_k = lab(task, 'minimax', k)
            first += a_k
            second += lab(f'{task}_reread', 'minimax', k)
            other += lab(task, 'deepseek', k)
            dd += [dense[k[0]]] * len(a_k)
        rereads[task] = reread_reading(first, second, other, dd, labels, C)
    figures = {'unanswered_max': max(list(moves['unanswered_share'].values()) + list(zones['unanswered_share'].values())),
               'zones_unsteady': rereads['zones']['unsteady'], 'moves_unsteady': rereads['moves']['unsteady'],
               'kz': zones['readers']['kappa'], 'kz_lo': zones['readers']['ci'][0],
               'km': moves['readers']['kappa'], 'km_lo': moves['readers']['ci'][0], 'only_headings': oh['holds'],
               'zone_rivals_not_beaten': zones['rivals_not_beaten'],
               'move_rivals_not_beaten': moves['rivals_not_beaten']}
    v = reading_rule(figures)
    if v['verdict'] == 'FAIL' and 'zones killed' in v['parts'] and zones['readers']['ci'][1] >= KILL:
        v['kill_interval_reaches_0.40'] = True
    return {'zones': zones, 'moves': moves, 'rereads': rereads, 'only_headings': oh, 'figures': figures,
            'verdict': v, 'Z': Z, 'ep_counts': ep_counts, 'mv09_ref': mv09_ref, 'extra_n': len(extra_ids)}


def hand_off(record, root, out, secs, main, paths, zone_sha256: str, repaired_sha256=None) -> str:
    """Write ``sequences.jsonl`` (s8): first-reading zones; ``zones_repaired`` (from the repair logs) only when a
    repair completed (``repaired_sha256`` given), and the header saying so truthfully. Returns its sha256."""
    area_of = areas_of(paths['frame.jsonl'])
    first = per_section(out, secs, main, area_of, FIRST)
    rep = per_section(out, secs, main, area_of, REPAIRED) if repaired_sha256 else None
    lines, key_map = [], {}
    for k in main:
        ps = first[k]
        line = sequence_line(secs[k], ps['area'], ps['moves'], ps['zones'], rep[k]['zones'] if rep else None)
        key_map[line['section_key']] = [k[0], k[1]]
        lines.append(line)
    header = {'zone_sha256': zone_sha256, 'inventory_sha256': record_input(record, 'inventory', root)[1],
              'zones_repaired': repaired_sha256 is not None}
    if repaired_sha256 is not None:
        header['zones_repaired_sha256'] = repaired_sha256
    return write_sequences(out, header, lines, key_map)


def read_stage(root, out, record_root=None, gate=GATE_2) -> dict:
    """Readings once (s4, s5), the rule (s6.2), the repair trigger (s6.4) and the hand-off (s8)."""
    guard(out, gate)
    record, f, secs, paths = _stage_setup(root, out, record_root, gate)
    out = Path(out)
    if (out / 'results.json').exists():
        raise SystemExit('refused: results.json exists; one reading only')
    zf, _ = require_zones_freeze(out)
    main = [tuple(k) for k in f['main']]
    r = reading(record, root, out, f, secs, paths, zf['zones'])
    zones, moves, v, Z, mv09_ref = r['zones'], r['moves'], r['verdict'], r['Z'], r['mv09_ref']
    zr = zones['readers']
    trig = repair_trigger(v['verdict'], {z: zr['per_label'][z]['kappa'] for z in zf['zones']}, zr['share_a'],
                          zr['share_b'], zf['zones'])
    plan = repair_plan(list(zf['zones']), trig, confusions(Z['a'], Z['b'], zf['zones']),
                       {z: zr['share_a'][z] + zr['share_b'][z] for z in zf['zones']}) \
        if trig['low_share'] or trig['low_kappa'] else None
    res = {'row': f['row'], 'built_by': 'LLM-built labels (two trial readers); machine-computed figures; no expert',
           'freeze_sha256': ec.sha256(out / 'freeze.json'), 'zones_freeze_sha256': ec.sha256(out / 'zones_freeze.json'),
           'calls_total': calls_so_far(out), 'ep52_scores': r['ep_counts'], 'zones': strip(zones),
           'moves': strip(moves),
           'moves_minus_mv09': {'point': moves['readers']['kappa'] - mv09_ref['km'],
                                'ci_main_resampled': list(es.interval(moves['readers']['_draws'] - mv09_ref['km'])),
                                'km': moves['readers']['kappa'], 'km_ci': moves['readers']['ci'],
                                'mv09': mv09_ref, 'described_not_tested': True},
           'draw2_agreed_training_rows': r['extra_n'],
           'only_headings': r['only_headings'], 'reread': strip(r['rereads']), 'figures': r['figures'], 'verdict': v,
           'repair': {'trigger': trig, 'plan': plan, 'due': plan is not None}, 'at': _now()}
    # one write, after the hand-off: a failed hand-off must not leave a results.json that refuses the re-run
    res['sequences_sha256'] = hand_off(record, root, out, secs, main, paths, zf['zone_sha256'])
    _write(out, 'results.json', res)
    return res


def repair_stage(root, out, record_root=None, model_factory=None, gate=GATE_2) -> dict:
    """The one repair (rules.repair, s6.4): the merge plan of results.json refrozen as ``zones_freeze-2.json`` before
    its calls; both readers re-assign zones on the main draw and MiniMax's re-read zones are redone with the new list,
    through the same call counter and the 700 cap; move labels kept. The second reading is labelled 'after repair,
    same sections', at most WEAK, and never replaces the first verdict. A cap reached here leaves the repair reported
    as not completed and the hand-off without ``zones_repaired``. MV-15: the frozen cap, items shown as ``n.``."""
    guard(out, gate)
    record, f, secs, paths = _stage_setup(root, out, record_root, gate)
    out = Path(out)
    if not (out / 'results.json').exists():
        raise SystemExit('refused: no results.json; the repair follows the first reading')
    if (out / 'results-repair.json').exists():
        raise SystemExit('refused: results-repair.json exists; one repair only')
    first = _load(out, 'results.json')
    if not first['repair']['due']:
        raise SystemExit('refused: the first reading triggers no repair')
    zf, zone_file = require_zones_freeze(out)
    if not (out / 'zones_freeze-2.json').exists():
        new = repaired_zone_file(zone_file, first['repair']['plan'])
        _write(out, 'zones-repaired.json', new)
        freeze_zones(out, out / 'zones-repaired.json', name='zones_freeze-2.json')
    zf2, _ = require_zones_freeze(out, 'zones_freeze-2.json')
    main, rr = [tuple(k) for k in f['main']], [tuple(k) for k in f['reread']]
    views = section_views(root, record, secs, main)

    def jobs(keys, providers, kind):
        return [j for k in keys for p in providers
                for j in jobs_for(views[k], k, p, 'zones', len(secs[k]['paragraphs']), kind)]

    def prompt(j):
        return section_prompt(PROMPT_ZONE, views[j[3]], 'zones', j[4], zf2['rendered'], dot=f.get('display') == 'n.')

    def parse(j, r, k):
        return parse_labels(r, k, zf2['zones'])

    counter = CallCounter(f['cap'], calls_so_far(out))
    calls = {'main': run_jobs(out, REPAIRED['zones'][0], jobs(main, MODELS, REPAIRED['zones'][1]), prompt, parse,
                              counter, model_factory)}
    calls['reread'] = run_jobs(out, REPAIRED['zones_reread'][0], jobs(rr, ('minimax',), REPAIRED['zones_reread'][1]),
                               prompt, parse, counter, model_factory)
    res = {'row': f['row'], 'label': 'after repair, same sections', 'first_verdict': first['verdict'],
           'zones_freeze_2_sha256': ec.sha256(out / 'zones_freeze-2.json'), 'zones': zf2['zones'],
           'plan': first['repair']['plan'], 'calls': calls, 'calls_total': calls_so_far(out),
           'completed': not counter.capped, 'at': _now()}
    if counter.capped:
        res['note'] = f'the {f["cap"]} cap was reached during the repair: the first reading stands; repair not completed'
    else:
        second = reading(record, root, out, f, secs, paths, zf2['zones'], REPAIRED)
        v2 = dict(second['verdict'])
        v2['uncapped'], v2['verdict'] = v2['verdict'], cap_repaired(v2['verdict'])
        res.update({'zones_reading': strip(second['zones']), 'reread_zones': strip(second['rereads']['zones']),
                    'only_headings': second['only_headings'], 'figures': second['figures'],
                    'verdict_after_repair': v2})
        res['sequences_sha256'] = hand_off(record, root, out, secs, main, paths, zf['zone_sha256'],
                                           zf2['zone_sha256'])
    _write(out, 'results-repair.json', res)
    return res


def main(argv=None) -> int:
    """Stages of the MV-15 rerun under record ``moves_zones_2`` (``--gate``, the only one that runs; ``moves_zones``,
    the closed MV-10 record, is refused by every calling or writing stage, as is its folder)."""
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = {c: sub.add_parser(c) for c in ('freeze', 'smoke', 'dev', 'freeze-zones', 'main', 'read', 'repair')}
    s['freeze-zones'].add_argument('--zones', required=True, help='MV-10 only (closed); MV-15 pins its zone freeze')
    s['freeze'].add_argument('--counts-only', action='store_true', help='check and count; write nothing')
    s['freeze'].add_argument('--record-file', default=None, help='with --counts-only: the unconfirmed draft record')
    for c in s.values():
        c.add_argument('--root', required=True)
        c.add_argument('--out', required=True)
        c.add_argument('--gate', default=GATE_2, choices=(GATE_2, GATE))
        c.add_argument('--record-root', default=None, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.cmd == 'freeze-zones' or not (a.cmd == 'freeze' and a.counts_only):
        guard(a.out, a.gate)
    if a.cmd == 'freeze-zones':
        raise SystemExit('refused: freeze-zones is MV-10 only; MV-15 pins the zone freeze at its freeze')
    if a.cmd == 'freeze':
        got = (freeze(a.root, a.out, a.record_root, write=False) if a.gate == GATE else
               freeze_rerun(a.root, a.out, a.record_root, write=not a.counts_only, record_file=a.record_file))
        print(json.dumps({'eligible': got['eligible'], 'summary': got['summary'],
                          'planned_first_attempts': got['planned_first_attempts']}))
    elif a.cmd == 'smoke':
        print(json.dumps(smoke_stage(a.root, a.out, a.record_root)))
    elif a.cmd == 'dev':
        print(json.dumps(dev_stage(a.root, a.out, a.record_root)))
    elif a.cmd == 'main':
        print(json.dumps(main_stage(a.root, a.out, a.record_root)))
    elif a.cmd == 'read':
        got = read_stage(a.root, a.out, a.record_root)
        print(json.dumps({'verdict': got['verdict'], 'repair': got['repair']['due']}, default=float))
    else:
        got = repair_stage(a.root, a.out, a.record_root)
        print(json.dumps({'completed': got['completed'], 'after_repair': got.get('verdict_after_repair')},
                         default=float))
    return 0


if __name__ == '__main__':
    sys.exit(main())
