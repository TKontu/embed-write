"""OOD-06 (D-118): one repetition cut-off frozen from MV-117 alone, applied unchanged to OOD-04's
stored public scores. LLM-built and provisional; not a G-04 pass. CPU only, no model run.

Why: OOD-04's favourable verdict needed a cut-off refit on the public labels (D-023 audit of PR
#1649, finding M1). This row asks whether a cut-off taken from MV-117's private discovery labels
alone still works on the public documents. It is a rule-bound transfer, not a blind test: the
public outcome of some cut-offs is already in OOD-04's record.

Step 1 (commands ``fit-cutoff``, ``freeze``, ``verify-freeze``) reads only MV-117's stored score
table and its ``results.json`` (scores and labels; no pair text, never ``test_half``) and pins
OOD-04's stored score and label files by the SHA-256 of their raw bytes through
``os.path.realpath``. No Step 1 command parses an OOD-04 file.

Step 2 (command ``apply``; row OOD-06 Step 2 is the only caller, after the D-034 audit and merge)
joins OOD-04's stored scores with its labels and reports recall on paraphrases and specificity on
recap and on topical-overlap pairs at the frozen cut-offs, overall and for the arXiv and the
Gutenberg documents apart, with whole-document bootstrap intervals.

Connections: unwired by design; caller is this module's command line. The freeze pins
``CODE_FILES``; the module imports the standard library and numpy only, so that list is complete.
Scale: every input is a stored table (MV-117: 523 pairs; OOD-04: 828 pairs, 40 documents); the
bootstrap holds a 2,000 x 40 integer matrix.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
from typing import Any

import numpy as np

ROW = 'OOD-06'
GATE = 'd118_ood06_cutoff_transfer'
DECISION = 'D-118'
VERSION = 'd118-ood06-cutoff-transfer-v1'

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = Path('/work/embed-write/output/public-ood/ood06-r313')
MV117_DIR = Path('/work/embed-write/output/moves/mv117-r313')
OOD04_DIR = Path('/work/embed-write/output/public-ood-rd04')
RECORD_REL = 'experiments/preregistration/d118_ood06_cutoff_transfer.json'
MV117_RECORD_REL = 'experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json'
RECORD = REPO_ROOT / RECORD_REL
MV117_RECORD = REPO_ROOT / MV117_RECORD_REL

# Every project file this module's run imports (tests check that the module imports no other).
CODE_FILES: tuple[str, ...] = (
    'experiments/__init__.py',
    'experiments/d118_ood06_cutoff_transfer.py',
)
MV117_SCORE_FILE = 'fast_scores.npz'
MV117_RESULTS_FILE = 'results.json'
MV117_FILES: tuple[str, ...] = (MV117_SCORE_FILE, MV117_RESULTS_FILE)
OOD04_SCORE_FILE = 'fast_scores.npz'
OOD04_LABEL_FILE = 'pairs_manifest.json'
OOD04_FILES: tuple[str, ...] = (OOD04_SCORE_FILE, OOD04_LABEL_FILE)
STEP1_FILES: tuple[str, ...] = ('cutoffs.json', 'freeze.json')
STEP2_ONLY_FILES: tuple[str, ...] = ('results.json',)

# Raw-byte SHA-256 as stated in the tracked records of MV-117 (results record, section 7; Step 1
# record, "Pinned Hashes") and of OOD-04 (results record, section 12).
DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv117': {
        'fast_scores.npz': '5431a5e2f533b67204c7f8d6879a52d1db28cbbd339ee096a2aeab9614436e79',
        'results.json': '8bd2b132fddfa5baf5dcb9922b06d390bebc5187aa1e652db0deff6731f008b3',
    },
    'mv117_record': {
        'd112_rd02_redundancy_vs_recap_discovery.json':
            'a0e444b4dabdf824ed558525d30d5cbf277e7e62e09bddced85af1acecbd88c4',
    },
    'ood04': {
        'fast_scores.npz': 'bea4585fcd40e1a0f7d4147f03992aa445b4e8a0e1a04bb6e04e9a123158a8ef',
        'pairs_manifest.json': '4bb081cee2dc739a74bc507229ea9b0bd4971f6b04e25f6dd3923a8142f5ed51',
    },
}
OOD04_FREEZE_SHA256 = 'a5dec943a3ab0796846af8575d5632a6a32bb1b42736de7a449c6b7dad2b3c08'

# --- The arms -----------------------------------------------------------------------------------

PRIMARY_ARM = 'deberta_nli_bidir_min'
ARMS: tuple[str, ...] = ('deberta_nli_bidir_min', 'bge_cosine', 'factcg_bidir_min')
_NO_STORED_MODEL = (
    'MV-117 fitted this logistic model inside its evaluate stage and stored neither the model, nor '
    'fold models, nor its out-of-fold scores (results.json holds summaries only); it also takes '
    'mv84_role_cosine, which OOD-04 does not have. It cannot be formed without a refit.'
)
_NO_CUTOFF_TO_TRANSFER = (
    "Its operating point in MV-117 is the judge's own label (for slow_rd02_2m: that label on "
    'planted pairs and a mean score >= 0.5 on the others), fixed in frozen code and not fit on '
    'private labels. OOD-04 already applied it unchanged, so there is no cut-off to transfer; '
    "forming the arm would also open MV-117's verify journals, which hold model replies about "
    'private text.'
)
ARMS_LEFT_OUT: dict[str, str] = {
    'fast_rd_oof': _NO_STORED_MODEL,
    'two_layer_rd_oof': _NO_STORED_MODEL,
    'slow_rd02_qwen4': _NO_CUTOFF_TO_TRANSFER,
    'slow_rd02_qwen38': _NO_CUTOFF_TO_TRANSFER,
    'slow_rd02_2m': _NO_CUTOFF_TO_TRANSFER,
}

CLASSES: tuple[str, ...] = ('planted_repetition', 'intentional_recap', 'topical_overlap')
CLASS_OF_LETTER = {'A': 'planted_repetition', 'B': 'intentional_recap', 'C': 'topical_overlap'}
GENERATOR_ARMS: tuple[str, ...] = ('qwen4_35b', 'qwen38_27b')
NATURAL = 'natural'
MV117_KEY_RE = re.compile(r'^mv117_([ABC])_(\d{4,})::([A-Za-z0-9_]+)$')
OOD04_KEY_RE = re.compile(r'^(ood04_([ABC])_\d{4,})::([A-Za-z0-9_]+)$')
CUTOFF_KEY_RE = re.compile(r'cut[-_ ]?off|threshold', re.IGNORECASE)

# --- The bars and the verdict rule ----------------------------------------------------------------

# OOD-04 froze two bars that depend on a cut-off, both on point estimates: recap_specificity >= 0.80
# and topical_overlap_specificity >= 0.80 (its Step 1 record, line 38; RD02_MIN_RECAP_SPEC and
# RD02_MIN_TOPICAL_SPEC in its module). They are used unchanged.
RECAP_SPEC_BAR = 0.80
TOPICAL_SPEC_BAR = 0.80
# OOD-04 froze no bar for recall on paraphrases: on that side it has a ranking bar only
# (repetition_roc_auc >= 0.85, ci_lo >= 0.80), which no cut-off enters. The recall bar below is set
# in this row, at the level of OOD-04's two rate bars, before MV-117's scores were opened.
RECALL_BAR = 0.80

VERDICT_AXIS = 'ood06_cutoff_transfer_verdict'
TRANSFERS = 'cutoff_transfers'
TRANSFERS_IN_PART = 'cutoff_transfers_in_part'
DOES_NOT_TRANSFER = 'cutoff_does_not_transfer'
TRANSFER_VERDICTS: tuple[str, ...] = (TRANSFERS, TRANSFERS_IN_PART, DOES_NOT_TRANSFER)
PROSE_TRANSFERS = 'transfers_against_topical_overlap_recap_unmeasured'
PROSE_DOES_NOT_TRANSFER = 'does_not_transfer_against_topical_overlap_recap_unmeasured'
PROSE_READINGS: tuple[str, ...] = (PROSE_TRANSFERS, PROSE_DOES_NOT_TRANSFER)

STRATA: tuple[str, ...] = ('stem_arxiv', 'gutenberg_prose')
PROSE_STRATUM = 'gutenberg_prose'
SCOPES: tuple[str, ...] = ('all',) + STRATA
METRIC_OF_CLASS = {
    'planted_repetition': 'recall_paraphrase',
    'intentional_recap': 'recap_specificity',
    'topical_overlap': 'topical_overlap_specificity',
}
BOOT_SEED = 606100
BOOTSTRAP_DRAWS = 2000

# Pairs OOD-04 scored, from its results record (section 4): each must be met again by `apply`.
EXPECTED_POPULATION: dict[str, dict[str, int]] = {
    'all': {'docs': 40, 'planted_repetition': 480, 'intentional_recap': 108, 'topical_overlap': 240},
    'stem_arxiv': {'docs': 30, 'planted_repetition': 360, 'intentional_recap': 96, 'topical_overlap': 180},
    'gutenberg_prose': {'docs': 10, 'planted_repetition': 120, 'intentional_recap': 12, 'topical_overlap': 60},
}


def rule_spec() -> dict[str, Any]:
    """The arms, the cut-off rule, the bars and the verdict rule, as they are frozen."""
    return {
        'primary_arm': PRIMARY_ARM,
        'arms': list(ARMS),
        'arms_left_out': dict(ARMS_LEFT_OUT),
        'score_direction': 'a pair is flagged as a repetition when its score >= the cut-off',
        'cutoff_rule': {
            'order': 'for each arm, branch_1; if it gives nothing, branch_2',
            'branch_1': (
                "if MV-117's frozen record or its audited results.json names an operating cut-off "
                'for the arm, that value unchanged. Mechanically: a number stored under a key that '
                'matches "cut-off" or "threshold", on a path that also names the arm. Two '
                'different values, or a named value that is not a finite number, are refused.'
            ),
            'branch_2': (
                "otherwise the cut-off that maximizes Youden's J (recall on paraphrase pairs plus "
                "specificity on all non-paraphrase pairs minus one) on MV-117's stored scores for "
                "the arm against MV-117's own labels, all pairs once, ties to the higher cut-off, "
                'stored to full precision. Candidates are the observed scores; J is compared exactly, '
                'in integers.'
            ),
            'labels': (
                "the class letter MV-117's own code wrote into each pair key of fast_scores.npz "
                '(A planted repetition, label 1; B intentional recap and C topical overlap, label 0)'
            ),
            'inputs': ['mv117/fast_scores.npz', 'mv117/results.json', MV117_RECORD_REL],
            'out_of_fold': (
                'not applicable: the arms are stored scores that nothing was fit to produce; '
                'MV-117 stored no out-of-fold score and no fitted model'
            ),
        },
        'bars': {
            'recall_paraphrase_min': RECALL_BAR,
            'recap_specificity_min': RECAP_SPEC_BAR,
            'topical_overlap_specificity_min': TOPICAL_SPEC_BAR,
            'source': (
                "recap and topical-overlap specificity: OOD-04's frozen bars, unchanged "
                '(docs/discovery/d118-ood04-redundancy-generalization-r313.md, line 38). Recall on '
                "paraphrases: OOD-04 froze no such bar; set here at the level of its two rate bars, "
                "before MV-117's scores were opened."
            ),
        },
        'verdict_rule': {
            'axis': VERDICT_AXIS,
            'reads': 'the primary arm only, all 40 public documents, point estimates at the frozen cut-off',
            TRANSFERS: 'recall >= bar AND recap specificity >= bar AND topical-overlap specificity >= bar',
            TRANSFERS_IN_PART: 'recall >= bar AND exactly one of the two specificities >= its bar',
            DOES_NOT_TRANSFER: 'otherwise',
            'fail_closed': (
                'a figure that is None, NaN, infinite, a bool, not a number or outside [0, 1] '
                f'gives {DOES_NOT_TRANSFER}'
            ),
            'stratum_readings': {
                'stem_arxiv': 'the same three-way reading on the 30 arXiv documents',
                'gutenberg_prose': (
                    'recall and topical-overlap specificity only, on the 10 Gutenberg documents: '
                    f'{PROSE_TRANSFERS} when both clear their bars, else {PROSE_DOES_NOT_TRANSFER}'
                ),
            },
            'recap_in_prose': (
                'unmeasured whatever the figures (2 documents, 12 pairs): the figure is printed, '
                'tagged unmeasured, and no reading takes it as an input of its own. The summary '
                "reads recap specificity over all 108 recap pairs, as OOD-04's bar did; what it "
                'would read on the 96 arXiv pairs alone is reported beside it and is not a rule.'
            ),
            'other_arms': 'the same readings are reported for the other arms; the summary never reads them',
        },
        'bootstrap': {'draws': BOOTSTRAP_DRAWS, 'seed': BOOT_SEED, 'unit': 'whole document'},
        'population': {
            'expected': {k: dict(v) for k, v in EXPECTED_POPULATION.items()},
            'ood04_freeze_sha256': OOD04_FREEZE_SHA256,
            'rule': "every pair of OOD-04's fast_scores.npz once; apply refuses any other count",
        },
    }


# --- Files ----------------------------------------------------------------------------------------

def _sha256_file(path: Path | str) -> str:
    """SHA-256 of the raw bytes behind ``path`` (symlinks resolved); nothing is parsed."""
    h = hashlib.sha256()
    with open(os.path.realpath(str(path)), 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path | str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise SystemExit(f'refused: cannot read JSON at {path}: {error}') from error


def _atomic_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n'
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix='.tmp-', suffix='.json')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _code_hashes(repo_root: Path) -> dict[str, str]:
    return {rel: _sha256_file(Path(repo_root) / rel) for rel in CODE_FILES}


def _upstream_hashes(
    mv117_dir: Path, mv117_record: Path, ood04_dir: Path | None,
) -> dict[str, dict[str, str]]:
    got = {
        'mv117': {f: _sha256_file(Path(mv117_dir) / f) for f in MV117_FILES},
        'mv117_record': {Path(mv117_record).name: _sha256_file(mv117_record)},
    }
    if ood04_dir is not None:
        got['ood04'] = {f: _sha256_file(Path(ood04_dir) / f) for f in OOD04_FILES}
    return got


def _check_expected(got: dict[str, dict[str, str]], expected: dict[str, dict[str, str]]) -> None:
    for group, files in got.items():
        want = (expected or {}).get(group)
        if want != files:
            bad = sorted(f for f in files if (want or {}).get(f) != files[f]) or sorted(want or {})
            raise SystemExit(f'refused: upstream hash differs from the expected one for {group}: {bad}')


def _out_files(out: Path) -> list[str]:
    out = Path(out)
    if not out.is_dir():
        return []
    return sorted(p.name for p in out.iterdir())


# --- The cut-off rule -----------------------------------------------------------------------------

def labels_from_mv117_pair_keys(keys: Any) -> tuple[np.ndarray, list[str]]:
    """Label and class of each MV-117 pair, read from the class letter in its key; no text is opened."""
    seen: set[str] = set()
    y: list[int] = []
    classes: list[str] = []
    for raw in keys:
        key = str(raw)
        m = MV117_KEY_RE.match(key)
        if m is None:
            raise SystemExit('refused: a pair key of the MV-117 score table has an unknown form')
        if key in seen:
            raise SystemExit('refused: a pair of the MV-117 score table appears twice')
        seen.add(key)
        letter, suffix = m.group(1), m.group(3)
        if (letter == 'A') != (suffix in GENERATOR_ARMS) or (letter != 'A' and suffix != NATURAL):
            raise SystemExit('refused: a pair key of the MV-117 score table mixes class and source')
        classes.append(CLASS_OF_LETTER[letter])
        y.append(1 if letter == 'A' else 0)
    return np.asarray(y, dtype=np.int8), classes


def _checked_scores(scores: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float64)
    lab = np.asarray(y)
    if s.ndim != 1 or lab.ndim != 1 or s.size == 0 or s.size != lab.size:
        raise SystemExit('refused: scores and labels must be two equal, nonempty columns')
    if not np.all(np.isfinite(s)):
        raise SystemExit('refused: a score is not a finite number')
    if not np.all((lab == 0) | (lab == 1)):
        raise SystemExit('refused: a label is neither 0 nor 1')
    lab = lab.astype(np.int8)
    if int(lab.sum()) == 0 or int(lab.sum()) == lab.size:
        raise SystemExit('refused: the labels hold one class only')
    return s, lab


def youden_cutoff(scores: Any, y: Any) -> dict[str, Any]:
    """Branch 2: the observed score that maximizes Youden's J; ties go to the higher cut-off.

    A pair is flagged when ``score >= cutoff``. Between two neighbouring observed scores every
    cut-off flags the same pairs, and the highest of them is the upper observed score, so the
    candidates are the observed scores. J = tp/P + tn/N - 1 is compared as the integer
    tp*N + tn*P, so a tie is exact.
    """
    s, lab = _checked_scores(scores, y)
    pos = np.sort(s[lab == 1])
    neg = np.sort(s[lab == 0])
    n_pos, n_neg = int(pos.size), int(neg.size)
    best_obj, best_c, best_tp, best_tn, n_tied = -1, None, 0, 0, 0
    candidates = np.unique(s)  # ascending, so a later equal maximum is the higher cut-off
    for c in candidates:
        tp = n_pos - int(np.searchsorted(pos, c, side='left'))
        tn = int(np.searchsorted(neg, c, side='left'))
        obj = tp * n_neg + tn * n_pos
        if obj > best_obj:
            best_obj, n_tied = obj, 1
            best_c, best_tp, best_tn = float(c), tp, tn
        elif obj == best_obj:
            n_tied += 1
            best_c, best_tp, best_tn = float(c), tp, tn
    assert best_c is not None
    return {
        'cutoff': best_c,
        'cutoff_hex': best_c.hex(),
        'youden_j': best_tp / n_pos + best_tn / n_neg - 1.0,
        'recall': best_tp / n_pos,
        'specificity': best_tn / n_neg,
        'n_tied_maxima': n_tied,
        'n_distinct_scores': int(candidates.size),
        'n_positive': n_pos,
        'n_negative': n_neg,
    }


def find_named_cutoff(arm: str, sources: dict[str, Any]) -> dict[str, Any] | None:
    """Branch 1: an operating cut-off that MV-117's record or results.json names for ``arm``.

    A hit is a leaf whose path holds a key matching ``CUTOFF_KEY_RE`` and a key that names the arm.
    A hit must be a finite number (never a bool); several hits must agree.
    """
    hits: list[tuple[str, Any]] = []

    def walk(obj: Any, keys: tuple[str, ...], source: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, keys + (str(k),), source)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v, keys, source)
        elif any(arm in k for k in keys) and any(CUTOFF_KEY_RE.search(k) for k in keys):
            hits.append((f'{source}:{"/".join(keys)}', obj))

    for source in sorted(sources):
        walk(sources[source], (), source)
    if not hits:
        return None
    values: set[float] = set()
    for where, value in hits:
        if type(value) not in (int, float) or not math.isfinite(float(value)):
            raise SystemExit(f'refused: the cut-off named for {arm} at {where} is not a finite number')
        values.add(float(value))
    if len(values) != 1:
        raise SystemExit(f'refused: {len(values)} different cut-offs are named for {arm}')
    cutoff = values.pop()
    locations = sorted(where for where, _ in hits)
    return {'cutoff': cutoff, 'cutoff_hex': cutoff.hex(), 'where': locations[0], 'all_locations': locations}


def _rates_at_cutoff(scores: np.ndarray, classes: list[str], cutoff: float) -> dict[str, Any]:
    flagged = np.asarray(scores, dtype=np.float64) >= float(cutoff)
    cls = np.asarray(classes, dtype=object)
    out: dict[str, Any] = {'n': {}}
    for c in CLASSES:
        mask = cls == c
        n = int(mask.sum())
        correct = int(flagged[mask].sum()) if c == 'planted_repetition' else int((~flagged[mask]).sum())
        out['n'][c] = n
        out[METRIC_OF_CLASS[c]] = (correct / n) if n else None
    neg = cls != 'planted_repetition'
    n_neg = int(neg.sum())
    out['non_paraphrase_specificity'] = (int((~flagged[neg]).sum()) / n_neg) if n_neg else None
    if out['recall_paraphrase'] is not None and out['non_paraphrase_specificity'] is not None:
        out['youden_j'] = out['recall_paraphrase'] + out['non_paraphrase_specificity'] - 1.0
    else:
        out['youden_j'] = None
    return out


def _resolve_expected(expected_sha256: dict[str, dict[str, str]] | None) -> dict[str, dict[str, str]]:
    return DEFAULT_EXPECTED_SHA256 if expected_sha256 is None else expected_sha256


def fit_cutoff(
    out: Path = OUT,
    mv117_dir: Path = MV117_DIR,
    *,
    mv117_record: Path | None = None,
    expected_sha256: dict[str, dict[str, str]] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Step 1: one cut-off for each arm from MV-117's stored scores and labels. Opens no OOD-04 file."""
    out = Path(out)
    repo_root = REPO_ROOT if repo_root is None else Path(repo_root)
    mv117_record = MV117_RECORD if mv117_record is None else Path(mv117_record)
    present = _out_files(out)
    if present:
        raise SystemExit(f'refused: {out} already holds {present}; the cut-offs are fit once')
    started = _utc_now()
    inputs = _upstream_hashes(Path(mv117_dir), mv117_record, None)
    _check_expected(inputs, {k: _resolve_expected(expected_sha256).get(k) for k in inputs})

    sources = {
        'mv117/results.json': _load_json(Path(mv117_dir) / MV117_RESULTS_FILE),
        'mv117 record': _load_json(mv117_record),
    }
    with np.load(Path(mv117_dir) / MV117_SCORE_FILE, allow_pickle=False) as table:
        missing = [k for k in ('pair_keys',) + ARMS if k not in table.files]
        if missing:
            raise SystemExit(f'refused: the MV-117 score table lacks {missing}')
        keys = [str(k) for k in table['pair_keys']]
        scores = {arm: np.asarray(table[arm], dtype=np.float64) for arm in ARMS}
    y, classes = labels_from_mv117_pair_keys(keys)

    arms_out: dict[str, Any] = {}
    for arm in ARMS:
        s, lab = _checked_scores(scores[arm], y)
        named = find_named_cutoff(arm, sources)
        if named is not None:
            entry: dict[str, Any] = {
                'branch': 'named_operating_cutoff',
                'cutoff': named['cutoff'],
                'cutoff_hex': named['cutoff_hex'],
                'where': named['where'],
                'all_locations': named['all_locations'],
            }
        else:
            fit = youden_cutoff(s, lab)
            entry = {
                'branch': 'youden_j',
                'cutoff': fit['cutoff'],
                'cutoff_hex': fit['cutoff_hex'],
                'where': 'mv117/fast_scores.npz, all pairs once',
                'n_tied_maxima': fit['n_tied_maxima'],
                'n_distinct_scores': fit['n_distinct_scores'],
            }
        entry['mv117_at_cutoff'] = _rates_at_cutoff(s, classes, entry['cutoff'])
        arms_out[arm] = entry

    cutoffs = {
        'row': ROW,
        'gate': GATE,
        'version': VERSION,
        'step': 'fit-cutoff',
        'started_at_utc': started,
        'primary_arm': PRIMARY_ARM,
        'n_pairs': len(keys),
        'n_by_class': {c: int(sum(1 for x in classes if x == c)) for c in CLASSES},
        'inputs_sha256': inputs,
        'code_sha256': _code_hashes(repo_root),
        'numpy_version': np.__version__,
        'python_version': platform.python_version(),
        'ood04_files_opened': False,
        'arms': arms_out,
    }
    _atomic_json(out / 'cutoffs.json', cutoffs)
    return cutoffs


# --- Freeze ---------------------------------------------------------------------------------------

def _frozen_cutoffs(cutoffs: dict[str, Any]) -> dict[str, Any]:
    arms = cutoffs.get('arms') if isinstance(cutoffs, dict) else None
    if not isinstance(arms, dict) or sorted(arms) != sorted(ARMS):
        raise SystemExit('refused: cutoffs.json does not hold exactly the frozen arms')
    frozen: dict[str, Any] = {}
    for arm in ARMS:
        entry = arms[arm]
        value = entry.get('cutoff') if isinstance(entry, dict) else None
        if type(value) not in (int, float) or not math.isfinite(float(value)):
            raise SystemExit(f'refused: the cut-off of {arm} is not a finite number')
        if entry.get('branch') not in ('named_operating_cutoff', 'youden_j'):
            raise SystemExit(f'refused: the cut-off of {arm} names no branch of the rule')
        if float.fromhex(str(entry.get('cutoff_hex'))) != float(value):
            raise SystemExit(f'refused: the two stored forms of the cut-off of {arm} differ')
        frozen[arm] = {
            'cutoff': float(value),
            'cutoff_hex': entry['cutoff_hex'],
            'branch': entry['branch'],
            'where': entry.get('where'),
            'mv117_at_cutoff': entry.get('mv117_at_cutoff'),
        }
    return frozen


def step2_commands(out: Path = OUT, record_rel: str = RECORD_REL) -> dict[str, str]:
    prefix = (
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
        'PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python '
        f'-m experiments.{GATE}'
    )
    tail = f'--out {out} --record {record_rel}'
    return {
        'verify-freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write OOD-06 verify-freeze (thread cap 2)" '
            f'-- {prefix} verify-freeze {tail}'
        ),
        'apply': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 3m -n "embed-write OOD-06 Step 2 apply (thread cap 2)" '
            f'-- {prefix} apply {tail}'
        ),
    }


def freeze(
    out: Path = OUT,
    mv117_dir: Path = MV117_DIR,
    ood04_dir: Path = OOD04_DIR,
    *,
    mv117_record: Path | None = None,
    record_path: Path | None = None,
    expected_sha256: dict[str, dict[str, str]] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Step 1: pin the cut-offs, the rule, the code and every input. OOD-04 files are hashed, not parsed."""
    out = Path(out)
    repo_root = REPO_ROOT if repo_root is None else Path(repo_root)
    mv117_record = MV117_RECORD if mv117_record is None else Path(mv117_record)
    record_path = RECORD if record_path is None else Path(record_path)
    present = _out_files(out)
    if present != ['cutoffs.json']:
        raise SystemExit(f'refused: freeze needs exactly cutoffs.json in {out}, found {present}')

    upstream = _upstream_hashes(Path(mv117_dir), mv117_record, Path(ood04_dir))
    _check_expected(upstream, _resolve_expected(expected_sha256))
    code = _code_hashes(repo_root)
    cutoffs = _load_json(out / 'cutoffs.json')
    if cutoffs.get('version') != VERSION:
        raise SystemExit('refused: cutoffs.json is of another version')
    if cutoffs.get('code_sha256') != code:
        raise SystemExit('refused: the code has changed since the cut-offs were fit')
    if cutoffs.get('inputs_sha256') != {k: upstream[k] for k in ('mv117', 'mv117_record')}:
        raise SystemExit("refused: MV-117's inputs have changed since the cut-offs were fit")

    freeze_obj = {
        'status': 'frozen',
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'frozen_at_utc': _utc_now(),
        'cutoffs_fit_started_at_utc': cutoffs.get('started_at_utc'),
        'provisional': True,
        'llm_built': True,
        'not_g04_pass': True,
        'step2_run': False,
        'ood04_files_parsed': False,
        'private_text_opened': False,
        'test_half_touched': False,
        'model_runs': 0,
        'gpu_runs': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'rule': rule_spec(),
        'cutoffs': _frozen_cutoffs(cutoffs),
        'cutoffs_sha256': _sha256_file(out / 'cutoffs.json'),
        'code_sha256': code,
        'upstream_sha256': upstream,
        'numpy_version': np.__version__,
        'python_version': platform.python_version(),
        'step2_commands': step2_commands(),
    }
    _atomic_json(out / 'freeze.json', freeze_obj)
    record = dict(freeze_obj)
    record['freeze_sha256'] = _sha256_file(out / 'freeze.json')
    _atomic_json(record_path, record)
    return freeze_obj


def write_rule_record(record_path: Path | None = None) -> dict[str, Any]:
    """The tracked record as it stands before any score is opened: the rule, the arms and the bars."""
    record_path = RECORD if record_path is None else Path(record_path)
    record = {
        'status': 'rule_fixed_cutoffs_pending',
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'rule': rule_spec(),
        'cutoffs': None,
    }
    _atomic_json(record_path, record)
    return record


def verify_freeze(
    out: Path = OUT,
    mv117_dir: Path = MV117_DIR,
    ood04_dir: Path = OOD04_DIR,
    *,
    mv117_record: Path | None = None,
    record_path: Path | None = None,
    expected_sha256: dict[str, dict[str, str]] | None = None,
    repo_root: Path | None = None,
    allow_step2_outputs: bool = False,
) -> dict[str, Any]:
    """Refuse unless the folder, the code, the inputs, the cut-offs and the record are as frozen."""
    out = Path(out)
    repo_root = REPO_ROOT if repo_root is None else Path(repo_root)
    mv117_record = MV117_RECORD if mv117_record is None else Path(mv117_record)
    record_path = RECORD if record_path is None else Path(record_path)

    files = _out_files(out)
    allowed = set(STEP1_FILES) | (set(STEP2_ONLY_FILES) if allow_step2_outputs else set())
    extra = sorted(set(files) - allowed)
    missing = sorted(set(STEP1_FILES) - set(files))
    if extra:
        raise SystemExit(f'refused: unexpected file in {out}: {extra}')
    if missing:
        raise SystemExit(f'refused: missing file in {out}: {missing}')

    frz = _load_json(out / 'freeze.json')
    if not isinstance(frz, dict) or frz.get('status') != 'frozen' or frz.get('version') != VERSION:
        raise SystemExit('refused: freeze.json is not a freeze of this version')
    if frz.get('rule') != rule_spec():
        raise SystemExit("refused: the rule in freeze.json differs from the code's rule")
    code = _code_hashes(repo_root)
    if frz.get('code_sha256') != code:
        raise SystemExit('refused: code has changed since freeze.json')
    upstream = _upstream_hashes(Path(mv117_dir), mv117_record, Path(ood04_dir))
    if frz.get('upstream_sha256') != upstream:
        raise SystemExit('refused: an upstream file has changed since freeze.json')
    _check_expected(upstream, _resolve_expected(expected_sha256))

    if frz.get('cutoffs_sha256') != _sha256_file(out / 'cutoffs.json'):
        raise SystemExit('refused: cutoffs.json has changed since freeze.json')
    if frz.get('cutoffs') != _frozen_cutoffs(_load_json(out / 'cutoffs.json')):
        raise SystemExit('refused: a cut-off in freeze.json differs from cutoffs.json')

    freeze_sha = _sha256_file(out / 'freeze.json')
    if not Path(record_path).is_file():
        raise SystemExit(f'refused: the record {record_path} is missing')
    rec = _load_json(record_path)
    if not isinstance(rec, dict) or rec.get('freeze_sha256') != freeze_sha:
        raise SystemExit('refused: the record does not carry the hash of freeze.json')
    if {k: v for k, v in rec.items() if k != 'freeze_sha256'} != frz:
        raise SystemExit('refused: the record differs from freeze.json')

    return {
        'ok': True,
        'files': files,
        'freeze_sha256': freeze_sha,
        'cutoffs': {arm: frz['cutoffs'][arm]['cutoff'] for arm in ARMS},
        'code_sha256': code,
        'upstream_sha256': upstream,
        'numpy_version_frozen': frz.get('numpy_version'),
        'numpy_version_now': np.__version__,
        'numpy_version_matches': frz.get('numpy_version') == np.__version__,
    }


# --- The verdict rule -----------------------------------------------------------------------------

def _valid_rate(x: Any) -> bool:
    return type(x) in (int, float) and math.isfinite(float(x)) and 0.0 <= float(x) <= 1.0


def transfer_verdict(recall: Any, recap_specificity: Any, topical_specificity: Any) -> str:
    """Three-way reading of one cut-off against the three bars; fails closed."""
    if not (_valid_rate(recall) and _valid_rate(recap_specificity) and _valid_rate(topical_specificity)):
        return DOES_NOT_TRANSFER
    if recall < RECALL_BAR:
        return DOES_NOT_TRANSFER
    recap_ok = recap_specificity >= RECAP_SPEC_BAR
    topical_ok = topical_specificity >= TOPICAL_SPEC_BAR
    if recap_ok and topical_ok:
        return TRANSFERS
    if recap_ok != topical_ok:
        return TRANSFERS_IN_PART
    return DOES_NOT_TRANSFER


def prose_reading(recall: Any, topical_specificity: Any) -> str:
    """Reading for the prose documents: recap is unmeasured there, so it is not an input."""
    if not (_valid_rate(recall) and _valid_rate(topical_specificity)):
        return PROSE_DOES_NOT_TRANSFER
    if recall >= RECALL_BAR and topical_specificity >= TOPICAL_SPEC_BAR:
        return PROSE_TRANSFERS
    return PROSE_DOES_NOT_TRANSFER


def _point(arms: Any, arm: str, scope: str, metric: str) -> Any:
    try:
        return arms[arm][scope][metric]['point']
    except (KeyError, TypeError, IndexError):
        return None


def _readings(arms: Any, arm: str) -> dict[str, str]:
    def three(scope: str) -> str:
        return transfer_verdict(
            _point(arms, arm, scope, 'recall_paraphrase'),
            _point(arms, arm, scope, 'recap_specificity'),
            _point(arms, arm, scope, 'topical_overlap_specificity'),
        )
    return {
        'all': three('all'),
        'stem_arxiv': three('stem_arxiv'),
        PROSE_STRATUM: prose_reading(
            _point(arms, arm, PROSE_STRATUM, 'recall_paraphrase'),
            _point(arms, arm, PROSE_STRATUM, 'topical_overlap_specificity'),
        ),
    }


def evaluate_verdicts(arms: Any) -> dict[str, Any]:
    """One summary axis for the primary arm, the same reading for each stratum, other arms beside it."""
    primary = _readings(arms, PRIMARY_ARM)
    return {
        VERDICT_AXIS: primary['all'],
        'primary_arm': PRIMARY_ARM,
        'stratum_readings': {s: primary[s] for s in STRATA},
        'recap_in_prose': 'unmeasured',
        'other_arm_readings': {arm: _readings(arms, arm) for arm in ARMS if arm != PRIMARY_ARM},
    }


# --- Step 2: apply --------------------------------------------------------------------------------

def _doc_bootstrap_counts(n_docs: int, n_draws: int, seed: int) -> np.ndarray:
    """How often each document is drawn, for each draw: documents are resampled whole."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_docs, size=(n_draws, n_docs))
    counts = np.zeros((n_draws, n_docs), dtype=np.int64)
    for b in range(n_draws):
        counts[b] = np.bincount(draws[b], minlength=n_docs)
    return counts


def _cell(correct_by_doc: np.ndarray, total_by_doc: np.ndarray, counts: np.ndarray, status: str) -> dict[str, Any]:
    n = int(total_by_doc.sum())
    k = int(correct_by_doc.sum())
    den = counts @ total_by_doc
    num = counts @ correct_by_doc
    valid = den > 0
    cell: dict[str, Any] = {
        'point': (k / n) if n else None,
        'ci_lo': None,
        'ci_hi': None,
        'n_valid_draws': int(valid.sum()),
        'n_pairs': n,
        'n_correct': k,
        'status': status if n else 'no_pairs',
    }
    if n and bool(valid.any()):
        vals = num[valid] / den[valid]
        cell['ci_lo'] = float(np.percentile(vals, 2.5))
        cell['ci_hi'] = float(np.percentile(vals, 97.5))
    return cell


def _load_public_rows(
    ood04_dir: Path, expected_ood04_freeze_sha256: str,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], list[str], dict[str, str]]:
    manifest = _load_json(Path(ood04_dir) / OOD04_LABEL_FILE)
    if not isinstance(manifest, dict):
        raise SystemExit("refused: OOD-04's manifest is not an object")
    all_docs = [str(d) for d in manifest.get('all_docs') or []]
    sd_of_doc = {str(k): str(v) for k, v in (manifest.get('super_domain_of_doc') or {}).items()}
    if not all_docs or len(set(all_docs)) != len(all_docs) or sorted(all_docs) != sorted(sd_of_doc):
        raise SystemExit("refused: OOD-04's manifest does not list each document once with its stratum")
    if any(sd not in STRATA for sd in sd_of_doc.values()):
        raise SystemExit("refused: OOD-04's manifest names an unknown stratum")
    items_by_id: dict[str, dict[str, Any]] = {}
    for it in manifest.get('items') or []:
        iid = str(it.get('item_id'))
        if iid in items_by_id:
            raise SystemExit("refused: an item of OOD-04's manifest appears twice")
        items_by_id[iid] = it

    with np.load(Path(ood04_dir) / OOD04_SCORE_FILE, allow_pickle=False) as table:
        need = ('freeze_sha256', 'pair_keys', 'pair_ids', 'doc_ids') + ARMS
        missing = [k for k in need if k not in table.files]
        if missing:
            raise SystemExit(f"refused: OOD-04's score table lacks {missing}")
        table_freeze = str(table['freeze_sha256'])
        keys = [str(x) for x in table['pair_keys']]
        pids = [str(x) for x in table['pair_ids']]
        dids = [str(x) for x in table['doc_ids']]
        scores = {arm: np.asarray(table[arm], dtype=np.float64) for arm in ARMS}
    if not (table_freeze == str(manifest.get('freeze_sha256')) == expected_ood04_freeze_sha256):
        raise SystemExit("refused: OOD-04's score table and manifest do not carry the expected freeze hash")
    n = len(keys)
    if not n or len(pids) != n or len(dids) != n or any(scores[a].shape != (n,) for a in ARMS):
        raise SystemExit("refused: the columns of OOD-04's score table differ in length")
    if len(set(keys)) != n:
        raise SystemExit("refused: a pair of OOD-04's score table appears twice")
    for arm in ARMS:
        if not np.all(np.isfinite(scores[arm])):
            raise SystemExit(f"refused: a score of {arm} in OOD-04's table is not a finite number")

    rows: list[dict[str, Any]] = []
    for key, pid, did in zip(keys, pids, dids):
        m = OOD04_KEY_RE.match(key)
        it = items_by_id.get(pid)
        if m is None or m.group(1) != pid or it is None:
            raise SystemExit("refused: a pair of OOD-04's score table has no item in its manifest")
        letter, suffix = m.group(2), m.group(3)
        true_class = CLASS_OF_LETTER[letter]
        label = it.get('label')
        if (
            str(it.get('doc')) != did
            or sd_of_doc.get(did) is None
            or str(it.get('super_domain')) != sd_of_doc[did]
            or it.get('true_class') != true_class
            or type(label) is not int
            or label != (1 if letter == 'A' else 0)
            or (letter == 'A') != (suffix in GENERATOR_ARMS)
            or (letter != 'A' and suffix != NATURAL)
        ):
            raise SystemExit("refused: a pair of OOD-04's score table disagrees with its manifest")
        rows.append({'doc': did, 'stratum': sd_of_doc[did], 'true_class': true_class})
    return rows, scores, all_docs, sd_of_doc


def _population(rows: list[dict[str, Any]], all_docs: list[str], sd_of_doc: dict[str, str]) -> dict[str, dict[str, int]]:
    pop: dict[str, dict[str, int]] = {}
    for scope in SCOPES:
        docs = [d for d in all_docs if scope == 'all' or sd_of_doc[d] == scope]
        row = {'docs': len(docs)}
        for c in CLASSES:
            row[c] = sum(1 for r in rows if r['true_class'] == c and (scope == 'all' or r['stratum'] == scope))
        pop[scope] = row
    return pop


def apply(
    out: Path = OUT,
    mv117_dir: Path = MV117_DIR,
    ood04_dir: Path = OOD04_DIR,
    *,
    mv117_record: Path | None = None,
    record_path: Path | None = None,
    expected_sha256: dict[str, dict[str, str]] | None = None,
    repo_root: Path | None = None,
    expected_population: dict[str, dict[str, int]] | None = None,
    expected_ood04_freeze_sha256: str = OOD04_FREEZE_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Step 2: the frozen cut-offs on OOD-04's stored public scores; nothing is fit here."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv117_dir=mv117_dir, ood04_dir=ood04_dir, mv117_record=mv117_record,
        record_path=record_path, expected_sha256=expected_sha256, repo_root=repo_root,
        allow_step2_outputs=True,
    )
    frz = _load_json(out / 'freeze.json')
    cutoffs = {arm: frz['cutoffs'][arm] for arm in ARMS}

    rows, scores, all_docs, sd_of_doc = _load_public_rows(Path(ood04_dir), expected_ood04_freeze_sha256)
    population = _population(rows, all_docs, sd_of_doc)
    want = EXPECTED_POPULATION if expected_population is None else expected_population
    if population != want:
        raise SystemExit(f'refused: the public population differs from the frozen one: {population}')

    doc_of_row = [r['doc'] for r in rows]
    class_of_row = np.asarray([r['true_class'] for r in rows], dtype=object)
    arms_out: dict[str, Any] = {arm: {} for arm in ARMS}
    for scope in SCOPES:
        docs = [d for d in all_docs if scope == 'all' or sd_of_doc[d] == scope]
        index = {d: i for i, d in enumerate(docs)}
        in_scope = np.asarray([d in index for d in doc_of_row], dtype=bool)
        doc_idx = np.asarray([index.get(d, 0) for d in doc_of_row], dtype=np.int64)
        counts = _doc_bootstrap_counts(len(docs), int(bootstrap_draws), BOOT_SEED)
        for arm in ARMS:
            flagged = scores[arm] >= float(cutoffs[arm]['cutoff'])
            cells: dict[str, Any] = {}
            for c in CLASSES:
                mask = in_scope & (class_of_row == c)
                correct = flagged if c == 'planted_repetition' else ~flagged
                total_by_doc = np.bincount(doc_idx[mask], minlength=len(docs)).astype(np.int64)
                correct_by_doc = np.bincount(doc_idx[mask & correct], minlength=len(docs)).astype(np.int64)
                unmeasured = scope == PROSE_STRATUM and c == 'intentional_recap'
                cells[METRIC_OF_CLASS[c]] = _cell(
                    correct_by_doc, total_by_doc, counts, 'unmeasured' if unmeasured else 'measured',
                )
            arms_out[arm][scope] = cells

    verdicts = evaluate_verdicts(arms_out)
    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'step': 'apply',
        'provisional': True,
        'llm_built': True,
        'not_g04_pass': True,
        'freeze_sha256': ver['freeze_sha256'],
        'numpy_version': np.__version__,
        'numpy_version_matches_freeze': ver['numpy_version_matches'],
        'bootstrap': {'draws': int(bootstrap_draws), 'seed': BOOT_SEED, 'unit': 'whole document'},
        'bars': {
            'recall_paraphrase_min': RECALL_BAR,
            'recap_specificity_min': RECAP_SPEC_BAR,
            'topical_overlap_specificity_min': TOPICAL_SPEC_BAR,
        },
        'cutoffs': {
            arm: {'cutoff': cutoffs[arm]['cutoff'], 'cutoff_hex': cutoffs[arm]['cutoff_hex'],
                  'branch': cutoffs[arm]['branch']}
            for arm in ARMS
        },
        'population': population,
        'arms': arms_out,
        'verdicts': verdicts,
        'not_a_rule': {
            'summary_if_recap_were_read_on_arxiv_pairs_only': transfer_verdict(
                _point(arms_out, PRIMARY_ARM, 'all', 'recall_paraphrase'),
                _point(arms_out, PRIMARY_ARM, 'stem_arxiv', 'recap_specificity'),
                _point(arms_out, PRIMARY_ARM, 'all', 'topical_overlap_specificity'),
            ),
        },
    }
    _atomic_json(out / 'results.json', results)
    return results


# --- Command line ---------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='OOD-06: a repetition cut-off transferred, not refit')
    sub = parser.add_subparsers(dest='cmd', required=True)
    for name in ('fit-cutoff', 'freeze', 'verify-freeze', 'apply'):
        p = sub.add_parser(name)
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv117-dir', type=Path, default=MV117_DIR)
        p.add_argument('--ood04-dir', type=Path, default=OOD04_DIR)
        p.add_argument('--mv117-record', type=Path, default=None)
        p.add_argument('--record', type=Path, default=None)
    args = parser.parse_args(argv)

    expected = DEFAULT_EXPECTED_SHA256
    repo_root = REPO_ROOT
    mv117_record = args.mv117_record if args.mv117_record is not None else repo_root / MV117_RECORD_REL
    record = args.record if args.record is not None else repo_root / RECORD_REL
    common = dict(mv117_record=mv117_record, expected_sha256=expected, repo_root=repo_root)
    if args.cmd == 'fit-cutoff':
        got = fit_cutoff(out=args.out, mv117_dir=args.mv117_dir, **common)
        shown: Any = {
            'ok': True, 'started_at_utc': got['started_at_utc'], 'n_pairs': got['n_pairs'],
            'n_by_class': got['n_by_class'], 'arms': got['arms'],
        }
    elif args.cmd == 'freeze':
        got = freeze(out=args.out, mv117_dir=args.mv117_dir, ood04_dir=args.ood04_dir,
                     record_path=record, **common)
        shown = {
            'ok': True, 'frozen_at_utc': got['frozen_at_utc'],
            'freeze_sha256': _sha256_file(Path(args.out) / 'freeze.json'),
            'cutoffs': {arm: got['cutoffs'][arm]['cutoff'] for arm in ARMS},
            'cutoffs_sha256': got['cutoffs_sha256'], 'code_sha256': got['code_sha256'],
            'upstream_sha256': got['upstream_sha256'],
        }
    elif args.cmd == 'verify-freeze':
        shown = verify_freeze(out=args.out, mv117_dir=args.mv117_dir, ood04_dir=args.ood04_dir,
                              record_path=record, **common)
    else:
        got = apply(out=args.out, mv117_dir=args.mv117_dir, ood04_dir=args.ood04_dir,
                    record_path=record, **common)
        shown = {'ok': True, 'freeze_sha256': got['freeze_sha256'], 'population': got['population'],
                 'cutoffs': got['cutoffs'], 'verdicts': got['verdicts'], 'not_a_rule': got['not_a_rule']}
    print(json.dumps(shown, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
