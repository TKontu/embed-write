"""D-206 / D-201 Public-Only ModernBERT-large Training, 3-Arm Ablation, Calibration & OOD Eval.

Caller: its own command line (unwired by design in product code; changes zero flags, gates, or
defaults per I6; offline local models only per I9; $0.00 USD cloud spend)::

    python -m experiments.d206_public_modernbert_train train-folds --arm A3_section_span_soft_split --seed 202601 --folds 0,1,2 --out DIR
    python -m experiments.d206_public_modernbert_train select-arm --out DIR
    python -m experiments.d206_public_modernbert_train calibrate --out DIR
    python -m experiments.d206_public_modernbert_train train-full --seed 202610 --epochs 8 --out DIR
    python -m experiments.d206_public_modernbert_train select-prod --out DIR
    python -m experiments.d206_public_modernbert_train eval-ood --out DIR

Strict provenance & isolation (D-201 item 1, I9):
- Reads ONLY verified open-license public documents (80 train/CV docs + 40 disjoint OOD docs).
- Programmatically verifies 0 doc overlap, 100% ALLOWED_LICENSES, and 0 private doc-ID markers.
- Heavy libraries (torch, transformers, safetensors, numpy) are imported lazily inside functions.
- Basis: LLM-built / public-only provisional (expert_count = 0, cloud_spend_usd = 0.0).
- All gitignored output JSON files are written with mode 0o600 and sanitized (zero raw prose,
  zero private tokens or paths).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import time
from typing import Any

MAIN_OUTPUT = Path('/work/embed-write/output')
DEFAULT_TRAIN_TABLE = MAIN_OUTPUT / 'd201-public-labels-r313' / 'table-public-train.jsonl'
DEFAULT_TRAIN_SECTIONS = MAIN_OUTPUT / 'd201-public-labels-r313' / 'sections-selected.jsonl'
DEFAULT_TRAIN_MANIFEST = MAIN_OUTPUT / 'public-mv127' / 'manifest.json'
DEFAULT_OOD_SECTIONS = MAIN_OUTPUT / 'public-ood-eval' / 'sections.jsonl'
DEFAULT_OOD_MANIFEST = MAIN_OUTPUT / 'public-ood-eval' / 'manifest.json'
DEFAULT_OOD_TABLE = MAIN_OUTPUT / 'moves' / 'mv134-r313' / 'table-public.jsonl'
DEFAULT_BACKBONE_DIR = Path('/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13')
DEFAULT_OUT_DIR = MAIN_OUTPUT / 'd206-public-modernbert-r313'

# Canonical D-161 / d132 role order with 'other' at index 8.
ROLES: tuple[str, ...] = (
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'compare_or_contrast',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
    'provide_background_or_context',
)
ROLE_CLASSES: tuple[str, ...] = (*ROLES, 'other')
ROLE_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(ROLE_CLASSES)}
NUM_ROLES: int = len(ROLE_CLASSES)

MARKS: tuple[str, ...] = (
    'hedged',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
    'states_own_conclusion',
)
NUM_MARKS: int = len(MARKS)

ALLOWED_LICENSES: frozenset[str] = frozenset({
    'CC BY 4.0',
    'CC BY-SA 4.0',
    'Public Domain (Project Gutenberg)',
})
PRIVATE_DOC_MARKERS: tuple[str, ...] = (
    'mv33', 'mv-33', 'mv40', 'mv-40', 'mv84', 'mv-84',
    'mv122', 'mv-122', 'mv123', 'mv-123', 'mv135', 'mv-135',
    'test_half', 'private',
)
PROSE_FORBIDDEN_KEYS: frozenset[str] = frozenset({
    'text', 'prose', 'sentence_text', 'sentences', 'paragraphs', 'raw_text', 'heading',
})

ARM_SPECS: dict[str, dict[str, Any]] = {
    'A1_narrow_window_soft': {
        'mode': 'narrow_window',
        'max_tokens': 384,
        'pooling': 'mean_sep',
        'w_split_role': 0.35,
        'w_split_mark': 0.20,
        'epochs': 6,
        'batch_size': 32,
        'sections_per_update': 1,
        'heading_drop_prob': 0.0,
        'para_slice_prob': 0.0,
    },
    'A2_section_span_agreed_only': {
        'mode': 'full_section',
        'max_tokens': 4096,
        'pooling': 'hybrid_span',
        'w_split_role': 0.0,
        'w_split_mark': 0.0,
        'epochs': 10,
        'batch_size': 1,
        'sections_per_update': 4,
        'heading_drop_prob': 0.20,
        'para_slice_prob': 0.15,
    },
    'A3_section_span_soft_split': {
        'mode': 'full_section',
        'max_tokens': 4096,
        'pooling': 'hybrid_span',
        'w_split_role': 0.35,
        'w_split_mark': 0.20,
        'epochs': 10,
        'batch_size': 1,
        'sections_per_update': 4,
        'heading_drop_prob': 0.20,
        'para_slice_prob': 0.15,
    },
}

ENCODER_LR = 2.0e-5
HEADS_LR = 1.0e-4
WEIGHT_DECAY = 0.01
CLIP_GRAD_NORM = 1.0
WARMUP_FRAC = 0.10
LABEL_SMOOTHING_EPS = 0.03
ROLE_GAMMA = 0.25
MARK_POS_GAMMA = 0.35
MARK_POS_MIN = 1.0
MARK_POS_MAX = 2.5
WILSON_Z_90 = 1.28155
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 206001


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _chmod_0600(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _ensure_dir_0700(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def _contains_private_marker(text: str) -> str | None:
    low = text.lower()
    for marker in PRIVATE_DOC_MARKERS:
        if marker in low:
            return marker
    return None


def assert_sanitized_summary(obj: Any, _path: str = 'root') -> None:
    """Recursively assert zero raw prose keys and zero private tokens/paths."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            if ks.lower() in PROSE_FORBIDDEN_KEYS:
                raise ValueError(f'Forbidden prose key at {_path}.{ks}')
            hit = _contains_private_marker(ks)
            if hit:
                raise ValueError(f'Private marker {hit!r} in key at {_path}.{ks}')
            assert_sanitized_summary(v, f'{_path}.{ks}')
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_sanitized_summary(item, f'{_path}[{idx}]')
    elif isinstance(obj, str):
        hit = _contains_private_marker(obj)
        if hit:
            raise ValueError(f'Private marker {hit!r} in value at {_path}')


def write_sanitized_json(path: Path, obj: Any) -> None:
    """Validate sanitization and atomically write JSON with mode 0o600."""
    assert_sanitized_summary(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(payload)
    _chmod_0600(tmp)
    tmp.replace(path)
    _chmod_0600(path)


def verify_public_isolation(
    train_manifest: dict[str, Any],
    ood_manifest: dict[str, Any],
    train_section_docs: set[str],
    train_table_docs: set[str],
    ood_table_docs: set[str],
) -> dict[str, Any]:
    """Verify 0 doc overlap, 100% ALLOWED_LICENSES, and 0 private doc-ID markers."""
    train_docs_list = train_manifest.get('documents', [])
    ood_docs_list = ood_manifest.get('documents', [])
    train_docs = {d['doc_id'] for d in train_docs_list}
    ood_docs = {d['doc_id'] for d in ood_docs_list}

    overlap = train_docs & ood_docs
    if overlap:
        raise ValueError(f'Train/OOD document overlap detected: {sorted(overlap)[:5]}')

    bad_licenses = []
    private_hits = []
    for tag, dlist in (('train', train_docs_list), ('ood', ood_docs_list)):
        for d in dlist:
            lic = d.get('license')
            if lic not in ALLOWED_LICENSES:
                bad_licenses.append((tag, d.get('doc_id'), lic))
            did = str(d.get('doc_id', ''))
            hit = _contains_private_marker(did)
            if hit:
                private_hits.append((tag, did, hit))

    if bad_licenses:
        raise ValueError(f'Disallowed licenses detected: {bad_licenses[:5]}')
    if private_hits:
        raise ValueError(f'Private doc-ID markers detected: {private_hits[:5]}')

    extra_train_sec = train_section_docs - train_docs
    extra_train_tbl = train_table_docs - train_docs
    extra_ood_tbl = ood_table_docs - ood_docs
    if extra_train_sec or extra_train_tbl or extra_ood_tbl:
        raise ValueError(
            f'Unregistered docs outside manifests: train_sec={len(extra_train_sec)} '
            f'train_tbl={len(extra_train_tbl)} ood_tbl={len(extra_ood_tbl)}'
        )

    return {
        'n_train_docs': len(train_docs),
        'n_ood_docs': len(ood_docs),
        'doc_overlap': 0,
        'disallowed_marker_hits': 0,
        'all_licenses_allowed': True,
        'train_license_counts': dict(Counter(d['license'] for d in train_docs_list)),
        'ood_license_counts': dict(Counter(d['license'] for d in ood_docs_list)),
    }


def load_section_dataset(
    sections_path: Path,
    table_path: Path,
    only_target_sections: bool = False,
) -> list[dict[str, Any]]:
    """Join sections JSONL with table JSONL strictly by (doc, section, sentence).

    Keeps all frame sentences in each section for full encoder context; trailing or unlabelled
    sentences receive ``target = None`` (weight = 0.0).
    """
    targets_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    target_sec_keys: set[tuple[str, str]] = set()
    with Path(table_path).open('r', encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row['doc'], row['section'], int(row['sentence']))
            if key in targets_by_key:
                raise ValueError(f'Duplicate target key: {key}')
            targets_by_key[key] = row
            target_sec_keys.add((row['doc'], row['section']))

    sections: list[dict[str, Any]] = []
    matched_keys: set[tuple[str, str, int]] = set()
    with Path(sections_path).open('r', encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            sec = json.loads(line)
            sec_key = (sec['doc'], sec['section'])
            if only_target_sections and sec_key not in target_sec_keys:
                continue
            sentences: list[str] = []
            para_ids: list[int] = []
            targets: list[dict[str, Any] | None] = []
            sent_idx = 0
            for p_idx, para in enumerate(sec.get('paragraphs', [])):
                for s_text in para.get('frame', []):
                    k = (sec['doc'], sec['section'], sent_idx)
                    t = targets_by_key.get(k)
                    if t is not None:
                        matched_keys.add(k)
                    sentences.append(s_text)
                    para_ids.append(p_idx)
                    targets.append(t)
                    sent_idx += 1
            sections.append({
                'doc': sec['doc'],
                'section': sec['section'],
                'heading': sec.get('heading') or '',
                'domain': sec.get('domain') or sec.get('area') or '',
                'super_domain': sec.get('super_domain') or '',
                'source': sec.get('source') or '',
                'license': sec.get('license') or '',
                'split': sec.get('split') or 'eval',
                'sentences': sentences,
                'para_ids': para_ids,
                'targets': targets,
            })

    orphans = set(targets_by_key.keys()) - matched_keys
    if orphans:
        raise ValueError(f'Orphan target rows not found in sections: {len(orphans)} (e.g. {sorted(orphans)[:3]})')
    return sections


def build_stratified_doc_folds(
    doc_meta: dict[str, dict[str, Any]],
    n_folds: int = 5,
    seed: int = 202601,
) -> list[list[str]]:
    """Build 5-fold stratified doc split placing all cal_val docs in Fold 0."""
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for doc_id in sorted(doc_meta.keys()):
        by_stratum[doc_meta[doc_id]['domain']].append(doc_id)

    rng = random.Random(seed)
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for stratum in sorted(by_stratum.keys()):
        docs = by_stratum[stratum]
        cal_docs = [d for d in docs if doc_meta[d].get('split') == 'cal_val']
        train_docs = [d for d in docs if doc_meta[d].get('split') != 'cal_val']
        rng.shuffle(train_docs)
        per_fold = len(docs) // n_folds
        if len(docs) % n_folds != 0:
            raise ValueError(f'Stratum {stratum} size {len(docs)} not divisible by {n_folds}')
        if len(cal_docs) > per_fold:
            raise ValueError(f'Stratum {stratum} has {len(cal_docs)} cal_val docs > {per_fold}/fold')
        # Fold 0 gets all cal_val docs from this stratum + remaining train docs to reach per_fold
        need_f0 = per_fold - len(cal_docs)
        folds[0].extend(cal_docs)
        folds[0].extend(train_docs[:need_f0])
        rem = train_docs[need_f0:]
        for f_idx in range(1, n_folds):
            start = (f_idx - 1) * per_fold
            folds[f_idx].extend(rem[start:start + per_fold])

    for f_idx in range(n_folds):
        folds[f_idx].sort()
    return folds


def encode_role_target(
    target: dict[str, Any] | None,
    w_split_role: float = 0.35,
    label_smoothing: float = LABEL_SMOOTHING_EPS,
) -> tuple[list[float], float]:
    """Encode 9-class role target distribution and sample weight."""
    if target is None:
        return [0.0] * NUM_ROLES, 0.0
    role = target.get('role') or {}
    a = role.get('A')
    b = role.get('B')
    if a not in ROLE_TO_IDX or b not in ROLE_TO_IDX:
        return [0.0] * NUM_ROLES, 0.0
    if a == b:
        base = label_smoothing / NUM_ROLES
        q = [base] * NUM_ROLES
        q[ROLE_TO_IDX[a]] += (1.0 - label_smoothing)
        return q, 1.0
    if w_split_role <= 0.0:
        return [0.0] * NUM_ROLES, 0.0
    q = [0.0] * NUM_ROLES
    q[ROLE_TO_IDX[a]] += 0.5
    q[ROLE_TO_IDX[b]] += 0.5
    return q, float(w_split_role)


def encode_mark_targets(
    target: dict[str, Any] | None,
    w_split_mark: float = 0.20,
) -> tuple[list[float], list[float]]:
    """Encode 8 binary mark targets and sample weights."""
    if target is None:
        return [0.0] * NUM_MARKS, [0.0] * NUM_MARKS
    marks = target.get('marks') or {}
    ys: list[float] = []
    ws: list[float] = []
    for m in MARKS:
        md = marks.get(m) or {}
        a = md.get('A')
        b = md.get('B')
        if a not in ('yes', 'no') or b not in ('yes', 'no'):
            ys.append(0.0)
            ws.append(0.0)
        elif a == 'yes' and b == 'yes':
            ys.append(0.98)
            ws.append(1.0)
        elif a == 'no' and b == 'no':
            ys.append(0.01)
            ws.append(1.0)
        else:
            if w_split_mark <= 0.0:
                ys.append(0.0)
                ws.append(0.0)
            else:
                ys.append(0.50)
                ws.append(float(w_split_mark))
    return ys, ws


def compute_role_class_weights(eff_mass: list[float], gamma: float = ROLE_GAMMA) -> list[float]:
    """Power-tempered class weights normalized to mean 1.0."""
    raw = [max(float(m), 1e-6) ** (-gamma) for m in eff_mass]
    avg = sum(raw) / len(raw)
    return [r / avg for r in raw]


def compute_mark_pos_weight(
    n_yes: int,
    n_no: int,
    gamma: float = MARK_POS_GAMMA,
    lo: float = MARK_POS_MIN,
    hi: float = MARK_POS_MAX,
) -> float:
    """Damped positive weight clipped to [lo, hi]."""
    ratio = float(n_no) / float(max(n_yes, 1))
    val = ratio ** gamma
    return min(max(val, lo), hi)


def compute_fold_loss_weights(
    sections: list[dict[str, Any]],
    w_split_role: float,
    w_split_mark: float,
) -> tuple[list[float], list[float]]:
    """Compute role alpha_c and mark p_m_pos strictly from training-fold sections."""
    eff_mass = [0.0] * NUM_ROLES
    mark_yes = [0] * NUM_MARKS
    mark_no = [0] * NUM_MARKS
    for sec in sections:
        for t in sec['targets']:
            q, w = encode_role_target(t, w_split_role=w_split_role)
            if w > 0.0:
                for c in range(NUM_ROLES):
                    eff_mass[c] += w * q[c]
            if t is not None:
                marks = t.get('marks') or {}
                for m_idx, m in enumerate(MARKS):
                    md = marks.get(m) or {}
                    a, b = md.get('A'), md.get('B')
                    if a == 'yes' and b == 'yes':
                        mark_yes[m_idx] += 1
                    elif a == 'no' and b == 'no':
                        mark_no[m_idx] += 1
    role_alphas = compute_role_class_weights(eff_mass, gamma=ROLE_GAMMA)
    mark_pos = [compute_mark_pos_weight(mark_yes[m], mark_no[m]) for m in range(NUM_MARKS)]
    return role_alphas, mark_pos


# ---------------------------------------------------------------------------
# Pure-Python calibration, Wilson UCB90 & metric functions (offline testable)
# ---------------------------------------------------------------------------

def _softmax(row: list[float]) -> list[float]:
    m = max(row)
    exps = [math.exp(x - m) for x in row]
    s = sum(exps)
    return [e / s for e in exps]


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def multiclass_nll(logits: list[list[float]], labels: list[int], temperature: float = 1.0) -> float:
    """Mean multiclass negative log-likelihood at given temperature."""
    t = max(float(temperature), 1e-6)
    total = 0.0
    n = len(labels)
    for row, y in zip(logits, labels):
        scaled = [x / t for x in row]
        m = max(scaled)
        lse = m + math.log(sum(math.exp(x - m) for x in scaled))
        total += lse - scaled[y]
    return total / max(n, 1)


def binary_nll(logits: list[float], labels: list[int], temperature: float = 1.0) -> float:
    """Mean binary negative log-likelihood at given temperature."""
    t = max(float(temperature), 1e-6)
    total = 0.0
    n = len(labels)
    for z, y in zip(logits, labels):
        s = z / t
        # stable log(1 + exp(s)) - y * s
        if s >= 0.0:
            loss = s + math.log1p(math.exp(-s)) - y * s
        else:
            loss = math.log1p(math.exp(s)) - y * s
        total += loss
    return total / max(n, 1)


def _golden_section_min(fn, lo: float, hi: float, iters: int = 50) -> float:
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = fn(c), fn(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = fn(d)
    return 0.5 * (a + b)


def fit_multiclass_temperature(logits: list[list[float]], labels: list[int]) -> float:
    """Fit T = exp(u), u in [-3, 3] minimizing multiclass NLL."""
    u_opt = _golden_section_min(lambda u: multiclass_nll(logits, labels, math.exp(u)), -3.0, 3.0)
    return float(math.exp(u_opt))


def fit_binary_temperature(logits: list[float], labels: list[int]) -> float:
    """Fit T = exp(u), u in [-3, 3] minimizing binary NLL."""
    u_opt = _golden_section_min(lambda u: binary_nll(logits, labels, math.exp(u)), -3.0, 3.0)
    return float(math.exp(u_opt))


def wilson_ucb90(p_hat: float, n_eff: float, z: float = WILSON_Z_90) -> float:
    """One-sided 90% Wilson upper confidence bound."""
    if n_eff <= 0.0:
        return 1.0
    z2 = z * z
    denom = 1.0 + z2 / n_eff
    center = p_hat + z2 / (2.0 * n_eff)
    half = z * math.sqrt(max(p_hat * (1.0 - p_hat) + z2 / (4.0 * n_eff), 0.0) / n_eff)
    return min(1.0, (center + half) / denom)


def solve_wilson_tau(
    confs: list[float],
    correct: list[int],
    alpha: float = 0.050,
    n_seeds: int = 2,
    min_n_eff: int = 200,
) -> dict[str, Any]:
    """Find smallest tau in (0, 1] with n_eff >= min_n_eff and UCB_90(err_hat, n_eff) <= alpha."""
    n_total = len(confs)
    if n_total == 0:
        return {'feasible': False, 'tau': 1.0, 'coverage': 0.0, 'err_hat': 1.0, 'ucb90': 1.0, 'n_eff': 0.0}

    pairs = sorted(zip(confs, correct), key=lambda x: x[0])
    # Suffix sums so for any index i, items [i..n_total-1] have conf >= pairs[i][0]
    suffix_err = [0] * (n_total + 1)
    for i in range(n_total - 1, -1, -1):
        suffix_err[i] = suffix_err[i + 1] + (0 if pairs[i][1] else 1)

    best = None
    i = 0
    while i < n_total:
        tau = pairs[i][0]
        n_obs = n_total - i
        n_eff = n_obs / float(n_seeds)
        if n_eff < min_n_eff:
            break
        err_hat = suffix_err[i] / float(n_obs)
        ucb = wilson_ucb90(err_hat, n_eff)
        if ucb <= alpha:
            best = {
                'feasible': True,
                'tau': float(tau),
                'coverage': float(n_obs) / float(n_total),
                'err_hat': float(err_hat),
                'ucb90': float(ucb),
                'n_eff': float(n_eff),
                'n_obs': int(n_obs),
            }
            break
        # Advance past ties at the same confidence
        while i < n_total and pairs[i][0] == tau:
            i += 1

    if best is None:
        return {'feasible': False, 'tau': 1.0, 'coverage': 0.0, 'err_hat': 1.0, 'ucb90': 1.0, 'n_eff': 0.0, 'n_obs': 0}
    return best


def cohen_kappa(y_true: list[int], y_pred: list[int], n_classes: int) -> float:
    """Unweighted Cohen's kappa for integer class indices [0..n_classes-1]."""
    n = len(y_true)
    if n == 0:
        return 0.0
    agree = 0
    ct = [0] * n_classes
    cp = [0] * n_classes
    for t, p in zip(y_true, y_pred):
        if t == p:
            agree += 1
        ct[t] += 1
        cp[p] += 1
    po = agree / float(n)
    pe = sum((ct[c] / float(n)) * (cp[c] / float(n)) for c in range(n_classes))
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def per_class_f1(y_true: list[int], y_pred: list[int], n_classes: int) -> tuple[list[float], float]:
    """Per-class F1 and macro-F1 over classes with support > 0."""
    tp = [0] * n_classes
    fp = [0] * n_classes
    fn = [0] * n_classes
    sup = [0] * n_classes
    for t, p in zip(y_true, y_pred):
        sup[t] += 1
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1
    f1s = []
    present = []
    for c in range(n_classes):
        denom = 2 * tp[c] + fp[c] + fn[c]
        f1 = (2.0 * tp[c] / denom) if denom > 0 else 0.0
        f1s.append(f1)
        if sup[c] > 0:
            present.append(f1)
    macro = sum(present) / len(present) if present else 0.0
    return f1s, macro


def expected_calibration_error(confs: list[float], correct: list[int], n_bins: int = 15) -> float:
    """15-bin Expected Calibration Error (ECE)."""
    n = len(confs)
    if n == 0:
        return 0.0
    bins_c = [[] for _ in range(n_bins)]
    bins_y = [[] for _ in range(n_bins)]
    for c, y in zip(confs, correct):
        b = min(int(c * n_bins), n_bins - 1)
        bins_c[b].append(c)
        bins_y[b].append(y)
    ece = 0.0
    for bc, by in zip(bins_c, bins_y):
        if not bc:
            continue
        acc = sum(by) / len(by)
        avg_c = sum(bc) / len(bc)
        ece += (len(bc) / float(n)) * abs(acc - avg_c)
    return ece


def multiclass_brier(probs: list[list[float]], labels: list[int]) -> float:
    """Mean multiclass Brier score."""
    n = len(labels)
    if n == 0:
        return 0.0
    total = 0.0
    for p, y in zip(probs, labels):
        s = 0.0
        for c, pc in enumerate(p):
            diff = pc - (1.0 if c == y else 0.0)
            s += diff * diff
        total += s
    return total / float(n)


def fit_mark_threshold(logits: list[float], labels: list[int], temperature: float) -> tuple[float, float]:
    """Grid-search tau_m in {0.10, 0.125, ..., 0.90} clamped to [0.35, 0.65] maximizing kappa."""
    probs = [_sigmoid(z / max(temperature, 1e-6)) for z in logits]
    best_tau = 0.50
    best_k = -2.0
    step = 0
    while step <= 32:
        tau = 0.10 + 0.025 * step
        preds = [1 if p >= tau else 0 for p in probs]
        k = cohen_kappa(labels, preds, 2)
        if k > best_k + 1e-12 or (abs(k - best_k) <= 1e-12 and abs(tau - 0.50) < abs(best_tau - 0.50)):
            best_k = k
            best_tau = tau
        step += 1
    clamped = min(max(best_tau, 0.35), 0.65)
    preds_c = [1 if p >= clamped else 0 for p in probs]
    k_c = cohen_kappa(labels, preds_c, 2)
    return float(clamped), float(k_c)


# ---------------------------------------------------------------------------
# Lazy heavy-package loaders (I9)
# ---------------------------------------------------------------------------

def _import_numpy():
    import numpy as np
    return np


def _import_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def _import_transformers():
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    return AutoConfig, AutoModel, AutoTokenizer


def _import_safetensors():
    from safetensors.torch import load_file, save_file
    return load_file, save_file


# ---------------------------------------------------------------------------
# Tokenization (Full-section & Narrow-window)
# ---------------------------------------------------------------------------

def _tokenize_section_paragraphs(
    tokenizer: Any,
    heading: str,
    para_groups: list[list[tuple[int, str]]],
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Tokenize a list of paragraphs into 1+ chunks of <= max_tokens on paragraph boundaries.

    Format: [CLS] Heading: <heading> [SEP] <p0_s0> [SEP] <p0_s1> [SEP] [SEP] <p1_s0> [SEP] ...
    Returns chunks with ``input_ids``, ``span_starts``, ``span_ends``, ``sent_indices``.
    """
    cls_id = int(tokenizer.cls_token_id)
    sep_id = int(tokenizer.sep_token_id)

    prefix_ids = [cls_id]
    if heading and heading.strip():
        h_ids = tokenizer.encode(f'Heading: {heading.strip()}', add_special_tokens=False)
        if len(h_ids) > 128:
            h_ids = h_ids[:128]
        prefix_ids.extend(h_ids)
        prefix_ids.append(sep_id)

    # Pre-encode every paragraph's sentences
    encoded_paras: list[list[tuple[int, list[int]]]] = []
    for p_sents in para_groups:
        ep = []
        for s_idx, s_text in p_sents:
            s_ids = tokenizer.encode(s_text, add_special_tokens=False)
            # Reserve enough room if an individual sentence is extraordinarily long
            max_single = max(max_tokens - len(prefix_ids) - 4, 32)
            if len(s_ids) > max_single:
                s_ids = s_ids[:max_single]
            ep.append((s_idx, s_ids))
        encoded_paras.append(ep)

    def _para_len(ep: list[tuple[int, list[int]]]) -> int:
        # Each sentence adds len(ids) + 1 ([SEP]); paragraph separator adds +1 when following another para
        return sum(len(ids) + 1 for _, ids in ep)

    chunks_paras: list[list[list[tuple[int, list[int]]]]] = []
    cur: list[list[tuple[int, list[int]]]] = []
    cur_len = len(prefix_ids)
    for ep in encoded_paras:
        add_len = _para_len(ep) + (1 if cur else 0)
        if cur and cur_len + add_len > max_tokens:
            chunks_paras.append(cur)
            cur = [ep]
            cur_len = len(prefix_ids) + _para_len(ep)
        else:
            cur.append(ep)
            cur_len += add_len
    if cur:
        chunks_paras.append(cur)

    out_chunks: list[dict[str, Any]] = []
    for cp in chunks_paras:
        input_ids = list(prefix_ids)
        span_starts: list[int] = []
        span_ends: list[int] = []
        sent_indices: list[int] = []
        for p_i, ep in enumerate(cp):
            if p_i > 0:
                input_ids.append(sep_id)
            for s_idx, s_ids in ep:
                start = len(input_ids)
                input_ids.extend(s_ids)
                end = len(input_ids)
                input_ids.append(sep_id)
                span_starts.append(start)
                span_ends.append(end)
                sent_indices.append(s_idx)
        out_chunks.append({
            'input_ids': input_ids,
            'span_starts': span_starts,
            'span_ends': span_ends,
            'sent_indices': sent_indices,
        })
    return out_chunks


def tokenize_section_for_model(
    tokenizer: Any,
    sec: dict[str, Any],
    max_tokens: int = 4096,
    rng: random.Random | None = None,
    heading_drop_prob: float = 0.0,
    para_slice_prob: float = 0.0,
) -> list[dict[str, Any]]:
    """Build structured section chunks with optional training-only multi-granularity augmentation."""
    by_para: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for s_idx, (p_id, s_text) in enumerate(zip(sec['para_ids'], sec['sentences'])):
        by_para[p_id].append((s_idx, s_text))
    para_groups = [by_para[p_id] for p_id in sorted(by_para.keys())]

    heading = sec['heading']
    if rng is not None:
        if heading_drop_prob > 0.0 and rng.random() < heading_drop_prob:
            heading = ''
        if para_slice_prob > 0.0 and len(para_groups) > 1 and rng.random() < para_slice_prob:
            # Prefer paragraphs that have at least one labelled sentence
            labelled_paras = [
                pg for pg in para_groups
                if any(sec['targets'][s_idx] is not None for s_idx, _ in pg)
            ]
            pool = labelled_paras if labelled_paras else para_groups
            para_groups = [rng.choice(pool)]

    return _tokenize_section_paragraphs(tokenizer, heading, para_groups, max_tokens=max_tokens)


def tokenize_narrow_window_examples(
    tokenizer: Any,
    sec: dict[str, Any],
    max_tokens: int = 384,
) -> list[dict[str, Any]]:
    """Build [CLS] <prev> [SEP] <target> [SEP] <next> [SEP] examples for A1."""
    cls_id = int(tokenizer.cls_token_id)
    sep_id = int(tokenizer.sep_token_id)
    sents = sec['sentences']
    enc = [tokenizer.encode(s, add_special_tokens=False) for s in sents]
    examples: list[dict[str, Any]] = []
    for i, t in enumerate(sec['targets']):
        if t is None:
            continue
        prev_ids = enc[i - 1] if i > 0 else []
        tgt_ids = enc[i]
        next_ids = enc[i + 1] if i + 1 < len(sents) else []
        # Overhead: [CLS], [SEP], [SEP], [SEP] = 4 tokens
        budget = max_tokens - 4
        if len(tgt_ids) > budget:
            tgt_ids = tgt_ids[:budget]
            prev_ids = []
            next_ids = []
        else:
            ctx_budget = budget - len(tgt_ids)
            half = ctx_budget // 2
            if len(prev_ids) + len(next_ids) > ctx_budget:
                p_take = min(len(prev_ids), half)
                n_take = min(len(next_ids), ctx_budget - p_take)
                if p_take + n_take < ctx_budget:
                    p_take = min(len(prev_ids), ctx_budget - n_take)
                prev_ids = prev_ids[-p_take:] if p_take > 0 else []
                next_ids = next_ids[:n_take] if n_take > 0 else []
        input_ids = [cls_id] + prev_ids + [sep_id]
        span_start = len(input_ids)
        input_ids.extend(tgt_ids)
        span_end = len(input_ids)
        input_ids.append(sep_id)
        input_ids.extend(next_ids)
        input_ids.append(sep_id)
        examples.append({
            'input_ids': input_ids,
            'span_start': span_start,
            'span_end': span_end,
            'sent_idx': i,
            'target': t,
        })
    return examples


# ---------------------------------------------------------------------------
# Model definition (lazy torch/transformers)
# ---------------------------------------------------------------------------

def build_model(backbone_dir: Path, pooling: str = 'hybrid_span', dropout: float = 0.15):
    """Construct ModernBertForRhetoricalMoves with HybridSpanPool or MeanSepPool."""
    torch, nn, F = _import_torch()
    AutoConfig, AutoModel, _ = _import_transformers()

    class HybridSpanPool(nn.Module):
        def __init__(self, hidden_size: int, use_attn: bool = True):
            super().__init__()
            self.hidden_size = hidden_size
            self.use_attn = use_attn
            self.out_dim = hidden_size * (3 if use_attn else 2)
            if use_attn:
                self.attn_proj = nn.Linear(hidden_size, 1)
            else:
                self.attn_proj = None

        def forward(self, hidden, span_starts, span_ends):
            # hidden: (L, H), span_starts/span_ends: (N_s,)
            seq_len = hidden.size(0)
            pos = torch.arange(seq_len, device=hidden.device).unsqueeze(0)  # (1, L)
            starts = span_starts.unsqueeze(1)  # (N_s, 1)
            ends = span_ends.unsqueeze(1)      # (N_s, 1)
            mask = (pos >= starts) & (pos < ends)  # (N_s, L)
            has_tokens = mask.any(dim=1, keepdim=True)  # (N_s, 1)
            sep_pool = hidden[span_ends]  # (N_s, H)

            mask_f = mask.to(hidden.dtype)
            counts = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            mean_raw = (mask_f @ hidden) / counts
            mean_pool = torch.where(has_tokens, mean_raw, sep_pool)

            if not self.use_attn:
                return torch.cat([mean_pool, sep_pool], dim=-1)

            attn_logits = self.attn_proj(hidden).squeeze(-1).unsqueeze(0)  # (1, L)
            attn_logits = attn_logits.masked_fill(~mask, -1.0e4)
            attn_weights = torch.softmax(attn_logits.float(), dim=-1).to(hidden.dtype)
            attn_raw = attn_weights @ hidden
            attn_pool = torch.where(has_tokens, attn_raw, sep_pool)
            return torch.cat([mean_pool, attn_pool, sep_pool], dim=-1)

    class ModernBertForRhetoricalMoves(nn.Module):
        def __init__(self, bb_dir: Path, pool_mode: str, drop: float):
            super().__init__()
            cfg = AutoConfig.from_pretrained(str(bb_dir), local_files_only=True)
            cfg._attn_implementation = 'sdpa'
            self.encoder = AutoModel.from_pretrained(
                str(bb_dir), config=cfg, local_files_only=True, attn_implementation='sdpa',
            )
            hidden_size = int(cfg.hidden_size)
            use_attn = (pool_mode == 'hybrid_span')
            self.pool = HybridSpanPool(hidden_size, use_attn=use_attn)
            pool_dim = self.pool.out_dim
            self.role_head = nn.Sequential(
                nn.Linear(pool_dim, hidden_size),
                nn.GELU(),
                nn.LayerNorm(hidden_size),
                nn.Dropout(drop),
                nn.Linear(hidden_size, NUM_ROLES),
            )
            self.mark_head = nn.Sequential(
                nn.Linear(pool_dim, hidden_size),
                nn.GELU(),
                nn.LayerNorm(hidden_size),
                nn.Dropout(drop),
                nn.Linear(hidden_size, NUM_MARKS),
            )
            self.arch_config = {
                'architecture': 'ModernBertForRhetoricalMoves',
                'backbone_path': str(bb_dir),
                'hidden_size': hidden_size,
                'pooling': pool_mode,
                'pool_dim': pool_dim,
                'dropout': drop,
                'num_roles': NUM_ROLES,
                'num_marks': NUM_MARKS,
                'role_classes': list(ROLE_CLASSES),
                'marks': list(MARKS),
                'max_tokens': 4096 if pool_mode == 'hybrid_span' else 384,
            }

        def forward_section(self, input_ids, attention_mask, span_starts, span_ends):
            # input_ids: (1, L)
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            hidden = out.last_hidden_state[0]  # (L, H)
            pooled = self.pool(hidden, span_starts, span_ends)  # (N_s, pool_dim)
            return self.role_head(pooled), self.mark_head(pooled)

        def forward_batch_windows(self, input_ids, attention_mask, span_starts, span_ends):
            # input_ids: (B, L), span_starts/ends: (B,)
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            hidden = out.last_hidden_state  # (B, L, H)
            bsz, seq_len, _ = hidden.shape
            pos = torch.arange(seq_len, device=hidden.device).unsqueeze(0)  # (1, L)
            mask = (pos >= span_starts.unsqueeze(1)) & (pos < span_ends.unsqueeze(1))  # (B, L)
            has_tokens = mask.any(dim=1, keepdim=True)  # (B, 1)
            batch_idx = torch.arange(bsz, device=hidden.device)
            sep_pool = hidden[batch_idx, span_ends]  # (B, H)
            mask_f = mask.to(hidden.dtype).unsqueeze(-1)  # (B, L, 1)
            counts = mask_f.sum(dim=1).clamp(min=1.0)
            mean_raw = (hidden * mask_f).sum(dim=1) / counts
            mean_pool = torch.where(has_tokens, mean_raw, sep_pool)
            pooled = torch.cat([mean_pool, sep_pool], dim=-1)
            return self.role_head(pooled), self.mark_head(pooled)

    return ModernBertForRhetoricalMoves(backbone_dir, pooling, dropout)


def _compute_batch_loss(
    role_logits,
    mark_logits,
    role_q,
    role_w,
    mark_y,
    mark_w,
    role_alpha_t,
    mark_pos_t,
):
    """Compute L_total = L_role + (1/8) * sum_m(L_mark_m) in float32."""
    torch, _, F = _import_torch()
    rl = role_logits.float()
    ml = mark_logits.float()
    log_p = F.log_softmax(rl, dim=-1)
    per_sent_role = -(role_q * role_alpha_t.unsqueeze(0) * log_p).sum(dim=-1)
    w_role_sum = role_w.sum()
    if w_role_sum.item() > 0.0:
        l_role = (role_w * per_sent_role).sum() / w_role_sum.clamp(min=1e-8)
    else:
        l_role = rl.sum() * 0.0

    bce = F.binary_cross_entropy_with_logits(ml, mark_y, reduction='none')  # (N, 8)
    w_tilde = mark_w * (mark_y * mark_pos_t.unsqueeze(0) + (1.0 - mark_y))
    mark_losses = []
    for m in range(NUM_MARKS):
        wm = w_tilde[:, m]
        ws = wm.sum()
        if ws.item() > 0.0:
            mark_losses.append((wm * bce[:, m]).sum() / ws.clamp(min=1e-8))
        else:
            mark_losses.append(ml[:, m].sum() * 0.0)
    l_marks = sum(mark_losses) / float(NUM_MARKS)
    return l_role + l_marks


def _build_optimizer_and_scheduler(model, total_steps: int):
    torch, _, _ = _import_torch()
    no_decay = ('bias', 'LayerNorm.weight', 'layer_norm.weight', 'norm.weight')
    enc_decay, enc_nodecay, head_decay, head_nodecay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_nd = any(nd in name for nd in no_decay) or param.ndim <= 1
        if name.startswith('encoder.'):
            (enc_nodecay if is_nd else enc_decay).append(param)
        else:
            (head_nodecay if is_nd else head_decay).append(param)

    groups = [
        {'params': enc_decay, 'lr': ENCODER_LR, 'weight_decay': WEIGHT_DECAY},
        {'params': enc_nodecay, 'lr': ENCODER_LR, 'weight_decay': 0.0},
        {'params': head_decay, 'lr': HEADS_LR, 'weight_decay': WEIGHT_DECAY},
        {'params': head_nodecay, 'lr': HEADS_LR, 'weight_decay': 0.0},
    ]
    opt = torch.optim.AdamW(groups)
    warmup = max(int(round(total_steps * WARMUP_FRAC)), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(total_steps - warmup, 1))
        prog = min(max(prog, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, sched


def _set_seed(seed: int) -> None:
    torch, _, _ = _import_torch()
    np = _import_numpy()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Evaluation helpers for a trained model on a list of sections
# ---------------------------------------------------------------------------

def predict_sections(
    model,
    tokenizer,
    sections: list[dict[str, Any]],
    arm_spec: dict[str, Any],
    device: str,
) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Run inference on sections, returning (role_logits, mark_logits, row_meta) for labelled sents."""
    torch, _, _ = _import_torch()
    np = _import_numpy()
    model.eval()
    pad_id = int(tokenizer.pad_token_id)

    all_role_logits = []
    all_mark_logits = []
    meta_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        if arm_spec['mode'] == 'narrow_window':
            batch_exs: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for sec in sections:
                for ex in tokenize_narrow_window_examples(tokenizer, sec, max_tokens=arm_spec['max_tokens']):
                    batch_exs.append((sec, ex))
            bsz = arm_spec['batch_size']
            for start in range(0, len(batch_exs), bsz):
                chunk = batch_exs[start:start + bsz]
                max_len = max(len(ex['input_ids']) for _, ex in chunk)
                ids = [ex['input_ids'] + [pad_id] * (max_len - len(ex['input_ids'])) for _, ex in chunk]
                att = [[1] * len(ex['input_ids']) + [0] * (max_len - len(ex['input_ids'])) for _, ex in chunk]
                ss = [ex['span_start'] for _, ex in chunk]
                se = [ex['span_end'] for _, ex in chunk]
                ids_t = torch.tensor(ids, dtype=torch.long, device=device)
                att_t = torch.tensor(att, dtype=torch.long, device=device)
                ss_t = torch.tensor(ss, dtype=torch.long, device=device)
                se_t = torch.tensor(se, dtype=torch.long, device=device)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.startswith('cuda')):
                    rl, ml = model.forward_batch_windows(ids_t, att_t, ss_t, se_t)
                all_role_logits.append(rl.float().cpu().numpy())
                all_mark_logits.append(ml.float().cpu().numpy())
                for sec, ex in chunk:
                    meta_rows.append(_extract_meta_row(sec, ex['sent_idx'], ex['target']))
        else:
            for sec in sections:
                chunks = tokenize_section_for_model(
                    tokenizer, sec, max_tokens=arm_spec['max_tokens'],
                    rng=None, heading_drop_prob=0.0, para_slice_prob=0.0,
                )
                for ch in chunks:
                    ids_t = torch.tensor([ch['input_ids']], dtype=torch.long, device=device)
                    att_t = torch.ones_like(ids_t)
                    ss_t = torch.tensor(ch['span_starts'], dtype=torch.long, device=device)
                    se_t = torch.tensor(ch['span_ends'], dtype=torch.long, device=device)
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.startswith('cuda')):
                        rl, ml = model.forward_section(ids_t, att_t, ss_t, se_t)
                    rl_np = rl.float().cpu().numpy()
                    ml_np = ml.float().cpu().numpy()
                    for local_i, s_idx in enumerate(ch['sent_indices']):
                        t = sec['targets'][s_idx]
                        if t is None:
                            continue
                        all_role_logits.append(rl_np[local_i:local_i + 1])
                        all_mark_logits.append(ml_np[local_i:local_i + 1])
                        meta_rows.append(_extract_meta_row(sec, s_idx, t))

    role_arr = np.concatenate(all_role_logits, axis=0) if all_role_logits else np.zeros((0, NUM_ROLES), dtype=np.float32)
    mark_arr = np.concatenate(all_mark_logits, axis=0) if all_mark_logits else np.zeros((0, NUM_MARKS), dtype=np.float32)
    return role_arr, mark_arr, meta_rows


def _extract_meta_row(sec: dict[str, Any], sent_idx: int, target: dict[str, Any]) -> dict[str, Any]:
    role = target.get('role') or {}
    a, b = role.get('A'), role.get('B')
    role_agreed = ROLE_TO_IDX[a] if (a == b and a in ROLE_TO_IDX) else -1
    marks_agreed = []
    md_all = target.get('marks') or {}
    for m in MARKS:
        md = md_all.get(m) or {}
        ma, mb = md.get('A'), md.get('B')
        if ma == 'yes' and mb == 'yes':
            marks_agreed.append(1)
        elif ma == 'no' and mb == 'no':
            marks_agreed.append(0)
        else:
            marks_agreed.append(-1)
    return {
        'doc': sec['doc'],
        'section': sec['section'],
        'sentence': int(sent_idx),
        'domain': sec['domain'],
        'source': sec['source'],
        'split': sec['split'],
        'role_agreed': role_agreed,
        'marks_agreed': marks_agreed,
    }


def _eval_val_loss(
    model,
    tokenizer,
    val_sections: list[dict[str, Any]],
    arm_spec: dict[str, Any],
    role_alpha_t,
    mark_pos_t,
    device: str,
) -> float:
    torch, _, _ = _import_torch()
    role_arr, mark_arr, _ = predict_sections(model, tokenizer, val_sections, arm_spec, device)
    # Reconstruct targets in exact order of predict_sections
    q_list, rw_list, my_list, mw_list = [], [], [], []
    if arm_spec['mode'] == 'narrow_window':
        for sec in val_sections:
            for t in sec['targets']:
                if t is None:
                    continue
                q, rw = encode_role_target(t, w_split_role=arm_spec['w_split_role'])
                my, mw = encode_mark_targets(t, w_split_mark=arm_spec['w_split_mark'])
                q_list.append(q)
                rw_list.append(rw)
                my_list.append(my)
                mw_list.append(mw)
    else:
        for sec in val_sections:
            chunks = tokenize_section_for_model(tokenizer, sec, max_tokens=arm_spec['max_tokens'])
            for ch in chunks:
                for s_idx in ch['sent_indices']:
                    t = sec['targets'][s_idx]
                    if t is None:
                        continue
                    q, rw = encode_role_target(t, w_split_role=arm_spec['w_split_role'])
                    my, mw = encode_mark_targets(t, w_split_mark=arm_spec['w_split_mark'])
                    q_list.append(q)
                    rw_list.append(rw)
                    my_list.append(my)
                    mw_list.append(mw)

    with torch.no_grad():
        rl = torch.tensor(role_arr, dtype=torch.float32, device=device)
        ml = torch.tensor(mark_arr, dtype=torch.float32, device=device)
        rq = torch.tensor(q_list, dtype=torch.float32, device=device)
        rw = torch.tensor(rw_list, dtype=torch.float32, device=device)
        my = torch.tensor(my_list, dtype=torch.float32, device=device)
        mw = torch.tensor(mw_list, dtype=torch.float32, device=device)
        loss = _compute_batch_loss(rl, ml, rq, rw, my, mw, role_alpha_t, mark_pos_t)
        return float(loss.item())


# ---------------------------------------------------------------------------
# Training loops (fold CV and full-80 production)
# ---------------------------------------------------------------------------

def train_one_model(
    backbone_dir: Path,
    tokenizer: Any,
    train_sections: list[dict[str, Any]],
    val_sections: list[dict[str, Any]] | None,
    arm_name: str,
    seed: int,
    epochs: int | None = None,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Train ModernBertForRhetoricalMoves for one fold or full-80 production run."""
    torch, _, _ = _import_torch()
    arm_spec = ARM_SPECS[arm_name]
    n_epochs = int(epochs if epochs is not None else arm_spec['epochs'])
    _set_seed(seed)
    rng = random.Random(seed)

    role_alphas, mark_pos = compute_fold_loss_weights(
        train_sections, arm_spec['w_split_role'], arm_spec['w_split_mark'],
    )
    role_alpha_t = torch.tensor(role_alphas, dtype=torch.float32, device=device)
    mark_pos_t = torch.tensor(mark_pos, dtype=torch.float32, device=device)

    model = build_model(backbone_dir, pooling=arm_spec['pooling'], dropout=0.15).to(device)
    pad_id = int(tokenizer.pad_token_id)

    if arm_spec['mode'] == 'narrow_window':
        all_exs = []
        for sec in train_sections:
            all_exs.extend(tokenize_narrow_window_examples(tokenizer, sec, max_tokens=arm_spec['max_tokens']))
        steps_per_epoch = max(math.ceil(len(all_exs) / arm_spec['batch_size']), 1)
    else:
        steps_per_epoch = max(math.ceil(len(train_sections) / arm_spec['sections_per_update']), 1)

    total_steps = steps_per_epoch * n_epochs
    opt, sched = _build_optimizer_and_scheduler(model, total_steps)

    best_val_loss = float('inf')
    best_epoch = n_epochs
    best_state = None
    history: list[dict[str, Any]] = []
    t0 = time.time()

    for epoch in range(1, n_epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        n_batches = 0

        if arm_spec['mode'] == 'narrow_window':
            rng.shuffle(all_exs)
            bsz = arm_spec['batch_size']
            micro_bsz = min(8, bsz)
            for start in range(0, len(all_exs), bsz):
                full_chunk = all_exs[start:start + bsz]
                n_micro = math.ceil(len(full_chunk) / micro_bsz)
                batch_loss_val = 0.0
                for m_start in range(0, len(full_chunk), micro_bsz):
                    chunk = full_chunk[m_start:m_start + micro_bsz]
                    max_len = max(len(ex['input_ids']) for ex in chunk)
                    ids = [ex['input_ids'] + [pad_id] * (max_len - len(ex['input_ids'])) for ex in chunk]
                    att = [[1] * len(ex['input_ids']) + [0] * (max_len - len(ex['input_ids'])) for ex in chunk]
                    ss = [ex['span_start'] for ex in chunk]
                    se = [ex['span_end'] for ex in chunk]
                    q_l, rw_l, my_l, mw_l = [], [], [], []
                    for ex in chunk:
                        q, rw = encode_role_target(ex['target'], w_split_role=arm_spec['w_split_role'])
                        my, mw = encode_mark_targets(ex['target'], w_split_mark=arm_spec['w_split_mark'])
                        q_l.append(q)
                        rw_l.append(rw)
                        my_l.append(my)
                        mw_l.append(mw)
                    ids_t = torch.tensor(ids, dtype=torch.long, device=device)
                    att_t = torch.tensor(att, dtype=torch.long, device=device)
                    ss_t = torch.tensor(ss, dtype=torch.long, device=device)
                    se_t = torch.tensor(se, dtype=torch.long, device=device)
                    rq_t = torch.tensor(q_l, dtype=torch.float32, device=device)
                    rw_t = torch.tensor(rw_l, dtype=torch.float32, device=device)
                    my_t = torch.tensor(my_l, dtype=torch.float32, device=device)
                    mw_t = torch.tensor(mw_l, dtype=torch.float32, device=device)

                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.startswith('cuda')):
                        rl, ml = model.forward_batch_windows(ids_t, att_t, ss_t, se_t)
                        loss = _compute_batch_loss(rl, ml, rq_t, rw_t, my_t, mw_t, role_alpha_t, mark_pos_t)
                    (loss / float(n_micro)).backward()
                    batch_loss_val += float(loss.item()) / float(n_micro)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                epoch_loss += batch_loss_val
                n_batches += 1
        else:
            sec_order = list(range(len(train_sections)))
            rng.shuffle(sec_order)
            accum = arm_spec['sections_per_update']
            accum_count = 0
            for idx_pos, s_i in enumerate(sec_order):
                sec = train_sections[s_i]
                chunks = tokenize_section_for_model(
                    tokenizer, sec, max_tokens=arm_spec['max_tokens'],
                    rng=rng,
                    heading_drop_prob=arm_spec['heading_drop_prob'],
                    para_slice_prob=arm_spec['para_slice_prob'],
                )
                sec_loss_val = 0.0
                for ch in chunks:
                    q_l, rw_l, my_l, mw_l = [], [], [], []
                    for sent_idx in ch['sent_indices']:
                        t = sec['targets'][sent_idx]
                        q, rw = encode_role_target(t, w_split_role=arm_spec['w_split_role'])
                        my, mw = encode_mark_targets(t, w_split_mark=arm_spec['w_split_mark'])
                        q_l.append(q)
                        rw_l.append(rw)
                        my_l.append(my)
                        mw_l.append(mw)
                    if sum(rw_l) <= 0.0 and sum(sum(r) for r in mw_l) <= 0.0:
                        continue
                    ids_t = torch.tensor([ch['input_ids']], dtype=torch.long, device=device)
                    att_t = torch.ones_like(ids_t)
                    ss_t = torch.tensor(ch['span_starts'], dtype=torch.long, device=device)
                    se_t = torch.tensor(ch['span_ends'], dtype=torch.long, device=device)
                    rq_t = torch.tensor(q_l, dtype=torch.float32, device=device)
                    rw_t = torch.tensor(rw_l, dtype=torch.float32, device=device)
                    my_t = torch.tensor(my_l, dtype=torch.float32, device=device)
                    mw_t = torch.tensor(mw_l, dtype=torch.float32, device=device)

                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.startswith('cuda')):
                        rl, ml = model.forward_section(ids_t, att_t, ss_t, se_t)
                        loss = _compute_batch_loss(rl, ml, rq_t, rw_t, my_t, mw_t, role_alpha_t, mark_pos_t)
                    scaled = loss / float(accum * len(chunks))
                    scaled.backward()
                    sec_loss_val += float(loss.item()) / float(len(chunks))

                epoch_loss += sec_loss_val
                n_batches += 1
                accum_count += 1
                is_last = (idx_pos == len(sec_order) - 1)
                if accum_count >= accum or is_last:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    accum_count = 0

        train_loss = epoch_loss / max(n_batches, 1)
        rec: dict[str, Any] = {'epoch': epoch, 'train_loss': round(train_loss, 6)}
        if val_sections is not None:
            val_loss = _eval_val_loss(model, tokenizer, val_sections, arm_spec, role_alpha_t, mark_pos_t, device)
            rec['val_loss'] = round(val_loss, 6)
            if math.isfinite(val_loss) and val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(rec)
        print(
            f'[{arm_name} seed={seed}] epoch {epoch}/{n_epochs} '
            f'train_loss={train_loss:.4f}' + (f' val_loss={rec["val_loss"]:.4f}' if 'val_loss' in rec else ''),
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    wall_s = time.time() - t0
    return {
        'model': model,
        'best_epoch': best_epoch,
        'best_val_loss': None if val_sections is None else float(best_val_loss),
        'history': history,
        'wall_s': round(wall_s, 2),
        'role_alphas': role_alphas,
        'mark_pos_weights': mark_pos,
    }


# ---------------------------------------------------------------------------
# Evaluation & Bootstrap on OOF or OOD arrays
# ---------------------------------------------------------------------------

def evaluate_predictions(
    role_logits_np: Any,
    mark_logits_np: Any,
    meta_rows: list[dict[str, Any]],
    t_role: float,
    t_marks: dict[str, float],
    tau_5pct: float,
    tau_10pct: float,
    mark_taus: dict[str, float],
) -> dict[str, Any]:
    """Compute full metrics (overall, per-role, selective, calibration, marks, source)."""
    np = _import_numpy()
    # Role agreed subset
    r_idx = [i for i, m in enumerate(meta_rows) if m['role_agreed'] >= 0]
    r_true = [meta_rows[i]['role_agreed'] for i in r_idx]
    r_logits = role_logits_np[r_idx] / max(t_role, 1e-6)
    r_logits_shift = r_logits - r_logits.max(axis=1, keepdims=True)
    r_exp = np.exp(r_logits_shift)
    r_probs = r_exp / r_exp.sum(axis=1, keepdims=True)
    r_pred = r_probs.argmax(axis=1).tolist()
    r_conf = r_probs.max(axis=1).tolist()
    r_corr = [1 if p == y else 0 for p, y in zip(r_pred, r_true)]

    kappa = cohen_kappa(r_true, r_pred, NUM_ROLES)
    per_f1, macro_f1 = per_class_f1(r_true, r_pred, NUM_ROLES)
    ece = expected_calibration_error(r_conf, r_corr, n_bins=15)
    nll = float(-np.mean(np.log(np.clip(r_probs[np.arange(len(r_true)), r_true], 1e-12, 1.0))))
    onehot = np.zeros_like(r_probs)
    onehot[np.arange(len(r_true)), r_true] = 1.0
    brier = float(np.mean(np.sum((r_probs - onehot) ** 2, axis=1)))

    def _sel(tau: float) -> dict[str, Any]:
        acc_idx = [k for k, c in enumerate(r_conf) if c >= tau]
        cov = len(acc_idx) / float(max(len(r_conf), 1))
        err = (sum(1 - r_corr[k] for k in acc_idx) / float(len(acc_idx))) if acc_idx else 0.0
        return {'tau': float(tau), 'coverage': float(cov), 'error': float(err), 'n_accepted': len(acc_idx)}

    sel_5 = _sel(tau_5pct)
    sel_10 = _sel(tau_10pct)

    per_role_dict: dict[str, Any] = {}
    for c, rname in enumerate(ROLE_CLASSES):
        c_pos = [k for k, y in enumerate(r_true) if y == c]
        c_acc = sum(r_corr[k] for k in c_pos) / float(len(c_pos)) if c_pos else 0.0
        per_role_dict[rname] = {'f1': float(per_f1[c]), 'recall': float(c_acc), 'support': len(c_pos)}

    # Marks
    marks_dict: dict[str, Any] = {}
    for m_idx, m_name in enumerate(MARKS):
        mi = [i for i, m in enumerate(meta_rows) if m['marks_agreed'][m_idx] >= 0]
        mt = [meta_rows[i]['marks_agreed'][m_idx] for i in mi]
        tm = max(float(t_marks[m_name]), 1e-6)
        tau_m = float(mark_taus[m_name])
        mz = mark_logits_np[mi, m_idx] / tm
        mp = 1.0 / (1.0 + np.exp(-np.clip(mz, -40.0, 40.0)))
        mpred = (mp >= tau_m).astype(int).tolist()
        mk = cohen_kappa(mt, mpred, 2)
        f1s, _ = per_class_f1(mt, mpred, 2)
        marks_dict[m_name] = {
            'kappa': float(mk),
            'f1_pos': float(f1s[1]),
            'support': len(mt),
            'n_pos': sum(mt),
            'temperature': tm,
            'tau': tau_m,
        }

    # Source breakdown (arxiv vs gutenberg)
    by_source: dict[str, Any] = {}
    for src_name in ('arxiv', 'gutenberg'):
        s_pos = [k for k, orig_i in enumerate(r_idx) if meta_rows[orig_i]['source'] == src_name]
        if not s_pos:
            continue
        st = [r_true[k] for k in s_pos]
        sp = [r_pred[k] for k in s_pos]
        sc = [r_conf[k] for k in s_pos]
        scorr = [r_corr[k] for k in s_pos]
        s_acc5 = [k for k in range(len(s_pos)) if sc[k] >= tau_5pct]
        by_source[src_name] = {
            'n_agreed': len(s_pos),
            'role_kappa': float(cohen_kappa(st, sp, NUM_ROLES)),
            'role_macro_f1': float(per_class_f1(st, sp, NUM_ROLES)[1]),
            'ece': float(expected_calibration_error(sc, scorr, n_bins=15)),
            'cov_5pct': float(len(s_acc5) / float(len(s_pos))),
            'err_5pct': float(sum(1 - scorr[k] for k in s_acc5) / float(len(s_acc5))) if s_acc5 else 0.0,
        }

    return {
        'n_total_labelled': len(meta_rows),
        'n_role_agreed': len(r_true),
        'role_kappa': float(kappa),
        'role_macro_f1': float(macro_f1),
        'role_accuracy': float(sum(r_corr) / float(max(len(r_corr), 1))),
        'ece': float(ece),
        'nll': float(nll),
        'brier': float(brier),
        'selective_5pct': sel_5,
        'selective_10pct': sel_10,
        'per_role': per_role_dict,
        'marks': marks_dict,
        'min_mark_kappa': float(min(v['kappa'] for v in marks_dict.values())),
        'mean_mark_kappa': float(sum(v['kappa'] for v in marks_dict.values()) / float(NUM_MARKS)),
        'by_source': by_source,
    }


def cluster_bootstrap_ood(
    role_logits_np: Any,
    mark_logits_np: Any,
    meta_rows: list[dict[str, Any]],
    t_role: float,
    t_marks: dict[str, float],
    tau_5pct: float,
    tau_10pct: float,
    mark_taus: dict[str, float],
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """2,000-draw whole-doc cluster bootstrap (95% percentile CIs)."""
    np = _import_numpy()
    doc_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(meta_rows):
        doc_to_indices[m['doc']].append(i)
    docs = sorted(doc_to_indices.keys())
    n_docs = len(docs)

    # Precompute scaled probs and binary preds once for speed
    r_logits = role_logits_np / max(t_role, 1e-6)
    r_logits = r_logits - r_logits.max(axis=1, keepdims=True)
    r_exp = np.exp(r_logits)
    r_probs = r_exp / r_exp.sum(axis=1, keepdims=True)
    r_pred_all = r_probs.argmax(axis=1)
    r_conf_all = r_probs.max(axis=1)
    r_true_all = np.array([m['role_agreed'] for m in meta_rows], dtype=np.int32)
    src_is_arxiv = np.array([1 if m['source'] == 'arxiv' else 0 for m in meta_rows], dtype=np.int32)

    m_true_all = np.array([m['marks_agreed'] for m in meta_rows], dtype=np.int32)  # (N, 8)
    m_pred_all = np.zeros_like(m_true_all)
    for m_idx, m_name in enumerate(MARKS):
        mz = mark_logits_np[:, m_idx] / max(float(t_marks[m_name]), 1e-6)
        mp = 1.0 / (1.0 + np.exp(-np.clip(mz, -40.0, 40.0)))
        m_pred_all[:, m_idx] = (mp >= float(mark_taus[m_name])).astype(np.int32)

    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = defaultdict(list)
    doc_idx_arrays = [np.array(doc_to_indices[d], dtype=np.int32) for d in docs]

    for _ in range(n_draws):
        drawn = rng.integers(0, n_docs, size=n_docs)
        idx = np.concatenate([doc_idx_arrays[d] for d in drawn])
        rt = r_true_all[idx]
        valid = rt >= 0
        yt = rt[valid].tolist()
        yp = r_pred_all[idx[valid]].tolist()
        yc = r_conf_all[idx[valid]].tolist()
        ycorr = [1 if p == t else 0 for p, t in zip(yp, yt)]

        samples['role_kappa'].append(cohen_kappa(yt, yp, NUM_ROLES))
        samples['role_macro_f1'].append(per_class_f1(yt, yp, NUM_ROLES)[1])
        samples['ece'].append(expected_calibration_error(yc, ycorr, n_bins=15))

        # Selective 5% and 10%
        acc5 = [k for k, c in enumerate(yc) if c >= tau_5pct]
        samples['cov_5pct'].append(len(acc5) / float(max(len(yc), 1)))
        samples['err_5pct'].append(sum(1 - ycorr[k] for k in acc5) / float(len(acc5)) if acc5 else 0.0)
        acc10 = [k for k, c in enumerate(yc) if c >= tau_10pct]
        samples['cov_10pct'].append(len(acc10) / float(max(len(yc), 1)))
        samples['err_10pct'].append(sum(1 - ycorr[k] for k in acc10) / float(len(acc10)) if acc10 else 0.0)

        # Source splits
        is_a = src_is_arxiv[idx[valid]]
        a_pos = np.where(is_a == 1)[0]
        g_pos = np.where(is_a == 0)[0]
        if len(a_pos) > 0:
            samples['arxiv_role_kappa'].append(
                cohen_kappa([yt[k] for k in a_pos], [yp[k] for k in a_pos], NUM_ROLES)
            )
        if len(g_pos) > 0:
            samples['gutenberg_role_kappa'].append(
                cohen_kappa([yt[k] for k in g_pos], [yp[k] for k in g_pos], NUM_ROLES)
            )

        # Marks
        for m_idx, m_name in enumerate(MARKS):
            mt = m_true_all[idx, m_idx]
            mv = mt >= 0
            if np.any(mv):
                samples[f'mark_{m_name}_kappa'].append(
                    cohen_kappa(mt[mv].tolist(), m_pred_all[idx[mv], m_idx].tolist(), 2)
                )

    ci95: dict[str, list[float]] = {}
    for k, vals in samples.items():
        if vals:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            ci95[k] = [round(float(lo), 4), round(float(hi), 4)]
    return {'n_draws': n_draws, 'seed': seed, 'n_docs': n_docs, 'ci95': ci95}


# ---------------------------------------------------------------------------
# CLI subcommands
# ---------------------------------------------------------------------------

def _load_and_verify_train_data(args) -> tuple[list[dict[str, Any]], list[list[str]], dict[str, Any]]:
    train_manifest = json.loads(Path(args.train_manifest).read_text(encoding='utf-8'))
    ood_manifest = json.loads(Path(args.ood_manifest).read_text(encoding='utf-8'))
    sections = load_section_dataset(Path(args.train_sections), Path(args.train_table), only_target_sections=False)
    ood_table_docs = set()
    with Path(args.ood_table).open('r', encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                ood_table_docs.add(json.loads(line)['doc'])
    train_sec_docs = {s['doc'] for s in sections}
    train_tbl_docs = {s['doc'] for s in sections if any(t is not None for t in s['targets'])}
    iso = verify_public_isolation(train_manifest, ood_manifest, train_sec_docs, train_tbl_docs, ood_table_docs)

    doc_meta = {}
    for s in sections:
        doc_meta[s['doc']] = {'domain': s['domain'], 'split': s['split']}
    folds = build_stratified_doc_folds(doc_meta, n_folds=5, seed=202601)
    return sections, folds, iso


def cmd_train_folds(args) -> int:
    torch, _, _ = _import_torch()
    np = _import_numpy()
    _, _, AutoTokenizer = _import_transformers()
    _, save_file = _import_safetensors()

    out_dir = _ensure_dir_0700(Path(args.out))
    sections, folds, iso = _load_and_verify_train_data(args)
    write_sanitized_json(out_dir / 'isolation_check.json', iso)

    tokenizer = AutoTokenizer.from_pretrained(str(args.backbone), local_files_only=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    fold_ids = [int(x) for x in args.folds.split(',') if x.strip() != '']

    arm_dir = _ensure_dir_0700(out_dir / 'cv' / args.arm / f'seed_{args.seed}')
    for f_idx in fold_ids:
        fold_dir = _ensure_dir_0700(arm_dir / f'fold_{f_idx}')
        meta_path = fold_dir / 'fold_summary.json'
        if meta_path.exists() and (fold_dir / 'oof_logits.npz').exists() and not args.overwrite:
            print(f'Skipping completed {args.arm} seed={args.seed} fold={f_idx}', flush=True)
            continue

        val_docs = set(folds[f_idx])
        tr_secs = [s for s in sections if s['doc'] not in val_docs]
        va_secs = [s for s in sections if s['doc'] in val_docs]
        fold_seed = int(args.seed) + f_idx * 1000
        res = train_one_model(
            Path(args.backbone), tokenizer, tr_secs, va_secs,
            arm_name=args.arm, seed=fold_seed, device=device,
        )
        model = res['model']
        r_logits, m_logits, meta_rows = predict_sections(
            model, tokenizer, va_secs, ARM_SPECS[args.arm], device,
        )
        np.savez_compressed(
            fold_dir / 'oof_logits.npz',
            role_logits=r_logits.astype(np.float32),
            mark_logits=m_logits.astype(np.float32),
        )
        _chmod_0600(fold_dir / 'oof_logits.npz')
        write_sanitized_json(fold_dir / 'oof_meta.json', meta_rows)

        if args.save_checkpoints:
            ckpt_path = fold_dir / 'model.safetensors'
            save_file(model.state_dict(), str(ckpt_path))
            _chmod_0600(ckpt_path)
            write_sanitized_json(fold_dir / 'architecture_config.json', model.arch_config)

        summary = {
            'arm': args.arm,
            'seed': int(args.seed),
            'fold': f_idx,
            'n_train_sections': len(tr_secs),
            'n_val_sections': len(va_secs),
            'n_val_labelled': len(meta_rows),
            'best_epoch': res['best_epoch'],
            'best_val_loss': res['best_val_loss'],
            'wall_s': res['wall_s'],
            'history': res['history'],
            'created_utc': _utc_now(),
        }
        write_sanitized_json(meta_path, summary)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return 0


def _load_oof_for_arm_seed(out_dir: Path, arm: str, seed: int) -> tuple[Any, Any, list[dict[str, Any]], list[dict[str, Any]]]:
    np = _import_numpy()
    r_list, m_list, meta_all, fold_summaries = [], [], [], []
    for f_idx in range(5):
        fdir = out_dir / 'cv' / arm / f'seed_{seed}' / f'fold_{f_idx}'
        z = np.load(fdir / 'oof_logits.npz')
        r_list.append(z['role_logits'])
        m_list.append(z['mark_logits'])
        meta_all.extend(json.loads((fdir / 'oof_meta.json').read_text(encoding='utf-8')))
        fold_summaries.append(json.loads((fdir / 'fold_summary.json').read_text(encoding='utf-8')))
    return np.concatenate(r_list, axis=0), np.concatenate(m_list, axis=0), meta_all, fold_summaries


def _fit_calibration_from_oof(
    role_logits_np: Any,
    mark_logits_np: Any,
    meta_rows: list[dict[str, Any]],
    n_seeds: int,
) -> dict[str, Any]:
    np = _import_numpy()
    r_idx = [i for i, m in enumerate(meta_rows) if m['role_agreed'] >= 0]
    r_true = [meta_rows[i]['role_agreed'] for i in r_idx]
    r_logits_list = role_logits_np[r_idx].tolist()
    t_role = fit_multiclass_temperature(r_logits_list, r_true)

    scaled = role_logits_np[r_idx] / max(t_role, 1e-6)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs = probs / probs.sum(axis=1, keepdims=True)
    confs = probs.max(axis=1).tolist()
    preds = probs.argmax(axis=1).tolist()
    corr = [1 if p == y else 0 for p, y in zip(preds, r_true)]

    tau5 = solve_wilson_tau(confs, corr, alpha=0.050, n_seeds=n_seeds, min_n_eff=200)
    tau10 = solve_wilson_tau(confs, corr, alpha=0.100, n_seeds=n_seeds, min_n_eff=200)

    t_marks: dict[str, float] = {}
    mark_taus: dict[str, float] = {}
    for m_idx, m_name in enumerate(MARKS):
        mi = [i for i, m in enumerate(meta_rows) if m['marks_agreed'][m_idx] >= 0]
        mt = [meta_rows[i]['marks_agreed'][m_idx] for i in mi]
        ml = mark_logits_np[mi, m_idx].tolist()
        tm = fit_binary_temperature(ml, mt)
        tau_m, _ = fit_mark_threshold(ml, mt, tm)
        t_marks[m_name] = float(tm)
        mark_taus[m_name] = float(tau_m)

    return {
        't_role': float(t_role),
        't_marks': t_marks,
        'tau_5pct': tau5,
        'tau_10pct': tau10,
        'role_accept_tau': float(tau5['tau']),
        'mark_taus': mark_taus,
        'n_seeds': int(n_seeds),
        'n_role_agreed_obs': len(r_true),
    }


def cmd_select_arm(args) -> int:
    out_dir = Path(args.out)
    results: dict[str, Any] = {}
    eligible: list[tuple[float, str]] = []

    for arm in ('A1_narrow_window_soft', 'A2_section_span_agreed_only', 'A3_section_span_soft_split'):
        r_log, m_log, meta, fs = _load_oof_for_arm_seed(out_dir, arm, int(args.seed))
        cal = _fit_calibration_from_oof(r_log, m_log, meta, n_seeds=1)
        ev = evaluate_predictions(
            r_log, m_log, meta,
            t_role=cal['t_role'], t_marks=cal['t_marks'],
            tau_5pct=cal['tau_5pct']['tau'], tau_10pct=cal['tau_10pct']['tau'],
            mark_taus=cal['mark_taus'],
        )
        # Also evaluate standalone cal_val (8 docs inside Fold 0)
        cv_idx = [i for i, m in enumerate(meta) if m['split'] == 'cal_val']
        ev_calval = evaluate_predictions(
            r_log[cv_idx], m_log[cv_idx], [meta[i] for i in cv_idx],
            t_role=cal['t_role'], t_marks=cal['t_marks'],
            tau_5pct=cal['tau_5pct']['tau'], tau_10pct=cal['tau_10pct']['tau'],
            mark_taus=cal['mark_taus'],
        )
        sel_j = ev['role_kappa'] + 0.20 * ev['selective_5pct']['coverage']
        passes_guards = (ev['min_mark_kappa'] >= 0.65) and (ev['ece'] <= 0.035)
        best_epochs = [f['best_epoch'] for f in fs]
        results[arm] = {
            'oof_metrics': ev,
            'cal_val_metrics': ev_calval,
            'calibration_1seed': cal,
            'selection_j': round(float(sel_j), 6),
            'passes_guards': bool(passes_guards),
            'best_epochs': best_epochs,
            'median_best_epoch': int(round(statistics.median(best_epochs))),
            'total_wall_s': round(sum(f['wall_s'] for f in fs), 2),
        }
        if passes_guards:
            eligible.append((sel_j, arm))

    pool = eligible if eligible else [(v['selection_j'], k) for k, v in results.items()]
    pool.sort(key=lambda x: x[0], reverse=True)
    top_j, winner = pool[0]
    # Tie within 0.003 -> A3_section_span_soft_split if eligible (or in pool)
    if 'A3_section_span_soft_split' in dict((a, j) for j, a in pool):
        a3_j = results['A3_section_span_soft_split']['selection_j']
        if abs(top_j - a3_j) <= 0.003:
            winner = 'A3_section_span_soft_split'

    selection = {
        'schema_version': 'd206-ablation-selection-v1',
        'created_utc': _utc_now(),
        'seed': int(args.seed),
        'rule': 'maximize J = role_kappa_oof + 0.20 * cov_5pct_oof s.t. min_mark_kappa >= 0.65 & ECE <= 0.035 (tie <= 0.003 -> A3)',
        'winner': winner,
        'winner_median_best_epoch': results[winner]['median_best_epoch'],
        'arms': results,
    }
    write_sanitized_json(out_dir / 'ablation_selection.json', selection)
    print(f'Selected winner: {winner} (J={results[winner]["selection_j"]:.4f}, median E*={results[winner]["median_best_epoch"]})', flush=True)
    return 0


def cmd_calibrate(args) -> int:
    np = _import_numpy()
    out_dir = Path(args.out)
    sel = json.loads((out_dir / 'ablation_selection.json').read_text(encoding='utf-8'))
    arm = args.arm or sel['winner']
    seeds = [int(s) for s in args.seeds.split(',')]

    r_all, m_all, meta_all = [], [], []
    by_seed_probs = []
    all_best_epochs = []
    ref_keys = None
    for sd in seeds:
        rl, ml, meta, fs = _load_oof_for_arm_seed(out_dir, arm, sd)
        keys = [(m['doc'], m['section'], m['sentence']) for m in meta]
        if ref_keys is None:
            ref_keys = keys
        elif keys != ref_keys:
            raise ValueError(f'OOF sentence ordering mismatch between seeds for {arm}')
        r_all.append(rl)
        m_all.append(ml)
        meta_all.extend(meta)
        all_best_epochs.extend(f['best_epoch'] for f in fs)

    r_cat = np.concatenate(r_all, axis=0)
    m_cat = np.concatenate(m_all, axis=0)
    cal = _fit_calibration_from_oof(r_cat, m_cat, meta_all, n_seeds=len(seeds))
    ev_pooled = evaluate_predictions(
        r_cat, m_cat, meta_all,
        t_role=cal['t_role'], t_marks=cal['t_marks'],
        tau_5pct=cal['tau_5pct']['tau'], tau_10pct=cal['tau_10pct']['tau'],
        mark_taus=cal['mark_taus'],
    )

    # Compute 5-fold OOF consensus probabilities across the 2 seeds on the 80 docs
    t_role = cal['t_role']
    for rl in r_all:
        sc = rl / max(t_role, 1e-6)
        sc = sc - sc.max(axis=1, keepdims=True)
        ex = np.exp(sc)
        by_seed_probs.append(ex / ex.sum(axis=1, keepdims=True))
    consensus_role_probs = np.mean(by_seed_probs, axis=0).astype(np.float32)

    e_star = int(round(statistics.median(all_best_epochs)))
    e_star = min(max(e_star, 6), 10)

    np.savez_compressed(
        out_dir / 'oof_consensus.npz',
        role_probs=consensus_role_probs,
    )
    _chmod_0600(out_dir / 'oof_consensus.npz')
    write_sanitized_json(out_dir / 'oof_consensus_keys.json', [list(k) for k in ref_keys])

    cal_doc = {
        'schema_version': 'd206-calibration-v1',
        'created_utc': _utc_now(),
        'basis': 'LLM-built / public-only provisional',
        'expert_count': 0,
        'arm': arm,
        'seeds': seeds,
        'median_best_epoch_e_star': e_star,
        'all_fold_best_epochs': all_best_epochs,
        'role_classes': list(ROLE_CLASSES),
        'marks': list(MARKS),
        't_role': cal['t_role'],
        't_marks': cal['t_marks'],
        'role_accept_tau': cal['role_accept_tau'],
        'tau_5pct': cal['tau_5pct'],
        'tau_10pct': cal['tau_10pct'],
        'mark_taus': cal['mark_taus'],
        'pooled_oof_metrics': ev_pooled,
    }
    write_sanitized_json(out_dir / 'calibration.json', cal_doc)
    print(
        f'Calibration complete for {arm}: T_role={cal["t_role"]:.4f} '
        f'tau_5pct={cal["tau_5pct"]["tau"]:.4f} (cov={cal["tau_5pct"]["coverage"]:.3f}) E*={e_star}',
        flush=True,
    )
    return 0


def cmd_train_full(args) -> int:
    torch, _, _ = _import_torch()
    np = _import_numpy()
    _, _, AutoTokenizer = _import_transformers()
    _, save_file = _import_safetensors()

    out_dir = Path(args.out)
    cal = json.loads((out_dir / 'calibration.json').read_text(encoding='utf-8'))
    arm = args.arm or cal['arm']
    epochs = int(args.epochs if args.epochs is not None else cal['median_best_epoch_e_star'])

    sections, _, iso = _load_and_verify_train_data(args)
    tokenizer = AutoTokenizer.from_pretrained(str(args.backbone), local_files_only=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    res = train_one_model(
        Path(args.backbone), tokenizer, sections, val_sections=None,
        arm_name=arm, seed=int(args.seed), epochs=epochs, device=device,
    )
    model = res['model']

    # Check finite weights & compute KL vs 5-fold OOF consensus on the 80 docs
    weights_finite = all(bool(torch.isfinite(p).all().item()) for p in model.parameters())
    r_logits, m_logits, meta = predict_sections(model, tokenizer, sections, ARM_SPECS[arm], device)
    logits_finite = bool(np.isfinite(r_logits).all() and np.isfinite(m_logits).all())

    # Align to oof_consensus_keys.json
    cons_keys = [tuple(k) for k in json.loads((out_dir / 'oof_consensus_keys.json').read_text(encoding='utf-8'))]
    cons_probs = np.load(out_dir / 'oof_consensus.npz')['role_probs']
    idx_map = {(m['doc'], m['section'], m['sentence']): i for i, m in enumerate(meta)}
    order = [idx_map[k] for k in cons_keys]
    r_aligned = r_logits[order] / max(float(cal['t_role']), 1e-6)
    r_aligned = r_aligned - r_aligned.max(axis=1, keepdims=True)
    r_exp = np.exp(r_aligned)
    r_probs = r_exp / r_exp.sum(axis=1, keepdims=True)
    # Mean KL(consensus || candidate)
    p = np.clip(cons_probs, 1e-8, 1.0)
    q = np.clip(r_probs, 1e-8, 1.0)
    mean_kl = float(np.mean(np.sum(p * (np.log(p) - np.log(q)), axis=1)))

    cand_dir = _ensure_dir_0700(out_dir / 'candidates' / f'seed_{args.seed}')
    ckpt_path = cand_dir / 'model.safetensors'
    save_file(model.state_dict(), str(ckpt_path))
    _chmod_0600(ckpt_path)
    write_sanitized_json(cand_dir / 'architecture_config.json', model.arch_config)

    cand_summary = {
        'arm': arm,
        'seed': int(args.seed),
        'epochs': epochs,
        'weights_finite': weights_finite,
        'logits_finite': logits_finite,
        'mean_kl_vs_oof_consensus': round(mean_kl, 6),
        'wall_s': res['wall_s'],
        'history': res['history'],
        'checkpoint_sha256': _sha256_file(ckpt_path),
        'created_utc': _utc_now(),
    }
    write_sanitized_json(cand_dir / 'candidate_summary.json', cand_summary)
    print(
        f'Candidate seed={args.seed}: finite={weights_finite and logits_finite} '
        f'mean_kl={mean_kl:.6f} wall={res["wall_s"]:.1f}s',
        flush=True,
    )
    return 0


def cmd_select_prod(args) -> int:
    out_dir = Path(args.out)
    seeds = [int(s) for s in args.seeds.split(',')]
    cands = []
    for sd in seeds:
        sdoc = json.loads((out_dir / 'candidates' / f'seed_{sd}' / 'candidate_summary.json').read_text(encoding='utf-8'))
        cands.append(sdoc)

    healthy = [c for c in cands if c['weights_finite'] and c['logits_finite']]
    if not healthy:
        raise RuntimeError('No healthy finite production candidate found')
    healthy.sort(key=lambda c: c['mean_kl_vs_oof_consensus'])
    best = healthy[0]

    src_dir = out_dir / 'candidates' / f'seed_{best["seed"]}'
    dst_dir = _ensure_dir_0700(out_dir / 'best_model')
    shutil.copy2(src_dir / 'model.safetensors', dst_dir / 'model.safetensors')
    shutil.copy2(src_dir / 'architecture_config.json', dst_dir / 'architecture_config.json')
    _chmod_0600(dst_dir / 'model.safetensors')
    _chmod_0600(dst_dir / 'architecture_config.json')

    prod_sel = {
        'schema_version': 'd206-prod-selection-v1',
        'created_utc': _utc_now(),
        'selected_seed': best['seed'],
        'selected_mean_kl': best['mean_kl_vs_oof_consensus'],
        'checkpoint_sha256': best['checkpoint_sha256'],
        'candidates': cands,
    }
    write_sanitized_json(out_dir / 'prod_selection.json', prod_sel)
    print(f'Selected production seed={best["seed"]} (mean_kl={best["mean_kl_vs_oof_consensus"]:.6f})', flush=True)
    return 0


def cmd_eval_ood(args) -> int:
    torch, _, _ = _import_torch()
    np = _import_numpy()
    _, _, AutoTokenizer = _import_transformers()
    load_file, _ = _import_safetensors()

    out_dir = Path(args.out)
    cal = json.loads((out_dir / 'calibration.json').read_text(encoding='utf-8'))
    prod_sel = json.loads((out_dir / 'prod_selection.json').read_text(encoding='utf-8'))
    arm = cal['arm']

    # Verify isolation again before touching OOD
    train_manifest = json.loads(Path(args.train_manifest).read_text(encoding='utf-8'))
    ood_manifest = json.loads(Path(args.ood_manifest).read_text(encoding='utf-8'))
    train_sections = load_section_dataset(Path(args.train_sections), Path(args.train_table), only_target_sections=False)
    ood_sections = load_section_dataset(Path(args.ood_sections), Path(args.ood_table), only_target_sections=True)
    iso = verify_public_isolation(
        train_manifest,
        ood_manifest,
        {s['doc'] for s in train_sections},
        {s['doc'] for s in train_sections if any(t is not None for t in s['targets'])},
        {s['doc'] for s in ood_sections},
    )

    tokenizer = AutoTokenizer.from_pretrained(str(args.backbone), local_files_only=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. Single shipped production checkpoint
    best_ckpt = out_dir / 'best_model' / 'model.safetensors'
    model = build_model(Path(args.backbone), pooling=ARM_SPECS[arm]['pooling'], dropout=0.15).to(device)
    model.load_state_dict(load_file(str(best_ckpt)))
    r_log, m_log, meta = predict_sections(model, tokenizer, ood_sections, ARM_SPECS[arm], device)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    single_metrics = evaluate_predictions(
        r_log, m_log, meta,
        t_role=cal['t_role'], t_marks=cal['t_marks'],
        tau_5pct=cal['tau_5pct']['tau'], tau_10pct=cal['tau_10pct']['tau'],
        mark_taus=cal['mark_taus'],
    )
    single_boot = cluster_bootstrap_ood(
        r_log, m_log, meta,
        t_role=cal['t_role'], t_marks=cal['t_marks'],
        tau_5pct=cal['tau_5pct']['tau'], tau_10pct=cal['tau_10pct']['tau'],
        mark_taus=cal['mark_taus'],
        n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
    )

    # 2. Diagnostic 5-fold ensemble ceiling (from seed 202602 or 202601 saved fold checkpoints)
    ens_metrics = None
    ens_boot = None
    ens_seed_used = None
    for cand_seed in (202602, 202601):
        ckpts = [out_dir / 'cv' / arm / f'seed_{cand_seed}' / f'fold_{f}' / 'model.safetensors' for f in range(5)]
        if all(p.exists() for p in ckpts):
            ens_seed_used = cand_seed
            r_sum = np.zeros_like(r_log)
            m_sum = np.zeros_like(m_log)
            for p in ckpts:
                fm = build_model(Path(args.backbone), pooling=ARM_SPECS[arm]['pooling'], dropout=0.15).to(device)
                fm.load_state_dict(load_file(str(p)))
                fr, fm_l, _ = predict_sections(fm, tokenizer, ood_sections, ARM_SPECS[arm], device)
                r_sum += fr / 5.0
                m_sum += fm_l / 5.0
                del fm
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            ens_metrics = evaluate_predictions(
                r_sum, m_sum, meta,
                t_role=cal['t_role'], t_marks=cal['t_marks'],
                tau_5pct=cal['tau_5pct']['tau'], tau_10pct=cal['tau_10pct']['tau'],
                mark_taus=cal['mark_taus'],
            )
            ens_boot = cluster_bootstrap_ood(
                r_sum, m_sum, meta,
                t_role=cal['t_role'], t_marks=cal['t_marks'],
                tau_5pct=cal['tau_5pct']['tau'], tau_10pct=cal['tau_10pct']['tau'],
                mark_taus=cal['mark_taus'],
                n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
            )
            break

    eval_summary = {
        'schema_version': 'd206-eval-summary-v1',
        'created_utc': _utc_now(),
        'basis': 'LLM-built / public-only provisional',
        'expert_count': 0,
        'cloud_spend_usd': 0.0,
        'public_only_verified': True,
        'isolation': iso,
        'arm': arm,
        'selected_prod_seed': prod_sel['selected_seed'],
        'best_model_sha256': _sha256_file(best_ckpt),
        'calibration_sha256': _sha256_file(out_dir / 'calibration.json'),
        'ood_n_docs': len({m['doc'] for m in meta}),
        'ood_n_sections': len(ood_sections),
        'ood_n_sentences': len(meta),
        'single_model_ood': single_metrics,
        'single_model_ood_bootstrap': single_boot,
        'ensemble_5fold_seed': ens_seed_used,
        'ensemble_5fold_ood': ens_metrics,
        'ensemble_5fold_ood_bootstrap': ens_boot,
    }
    write_sanitized_json(out_dir / 'eval_summary.json', eval_summary)
    print(
        f'OOD Eval complete ({len(meta)} sents, {eval_summary["ood_n_docs"]} docs): '
        f'single role_kappa={single_metrics["role_kappa"]:.4f} '
        f'cov_5pct={single_metrics["selective_5pct"]["coverage"]:.3f} '
        f'err_5pct={single_metrics["selective_5pct"]["error"]:.4f}',
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    def _add_common(sp: argparse.ArgumentParser):
        sp.add_argument('--out', default=str(DEFAULT_OUT_DIR))
        sp.add_argument('--backbone', default=str(DEFAULT_BACKBONE_DIR))
        sp.add_argument('--train-table', default=str(DEFAULT_TRAIN_TABLE))
        sp.add_argument('--train-sections', default=str(DEFAULT_TRAIN_SECTIONS))
        sp.add_argument('--train-manifest', default=str(DEFAULT_TRAIN_MANIFEST))
        sp.add_argument('--ood-sections', default=str(DEFAULT_OOD_SECTIONS))
        sp.add_argument('--ood-manifest', default=str(DEFAULT_OOD_MANIFEST))
        sp.add_argument('--ood-table', default=str(DEFAULT_OOD_TABLE))

    sp_tf = sub.add_parser('train-folds')
    _add_common(sp_tf)
    sp_tf.add_argument('--arm', required=True, choices=sorted(ARM_SPECS.keys()))
    sp_tf.add_argument('--seed', type=int, default=202601)
    sp_tf.add_argument('--folds', default='0,1,2,3,4')
    sp_tf.add_argument('--save-checkpoints', action='store_true')
    sp_tf.add_argument('--overwrite', action='store_true')
    sp_tf.set_defaults(func=cmd_train_folds)

    sp_sa = sub.add_parser('select-arm')
    _add_common(sp_sa)
    sp_sa.add_argument('--seed', type=int, default=202601)
    sp_sa.set_defaults(func=cmd_select_arm)

    sp_cal = sub.add_parser('calibrate')
    _add_common(sp_cal)
    sp_cal.add_argument('--arm', default=None)
    sp_cal.add_argument('--seeds', default='202601,202602')
    sp_cal.set_defaults(func=cmd_calibrate)

    sp_full = sub.add_parser('train-full')
    _add_common(sp_full)
    sp_full.add_argument('--arm', default=None)
    sp_full.add_argument('--seed', type=int, required=True)
    sp_full.add_argument('--epochs', type=int, default=None)
    sp_full.set_defaults(func=cmd_train_full)

    sp_sp = sub.add_parser('select-prod')
    _add_common(sp_sp)
    sp_sp.add_argument('--seeds', default='202610,202611')
    sp_sp.set_defaults(func=cmd_select_prod)

    sp_ev = sub.add_parser('eval-ood')
    _add_common(sp_ev)
    sp_ev.set_defaults(func=cmd_eval_ood)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
