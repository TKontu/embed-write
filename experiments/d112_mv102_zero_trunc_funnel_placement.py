"""MV-108: D-112 Two-Layer Zero-Truncation MV-102 Placement Funnel (hybrid_mv102_mv97_bge_oof, r85/r80/r75)
-> Strong Local LLM Verifier (qwen4-35b-a3b-iq4 + qwen3.8-27b-hq, Reusing Verified MV-96 + MV-100 + MV-103
Part A Judgments) for G-05 Placement.

Directly follows audited MV-102 (PR #1594, zero-truncation long-context 3-seed ModernBERT-large,
hybrid_mv102_mv97_bge_oof ROC-AUC 0.9232, PR-AUC 0.5240) and audited MV-103 (PR #1587, two_layer_mv99_qwen2m_oof
PR-AUC 0.6620, 1.3333 FF/doc at R50 — 0.33 FF/doc above the G-05 <= 1.0 FF/doc bar) to test whether upgrading
Stage 1 to MV-102's zero-truncation funnel closes the final gap to G-05 operational placement on
MV-91/MV-94/MV-96/MV-97/MV-99/MV-100/MV-102/MV-103's exact 5,208-item denominator (246 planted cross-paragraph
positives + 4,962 unperturbed negatives across 246 multi-paragraph sections / 24 docs / 5 verbatim folds;
private test_half completely untouched; 100% offline/local $0.00 USD cloud spend under ``gq`` with card-agnostic
placement-safe D-089 conditional unload).

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112,
D-115, I9) — NOT a G-05 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment,
and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 37 pinned upstream files
as raw bytes. They NEVER parse any upstream JSON/JSONL/NPZ/NPY file, NEVER call ``numpy.load``, run 0 GPU fits,
and send 0 LLM requests ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv108-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_mv102_zero_trunc_funnel_placement freeze --out /work/embed-write/output/moves/mv108-r313
    python -m experiments.d112_mv102_zero_trunc_funnel_placement verify-freeze --out /work/embed-write/output/moves/mv108-r313
    python -m experiments.d112_mv102_zero_trunc_funnel_placement build-funnel --out /work/embed-write/output/moves/mv108-r313
    python -m experiments.d112_mv102_zero_trunc_funnel_placement verify --model-arm qwen4_35b --out /work/embed-write/output/moves/mv108-r313
    python -m experiments.d112_mv102_zero_trunc_funnel_placement verify --model-arm qwen38_27b --out /work/embed-write/output/moves/mv108-r313
    python -m experiments.d112_mv102_zero_trunc_funnel_placement evaluate --out /work/embed-write/output/moves/mv108-r313
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_mv84_init_misplacement_detector as mv99
from experiments import d112_mv97_funnel_and_local_grounding as mv100
from experiments import d112_mv99_funnel_and_decoupled_grounding as mv103
from experiments import d112_mv99_long_context_multiseed_misplacement as mv102
from experiments import d112_placement_discovery as pd
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_trained_misplacement_detector as mv97
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-108'
GATE = 'd112_mv102_zero_trunc_funnel_placement'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-mv102-zero-trunc-funnel-placement-v1'

MV84_DIR = slow.MV84_DIR
MV91_RESULTS_PATH = slow.MV91_RESULTS_PATH
MV94_DIR = slow.OUT
MV96_DIR = mv96.OUT
MV97_DIR = mv97.OUT
MV99_DIR = mv99.OUT
MV100_DIR = mv100.OUT
MV102_DIR = mv102.OUT
MV103_DIR = mv103.OUT
UNITS_PATH = slow.UNITS_PATH
VECTORS_DIR = slow.VECTORS_DIR
OUT = Path('/work/embed-write/output/moves/mv108-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODEL_ARMS = mv100.MODEL_ARMS
MODEL_ARM_SPECS = mv100.MODEL_ARM_SPECS

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'funnel_manifest.json',
    'part_a_qwen4_35b.jsonl',
    'verify_summary_qwen4_35b.json',
    'part_a_qwen38_27b.jsonl',
    'verify_summary_qwen38_27b.json',
    'results.json',
)

MV84_PINNED_FILES = mv103.MV84_PINNED_FILES
MV94_PINNED_FILES = (
    'freeze.json',
    'funnel_manifest.json',
    'results.json',
)
MV96_PINNED_FILES = (
    'freeze.json',
    'part_a_qwen4_35b.jsonl',
    'part_a_qwen38_27b.jsonl',
    'results.json',
)
MV97_PINNED_FILES = mv103.MV97_PINNED_FILES
MV99_PINNED_FILES = mv103.MV99_PINNED_FILES
MV100_PINNED_FILES = (
    'freeze.json',
    'funnel_manifest.json',
    'part_a_qwen4_35b.jsonl',
    'part_a_qwen38_27b.jsonl',
    'results.json',
)
MV102_PINNED_FILES = (
    'freeze.json',
    'oof_predictions.npz',
    'results.json',
)
MV103_PINNED_FILES = (
    'freeze.json',
    'funnel_manifest.json',
    'part_a_qwen4_35b.jsonl',
    'part_a_qwen38_27b.jsonl',
    'results.json',
)
V3_VECTORS_PINNED_FILES = mv103.V3_VECTORS_PINNED_FILES

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': dict(mv103.DEFAULT_EXPECTED_SHA256['mv84']),
    'mv91': dict(mv103.DEFAULT_EXPECTED_SHA256['mv91']),
    'mv94': {k: mv103.DEFAULT_EXPECTED_SHA256['mv94'][k] for k in MV94_PINNED_FILES},
    'mv96': {k: mv103.DEFAULT_EXPECTED_SHA256['mv96'][k] for k in MV96_PINNED_FILES},
    'mv97': dict(mv103.DEFAULT_EXPECTED_SHA256['mv97']),
    'mv99': dict(mv103.DEFAULT_EXPECTED_SHA256['mv99']),
    'mv100': {k: mv103.DEFAULT_EXPECTED_SHA256['mv100'][k] for k in MV100_PINNED_FILES},
    'mv102': {
        'freeze.json': '83117caf07e36226ebd72ad7a34139a22134b02f03cee6b3a5f21b267d3e71a0',
        'oof_predictions.npz': 'b4d62ee11addfa56012f341984ac4c055d2e63609baf0e5190cd7f9da4327a48',
        'results.json': '480c48babea3b3a8f651618c89f7d24d7975a564ee9748d9e6e52b1c56710a9e',
    },
    'mv103': {
        'freeze.json': 'd17179c630237c8bf6051a3135e4e0c84f1ca79cab26d0e0c9a3296dcdc8bd60',
        'funnel_manifest.json': '7ece51de628d16a2f72ca47e2b668c4cf26bc230304ae5c1b571d22af6900e9c',
        'part_a_qwen4_35b.jsonl': '62009c8df73ef648d40853ec1a757beb252273fb2eec47790b306852f4a281fc',
        'part_a_qwen38_27b.jsonl': 'e2f71b27c0334b69c2a39bd983493f9bb934293b7bc12fc01f74edb74e68f29f',
        'results.json': '91d029cd7392db7387157a1fe2e3fefc0e13bf6338bfbbfa23de28ec4d00e074',
    },
    'v3_units': dict(mv103.DEFAULT_EXPECTED_SHA256['v3_units']),
    'v3_vectors': dict(mv103.DEFAULT_EXPECTED_SHA256['v3_vectors']),
}

TEMPERATURE = slow.TEMPERATURE  # 0.0
MAX_TOKENS_BY_ARM = mv100.MAX_TOKENS_BY_ARM
PROMPT_MAX_CHARS = slow.PROMPT_MAX_CHARS  # 32000
MAX_ATTEMPTS = slow.MAX_ATTEMPTS  # 3
HTTP_TIMEOUT = slow.HTTP_TIMEOUT  # 600.0

N_FOLDS = slow.N_FOLDS
PART_A_PERTURB_SEED = slow.PART_A_PERTURB_SEED  # 91001 verbatim MV-91..MV-103
PART_A_INSERT_SEED = slow.PART_A_INSERT_SEED    # 93001 verbatim MV-93..MV-103
PART_A_RECALL_TIERS = (0.85, 0.80, 0.75)
PART_A_FUNNEL_MAX_ITEMS = 2000

BOOTSTRAP_DRAWS = 2000
BOOT_SEED = 108100

TWO_LAYER_LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = slow.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = slow.LOGISTIC_MAX_ITER
PARITY_ATOL = slow.PARITY_ATOL  # 1e-12
STD_ATOL = slow.STD_ATOL
SLOW_TIEBREAK_EPS = slow.SLOW_TIEBREAK_EPS  # 1e-6

G05_MIN_PRECISION = slow.G05_MIN_PRECISION  # 0.70
G05_MIN_RECALL = slow.G05_MIN_RECALL  # 0.50
G05_MAX_FF_PER_DOC = slow.G05_MAX_FF_PER_DOC  # 1.0

PRIMARY_PLACEMENT_ARMS = (
    'mv108_mv102_funnel_qwen4',
    'mv108_mv102_funnel_qwen38',
    'mv108_mv102_funnel_2m_qwen',
    'two_layer_mv102_qwen4_oof',
    'two_layer_mv102_qwen38_oof',
    'two_layer_mv102_qwen2m_oof',
)

STRATIFIED_DIAG_ARMS = (
    'hybrid_mv102_mv97_bge_oof',
    'mv103_mv99_funnel_2m_qwen',
    'two_layer_mv99_qwen2m_oof',
    *PRIMARY_PLACEMENT_ARMS,
)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 two-layer zero-truncation MV-102 placement funnel '
    '(hybrid_mv102_mv97_bge_oof, r85 -> r80 -> r75 fallback) -> strong local LLM verifier '
    '(qwen4-35b-a3b-iq4 + qwen3.8-27b-hq, reusing verified MV-96 + MV-100 + MV-103 Part A judgments) '
    'discovery (Round 216, D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, '
    'D-115, I9) on MV-91/MV-94/MV-96/MV-97/MV-99/MV-100/MV-102/MV-103 exact 5,208-item placement '
    'denominator (246 planted positives + 4,962 unperturbed negatives across 246 multi-paragraph sections / '
    '24 docs / 5 verbatim folds; private test_half completely untouched; $0.00 USD cloud spend). '
    'NOT a G-05 pass and NOT MV-46 final operator-edited scheme; carries zero expert/operator judgment; '
    'decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-108 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_llm_leases_and_d089_unloads': (
        'Step 2 verify for qwen4_35b and qwen38_27b must run under gq -c llm=<model> using $GQ_MODEL '
        'and execute placement-safe card-agnostic D-089 conditional unload on exit.'
    ),
}

VERDICT_RULES = {
    'mv108_placement_g05_verdict': {
        'target': (
            'Primary MV-108 arms {mv108_mv102_funnel_qwen4, mv108_mv102_funnel_qwen38, '
            'mv108_mv102_funnel_2m_qwen, two_layer_mv102_qwen4_oof, two_layer_mv102_qwen38_oof, '
            'two_layer_mv102_qwen2m_oof} vs two_layer_mv99_qwen2m_oof on exact 5,208-item denominator'
        ),
        'rescues_placement_to_g05_bar': (
            'any primary MV-108 arm achieves precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 '
            'AND unperturbed_ff_per_doc_at_r50 <= 1.0'
        ),
        'beats_mv103_below_g05_bar': (
            'no primary MV-108 arm clears G-05 bar, AND any primary MV-108 arm achieves '
            '(delta_pr_auc.ci_lo > 0.0 OR delta_recall_at_1ff.ci_lo > 0.0) vs two_layer_mv99_qwen2m_oof'
        ),
        'no_gain_over_mv103': 'otherwise',
    },
    'mv108_longctx_funnel_gain_verdict': {
        'target': (
            'Stratified >2048-token stratum (MV-102 exact eval_section_exceeded_2048 mask) '
            'paired delta_pr_auc vs two_layer_mv99_qwen2m_oof'
        ),
        'longctx_funnel_lifts_long_sections': (
            'exceeded_2048 stratum is non-empty with both classes AND any primary MV-108 arm achieves '
            '>2048-token delta_pr_auc.ci_lo > 0.0 vs two_layer_mv99_qwen2m_oof'
        ),
        'longctx_funnel_neutral_or_mixed': 'otherwise',
    },
    'mv108_two_layer_vs_funnel_only_verdict': {
        'target': (
            'Paired delta_pr_auc of two_layer_mv102_qwen2m_oof minus mv108_mv102_funnel_2m_qwen '
            'on exact 5,208-item denominator'
        ),
        'two_layer_beats_funnel_only': (
            '(two_layer_mv102_qwen2m_oof - mv108_mv102_funnel_2m_qwen) delta_pr_auc.ci_lo > 0.0'
        ),
        'funnel_only_matches_or_beats_two_layer': 'otherwise',
    },
}


# --- Helpers & Placement-Safe Card-Agnostic D-089 Unload ----------------------------------------------------------

_extract_json_object = slow._extract_json_object
_part_a_prompt_sha256 = mv100._part_a_prompt_sha256
_escape_ere = mv103._escape_ere


def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mv102.__file__).name: mtm._sha256_file(mv102.__file__),
        **mv103._code_hashes(),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'part_a_perturb': PART_A_PERTURB_SEED,
        'part_a_insert': PART_A_INSERT_SEED,
        'boot': BOOT_SEED,
    }


def _synthetic_smoke_items() -> list[dict]:
    """2-item Part A synthetic smoke batch run before any live corpus prompt."""
    return [item for _part, item in slow._synthetic_smoke_items()[:2]]


def _select_oof_funnel_3tier(
    scores: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    recall_tiers: tuple[float, ...] = PART_A_RECALL_TIERS,
    funnel_max_items: int = PART_A_FUNNEL_MAX_ITEMS,
) -> tuple[list[bool], list[float], float, bool, int]:
    """Select strictly OOF per-fold thresholds tau_k on fold != k across deterministic recall tiers (r85->r80->r75)."""
    def _run_target(target_r: float) -> tuple[list[bool], list[float]]:
        taus: list[float] = []
        mask = np.zeros(len(scores), dtype=bool)
        for k in range(n_folds):
            tr = folds != k
            va = folds == k
            tau_k = rescue._select_tau_for_recall_safe(scores[tr], y[tr], target_recall=target_r)
            taus.append(float(tau_k))
            mask[va] = scores[va] >= tau_k
        return [bool(x) for x in mask], taus

    last_mask: list[bool] = []
    last_taus: list[float] = []
    for tier_idx, target_r in enumerate(recall_tiers):
        mask, taus = _run_target(target_r)
        last_mask, last_taus = mask, taus
        if sum(mask) <= funnel_max_items or tier_idx == len(recall_tiers) - 1:
            return mask, taus, float(target_r), tier_idx > 0, tier_idx
    return last_mask, last_taus, float(recall_tiers[-1]), len(recall_tiers) > 1, len(recall_tiers) - 1


def build_d089_unload_command(
    arm: str,
    *,
    model_id: str | None = None,
    out: Path = OUT,
) -> str:
    """Return card-agnostic, placement-safe D-089 conditional unload command with escaped ERE regex."""
    if arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model arm {arm!r}')
    spec = MODEL_ARM_SPECS[arm]
    plain_claim = str(spec['claim']).removeprefix('llm=')
    plain_claim_re = _escape_ere(plain_claim)
    note = f'embed-write MV-108 {arm} unload'
    if model_id is None:
        summary_path = Path(out) / f'verify_summary_{arm}.json'
        prefix = (
            'MODEL_ID=$(/work/embed-write/.venv/bin/python -c '
            f'"import json, pathlib; p = pathlib.Path(\'{summary_path}\'); '
            f'print((json.loads(p.read_text()) if p.is_file() else {{}}).get(\'model\') or \'{plain_claim}\')") && '
            '[ -n "$MODEL_ID" ] && '
        )
        target = '"$MODEL_ID"'
    else:
        prefix = ''
        target = model_id
    inner = (
        'base="${1#c[02].}"; '
        f'n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\\.)?{plain_claim_re}(->c[02]\\.{plain_claim_re})?( |$)"); '
        '[ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; '
        '. /work/gpuqueue/.env; '
        'running_json=$(printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
        'curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && '
        'cids=$(/work/embed-write/.venv/bin/python -c '
        '"import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); '
        'items = data.get(\\"running\\", data) if isinstance(data, dict) else data; '
        'pat = re.compile(r\\"^(c[02]\\.)?\\" + re.escape(base) + r\\"\\Z\\"); '
        'ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) '
        'for m in (it.get(\\"model\\") or it.get(\\"id\\"),) if isinstance(m, str) and pat.match(m)]; '
        'print(\\"\\n\\".join(dict.fromkeys(ids)))" "$base" "$running_json") || '
        '{ case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; '
        '[ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; '
        'for cid in $cids; do '
        'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
        'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; '
        'done'
    )
    return (
        f'{prefix}'
        f'/work/gpuqueue/bin/gq run -c llm={target} -e 1m -n "{note}" -- bash -c \'{inner}\' _ '
        f'{target}'
    )


def _step2_commands(out: Path, record_path: Path | None) -> dict[str, str]:
    rec_flag = ''
    if record_path is not None:
        rp = Path(record_path)
        try:
            rp_display = rp.resolve().relative_to(mtm.REPO)
        except ValueError:
            rp_display = rp
        rec_flag = f' --record {rp_display}'
    cmds = {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-108 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv102_zero_trunc_funnel_placement verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'build_funnel': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-108 build-funnel" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv102_zero_trunc_funnel_placement build-funnel '
            f'--out {out}{rec_flag}'
        ),
    }
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'verify_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["estimate"]} '
            f'-n "embed-write MV-108 Step 2 verify {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv102_zero_trunc_funnel_placement verify '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_{arm}'] = build_d089_unload_command(arm, out=out)
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-108 evaluate" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.d112_mv102_zero_trunc_funnel_placement evaluate '
        f'--out {out}{rec_flag}'
    )
    return cmds


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ READS) -----------

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv96_dir: Path = MV96_DIR,
    mv97_dir: Path = MV97_DIR,
    mv99_dir: Path = MV99_DIR,
    mv100_dir: Path = MV100_DIR,
    mv102_dir: Path = MV102_DIR,
    mv103_dir: Path = MV103_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 37 pinned upstream files strictly by raw-byte SHA-256 (0 JSON/JSONL/NPZ reads, 0 np.load)."""
    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', Path(mv84_dir), MV84_PINNED_FILES),
        ('mv91', Path(mv91_results_path).parent, (Path(mv91_results_path).name,)),
        ('mv94', Path(mv94_dir), MV94_PINNED_FILES),
        ('mv96', Path(mv96_dir), MV96_PINNED_FILES),
        ('mv97', Path(mv97_dir), MV97_PINNED_FILES),
        ('mv99', Path(mv99_dir), MV99_PINNED_FILES),
        ('mv100', Path(mv100_dir), MV100_PINNED_FILES),
        ('mv102', Path(mv102_dir), MV102_PINNED_FILES),
        ('mv103', Path(mv103_dir), MV103_PINNED_FILES),
        ('v3_units', Path(units_path).parent, (Path(units_path).name,)),
        ('v3_vectors', Path(vectors_dir), V3_VECTORS_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = pd._verify_file_hashes(base_dir, filenames, exp_group, group_name)
    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv96_dir: Path = MV96_DIR,
    mv97_dir: Path = MV97_DIR,
    mv99_dir: Path = MV99_DIR,
    mv100_dir: Path = MV100_DIR,
    mv102_dir: Path = MV102_DIR,
    mv103_dir: Path = MV103_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 37 upstream files as raw bytes ONLY and writes strictly freeze.json."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    for fname in STEP2_ONLY_FILES:
        if (out / fname).exists():
            raise SystemExit(f'refused: Step 2 output already exists at {out / fname}')
    out.mkdir(mode=0o700, parents=True, exist_ok=True)

    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv94_dir=mv94_dir,
        mv96_dir=mv96_dir,
        mv97_dir=mv97_dir,
        mv99_dir=mv99_dir,
        mv100_dir=mv100_dir,
        mv102_dir=mv102_dir,
        mv103_dir=mv103_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        expected_sha256=expected_sha256,
    )
    code_sha = _code_hashes()
    step2_cmds = _step2_commands(out, record_path)

    freeze_obj = {
        'gate': GATE,
        'row': ROW,
        'decision': DECISION,
        'strategic_decision': STRATEGIC_DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g05_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'upstream_json_parsed': False,
        'np_load_called': False,
        'gpu_fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'model_arms': MODEL_ARM_SPECS,
        'llm_spec': {
            'model_env': 'GQ_MODEL',
            'temperature': TEMPERATURE,
            'max_tokens_by_arm': MAX_TOKENS_BY_ARM,
            'prompt_max_chars': PROMPT_MAX_CHARS,
            'max_attempts': MAX_ATTEMPTS,
            'http_timeout_s': HTTP_TIMEOUT,
            'smoke_items': 2,
            'strip_think_before_json': True,
            'd089_unload_required': True,
        },
        'prompts': {
            'part_a_controlled_verbatim_from': 'MV-94/MV-96/MV-100/MV-103 (experiments/d112_two_layer_slow_verifier.py)',
            'part_a_system': slow.PART_A_SYSTEM_PROMPT,
            'part_a_user_template': slow.PART_A_USER_TEMPLATE,
            'part_a_json_schema': slow.PART_A_JSON_SCHEMA,
        },
        'evaluation_spec': {
            'denominator': 'exact_mv91_mv94_mv96_mv97_mv99_mv100_mv102_mv103_5208_items',
            'funnel_score_source': (
                'recomputed strictly OOF MV-102 hybrid_mv102_mv97_bge_oof '
                '(L2-logistic [bge_centred_loo, mv97_trained_modernbert_base, mv102_longctx_large_ens3], '
                'parity <= 1e-12 vs mv102-r313/results.json)'
            ),
            'funnel_recall_tiers': list(PART_A_RECALL_TIERS),
            'funnel_max_items': PART_A_FUNNEL_MAX_ITEMS,
            'three_source_overlap_reuse_policy': (
                'exact prompt_sha256 identity vs mv94/funnel_manifest.json + status==ok in mv96/part_a_<arm>.jsonl, '
                'vs mv100/funnel_manifest.json + status==ok in mv100/part_a_<arm>.jsonl, AND '
                'vs mv103/funnel_manifest.json + status==ok in mv103/part_a_<arm>.jsonl '
                '(fail-closed on prompt mismatch, missing/non-ok entry, or cross-source inconsistency; '
                'priority order mv96 -> mv100 -> mv103); truly unseen MV-102 delta items queried fresh; '
                'non-funnel items receive slow_score=0.0'
            ),
            'mv108_part_a_tiebreak': 'SLOW_TIEBREAK_EPS * hybrid_mv102_mv97_bge_oof',
            'mv103_part_a_tiebreak': 'SLOW_TIEBREAK_EPS * mv99_hybrid_mv84_large_mv97_bge_oof (exact MV-103 parity)',
            'part_a_two_layer_oof_features': {
                'two_layer_mv102_qwen4_oof': [
                    'bge_centred_loo', 'mv97_trained_modernbert_base',
                    'mv102_longctx_large_ens3', 'slow_qwen4_mv108',
                ],
                'two_layer_mv102_qwen38_oof': [
                    'bge_centred_loo', 'mv97_trained_modernbert_base',
                    'mv102_longctx_large_ens3', 'slow_qwen38_mv108',
                ],
                'two_layer_mv102_qwen2m_oof': [
                    'bge_centred_loo', 'mv97_trained_modernbert_base',
                    'mv102_longctx_large_ens3', 'slow_2m_qwen_mv108',
                ],
            },
            'stratified_2048_stratum_source': 'exact mv102/oof_predictions.npz eval_section_exceeded_2048 boolean mask',
            'two_layer_logistic_lambda': TWO_LAYER_LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'parity_atol': PARITY_ATOL,
            'slow_tiebreak_eps': SLOW_TIEBREAK_EPS,
            'g05_bars': {
                'min_precision': G05_MIN_PRECISION,
                'min_recall': G05_MIN_RECALL,
                'max_unperturbed_ff_per_doc': G05_MAX_FF_PER_DOC,
            },
        },
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'seeds': _seeds_dict(),
        'verdict_rules': VERDICT_RULES,
        'step2_preconditions': STEP2_PRECONDITIONS,
        'step2_commands': step2_cmds,
        'code_sha256': code_sha,
        'upstream_sha256': verified['upstream_sha256'],
    }

    frz_path = out / 'freeze.json'
    ood._atomic_json(frz_path, freeze_obj)
    frz_sha = mtm._sha256_file(frz_path)

    if record_path is not None:
        rec_obj = {
            'status': 'frozen',
            'freeze_sha256': frz_sha,
            **freeze_obj,
        }
        ood._atomic_json(Path(record_path), rec_obj)

    return freeze_obj


def verify_freeze(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv96_dir: Path = MV96_DIR,
    mv97_dir: Path = MV97_DIR,
    mv99_dir: Path = MV99_DIR,
    mv100_dir: Path = MV100_DIR,
    mv102_dir: Path = MV102_DIR,
    mv103_dir: Path = MV103_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-108 Step 1 freeze (raw-byte hashes ONLY, 0 upstream JSON/NPZ reads, 0 np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv108/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    for flag in ('step2_run', 'upstream_json_parsed', 'np_load_called'):
        if frz.get(flag) is not False:
            raise SystemExit(f'refused: Step 1 freeze.json must record {flag}=false')
    if frz.get('gpu_fits_run') != 0 or frz.get('requests_sent') != 0 or frz.get('cloud_spend_usd') != 0.0:
        raise SystemExit('refused: Step 1 freeze.json must record gpu_fits_run=0, requests_sent=0, cloud_spend_usd=0.0')
    if frz.get('bootstrap_draws') != BOOTSTRAP_DRAWS:
        raise SystemExit('refused: Step 1 freeze.json bootstrap_draws mismatch')

    present = sorted(p.name for p in out.iterdir())
    if not allow_step2_outputs and present != sorted(STEP1_FILES):
        raise SystemExit(f'refused: Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    if 'freeze.json' not in present:
        raise SystemExit('refused: missing required Step 1 file freeze.json')

    cur_code = _code_hashes()
    if frz.get('code_sha256') != cur_code:
        raise SystemExit('refused: code has changed since freeze.json')

    pinned_upstream = frz.get('upstream_sha256')
    req_groups = {
        'mv84', 'mv91', 'mv94', 'mv96', 'mv97', 'mv99',
        'mv100', 'mv102', 'mv103', 'v3_units', 'v3_vectors',
    }
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv94_dir=mv94_dir,
        mv96_dir=mv96_dir,
        mv97_dir=mv97_dir,
        mv99_dir=mv99_dir,
        mv100_dir=mv100_dir,
        mv102_dir=mv102_dir,
        mv103_dir=mv103_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        expected_sha256=check_expected,
    )
    if pinned_upstream != verified['upstream_sha256']:
        raise SystemExit('refused: upstream_sha256 in freeze.json does not match disk')

    frz_sha = mtm._sha256_file(frz_path)
    record_sha = None
    if record_path is not None:
        rec = mtm._load_json(Path(record_path), 'preregistration record')
        if rec.get('freeze_sha256') != frz_sha:
            raise SystemExit('refused: preregistration record freeze_sha256 mismatch')
        if rec.get('code_sha256') != cur_code:
            raise SystemExit('refused: preregistration record code_sha256 mismatch')
        if rec.get('upstream_sha256') != pinned_upstream:
            raise SystemExit('refused: preregistration record upstream_sha256 mismatch')
        rec_body = {k: v for k, v in rec.items() if k not in ('status', 'freeze_sha256')}
        if rec_body != frz:
            raise SystemExit('refused: preregistration record body does not match freeze.json')
        record_sha = mtm._sha256_file(Path(record_path))

    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'step2_run': False,
        'upstream_json_parsed': False,
        'np_load_called': False,
        'gpu_fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'files': present,
        'freeze': frz,
    }


# --- Step 2a: build-funnel (MV-102 hybrid_mv102_mv97_bge_oof OOF r85->r80->r75 funnel & 3-source provenance) ----

def build_funnel(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv96_dir: Path = MV96_DIR,
    mv97_dir: Path = MV97_DIR,
    mv99_dir: Path = MV99_DIR,
    mv100_dir: Path = MV100_DIR,
    mv102_dir: Path = MV102_DIR,
    mv103_dir: Path = MV103_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    funnel_max_items: int = PART_A_FUNNEL_MAX_ITEMS,
    check_parity: bool = True,
) -> dict:
    """Step 2a: Build OOF r85/r80/r75 funnel on MV-102 hybrid_mv102_mv97_bge_oof & 3-source reuse provenance."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    mv94_dir = Path(mv94_dir)
    mv97_dir = Path(mv97_dir)
    mv99_dir = Path(mv99_dir)
    mv100_dir = Path(mv100_dir)
    mv102_dir = Path(mv102_dir)
    mv103_dir = Path(mv103_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv94_dir=mv94_dir,
        mv96_dir=mv96_dir,
        mv97_dir=mv97_dir,
        mv99_dir=mv99_dir,
        mv100_dir=mv100_dir,
        mv102_dir=mv102_dir,
        mv103_dir=mv103_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest94 = mtm._load_json(mv94_dir / 'funnel_manifest.json', 'mv94/funnel_manifest.json')
    manifest100 = mtm._load_json(mv100_dir / 'funnel_manifest.json', 'mv100/funnel_manifest.json')
    manifest103 = mtm._load_json(mv103_dir / 'funnel_manifest.json', 'mv103/funnel_manifest.json')
    pa_meta94 = manifest94['part_a']['all_items_meta']
    pa_meta100 = manifest100['part_a']['all_items_meta']
    pa_meta103 = manifest103['part_a']['all_items_meta']
    mv94_funnel_by_id = {it['item_id']: it for it in manifest94['part_a']['funnel_items']}
    mv100_funnel_by_id = {it['item_id']: it for it in manifest100['part_a']['funnel_items']}
    mv103_funnel_by_id = {it['item_id']: it for it in manifest103['part_a']['funnel_items']}

    plan = mtm._load_json(mv84_dir / 'plan.json', 'mv84/plan.json')
    role_classes = pd._extract_role_classes(plan, 'mv84')
    mark_names = pd._extract_mark_names(plan, 'mv84')
    records, all_docs, fold_of_doc = rescue._load_mv84_aligned_records_with_p_role_max(
        mv84_dir, units_path, vectors_dir, role_classes, mark_names,
    )
    sec_texts = slow._load_section_texts(mv84_dir)
    a_all = slow._build_part_a_records(
        records, sec_texts, fold_of_doc=fold_of_doc,
        perturb_seed=PART_A_PERTURB_SEED, insert_seed=PART_A_INSERT_SEED,
    )

    all_ids = [str(it['item_id']) for it in a_all]
    meta94_ids = [str(m['item_id']) for m in pa_meta94]
    meta100_ids = [str(m['item_id']) for m in pa_meta100]
    meta103_ids = [str(m['item_id']) for m in pa_meta103]
    if all_ids != meta94_ids or meta100_ids != meta94_ids or meta103_ids != meta94_ids:
        raise SystemExit('refused: item_ids mismatch across reconstructed Part A, mv94, mv100, and mv103 funnel_manifest')
    if (
        all_docs != list(manifest94['all_docs'])
        or all_docs != list(manifest100['all_docs'])
        or all_docs != list(manifest103['all_docs'])
    ):
        raise SystemExit('refused: all_docs mismatch vs mv94/mv100/mv103 funnel_manifest')

    bge = np.asarray([float(it['bge_centred_loo']) for it in a_all], dtype=np.float64)
    bge94 = np.asarray([float(m['bge_centred_loo']) for m in pa_meta94], dtype=np.float64)
    y_a = np.asarray([int(it['y']) for it in a_all], dtype=np.int8)
    folds_a = np.asarray([int(it['fold']) for it in a_all], dtype=np.int64)
    docs_a = [it['doc'] for it in a_all]
    if float(np.max(np.abs(bge94 - bge))) > PARITY_ATOL:
        raise SystemExit('refused: bge_centred_loo mismatch across mv84 and mv94')

    mv97_logits = mv99._load_verified_oof_npz(
        mv97_dir / 'oof_predictions.npz', 'mv97/oof_predictions.npz', meta94_ids, y_a, folds_a, bge,
    )
    mv99_logits = mv99._load_verified_oof_npz(
        mv99_dir / 'oof_predictions.npz', 'mv99/oof_predictions.npz', meta94_ids, y_a, folds_a, bge,
    )
    mv102_npz = mv102._load_mv102_oof_npz(
        mv102_dir / 'oof_predictions.npz', meta94_ids, y_a, folds_a, bge,
    )
    mv102_ens3_logits = mv102_npz['ens_logits']
    eval_n_windows = mv102_npz['eval_section_n_windows']
    eval_exceeded_2048 = mv102_npz['eval_section_exceeded_2048']

    hybrid_mv99_oof, _ = mv99._fit_oof_logistic(
        [bge, mv97_logits, mv99_logits],
        y_a,
        folds_a,
        n_folds=N_FOLDS,
        arm_name='hybrid_mv84_large_mv97_bge_oof',
    )
    hybrid_mv102_oof, hybrid_mv102_folds = mv99._fit_oof_logistic(
        [bge, mv97_logits, mv102_ens3_logits],
        y_a,
        folds_a,
        n_folds=N_FOLDS,
        arm_name='hybrid_mv102_mv97_bge_oof',
    )

    metric_keys = (
        'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
        'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
    )
    if check_parity:
        bge_m = rescue.evaluate_oof_operational_metrics_safe(
            bge, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=10, bootstrap_seed=BOOT_SEED,
        )
        m102_m = rescue.evaluate_oof_operational_metrics_safe(
            mv102_ens3_logits, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=10, bootstrap_seed=BOOT_SEED,
        )
        hy102_m = rescue.evaluate_oof_operational_metrics_safe(
            hybrid_mv102_oof, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=10, bootstrap_seed=BOOT_SEED,
        )
        hy99_m = rescue.evaluate_oof_operational_metrics_safe(
            hybrid_mv99_oof, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=10, bootstrap_seed=BOOT_SEED,
        )
        mv91_ref = mtm._load_json(Path(mv91_results_path), 'mv91/results.json')
        mv102_ref = mtm._load_json(mv102_dir / 'results.json', 'mv102/results.json')
        mv103_ref = mtm._load_json(mv103_dir / 'results.json', 'mv103/results.json')
        build_parity = mv100._check_metric_parity_pairs(
            [
                ('mv91.bge_centred_loo', bge_m, mv91_ref['part_a_placement']['task_a1_1to1']['arms']['bge_centred_loo']),
                ('mv102.fast_bge_centred_loo', bge_m, mv102_ref['arms']['fast_bge_centred_loo']),
                ('mv102.mv102_longctx_large_ens3', m102_m, mv102_ref['arms']['mv102_longctx_large_ens3']),
                ('mv102.hybrid_mv102_mv97_bge_oof', hy102_m, mv102_ref['arms']['hybrid_mv102_mv97_bge_oof']),
                ('mv103.mv99_hybrid_mv84_large_mv97_bge_oof', hy99_m, mv103_ref['part_a_placement']['arms']['mv99_hybrid_mv84_large_mv97_bge_oof']),
            ],
            metric_keys,
        )
    else:
        build_parity = {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}

    in_funnel, fold_taus, recall_used, fallback_triggered, fallback_tier = _select_oof_funnel_3tier(
        hybrid_mv102_oof,
        y_a,
        folds_a,
        n_folds=N_FOLDS,
        recall_tiers=PART_A_RECALL_TIERS,
        funnel_max_items=funnel_max_items,
    )

    a_funnel_items: list[dict] = []
    n_overlap_mv94 = 0
    n_overlap_mv100 = 0
    n_overlap_mv103 = 0
    n_reused_mv96 = 0
    n_reused_mv100_only = 0
    n_reused_mv103_only = 0
    n_funnel_exceeded_2048 = 0
    n_delta_exceeded_2048 = 0

    for i, (it, keep) in enumerate(zip(a_all, in_funnel)):
        if not keep:
            continue
        iid = it['item_id']
        p_sha = _part_a_prompt_sha256(it)
        in_mv94 = iid in mv94_funnel_by_id
        in_mv100 = iid in mv100_funnel_by_id
        in_mv103 = iid in mv103_funnel_by_id

        if in_mv94:
            mv94_sha = _part_a_prompt_sha256(mv94_funnel_by_id[iid])
            if p_sha != mv94_sha:
                raise SystemExit(
                    f'refused: Part A prompt SHA-256 mismatch vs mv94 funnel_manifest on {iid}'
                )
            n_overlap_mv94 += 1
        if in_mv100:
            mv100_it = mv100_funnel_by_id[iid]
            mv100_sha = _part_a_prompt_sha256(mv100_it)
            if p_sha != mv100_sha:
                raise SystemExit(
                    f'refused: Part A prompt SHA-256 mismatch vs mv100 funnel_manifest on {iid}'
                )
            if mv100_it.get('prompt_sha256') and mv100_it['prompt_sha256'] != p_sha:
                raise SystemExit(
                    f'refused: Part A recorded prompt_sha256 mismatch in mv100 funnel_manifest on {iid}'
                )
            n_overlap_mv100 += 1
        if in_mv103:
            mv103_it = mv103_funnel_by_id[iid]
            mv103_sha = _part_a_prompt_sha256(mv103_it)
            if p_sha != mv103_sha:
                raise SystemExit(
                    f'refused: Part A prompt SHA-256 mismatch vs mv103 funnel_manifest on {iid}'
                )
            if mv103_it.get('prompt_sha256') and mv103_it['prompt_sha256'] != p_sha:
                raise SystemExit(
                    f'refused: Part A recorded prompt_sha256 mismatch in mv103 funnel_manifest on {iid}'
                )
            n_overlap_mv103 += 1

        if in_mv94:
            reuse_source = 'mv96'
            n_reused_mv96 += 1
        elif in_mv100:
            reuse_source = 'mv100'
            n_reused_mv100_only += 1
        elif in_mv103:
            reuse_source = 'mv103'
            n_reused_mv103_only += 1
        else:
            reuse_source = 'none'

        exc2048 = bool(eval_exceeded_2048[i])
        if exc2048:
            n_funnel_exceeded_2048 += 1
            if reuse_source == 'none':
                n_delta_exceeded_2048 += 1

        a_funnel_items.append({
            **it,
            'prompt_sha256': p_sha,
            'eval_section_exceeded_2048': exc2048,
            'eval_section_n_windows': int(eval_n_windows[i]),
            'in_mv94_funnel': in_mv94,
            'in_mv100_funnel': in_mv100,
            'in_mv103_funnel': in_mv103,
            'reuse_source': reuse_source,
        })

    n_reusable_total = n_reused_mv96 + n_reused_mv100_only + n_reused_mv103_only
    a_all_meta = [
        {
            'item_id': it['item_id'],
            'doc': it['doc'],
            'fold': int(it['fold']),
            'y': int(it['y']),
            'bge_centred_loo': float(bge[i]),
            'mv97_trained_modernbert_base': float(mv97_logits[i]),
            'mv99_mv84_init_modernbert_large': float(mv99_logits[i]),
            'mv99_hybrid_mv84_large_mv97_bge_oof': float(hybrid_mv99_oof[i]),
            'mv102_longctx_large_ens3': float(mv102_ens3_logits[i]),
            'hybrid_mv102_mv97_bge_oof': float(hybrid_mv102_oof[i]),
            'eval_section_n_windows': int(eval_n_windows[i]),
            'eval_section_exceeded_2048': bool(eval_exceeded_2048[i]),
            'true_home_paragraph': int(it['true_home_paragraph']),
            'in_mv94_funnel': bool(pa_meta94[i]['in_funnel']),
            'in_mv100_funnel': bool(pa_meta100[i]['in_funnel']),
            'in_mv103_funnel': bool(pa_meta103[i]['in_funnel']),
            'in_funnel': bool(keep),
        }
        for i, (it, keep) in enumerate(zip(a_all, in_funnel))
    ]

    manifest = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'build_parity_check': build_parity,
        'hybrid_mv102_oof_folds': hybrid_mv102_folds,
        'part_a': {
            'perturb_seed': PART_A_PERTURB_SEED,
            'insert_seed': PART_A_INSERT_SEED,
            'n_total': len(a_all),
            'n_pos': int(np.sum(y_a == 1)),
            'n_neg': int(np.sum(y_a == 0)),
            'n_funnel_candidates': len(a_funnel_items),
            'n_funnel_pos': sum(1 for it in a_funnel_items if it['y'] == 1),
            'n_funnel_neg': sum(1 for it in a_funnel_items if it['y'] == 0),
            'n_funnel_exceeded_2048': n_funnel_exceeded_2048,
            'n_delta_exceeded_2048': n_delta_exceeded_2048,
            'n_overlap_with_mv94_funnel': n_overlap_mv94,
            'n_overlap_with_mv100_funnel': n_overlap_mv100,
            'n_overlap_with_mv103_funnel': n_overlap_mv103,
            'n_reused_from_mv96': n_reused_mv96,
            'n_reused_from_mv100_only': n_reused_mv100_only,
            'n_reused_from_mv103_only': n_reused_mv103_only,
            'n_reusable_total': n_reusable_total,
            'n_delta_new_candidates': len(a_funnel_items) - n_reusable_total,
            'funnel_recall_target_used': recall_used,
            'fallback_triggered': fallback_triggered,
            'fallback_tier': fallback_tier,
            'fold_taus': [rescue._json_safe_tau(t) for t in fold_taus],
            'all_items_meta': a_all_meta,
            'funnel_items': a_funnel_items,
        },
    }
    ood._atomic_json(out / 'funnel_manifest.json', manifest)
    return manifest


# --- Step 2b: Local LLM verifier per model arm (3-source MV-96+MV-100+MV-103 Part A reuse + delta only) --------

def verify(
    model_arm: str,
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv96_dir: Path = MV96_DIR,
    mv97_dir: Path = MV97_DIR,
    mv99_dir: Path = MV99_DIR,
    mv100_dir: Path = MV100_DIR,
    mv102_dir: Path = MV102_DIR,
    mv103_dir: Path = MV103_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    base_url: str | None = None,
    model: str | None = None,
    allow_loopback_test: bool = False,
    backoff_base: float = 1.0,
) -> dict:
    """Step 2b: Reuse verified MV-96/MV-100/MV-103 Part A scores (fail-closed) and query LLM ONLY on unseen delta."""
    if model_arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model_arm {model_arm!r}; expected one of {list(MODEL_ARMS)}')
    out = Path(out)
    mv94_dir = Path(mv94_dir)
    mv96_dir = Path(mv96_dir)
    mv100_dir = Path(mv100_dir)
    mv103_dir = Path(mv103_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv94_dir=mv94_dir,
        mv96_dir=mv96_dir,
        mv97_dir=mv97_dir,
        mv99_dir=mv99_dir,
        mv100_dir=mv100_dir,
        mv102_dir=mv102_dir,
        mv103_dir=mv103_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    resolved_url, api_key, is_loopback = slow._resolve_gateway_config(base_url)
    lease_id = slow._active_lease_id()
    env_model = (os.environ.get('GQ_MODEL') or '').strip()
    expected_base = str(MODEL_ARM_SPECS[model_arm]['claim']).removeprefix('llm=')
    allowed_models = (expected_base, f'c0.{expected_base}', f'c2.{expected_base}')
    if not (allow_loopback_test and is_loopback):
        if not lease_id:
            raise SystemExit('refused: active gq lease required (GQ_LEASE_ID/GQ_LEASE missing)')
        if not env_model:
            raise SystemExit('refused: GQ_MODEL environment variable missing')
        if model is not None and model != env_model:
            raise SystemExit(f'refused: --model {model!r} does not match GQ_MODEL {env_model!r}')
        resolved_model = env_model
        if resolved_model not in allowed_models:
            raise SystemExit(
                f'refused: GQ_MODEL {resolved_model!r} does not match arm {model_arm!r} '
                f'(expected one of {list(allowed_models)})'
            )
    else:
        resolved_model = model or env_model or str(MODEL_ARM_SPECS[model_arm]['default_alias'])
    arm_max_tokens = int(MODEL_ARM_SPECS[model_arm]['max_tokens'])

    manifest = mtm._load_json(out / 'funnel_manifest.json', 'mv108/funnel_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: funnel_manifest.json freeze_sha256 mismatch')

    manifest94 = mtm._load_json(mv94_dir / 'funnel_manifest.json', 'mv94/funnel_manifest.json')
    manifest100 = mtm._load_json(mv100_dir / 'funnel_manifest.json', 'mv100/funnel_manifest.json')
    manifest103 = mtm._load_json(mv103_dir / 'funnel_manifest.json', 'mv103/funnel_manifest.json')

    mv94_prompt_hashes = {
        it['item_id']: _part_a_prompt_sha256(it)
        for it in manifest94['part_a']['funnel_items']
    }
    mv100_prompt_hashes = {
        it['item_id']: _part_a_prompt_sha256(it)
        for it in manifest100['part_a']['funnel_items']
    }
    mv103_prompt_hashes = {
        it['item_id']: _part_a_prompt_sha256(it)
        for it in manifest103['part_a']['funnel_items']
    }

    def _index_ok_rows(path: Path, label: str) -> dict[str, dict]:
        rows = ood._read_jsonl(path, label)
        out_map: dict[str, dict] = {}
        for row in rows:
            if row.get('status') == 'ok' and isinstance(row.get('parsed'), dict):
                out_map[row['item_id']] = row
        return out_map

    mv96_ok_by_id = _index_ok_rows(mv96_dir / f'part_a_{model_arm}.jsonl', f'mv96/part_a_{model_arm}.jsonl')
    mv100_ok_by_id = _index_ok_rows(mv100_dir / f'part_a_{model_arm}.jsonl', f'mv100/part_a_{model_arm}.jsonl')
    mv103_ok_by_id = _index_ok_rows(mv103_dir / f'part_a_{model_arm}.jsonl', f'mv103/part_a_{model_arm}.jsonl')

    pa_journal = out / f'part_a_{model_arm}.jsonl'

    def _done_ids(path: Path) -> set[str]:
        if not path.is_file():
            return set()
        return {row['item_id'] for row in ood._read_jsonl(path, path.name) if row.get('status') == 'ok'}

    done_a = _done_ids(pa_journal)
    a_items = manifest['part_a']['funnel_items']

    reusable_entries_to_write: list[dict] = []
    reused_mv96_count = 0
    reused_mv100_count = 0
    reused_mv103_count = 0
    reused_multi_source_verified_count = 0
    delta_a_items: list[dict] = []

    source_specs = (
        ('mv96', 'mv94', mv94_prompt_hashes, mv96_ok_by_id),
        ('mv100', 'mv100', mv100_prompt_hashes, mv100_ok_by_id),
        ('mv103', 'mv103', mv103_prompt_hashes, mv103_ok_by_id),
    )

    for it in a_items:
        iid = it['item_id']
        n_paras = int(it['n_paragraphs'])
        present_sources = [spec for spec in source_specs if iid in spec[2]]
        if not present_sources:
            delta_a_items.append(it)
            continue

        cur_sha = _part_a_prompt_sha256(it)
        validated_by_src: list[tuple[str, dict, dict]] = []
        for src_name, man_name, prompt_hashes, ok_by_id in present_sources:
            if cur_sha != prompt_hashes[iid]:
                raise SystemExit(f'refused: Part A prompt SHA-256 mismatch vs {man_name} on {iid}')
            row = ok_by_id.get(iid)
            if row is None:
                raise SystemExit(f'refused: {src_name.upper()} Part A entry missing or non-ok for overlapping item {iid}')
            val = slow.validate_part_a_response(row['parsed'], n_paras)
            if val is None:
                raise SystemExit(f'refused: {src_name.upper()} Part A parsed response invalid for overlapping item {iid}')
            validated_by_src.append((src_name, val, row))

        if len(validated_by_src) > 1:
            first_src, first_val, _ = validated_by_src[0]
            for other_src, other_val, _ in validated_by_src[1:]:
                if other_val != first_val:
                    raise SystemExit(
                        f'refused: inconsistent Part A parsed judgment between {first_src.upper()} and '
                        f'{other_src.upper()} on {iid}: {first_val} vs {other_val}'
                    )
            reused_multi_source_verified_count += 1

        chosen_src, chosen_parsed, chosen_row = validated_by_src[0]
        if chosen_src == 'mv96':
            reused_mv96_count += 1
        elif chosen_src == 'mv100':
            reused_mv100_count += 1
        else:
            reused_mv103_count += 1

        if iid not in done_a:
            reusable_entries_to_write.append({
                'item_id': iid,
                'part': 'A',
                'model_arm': model_arm,
                'status': 'ok',
                'reused_from': chosen_src,
                'reused_from_mv96': chosen_src == 'mv96',
                'reused_from_mv100': chosen_src == 'mv100',
                'reused_from_mv103': chosen_src == 'mv103',
                'prompt_sha256': cur_sha,
                'parsed': chosen_parsed,
                'attempts': 0,
                'schema_fallback': False,
                'parse_repaired': False,
                'finish_reason': f'reused_{chosen_src}',
                'error': None,
                'model': (chosen_row.get('model') if chosen_row else None) or resolved_model,
                'lease_id': lease_id,
                'prompt_chars': chosen_row.get('prompt_chars') if chosen_row else None,
                'latency_s': 0.0,
            })

    if reusable_entries_to_write:
        with pa_journal.open('a', encoding='utf-8') as jfa:
            for entry in reusable_entries_to_write:
                jfa.write(json.dumps(entry, ensure_ascii=False) + '\n')
                jfa.flush()
                done_a.add(entry['item_id'])

    pending_a = [it for it in delta_a_items if it['item_id'] not in done_a]
    skipped_resume = len(delta_a_items) - len(pending_a)

    counters = {
        'requests_sent': 0,
        'http_errors': 0,
        'schema_fallbacks': 0,
        'parse_repairs': 0,
        'truncated_max_tokens': 0,
        'items_ok': 0,
        'items_failed': 0,
        'items_skipped_resume': skipped_resume,
    }
    smoke_ok = True
    client = slow._LocalVerifierClient(resolved_url, api_key)

    def _query_one_part_a(item: dict) -> tuple[dict | None, dict]:
        sys_p = slow.PART_A_SYSTEM_PROMPT
        usr_p = slow.format_part_a_prompt(item)
        schema = slow.PART_A_JSON_SCHEMA
        n_paras = int(item['n_paragraphs'])
        prompt_chars = slow._assert_prompt_within_cap(sys_p, usr_p, cap=PROMPT_MAX_CHARS)

        last_err: str | None = None
        last_finish: str | None = None
        last_latency = 0.0
        used_fallback = False
        repaired_any = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            counters['requests_sent'] += 1
            resp, err, fb = client.chat_json(
                resolved_model,
                sys_p,
                usr_p,
                json_schema=schema,
                max_tokens=arm_max_tokens,
                timeout=HTTP_TIMEOUT,
            )
            if fb:
                counters['schema_fallbacks'] += 1
                used_fallback = True
            if resp is None:
                counters['http_errors'] += 1
                last_err = err
                if attempt < MAX_ATTEMPTS and backoff_base > 0:
                    time.sleep(backoff_base * (2 ** (attempt - 1)))
                continue
            last_finish = resp.get('finish_reason')
            last_latency = float(resp.get('latency_s') or 0.0)
            if last_finish == 'length':
                counters['truncated_max_tokens'] += 1
            obj, repaired = _extract_json_object(resp.get('text', ''))
            if repaired:
                counters['parse_repairs'] += 1
                repaired_any = True
            validated = slow.validate_part_a_response(obj, n_paras) if obj is not None else None
            if validated is not None:
                return validated, {
                    'item_id': item['item_id'],
                    'part': 'A',
                    'model_arm': model_arm,
                    'status': 'ok',
                    'reused_from': None,
                    'reused_from_mv96': False,
                    'reused_from_mv100': False,
                    'reused_from_mv103': False,
                    'parsed': validated,
                    'attempts': attempt,
                    'schema_fallback': used_fallback,
                    'parse_repaired': repaired_any,
                    'finish_reason': last_finish,
                    'error': None,
                    'model': resolved_model,
                    'lease_id': lease_id,
                    'prompt_chars': prompt_chars,
                    'latency_s': last_latency,
                }
            last_err = 'truncated_max_tokens' if last_finish == 'length' else 'schema_validation_failed'

        return None, {
            'item_id': item['item_id'],
            'part': 'A',
            'model_arm': model_arm,
            'status': 'error',
            'reused_from': None,
            'reused_from_mv96': False,
            'reused_from_mv100': False,
            'reused_from_mv103': False,
            'parsed': None,
            'attempts': MAX_ATTEMPTS,
            'schema_fallback': used_fallback,
            'parse_repaired': repaired_any,
            'finish_reason': last_finish,
            'error': last_err,
            'model': resolved_model,
            'lease_id': lease_id,
            'prompt_chars': prompt_chars,
            'latency_s': last_latency,
        }

    # 2-item Part A synthetic smoke before any live corpus prompt
    if pending_a:
        for s_item in _synthetic_smoke_items():
            parsed, meta = _query_one_part_a(s_item)
            if parsed is None:
                smoke_ok = False
                raise SystemExit(
                    f'refused: synthetic smoke item {s_item["item_id"]} failed for {model_arm} ({meta["error"]})'
                )

    with pa_journal.open('a', encoding='utf-8') as jfa:
        for it in pending_a:
            parsed, entry = _query_one_part_a(it)
            if parsed is not None:
                counters['items_ok'] += 1
            else:
                counters['items_failed'] += 1
            jfa.write(json.dumps(entry, ensure_ascii=False) + '\n')
            jfa.flush()

    reused_total = reused_mv96_count + reused_mv100_count + reused_mv103_count
    summary = {
        'row': ROW,
        'gate': GATE,
        'model_arm': model_arm,
        'model': resolved_model,
        'max_tokens': arm_max_tokens,
        'lease_id': lease_id,
        'smoke_ok': smoke_ok,
        'total_funnel_items': len(a_items),
        'reused_from_mv96_count': reused_mv96_count,
        'reused_from_mv100_count': reused_mv100_count,
        'reused_from_mv103_count': reused_mv103_count,
        'reused_multi_source_verified_count': reused_multi_source_verified_count,
        'reused_total_count': reused_total,
        'fresh_queried_count': len(delta_a_items),
        'fresh_queried_this_run': len(pending_a),
        **counters,
    }
    ood._atomic_json(out / f'verify_summary_{model_arm}.json', summary)
    return summary


# --- Step 2c: Offline evaluation, stratified >2048 diagnostic, parity, bootstrap & 3-axis verdicts --------------

def _compute_stratified_2048_diagnostic(
    exceeded_2048: np.ndarray,
    y_a: np.ndarray,
    docs_a: list[str],
    all_docs: list[str],
    in_mv103_funnel: np.ndarray,
    in_mv108_funnel: np.ndarray,
    arm_scores: dict[str, np.ndarray],
    *,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict[str, dict]:
    """Stratified >2048-token vs <=2048-token diagnostics with whole-doc cluster bootstrap CIs."""
    exc = np.asarray(exceeded_2048, dtype=bool)
    out_diag: dict[str, dict] = {}
    for stratum_idx, (label, mask) in enumerate((('exceeded_2048', exc), ('within_2048', ~exc))):
        idx = np.flatnonzero(mask)
        y_sub = y_a[idx]
        docs_sub = [docs_a[i] for i in idx.tolist()]
        n_items = int(len(idx))
        n_pos = int(np.sum(y_sub == 1))
        n_neg = int(np.sum(y_sub == 0))
        n_docs = len(set(docs_sub))
        mv103_sub = in_mv103_funnel[idx]
        mv108_sub = in_mv108_funnel[idx]
        base_meta = {
            'n_items': n_items,
            'n_pos': n_pos,
            'n_neg': n_neg,
            'n_docs_with_items': n_docs,
            'n_mv103_funnel_items': int(np.sum(mv103_sub)),
            'n_mv108_funnel_items': int(np.sum(mv108_sub)),
            'n_mv103_funnel_pos': int(np.sum(mv103_sub & (y_sub == 1))),
            'n_mv108_funnel_pos': int(np.sum(mv108_sub & (y_sub == 1))),
        }
        if n_items == 0 or n_pos == 0 or n_neg == 0:
            out_diag[label] = {
                **base_meta,
                'empty_or_single_class': True,
                'arms': {},
                'paired_diffs_vs_mv103_two_layer': {},
                'paired_diffs_vs_mv103_funnel': {},
            }
            continue

        arms_metrics: dict[str, dict] = {}
        seed_base = bootstrap_seed + 100 + stratum_idx * 50
        for name in STRATIFIED_DIAG_ARMS:
            sc_sub = arm_scores[name][idx]

            def _pr_fn(w: np.ndarray, sc=sc_sub) -> float | None:
                return g05.compute_pr_auc(sc, y_sub, weights=w)

            def _roc_fn(w: np.ndarray, sc=sc_sub) -> float | None:
                return g05.compute_roc_auc(sc, y_sub, weights=w)

            arms_metrics[name] = {
                'pr_auc': slow._cluster_boot_stat(
                    docs_sub, all_docs, _pr_fn, draws=bootstrap_draws, seed=seed_base,
                ),
                'roc_auc': slow._cluster_boot_stat(
                    docs_sub, all_docs, _roc_fn, draws=bootstrap_draws, seed=seed_base + 1,
                ),
            }

        def _paired_vs(ref_name: str, seed_offset: int) -> dict[str, dict]:
            ref_sub = arm_scores[ref_name][idx]
            diffs: dict[str, dict] = {}
            for cand_name in PRIMARY_PLACEMENT_ARMS:
                cand_sub = arm_scores[cand_name][idx]

                def _d_pr(w: np.ndarray, a_sc=cand_sub, b_sc=ref_sub) -> float | None:
                    va = g05.compute_pr_auc(a_sc, y_sub, weights=w)
                    vb = g05.compute_pr_auc(b_sc, y_sub, weights=w)
                    if va is None or vb is None or not (math.isfinite(va) and math.isfinite(vb)):
                        return None
                    return float(va - vb)

                def _d_roc(w: np.ndarray, a_sc=cand_sub, b_sc=ref_sub) -> float | None:
                    va = g05.compute_roc_auc(a_sc, y_sub, weights=w)
                    vb = g05.compute_roc_auc(b_sc, y_sub, weights=w)
                    if va is None or vb is None or not (math.isfinite(va) and math.isfinite(vb)):
                        return None
                    return float(va - vb)

                diffs[f'{cand_name}_minus_{ref_name}'] = {
                    'delta_pr_auc': slow._cluster_boot_stat(
                        docs_sub, all_docs, _d_pr, draws=bootstrap_draws, seed=seed_base + seed_offset,
                    ),
                    'delta_roc_auc': slow._cluster_boot_stat(
                        docs_sub, all_docs, _d_roc, draws=bootstrap_draws, seed=seed_base + seed_offset + 1,
                    ),
                }
            return diffs

        out_diag[label] = {
            **base_meta,
            'empty_or_single_class': False,
            'arms': arms_metrics,
            'paired_diffs_vs_mv103_two_layer': _paired_vs('two_layer_mv99_qwen2m_oof', 10),
            'paired_diffs_vs_mv103_funnel': _paired_vs('mv103_mv99_funnel_2m_qwen', 20),
        }
    return out_diag


def evaluate_verdicts(part_a: dict) -> dict:
    """Exhaustive 3-axis pre-registered verdicts for MV-108 (fail-closed on None/NaN/inf/bool)."""
    arms_a = part_a['arms']

    # 1. mv108_placement_g05_verdict
    clears_g05 = False
    for arm_name in PRIMARY_PLACEMENT_ARMS:
        m = arms_a[arm_name]
        p50 = m['precision_at_r50']['figure']
        r50 = m['recall_at_r50']['figure']
        ff50 = m['unperturbed_ff_per_doc_at_r50']['figure']
        if (
            g05._is_finite_num(p50)
            and g05._is_finite_num(r50)
            and g05._is_finite_num(ff50)
            and float(p50) >= G05_MIN_PRECISION
            and float(r50) >= G05_MIN_RECALL
            and float(ff50) <= G05_MAX_FF_PER_DOC
        ):
            clears_g05 = True
            break

    def _beats_ref_pr_or_r1(diff_block: dict) -> bool:
        d_pr_lo = diff_block['delta_pr_auc']['ci_lo']
        d_r1_lo = diff_block['delta_recall_at_1ff']['ci_lo']
        return (
            (g05._is_finite_num(d_pr_lo) and float(d_pr_lo) > 0.0)
            or (g05._is_finite_num(d_r1_lo) and float(d_r1_lo) > 0.0)
        )

    diffs_vs_mv103 = part_a['paired_diffs_vs_mv103_two_layer']
    beats_mv103 = any(
        _beats_ref_pr_or_r1(diffs_vs_mv103[f'{arm}_minus_two_layer_mv99_qwen2m_oof'])
        for arm in PRIMARY_PLACEMENT_ARMS
    )

    if clears_g05:
        v_place = 'rescues_placement_to_g05_bar'
    elif beats_mv103:
        v_place = 'beats_mv103_below_g05_bar'
    else:
        v_place = 'no_gain_over_mv103'

    # 2. mv108_longctx_funnel_gain_verdict
    exc_block = part_a['stratified_2048_diagnostic']['exceeded_2048']
    lifts_long = False
    if not exc_block.get('empty_or_single_class', True):
        exc_diffs = exc_block.get('paired_diffs_vs_mv103_two_layer', {})
        for arm in PRIMARY_PLACEMENT_ARMS:
            key = f'{arm}_minus_two_layer_mv99_qwen2m_oof'
            if key in exc_diffs:
                ci_lo = exc_diffs[key]['delta_pr_auc']['ci_lo']
                if g05._is_finite_num(ci_lo) and float(ci_lo) > 0.0:
                    lifts_long = True
                    break
    v_long = 'longctx_funnel_lifts_long_sections' if lifts_long else 'longctx_funnel_neutral_or_mixed'

    # 3. mv108_two_layer_vs_funnel_only_verdict
    tl_vs_fun = part_a['paired_diffs_two_layer_vs_funnel_only'][
        'two_layer_mv102_qwen2m_oof_minus_mv108_mv102_funnel_2m_qwen'
    ]
    tl_ci_lo = tl_vs_fun['delta_pr_auc']['ci_lo']
    if g05._is_finite_num(tl_ci_lo) and float(tl_ci_lo) > 0.0:
        v_tl = 'two_layer_beats_funnel_only'
    else:
        v_tl = 'funnel_only_matches_or_beats_two_layer'

    return {
        'mv108_placement_g05_verdict': v_place,
        'mv108_longctx_funnel_gain_verdict': v_long,
        'mv108_two_layer_vs_funnel_only_verdict': v_tl,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv96_dir: Path = MV96_DIR,
    mv97_dir: Path = MV97_DIR,
    mv99_dir: Path = MV99_DIR,
    mv100_dir: Path = MV100_DIR,
    mv102_dir: Path = MV102_DIR,
    mv103_dir: Path = MV103_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    check_parity: bool = True,
) -> dict:
    """Step 2c: Offline evaluation with MV-91..MV-103 parity, 4-feature OOF logistic, >2048 diagnostics & verdicts."""
    out = Path(out)
    mv94_dir = Path(mv94_dir)
    mv96_dir = Path(mv96_dir)
    mv97_dir = Path(mv97_dir)
    mv99_dir = Path(mv99_dir)
    mv100_dir = Path(mv100_dir)
    mv102_dir = Path(mv102_dir)
    mv103_dir = Path(mv103_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv94_dir=mv94_dir,
        mv96_dir=mv96_dir,
        mv97_dir=mv97_dir,
        mv99_dir=mv99_dir,
        mv100_dir=mv100_dir,
        mv102_dir=mv102_dir,
        mv103_dir=mv103_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    manifest = mtm._load_json(out / 'funnel_manifest.json', 'mv108/funnel_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: funnel_manifest.json freeze_sha256 mismatch')

    all_docs: list[str] = list(manifest['all_docs'])
    fold_of_doc: dict[str, int] = {k: int(v) for k, v in manifest['fold_of_doc'].items()}
    pa_all_meta = manifest['part_a']['all_items_meta']

    bge = np.asarray([float(m['bge_centred_loo']) for m in pa_all_meta], dtype=np.float64)
    mv97_mb = np.asarray([float(m['mv97_trained_modernbert_base']) for m in pa_all_meta], dtype=np.float64)
    mv99_mb = np.asarray([float(m['mv99_mv84_init_modernbert_large']) for m in pa_all_meta], dtype=np.float64)
    mv99_hyb = np.asarray([float(m['mv99_hybrid_mv84_large_mv97_bge_oof']) for m in pa_all_meta], dtype=np.float64)
    mv102_ens3 = np.asarray([float(m['mv102_longctx_large_ens3']) for m in pa_all_meta], dtype=np.float64)
    mv102_hyb = np.asarray([float(m['hybrid_mv102_mv97_bge_oof']) for m in pa_all_meta], dtype=np.float64)
    exceeded_2048 = np.asarray([bool(m['eval_section_exceeded_2048']) for m in pa_all_meta], dtype=bool)
    in_mv103_funnel = np.asarray([bool(m['in_mv103_funnel']) for m in pa_all_meta], dtype=bool)
    in_mv108_funnel = np.asarray([bool(m['in_funnel']) for m in pa_all_meta], dtype=bool)
    y_a = np.asarray([int(m['y']) for m in pa_all_meta], dtype=np.int8)
    folds_a = np.asarray([int(m['fold']) for m in pa_all_meta], dtype=np.int64)
    docs_a = [m['doc'] for m in pa_all_meta]

    mv103_tiebreak = SLOW_TIEBREAK_EPS * mv99_hyb
    mv108_tiebreak = SLOW_TIEBREAK_EPS * mv102_hyb

    j_mv103_a_q4 = mv96._load_ok_journal(mv103_dir / 'part_a_qwen4_35b.jsonl', 'mv103/part_a_qwen4_35b.jsonl')
    j_mv103_a_q38 = mv96._load_ok_journal(mv103_dir / 'part_a_qwen38_27b.jsonl', 'mv103/part_a_qwen38_27b.jsonl')
    j_mv108_a_q4 = mv96._load_ok_journal(out / 'part_a_qwen4_35b.jsonl', 'mv108/part_a_qwen4_35b.jsonl')
    j_mv108_a_q38 = mv96._load_ok_journal(out / 'part_a_qwen38_27b.jsonl', 'mv108/part_a_qwen38_27b.jsonl')

    raw_mv103_q4, bin_mv103_q4, hit_mv103_q4 = mv100._extract_part_a_scores_and_hits(
        pa_all_meta, j_mv103_a_q4, funnel_key='in_mv103_funnel', label='mv103_qwen4_35b',
    )
    raw_mv103_q38, bin_mv103_q38, hit_mv103_q38 = mv100._extract_part_a_scores_and_hits(
        pa_all_meta, j_mv103_a_q38, funnel_key='in_mv103_funnel', label='mv103_qwen38_27b',
    )
    raw_mv108_q4, bin_mv108_q4, hit_mv108_q4 = mv100._extract_part_a_scores_and_hits(
        pa_all_meta, j_mv108_a_q4, funnel_key='in_funnel', label='mv108_qwen4_35b',
    )
    raw_mv108_q38, bin_mv108_q38, hit_mv108_q38 = mv100._extract_part_a_scores_and_hits(
        pa_all_meta, j_mv108_a_q38, funnel_key='in_funnel', label='mv108_qwen38_27b',
    )

    raw_mv103_2m = 0.5 * (raw_mv103_q4 + raw_mv103_q38)
    raw_mv108_2m = 0.5 * (raw_mv108_q4 + raw_mv108_q38)

    # Recompute MV-103 baseline two-layer OOF fusion (exact MV-103 parity)
    oof_mv99_2m, _ = mv100._fit_multi_feature_oof_logistic(
        [bge, mv97_mb, mv99_mb, raw_mv103_2m], y_a, folds_a,
    )

    # MV-108 strictly OOF 4-feature L2-logistic fusions
    oof_q4, folds_q4 = mv100._fit_multi_feature_oof_logistic(
        [bge, mv97_mb, mv102_ens3, raw_mv108_q4], y_a, folds_a,
    )
    oof_q38, folds_q38 = mv100._fit_multi_feature_oof_logistic(
        [bge, mv97_mb, mv102_ens3, raw_mv108_q38], y_a, folds_a,
    )
    oof_2m, folds_2m = mv100._fit_multi_feature_oof_logistic(
        [bge, mv97_mb, mv102_ens3, raw_mv108_2m], y_a, folds_a,
    )

    arm_scores_a = {
        'fast_bge_centred_loo': bge,
        'mv102_longctx_large_ens3': mv102_ens3,
        'hybrid_mv102_mv97_bge_oof': mv102_hyb,
        'mv103_mv99_funnel_2m_qwen': raw_mv103_2m + mv103_tiebreak,
        'two_layer_mv99_qwen2m_oof': oof_mv99_2m,
        'mv108_mv102_funnel_qwen4': raw_mv108_q4 + mv108_tiebreak,
        'mv108_mv102_funnel_qwen38': raw_mv108_q38 + mv108_tiebreak,
        'mv108_mv102_funnel_2m_qwen': raw_mv108_2m + mv108_tiebreak,
        'two_layer_mv102_qwen4_oof': oof_q4,
        'two_layer_mv102_qwen38_oof': oof_q38,
        'two_layer_mv102_qwen2m_oof': oof_2m,
    }
    arms_a = {
        name: rescue.evaluate_oof_operational_metrics_safe(
            sc, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for name, sc in arm_scores_a.items()
    }

    paired_diffs_vs_mv102_hybrid = {
        f'{name}_minus_hybrid_mv102_mv97_bge_oof': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[name], mv102_hyb, y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for name in PRIMARY_PLACEMENT_ARMS
    }
    paired_diffs_vs_mv103_funnel = {
        f'{name}_minus_mv103_mv99_funnel_2m_qwen': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[name], arm_scores_a['mv103_mv99_funnel_2m_qwen'], y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for name in PRIMARY_PLACEMENT_ARMS
    }
    paired_diffs_vs_mv103_two_layer = {
        f'{name}_minus_two_layer_mv99_qwen2m_oof': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[name], arm_scores_a['two_layer_mv99_qwen2m_oof'], y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for name in PRIMARY_PLACEMENT_ARMS
    }
    paired_diffs_two_layer_vs_funnel_only = {
        f'{tl}_minus_{fun}': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[tl], arm_scores_a[fun], y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for tl, fun in (
            ('two_layer_mv102_qwen4_oof', 'mv108_mv102_funnel_qwen4'),
            ('two_layer_mv102_qwen38_oof', 'mv108_mv102_funnel_qwen38'),
            ('two_layer_mv102_qwen2m_oof', 'mv108_mv102_funnel_2m_qwen'),
        )
    }

    binary_ops_a = {
        label: slow._evaluate_binary_op_point(
            bn_vec, y_a, docs_a, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 50 + idx * 10,
        )
        for idx, (label, bn_vec) in enumerate((
            ('mv103_qwen4_35b', bin_mv103_q4),
            ('mv103_qwen38_27b', bin_mv103_q38),
            ('mv108_qwen4_35b', bin_mv108_q4),
            ('mv108_qwen38_27b', bin_mv108_q38),
        ))
    }

    stratified_2048 = _compute_stratified_2048_diagnostic(
        exceeded_2048=exceeded_2048,
        y_a=y_a,
        docs_a=docs_a,
        all_docs=all_docs,
        in_mv103_funnel=in_mv103_funnel,
        in_mv108_funnel=in_mv108_funnel,
        arm_scores=arm_scores_a,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=BOOT_SEED,
    )

    if check_parity:
        metric_keys = (
            'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
            'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
        )
        mv91_ref = mtm._load_json(Path(mv91_results_path), 'mv91/results.json')
        mv94_ref = mtm._load_json(mv94_dir / 'results.json', 'mv94/results.json')
        mv96_ref = mtm._load_json(mv96_dir / 'results.json', 'mv96/results.json')
        mv97_ref = mtm._load_json(mv97_dir / 'results.json', 'mv97/results.json')
        mv99_ref = mtm._load_json(mv99_dir / 'results.json', 'mv99/results.json')
        mv100_ref = mtm._load_json(mv100_dir / 'results.json', 'mv100/results.json')
        mv102_ref = mtm._load_json(mv102_dir / 'results.json', 'mv102/results.json')
        mv103_ref = mtm._load_json(mv103_dir / 'results.json', 'mv103/results.json')
        parity = mv100._check_metric_parity_pairs(
            [
                ('mv91.bge_centred_loo', arms_a['fast_bge_centred_loo'], mv91_ref['part_a_placement']['task_a1_1to1']['arms']['bge_centred_loo']),
                ('mv94.fast_bge_centred_loo', arms_a['fast_bge_centred_loo'], mv94_ref['part_a_placement']['arms']['fast_bge_centred_loo']),
                ('mv96.fast_bge_centred_loo', arms_a['fast_bge_centred_loo'], mv96_ref['part_a_placement']['arms']['fast_bge_centred_loo']),
                ('mv97.fast_bge_centred_loo', arms_a['fast_bge_centred_loo'], mv97_ref['arms']['fast_bge_centred_loo']),
                ('mv99.fast_bge_centred_loo', arms_a['fast_bge_centred_loo'], mv99_ref['arms']['fast_bge_centred_loo']),
                ('mv100.fast_bge_centred_loo', arms_a['fast_bge_centred_loo'], mv100_ref['part_a_placement']['arms']['fast_bge_centred_loo']),
                ('mv102.fast_bge_centred_loo', arms_a['fast_bge_centred_loo'], mv102_ref['arms']['fast_bge_centred_loo']),
                ('mv103.fast_bge_centred_loo', arms_a['fast_bge_centred_loo'], mv103_ref['part_a_placement']['arms']['fast_bge_centred_loo']),
                ('mv102.mv102_longctx_large_ens3', arms_a['mv102_longctx_large_ens3'], mv102_ref['arms']['mv102_longctx_large_ens3']),
                ('mv102.hybrid_mv102_mv97_bge_oof', arms_a['hybrid_mv102_mv97_bge_oof'], mv102_ref['arms']['hybrid_mv102_mv97_bge_oof']),
                ('mv103.mv103_mv99_funnel_2m_qwen', arms_a['mv103_mv99_funnel_2m_qwen'], mv103_ref['part_a_placement']['arms']['mv103_mv99_funnel_2m_qwen']),
                ('mv103.two_layer_mv99_qwen2m_oof', arms_a['two_layer_mv99_qwen2m_oof'], mv103_ref['part_a_placement']['arms']['two_layer_mv99_qwen2m_oof']),
            ],
            metric_keys,
        )
    else:
        parity = {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}

    part_a_res = {
        'funnel_summary': {
            'n_total': manifest['part_a']['n_total'],
            'n_pos': manifest['part_a']['n_pos'],
            'n_neg': manifest['part_a']['n_neg'],
            'n_funnel_candidates': manifest['part_a']['n_funnel_candidates'],
            'n_funnel_pos': manifest['part_a']['n_funnel_pos'],
            'n_funnel_neg': manifest['part_a']['n_funnel_neg'],
            'n_funnel_exceeded_2048': manifest['part_a']['n_funnel_exceeded_2048'],
            'n_delta_exceeded_2048': manifest['part_a']['n_delta_exceeded_2048'],
            'n_overlap_with_mv94_funnel': manifest['part_a']['n_overlap_with_mv94_funnel'],
            'n_overlap_with_mv100_funnel': manifest['part_a']['n_overlap_with_mv100_funnel'],
            'n_overlap_with_mv103_funnel': manifest['part_a']['n_overlap_with_mv103_funnel'],
            'n_reused_from_mv96': manifest['part_a']['n_reused_from_mv96'],
            'n_reused_from_mv100_only': manifest['part_a']['n_reused_from_mv100_only'],
            'n_reused_from_mv103_only': manifest['part_a']['n_reused_from_mv103_only'],
            'n_reusable_total': manifest['part_a']['n_reusable_total'],
            'n_delta_new_candidates': manifest['part_a']['n_delta_new_candidates'],
            'funnel_recall_target_used': manifest['part_a']['funnel_recall_target_used'],
            'fallback_triggered': manifest['part_a']['fallback_triggered'],
            'fallback_tier': manifest['part_a']['fallback_tier'],
        },
        'arms': arms_a,
        'paired_diffs_vs_mv102_hybrid': paired_diffs_vs_mv102_hybrid,
        'paired_diffs_vs_mv103_funnel': paired_diffs_vs_mv103_funnel,
        'paired_diffs_vs_mv103_two_layer': paired_diffs_vs_mv103_two_layer,
        'paired_diffs_two_layer_vs_funnel_only': paired_diffs_two_layer_vs_funnel_only,
        'stratified_2048_diagnostic': stratified_2048,
        'binary_misplaced_operating_points': binary_ops_a,
        'two_layer_oof_folds': {
            'two_layer_mv102_qwen4_oof': folds_q4,
            'two_layer_mv102_qwen38_oof': folds_q38,
            'two_layer_mv102_qwen2m_oof': folds_2m,
        },
        'target_paragraph_hit_rate': {
            'mv103_qwen4_35b': hit_mv103_q4,
            'mv103_qwen38_27b': hit_mv103_q38,
            'mv108_qwen4_35b': hit_mv108_q4,
            'mv108_qwen38_27b': hit_mv108_q38,
        },
    }
    verdicts = evaluate_verdicts(part_a_res)

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'strategic_decision': STRATEGIC_DECISION,
        'version': VERSION,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': ver['freeze_sha256'],
        'record_sha256': ver['record_sha256'],
        'bootstrap_draws': bootstrap_draws,
        'seeds': _seeds_dict(),
        'parity_check': parity,
        'part_a_placement': part_a_res,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-108: D-112 Two-Layer Zero-Truncation MV-102 Placement Funnel -> Strong Local LLM Verifier',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv91-results', type=Path, default=MV91_RESULTS_PATH)
        p.add_argument('--mv94-dir', type=Path, default=MV94_DIR)
        p.add_argument('--mv96-dir', type=Path, default=MV96_DIR)
        p.add_argument('--mv97-dir', type=Path, default=MV97_DIR)
        p.add_argument('--mv99-dir', type=Path, default=MV99_DIR)
        p.add_argument('--mv100-dir', type=Path, default=MV100_DIR)
        p.add_argument('--mv102-dir', type=Path, default=MV102_DIR)
        p.add_argument('--mv103-dir', type=Path, default=MV103_DIR)
        p.add_argument('--units-path', type=Path, default=UNITS_PATH)
        p.add_argument('--vectors-dir', type=Path, default=VECTORS_DIR)
        p.add_argument('--record', type=Path, default=RECORD)
        p.add_argument('--no-record', action='store_true')

    for name in ('freeze', 'verify-freeze', 'build-funnel', 'verify', 'evaluate'):
        sp = sub.add_parser(name)
        _add_common(sp)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2-outputs', action='store_true')
        elif name == 'build-funnel':
            sp.add_argument('--funnel-max-items', type=int, default=PART_A_FUNNEL_MAX_ITEMS)
        elif name == 'verify':
            sp.add_argument('--model-arm', choices=MODEL_ARMS, required=True)
            sp.add_argument('--base-url', type=str, default=None)
            sp.add_argument('--model', type=str, default=None)
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    common = dict(
        out=args.out,
        mv84_dir=args.mv84_dir,
        mv91_results_path=args.mv91_results,
        mv94_dir=args.mv94_dir,
        mv96_dir=args.mv96_dir,
        mv97_dir=args.mv97_dir,
        mv99_dir=args.mv99_dir,
        mv100_dir=args.mv100_dir,
        mv102_dir=args.mv102_dir,
        mv103_dir=args.mv103_dir,
        units_path=args.units_path,
        vectors_dir=args.vectors_dir,
        record_path=rec,
    )

    if args.cmd == 'freeze':
        res = freeze(**common)
        print(json.dumps({'ok': True, 'row': ROW, 'step2_run': res['step2_run'], 'out': str(args.out)}))
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(**common, allow_step2_outputs=args.allow_step2_outputs)
        print(json.dumps({
            'ok': res['ok'],
            'row': res['row'],
            'freeze_sha256': res['freeze_sha256'],
            'record_sha256': res['record_sha256'],
            'files': res['files'],
        }))
    elif args.cmd == 'build-funnel':
        res = build_funnel(**common, funnel_max_items=args.funnel_max_items)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_funnel_candidates': res['part_a']['n_funnel_candidates'],
            'n_reused_from_mv96': res['part_a']['n_reused_from_mv96'],
            'n_reused_from_mv100_only': res['part_a']['n_reused_from_mv100_only'],
            'n_reused_from_mv103_only': res['part_a']['n_reused_from_mv103_only'],
            'n_reusable_total': res['part_a']['n_reusable_total'],
            'n_delta_new_candidates': res['part_a']['n_delta_new_candidates'],
            'n_delta_exceeded_2048': res['part_a']['n_delta_exceeded_2048'],
            'recall_target_used': res['part_a']['funnel_recall_target_used'],
            'fallback_triggered': res['part_a']['fallback_triggered'],
            'fallback_tier': res['part_a']['fallback_tier'],
        }))
    elif args.cmd == 'verify':
        res = verify(args.model_arm, **common, base_url=args.base_url, model=args.model)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'model_arm': res['model_arm'],
            'reused_from_mv96_count': res['reused_from_mv96_count'],
            'reused_from_mv100_count': res['reused_from_mv100_count'],
            'reused_from_mv103_count': res['reused_from_mv103_count'],
            'reused_total_count': res['reused_total_count'],
            'fresh_queried_count': res['fresh_queried_count'],
            'total_funnel_items': res['total_funnel_items'],
            'items_ok': res['items_ok'],
            'items_failed': res['items_failed'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({'ok': True, 'parity_check': res['parity_check'], 'verdicts': res['verdicts']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
