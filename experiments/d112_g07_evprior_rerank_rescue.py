"""MV-110: D-112 G-07.2 Two-Layer Evidence-Prior Support Retrieval Rescue.

Directly tests whether feeding MV-104's strictly position-blind 5-fold OOF evidence-prior fast retriever
(``hybrid_bge_bm25_evprior_oof``, top-20) into dual local-LLM listwise reranking (``qwen4-35b-a3b-iq4`` +
``qwen3.8-27b-hq``) and 5-fold doc-held-out L2-logistic two-layer fusion rescues the proposed G-07.2
``Recall@5 >= 0.80`` bar (100% offline/local, ``$0.00`` USD cloud spend, under ``gq`` with card-agnostic
placement-safe D-089 conditional unload, private ``test_half`` completely untouched).

Reuses MV-104's exact frozen 250 ``all_eligible`` grounded claim+evidence paragraphs (74 ``mv94_b2_74_slice``,
6,037 aligned eval sentences across 24 non-MV-33 discovery docs / 5 verbatim MV-84 folds), verifying
``<= 1e-12`` parity against ``mv104-r313/{candidates_manifest,results}.json``.

Strictly position-blind: ZERO distance, proximity, paragraph-index, or section-id features in any retriever,
reranker, or two-layer fusion (``same_section_hit_share`` is recorded strictly as a read-only diagnostic).

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-110, D-112, D-115,
I9) — NOT a G-07 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment, and
decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 17 pinned upstream
files as raw bytes. They NEVER parse any upstream JSON/JSONL/NPZ file, NEVER call ``numpy.load``, run 0 GPU
fits, and send 0 LLM requests ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv110-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-07 passes::

    python -m experiments.d112_g07_evprior_rerank_rescue freeze --out /work/embed-write/output/moves/mv110-r313
    python -m experiments.d112_g07_evprior_rerank_rescue verify-freeze --out /work/embed-write/output/moves/mv110-r313
    python -m experiments.d112_g07_evprior_rerank_rescue build-candidates --out /work/embed-write/output/moves/mv110-r313
    python -m experiments.d112_g07_evprior_rerank_rescue verify --model-arm qwen4_35b --out /work/embed-write/output/moves/mv110-r313
    python -m experiments.d112_g07_evprior_rerank_rescue verify --model-arm qwen38_27b --out /work/embed-write/output/moves/mv110-r313
    python -m experiments.d112_g07_evprior_rerank_rescue evaluate --out /work/embed-write/output/moves/mv110-r313
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g07_support_retrieval_and_cross_para as mv104
from experiments import d112_placement_discovery as pd
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-110'
GATE = 'd112_g07_evprior_rerank_rescue'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g07-evprior-rerank-rescue-v1'

MV84_DIR = mv104.MV84_DIR
MV90_RESULTS_PATH = mv104.MV90_RESULTS_PATH
MV92_DIR = mv104.MV92_DIR
MV94_DIR = mv104.MV94_DIR
MV104_DIR = mv104.OUT
OUT = Path('/work/embed-write/output/moves/mv110-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODEL_ARMS = ('qwen4_35b', 'qwen38_27b')
MODEL_ARM_SPECS: dict[str, dict[str, str | int]] = {
    'qwen4_35b': {
        'claim': 'llm=qwen4-35b-a3b-iq4',
        'default_alias': 'c0.qwen4-35b-a3b-iq4',
        'estimate': '60m',
        'max_tokens': 16384,
    },
    'qwen38_27b': {
        'claim': 'llm=qwen3.8-27b-hq',
        'default_alias': 'c0.qwen3.8-27b-hq',
        'estimate': '90m',
        'max_tokens': 8192,
    },
}

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'candidates_manifest.json',
    'rerank_qwen4_35b.jsonl',
    'verify_summary_qwen4_35b.json',
    'rerank_qwen38_27b.jsonl',
    'verify_summary_qwen38_27b.json',
    'results.json',
)

MV84_PINNED_FILES = mv104.MV84_PINNED_FILES
MV92_PINNED_FILES = mv104.MV92_PINNED_FILES
MV94_PINNED_FILES = mv104.MV94_PINNED_FILES
MV104_PINNED_FILES = (
    'freeze.json',
    'candidates_manifest.json',
    'results.json',
)

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': dict(mv104.DEFAULT_EXPECTED_SHA256['mv84']),
    'mv90': dict(mv104.DEFAULT_EXPECTED_SHA256['mv90']),
    'mv92': dict(mv104.DEFAULT_EXPECTED_SHA256['mv92']),
    'mv94': dict(mv104.DEFAULT_EXPECTED_SHA256['mv94']),
    'mv104': {
        'freeze.json': '23e192e803ed63293a79d98322fdde9dbe5ef8149fe72bb0eb37646db345361c',
        'candidates_manifest.json': '0ba9c2e9cb55490e59bcc8944af489c4bcba4be7224ebed6bb4e38d93c792507',
        'results.json': 'cb84c963ac9ac6aa1d0786a29cd2a367dda7ec8e2649c65a93486cd5da083253',
    },
}

TEMPERATURE = slow.TEMPERATURE  # 0.0
MAX_TOKENS_BY_ARM: dict[str, int] = {
    arm: int(spec['max_tokens']) for arm, spec in MODEL_ARM_SPECS.items()
}
PROMPT_MAX_CHARS = slow.PROMPT_MAX_CHARS  # 32000
MAX_ATTEMPTS = slow.MAX_ATTEMPTS  # 3
HTTP_TIMEOUT = slow.HTTP_TIMEOUT  # 600.0

N_FOLDS = mv104.N_FOLDS  # 5
TOP_K_RERANK = 20
SHUFFLE_SEED = 110001
BOOT_SEED = 110100
BOOTSTRAP_DRAWS = 2000

LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
STD_ATOL = rescue.STD_ATOL
PARITY_ATOL = 1e-12

G07_2_RECALL_AT_5_BAR = 0.80
G07_2_RECALL_AT_5_CI_LO_BAR = 0.75

BASELINE_ARM = 'mv104_evprior_oof'
RERANK_ARMS = (
    'evprior_rerank_qwen4_35b',
    'evprior_rerank_qwen38_27b',
    'evprior_rerank_2m_qwen',
)
TWO_LAYER_ARMS = (
    'two_layer_evprior_qwen4_oof',
    'two_layer_evprior_qwen38_oof',
    'two_layer_evprior_2m_oof',
)
RESCUE_ARMS = RERANK_ARMS + TWO_LAYER_ARMS
ALL_ARMS = (BASELINE_ARM,) + RESCUE_ARMS

RERANK_REASON_CODES = (
    'direct_support_found',
    'partial_support_only',
    'no_direct_support_in_candidates',
)

RERANK_SYSTEM_PROMPT = (
    'You are an academic writing editor identifying which candidate sentences from the same document '
    'provide direct evidentiary support (such as a citation, quantitative result, concrete measurement, '
    'or explicit empirical finding) for the claims in a target paragraph.\n'
    'You will be given <<<CLAIM_PARAGRAPH>>> and numbered candidate sentences [1]..[K] in shuffled order. '
    'Score every candidate 1..K from 0 to 10 on direct evidentiary support for the claim paragraph '
    '(0 = unrelated or no evidentiary support; 5 = partial/indirect support; 10 = direct, explicit supporting '
    'evidence for the claim), list up to 10 distinct candidate IDs in descending order of support in '
    '"ranked_candidate_ids", and set "reason_code" to one of: '
    + ', '.join(RERANK_REASON_CODES)
    + '.\n'
    'Respond with ONLY a valid JSON object matching this exact schema:\n'
    '{"ranked_candidate_ids": [<distinct ints in 1..K>], '
    '"support_scores": {"1": <int 0..10>, ..., "<K>": <int 0..10>}, '
    '"reason_code": <string>}'
)

RERANK_USER_TEMPLATE = (
    '<<<CLAIM_PARAGRAPH>>>\n{claim_paragraph}\n<<</CLAIM_PARAGRAPH>>>\n\n'
    'Candidate sentences from the same document (shuffled order):\n{candidates_block}\n\n'
    'Return ONLY the JSON object with keys "ranked_candidate_ids", "support_scores" (covering all IDs 1..{k}), '
    'and "reason_code".'
)


def _rerank_json_schema(k: int) -> dict:
    score_props = {str(i): {'type': 'integer', 'minimum': 0, 'maximum': 10} for i in range(1, k + 1)}
    return {
        'name': 'mv110_evprior_top20_support_rerank',
        'strict': True,
        'schema': {
            'type': 'object',
            'properties': {
                'ranked_candidate_ids': {
                    'type': 'array',
                    'items': {'type': 'integer', 'minimum': 1, 'maximum': k},
                    'maxItems': k,
                },
                'support_scores': {
                    'type': 'object',
                    'properties': score_props,
                    'required': [str(i) for i in range(1, k + 1)],
                    'additionalProperties': False,
                },
                'reason_code': {
                    'type': 'string',
                    'enum': list(RERANK_REASON_CODES),
                },
            },
            'required': ['ranked_candidate_ids', 'support_scores', 'reason_code'],
            'additionalProperties': False,
        },
    }


DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-07.2 two-layer evidence-prior support retrieval rescue '
    '(hybrid_bge_bm25_evprior_oof top-20 -> dual local-LLM listwise reranking + 5-fold doc-held-out '
    'L2-logistic two-layer fusion; Recall@5 >= 0.80 proposed bar, Round 219, D-023, D-034, D-039, D-069, '
    'D-074, D-081, D-089, D-102, D-110, D-112, D-115, I9) on D-023-audited MV-84 (6,037 eval sentences / '
    '24 docs / 327 sections / 5 verbatim folds), MV-90 cutoffs, MV-92 vectors, MV-94 funnel manifest, and '
    'MV-104 frozen 250 all_eligible queries (74 mv94_b2_74_slice; private test_half completely untouched; '
    '100% offline; $0.00 USD cloud spend). NOT a G-07 pass and NOT MV-46 final operator-edited scheme; '
    'carries zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-110 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_llm_leases_and_d089_unloads': (
        'Step 2 verify for qwen4_35b and qwen38_27b must run under gq -c llm=<model> using $GQ_MODEL '
        'and execute placement-safe card-agnostic D-089 conditional unload on exit.'
    ),
}

VERDICT_RULES = {
    'g07_2_rescue_bar_verdict': {
        'target': 'all_eligible recall_at_5 across the 6 rescue arms (3 rerankers + 3 two-layer OOF fusions)',
        'rescues_g07_2_bar': (
            'any of the 6 rescue arms achieves recall_at_5 >= 0.80 AND ci_lo >= 0.75 on all_eligible'
        ),
        'beats_mv104_below_g07_2_bar': (
            'otherwise, if any of the 6 rescue arms has strictly positive delta_recall_at_5.ci_lo > 0.0 '
            'vs mv104_evprior_oof on all_eligible'
        ),
        'no_gain_over_mv104': 'otherwise',
    },
    'g07_2_two_layer_vs_rerank_only_verdict': {
        'target': 'all_eligible paired delta two_layer_evprior_2m_oof minus evprior_rerank_2m_qwen',
        'two_layer_beats_rerank_only': (
            'two_layer_evprior_2m_oof - evprior_rerank_2m_qwen has delta_recall_at_5.ci_lo > 0.0 on all_eligible'
        ),
        'rerank_only_matches_or_beats_two_layer': 'otherwise',
    },
    'g07_2_b2_slice_bar_verdict': {
        'target': 'mv94_b2_74_slice recall_at_5 across the 6 rescue arms',
        'b2_slice_clears_g07_2_bar': (
            'any of the 6 rescue arms achieves recall_at_5 >= 0.80 on mv94_b2_74_slice'
        ),
        'b2_slice_below_g07_2_bar': 'otherwise',
    },
}

_extract_json_object = slow._extract_json_object
_finite_float = mv104._finite_float


# --- Helpers & Placement-Safe Card-Agnostic D-089 Unload ----------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        **mv104._code_hashes(),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'shuffle_seed': SHUFFLE_SEED,
        'boot_seed': BOOT_SEED,
        'b2_slice_boot_seed': BOOT_SEED + 1000,
    }


def build_d089_unload_command(
    arm: str,
    *,
    model_id: str | None = None,
    out: Path = OUT,
) -> str:
    """Return card-agnostic, placement-safe D-089 conditional unload command handling gq status ->c0./->c2. routing."""
    if arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model arm {arm!r}')
    spec = MODEL_ARM_SPECS[arm]
    plain_claim = str(spec['claim']).removeprefix('llm=')
    note = f'embed-write MV-110 {arm} unload'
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
        'n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\\.)?${base}(->c[02]\\.${base})?( |$)"); '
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-110 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'build_candidates': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-110 build-candidates" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} build-candidates '
            f'--out {out}{rec_flag}'
        ),
    }
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'verify_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["estimate"]} '
            f'-n "embed-write MV-110 Step 2 verify {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_{arm}'] = build_d089_unload_command(arm, out=out)
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-110 evaluate" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.{GATE} evaluate '
        f'--out {out}{rec_flag}'
    )
    return cmds


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ READS) -----------

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 17 pinned upstream files strictly by raw-byte SHA-256 (0 JSON/JSONL/NPZ reads, 0 np.load)."""
    mv84_dir = Path(mv84_dir)
    mv90_results_path = Path(mv90_results_path)
    mv92_dir = Path(mv92_dir)
    mv94_dir = Path(mv94_dir)
    mv104_dir = Path(mv104_dir)

    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', mv84_dir, MV84_PINNED_FILES),
        ('mv90', mv90_results_path.parent, (mv90_results_path.name,)),
        ('mv92', mv92_dir, MV92_PINNED_FILES),
        ('mv94', mv94_dir, MV94_PINNED_FILES),
        ('mv104', mv104_dir, MV104_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = pd._verify_file_hashes(base_dir, filenames, exp_group, group_name)
    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 17 upstream files as raw bytes ONLY and writes strictly freeze.json."""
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
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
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
        'not_g07_pass': True,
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
            'rerank_system': RERANK_SYSTEM_PROMPT,
            'rerank_user_template': RERANK_USER_TEMPLATE,
            'rerank_json_schema_k20': _rerank_json_schema(TOP_K_RERANK),
            'rerank_reason_codes': list(RERANK_REASON_CODES),
        },
        'evaluation_spec': {
            'position_blind_invariant': (
                'NO retriever, reranker, or two-layer fusion uses paragraph distance, sentence-index distance, '
                'paragraph-index, or section-id features; same_section_hit_share is recorded strictly as a '
                'read-only diagnostic.'
            ),
            'query_population': (
                'Exact MV-104 frozen 250 all_eligible grounded claim+evidence paragraphs (74 mv94_b2_74_slice) '
                'across 24 non-MV-33 discovery docs / 5 verbatim MV-84 folds, parity-locked <= 1e-12 against '
                'mv104-r313/{candidates_manifest,results}.json.'
            ),
            'slices': ['all_eligible', 'mv94_b2_74_slice'],
            'stage1_retriever': 'hybrid_bge_bm25_evprior_oof',
            'stage1_features': [
                'within_query_z_bge_m3_doc_centred',
                'within_query_z_bm25_lexical',
                'p_cites_source',
                'p_quantified',
            ],
            'top_k_rerank': TOP_K_RERANK,
            'presentation_shuffle': f'random.Random({SHUFFLE_SEED} + query_idx)',
            'arms': list(ALL_ARMS),
            'rerank_tie_break': (
                'Single-model: (-support_score, ranked_candidate_ids_pos, -stage1_oof_score, eval_idx). '
                '2-model Borda: (-(borda_qwen4 + borda_qwen38), -stage1_oof_score, eval_idx).'
            ),
            'two_layer_oof_spec': {
                'folds': N_FOLDS,
                'doc_held_out': True,
                'training_fold_standardization': True,
                'logistic_lambda': LOGISTIC_LAMBDA,
                'logistic_gtol': LOGISTIC_GTOL,
                'features_single_model': ['stage1_oof_score', 'llm_reciprocal_rank', 'llm_norm_support_score'],
                'features_2m': [
                    'stage1_oof_score',
                    'qwen4_reciprocal_rank',
                    'qwen4_norm_support_score',
                    'qwen38_reciprocal_rank',
                    'qwen38_norm_support_score',
                ],
            },
            'parity_atol': PARITY_ATOL,
            'g07_2_recall_at_5_bar': G07_2_RECALL_AT_5_BAR,
            'g07_2_recall_at_5_ci_lo_bar': G07_2_RECALL_AT_5_CI_LO_BAR,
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
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-110 Step 1 freeze (raw-byte hashes ONLY, 0 upstream JSON/NPZ reads, 0 np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv110/freeze.json')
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
    req_groups = {'mv84', 'mv90', 'mv92', 'mv94', 'mv104'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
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


# --- Prompt Formatting, Strict JSON Validation & Deterministic Ranking -------------------------------------------

def format_rerank_prompt(query: dict) -> str:
    cands = query['rerank_candidates']
    lines = [f'[{i}] {c["text"]}' for i, c in enumerate(cands, start=1)]
    prompt = RERANK_USER_TEMPLATE.format(
        claim_paragraph=query['query_text'],
        candidates_block='\n'.join(lines),
        k=len(cands),
    )
    slow._assert_prompt_within_cap(RERANK_SYSTEM_PROMPT, prompt, cap=PROMPT_MAX_CHARS)
    return prompt


def validate_rerank_response(obj: dict, k: int) -> dict | None:
    """Fail-closed validation for blinded listwise rerank JSON response."""
    if not isinstance(obj, dict) or k < 1:
        return None
    ranked = obj.get('ranked_candidate_ids')
    scores = obj.get('support_scores')
    rc = obj.get('reason_code')
    if not isinstance(ranked, list) or len(ranked) > k:
        return None
    clean_ranked: list[int] = []
    seen: set[int] = set()
    for v in ranked:
        if not slow._is_strict_int(v) or v < 1 or v > k or v in seen:
            return None
        seen.add(int(v))
        clean_ranked.append(int(v))
    if not isinstance(scores, dict):
        return None
    expected_keys = {str(i) for i in range(1, k + 1)}
    if set(scores.keys()) != expected_keys:
        return None
    clean_scores: dict[str, int] = {}
    for key in sorted(expected_keys, key=int):
        val = scores[key]
        if not slow._is_strict_int(val) or val < 0 or val > 10:
            return None
        clean_scores[key] = int(val)
    if not isinstance(rc, str) or rc not in RERANK_REASON_CODES:
        return None
    return {
        'ranked_candidate_ids': clean_ranked,
        'support_scores': clean_scores,
        'reason_code': rc,
    }


def _rank_single_model_candidates(rerank_candidates: list[dict], parsed: dict) -> list[int]:
    """Deterministically rank top-K candidates from one LLM response, tie-broken by Stage-1 OOF score."""
    k = len(rerank_candidates)
    scores = parsed['support_scores']
    pos_map = {cid: idx for idx, cid in enumerate(parsed['ranked_candidate_ids'])}
    items: list[tuple[float, int, float, int]] = []
    for i, c in enumerate(rerank_candidates, start=1):
        ei = int(c['eval_idx'])
        sc = float(scores[str(i)])
        pos = pos_map.get(i, k)
        s1 = float(c['stage1_oof_score'])
        items.append((-sc, pos, -s1, ei))
    items.sort()
    return [ei for _, _, _, ei in items]


def _rank_borda_2m(
    ranked_m1: list[int],
    ranked_m2: list[int],
    stage1_score_by_ei: dict[int, float],
) -> list[int]:
    """2-model Borda aggregation over the two LLM rerankers, deterministically tie-broken by Stage-1 OOF score."""
    k = len(ranked_m1)
    if set(ranked_m1) != set(ranked_m2):
        raise SystemExit('refused: 2-model Borda candidate sets differ')
    borda: dict[int, float] = {ei: 0.0 for ei in ranked_m1}
    for r_idx, ei in enumerate(ranked_m1):
        borda[ei] += float(k - 1 - r_idx)
    for r_idx, ei in enumerate(ranked_m2):
        borda[ei] += float(k - 1 - r_idx)
    return sorted(
        ranked_m1,
        key=lambda ei: (-borda[ei], -float(stage1_score_by_ei[ei]), int(ei)),
    )


def _synthetic_smoke_items() -> list[dict]:
    """2-item synthetic smoke batch run before any live corpus prompt."""
    return [
        {
            'query_id': 'smoke_rerank_1',
            'query_text': 'Synthetic claim: the new catalyst doubles conversion yield under thermal cycling.',
            'rerank_candidates': [
                {'eval_idx': 0, 'text': 'Synthetic trial measurements showed 2.1x conversion yield (Doe 2023).'},
                {'eval_idx': 1, 'text': 'Synthetic background notes that catalysts are widely studied.'},
                {'eval_idx': 2, 'text': 'Synthetic methods describe standard glassware cleaning.'},
            ],
        },
        {
            'query_id': 'smoke_rerank_2',
            'query_text': 'Synthetic claim: the composite membrane eliminates leakage at high pressure.',
            'rerank_candidates': [
                {'eval_idx': 0, 'text': 'Synthetic introduction summarizes membrane applications.'},
                {'eval_idx': 1, 'text': 'Synthetic pressure tests recorded 0.00 mL/h leakage across 100 bar (Lee 2024).'},
                {'eval_idx': 2, 'text': 'Synthetic conclusion suggests future scale-up work.'},
            ],
        },
    ]


# --- Step 2a: Reconstruct MV-104 Queries, Parity-Lock & Build Evprior Top-20 Manifest ----------------------------

def _reconstruct_mv104_queries_and_evprior(
    mv84_dir: Path,
    mv90_results_path: Path,
    mv92_dir: Path,
    mv94_dir: Path,
    mv104_dir: Path,
) -> tuple[list[dict], list[str], dict[str, int], list[dict], list[dict], dict[str, dict], dict]:
    """Reconstruct exact MV-104 Part A queries & evprior OOF scores and verify <= 1e-12 parity."""
    eval_rows, all_docs, fold_of_doc, bge_mat, oof_mat = mv104._load_aligned_eval_rows(mv84_dir, mv92_dir)
    mv90_role_fold_taus = rescue.load_mv90_role_cutoffs(mv90_results_path, n_folds=N_FOLDS)
    manifest94 = mtm._load_json(Path(mv94_dir) / 'funnel_manifest.json', 'mv94/funnel_manifest.json')
    if list(manifest94.get('all_docs') or []) != all_docs:
        raise SystemExit('refused: all_docs mismatch vs mv94/funnel_manifest.json')

    m_role_get = lambda r: r['mv84_role']
    m_mark_get = lambda r, m: 1 if float(r['mv84_mark_probs'][m]) >= 0.50 else 0
    accepted_role_mask = np.asarray(
        [float(r['p_role_max']) >= float(mv90_role_fold_taus[int(r['fold'])]) for r in eval_rows],
        dtype=bool,
    )
    high_conf_mask = np.asarray(
        [
            bool(accepted_role_mask[i])
            and float(r['mv84_mark_probs']['cites_source']) < rescue.HIGH_CONF_MARK_MAX_PROB
            and float(r['mv84_mark_probs']['hedged']) < rescue.HIGH_CONF_MARK_MAX_PROB
            for i, r in enumerate(eval_rows)
        ],
        dtype=bool,
    )
    m_c3, _ = rescue._fire_full_para_grounded_sentence_rules(
        eval_rows, role_getter=m_role_get, mark_getter=m_mark_get, high_conf_mask=high_conf_mask,
    )

    by_para: dict[tuple[str, str, int], list[int]] = {}
    by_doc: dict[str, list[int]] = {}
    for idx, rec in enumerate(eval_rows):
        by_para.setdefault((rec['doc'], rec['section'], int(rec['para_idx'])), []).append(idx)
        by_doc.setdefault(rec['doc'], []).append(idx)
    for k in by_para:
        by_para[k].sort(key=lambda i: int(eval_rows[i]['in_para_idx']))

    mv94_b2_ablated_items = [
        it for it in manifest94['part_b']['b2_items'] if it.get('condition') == 'ablated'
    ]
    mv94_b2_keys: set[tuple[str, str, int]] = {
        (str(it['doc']), str(it['section']), int(it['target_para_idx']))
        for it in mv94_b2_ablated_items
    }

    queries_raw: list[dict] = []
    for p_key in sorted(by_para):
        doc, sec, p_idx = p_key
        idxs = by_para[p_key]
        if any(m_c3[i] == 1 for i in idxs):
            continue
        if any(m_role_get(eval_rows[i]) == rescue.METHOD_ROLE for i in idxs):
            continue
        support_idxs = [
            i for i in idxs
            if (m_mark_get(eval_rows[i], 'cites_source') == 1) or (m_mark_get(eval_rows[i], 'quantified') == 1)
        ]
        support_set = set(support_idxs)
        remaining_idxs = [i for i in idxs if i not in support_set]
        remaining_hc_findings = sum(
            1 for i in remaining_idxs
            if bool(high_conf_mask[i]) and m_role_get(eval_rows[i]) in rescue.UNSUPPORTED_ROLES
        )
        if not (support_idxs and remaining_hc_findings >= 1 and remaining_idxs):
            continue

        rem_set = set(remaining_idxs)
        cand_idxs = [i for i in by_doc[doc] if i not in rem_set]
        if not cand_idxs or not support_set.issubset(set(cand_idxs)):
            raise SystemExit(f'refused: invalid candidate pool for {p_key}')

        query_text = ' '.join(eval_rows[i]['text'] for i in remaining_idxs)
        queries_raw.append({
            'query_id': f'Q_{len(queries_raw):04d}',
            'query_idx': len(queries_raw),
            'doc': doc,
            'section': sec,
            'para_idx': int(p_idx),
            'fold': int(fold_of_doc[doc]),
            'in_mv94_b2_slice': p_key in mv94_b2_keys,
            'query_text': query_text,
            'remaining_eval_idxs': remaining_idxs,
            'pos_eval_idxs': support_idxs,
            'candidate_eval_idxs': cand_idxs,
        })

    # Verify exact query parity against mv104/candidates_manifest.json
    man104 = mtm._load_json(Path(mv104_dir) / 'candidates_manifest.json', 'mv104/candidates_manifest.json')
    q104_list = (man104.get('part_a') or {}).get('queries') or []
    if len(queries_raw) != len(q104_list):
        raise SystemExit(
            f'refused: query count mismatch vs mv104/candidates_manifest.json ({len(queries_raw)} vs {len(q104_list)})'
        )
    parity_fields = (
        'query_id',
        'doc',
        'section',
        'para_idx',
        'fold',
        'in_mv94_b2_slice',
        'remaining_eval_idxs',
        'pos_eval_idxs',
        'candidate_eval_idxs',
    )
    for q_cur, q_ref in zip(queries_raw, q104_list):
        for f in parity_fields:
            if q_cur[f] != q_ref.get(f):
                raise SystemExit(
                    f'refused: query parity mismatch on {q_cur["query_id"]} field {f!r}'
                )

    per_query_fast, evprior_fold_info = mv104._compute_part_a_fast_scores(
        eval_rows, bge_mat, oof_mat, queries_raw, n_folds=N_FOLDS,
    )

    # Verify <= 1e-12 parity against mv104/results.json on hybrid_bge_bm25_evprior_oof
    res104 = mtm._load_json(Path(mv104_dir) / 'results.json', 'mv104/results.json')
    r5_all = []
    r15_all = []
    r5_b2 = []
    r15_b2 = []
    for q, fscores in zip(queries_raw, per_query_fast):
        ranked = mv104._order_candidates(fscores['hybrid_bge_bm25_evprior_oof'], q['candidate_eval_idxs'])
        ms = mv104._per_query_retrieval_metrics(ranked, set(q['pos_eval_idxs']), (q['doc'], q['section']), eval_rows)
        r5_all.append(ms['recall_at_5'])
        r15_all.append(ms['recall_at_15'])
        if q['in_mv94_b2_slice']:
            r5_b2.append(ms['recall_at_5'])
            r15_b2.append(ms['recall_at_15'])

    checks: dict[str, dict[str, float]] = {}
    max_abs_diff = 0.0
    for slice_name, r5_vals, r15_vals in (
        ('all_eligible', r5_all, r15_all),
        ('mv94_b2_74_slice', r5_b2, r15_b2),
    ):
        ref_arm = (
            ((res104.get('part_a') or {}).get(slice_name) or {})
            .get('arms', {})
            .get('hybrid_bge_bm25_evprior_oof', {})
        )
        for m_name, vals in (('recall_at_5', r5_vals), ('recall_at_15', r15_vals)):
            obs = float(np.mean(vals)) if vals else float('nan')
            ref = _finite_float((ref_arm.get(m_name) or {}).get('figure'))
            if ref is None or not math.isfinite(obs):
                raise SystemExit(f'refused: missing/non-finite MV-104 parity reference for {slice_name}.{m_name}')
            diff = abs(obs - ref)
            max_abs_diff = max(max_abs_diff, diff)
            checks[f'{slice_name}.{m_name}'] = {'observed': obs, 'mv104_ref': ref, 'abs_diff': diff}
            if diff > PARITY_ATOL:
                raise SystemExit(
                    f'refused: MV-104 parity mismatch on {slice_name}.{m_name}: '
                    f'obs={obs:.15f} vs ref={ref:.15f} (diff={diff:.3e} > {PARITY_ATOL:.1e})'
                )

    parity_report = {
        'ok': True,
        'atol': PARITY_ATOL,
        'max_abs_diff': max_abs_diff,
        'checks': checks,
    }
    return eval_rows, all_docs, fold_of_doc, queries_raw, per_query_fast, evprior_fold_info, parity_report


def build_candidates(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 2a: Parity-lock MV-104 evprior OOF scores and select deterministically shuffled top-20 candidates."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    (
        eval_rows,
        all_docs,
        fold_of_doc,
        queries_raw,
        per_query_fast,
        evprior_fold_info,
        parity_report,
    ) = _reconstruct_mv104_queries_and_evprior(
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
    )

    queries_out: list[dict] = []
    for q, fscores in zip(queries_raw, per_query_fast):
        cand_idxs = q['candidate_eval_idxs']
        ev_scores = fscores['hybrid_bge_bm25_evprior_oof']
        ev_ranked = mv104._order_candidates(ev_scores, cand_idxs)
        ev_score_by_ei = {int(ei): float(sc) for ei, sc in zip(cand_idxs, ev_scores)}
        top_k_ei = ev_ranked[:min(TOP_K_RERANK, len(ev_ranked))]
        shuffled_ei = list(top_k_ei)
        random.Random(SHUFFLE_SEED + int(q['query_idx'])).shuffle(shuffled_ei)

        rerank_cands = [
            {
                'eval_idx': int(ei),
                'doc': eval_rows[ei]['doc'],
                'section': eval_rows[ei]['section'],
                'para_idx': int(eval_rows[ei]['para_idx']),
                'stage1_oof_score': float(ev_score_by_ei[ei]),
                'text': eval_rows[ei]['text'],
            }
            for ei in shuffled_ei
        ]
        queries_out.append({
            **q,
            'stage1_top_k_eval_idxs': top_k_ei,
            'rerank_candidates': rerank_cands,
        })

    manifest = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'n_eval_sentences': len(eval_rows),
        'n_all_eligible': len(queries_out),
        'n_mv94_b2_slice': sum(1 for q in queries_out if q['in_mv94_b2_slice']),
        'top_k_rerank': TOP_K_RERANK,
        'shuffle_seed': SHUFFLE_SEED,
        'mv104_parity': parity_report,
        'evprior_oof_fold_info': evprior_fold_info,
        'queries': queries_out,
    }
    ood._atomic_json(out / 'candidates_manifest.json', manifest)
    return manifest


# --- Step 2b: Dual Local-LLM Listwise Reranking -------------------------------------------------------------------

def verify(
    model_arm: str,
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    base_url: str | None = None,
    model: str | None = None,
    allow_loopback_test: bool = False,
    backoff_base: float = 1.0,
) -> dict:
    """Step 2b: Query local LLM for blinded top-20 listwise reranking with resumable JSONL journal."""
    if model_arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model_arm {model_arm!r}; expected one of {list(MODEL_ARMS)}')
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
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

    manifest = mtm._load_json(out / 'candidates_manifest.json', 'mv110/candidates_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: candidates_manifest.json freeze_sha256 mismatch')

    journal_path = out / f'rerank_{model_arm}.jsonl'
    done_ids: set[str] = set()
    if journal_path.is_file():
        done_ids = {
            row['item_id']
            for row in ood._read_jsonl(journal_path, journal_path.name)
            if row.get('status') == 'ok'
        }

    queries = manifest['queries']
    pending = [q for q in queries if q['query_id'] not in done_ids]
    skipped_resume = len(queries) - len(pending)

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

    def _query_one(item: dict) -> tuple[dict | None, dict]:
        item_id = item['query_id']
        k = len(item['rerank_candidates'])
        sys_p = RERANK_SYSTEM_PROMPT
        usr_p = format_rerank_prompt(item)
        schema = _rerank_json_schema(k)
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
            validated = validate_rerank_response(obj, k) if obj is not None else None
            if validated is not None:
                return validated, {
                    'item_id': item_id,
                    'model_arm': model_arm,
                    'status': 'ok',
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
            'item_id': item_id,
            'model_arm': model_arm,
            'status': 'error',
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

    # 2-item synthetic smoke before any live corpus prompt
    if pending:
        for s_item in _synthetic_smoke_items():
            parsed, meta = _query_one(s_item)
            if parsed is None:
                smoke_ok = False
                raise SystemExit(
                    f'refused: synthetic smoke item {meta["item_id"]} failed for {model_arm} ({meta["error"]})'
                )

    with journal_path.open('a', encoding='utf-8') as jf:
        for q in pending:
            parsed, entry = _query_one(q)
            if parsed is not None:
                counters['items_ok'] += 1
            else:
                counters['items_failed'] += 1
            jf.write(json.dumps(entry, ensure_ascii=False) + '\n')
            jf.flush()

    summary = {
        'row': ROW,
        'gate': GATE,
        'model_arm': model_arm,
        'model': resolved_model,
        'lease_id': lease_id,
        'max_tokens': arm_max_tokens,
        'smoke_ok': smoke_ok,
        'counters': counters,
    }
    ood._atomic_json(out / f'verify_summary_{model_arm}.json', summary)
    return summary


# --- Step 2c: 5-Fold OOF Two-Layer Fusion, Evaluation & Exhaustive Verdicts --------------------------------------

def _per_query_metrics_k20(
    ranked_eval_idxs: list[int],
    pos_set: set[int],
    query_doc_sec: tuple[str, str],
    eval_rows: list[dict],
) -> dict[str, float]:
    n_pos = len(pos_set)
    top1 = ranked_eval_idxs[:1]
    top5 = ranked_eval_idxs[:5]
    top20 = ranked_eval_idxs[:TOP_K_RERANK]

    r1 = sum(1 for ei in top1 if ei in pos_set) / float(n_pos)
    r5 = sum(1 for ei in top5 if ei in pos_set) / float(n_pos)
    r20 = sum(1 for ei in top20 if ei in pos_set) / float(n_pos)
    h5 = 1.0 if any(ei in pos_set for ei in top5) else 0.0

    mrr = 0.0
    for rank, ei in enumerate(ranked_eval_idxs, start=1):
        if ei in pos_set:
            mrr = 1.0 / float(rank)
            break

    dcg5 = sum(
        (1.0 / math.log2(rank + 1.0)) for rank, ei in enumerate(top5, start=1) if ei in pos_set
    )
    idcg5 = sum(1.0 / math.log2(rank + 1.0) for rank in range(1, min(5, n_pos) + 1))
    ndcg5 = dcg5 / idcg5 if idcg5 > 0.0 else 0.0

    same_sec_share = (
        sum(1 for ei in top5 if (eval_rows[ei]['doc'], eval_rows[ei]['section']) == query_doc_sec) / float(len(top5))
        if top5
        else 0.0
    )
    return {
        'recall_at_5': r5,
        'hit_at_5': h5,
        'recall_at_1': r1,
        'recall_at_20': r20,
        'mrr': mrr,
        'ndcg_at_5': ndcg5,
        'same_section_hit_share': same_sec_share,
    }


def _fit_two_layer_oof(
    X_list: list[np.ndarray],
    y_list: list[np.ndarray],
    folds: list[int],
    *,
    arm_name: str,
    n_folds: int = N_FOLDS,
) -> tuple[list[np.ndarray], dict[str, dict]]:
    """Strictly 5-fold doc-held-out L2-logistic (lambda=1.0, gtol=1e-12) with training-fold standardization."""
    n_feats = X_list[0].shape[1] if X_list else 0
    X_all = np.vstack(X_list) if X_list else np.zeros((0, n_feats), dtype=np.float64)
    y_all = np.concatenate(y_list) if y_list else np.zeros(0, dtype=np.float64)
    f_all = np.concatenate([np.full(len(y), int(fld), dtype=np.int64) for y, fld in zip(y_list, folds)]) if y_list else np.zeros(0, dtype=np.int64)

    oof_probs = np.zeros(len(X_all), dtype=np.float64)
    fold_info: dict[str, dict] = {}
    lam_vec = np.full(n_feats, float(LOGISTIC_LAMBDA), dtype=np.float64)

    for k in range(n_folds):
        tr = f_all != k
        va = f_all == k
        if not np.any(tr):
            continue
        X_tr = X_all[tr]
        y_tr = y_all[tr]
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0, ddof=0)
        sd = np.where(np.isfinite(sd) & (sd > STD_ATOL), sd, 1.0)
        X_tr_s = (X_tr - mu[None, :]) / sd[None, :]
        model = g05.fit_logistic_l2(
            X_tr_s, y_tr, lam=lam_vec, gtol=LOGISTIC_GTOL, max_iter=LOGISTIC_MAX_ITER, solver='auto',
        )
        if not model['converged'] or float(model['grad_norm']) > LOGISTIC_GTOL:
            raise SystemExit(
                f'refused: {arm_name} did not converge on fold {k} (grad_norm={model["grad_norm"]})'
            )
        if np.any(va):
            X_va_s = (X_all[va] - mu[None, :]) / sd[None, :]
            oof_probs[va] = g05._sigmoid(g05.predict_logistic_l2(model, X_va_s))
        fold_info[str(k)] = {
            'converged': bool(model['converged']),
            'grad_norm': float(model['grad_norm']),
            'intercept': float(model['b']),
            'weights': [float(w) for w in model['w']],
            'mu': [float(m) for m in mu],
            'sigma': [float(s) for s in sd],
        }

    per_query_probs: list[np.ndarray] = []
    offset = 0
    for X_q in X_list:
        n_c = len(X_q)
        per_query_probs.append(oof_probs[offset:offset + n_c])
        offset += n_c
    return per_query_probs, fold_info


def _eval_slice(
    indices: list[int],
    query_docs: list[str],
    all_docs: list[str],
    arm_metrics: dict[str, dict[str, np.ndarray]],
    *,
    draws: int,
    seed: int,
) -> dict:
    s_docs = [query_docs[i] for i in indices]
    metric_keys = (
        'recall_at_5',
        'hit_at_5',
        'recall_at_1',
        'recall_at_20',
        'mrr',
        'ndcg_at_5',
        'same_section_hit_share',
    )
    arms_out: dict[str, dict] = {}
    for a_idx, arm in enumerate(ALL_ARMS):
        arms_out[arm] = {}
        for m_idx, mk in enumerate(metric_keys):
            vals = arm_metrics[arm][mk][indices]
            arms_out[arm][mk] = slow._cluster_boot_stat(
                s_docs, all_docs, mv104._wmean_fn(vals), draws=draws, seed=seed + a_idx * 10 + m_idx,
            )

    delta_pairs = (
        tuple((arm, BASELINE_ARM) for arm in RESCUE_ARMS)
        + (
            ('two_layer_evprior_qwen4_oof', 'evprior_rerank_qwen4_35b'),
            ('two_layer_evprior_qwen38_oof', 'evprior_rerank_qwen38_27b'),
            ('two_layer_evprior_2m_oof', 'evprior_rerank_2m_qwen'),
        )
    )
    deltas_out: dict[str, dict] = {}
    for d_idx, (arm_a, arm_b) in enumerate(delta_pairs):
        key = f'{arm_a}_minus_{arm_b}'
        deltas_out[key] = {}
        for m_idx, mk in enumerate(('recall_at_5', 'hit_at_5', 'mrr', 'ndcg_at_5')):
            diff = arm_metrics[arm_a][mk][indices] - arm_metrics[arm_b][mk][indices]
            deltas_out[key][mk] = slow._cluster_boot_stat(
                s_docs, all_docs, mv104._wmean_fn(diff), draws=draws, seed=seed + 500 + d_idx * 10 + m_idx,
            )

    return {'n_queries': len(indices), 'arms': arms_out, 'deltas': deltas_out}


def evaluate_verdicts(slices: dict) -> dict[str, str]:
    """Exhaustive 3-axis pre-registered verdicts (fail-closed on None/NaN/inf/bool)."""
    all_sl = (slices or {}).get('all_eligible') or {}
    b2_sl = (slices or {}).get('mv94_b2_74_slice') or {}
    all_arms = all_sl.get('arms') or {}
    all_deltas = all_sl.get('deltas') or {}
    b2_arms = b2_sl.get('arms') or {}

    def _r5_stat(arms_map: dict, arm: str) -> tuple[float | None, float | None]:
        st = (arms_map.get(arm) or {}).get('recall_at_5') or {}
        return _finite_float(st.get('figure')), _finite_float(st.get('ci_lo'))

    def _delta_r5_lo(key: str) -> float | None:
        return _finite_float(((all_deltas.get(key) or {}).get('recall_at_5') or {}).get('ci_lo'))

    # Axis 1: g07_2_rescue_bar_verdict
    rescues = False
    beats = False
    for arm in RESCUE_ARMS:
        fig, lo = _r5_stat(all_arms, arm)
        if fig is not None and fig >= G07_2_RECALL_AT_5_BAR and lo is not None and lo >= G07_2_RECALL_AT_5_CI_LO_BAR:
            rescues = True
        d_lo = _delta_r5_lo(f'{arm}_minus_{BASELINE_ARM}')
        if d_lo is not None and d_lo > 0.0:
            beats = True

    if rescues:
        v_rescue = 'rescues_g07_2_bar'
    elif beats:
        v_rescue = 'beats_mv104_below_g07_2_bar'
    else:
        v_rescue = 'no_gain_over_mv104'

    # Axis 2: g07_2_two_layer_vs_rerank_only_verdict
    tl_vs_rr = _delta_r5_lo('two_layer_evprior_2m_oof_minus_evprior_rerank_2m_qwen')
    if tl_vs_rr is not None and tl_vs_rr > 0.0:
        v_tl = 'two_layer_beats_rerank_only'
    else:
        v_tl = 'rerank_only_matches_or_beats_two_layer'

    # Axis 3: g07_2_b2_slice_bar_verdict
    b2_clears = any(
        (fig := _r5_stat(b2_arms, arm)[0]) is not None and fig >= G07_2_RECALL_AT_5_BAR
        for arm in RESCUE_ARMS
    )
    v_b2 = 'b2_slice_clears_g07_2_bar' if b2_clears else 'b2_slice_below_g07_2_bar'

    return {
        'g07_2_rescue_bar_verdict': v_rescue,
        'g07_2_two_layer_vs_rerank_only_verdict': v_tl,
        'g07_2_b2_slice_bar_verdict': v_b2,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2c: Evaluate all 7 arms (baseline + 3 rerankers + 3 OOF two-layer fusions) and emit verdicts."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest = mtm._load_json(out / 'candidates_manifest.json', 'mv110/candidates_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: candidates_manifest.json freeze_sha256 mismatch')

    (
        eval_rows,
        all_docs,
        _,
        queries_raw,
        per_query_fast,
        _,
        parity_report,
    ) = _reconstruct_mv104_queries_and_evprior(
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
    )
    if list(manifest.get('all_docs') or []) != all_docs:
        raise SystemExit('refused: all_docs mismatch between candidates_manifest.json and mv84')

    queries = manifest['queries']
    if len(queries) != len(queries_raw):
        raise SystemExit('refused: query count mismatch between candidates_manifest.json and mv104')

    # Load ok journals for both model arms (fail-closed on missing items)
    journals: dict[str, dict[str, dict]] = {}
    for arm in MODEL_ARMS:
        journals[arm] = mv96._load_ok_journal(out / f'rerank_{arm}.jsonl', f'mv110/rerank_{arm}.jsonl')
        for q in queries:
            if q['query_id'] not in journals[arm]:
                raise SystemExit(f'refused: missing ok rerank journal entry for {arm} on {q["query_id"]}')

    n_q = len(queries)
    metric_keys = (
        'recall_at_5',
        'hit_at_5',
        'recall_at_1',
        'recall_at_20',
        'mrr',
        'ndcg_at_5',
        'same_section_hit_share',
    )
    arm_metrics: dict[str, dict[str, np.ndarray]] = {
        arm: {mk: np.zeros(n_q, dtype=np.float64) for mk in metric_keys}
        for arm in ALL_ARMS
    }

    # Prepare two-layer OOF feature matrices over the top-K candidates per query
    X_q4_list: list[np.ndarray] = []
    X_q38_list: list[np.ndarray] = []
    X_2m_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    q_folds: list[int] = []
    tails_per_query: list[list[int]] = []
    top_eis_per_query: list[list[int]] = []
    s1_map_per_query: list[dict[int, float]] = []

    for q_idx, (q, fscores) in enumerate(zip(queries, per_query_fast)):
        cand_idxs = q['candidate_eval_idxs']
        pos_set = set(q['pos_eval_idxs'])
        q_doc_sec = (q['doc'], q['section'])

        ev_scores = fscores['hybrid_bge_bm25_evprior_oof']
        ev_ranked = mv104._order_candidates(ev_scores, cand_idxs)
        ev_by_ei = {int(ei): float(sc) for ei, sc in zip(cand_idxs, ev_scores)}

        ms_base = _per_query_metrics_k20(ev_ranked, pos_set, q_doc_sec, eval_rows)
        for mk, val in ms_base.items():
            arm_metrics[BASELINE_ARM][mk][q_idx] = val

        top_cands = q['rerank_candidates']
        top_eis = [int(c['eval_idx']) for c in top_cands]
        top_set = set(top_eis)
        tail = [ei for ei in ev_ranked if ei not in top_set]
        tails_per_query.append(tail)
        top_eis_per_query.append(top_eis)
        s1_map_per_query.append(ev_by_ei)

        p4 = journals['qwen4_35b'][q['query_id']]
        p38 = journals['qwen38_27b'][q['query_id']]
        r_q4 = _rank_single_model_candidates(top_cands, p4)
        r_q38 = _rank_single_model_candidates(top_cands, p38)
        r_2m = _rank_borda_2m(r_q4, r_q38, ev_by_ei)

        for r_arm, top_order in (
            ('evprior_rerank_qwen4_35b', r_q4),
            ('evprior_rerank_qwen38_27b', r_q38),
            ('evprior_rerank_2m_qwen', r_2m),
        ):
            ms = _per_query_metrics_k20(top_order + tail, pos_set, q_doc_sec, eval_rows)
            for mk, val in ms.items():
                arm_metrics[r_arm][mk][q_idx] = val

        rank_q4_map = {ei: r for r, ei in enumerate(r_q4, start=1)}
        rank_q38_map = {ei: r for r, ei in enumerate(r_q38, start=1)}
        sc_q4_map = {
            int(c['eval_idx']): float(p4['support_scores'][str(i)]) / 10.0
            for i, c in enumerate(top_cands, start=1)
        }
        sc_q38_map = {
            int(c['eval_idx']): float(p38['support_scores'][str(i)]) / 10.0
            for i, c in enumerate(top_cands, start=1)
        }

        s1_col = np.asarray([ev_by_ei[ei] for ei in top_eis], dtype=np.float64)
        rr_q4_col = np.asarray([1.0 / float(rank_q4_map[ei]) for ei in top_eis], dtype=np.float64)
        ns_q4_col = np.asarray([sc_q4_map[ei] for ei in top_eis], dtype=np.float64)
        rr_q38_col = np.asarray([1.0 / float(rank_q38_map[ei]) for ei in top_eis], dtype=np.float64)
        ns_q38_col = np.asarray([sc_q38_map[ei] for ei in top_eis], dtype=np.float64)

        X_q4_list.append(np.column_stack([s1_col, rr_q4_col, ns_q4_col]))
        X_q38_list.append(np.column_stack([s1_col, rr_q38_col, ns_q38_col]))
        X_2m_list.append(np.column_stack([s1_col, rr_q4_col, ns_q4_col, rr_q38_col, ns_q38_col]))
        y_list.append(np.asarray([1.0 if ei in pos_set else 0.0 for ei in top_eis], dtype=np.float64))
        q_folds.append(int(q['fold']))

    # Fit 3 strictly doc-held-out 5-fold L2-logistic two-layer fusion arms
    two_layer_fold_info: dict[str, dict] = {}
    for tl_arm, X_list in (
        ('two_layer_evprior_qwen4_oof', X_q4_list),
        ('two_layer_evprior_qwen38_oof', X_q38_list),
        ('two_layer_evprior_2m_oof', X_2m_list),
    ):
        probs_per_q, f_info = _fit_two_layer_oof(X_list, y_list, q_folds, arm_name=tl_arm, n_folds=N_FOLDS)
        two_layer_fold_info[tl_arm] = f_info
        for q_idx, (q, probs) in enumerate(zip(queries, probs_per_q)):
            top_eis = top_eis_per_query[q_idx]
            ev_by_ei = s1_map_per_query[q_idx]
            order = sorted(
                range(len(top_eis)),
                key=lambda i: (-float(probs[i]), -float(ev_by_ei[top_eis[i]]), int(top_eis[i])),
            )
            top_ranked = [top_eis[i] for i in order]
            ms = _per_query_metrics_k20(
                top_ranked + tails_per_query[q_idx],
                set(q['pos_eval_idxs']),
                (q['doc'], q['section']),
                eval_rows,
            )
            for mk, val in ms.items():
                arm_metrics[tl_arm][mk][q_idx] = val

    q_docs = [q['doc'] for q in queries]
    all_idx = list(range(n_q))
    b2_idx = [i for i, q in enumerate(queries) if q['in_mv94_b2_slice']]

    slices_res = {
        'all_eligible': _eval_slice(
            all_idx, q_docs, all_docs, arm_metrics, draws=bootstrap_draws, seed=BOOT_SEED,
        ),
        'mv94_b2_74_slice': _eval_slice(
            b2_idx, q_docs, all_docs, arm_metrics, draws=bootstrap_draws, seed=BOOT_SEED + 1000,
        ),
    }
    verdicts = evaluate_verdicts(slices_res)

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'strategic_decision': STRATEGIC_DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g07_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': ver['freeze_sha256'],
        'bootstrap_draws': bootstrap_draws,
        'mv104_parity': parity_report,
        'two_layer_oof_fold_info': two_layer_fold_info,
        'slices': slices_res,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f'{ROW}: D-112 G-07.2 Two-Layer Evprior Support Retrieval Rescue')
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv90-results', type=Path, default=MV90_RESULTS_PATH)
        p.add_argument('--mv92-dir', type=Path, default=MV92_DIR)
        p.add_argument('--mv94-dir', type=Path, default=MV94_DIR)
        p.add_argument('--mv104-dir', type=Path, default=MV104_DIR)
        p.add_argument('--record', type=Path, default=RECORD)

    p_frz = sub.add_parser('freeze')
    _add_common(p_frz)

    p_vf = sub.add_parser('verify-freeze')
    _add_common(p_vf)
    p_vf.add_argument('--allow-step2-outputs', action='store_true')

    p_bc = sub.add_parser('build-candidates')
    _add_common(p_bc)

    p_ver = sub.add_parser('verify')
    _add_common(p_ver)
    p_ver.add_argument('--model-arm', required=True, choices=list(MODEL_ARMS))
    p_ver.add_argument('--base-url', type=str, default=None)
    p_ver.add_argument('--model', type=str, default=None)

    p_ev = sub.add_parser('evaluate')
    _add_common(p_ev)
    p_ev.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    if args.cmd == 'freeze':
        obj = freeze(
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
            mv104_dir=args.mv104_dir,
            out=args.out,
            record_path=args.record,
        )
        print(json.dumps({'ok': True, 'row': obj['row'], 'gate': obj['gate']}, indent=2))
    elif args.cmd == 'verify-freeze':
        obj = verify_freeze(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
            mv104_dir=args.mv104_dir,
            record_path=args.record,
            allow_step2_outputs=bool(args.allow_step2_outputs),
        )
        out_summary = {k: v for k, v in obj.items() if k != 'freeze'}
        print(json.dumps(out_summary, indent=2))
    elif args.cmd == 'build-candidates':
        man = build_candidates(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
            mv104_dir=args.mv104_dir,
            record_path=args.record,
        )
        print(json.dumps({
            'ok': True,
            'n_all_eligible': man['n_all_eligible'],
            'n_mv94_b2_slice': man['n_mv94_b2_slice'],
            'mv104_parity_max_abs_diff': man['mv104_parity']['max_abs_diff'],
        }, indent=2))
    elif args.cmd == 'verify':
        s = verify(
            model_arm=args.model_arm,
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
            mv104_dir=args.mv104_dir,
            record_path=args.record,
            base_url=args.base_url,
            model=args.model,
        )
        print(json.dumps(s, indent=2))
    elif args.cmd == 'evaluate':
        res = evaluate(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
            mv104_dir=args.mv104_dir,
            record_path=args.record,
            bootstrap_draws=args.bootstrap_draws,
        )
        print(json.dumps({'ok': True, 'verdicts': res['verdicts']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
