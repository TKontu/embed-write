"""MV-104: D-112 G-07.2 Within-Document Supporting-Passage Retrieval & Cross-Paragraph Support Verification.

Tests two cleanly separated questions in one 100% offline/local Step 2 run ($0.00 USD cloud spend, under ``gq``
with card-agnostic placement-safe D-089 conditional unload, private ``test_half`` completely untouched):

1. **Part A — G-07.2 Position-Blind Within-Document Masked-Evidence Retrieval (Recall@5 >= 0.80 proposed bar):**
   Constructs ALL eligible grounded claim+evidence paragraphs across the 24 non-MV-33 discovery docs (5 verbatim
   folds, 327 sections, 6,037 aligned eval sentences) using MV-94's exact ``_build_part_b_items`` eligibility
   rule, tags the exact 74-pair MV-94 ``B2`` subset, masks out the local support sentences ``S_pos(q)`` as
   ground-truth targets in the strictly position-blind within-document candidate pool ``C(q)``, and evaluates
   6 fast retrievers (``bm25_lexical``, ``bge_m3_raw``, ``bge_m3_doc_centred``, ``mv84_oof_hidden``,
   ``hybrid_bge_bm25_rrf``, ``hybrid_bge_bm25_evprior_oof``) plus 3 slow-layer local-LLM top-15 listwise
   rerankers (``rerank_qwen4_35b``, ``rerank_qwen38_27b``, ``rerank_2m_qwen``).
2. **Part B — G-07.2 -> G-07.3 Cross-Paragraph Support Verification (374 B1 C5_high_conf + 74 B2 Ablated):**
   Loads the exact 374 ``B1`` (``unperturbed_c5_high_conf``) and 74 ``B2`` (``ablated``, hard negative control)
   paragraphs from ``mv94-r313/funnel_manifest.json``, retrieves top-5 strictly cross-paragraph candidates from
   elsewhere in the same document using ``hybrid_bge_bm25_rrf`` (strictly excluding ``target_para_idx`` and,
   for ``B2``, both remaining sentences and deleted local support ``S_pos``), and queries ``qwen4-35b-a3b-iq4``
   and ``qwen3.8-27b-hq`` for decoupled cross-paragraph support verdicts.

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-091, D-102, D-108, D-110,
D-112, D-115, I9) — NOT a G-07 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator
judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 14 pinned upstream
files as raw bytes. They NEVER parse any upstream JSON/JSONL/NPZ file, NEVER call ``numpy.load``, run 0 GPU
fits, and send 0 LLM requests ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv104-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-07 passes::

    python -m experiments.d112_g07_support_retrieval_and_cross_para freeze --out /work/embed-write/output/moves/mv104-r313
    python -m experiments.d112_g07_support_retrieval_and_cross_para verify-freeze --out /work/embed-write/output/moves/mv104-r313
    python -m experiments.d112_g07_support_retrieval_and_cross_para build-candidates --out /work/embed-write/output/moves/mv104-r313
    python -m experiments.d112_g07_support_retrieval_and_cross_para verify --model-arm qwen4_35b --out /work/embed-write/output/moves/mv104-r313
    python -m experiments.d112_g07_support_retrieval_and_cross_para verify --model-arm qwen38_27b --out /work/embed-write/output/moves/mv104-r313
    python -m experiments.d112_g07_support_retrieval_and_cross_para evaluate --out /work/embed-write/output/moves/mv104-r313
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import re
import time

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g03_embedding_discovery as mv92
from experiments import d112_mv97_funnel_and_local_grounding as mv100
from experiments import d112_placement_discovery as pd
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-104'
GATE = 'd112_g07_support_retrieval_and_cross_para'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g07-support-retrieval-and-cross-para-v1'

MV84_DIR = slow.MV84_DIR
MV90_RESULTS_PATH = slow.MV90_RESULTS_PATH
MV92_DIR = mv92.OUT
MV94_DIR = slow.OUT
OUT = Path('/work/embed-write/output/moves/mv104-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODEL_ARMS = ('qwen4_35b', 'qwen38_27b')
MODEL_ARM_SPECS: dict[str, dict[str, str | int]] = {
    'qwen4_35b': {
        'claim': 'llm=qwen4-35b-a3b-iq4',
        'default_alias': 'c0.qwen4-35b-a3b-iq4',
        'estimate': '90m',
        'max_tokens': 16384,
    },
    'qwen38_27b': {
        'claim': 'llm=qwen3.8-27b-hq',
        'default_alias': 'c0.qwen3.8-27b-hq',
        'estimate': '120m',
        'max_tokens': 8192,
    },
}

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'candidates_manifest.json',
    'part_a_qwen4_35b.jsonl',
    'part_b_qwen4_35b.jsonl',
    'verify_summary_qwen4_35b.json',
    'part_a_qwen38_27b.jsonl',
    'part_b_qwen38_27b.jsonl',
    'verify_summary_qwen38_27b.json',
    'results.json',
)

MV84_PINNED_FILES = (
    'freeze.json',
    'plan.json',
    'config.json',
    'predictions.npz',
    'predictions.json',
    'sections_compat.jsonl',
    'table_compat.jsonl',
)
MV92_PINNED_FILES = (
    'freeze.json',
    'results.json',
    'vectors.npz',
)
MV94_PINNED_FILES = (
    'freeze.json',
    'funnel_manifest.json',
    'results.json',
)

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': {
        'freeze.json': '28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c',
        'plan.json': 'b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a',
        'config.json': '27c0e3a97f0ab38743c525c48288234ffe20c02991283811de14f12e7bc73527',
        'predictions.npz': '8e46967b07c0579a0cb784d96580d5031198f071f71908078f6e5619b3689fd8',
        'predictions.json': '4c32597c8e73f946a4712ad0cdf04e9057c67b3a8a9cd8a8fa6541f7360b8bb0',
        'sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
        'table_compat.jsonl': 'cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566',
    },
    'mv90': {
        'results.json': '78e11937dfb0060e7e8903ff8edd998c75f808dd10fae651c1693df260292e03',
    },
    'mv92': {
        'freeze.json': '538b1127376c73252c0cc55e35f81dc2fc342ead901c6a03c1ef3baccb72dbb5',
        'results.json': '65afe839826c3b444cc15d340338557c9abe9b3c9f4d45634b36b936da7b8db2',
        'vectors.npz': '9a4e1dab2a16a8c8c3fce0468b4f9813cbff7555633621a66a508901007f7939',
    },
    'mv94': {
        'freeze.json': '7e2147df42fcb8ffa5006969a6decdc47b8d79a364dd542bce95c544eba22533',
        'funnel_manifest.json': '94953bc0336696171cd32b240e5ac043a473278147b631063b4ed23d5af413a9',
        'results.json': '065673e9f44a640e3c2185a37ac01aaf6119bede39d1c015c16f878abf2d185c',
    },
}

TEMPERATURE = slow.TEMPERATURE  # 0.0
MAX_TOKENS_BY_ARM: dict[str, int] = {
    arm: int(spec['max_tokens']) for arm, spec in MODEL_ARM_SPECS.items()
}
PROMPT_MAX_CHARS = slow.PROMPT_MAX_CHARS  # 32000
MAX_ATTEMPTS = slow.MAX_ATTEMPTS  # 3
HTTP_TIMEOUT = slow.HTTP_TIMEOUT  # 600.0

N_FOLDS = slow.N_FOLDS  # 5
BOOTSTRAP_DRAWS = 2000
BOOT_SEED_A = 104100
BOOT_SEED_B = 104200
PART_B_SHUFFLE_SEED = 104201

K_RERANK = 15
K_CROSS = 5
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75

LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
STD_ATOL = rescue.STD_ATOL

G07_2_RECALL_AT_5_BAR = 0.80
CROSS_PARA_ENSEMBLE_SCORE_BAR = 6.0
CROSS_PARA_SCORE_GATED_MAX_SCORE = 4.0
CROSS_PARA_RESCUE_MAX_FLAGS_PER_DOC = 5.0
CROSS_PARA_RESCUE_MAX_B2_FALSE_RESCUE = 0.35
CROSS_PARA_REDUCE_MAX_FLAGS_PER_DOC = 10.0
CROSS_PARA_REDUCE_MAX_B2_FALSE_RESCUE = 0.50

FAST_RETRIEVERS = (
    'bm25_lexical',
    'bge_m3_raw',
    'bge_m3_doc_centred',
    'mv84_oof_hidden',
    'hybrid_bge_bm25_rrf',
    'hybrid_bge_bm25_evprior_oof',
)
SLOW_RERANKERS = (
    'rerank_qwen4_35b',
    'rerank_qwen38_27b',
    'rerank_2m_qwen',
)
CROSS_PARA_ARMS = (
    'cross_para_qwen4_35b',
    'cross_para_qwen38_27b',
    'cross_para_2m_qwen',
)
PART_B_CROSS_REASON_CODES = (
    'no_substantive_claim',
    'supported_cross_paragraph',
    'partial_cross_support',
    'unsupported_even_with_context',
)

PART_A_RERANK_SYSTEM_PROMPT = (
    'You are an academic writing editor identifying which candidate sentences from the same document '
    'provide direct evidentiary support (such as a citation, quantitative result, concrete measurement, '
    'or explicit empirical finding) for the claims in a target paragraph.\n'
    'You will be given <<<CLAIM_PARAGRAPH>>> and numbered candidate sentences [1]..[K] in shuffled order. '
    'Score every candidate 1..K from 0 to 10 on direct evidentiary support for the claim paragraph '
    '(0 = unrelated or no evidentiary support; 5 = partial/indirect support; 10 = direct, explicit supporting '
    'evidence for the claim), and list up to 5 distinct candidate IDs in descending order of support.\n'
    'Respond with ONLY a valid JSON object matching this exact schema:\n'
    '{"ranked_ids": [<up to 5 distinct ints in 1..K>], "support_scores": {"1": <int 0..10>, ..., "<K>": <int 0..10>}}'
)

PART_A_RERANK_USER_TEMPLATE = (
    '<<<CLAIM_PARAGRAPH>>>\n{claim_paragraph}\n<<</CLAIM_PARAGRAPH>>>\n\n'
    'Candidate sentences from the same document:\n{candidates_block}\n\n'
    'Return ONLY the JSON object with keys "ranked_ids" and "support_scores" covering all IDs 1..{k}.'
)

PART_B_CROSS_SYSTEM_PROMPT = (
    'You are an academic writing editor verifying whether an empirical, quantitative, or causal claim in a '
    'target paragraph is supported by passages retrieved from elsewhere in the same document.\n'
    'You will be given <<<TARGET_PARAGRAPH>>> and <<<RETRIEVED_DOCUMENT_PASSAGES>>> (numbered [1]..[K]). '
    'Judge strictly from these texts:\n'
    '1. "makes_substantive_claim": boolean — whether the target paragraph makes an empirical finding, '
    'quantitative, mechanistic, or causal claim.\n'
    '2. "cross_para_supported": boolean — whether at least one retrieved passage provides direct supporting '
    'evidence (citation, measurement, data, or empirical result) for that claim.\n'
    '3. "best_support_score": integer 0..10 — strength of the best retrieved supporting passage (0 = none, '
    '5 = partial/indirect, 10 = direct explicit support).\n'
    '4. "supporting_candidate_ids": list of distinct integers in 1..K naming the passages that support the claim '
    '(empty list [] if none).\n'
    '5. "unsupported": boolean — whether the target paragraph remains an unsupported substantive claim even '
    'given the retrieved passages.\n'
    '6. "reason_code": one of ' + ', '.join(PART_B_CROSS_REASON_CODES) + '.\n'
    'Respond with ONLY a valid JSON object matching this exact schema:\n'
    '{"makes_substantive_claim": <boolean>, "cross_para_supported": <boolean>, '
    '"best_support_score": <int 0..10>, "supporting_candidate_ids": [<ints in 1..K>], '
    '"unsupported": <boolean>, "reason_code": <string>}'
)

PART_B_CROSS_USER_TEMPLATE = (
    '<<<TARGET_PARAGRAPH>>>\n{target_paragraph}\n<<</TARGET_PARAGRAPH>>>\n\n'
    '<<<RETRIEVED_DOCUMENT_PASSAGES>>>\n{passages_block}\n<<</RETRIEVED_DOCUMENT_PASSAGES>>>\n\n'
    'Return ONLY the JSON object with keys "makes_substantive_claim", "cross_para_supported", '
    '"best_support_score", "supporting_candidate_ids", "unsupported", and "reason_code".'
)


def _part_a_json_schema(k: int) -> dict:
    score_props = {str(i): {'type': 'integer', 'minimum': 0, 'maximum': 10} for i in range(1, k + 1)}
    return {
        'name': 'mv104_part_a_support_rerank',
        'strict': True,
        'schema': {
            'type': 'object',
            'properties': {
                'ranked_ids': {
                    'type': 'array',
                    'items': {'type': 'integer', 'minimum': 1, 'maximum': k},
                    'maxItems': 5,
                },
                'support_scores': {
                    'type': 'object',
                    'properties': score_props,
                    'required': [str(i) for i in range(1, k + 1)],
                    'additionalProperties': False,
                },
            },
            'required': ['ranked_ids', 'support_scores'],
            'additionalProperties': False,
        },
    }


def _part_b_json_schema(k: int) -> dict:
    return {
        'name': 'mv104_part_b_cross_para_support',
        'strict': True,
        'schema': {
            'type': 'object',
            'properties': {
                'makes_substantive_claim': {'type': 'boolean'},
                'cross_para_supported': {'type': 'boolean'},
                'best_support_score': {'type': 'integer', 'minimum': 0, 'maximum': 10},
                'supporting_candidate_ids': {
                    'type': 'array',
                    'items': {'type': 'integer', 'minimum': 1, 'maximum': k},
                },
                'unsupported': {'type': 'boolean'},
                'reason_code': {'type': 'string', 'enum': list(PART_B_CROSS_REASON_CODES)},
            },
            'required': [
                'makes_substantive_claim',
                'cross_para_supported',
                'best_support_score',
                'supporting_candidate_ids',
                'unsupported',
                'reason_code',
            ],
            'additionalProperties': False,
        },
    }


DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-07.2 within-document supporting-passage retrieval '
    '(Recall@5 >= 0.80 proposed bar) & G-07.2 -> G-07.3 cross-paragraph support verification discovery '
    '(Round 207, D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-091, D-102, D-108, D-110, D-112, '
    'D-115, I9) on D-023-audited MV-84 (6,037 eval sentences / 24 docs / 327 sections / 5 verbatim folds), '
    'MV-90 cutoffs, MV-92 vectors, and MV-94 Part B items (374 B1 C5_high_conf + 74 B2 ablated controls = '
    '448 items; private test_half completely untouched; $0.00 USD cloud spend). NOT a G-07 pass and NOT '
    'MV-46 final operator-edited scheme; carries zero expert/operator judgment; decides nothing for MV-33, '
    'MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-104 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_llm_leases_and_d089_unloads': (
        'Step 2 verify for qwen4_35b and qwen38_27b must run under gq -c llm=<model> using $GQ_MODEL '
        'and execute placement-safe card-agnostic D-089 conditional unload on exit.'
    ),
}

VERDICT_RULES = {
    'g07_2_retrieval_bar_verdict': {
        'target': 'Part A all_eligible recall_at_5 across 6 fast retrievers and 3 slow LLM top-15 rerankers',
        'fast_retrieval_clears_g07_2_bar': 'any of the 6 fast retrievers achieves recall_at_5 >= 0.80',
        'llm_rerank_clears_g07_2_bar': (
            'otherwise, if any of the 3 slow LLM rerankers achieves recall_at_5 >= 0.80 AND '
            'delta_recall_at_5 vs hybrid_bge_bm25_rrf has ci_lo > 0.0'
        ),
        'rerank_improves_below_g07_2_bar': (
            'otherwise, if any of the 3 slow LLM rerankers achieves delta_recall_at_5 vs '
            'hybrid_bge_bm25_rrf with ci_lo > 0.0'
        ),
        'retrieval_below_g07_2_bar': 'otherwise',
    },
    'g07_2_retriever_comparison_verdict': {
        'target': 'Part A all_eligible paired recall_at_5 comparisons across fast retrievers',
        'hybrid_beats_bge_and_bm25': (
            'hybrid_bge_bm25_rrf beats BOTH bge_m3_doc_centred (ci_lo > 0.0) AND bm25_lexical (ci_lo > 0.0)'
        ),
        'bge_beats_bm25_and_mv84': (
            'otherwise, if bge_m3_doc_centred OR bge_m3_raw beats BOTH bm25_lexical (ci_lo > 0.0) '
            'AND mv84_oof_hidden (ci_lo > 0.0)'
        ),
        'bm25_or_mv84_competitive_or_mixed': 'otherwise',
    },
    'cross_para_support_rescue_verdict': {
        'target': 'Part B cross-paragraph support arms {cross_para_qwen4_35b, cross_para_qwen38_27b, cross_para_2m_qwen} (same-arm gating)',
        'cross_para_rescues_c5_with_specificity': (
            'any single arm achieves b1_unsupported_flags_per_doc <= 5.0 AND '
            'b2_ablated_false_rescue_rate <= 0.35 AND delta_supported_rate.ci_lo > 0.0'
        ),
        'cross_para_reduces_c5_below_10_ff': (
            'otherwise, if any single arm achieves b1_unsupported_flags_per_doc <= 10.0 AND '
            'b2_ablated_false_rescue_rate <= 0.50'
        ),
        'cross_para_unrescued_or_nonspecific': 'otherwise',
    },
}

_extract_json_object = slow._extract_json_object
_TOKEN_RE = re.compile(r'[a-z0-9]+')


# --- Helpers & Placement-Safe Card-Agnostic D-089 Unload ----------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mv100.__file__).name: mtm._sha256_file(mv100.__file__),
        Path(mv96.__file__).name: mtm._sha256_file(mv96.__file__),
        Path(mv92.__file__).name: mtm._sha256_file(mv92.__file__),
        **slow._code_hashes(),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'part_a_boot': BOOT_SEED_A,
        'part_a_rerank_shuffle_base': BOOT_SEED_A,
        'part_b_boot': BOOT_SEED_B,
        'part_b_query_shuffle': PART_B_SHUFFLE_SEED,
    }


def _finite_float(val: object) -> float | None:
    if isinstance(val, bool):
        return None
    if not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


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
    note = f'embed-write MV-104 {arm} unload'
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-104 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'build_candidates': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-104 build-candidates" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} build-candidates '
            f'--out {out}{rec_flag}'
        ),
    }
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'verify_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["estimate"]} '
            f'-n "embed-write MV-104 Step 2 verify {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_{arm}'] = build_d089_unload_command(arm, out=out)
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-104 evaluate" -- '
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
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 14 pinned upstream files strictly by raw-byte SHA-256 (0 JSON/JSONL/NPZ reads, 0 np.load)."""
    mv84_dir = Path(mv84_dir)
    mv90_results_path = Path(mv90_results_path)
    mv92_dir = Path(mv92_dir)
    mv94_dir = Path(mv94_dir)

    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', mv84_dir, MV84_PINNED_FILES),
        ('mv90', mv90_results_path.parent, (mv90_results_path.name,)),
        ('mv92', mv92_dir, MV92_PINNED_FILES),
        ('mv94', mv94_dir, MV94_PINNED_FILES),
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
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 14 upstream files as raw bytes ONLY and writes strictly freeze.json."""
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
            'part_a_rerank_system': PART_A_RERANK_SYSTEM_PROMPT,
            'part_a_rerank_user_template': PART_A_RERANK_USER_TEMPLATE,
            'part_a_rerank_json_schema_k15': _part_a_json_schema(K_RERANK),
            'part_b_cross_system': PART_B_CROSS_SYSTEM_PROMPT,
            'part_b_cross_user_template': PART_B_CROSS_USER_TEMPLATE,
            'part_b_cross_json_schema_k5': _part_b_json_schema(K_CROSS),
            'part_b_cross_reason_codes': list(PART_B_CROSS_REASON_CODES),
        },
        'evaluation_spec': {
            'position_blind_invariant': (
                'NO retriever or reranker uses paragraph distance, sentence-index distance, or section-id match '
                'features; same_section_hit_share is recorded strictly as a read-only diagnostic.'
            ),
            'part_a': {
                'query_eligibility': (
                    'Exact MV-94 _build_part_b_items eligibility rule across all 24 non-MV-33 discovery docs: '
                    '>= 1 MV-84 high-conf unhedged finding/mechanism + >= 1 cites_source/quantified support '
                    'sentence S_pos(q) + 0 METHOD_ROLE sentences + >= 1 remaining sentence after removing S_pos(q).'
                ),
                'slices': ['all_eligible', 'mv94_b2_74_slice'],
                'candidate_pool': 'all eval sentences in doc(q) excluding remaining non-support sentences of q',
                'fast_retrievers': list(FAST_RETRIEVERS),
                'slow_rerankers': list(SLOW_RERANKERS),
                'bm25_params': {'k1': BM25_K1, 'b': BM25_B, 'tokenizer': '[a-z0-9]+ lowercase'},
                'rrf_k': RRF_K,
                'k_rerank': K_RERANK,
                'rerank_presentation_shuffle': 'random.Random(104100 + query_idx)',
                'evprior_oof_features': [
                    'within_query_z_bge_m3_doc_centred',
                    'within_query_z_bm25_lexical',
                    'p_cites_source',
                    'p_quantified',
                ],
                'logistic_lambda': LOGISTIC_LAMBDA,
                'logistic_gtol': LOGISTIC_GTOL,
                'g07_2_recall_at_5_bar': G07_2_RECALL_AT_5_BAR,
            },
            'part_b': {
                'source': 'verbatim mv94-r313/funnel_manifest.json (374 B1 C5_high_conf + 74 B2 ablated = 448 items)',
                'k_cross': K_CROSS,
                'stage1_retriever': 'hybrid_bge_bm25_rrf',
                'b1_exclusion': 'all sentences in target_para_idx of (doc, section)',
                'b2_ablated_exclusion': (
                    'BOTH remaining sentences of target_para_idx AND deleted local support sentences S_pos'
                ),
                'query_order_shuffle_seed': PART_B_SHUFFLE_SEED,
                'arms': list(CROSS_PARA_ARMS),
                'ensemble_2m_rule': (
                    'best_support_score = 0.5 * (score_qwen4 + score_qwen38); '
                    'cross_para_supported = (both cross_para_supported==true) OR (mean_best_support_score >= 6.0); '
                    'unsupported = (both unsupported==true) OR ((either unsupported==true) AND mean_best_support_score <= 4.0); '
                    'score_gated_unsupported = (mean_best_support_score <= 4.0)'
                ),
                'rescue_bars': {
                    'max_flags_per_doc_rescue': CROSS_PARA_RESCUE_MAX_FLAGS_PER_DOC,
                    'max_b2_false_rescue_rescue': CROSS_PARA_RESCUE_MAX_B2_FALSE_RESCUE,
                    'max_flags_per_doc_reduce': CROSS_PARA_REDUCE_MAX_FLAGS_PER_DOC,
                    'max_b2_false_rescue_reduce': CROSS_PARA_REDUCE_MAX_B2_FALSE_RESCUE,
                },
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
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-104 Step 1 freeze (raw-byte hashes ONLY, 0 upstream JSON/NPZ reads, 0 np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv104/freeze.json')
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
    req_groups = {'mv84', 'mv90', 'mv92', 'mv94'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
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


# --- Position-Blind Fast Retrievers (Pure CPU) --------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or '').lower())


def bm25_score_candidates(
    query_text: str,
    candidate_texts: list[str],
    *,
    k1: float = BM25_K1,
    b: float = BM25_B,
) -> np.ndarray:
    """Okapi BM25 fitted strictly within doc(q) over C(q)."""
    n_docs = len(candidate_texts)
    if n_docs == 0:
        return np.zeros(0, dtype=np.float64)
    q_tokens = _tokenize(query_text)
    if not q_tokens:
        return np.zeros(n_docs, dtype=np.float64)

    doc_tfs: list[Counter[str]] = []
    doc_lens = np.zeros(n_docs, dtype=np.float64)
    df: Counter[str] = Counter()
    for i, txt in enumerate(candidate_texts):
        toks = _tokenize(txt)
        doc_lens[i] = float(len(toks))
        tf = Counter(toks)
        doc_tfs.append(tf)
        for term in tf:
            df[term] += 1

    avgdl = float(np.mean(doc_lens))
    if avgdl <= 0.0:
        return np.zeros(n_docs, dtype=np.float64)

    q_unique = list(dict.fromkeys(q_tokens))
    scores = np.zeros(n_docs, dtype=np.float64)
    for term in q_unique:
        n_q = df.get(term, 0)
        if n_q == 0:
            continue
        idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
        for i, tf in enumerate(doc_tfs):
            f = tf.get(term, 0)
            if f == 0:
                continue
            denom = f + k1 * (1.0 - b + b * (doc_lens[i] / avgdl))
            scores[i] += idf * (f * (k1 + 1.0)) / denom
    return scores


def _safe_l2_unit(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n <= 1e-12:
        return np.zeros_like(v, dtype=np.float64)
    return v / n


def _safe_l2_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(np.isfinite(norms) & (norms > 1e-12), norms, 1.0)
    out = arr / safe
    out = np.where(np.isfinite(norms) & (norms > 1e-12), out, 0.0)
    return out


def _cosine_raw(vecs: np.ndarray, q_idxs: list[int], c_idxs: list[int]) -> np.ndarray:
    if not c_idxs:
        return np.zeros(0, dtype=np.float64)
    u_all = _safe_l2_rows(vecs)
    q_vec = _safe_l2_unit(np.mean(u_all[q_idxs], axis=0))
    return u_all[c_idxs] @ q_vec


def _cosine_doc_centred(doc_vecs: np.ndarray, q_local_idxs: list[int], c_local_idxs: list[int]) -> np.ndarray:
    if not c_local_idxs:
        return np.zeros(0, dtype=np.float64)
    centred = np.asarray(doc_vecs, dtype=np.float64) - np.mean(doc_vecs, axis=0, keepdims=True)
    u_all = _safe_l2_rows(centred)
    q_vec = _safe_l2_unit(np.mean(u_all[q_local_idxs], axis=0))
    return u_all[c_local_idxs] @ q_vec


def _ranks_desc(scores: np.ndarray, cand_eval_idxs: list[int]) -> np.ndarray:
    """1-based ranks in descending score order with deterministic tie-break by ascending cand_eval_idx."""
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), int(cand_eval_idxs[i])))
    ranks = np.empty(len(scores), dtype=np.float64)
    for r, idx in enumerate(order, start=1):
        ranks[idx] = float(r)
    return ranks


def _rrf_combine(
    bge_cent_scores: np.ndarray,
    bm25_scores: np.ndarray,
    cand_eval_idxs: list[int],
    *,
    rrf_k: int = RRF_K,
) -> np.ndarray:
    r_bge = _ranks_desc(bge_cent_scores, cand_eval_idxs)
    r_bm25 = _ranks_desc(bm25_scores, cand_eval_idxs)
    return (1.0 / (float(rrf_k) + r_bge)) + (1.0 / (float(rrf_k) + r_bm25))


def _zscore_within_query(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if len(x) == 0:
        return x
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=0))
    if not math.isfinite(sd) or sd <= STD_ATOL:
        return np.zeros_like(x, dtype=np.float64)
    return (x - mu) / sd


def _order_candidates(scores: np.ndarray, cand_eval_idxs: list[int]) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), int(cand_eval_idxs[i])))
    return [int(cand_eval_idxs[i]) for i in order]


# --- Prompt Formatters & Strict JSON Validators -------------------------------------------------------------------

def format_part_a_rerank_prompt(query: dict) -> str:
    cands = query['rerank_candidates']
    lines = [f'[{i}] {c["text"]}' for i, c in enumerate(cands, start=1)]
    prompt = PART_A_RERANK_USER_TEMPLATE.format(
        claim_paragraph=query['query_text'],
        candidates_block='\n'.join(lines),
        k=len(cands),
    )
    slow._assert_prompt_within_cap(PART_A_RERANK_SYSTEM_PROMPT, prompt, cap=PROMPT_MAX_CHARS)
    return prompt


def format_part_b_cross_para_prompt(item: dict) -> str:
    cands = item['retrieved_candidates']
    lines = [f'[{i}] {c["text"]}' for i, c in enumerate(cands, start=1)]
    prompt = PART_B_CROSS_USER_TEMPLATE.format(
        target_paragraph=item['target_paragraph_text'],
        passages_block='\n'.join(lines),
    )
    slow._assert_prompt_within_cap(PART_B_CROSS_SYSTEM_PROMPT, prompt, cap=PROMPT_MAX_CHARS)
    return prompt


def validate_part_a_rerank_response(obj: dict, k: int) -> dict | None:
    """Strictly validate Part A listwise rerank JSON response."""
    if not isinstance(obj, dict) or k < 1:
        return None
    ranked = obj.get('ranked_ids')
    scores = obj.get('support_scores')
    if not isinstance(ranked, list) or len(ranked) > 5:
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
    return {'ranked_ids': clean_ranked, 'support_scores': clean_scores}


def validate_part_b_cross_para_response(obj: dict, k: int) -> dict | None:
    """Strictly validate Part B cross-paragraph support JSON response."""
    if not isinstance(obj, dict) or k < 1:
        return None
    makes_claim = obj.get('makes_substantive_claim')
    supported = obj.get('cross_para_supported')
    score = obj.get('best_support_score')
    cand_ids = obj.get('supporting_candidate_ids')
    unsup = obj.get('unsupported')
    rc = obj.get('reason_code')
    if not (isinstance(makes_claim, bool) and isinstance(supported, bool) and isinstance(unsup, bool)):
        return None
    if not slow._is_strict_int(score) or score < 0 or score > 10:
        return None
    if not isinstance(cand_ids, list):
        return None
    clean_ids: list[int] = []
    seen: set[int] = set()
    for cid in cand_ids:
        if not slow._is_strict_int(cid) or cid < 1 or cid > k or cid in seen:
            return None
        seen.add(int(cid))
        clean_ids.append(int(cid))
    if not isinstance(rc, str) or rc not in PART_B_CROSS_REASON_CODES:
        return None
    return {
        'makes_substantive_claim': makes_claim,
        'cross_para_supported': supported,
        'best_support_score': int(score),
        'supporting_candidate_ids': clean_ids,
        'unsupported': unsup,
        'reason_code': rc,
    }


def _synthetic_smoke_items() -> list[tuple[str, dict]]:
    """2-item synthetic smoke batch (1 Part A rerank + 1 Part B cross-para) run before any live corpus prompt."""
    return [
        ('A', {
            'query_id': 'smoke_a_rerank',
            'query_text': 'Synthetic claim: the new alloy doubles tensile strength under cold cycling.',
            'rerank_candidates': [
                {'eval_idx': 0, 'text': 'Synthetic trial measurements showed 2.1x tensile strength (Doe 2023).'},
                {'eval_idx': 1, 'text': 'Synthetic background notes that alloys are widely studied.'},
            ],
        }),
        ('B', {
            'item_id': 'smoke_b_cross_para',
            'target_paragraph_text': 'Synthetic claim: the new alloy completely eliminates fracture under load.',
            'retrieved_candidates': [
                {'eval_idx': 0, 'text': 'Synthetic lab tests recorded zero fractures across 500 cycles (Doe 2023).'},
                {'eval_idx': 1, 'text': 'Synthetic methods section describes standard specimen preparation.'},
            ],
        }),
    ]


# --- Step 2 Data Alignment (ONLY called in build-candidates / evaluate) -------------------------------------------

def _load_aligned_eval_rows(mv84_dir: Path, mv92_dir: Path) -> tuple[list[dict], list[str], dict[str, int], np.ndarray, np.ndarray]:
    """Align mv84/{plan,sections_compat,table_compat,predictions.npz} and mv92/vectors.npz 1-to-1."""
    mv84_dir = Path(mv84_dir)
    mv92_dir = Path(mv92_dir)
    plan = mtm._load_json(mv84_dir / 'plan.json', 'mv84/plan.json')
    role_classes = pd._extract_role_classes(plan, 'mv84')
    mark_names = pd._extract_mark_names(plan, 'mv84')
    heads_marks = (plan.get('heads') or {}).get('marks') or {}
    mark_yes_idx: dict[str, int] = {}
    for m_name in mark_names:
        m_classes = (heads_marks.get(m_name) or {}).get('classes') or ['no', 'yes']
        mark_yes_idx[m_name] = list(m_classes).index('yes')

    table_rows: list[dict] = []
    used_secs: set[tuple[str, str]] = set()
    fold_of_doc: dict[str, int] = {}
    with (mv84_dir / 'table_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc, sec = str(row['doc']), str(row['section'])
            used_secs.add((doc, sec))
            fold_of_doc[doc] = int(row['fold'])
            table_rows.append(row)

    # Index sections_compat.jsonl in exact MV-84 global sentence order
    sec_meta_by_key: dict[tuple[str, str, int], tuple[int, int, int, str]] = {}
    global_idx = 0
    with (mv84_dir / 'sections_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc, sec = str(obj['doc']), str(obj['section'])
            if (doc, sec) not in used_secs:
                continue
            local_sent = 0
            for p_idx, para in enumerate(obj['paragraphs']):
                for in_p_idx, text in enumerate(para['frame']):
                    sec_meta_by_key[(doc, sec, local_sent)] = (global_idx, p_idx, in_p_idx, str(text))
                    local_sent += 1
                    global_idx += 1
    total_sec_sents = global_idx

    with np.load(mv84_dir / 'predictions.npz', allow_pickle=False) as npz:
        if 'shared__role' not in npz:
            raise SystemExit('refused: mv84/predictions.npz missing shared__role')
        p_role_all = np.asarray(npz['shared__role'], dtype=np.float64)
        if p_role_all.ndim != 3 or p_role_all.shape[1] != total_sec_sents or p_role_all.shape[2] != len(role_classes):
            raise SystemExit(
                f'refused: shared__role shape {p_role_all.shape} != (K, {total_sec_sents}, {len(role_classes)})'
            )
        if not np.all(np.isfinite(p_role_all)):
            raise SystemExit('refused: non-finite values in mv84/predictions.npz shared__role')
        mean_role = p_role_all.mean(axis=0)

        mean_marks: dict[str, np.ndarray] = {}
        for m_name in mark_names:
            k_name = f'shared__{m_name}'
            if k_name not in npz:
                raise SystemExit(f'refused: mv84/predictions.npz missing {k_name}')
            arr = np.asarray(npz[k_name], dtype=np.float64)
            if arr.ndim != 3 or arr.shape[1] != total_sec_sents:
                raise SystemExit(f'refused: {k_name} shape {arr.shape} mismatch with total_sec_sents={total_sec_sents}')
            if not np.all(np.isfinite(arr)):
                raise SystemExit(f'refused: non-finite values in {k_name}')
            mean_marks[m_name] = arr.mean(axis=0)[:, mark_yes_idx[m_name]]

    with np.load(mv92_dir / 'vectors.npz', allow_pickle=False) as vnpz:
        for req_k in ('bge_m3_indep', 'mv84_oof_hidden'):
            if req_k not in vnpz:
                raise SystemExit(f'refused: mv92/vectors.npz missing {req_k}')
        bge_mat = np.asarray(vnpz['bge_m3_indep'], dtype=np.float64)
        oof_mat = np.asarray(vnpz['mv84_oof_hidden'], dtype=np.float64)

    if len(table_rows) != bge_mat.shape[0] or len(table_rows) != oof_mat.shape[0]:
        raise SystemExit(
            f'refused: eval row count mismatch table={len(table_rows)} vs bge={bge_mat.shape[0]} vs oof={oof_mat.shape[0]}'
        )
    if not (np.all(np.isfinite(bge_mat)) and np.all(np.isfinite(oof_mat))):
        raise SystemExit('refused: non-finite values in mv92/vectors.npz')

    eval_rows: list[dict] = []
    for eval_idx, row in enumerate(table_rows):
        doc = str(row['doc'])
        sec = str(row['section'])
        sent = int(row['sentence'])
        key = (doc, sec, sent)
        if key not in sec_meta_by_key:
            raise SystemExit(f'refused: table_compat row {key} missing from sections_compat.jsonl')
        g_idx, p_idx, in_p_idx, text = sec_meta_by_key[key]
        r_vec = mean_role[g_idx]
        r_idx = int(np.argmax(r_vec))
        eval_rows.append({
            'eval_idx': eval_idx,
            'global_idx': g_idx,
            'doc': doc,
            'section': sec,
            'sent_idx': sent,
            'para_idx': int(p_idx),
            'in_para_idx': int(in_p_idx),
            'fold': int(row['fold']),
            'text': text,
            'mv84_role': role_classes[r_idx],
            'p_role_max': float(np.clip(np.max(r_vec), 0.0, 1.0)),
            'mv84_mark_probs': {m: float(np.clip(mean_marks[m][g_idx], 0.0, 1.0)) for m in mark_names},
        })

    all_docs = sorted(fold_of_doc)
    return eval_rows, all_docs, fold_of_doc, bge_mat, oof_mat


def _compute_part_a_fast_scores(
    eval_rows: list[dict],
    bge_mat: np.ndarray,
    oof_mat: np.ndarray,
    queries_raw: list[dict],
    *,
    n_folds: int = N_FOLDS,
) -> tuple[list[dict], dict[str, dict]]:
    """Compute all 6 position-blind fast retrievers for Part A queries (including 5-fold OOF L2-logistic)."""
    doc_to_eval_idxs: dict[str, list[int]] = {}
    for r in eval_rows:
        doc_to_eval_idxs.setdefault(r['doc'], []).append(int(r['eval_idx']))

    per_query_fast: list[dict] = []
    # Collect flattened feature rows for OOF L2-logistic
    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    fold_rows: list[int] = []
    q_slices: list[tuple[int, int]] = []

    for q in queries_raw:
        doc = q['doc']
        doc_idxs = doc_to_eval_idxs[doc]
        eval_to_local = {ei: li for li, ei in enumerate(doc_idxs)}
        doc_bge = bge_mat[doc_idxs]

        rem_idxs: list[int] = q['remaining_eval_idxs']
        pos_set = set(q['pos_eval_idxs'])
        cand_idxs: list[int] = q['candidate_eval_idxs']

        cand_texts = [eval_rows[i]['text'] for i in cand_idxs]
        s_bm25 = bm25_score_candidates(q['query_text'], cand_texts)
        s_bge_raw = _cosine_raw(bge_mat, rem_idxs, cand_idxs)
        s_bge_cent = _cosine_doc_centred(
            doc_bge,
            [eval_to_local[i] for i in rem_idxs],
            [eval_to_local[i] for i in cand_idxs],
        )
        s_oof_hid = _cosine_raw(oof_mat, rem_idxs, cand_idxs)
        s_rrf = _rrf_combine(s_bge_cent, s_bm25, cand_idxs, rrf_k=RRF_K)

        z_bge = _zscore_within_query(s_bge_cent)
        z_bm25 = _zscore_within_query(s_bm25)
        p_cites = np.asarray([eval_rows[i]['mv84_mark_probs']['cites_source'] for i in cand_idxs], dtype=np.float64)
        p_quant = np.asarray([eval_rows[i]['mv84_mark_probs']['quantified'] for i in cand_idxs], dtype=np.float64)
        feats = np.column_stack([z_bge, z_bm25, p_cites, p_quant])

        start = len(y_rows)
        X_rows.append(feats)
        for ci in cand_idxs:
            y_rows.append(1 if ci in pos_set else 0)
            fold_rows.append(int(q['fold']))
        q_slices.append((start, len(y_rows)))

        per_query_fast.append({
            'bm25_lexical': s_bm25,
            'bge_m3_raw': s_bge_raw,
            'bge_m3_doc_centred': s_bge_cent,
            'mv84_oof_hidden': s_oof_hid,
            'hybrid_bge_bm25_rrf': s_rrf,
        })

    # Strictly OOF 5-fold doc-held-out L2-logistic (lambda=1.0, gtol=1e-12)
    X_all = np.vstack(X_rows) if X_rows else np.zeros((0, 4), dtype=np.float64)
    y_all = np.asarray(y_rows, dtype=np.float64)
    f_all = np.asarray(fold_rows, dtype=np.int64)
    oof_probs = np.zeros(len(X_all), dtype=np.float64)
    fold_info: dict[str, dict] = {}
    lam_vec = np.full(4, float(LOGISTIC_LAMBDA), dtype=np.float64)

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
                f'refused: hybrid_bge_bm25_evprior_oof did not converge on fold {k} '
                f'(grad_norm={model["grad_norm"]})'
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

    for q_idx, (lo, hi) in enumerate(q_slices):
        per_query_fast[q_idx]['hybrid_bge_bm25_evprior_oof'] = oof_probs[lo:hi]

    return per_query_fast, fold_info


# --- Step 2a: build-candidates ------------------------------------------------------------------------------------

def build_candidates(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 2a: Build Part A position-blind masked-evidence retrieval queries & Part B cross-paragraph candidate pools."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    eval_rows, all_docs, fold_of_doc, bge_mat, oof_mat = _load_aligned_eval_rows(mv84_dir, mv92_dir)
    mv90_role_fold_taus = rescue.load_mv90_role_cutoffs(mv90_results_path, n_folds=N_FOLDS)
    manifest94 = mtm._load_json(Path(mv94_dir) / 'funnel_manifest.json', 'mv94/funnel_manifest.json')
    if list(manifest94.get('all_docs') or []) != all_docs:
        raise SystemExit('refused: all_docs mismatch vs mv94/funnel_manifest.json')

    # Exact MV-94 _build_part_b_items eligibility rule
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
    support_by_para: dict[tuple[str, str, int], list[int]] = {}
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

        support_by_para[p_key] = support_idxs
        rem_set = set(remaining_idxs)
        cand_idxs = [i for i in by_doc[doc] if i not in rem_set]
        if not cand_idxs or not support_set.issubset(set(cand_idxs)):
            raise SystemExit(f'refused: invalid Part A candidate pool for {p_key}')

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

    found_b2_keys = {
        (q['doc'], q['section'], int(q['para_idx']))
        for q in queries_raw
        if q['in_mv94_b2_slice']
    }
    if found_b2_keys != mv94_b2_keys:
        raise SystemExit(
            f'refused: mv94 B2 slice parity mismatch (found {len(found_b2_keys)} vs expected {len(mv94_b2_keys)})'
        )

    per_query_fast, evprior_fold_info = _compute_part_a_fast_scores(
        eval_rows, bge_mat, oof_mat, queries_raw, n_folds=N_FOLDS,
    )

    part_a_queries: list[dict] = []
    for q, fscores in zip(queries_raw, per_query_fast):
        cand_idxs = q['candidate_eval_idxs']
        rrf_scores = fscores['hybrid_bge_bm25_rrf']
        rrf_ranked = _order_candidates(rrf_scores, cand_idxs)
        rrf_score_by_ei = {int(ei): float(sc) for ei, sc in zip(cand_idxs, rrf_scores)}
        top_k_ei = rrf_ranked[:min(K_RERANK, len(rrf_ranked))]
        shuffled_ei = list(top_k_ei)
        random.Random(BOOT_SEED_A + int(q['query_idx'])).shuffle(shuffled_ei)

        rerank_cands = [
            {
                'eval_idx': int(ei),
                'doc': eval_rows[ei]['doc'],
                'section': eval_rows[ei]['section'],
                'para_idx': int(eval_rows[ei]['para_idx']),
                'rrf_score': float(rrf_score_by_ei[ei]),
                'text': eval_rows[ei]['text'],
            }
            for ei in shuffled_ei
        ]
        part_a_queries.append({
            **q,
            'stage1_top_k_eval_idxs': top_k_ei,
            'rerank_candidates': rerank_cands,
        })

    # Part B: verbatim MV-94 B1 (unperturbed_c5_high_conf) + B2 (ablated) items
    mv94_b1_items = list(manifest94['part_b']['b1_items'])
    if not mv94_b1_items or not mv94_b2_ablated_items:
        raise SystemExit('refused: mv94/funnel_manifest.json missing B1 or B2 ablated items')

    part_b_items: list[dict] = []
    for raw_item in mv94_b1_items + mv94_b2_ablated_items:
        doc = str(raw_item['doc'])
        sec = str(raw_item['section'])
        t_p = int(raw_item['target_para_idx'])
        cond = str(raw_item['condition'])
        p_key = (doc, sec, t_p)
        para_eval_idxs = list(by_para.get(p_key) or [])
        if not para_eval_idxs:
            raise SystemExit(f'refused: Part B item {raw_item["item_id"]} has no aligned eval_rows at {p_key}')

        if cond == 'ablated':
            s_pos = support_by_para.get(p_key) or []
            if not s_pos:
                raise SystemExit(f'refused: Part B B2 ablated item {raw_item["item_id"]} missing S_pos at {p_key}')
            s_pos_set = set(s_pos)
            rem_idxs = [i for i in para_eval_idxs if i not in s_pos_set]
            if not rem_idxs:
                raise SystemExit(f'refused: Part B B2 ablated item {raw_item["item_id"]} has empty remaining sentences')
            excluded_set = set(para_eval_idxs) | s_pos_set
        else:
            rem_idxs = list(para_eval_idxs)
            excluded_set = set(para_eval_idxs)

        doc_idxs = by_doc[doc]
        eval_to_local = {ei: li for li, ei in enumerate(doc_idxs)}
        cand_idxs = [i for i in doc_idxs if i not in excluded_set]
        if not cand_idxs:
            raise SystemExit(f'refused: Part B item {raw_item["item_id"]} has empty cross-paragraph candidate pool')

        target_text = ' '.join(raw_item['paragraphs'][t_p])
        cand_texts = [eval_rows[i]['text'] for i in cand_idxs]
        s_bm25 = bm25_score_candidates(target_text, cand_texts)
        s_bge_cent = _cosine_doc_centred(
            bge_mat[doc_idxs],
            [eval_to_local[i] for i in rem_idxs],
            [eval_to_local[i] for i in cand_idxs],
        )
        s_rrf = _rrf_combine(s_bge_cent, s_bm25, cand_idxs, rrf_k=RRF_K)
        top_cross = _order_candidates(s_rrf, cand_idxs)[:min(K_CROSS, len(cand_idxs))]
        rrf_by_ei = {int(ei): float(sc) for ei, sc in zip(cand_idxs, s_rrf)}

        part_b_items.append({
            'item_id': str(raw_item['item_id']),
            'subtask': str(raw_item['subtask']),
            'condition': cond,
            'doc': doc,
            'section': sec,
            'target_para_idx': t_p,
            'fold': int(fold_of_doc[doc]),
            'target_paragraph_text': target_text,
            'excluded_eval_idxs': sorted(excluded_set),
            'retrieved_candidates': [
                {
                    'eval_idx': int(ei),
                    'doc': eval_rows[ei]['doc'],
                    'section': eval_rows[ei]['section'],
                    'para_idx': int(eval_rows[ei]['para_idx']),
                    'rrf_score': float(rrf_by_ei[ei]),
                    'text': eval_rows[ei]['text'],
                }
                for ei in top_cross
            ],
        })

    query_order_b = [it['item_id'] for it in part_b_items]
    random.Random(PART_B_SHUFFLE_SEED).shuffle(query_order_b)

    manifest = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'n_eval_sentences': len(eval_rows),
        'part_a': {
            'n_all_eligible': len(part_a_queries),
            'n_mv94_b2_slice': sum(1 for q in part_a_queries if q['in_mv94_b2_slice']),
            'evprior_oof_fold_info': evprior_fold_info,
            'queries': part_a_queries,
        },
        'part_b': {
            'n_b1_items': len(mv94_b1_items),
            'n_b2_ablated_items': len(mv94_b2_ablated_items),
            'n_total_items': len(part_b_items),
            'query_order': query_order_b,
            'items': part_b_items,
        },
    }
    ood._atomic_json(out / 'candidates_manifest.json', manifest)
    return manifest


# --- Step 2b: Local LLM verifier per model arm (Part A top-15 rerank + Part B cross-para verification) -----------

def verify(
    model_arm: str,
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    base_url: str | None = None,
    model: str | None = None,
    allow_loopback_test: bool = False,
    backoff_base: float = 1.0,
) -> dict:
    """Step 2b: Query local LLM for Part A top-15 listwise reranking and Part B cross-paragraph support."""
    if model_arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model_arm {model_arm!r}; expected one of {list(MODEL_ARMS)}')
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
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

    manifest = mtm._load_json(out / 'candidates_manifest.json', 'mv104/candidates_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: candidates_manifest.json freeze_sha256 mismatch')

    pa_journal = out / f'part_a_{model_arm}.jsonl'
    pb_journal = out / f'part_b_{model_arm}.jsonl'

    def _done_ids(path: Path) -> set[str]:
        if not path.is_file():
            return set()
        return {row['item_id'] for row in ood._read_jsonl(path, path.name) if row.get('status') == 'ok'}

    done_a = _done_ids(pa_journal)
    done_b = _done_ids(pb_journal)

    a_queries = manifest['part_a']['queries']
    b_by_id = {it['item_id']: it for it in manifest['part_b']['items']}
    b_items = [b_by_id[iid] for iid in manifest['part_b']['query_order']]

    pending_a = [q for q in a_queries if q['query_id'] not in done_a]
    pending_b = [it for it in b_items if it['item_id'] not in done_b]
    skipped_resume = (len(a_queries) - len(pending_a)) + (len(b_items) - len(pending_b))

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

    def _query_one(part: str, item: dict) -> tuple[dict | None, dict]:
        if part == 'A':
            item_id = item['query_id']
            k = len(item['rerank_candidates'])
            sys_p = PART_A_RERANK_SYSTEM_PROMPT
            usr_p = format_part_a_rerank_prompt(item)
            schema = _part_a_json_schema(k)
        else:
            item_id = item['item_id']
            k = len(item['retrieved_candidates'])
            sys_p = PART_B_CROSS_SYSTEM_PROMPT
            usr_p = format_part_b_cross_para_prompt(item)
            schema = _part_b_json_schema(k)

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
            validated = (
                validate_part_a_rerank_response(obj, k)
                if part == 'A'
                else validate_part_b_cross_para_response(obj, k)
            ) if obj is not None else None
            if validated is not None:
                return validated, {
                    'item_id': item_id,
                    'part': part,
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
            'part': part,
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
    if pending_a or pending_b:
        for s_part, s_item in _synthetic_smoke_items():
            parsed, meta = _query_one(s_part, s_item)
            if parsed is None:
                smoke_ok = False
                raise SystemExit(
                    f'refused: synthetic smoke item {meta["item_id"]} failed for {model_arm} ({meta["error"]})'
                )

    with pa_journal.open('a', encoding='utf-8') as jfa:
        for q in pending_a:
            parsed, entry = _query_one('A', q)
            if parsed is not None:
                counters['items_ok'] += 1
            else:
                counters['items_failed'] += 1
            jfa.write(json.dumps(entry, ensure_ascii=False) + '\n')
            jfa.flush()

    with pb_journal.open('a', encoding='utf-8') as jfb:
        for it in pending_b:
            parsed, entry = _query_one('B', it)
            if parsed is not None:
                counters['items_ok'] += 1
            else:
                counters['items_failed'] += 1
            jfb.write(json.dumps(entry, ensure_ascii=False) + '\n')
            jfb.flush()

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


# --- Step 2c: Evaluate & Exhaustive Pre-Registered Verdicts -------------------------------------------------------

def _per_query_retrieval_metrics(
    ranked_eval_idxs: list[int],
    pos_set: set[int],
    query_doc_sec: tuple[str, str],
    eval_rows: list[dict],
) -> dict[str, float]:
    n_pos = len(pos_set)
    top1 = ranked_eval_idxs[:1]
    top5 = ranked_eval_idxs[:5]
    top15 = ranked_eval_idxs[:15]

    r1 = sum(1 for ei in top1 if ei in pos_set) / float(n_pos)
    r5 = sum(1 for ei in top5 if ei in pos_set) / float(n_pos)
    r15 = sum(1 for ei in top15 if ei in pos_set) / float(n_pos)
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
        'recall_at_15': r15,
        'mrr': mrr,
        'ndcg_at_5': ndcg5,
        'same_section_hit_share': same_sec_share,
    }


def _wmean_fn(arr: np.ndarray):
    def _fn(w: np.ndarray) -> float | None:
        tot = float(np.sum(w))
        return float(np.sum(w * arr)) / tot if tot > 0.0 else None
    return _fn


def _eval_part_a_slice(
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
        'recall_at_15',
        'mrr',
        'ndcg_at_5',
        'same_section_hit_share',
    )
    arms_out: dict[str, dict] = {}
    for a_idx, arm in enumerate(FAST_RETRIEVERS + SLOW_RERANKERS):
        arms_out[arm] = {}
        for m_idx, mk in enumerate(metric_keys):
            vals = arm_metrics[arm][mk][indices]
            arms_out[arm][mk] = slow._cluster_boot_stat(
                s_docs, all_docs, _wmean_fn(vals), draws=draws, seed=seed + a_idx * 10 + m_idx,
            )

    delta_pairs = (
        ('hybrid_bge_bm25_rrf', 'bge_m3_doc_centred'),
        ('hybrid_bge_bm25_rrf', 'bm25_lexical'),
        ('bge_m3_doc_centred', 'bm25_lexical'),
        ('bge_m3_doc_centred', 'mv84_oof_hidden'),
        ('bge_m3_raw', 'bm25_lexical'),
        ('bge_m3_raw', 'mv84_oof_hidden'),
        ('rerank_qwen4_35b', 'hybrid_bge_bm25_rrf'),
        ('rerank_qwen38_27b', 'hybrid_bge_bm25_rrf'),
        ('rerank_2m_qwen', 'hybrid_bge_bm25_rrf'),
    )
    deltas_out: dict[str, dict] = {}
    for d_idx, (arm_a, arm_b) in enumerate(delta_pairs):
        key = f'{arm_a}_minus_{arm_b}'
        deltas_out[key] = {}
        for m_idx, mk in enumerate(('recall_at_5', 'hit_at_5', 'mrr', 'ndcg_at_5')):
            diff = arm_metrics[arm_a][mk][indices] - arm_metrics[arm_b][mk][indices]
            deltas_out[key][mk] = slow._cluster_boot_stat(
                s_docs, all_docs, _wmean_fn(diff), draws=draws, seed=seed + 500 + d_idx * 10 + m_idx,
            )

    return {'n_queries': len(indices), 'arms': arms_out, 'deltas': deltas_out}


def evaluate_verdicts(part_a: dict, part_b: dict) -> dict[str, str]:
    """Exhaustive 3-axis pre-registered verdicts (fail-closed on None/NaN/bool; same-arm gating)."""
    pa = (part_a or {}).get('all_eligible') or {}
    pa_arms = pa.get('arms') or {}
    pa_deltas = pa.get('deltas') or {}
    pb_arms = (part_b or {}).get('arms') or {}

    def _r5_fig(arm: str) -> float | None:
        return _finite_float(((pa_arms.get(arm) or {}).get('recall_at_5') or {}).get('figure'))

    def _delta_r5_lo(key: str) -> float | None:
        return _finite_float(((pa_deltas.get(key) or {}).get('recall_at_5') or {}).get('ci_lo'))

    # Axis 1: g07_2_retrieval_bar_verdict
    fast_clears = any(
        (v := _r5_fig(a)) is not None and v >= G07_2_RECALL_AT_5_BAR
        for a in FAST_RETRIEVERS
    )
    rerank_clears = any(
        (v := _r5_fig(a)) is not None
        and v >= G07_2_RECALL_AT_5_BAR
        and (d := _delta_r5_lo(f'{a}_minus_hybrid_bge_bm25_rrf')) is not None
        and d > 0.0
        for a in SLOW_RERANKERS
    )
    rerank_improves = any(
        (d := _delta_r5_lo(f'{a}_minus_hybrid_bge_bm25_rrf')) is not None and d > 0.0
        for a in SLOW_RERANKERS
    )
    if fast_clears:
        v_bar = 'fast_retrieval_clears_g07_2_bar'
    elif rerank_clears:
        v_bar = 'llm_rerank_clears_g07_2_bar'
    elif rerank_improves:
        v_bar = 'rerank_improves_below_g07_2_bar'
    else:
        v_bar = 'retrieval_below_g07_2_bar'

    # Axis 2: g07_2_retriever_comparison_verdict
    h_vs_bge = _delta_r5_lo('hybrid_bge_bm25_rrf_minus_bge_m3_doc_centred')
    h_vs_bm25 = _delta_r5_lo('hybrid_bge_bm25_rrf_minus_bm25_lexical')
    cent_vs_bm25 = _delta_r5_lo('bge_m3_doc_centred_minus_bm25_lexical')
    cent_vs_oof = _delta_r5_lo('bge_m3_doc_centred_minus_mv84_oof_hidden')
    raw_vs_bm25 = _delta_r5_lo('bge_m3_raw_minus_bm25_lexical')
    raw_vs_oof = _delta_r5_lo('bge_m3_raw_minus_mv84_oof_hidden')

    if h_vs_bge is not None and h_vs_bge > 0.0 and h_vs_bm25 is not None and h_vs_bm25 > 0.0:
        v_cmp = 'hybrid_beats_bge_and_bm25'
    elif (
        (cent_vs_bm25 is not None and cent_vs_bm25 > 0.0 and cent_vs_oof is not None and cent_vs_oof > 0.0)
        or (raw_vs_bm25 is not None and raw_vs_bm25 > 0.0 and raw_vs_oof is not None and raw_vs_oof > 0.0)
    ):
        v_cmp = 'bge_beats_bm25_and_mv84'
    else:
        v_cmp = 'bm25_or_mv84_competitive_or_mixed'

    # Axis 3: cross_para_support_rescue_verdict (same-arm gating)
    rescues = False
    reduces = False
    for arm in CROSS_PARA_ARMS:
        a_obj = pb_arms.get(arm) or {}
        ff = _finite_float((a_obj.get('b1_unsupported_flags_per_doc') or {}).get('figure'))
        b2_fr = _finite_float((a_obj.get('b2_ablated_false_rescue_rate') or {}).get('figure'))
        d_lo = _finite_float((a_obj.get('delta_supported_rate') or {}).get('ci_lo'))
        if (
            ff is not None
            and ff <= CROSS_PARA_RESCUE_MAX_FLAGS_PER_DOC
            and b2_fr is not None
            and b2_fr <= CROSS_PARA_RESCUE_MAX_B2_FALSE_RESCUE
            and d_lo is not None
            and d_lo > 0.0
        ):
            rescues = True
        if (
            ff is not None
            and ff <= CROSS_PARA_REDUCE_MAX_FLAGS_PER_DOC
            and b2_fr is not None
            and b2_fr <= CROSS_PARA_REDUCE_MAX_B2_FALSE_RESCUE
        ):
            reduces = True

    if rescues:
        v_cross = 'cross_para_rescues_c5_with_specificity'
    elif reduces:
        v_cross = 'cross_para_reduces_c5_below_10_ff'
    else:
        v_cross = 'cross_para_unrescued_or_nonspecific'

    return {
        'g07_2_retrieval_bar_verdict': v_bar,
        'g07_2_retriever_comparison_verdict': v_cmp,
        'cross_para_support_rescue_verdict': v_cross,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2c: Evaluate Part A (6 fast + 3 slow rerankers) & Part B (3 cross-para arms) and emit verdicts."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest = mtm._load_json(out / 'candidates_manifest.json', 'mv104/candidates_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: candidates_manifest.json freeze_sha256 mismatch')

    eval_rows, all_docs, _, bge_mat, oof_mat = _load_aligned_eval_rows(mv84_dir, mv92_dir)
    if list(manifest.get('all_docs') or []) != all_docs:
        raise SystemExit('refused: all_docs mismatch between candidates_manifest.json and mv84')

    pa_queries = manifest['part_a']['queries']
    pb_items = manifest['part_b']['items']

    # Load ok journals for both model arms (fail-closed on missing items)
    pa_journals: dict[str, dict[str, dict]] = {}
    pb_journals: dict[str, dict[str, dict]] = {}
    for arm in MODEL_ARMS:
        pa_journals[arm] = mv96._load_ok_journal(out / f'part_a_{arm}.jsonl', f'mv104/part_a_{arm}.jsonl')
        pb_journals[arm] = mv96._load_ok_journal(out / f'part_b_{arm}.jsonl', f'mv104/part_b_{arm}.jsonl')
        for q in pa_queries:
            if q['query_id'] not in pa_journals[arm]:
                raise SystemExit(f'refused: missing ok Part A journal entry for {arm} on {q["query_id"]}')
        for it in pb_items:
            if it['item_id'] not in pb_journals[arm]:
                raise SystemExit(f'refused: missing ok Part B journal entry for {arm} on {it["item_id"]}')

    # Recompute fast scores & construct slow reranker orderings
    per_query_fast, _ = _compute_part_a_fast_scores(
        eval_rows, bge_mat, oof_mat, pa_queries, n_folds=N_FOLDS,
    )
    n_q = len(pa_queries)
    metric_keys = (
        'recall_at_5',
        'hit_at_5',
        'recall_at_1',
        'recall_at_15',
        'mrr',
        'ndcg_at_5',
        'same_section_hit_share',
    )
    arm_metrics: dict[str, dict[str, np.ndarray]] = {
        arm: {mk: np.zeros(n_q, dtype=np.float64) for mk in metric_keys}
        for arm in FAST_RETRIEVERS + SLOW_RERANKERS
    }

    for q_idx, (q, fscores) in enumerate(zip(pa_queries, per_query_fast)):
        cand_idxs = q['candidate_eval_idxs']
        pos_set = set(q['pos_eval_idxs'])
        q_doc_sec = (q['doc'], q['section'])

        for f_arm in FAST_RETRIEVERS:
            ranked = _order_candidates(fscores[f_arm], cand_idxs)
            ms = _per_query_retrieval_metrics(ranked, pos_set, q_doc_sec, eval_rows)
            for mk, val in ms.items():
                arm_metrics[f_arm][mk][q_idx] = val

        rrf_ranked = _order_candidates(fscores['hybrid_bge_bm25_rrf'], cand_idxs)
        rrf_by_ei = {int(ei): float(sc) for ei, sc in zip(cand_idxs, fscores['hybrid_bge_bm25_rrf'])}
        top_cands = q['rerank_candidates']
        top_set = {int(c['eval_idx']) for c in top_cands}
        tail = [ei for ei in rrf_ranked if ei not in top_set]

        scores_by_arm: dict[str, dict[int, float]] = {}
        for m_arm in MODEL_ARMS:
            parsed = pa_journals[m_arm][q['query_id']]
            sc_map = parsed['support_scores']
            scores_by_arm[m_arm] = {
                int(c['eval_idx']): float(sc_map[str(i)])
                for i, c in enumerate(top_cands, start=1)
            }

        rerank_score_maps = {
            'rerank_qwen4_35b': scores_by_arm['qwen4_35b'],
            'rerank_qwen38_27b': scores_by_arm['qwen38_27b'],
            'rerank_2m_qwen': {
                int(c['eval_idx']): 0.5 * (
                    scores_by_arm['qwen4_35b'][int(c['eval_idx'])]
                    + scores_by_arm['qwen38_27b'][int(c['eval_idx'])]
                )
                for c in top_cands
            },
        }
        for r_arm, sc_by_ei in rerank_score_maps.items():
            reranked_top = sorted(
                [int(c['eval_idx']) for c in top_cands],
                key=lambda ei: (-float(sc_by_ei[ei]), -float(rrf_by_ei[ei]), int(ei)),
            )
            full_ranked = reranked_top + tail
            ms = _per_query_retrieval_metrics(full_ranked, pos_set, q_doc_sec, eval_rows)
            for mk, val in ms.items():
                arm_metrics[r_arm][mk][q_idx] = val

    q_docs = [q['doc'] for q in pa_queries]
    all_idx = list(range(n_q))
    b2_idx = [i for i, q in enumerate(pa_queries) if q['in_mv94_b2_slice']]

    part_a_res = {
        'all_eligible': _eval_part_a_slice(
            all_idx, q_docs, all_docs, arm_metrics, draws=bootstrap_draws, seed=BOOT_SEED_A,
        ),
        'mv94_b2_74_slice': _eval_part_a_slice(
            b2_idx, q_docs, all_docs, arm_metrics, draws=bootstrap_draws, seed=BOOT_SEED_A + 1000,
        ),
    }

    # Part B evaluation
    b1_items = [it for it in pb_items if it['condition'] == 'unperturbed_c5_high_conf']
    b2_items = [it for it in pb_items if it['condition'] == 'ablated']
    b1_docs = [it['doc'] for it in b1_items]
    b2_docs = [it['doc'] for it in b2_items]
    both_docs = b1_docs + b2_docs
    both_y = np.asarray([1] * len(b1_items) + [0] * len(b2_items), dtype=np.int8)
    n_docs_f = float(len(all_docs))

    def _extract_pb_arm_arrays(cross_arm: str) -> dict:
        def _item_vals(it: dict) -> tuple[float, float, float, float, float, float]:
            iid = it['item_id']
            if cross_arm == 'cross_para_qwen4_35b':
                p = pb_journals['qwen4_35b'][iid]
                sup = 1.0 if p['cross_para_supported'] else 0.0
                unsup = 1.0 if p['unsupported'] else 0.0
                sc = float(p['best_support_score'])
                claim = 1.0 if p['makes_substantive_claim'] else 0.0
                n_cands = float(len(p['supporting_candidate_ids']))
            elif cross_arm == 'cross_para_qwen38_27b':
                p = pb_journals['qwen38_27b'][iid]
                sup = 1.0 if p['cross_para_supported'] else 0.0
                unsup = 1.0 if p['unsupported'] else 0.0
                sc = float(p['best_support_score'])
                claim = 1.0 if p['makes_substantive_claim'] else 0.0
                n_cands = float(len(p['supporting_candidate_ids']))
            else:
                p4 = pb_journals['qwen4_35b'][iid]
                p38 = pb_journals['qwen38_27b'][iid]
                sc = 0.5 * (float(p4['best_support_score']) + float(p38['best_support_score']))
                sup = 1.0 if ((p4['cross_para_supported'] and p38['cross_para_supported']) or (sc >= CROSS_PARA_ENSEMBLE_SCORE_BAR)) else 0.0
                unsup = 1.0 if (
                    (p4['unsupported'] and p38['unsupported'])
                    or ((p4['unsupported'] or p38['unsupported']) and sc <= CROSS_PARA_SCORE_GATED_MAX_SCORE)
                ) else 0.0
                claim = 1.0 if (p4['makes_substantive_claim'] or p38['makes_substantive_claim']) else 0.0
                n_cands = 0.5 * (len(p4['supporting_candidate_ids']) + len(p38['supporting_candidate_ids']))
            sc_gated_unsup = 1.0 if sc <= CROSS_PARA_SCORE_GATED_MAX_SCORE else 0.0
            return sup, unsup, sc_gated_unsup, sc, claim, n_cands

        b1_rows = [_item_vals(it) for it in b1_items]
        b2_rows = [_item_vals(it) for it in b2_items]
        b1_arr = np.asarray(b1_rows, dtype=np.float64)
        b2_arr = np.asarray(b2_rows, dtype=np.float64)
        return {
            'b1_sup': b1_arr[:, 0],
            'b1_unsup': b1_arr[:, 1],
            'b1_sc_unsup': b1_arr[:, 2],
            'b1_score': b1_arr[:, 3],
            'b1_claim': b1_arr[:, 4],
            'b1_ncands': b1_arr[:, 5],
            'b2_sup': b2_arr[:, 0],
            'b2_score': b2_arr[:, 3],
            'b2_claim': b2_arr[:, 4],
            'b2_ncands': b2_arr[:, 5],
        }

    part_b_arms: dict[str, dict] = {}
    for a_idx, c_arm in enumerate(CROSS_PARA_ARMS):
        arrs = _extract_pb_arm_arrays(c_arm)
        s0 = BOOT_SEED_B + a_idx * 50

        b1_sup_rate = slow._cluster_boot_stat(
            b1_docs, all_docs, _wmean_fn(arrs['b1_sup']), draws=bootstrap_draws, seed=s0,
        )
        b1_ff = slow._cluster_boot_stat(
            b1_docs,
            all_docs,
            lambda w, fl=arrs['b1_unsup']: float(np.sum(w * fl)) / n_docs_f if n_docs_f > 0.0 else 0.0,
            draws=bootstrap_draws,
            seed=s0 + 1,
        )
        b1_sc_ff = slow._cluster_boot_stat(
            b1_docs,
            all_docs,
            lambda w, fl=arrs['b1_sc_unsup']: float(np.sum(w * fl)) / n_docs_f if n_docs_f > 0.0 else 0.0,
            draws=bootstrap_draws,
            seed=s0 + 2,
        )
        b2_fr = slow._cluster_boot_stat(
            b2_docs, all_docs, _wmean_fn(arrs['b2_sup']), draws=bootstrap_draws, seed=s0 + 3,
        )

        n_b1 = len(b1_items)

        def _delta_sup(w: np.ndarray, s1=arrs['b1_sup'], s2=arrs['b2_sup'], n1=n_b1) -> float | None:
            w1, w2 = w[:n1], w[n1:]
            t1, t2 = float(np.sum(w1)), float(np.sum(w2))
            if t1 <= 0.0 or t2 <= 0.0:
                return None
            return (float(np.sum(w1 * s1)) / t1) - (float(np.sum(w2 * s2)) / t2)

        delta_sup = slow._cluster_boot_stat(
            both_docs, all_docs, _delta_sup, draws=bootstrap_draws, seed=s0 + 4,
        )
        both_scores = np.concatenate([arrs['b1_score'], arrs['b2_score']]) / 10.0
        auc_stat = slow._cluster_boot_stat(
            both_docs,
            all_docs,
            lambda w, sc=both_scores: g05.compute_roc_auc(sc, both_y, weights=w),
            draws=bootstrap_draws,
            seed=s0 + 5,
        )
        part_b_arms[c_arm] = {
            'b1_cross_para_supported_rate': b1_sup_rate,
            'b1_unsupported_flags_per_doc': b1_ff,
            'b1_score_gated_unsupported_flags_per_doc': b1_sc_ff,
            'b2_ablated_false_rescue_rate': b2_fr,
            'delta_supported_rate': delta_sup,
            'ablation_control_roc_auc': auc_stat,
            'telemetry': {
                'b1_makes_substantive_claim_rate': float(np.mean(arrs['b1_claim'])),
                'b2_makes_substantive_claim_rate': float(np.mean(arrs['b2_claim'])),
                'b1_mean_best_support_score': float(np.mean(arrs['b1_score'])),
                'b2_mean_best_support_score': float(np.mean(arrs['b2_score'])),
                'b1_mean_supporting_candidates': float(np.mean(arrs['b1_ncands'])),
                'b2_mean_supporting_candidates': float(np.mean(arrs['b2_ncands'])),
            },
        }

    part_b_res = {
        'n_b1_items': len(b1_items),
        'n_b2_ablated_items': len(b2_items),
        'arms': part_b_arms,
    }
    verdicts = evaluate_verdicts(part_a_res, part_b_res)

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
        'part_a': part_a_res,
        'part_b': part_b_res,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f'{ROW}: D-112 G-07.2 Support Retrieval & Cross-Para Verification')
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv90-results', type=Path, default=MV90_RESULTS_PATH)
        p.add_argument('--mv92-dir', type=Path, default=MV92_DIR)
        p.add_argument('--mv94-dir', type=Path, default=MV94_DIR)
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
            record_path=args.record,
        )
        print(json.dumps({
            'ok': True,
            'n_all_eligible': man['part_a']['n_all_eligible'],
            'n_mv94_b2_slice': man['part_a']['n_mv94_b2_slice'],
            'n_b1_items': man['part_b']['n_b1_items'],
            'n_b2_ablated_items': man['part_b']['n_b2_ablated_items'],
        }, indent=2))
    elif args.cmd == 'verify':
        s = verify(
            model_arm=args.model_arm,
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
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
            record_path=args.record,
            bootstrap_draws=args.bootstrap_draws,
        )
        print(json.dumps({'ok': True, 'verdicts': res['verdicts']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
