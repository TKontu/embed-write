"""MV-119: D-112 G-07.2 Context-Enriched Top-40 Listwise Local-LLM Support Retrieval Rescue.

Directly attacks both bottlenecks left open by audited MV-110 (0.6863 on bare isolated top-20, 0.8197
ceiling), MV-112 (0.6930), and MV-115 (0.6877) by taking MV-112's exact 0.8900-ceiling top-40 candidate
pool, enriching every candidate with its sanitized section heading plus strictly intra-paragraph
``[prev_sent] <<CANDIDATE>> cand_sent <</CANDIDATE>> [next_sent]`` local context (with zero query-paragraph
leakage), and running dual RTX 3090 position-blind single-pass listwise reranking (``qwen4-35b-a3b-iq4`` +
``qwen3.8-27b-hq`` via ``$GQ_MODEL``, dynamic per-query ``enum`` JSON schema, ``temperature = 0.0``,
``<think>`` stripping, D-089 conditional unload) plus 5-fold doc-held-out OOF L2-logistic two-layer fusion
(100% offline I9, ``$0.00`` USD cloud spend, private ``test_half`` completely untouched).

Strictly position-blind: ZERO numeric document, section, or paragraph indices and ZERO distance/proximity
features in any prompt, reranker, or two-layer fusion (``same_section_hit_share`` and
``ranks_21_to_40_recovery_rate`` are recorded strictly as read-only diagnostics).

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-110, D-112, D-115,
I9) — NOT a G-07 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment, and
decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 11 pinned upstream
files as raw bytes (resolving symlinks via ``os.path.realpath``). They NEVER parse any upstream
JSON/JSONL/NPZ file, NEVER call ``numpy.load``, NEVER load model weights, run 0 GPU fits, and send 0 LLM
requests (``$0.00`` USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv119-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-07 passes::

    python -m experiments.d112_g07_ctx40_support_rescue freeze --out /work/embed-write/output/moves/mv119-r313
    python -m experiments.d112_g07_ctx40_support_rescue verify-freeze --out /work/embed-write/output/moves/mv119-r313
    python -m experiments.d112_g07_ctx40_support_rescue build-context --out /work/embed-write/output/moves/mv119-r313
    python -m experiments.d112_g07_ctx40_support_rescue rerank --model-arm qwen4_35b --out /work/embed-write/output/moves/mv119-r313
    python -m experiments.d112_g07_ctx40_support_rescue rerank --model-arm qwen38_27b --out /work/embed-write/output/moves/mv119-r313
    python -m experiments.d112_g07_ctx40_support_rescue evaluate --out /work/embed-write/output/moves/mv119-r313
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import time

import numpy as np

from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g07_evprior_rerank_rescue as mv110
from experiments import d112_g07_modernbert_xenc_rescue as mv112
from experiments import d112_g07_support_retrieval_and_cross_para as mv104
from experiments import d112_g07_zeroshot_nli_support_rescue as mv115
from experiments import d112_placement_rival as pr
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-119'
GATE = 'd112_g07_ctx40_support_rescue'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g07-ctx40-support-rescue-v1'

MV84_DIR = mv104.MV84_DIR
MV104_DIR = mv104.OUT
MV110_DIR = mv110.OUT
MV112_DIR = mv112.OUT
UNITS_PATH = slow.UNITS_PATH
OUT = Path('/work/embed-write/output/moves/mv119-r313')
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
    'context_manifest.json',
    'ctx40_rerank_qwen4_35b.jsonl',
    'rerank_summary_qwen4_35b.json',
    'ctx40_rerank_qwen38_27b.jsonl',
    'rerank_summary_qwen38_27b.json',
    'results.json',
)

MV84_PINNED_FILES = (
    'sections_compat.jsonl',
    'table_compat.jsonl',
)
MV104_PINNED_FILES = ('results.json',)
MV110_PINNED_FILES = (
    'candidates_manifest.json',
    'rerank_qwen4_35b.jsonl',
    'rerank_qwen38_27b.jsonl',
    'results.json',
)
MV112_PINNED_FILES = (
    'candidates_manifest.json',
    'oof_xenc_scores.json',
    'results.json',
)

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': {
        f: mv104.DEFAULT_EXPECTED_SHA256['mv84'][f]
        for f in MV84_PINNED_FILES
    },
    'mv104': {
        'results.json': mv110.DEFAULT_EXPECTED_SHA256['mv104']['results.json'],
    },
    'mv110': {
        f: mv112.DEFAULT_EXPECTED_SHA256['mv110'][f]
        for f in MV110_PINNED_FILES
    },
    'mv112': {
        f: mv115.DEFAULT_EXPECTED_SHA256['mv112'][f]
        for f in MV112_PINNED_FILES
    },
    'v3_units': dict(pr.V3_UNITS_SHA256),
}

TEMPERATURE = slow.TEMPERATURE  # 0.0
MAX_TOKENS_BY_ARM: dict[str, int] = {
    arm: int(spec['max_tokens']) for arm, spec in MODEL_ARM_SPECS.items()
}
PROMPT_MAX_CHARS = 64000
MAX_NEIGHBOR_CHARS = 400
MAX_ATTEMPTS = slow.MAX_ATTEMPTS  # 3
HTTP_TIMEOUT = slow.HTTP_TIMEOUT  # 600.0

N_FOLDS = mv104.N_FOLDS  # 5
TOP_K_CTX40 = 40
TOP_K_MV110 = mv110.TOP_K_RERANK  # 20
TOP_K_RETURN = 10
SHUFFLE_SEED = 119001
BOOT_SEED = 119100
BOOTSTRAP_DRAWS = 2000

LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL  # 1e-12
PARITY_ATOL = 1e-12

G07_2_RECALL_AT_5_BAR = 0.80
G07_2_RECALL_AT_5_CI_LO_BAR = 0.75

BASELINE_ARMS = (
    'mv104_evprior_oof',
    'mv110_evprior_rerank_2m_qwen',
    'mv110_two_layer_evprior_qwen38_oof',
    'mv110_two_layer_evprior_2m_oof',
    'mv112_two_layer_evprior_xenc_qwen2m_oof',
)
PRIMARY_ARMS = (
    'ctx40_rerank_qwen4_35b',
    'ctx40_rerank_qwen38_27b',
    'ctx40_rerank_2m_qwen',
    'two_layer_ctx40_qwen4_oof',
    'two_layer_ctx40_qwen38_oof',
    'two_layer_ctx40_2m_oof',
)
DIAGNOSTIC_ARMS = ('two_layer_ctx40_plus_mv110_2m_oof',)
EVAL_ARMS = PRIMARY_ARMS + DIAGNOSTIC_ARMS
ALL_ARMS = BASELINE_ARMS + EVAL_ARMS

DELTA_REF_ARMS = (
    'mv104_evprior_oof',
    'mv110_two_layer_evprior_qwen38_oof',
    'mv112_two_layer_evprior_xenc_qwen2m_oof',
)

METRIC_KEYS = (
    'recall_at_5',
    'hit_at_5',
    'recall_at_1',
    'recall_at_40',
    'mrr',
    'ndcg_at_5',
    'same_section_hit_share',
    'ranks_21_to_40_recovery_rate',
)
DELTA_METRIC_KEYS = ('recall_at_5', 'hit_at_5', 'mrr', 'ndcg_at_5')

RERANK_REASON_CODES = (
    'direct_support_found',
    'partial_support_only',
    'no_direct_support_in_candidates',
)

RERANK_SYSTEM_PROMPT = (
    'You are an academic writing editor identifying which candidate sentences from the same document '
    'provide direct evidentiary support (such as a citation, quantitative result, concrete measurement, '
    'or explicit empirical finding) for the claims in a target paragraph.\n'
    'You will be given <<<CLAIM_PARAGRAPH>>> and numbered candidate items [1]..[K] in shuffled order. '
    'Each candidate shows its section heading and local intra-paragraph context with the candidate sentence '
    'wrapped in <<CANDIDATE>> ... <</CANDIDATE>>. Judge strictly whether the <<CANDIDATE>> sentence itself '
    '(understood in its local context) directly supports the claims in <<<CLAIM_PARAGRAPH>>>.\n'
    'Return up to 10 distinct supporting candidates in descending order of support in "ranked_supports", '
    'each with "candidate_id" (integer from 1..K) and "support_score" (float in [0.0, 1.0], where 1.0 = '
    'direct explicit supporting evidence and 0.0 = no support), and set "reason_code" to one of: '
    + ', '.join(RERANK_REASON_CODES)
    + '.\n'
    'Respond with ONLY a valid JSON object matching this exact schema:\n'
    '{"ranked_supports": [{"candidate_id": <int in 1..K>, "support_score": <float 0..1>}, ...], '
    '"reason_code": <string>}'
)

RERANK_USER_TEMPLATE = (
    '<<<CLAIM_PARAGRAPH>>>\n{claim_paragraph}\n<<</CLAIM_PARAGRAPH>>>\n\n'
    'Context-enriched candidate sentences from the same document (shuffled order, IDs 1..{k}):\n'
    '{candidates_block}\n\n'
    'Return ONLY the JSON object with keys "ranked_supports" (at most {max_return} distinct IDs in 1..{k} '
    'with 0..1 support_score) and "reason_code".'
)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-07.2 context-enriched top-40 listwise local-LLM support '
    'retrieval rescue (MV-112 exact 0.8900-ceiling top-40 pool + sanitized section heading & strictly '
    'intra-paragraph local context -> dual local-LLM listwise reranking + 5-fold doc-held-out OOF '
    'L2-logistic two-layer fusion; Recall@5 >= 0.80 proposed bar, Round 243, D-023, D-034, D-039, D-069, '
    'D-074, D-081, D-089, D-102, D-110, D-112, D-115, I9) on D-023-audited MV-84 (6,037 eval sentences / '
    '24 docs / 5 verbatim folds), MV-104/MV-110/MV-112 frozen 250 all_eligible queries (74 mv94_b2_74_slice), '
    'and pinned v3_units (private test_half completely untouched; 100% offline I9; $0.00 USD cloud spend). '
    'NOT a G-07 pass and NOT MV-46 final operator-edited scheme; carries zero expert/operator judgment; '
    'decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-119 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_llm_leases_and_d089_unloads': (
        'Step 2 rerank for qwen4_35b and qwen38_27b must run under gq -c llm=<model> using $GQ_MODEL '
        'and execute placement-safe card-agnostic D-089 conditional unload on exit.'
    ),
}

VERDICT_RULES = {
    'g07_2_ctx40_rescue_bar_verdict': {
        'target': 'all_eligible recall_at_5 across the 6 primary MV-119 arms',
        'rescues_g07_2_bar': (
            'any of the 6 primary arms achieves recall_at_5 >= 0.80 AND recall_at_5.ci_lo >= 0.75 on all_eligible'
        ),
        'beats_mv110_and_mv112_below_bar': (
            'otherwise, if any of the 6 primary arms has strictly positive delta_recall_at_5.ci_lo > 0.0 '
            'vs BOTH mv110_two_layer_evprior_qwen38_oof (0.6863) and mv112_two_layer_evprior_xenc_qwen2m_oof '
            '(0.6930) on all_eligible'
        ),
        'no_gain_over_mv110_and_mv112': 'otherwise',
    },
    'g07_2_ctx40_vs_bare_top20_verdict': {
        'target': 'all_eligible paired delta ctx40_rerank_2m_qwen minus mv110_evprior_rerank_2m_qwen',
        'ctx40_beats_bare_top20_significantly': (
            'ctx40_rerank_2m_qwen - mv110_evprior_rerank_2m_qwen has delta_recall_at_5.ci_lo > 0.0 on all_eligible'
        ),
        'ctx40_neutral_or_worse_than_bare_top20': 'otherwise',
    },
    'g07_2_ctx40_b2_slice_verdict': {
        'target': 'mv94_b2_74_slice recall_at_5 across the 6 primary MV-119 arms',
        'b2_slice_clears_g07_2_bar': (
            'any of the 6 primary arms achieves recall_at_5 >= 0.80 on mv94_b2_74_slice'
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
        Path(mv115.__file__).name: mtm._sha256_file(mv115.__file__),
        Path(mv112.__file__).name: mtm._sha256_file(mv112.__file__),
        Path(mv110.__file__).name: mtm._sha256_file(mv110.__file__),
        **mv104._code_hashes(),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'shuffle_seed': SHUFFLE_SEED,
        'boot_seed': BOOT_SEED,
        'b2_slice_boot_seed': BOOT_SEED + 1000,
    }


def _sanitize_heading_position_blind(heading: str | None) -> str:
    """Strip leading numeric section prefixes so zero numeric section index ever enters a prompt."""
    raw = (heading or '').strip()
    cleaned = re.sub(
        r'^\s*(?:section\s+)?\d+(?:\.\d+)*\.?\s*[:\-–—]?\s*',
        '',
        raw,
        flags=re.IGNORECASE,
    ).strip()
    return cleaned if cleaned else 'General'


def _clip_neighbor_sentence(text: str | None, *, max_chars: int = MAX_NEIGHBOR_CHARS) -> str | None:
    if text is None:
        return None
    s = ' '.join(str(text).split())
    if not s:
        return None
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 3].rstrip() + '...'


def assert_no_query_paragraph_leakage(
    *,
    cand_para_key: tuple[str, str, int],
    query_para_key: tuple[str, str, int],
    prev_sent: str | None,
    next_sent: str | None,
) -> None:
    """Fail-closed guard ensuring no neighbor sentence ever comes from the query paragraph."""
    if cand_para_key == query_para_key and (prev_sent is not None or next_sent is not None):
        raise SystemExit(
            f'refused: query paragraph leakage detected (cand_para_key == query_para_key == {query_para_key})'
        )


def build_rerank_json_schema(k: int) -> dict:
    """Build a fresh per-query JSON schema with dynamic enum [1..k] so no invalid candidate ID can be returned."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f'k must be a positive int, got {k!r}')
    max_items = min(TOP_K_RETURN, k)
    return {
        'name': 'mv119_ctx40_top10_support_rerank',
        'strict': True,
        'schema': {
            'type': 'object',
            'properties': {
                'ranked_supports': {
                    'type': 'array',
                    'items': {
                        'type': 'object',
                        'properties': {
                            'candidate_id': {
                                'type': 'integer',
                                'enum': list(range(1, k + 1)),
                            },
                            'support_score': {
                                'type': 'number',
                                'minimum': 0.0,
                                'maximum': 1.0,
                            },
                        },
                        'required': ['candidate_id', 'support_score'],
                        'additionalProperties': False,
                    },
                    'maxItems': max_items,
                },
                'reason_code': {
                    'type': 'string',
                    'enum': list(RERANK_REASON_CODES),
                },
            },
            'required': ['ranked_supports', 'reason_code'],
            'additionalProperties': False,
        },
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
    note = f'embed-write MV-119 {arm} unload'
    if model_id is None:
        summary_path = Path(out) / f'rerank_summary_{arm}.json'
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-119 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'build_context': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-119 build-context" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} build-context '
            f'--out {out}{rec_flag}'
        ),
    }
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'rerank_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["estimate"]} '
            f'-n "embed-write MV-119 Step 2 rerank {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} rerank '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_{arm}'] = build_d089_unload_command(arm, out=out)
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-119 evaluate" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.{GATE} evaluate '
        f'--out {out}{rec_flag}'
    )
    return cmds


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ/WEIGHT LOADS) -----

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    mv112_dir: Path = MV112_DIR,
    units_path: Path = UNITS_PATH,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 11 pinned upstream files strictly by raw-byte SHA-256 via realpath (0 JSON/NPZ/weight loads)."""
    units_p = Path(units_path)
    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', Path(mv84_dir), MV84_PINNED_FILES),
        ('mv104', Path(mv104_dir), MV104_PINNED_FILES),
        ('mv110', Path(mv110_dir), MV110_PINNED_FILES),
        ('mv112', Path(mv112_dir), MV112_PINNED_FILES),
        ('v3_units', units_p.parent, (units_p.name,)),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = mv115._verify_file_hashes_realpath(base_dir, filenames, exp_group, group_name)
    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    mv112_dir: Path = MV112_DIR,
    units_path: Path = UNITS_PATH,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 11 upstream files as raw bytes ONLY and writes strictly freeze.json."""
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
        mv104_dir=mv104_dir,
        mv110_dir=mv110_dir,
        mv112_dir=mv112_dir,
        units_path=units_path,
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
        'model_weights_loaded': False,
        'gpu_fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'model_arms': MODEL_ARM_SPECS,
        'llm_spec': {
            'model_env': 'GQ_MODEL',
            'temperature': TEMPERATURE,
            'max_tokens_by_arm': MAX_TOKENS_BY_ARM,
            'prompt_max_chars': PROMPT_MAX_CHARS,
            'max_neighbor_chars': MAX_NEIGHBOR_CHARS,
            'max_attempts': MAX_ATTEMPTS,
            'http_timeout_s': HTTP_TIMEOUT,
            'smoke_items': 2,
            'strip_think_before_json': True,
            'dynamic_per_query_enum_schema': True,
            'top_k_return': TOP_K_RETURN,
            'd089_unload_required': True,
        },
        'prompts': {
            'rerank_system': RERANK_SYSTEM_PROMPT,
            'rerank_user_template': RERANK_USER_TEMPLATE,
            'rerank_json_schema_k40': build_rerank_json_schema(TOP_K_CTX40),
            'rerank_reason_codes': list(RERANK_REASON_CODES),
        },
        'evaluation_spec': {
            'position_blind_invariant': (
                'NO retriever, prompt, reranker, or two-layer fusion uses numeric doc/section/paragraph '
                'indices or distance features; section headings are stripped of leading numeric prefixes; '
                'same_section_hit_share and ranks_21_to_40_recovery_rate are recorded strictly as read-only '
                'diagnostics.'
            ),
            'context_leakage_invariant': (
                'Candidate local context [prev_sent] <<CANDIDATE>> cand_sent <</CANDIDATE>> [next_sent] is '
                'strictly bounded to cand.para_idx, and candidates from the query paragraph '
                '(cand.doc, cand.section, cand.para_idx) == (query.doc, query.section, query.para_idx) have '
                'prev_sent=None and next_sent=None (asserted fail-closed via assert_no_query_paragraph_leakage) '
                'so zero query-paragraph sentences ever leak into candidate context.'
            ),
            'query_population': (
                'Exact MV-104/MV-110/MV-112 frozen 250 all_eligible grounded claim+evidence paragraphs '
                '(74 mv94_b2_74_slice) across 24 non-MV-33 discovery docs / 5 verbatim MV-84 folds, '
                'parity-locked <= 1e-12 against MV-104 (0.6140), MV-110 (0.6863), and MV-112 (0.6930).'
            ),
            'slices': ['all_eligible', 'mv94_b2_74_slice'],
            'top_k_ctx40': TOP_K_CTX40,
            'top_k_mv110': TOP_K_MV110,
            'top_k_return': TOP_K_RETURN,
            'presentation_shuffle': f'random.Random({SHUFFLE_SEED} + query_idx)',
            'baseline_arms': list(BASELINE_ARMS),
            'primary_arms': list(PRIMARY_ARMS),
            'diagnostic_arms': list(DIAGNOSTIC_ARMS),
            'all_arms': list(ALL_ARMS),
            'metrics': list(METRIC_KEYS),
            'delta_metrics': list(DELTA_METRIC_KEYS),
            'rerank_tie_break': (
                'Single-model: (0 if in_top10 else 1, -support_score, ranked_pos, -stage1_oof_score, eval_idx). '
                '2-model Borda: (-(borda_qwen4 + borda_qwen38), -stage1_oof_score, eval_idx).'
            ),
            'two_layer_oof_spec': {
                'folds': N_FOLDS,
                'doc_held_out': True,
                'training_fold_standardization': True,
                'logistic_lambda': LOGISTIC_LAMBDA,
                'logistic_gtol': LOGISTIC_GTOL,
                'features_by_arm': {
                    'two_layer_ctx40_qwen4_oof': [
                        'stage1_oof_score', 'ctx40_qwen4_rr', 'ctx40_qwen4_score', 'ctx40_qwen4_in_top10',
                    ],
                    'two_layer_ctx40_qwen38_oof': [
                        'stage1_oof_score', 'ctx40_qwen38_rr', 'ctx40_qwen38_score', 'ctx40_qwen38_in_top10',
                    ],
                    'two_layer_ctx40_2m_oof': [
                        'stage1_oof_score',
                        'ctx40_qwen4_rr', 'ctx40_qwen4_score', 'ctx40_qwen4_in_top10',
                        'ctx40_qwen38_rr', 'ctx40_qwen38_score', 'ctx40_qwen38_in_top10',
                    ],
                    'two_layer_ctx40_plus_mv110_2m_oof': [
                        'stage1_oof_score',
                        'ctx40_qwen4_rr', 'ctx40_qwen4_score', 'ctx40_qwen4_in_top10',
                        'ctx40_qwen38_rr', 'ctx40_qwen38_score', 'ctx40_qwen38_in_top10',
                        'in_mv110_top20', 'mv110_qwen4_rr_or_0', 'mv110_qwen38_rr_or_0',
                    ],
                },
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
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    mv112_dir: Path = MV112_DIR,
    units_path: Path = UNITS_PATH,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-119 Step 1 freeze (raw-byte hashes ONLY, 0 upstream JSON/NPZ reads, 0 np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv119/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    for flag in ('step2_run', 'upstream_json_parsed', 'np_load_called', 'model_weights_loaded'):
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
    req_groups = {'mv84', 'mv104', 'mv110', 'mv112', 'v3_units'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv104_dir=mv104_dir,
        mv110_dir=mv110_dir,
        mv112_dir=mv112_dir,
        units_path=units_path,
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
        'model_weights_loaded': False,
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
    cands = query['ctx40_candidates']
    blocks: list[str] = []
    for i, c in enumerate(cands, start=1):
        heading = str(c.get('heading') or 'General')
        ctx_win = str(c['context_window'])
        blocks.append(f'[{i}] Section: {heading}\n{ctx_win}')
    k = len(cands)
    prompt = RERANK_USER_TEMPLATE.format(
        claim_paragraph=query['query_text'],
        candidates_block='\n\n'.join(blocks),
        k=k,
        max_return=min(TOP_K_RETURN, k),
    )
    slow._assert_prompt_within_cap(RERANK_SYSTEM_PROMPT, prompt, cap=PROMPT_MAX_CHARS)
    return prompt


def validate_rerank_response(obj: dict, k: int) -> dict | None:
    """Fail-closed validation for blinded ctx40 listwise rerank JSON response."""
    if not isinstance(obj, dict) or k < 1:
        return None
    ranked = obj.get('ranked_supports')
    rc = obj.get('reason_code')
    max_items = min(TOP_K_RETURN, k)
    if not isinstance(ranked, list) or len(ranked) > max_items:
        return None
    clean_ranked: list[dict] = []
    seen: set[int] = set()
    for item in ranked:
        if not isinstance(item, dict):
            return None
        cid = item.get('candidate_id')
        sc = _finite_float(item.get('support_score'))
        if not slow._is_strict_int(cid) or cid < 1 or cid > k or cid in seen:
            return None
        if sc is None or sc < 0.0 or sc > 1.0:
            return None
        seen.add(int(cid))
        clean_ranked.append({'candidate_id': int(cid), 'support_score': float(sc)})
    if not isinstance(rc, str) or rc not in RERANK_REASON_CODES:
        return None
    return {
        'ranked_supports': clean_ranked,
        'reason_code': rc,
    }


def _rank_single_model_candidates(ctx40_candidates: list[dict], parsed: dict) -> list[int]:
    """Deterministically rank top-K candidates from one LLM response, tie-broken by Stage-1 OOF score."""
    k = len(ctx40_candidates)
    score_by_cid: dict[int, float] = {}
    pos_by_cid: dict[int, int] = {}
    for pos, item in enumerate(parsed['ranked_supports']):
        cid = int(item['candidate_id'])
        score_by_cid[cid] = float(item['support_score'])
        pos_by_cid[cid] = pos
    items: list[tuple[int, float, int, float, int]] = []
    for i, c in enumerate(ctx40_candidates, start=1):
        ei = int(c['eval_idx'])
        in_top10 = 0 if i in score_by_cid else 1
        sc = score_by_cid.get(i, 0.0)
        pos = pos_by_cid.get(i, k)
        s1 = float(c['stage1_oof_score'])
        items.append((in_top10, -sc, pos, -s1, ei))
    items.sort()
    return [ei for _, _, _, _, ei in items]


def _synthetic_smoke_items() -> list[dict]:
    """2-item synthetic smoke batch run before any live corpus prompt."""
    return [
        {
            'query_id': 'smoke_ctx40_1',
            'query_text': 'Synthetic claim: the new catalyst doubles conversion yield under thermal cycling.',
            'ctx40_candidates': [
                {
                    'presentation_id': 1,
                    'eval_idx': 0,
                    'heading': 'Results',
                    'context_window': (
                        'We ran five thermal cycles. '
                        '<<CANDIDATE>> Synthetic trial measurements showed 2.1x conversion yield (Doe 2023). <</CANDIDATE>> '
                        'No degradation was observed.'
                    ),
                },
                {
                    'presentation_id': 2,
                    'eval_idx': 1,
                    'heading': 'Introduction',
                    'context_window': '<<CANDIDATE>> Synthetic background notes that catalysts are widely studied. <</CANDIDATE>>',
                },
                {
                    'presentation_id': 3,
                    'eval_idx': 2,
                    'heading': 'Methods',
                    'context_window': '<<CANDIDATE>> Synthetic methods describe standard glassware cleaning. <</CANDIDATE>>',
                },
            ],
        },
        {
            'query_id': 'smoke_ctx40_2',
            'query_text': 'Synthetic claim: the composite membrane eliminates leakage at high pressure.',
            'ctx40_candidates': [
                {
                    'presentation_id': 1,
                    'eval_idx': 0,
                    'heading': 'Introduction',
                    'context_window': '<<CANDIDATE>> Synthetic introduction summarizes membrane applications. <</CANDIDATE>>',
                },
                {
                    'presentation_id': 2,
                    'eval_idx': 1,
                    'heading': 'Experiments',
                    'context_window': (
                        'Pressures were stepped up to 100 bar. '
                        '<<CANDIDATE>> Synthetic pressure tests recorded 0.00 mL/h leakage across 100 bar (Lee 2024). <</CANDIDATE>>'
                    ),
                },
                {
                    'presentation_id': 3,
                    'eval_idx': 2,
                    'heading': 'Conclusion',
                    'context_window': '<<CANDIDATE>> Synthetic conclusion suggests future scale-up work. <</CANDIDATE>>',
                },
            ],
        },
    ]


# --- Step 2a: Load MV-84 Paragraph Frames & Build Context-Enriched Top-40 Manifest -------------------------------

def _load_mv84_eval_rows_and_frames(
    mv84_dir: Path,
) -> tuple[list[dict], list[str], dict[str, int], dict[tuple[str, str, int], list[str]]]:
    """Load mv84/{table_compat,sections_compat}.jsonl into aligned eval_rows + intra-paragraph frames."""
    mv84_dir = Path(mv84_dir)
    table_rows: list[dict] = []
    used_secs: set[tuple[str, str]] = set()
    fold_of_doc: dict[str, int] = {}
    with (mv84_dir / 'table_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc, sec = str(row['doc']), str(row['section'])
            fold = int(row['fold'])
            if doc in fold_of_doc and fold_of_doc[doc] != fold:
                raise SystemExit(f'refused: inconsistent fold in mv84/table_compat.jsonl for doc {doc}')
            fold_of_doc[doc] = fold
            used_secs.add((doc, sec))
            table_rows.append(row)

    sec_meta_by_key: dict[tuple[str, str, int], tuple[int, int, str, str]] = {}
    para_frames_by_key: dict[tuple[str, str, int], list[str]] = {}
    with (mv84_dir / 'sections_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc, sec = str(obj['doc']), str(obj['section'])
            if (doc, sec) not in used_secs:
                continue
            heading = _sanitize_heading_position_blind(obj.get('heading'))
            local_sent = 0
            for p_idx, para in enumerate(obj['paragraphs']):
                frame = [str(text) for text in para['frame']]
                para_frames_by_key[(doc, sec, int(p_idx))] = frame
                for in_p_idx, text in enumerate(frame):
                    sec_meta_by_key[(doc, sec, local_sent)] = (int(p_idx), int(in_p_idx), text, heading)
                    local_sent += 1

    eval_rows: list[dict] = []
    for eval_idx, row in enumerate(table_rows):
        doc, sec, sent = str(row['doc']), str(row['section']), int(row['sentence'])
        key = (doc, sec, sent)
        if key not in sec_meta_by_key:
            raise SystemExit(f'refused: mv84 table_compat row {key} missing from sections_compat.jsonl')
        p_idx, in_p_idx, text, heading = sec_meta_by_key[key]
        eval_rows.append({
            'eval_idx': eval_idx,
            'doc': doc,
            'section': sec,
            'heading': heading,
            'sent_idx': sent,
            'para_idx': p_idx,
            'in_para_idx': in_p_idx,
            'fold': int(row['fold']),
            'text': text,
        })

    return eval_rows, sorted(fold_of_doc), fold_of_doc, para_frames_by_key


def build_context(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    mv112_dir: Path = MV112_DIR,
    units_path: Path = UNITS_PATH,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 2a: Enrich MV-112 top-40 candidates with sanitized heading + strictly intra-paragraph local context."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv104_dir=mv104_dir,
        mv110_dir=mv110_dir,
        mv112_dir=mv112_dir,
        units_path=units_path,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    eval_rows, all_docs, fold_of_doc, para_frames_by_key = _load_mv84_eval_rows_and_frames(mv84_dir)
    man112 = mtm._load_json(Path(mv112_dir) / 'candidates_manifest.json', 'mv112/candidates_manifest.json')
    if list(man112.get('all_docs') or []) != all_docs:
        raise SystemExit('refused: all_docs mismatch between mv84 and mv112/candidates_manifest.json')
    if int(man112.get('n_eval_sentences') or -1) != len(eval_rows):
        raise SystemExit('refused: n_eval_sentences mismatch between mv84 and mv112/candidates_manifest.json')

    # Map (doc, section, para_idx, in_para_idx) -> eval_idx for exact remaining_eval_idxs leakage audit
    pos_to_eval_idx: dict[tuple[str, str, int, int], int] = {
        (r['doc'], r['section'], int(r['para_idx']), int(r['in_para_idx'])): int(r['eval_idx'])
        for r in eval_rows
    }

    queries_out: list[dict] = []
    n_cands_total = 0
    n_cands_same_para_as_query = 0
    n_neighbors_from_query_para = 0
    n_neighbors_matching_remaining = 0
    n_cands_with_prev_or_next = 0
    n_pos_with_prev_or_next = 0

    for q in man112['queries']:
        q_doc = str(q['doc'])
        q_sec = str(q['section'])
        q_para_idx = int(q['para_idx'])
        q_para_key = (q_doc, q_sec, q_para_idx)
        rem_set = {int(ei) for ei in q['remaining_eval_idxs']}
        pos_set = {int(ei) for ei in q['pos_eval_idxs']}

        xenc_cands = list(q['xenc_candidates'])
        if not xenc_cands or len(xenc_cands) > TOP_K_CTX40:
            raise SystemExit(f'refused: invalid candidate count {len(xenc_cands)} for {q["query_id"]}')

        shuffled = list(xenc_cands)
        random.Random(SHUFFLE_SEED + int(q['query_idx'])).shuffle(shuffled)

        ctx40_cands: list[dict] = []
        for pres_id, c in enumerate(shuffled, start=1):
            ei = int(c['eval_idx'])
            row = eval_rows[ei]
            if row['doc'] != c['doc'] or row['section'] != c['section'] or int(row['para_idx']) != int(c['para_idx']):
                raise SystemExit(f'refused: mv84 alignment mismatch on {q["query_id"]} eval_idx={ei}')

            c_para_key = (row['doc'], row['section'], int(row['para_idx']))
            in_p = int(row['in_para_idx'])
            frame = para_frames_by_key[c_para_key]
            if in_p < 0 or in_p >= len(frame):
                raise SystemExit(f'refused: in_para_idx out of range for eval_idx={ei}')

            n_cands_total += 1
            if c_para_key == q_para_key:
                n_cands_same_para_as_query += 1
                prev_sent = None
                next_sent = None
                prev_ei = None
                next_ei = None
            else:
                prev_sent = _clip_neighbor_sentence(frame[in_p - 1]) if in_p > 0 else None
                next_sent = _clip_neighbor_sentence(frame[in_p + 1]) if in_p + 1 < len(frame) else None
                prev_ei = pos_to_eval_idx.get((*c_para_key, in_p - 1)) if prev_sent is not None else None
                next_ei = pos_to_eval_idx.get((*c_para_key, in_p + 1)) if next_sent is not None else None

            assert_no_query_paragraph_leakage(
                cand_para_key=c_para_key,
                query_para_key=q_para_key,
                prev_sent=prev_sent,
                next_sent=next_sent,
            )
            if (prev_ei is not None and prev_ei in rem_set) or (next_ei is not None and next_ei in rem_set):
                n_neighbors_matching_remaining += 1
                raise SystemExit(f'refused: neighbor sentence overlaps query remaining_eval_idxs on {q["query_id"]}')

            if prev_sent is not None or next_sent is not None:
                n_cands_with_prev_or_next += 1
                if ei in pos_set:
                    n_pos_with_prev_or_next += 1

            parts: list[str] = []
            if prev_sent is not None:
                parts.append(prev_sent)
            parts.append(f'<<CANDIDATE>> {row["text"]} <</CANDIDATE>>')
            if next_sent is not None:
                parts.append(next_sent)
            ctx_window = ' '.join(parts)

            ctx40_cands.append({
                'presentation_id': pres_id,
                'eval_idx': ei,
                'doc': row['doc'],
                'section': row['section'],
                'heading': row['heading'],
                'para_idx': int(row['para_idx']),
                'in_para_idx': in_p,
                'stage1_rank': int(c['stage1_rank']),
                'stage1_oof_score': float(c['stage1_oof_score']),
                'in_mv110_top20': bool(c['in_mv110_top20']),
                'label': int(c['label']),
                'prev_sent': prev_sent,
                'text': row['text'],
                'next_sent': next_sent,
                'context_window': ctx_window,
            })

        queries_out.append({
            'query_id': q['query_id'],
            'query_idx': int(q['query_idx']),
            'doc': q_doc,
            'section': q_sec,
            'para_idx': q_para_idx,
            'fold': int(q['fold']),
            'in_mv94_b2_slice': bool(q['in_mv94_b2_slice']),
            'query_text': str(q['query_text']),
            'remaining_eval_idxs': [int(x) for x in q['remaining_eval_idxs']],
            'pos_eval_idxs': [int(x) for x in q['pos_eval_idxs']],
            'stage1_top_k_eval_idxs': [int(x) for x in q['stage1_top_k_eval_idxs']],
            'ctx40_candidates': ctx40_cands,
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
        'top_k_ctx40': TOP_K_CTX40,
        'shuffle_seed': SHUFFLE_SEED,
        'context_leakage_audit': {
            'n_candidates_total': n_cands_total,
            'n_candidates_same_para_as_query': n_cands_same_para_as_query,
            'n_neighbors_from_query_para': n_neighbors_from_query_para,
            'n_neighbors_matching_remaining_eval_idxs': n_neighbors_matching_remaining,
            'n_candidates_with_prev_or_next': n_cands_with_prev_or_next,
            'n_pos_with_prev_or_next': n_pos_with_prev_or_next,
        },
        'queries': queries_out,
    }
    ood._atomic_json(out / 'context_manifest.json', manifest)
    return manifest


# --- Step 2b: Dual Local-LLM Context-Enriched Top-40 Listwise Reranking ------------------------------------------

def rerank(
    model_arm: str,
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    mv112_dir: Path = MV112_DIR,
    units_path: Path = UNITS_PATH,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    base_url: str | None = None,
    model: str | None = None,
    allow_loopback_test: bool = False,
    backoff_base: float = 1.0,
) -> dict:
    """Step 2b: Query local LLM for blinded context-enriched top-40 listwise reranking with resumable journal."""
    if model_arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model_arm {model_arm!r}; expected one of {list(MODEL_ARMS)}')
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv104_dir=mv104_dir,
        mv110_dir=mv110_dir,
        mv112_dir=mv112_dir,
        units_path=units_path,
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

    manifest = mtm._load_json(out / 'context_manifest.json', 'mv119/context_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: context_manifest.json freeze_sha256 mismatch')

    journal_path = out / f'ctx40_rerank_{model_arm}.jsonl'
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
        k = len(item['ctx40_candidates'])
        sys_p = RERANK_SYSTEM_PROMPT
        usr_p = format_rerank_prompt(item)
        schema = build_rerank_json_schema(k)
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
    ood._atomic_json(out / f'rerank_summary_{model_arm}.json', summary)
    return summary


# --- Step 2c: 5-Fold OOF Two-Layer Fusion, Parity Locks, Evaluation & Exhaustive 3-Axis Verdicts ----------------

def _wratio_fn(num: np.ndarray, den: np.ndarray):
    """Weighted ratio statistic for cluster bootstrap (returns 0.0 if denominator sum == 0)."""
    def _fn(w: np.ndarray) -> float:
        d = float(np.dot(w, den))
        return float(np.dot(w, num) / d) if d > 0.0 else 0.0
    return _fn


def _per_query_metrics_ctx40(
    ranked_eval_idxs: list[int],
    pos_set: set[int],
    r21_40_pos_set: set[int],
    query_doc_sec: tuple[str, str],
    eval_rows: list[dict],
) -> tuple[dict[str, float], int, int]:
    """Compute retrieval metrics + rank-21..40 recovery numerator/denominator on one query."""
    base = mv112._per_query_metrics_k40(ranked_eval_idxs, pos_set, query_doc_sec, eval_rows)
    top5 = set(ranked_eval_idxs[:5])
    r21_40_den = len(r21_40_pos_set)
    r21_40_num = sum(1 for ei in r21_40_pos_set if ei in top5)
    base['ranks_21_to_40_recovery_rate'] = (
        float(r21_40_num) / float(r21_40_den) if r21_40_den > 0 else 0.0
    )
    return base, r21_40_num, r21_40_den


def _eval_slice(
    indices: list[int],
    query_docs: list[str],
    all_docs: list[str],
    arm_metrics: dict[str, dict[str, np.ndarray]],
    arm_r21_40_num: dict[str, np.ndarray],
    r21_40_den: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> dict:
    s_docs = [query_docs[i] for i in indices]
    den_sl = r21_40_den[indices]
    arms_out: dict[str, dict] = {}
    r21_40_counts: dict[str, dict[str, int]] = {}
    for a_idx, arm in enumerate(ALL_ARMS):
        arms_out[arm] = {}
        for m_idx, mk in enumerate(METRIC_KEYS):
            if mk == 'ranks_21_to_40_recovery_rate':
                num_sl = arm_r21_40_num[arm][indices]
                arms_out[arm][mk] = slow._cluster_boot_stat(
                    s_docs, all_docs, _wratio_fn(num_sl, den_sl), draws=draws, seed=seed + a_idx * 10 + m_idx,
                )
            else:
                vals = arm_metrics[arm][mk][indices]
                arms_out[arm][mk] = slow._cluster_boot_stat(
                    s_docs, all_docs, mv104._wmean_fn(vals), draws=draws, seed=seed + a_idx * 10 + m_idx,
                )
        r21_40_counts[arm] = {
            'n_r21_40_pos_recovered_top5': int(np.sum(arm_r21_40_num[arm][indices])),
            'n_r21_40_pos_total': int(np.sum(den_sl)),
            'n_queries_with_r21_40_pos': int(np.sum(den_sl > 0.0)),
        }

    delta_pairs = (
        tuple((arm, ref_arm) for arm in EVAL_ARMS for ref_arm in DELTA_REF_ARMS)
        + (
            ('ctx40_rerank_2m_qwen', 'mv110_evprior_rerank_2m_qwen'),
            ('two_layer_ctx40_2m_oof', 'ctx40_rerank_2m_qwen'),
        )
    )
    deltas_out: dict[str, dict] = {}
    for d_idx, (arm_a, arm_b) in enumerate(delta_pairs):
        key = f'{arm_a}_minus_{arm_b}'
        deltas_out[key] = {}
        for m_idx, mk in enumerate(DELTA_METRIC_KEYS):
            diff = arm_metrics[arm_a][mk][indices] - arm_metrics[arm_b][mk][indices]
            deltas_out[key][mk] = slow._cluster_boot_stat(
                s_docs, all_docs, mv104._wmean_fn(diff), draws=draws, seed=seed + 500 + d_idx * 10 + m_idx,
            )

    return {
        'n_queries': len(indices),
        'arms': arms_out,
        'deltas': deltas_out,
        'ranks_21_to_40_counts': r21_40_counts,
    }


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

    # Axis 1: g07_2_ctx40_rescue_bar_verdict
    rescues = False
    beats_both = False
    for arm in PRIMARY_ARMS:
        fig, lo = _r5_stat(all_arms, arm)
        if fig is not None and fig >= G07_2_RECALL_AT_5_BAR and lo is not None and lo >= G07_2_RECALL_AT_5_CI_LO_BAR:
            rescues = True
        d110_lo = _delta_r5_lo(f'{arm}_minus_mv110_two_layer_evprior_qwen38_oof')
        d112_lo = _delta_r5_lo(f'{arm}_minus_mv112_two_layer_evprior_xenc_qwen2m_oof')
        if d110_lo is not None and d110_lo > 0.0 and d112_lo is not None and d112_lo > 0.0:
            beats_both = True

    if rescues:
        v_rescue = 'rescues_g07_2_bar'
    elif beats_both:
        v_rescue = 'beats_mv110_and_mv112_below_bar'
    else:
        v_rescue = 'no_gain_over_mv110_and_mv112'

    # Axis 2: g07_2_ctx40_vs_bare_top20_verdict
    d_bare_lo = _delta_r5_lo('ctx40_rerank_2m_qwen_minus_mv110_evprior_rerank_2m_qwen')
    if d_bare_lo is not None and d_bare_lo > 0.0:
        v_bare = 'ctx40_beats_bare_top20_significantly'
    else:
        v_bare = 'ctx40_neutral_or_worse_than_bare_top20'

    # Axis 3: g07_2_ctx40_b2_slice_verdict
    b2_clears = any(
        (fig := _r5_stat(b2_arms, arm)[0]) is not None and fig >= G07_2_RECALL_AT_5_BAR
        for arm in PRIMARY_ARMS
    )
    v_b2 = 'b2_slice_clears_g07_2_bar' if b2_clears else 'b2_slice_below_g07_2_bar'

    return {
        'g07_2_ctx40_rescue_bar_verdict': v_rescue,
        'g07_2_ctx40_vs_bare_top20_verdict': v_bare,
        'g07_2_ctx40_b2_slice_verdict': v_b2,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    mv112_dir: Path = MV112_DIR,
    units_path: Path = UNITS_PATH,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2c: Evaluate all baselines, 6 primary ctx40 arms, and diagnostic arm with <= 1e-12 parity locks."""
    out = Path(out)
    mv104_dir = Path(mv104_dir)
    mv110_dir = Path(mv110_dir)
    mv112_dir = Path(mv112_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv104_dir=mv104_dir,
        mv110_dir=mv110_dir,
        mv112_dir=mv112_dir,
        units_path=units_path,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest = mtm._load_json(out / 'context_manifest.json', 'mv119/context_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: context_manifest.json freeze_sha256 mismatch')

    eval_rows, all_docs, _, _ = _load_mv84_eval_rows_and_frames(mv84_dir)
    if list(manifest.get('all_docs') or []) != all_docs:
        raise SystemExit('refused: all_docs mismatch between context_manifest.json and mv84')

    man110 = mtm._load_json(mv110_dir / 'candidates_manifest.json', 'mv110/candidates_manifest.json')
    man112 = mtm._load_json(mv112_dir / 'candidates_manifest.json', 'mv112/candidates_manifest.json')
    oof112 = mtm._load_json(mv112_dir / 'oof_xenc_scores.json', 'mv112/oof_xenc_scores.json')
    res104 = mtm._load_json(mv104_dir / 'results.json', 'mv104/results.json')
    res110 = mtm._load_json(mv110_dir / 'results.json', 'mv110/results.json')
    res112 = mtm._load_json(mv112_dir / 'results.json', 'mv112/results.json')

    queries = manifest['queries']
    q110_list = man110['queries']
    q112_list = man112['queries']
    if len(queries) != len(q110_list) or len(queries) != len(q112_list):
        raise SystemExit('refused: query count mismatch across manifests')

    journals_110: dict[str, dict[str, dict]] = {}
    journals_119: dict[str, dict[str, dict]] = {}
    for arm in MODEL_ARMS:
        journals_110[arm] = mv96._load_ok_journal(mv110_dir / f'rerank_{arm}.jsonl', f'mv110/rerank_{arm}.jsonl')
        journals_119[arm] = mv96._load_ok_journal(out / f'ctx40_rerank_{arm}.jsonl', f'mv119/ctx40_rerank_{arm}.jsonl')
        for q in queries:
            qid = q['query_id']
            if qid not in journals_110[arm]:
                raise SystemExit(f'refused: missing MV-110 ok rerank journal entry for {arm} on {qid}')
            if qid not in journals_119[arm]:
                raise SystemExit(f'refused: missing MV-119 ok ctx40_rerank journal entry for {arm} on {qid}')

    n_q = len(queries)
    arm_metrics: dict[str, dict[str, np.ndarray]] = {
        arm: {mk: np.zeros(n_q, dtype=np.float64) for mk in METRIC_KEYS}
        for arm in ALL_ARMS
    }
    arm_r21_40_num: dict[str, np.ndarray] = {arm: np.zeros(n_q, dtype=np.float64) for arm in ALL_ARMS}
    r21_40_den = np.zeros(n_q, dtype=np.float64)

    X110_q38_list: list[np.ndarray] = []
    X110_2m_list: list[np.ndarray] = []
    y110_list: list[np.ndarray] = []
    top20_eis_per_q: list[list[int]] = []

    X112_2m_list: list[np.ndarray] = []
    X119_q4_list: list[np.ndarray] = []
    X119_q38_list: list[np.ndarray] = []
    X119_2m_list: list[np.ndarray] = []
    X119_plus_110_list: list[np.ndarray] = []
    y40_list: list[np.ndarray] = []
    top40_eis_per_q: list[list[int]] = []
    s1_map_per_q: list[dict[int, float]] = []
    r21_40_sets_per_q: list[set[int]] = []
    q_folds: list[int] = []

    oof112_q_map = oof112.get('queries') or {}

    def _record_arm(arm: str, q_idx: int, ranked: list[int], pos_set: set[int], r21_40_set: set[int], q_doc_sec: tuple[str, str]) -> None:
        ms, num, _ = _per_query_metrics_ctx40(ranked, pos_set, r21_40_set, q_doc_sec, eval_rows)
        for mk in METRIC_KEYS:
            arm_metrics[arm][mk][q_idx] = ms[mk]
        arm_r21_40_num[arm][q_idx] = float(num)

    for q_idx, (q, q110, q112) in enumerate(zip(queries, q110_list, q112_list)):
        qid = q['query_id']
        if q110['query_id'] != qid or q112['query_id'] != qid:
            raise SystemExit(f'refused: query_id alignment mismatch at index {q_idx}')
        pos_set = {int(x) for x in q['pos_eval_idxs']}
        q_doc_sec = (q['doc'], q['section'])
        q_folds.append(int(q['fold']))

        top40_stage1 = [int(x) for x in q112['stage1_top_k_eval_idxs']]
        top40_cands_ctx = q['ctx40_candidates']
        top40_eis = [int(c['eval_idx']) for c in top40_cands_ctx]
        top40_set = set(top40_eis)
        ev_by_ei = {int(c['eval_idx']): float(c['stage1_oof_score']) for c in top40_cands_ctx}
        s1_map_per_q.append(ev_by_ei)
        top40_eis_per_q.append(top40_eis)

        top20_cands = q110['rerank_candidates']
        top20_eis = [int(c['eval_idx']) for c in top20_cands]
        top20_set = set(top20_eis)
        top20_eis_per_q.append(top20_eis)

        r21_40_set = {ei for ei in pos_set if ei in top40_set and ei not in top20_set}
        r21_40_sets_per_q.append(r21_40_set)
        r21_40_den[q_idx] = float(len(r21_40_set))

        # 1. Baseline: mv104_evprior_oof (top-40 order matches Stage-1 exact ranking)
        _record_arm('mv104_evprior_oof', q_idx, top40_stage1, pos_set, r21_40_set, q_doc_sec)

        # 2. Reconstruct MV-110 top-20 rerank features & mv110_evprior_rerank_2m_qwen
        p4_110 = journals_110['qwen4_35b'][qid]
        p38_110 = journals_110['qwen38_27b'][qid]
        r_q4_110 = mv110._rank_single_model_candidates(top20_cands, p4_110)
        r_q38_110 = mv110._rank_single_model_candidates(top20_cands, p38_110)
        r_2m_110 = mv110._rank_borda_2m(r_q4_110, r_q38_110, ev_by_ei)
        tail20_in_40 = [ei for ei in top40_stage1 if ei not in top20_set]
        _record_arm('mv110_evprior_rerank_2m_qwen', q_idx, r_2m_110 + tail20_in_40, pos_set, r21_40_set, q_doc_sec)

        rank_q4_110 = {ei: r for r, ei in enumerate(r_q4_110, start=1)}
        rank_q38_110 = {ei: r for r, ei in enumerate(r_q38_110, start=1)}
        sc_q4_110 = {
            int(c['eval_idx']): float(p4_110['support_scores'][str(i)]) / 10.0
            for i, c in enumerate(top20_cands, start=1)
        }
        sc_q38_110 = {
            int(c['eval_idx']): float(p38_110['support_scores'][str(i)]) / 10.0
            for i, c in enumerate(top20_cands, start=1)
        }
        s1_20 = np.asarray([ev_by_ei[ei] for ei in top20_eis], dtype=np.float64)
        rr_q4_20 = np.asarray([1.0 / float(rank_q4_110[ei]) for ei in top20_eis], dtype=np.float64)
        ns_q4_20 = np.asarray([sc_q4_110[ei] for ei in top20_eis], dtype=np.float64)
        rr_q38_20 = np.asarray([1.0 / float(rank_q38_110[ei]) for ei in top20_eis], dtype=np.float64)
        ns_q38_20 = np.asarray([sc_q38_110[ei] for ei in top20_eis], dtype=np.float64)
        X110_q38_list.append(np.column_stack([s1_20, rr_q38_20, ns_q38_20]))
        X110_2m_list.append(np.column_stack([s1_20, rr_q4_20, ns_q4_20, rr_q38_20, ns_q38_20]))
        y110_list.append(np.asarray([1.0 if ei in pos_set else 0.0 for ei in top20_eis], dtype=np.float64))

        # 3. Reconstruct MV-112 top-40 feature matrix
        oof_entry = oof112_q_map.get(qid)
        if not isinstance(oof_entry, dict):
            raise SystemExit(f'refused: missing mv112 oof_xenc_scores entry for {qid}')
        xenc_by_ei = {int(rec['eval_idx']): float(rec['xenc_logit']) for rec in (oof_entry.get('candidates') or [])}
        if set(xenc_by_ei.keys()) != top40_set:
            raise SystemExit(f'refused: mv112 oof_xenc_scores candidate set mismatch for {qid}')

        s1_40 = np.asarray([ev_by_ei[ei] for ei in top40_eis], dtype=np.float64)
        xenc_40 = np.asarray([xenc_by_ei[ei] for ei in top40_eis], dtype=np.float64)
        in_top20_40 = np.asarray([1.0 if ei in top20_set else 0.0 for ei in top40_eis], dtype=np.float64)
        mv110_q4_rr_40 = np.asarray(
            [(1.0 / float(rank_q4_110[ei])) if ei in rank_q4_110 else 0.0 for ei in top40_eis],
            dtype=np.float64,
        )
        mv110_q38_rr_40 = np.asarray(
            [(1.0 / float(rank_q38_110[ei])) if ei in rank_q38_110 else 0.0 for ei in top40_eis],
            dtype=np.float64,
        )
        X112_2m_list.append(np.column_stack([s1_40, xenc_40, in_top20_40, mv110_q4_rr_40, mv110_q38_rr_40]))
        y40_list.append(np.asarray([1.0 if ei in pos_set else 0.0 for ei in top40_eis], dtype=np.float64))

        # 4. MV-119 ctx40 rerank arms (qwen4_35b, qwen38_27b, 2m Borda)
        p4_119 = journals_119['qwen4_35b'][qid]
        p38_119 = journals_119['qwen38_27b'][qid]
        r_q4_119 = _rank_single_model_candidates(top40_cands_ctx, p4_119)
        r_q38_119 = _rank_single_model_candidates(top40_cands_ctx, p38_119)
        r_2m_119 = mv110._rank_borda_2m(r_q4_119, r_q38_119, ev_by_ei)

        _record_arm('ctx40_rerank_qwen4_35b', q_idx, r_q4_119, pos_set, r21_40_set, q_doc_sec)
        _record_arm('ctx40_rerank_qwen38_27b', q_idx, r_q38_119, pos_set, r21_40_set, q_doc_sec)
        _record_arm('ctx40_rerank_2m_qwen', q_idx, r_2m_119, pos_set, r21_40_set, q_doc_sec)

        rank_q4_119 = {ei: r for r, ei in enumerate(r_q4_119, start=1)}
        rank_q38_119 = {ei: r for r, ei in enumerate(r_q38_119, start=1)}
        cid_to_ei = {i: int(c['eval_idx']) for i, c in enumerate(top40_cands_ctx, start=1)}
        sc_q4_119 = {cid_to_ei[int(it['candidate_id'])]: float(it['support_score']) for it in p4_119['ranked_supports']}
        sc_q38_119 = {cid_to_ei[int(it['candidate_id'])]: float(it['support_score']) for it in p38_119['ranked_supports']}

        rr_q4_ctx = np.asarray([1.0 / float(rank_q4_119[ei]) for ei in top40_eis], dtype=np.float64)
        sc_q4_ctx = np.asarray([sc_q4_119.get(ei, 0.0) for ei in top40_eis], dtype=np.float64)
        in10_q4_ctx = np.asarray([1.0 if ei in sc_q4_119 else 0.0 for ei in top40_eis], dtype=np.float64)

        rr_q38_ctx = np.asarray([1.0 / float(rank_q38_119[ei]) for ei in top40_eis], dtype=np.float64)
        sc_q38_ctx = np.asarray([sc_q38_119.get(ei, 0.0) for ei in top40_eis], dtype=np.float64)
        in10_q38_ctx = np.asarray([1.0 if ei in sc_q38_119 else 0.0 for ei in top40_eis], dtype=np.float64)

        X119_q4_list.append(np.column_stack([s1_40, rr_q4_ctx, sc_q4_ctx, in10_q4_ctx]))
        X119_q38_list.append(np.column_stack([s1_40, rr_q38_ctx, sc_q38_ctx, in10_q38_ctx]))
        X119_2m_list.append(np.column_stack([
            s1_40, rr_q4_ctx, sc_q4_ctx, in10_q4_ctx, rr_q38_ctx, sc_q38_ctx, in10_q38_ctx,
        ]))
        X119_plus_110_list.append(np.column_stack([
            s1_40, rr_q4_ctx, sc_q4_ctx, in10_q4_ctx, rr_q38_ctx, sc_q38_ctx, in10_q38_ctx,
            in_top20_40, mv110_q4_rr_40, mv110_q38_rr_40,
        ]))

    # Reconstruct MV-110 two-layer baselines (top-20)
    for b_arm, X_list in (
        ('mv110_two_layer_evprior_qwen38_oof', X110_q38_list),
        ('mv110_two_layer_evprior_2m_oof', X110_2m_list),
    ):
        probs_per_q, _ = mv110._fit_two_layer_oof(X_list, y110_list, q_folds, arm_name=b_arm, n_folds=N_FOLDS)
        for q_idx, (q, probs) in enumerate(zip(queries, probs_per_q)):
            top20_eis = top20_eis_per_q[q_idx]
            ev_by_ei = s1_map_per_q[q_idx]
            order = sorted(
                range(len(top20_eis)),
                key=lambda i: (-float(probs[i]), -float(ev_by_ei[top20_eis[i]]), int(top20_eis[i])),
            )
            top_ranked = [top20_eis[i] for i in order]
            top20_set = set(top20_eis)
            tail20_in_40 = [ei for ei in q['stage1_top_k_eval_idxs'] if ei not in top20_set]
            _record_arm(
                b_arm, q_idx, top_ranked + tail20_in_40,
                {int(x) for x in q['pos_eval_idxs']}, r21_40_sets_per_q[q_idx], (q['doc'], q['section']),
            )

    # Reconstruct MV-112 baseline (top-40)
    probs112_per_q, _ = mv110._fit_two_layer_oof(
        X112_2m_list, y40_list, q_folds, arm_name='mv112_two_layer_evprior_xenc_qwen2m_oof', n_folds=N_FOLDS,
    )
    for q_idx, (q, probs) in enumerate(zip(queries, probs112_per_q)):
        top40_eis = top40_eis_per_q[q_idx]
        ev_by_ei = s1_map_per_q[q_idx]
        order = sorted(
            range(len(top40_eis)),
            key=lambda i: (-float(probs[i]), -float(ev_by_ei[top40_eis[i]]), int(top40_eis[i])),
        )
        _record_arm(
            'mv112_two_layer_evprior_xenc_qwen2m_oof', q_idx, [top40_eis[i] for i in order],
            {int(x) for x in q['pos_eval_idxs']}, r21_40_sets_per_q[q_idx], (q['doc'], q['section']),
        )

    all_idx = list(range(n_q))
    b2_idx = [i for i, q in enumerate(queries) if q['in_mv94_b2_slice']]

    # Parity check <= 1e-12 vs MV-104 results.json
    mv104_checks: dict[str, dict[str, float]] = {}
    mv104_max_diff = 0.0
    for slice_name, sl_idx in (('all_eligible', all_idx), ('mv94_b2_74_slice', b2_idx)):
        ref_arm = (
            ((res104.get('part_a') or {}).get(slice_name) or {})
            .get('arms', {})
            .get('hybrid_bge_bm25_evprior_oof', {})
        )
        obs = float(np.mean(arm_metrics['mv104_evprior_oof']['recall_at_5'][sl_idx])) if sl_idx else float('nan')
        ref = _finite_float((ref_arm.get('recall_at_5') or {}).get('figure'))
        if ref is None or not math.isfinite(obs):
            raise SystemExit(f'refused: missing/non-finite MV-104 parity reference for {slice_name}.recall_at_5')
        diff = abs(obs - ref)
        mv104_max_diff = max(mv104_max_diff, diff)
        mv104_checks[f'{slice_name}.hybrid_bge_bm25_evprior_oof.recall_at_5'] = {
            'observed': obs, 'mv104_ref': ref, 'abs_diff': diff,
        }
        if diff > PARITY_ATOL:
            raise SystemExit(f'refused: MV-104 parity mismatch on {slice_name}.recall_at_5 ({diff:.3e} > {PARITY_ATOL:.1e})')
    mv104_parity = {'ok': True, 'atol': PARITY_ATOL, 'max_abs_diff': mv104_max_diff, 'checks': mv104_checks}

    # Parity check <= 1e-12 vs MV-110 results.json
    mv110_checks: dict[str, dict[str, float]] = {}
    mv110_max_diff = 0.0
    for slice_name, sl_idx in (('all_eligible', all_idx), ('mv94_b2_74_slice', b2_idx)):
        ref_arms_map = ((res110.get('slices') or {}).get(slice_name) or {}).get('arms') or {}
        for local_arm, ref_arm_name in (
            ('mv110_evprior_rerank_2m_qwen', 'evprior_rerank_2m_qwen'),
            ('mv110_two_layer_evprior_qwen38_oof', 'two_layer_evprior_qwen38_oof'),
            ('mv110_two_layer_evprior_2m_oof', 'two_layer_evprior_2m_oof'),
        ):
            ref_arm = ref_arms_map.get(ref_arm_name) or {}
            for m_name in ('recall_at_5', 'ndcg_at_5'):
                obs = float(np.mean(arm_metrics[local_arm][m_name][sl_idx])) if sl_idx else float('nan')
                ref = _finite_float((ref_arm.get(m_name) or {}).get('figure'))
                if ref is None or not math.isfinite(obs):
                    raise SystemExit(f'refused: missing/non-finite MV-110 parity reference for {slice_name}.{ref_arm_name}.{m_name}')
                diff = abs(obs - ref)
                mv110_max_diff = max(mv110_max_diff, diff)
                mv110_checks[f'{slice_name}.{ref_arm_name}.{m_name}'] = {
                    'observed': obs, 'mv110_ref': ref, 'abs_diff': diff,
                }
                if diff > PARITY_ATOL:
                    raise SystemExit(
                        f'refused: MV-110 parity mismatch on {slice_name}.{ref_arm_name}.{m_name} ({diff:.3e} > {PARITY_ATOL:.1e})'
                    )
    mv110_parity = {'ok': True, 'atol': PARITY_ATOL, 'max_abs_diff': mv110_max_diff, 'checks': mv110_checks}

    # Parity check <= 1e-12 vs MV-112 results.json
    mv112_checks: dict[str, dict[str, float]] = {}
    mv112_max_diff = 0.0
    for slice_name, sl_idx in (('all_eligible', all_idx), ('mv94_b2_74_slice', b2_idx)):
        ref_arm = (
            ((res112.get('slices') or {}).get(slice_name) or {})
            .get('arms', {})
            .get('two_layer_evprior_xenc_qwen2m_oof', {})
        )
        for m_name in ('recall_at_5', 'ndcg_at_5'):
            obs = float(np.mean(arm_metrics['mv112_two_layer_evprior_xenc_qwen2m_oof'][m_name][sl_idx])) if sl_idx else float('nan')
            ref = _finite_float((ref_arm.get(m_name) or {}).get('figure'))
            if ref is None or not math.isfinite(obs):
                raise SystemExit(f'refused: missing/non-finite MV-112 parity reference for {slice_name}.two_layer_evprior_xenc_qwen2m_oof.{m_name}')
            diff = abs(obs - ref)
            mv112_max_diff = max(mv112_max_diff, diff)
            mv112_checks[f'{slice_name}.two_layer_evprior_xenc_qwen2m_oof.{m_name}'] = {
                'observed': obs, 'mv112_ref': ref, 'abs_diff': diff,
            }
            if diff > PARITY_ATOL:
                raise SystemExit(
                    f'refused: MV-112 parity mismatch on {slice_name}.two_layer_evprior_xenc_qwen2m_oof.{m_name} ({diff:.3e} > {PARITY_ATOL:.1e})'
                )
    mv112_parity = {'ok': True, 'atol': PARITY_ATOL, 'max_abs_diff': mv112_max_diff, 'checks': mv112_checks}

    # Fit 4 strictly doc-held-out 5-fold L2-logistic MV-119 two-layer fusion arms (3 primary + 1 diagnostic)
    two_layer_fold_info: dict[str, dict] = {}
    for tl_arm, X_list in (
        ('two_layer_ctx40_qwen4_oof', X119_q4_list),
        ('two_layer_ctx40_qwen38_oof', X119_q38_list),
        ('two_layer_ctx40_2m_oof', X119_2m_list),
        ('two_layer_ctx40_plus_mv110_2m_oof', X119_plus_110_list),
    ):
        probs_per_q, f_info = mv110._fit_two_layer_oof(X_list, y40_list, q_folds, arm_name=tl_arm, n_folds=N_FOLDS)
        two_layer_fold_info[tl_arm] = f_info
        for q_idx, (q, probs) in enumerate(zip(queries, probs_per_q)):
            top40_eis = top40_eis_per_q[q_idx]
            ev_by_ei = s1_map_per_q[q_idx]
            order = sorted(
                range(len(top40_eis)),
                key=lambda i: (-float(probs[i]), -float(ev_by_ei[top40_eis[i]]), int(top40_eis[i])),
            )
            _record_arm(
                tl_arm, q_idx, [top40_eis[i] for i in order],
                {int(x) for x in q['pos_eval_idxs']}, r21_40_sets_per_q[q_idx], (q['doc'], q['section']),
            )

    q_docs = [q['doc'] for q in queries]
    slices_res = {
        'all_eligible': _eval_slice(
            all_idx, q_docs, all_docs, arm_metrics, arm_r21_40_num, r21_40_den,
            draws=bootstrap_draws, seed=BOOT_SEED,
        ),
        'mv94_b2_74_slice': _eval_slice(
            b2_idx, q_docs, all_docs, arm_metrics, arm_r21_40_num, r21_40_den,
            draws=bootstrap_draws, seed=BOOT_SEED + 1000,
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
        'context_leakage_audit': manifest['context_leakage_audit'],
        'mv104_parity': mv104_parity,
        'mv110_parity': mv110_parity,
        'mv112_parity': mv112_parity,
        'two_layer_oof_fold_info': two_layer_fold_info,
        'slices': slices_res,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='MV-119: D-112 G-07.2 context-enriched top-40 support retrieval rescue.')
    sub = ap.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv104-dir', type=Path, default=MV104_DIR)
        p.add_argument('--mv110-dir', type=Path, default=MV110_DIR)
        p.add_argument('--mv112-dir', type=Path, default=MV112_DIR)
        p.add_argument('--units-path', type=Path, default=UNITS_PATH)
        p.add_argument('--record', type=Path, default=RECORD)

    _add_common(sub.add_parser('freeze'))

    p_vf = sub.add_parser('verify-freeze')
    _add_common(p_vf)
    p_vf.add_argument('--allow-step2-outputs', action='store_true')

    _add_common(sub.add_parser('build-context'))

    p_rr = sub.add_parser('rerank')
    _add_common(p_rr)
    p_rr.add_argument('--model-arm', choices=list(MODEL_ARMS), required=True)
    p_rr.add_argument('--base-url', default=None)
    p_rr.add_argument('--model', default=None)

    p_ev = sub.add_parser('evaluate')
    _add_common(p_ev)
    p_ev.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = ap.parse_args(argv)

    if args.cmd == 'freeze':
        res = freeze(
            mv84_dir=args.mv84_dir,
            mv104_dir=args.mv104_dir,
            mv110_dir=args.mv110_dir,
            mv112_dir=args.mv112_dir,
            units_path=args.units_path,
            out=args.out,
            record_path=args.record,
        )
        print(json.dumps({
            'ok': True,
            'row': res['row'],
            'gate': res['gate'],
            'step2_run': res['step2_run'],
            'upstream_files': sum(len(v) for v in res['upstream_sha256'].values()),
        }, indent=2))
        return 0

    if args.cmd == 'verify-freeze':
        res = verify_freeze(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv104_dir=args.mv104_dir,
            mv110_dir=args.mv110_dir,
            mv112_dir=args.mv112_dir,
            units_path=args.units_path,
            record_path=args.record,
            allow_step2_outputs=args.allow_step2_outputs,
        )
        print(json.dumps({
            'ok': res['ok'],
            'row': res['row'],
            'gate': res['gate'],
            'freeze_sha256': res['freeze_sha256'],
            'record_sha256': res['record_sha256'],
            'files': res['files'],
        }, indent=2))
        return 0

    if args.cmd == 'build-context':
        res = build_context(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv104_dir=args.mv104_dir,
            mv110_dir=args.mv110_dir,
            mv112_dir=args.mv112_dir,
            units_path=args.units_path,
            record_path=args.record,
        )
        print(json.dumps({
            'ok': True,
            'n_all_eligible': res['n_all_eligible'],
            'n_mv94_b2_slice': res['n_mv94_b2_slice'],
            'context_leakage_audit': res['context_leakage_audit'],
        }, indent=2))
        return 0

    if args.cmd == 'rerank':
        res = rerank(
            model_arm=args.model_arm,
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv104_dir=args.mv104_dir,
            mv110_dir=args.mv110_dir,
            mv112_dir=args.mv112_dir,
            units_path=args.units_path,
            record_path=args.record,
            base_url=args.base_url,
            model=args.model,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == 'evaluate':
        res = evaluate(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv104_dir=args.mv104_dir,
            mv110_dir=args.mv110_dir,
            mv112_dir=args.mv112_dir,
            units_path=args.units_path,
            record_path=args.record,
            bootstrap_draws=args.bootstrap_draws,
        )
        print(json.dumps({
            'ok': True,
            'mv104_parity_max_diff': res['mv104_parity']['max_abs_diff'],
            'mv110_parity_max_diff': res['mv110_parity']['max_abs_diff'],
            'mv112_parity_max_diff': res['mv112_parity']['max_abs_diff'],
            'verdicts': res['verdicts'],
        }, indent=2))
        return 0

    raise SystemExit(f'unknown command: {args.cmd}')


if __name__ == '__main__':
    raise SystemExit(main())
