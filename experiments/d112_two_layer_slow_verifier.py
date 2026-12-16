"""MV-94: D-112 Two-Layer Slow-Layer Local LLM Verifier Discovery (G-05 Misplaced-Move & G-07.3 Unsupported-Claim).

Tests end-to-end whether docs/architecture.md §§5.5 & 6's two-layer architecture (fast-layer candidate
funnel -> slow-layer local LLM verifier ``c0.gemma-26b`` via ``$GQ_MODEL``, temperature 0.0, $0.00 USD,
100% offline/local under ``gq`` + D-089 unload) operationally rescues the two fast-layer shortfalls proved
by audited MV-93 (PR #1560: ``placement_unrescued_confirm_slow_layer`` and
``unsupported_still_high_volume_needs_slow_layer``), while keeping private ``test_half`` completely untouched.

Strictly LLM-built/provisional (D-012, D-023, D-034, D-039, D-069, D-081, D-089, D-091, D-102, D-108,
D-110, D-112, D-115, I9) — NOT a G-05 or G-07 pass, NOT MV-46's final operator-edited scheme, carries zero
expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 13 pinned upstream
artifacts as raw bytes and verify structural metadata/index/fold/bijection integrity. They NEVER inspect
or summarize any real-data role labels, mark labels, prediction probabilities, corpus text, vector values,
or mv90/mv91/mv93 results.json contents, NEVER call ``numpy.load``, and send 0 LLM requests ($0.00 USD).
Step 1 writes strictly 1 private file: ``/work/embed-write/output/moves/mv94-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 / G-07 pass::

    python -m experiments.d112_two_layer_slow_verifier freeze --out /work/embed-write/output/moves/mv94-r313
    python -m experiments.d112_two_layer_slow_verifier verify-freeze --out /work/embed-write/output/moves/mv94-r313
    python -m experiments.d112_two_layer_slow_verifier build-funnel --out /work/embed-write/output/moves/mv94-r313
    python -m experiments.d112_two_layer_slow_verifier verify --out /work/embed-write/output/moves/mv94-r313
    python -m experiments.d112_two_layer_slow_verifier evaluate --out /work/embed-write/output/moves/mv94-r313
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_mark_threshold_calibration as d112cal
from experiments import d112_missing_move_discovery as mm
from experiments import d112_placement_discovery as pd
from experiments import d112_placement_rival as pr
from experiments import d116_public_ood_eval as ood
from experiments import membership
from experiments import move_tagger_multi as mtm
from experiments import preregistration
from service.network_guard import NetworkGuardError, NetworkPolicy, check_url

ROW = 'MV-94'
GATE = 'd112_two_layer_slow_verifier'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-two-layer-slow-verifier-v1'

MV84_DIR = rescue.MV84_DIR
MV90_RESULTS_PATH = rescue.MV90_RESULTS_PATH
MV91_RESULTS_PATH = rescue.MV91_RESULTS_PATH
MV93_RESULTS_PATH = Path('/work/embed-write/output/moves/mv93-r313/results.json')
UNITS_PATH = rescue.UNITS_PATH
VECTORS_DIR = rescue.VECTORS_DIR
OUT = Path('/work/embed-write/output/moves/mv94-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = ('funnel_manifest.json', 'part_a_journal.jsonl', 'part_b_journal.jsonl', 'verify_summary.json', 'results.json')

ALLOWED_REMOTE_HOST = '192.168.0.94'
ALLOWED_GATEWAY_PORT = 9292
DEFAULT_GATEWAY_URL = 'http://192.168.0.94:9292'
DEFAULT_GQ_ENV = Path('/work/gpuqueue/.env')
DEFAULT_REPO_ENV = Path('/work/embed-write/.env')

DEFAULT_MODEL_CLAIM = 'llm=gemma-26b'
DEFAULT_MODEL_ALIAS = 'c0.gemma-26b'
TEMPERATURE = 0.0
MAX_TOKENS = 256
PROMPT_MAX_CHARS = 32000
MAX_ATTEMPTS = 3
HTTP_TIMEOUT = 600.0

N_FOLDS = rescue.N_FOLDS
BOOTSTRAP_DRAWS = 2000
PART_A_PERTURB_SEED = rescue.PART_A_PERTURB_SEED  # 91001 verbatim MV-91/MV-93 Task A1
PART_A_INSERT_SEED = rescue.PART_A_INSERT_SEED    # 93001 verbatim MV-93 Task A1
ABLATION_SEED = 94001
PART_A_SEED = 94100
PART_B_SEED = 94200

PART_A_PRIMARY_RECALL_TARGET = 0.65
PART_A_FALLBACK_RECALL_TARGET = 0.60
PART_A_FUNNEL_MAX_ITEMS = 2500

PART_B_ABLATION_MAX_PER_DOC = 5
PART_B_ABLATION_MAX_PAIRS = 120

TWO_LAYER_LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
PARITY_ATOL = rescue.PARITY_ATOL
STD_ATOL = rescue.STD_ATOL
TIE_ATOL = rescue.TIE_ATOL
SLOW_TIEBREAK_EPS = 1e-6

G05_MIN_PRECISION = rescue.G05_MIN_PRECISION
G05_MIN_RECALL = rescue.G05_MIN_RECALL
G05_MAX_FF_PER_DOC = rescue.G05_MAX_FF_PER_DOC
ABLATION_MIN_ROC_AUC = 0.65
ABLATION_MIN_ROC_AUC_CI_LO = 0.55
UNSUPPORTED_MAX_FLAGS_PER_DOC = 10.0

PART_B_REASON_CODES = (
    'supported_in_paragraph',
    'supported_in_section',
    'common_or_methodological_context',
    'empirical_claim_no_citation_or_data',
    'causal_claim_unsubstantiated',
    'generalization_overstated',
    'other',
)

MV93_SHA256: dict[str, str] = {
    'results.json': '4c98a76306ab91c23fb77436b49e5f51f67762ece55aac75c43fe48c1979c5ff',
}
DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    **rescue.DEFAULT_EXPECTED_SHA256,
    'mv93': MV93_SHA256,
}

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 two-layer slow-layer local LLM verifier discovery '
    '(Diagnosing Round 182, D-012, D-115; D-023, D-034, D-039, D-069, D-081, D-089, D-091, D-102, '
    'D-108, D-110, D-112, I9) on D-023-audited MV-84 (6,037 zero-overlap eval sentences / 24 docs / '
    '327 unique sections / 5 verbatim folds) + stored BGE-M3 vectors + pinned MV-90/MV-91/MV-93 results. '
    'NOT a G-05 or G-07 pass and NOT MV-46 final operator-edited scheme; carries zero expert/operator '
    'judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-94 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_llm_lease_and_d089_unload': (
        'Step 2 verify must run under gq -c llm=gemma-26b using $GQ_MODEL and execute D-089 conditional unload on exit.'
    ),
}

PART_A_SYSTEM_PROMPT = (
    'You are an academic writing editor checking paragraph coherence and sentence placement. '
    'You will be given a section divided into numbered paragraphs P1..Pm. Exactly one sentence is wrapped '
    'in <<<TARGET>>> ... <<</TARGET>>>. Judge whether the target sentence is misplaced in its current '
    'paragraph and would clearly fit better in a different paragraph of this section.\n'
    'Respond with ONLY a valid JSON object matching this exact schema:\n'
    '{"misplaced": <boolean>, "score": <integer 0..5>, "better_paragraph": <integer 1..m or null>}\n'
    'Scoring rubric: 0 = clearly belongs in its current paragraph; 1 = belongs well; 2 = slightly awkward '
    'but acceptable here; 3 = borderline; 4 = likely misplaced; 5 = clearly misplaced and belongs in another '
    'paragraph. Set "better_paragraph" to the 1-based paragraph number (1..m) where the sentence fits best '
    'if misplaced is true, or null if it belongs in its current paragraph.'
)

PART_A_USER_TEMPLATE = (
    'Section paragraphs (P1..P{n_paragraphs}):\n\n'
    '{paragraphs_block}\n\n'
    'Return ONLY the JSON object with keys "misplaced", "score", and "better_paragraph".'
)

PART_B_SYSTEM_PROMPT = (
    'You are an academic writing editor checking evidential grounding of empirical and causal claims. '
    'You will be given a section with one paragraph wrapped in <<<TARGET_PARAGRAPH>>> ... <<</TARGET_PARAGRAPH>>>. '
    'Judge whether the target paragraph makes an unhedged empirical finding, observation, or causal/mechanistic '
    'claim that lacks supporting evidence (such as a citation, quantitative result, or methodological grounding) '
    'in the target paragraph or its immediate section context.\n'
    'Respond with ONLY a valid JSON object matching this exact schema:\n'
    '{"unsupported": <boolean>, "severity": <integer 0..5>, "reason_code": <string>}\n'
    'Allowed reason_code values: '
    + ', '.join(PART_B_REASON_CODES)
    + '.\n'
    'Severity rubric: 0 = fully supported or no empirical claim; 1 = well grounded; 2 = minor gap; '
    '3 = moderate gap; 4 = clear unsupported empirical/causal claim; 5 = severe unsupported claim needing evidence.'
)

PART_B_USER_TEMPLATE = (
    'Section context:\n\n'
    '{paragraphs_block}\n\n'
    'Return ONLY the JSON object with keys "unsupported", "severity", and "reason_code".'
)

PART_A_JSON_SCHEMA = {
    'name': 'mv94_part_a_placement_verdict',
    'strict': True,
    'schema': {
        'type': 'object',
        'properties': {
            'misplaced': {'type': 'boolean'},
            'score': {'type': 'integer', 'minimum': 0, 'maximum': 5},
            'better_paragraph': {'type': ['integer', 'null']},
        },
        'required': ['misplaced', 'score', 'better_paragraph'],
        'additionalProperties': False,
    },
}

PART_B_JSON_SCHEMA = {
    'name': 'mv94_part_b_unsupported_verdict',
    'strict': True,
    'schema': {
        'type': 'object',
        'properties': {
            'unsupported': {'type': 'boolean'},
            'severity': {'type': 'integer', 'minimum': 0, 'maximum': 5},
            'reason_code': {'type': 'string', 'enum': list(PART_B_REASON_CODES)},
        },
        'required': ['unsupported', 'severity', 'reason_code'],
        'additionalProperties': False,
    },
}

VERDICT_RULES = {
    'two_layer_placement_verdict': {
        'target': 'Part A Task A1 (1:1 perturbed-doc) arms {slow_gemma_score, two_layer_oof} vs fast_bge_centred_loo',
        'two_layer_rescues_placement_to_g05_bar': (
            'slow_gemma_score OR two_layer_oof achieves precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 '
            'AND unperturbed_ff_per_doc_at_r50 <= 1.0'
        ),
        'two_layer_improves_placement_below_g05_bar': (
            'neither clears G-05 bar, AND two_layer_oof beats fast_bge_centred_loo on BOTH '
            'delta_pr_auc (ci_lo > 0.0) AND delta_recall_at_1ff (ci_lo > 0.0)'
        ),
        'slow_layer_fails_to_rescue_placement': 'otherwise',
    },
    'ablation_sensitivity_verdict': {
        'target': 'Part B Sub-task B2 controlled evidence-ablation positive control (intact vs ablated)',
        'ablation_signal_verified': (
            'delta_flag_rate ci_lo > 0.0 AND ablation_roc_auc >= 0.65 AND ablation_roc_auc_ci_lo > 0.55'
        ),
        'ablation_signal_weak_or_null': 'otherwise',
    },
    'two_layer_unsupported_volume_verdict': {
        'target': 'Part B Sub-task B1 unperturbed MV-93 C5_high_conf paragraphs gated on ablation_signal_verified',
        'slow_layer_reduces_unsupported_to_actionable_bar': (
            'ablation_sensitivity_verdict == ablation_signal_verified AND binary unsupported==true flags_per_doc <= 10.0'
        ),
        'slow_layer_severity_gating_reduces_to_actionable_bar': (
            'ablation_sensitivity_verdict == ablation_signal_verified AND severity >= 4 flags_per_doc <= 10.0'
        ),
        'slow_layer_unsupported_unrescued_or_insensitive': 'otherwise',
    },
}


# --- Helpers & D-089 unload snippet -------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(rescue.__file__).name: mtm._sha256_file(rescue.__file__),
        Path(g05.__file__).name: mtm._sha256_file(g05.__file__),
        Path(ood.__file__).name: mtm._sha256_file(ood.__file__),
        Path(mm.__file__).name: mtm._sha256_file(mm.__file__),
        Path(pr.__file__).name: mtm._sha256_file(pr.__file__),
        Path(pd.__file__).name: mtm._sha256_file(pd.__file__),
        Path(d112cal.__file__).name: mtm._sha256_file(d112cal.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(membership.__file__).name: mtm._sha256_file(membership.__file__),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'part_a_perturb': PART_A_PERTURB_SEED,
        'part_a_insert': PART_A_INSERT_SEED,
        'part_b_ablation': ABLATION_SEED,
        'part_a_boot': PART_A_SEED,
        'part_b_boot': PART_B_SEED,
    }


def build_d089_unload_command(
    model_id: str | None = None,
    note: str = 'embed-write MV-94 unload',
    *,
    out: Path = OUT,
) -> str:
    """Return the card-agnostic D-089 conditional llama-swap unload command."""
    if model_id is None:
        summary_path = Path(out) / 'verify_summary.json'
        prefix = (
            'MODEL_ID=$(/work/embed-write/.venv/bin/python -c '
            f'"import json; print(json.load(open(\'{summary_path}\'))[\'model\'])") && '
            '[ -n "$MODEL_ID" ] && '
        )
        target = '"$MODEL_ID"'
    else:
        prefix = ''
        target = model_id
    return (
        f'{prefix}'
        f'/work/gpuqueue/bin/gq run -c llm={target} -e 1m -n "{note}" -- bash -c \''
        'n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); '
        '[ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; '
        '. /work/gpuqueue/.env; '
        'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
        'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"\' _ '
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
    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-94 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_two_layer_slow_verifier verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'build_funnel': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-94 build-funnel" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_two_layer_slow_verifier build-funnel '
            f'--out {out}{rec_flag}'
        ),
        'verify': (
            f'/work/gpuqueue/bin/gq run -c {DEFAULT_MODEL_CLAIM} -e 90m -n "embed-write MV-94 Step 2 verify" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_two_layer_slow_verifier verify '
            f'--out {out}{rec_flag}'
        ),
        'd089_unload': build_d089_unload_command(out=out, note='embed-write MV-94 unload'),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-94 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_two_layer_slow_verifier evaluate '
            f'--out {out}{rec_flag}'
        ),
    }


def _active_lease_id() -> str | None:
    return os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE')


def _read_env_var_from_file(path: Path, keys: tuple[str, ...]) -> str | None:
    if not path.is_file():
        return None
    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        k = k.strip()
        if k.startswith('export '):
            k = k[len('export '):].strip()
        if k in keys:
            val = v.strip().strip('"').strip("'")
            if val:
                return val
    return None


def _resolve_gateway_config(base_url: str | None) -> tuple[str, str | None, bool]:
    """Resolve and validate local-only OpenAI-compatible endpoint URL and optional bearer key."""
    url = (
        base_url
        or os.environ.get('LLAMASWAP_URL')
        or _read_env_var_from_file(DEFAULT_GQ_ENV, ('LLAMASWAP_URL',))
        or DEFAULT_GATEWAY_URL
    ).strip().rstrip('/')
    if url.endswith('/v1'):
        url = url[:-3]
    try:
        check_url(url, NetworkPolicy.allow_remote([ALLOWED_REMOTE_HOST]))
        parts = urlsplit(url)
    except (NetworkGuardError, ValueError) as exc:
        raise SystemExit(f'refused: non-local or invalid endpoint URL: {exc}') from None
    if parts.scheme.lower() not in ('http', 'https'):
        raise SystemExit('refused: endpoint scheme must be http or https')
    host = (parts.hostname or '').lower().rstrip('.')
    is_loopback = host in ('127.0.0.1', 'localhost', '::1')
    is_gateway = host == ALLOWED_REMOTE_HOST
    if not (is_loopback or is_gateway):
        raise SystemExit(f'refused: endpoint host {host!r} is neither loopback nor {ALLOWED_REMOTE_HOST}')
    port = parts.port or (443 if parts.scheme.lower() == 'https' else 80)
    if is_gateway and port != ALLOWED_GATEWAY_PORT:
        raise SystemExit(f'refused: gateway must use port {ALLOWED_GATEWAY_PORT}')
    key = (
        os.environ.get('LLAMASWAP_API_KEY')
        or os.environ.get('LOCAL_LLM_API_KEY')
        or _read_env_var_from_file(DEFAULT_GQ_ENV, ('LLAMASWAP_API_KEY', 'LOCAL_LLM_API_KEY'))
        or _read_env_var_from_file(DEFAULT_REPO_ENV, ('LOCAL_LLM_API_KEY', 'LLAMASWAP_API_KEY'))
    )
    if is_gateway and not key:
        raise SystemExit('refused: LLAMASWAP_API_KEY / LOCAL_LLM_API_KEY missing for gateway')
    return url, (key if is_gateway else None), is_loopback


def _assert_prompt_within_cap(sys_prompt: str, user_prompt: str, *, cap: int = PROMPT_MAX_CHARS) -> int:
    total = len(sys_prompt) + len(user_prompt)
    if total > cap:
        raise SystemExit(f'refused: prompt length {total} exceeds PROMPT_MAX_CHARS={cap}')
    return total


# --- Step 1: verify_inputs, freeze & verify_freeze (ZERO label/pred/text/vector/results reads, ZERO np.load) -----

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 13 pinned upstream files (raw-byte hashes only for mv90/mv91/mv93 results.json)."""
    mv93_results_path = Path(mv93_results_path)
    exp = expected_sha256 or {}
    base_exp = (
        {k: exp[k] for k in ('mv84', 'mv90', 'mv91', 'v3_units', 'v3_vectors') if k in exp}
        if expected_sha256 is not None
        else None
    )
    base_ver = rescue.verify_inputs(
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv91_results_path=mv91_results_path,
        units_path=units_path,
        vectors_dir=vectors_dir,
        expected_sha256=base_exp,
    )
    mv93_sha = pd._verify_file_hashes(
        mv93_results_path.parent, (mv93_results_path.name,), exp.get('mv93'), 'mv93',
    )
    upstream_sha256 = {
        **base_ver['upstream_sha256'],
        'mv93': {mv93_results_path.name: mv93_sha[mv93_results_path.name]},
    }
    return {
        'upstream_sha256': upstream_sha256,
        'role_classes': base_ver['role_classes'],
        'substantive_roles': base_ver['substantive_roles'],
        'mark_names': base_ver['mark_names'],
        'structural_counts': base_ver['structural_counts'],
    }


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: writes strictly freeze.json (+ optional tracked preregistration). ZERO np.load."""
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
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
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
        'not_g07_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'vectors_npy_loaded': False,
        'labels_inspected': False,
        'mv90_results_parsed': False,
        'mv91_results_parsed': False,
        'mv93_results_parsed': False,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'model_spec': {
            'claim': DEFAULT_MODEL_CLAIM,
            'default_alias': DEFAULT_MODEL_ALIAS,
            'model_env': 'GQ_MODEL',
            'temperature': TEMPERATURE,
            'max_tokens': MAX_TOKENS,
            'prompt_max_chars': PROMPT_MAX_CHARS,
            'max_attempts': MAX_ATTEMPTS,
            'http_timeout_s': HTTP_TIMEOUT,
            'smoke_items': 3,
            'd089_unload_required': True,
        },
        'prompts': {
            'part_a_system': PART_A_SYSTEM_PROMPT,
            'part_a_user_template': PART_A_USER_TEMPLATE,
            'part_a_json_schema': PART_A_JSON_SCHEMA,
            'part_b_system': PART_B_SYSTEM_PROMPT,
            'part_b_user_template': PART_B_USER_TEMPLATE,
            'part_b_json_schema': PART_B_JSON_SCHEMA,
            'part_b_reason_codes': list(PART_B_REASON_CODES),
        },
        'part_a_spec': {
            'task': 'task_a1_1to1',
            'primary_recall_target': PART_A_PRIMARY_RECALL_TARGET,
            'fallback_recall_target': PART_A_FALLBACK_RECALL_TARGET,
            'funnel_max_items': PART_A_FUNNEL_MAX_ITEMS,
            'slow_tiebreak_eps': SLOW_TIEBREAK_EPS,
            'two_layer_features': ['bge_centred_loo', 'slow_gemma_score_raw'],
            'two_layer_logistic_lambda': TWO_LAYER_LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'parity_atol': PARITY_ATOL,
            'g05_bars': {
                'min_precision': G05_MIN_PRECISION,
                'min_recall': G05_MIN_RECALL,
                'max_unperturbed_ff_per_doc': G05_MAX_FF_PER_DOC,
            },
        },
        'part_b_spec': {
            'b1_source': 'mv93_C5_high_conf_unperturbed_paragraphs',
            'b2_ablation_max_per_doc': PART_B_ABLATION_MAX_PER_DOC,
            'b2_ablation_max_pairs': PART_B_ABLATION_MAX_PAIRS,
            'b2_ablation_removes': ['cites_source', 'quantified'],
            'b2_excludes_method_role': rescue.METHOD_ROLE,
            'ablation_bars': {
                'min_roc_auc': ABLATION_MIN_ROC_AUC,
                'min_roc_auc_ci_lo': ABLATION_MIN_ROC_AUC_CI_LO,
            },
            'volume_bar': {
                'max_flags_per_doc': UNSUPPORTED_MAX_FLAGS_PER_DOC,
            },
        },
        'substantive_roles': verified['substantive_roles'],
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'seeds': _seeds_dict(),
        'structural_counts': verified['structural_counts'],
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
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-94 Step 1 freeze (ZERO label/pred/text/vector/results reads, ZERO np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv94/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    if frz.get('step2_run') is not False:
        raise SystemExit('refused: Step 1 freeze.json must record step2_run=false')
    for flag in (
        'predictions_npz_loaded',
        'vectors_npy_loaded',
        'labels_inspected',
        'mv90_results_parsed',
        'mv91_results_parsed',
        'mv93_results_parsed',
    ):
        if frz.get(flag) is not False:
            raise SystemExit(f'refused: Step 1 freeze.json must record {flag}=false')
    if frz.get('requests_sent') != 0 or frz.get('cloud_spend_usd') != 0.0:
        raise SystemExit('refused: Step 1 freeze.json must record requests_sent=0 and cloud_spend_usd=0.0')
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
    req_groups = {'mv84', 'mv90', 'mv91', 'mv93', 'v3_units', 'v3_vectors'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        units_path=units_path,
        vectors_dir=vectors_dir,
        expected_sha256=check_expected,
    )
    if pinned_upstream != verified['upstream_sha256']:
        raise SystemExit('refused: upstream_sha256 in freeze.json does not match disk')
    for key in ('role_classes', 'substantive_roles', 'mark_names', 'structural_counts'):
        if frz.get(key) != verified[key]:
            raise SystemExit(f'refused: {key} in freeze.json does not match disk')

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
        'predictions_npz_loaded': False,
        'vectors_npy_loaded': False,
        'labels_inspected': False,
        'mv90_results_parsed': False,
        'mv91_results_parsed': False,
        'mv93_results_parsed': False,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'files': present,
        'substantive_roles': verified['substantive_roles'],
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
        'structural_counts': verified['structural_counts'],
        'freeze': frz,
    }


# --- Blinded Prompt Formatting (shared by build-funnel & verify) --------------------------------------------------

def _trim_paragraphs_to_cap(
    rendered_paras: list[str],
    target_idx: int,
    *,
    template: str,
    sys_prompt: str,
    extra_fmt: dict,
    cap: int = PROMPT_MAX_CHARS,
) -> str:
    """Keep target paragraph intact and symmetrically trim furthest paragraphs only if exceeding cap."""
    keep = list(rendered_paras)

    def _build(parts: list[str]) -> str:
        return template.format(paragraphs_block='\n\n'.join(parts), **extra_fmt)

    prompt = _build(keep)
    if len(sys_prompt) + len(prompt) <= cap:
        return prompt

    # Replace furthest paragraphs from target_idx with '[...]' until within cap
    order = sorted(
        (i for i in range(len(keep)) if i != target_idx),
        key=lambda i: (-abs(i - target_idx), i),
    )
    for idx in order:
        prefix = keep[idx].split(':', 1)[0] if ':' in keep[idx] else f'P{idx + 1}'
        keep[idx] = f'{prefix}: [...]'
        prompt = _build(keep)
        if len(sys_prompt) + len(prompt) <= cap:
            return prompt

    _assert_prompt_within_cap(sys_prompt, prompt, cap=cap)
    return prompt


def format_part_a_prompt(item: dict) -> str:
    """Format strictly blinded Part A user prompt: P1..Pm with <<<TARGET>>>...<<</TARGET>>>."""
    paras: list[list[str]] = item['paragraphs']
    t_p = int(item['target_para_idx'])
    t_s = int(item['target_sent_idx'])
    rendered: list[str] = []
    for p_i, sents in enumerate(paras):
        parts: list[str] = []
        for s_i, text in enumerate(sents):
            if p_i == t_p and s_i == t_s:
                parts.append(f'<<<TARGET>>> {text} <<</TARGET>>>')
            else:
                parts.append(text)
        rendered.append(f'P{p_i + 1}: ' + ' '.join(parts))
    return _trim_paragraphs_to_cap(
        rendered,
        t_p,
        template=PART_A_USER_TEMPLATE,
        sys_prompt=PART_A_SYSTEM_PROMPT,
        extra_fmt={'n_paragraphs': len(paras)},
    )


def format_part_b_prompt(item: dict) -> str:
    """Format strictly blinded Part B user prompt: section context with <<<TARGET_PARAGRAPH>>>...<<</TARGET_PARAGRAPH>>>."""
    paras: list[list[str]] = item['paragraphs']
    t_p = int(item['target_para_idx'])
    rendered: list[str] = []
    for p_i, sents in enumerate(paras):
        body = ' '.join(sents)
        if p_i == t_p:
            rendered.append(f'P{p_i + 1}: <<<TARGET_PARAGRAPH>>> {body} <<</TARGET_PARAGRAPH>>>')
        else:
            rendered.append(f'P{p_i + 1}: {body}')
    return _trim_paragraphs_to_cap(
        rendered,
        t_p,
        template=PART_B_USER_TEMPLATE,
        sys_prompt=PART_B_SYSTEM_PROMPT,
        extra_fmt={},
    )


# --- Step 2a: build_funnel (Part A OOF funnel + Part B B1/B2 blinded items) ---------------------------------------

def _load_section_texts(mv84_dir: Path) -> dict[tuple[str, str], list[list[str]]]:
    sec_texts: dict[tuple[str, str], list[list[str]]] = {}
    with (Path(mv84_dir) / 'sections_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            sec_texts[(obj['doc'], obj['section'])] = [list(p['frame']) for p in obj['paragraphs']]
    return sec_texts


def _build_part_a_records(
    records: list[dict],
    sec_texts: dict[tuple[str, str], list[list[str]]],
    *,
    fold_of_doc: dict[str, int],
    perturb_seed: int = PART_A_PERTURB_SEED,
    insert_seed: int = PART_A_INSERT_SEED,
) -> list[dict]:
    """Reconstruct exact MV-91/MV-93 Task A1 denominator (4,962 negatives + 246 planted positives)."""
    by_sec_para: dict[tuple[str, str], dict[int, list[dict]]] = {}
    for rec in records:
        by_sec_para.setdefault((rec['doc'], rec['section']), {}).setdefault(int(rec['para_idx']), []).append(rec)

    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]] = []
    for sec_key in sorted(by_sec_para):
        elig_paras = {
            p_id: sorted(recs, key=lambda r: int(r['in_para_idx']))
            for p_id, recs in sorted(by_sec_para[sec_key].items())
            if len(recs) >= g05.MIN_PARA_SENTS
        }
        if len(elig_paras) >= g05.MIN_ELIGIBLE_PARAS:
            eligible_sections.append((sec_key, elig_paras))

    rng = np.random.default_rng(perturb_seed)
    rng_ins = random.Random(insert_seed)
    items: list[dict] = []

    for sec_idx, ((doc, sec), paras) in enumerate(eligible_sections):
        fold = int(fold_of_doc[doc])
        para_ids = sorted(paras)
        u_bge, p_bge = g05._placement_anomaly_scores_for_section(paras, 'bge_vec')
        full_sec_paras = sec_texts[(doc, sec)]
        n_paras_full = len(full_sec_paras)

        all_sent_slots: list[tuple[int, int]] = []
        for p_home in para_ids:
            for local_i, rec in enumerate(paras[p_home]):
                all_sent_slots.append((p_home, local_i))
                items.append({
                    'item_id': f'A_sec{sec_idx:04d}_neg_p{p_home}_i{local_i}',
                    'doc': doc,
                    'section': sec,
                    'fold': fold,
                    'y': 0,
                    'bge_centred_loo': float(u_bge[(p_home, local_i)]),
                    'n_paragraphs': n_paras_full,
                    'target_para_idx': int(p_home),
                    'target_sent_idx': int(rec['in_para_idx']),
                    'true_home_paragraph': int(p_home) + 1,
                    'paragraphs': [list(p) for p in full_sec_paras],
                })

        # Verbatim MV-91/MV-93 Task A1 draw (PART_A_PERTURB_SEED = 91001, PART_A_INSERT_SEED = 93001)
        pick_idx = int(rng.integers(0, len(all_sent_slots)))
        p_home_pick, local_i_pick = all_sent_slots[pick_idx]
        other_dests = [p_id for p_id in para_ids if p_id != p_home_pick]
        p_dest_pick = other_dests[int(rng.integers(0, len(other_dests)))]
        ins_pos1 = rng_ins.randrange(len(paras[p_dest_pick]) + 1)

        moved_rec = paras[p_home_pick][local_i_pick]
        moved_in_para_idx = int(moved_rec['in_para_idx'])
        pert_paras = [list(p) for p in full_sec_paras]
        moved_text = pert_paras[p_home_pick].pop(moved_in_para_idx)
        clamped_ins = min(max(0, ins_pos1), len(pert_paras[p_dest_pick]))
        pert_paras[p_dest_pick].insert(clamped_ins, moved_text)

        items.append({
            'item_id': f'A_sec{sec_idx:04d}_pos_p{p_home_pick}_i{local_i_pick}_to_p{p_dest_pick}',
            'doc': doc,
            'section': sec,
            'fold': fold,
            'y': 1,
            'bge_centred_loo': float(p_bge[(p_home_pick, local_i_pick, p_dest_pick)]),
            'n_paragraphs': n_paras_full,
            'target_para_idx': int(p_dest_pick),
            'target_sent_idx': int(clamped_ins),
            'true_home_paragraph': int(p_home_pick) + 1,
            'paragraphs': pert_paras,
        })

    return items


def _select_oof_funnel(
    a_items: list[dict],
    *,
    n_folds: int = N_FOLDS,
    primary_recall: float = PART_A_PRIMARY_RECALL_TARGET,
    fallback_recall: float = PART_A_FALLBACK_RECALL_TARGET,
    funnel_max_items: int = PART_A_FUNNEL_MAX_ITEMS,
) -> tuple[list[bool], list[float], float, bool]:
    scores = np.asarray([it['bge_centred_loo'] for it in a_items], dtype=np.float64)
    y = np.asarray([it['y'] for it in a_items], dtype=np.int8)
    folds = np.asarray([it['fold'] for it in a_items], dtype=np.int64)

    def _run_target(target_r: float) -> tuple[list[bool], list[float]]:
        taus: list[float] = []
        mask = np.zeros(len(a_items), dtype=bool)
        for k in range(n_folds):
            tr = folds != k
            va = folds == k
            tau_k = rescue._select_tau_for_recall_safe(scores[tr], y[tr], target_recall=target_r)
            taus.append(float(tau_k))
            mask[va] = scores[va] >= tau_k
        return [bool(x) for x in mask], taus

    mask, taus = _run_target(primary_recall)
    if sum(mask) > funnel_max_items:
        mask, taus = _run_target(fallback_recall)
        return mask, taus, float(fallback_recall), True
    return mask, taus, float(primary_recall), False


def _build_part_b_items(
    records: list[dict],
    sec_texts: dict[tuple[str, str], list[list[str]]],
    *,
    mv90_role_fold_taus: list[float],
    ablation_seed: int = ABLATION_SEED,
    max_per_doc: int = PART_B_ABLATION_MAX_PER_DOC,
    max_pairs: int = PART_B_ABLATION_MAX_PAIRS,
) -> dict:
    """Extract Sub-task B1 (MV-93 C5_high_conf paragraphs) and Sub-task B2 (stratified evidence-ablation pairs)."""
    m_role_get = lambda r: r['mv84_role']
    m_mark_get = lambda r, m: 1 if float(r['mv84_mark_probs'][m]) >= 0.50 else 0

    accepted_role_mask = np.asarray(
        [float(r['p_role_max']) >= float(mv90_role_fold_taus[int(r['fold'])]) for r in records],
        dtype=bool,
    )
    high_conf_mask = np.asarray(
        [
            bool(accepted_role_mask[i])
            and float(r['mv84_mark_probs']['cites_source']) < rescue.HIGH_CONF_MARK_MAX_PROB
            and float(r['mv84_mark_probs']['hedged']) < rescue.HIGH_CONF_MARK_MAX_PROB
            for i, r in enumerate(records)
        ],
        dtype=bool,
    )
    m_c3, _ = rescue._fire_full_para_grounded_sentence_rules(
        records, role_getter=m_role_get, mark_getter=m_mark_get, high_conf_mask=high_conf_mask,
    )

    by_para: dict[tuple[str, str, int], list[int]] = {}
    for idx, rec in enumerate(records):
        by_para.setdefault((rec['doc'], rec['section'], int(rec['para_idx'])), []).append(idx)

    # Sub-task B1: exact MV-93 C5_high_conf paragraphs
    b1_items: list[dict] = []
    # Sub-task B2 eligible grounded paragraphs
    eligible_grounded_by_doc: dict[str, list[tuple[tuple[str, str, int], set[int]]]] = {}

    for p_key in sorted(by_para):
        doc, sec, p_idx = p_key
        idxs = by_para[p_key]
        full_sec_paras = sec_texts[(doc, sec)]
        if any(m_c3[i] == 1 for i in idxs):
            b1_items.append({
                'item_id': f'B1_{len(b1_items):04d}',
                'subtask': 'b1',
                'condition': 'unperturbed_c5_high_conf',
                'doc': doc,
                'section': sec,
                'target_para_idx': int(p_idx),
                'paragraphs': [list(p) for p in full_sec_paras],
            })
            continue

        # Check Sub-task B2 eligibility:
        # >=1 MV-84 high-conf unhedged finding/mechanism (not itself quantified/cited)
        # AND >=1 supporting cites_source/quantified sentence (that suppressed C5_high_conf)
        # AND zero METHOD_ROLE sentences (so cites_source/quantified is what suppressed C5_high_conf)
        has_method = any(m_role_get(records[i]) == rescue.METHOD_ROLE for i in idxs)
        if has_method:
            continue
        support_in_para_indices: set[int] = set()
        remaining_hc_findings = 0
        for i in idxs:
            rec = records[i]
            is_support = (m_mark_get(rec, 'cites_source') == 1) or (m_mark_get(rec, 'quantified') == 1)
            if is_support:
                support_in_para_indices.add(int(rec['in_para_idx']))
            elif bool(high_conf_mask[i]) and m_role_get(rec) in rescue.UNSUPPORTED_ROLES:
                remaining_hc_findings += 1
        if support_in_para_indices and remaining_hc_findings >= 1:
            eligible_grounded_by_doc.setdefault(doc, []).append((p_key, support_in_para_indices))

    # Stratified deterministic selection up to max_per_doc per doc, cap max_pairs
    rng = random.Random(ablation_seed)
    per_doc_selected: dict[str, list[tuple[tuple[str, str, int], set[int]]]] = {}
    for doc in sorted(eligible_grounded_by_doc):
        cands = list(eligible_grounded_by_doc[doc])
        rng.shuffle(cands)
        per_doc_selected[doc] = cands[:max_per_doc]

    selected_pairs: list[tuple[tuple[str, str, int], set[int]]] = []
    doc_order = sorted(per_doc_selected)
    for slot in range(max_per_doc):
        for doc in doc_order:
            if slot < len(per_doc_selected[doc]) and len(selected_pairs) < max_pairs:
                selected_pairs.append(per_doc_selected[doc][slot])

    b2_items: list[dict] = []
    for pair_idx, ((doc, sec, p_idx), support_indices) in enumerate(selected_pairs):
        pair_id = f'B2_pair{pair_idx:04d}'
        full_sec_paras = sec_texts[(doc, sec)]
        intact_paras = [list(p) for p in full_sec_paras]
        ablated_paras = [list(p) for p in full_sec_paras]
        ablated_paras[p_idx] = [
            s for s_i, s in enumerate(ablated_paras[p_idx]) if s_i not in support_indices
        ]
        if not ablated_paras[p_idx]:
            raise SystemExit(f'refused: ablation removed all sentences in {pair_id}')
        b2_items.append({
            'item_id': f'{pair_id}_intact',
            'pair_id': pair_id,
            'subtask': 'b2',
            'condition': 'intact',
            'doc': doc,
            'section': sec,
            'target_para_idx': int(p_idx),
            'n_removed_support_sents': 0,
            'paragraphs': intact_paras,
        })
        b2_items.append({
            'item_id': f'{pair_id}_ablated',
            'pair_id': pair_id,
            'subtask': 'b2',
            'condition': 'ablated',
            'doc': doc,
            'section': sec,
            'target_para_idx': int(p_idx),
            'n_removed_support_sents': len(support_indices),
            'paragraphs': ablated_paras,
        })

    # Deterministically shuffle Part B query order so intact/ablated are not adjacent
    query_order = [it['item_id'] for it in b1_items + b2_items]
    random.Random(ablation_seed + 1).shuffle(query_order)

    return {
        'b1_items': b1_items,
        'b2_items': b2_items,
        'n_b1_items': len(b1_items),
        'n_ablation_pairs': len(selected_pairs),
        'n_b2_items': len(b2_items),
        'query_order': query_order,
    }


def build_funnel(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    funnel_max_items: int = PART_A_FUNNEL_MAX_ITEMS,
) -> dict:
    """Step 2a: Verify freeze, then build deterministic blinded Part A funnel & Part B items."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        units_path=units_path,
        vectors_dir=vectors_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    records, all_docs, fold_of_doc = rescue._load_mv84_aligned_records_with_p_role_max(
        mv84_dir, units_path, vectors_dir, ver['role_classes'], ver['mark_names'],
    )
    sec_texts = _load_section_texts(mv84_dir)
    mv90_role_fold_taus = rescue.load_mv90_role_cutoffs(mv90_results_path, n_folds=N_FOLDS)

    a_all = _build_part_a_records(
        records, sec_texts, fold_of_doc=fold_of_doc,
        perturb_seed=PART_A_PERTURB_SEED, insert_seed=PART_A_INSERT_SEED,
    )
    in_funnel, fold_taus, recall_used, fallback_triggered = _select_oof_funnel(
        a_all, n_folds=N_FOLDS, funnel_max_items=funnel_max_items,
    )
    a_funnel_items = [it for it, keep in zip(a_all, in_funnel) if keep]
    a_all_meta = [
        {
            'item_id': it['item_id'],
            'doc': it['doc'],
            'fold': it['fold'],
            'y': it['y'],
            'bge_centred_loo': it['bge_centred_loo'],
            'true_home_paragraph': it['true_home_paragraph'],
            'in_funnel': bool(keep),
        }
        for it, keep in zip(a_all, in_funnel)
    ]

    part_b = _build_part_b_items(
        records, sec_texts, mv90_role_fold_taus=mv90_role_fold_taus, ablation_seed=ABLATION_SEED,
    )

    manifest = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'part_a': {
            'perturb_seed': PART_A_PERTURB_SEED,
            'insert_seed': PART_A_INSERT_SEED,
            'n_total': len(a_all),
            'n_pos': sum(1 for it in a_all if it['y'] == 1),
            'n_neg': sum(1 for it in a_all if it['y'] == 0),
            'n_funnel_candidates': len(a_funnel_items),
            'n_funnel_pos': sum(1 for it in a_funnel_items if it['y'] == 1),
            'n_funnel_neg': sum(1 for it in a_funnel_items if it['y'] == 0),
            'funnel_recall_target_used': recall_used,
            'fallback_triggered': fallback_triggered,
            'fold_taus': [rescue._json_safe_tau(t) for t in fold_taus],
            'all_items_meta': a_all_meta,
            'funnel_items': a_funnel_items,
        },
        'part_b': part_b,
    }
    ood._atomic_json(out / 'funnel_manifest.json', manifest)
    return manifest


# --- Step 2b: Local LLM verifier (fail-closed gq guard, smoke, schema+retry, resumable JSONL) ---------------------

_THINK = re.compile(r'(?:<think>.*?(?:</think>|\Z))|(?:\A.*?</think>)', re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r'```(?:json)?\s*(\{.*?\})\s*```', re.S | re.I)


def _extract_json_object(raw_text: str) -> tuple[dict | None, bool]:
    """Parse a JSON object from LLM text, returning (obj, repaired)."""
    s = (raw_text or '').strip()
    if not s:
        return None, False
    stripped = _THINK.sub('', s).strip()
    repaired = stripped != s
    s = stripped
    if not s:
        return None, False
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, repaired
    except ValueError:
        pass
    m = _FENCE_RE.search(s)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj, True
        except ValueError:
            pass
    first = s.find('{')
    last = s.rfind('}')
    if first != -1 and last > first:
        try:
            obj = json.loads(s[first:last + 1])
            if isinstance(obj, dict):
                return obj, True
        except ValueError:
            pass
    return None, False


def _is_strict_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def validate_part_a_response(obj: dict, n_paragraphs: int) -> dict | None:
    if not isinstance(obj, dict):
        return None
    misplaced = obj.get('misplaced')
    score = obj.get('score')
    better = obj.get('better_paragraph')
    if not isinstance(misplaced, bool):
        return None
    if not _is_strict_int(score) or score < 0 or score > 5:
        return None
    if better is not None:
        if not _is_strict_int(better) or better < 1 or better > n_paragraphs:
            return None
    return {'misplaced': misplaced, 'score': int(score), 'better_paragraph': int(better) if better is not None else None}


def validate_part_b_response(obj: dict) -> dict | None:
    if not isinstance(obj, dict):
        return None
    unsupported = obj.get('unsupported')
    severity = obj.get('severity')
    reason_code = obj.get('reason_code')
    if not isinstance(unsupported, bool):
        return None
    if not _is_strict_int(severity) or severity < 0 or severity > 5:
        return None
    if not isinstance(reason_code, str) or reason_code not in PART_B_REASON_CODES:
        return None
    return {'unsupported': unsupported, 'severity': int(severity), 'reason_code': reason_code}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.URLError('redirects forbidden')


class _LocalVerifierClient:
    """Local-only OpenAI-compatible HTTP client with JSON-schema fallback on HTTP 400."""

    def __init__(self, base_url: str, key: str | None) -> None:
        self.base_url = base_url
        self.key = key
        self.use_json_schema = True
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def chat_json(
        self,
        model: str,
        sys_prompt: str,
        user_prompt: str,
        *,
        json_schema: dict,
        max_tokens: int = MAX_TOKENS,
        timeout: float = HTTP_TIMEOUT,
    ) -> tuple[dict | None, str | None, bool]:
        """Send one chat completion request. Returns (resp_dict, err_str, schema_fallback_triggered)."""
        _assert_prompt_within_cap(sys_prompt, user_prompt)
        url = self.base_url + '/v1/chat/completions'
        check_url(url, NetworkPolicy.allow_remote([ALLOWED_REMOTE_HOST]))

        def _post(with_schema: bool) -> tuple[int, bytes]:
            payload: dict = {
                'model': model,
                'temperature': TEMPERATURE,
                'max_tokens': max_tokens,
                'presence_penalty': 0,
                'messages': [
                    {'role': 'system', 'content': sys_prompt},
                    {'role': 'user', 'content': user_prompt},
                ],
            }
            if with_schema:
                payload['response_format'] = {'type': 'json_schema', 'json_schema': json_schema}
            headers = {'Content-Type': 'application/json'}
            if self.key:
                headers['Authorization'] = 'Bearer ' + self.key
            req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers=headers, method='POST')
            with self._opener.open(req, timeout=timeout) as resp:
                return resp.status, resp.read()

        fallback_used = False
        t0 = time.monotonic()
        try:
            _, raw = _post(self.use_json_schema)
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and self.use_json_schema:
                self.use_json_schema = False
                fallback_used = True
                try:
                    _, raw = _post(False)
                except Exception as exc2:
                    return None, f'http_after_fallback:{exc2}', fallback_used
            else:
                return None, f'http:{exc.code}', fallback_used
        except Exception as exc:
            return None, f'transport:{exc}', fallback_used

        latency = time.monotonic() - t0
        try:
            data = json.loads(raw.decode('utf-8'))
            choice = (data.get('choices') or [{}])[0]
            msg = choice.get('message') or {}
            content = msg.get('content') or ''
            finish_reason = choice.get('finish_reason')
        except Exception as exc:
            return None, f'malformed_json_response:{exc}', fallback_used
        return {
            'text': content,
            'finish_reason': finish_reason,
            'latency_s': round(latency, 4),
        }, None, fallback_used


def _synthetic_smoke_items() -> list[tuple[str, dict]]:
    return [
        ('A', {
            'item_id': 'smoke_a_misplaced',
            'n_paragraphs': 2,
            'target_para_idx': 0,
            'target_sent_idx': 1,
            'paragraphs': [
                [
                    'We collect daily temperature observations from twenty coastal stations.',
                    'Our final policy recommendation is that municipalities update flood zoning rules.',
                    'Sensors were calibrated each morning using a reference thermometer.',
                ],
                [
                    'Based on these projections, regional planners should revise coastal building codes.',
                    'Long-term adaptation requires coordinating drainage investments across districts.',
                ],
            ],
        }),
        ('A', {
            'item_id': 'smoke_a_in_place',
            'n_paragraphs': 2,
            'target_para_idx': 0,
            'target_sent_idx': 1,
            'paragraphs': [
                [
                    'We collect daily temperature observations from twenty coastal stations.',
                    'Sensors were calibrated each morning using a reference thermometer.',
                ],
                [
                    'Based on these projections, regional planners should revise coastal building codes.',
                    'Long-term adaptation requires coordinating drainage investments across districts.',
                ],
            ],
        }),
        ('B', {
            'item_id': 'smoke_b_unsupported',
            'target_para_idx': 0,
            'paragraphs': [
                [
                    'The proposed algorithm completely eliminates measurement bias across every domain.',
                    'This improvement directly causes higher retention in all user populations.',
                ],
                [
                    'Future work should evaluate these claims on external benchmarks.',
                ],
            ],
        }),
    ]


def verify(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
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
    """Step 2b: Query local LLM on Part A funnel & Part B items with fail-closed gq guard & resumable journals."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        units_path=units_path,
        vectors_dir=vectors_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    resolved_url, api_key, is_loopback = _resolve_gateway_config(base_url)
    lease_id = _active_lease_id()
    resolved_model = model or os.environ.get('GQ_MODEL')
    if not (allow_loopback_test and is_loopback):
        if not lease_id:
            raise SystemExit('refused: active gq lease required (GQ_LEASE_ID/GQ_LEASE missing)')
        if not resolved_model:
            raise SystemExit('refused: GQ_MODEL environment variable missing')
    else:
        resolved_model = resolved_model or DEFAULT_MODEL_ALIAS

    manifest = mtm._load_json(out / 'funnel_manifest.json', 'mv94/funnel_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: funnel_manifest.json freeze_sha256 mismatch')

    pa_journal = out / 'part_a_journal.jsonl'
    pb_journal = out / 'part_b_journal.jsonl'

    def _done_ids(path: Path) -> set[str]:
        if not path.is_file():
            return set()
        return {row['item_id'] for row in ood._read_jsonl(path, path.name) if row.get('status') == 'ok'}

    done_a = _done_ids(pa_journal)
    done_b = _done_ids(pb_journal)

    a_items = manifest['part_a']['funnel_items']
    b_by_id = {it['item_id']: it for it in manifest['part_b']['b1_items'] + manifest['part_b']['b2_items']}
    b_items = [b_by_id[iid] for iid in manifest['part_b']['query_order']]

    pending_a = [it for it in a_items if it['item_id'] not in done_a]
    pending_b = [it for it in b_items if it['item_id'] not in done_b]
    skipped_resume = (len(a_items) - len(pending_a)) + (len(b_items) - len(pending_b))

    counters = {
        'requests_sent': 0,
        'http_errors': 0,
        'schema_fallbacks': 0,
        'parse_repairs': 0,
        'items_ok': 0,
        'items_failed': 0,
        'items_skipped_resume': skipped_resume,
    }
    smoke_ok = True

    client = _LocalVerifierClient(resolved_url, api_key)

    def _query_one(part: str, item: dict) -> tuple[dict | None, dict]:
        if part == 'A':
            sys_p = PART_A_SYSTEM_PROMPT
            usr_p = format_part_a_prompt(item)
            schema = PART_A_JSON_SCHEMA
            n_paras = int(item['n_paragraphs'])
        else:
            sys_p = PART_B_SYSTEM_PROMPT
            usr_p = format_part_b_prompt(item)
            schema = PART_B_JSON_SCHEMA
            n_paras = 0

        prompt_chars = _assert_prompt_within_cap(sys_p, usr_p)
        last_err: str | None = None
        last_finish: str | None = None
        last_latency = 0.0
        used_fallback = False
        repaired_any = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            counters['requests_sent'] += 1
            resp, err, fb = client.chat_json(resolved_model, sys_p, usr_p, json_schema=schema)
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
            obj, repaired = _extract_json_object(resp.get('text', ''))
            if repaired:
                counters['parse_repairs'] += 1
                repaired_any = True
            validated = (
                validate_part_a_response(obj, n_paras)
                if part == 'A'
                else validate_part_b_response(obj)
            ) if obj is not None else None
            if validated is not None:
                return validated, {
                    'item_id': item['item_id'],
                    'part': part,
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
            last_err = 'schema_validation_failed'

        return None, {
            'item_id': item['item_id'],
            'part': part,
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

    # 3-item synthetic smoke before any real prompt
    if pending_a or pending_b:
        for s_part, s_item in _synthetic_smoke_items():
            parsed, meta = _query_one(s_part, s_item)
            if parsed is None:
                smoke_ok = False
                raise SystemExit(
                    f'refused: synthetic smoke item {s_item["item_id"]} failed ({meta["error"]})'
                )

    with pa_journal.open('a', encoding='utf-8') as jfa:
        for it in pending_a:
            parsed, entry = _query_one('A', it)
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
        'model': resolved_model,
        'lease_id': lease_id,
        'smoke_ok': smoke_ok,
        **counters,
    }
    ood._atomic_json(out / 'verify_summary.json', summary)
    return summary


# --- Step 2c: Offline evaluation, parity, OOF 2-feature logistic, bootstrap & 3-axis verdicts ---------------------

def _fit_two_layer_oof(
    bge_scores: np.ndarray,
    slow_raw: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    lam: float = TWO_LAYER_LOGISTIC_LAMBDA,
) -> tuple[np.ndarray, dict[str, dict]]:
    """Strictly OOF 2-feature Newton-IRLS L2 logistic [bge_centred_loo, slow_gemma_score], gtol=1e-12."""
    X = np.column_stack([np.asarray(bge_scores, dtype=np.float64), np.asarray(slow_raw, dtype=np.float64)])
    yv = np.asarray(y, dtype=np.float64)
    f_arr = np.asarray(folds, dtype=np.int64)
    oof_probs = np.zeros(len(X), dtype=np.float64)
    fold_info: dict[str, dict] = {}
    lam_vec = np.full(2, float(lam), dtype=np.float64)

    for k in range(n_folds):
        tr = f_arr != k
        va = f_arr == k
        X_tr = X[tr]
        y_tr = yv[tr]
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0, ddof=0)
        sd = np.where(np.isfinite(sd) & (sd > STD_ATOL), sd, 1.0)
        X_tr_s = (X_tr - mu[None, :]) / sd[None, :]
        model = g05.fit_logistic_l2(
            X_tr_s, y_tr, lam=lam_vec, gtol=LOGISTIC_GTOL, max_iter=LOGISTIC_MAX_ITER, solver='auto',
        )
        if not model['converged'] or float(model['grad_norm']) > LOGISTIC_GTOL:
            raise SystemExit(
                f'refused: two_layer_oof fit_logistic_l2 did not converge on fold {k} '
                f'(grad_norm={model["grad_norm"]})'
            )
        if np.any(va):
            X_va_s = (X[va] - mu[None, :]) / sd[None, :]
            oof_probs[va] = g05._sigmoid(g05.predict_logistic_l2(model, X_va_s))
        fold_info[str(k)] = {
            'converged': bool(model['converged']),
            'grad_norm': float(model['grad_norm']),
            'intercept': float(model['b']),
            'weights': [float(w) for w in model['w']],
            'mu': [float(m) for m in mu],
            'sigma': [float(s) for s in sd],
        }
    return oof_probs, fold_info


def _verify_fast_bge_parity(
    fast_metrics: dict,
    mv91_results_path: Path,
    mv93_results_path: Path,
    *,
    atol: float = PARITY_ATOL,
) -> dict:
    """Assert <= 1e-12 parity of fast_bge_centred_loo against pinned mv91 and mv93 results.json."""
    metric_keys = (
        'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
        'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
    )
    max_diff = 0.0
    checked = 0
    for name, path, part_key in (
        ('mv91', mv91_results_path, 'part_a_placement'),
        ('mv93', mv93_results_path, 'part_a_placement_rescue'),
    ):
        ref = mtm._load_json(Path(path), f'{name}/results.json')
        ref_m = ref[part_key]['task_a1_1to1']['arms']['bge_centred_loo']
        for mk in metric_keys:
            a_val = fast_metrics[mk]['figure']
            b_val = ref_m[mk]['figure']
            if a_val is None and b_val is None:
                checked += 1
                continue
            if not g05._is_finite_num(a_val) or not g05._is_finite_num(b_val):
                raise SystemExit(f'refused: {name} parity non-finite mismatch on {mk}: {a_val!r} vs {b_val!r}')
            d = abs(float(a_val) - float(b_val))
            max_diff = max(max_diff, d)
            checked += 1
            if d > atol:
                raise SystemExit(f'refused: {name} parity failed on {mk}: {a_val} vs {b_val} (diff={d} > {atol})')
    return {'ok': True, 'checked_fields': checked, 'max_abs_diff': max_diff, 'atol': atol}


def _cluster_boot_stat(
    doc_ids: list[str],
    all_docs: list[str],
    stat_fn,
    *,
    draws: int,
    seed: int,
) -> dict:
    """Whole-document cluster bootstrap returning figure + linear [2.5%, 97.5%] CI."""
    doc_to_idx = {d: i for i, d in enumerate(all_docs)}
    n_docs = len(all_docs)
    item_doc_idx = np.asarray([doc_to_idx[d] for d in doc_ids], dtype=np.int64)
    w_orig = np.ones(len(doc_ids), dtype=np.float64)
    fig = stat_fn(w_orig)

    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(draws):
        sampled = rng.integers(0, n_docs, size=n_docs)
        doc_mult = np.bincount(sampled, minlength=n_docs).astype(np.float64)
        w = doc_mult[item_doc_idx]
        v = stat_fn(w)
        if v is not None and math.isfinite(v):
            vals.append(float(v))
    return g05._summarize_boot_vals(fig, vals, n_docs)


def _evaluate_binary_op_point(
    flags: np.ndarray,
    y: np.ndarray,
    docs: list[str],
    all_docs: list[str],
    *,
    draws: int,
    seed: int,
) -> dict:
    f_arr = np.asarray(flags, dtype=np.int8)
    y_arr = np.asarray(y, dtype=np.int8)
    n_docs = float(len(all_docs))

    def _prec(w: np.ndarray) -> float | None:
        tp = float(np.sum(w[(f_arr == 1) & (y_arr == 1)]))
        fp = float(np.sum(w[(f_arr == 1) & (y_arr == 0)]))
        return tp / (tp + fp) if (tp + fp) > 0.0 else None

    def _rec(w: np.ndarray) -> float | None:
        tp = float(np.sum(w[(f_arr == 1) & (y_arr == 1)]))
        pos = float(np.sum(w[y_arr == 1]))
        return tp / pos if pos > 0.0 else None

    def _ff(w: np.ndarray) -> float | None:
        fp = float(np.sum(w[(f_arr == 1) & (y_arr == 0)]))
        return fp / n_docs if n_docs > 0.0 else None

    return {
        'total_flagged': int(np.sum(f_arr == 1)),
        'tp': int(np.sum((f_arr == 1) & (y_arr == 1))),
        'fp': int(np.sum((f_arr == 1) & (y_arr == 0))),
        'precision': _cluster_boot_stat(docs, all_docs, _prec, draws=draws, seed=seed),
        'recall': _cluster_boot_stat(docs, all_docs, _rec, draws=draws, seed=seed + 1),
        'unperturbed_ff_per_doc': _cluster_boot_stat(docs, all_docs, _ff, draws=draws, seed=seed + 2),
    }


def evaluate_verdicts(part_a: dict, part_b: dict) -> dict:
    """Exhaustive 3-axis pre-registered verdicts for MV-94."""
    arms = part_a['arms']
    clears_g05 = False
    for arm_name in ('slow_gemma_score', 'two_layer_oof'):
        m = arms[arm_name]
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

    diff_two = part_a['paired_diffs_vs_fast']['two_layer_oof_minus_fast_bge_centred_loo']
    d_pr_lo = diff_two['delta_pr_auc']['ci_lo']
    d_r1_lo = diff_two['delta_recall_at_1ff']['ci_lo']
    improves_both = (
        g05._is_finite_num(d_pr_lo)
        and g05._is_finite_num(d_r1_lo)
        and float(d_pr_lo) > 0.0
        and float(d_r1_lo) > 0.0
    )

    if clears_g05:
        v_place = 'two_layer_rescues_placement_to_g05_bar'
    elif improves_both:
        v_place = 'two_layer_improves_placement_below_g05_bar'
    else:
        v_place = 'slow_layer_fails_to_rescue_placement'

    b2 = part_b['b2_ablation']
    d_flag_lo = b2['delta_flag_rate']['ci_lo']
    auc = b2['ablation_roc_auc']['figure']
    auc_lo = b2['ablation_roc_auc']['ci_lo']
    ablation_ok = (
        g05._is_finite_num(d_flag_lo)
        and g05._is_finite_num(auc)
        and g05._is_finite_num(auc_lo)
        and float(d_flag_lo) > 0.0
        and float(auc) >= ABLATION_MIN_ROC_AUC
        and float(auc_lo) > ABLATION_MIN_ROC_AUC_CI_LO
    )
    v_ablation = 'ablation_signal_verified' if ablation_ok else 'ablation_signal_weak_or_null'

    b1 = part_b['b1_unperturbed']
    bin_fpd = b1['unsupported_binary']['flags_per_doc']['mean']
    sev4_fpd = b1['severity_ge_4']['flags_per_doc']['mean']
    if ablation_ok and g05._is_finite_num(bin_fpd) and float(bin_fpd) <= UNSUPPORTED_MAX_FLAGS_PER_DOC:
        v_unsup = 'slow_layer_reduces_unsupported_to_actionable_bar'
    elif ablation_ok and g05._is_finite_num(sev4_fpd) and float(sev4_fpd) <= UNSUPPORTED_MAX_FLAGS_PER_DOC:
        v_unsup = 'slow_layer_severity_gating_reduces_to_actionable_bar'
    else:
        v_unsup = 'slow_layer_unsupported_unrescued_or_insensitive'

    return {
        'two_layer_placement_verdict': v_place,
        'ablation_sensitivity_verdict': v_ablation,
        'two_layer_unsupported_volume_verdict': v_unsup,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    check_parity: bool = True,
) -> dict:
    """Step 2c: Offline evaluation of Part A & Part B journals with parity check, OOF logistic, CIs, and verdicts."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        units_path=units_path,
        vectors_dir=vectors_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    manifest = mtm._load_json(out / 'funnel_manifest.json', 'mv94/funnel_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: funnel_manifest.json freeze_sha256 mismatch')

    all_docs: list[str] = manifest['all_docs']
    fold_of_doc: dict[str, int] = {k: int(v) for k, v in manifest['fold_of_doc'].items()}

    # Load Part A journal
    pa_rows = ood._read_jsonl(out / 'part_a_journal.jsonl', 'part_a_journal.jsonl')
    pa_by_id = {r['item_id']: r['parsed'] for r in pa_rows if r.get('status') == 'ok' and isinstance(r.get('parsed'), dict)}
    pa_all_meta = manifest['part_a']['all_items_meta']
    missing_a = [m['item_id'] for m in pa_all_meta if m['in_funnel'] and m['item_id'] not in pa_by_id]
    if missing_a:
        raise SystemExit(f'refused: {len(missing_a)} Part A funnel items missing ok journal entries')

    bge = np.asarray([m['bge_centred_loo'] for m in pa_all_meta], dtype=np.float64)
    y_a = np.asarray([m['y'] for m in pa_all_meta], dtype=np.int8)
    folds_a = np.asarray([m['fold'] for m in pa_all_meta], dtype=np.int64)
    docs_a = [m['doc'] for m in pa_all_meta]

    slow_raw = np.zeros(len(pa_all_meta), dtype=np.float64)
    slow_bin = np.zeros(len(pa_all_meta), dtype=np.int8)
    det_pos_total = 0
    det_pos_hits = 0
    funnel_pos_total = 0
    funnel_pos_hits = 0

    for i, m in enumerate(pa_all_meta):
        if m['in_funnel']:
            parsed = pa_by_id[m['item_id']]
            slow_raw[i] = float(parsed['score']) / 5.0
            slow_bin[i] = 1 if parsed['misplaced'] else 0
            if m['y'] == 1:
                funnel_pos_total += 1
                hit = parsed['better_paragraph'] == m['true_home_paragraph']
                if hit:
                    funnel_pos_hits += 1
                if parsed['misplaced']:
                    det_pos_total += 1
                    if hit:
                        det_pos_hits += 1

    # Deterministic tie-breaking by bge_centred_loo
    slow_tiebroken = slow_raw + SLOW_TIEBREAK_EPS * g05._sigmoid(bge)
    two_layer_oof, oof_folds = _fit_two_layer_oof(bge, slow_raw, y_a, folds_a, n_folds=N_FOLDS)

    arm_scores = {
        'fast_bge_centred_loo': bge,
        'slow_gemma_score': slow_tiebroken,
        'two_layer_oof': two_layer_oof,
    }
    arms = {
        name: rescue.evaluate_oof_operational_metrics_safe(
            sc, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=PART_A_SEED,
        )
        for name, sc in arm_scores.items()
    }
    parity = (
        _verify_fast_bge_parity(arms['fast_bge_centred_loo'], mv91_results_path, mv93_results_path)
        if check_parity
        else {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}
    )

    paired_diffs_vs_fast = {
        f'{name}_minus_fast_bge_centred_loo': rescue.paired_operational_diff_bootstrap(
            sc, bge, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=PART_A_SEED,
        )
        for name, sc in (('slow_gemma_score', slow_tiebroken), ('two_layer_oof', two_layer_oof))
    }

    part_a_res = {
        'funnel_summary': {
            'n_total': manifest['part_a']['n_total'],
            'n_pos': manifest['part_a']['n_pos'],
            'n_neg': manifest['part_a']['n_neg'],
            'n_funnel_candidates': manifest['part_a']['n_funnel_candidates'],
            'n_funnel_pos': manifest['part_a']['n_funnel_pos'],
            'n_funnel_neg': manifest['part_a']['n_funnel_neg'],
            'funnel_recall_target_used': manifest['part_a']['funnel_recall_target_used'],
            'fallback_triggered': manifest['part_a']['fallback_triggered'],
            'fold_taus': manifest['part_a']['fold_taus'],
        },
        'arms': arms,
        'paired_diffs_vs_fast': paired_diffs_vs_fast,
        'binary_misplaced_operating_point': _evaluate_binary_op_point(
            slow_bin, y_a, docs_a, all_docs, draws=bootstrap_draws, seed=PART_A_SEED + 50,
        ),
        'two_layer_oof_folds': oof_folds,
        'target_paragraph_hit_rate': {
            'detected_positives': {
                'hits': det_pos_hits,
                'total': det_pos_total,
                'rate': (det_pos_hits / det_pos_total) if det_pos_total > 0 else None,
            },
            'all_funnel_positives': {
                'hits': funnel_pos_hits,
                'total': funnel_pos_total,
                'rate': (funnel_pos_hits / funnel_pos_total) if funnel_pos_total > 0 else None,
            },
        },
    }

    # Load Part B journal
    pb_rows = ood._read_jsonl(out / 'part_b_journal.jsonl', 'part_b_journal.jsonl')
    pb_by_id = {r['item_id']: r['parsed'] for r in pb_rows if r.get('status') == 'ok' and isinstance(r.get('parsed'), dict)}

    b1_items = manifest['part_b']['b1_items']
    b2_items = manifest['part_b']['b2_items']
    missing_b = [it['item_id'] for it in b1_items + b2_items if it['item_id'] not in pb_by_id]
    if missing_b:
        raise SystemExit(f'refused: {len(missing_b)} Part B items missing ok journal entries')

    # Sub-task B1: unperturbed MV-93 C5_high_conf paragraphs
    b1_docs = [it['doc'] for it in b1_items]
    b1_bin = np.asarray([1 if pb_by_id[it['item_id']]['unsupported'] else 0 for it in b1_items], dtype=np.int8)
    b1_sev4 = np.asarray([1 if int(pb_by_id[it['item_id']]['severity']) >= 4 else 0 for it in b1_items], dtype=np.int8)
    b1_sev5 = np.asarray([1 if int(pb_by_id[it['item_id']]['severity']) == 5 else 0 for it in b1_items], dtype=np.int8)
    b1_reasons = Counter(pb_by_id[it['item_id']]['reason_code'] for it in b1_items)

    def _b1_block(flags: np.ndarray, seed_off: int) -> dict:
        summary = rescue._summarize_unit_rates(flags, b1_docs, all_docs, unit_name='paragraphs')
        n_docs_f = float(len(all_docs))
        mean_ci = _cluster_boot_stat(
            b1_docs,
            all_docs,
            lambda w: float(np.sum(w[flags == 1])) / n_docs_f if len(flags) > 0 and n_docs_f > 0 else 0.0,
            draws=bootstrap_draws,
            seed=PART_B_SEED + seed_off,
        )
        return {**summary, 'flags_per_doc_mean_ci': mean_ci}

    b1_res = {
        'n_candidates': len(b1_items),
        'unsupported_binary': _b1_block(b1_bin, 0),
        'severity_ge_4': _b1_block(b1_sev4, 10),
        'severity_eq_5': _b1_block(b1_sev5, 20),
        'reason_code_counts': dict(sorted(b1_reasons.items())),
    }

    # Sub-task B2: controlled evidence-ablation positive control
    pairs: dict[str, dict[str, dict]] = {}
    for it in b2_items:
        pairs.setdefault(it['pair_id'], {})[it['condition']] = it
    pair_ids = sorted(pairs)
    pair_docs = [pairs[pid]['intact']['doc'] for pid in pair_ids]
    intact_flag = np.asarray(
        [1 if pb_by_id[pairs[pid]['intact']['item_id']]['unsupported'] else 0 for pid in pair_ids],
        dtype=np.float64,
    )
    ablated_flag = np.asarray(
        [1 if pb_by_id[pairs[pid]['ablated']['item_id']]['unsupported'] else 0 for pid in pair_ids],
        dtype=np.float64,
    )
    flip_pos = ((intact_flag == 0.0) & (ablated_flag == 1.0)).astype(np.float64)
    flip_rev = ((intact_flag == 1.0) & (ablated_flag == 0.0)).astype(np.float64)

    def _wmean(arr: np.ndarray):
        def _fn(w: np.ndarray) -> float | None:
            tot = float(np.sum(w))
            return float(np.sum(w * arr)) / tot if tot > 0.0 else None
        return _fn

    # ROC AUC separating ablated (1) from intact (0) by severity / 5.0
    b2_scores = np.asarray(
        [
            *[float(pb_by_id[pairs[pid]['intact']['item_id']]['severity']) / 5.0 for pid in pair_ids],
            *[float(pb_by_id[pairs[pid]['ablated']['item_id']]['severity']) / 5.0 for pid in pair_ids],
        ],
        dtype=np.float64,
    )
    b2_y = np.asarray([0] * len(pair_ids) + [1] * len(pair_ids), dtype=np.int8)
    b2_docs = pair_docs + pair_docs

    b2_res = {
        'n_pairs': len(pair_ids),
        'intact_flag_rate': _cluster_boot_stat(
            pair_docs, all_docs, _wmean(intact_flag), draws=bootstrap_draws, seed=PART_B_SEED + 30,
        ),
        'ablated_flag_rate': _cluster_boot_stat(
            pair_docs, all_docs, _wmean(ablated_flag), draws=bootstrap_draws, seed=PART_B_SEED + 31,
        ),
        'delta_flag_rate': _cluster_boot_stat(
            pair_docs, all_docs, _wmean(ablated_flag - intact_flag), draws=bootstrap_draws, seed=PART_B_SEED + 32,
        ),
        'paired_flip_rate': _cluster_boot_stat(
            pair_docs, all_docs, _wmean(flip_pos), draws=bootstrap_draws, seed=PART_B_SEED + 33,
        ),
        'reverse_flip_rate': _cluster_boot_stat(
            pair_docs, all_docs, _wmean(flip_rev), draws=bootstrap_draws, seed=PART_B_SEED + 34,
        ),
        'ablation_roc_auc': _cluster_boot_stat(
            b2_docs,
            all_docs,
            lambda w: g05.compute_roc_auc(b2_scores, b2_y, weights=w),
            draws=bootstrap_draws,
            seed=PART_B_SEED + 35,
        ),
    }

    part_b_res = {
        'b1_unperturbed': b1_res,
        'b2_ablation': b2_res,
    }
    verdicts = evaluate_verdicts(part_a_res, part_b_res)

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
        'part_b_unsupported': part_b_res,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='MV-94: D-112 Two-Layer Slow-Layer Local LLM Verifier Discovery')
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv90-results', type=Path, default=MV90_RESULTS_PATH)
        p.add_argument('--mv91-results', type=Path, default=MV91_RESULTS_PATH)
        p.add_argument('--mv93-results', type=Path, default=MV93_RESULTS_PATH)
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
            sp.add_argument('--base-url', type=str, default=None)
            sp.add_argument('--model', type=str, default=None)
            sp.add_argument('--allow-loopback-test', action='store_true')
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    common = dict(
        out=args.out,
        mv84_dir=args.mv84_dir,
        mv90_results_path=args.mv90_results,
        mv91_results_path=args.mv91_results,
        mv93_results_path=args.mv93_results,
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
            'part_a_funnel': res['part_a']['n_funnel_candidates'],
            'part_a_fallback': res['part_a']['fallback_triggered'],
            'part_b_b1': res['part_b']['n_b1_items'],
            'part_b_ablation_pairs': res['part_b']['n_ablation_pairs'],
        }))
    elif args.cmd == 'verify':
        res = verify(
            **common,
            base_url=args.base_url,
            model=args.model,
            allow_loopback_test=args.allow_loopback_test,
        )
        print(json.dumps(res))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({'ok': True, 'parity_check': res['parity_check'], 'verdicts': res['verdicts']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
