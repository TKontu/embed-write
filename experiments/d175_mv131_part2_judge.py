"""MV-131 Part 2b (D-175): one repaired held-back claude-sonnet-5-5 judge admission
and blind Slice A evaluation reusing unmodified D-174 local outputs.

Caller: its own command line (unwired in product code by design)::

    python -m experiments.d175_mv131_part2_judge freeze                              (Step 1, CPU-only)
    python -m experiments.d175_mv131_part2_judge verify-freeze [--allow-step2]       (Step 1/2)
    python -m experiments.d175_mv131_part2_judge check-judge --allow-cloud --model claude-sonnet-5-5
    python -m experiments.d175_mv131_part2_judge read-judge  --allow-cloud --model claude-sonnet-5-5
    python -m experiments.d175_mv131_part2_judge score                               (Step 2, CPU-only)

Public OOD-01 & synthetic text ONLY (reuses unmodified ``output/moves/mv131-part2-r313/``
local outputs and ``output/public-ood-eval/sections.jsonl``). Zero private discovery (33 docs)
and zero locked ``test_half`` (29 docs) access; ``PublicTextGuard`` runs before every ledger
reservation and request. Terminal one-attempt judge repair under D-175. LLM-built and
provisional: no person judged a sentence or paragraph; not a gate pass.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import time
from typing import NamedTuple
import urllib.error
import urllib.request

from experiments import d132_definition_round as d132
from experiments import d138_outside_judges as oj
from experiments import d147_claude_judge as d147
from experiments import d173_mv131_paragraph_presence as d173
from experiments import d174_mv131_part2_hierarchy as d174
from experiments import trial_provider as tp
from service.network_guard import NetworkPolicy, check_url

REPO = d132.REPO
ROW = 'MV-131-PART2B'

PUBLIC_SOURCES = d174.PUBLIC_SOURCES
INVENTED_SOURCE = d174.INVENTED_SOURCE
MODELS = d174.MODELS
JUDGE_MODEL = d174.JUDGE_MODEL  # 'claude-sonnet-5-5'

PER_RUN_CAP_USD = 15.00
KEY_TOTAL_CAP_USD = d147.KEY_USD  # 100.00 USD shared D-147 key cap

VOTES_PER_ITEM = 3
MAJORITY_MIN = 2
MAX_PARSE_ATTEMPTS = 2
DEFAULT_RATE_LIMIT_WAITS = (5.0, 15.0, 30.0)

BOOTSTRAP_DRAWS = d174.BOOTSTRAP_DRAWS  # 2,000 whole-document stratified draws
SEEDS = dict(d174.SEEDS)

JUDGE_SYSTEM_PROMPT = (
    'You are an independent text localization judge. '
    'Reply with ONLY a single valid JSON object matching the exact schema requested by the user. '
    'Output zero prose, zero markdown fences, zero preamble, and zero commentary before or after the JSON object.'
)

JUDGE_DECODING = dict(
    max_tokens=512,
    thinking=d147.JUDGES['sonnet']['thinking'],
    attempts=MAX_PARSE_ATTEMPTS,
    votes_per_item=VOTES_PER_ITEM,
    majority_min=MAJORITY_MIN,
    timeout_seconds=oj.TIMEOUT,
)

JUDGE_ADMISSION_BARS = dict(
    trial_min=15,
    trial_total=16,
    check_accuracy='0.85',
    repeat_answered_twice='0.95',
    repeat_match='0.85',
    repeat_count=30,
)
MAIN_ANSWERED_BAR = '0.95'
GAIN_BARS = dict(d174.GAIN_BARS)

OUTCOMES = {
    'hierarchy_helps': (
        'Unmodified D-174 local validity and Slice B forced-finds safety hold, repaired claude-sonnet-5-5 '
        'passes MV-131 Part 2b admission and answers >= 95% of Slice A via 3-read majority vote, and '
        'hierarchy_window beats BOTH baseline_stored and control_reread on Sonnet-judged Slice A '
        'localization match rate by >= +0.05 with lower 95% CI > 0.00.'
    ),
    'no_gain_over_control': (
        'Unmodified D-174 local validity and forced-finds safety hold, repaired claude-sonnet-5-5 passes '
        'admission and answers >= 95% of Slice A, but hierarchy_window fails to beat both baseline_stored '
        'and control_reread by >= +0.05 with lower 95% CI > 0.00.'
    ),
    'judge_not_admitted': (
        'Repaired claude-sonnet-5-5 fails its MV-131 Part 2b admission gate (trial < 15/16, synthetic < 0.85, '
        'repeat answered twice < 0.95, or repeat match < 0.85). Terminal stop under D-175.'
    ),
    'not_measured': (
        'Admitted claude-sonnet-5-5 leaves >= 5% of Slice A unanswered under 3-read majority vote.'
    ),
}

EXPECTED_INPUTS = {
    'sections.jsonl': d173.EXPECTED_INPUTS['sections.jsonl'],
    'd174_freeze.json': '26ade3a56fe2cfdd459547fc3bd589a56b474d0ac4a83d0fbff9d06014592f12',
    'd174_results.json': '5818753bd0d2f5d8332643aa26831a44ea0f4dba3675c283dffb554f74b41e9c',
    'd174_main_gemma.jsonl': 'bce1225473f9115531e1e4e840a69a7636d3be332a1b393a853122c43268c511',
    'd174_main_qwen.jsonl': '15c6f5a2e7b62bf0089ff818ad1edfdd21c2786e2b850322603e6f19ae86344e',
}

STEP2_ALLOWED_ENTRIES = frozenset({'freeze.json', 'run', 'judge-admission.json', 'results.json'})


class At(NamedTuple):
    """Paths for production or synthetic test stores."""
    output: Path
    out: Path
    d174_out: Path
    moves: Path
    ledger: Path
    env_file: Path
    expected_inputs: dict[str, str] | None = EXPECTED_INPUTS


PRODUCTION = At(
    output=d132.MAIN_OUTPUT,
    out=d132.MOVES / 'mv131-part2b-r313',
    d174_out=d132.MOVES / 'mv131-part2-r313',
    moves=d132.MOVES,
    ledger=d147.PATHS.ledger,
    env_file=d147.PATHS.env_file,
    expected_inputs=EXPECTED_INPUTS,
)


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


# --- Repair 1: Single-JSON-object extractor & strict parser -------------------------------------------------------

def extract_single_json_object(text: str | None) -> dict | None:
    """Extract a single unambiguous top-level JSON object from bare JSON, a fenced block, or prose+JSON.

    Strictly refuses replies containing zero or multiple top-level JSON objects.
    """
    if not text or not isinstance(text, str):
        return None
    raw = text.strip()
    if not raw:
        return None
    decoder = json.JSONDecoder()
    found: list[dict] = []
    idx = 0
    n = len(raw)
    while idx < n:
        pos = raw.find('{', idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(raw, pos)
        except ValueError:
            idx = pos + 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
            if len(found) > 1:
                return None
        idx = end
    return found[0] if len(found) == 1 else None


def parse_hierarchy_reply_d175(text: str | None, n_sentences: int, *, is_role: bool) -> dict | None:
    """Strictly parse repaired D-175 judge reply.

    Accepts bare JSON, a single fenced JSON block, or a single unambiguous top-level JSON object
    surrounded by prose; strictly refuses multiple JSON objects, extra keys, non-contiguous windows,
    invalid sentence bounds, or ``two_functions: true`` on marks.
    """
    obj = extract_single_json_object(text)
    if obj is None or set(obj.keys()) != {'status', 'sentences', 'two_functions'}:
        return None
    status = obj['status']
    sents = obj['sentences']
    two_fn = obj['two_functions']
    if status not in ('single_sentence', 'window', 'present_not_located'):
        return None
    if type(two_fn) is not bool:
        return None
    if not is_role and two_fn:
        return None
    if not isinstance(sents, list) or not all(type(x) is int for x in sents):
        return None
    if any(x < 1 or x > n_sentences for x in sents):
        return None
    if len(set(sents)) != len(sents):
        return None
    sents_sorted = sorted(sents)
    if status == 'present_not_located':
        if sents_sorted or two_fn:
            return None
    elif status == 'single_sentence':
        if not sents_sorted:
            return None
    elif status == 'window':
        if not (2 <= len(sents_sorted) <= 4):
            return None
        if sents_sorted != list(range(sents_sorted[0], sents_sorted[0] + len(sents_sorted))):
            return None
    return {'status': status, 'sentences': sents_sorted, 'two_functions': two_fn}


# --- Repair 3: 3-read majority vote -------------------------------------------------------------------------------

def canonical_localization_key(ans: dict) -> tuple[str, tuple[int, ...], bool]:
    """Canonical hashable key ``(status, tuple(sentences), two_functions)`` for D-175 majority vote."""
    return (
        str(ans['status']),
        tuple(sorted(int(s) for s in ans['sentences'])),
        bool(ans['two_functions']),
    )


def majority_vote(answers: list[dict | None], *, min_agree: int = MAJORITY_MIN) -> dict | None:
    """Return the winning localization dict if >= min_agree votes share the exact canonical key; else None."""
    parsed = [a for a in answers if a is not None]
    if len(parsed) < min_agree:
        return None
    counts = Counter(canonical_localization_key(a) for a in parsed)
    best_key, best_count = counts.most_common(1)[0]
    if best_count < min_agree:
        return None
    return {
        'status': best_key[0],
        'sentences': list(best_key[1]),
        'two_functions': best_key[2],
    }


# --- Pinned D-174 inputs & public paragraph reconstruction --------------------------------------------------------

def _input_hashes(at: At) -> dict[str, str]:
    paths = {
        'sections.jsonl': at.output / d173.SECTIONS_REL,
        'd174_freeze.json': at.d174_out / 'freeze.json',
        'd174_results.json': at.d174_out / 'results.json',
        'd174_main_gemma.jsonl': at.d174_out / 'run' / 'main-gemma.jsonl',
        'd174_main_qwen.jsonl': at.d174_out / 'run' / 'main-qwen.jsonl',
    }
    got: dict[str, str] = {}
    for name, path in paths.items():
        if not path.is_file():
            raise _refuse(f'required D-174/public input file is missing: {path}')
        got[name] = d132._sha(path.read_bytes())
    if at.expected_inputs is not None:
        for name, want in at.expected_inputs.items():
            if got.get(name) != want:
                raise _refuse(f'input {name} sha256 {got.get(name)} != expected {want}')
    return got


def _load_d174_context(at: At) -> dict:
    """Load and validate unmodified D-174 artifacts and attach public OOD-01 paragraph text for Slice A."""
    inputs = _input_hashes(at)
    d174_freeze = d132._load(at.d174_out / 'freeze.json')
    d174_results = d132._load(at.d174_out / 'results.json')

    if d174_results.get('local_valid') is not True:
        raise _refuse(f'D-174 results.json local_valid is {d174_results.get("local_valid")!r}, expected True')
    if d174_results.get('forced_finds_safe') is not True:
        raise _refuse(f'D-174 results.json forced_finds_safe is {d174_results.get("forced_finds_safe")!r}, expected True')
    d174_judge_answered = (d174_results.get('slice_a') or {}).get('judge_answered')
    if d174_judge_answered != 0:
        raise _refuse(f'D-174 results.json slice_a.judge_answered is {d174_judge_answered!r}, expected 0')

    # Reconstruct public paragraph texts from sections.jsonl
    sec_path = at.output / d173.SECTIONS_REL
    sections = d132.load_rows(sec_path)
    para_by_id: dict[str, dict] = {}
    all_sec_docs: set[str] = set()
    for s in sections:
        if s.get('source') not in PUBLIC_SOURCES:
            raise _refuse(f'non-public section in sections.jsonl: source={s.get("source")!r}')
        doc_s, sec_s = str(s['doc']), str(s['section'])
        all_sec_docs.add(doc_s)
        sent_cursor = 0
        for p_idx, p in enumerate(s['paragraphs']):
            frames = list(p['frame'])
            n = len(frames)
            pid = f'{doc_s}::{sec_s}::p{p_idx}'
            para_by_id[pid] = {
                'paragraph_id': pid,
                'doc': doc_s,
                'section': sec_s,
                'source': s['source'],
                'heading': s.get('heading') or '',
                'sentences': frames,
                'sentence_indices': [sent_cursor + j for j in range(n)],
            }
            sent_cursor += n

    slice_a_plan: list[dict] = list(d174_freeze['plan']['slice_a'])
    rep_indices: list[int] = list(d174_freeze['plan']['judge_repeat_a_indices'])
    slice_a_full: list[dict] = []
    slice_a_docs: set[str] = set()
    for it in slice_a_plan:
        pid = it['paragraph_id']
        if pid not in para_by_id:
            raise _refuse(f'Slice A paragraph_id {pid!r} not found in sections.jsonl')
        p = para_by_id[pid]
        if (
            p['doc'] != it['doc']
            or p['section'] != it['section']
            or p['source'] != it['source']
            or len(p['sentences']) != int(it['n_sentences'])
            or p['sentence_indices'] != list(it['sentence_indices'])
        ):
            raise _refuse(f'Slice A paragraph metadata mismatch for {pid!r}')
        slice_a_docs.add(p['doc'])
        slice_a_full.append({
            **it,
            'heading': p['heading'],
            'sentences': p['sentences'],
        })

    if d174_freeze.get('check_cases') != d174.CHECK_CASES:
        raise _refuse('D-174 freeze.json check_cases does not match d174.CHECK_CASES')
    isolation = d173.check_isolation(at.moves, slice_a_docs | all_sec_docs)
    return {
        'inputs_sha256': inputs,
        'd174_freeze': d174_freeze,
        'd174_results': d174_results,
        'slice_a': slice_a_full,
        'slice_a_plan': slice_a_plan,
        'judge_repeat_a_indices': rep_indices,
        'allowed_docs': slice_a_docs,
        'isolation': isolation,
    }


def code_hashes() -> dict[str, str]:
    """SHA-256 of every experiment/service module executed in Step 2 (including d174, d147, d175)."""
    out = dict(d174.code_hashes())
    rel = 'experiments/d175_mv131_part2_judge.py'
    out[rel] = d132._sha((REPO / rel).read_bytes())
    return dict(sorted(out.items()))


def prompt_hashes() -> dict[str, str]:
    """SHA-256 of deterministic judge system prompt, user templates, and synthetic check suite."""
    sample = ['Alpha measures the first quantity.', 'Beta explains why it occurs.']
    return {
        'judge_system_prompt': d132._sha(JUDGE_SYSTEM_PROMPT.encode('utf-8')),
        'judge_role_template': d132._sha(
            d174.build_judge_prompt('compare_or_contrast', 'Sample', sample, source=INVENTED_SOURCE).encode('utf-8')
        ),
        'judge_mark_template': d132._sha(
            d174.build_judge_prompt('hedged', 'Sample', sample, source=INVENTED_SOURCE).encode('utf-8')
        ),
        'check_cases': d132._sha(d132._json_bytes(d174.CHECK_CASES)),
    }


def estimate_sonnet_cost_d175(at: At, ctx: dict) -> dict:
    """Deterministic token & USD estimate for 3-read majority vote claude-sonnet-5-5 under D-147 pricing."""
    usd_rates = d147.JUDGES['sonnet']['usd']
    sys_bytes = len(JUDGE_SYSTEM_PROMPT.encode('utf-8'))
    est_out_tokens_per_call = 48

    synth_item_bytes = [
        sys_bytes + len(d174.build_judge_prompt(c['label'], c['heading'], c['sentences'], source=INVENTED_SOURCE).encode('utf-8'))
        for c in d174.CHECK_CASES
    ]
    slice_a = ctx['slice_a']
    rep_item_bytes = [
        sys_bytes + len(
            d174.build_judge_prompt(
                slice_a[i]['label'], slice_a[i]['heading'], slice_a[i]['sentences'], source=slice_a[i]['source']
            ).encode('utf-8')
        )
        for i in ctx['judge_repeat_a_indices']
    ]
    main_item_bytes = [
        sys_bytes + len(
            d174.build_judge_prompt(
                it['label'], it['heading'], it['sentences'], source=it['source']
            ).encode('utf-8')
        )
        for it in slice_a
    ]

    # Each item runs VOTES_PER_ITEM = 3 independent calls
    n_adm_items = len(synth_item_bytes) + 2 * len(rep_item_bytes)
    n_main_items = len(main_item_bytes)
    n_adm_calls = n_adm_items * VOTES_PER_ITEM
    n_main_calls = n_main_items * VOTES_PER_ITEM
    total_calls = n_adm_calls + n_main_calls

    per_item_all = synth_item_bytes + rep_item_bytes + rep_item_bytes + main_item_bytes
    total_prompt_bytes = sum(per_item_all) * VOTES_PER_ITEM

    # 1. Uncached mean estimate (0.40 tok/byte input, 48 tok/call output)
    est_in_tokens = int(math.ceil(total_prompt_bytes * d147.EST_TOKENS_PER_BYTE))
    est_out_tokens = total_calls * est_out_tokens_per_call
    est_usd = (est_in_tokens * usd_rates['input'] + est_out_tokens * usd_rates['output']) / 1e6

    # 2. Cache-assisted estimate (vote 0 writes cache, votes 1 & 2 hit cache)
    write_bytes = sum(per_item_all)
    hit_bytes = sum(per_item_all) * (VOTES_PER_ITEM - 1)
    est_cached_usd = (
        write_bytes * d147.EST_TOKENS_PER_BYTE * usd_rates['write']
        + hit_bytes * d147.EST_TOKENS_PER_BYTE * usd_rates['hit']
        + est_out_tokens * usd_rates['output']
    ) / 1e6

    # 3. Worst-case reservation bound (nominal 1 attempt/vote: 1 tok/byte at cache-write + max_tokens output)
    worst_nominal_usd = (
        (total_prompt_bytes + 256 * total_calls) * usd_rates['write']
        + total_calls * JUDGE_DECODING['max_tokens'] * usd_rates['output']
    ) / 1e6
    worst_with_retries_usd = worst_nominal_usd * MAX_PARSE_ATTEMPTS

    ledger_spent_usd = 0.0
    if at.ledger.is_file():
        ledger_spent_usd = round(d147.KeyLedger(at.ledger, ROW, {}).spent, 6)

    return {
        'model': JUDGE_MODEL,
        'pricing_usd_per_mtok': usd_rates,
        'pricing_looked_up': d147.LOOKED_UP,
        'votes_per_item': VOTES_PER_ITEM,
        'max_attempts_per_call': MAX_PARSE_ATTEMPTS,
        'admission_items': n_adm_items,
        'main_slice_a_items': n_main_items,
        'admission_calls_nominal': n_adm_calls,
        'main_slice_a_calls_nominal': n_main_calls,
        'total_calls_nominal': total_calls,
        'total_calls_max_with_retries': total_calls * MAX_PARSE_ATTEMPTS,
        'total_prompt_bytes_nominal': total_prompt_bytes,
        'estimated_input_tokens_nominal': est_in_tokens,
        'estimated_output_tokens_nominal': est_out_tokens,
        'estimated_usd': round(est_usd, 4),
        'estimated_with_cache_usd': round(est_cached_usd, 4),
        'worst_case_nominal_bound_usd': round(worst_nominal_usd, 4),
        'worst_case_with_retries_bound_usd': round(worst_with_retries_usd, 4),
        'per_run_cap_usd': PER_RUN_CAP_USD,
        'key_total_cap_usd': KEY_TOTAL_CAP_USD,
        'ledger_spent_at_freeze_usd': ledger_spent_usd,
        'ledger_remaining_at_freeze_usd': round(KEY_TOTAL_CAP_USD - ledger_spent_usd, 6),
        'fits_per_run_cap': est_usd <= PER_RUN_CAP_USD,
        'fits_per_run_cap_worst_nominal': worst_nominal_usd <= PER_RUN_CAP_USD,
        'fits_key_total_cap': (ledger_spent_usd + est_usd) <= KEY_TOTAL_CAP_USD,
    }


def _build_freeze_payload(at: At) -> dict:
    ctx = _load_d174_context(at)
    d174._assert_no_corpus_leakage(ctx['slice_a'])
    sonnet_est = estimate_sonnet_cost_d175(at, ctx)

    plan_obj = {
        'slice_a': ctx['slice_a_plan'],
        'judge_repeat_a_indices': ctx['judge_repeat_a_indices'],
    }
    population = {
        'slice_a_pairs': len(ctx['slice_a']),
        'documents_covered': len(ctx['allowed_docs']),
        'judge_repeat_a_pairs': len(ctx['judge_repeat_a_indices']),
        'synthetic_check_cases': len(d174.CHECK_CASES),
        'votes_per_item': VOTES_PER_ITEM,
        'admission_calls_nominal': sonnet_est['admission_calls_nominal'],
        'main_slice_a_calls_nominal': sonnet_est['main_slice_a_calls_nominal'],
    }

    return {
        'status': 'frozen',
        'row': ROW,
        'part': '2b',
        'decision': 'D-175',
        'terminal_repair_attempt': True,
        'provisional': True,
        'not_a_gate_pass': True,
        'basis': (
            'LLM-built and provisional; reuses unmodified D-174 local outputs (c2.gemma-26b, c0.qwen3.8-27b-hq) '
            'with one repaired held-back claude-sonnet-5-5 judge (system prompt + single-JSON extractor, '
            'attempts=2 on parse failure, 3-read majority vote) on public OOD-01 text only; '
            'no person judged a sentence or paragraph.'
        ),
        'cloud_spend_usd': 0.0,
        'requests_sent': 0,
        'gpu_used': False,
        'local_models': MODELS,
        'judge_model': JUDGE_MODEL,
        'judge_system_prompt': JUDGE_SYSTEM_PROMPT,
        'seeds': SEEDS,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'judge_decoding': JUDGE_DECODING,
        'judge_admission_bars': JUDGE_ADMISSION_BARS,
        'main_answered_bar': MAIN_ANSWERED_BAR,
        'gain_bars': GAIN_BARS,
        'outcomes': OUTCOMES,
        'd174_preconditions': {
            'local_valid': ctx['d174_results']['local_valid'],
            'forced_finds_safe': ctx['d174_results']['forced_finds_safe'],
            'd174_outcome': ctx['d174_results'].get('outcome'),
            'd174_slice_a_judge_answered': ctx['d174_results']['slice_a']['judge_answered'],
        },
        'isolation': ctx['isolation'],
        'population': population,
        'sonnet_cost_estimate': sonnet_est,
        'inputs_sha256': ctx['inputs_sha256'],
        'prompt_sha256': prompt_hashes(),
        'code_sha256': code_hashes(),
        'plan_sha256': d132._sha(d132._json_bytes(plan_obj)),
        'plan': plan_obj,
        'check_cases': d174.CHECK_CASES,
    }


def freeze(at: At = PRODUCTION) -> dict:
    """Write private output/moves/mv131-part2b-r313/freeze.json cleanly (CPU-only, zero API calls)."""
    if at.out.exists():
        existing = sorted(p.name for p in at.out.iterdir())
        if existing:
            raise _refuse(f'{at.out} already exists and is non-empty: {existing}')
    payload = _build_freeze_payload(at)
    at.out.mkdir(parents=True, exist_ok=True)
    data = d132._json_bytes(payload)
    freeze_path = at.out / 'freeze.json'
    freeze_path.write_bytes(data)
    files = sorted(p.name for p in at.out.iterdir())
    return {
        'ok': True,
        'freeze_sha256': d132._sha(data),
        'files': files,
        'population': payload['population'],
        'isolation': payload['isolation'],
        'sonnet_cost_estimate': payload['sonnet_cost_estimate'],
        'inputs_sha256': payload['inputs_sha256'],
        'prompt_sha256': payload['prompt_sha256'],
        'code_files': len(payload['code_sha256']),
    }


def verify_freeze(at: At = PRODUCTION, *, allow_step2: bool = False) -> dict:
    """Verify every pinned D-174 hash, code/prompt hash, 0 private overlap, and directory cleanliness."""
    freeze_path = at.out / 'freeze.json'
    if not freeze_path.is_file():
        raise _refuse(f'missing {freeze_path}')
    files = sorted(p.name for p in at.out.iterdir())
    if not allow_step2:
        if files != ['freeze.json']:
            raise _refuse(f'directory is not clean before Step 2; found files={files}')
    else:
        unexpected = sorted(set(files) - STEP2_ALLOWED_ENTRIES)
        if unexpected:
            raise _refuse(f'unexpected entries in {at.out}: {unexpected}')

    held = d132._load(freeze_path)
    fresh = json.loads(json.dumps(_build_freeze_payload(at)))
    pinned_keys = (
        'local_models', 'judge_model', 'judge_system_prompt', 'seeds', 'bootstrap_draws',
        'judge_decoding', 'judge_admission_bars', 'main_answered_bar', 'gain_bars',
        'd174_preconditions', 'population', 'inputs_sha256', 'prompt_sha256',
        'code_sha256', 'plan_sha256', 'check_cases',
    )
    mismatched = [k for k in pinned_keys if held.get(k) != fresh.get(k)]
    if mismatched:
        raise _refuse(f'freeze verification failed; mismatched fields: {mismatched}')
    return {
        'ok': True,
        'freeze_sha256': d132._sha(freeze_path.read_bytes()),
        'files': files,
        'population': held['population'],
        'isolation': fresh['isolation'],
        'code_files': len(held['code_sha256']),
        'inputs': len(held['inputs_sha256']),
    }


# --- Step 2: Repaired Claude Sonnet 5.5 client, attempts=2 retry, 3-read majority vote ----------------------------

class _DefaultAnthropicTransport:
    def __init__(self):
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), tp._NoRedirect())

    def send(self, url: str, body: bytes, headers: dict, timeout: float) -> bytes:
        check_url(url, NetworkPolicy.allow_remote([d147.HOST]))
        req = urllib.request.Request(url, data=body, headers=headers)
        with self.opener.open(req, timeout=timeout) as resp:
            return resp.read()


class SonnetJudgeClient:
    """Repaired claude-sonnet-5-5 client with explicit system prompt, PublicTextGuard, and D-147 KeyLedger."""

    def __init__(
        self,
        *,
        guard: d174.PublicTextGuard,
        ledger: d147.KeyLedger,
        env_file: Path,
        allow_cloud: bool,
        model: str = JUDGE_MODEL,
        transport=None,
        rate_limit_waits: tuple[float, ...] = DEFAULT_RATE_LIMIT_WAITS,
    ):
        d174.check_judge_model(model)
        if allow_cloud is not True:
            raise _refuse('this sends public text to a cloud judge; pass --allow-cloud')
        self.guard = guard
        self.ledger = ledger
        self.model = model
        self._key = d147.load_key(env_file)
        self.transport = transport or _DefaultAnthropicTransport()
        self.rate_limit_waits = tuple(rate_limit_waits)

    def ask(self, *, phase: str, prompt: str, source: str, doc_id: str | None) -> dict:
        d174.check_judge_model(self.model)
        # Private-text guard MUST run BEFORE any money reservation or network call
        self.guard.check(prompt, source=source, doc_id=doc_id)

        sys_size = len(JUDGE_SYSTEM_PROMPT.encode('utf-8'))
        size = len(prompt.encode('utf-8')) + sys_size
        usd_rates = d147.JUDGES['sonnet']['usd']
        worst = ((size + 256) * usd_rates['write'] + JUDGE_DECODING['max_tokens'] * usd_rates['output']) / 1e6

        body = json.dumps({
            'model': self.model,
            'system': JUDGE_SYSTEM_PROMPT,
            'max_tokens': JUDGE_DECODING['max_tokens'],
            'thinking': JUDGE_DECODING['thinking'],
            'cache_control': {'type': 'ephemeral'},
            'messages': [{'role': 'user', 'content': prompt}],
        }).encode('utf-8')
        headers = {
            'Content-Type': 'application/json',
            'X-Api-Key': self._key,
            'Anthropic-Version': d147.VERSION,
            'User-Agent': 'mv131-part2b-judge/1',
        }

        raw = b''
        rid = -1
        for retry_idx in range(len(self.rate_limit_waits) + 1):
            row_spent = sum(v for k, v in self.ledger.spending.items() if k[0] == self.ledger.row)
            if row_spent + worst > PER_RUN_CAP_USD + 1e-9:
                raise oj.OutOfMoney(f'{ROW} per-run cap', row_spent + worst, PER_RUN_CAP_USD)
            if self.ledger.spent + worst > KEY_TOTAL_CAP_USD + 1e-9:
                raise oj.Stopped(d147.KEY_STOP)

            rid = self.ledger.reserve(worst, phase, self.model)
            try:
                raw = self.transport.send(d147.URL, body, headers, JUDGE_DECODING['timeout_seconds'])
                break
            except urllib.error.HTTPError as exc:
                code = exc.code
                if 400 <= code < 500 or code == 529:
                    self.ledger.settle(rid, 0.0, http=code)
                if code in (429, 529) and retry_idx < len(self.rate_limit_waits):
                    wait_s = self.rate_limit_waits[retry_idx]
                    if wait_s > 0:
                        time.sleep(wait_s)
                    continue
                raise oj.Stopped(f'provider: http {code}') from None
            except Exception as exc:
                if oj._offline(exc):
                    self.ledger.settle(rid, 0.0)
                    raise oj.Stopped('provider: not reached') from None
                raise

        data = json.loads(raw) if raw else {}
        usage = data.get('usage') if isinstance(data.get('usage'), dict) else {}
        detail = usage.get('output_tokens_details')
        thought = tp._count(detail.get('thinking_tokens')) if isinstance(detail, dict) else None
        counts = {k: tp._count(usage.get(k)) for k in d147.COUNTS}
        if counts['input_tokens'] is not None and counts['output_tokens'] is not None:
            counts = {k: n or 0 for k, n in counts.items()}
            usd = sum(n * usd_rates[p] for n, p in zip(counts.values(), ('input', 'write', 'hit', 'output'))) / 1e6
            self.ledger.settle(rid, usd, **counts, **({} if thought is None else {'thinking_tokens': thought}))
        blocks = [b for b in (data.get('content') or []) if isinstance(b, dict)]
        text = ''.join(b['text'] for b in blocks if b.get('type') == 'text' and isinstance(b.get('text'), str))
        stop = data.get('stop_reason')
        error = None if (stop == 'end_turn' and text.strip()) else (stop or 'empty')
        return {
            'text': None if error else text,
            'error': error,
            'final': stop == 'refusal',
            'model': data.get('model'),
            'usage': counts,
        }


def ask_single_vote(
    client: SonnetJudgeClient,
    *,
    phase: str,
    prompt: str,
    source: str,
    doc_id: str | None,
    n_sentences: int,
    is_role: bool,
    max_attempts: int = MAX_PARSE_ATTEMPTS,
) -> tuple[dict | None, int, str | None]:
    """Execute one vote call honoring attempts=2 on parse failure (at most 1 retry)."""
    last_err: str | None = None
    for attempt in range(1, max_attempts + 1):
        res = client.ask(phase=phase, prompt=prompt, source=source, doc_id=doc_id)
        ans = parse_hierarchy_reply_d175(res['text'], n_sentences, is_role=is_role)
        if ans is not None:
            return ans, attempt, None
        last_err = res['error'] or 'parse_failed'
        if res.get('final'):
            return None, attempt, last_err
    return None, max_attempts, last_err


def _make_judge_client(
    at: At,
    ctx: dict,
    *,
    allow_cloud: bool,
    model: str,
    transport=None,
    rate_limit_waits: tuple[float, ...] = DEFAULT_RATE_LIMIT_WAITS,
) -> tuple[SonnetJudgeClient, d147.KeyLedger, set[str]]:
    d174.check_judge_model(model)
    forbidden = d174.load_forbidden_docs(at.moves)
    guard = d174.PublicTextGuard(allowed_docs=ctx['allowed_docs'], forbidden_docs=forbidden)
    ledger = d147.KeyLedger(
        at.ledger,
        ROW,
        {
            ('admission', JUDGE_MODEL): PER_RUN_CAP_USD,
            ('slice_a', JUDGE_MODEL): PER_RUN_CAP_USD,
        },
    )
    client = SonnetJudgeClient(
        guard=guard,
        ledger=ledger,
        env_file=at.env_file,
        allow_cloud=allow_cloud,
        model=model,
        transport=transport,
        rate_limit_waits=rate_limit_waits,
    )
    return client, ledger, forbidden


def _admission_journal(at: At) -> Path:
    return at.out / 'run' / 'judge-admission.jsonl'


def _main_journal(at: At) -> Path:
    return at.out / 'run' / 'judge-main.jsonl'


def _item_vote_answers(done: dict[str, dict], item_key: str) -> list[dict | None]:
    return [(done.get(f'{item_key}:v{v}') or {}).get('answer') for v in range(VOTES_PER_ITEM)]


def _summarize_votes(done: dict[str, dict], item_keys: list[str]) -> dict:
    unanimous = 0
    majority_2_of_3 = 0
    unanswered_split = 0
    unanswered_insufficient_parsed = 0
    retried_votes = 0
    for ik in item_keys:
        answers = _item_vote_answers(done, ik)
        for v in range(VOTES_PER_ITEM):
            rec = done.get(f'{ik}:v{v}') or {}
            if int(rec.get('attempts') or 0) > 1:
                retried_votes += 1
        parsed = [a for a in answers if a is not None]
        if len(parsed) < MAJORITY_MIN:
            unanswered_insufficient_parsed += 1
            continue
        counts = Counter(canonical_localization_key(a) for a in parsed)
        best_count = counts.most_common(1)[0][1]
        if best_count == VOTES_PER_ITEM:
            unanimous += 1
        elif best_count >= MAJORITY_MIN:
            majority_2_of_3 += 1
        else:
            unanswered_split += 1
    return {
        'items': len(item_keys),
        'unanimous_3_of_3': unanimous,
        'majority_2_of_3': majority_2_of_3,
        'unanswered_split': unanswered_split,
        'unanswered_insufficient_parsed': unanswered_insufficient_parsed,
        'retried_votes': retried_votes,
    }


def check_judge(
    at: At,
    *,
    allow_cloud: bool,
    model: str = JUDGE_MODEL,
    transport=None,
    rate_limit_waits: tuple[float, ...] = DEFAULT_RATE_LIMIT_WAITS,
) -> dict:
    """Step 2 admission gate for repaired claude-sonnet-5-5 (3-read majority vote, attempts=2)."""
    d174.check_judge_model(model)
    if allow_cloud is not True:
        raise _refuse('check-judge requires --allow-cloud')
    verify_freeze(at, allow_step2=True)
    ctx = _load_d174_context(at)
    client, ledger, forbidden = _make_judge_client(
        at, ctx, allow_cloud=allow_cloud, model=model, transport=transport, rate_limit_waits=rate_limit_waits,
    )

    jpath = _admission_journal(at)
    done, _, _ = d174._load_journal(jpath)
    d174._append_jsonl(jpath, {'type': 'header', 'stage': 'admission', 'model': model, 'votes_per_item': VOTES_PER_ITEM})

    # 1. Synthetic trial & rule-check (16 cases x 3 votes)
    for idx, case in enumerate(d174.CHECK_CASES):
        item_key = f'synth:{idx}'
        is_role = d174._label_task(case['label']) == 'roles'
        prompt = d174.build_judge_prompt(case['label'], case['heading'], case['sentences'], source=INVENTED_SOURCE)
        for vote in range(VOTES_PER_ITEM):
            jk = f'{item_key}:v{vote}'
            if jk in done:
                continue
            ans, attempts, err = ask_single_vote(
                client,
                phase='admission',
                prompt=prompt,
                source=INVENTED_SOURCE,
                doc_id=None,
                n_sentences=len(case['sentences']),
                is_role=is_role,
            )
            rec = {
                'type': 'record',
                'job_key': jk,
                'item_key': item_key,
                'stage': 'synth',
                'idx': idx,
                'vote': vote,
                'model': model,
                'attempts': attempts,
                'error': err,
                'status': 'ok' if ans is not None else 'unanswered',
                'answer': ans,
            }
            d174._append_jsonl(jpath, rec)
            done[jk] = rec

    # 2. Repeat stability on exact D-174 30 hard-case pairs (asked twice x 3 votes each)
    slice_a = ctx['slice_a']
    rep_indices: list[int] = ctx['judge_repeat_a_indices']
    for rep_round in (1, 2):
        for i in rep_indices:
            item_key = f'rep{rep_round}:{i}'
            it = slice_a[i]
            prompt = d174.build_judge_prompt(
                it['label'], it['heading'], it['sentences'],
                source=it['source'], doc_id=it['doc'], forbidden_docs=forbidden,
            )
            for vote in range(VOTES_PER_ITEM):
                jk = f'{item_key}:v{vote}'
                if jk in done:
                    continue
                ans, attempts, err = ask_single_vote(
                    client,
                    phase='admission',
                    prompt=prompt,
                    source=it['source'],
                    doc_id=it['doc'],
                    n_sentences=it['n_sentences'],
                    is_role=(it['task'] == 'roles'),
                )
                rec = {
                    'type': 'record',
                    'job_key': jk,
                    'item_key': item_key,
                    'stage': f'rep{rep_round}',
                    'idx': i,
                    'vote': vote,
                    'model': model,
                    'attempts': attempts,
                    'error': err,
                    'status': 'ok' if ans is not None else 'unanswered',
                    'answer': ans,
                }
                d174._append_jsonl(jpath, rec)
                done[jk] = rec

    # Score admission gate via 3-read majority vote (all unrounded Fractions)
    synth_majority = [majority_vote(_item_vote_answers(done, f'synth:{i}')) for i in range(len(d174.CHECK_CASES))]
    trial_parsed = sum(a is not None for a in synth_majority)
    synth_correct = 0
    for ans, case in zip(synth_majority, d174.CHECK_CASES):
        if (
            ans is not None
            and d174.localization_matches(
                ans['status'], ans['sentences'], case['expected']['status'], case['expected']['sentences']
            )
            and ans['two_functions'] == case['expected']['two_functions']
        ):
            synth_correct += 1

    rep_both: list[tuple[dict, dict]] = []
    for i in rep_indices:
        a1 = majority_vote(_item_vote_answers(done, f'rep1:{i}'))
        a2 = majority_vote(_item_vote_answers(done, f'rep2:{i}'))
        if a1 is not None and a2 is not None:
            rep_both.append((a1, a2))

    rep_matches = sum(
        d174.localization_matches(a['status'], a['sentences'], b['status'], b['sentences'])
        for a, b in rep_both
    )

    trial_ok = trial_parsed >= JUDGE_ADMISSION_BARS['trial_min']
    synth_rate = Fraction(synth_correct, len(d174.CHECK_CASES))
    synth_ok = synth_rate >= Fraction(JUDGE_ADMISSION_BARS['check_accuracy'])
    twice_rate = Fraction(len(rep_both), len(rep_indices)) if rep_indices else Fraction(0)
    twice_ok = twice_rate >= Fraction(JUDGE_ADMISSION_BARS['repeat_answered_twice'])
    rep_match_rate = Fraction(rep_matches, len(rep_both)) if (twice_ok and rep_both) else None
    rep_match_ok = rep_match_rate is not None and rep_match_rate >= Fraction(JUDGE_ADMISSION_BARS['repeat_match'])

    admitted = trial_ok and synth_ok and twice_ok and rep_match_ok
    failed = []
    if not trial_ok:
        failed.append('trial_below_15_of_16')
    if not synth_ok:
        failed.append('synthetic_below_0.85')
    if not twice_ok:
        failed.append('repeat_answered_twice_below_0.95')
    elif not rep_match_ok:
        failed.append('repeat_match_below_0.85')

    admission_doc = {
        'row': ROW,
        'decision': 'D-175',
        'model': model,
        'admitted': admitted,
        'failed_bars': failed,
        'trial_parsed': trial_parsed,
        'trial_total': len(d174.CHECK_CASES),
        'synthetic_correct': synth_correct,
        'synthetic_total': len(d174.CHECK_CASES),
        'synthetic_accuracy': float(synth_rate),
        'repeat_answered_twice': len(rep_both),
        'repeat_total': len(rep_indices),
        'repeat_answered_twice_rate': float(twice_rate),
        'repeat_matches': rep_matches,
        'repeat_match_rate': float(rep_match_rate) if rep_match_rate is not None else None,
        'repeat_match_rate_over_total': float(Fraction(rep_matches, len(rep_indices))) if rep_indices else 0.0,
        'vote_diagnostics': {
            'synth': _summarize_votes(done, [f'synth:{i}' for i in range(len(d174.CHECK_CASES))]),
            'rep1': _summarize_votes(done, [f'rep1:{i}' for i in rep_indices]),
            'rep2': _summarize_votes(done, [f'rep2:{i}' for i in rep_indices]),
        },
        'row_spent_usd': round(sum(v for k, v in ledger.spending.items() if k[0] == ROW), 6),
        'key_spent_usd': round(ledger.spent, 6),
    }
    d132.put(at.out / 'judge-admission.json', d132._json_bytes(admission_doc))
    return admission_doc


def read_judge(
    at: At,
    *,
    allow_cloud: bool,
    model: str = JUDGE_MODEL,
    transport=None,
    rate_limit_waits: tuple[float, ...] = DEFAULT_RATE_LIMIT_WAITS,
) -> dict:
    """Step 2: blind Slice A localization by admitted claude-sonnet-5-5 (3-read majority vote, attempts=2)."""
    d174.check_judge_model(model)
    if allow_cloud is not True:
        raise _refuse('read-judge requires --allow-cloud')
    verify_freeze(at, allow_step2=True)

    adm_path = at.out / 'judge-admission.json'
    if not adm_path.is_file():
        raise _refuse('run check-judge before read-judge')
    adm = d132._load(adm_path)
    if not adm.get('admitted'):
        raise _refuse('claude-sonnet-5-5 was not admitted; refusing read-judge')

    ctx = _load_d174_context(at)
    client, ledger, forbidden = _make_judge_client(
        at, ctx, allow_cloud=allow_cloud, model=model, transport=transport, rate_limit_waits=rate_limit_waits,
    )

    jpath = _main_journal(at)
    done, _, _ = d174._load_journal(jpath)
    d174._append_jsonl(jpath, {'type': 'header', 'stage': 'slice_a', 'model': model, 'votes_per_item': VOTES_PER_ITEM})

    slice_a = ctx['slice_a']
    ran = 0
    for i, it in enumerate(slice_a):
        item_key = f'slice_a:{i}'
        prompt = d174.build_judge_prompt(
            it['label'], it['heading'], it['sentences'],
            source=it['source'], doc_id=it['doc'], forbidden_docs=forbidden,
        )
        for vote in range(VOTES_PER_ITEM):
            jk = f'{item_key}:v{vote}'
            if jk in done:
                continue
            ans, attempts, err = ask_single_vote(
                client,
                phase='slice_a',
                prompt=prompt,
                source=it['source'],
                doc_id=it['doc'],
                n_sentences=it['n_sentences'],
                is_role=(it['task'] == 'roles'),
            )
            rec = {
                'type': 'record',
                'job_key': jk,
                'item_key': item_key,
                'stage': 'slice_a',
                'idx': i,
                'vote': vote,
                'model': model,
                'attempts': attempts,
                'error': err,
                'status': 'ok' if ans is not None else 'unanswered',
                'answer': ans,
            }
            d174._append_jsonl(jpath, rec)
            done[jk] = rec
            ran += 1

    return {
        'stage': 'read-judge',
        'model': model,
        'items': len(slice_a),
        'total_votes': len(slice_a) * VOTES_PER_ITEM,
        'new_votes': ran,
        'vote_diagnostics': _summarize_votes(done, [f'slice_a:{i}' for i in range(len(slice_a))]),
        'row_spent_usd': round(sum(v for k, v in ledger.spending.items() if k[0] == ROW), 6),
        'key_spent_usd': round(ledger.spent, 6),
    }


# --- Pure scoring & exhaustive D-175 decision rules ---------------------------------------------------------------

def decide_outcome_d175(
    *,
    judge_admitted: bool,
    judge_main_valid: bool,
    delta_vs_baseline: float | None,
    ci_low_vs_baseline: float | None,
    delta_vs_control: float | None,
    ci_low_vs_control: float | None,
) -> str:
    """Exhaustive 4-way D-175 outcome rule (unrounded comparisons; D-174 local_valid & forced_finds_safe hold)."""
    if not judge_admitted:
        return 'judge_not_admitted'
    if not judge_main_valid:
        return 'not_measured'
    beats_base = (
        delta_vs_baseline is not None
        and ci_low_vs_baseline is not None
        and delta_vs_baseline >= GAIN_BARS['min_delta']
        and ci_low_vs_baseline > GAIN_BARS['ci_low_strictly_above']
    )
    beats_ctrl = (
        delta_vs_control is not None
        and ci_low_vs_control is not None
        and delta_vs_control >= GAIN_BARS['min_delta']
        and ci_low_vs_control > GAIN_BARS['ci_low_strictly_above']
    )
    return 'hierarchy_helps' if (beats_base and beats_ctrl) else 'no_gain_over_control'


def _load_d174_local_answers(at: At) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for reader in MODELS:
        jp = at.d174_out / 'run' / f'main-{reader}.jsonl'
        recs, _, _ = d174._load_journal(jp)
        out[reader] = {k: r.get('answer') for k, r in recs.items()}
    return out


def score(at: At = PRODUCTION, *, draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Score repaired Part 2b Sonnet judge against unmodified D-174 local outputs; write results.json."""
    verify_freeze(at, allow_step2=True)
    ctx = _load_d174_context(at)
    slice_a = ctx['slice_a']
    d174_results = ctx['d174_results']
    local_answers = _load_d174_local_answers(at)

    adm_path = at.out / 'judge-admission.json'
    judge_adm = d132._load(adm_path) if adm_path.is_file() else {'admitted': False, 'missing': True}
    judge_admitted = bool(judge_adm.get('admitted'))

    main_done, _, _ = d174._load_journal(_main_journal(at))
    judge_majority: list[dict | None] = [
        majority_vote(_item_vote_answers(main_done, f'slice_a:{i}'))
        for i in range(len(slice_a))
    ]
    judge_answered_a = sum(a is not None for a in judge_majority)
    bar_main = Fraction(MAIN_ANSWERED_BAR)
    judge_main_valid = judge_admitted and len(slice_a) > 0 and Fraction(judge_answered_a, len(slice_a)) >= bar_main

    slice_a_report: dict = {
        'judge_answered': judge_answered_a,
        'slice_a_total': len(slice_a),
        'judge_answered_rate': float(Fraction(judge_answered_a, len(slice_a))) if slice_a else 0.0,
        'vote_diagnostics': _summarize_votes(main_done, [f'slice_a:{i}' for i in range(len(slice_a))]) if main_done else None,
    }
    delta_base = ci_low_base = delta_ctrl = ci_low_ctrl = None

    if judge_main_valid:
        pooled_docs: list[str] = []
        pooled_srcs: list[str] = []
        pooled_base: list[float] = []
        pooled_ctrl: list[float] = []
        pooled_hier: list[float] = []
        per_reader_a: dict[str, dict] = {}

        for reader in MODELS:
            ans_map = local_answers[reader]
            r_docs, r_srcs, r_base, r_ctrl, r_hier = [], [], [], [], []
            for i, it in enumerate(slice_a):
                j_ans = judge_majority[i]
                c_ans = ans_map.get(f'control:first:A:{i}')
                h_ans = ans_map.get(f'hierarchy:first:A:{i}')
                if j_ans is None or c_ans is None or h_ans is None:
                    continue
                b_sents = it['baseline_stored'][reader]
                b_status = 'present_not_located' if not b_sents else 'single_sentence'
                c_status = 'present_not_located' if not c_ans else 'single_sentence'

                m_base = 1.0 if d174.localization_matches(b_status, b_sents, j_ans['status'], j_ans['sentences']) else 0.0
                m_ctrl = 1.0 if d174.localization_matches(c_status, c_ans, j_ans['status'], j_ans['sentences']) else 0.0
                m_hier = 1.0 if d174.localization_matches(h_ans['status'], h_ans['sentences'], j_ans['status'], j_ans['sentences']) else 0.0

                r_docs.append(it['doc'])
                r_srcs.append(it['source'])
                r_base.append(m_base)
                r_ctrl.append(m_ctrl)
                r_hier.append(m_hier)

            per_reader_a[reader] = {
                'n_paired': len(r_hier),
                'baseline_match_rate': float(sum(r_base) / len(r_base)) if r_base else None,
                'control_match_rate': float(sum(r_ctrl) / len(r_ctrl)) if r_ctrl else None,
                'hierarchy_match_rate': float(sum(r_hier) / len(r_hier)) if r_hier else None,
                'delta_vs_baseline': d174.bootstrap_mean_and_ci(
                    r_docs, r_srcs, [h - b for h, b in zip(r_hier, r_base)], draws=draws, seed=SEEDS['bootstrap'] + 1
                ),
                'delta_vs_control': d174.bootstrap_mean_and_ci(
                    r_docs, r_srcs, [h - c for h, c in zip(r_hier, r_ctrl)], draws=draws, seed=SEEDS['bootstrap'] + 2
                ),
            }
            pooled_docs.extend(r_docs)
            pooled_srcs.extend(r_srcs)
            pooled_base.extend(r_base)
            pooled_ctrl.extend(r_ctrl)
            pooled_hier.extend(r_hier)

        boot_base = d174.bootstrap_mean_and_ci(
            pooled_docs, pooled_srcs, [h - b for h, b in zip(pooled_hier, pooled_base)], draws=draws, seed=SEEDS['bootstrap'] + 3
        )
        boot_ctrl = d174.bootstrap_mean_and_ci(
            pooled_docs, pooled_srcs, [h - c for h, c in zip(pooled_hier, pooled_ctrl)], draws=draws, seed=SEEDS['bootstrap'] + 4
        )
        delta_base, ci_low_base = boot_base['point'], boot_base['ci_low']
        delta_ctrl, ci_low_ctrl = boot_ctrl['point'], boot_ctrl['ci_low']
        slice_a_report.update({
            'n_pooled_pairs': len(pooled_hier),
            'baseline_match_rate': float(sum(pooled_base) / len(pooled_base)) if pooled_base else None,
            'control_match_rate': float(sum(pooled_ctrl) / len(pooled_ctrl)) if pooled_ctrl else None,
            'hierarchy_match_rate': float(sum(pooled_hier) / len(pooled_hier)) if pooled_hier else None,
            'delta_vs_baseline': boot_base,
            'delta_vs_control': boot_ctrl,
            'per_reader': per_reader_a,
        })

    outcome = decide_outcome_d175(
        judge_admitted=judge_admitted,
        judge_main_valid=judge_main_valid,
        delta_vs_baseline=delta_base,
        ci_low_vs_baseline=ci_low_base,
        delta_vs_control=delta_ctrl,
        ci_low_vs_control=ci_low_ctrl,
    )

    result = {
        'row': ROW,
        'part': '2b',
        'decision': 'D-175',
        'basis': (
            'LLM-built and provisional; unmodified D-174 local outputs (c2.gemma-26b, c0.qwen3.8-27b-hq) '
            'evaluated by repaired held-back claude-sonnet-5-5 (3-read majority vote) on public OOD-01 text only; '
            'no person judged a sentence or paragraph.'
        ),
        'local_models': MODELS,
        'judge_model': JUDGE_MODEL,
        'd174_inputs_sha256': ctx['inputs_sha256'],
        'outcome': outcome,
        'local_valid': True,
        'forced_finds_safe': True,
        'local_validity': d174_results['local_validity'],
        'slice_b_forced_finds': d174_results['slice_b_forced_finds'],
        'judge': judge_adm,
        'slice_a': slice_a_report,
    }
    d132.put(at.out / 'results.json', d132._json_bytes(result))
    return json.loads(json.dumps(result))


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'check-judge', 'read-judge', 'score'):
        p = sub.add_parser(name)
        p.add_argument('--output', type=Path, default=PRODUCTION.output)
        p.add_argument('--out', type=Path, default=PRODUCTION.out)
        p.add_argument('--d174-out', type=Path, default=PRODUCTION.d174_out)
        p.add_argument('--moves', type=Path, default=PRODUCTION.moves)
        p.add_argument('--ledger', type=Path, default=PRODUCTION.ledger)
        p.add_argument('--env-file', type=Path, default=PRODUCTION.env_file)
        if name == 'verify-freeze':
            p.add_argument('--allow-step2', action='store_true')
        if name in ('check-judge', 'read-judge'):
            p.add_argument('--allow-cloud', action='store_true')
            p.add_argument('--model', default=JUDGE_MODEL)
        if name == 'score':
            p.add_argument('--draws', type=int, default=BOOTSTRAP_DRAWS)

    a = ap.parse_args(argv)
    is_prod = (a.output == PRODUCTION.output and a.d174_out == PRODUCTION.d174_out and a.moves == PRODUCTION.moves)
    at = At(
        output=a.output,
        out=a.out,
        d174_out=a.d174_out,
        moves=a.moves,
        ledger=a.ledger,
        env_file=a.env_file,
        expected_inputs=EXPECTED_INPUTS if is_prod else None,
    )

    if a.command == 'freeze':
        got = freeze(at)
    elif a.command == 'verify-freeze':
        got = verify_freeze(at, allow_step2=a.allow_step2)
    elif a.command == 'check-judge':
        got = check_judge(at, allow_cloud=a.allow_cloud, model=a.model)
    elif a.command == 'read-judge':
        got = read_judge(at, allow_cloud=a.allow_cloud, model=a.model)
    elif a.command == 'score':
        got = score(at, draws=a.draws)
    else:
        raise _refuse(f'unknown command {a.command!r}')

    print(json.dumps(got, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
