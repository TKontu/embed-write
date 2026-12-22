"""TDD tests for experiments/d175_mv131_part2_judge.py (MV-131 Part 2b, D-175).

All tests run on synthetic temp fixtures with fake transports (zero local LLM calls,
zero Claude API calls, zero network sockets, $0.00 USD).
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error

from experiments import d147_claude_judge as d147
from experiments import d174_mv131_part2_hierarchy as d174
from experiments import d175_mv131_part2_judge as d175


def _make_synthetic_part2b_store(
    root: Path,
    *,
    n_docs: int = 8,
    n_slice_a: int = 30,
    d174_local_valid: bool = True,
    d174_forced_finds_safe: bool = True,
    d174_judge_answered: int = 0,
) -> d175.At:
    """Build a self-contained public-only synthetic store with unmodified D-174 artifacts."""
    output = root / 'output'
    moves = output / 'moves'
    d174_out = moves / 'mv131-part2-r313'
    out = moves / 'mv131-part2b-r313'
    ledger = output / 'claude-judge' / 'ledger.jsonl'
    env_file = root / '.env'

    (output / 'public-ood-eval').mkdir(parents=True, exist_ok=True)
    (moves / 'mv40-r313').mkdir(parents=True, exist_ok=True)
    (moves / 'mv33-r313').mkdir(parents=True, exist_ok=True)
    (d174_out / 'run').mkdir(parents=True, exist_ok=True)

    # Disjoint private discovery (33), locked test_half (29), and mv33 (7) doc IDs
    mv40_freeze = {
        'discovery': {'order': [{'section': [f'priv_disc_{i:02d}', 's0']} for i in range(33)]},
        'test': {'order': [{'section': [f'priv_test_{i:02d}', 's0']} for i in range(29)]},
    }
    (moves / 'mv40-r313' / 'freeze.json').write_text(json.dumps(mv40_freeze), encoding='utf-8')
    mv33_freeze = {'sections': [{'key': [f'priv_mv33_{i:02d}', 's0']} for i in range(7)]}
    (moves / 'mv33-r313' / 'freeze.json').write_text(json.dumps(mv33_freeze), encoding='utf-8')

    sections_lines: list[str] = []
    slice_a_plan: list[dict] = []

    paras_per_doc = max(4, (n_slice_a + n_docs - 1) // n_docs)
    p_global = 0
    for d_i in range(n_docs):
        doc_id = f'pub_doc_{d_i:02d}'
        source = 'arxiv' if d_i % 2 == 0 else 'gutenberg'
        sec_id = 'sec_0'
        paragraphs_obj = []
        sent_cursor = 0
        for p_i in range(paras_per_doc):
            n_sents = 4
            frames = [
                f'Synthetic public sentence {j + 1} of paragraph {p_i} in {doc_id} about apparatus {d_i}-{p_i}-{j}.'
                for j in range(n_sents)
            ]
            paragraphs_obj.append({'frame': frames})
            if len(slice_a_plan) < n_slice_a:
                idx = len(slice_a_plan)
                is_role = (idx % 2 == 0)
                label = 'compare_or_contrast' if is_role else 'hedged'
                task = 'roles' if is_role else 'marks'
                slice_a_plan.append({
                    'item_id': f'{label}::{doc_id}::{sec_id}::p{p_i}',
                    'slice': 'A',
                    'label': label,
                    'task': task,
                    'paragraph_idx': p_global,
                    'paragraph_id': f'{doc_id}::{sec_id}::p{p_i}',
                    'doc': doc_id,
                    'section': sec_id,
                    'source': source,
                    'n_sentences': n_sents,
                    'sentence_indices': [sent_cursor + j for j in range(n_sents)],
                    'hard_reason': 'level_mismatch',
                    'is_false_announcement': False,
                    'baseline_stored': {'gemma': [], 'qwen': []},
                })
            p_global += 1
            sent_cursor += n_sents

        sections_lines.append(json.dumps({
            'doc': doc_id,
            'section': sec_id,
            'heading': f'Heading {d_i}',
            'source': source,
            'paragraphs': paragraphs_obj,
        }))

    (output / 'public-ood-eval' / 'sections.jsonl').write_text('\n'.join(sections_lines) + '\n', encoding='utf-8')

    judge_repeat_a_indices = list(range(min(30, len(slice_a_plan))))
    d174_freeze = {
        'status': 'frozen',
        'row': 'MV-131-PART2',
        'part': 2,
        'decision': 'D-174',
        'local_models': d174.MODELS,
        'judge_model': d174.JUDGE_MODEL,
        'plan': {
            'slice_a': slice_a_plan,
            'slice_b': [],
            'local_repeat_a_indices': [],
            'local_repeat_b_indices': [],
            'judge_repeat_a_indices': judge_repeat_a_indices,
            'blind_hierarchy_order': [],
        },
        'check_cases': d174.CHECK_CASES,
    }
    (d174_out / 'freeze.json').write_text(json.dumps(d174_freeze), encoding='utf-8')

    d174_results = {
        'row': 'MV-131-PART2',
        'part': 2,
        'decision': 'D-174',
        'outcome': 'judge_not_admitted',
        'local_valid': d174_local_valid,
        'forced_finds_safe': d174_forced_finds_safe,
        'local_validity': {
            'gemma': {'valid': d174_local_valid},
            'qwen': {'valid': d174_local_valid},
        },
        'slice_b_forced_finds': {
            'gemma': {'n_answered': 135, 'forced_finds': 8, 'forced_find_rate': 8 / 135, 'passes_safety': d174_forced_finds_safe},
            'qwen': {'n_answered': 135, 'forced_finds': 4, 'forced_find_rate': 4 / 135, 'passes_safety': d174_forced_finds_safe},
        },
        'judge': {'admitted': False},
        'slice_a': {'judge_answered': d174_judge_answered, 'slice_a_total': len(slice_a_plan)},
    }
    (d174_out / 'results.json').write_text(json.dumps(d174_results), encoding='utf-8')

    # Unmodified D-174 local main journals:
    # baseline_stored = [] (not located)
    # control_reread = [1]
    # hierarchy_window = window [2, 3]
    for reader, model in d174.MODELS.items():
        lines = [json.dumps({'type': 'header', 'reader': reader, 'stage': 'main', 'model': model})]
        for i in range(len(slice_a_plan)):
            lines.append(json.dumps({
                'type': 'record',
                'job_key': f'control:first:A:{i}',
                'arm': 'control',
                'stage': 'first',
                'slice': 'A',
                'idx': i,
                'reader': reader,
                'model': model,
                'status': 'ok',
                'answer': [1],
            }))
            lines.append(json.dumps({
                'type': 'record',
                'job_key': f'hierarchy:first:A:{i}',
                'arm': 'hierarchy',
                'stage': 'first',
                'slice': 'A',
                'idx': i,
                'reader': reader,
                'model': model,
                'status': 'ok',
                'answer': {'status': 'window', 'sentences': [2, 3], 'two_functions': False},
            }))
        (d174_out / 'run' / f'main-{reader}.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    env_file.write_text('CLAUDE_JUDGE_API_KEY=sk-ant-test-dummy-key\n', encoding='utf-8')
    return d175.At(
        output=output,
        out=out,
        d174_out=d174_out,
        moves=moves,
        ledger=ledger,
        env_file=env_file,
        expected_inputs=None,
    )


class _FakeAnthropicTransport:
    """Fake Anthropic Messages API transport capturing requests and returning synthetic JSON bytes."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = 0
        self.requests: list[dict] = []

    def send(self, url: str, body: bytes, headers: dict, timeout: float) -> bytes:
        self.calls += 1
        req = json.loads(body.decode('utf-8'))
        self.requests.append(req)
        result = self.handler(req, self.calls)
        if isinstance(result, Exception):
            raise result
        text = result
        resp = {
            'model': req['model'],
            'stop_reason': 'end_turn',
            'content': [{'type': 'text', 'text': text}],
            'usage': {
                'input_tokens': 350,
                'cache_creation_input_tokens': 0,
                'cache_read_input_tokens': 0,
                'output_tokens': 36,
            },
        }
        return json.dumps(resp).encode('utf-8')


def _expected_synth_reply(prompt: str) -> str:
    for case in d174.CHECK_CASES:
        if case['sentences'][0] in prompt:
            return json.dumps(case['expected'])
    raise AssertionError('synthetic case prompt not matched')


class TestD175Part2bJudge(unittest.TestCase):

    def test_extract_single_json_object_and_strict_parser(self):
        # 1. Bare JSON accepted
        bare = '{"status": "single_sentence", "sentences": [2], "two_functions": false}'
        self.assertEqual(
            d175.parse_hierarchy_reply_d175(bare, 4, is_role=True),
            {'status': 'single_sentence', 'sentences': [2], 'two_functions': False},
        )

        # 2. Single fenced JSON block accepted
        fenced = '```json\n{"status": "window", "sentences": [2, 3], "two_functions": false}\n```'
        self.assertEqual(
            d175.parse_hierarchy_reply_d175(fenced, 4, is_role=False),
            {'status': 'window', 'sentences': [2, 3], 'two_functions': False},
        )

        # 3. Single unambiguous top-level JSON object surrounded by prose accepted
        prose_bare = (
            'Looking at the paragraph, sentences 2 and 3 together establish the contrast.\n'
            '{"status": "window", "sentences": [2, 3], "two_functions": false}\n'
            'This is the minimal contiguous window.'
        )
        self.assertEqual(
            d175.parse_hierarchy_reply_d175(prose_bare, 4, is_role=True),
            {'status': 'window', 'sentences': [2, 3], 'two_functions': False},
        )

        prose_fenced = (
            'Here is the localization:\n'
            '```json\n{"status": "single_sentence", "sentences": [1], "two_functions": true}\n```\n'
            'Done.'
        )
        self.assertEqual(
            d175.parse_hierarchy_reply_d175(prose_fenced, 4, is_role=True),
            {'status': 'single_sentence', 'sentences': [1], 'two_functions': True},
        )

        # 4. Multiple JSON objects strictly refused
        multi = (
            '{"status": "single_sentence", "sentences": [1], "two_functions": false}\n'
            '{"status": "window", "sentences": [1, 2], "two_functions": false}'
        )
        self.assertIsNone(d175.extract_single_json_object(multi))
        self.assertIsNone(d175.parse_hierarchy_reply_d175(multi, 4, is_role=True))

        # 5. Extra keys strictly refused
        extra = '{"status": "single_sentence", "sentences": [2], "two_functions": false, "reason": "extra"}'
        self.assertIsNone(d175.parse_hierarchy_reply_d175(extra, 4, is_role=True))

        # 6. Non-contiguous window strictly refused
        non_contig = '{"status": "window", "sentences": [1, 3], "two_functions": false}'
        self.assertIsNone(d175.parse_hierarchy_reply_d175(non_contig, 4, is_role=True))

        # 7. Invalid sentence bounds strictly refused
        oob_low = '{"status": "single_sentence", "sentences": [0], "two_functions": false}'
        oob_high = '{"status": "single_sentence", "sentences": [5], "two_functions": false}'
        self.assertIsNone(d175.parse_hierarchy_reply_d175(oob_low, 4, is_role=True))
        self.assertIsNone(d175.parse_hierarchy_reply_d175(oob_high, 4, is_role=True))

        # 8. two_functions: true on mark strictly refused (allowed on role)
        two_fn_mark = '{"status": "single_sentence", "sentences": [2], "two_functions": true}'
        self.assertIsNone(d175.parse_hierarchy_reply_d175(two_fn_mark, 4, is_role=False))
        self.assertIsNotNone(d175.parse_hierarchy_reply_d175(two_fn_mark, 4, is_role=True))

    def test_attempts_2_retry_on_parse_failure_and_system_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_part2b_store(Path(tmp))
            guard = d174.PublicTextGuard(allowed_docs={'pub_doc_00'}, forbidden_docs={'priv_test_01'})
            ledger = d147.KeyLedger(at.ledger, d175.ROW, {('admission', d175.JUDGE_MODEL): d175.PER_RUN_CAP_USD})

            # Case A: 1st attempt unparseable, 2nd attempt succeeds
            replies_a = iter([
                'Sorry, no JSON here at all.',
                '{"status": "single_sentence", "sentences": [2], "two_functions": false}',
            ])
            transport_a = _FakeAnthropicTransport(lambda req, c: next(replies_a))
            client_a = d175.SonnetJudgeClient(
                guard=guard, ledger=ledger, env_file=at.env_file,
                allow_cloud=True, model=d175.JUDGE_MODEL, transport=transport_a,
            )
            ans, attempts, err = d175.ask_single_vote(
                client_a, phase='admission', prompt='Test prompt',
                source=d174.INVENTED_SOURCE, doc_id=None, n_sentences=3, is_role=True,
            )
            self.assertEqual(ans, {'status': 'single_sentence', 'sentences': [2], 'two_functions': False})
            self.assertEqual(attempts, 2)
            self.assertIsNone(err)
            self.assertEqual(transport_a.calls, 2)
            # Explicit system prompt sent in request body
            self.assertEqual(transport_a.requests[0].get('system'), d175.JUDGE_SYSTEM_PROMPT)

            # Case B: both attempts fail -> returns None cleanly after exactly 2 calls
            transport_b = _FakeAnthropicTransport(lambda req, c: 'unparseable prose only')
            client_b = d175.SonnetJudgeClient(
                guard=guard, ledger=ledger, env_file=at.env_file,
                allow_cloud=True, model=d175.JUDGE_MODEL, transport=transport_b,
            )
            ans_b, attempts_b, err_b = d175.ask_single_vote(
                client_b, phase='admission', prompt='Test prompt',
                source=d174.INVENTED_SOURCE, doc_id=None, n_sentences=3, is_role=True,
            )
            self.assertIsNone(ans_b)
            self.assertEqual(attempts_b, 2)
            self.assertEqual(err_b, 'parse_failed')
            self.assertEqual(transport_b.calls, 2)

    def test_majority_vote_rules_and_resume_from_partial_journal(self):
        a1 = {'status': 'single_sentence', 'sentences': [2], 'two_functions': False}
        a2 = {'status': 'window', 'sentences': [2, 3], 'two_functions': False}
        a3 = {'status': 'present_not_located', 'sentences': [], 'two_functions': False}

        # 3/3 unanimous
        self.assertEqual(d175.majority_vote([a1, a1, a1]), a1)
        # 2/3 majority
        self.assertEqual(d175.majority_vote([a1, a2, a1]), a1)
        # 2 parsed agreeing + 1 failed
        self.assertEqual(d175.majority_vote([a2, None, a2]), a2)
        # 3-way split -> unanswered
        self.assertIsNone(d175.majority_vote([a1, a2, a3]))
        # 1 parsed + 2 failed -> unanswered
        self.assertIsNone(d175.majority_vote([a1, None, None]))
        # 2 parsed disagreeing + 1 failed -> unanswered
        self.assertIsNone(d175.majority_vote([a1, a2, None]))

        # Resume from partial journal after HTTP 429 interruption
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_part2b_store(Path(tmp), n_slice_a=30)
            d175.freeze(at)

            # Fail with HTTP 429 on the 5th call (midway through synth:1)
            def handler_interrupt(req, call_num):
                if call_num == 5:
                    raise urllib.error.HTTPError(
                        d147.URL, 429, 'Too Many Requests', {}, io.BytesIO(b'{"error": {"message": "rate"}}')
                    )
                prompt = req['messages'][0]['content']
                if 'Synthetic public sentence' in prompt:
                    return '{"status": "window", "sentences": [2, 3], "two_functions": false}'
                return _expected_synth_reply(prompt)

            t1 = _FakeAnthropicTransport(handler_interrupt)
            with self.assertRaises(d174.oj.Stopped):
                d175.check_judge(at, allow_cloud=True, model=d175.JUDGE_MODEL, transport=t1, rate_limit_waits=())
            self.assertEqual(t1.calls, 5)

            # Resume: must NOT re-send the 4 completed votes; total remaining = (16 + 60)*3 - 4 = 224
            def handler_resume(req, call_num):
                prompt = req['messages'][0]['content']
                if 'Synthetic public sentence' in prompt:
                    return '{"status": "window", "sentences": [2, 3], "two_functions": false}'
                return _expected_synth_reply(prompt)

            t2 = _FakeAnthropicTransport(handler_resume)
            adm = d175.check_judge(at, allow_cloud=True, model=d175.JUDGE_MODEL, transport=t2, rate_limit_waits=())
            self.assertTrue(adm['admitted'])
            self.assertEqual(t2.calls, (16 + 60) * 3 - 4)

    def test_public_text_guard_refuses_private_docs_before_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_part2b_store(Path(tmp))
            guard = d174.PublicTextGuard(allowed_docs={'pub_doc_00'}, forbidden_docs={'priv_disc_01', 'priv_test_01'})
            ledger = d147.KeyLedger(at.ledger, d175.ROW, {('slice_a', d175.JUDGE_MODEL): d175.PER_RUN_CAP_USD})
            transport = _FakeAnthropicTransport(
                lambda req, c: '{"status": "present_not_located", "sentences": [], "two_functions": false}'
            )
            client = d175.SonnetJudgeClient(
                guard=guard, ledger=ledger, env_file=at.env_file,
                allow_cloud=True, model=d175.JUDGE_MODEL, transport=transport,
            )

            for bad_src, bad_doc in (
                ('discovery', 'priv_disc_01'),
                ('test_half', 'priv_test_01'),
                ('arxiv', 'priv_test_01'),
                ('arxiv', 'unknown_doc_99'),
            ):
                with self.assertRaises(SystemExit) as ctx:
                    client.ask(phase='slice_a', prompt='Some text', source=bad_src, doc_id=bad_doc)
                self.assertIn('refused', str(ctx.exception).lower())

            self.assertEqual(transport.calls, 0)
            self.assertEqual(ledger.spent, 0.0)

    def test_model_allowlist_allow_cloud_and_budget_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_part2b_store(Path(tmp))
            guard = d174.PublicTextGuard(allowed_docs={'pub_doc_00'}, forbidden_docs={'priv_test_01'})
            ledger = d147.KeyLedger(at.ledger, d175.ROW, {('admission', d175.JUDGE_MODEL): d175.PER_RUN_CAP_USD})
            transport = _FakeAnthropicTransport(
                lambda req, c: '{"status": "present_not_located", "sentences": [], "two_functions": false}'
            )

            # Non-Sonnet model refused
            with self.assertRaises(SystemExit):
                d175.SonnetJudgeClient(
                    guard=guard, ledger=ledger, env_file=at.env_file,
                    allow_cloud=True, model='claude-haiku-5-5', transport=transport,
                )

            # Missing --allow-cloud refused
            with self.assertRaises(SystemExit):
                d175.SonnetJudgeClient(
                    guard=guard, ledger=ledger, env_file=at.env_file,
                    allow_cloud=False, model=d175.JUDGE_MODEL, transport=transport,
                )

            # Per-run $15.00 cap enforced before transport call
            rid = ledger.reserve(14.999, 'admission', d175.JUDGE_MODEL)
            ledger.settle(rid, 14.999)
            client = d175.SonnetJudgeClient(
                guard=guard, ledger=ledger, env_file=at.env_file,
                allow_cloud=True, model=d175.JUDGE_MODEL, transport=transport,
            )
            with self.assertRaises(d174.oj.OutOfMoney):
                client.ask(phase='admission', prompt='Test prompt', source=d174.INVENTED_SOURCE, doc_id=None)
            self.assertEqual(transport.calls, 0)

            # Shared key $100.00 cap enforced before transport call
            other_ledger = d147.KeyLedger(at.ledger, 'OTHER-ROW', {('p', d175.JUDGE_MODEL): 90.0})
            rid2 = other_ledger.reserve(85.0, 'p', d175.JUDGE_MODEL)
            other_ledger.settle(rid2, 85.0)
            fresh_ledger = d147.KeyLedger(at.ledger, 'MV-131-PART2B-CAPTEST', {('admission', d175.JUDGE_MODEL): 15.0})
            client2 = d175.SonnetJudgeClient(
                guard=guard, ledger=fresh_ledger, env_file=at.env_file,
                allow_cloud=True, model=d175.JUDGE_MODEL, transport=transport,
            )
            with self.assertRaises(d174.oj.Stopped):
                client2.ask(phase='admission', prompt='Test prompt', source=d174.INVENTED_SOURCE, doc_id=None)
            self.assertEqual(transport.calls, 0)

    def test_admission_bars_repeat_answered_twice_and_read_judge_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_part2b_store(Path(tmp), n_slice_a=30)
            d175.freeze(at)

            # Make 2 of 30 repeat items fail to answer twice (28/30 = 0.9333 < 0.95) even though all 28 match 100%
            # Items 0 and 1 in rep2 will get 3-way split -> unanswered
            split_cycle = [
                '{"status": "single_sentence", "sentences": [1], "two_functions": false}',
                '{"status": "window", "sentences": [2, 3], "two_functions": false}',
                '{"status": "present_not_located", "sentences": [], "two_functions": false}',
            ]
            rep_seen: dict[str, int] = {}

            def handler_low_twice(req, call_num):
                prompt = req['messages'][0]['content']
                if 'Synthetic public sentence' not in prompt:
                    return _expected_synth_reply(prompt)
                # Identify item 0 or 1 by unique text
                is_target = ('apparatus 0-0-0' in prompt) or ('apparatus 0-1-0' in prompt)
                key = 't0' if 'apparatus 0-0-0' in prompt else ('t1' if 'apparatus 0-1-0' in prompt else 'other')
                n = rep_seen.get(key, 0)
                rep_seen[key] = n + 1
                # First 3 calls are rep1 (all agree); next 3 calls are rep2 (3-way split -> unanswered)
                if is_target and n >= 3:
                    return split_cycle[n % 3]
                return '{"status": "window", "sentences": [2, 3], "two_functions": false}'

            t = _FakeAnthropicTransport(handler_low_twice)
            adm = d175.check_judge(at, allow_cloud=True, model=d175.JUDGE_MODEL, transport=t, rate_limit_waits=())
            self.assertFalse(adm['admitted'])
            self.assertEqual(adm['repeat_answered_twice'], 28)
            self.assertIn('repeat_answered_twice_below_0.95', adm['failed_bars'])

            # read-judge must refuse when not admitted
            with self.assertRaises(SystemExit) as ctx:
                d175.read_judge(at, allow_cloud=True, model=d175.JUDGE_MODEL, transport=t, rate_limit_waits=())
            self.assertIn('not admitted', str(ctx.exception).lower())

    def test_freeze_and_verify_freeze_detect_mutated_d174_and_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_part2b_store(Path(tmp))
            res = d175.freeze(at)
            self.assertTrue(res['ok'])
            self.assertEqual(res['files'], ['freeze.json'])

            vf = d175.verify_freeze(at)
            self.assertTrue(vf['ok'])

            # Mutate D-174 main-gemma.jsonl -> verify-freeze must refuse
            gemma_path = at.d174_out / 'run' / 'main-gemma.jsonl'
            orig_bytes = gemma_path.read_bytes()
            gemma_path.write_bytes(orig_bytes + b'\n')
            with self.assertRaises(SystemExit) as ctx:
                d175.verify_freeze(at)
            self.assertIn('mismatched', str(ctx.exception).lower())
            gemma_path.write_bytes(orig_bytes)

            # Mutate code hash -> verify-freeze must refuse
            fake_hashes = dict(d175.code_hashes())
            fake_hashes['experiments/d175_mv131_part2_judge.py'] = '0' * 64
            with mock.patch.object(d175, 'code_hashes', return_value=fake_hashes):
                with self.assertRaises(SystemExit) as ctx2:
                    d175.verify_freeze(at)
                self.assertIn('code_sha256', str(ctx2.exception))

        # Freeze refuses if D-174 results.json violates preconditions
        with tempfile.TemporaryDirectory() as tmp:
            at_bad = _make_synthetic_part2b_store(Path(tmp), d174_judge_answered=1)
            with self.assertRaises(SystemExit) as ctx3:
                d175.freeze(at_bad)
            self.assertIn('refused', str(ctx3.exception).lower())

    def test_score_all_four_exhaustive_outcomes(self):
        # 1. hierarchy_helps (judge matches hierarchy_window [2, 3], beats baseline [] and control [1])
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_part2b_store(Path(tmp), n_slice_a=30)
            d175.freeze(at)
            t = _FakeAnthropicTransport(
                lambda req, c: '{"status": "window", "sentences": [2, 3], "two_functions": false}'
                if 'Synthetic public sentence' in req['messages'][0]['content']
                else _expected_synth_reply(req['messages'][0]['content'])
            )
            adm = d175.check_judge(at, allow_cloud=True, model=d175.JUDGE_MODEL, transport=t, rate_limit_waits=())
            self.assertTrue(adm['admitted'])
            d175.read_judge(at, allow_cloud=True, model=d175.JUDGE_MODEL, transport=t, rate_limit_waits=())
            res = d175.score(at, draws=200)
            self.assertEqual(res['outcome'], 'hierarchy_helps')
            self.assertTrue(res['local_valid'])
            self.assertTrue(res['forced_finds_safe'])
            self.assertEqual(res['slice_a']['hierarchy_match_rate'], 1.0)
            self.assertEqual(res['slice_a']['control_match_rate'], 0.0)
            self.assertEqual(res['slice_a']['baseline_match_rate'], 0.0)

        # 2. no_gain_over_control (judge matches control [1], not hierarchy [2, 3])
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_part2b_store(Path(tmp), n_slice_a=30)
            d175.freeze(at)
            t = _FakeAnthropicTransport(
                lambda req, c: '{"status": "single_sentence", "sentences": [1], "two_functions": false}'
                if 'Synthetic public sentence' in req['messages'][0]['content']
                else _expected_synth_reply(req['messages'][0]['content'])
            )
            d175.check_judge(at, allow_cloud=True, model=d175.JUDGE_MODEL, transport=t, rate_limit_waits=())
            d175.read_judge(at, allow_cloud=True, model=d175.JUDGE_MODEL, transport=t, rate_limit_waits=())
            res = d175.score(at, draws=200)
            self.assertEqual(res['outcome'], 'no_gain_over_control')

        # 3. judge_not_admitted (synthetic check fails -> read-judge not run -> score returns judge_not_admitted)
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_part2b_store(Path(tmp), n_slice_a=30)
            d175.freeze(at)
            t = _FakeAnthropicTransport(
                lambda req, c: '{"status": "present_not_located", "sentences": [], "two_functions": false}'
            )
            adm = d175.check_judge(at, allow_cloud=True, model=d175.JUDGE_MODEL, transport=t, rate_limit_waits=())
            self.assertFalse(adm['admitted'])
            res = d175.score(at, draws=200)
            self.assertEqual(res['outcome'], 'judge_not_admitted')

        # 4. not_measured (admitted judge leaves >= 5% of Slice A unanswered)
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_part2b_store(Path(tmp), n_slice_a=30)
            d175.freeze(at)
            t_adm = _FakeAnthropicTransport(
                lambda req, c: '{"status": "window", "sentences": [2, 3], "two_functions": false}'
                if 'Synthetic public sentence' in req['messages'][0]['content']
                else _expected_synth_reply(req['messages'][0]['content'])
            )
            adm = d175.check_judge(at, allow_cloud=True, model=d175.JUDGE_MODEL, transport=t_adm, rate_limit_waits=())
            self.assertTrue(adm['admitted'])
            # On Slice A, return unparseable text for all items -> 0/30 answered (< 95%)
            t_main = _FakeAnthropicTransport(lambda req, c: 'not json at all')
            d175.read_judge(at, allow_cloud=True, model=d175.JUDGE_MODEL, transport=t_main, rate_limit_waits=())
            res = d175.score(at, draws=200)
            self.assertEqual(res['outcome'], 'not_measured')


if __name__ == '__main__':
    unittest.main()
