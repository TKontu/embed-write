"""TDD tests for experiments/d174_mv131_part2_hierarchy.py (MV-131 Part 2, D-174).

All tests run on synthetic temp fixtures with fake transports (zero local LLM calls,
zero Claude API calls, zero network sockets, $0.00 USD).
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from experiments import d147_claude_judge as d147
from experiments import d174_mv131_part2_hierarchy as d174


def _make_synthetic_store(root: Path, *, n_docs: int = 8, paras_per_doc: int = 8) -> d174.At:
    """Build a tiny self-contained public-only synthetic store with Part 1 results and journals."""
    output = root / 'output'
    moves = output / 'moves'
    part1_out = moves / 'mv131-r313'
    out = moves / 'mv131-part2-r313'
    ledger = output / 'claude-judge' / 'ledger.jsonl'
    env_file = root / '.env'

    (output / 'public-ood-eval').mkdir(parents=True, exist_ok=True)
    (moves / 'mv134-r313').mkdir(parents=True, exist_ok=True)
    (moves / 'mv40-r313').mkdir(parents=True, exist_ok=True)
    (moves / 'mv33-r313').mkdir(parents=True, exist_ok=True)
    (part1_out / 'run').mkdir(parents=True, exist_ok=True)

    # Disjoint private discovery (33), locked test_half (29), and mv33 (7) doc IDs
    mv40_freeze = {
        'discovery': {'order': [{'section': [f'priv_disc_{i:02d}', 's0']} for i in range(33)]},
        'test': {'order': [{'section': [f'priv_test_{i:02d}', 's0']} for i in range(29)]},
    }
    (moves / 'mv40-r313' / 'freeze.json').write_text(json.dumps(mv40_freeze), encoding='utf-8')
    mv33_freeze = {'sections': [{'key': [f'priv_mv33_{i:02d}', 's0']} for i in range(7)]}
    (moves / 'mv33-r313' / 'freeze.json').write_text(json.dumps(mv33_freeze), encoding='utf-8')

    # Synthetic Part 1 passing labels (subset: 1 role + 1 mark)
    passing_labels = ['compare_or_contrast', 'hedged']

    sections_lines: list[str] = []
    table_lines: list[str] = []
    para_records: list[dict] = []

    p_global = 0
    for d_i in range(n_docs):
        doc_id = f'pub_doc_{d_i:02d}'
        source = 'arxiv' if d_i % 2 == 0 else 'gutenberg'
        sec_id = 'sec_0'
        paragraphs_obj = []
        sent_cursor = 0
        for p_i in range(paras_per_doc):
            n_sents = 3 if p_i % 2 == 0 else 4
            frames = [
                f'Synthetic sentence {j + 1} of paragraph {p_i} in {doc_id} describing device {d_i}-{p_i}-{j}.'
                for j in range(n_sents)
            ]
            paragraphs_obj.append({'frame': frames})
            # Assign patterns:
            # p_i in (0, 1): para_both_yes + sent_both_yes==0 (Tier 1 level mismatch)
            # p_i in (2, 3): para_both_yes + sent_both_yes>0 + sent_disagree>0 (Tier 2 disagree)
            # p_i in (4, 5, 6, 7): para_both_no + sent_any_yes==0 (Slice B false announcement pool)
            for j in range(n_sents):
                s_idx = sent_cursor + j
                if p_i in (0, 1):
                    # Tier 1: no sentence has both yes
                    role_a = 'other'
                    role_b = 'other'
                    mark_a = 'no'
                    mark_b = 'no'
                elif p_i in (2, 3):
                    # Tier 2: sentence 0 both yes, sentence 1 disagrees
                    if j == 0:
                        role_a = role_b = 'compare_or_contrast'
                        mark_a = mark_b = 'yes'
                    elif j == 1:
                        role_a, role_b = 'compare_or_contrast', 'other'
                        mark_a, mark_b = 'yes', 'no'
                    else:
                        role_a = role_b = 'other'
                        mark_a = mark_b = 'no'
                else:
                    role_a = role_b = 'other'
                    mark_a = mark_b = 'no'

                marks_dict = {
                    m: {'A': mark_a if m == 'hedged' else 'no', 'B': mark_b if m == 'hedged' else 'no'}
                    for m in d174.d173.MARK_LABELS
                }
                table_lines.append(json.dumps({
                    'doc': doc_id,
                    'section': sec_id,
                    'sentence': s_idx,
                    'source': source,
                    'role': {'A': role_a, 'B': role_b},
                    'marks': marks_dict,
                }))
            para_records.append({
                'idx': p_global,
                'p_i': p_i,
                'doc': doc_id,
                'source': source,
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
    (moves / 'mv134-r313' / 'table-public.jsonl').write_text('\n'.join(table_lines) + '\n', encoding='utf-8')

    # Part 1 results.json & freeze.json
    (part1_out / 'freeze.json').write_text(json.dumps({'status': 'frozen', 'row': 'MV-131', 'part': 1}), encoding='utf-8')
    (part1_out / 'results.json').write_text(json.dumps({
        'row': 'MV-131',
        'part': 1,
        'outcome': 'candidates_for_part2',
        'passing_labels': passing_labels,
    }), encoding='utf-8')

    # Part 1 main journals for gemma and qwen on roles and marks
    for task, labels in (('roles', d174.d173.ROLE_LABELS), ('marks', d174.d173.MARK_LABELS)):
        for reader, model in d174.MODELS.items():
            jlines = [json.dumps({'type': 'header', 'reader': reader, 'task': task, 'stage': 'main', 'model': model})]
            for rec in para_records:
                is_yes = rec['p_i'] in (0, 1, 2, 3)
                ans = {L: (is_yes if L in passing_labels else False) for L in labels}
                jlines.append(json.dumps({
                    'type': 'record',
                    'job_key': f'first:{rec["idx"]}',
                    'stage': 'first',
                    'idx': rec['idx'],
                    'task': task,
                    'reader': reader,
                    'model': model,
                    'status': 'ok',
                    'answer': ans,
                }))
            (part1_out / 'run' / f'main-{task}-{reader}.jsonl').write_text('\n'.join(jlines) + '\n', encoding='utf-8')

    return d174.At(
        output=output,
        out=out,
        part1_out=part1_out,
        moves=moves,
        ledger=ledger,
        env_file=env_file,
        expected_inputs=None,
    )


class _FakeLocalClient:
    """Deterministic fake local LLM client for control_reread and hierarchy_window tests."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = 0

    def chat(self, model: str, prompt: str, *, max_tokens: int = 1024, timeout: float = 180.0) -> dict:
        self.calls += 1
        return {'text': self.handler(model, prompt, self.calls), 'seconds': 0.01}


class _FakeJudgeTransport:
    """Deterministic fake Anthropic Messages API transport returning raw JSON bytes."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = 0

    def send(self, url: str, body: bytes, headers: dict, timeout: float) -> bytes:
        self.calls += 1
        req = json.loads(body.decode('utf-8'))
        prompt = req['messages'][0]['content']
        text = self.handler(req['model'], prompt, self.calls)
        resp = {
            'model': req['model'],
            'stop_reason': 'end_turn',
            'content': [{'type': 'text', 'text': text}],
            'usage': {
                'input_tokens': 400,
                'cache_creation_input_tokens': 0,
                'cache_read_input_tokens': 0,
                'output_tokens': 40,
            },
        }
        return json.dumps(resp).encode('utf-8')


class TestD174Part2Hierarchy(unittest.TestCase):

    def test_slice_selection_priority_caps_determinism_and_zero_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_store(Path(tmp), n_docs=8, paras_per_doc=8)
            sel1 = d174.select_slices(at, slice_a_cap=25, slice_b_per_label=15)
            sel2 = d174.select_slices(at, slice_a_cap=25, slice_b_per_label=15)

            self.assertEqual(sel1['slice_a'], sel2['slice_a'])
            self.assertEqual(sel1['slice_b'], sel2['slice_b'])
            self.assertEqual(sel1['isolation']['discovery_docs_overlap'], 0)
            self.assertEqual(sel1['isolation']['test_half_docs_overlap'], 0)
            self.assertEqual(sel1['isolation']['mv33_docs_overlap'], 0)

            # Per label: 16 Tier 1 + 16 Tier 2 available -> cap 25 must include ALL 16 Tier 1 first + 9 Tier 2
            for label in ('compare_or_contrast', 'hedged'):
                a_items = [x for x in sel1['slice_a'] if x['label'] == label]
                b_items = [x for x in sel1['slice_b'] if x['label'] == label]
                self.assertEqual(len(a_items), 25)
                self.assertEqual(sum(1 for x in a_items if x['hard_reason'] == 'level_mismatch'), 16)
                self.assertEqual(sum(1 for x in a_items if x['hard_reason'] == 'sentence_disagree'), 9)
                self.assertEqual(len(b_items), 15)
                self.assertTrue(all(x['is_false_announcement'] for x in b_items))

    def test_private_text_guard_refuses_before_prompt_or_api_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_store(Path(tmp), n_docs=4, paras_per_doc=6)
            # Non-public source refused before building local prompts
            with self.assertRaises(SystemExit) as ctx:
                d174.build_hierarchy_prompt(
                    'compare_or_contrast', 'Heading', ['Sent 1.', 'Sent 2.'],
                    source='discovery', doc_id='priv_disc_01', forbidden_docs={'priv_disc_01'},
                )
            self.assertIn('refused', str(ctx.exception).lower())

            # Public source label but forbidden private doc_id refused before building prompt
            with self.assertRaises(SystemExit) as ctx2:
                d174.build_control_prompt(
                    'hedged', 'Heading', ['Sent 1.', 'Sent 2.'],
                    source='arxiv', doc_id='priv_test_01', forbidden_docs={'priv_test_01'},
                )
            self.assertIn('refused', str(ctx2.exception).lower())

            # Judge client refuses non-public row BEFORE touching transport or ledger
            at.env_file.write_text('CLAUDE_JUDGE_API_KEY=sk-ant-test-dummy-key\n', encoding='utf-8')
            transport = _FakeJudgeTransport(lambda m, p, c: '{"status":"present_not_located","sentences":[],"two_functions":false}')
            guard = d174.PublicTextGuard(allowed_docs={'pub_doc_00'}, forbidden_docs={'priv_test_01'})
            ledger = d147.KeyLedger(at.ledger, d174.ROW, {('judge', d174.JUDGE_MODEL): d174.PER_RUN_CAP_USD})
            client = d174.SonnetJudgeClient(
                guard=guard, ledger=ledger, env_file=at.env_file,
                allow_cloud=True, model=d174.JUDGE_MODEL, transport=transport,
            )
            with self.assertRaises(SystemExit):
                client.ask(
                    phase='judge',
                    prompt='Private secret text',
                    source='discovery',
                    doc_id='priv_test_01',
                )
            self.assertEqual(transport.calls, 0)
            self.assertEqual(ledger.spent, 0.0)

    def test_model_id_guard_and_shared_ledger_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_store(Path(tmp), n_docs=4, paras_per_doc=6)
            at.env_file.write_text('CLAUDE_JUDGE_API_KEY=sk-ant-test-dummy-key\n', encoding='utf-8')
            guard = d174.PublicTextGuard(allowed_docs={'pub_doc_00'}, forbidden_docs=set())
            transport = _FakeJudgeTransport(lambda m, p, c: '{"status":"present_not_located","sentences":[],"two_functions":false}')

            # Refuse any model id other than claude-sonnet-5-5 (including haiku)
            ledger = d147.KeyLedger(at.ledger, d174.ROW, {('judge', 'claude-haiku-5-5'): 25.0})
            with self.assertRaises(SystemExit) as ctx:
                d174.SonnetJudgeClient(
                    guard=guard, ledger=ledger, env_file=at.env_file,
                    allow_cloud=True, model='claude-haiku-5-5', transport=transport,
                )
            self.assertIn('claude-sonnet-5-5', str(ctx.exception))

            # Refuse when per-run cap ($25.00) would be exceeded
            ledger_run = d147.KeyLedger(at.ledger, d174.ROW, {('judge', d174.JUDGE_MODEL): 25.0})
            rid = ledger_run.reserve(24.999, 'judge', d174.JUDGE_MODEL)
            ledger_run.settle(rid, 24.999, input_tokens=1, output_tokens=1)
            client_run = d174.SonnetJudgeClient(
                guard=guard, ledger=ledger_run, env_file=at.env_file,
                allow_cloud=True, model=d174.JUDGE_MODEL, transport=transport,
            )
            with self.assertRaises(Exception):
                client_run.ask(phase='judge', prompt='Public sentence one. Public sentence two.', source='arxiv', doc_id='pub_doc_00')
            self.assertEqual(transport.calls, 0)

            # Refuse when shared D-147 total key cap ($100.00) would be exceeded
            ledger2_path = Path(tmp) / 'ledger_100.jsonl'
            other_row_ledger = d147.KeyLedger(ledger2_path, 'MV-133', {('one', d174.JUDGE_MODEL): 100.0})
            rid2 = other_row_ledger.reserve(99.999, 'one', d174.JUDGE_MODEL)
            other_row_ledger.settle(rid2, 99.999, input_tokens=1, output_tokens=1)
            ledger_tot = d147.KeyLedger(ledger2_path, d174.ROW, {('judge', d174.JUDGE_MODEL): 25.0})
            client_tot = d174.SonnetJudgeClient(
                guard=guard, ledger=ledger_tot, env_file=at.env_file,
                allow_cloud=True, model=d174.JUDGE_MODEL, transport=transport,
            )
            with self.assertRaises(Exception):
                client_tot.ask(phase='judge', prompt='Public sentence one. Public sentence two.', source='arxiv', doc_id='pub_doc_00')
            self.assertEqual(transport.calls, 0)

    def test_parsers_single_window_not_located_and_two_functions(self):
        # Single sentence valid
        p1 = d174.parse_hierarchy_reply('{"status":"single_sentence","sentences":[2],"two_functions":false}', 4, is_role=True)
        self.assertEqual(p1, {'status': 'single_sentence', 'sentences': [2], 'two_functions': False})

        # 2-4 sentence contiguous window with two_functions on role
        p2 = d174.parse_hierarchy_reply('{"status":"window","sentences":[2,3,4],"two_functions":true}', 4, is_role=True)
        self.assertEqual(p2, {'status': 'window', 'sentences': [2, 3, 4], 'two_functions': True})

        # two_functions=true rejected on marks
        self.assertIsNone(d174.parse_hierarchy_reply('{"status":"window","sentences":[1,2],"two_functions":true}', 4, is_role=False))

        # Non-contiguous window rejected
        self.assertIsNone(d174.parse_hierarchy_reply('{"status":"window","sentences":[1,3],"two_functions":false}', 4, is_role=True))

        # Window > 4 rejected
        self.assertIsNone(d174.parse_hierarchy_reply('{"status":"window","sentences":[1,2,3,4,5],"two_functions":false}', 6, is_role=True))

        # present_not_located requires empty sentences
        p3 = d174.parse_hierarchy_reply('{"status":"present_not_located","sentences":[],"two_functions":false}', 3, is_role=False)
        self.assertEqual(p3, {'status': 'present_not_located', 'sentences': [], 'two_functions': False})
        self.assertIsNone(d174.parse_hierarchy_reply('{"status":"present_not_located","sentences":[1],"two_functions":false}', 3, is_role=False))

        # Control reread strict JSON
        c1 = d174.parse_control_reply('{"sentences":{"1":true,"2":false,"3":true}}', 3)
        self.assertEqual(c1, [1, 3])
        self.assertIsNone(d174.parse_control_reply('{"sentences":{"1":true,"2":false}}', 3))

    def test_freeze_and_verify_freeze_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_store(Path(tmp), n_docs=4, paras_per_doc=6)
            res = d174.freeze(at, slice_a_cap=25, slice_b_per_label=15)
            self.assertTrue(res['ok'])
            self.assertEqual(res['files'], ['freeze.json'])
            self.assertEqual(res['isolation']['test_half_docs_overlap'], 0)
            self.assertEqual(res['isolation']['discovery_docs_overlap'], 0)
            self.assertEqual(res['isolation']['mv33_docs_overlap'], 0)

            ver = d174.verify_freeze(at)
            self.assertTrue(ver['ok'])

            # Extra unexpected file fails verify-freeze
            (at.out / 'stray.txt').write_text('oops', encoding='utf-8')
            with self.assertRaises(SystemExit):
                d174.verify_freeze(at)
            (at.out / 'stray.txt').unlink()

            # Mutated freeze.json code hash fails verify-freeze
            fpath = at.out / 'freeze.json'
            data = json.loads(fpath.read_text(encoding='utf-8'))
            first_key = next(iter(data['code_sha256']))
            data['code_sha256'][first_key] = '0' * 64
            fpath.write_text(json.dumps(data), encoding='utf-8')
            with self.assertRaises(SystemExit):
                d174.verify_freeze(at)

    def test_all_five_exhaustive_outcomes_and_bars(self):
        # 1. not_measured: local validity fails
        o1 = d174.decide_outcome(
            local_valid=False,
            forced_finds_safe=True,
            judge_admitted=True,
            judge_main_valid=True,
            delta_vs_baseline=0.20,
            ci_low_vs_baseline=0.10,
            delta_vs_control=0.20,
            ci_low_vs_control=0.10,
        )
        self.assertEqual(o1, 'not_measured')

        # 2. hierarchy_unsafe_forced_finds: Slice B forced-find bar fails (> 0.15 or CI high > 0.25)
        self.assertFalse(d174.forced_finds_pass(rate=0.16, ci_high=0.22))
        self.assertFalse(d174.forced_finds_pass(rate=0.14, ci_high=0.26))
        self.assertTrue(d174.forced_finds_pass(rate=0.15, ci_high=0.25))
        o2 = d174.decide_outcome(
            local_valid=True,
            forced_finds_safe=False,
            judge_admitted=True,
            judge_main_valid=True,
            delta_vs_baseline=0.20,
            ci_low_vs_baseline=0.10,
            delta_vs_control=0.20,
            ci_low_vs_control=0.10,
        )
        self.assertEqual(o2, 'hierarchy_unsafe_forced_finds')

        # 3. judge_not_admitted: Sonnet fails admission gate
        o3 = d174.decide_outcome(
            local_valid=True,
            forced_finds_safe=True,
            judge_admitted=False,
            judge_main_valid=False,
            delta_vs_baseline=None,
            ci_low_vs_baseline=None,
            delta_vs_control=None,
            ci_low_vs_control=None,
        )
        self.assertEqual(o3, 'judge_not_admitted')

        # 4. hierarchy_helps: beats both baseline and control by >= +0.05 with CI low > 0.00
        o4 = d174.decide_outcome(
            local_valid=True,
            forced_finds_safe=True,
            judge_admitted=True,
            judge_main_valid=True,
            delta_vs_baseline=0.05,
            ci_low_vs_baseline=0.001,
            delta_vs_control=0.06,
            ci_low_vs_control=0.01,
        )
        self.assertEqual(o4, 'hierarchy_helps')

        # 5. no_gain_over_control: beats baseline but fails control delta or CI low <= 0
        o5a = d174.decide_outcome(
            local_valid=True,
            forced_finds_safe=True,
            judge_admitted=True,
            judge_main_valid=True,
            delta_vs_baseline=0.12,
            ci_low_vs_baseline=0.04,
            delta_vs_control=0.049,
            ci_low_vs_control=0.01,
        )
        self.assertEqual(o5a, 'no_gain_over_control')
        o5b = d174.decide_outcome(
            local_valid=True,
            forced_finds_safe=True,
            judge_admitted=True,
            judge_main_valid=True,
            delta_vs_baseline=0.12,
            ci_low_vs_baseline=0.04,
            delta_vs_control=0.08,
            ci_low_vs_control=0.0,
        )
        self.assertEqual(o5b, 'no_gain_over_control')

    def test_one_repair_max_and_end_to_end_fake_transport_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_store(Path(tmp), n_docs=4, paras_per_doc=6)
            at.env_file.write_text('CLAUDE_JUDGE_API_KEY=sk-ant-test-dummy-key\n', encoding='utf-8')
            d174.freeze(at, slice_a_cap=8, slice_b_per_label=6)
            held = json.loads((at.out / 'freeze.json').read_text(encoding='utf-8'))

            # Build fake local handlers:
            # - hierarchy_window returns exact expected on synthetic checks, [1, 2] window on Slice A,
            #   and present_not_located on Slice B (0% forced finds).
            # - control_reread returns all False on Slice A (so hierarchy beats both baseline and control).
            check_by_first_sent = {c['sentences'][0]: c['expected'] for c in d174.CHECK_CASES}
            slice_b_first_sents = {
                s['sentences'][0]
                for s in d174.select_slices(at, slice_a_cap=8, slice_b_per_label=6)['slice_b']
            }

            def local_handler(model: str, prompt: str, call_idx: int) -> str:
                if 'Reply with ONLY a JSON object of the form {"sentences":' in prompt:
                    # control_reread: count numbered sentences
                    n = sum(1 for line in prompt.splitlines() if line and line[0].isdigit() and '. ' in line[:5])
                    return json.dumps({'sentences': {str(i): False for i in range(1, n + 1)}})
                # Check synthetic cases first
                for s0, exp in check_by_first_sent.items():
                    if s0 in prompt:
                        return json.dumps(exp)
                # False announcements -> present_not_located
                for s0 in slice_b_first_sents:
                    if s0 in prompt:
                        return json.dumps({'status': 'present_not_located', 'sentences': [], 'two_functions': False})
                return json.dumps({'status': 'window', 'sentences': [1, 2], 'two_functions': False})

            # Judge handler agrees with hierarchy_window ([1, 2]) on Slice A and exact expected on synthetic
            def judge_handler(model: str, prompt: str, call_idx: int) -> str:
                for s0, exp in check_by_first_sent.items():
                    if s0 in prompt:
                        return json.dumps(exp)
                return json.dumps({'status': 'window', 'sentences': [1, 2], 'two_functions': False})

            fake_local = _FakeLocalClient(local_handler)
            fake_judge = _FakeJudgeTransport(judge_handler)

            with mock.patch.object(d174.d114, '_active_lease_id', return_value='test-lease-01'):
                for reader, model in d174.MODELS.items():
                    d174.check_local(at, reader, model, client=fake_local, pause=0.0)
                    d174.read_local(at, reader, model, client=fake_local, pause=0.0)
                    # First repair pass succeeds; second repair pass must be refused (1-repair-max rule)
                    d174.repair_local(at, reader, model, client=fake_local, pause=0.0)
                    with self.assertRaises(SystemExit) as ctx:
                        d174.repair_local(at, reader, model, client=fake_local, pause=0.0)
                    self.assertIn('repair', str(ctx.exception).lower())

            # Judge admission + blind Slice A read
            chk_j = d174.check_judge(at, allow_cloud=True, model=d174.JUDGE_MODEL, transport=fake_judge)
            self.assertTrue(chk_j['admitted'])
            d174.read_judge(at, allow_cloud=True, model=d174.JUDGE_MODEL, transport=fake_judge)

            # Score -> hierarchy_helps
            res = d174.score(at, draws=200)
            self.assertEqual(res['outcome'], 'hierarchy_helps')
            self.assertTrue(res['local_valid'])
            self.assertTrue(res['forced_finds_safe'])
            self.assertTrue(res['judge']['admitted'])
            self.assertGreater(res['slice_a']['delta_vs_baseline']['point'], 0.05)
            self.assertGreater(res['slice_a']['delta_vs_control']['point'], 0.05)
            self.assertEqual(held['row'], 'MV-131-PART2')

    def test_end_to_end_unsafe_forced_finds_and_judge_not_admitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Case A: local reader forces finds on Slice B -> hierarchy_unsafe_forced_finds
            at1 = _make_synthetic_store(Path(tmp) / 'case_unsafe', n_docs=4, paras_per_doc=6)
            at1.env_file.write_text('CLAUDE_JUDGE_API_KEY=sk-ant-test-dummy-key\n', encoding='utf-8')
            d174.freeze(at1, slice_a_cap=8, slice_b_per_label=6)
            check_by_first = {c['sentences'][0]: c['expected'] for c in d174.CHECK_CASES}

            def unsafe_local(model: str, prompt: str, call_idx: int) -> str:
                if 'Reply with ONLY a JSON object of the form {"sentences":' in prompt:
                    n = sum(1 for line in prompt.splitlines() if line and line[0].isdigit() and '. ' in line[:5])
                    return json.dumps({'sentences': {str(i): False for i in range(1, n + 1)}})
                for s0, exp in check_by_first.items():
                    if s0 in prompt:
                        return json.dumps(exp)
                # Always force sentence [1] even on Slice B!
                return json.dumps({'status': 'single_sentence', 'sentences': [1], 'two_functions': False})

            fake_unsafe = _FakeLocalClient(unsafe_local)
            with mock.patch.object(d174.d114, '_active_lease_id', return_value='test-lease-02'):
                for reader, model in d174.MODELS.items():
                    d174.check_local(at1, reader, model, client=fake_unsafe, pause=0.0)
                    d174.read_local(at1, reader, model, client=fake_unsafe, pause=0.0)
            res1 = d174.score(at1, draws=200)
            self.assertEqual(res1['outcome'], 'hierarchy_unsafe_forced_finds')
            self.assertFalse(res1['forced_finds_safe'])

            # Case B: safe local readers, but judge fails synthetic admission -> judge_not_admitted
            at2 = _make_synthetic_store(Path(tmp) / 'case_judge_fail', n_docs=4, paras_per_doc=6)
            at2.env_file.write_text('CLAUDE_JUDGE_API_KEY=sk-ant-test-dummy-key\n', encoding='utf-8')
            d174.freeze(at2, slice_a_cap=8, slice_b_per_label=6)
            slice_b_first = {
                s['sentences'][0]
                for s in d174.select_slices(at2, slice_a_cap=8, slice_b_per_label=6)['slice_b']
            }

            def safe_local(model: str, prompt: str, call_idx: int) -> str:
                if 'Reply with ONLY a JSON object of the form {"sentences":' in prompt:
                    n = sum(1 for line in prompt.splitlines() if line and line[0].isdigit() and '. ' in line[:5])
                    return json.dumps({'sentences': {str(i): False for i in range(1, n + 1)}})
                for s0, exp in check_by_first.items():
                    if s0 in prompt:
                        return json.dumps(exp)
                for s0 in slice_b_first:
                    if s0 in prompt:
                        return json.dumps({'status': 'present_not_located', 'sentences': [], 'two_functions': False})
                return json.dumps({'status': 'window', 'sentences': [1, 2], 'two_functions': False})

            def bad_judge(model: str, prompt: str, call_idx: int) -> str:
                # Always returns wrong answer on synthetic check -> fails admission
                return json.dumps({'status': 'single_sentence', 'sentences': [1], 'two_functions': False})

            fake_safe = _FakeLocalClient(safe_local)
            with mock.patch.object(d174.d114, '_active_lease_id', return_value='test-lease-03'):
                for reader, model in d174.MODELS.items():
                    d174.check_local(at2, reader, model, client=fake_safe, pause=0.0)
                    d174.read_local(at2, reader, model, client=fake_safe, pause=0.0)

            adm2 = d174.check_judge(at2, allow_cloud=True, model=d174.JUDGE_MODEL, transport=_FakeJudgeTransport(bad_judge))
            self.assertFalse(adm2['admitted'])
            # read_judge must refuse when judge is not admitted
            with self.assertRaises(SystemExit):
                d174.read_judge(at2, allow_cloud=True, model=d174.JUDGE_MODEL, transport=_FakeJudgeTransport(bad_judge))
            res2 = d174.score(at2, draws=200)
            self.assertEqual(res2['outcome'], 'judge_not_admitted')


if __name__ == '__main__':
    unittest.main()
