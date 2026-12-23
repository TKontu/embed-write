"""Tests for experiments/d189_mv154_limitation_redef.py (MV-154 Step 1, D-188 / D-189).

Synthetic fixtures ONLY: zero real corpus/private reads, blocked LLAMASWAP_URL, runs on CPU in < 2 s.
"""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import shlex
import tempfile
import unittest

from experiments import d112_v3_scheme as v3
from experiments import d132_definition_round as d132
from experiments import d189_mv154_limitation_redef as mv154


def _make_synthetic_row(doc: str, section: str, source: str, n_sents: int, start: int = 0) -> dict:
    sents = [f'Synthetic sentence {doc} {section} number {i}.' for i in range(start + n_sents)]
    return {
        'doc': doc,
        'section': section,
        'area': source,
        'use': 'main',
        'heading': f'Heading {section}',
        'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
        'stretch': [start, start + n_sents],
        'source': source,
    }


def _make_synthetic_env(tmp: Path, *, overlap_target: str | None = None, oob: bool = False) -> mv154.At:
    """Create a complete synthetic isolated fixture directory with 4 arxiv + 2 gutenberg docs."""
    pub_rows = [
        _make_synthetic_row('arxiv_doc_01', 's1', 'arxiv', 12),
        _make_synthetic_row('arxiv_doc_02', 's1', 'arxiv', 12),
        _make_synthetic_row('arxiv_doc_03', 's1', 'arxiv', 12),
        _make_synthetic_row('arxiv_doc_04', 's1', 'arxiv', 12),
        _make_synthetic_row('guten_doc_01', 's1', 'gutenberg', 12),
        _make_synthetic_row('guten_doc_02', 's1', 'gutenberg', 12),
    ]
    tbl_rows = []
    for r in pub_rows:
        for i in range(*r['stretch']):
            idx = i + 99 if (oob and r['doc'] == 'arxiv_doc_01' and i == 0) else i
            tbl_rows.append({
                'doc': r['doc'],
                'section': r['section'],
                'sentence': idx,
                'source': r['source'],
                'role': {'A': 'report_finding_or_observation', 'B': 'report_finding_or_observation', 'soft': 'report_finding_or_observation'},
            })

    pub_path = tmp / 'public.jsonl'
    pub_path.write_bytes(d132.row_bytes(pub_rows))

    v1_wording = {'mark states_a_limitation': dict(mv154.ARM_V2_MARK, definition='Baseline V1 definition.')}
    v1_path = tmp / 'wording.json'
    v1_path.write_bytes(d132._json_bytes(v1_wording))

    tbl_path = tmp / 'table-public.jsonl'
    tbl_path.write_bytes(d132.row_bytes(tbl_rows))

    # Isolation pools (all disjoint unless overlap_target is specified)
    mv139b_doc = 'arxiv_doc_01' if overlap_target == 'mv139b' else 'other_mv139b_01'
    mv139b_path = tmp / 'key-limitation-public-r313-b-test.json'
    mv139b_path.write_bytes(d132._json_bytes({'items': {'i01': {'doc': mv139b_doc, 'section': 's1', 'sentence': 0}}}))

    sample_doc = 'arxiv_doc_01' if overlap_target == 'sample' else 'other_sample_01'
    sample_path = tmp / 'sample.jsonl'
    sample_path.write_bytes(d132.row_bytes([_make_synthetic_row(sample_doc, 's1', 'arxiv', 2)]))

    disc24_doc = 'arxiv_doc_01' if overlap_target == 'disc24' else 'other_disc24_01'
    disc24_path = tmp / 'table_compat.jsonl'
    disc24_path.write_bytes(d132.row_bytes([{'doc': disc24_doc, 'section': 's1', 'sentence': 0}]))

    disc33_doc = 'arxiv_doc_01' if overlap_target == 'disc33' else 'other_disc33_01'
    test_doc = 'arxiv_doc_01' if overlap_target == 'test_half' else 'other_test_01'
    mv40_path = tmp / 'mv40_freeze.json'
    mv40_path.write_bytes(d132._json_bytes({
        'discovery': {'order': [{'section': [disc33_doc, 's1']}]},
        'test': {'order': [{'section': [test_doc, 's1']}]},
    }))

    mv33_doc = 'arxiv_doc_01' if overlap_target == 'mv33' else 'other_mv33_01'
    mv33_path = tmp / 'mv33_freeze.json'
    mv33_path.write_bytes(d132._json_bytes({'sections': [{'key': [mv33_doc, 's1']}]}))

    return mv154.At(
        out=tmp / 'out',
        public_jsonl=pub_path,
        v1_wording_json=v1_path,
        table_public_jsonl=tbl_path,
        mv139b_key_json=mv139b_path,
        mv136_sample_jsonl=sample_path,
        discovery_table_jsonl=disc24_path,
        mv40_freeze_json=mv40_path,
        mv33_freeze_json=mv33_path,
        expected_sha256=None,
    )


class TestArmV2SchemaAndSyntheticSuite(unittest.TestCase):
    def test_arm_v2_schema_compatible_with_v3_build_mark_prompt(self):
        view = {
            'doc': 'syn-d',
            'section': 'syn-s',
            'heading': 'Methods',
            'paragraphs': [{'text': 'First sentence. Second sentence.', 'frame': ['First sentence.', 'Second sentence.']}],
        }
        prompt = v3.build_mark_prompt(view, (0, 2), mv154.ARM_V2_MARK)
        self.assertIn('THREE-GATE CHECKLIST', prompt)
        self.assertIn('HARD EXCLUSIONS (force "no")', prompt)
        self.assertIn('Examples of yes:', prompt)
        self.assertIn('Near-miss examples of no:', prompt)
        self.assertIn('Contrastive boundary rules:', prompt)
        self.assertEqual(mv154.ARM_V2_MARK['name'], 'states_a_limitation')
        self.assertTrue(mv154.ARM_V2_MARK['yes_line'])
        self.assertEqual(len(mv154.ARM_V2_MARK['examples']), 4)
        self.assertEqual(len(mv154.ARM_V2_MARK['near_misses']), 6)
        self.assertEqual(len(mv154.ARM_V2_MARK['contrastive_boundaries']), 3)

    def test_synthetic_checks_structure_and_zero_5gram_overlap(self):
        checks = mv154.SYNTHETIC_CHECKS
        self.assertEqual(len(checks), 24)
        positives = [c for c in checks if c['yes']]
        negatives = [c for c in checks if not c['yes']]
        self.assertEqual(len(positives), 8)
        self.assertEqual(len(negatives), 16)

        ext_pol = [c for c in checks if c['external_or_polemic']]
        self.assertEqual(len(ext_pol), 6)
        self.assertTrue(all(not c['yes'] for c in ext_pol))

        bleed = [c for c in checks if c['kind'] == 'no_context_bleed']
        self.assertEqual(len(bleed), 2)
        for item in bleed:
            self.assertEqual(len(item['frame']), 2)
            self.assertTrue(item['frame'][1].startswith('However,'))
            # Verify prompt renders sentence 1 as Context after while asking only about sentence 0
            row = mv154.synthetic_check_rows()[checks.index(item)]
            prompt = v3.build_mark_prompt(row, (0, 1), mv154.ARM_V2_MARK)
            self.assertIn(item['frame'][0], prompt)
            self.assertIn(item['frame'][1], prompt)

        # Zero 5-gram overlap between SYNTHETIC_CHECKS and ARM_V2_MARK prompt texts
        v2_texts = mv154.extract_mark_texts(mv154.ARM_V2_MARK)
        check_texts = [s for c in checks for s in c['frame']]
        overlaps = mv154.ngram_overlaps(check_texts, v2_texts, n=5)
        self.assertEqual(overlaps, set(), f'Unexpected 5-gram overlap: {overlaps}')

    def test_synthetic_check_gate_boundaries(self):
        perfect = ['yes' if c['yes'] else 'no' for c in mv154.SYNTHETIC_CHECKS]
        res_ok = mv154.score_synthetic_checks(perfect)
        self.assertTrue(res_ok['passed'])
        self.assertEqual(res_ok['overall_right'], 24)
        self.assertEqual(res_ok['external_polemic_right'], 6)

        # Exactly 21/24 overall and 5/6 external/polemic -> PASS
        edge_pass = list(perfect)
        ext_idx = [i for i, c in enumerate(mv154.SYNTHETIC_CHECKS) if c['external_or_polemic']]
        non_ext_idx = [i for i, c in enumerate(mv154.SYNTHETIC_CHECKS) if not c['external_or_polemic']]
        edge_pass[ext_idx[0]] = 'yes'  # 5/6 external/polemic
        edge_pass[non_ext_idx[0]] = 'no' if mv154.SYNTHETIC_CHECKS[non_ext_idx[0]]['yes'] else 'yes'
        edge_pass[non_ext_idx[1]] = 'no' if mv154.SYNTHETIC_CHECKS[non_ext_idx[1]]['yes'] else 'yes'
        res_edge_pass = mv154.score_synthetic_checks(edge_pass)
        self.assertTrue(res_edge_pass['passed'])
        self.assertEqual(res_edge_pass['overall_right'], 21)
        self.assertEqual(res_edge_pass['external_polemic_right'], 5)

        # 20/24 overall (even with 6/6 external/polemic) -> FAIL
        fail_overall = list(perfect)
        for idx in non_ext_idx[:4]:
            fail_overall[idx] = 'unsure'
        res_fail_overall = mv154.score_synthetic_checks(fail_overall)
        self.assertFalse(res_fail_overall['passed'])
        self.assertEqual(res_fail_overall['overall_right'], 20)
        self.assertEqual(res_fail_overall['external_polemic_right'], 6)

        # 22/24 overall but 4/6 external/polemic -> FAIL
        fail_ext = list(perfect)
        fail_ext[ext_idx[0]] = 'yes'
        fail_ext[ext_idx[1]] = 'yes'
        res_fail_ext = mv154.score_synthetic_checks(fail_ext)
        self.assertFalse(res_fail_ext['passed'])
        self.assertEqual(res_fail_ext['overall_right'], 22)
        self.assertEqual(res_fail_ext['external_polemic_right'], 4)


class TestExactMetricsBootstrapAndVerdicts(unittest.TestCase):
    def test_exact_fraction_validity_and_kappa(self):
        # 100 sentences, 95 answered, 20 repeated, 19 twice, 18 same -> exact pass (0.95, 0.95, 18/19 >= 0.90)
        counts_ok = dict(sentences=100, answered=95, repeated=20, twice=19, same=18)
        v_ok = mv154.check_validity({'gemma-V1': counts_ok, 'gemma-V2': counts_ok, 'qwen-V1': counts_ok, 'qwen-V2': counts_ok})
        self.assertEqual(v_ok['status'], 'measured')
        self.assertEqual(v_ok['repair'], [])

        # 94/100 answered -> repair if not repaired, not_measured if repaired
        counts_low = dict(sentences=100, answered=94, repeated=20, twice=19, same=18)
        v_rep = mv154.check_validity({'gemma-V1': counts_low, 'gemma-V2': counts_ok, 'qwen-V1': counts_ok, 'qwen-V2': counts_ok})
        self.assertEqual(v_rep['status'], 'repair')
        self.assertEqual(v_rep['repair'], ['gemma-V1'])
        v_nm = mv154.check_validity({'gemma-V1': counts_low, 'gemma-V2': counts_ok, 'qwen-V1': counts_ok, 'qwen-V2': counts_ok}, repaired=['gemma-V1'])
        self.assertEqual(v_nm['status'], 'not_measured')

        # Exact Fraction kappa
        tbl = dict(both_yes=10, only_gemma=2, only_qwen=2, both_no=86)
        k = mv154.kappa_fraction(tbl)
        self.assertIsInstance(k, Fraction)
        self.assertEqual(k, Fraction(96 * 100 - (12 * 12 + 88 * 88), 100 * 100 - (12 * 12 + 88 * 88)))

    def test_paired_stratified_cluster_bootstrap_and_complementarity(self):
        # 20 docs (15 arxiv, 5 gutenberg), 10 sents each = 200 sents
        docs = [f'a{i:02d}' for i in range(15) for _ in range(10)] + [f'g{i:02d}' for i in range(5) for _ in range(10)]
        sources = ['arxiv'] * 150 + ['gutenberg'] * 50

        # V1: noisy agreement; V2: strong agreement on first sentence of each doc
        v1_g = ['yes' if (i % 10 == 0 or i % 10 == 1) else 'no' for i in range(200)]
        v1_q = ['yes' if (i % 10 == 0 or i % 10 == 2) else 'no' for i in range(200)]
        v2_g = ['yes' if (i % 10 == 0) else 'no' for i in range(200)]
        v2_q = ['yes' if (i % 10 == 0) else 'no' for i in range(200)]

        boot = mv154.paired_stratified_bootstrap(
            docs, sources,
            v1={'gemma': v1_g, 'qwen': v1_q},
            v2={'gemma': v2_g, 'qwen': v2_q},
            draws=200,
            seed=mv154.BOOTSTRAP_SEED,
        )
        self.assertAlmostEqual(boot['all']['kappa_v2'], 1.0)
        self.assertGreater(boot['all']['delta_kappa'], 0.3)
        self.assertGreater(boot['all']['delta_ci95'][0], 0.0)
        self.assertIn('arxiv', boot)
        self.assertIn('gutenberg', boot)

        # Complementarity: 15 of 20 agreed yes have non-limitation roles across 15 docs
        roles_a = ['report_finding_or_observation' if (i < 150) else d132.LIMIT for i in range(200)]
        roles_b = ['report_finding_or_observation' if (i < 150) else d132.LIMIT for i in range(200)]
        comp = mv154.compute_complementarity(docs, v2_g, v2_q, roles_a, roles_b)
        self.assertEqual(comp['both_yes'], 20)
        self.assertEqual(comp['beside'], 15)
        self.assertEqual(comp['beside_docs'], 15)
        self.assertEqual(comp['beside_share_exact'], Fraction(15, 20))
        self.assertEqual(comp['beside_of_all_exact'], Fraction(15, 200))

    def test_all_four_exhaustive_verdicts_and_trigger_operator_page(self):
        base_kwargs = dict(
            validity_ok=True,
            synthetic_ok=True,
            kappa_v2=Fraction(65, 100),
            delta_kappa=Fraction(15, 100),
            delta_ci_lo=0.05,
            mean_yes_rate_v2=Fraction(8, 100),
            yes_rate_ratio_v2=Fraction(12, 10),
            beside_share=Fraction(40, 100),
            beside_of_all=Fraction(2, 100),
            beside_docs=12,
        )
        # 1. not_measured (validity fails)
        v1 = mv154.evaluate_verdict(**{**base_kwargs, 'validity_ok': False})
        self.assertEqual(v1['verdict'], 'not_measured')
        self.assertFalse(v1['trigger_operator_page'])

        # 1b. not_measured (synthetic fails)
        v1b = mv154.evaluate_verdict(**{**base_kwargs, 'synthetic_ok': False})
        self.assertEqual(v1b['verdict'], 'not_measured')
        self.assertFalse(v1b['trigger_operator_page'])

        # 2. definition_agreed_and_adds_beyond_role
        v2 = mv154.evaluate_verdict(**base_kwargs)
        self.assertEqual(v2['verdict'], 'definition_agreed_and_adds_beyond_role')
        self.assertTrue(v2['trigger_operator_page'])

        # 3. definition_agreed_largely_covered_by_role (complementarity fails)
        v3_res = mv154.evaluate_verdict(**{**base_kwargs, 'beside_share': Fraction(34, 100)})
        self.assertEqual(v3_res['verdict'], 'definition_agreed_largely_covered_by_role')
        self.assertTrue(v3_res['trigger_operator_page'])

        # 4. definition_below_agreement_bar (delta CI lo <= 0.0, or kappa < 0.60, or base rate out of range, or ratio > 2.0)
        for override in (
            {'kappa_v2': Fraction(59, 100)},
            {'delta_kappa': Fraction(9, 100)},
            {'delta_ci_lo': 0.0},
            {'mean_yes_rate_v2': Fraction(1, 100)},
            {'mean_yes_rate_v2': Fraction(16, 100)},
            {'yes_rate_ratio_v2': Fraction(21, 10)},
        ):
            v4 = mv154.evaluate_verdict(**{**base_kwargs, **override})
            self.assertEqual(v4['verdict'], 'definition_below_agreement_bar', f'Failed for {override}')
            self.assertFalse(v4['trigger_operator_page'])


class TestFreezeVerifyAndUnloadCommands(unittest.TestCase):
    def test_freeze_verify_and_refusals(self):
        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_env(Path(td))
            res = mv154.freeze(at)
            self.assertTrue((at.out / 'freeze.json').is_file())
            self.assertEqual(sorted(p.name for p in at.out.iterdir()), ['freeze.json'])
            self.assertFalse(res['step2_run'])
            self.assertEqual(res['llm_calls_made'], 0)
            self.assertFalse(res['real_text_inspected'])
            self.assertFalse(res['real_labels_inspected'])
            self.assertEqual(res['table_oob'], 0)

            ver = mv154.verify_freeze(at)
            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])

            # Extra file refusal in Step 1 mode
            extra = at.out / 'stray.txt'
            extra.write_text('oops', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                mv154.verify_freeze(at)
            self.assertIn('unexpected', str(ctx.exception).lower())
            extra.unlink()

            # Mutation of upstream input refusal
            at.v1_wording_json.write_text('{"mutated": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                mv154.verify_freeze(at)
            self.assertIn('differs', str(ctx.exception).lower())

    def test_overlap_and_oob_refusals(self):
        for target in ('mv139b', 'sample', 'disc24', 'disc33', 'test_half', 'mv33'):
            with tempfile.TemporaryDirectory() as td:
                at = _make_synthetic_env(Path(td), overlap_target=target)
                with self.assertRaises(SystemExit) as ctx:
                    mv154.freeze(at)
                self.assertIn('overlap', str(ctx.exception).lower(), f'No overlap refusal for {target}')

        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_env(Path(td), oob=True)
            with self.assertRaises(SystemExit) as ctx:
                mv154.freeze(at)
            self.assertIn('alignment', str(ctx.exception).lower())

    def test_d089_unload_commands_escaping(self):
        cmds = mv154.step2_commands()
        for who, model in (('qwen', 'c0.qwen3.8-27b-hq'), ('gemma', 'c2.gemma-26b')):
            u = cmds[f'unload_{who}']
            self.assertIn(f'-c llm={model}', u)
            self.assertIn(f'_ {model}', u)
            self.assertIn('curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"', u)
            # Shell syntax check via shlex.split (must not raise ValueError for unbalanced quotes)
            tokens = shlex.split(u)
            self.assertEqual(tokens[-1], model)
            r = cmds[f'read_{who}']
            self.assertIn('"$GQ_MODEL"', r)
            self.assertIn(f'read-{who}', r)

    def test_step2_read_and_score_end_to_end_synthetic(self):
        """Exercise read_reader + score end-to-end on synthetic fixtures with a mock client."""
        import os
        from unittest import mock

        class _FakeClient:
            def probe_model(self, model: str) -> dict:
                return {'max_model_len': 8192}

            def chat(self, model: str, prompt: str, *, max_tokens: int = 1024, timeout: float = 60.0) -> dict:
                # Count numbered target sentences in prompt ("1. ", "2. ", ...)
                # Each prompt has lines after "Sentences to label:" or "Reply with one line per sentence"
                n = sum(1 for line in prompt.splitlines() if line.strip().startswith(tuple(f'{i}. ' for i in range(1, 20))))
                n = max(1, n)
                # For synthetic checks (n==1), echo 'yes' for positives and 'no' for negatives via marker lookup
                if n == 1:
                    ans = 'no'
                    for item in mv154.SYNTHETIC_CHECKS:
                        if item['frame'][0] in prompt:
                            ans = 'yes' if item['yes'] else 'no'
                            break
                    text = f'1: {ans}'
                else:
                    # For public chunks, answer 'yes' on sentence 1, 'no' on the rest
                    text = '\n'.join(f'{i}: {"yes" if i == 1 else "no"}' for i in range(1, n + 1))
                ret_model = model if 'gemma' in model else 'qwen3.8-27b'
                return {'text': text, 'model': ret_model, 'seconds': 0.01, 'finish_reason': 'stop', 'cut': False}

        with tempfile.TemporaryDirectory() as td:
            at = _make_synthetic_env(Path(td))
            mv154.freeze(at)
            client = _FakeClient()
            with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'test-lease-123'}):
                g_res = mv154.read_reader(at, 'gemma', mv154.MODELS['gemma'], client=client, pause=0.0)
                q_res = mv154.read_reader(at, 'qwen', mv154.MODELS['qwen'], client=client, pause=0.0)
            self.assertEqual(len(g_res), 3)
            self.assertEqual(len(q_res), 3)

            # verify-freeze without --allow-step2 refuses once run/ exists, succeeds with --allow-step2
            with self.assertRaises(SystemExit):
                mv154.verify_freeze(at, allow_step2=False)
            self.assertTrue(mv154.verify_freeze(at, allow_step2=True)['ok'])

            sc = mv154.score(at, draws=50)
            self.assertEqual(sc['validity']['status'], 'measured')
            self.assertTrue(sc['synthetic_checks']['gemma']['passed'])
            self.assertTrue(sc['synthetic_checks']['qwen']['passed'])
            self.assertEqual(sc['verdict'], 'definition_below_agreement_bar')  # V1 == V2 => delta_kappa == 0
            self.assertFalse(sc['trigger_operator_page'])
            self.assertTrue((at.out / 'results.json').is_file())


if __name__ == '__main__':
    unittest.main()
