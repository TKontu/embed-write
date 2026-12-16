"""Offline unit tests for experiments.d112_v3_scale_batch (MV-78 Step 1, D-112 v3 scale-up batch)."""
from __future__ import annotations

import copy
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from experiments import closed_labelling as cl
from experiments import d112_v3_scheme as v3
from experiments import d112_v3_scale_batch as exp


EXPECTED_V3_ROLES = [
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'compare_or_contrast',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
    'provide_background_or_context',
]

EXPECTED_V3_MARKS = [
    'hedged',
    'boosted',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'scope_or_limitation',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
]


def _write_json(path: Path, obj: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2) + '\n').encode('utf-8')
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = ('\n'.join(json.dumps(r) for r in rows) + '\n').encode('utf-8')
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _make_synthetic_moves_fixture(
    root: Path,
    *,
    n_elig_docs: int = 9,
    stretches_per_doc: int = 4,
    sents_per_stretch: int = 5,
    extra_heavy_doc0_stretches: int = 6,
):
    """Build synthetic upstream moves dir with all excluded slices (incl. MV-73) + MV-75 folds."""
    moves = root / 'moves'
    moves.mkdir(parents=True, exist_ok=True)

    _write_json(
        moves / 'mv33-r313' / 'freeze.json',
        {'sections': [{'key': ['PRIV_MV33_DOC', 'sec_0'], 'sentences': 10}]},
    )
    _write_json(
        moves / 'mv42-r313' / 'freeze.json',
        {'documents': ['PRIV_MV42_DOC']},
    )
    _write_json(
        moves / 'mv43-r313' / 'freeze.json',
        {'sections': [{'document': 'PRIV_MV43_DOC', 'section': 'sec_0'}]},
    )
    _write_json(
        moves / 'mv51-r313' / 'freeze.json',
        {'sections': [{'section': ['PRIV_DOC_00', 'sec_mv51_excl']}]},
    )
    _write_json(
        moves / 'mv37-r313' / 'freeze.json',
        {'sections': [{'section': ['PRIV_DOC_01', 'sec_mv37_excl']}]},
    )

    views: dict[tuple[str, str], dict] = {}
    area_of: dict[str, str] = {}
    mv40_disc_order: list[dict] = []
    mv56_order: list[dict] = []

    mv40_disc_order.append({'section': ['PRIV_MV33_DOC', 'sec_0'], 'start': 0, 'end': 5})
    mv40_disc_order.append({'section': ['PRIV_TEST_DOC', 'sec_0'], 'start': 0, 'end': 5})
    mv40_disc_order.append({'section': ['PRIV_MV42_DOC', 'sec_0'], 'start': 0, 'end': 5})
    mv40_disc_order.append({'section': ['PRIV_MV43_DOC', 'sec_0'], 'start': 0, 'end': 5})
    mv40_disc_order.append({'section': ['PRIV_DOC_00', 'sec_mv51_excl'], 'start': 0, 'end': 5})
    mv40_disc_order.append({'section': ['PRIV_DOC_01', 'sec_mv37_excl'], 'start': 0, 'end': 5})

    mv61_rows: list[dict] = []
    mv63_rows: list[dict] = []
    mv64_rows: list[dict] = []
    mv67_rows: list[dict] = []
    mv73_rows: list[dict] = []
    mv75_table_rows: list[dict] = []

    for d_idx in range(n_elig_docs):
        doc_id = f'PRIV_DOC_{d_idx:02d}'
        area = f'area-{(d_idx % 4) + 1}'
        fold = d_idx % 5
        area_of[doc_id] = area
        mv75_table_rows.append(
            {
                'doc': doc_id,
                'section': f'sec_{d_idx:02d}_mv67',
                'sentence': 0,
                'area': area,
                'use': 'main',
                'counts': True,
                'top_up': False,
                'fold': fold,
                'role': {'A': 'report_finding_or_observation', 'B': 'report_finding_or_observation'},
                'marks': {},
            }
        )

        # Prior excluded MV-67 and MV-73 stretches
        for tag, bucket in (('mv67', mv67_rows), ('mv73', mv73_rows)):
            sec_id = f'sec_{d_idx:02d}_{tag}'
            sents = [
                f'Prior{tag} alpha beta gamma delta epsilon doc{d_idx} sent{j}.'
                for j in range(sents_per_stretch)
            ]
            views[(doc_id, sec_id)] = {
                'heading': f'Prior {tag} Heading {d_idx}',
                'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
            }
            entry = {'section': [doc_id, sec_id], 'start': 0, 'end': sents_per_stretch}
            mv40_disc_order.append(entry)
            mv56_order.append(entry)
            bucket.append(
                {
                    'doc': doc_id,
                    'section': sec_id,
                    'area': area,
                    'use': 'main',
                    'heading': f'Prior {tag} Heading {d_idx}',
                    'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
                    'stretch': [0, sents_per_stretch],
                }
            )

        if d_idx == 0:
            for tag, bucket in (('mv61', mv61_rows), ('mv63', mv63_rows), ('mv64', mv64_rows)):
                sec_id = f'sec_00_{tag}'
                sents = [f'Excl{tag} one two three four five six {j}.' for j in range(sents_per_stretch)]
                views[(doc_id, sec_id)] = {
                    'heading': f'Excl {tag}',
                    'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
                }
                mv40_disc_order.append({'section': [doc_id, sec_id], 'start': 0, 'end': sents_per_stretch})
                bucket.append(
                    {
                        'doc': doc_id,
                        'section': sec_id,
                        'area': area,
                        'use': 'main',
                        'heading': f'Excl {tag}',
                        'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
                        'stretch': [0, sents_per_stretch],
                    }
                )

        n_st = stretches_per_doc + (extra_heavy_doc0_stretches if d_idx == 0 else 0)
        for st_idx in range(n_st):
            sec_id = f'sec_{d_idx:02d}_{st_idx:02d}'
            sents = [
                f'ScaleBatchSynth omega psi chi phi upsilon doc{d_idx} st{st_idx} s{j} clause.'
                for j in range(sents_per_stretch)
            ]
            views[(doc_id, sec_id)] = {
                'heading': f'Fresh Scale Heading {d_idx}-{st_idx}',
                'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
            }
            entry = {'section': [doc_id, sec_id], 'start': 0, 'end': sents_per_stretch}
            if d_idx < 4 and st_idx < 2:
                mv56_order.append(entry)
            else:
                mv40_disc_order.append(entry)

    _write_json(
        moves / 'mv40-r313' / 'freeze.json',
        {
            'discovery': {'order': mv40_disc_order, 'drawn': len(mv40_disc_order)},
            'test': {'order': [{'section': ['PRIV_TEST_DOC', 'sec_0'], 'start': 0, 'end': 5}]},
        },
    )
    _write_json(
        moves / 'mv56-r313' / 'freeze.json',
        {'discovery': {'order': mv56_order, 'drawn': 0}},
    )
    _write_jsonl(moves / 'mv61-r313' / 'sections.jsonl', mv61_rows)
    _write_jsonl(moves / 'mv63-r313' / 'sections.jsonl', mv63_rows)
    _write_jsonl(moves / 'mv64-r313' / 'sections.jsonl', mv64_rows)
    _write_jsonl(moves / 'mv67-r313' / 'sections.jsonl', mv67_rows)
    _write_jsonl(moves / 'mv71-r313' / 'sections.jsonl', mv67_rows)
    _write_jsonl(moves / 'mv73-r313' / 'sections.jsonl', mv73_rows)
    _write_jsonl(moves / 'mv75-r313' / 'table_compat.jsonl', mv75_table_rows)

    _write_json(moves / 'mv67-r313' / 'scheme.json', v3.build_v3_scheme())
    _write_json(moves / 'mv67-r313' / 'freeze.json', {'row': 'MV-67-step1'})
    _write_json(
        moves / 'mv67-r313' / 'run' / 'report.json',
        {
            'row': 'MV-67-step2',
            'overall_role_kappa': {'kappa': 0.6126},
            'outside': {'mean_share': 0.0381},
        },
    )
    _write_json(moves / 'mv73-r313' / 'freeze.json', {'row': 'MV-73-step1'})
    return moves, views, area_of


class TestD112V3ScaleBatch(unittest.TestCase):
    def test_scheme_and_prompts_identical_to_mv67_v3(self):
        scheme = exp.build_v3_scheme()
        self.assertEqual([r['name'] for r in scheme['roles']], EXPECTED_V3_ROLES)
        self.assertEqual([m['name'] for m in scheme['marks']], EXPECTED_V3_MARKS)
        raw = (json.dumps(scheme, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
        self.assertEqual(hashlib.sha256(raw).hexdigest(), exp.PINNED_MV67_HASHES['scheme.json'])

        sample_view = {
            'heading': 'Synthetic Methods',
            'paragraphs': [
                {
                    'text': 'We calibrated the probe at 20 C. Mean error was 0.4%.',
                    'frame': ['We calibrated the probe at 20 C.', 'Mean error was 0.4%.'],
                }
            ],
        }
        self.assertEqual(
            exp.build_role_prompt(sample_view, (0, 2), scheme),
            v3.build_role_prompt(sample_view, (0, 2), scheme),
        )
        for mark in scheme['marks']:
            self.assertEqual(
                exp.build_mark_prompt(sample_view, (0, 2), mark),
                v3.build_mark_prompt(sample_view, (0, 2), mark),
            )
        self.assertEqual(
            exp.parse_roles('1. describe_method_or_procedure\n2. report_finding_or_observation\n', 2, EXPECTED_V3_ROLES),
            v3.parse_roles('1. describe_method_or_procedure\n2. report_finding_or_observation\n', 2, EXPECTED_V3_ROLES),
        )
        self.assertEqual(exp.parse_marks('1. yes\n2. no\n', 2), v3.parse_marks('1. yes\n2. no\n', 2))

    def test_dual_local_config_and_guard_refusals(self):
        cfg = exp.build_config()
        checked = exp.check_dual_local_config(cfg)
        self.assertEqual(checked['readers'][0]['model'], 'c0.qwen3.8-27b-hq')
        self.assertEqual(checked['readers'][1]['model'], 'c2.gemma-26b')
        self.assertEqual(checked['gates']['bootstrap']['seed'], 78001)
        self.assertEqual(checked['gates']['relabel']['seed'], 78002)
        self.assertEqual(checked['gates']['relabel']['share'], 0.10)
        self.assertEqual(checked['gates']['relabel']['least'], 0.85)
        self.assertEqual(checked['decoding']['temperature'], 0)

        # F2 direct guard unit tests
        bad_provider = copy.deepcopy(cfg)
        bad_provider['readers'][0]['provider'] = 'openai'
        with self.assertRaises(SystemExit) as ctx:
            exp.check_dual_local_config(bad_provider)
        self.assertIn('local provider', str(ctx.exception))

        bad_price = copy.deepcopy(cfg)
        bad_price['readers'][0]['price'] = 0.01
        with self.assertRaises(SystemExit) as ctx:
            exp.check_dual_local_config(bad_price)
        self.assertIn('null', str(ctx.exception))

        bad_split = copy.deepcopy(cfg)
        bad_split['readers'][0]['model'] = 'c0.qwen-split'
        with self.assertRaises(SystemExit) as ctx:
            exp.check_dual_local_config(bad_split)
        self.assertIn('non-split', str(ctx.exception))

        bad_same_card = copy.deepcopy(cfg)
        bad_same_card['readers'][1]['model'] = 'c0.gemma-26b'
        with self.assertRaises(SystemExit) as ctx:
            exp.check_dual_local_config(bad_same_card)
        self.assertIn('independent cards', str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx:
            exp._check_local_endpoint('https://api.openai.com/v1')
        self.assertIn('refused', str(ctx.exception).lower())

    def test_balanced_round_robin_draw_cap_folds_and_zero_overlap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            moves, views, area_of = _make_synthetic_moves_fixture(
                root,
                n_elig_docs=9,
                stretches_per_doc=4,
                sents_per_stretch=5,
                extra_heavy_doc0_stretches=6,
            )
            out_dir = moves / 'mv78-r313'
            prereg = root / 'prereg.json'

            res = exp.freeze(
                moves_dir=moves,
                out_dir=out_dir,
                prereg_path=prereg,
                target_sentences=95,
                per_doc_cap=12,
                min_documents=9,
                min_areas=4,
                min_folds=5,
                views_override=views,
                areas_override=area_of,
                verify_pinned_upstream=False,
            )
            self.assertEqual(res['model_requests_sent'], 0)
            self.assertEqual(res['fits_run'], 0)
            self.assertEqual(res['cloud_spend_usd'], 0.0)

            # Strictly 4 private freeze files, zero run/ or journal files
            self.assertEqual(
                sorted(p.name for p in out_dir.iterdir()),
                ['first_requests.json', 'freeze.json', 'scheme.json', 'sections.jsonl'],
            )
            self.assertEqual(res['sha256']['scheme.json'], exp.PINNED_MV67_HASHES['scheme.json'])

            # Per-doc cap <= 12 enforced (with 5-sent stretches, max 2 stretches = 10 sents/doc)
            rows = [
                json.loads(line)
                for line in (out_dir / 'sections.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            per_doc_counts: dict[str, int] = {}
            for r in rows:
                per_doc_counts[r['doc']] = per_doc_counts.get(r['doc'], 0) + (r['stretch'][1] - r['stretch'][0])
            self.assertLessEqual(max(per_doc_counts.values()), 12)
            self.assertEqual(len(per_doc_counts), 9)
            self.assertGreaterEqual(sum(per_doc_counts.values()), 90)

            # Strict zero overlap recorded for all slices including MV-73 and sentence-keys
            excl = res['exclusions']
            for k, v in excl.items():
                if k.endswith('_overlap'):
                    self.assertEqual(v, 0, msg=f'non-zero overlap on {k}')
            self.assertEqual(excl['sentence_keys_overlap'], 0)

            # All 5 MV-75 folds represented and zero doc IDs leaked in tracked preregistration
            prereg_text = prereg.read_text(encoding='utf-8')
            self.assertNotIn('PRIV_DOC_', prereg_text)
            self.assertNotIn('ScaleBatchSynth', prereg_text)
            prereg_obj = json.loads(prereg_text)
            self.assertEqual(sorted(prereg_obj['mv75_folds'].keys()), ['0', '1', '2', '3', '4'])
            self.assertEqual(sum(v['documents'] for v in prereg_obj['mv75_folds'].values()), 9)

            # Verify partial sentence-key overlap against MV-73 is refused
            bad_mv73_path = moves / 'mv73-r313' / 'sections.jsonl'
            orig_mv73 = bad_mv73_path.read_text(encoding='utf-8')
            # Inject a stretch overlapping just sentence 2..4 of selected first stretch
            first_sel = rows[0]
            overlap_row = dict(first_sel)
            overlap_row['stretch'] = [2, 4]
            bad_mv73_path.write_text(orig_mv73 + json.dumps(overlap_row) + '\n', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                exp.select_balanced_scale_stretches(
                    moves,
                    target_sentences=95,
                    per_doc_cap=12,
                    min_documents=9,
                    min_folds=5,
                )
            self.assertIn('sentence-key overlap', str(ctx.exception).lower())

    def test_verify_freeze_tamper_and_gq_lease_refusals(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            moves, views, area_of = _make_synthetic_moves_fixture(root)
            out_dir = moves / 'mv78-r313'
            prereg = root / 'prereg.json'
            exp.freeze(
                moves_dir=moves,
                out_dir=out_dir,
                prereg_path=prereg,
                target_sentences=60,
                per_doc_cap=12,
                min_documents=9,
                min_areas=4,
                min_folds=5,
                views_override=views,
                areas_override=area_of,
                verify_pinned_upstream=False,
            )

            # Valid verify_freeze passes
            exp.verify_freeze(out_dir, prereg_path=prereg)

            # Tamper first_requests.json -> refused
            fr_path = out_dir / 'first_requests.json'
            orig_fr = fr_path.read_bytes()
            fr_path.write_bytes(orig_fr + b' ')
            with self.assertRaises(SystemExit) as ctx:
                exp.verify_freeze(out_dir, prereg_path=prereg)
            self.assertIn('freeze hash mismatch', str(ctx.exception))
            fr_path.write_bytes(orig_fr)

            # Missing SHA-256 in prereg -> refused
            prereg_obj = json.loads(prereg.read_bytes())
            bad_prereg = root / 'bad_prereg.json'
            prereg_obj['sha256']['scheme.json'] = ''
            _write_json(bad_prereg, prereg_obj)
            with self.assertRaises(SystemExit) as ctx:
                exp.verify_freeze(out_dir, prereg_path=bad_prereg)
            self.assertIn('freeze hash mismatch', str(ctx.exception))

            # label_reader without gq lease env -> refused
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(SystemExit) as ctx:
                    exp.label_reader('A', out_dir, prereg_path=prereg)
                self.assertIn('gq lease', str(ctx.exception).lower())

    def test_strict_journal_ok_partial_error_and_read_compare(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            moves, views, area_of = _make_synthetic_moves_fixture(
                root,
                n_elig_docs=9,
                stretches_per_doc=2,
                sents_per_stretch=3,
                extra_heavy_doc0_stretches=0,
            )
            out_dir = moves / 'mv78-r313'
            prereg = root / 'prereg.json'
            exp.freeze(
                moves_dir=moves,
                out_dir=out_dir,
                prereg_path=prereg,
                target_sentences=27,
                per_doc_cap=10,
                min_documents=9,
                min_areas=4,
                min_folds=5,
                views_override=views,
                areas_override=area_of,
                verify_pinned_upstream=False,
            )
            # Reduce bootstrap resamples for fast unit test
            fr_obj = json.loads((out_dir / 'freeze.json').read_bytes())
            fr_obj['config']['gates']['bootstrap']['resamples'] = 20
            fr_sha = _write_json(out_dir / 'freeze.json', fr_obj)
            pr_obj = json.loads(prereg.read_bytes())
            pr_obj['sha256']['freeze.json'] = fr_sha
            _write_json(prereg, pr_obj)

            state = {'b_calls': 0}

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    pass

                def do_GET(self):
                    body = json.dumps(
                        {
                            'data': [
                                {'id': 'c0.qwen3.8-27b-hq', 'max_model_len': 32768},
                                {'id': 'c2.gemma-26b', 'max_model_len': 32768},
                            ]
                        }
                    ).encode()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(body)

                def do_POST(self):
                    length = int(self.headers.get('Content-Length', '0'))
                    req = json.loads(self.rfile.read(length))
                    model = req['model']
                    prompt = req['messages'][0]['content']
                    is_roles = 'Inventory (role name:' in prompt
                    n_sents = 3
                    if model == 'c2.gemma-26b':
                        state['b_calls'] += 1
                        if state['b_calls'] in (1, 2, 3):
                            # Force unrecovered partial parse on first B job (all 3 attempts)
                            reply = '1. report_finding_or_observation\n' if is_roles else '1. yes\n'
                        elif state['b_calls'] in (4, 5, 6):
                            # Force unrecovered full error on second B job (all 3 attempts)
                            reply = ''
                        else:
                            reply = '\n'.join(
                                f'{i}. report_finding_or_observation' if is_roles else f'{i}. yes'
                                for i in range(1, n_sents + 1)
                            )
                    else:
                        reply = '\n'.join(
                            f'{i}. report_finding_or_observation' if is_roles else f'{i}. yes'
                            for i in range(1, n_sents + 1)
                        )
                    body = json.dumps(
                        {
                            'model': model,
                            'choices': [{'message': {'content': reply}, 'finish_reason': 'stop'}],
                            'usage': {'prompt_tokens': 100},
                        }
                    ).encode()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(body)

            srv = HTTPServer(('127.0.0.1', 0), Handler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base_url = f'http://127.0.0.1:{port}/v1'
                with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'test-lease-78'}):
                    res_a = exp.label_reader('A', out_dir, prereg_path=prereg, base_url=base_url, backoff_base=0.0)
                    res_b = exp.label_reader('B', out_dir, prereg_path=prereg, base_url=base_url, backoff_base=0.0)
            finally:
                srv.shutdown()
                srv.server_close()

            self.assertEqual(res_a['lease_id'], 'test-lease-78')
            self.assertEqual(res_a['errors'], 0)
            self.assertEqual(res_a['partial'], 0)
            # F1 strictness: unrecovered partial stays partial (never promoted to ok); full blank stays error
            self.assertEqual(res_b['partial'], 1)
            self.assertEqual(res_b['errors'], 1)

            rep = exp.read_report(out_dir, prereg_path=prereg)
            self.assertEqual(rep['requests']['B']['partial'], 1)
            self.assertEqual(rep['requests']['B']['errors'], 1)
            self.assertEqual(len(rep['relabel']['tasks']['A']), 10)
            self.assertEqual(len(rep['relabel']['tasks']['B']), 10)
            self.assertTrue((out_dir / 'run' / 'table.jsonl').is_file())
            self.assertTrue((out_dir / 'run' / 'report.json').is_file())

            comp = exp.compare_with_mv67(out_dir, mv67_dir=moves / 'mv67-r313', prereg_path=prereg)
            self.assertTrue((out_dir / 'run' / 'comparison.json').is_file())
            self.assertIn(
                comp['verdict']['verdict'],
                {'replicates_v3_at_scale', 'partial_replication', 'fails_replication', 'invalid_run'},
            )

    def test_evaluate_verdict_all_four_branches(self):
        rel_ok = {
            'A': {'holds': True, 'all_tasks_hold': True, 'micro_share': 0.99},
            'B': {'holds': True, 'all_tasks_hold': True, 'micro_share': 0.98},
        }
        roles_6 = {r: (0.65 if i < 6 else 0.55) for i, r in enumerate(EXPECTED_V3_ROLES)}
        marks_7 = {m: (0.65 if i < 7 else 0.55) for i, m in enumerate(EXPECTED_V3_MARKS)}

        # 1. replicates_v3_at_scale (exact boundary)
        v_rep = exp.evaluate_verdict(
            total_sentences=2400,
            n_both_roles=2400,
            relabel_summary=rel_ok,
            outside_A=0.05,
            outside_B=0.05,
            outside_mean=0.05,
            overall_role_kappa=0.58,
            roles_kappas=roles_6,
            marks_kappas=marks_7,
        )
        self.assertEqual(v_rep['verdict'], 'replicates_v3_at_scale')

        # 2. invalid_run (coverage < 0.95)
        v_inv_cov = exp.evaluate_verdict(
            total_sentences=2400,
            n_both_roles=2200,
            relabel_summary=rel_ok,
            outside_A=0.03,
            outside_B=0.03,
            outside_mean=0.03,
            overall_role_kappa=0.65,
            roles_kappas=roles_6,
            marks_kappas=marks_7,
        )
        self.assertEqual(v_inv_cov['verdict'], 'invalid_run')

        # 2b. invalid_run (relabel task fails)
        rel_bad = copy.deepcopy(rel_ok)
        rel_bad['B']['all_tasks_hold'] = False
        v_inv_rel = exp.evaluate_verdict(
            total_sentences=2400,
            n_both_roles=2400,
            relabel_summary=rel_bad,
            outside_A=0.03,
            outside_B=0.03,
            outside_mean=0.03,
            overall_role_kappa=0.65,
            roles_kappas=roles_6,
            marks_kappas=marks_7,
        )
        self.assertEqual(v_inv_rel['verdict'], 'invalid_run')

        # 3. fails_replication (each trigger)
        for kwargs in (
            dict(outside_A=0.11, outside_B=0.11, outside_mean=0.1001, overall_role_kappa=0.62, roles_kappas=roles_6, marks_kappas=marks_7),
            dict(outside_A=0.03, outside_B=0.03, outside_mean=0.03, overall_role_kappa=0.4999, roles_kappas=roles_6, marks_kappas=marks_7),
            dict(outside_A=0.03, outside_B=0.03, outside_mean=0.03, overall_role_kappa=0.60, roles_kappas={r: (0.65 if i < 3 else 0.50) for i, r in enumerate(EXPECTED_V3_ROLES)}, marks_kappas=marks_7),
            dict(outside_A=0.03, outside_B=0.03, outside_mean=0.03, overall_role_kappa=0.60, roles_kappas=roles_6, marks_kappas={m: (0.65 if i < 4 else 0.50) for i, m in enumerate(EXPECTED_V3_MARKS)}),
        ):
            v_fail = exp.evaluate_verdict(
                total_sentences=2400,
                n_both_roles=2400,
                relabel_summary=rel_ok,
                **kwargs,
            )
            self.assertEqual(v_fail['verdict'], 'fails_replication')

        # 4. partial_replication (valid, neither replicates nor fails)
        roles_5 = {r: (0.65 if i < 5 else 0.55) for i, r in enumerate(EXPECTED_V3_ROLES)}
        marks_6 = {m: (0.65 if i < 6 else 0.55) for i, m in enumerate(EXPECTED_V3_MARKS)}
        v_part = exp.evaluate_verdict(
            total_sentences=2400,
            n_both_roles=2400,
            relabel_summary=rel_ok,
            outside_A=0.07,
            outside_B=0.07,
            outside_mean=0.07,
            overall_role_kappa=0.55,
            roles_kappas=roles_5,
            marks_kappas=marks_6,
        )
        self.assertEqual(v_part['verdict'], 'partial_replication')

    def test_scan_6gram_leaks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sec = root / 'sections.jsonl'
            _write_jsonl(
                sec,
                [
                    {
                        'doc': 'PRIV_DOC_X',
                        'section': 'sec_1',
                        'paragraphs': [
                            {'frame': ['Unique private corpus sequence alpha beta gamma delta epsilon.']}
                        ],
                    }
                ],
            )
            clean_file = root / 'clean.md'
            clean_file.write_text('Strictly aggregate metrics and synthetic examples only.\n', encoding='utf-8')
            clean_res = exp.scan_6gram_leaks(sec, [clean_file])
            self.assertEqual(clean_res['total_hits'], 0)

            leaky_file = root / 'leaky.md'
            leaky_file.write_text('Leaked: private corpus sequence alpha beta gamma delta.\n', encoding='utf-8')
            leaky_res = exp.scan_6gram_leaks(sec, [leaky_file])
            self.assertGreater(leaky_res['total_hits'], 0)


if __name__ == '__main__':
    unittest.main()
