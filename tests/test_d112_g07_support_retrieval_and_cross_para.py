"""Tests for MV-104 Step 1: D-112 G-07.2 Within-Document Supporting-Passage Retrieval & Cross-Paragraph Support Verification."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from experiments import d112_g07_support_retrieval_and_cross_para as mv104
from experiments import d112_two_layer_slow_verifier as slow
from tests.test_d112_5x_g05_operational_discovery import _sha256_file, _write_json


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + '\n')


def _build_synthetic_mv104_fixture(
    root: Path,
    *,
    opaque_bytes_for_blindness: bool = False,
    n_docs: int = 10,
    sections_per_doc: int = 2,
    paras_per_sec: int = 3,
    dim: int = 16,
    seed: int = 104901,
) -> dict:
    """Build synthetic upstream fixture (14 pinned files) for MV-104 tests."""
    mv104_out = root / 'mv104-r313'
    record_path = root / 'mv104_prereg.json'

    mv84_dir = root / 'mv84-r313'
    mv90_dir = root / 'mv90-r313'
    mv92_dir = root / 'mv92-r313'
    mv94_dir = root / 'mv94-r313'
    for d in (mv84_dir, mv90_dir, mv92_dir, mv94_dir):
        d.mkdir(parents=True, exist_ok=True)

    if opaque_bytes_for_blindness:
        file_groups = {
            'mv84': (mv84_dir, mv104.MV84_PINNED_FILES),
            'mv90': (mv90_dir, ('results.json',)),
            'mv92': (mv92_dir, mv104.MV92_PINNED_FILES),
            'mv94': (mv94_dir, mv104.MV94_PINNED_FILES),
        }
        expected_sha256: dict[str, dict[str, str]] = {}
        for grp, (base_dir, names) in file_groups.items():
            expected_sha256[grp] = {}
            for name in names:
                p = base_dir / name
                p.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_' + grp.encode('utf-8') + b'_' + name.encode('utf-8'))
                expected_sha256[grp][name] = _sha256_file(p)
        return {
            'mv84_dir': mv84_dir,
            'mv90_results_path': mv90_dir / 'results.json',
            'mv92_dir': mv92_dir,
            'mv94_dir': mv94_dir,
            'mv104_out': mv104_out,
            'record_path': record_path,
            'expected_sha256': expected_sha256,
        }

    rng = np.random.default_rng(seed)
    role_classes = [
        'give_background_or_context',
        'report_finding_or_observation',
        'describe_method_or_procedure',
        'explain_mechanism_or_cause',
        'state_limitation_or_caveat',
        'identify_gap_or_problem',
        'state_goal_or_contribution',
        'interpret_or_conclude',
        'other',
    ]
    mark_names = [
        'cites_source',
        'quantified',
        'hedged',
        'boosted',
        'contrastive',
        'causal',
        'first_person',
        'meta_structural',
        'evaluative',
    ]
    role_to_idx = {r: i for i, r in enumerate(role_classes)}

    plan = {
        'heads': {
            'role': {'classes': role_classes},
            'marks': {m: {'classes': ['no', 'yes']} for m in mark_names},
        },
        'folds': 5,
    }
    _write_json(mv84_dir / 'plan.json', plan)
    _write_json(mv84_dir / 'freeze.json', {'synthetic': True, 'row': 'MV-84'})
    _write_json(mv84_dir / 'config.json', {'synthetic': True})
    _write_json(mv84_dir / 'predictions.json', {'synthetic': True})

    # Synthetic topics so BM25 & embeddings share strong signal with true support sentences
    topics = ['catalyst', 'polymer', 'membrane', 'enzyme', 'battery', 'solvent', 'crystal', 'sensor']
    sec_rows: list[dict] = []
    table_rows: list[dict] = []
    role_probs_list: list[np.ndarray] = []
    mark_probs_dict: dict[str, list[np.ndarray]] = {m: [] for m in mark_names}
    bge_vecs: list[np.ndarray] = []
    oof_vecs: list[np.ndarray] = []

    all_docs = [f'syn_doc_{d:02d}' for d in range(n_docs)]
    fold_of_doc = {doc: d % 5 for d, doc in enumerate(all_docs)}

    for d_idx, doc in enumerate(all_docs):
        fold = fold_of_doc[doc]
        doc_offset = rng.normal(0.0, 0.4, size=dim)
        for s_idx in range(sections_per_doc):
            sec = f'S{s_idx + 1}'
            paragraphs_obj: list[dict] = []
            local_sent = 0
            for p_idx in range(paras_per_sec):
                topic = topics[(d_idx * 3 + s_idx * 2 + p_idx) % len(topics)]
                topic_vec = np.zeros(dim, dtype=np.float64)
                topic_vec[(d_idx + s_idx + p_idx) % dim] = 2.0
                topic_vec[(d_idx + s_idx + p_idx + 1) % dim] = 1.5

                frame: list[str] = []
                # Para 0: grounded claim + support (eligible for Part A & B2)
                # Para 1: ungrounded C5_high_conf claim (B1)
                # Para 2: background + cross-para support for Para 1's topic
                if p_idx == 0:
                    specs = [
                        (f'The {topic} reaction accelerates conversion across thermal cycles.', 'report_finding_or_observation', {'cites_source': 0.05, 'quantified': 0.05, 'hedged': 0.05}),
                        (f'Measurements of {topic} conversion reached 84.2 percent in Smith 2021.', 'report_finding_or_observation', {'cites_source': 0.92, 'quantified': 0.90, 'hedged': 0.05}),
                        (f'This {topic} mechanism improves stability under load.', 'explain_mechanism_or_cause', {'cites_source': 0.05, 'quantified': 0.05, 'hedged': 0.05}),
                    ]
                elif p_idx == 1:
                    specs = [
                        (f'The {topic} membrane eliminates degradation completely.', 'report_finding_or_observation', {'cites_source': 0.04, 'quantified': 0.04, 'hedged': 0.04}),
                        (f'Furthermore the {topic} structure prevents drift.', 'explain_mechanism_or_cause', {'cites_source': 0.05, 'quantified': 0.05, 'hedged': 0.05}),
                        (f'Such {topic} behavior dominates the observed regime.', 'give_background_or_context', {'cites_source': 0.05, 'quantified': 0.05, 'hedged': 0.05}),
                    ]
                else:
                    prev_topic = topics[(d_idx * 3 + s_idx * 2 + 1) % len(topics)]
                    specs = [
                        (f'Independent trials on {prev_topic} membrane reported 91.5 percent durability in Lee 2022.', 'report_finding_or_observation', {'cites_source': 0.93, 'quantified': 0.91, 'hedged': 0.05}),
                        (f'Prior {topic} literature outlines standard baselines.', 'give_background_or_context', {'cites_source': 0.85, 'quantified': 0.10, 'hedged': 0.10}),
                        (f'We follow the {topic} measurement protocol.', 'describe_method_or_procedure', {'cites_source': 0.10, 'quantified': 0.10, 'hedged': 0.10}),
                    ]

                for text, role_name, m_overrides in specs:
                    frame.append(text)
                    r_p = np.full(len(role_classes), 0.01, dtype=np.float64)
                    r_p[role_to_idx[role_name]] = 0.92
                    r_p /= r_p.sum()
                    role_probs_list.append(r_p)

                    for m in mark_names:
                        py = float(m_overrides.get(m, 0.08))
                        mark_probs_dict[m].append(np.array([1.0 - py, py], dtype=np.float64))

                    noise = rng.normal(0.0, 0.15, size=dim)
                    v_bge = topic_vec + doc_offset + noise
                    v_oof = topic_vec * 0.7 + rng.normal(0.0, 0.3, size=dim)
                    bge_vecs.append(v_bge.astype(np.float32))
                    oof_vecs.append(v_oof.astype(np.float32))

                    table_rows.append({
                        'doc': doc,
                        'section': sec,
                        'sentence': local_sent,
                        'fold': fold,
                        'use': 'main',
                        'counts': True,
                        'role': {'A': role_name, 'B': role_name},
                    })
                    local_sent += 1
                paragraphs_obj.append({'frame': frame})
            sec_rows.append({'doc': doc, 'section': sec, 'paragraphs': paragraphs_obj})

    _write_jsonl(mv84_dir / 'sections_compat.jsonl', sec_rows)
    _write_jsonl(mv84_dir / 'table_compat.jsonl', table_rows)

    n_sents = len(role_probs_list)
    pred_arrays: dict[str, np.ndarray] = {
        'shared__role': np.stack([np.vstack(role_probs_list)] * 2, axis=0),
    }
    for m in mark_names:
        pred_arrays[f'shared__{m}'] = np.stack([np.vstack(mark_probs_dict[m])] * 2, axis=0)
    np.savez(mv84_dir / 'predictions.npz', **pred_arrays)

    # MV-90 results.json with per-fold role cutoffs (low enough to accept synthetic 0.92 roles)
    mv90_res = {
        'row': 'MV-90',
        'block2_calibration_and_triage': {
            'full_5x': {
                'role': {
                    'selective_triage': {
                        'g04_10pct_policy': {
                            'fold_taus': [0.50] * 5,
                        },
                    },
                },
            },
        },
    }
    _write_json(mv90_dir / 'results.json', mv90_res)

    # MV-92 freeze.json, results.json, vectors.npz
    _write_json(mv92_dir / 'freeze.json', {'synthetic': True, 'row': 'MV-92'})
    _write_json(mv92_dir / 'results.json', {'synthetic': True, 'row': 'MV-92'})
    np.savez(
        mv92_dir / 'vectors.npz',
        bge_m3_indep=np.vstack(bge_vecs),
        mv84_oof_hidden=np.vstack(oof_vecs),
    )

    # Build MV-94 funnel_manifest.json using exact MV-94 _build_part_b_items logic
    sec_texts = slow._load_section_texts(mv84_dir)
    eval_recs: list[dict] = []
    for idx, tr in enumerate(table_rows):
        doc, sec, s_i = tr['doc'], tr['section'], tr['sentence']
        # find para_idx & in_para_idx
        p_found, ip_found = 0, 0
        running = 0
        for p_i, p_sents in enumerate(sec_texts[(doc, sec)]):
            if running + len(p_sents) > s_i:
                p_found = p_i
                ip_found = s_i - running
                break
            running += len(p_sents)
        r_probs = role_probs_list[idx]
        eval_recs.append({
            'doc': doc,
            'section': sec,
            'para_idx': p_found,
            'in_para_idx': ip_found,
            'fold': tr['fold'],
            'mv84_role': role_classes[int(np.argmax(r_probs))],
            'p_role_max': float(np.max(r_probs)),
            'mv84_mark_probs': {m: float(mark_probs_dict[m][idx][1]) for m in mark_names},
        })

    part_b_94 = slow._build_part_b_items(
        eval_recs,
        sec_texts,
        mv90_role_fold_taus=[0.50] * 5,
        ablation_seed=slow.ABLATION_SEED,
        max_per_doc=1,
        max_pairs=n_docs,
    )
    manifest94 = {
        'row': 'MV-94',
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'part_b': part_b_94,
    }
    _write_json(mv94_dir / 'freeze.json', {'synthetic': True, 'row': 'MV-94'})
    _write_json(mv94_dir / 'funnel_manifest.json', manifest94)
    _write_json(mv94_dir / 'results.json', {'synthetic': True, 'row': 'MV-94'})

    expected_sha256 = {
        'mv84': {f: _sha256_file(mv84_dir / f) for f in mv104.MV84_PINNED_FILES},
        'mv90': {'results.json': _sha256_file(mv90_dir / 'results.json')},
        'mv92': {f: _sha256_file(mv92_dir / f) for f in mv104.MV92_PINNED_FILES},
        'mv94': {f: _sha256_file(mv94_dir / f) for f in mv104.MV94_PINNED_FILES},
    }
    return {
        'mv84_dir': mv84_dir,
        'mv90_results_path': mv90_dir / 'results.json',
        'mv92_dir': mv92_dir,
        'mv94_dir': mv94_dir,
        'mv104_out': mv104_out,
        'record_path': record_path,
        'expected_sha256': expected_sha256,
        'all_docs': all_docs,
        'n_sents': n_sents,
        'manifest94': manifest94,
    }


class TestMV104SupportRetrievalAndCrossPara(unittest.TestCase):
    def test_step1_blindness_hashes_14_opaque_bytes_only_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_mv104_fixture(root, opaque_bytes_for_blindness=True)

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mv104.freeze(
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    out=fx['mv104_out'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
                ver = mv104.verify_freeze(
                    out=fx['mv104_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

            self.assertEqual(frz['row'], 'MV-104')
            self.assertFalse(frz['step2_run'])
            self.assertFalse(frz['upstream_json_parsed'])
            self.assertFalse(frz['np_load_called'])
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertTrue(ver['ok'])
            self.assertEqual(sorted(p.name for p in fx['mv104_out'].iterdir()), ['freeze.json'])
            total_hashed = sum(len(v) for v in frz['upstream_sha256'].values())
            self.assertEqual(total_hashed, 14)

            # Extra file refusal in Step 1 out dir
            extra = fx['mv104_out'] / 'unexpected.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv104.verify_freeze(
                    out=fx['mv104_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            extra.unlink()

            # Upstream tamper refusal
            tamper_path = fx['mv92_dir'] / 'vectors.npz'
            tamper_path.write_bytes(b'TAMPERED')
            with self.assertRaises(SystemExit):
                mv104.verify_freeze(
                    out=fx['mv104_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

    def test_position_blind_candidate_pools_and_shuffling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_mv104_fixture(root, n_docs=8, sections_per_doc=2, paras_per_sec=3)
            mv104.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                out=fx['mv104_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            man1 = mv104.build_candidates(
                out=fx['mv104_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            man2 = mv104.build_candidates(
                out=fx['mv104_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            self.assertEqual(man1, man2)

            pa_queries = man1['part_a']['queries']
            self.assertGreater(len(pa_queries), 0)
            n_b2_slice = sum(1 for q in pa_queries if q['in_mv94_b2_slice'])
            expected_b2_abl = sum(
                1 for it in fx['manifest94']['part_b']['b2_items'] if it['condition'] == 'ablated'
            )
            self.assertEqual(n_b2_slice, expected_b2_abl)

            any_shuffled_diff = False
            for q in pa_queries:
                rem_set = set(q['remaining_eval_idxs'])
                pos_set = set(q['pos_eval_idxs'])
                pool_set = set(q['candidate_eval_idxs'])
                self.assertTrue(pos_set)
                self.assertTrue(pos_set.issubset(pool_set))
                self.assertTrue(rem_set.isdisjoint(pool_set))
                top_stage1 = q['stage1_top_k_eval_idxs']
                presented = [c['eval_idx'] for c in q['rerank_candidates']]
                self.assertEqual(sorted(top_stage1), sorted(presented))
                if len(presented) >= 3 and presented != top_stage1:
                    any_shuffled_diff = True
            self.assertTrue(any_shuffled_diff)

            # Part B: B1 and B2_ablated strictly exclude target_para_idx AND deleted S_pos
            pb_items = man1['part_b']['items']
            self.assertEqual(len(pb_items), len(fx['manifest94']['part_b']['b1_items']) + expected_b2_abl)
            self.assertEqual(len(man1['part_b']['query_order']), len(pb_items))
            conditions_in_order = [
                next(it['condition'] for it in pb_items if it['item_id'] == iid)
                for iid in man1['part_b']['query_order']
            ]
            self.assertIn('unperturbed_c5_high_conf', conditions_in_order)
            self.assertIn('ablated', conditions_in_order)

            for it in pb_items:
                excluded = set(it['excluded_eval_idxs'])
                self.assertTrue(excluded)
                cand_idxs = [c['eval_idx'] for c in it['retrieved_candidates']]
                self.assertTrue(len(cand_idxs) > 0)
                self.assertLessEqual(len(cand_idxs), mv104.K_CROSS)
                self.assertTrue(excluded.isdisjoint(set(cand_idxs)))
                for c in it['retrieved_candidates']:
                    self.assertEqual(c['doc'], it['doc'])
                    self.assertFalse(c['section'] == it['section'] and c['para_idx'] == it['target_para_idx'])

    def test_fast_retrievers_bm25_cosine_doc_centred_rrf_and_oof_logistic(self) -> None:
        # BM25 basic sanity
        scores = mv104.bm25_score_candidates(
            'catalyst conversion thermal cycles',
            [
                'The catalyst conversion reached 84 percent in Smith 2021.',
                'Unrelated baseline literature on polymers.',
                'Another unrelated sentence about sensors.',
            ],
        )
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(scores[1], 0.0)

        # Doc-centring invariance to constant doc offset
        rng = np.random.default_rng(42)
        base_vecs = rng.normal(0.0, 1.0, size=(6, 8))
        shifted_vecs = base_vecs + np.full((1, 8), 5.0)
        q_idxs = [0]
        c_idxs = [1, 2, 3, 4, 5]
        s_cent_1 = mv104._cosine_doc_centred(base_vecs, q_idxs, c_idxs)
        s_cent_2 = mv104._cosine_doc_centred(shifted_vecs, q_idxs, c_idxs)
        np.testing.assert_allclose(s_cent_1, s_cent_2, atol=1e-10)

        # RRF deterministic tie-break
        r1 = mv104._rrf_combine(np.array([1.0, 1.0, 0.5]), np.array([0.5, 0.5, 1.0]), [10, 5, 20])
        self.assertEqual(len(r1), 3)
        # Candidate eval_idx=5 breaks tie ahead of eval_idx=10
        self.assertGreater(r1[1], r1[0])

    def test_json_schema_validators_think_stripping_and_truncation_guard(self) -> None:
        # Part A rerank validator
        valid_a = {'ranked_ids': [2, 1], 'support_scores': {'1': 6, '2': 9, '3': 0}}
        self.assertEqual(mv104.validate_part_a_rerank_response(valid_a, 3), valid_a)
        # Rejects bools, out of range, duplicate ranked_ids, missing score key
        self.assertIsNone(mv104.validate_part_a_rerank_response({'ranked_ids': [True], 'support_scores': {'1': 5, '2': 3}}, 2))
        self.assertIsNone(mv104.validate_part_a_rerank_response({'ranked_ids': [1, 1], 'support_scores': {'1': 5, '2': 3}}, 2))
        self.assertIsNone(mv104.validate_part_a_rerank_response({'ranked_ids': [1], 'support_scores': {'1': 11, '2': 3}}, 2))
        self.assertIsNone(mv104.validate_part_a_rerank_response({'ranked_ids': [1], 'support_scores': {'1': 5}}, 2))

        # Part B cross-para validator
        valid_b = {
            'makes_substantive_claim': True,
            'cross_para_supported': True,
            'best_support_score': 8,
            'supporting_candidate_ids': [1, 3],
            'unsupported': False,
            'reason_code': 'supported_cross_paragraph',
        }
        self.assertEqual(mv104.validate_part_b_cross_para_response(valid_b, 5), valid_b)
        bad_b_bool = {**valid_b, 'best_support_score': True}
        self.assertIsNone(mv104.validate_part_b_cross_para_response(bad_b_bool, 5))
        bad_b_rc = {**valid_b, 'reason_code': 'invented_code'}
        self.assertIsNone(mv104.validate_part_b_cross_para_response(bad_b_rc, 5))
        bad_b_cid = {**valid_b, 'supporting_candidate_ids': [6]}
        self.assertIsNone(mv104.validate_part_b_cross_para_response(bad_b_cid, 5))

        # Think stripping
        raw = '<think>reasoning about candidates</think>\n```json\n' + json.dumps(valid_b) + '\n```'
        obj, repaired = mv104._extract_json_object(raw)
        self.assertTrue(repaired)
        self.assertEqual(mv104.validate_part_b_cross_para_response(obj, 5), valid_b)

    def test_verify_loopback_server_guards_smoke_resume_and_d089_unload(self) -> None:
        # D-089 unload syntax & regex check
        for arm in mv104.MODEL_ARMS:
            cmd = mv104.build_d089_unload_command(arm, out=Path('/tmp/mv104-test'))
            self.assertIn('->c[02]\\.', cmd)
            res = subprocess.run(['bash', '-n', '-c', cmd], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=res.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_mv104_fixture(root, n_docs=5, sections_per_doc=2, paras_per_sec=3)
            mv104.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                out=fx['mv104_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            mv104.build_candidates(
                out=fx['mv104_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )

            # $GQ_MODEL vs model_arm guard refusal (non-loopback test)
            with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'lease123', 'GQ_MODEL': 'c0.qwen3.8-27b-hq'}, clear=False):
                with self.assertRaises(SystemExit):
                    mv104.verify(
                        model_arm='qwen4_35b',
                        out=fx['mv104_out'],
                        mv84_dir=fx['mv84_dir'],
                        mv90_results_path=fx['mv90_results_path'],
                        mv92_dir=fx['mv92_dir'],
                        mv94_dir=fx['mv94_dir'],
                        record_path=fx['record_path'],
                        expected_sha256=fx['expected_sha256'],
                        base_url='http://127.0.0.1:9999',
                        allow_loopback_test=False,
                    )

            seen_prompts: list[str] = []
            trunc_once = {'done': False}

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args) -> None:  # noqa: A002
                    return

                def do_POST(self) -> None:
                    length = int(self.headers.get('Content-Length', '0'))
                    body = json.loads(self.rfile.read(length).decode('utf-8'))
                    usr = body['messages'][-1]['content']
                    seen_prompts.append(usr)
                    if '<<<CLAIM_PARAGRAPH>>>' in usr:
                        # Count numbered candidates [1]..[K]
                        k = 0
                        while f'[{k + 1}] ' in usr:
                            k += 1
                        if not trunc_once['done'] and len(seen_prompts) > 2:
                            trunc_once['done'] = True
                            payload = {
                                'choices': [{'message': {'content': '<think>truncated...'}, 'finish_reason': 'length'}],
                            }
                        else:
                            scores = {str(i): (9 if i == 1 else 2) for i in range(1, k + 1)}
                            resp_obj = {'ranked_ids': [1], 'support_scores': scores}
                            payload = {
                                'choices': [{'message': {'content': '<think>ok</think>' + json.dumps(resp_obj)}, 'finish_reason': 'stop'}],
                            }
                    else:
                        is_supported = '91.5 percent' in usr or '84.2 percent' in usr or 'smoke' in usr.lower()
                        resp_obj = {
                            'makes_substantive_claim': True,
                            'cross_para_supported': bool(is_supported),
                            'best_support_score': 8 if is_supported else 2,
                            'supporting_candidate_ids': [1] if is_supported else [],
                            'unsupported': not bool(is_supported),
                            'reason_code': 'supported_cross_paragraph' if is_supported else 'unsupported_even_with_context',
                        }
                        payload = {
                            'choices': [{'message': {'content': json.dumps(resp_obj)}, 'finish_reason': 'stop'}],
                        }
                    raw = json.dumps(payload).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            srv = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                url = f'http://127.0.0.1:{port}'
                s1 = mv104.verify(
                    model_arm='qwen4_35b',
                    out=fx['mv104_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    base_url=url,
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertTrue(s1['smoke_ok'])
                self.assertEqual(s1['counters']['items_failed'], 0)
                self.assertGreaterEqual(s1['counters']['truncated_max_tokens'], 1)
                # First 2 prompts must be synthetic smoke items
                self.assertIn('synthetic', seen_prompts[0].lower())
                self.assertIn('synthetic', seen_prompts[1].lower())

                # Resume test: second run sends 0 requests
                n_before = len(seen_prompts)
                s2 = mv104.verify(
                    model_arm='qwen4_35b',
                    out=fx['mv104_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    base_url=url,
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertEqual(len(seen_prompts), n_before)
                self.assertEqual(s2['counters']['requests_sent'], 0)
                self.assertGreater(s2['counters']['items_skipped_resume'], 0)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_end_to_end_synthetic_evaluate_and_parity_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_mv104_fixture(root, n_docs=6, sections_per_doc=2, paras_per_sec=3)
            mv104.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                out=fx['mv104_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            man = mv104.build_candidates(
                out=fx['mv104_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )

            # Populate synthetic journals for both arms
            for arm in mv104.MODEL_ARMS:
                pa_rows = []
                for q in man['part_a']['queries']:
                    pos_set = set(q['pos_eval_idxs'])
                    scores = {}
                    ranked = []
                    for i, cand in enumerate(q['rerank_candidates'], start=1):
                        is_p = cand['eval_idx'] in pos_set
                        scores[str(i)] = 9 if is_p else 2
                        if is_p:
                            ranked.append(i)
                    pa_rows.append({
                        'item_id': q['query_id'],
                        'part': 'A',
                        'model_arm': arm,
                        'status': 'ok',
                        'parsed': {'ranked_ids': ranked[:5], 'support_scores': scores},
                    })
                _write_jsonl(fx['mv104_out'] / f'part_a_{arm}.jsonl', pa_rows)

                pb_rows = []
                for it in man['part_b']['items']:
                    is_b1 = it['condition'] == 'unperturbed_c5_high_conf'
                    pb_rows.append({
                        'item_id': it['item_id'],
                        'part': 'B',
                        'model_arm': arm,
                        'status': 'ok',
                        'parsed': {
                            'makes_substantive_claim': True,
                            'cross_para_supported': is_b1,
                            'best_support_score': 8 if is_b1 else 2,
                            'supporting_candidate_ids': [1] if is_b1 else [],
                            'unsupported': not is_b1,
                            'reason_code': 'supported_cross_paragraph' if is_b1 else 'unsupported_even_with_context',
                        },
                    })
                _write_jsonl(fx['mv104_out'] / f'part_b_{arm}.jsonl', pb_rows)

            res = mv104.evaluate(
                out=fx['mv104_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
                bootstrap_draws=20,
            )
            self.assertEqual(res['row'], 'MV-104')
            for slice_key in ('all_eligible', 'mv94_b2_74_slice'):
                sl = res['part_a'][slice_key]
                for arm in mv104.FAST_RETRIEVERS + mv104.SLOW_RERANKERS:
                    self.assertIn(arm, sl['arms'])
                    for mk in ('recall_at_5', 'hit_at_5', 'recall_at_1', 'recall_at_15', 'mrr', 'ndcg_at_5', 'same_section_hit_share'):
                        self.assertIn(mk, sl['arms'][arm])
                self.assertIn('hybrid_bge_bm25_rrf_minus_bge_m3_doc_centred', sl['deltas'])
                self.assertIn('rerank_2m_qwen_minus_hybrid_bge_bm25_rrf', sl['deltas'])

            for arm in mv104.CROSS_PARA_ARMS:
                pb_arm = res['part_b']['arms'][arm]
                for mk in (
                    'b1_cross_para_supported_rate',
                    'b1_unsupported_flags_per_doc',
                    'b1_score_gated_unsupported_flags_per_doc',
                    'b2_ablated_false_rescue_rate',
                    'delta_supported_rate',
                    'ablation_control_roc_auc',
                    'telemetry',
                ):
                    self.assertIn(mk, pb_arm)

            self.assertIn('g07_2_retrieval_bar_verdict', res['verdicts'])
            self.assertIn('g07_2_retriever_comparison_verdict', res['verdicts'])
            self.assertIn('cross_para_support_rescue_verdict', res['verdicts'])

            # Parity refusal when candidates_manifest.json freeze_sha256 mismatches
            man_bad = dict(man, freeze_sha256='0' * 64)
            _write_json(fx['mv104_out'] / 'candidates_manifest.json', man_bad)
            with self.assertRaises(SystemExit):
                mv104.evaluate(
                    out=fx['mv104_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    bootstrap_draws=20,
                )

    def test_evaluate_verdicts_all_branches_same_arm_gating_and_nan_bool_safety(self) -> None:
        def _stat(fig, ci_lo=None, ci_hi=None):
            return {'figure': fig, 'ci_lo': ci_lo, 'ci_hi': ci_hi}

        def _base_part_a():
            arms = {
                a: {'recall_at_5': _stat(0.50, 0.40, 0.60)}
                for a in mv104.FAST_RETRIEVERS + mv104.SLOW_RERANKERS
            }
            delta_keys = (
                'hybrid_bge_bm25_rrf_minus_bge_m3_doc_centred',
                'hybrid_bge_bm25_rrf_minus_bm25_lexical',
                'bge_m3_doc_centred_minus_bm25_lexical',
                'bge_m3_doc_centred_minus_mv84_oof_hidden',
                'bge_m3_raw_minus_bm25_lexical',
                'bge_m3_raw_minus_mv84_oof_hidden',
                'rerank_qwen4_35b_minus_hybrid_bge_bm25_rrf',
                'rerank_qwen38_27b_minus_hybrid_bge_bm25_rrf',
                'rerank_2m_qwen_minus_hybrid_bge_bm25_rrf',
            )
            deltas = {k: {'recall_at_5': _stat(0.0, -0.05, 0.05)} for k in delta_keys}
            return {'all_eligible': {'arms': arms, 'deltas': deltas}}

        def _base_part_b():
            return {
                'arms': {
                    a: {
                        'b1_unsupported_flags_per_doc': _stat(12.0, 10.0, 14.0),
                        'b2_ablated_false_rescue_rate': _stat(0.60, 0.50, 0.70),
                        'delta_supported_rate': _stat(-0.05, -0.10, 0.02),
                    }
                    for a in mv104.CROSS_PARA_ARMS
                },
            }

        # Baseline: all negative branches
        v0 = mv104.evaluate_verdicts(_base_part_a(), _base_part_b())
        self.assertEqual(v0['g07_2_retrieval_bar_verdict'], 'retrieval_below_g07_2_bar')
        self.assertEqual(v0['g07_2_retriever_comparison_verdict'], 'bm25_or_mv84_competitive_or_mixed')
        self.assertEqual(v0['cross_para_support_rescue_verdict'], 'cross_para_unrescued_or_nonspecific')

        # Axis 1: fast_retrieval_clears_g07_2_bar
        pa1 = _base_part_a()
        pa1['all_eligible']['arms']['hybrid_bge_bm25_rrf']['recall_at_5'] = _stat(0.81, 0.75, 0.86)
        self.assertEqual(mv104.evaluate_verdicts(pa1, _base_part_b())['g07_2_retrieval_bar_verdict'], 'fast_retrieval_clears_g07_2_bar')

        # Axis 1: llm_rerank_clears_g07_2_bar (requires BOTH >= 0.80 AND delta ci_lo > 0)
        pa2 = _base_part_a()
        pa2['all_eligible']['arms']['rerank_2m_qwen']['recall_at_5'] = _stat(0.82, 0.76, 0.88)
        # Without delta ci_lo > 0, does NOT clear llm_rerank_clears_g07_2_bar
        self.assertEqual(mv104.evaluate_verdicts(pa2, _base_part_b())['g07_2_retrieval_bar_verdict'], 'retrieval_below_g07_2_bar')
        pa2['all_eligible']['deltas']['rerank_2m_qwen_minus_hybrid_bge_bm25_rrf']['recall_at_5'] = _stat(0.10, 0.02, 0.18)
        self.assertEqual(mv104.evaluate_verdicts(pa2, _base_part_b())['g07_2_retrieval_bar_verdict'], 'llm_rerank_clears_g07_2_bar')

        # Axis 1: rerank_improves_below_g07_2_bar
        pa3 = _base_part_a()
        pa3['all_eligible']['deltas']['rerank_qwen4_35b_minus_hybrid_bge_bm25_rrf']['recall_at_5'] = _stat(0.08, 0.01, 0.15)
        self.assertEqual(mv104.evaluate_verdicts(pa3, _base_part_b())['g07_2_retrieval_bar_verdict'], 'rerank_improves_below_g07_2_bar')

        # Axis 2: hybrid_beats_bge_and_bm25
        pa4 = _base_part_a()
        pa4['all_eligible']['deltas']['hybrid_bge_bm25_rrf_minus_bge_m3_doc_centred']['recall_at_5'] = _stat(0.05, 0.01, 0.09)
        pa4['all_eligible']['deltas']['hybrid_bge_bm25_rrf_minus_bm25_lexical']['recall_at_5'] = _stat(0.06, 0.02, 0.10)
        self.assertEqual(mv104.evaluate_verdicts(pa4, _base_part_b())['g07_2_retriever_comparison_verdict'], 'hybrid_beats_bge_and_bm25')

        # Axis 2: bge_beats_bm25_and_mv84 (via doc_centred and via raw)
        pa5 = _base_part_a()
        pa5['all_eligible']['deltas']['bge_m3_doc_centred_minus_bm25_lexical']['recall_at_5'] = _stat(0.07, 0.01, 0.12)
        pa5['all_eligible']['deltas']['bge_m3_doc_centred_minus_mv84_oof_hidden']['recall_at_5'] = _stat(0.09, 0.03, 0.15)
        self.assertEqual(mv104.evaluate_verdicts(pa5, _base_part_b())['g07_2_retriever_comparison_verdict'], 'bge_beats_bm25_and_mv84')

        pa6 = _base_part_a()
        pa6['all_eligible']['deltas']['bge_m3_raw_minus_bm25_lexical']['recall_at_5'] = _stat(0.07, 0.01, 0.12)
        pa6['all_eligible']['deltas']['bge_m3_raw_minus_mv84_oof_hidden']['recall_at_5'] = _stat(0.09, 0.03, 0.15)
        self.assertEqual(mv104.evaluate_verdicts(pa6, _base_part_b())['g07_2_retriever_comparison_verdict'], 'bge_beats_bm25_and_mv84')

        # Axis 3: cross_para_rescues_c5_with_specificity & cross_para_reduces_c5_below_10_ff & same-arm gating
        pb_split = _base_part_b()
        pb_split['arms']['cross_para_qwen4_35b']['b1_unsupported_flags_per_doc'] = _stat(4.0, 2.0, 6.0)
        pb_split['arms']['cross_para_qwen4_35b']['b2_ablated_false_rescue_rate'] = _stat(0.60, 0.50, 0.70)
        pb_split['arms']['cross_para_qwen38_27b']['b1_unsupported_flags_per_doc'] = _stat(12.0, 10.0, 14.0)
        pb_split['arms']['cross_para_qwen38_27b']['b2_ablated_false_rescue_rate'] = _stat(0.20, 0.10, 0.30)
        pb_split['arms']['cross_para_qwen38_27b']['delta_supported_rate'] = _stat(0.30, 0.15, 0.45)
        # Split across arms must NOT pass!
        self.assertEqual(
            mv104.evaluate_verdicts(_base_part_a(), pb_split)['cross_para_support_rescue_verdict'],
            'cross_para_unrescued_or_nonspecific',
        )

        pb_red = _base_part_b()
        pb_red['arms']['cross_para_2m_qwen']['b1_unsupported_flags_per_doc'] = _stat(8.5, 6.0, 11.0)
        pb_red['arms']['cross_para_2m_qwen']['b2_ablated_false_rescue_rate'] = _stat(0.45, 0.35, 0.55)
        self.assertEqual(
            mv104.evaluate_verdicts(_base_part_a(), pb_red)['cross_para_support_rescue_verdict'],
            'cross_para_reduces_c5_below_10_ff',
        )

        pb_res = _base_part_b()
        pb_res['arms']['cross_para_2m_qwen']['b1_unsupported_flags_per_doc'] = _stat(4.5, 3.0, 6.0)
        pb_res['arms']['cross_para_2m_qwen']['b2_ablated_false_rescue_rate'] = _stat(0.25, 0.15, 0.35)
        pb_res['arms']['cross_para_2m_qwen']['delta_supported_rate'] = _stat(0.35, 0.20, 0.50)
        self.assertEqual(
            mv104.evaluate_verdicts(_base_part_a(), pb_res)['cross_para_support_rescue_verdict'],
            'cross_para_rescues_c5_with_specificity',
        )

        # None / NaN / bool safety
        pa_bad = _base_part_a()
        pa_bad['all_eligible']['arms']['bm25_lexical']['recall_at_5'] = _stat(True, True, True)
        pa_bad['all_eligible']['arms']['bge_m3_raw']['recall_at_5'] = _stat(float('nan'), None, None)
        pb_bad = _base_part_b()
        pb_bad['arms']['cross_para_2m_qwen']['b1_unsupported_flags_per_doc'] = _stat(False, False, False)
        pb_bad['arms']['cross_para_2m_qwen']['b2_ablated_false_rescue_rate'] = _stat(False, False, False)
        pb_bad['arms']['cross_para_2m_qwen']['delta_supported_rate'] = _stat(True, True, True)
        v_bad = mv104.evaluate_verdicts(pa_bad, pb_bad)
        self.assertEqual(v_bad['g07_2_retrieval_bar_verdict'], 'retrieval_below_g07_2_bar')
        self.assertEqual(v_bad['cross_para_support_rescue_verdict'], 'cross_para_unrescued_or_nonspecific')


if __name__ == '__main__':
    unittest.main()
