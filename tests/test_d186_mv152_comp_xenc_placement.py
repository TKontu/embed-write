"""Unit tests for MV-152 (D-186) blind Step 1 freeze, comparative two-paragraph formatting,
D-161 shared-s84002 synthetic backbone loading, dynamic multi-epoch hard-negative pair
generation, BCE + pairwise margin loss, OOF 3-feature fusion & tau_oof calibration, paired
bootstrap deltas, and exhaustive verdicts.

Uses synthetic fixtures ONLY — zero real corpus/private reads, zero ModernBERT-large or
mv135 weight loading, blocked LLAMASWAP_URL, runs on pure CPU in < 2 s.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d186_mv152_comp_xenc_placement as mv152


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')


def _build_synthetic_workspace(
    root: Path,
    *,
    overlap_test_half: bool = False,
    overlap_mv33: bool = False,
    overlap_disc_pub: bool = False,
) -> mv152.At:
    """Create a complete synthetic Step 1 workspace with 5 Discovery docs (5 folds), 4 Public docs,
    fake model-dir files, fake mv135 fold-{0..4} shared-s84002.safetensors placeholders, and
    pinned upstream stubs (zero real weights or corpus reads).
    """
    model_dir = root / 'model_dir'
    model_dir.mkdir(parents=True, exist_ok=True)
    for fname in mv152.MODERNBERT_LARGE_FILES:
        (model_dir / fname).write_text(f'synthetic-{fname}\n', encoding='utf-8')

    mv135_dir = root / 'mv135'
    for k in range(mv152.N_FOLDS):
        ckpt = mv135_dir / f'fold-{k}' / f'fold-{k}' / 'shared-s84002.safetensors'
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_text(f'synthetic-d161-fold-{k}-s84002\n', encoding='utf-8')

    # 5 Discovery docs across 5 folds (1 doc per fold, 2 multi-paragraph sections each)
    disc_sec_rows: list[dict] = []
    disc_tbl_rows: list[dict] = []
    for f in range(5):
        doc_id = f'disc_doc_{f}'
        for s_idx in range(2):
            sec_id = f'sec_{s_idx}'
            p0 = [f'Disc {doc_id} {sec_id} P0 S0.', f'Disc {doc_id} {sec_id} P0 S1.']
            p1 = [f'Disc {doc_id} {sec_id} P1 S0.', f'Disc {doc_id} {sec_id} P1 S1.']
            disc_sec_rows.append({
                'doc': doc_id,
                'section': sec_id,
                'paragraphs': [{'frame': p0}, {'frame': p1}],
            })
            for sent_i in range(4):
                disc_tbl_rows.append({
                    'doc': doc_id,
                    'section': sec_id,
                    'sentence': sent_i,
                    'fold': f,
                    'role': {'A': 'report_finding_or_observation', 'B': 'report_finding_or_observation'},
                })

    mv84_sections = root / 'mv84' / 'sections_compat.jsonl'
    table_discovery = root / 'mv134' / 'table-discovery.jsonl'
    _write_jsonl(mv84_sections, disc_sec_rows)
    _write_jsonl(table_discovery, disc_tbl_rows)

    # Synthetic BGE-M3 NPZ files (tiny 4-dim arrays; Step 1 only hashes raw bytes)
    rng = np.random.default_rng(42)
    mv92_vectors = root / 'mv92' / 'vectors.npz'
    mv92_vectors.parent.mkdir(parents=True, exist_ok=True)
    np.savez(mv92_vectors, bge_m3_indep=rng.normal(size=(len(disc_tbl_rows), 4)).astype(np.float32))

    # 4 Public OOD-01 docs, 1 multi-paragraph section each (4 perturbed + 4 clean)
    pub_sec_rows: list[dict] = []
    pub_tbl_rows: list[dict] = []
    mv146_main: list[dict] = []

    for d_i in range(4):
        doc_id = 'disc_doc_0' if (overlap_disc_pub and d_i == 0) else f'pub_doc_{d_i}'
        sec_id = 'sec_0'
        p0 = [f'Pub {doc_id} P0 S0.', f'Pub {doc_id} P0 S1.', f'Pub {doc_id} P0 S2.']
        p1 = [f'Pub {doc_id} P1 S0.', f'Pub {doc_id} P1 S1.', f'Pub {doc_id} P1 S2.']
        pub_sec_rows.append({
            'doc': doc_id,
            'section': sec_id,
            'heading': f'Heading {d_i}',
            'source': 'arxiv',
            'paragraphs': [{'frame': p0}, {'frame': p1}],
        })
        for sent_i in range(6):
            pub_tbl_rows.append({
                'doc': doc_id,
                'section': sec_id,
                'sentence': sent_i,
                'source': 'arxiv',
                'role': {'A': 'report_finding_or_observation', 'B': 'report_finding_or_observation'},
            })
        # Perturbed relocation: move P0[1] (orig_sent_idx=1) into P1 at insert_slot=1
        mv146_main.append({
            'kind': 'perturbed',
            'doc': doc_id,
            'section': sec_id,
            'orig_p_src': 0,
            'src_local_idx': 1,
            'orig_p_dest': 1,
            'insert_slot': 1,
            'orig_sent_idx': 1,
            'planted_display_sid': 'S4',
            'planted_current_pid': 'P2',
            'true_home_pid': 'P1',
            'slot_bucket': ('start', 'middle', 'end', 'middle')[d_i],
        })
        mv146_main.append({
            'kind': 'clean',
            'doc': doc_id,
            'section': sec_id,
            'slot_bucket': None,
        })

    ood_sections = root / 'ood01' / 'sections.jsonl'
    table_public = root / 'mv134' / 'table-public.jsonl'
    _write_jsonl(ood_sections, pub_sec_rows)
    _write_jsonl(table_public, pub_tbl_rows)

    mv141_predictions = root / 'mv141' / 'predictions.npz'
    mv141_predictions.parent.mkdir(parents=True, exist_ok=True)
    n_pub_rows = len(pub_tbl_rows)
    role_raw = rng.uniform(0.1, 1.0, size=(n_pub_rows, 9))
    role_probs = (role_raw / role_raw.sum(axis=1, keepdims=True)).astype(np.float32)
    npz141_dict: dict[str, np.ndarray] = {'role': role_probs}
    for m in mv152.mv147.MARKS:
        p1_col = rng.uniform(0.05, 0.95, size=(n_pub_rows, 1))
        npz141_dict[m] = np.concatenate([1.0 - p1_col, p1_col], axis=1).astype(np.float32)
    np.savez(mv141_predictions, **npz141_dict)
    mv141_score_meta = root / 'mv141' / 'score_meta.json'
    _write_json(mv141_score_meta, {'row': 'MV-141', 'n_rows': n_pub_rows})

    ood_bge_vectors = root / 'ood_rd04' / 'ood_bge_vectors.npz'
    ood_bge_vectors.parent.mkdir(parents=True, exist_ok=True)
    pub_sids = []
    for r in pub_sec_rows:
        for p_idx, p in enumerate(r['paragraphs']):
            for in_p_idx in range(len(p['frame'])):
                pub_sids.append(f"{r['doc']}::{r['section']}::p{p_idx}::s{in_p_idx}")
    np.savez(
        ood_bge_vectors,
        sent_ids=np.asarray(pub_sids),
        vectors=rng.normal(size=(len(pub_sids), 4)).astype(np.float32),
    )

    mv146_freeze = root / 'mv146' / 'freeze.json'
    _write_json(mv146_freeze, {'row': 'MV-146', 'main_items': mv146_main})

    mv148_freeze = root / 'mv148' / 'freeze.json'
    _write_json(mv148_freeze, {'row': 'MV-148', 'gate': 'd182_mv148_local_coherence_proposer'})
    frozen_fit = {
        'mean': [0.0] * 10,
        'std': [1.0] * 10,
        'b': 0.0,
        'w': [0.25, -0.15, 0.10, 0.05, -0.20, 0.30, -0.10, 0.15, -0.05, 0.20],
    }
    mv148_results = root / 'mv148' / 'results.json'
    _write_json(mv148_results, {
        'row': 'MV-148',
        'gate': 'd182_mv148_local_coherence_proposer',
        'splits': {
            'public_ood': {
                'frozen_transfer_fits': {
                    'fast_local_coherence_logistic': frozen_fit,
                },
            },
        },
    })

    # Build schema-exact mv149/freeze.json main_items (NO 'fast_score' key!) matching
    # mv149.select_top4_fast_candidates on the synthetic Public OOD-01 feature records.
    mv149_freeze = root / 'mv149' / 'freeze.json'
    mv149_results = root / 'mv149' / 'results.json'
    mv149_qwen_reads_path = root / 'mv149' / 'qwen_reads.jsonl'
    test_half_doc = 'pub_doc_0' if overlap_test_half else 'locked_test_0'
    mv33_doc = 'disc_doc_0' if overlap_mv33 else 'locked_mv33_0'
    mv40_freeze = root / 'mv40' / 'freeze.json'
    _write_json(mv40_freeze, {
        'test': {'order': [{'section': [test_half_doc, 's0']}]},
        'discovery': {'order': [{'section': ['disc_doc_0', 'sec_0']}]},
    })
    mv33_freeze = root / 'mv33' / 'freeze.json'
    _write_json(mv33_freeze, {'sections': [{'key': [mv33_doc, 's0']}]})

    at = mv152.At(
        out=root / 'out_mv152',
        model_dir=model_dir,
        mv135_dir=mv135_dir,
        mv84_sections=mv84_sections,
        table_discovery=table_discovery,
        mv92_vectors=mv92_vectors,
        ood_sections=ood_sections,
        table_public=table_public,
        mv141_predictions=mv141_predictions,
        mv141_score_meta=mv141_score_meta,
        ood_bge_vectors=ood_bge_vectors,
        mv146_freeze=mv146_freeze,
        mv148_freeze=mv148_freeze,
        mv148_results=mv148_results,
        mv149_freeze=mv149_freeze,
        mv149_results=mv149_results,
        mv149_qwen_reads=mv149_qwen_reads_path,
        mv40_freeze=mv40_freeze,
        mv33_freeze=mv33_freeze,
        expected_sha256=None,
    )
    _rebuild_synthetic_mv149_artifacts(at)
    return at


def _rebuild_synthetic_mv149_artifacts(at: mv152.At) -> None:
    """Populate schema-exact synthetic mv149/freeze.json (no fast_score key), qwen_reads.jsonl, and results.json."""
    pub_secs = mv152.mv146._load_public_sections(at.ood_sections)
    mv146_frz = mv152.mtm._load_json(at.mv146_freeze, 'mv146/freeze.json')
    frozen_fit = mv152.mv149._load_mv148_frozen_transfer_fit(at.mv148_results)
    pub_records = mv152.mv147._load_public_feature_records(mv152._to_mv147_at_for_loading(at))
    eligible_sections, _ = mv152.mv145._build_aligned_eligible(pub_records)
    elig_by_key = {(str(k[0]), str(k[1])): p for k, p in eligible_sections}

    pert_items = [it for it in mv146_frz['main_items'] if it.get('kind') == 'perturbed']
    pert_items.sort(key=lambda it: (str(it['doc']), str(it['section'])))

    mv149_main: list[dict] = []
    mv149_qwen_reads: list[dict] = []
    qwen_tp = 0
    for sec_idx, it in enumerate(pert_items):
        doc_id = str(it['doc'])
        sec_id = str(it['section'])
        sec_obj = pub_secs[(doc_id, sec_id)]
        full_paras = sec_obj['paragraphs']
        paras_elig = elig_by_key[(doc_id, sec_id)]
        p_src = int(it['orig_p_src'])
        src_local_idx = int(it['src_local_idx'])
        p_dest = int(it['orig_p_dest'])
        insert_slot = int(it['insert_slot'])
        orig_sent_idx = int(it['orig_sent_idx'])
        slot_bucket = str(it['slot_bucket'])

        for is_p, kind_tag, reloc in (
            (False, 'c', None),
            (True, 'p', (p_src, src_local_idx, p_dest, insert_slot)),
        ):
            disp_paras, idx_map = mv152.mv147._display_index_map(full_paras, relocation=reloc)
            rendered = mv152.mv146.render_section_display(disp_paras)
            if not is_p:
                elig_by_pid: dict[int, list[dict]] = {}
                for p_id, recs in paras_elig.items():
                    elig_by_pid[p_id] = sorted(
                        ({**r, **idx_map[int(r['sentence'])], 'is_intruder': 0} for r in recs),
                        key=lambda r: int(r['display_sent_idx']),
                    )
            else:
                elig_by_pid = {p_id: [] for p_id in sorted(paras_elig)}
                moved = None
                for p_id, recs in paras_elig.items():
                    for r in recs:
                        enriched = {**r, **idx_map[int(r['sentence'])], 'is_intruder': 0}
                        if p_id == p_src and int(r['sentence']) == orig_sent_idx:
                            moved = enriched
                        else:
                            elig_by_pid[p_id].append(enriched)
                assert moved is not None
                elig_by_pid[p_dest].append(moved)
                for p_id in elig_by_pid:
                    elig_by_pid[p_id].sort(key=lambda r: int(r['display_sent_idx']))

            top4 = mv152.mv149.select_top4_fast_candidates(elig_by_pid, frozen_fit, top_k=mv152.TOP_K)
            sec_item_id = f'sec-{kind_tag}-{sec_idx:03d}'
            planted_sid = str(it['planted_display_sid']) if is_p else None
            hit_this_sec = False
            for cand in top4:
                rank = int(cand['fast_rank'])
                sid = str(cand['display_sid'])
                item_id = f'main-{kind_tag}-{sec_idx:03d}-r{rank}'
                # Exact real mv149/freeze.json main_items schema: NO 'fast_score' key!
                mv149_main.append({
                    'item_id': item_id,
                    'section_item_id': sec_item_id,
                    'doc_id': doc_id,
                    'section': sec_id,
                    'heading': sec_obj['heading'],
                    'source': sec_obj['source'],
                    'is_perturbed': is_p,
                    'fast_rank': rank,
                    'display_text': rendered['display_text'],
                    'valid_pids': sorted(rendered['valid_pids']),
                    'candidate_display_sid': sid,
                    'candidate_current_pid': str(cand['display_pid']),
                    'candidate_sentence_text': rendered['sentences_by_sid'][sid],
                    'planted_display_sid': planted_sid,
                    'true_home_pid': str(it['true_home_pid']) if is_p else None,
                    'slot_bucket': slot_bucket if is_p else None,
                })
                is_qwen_hit = is_p and sec_idx == 0 and sid == planted_sid
                if is_qwen_hit:
                    hit_this_sec = True
                q_score = 8 if is_qwen_hit else 2
                mv149_qwen_reads.append({
                    'type': 'record',
                    'item_id': item_id,
                    'model': mv152.d173.MODELS['qwen'],
                    'status': 'ok',
                    'seconds': 1.5,
                    'parsed': {
                        'misplacement_score': q_score,
                        'target_paragraph': 'P1' if q_score >= 6 else None,
                        'reason': 'synthetic',
                    },
                })
            if hit_this_sec:
                qwen_tp += 1

    _write_json(at.mv149_freeze, {
        'row': 'MV-149',
        'gate': 'd183_mv149_graded_two_layer_verify',
        'main_items': mv149_main,
    })
    _write_json(at.mv149_results, {
        'row': 'MV-149',
        'gate': 'd183_mv149_graded_two_layer_verify',
        'arms': {
            'qwen_top4_argmax_fixed_ge6': {
                'counts': {'tp': qwen_tp},
                'r_exact': {'figure': qwen_tp / len(pert_items) if pert_items else 0.0},
            },
        },
    })
    _write_jsonl(at.mv149_qwen_reads, mv149_qwen_reads)


class TestMV152ComparativeFormattingAndBackbone(unittest.TestCase):
    def test_select_best_alt_paragraph_and_tie_break(self) -> None:
        u_s = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        para_embs = {
            0: [np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])],
            1: [np.array([0.8, 0.6, 0.0])],
            2: [np.array([0.8, 0.6, 0.0])],  # exact tie with para 1
            3: [np.array([0.0, 0.0, 1.0])],
        }
        q_star = mv152.select_best_alt_paragraph(u_s, para_embs, own_pid=0)
        self.assertEqual(q_star, 1)  # lowest paragraph index breaks ties

        # Single-paragraph section refused
        with self.assertRaises(SystemExit):
            mv152.select_best_alt_paragraph(u_s, {0: [u_s]}, own_pid=0)

    def test_format_comparative_input_replaces_target_with_slot(self) -> None:
        own_para = ['Alpha sentence.', 'Beta candidate.', 'Gamma sentence.']
        alt_para = ['Delta alt.', 'Epsilon alt.']
        formatted = mv152.format_comparative_input('Beta candidate.', own_para, 1, alt_para)
        self.assertEqual(
            formatted,
            '[TARGET] Beta candidate. [/TARGET] '
            '[OWN] Alpha sentence. [SLOT] Gamma sentence. [/OWN] '
            '[ALT] Delta alt. Epsilon alt. [/ALT]',
        )
        with self.assertRaises(SystemExit):
            mv152.format_comparative_input('X', own_para, 5, alt_para)
        with self.assertRaises(SystemExit):
            mv152.format_comparative_input('X', own_para, 0, [])

    def test_extract_d161_backbone_state_dict_synthetic(self) -> None:
        expected_keys = {'embeddings.weight', 'layers.0.weight', 'final_norm.weight'}
        raw_state = {
            'encoder.embeddings.weight': np.zeros((2, 2)),
            'encoder.layers.0.weight': np.ones((2, 2)),
            'encoder.final_norm.weight': np.ones((2,)),
            'heads.role.weight': np.zeros((6, 2)),
            'heads.role.bias': np.zeros((6,)),
            'heads.hedged.weight': np.zeros((2, 2)),
        }
        enc_state, ignored_heads = mv152.extract_d161_backbone_state_dict(raw_state, expected_keys)
        self.assertEqual(set(enc_state.keys()), expected_keys)
        self.assertEqual(ignored_heads, ['heads.hedged.weight', 'heads.role.bias', 'heads.role.weight'])

        # Missing backbone key fails closed
        bad_missing = {k: v for k, v in raw_state.items() if k != 'encoder.final_norm.weight'}
        with self.assertRaises(SystemExit):
            mv152.extract_d161_backbone_state_dict(bad_missing, expected_keys)

        # Unexpected non-encoder/non-head key fails closed
        bad_extra = {**raw_state, 'rogue.param': np.zeros((1,))}
        with self.assertRaises(SystemExit):
            mv152.extract_d161_backbone_state_dict(bad_extra, expected_keys)


class TestMV152DynamicPairsAndLoss(unittest.TestCase):
    def _synthetic_sections(self) -> list[dict]:
        rng = np.random.default_rng(7)
        secs: list[dict] = []
        for f in range(5):
            paras = []
            embs = []
            for p_i in range(2):
                p_sents = [f'F{f} P{p_i} S{s_i}.' for s_i in range(4)]
                p_embs = [rng.normal(size=(4,)).astype(np.float64) for _ in range(4)]
                paras.append(p_sents)
                embs.append(p_embs)
            secs.append({
                'doc': f'doc_{f}',
                'section': 'sec_0',
                'fold': f,
                'paragraphs': paras,
                'embeddings': embs,
            })
        return secs

    def test_dynamic_epoch_views_fold_isolation_and_counts(self) -> None:
        secs = self._synthetic_sections()
        views_e0 = mv152.generate_epoch_training_views(secs, val_fold=2, epoch=0, seed=152010)
        views_e1 = mv152.generate_epoch_training_views(secs, val_fold=2, epoch=1, seed=152010)

        # Strict fold isolation: val_fold=2 doc_2 never appears
        self.assertNotIn('doc_2', {v['doc'] for v in views_e0})
        self.assertEqual({v['doc'] for v in views_e0}, {'doc_0', 'doc_1', 'doc_3', 'doc_4'})

        # Per training section: 4 perturbed views (1 pos + 3 hard negs) + 1 clean view (4 hard negs)
        pert_views = [v for v in views_e0 if v['is_perturbed']]
        clean_views = [v for v in views_e0 if not v['is_perturbed']]
        self.assertEqual(len(pert_views), 4 * 4)
        self.assertEqual(len(clean_views), 4 * 1)
        for pv in pert_views:
            self.assertEqual(len(pv['examples']), 4)
            self.assertEqual(sum(ex['label'] for ex in pv['examples']), 1)
            for ex in pv['examples']:
                self.assertIn('[TARGET]', ex['text'])
                self.assertIn('[OWN]', ex['text'])
                self.assertIn('[ALT]', ex['text'])
                self.assertIn('[SLOT]', ex['text'])
        for cv in clean_views:
            self.assertEqual(len(cv['examples']), 4)
            self.assertEqual(sum(ex['label'] for ex in cv['examples']), 0)

        # Different epochs produce different dynamic draws
        t0 = [v['examples'][0]['text'] for v in pert_views]
        t1 = [v['examples'][0]['text'] for v in views_e1 if v['is_perturbed']]
        self.assertNotEqual(t0, t1)

    def test_bce_and_pairwise_margin_loss_math(self) -> None:
        # 1 perturbed view (group 0: pos logit=2.0, 3 neg logits=[1.5, 0.5, -1.0]) + 1 clean view (group 1: 4 negs)
        logits = np.array([2.0, 1.5, 0.5, -1.0, -0.5, -1.0, -2.0, -3.0], dtype=np.float64)
        labels = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        group_ids = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)

        total, bce, margin = mv152.compute_bce_and_margin_loss_numpy(
            logits, labels, group_ids, margin=1.0, margin_weight=0.5,
        )
        # Expected pairwise margins for group 0:
        # max(0, 1 - (2.0 - 1.5)) = 0.5
        # max(0, 1 - (2.0 - 0.5)) = 0.0
        # max(0, 1 - (2.0 - (-1.0))) = 0.0
        # mean = 0.5 / 3
        self.assertAlmostEqual(margin, 0.5 / 3.0, places=12)
        self.assertAlmostEqual(total, bce + 0.5 * margin, places=12)

        # Clean-only batch has zero margin loss
        _, bce_c, margin_c = mv152.compute_bce_and_margin_loss_numpy(
            logits[4:], labels[4:], group_ids[4:], margin=1.0, margin_weight=0.5,
        )
        self.assertEqual(margin_c, 0.0)
        self.assertGreater(bce_c, 0.0)


class TestMV152FusionCalibrationBootstrapAndVerdicts(unittest.TestCase):
    def test_within_section_gap_and_oof_fusion_calibration(self) -> None:
        gaps = mv152.compute_within_section_gaps({'S1': 2.0, 'S2': 1.2, 'S3': -0.5, 'S4': 0.1})
        self.assertAlmostEqual(gaps['S1'], 0.8, places=12)
        self.assertAlmostEqual(gaps['S2'], -0.8, places=12)
        self.assertAlmostEqual(gaps['S3'], -2.5, places=12)
        self.assertAlmostEqual(gaps['S4'], -1.9, places=12)

        # Build 5-fold synthetic Discovery OOF top-4 sections where planted intruder has higher comp_logit & mv148_fast_logit
        disc_secs: list[dict] = []
        oof_comp: dict[str, dict[str, float]] = {}
        oof_fast: dict[str, dict[str, float]] = {}
        for f in range(5):
            doc = f'disc_{f}'
            # Clean section
            cid = f'dc-{f}'
            disc_secs.append({
                'section_item_id': cid, 'doc_id': doc, 'fold': f,
                'is_perturbed': False, 'planted_display_sid': None,
                'top4_sids': ['S1', 'S2', 'S3', 'S4'],
            })
            oof_comp[cid] = {'S1': -1.0, 'S2': -1.2, 'S3': -1.5, 'S4': -2.0}
            oof_fast[cid] = {'S1': -0.8, 'S2': -1.0, 'S3': -1.1, 'S4': -1.4}

            # Perturbed section
            pid = f'dp-{f}'
            disc_secs.append({
                'section_item_id': pid, 'doc_id': doc, 'fold': f,
                'is_perturbed': True, 'planted_display_sid': 'S2',
                'top4_sids': ['S1', 'S2', 'S3', 'S4'],
            })
            oof_comp[pid] = {'S1': -0.5, 'S2': 2.5, 'S3': -1.0, 'S4': -1.5}
            oof_fast[pid] = {'S1': -0.3, 'S2': 1.8, 'S3': -0.7, 'S4': -1.0}

        oof_hybrid, full_fit = mv152.fit_oof_and_full_3feature_combiner(disc_secs, oof_comp, oof_fast)
        self.assertEqual(set(oof_hybrid.keys()), set(oof_comp.keys()))
        self.assertEqual(len(full_fit['w']), 3)
        self.assertIn(full_fit['c'], mv152.C_GRID)

        cal_hyb = mv152.calibrate_tau_oof(disc_secs, oof_hybrid, n_docs=5)
        self.assertFalse(cal_hyb['used_fallback'])
        self.assertEqual(cal_hyb['oof_r_exact'], 1.0)
        self.assertEqual(cal_hyb['oof_p_op'], 1.0)
        self.assertEqual(cal_hyb['oof_ff_clean_per_doc'], 0.0)

        # Fallback path when no threshold clears P_op >= 0.70
        bad_scores = {
            s['section_item_id']: {'S1': 0.9, 'S2': 0.1, 'S3': 0.1, 'S4': 0.1}
            for s in disc_secs
        }
        cal_fb = mv152.calibrate_tau_oof(disc_secs, bad_scores, n_docs=5)
        self.assertTrue(cal_fb['used_fallback'])
        self.assertLessEqual(cal_fb['oof_ff_clean_per_doc'], mv152.G05_MAX_FF_CLEAN_PER_DOC)

    def test_evaluate_ood_arm_paired_deltas(self) -> None:
        all_docs = [f'pub_{i}' for i in range(4)]
        secs: list[dict] = []
        arm_scores: dict[str, dict[str, float]] = {}
        mv148_scores: dict[str, dict[str, float]] = {}
        for i, d in enumerate(all_docs):
            cid = f'c-{i}'
            pid = f'p-{i}'
            secs.append({
                'section_item_id': cid, 'doc_id': d, 'is_perturbed': False,
                'planted_display_sid': None, 'slot_bucket': None,
                'top4_sids': ['S1', 'S2', 'S3', 'S4'],
            })
            secs.append({
                'section_item_id': pid, 'doc_id': d, 'is_perturbed': True,
                'planted_display_sid': 'S2', 'slot_bucket': ('start', 'middle', 'end', 'middle')[i],
                'top4_sids': ['S1', 'S2', 'S3', 'S4'],
            })
            arm_scores[cid] = {'S1': 0.1, 'S2': 0.05, 'S3': 0.02, 'S4': 0.01}
            arm_scores[pid] = {'S1': 0.1, 'S2': 0.9, 'S3': 0.05, 'S4': 0.01}
            mv148_scores[pid] = {'S1': 0.6, 'S2': 0.5, 'S3': 0.4, 'S4': 0.3}

        mv149_tp_doc = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        res = mv152.evaluate_ood_arm(
            secs,
            arm_scores,
            tau_oof=0.5,
            all_docs=all_docs,
            bootstrap_draws=200,
            bootstrap_seed=152100,
            mv149_tp_doc=mv149_tp_doc,
            mv148_scores=mv148_scores,
        )
        self.assertEqual(res['counts']['tp'], 4)
        self.assertEqual(res['counts']['fp_clean'], 0)
        self.assertEqual(res['r_exact']['figure'], 1.0)
        self.assertEqual(res['p_op']['figure'], 1.0)
        self.assertAlmostEqual(res['delta_r_exact_vs_mv149_qwen_top4_argmax_fixed_ge6']['figure'], 0.75)
        self.assertGreater(res['delta_pr_auc_vs_mv148_local_coherence_full']['figure'], 0.0)

    def test_evaluate_ood_arm_delta_pr_auc_includes_clean_and_perturbed_candidates(self) -> None:
        all_docs = [f'pub_{i}' for i in range(4)]
        secs: list[dict] = []
        arm_scores: dict[str, dict[str, float]] = {}
        mv148_scores: dict[str, dict[str, float]] = {}
        for i, d in enumerate(all_docs):
            cid = f'c-{i}'
            pid = f'p-{i}'
            secs.append({
                'section_item_id': cid, 'doc_id': d, 'is_perturbed': False,
                'planted_display_sid': None, 'slot_bucket': None,
                'top4_sids': ['S1', 'S2', 'S3', 'S4'],
            })
            secs.append({
                'section_item_id': pid, 'doc_id': d, 'is_perturbed': True,
                'planted_display_sid': 'S2', 'slot_bucket': ('start', 'middle', 'end', 'middle')[i],
                'top4_sids': ['S1', 'S2', 'S3', 'S4'],
            })
            # Perturbed sections have identical scores for arm and mv148 (perturbed-only delta = 0.0)
            arm_scores[pid] = {'S1': 0.2, 'S2': 0.8, 'S3': 0.1, 'S4': 0.05}
            mv148_scores[pid] = {'S1': 0.2, 'S2': 0.8, 'S3': 0.1, 'S4': 0.05}
            # Clean sections (all y=0): mv148 fires high false-positive scores while arm stays low
            arm_scores[cid] = {'S1': 0.05, 'S2': 0.04, 'S3': 0.03, 'S4': 0.02}
            mv148_scores[cid] = {'S1': 0.99, 'S2': 0.98, 'S3': 0.97, 'S4': 0.96}

        res = mv152.evaluate_ood_arm(
            secs,
            arm_scores,
            tau_oof=0.5,
            all_docs=all_docs,
            bootstrap_draws=200,
            bootstrap_seed=152100,
            mv149_tp_doc=None,
            mv148_scores=mv148_scores,
        )
        # Verify exact PR-AUC delta across ALL 16 perturbed + 16 clean = 32 candidates (clean y=0)
        all_arm: list[float] = []
        all_m: list[float] = []
        all_y: list[int] = []
        for s in secs:
            sid = s['section_item_id']
            planted = s['planted_display_sid'] if s['is_perturbed'] else None
            for cand_sid in s['top4_sids']:
                all_arm.append(arm_scores[sid][cand_sid])
                all_m.append(mv148_scores[sid][cand_sid])
                all_y.append(1 if (planted is not None and cand_sid == planted) else 0)
        expected_delta = (
            mv152.g05.compute_pr_auc(np.asarray(all_arm), np.asarray(all_y, dtype=np.int8))
            - mv152.g05.compute_pr_auc(np.asarray(all_m), np.asarray(all_y, dtype=np.int8))
        )
        self.assertGreater(expected_delta, 0.0)
        self.assertAlmostEqual(
            res['delta_pr_auc_vs_mv148_local_coherence_full']['figure'],
            expected_delta,
            places=12,
        )

    def test_verdict_boundaries_in_order(self) -> None:
        base_fail = {
            'p_op': 0.50, 'r_exact': 0.20, 'ff_clean_per_doc': 0.5,
            'delta_r_exact_ci_lo': -0.10, 'ensemble_5fold_sum_ms_per_doc': 1200.0,
        }
        # 1. Clears G-05 bar (takes priority even if latency >= 5000)
        v1 = mv152.evaluate_verdicts({
            'comp_xenc_top4_argmax_tau_oof': {
                'p_op': 0.70, 'r_exact': 0.50, 'ff_clean_per_doc': 1.0,
                'delta_r_exact_ci_lo': -0.05, 'ensemble_5fold_sum_ms_per_doc': 6000.0,
            },
            'comp_xenc_mv148_hybrid_top4_argmax_tau_oof': base_fail,
        })
        self.assertEqual(v1['comp_xenc_operational_verdict'], 'comp_xenc_clears_g05_bar')

        # 2a. Fast replaces/beats MV-149 via branch A (R>=0.30, ci_lo>=-0.03, latency<5000)
        v2a = mv152.evaluate_verdicts({
            'comp_xenc_top4_argmax_tau_oof': base_fail,
            'comp_xenc_mv148_hybrid_top4_argmax_tau_oof': {
                'p_op': 0.70, 'r_exact': 0.30, 'ff_clean_per_doc': 1.0,
                'delta_r_exact_ci_lo': -0.03, 'ensemble_5fold_sum_ms_per_doc': 4999.9,
            },
        })
        self.assertEqual(v2a['comp_xenc_operational_verdict'], 'comp_xenc_fast_replaces_or_beats_mv149')

        # 2b. Fast replaces/beats MV-149 via branch B (R>=0.35, ci_lo>0.0, latency<5000)
        v2b = mv152.evaluate_verdicts({
            'comp_xenc_top4_argmax_tau_oof': {
                'p_op': 0.75, 'r_exact': 0.35, 'ff_clean_per_doc': 0.5,
                'delta_r_exact_ci_lo': 0.001, 'ensemble_5fold_sum_ms_per_doc': 1500.0,
            },
            'comp_xenc_mv148_hybrid_top4_argmax_tau_oof': base_fail,
        })
        self.assertEqual(v2b['comp_xenc_operational_verdict'], 'comp_xenc_fast_replaces_or_beats_mv149')

        # Latency >= 5000 fails fast_replaces_or_beats_mv149
        v_slow = mv152.evaluate_verdicts({
            'comp_xenc_top4_argmax_tau_oof': {
                'p_op': 0.75, 'r_exact': 0.40, 'ff_clean_per_doc': 0.5,
                'delta_r_exact_ci_lo': 0.05, 'ensemble_5fold_sum_ms_per_doc': 5000.0,
            },
            'comp_xenc_mv148_hybrid_top4_argmax_tau_oof': base_fail,
        })
        self.assertEqual(v_slow['comp_xenc_operational_verdict'], 'comp_xenc_insufficient_close_synthetic_placement')

        # 3. Insufficient / NaN / None fails closed
        v3 = mv152.evaluate_verdicts({
            'comp_xenc_top4_argmax_tau_oof': {
                'p_op': float('nan'), 'r_exact': 0.60, 'ff_clean_per_doc': 0.0,
                'delta_r_exact_ci_lo': 0.2, 'ensemble_5fold_sum_ms_per_doc': 1000.0,
            },
            'comp_xenc_mv148_hybrid_top4_argmax_tau_oof': base_fail,
        })
        self.assertEqual(v3['comp_xenc_operational_verdict'], 'comp_xenc_insufficient_close_synthetic_placement')


class TestMV152BlindFreezeAndIsolation(unittest.TestCase):
    def test_freeze_verify_mutation_extra_file_and_part_staging(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _build_synthetic_workspace(Path(td))
            with mock.patch.dict(os.environ, {'LLAMASWAP_URL': 'http://127.0.0.1:9', 'LLAMASWAP_API_KEY': 'none'}):
                frz = mv152.freeze(at)
                self.assertTrue(frz['ok'])
                self.assertEqual(frz['files'], ['freeze.json'])
                self.assertFalse(frz['step2_run'])
                self.assertEqual(frz['gpu_fits_run'], 0)
                self.assertFalse(frz['model_weights_loaded'])
                self.assertEqual(frz['llm_calls_made'], 0)
                # All 5 mv135 shared-s84002 digests pinned
                for k in range(5):
                    self.assertIn(f'mv135/fold-{k}/shared-s84002.safetensors', frz['upstream_sha256'])

                vf = mv152.verify_freeze(at)
                self.assertTrue(vf['ok'])

                # Extra file in Step 1 fails closed
                extra = at.out / 'stray.txt'
                extra.write_text('oops', encoding='utf-8')
                with self.assertRaises(SystemExit):
                    mv152.verify_freeze(at)
                extra.unlink()

                # Parallel train-fold .part staging directory tolerance in allow_step2
                part_dir = at.out / 'fold-0.part'
                part_dir.mkdir()
                (part_dir / 'oof_preds.json.part').write_text('{}', encoding='utf-8')
                with self.assertRaises(SystemExit):
                    mv152.verify_freeze(at, allow_step2=False)
                self.assertTrue(mv152.verify_freeze(at, allow_step2=True)['ok'])

                # Mutating a pinned mv135 checkpoint fails closed
                ckpt0 = at.mv135_dir / 'fold-0' / 'fold-0' / 'shared-s84002.safetensors'
                ckpt0.write_text('tampered\n', encoding='utf-8')
                with self.assertRaises(SystemExit):
                    mv152.verify_freeze(at, allow_step2=True)

    def test_verify_freeze_tolerates_part_dir_file_not_found_race(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _build_synthetic_workspace(Path(td))
            with mock.patch.dict(os.environ, {'LLAMASWAP_URL': 'http://127.0.0.1:9', 'LLAMASWAP_API_KEY': 'none'}):
                mv152.freeze(at)
                part_dir = at.out / 'fold-0.part'
                part_dir.mkdir()
                orig_iterdir = Path.iterdir

                def _racy_iterdir(self_path: Path):
                    if self_path == part_dir:
                        raise FileNotFoundError(f'simulated rename race: {self_path}')
                    return orig_iterdir(self_path)

                with mock.patch.object(Path, 'iterdir', _racy_iterdir):
                    vf = mv152.verify_freeze(at, allow_step2=True)
                    self.assertTrue(vf['ok'])

    def test_build_discovery_oof_top4_eval_sections_no_text_key_and_fit_on_train(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _build_synthetic_workspace(Path(td))
            rng = np.random.default_rng(123)
            # Build synthetic records matching mv142._load_split_records + mv145._attach_centered_raw
            # (deliberately WITHOUT any 'text' key).
            disc_recs: list[dict] = []
            row_idx = 0
            with Path(at.mv84_sections).open('r', encoding='utf-8') as fh:
                for raw in fh:
                    if not raw.strip():
                        continue
                    obj = json.loads(raw)
                    doc = str(obj['doc'])
                    sec = str(obj['section'])
                    fold = int(doc.split('_')[-1])
                    sent_i = 0
                    total_sents = sum(len(p['frame']) for p in obj['paragraphs'])
                    for p_idx, p in enumerate(obj['paragraphs']):
                        for local_j, _s_text in enumerate(p['frame']):
                            role_vec = np.zeros(6, dtype=np.float64)
                            role_vec[0] = 1.0
                            rec = {
                                'row_idx': row_idx,
                                'doc': doc,
                                'section': sec,
                                'fold': fold,
                                'sentence': sent_i,
                                'para_idx': p_idx,
                                'is_para_start': local_j == 0,
                                'total_frame_sentences': total_sents,
                                'third': 0,
                                'role': 'claim',
                                'role_vec': role_vec,
                                'hard_role_idx': 0,
                                'vectors': {
                                    'bge_centered': rng.normal(size=(4,)).astype(np.float64),
                                    'roles_plus_marks': rng.normal(size=(9,)).astype(np.float64),
                                },
                            }
                            self.assertNotIn('text', rec)
                            disc_recs.append(rec)
                            sent_i += 1
                            row_idx += 1

            with (
                mock.patch.object(mv152.mv145, '_load_all_records', return_value=(disc_recs, [])),
                mock.patch.object(
                    mv152.mv145,
                    '_fit_fast_logistic_on_train',
                    wraps=mv152.mv145._fit_fast_logistic_on_train,
                ) as spy_fit,
            ):
                eval_secs = mv152._build_discovery_oof_top4_eval_sections(at)

            self.assertEqual(spy_fit.call_count, mv152.N_FOLDS)
            self.assertEqual(len(eval_secs), 20)  # 10 clean + 10 perturbed across 5 folds x 2 secs
            clean_secs = [s for s in eval_secs if not s['is_perturbed']]
            pert_secs = [s for s in eval_secs if s['is_perturbed']]
            self.assertEqual(len(clean_secs), 10)
            self.assertEqual(len(pert_secs), 10)
            for s in eval_secs:
                self.assertEqual(len(s['candidates']), 4)
                for c in s['candidates']:
                    self.assertIn('[TARGET]', c['text'])
                    self.assertIn('[OWN]', c['text'])
                    self.assertIn('[ALT]', c['text'])
                    self.assertIn('[SLOT]', c['text'])
                    self.assertIn(f"Disc {s['doc_id']} {s['section']}", c['text'])

    def test_isolation_overlaps_refused(self) -> None:
        for flag in ('overlap_test_half', 'overlap_mv33', 'overlap_disc_pub'):
            with tempfile.TemporaryDirectory() as td:
                at = _build_synthetic_workspace(Path(td), **{flag: True})
                with self.assertRaises(SystemExit):
                    mv152.freeze(at)

    def test_build_public_top4_eval_sections_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _build_synthetic_workspace(Path(td))
            # Verify synthetic mv149/freeze.json uses the exact real schema (no bogus fast_score key)
            mv149_obj = json.loads(at.mv149_freeze.read_text(encoding='utf-8'))
            self.assertEqual(len(mv149_obj['main_items']), 32)
            for it in mv149_obj['main_items']:
                self.assertNotIn('fast_score', it)
                self.assertIn('candidate_current_pid', it)
                self.assertIn('fast_rank', it)

            pub_eval = mv152._build_public_top4_eval_sections(at)
            self.assertEqual(len(pub_eval), 8)  # 4 perturbed + 4 clean
            pert = [s for s in pub_eval if s['is_perturbed']]
            clean = [s for s in pub_eval if not s['is_perturbed']]
            self.assertEqual(len(pert), 4)
            self.assertEqual(len(clean), 4)
            for s in pub_eval:
                self.assertEqual(len(s['candidates']), 4)
                # Fast logits must be finite and monotonically non-increasing by fast_rank
                logits = [c['mv148_fast_logit'] for c in s['candidates']]
                self.assertTrue(all(np.isfinite(v) for v in logits))
                self.assertEqual(logits, sorted(logits, reverse=True))
                for c in s['candidates']:
                    self.assertIn('[TARGET]', c['text'])
                    self.assertIn('[OWN]', c['text'])
                    self.assertIn('[ALT]', c['text'])
                    self.assertIn('[SLOT]', c['text'])

            # Fail-closed parity check: swapping rank 1 and rank 2 in mv149/freeze.json must refuse
            tampered_rank = json.loads(at.mv149_freeze.read_text(encoding='utf-8'))
            sec0_items = [it for it in tampered_rank['main_items'] if it['section_item_id'] == 'sec-p-000']
            sec0_items[0]['candidate_display_sid'], sec0_items[1]['candidate_display_sid'] = (
                sec0_items[1]['candidate_display_sid'],
                sec0_items[0]['candidate_display_sid'],
            )
            _write_json(at.mv149_freeze, tampered_rank)
            with self.assertRaises(SystemExit) as ctx:
                mv152._build_public_top4_eval_sections(at)
            self.assertIn('parity mismatch', str(ctx.exception))

            # Fail-closed parity check: extra stray item in mv149/freeze.json must refuse
            tampered_extra = json.loads(json.dumps(mv149_obj))
            stray = dict(tampered_extra['main_items'][0])
            stray['doc_id'] = 'pub_doc_extra'
            tampered_extra['main_items'].append(stray)
            _write_json(at.mv149_freeze, tampered_extra)
            with self.assertRaises(SystemExit) as ctx2:
                mv152._build_public_top4_eval_sections(at)
            self.assertIn('parity count mismatch', str(ctx2.exception))

    def test_sparse_discovery_loader_and_freeze_parity(self) -> None:
        """Regression for R313/A700 KeyError: sparse table-discovery.jsonl with min(sentence) > 0,
        an emptied middle paragraph, and a section reduced to < 2 paragraphs after filtering.
        """
        with tempfile.TemporaryDirectory() as td:
            at = _build_synthetic_workspace(Path(td))
            # Rewrite disc_doc_0 sections:
            # - sec_0 has 3 raw paras: P0=[0,1,2], P1=[3,4] (all omitted), P2=[5,6] (sent 0 and P1 omitted)
            # - sec_1 has 2 raw paras: P0=[0,1], P1=[2,3] (P1 omitted -> only 1 kept para -> dropped!)
            sec_rows = [json.loads(line) for line in at.mv84_sections.read_text(encoding='utf-8').splitlines() if line]
            new_sec_rows: list[dict] = []
            for r in sec_rows:
                if r['doc'] == 'disc_doc_0' and r['section'] == 'sec_0':
                    new_sec_rows.append({
                        'doc': 'disc_doc_0',
                        'section': 'sec_0',
                        'paragraphs': [
                            {'frame': ['S0_drop.', 'S1_keep.', 'S2_keep.']},
                            {'frame': ['P1_S3_drop.', 'P1_S4_drop.']},
                            {'frame': ['P2_S5_keep.', 'P2_S6_drop.']},
                        ],
                    })
                else:
                    new_sec_rows.append(r)
            _write_jsonl(at.mv84_sections, new_sec_rows)

            tbl_rows = [json.loads(line) for line in at.table_discovery.read_text(encoding='utf-8').splitlines() if line]
            new_tbl_rows: list[dict] = []
            for r in tbl_rows:
                if r['doc'] == 'disc_doc_0' and r['section'] == 'sec_0':
                    continue
                if r['doc'] == 'disc_doc_0' and r['section'] == 'sec_1' and r['sentence'] >= 2:
                    continue  # drop all of P1 in sec_1 so sec_1 has only 1 non-empty paragraph
                new_tbl_rows.append(r)
            # Add sparse rows for disc_doc_0/sec_0 with min(sentence) == 1 (sentences 1, 2, 5 only)
            for si in (1, 2, 5):
                new_tbl_rows.append({
                    'doc': 'disc_doc_0',
                    'section': 'sec_0',
                    'sentence': si,
                    'fold': 0,
                    'role': {'A': 'report_finding_or_observation', 'B': 'report_finding_or_observation'},
                })
            _write_jsonl(at.table_discovery, new_tbl_rows)

            # Distinct vectors per row so 1:1 text/embedding alignment is verifiable
            vecs = np.arange(len(new_tbl_rows) * 4, dtype=np.float32).reshape(len(new_tbl_rows), 4)
            np.savez(at.mv92_vectors, bge_m3_indep=vecs)

            # Step 1 freeze must succeed and reflect the exact filtered multi-para section count (9 instead of 10)
            with mock.patch.dict(os.environ, {'LLAMASWAP_URL': 'http://127.0.0.1:9', 'LLAMASWAP_API_KEY': 'none'}):
                frz = mv152.freeze(at)
            self.assertTrue(frz['ok'])
            self.assertEqual(frz['counts']['discovery_multi_para_sections'], 9)
            self.assertEqual(frz['counts']['discovery_folds_detail']['0']['val_multi_para_sections'], 1)
            self.assertEqual(frz['counts']['discovery_table_oob'], 0)

            # Step 2 loader must succeed with zero KeyError and exact 1:1 text/embedding alignment
            loaded = mv152._load_discovery_sections_with_bge(at)
            self.assertEqual(len(loaded), 9)
            self.assertNotIn(('disc_doc_0', 'sec_1'), {(s['doc'], s['section']) for s in loaded})
            sec0 = next(s for s in loaded if s['doc'] == 'disc_doc_0' and s['section'] == 'sec_0')
            self.assertEqual(sec0['paragraphs'], [['S1_keep.', 'S2_keep.'], ['P2_S5_keep.']])
            self.assertEqual([len(pe) for pe in sec0['embeddings']], [2, 1])

            # Verify centered embedding values match exact table-discovery rows for disc_doc_0
            d0_idxs = [i for i, r in enumerate(new_tbl_rows) if r['doc'] == 'disc_doc_0']
            d0_mean = np.mean(vecs[d0_idxs].astype(np.float64), axis=0)
            key_to_i = {(r['doc'], r['section'], int(r['sentence'])): i for i, r in enumerate(new_tbl_rows)}
            np.testing.assert_allclose(sec0['embeddings'][0][0], vecs[key_to_i[('disc_doc_0', 'sec_0', 1)]] - d0_mean)
            np.testing.assert_allclose(sec0['embeddings'][0][1], vecs[key_to_i[('disc_doc_0', 'sec_0', 2)]] - d0_mean)
            np.testing.assert_allclose(sec0['embeddings'][1][0], vecs[key_to_i[('disc_doc_0', 'sec_0', 5)]] - d0_mean)

            # Dynamic pair generation works cleanly on filtered sparse sections
            views = mv152.generate_epoch_training_views(loaded, val_fold=1, epoch=0)
            self.assertTrue(any(v['doc'] == 'disc_doc_0' and v['section'] == 'sec_0' for v in views))

    def test_sparse_discovery_oof_top4_eval_sections(self) -> None:
        """Verify _build_discovery_oof_top4_eval_sections handles sparse table-discovery.jsonl
        (sentence 0 omitted + an entire raw paragraph absent from table-discovery.jsonl).
        """
        with tempfile.TemporaryDirectory() as td:
            at = _build_synthetic_workspace(Path(td))
            rng = np.random.default_rng(99)
            # Give every Discovery section 3 raw paragraphs: P0 has 3 sents (sent 0 omitted),
            # P1 has 2 sents (entire paragraph omitted from table), P2 has 3 sents (sent 5 omitted).
            new_sec_rows: list[dict] = []
            disc_recs: list[dict] = []
            row_idx = 0
            for f in range(5):
                doc = f'disc_doc_{f}'
                for s_idx in range(2):
                    sec = f'sec_{s_idx}'
                    p0 = [f'D{f}S{s_idx} P0_omitted0.', f'D{f}S{s_idx} P0_kept1.', f'D{f}S{s_idx} P0_kept2.']
                    p1 = [f'D{f}S{s_idx} P1_all_omitted3.', f'D{f}S{s_idx} P1_all_omitted4.']
                    p2 = [f'D{f}S{s_idx} P2_omitted5.', f'D{f}S{s_idx} P2_kept6.', f'D{f}S{s_idx} P2_kept7.']
                    new_sec_rows.append({
                        'doc': doc,
                        'section': sec,
                        'paragraphs': [{'frame': p0}, {'frame': p1}, {'frame': p2}],
                    })
                    kept_specs = [(0, 1, True), (0, 2, False), (2, 6, True), (2, 7, False)]
                    for p_idx, sent_i, is_start in kept_specs:
                        role_vec = np.zeros(6, dtype=np.float64)
                        role_vec[0] = 1.0
                        disc_recs.append({
                            'row_idx': row_idx,
                            'doc': doc,
                            'section': sec,
                            'fold': f,
                            'sentence': sent_i,
                            'para_idx': p_idx,
                            'is_para_start': is_start,
                            'total_frame_sentences': 8,
                            'third': 0,
                            'role': 'claim',
                            'role_vec': role_vec,
                            'hard_role_idx': 0,
                            'vectors': {
                                'bge_centered': rng.normal(size=(4,)).astype(np.float64),
                                'roles_plus_marks': rng.normal(size=(9,)).astype(np.float64),
                            },
                        })
                        row_idx += 1
            _write_jsonl(at.mv84_sections, new_sec_rows)

            with mock.patch.object(mv152.mv145, '_load_all_records', return_value=(disc_recs, [])):
                eval_secs = mv152._build_discovery_oof_top4_eval_sections(at)

            self.assertEqual(len(eval_secs), 20)
            for s in eval_secs:
                self.assertEqual(len(s['candidates']), 4)
                for c in s['candidates']:
                    self.assertIn('[TARGET]', c['text'])
                    self.assertIn('[OWN]', c['text'])
                    self.assertIn('[ALT]', c['text'])
                    self.assertIn('[SLOT]', c['text'])
                    self.assertNotIn('P1_all_omitted', c['text'])

    def test_sparse_public_top4_eval_sections_and_step1_structural_checks(self) -> None:
        """Verify _build_public_top4_eval_sections handles sparse table-public.jsonl (extra raw sentences
        in ood01/sections.jsonl absent from table-public.jsonl, including min(sentence) > 0) and that
        Step 1 verify_inputs fails closed on OOB indices or missing mv149 candidate vectors.
        """
        with tempfile.TemporaryDirectory() as td:
            at = _build_synthetic_workspace(Path(td))
            # Drop sentence 0 (S1 in clean, S1 in perturbed) from table-public.jsonl for pub_doc_0,
            # slice mv141/predictions.npz to match the remaining rows, and rebuild mv149/freeze.json.
            pub_tbl = [json.loads(line) for line in at.table_public.read_text(encoding='utf-8').splitlines() if line]
            keep_mask = [
                not (r['doc'] == 'pub_doc_0' and r['section'] == 'sec_0' and int(r['sentence']) == 0)
                for r in pub_tbl
            ]
            sparse_pub_tbl = [r for r, keep in zip(pub_tbl, keep_mask, strict=True) if keep]
            _write_jsonl(at.table_public, sparse_pub_tbl)

            with np.load(at.mv141_predictions, allow_pickle=False) as z141:
                sliced = {k: z141[k][np.asarray(keep_mask, dtype=bool)] for k in z141.files}
            np.savez(at.mv141_predictions, **sliced)
            _rebuild_synthetic_mv149_artifacts(at)

            # Step 1 freeze passes on sparse table-public.jsonl when all mv149 top-4 candidates are covered
            with mock.patch.dict(os.environ, {'LLAMASWAP_URL': 'http://127.0.0.1:9', 'LLAMASWAP_API_KEY': 'none'}):
                frz = mv152.freeze(at)
            self.assertTrue(frz['ok'])
            self.assertEqual(frz['counts']['public_table_oob'], 0)
            self.assertEqual(frz['counts']['public_ood_mv149_top4_candidates_aligned'], 32)
            # Step 2 command syntax uses separate -c flags
            self.assertIn('-c gpu.3090:1 -c cpu:4', frz['counts'] and mv152._step2_commands(at.out)['train_folds_0_1_2'])
            self.assertIn('-c gpu.3090:1 -c cpu:4', mv152._step2_commands(at.out)['train_folds_3_4'])
            self.assertNotIn('-c "gpu.3090:1 cpu:4"', mv152._step2_commands(at.out)['train_folds_0_1_2'])

            # Step 2 public builder succeeds without KeyError and produces finite fast logits
            pub_eval = mv152._build_public_top4_eval_sections(at)
            self.assertEqual(len(pub_eval), 8)
            for s in pub_eval:
                self.assertEqual(len(s['candidates']), 4)
                for c in s['candidates']:
                    self.assertTrue(np.isfinite(c['mv148_fast_logit']))

            # Fail-closed Step 1 check 1: mv149 candidate missing from table-public.jsonl -> refused
            mv149_obj = json.loads(at.mv149_freeze.read_text(encoding='utf-8'))
            mv149_obj['main_items'][0]['candidate_display_sid'] = 'S1'
            _write_json(at.mv149_freeze, mv149_obj)
            with self.assertRaises(SystemExit):
                mv152._verify_inputs_blind(at)

            # Fail-closed Step 1 check 2: OOB sentence index in table-public.jsonl -> refused
            _write_jsonl(at.table_public, sparse_pub_tbl + [{
                'doc': 'pub_doc_0', 'section': 'sec_0', 'sentence': 999,
                'source': 'arxiv', 'role': {'A': 'report_finding_or_observation', 'B': 'report_finding_or_observation'},
            }])
            with self.assertRaises(SystemExit):
                mv152._verify_inputs_blind(at)

            # Fail-closed Step 1 check 3: OOB sentence index in table-discovery.jsonl -> refused
            disc_tbl = [json.loads(line) for line in at.table_discovery.read_text(encoding='utf-8').splitlines() if line]
            _write_jsonl(at.table_discovery, disc_tbl + [{
                'doc': 'disc_doc_0', 'section': 'sec_0', 'sentence': 999,
                'fold': 0, 'role': {'A': 'report_finding_or_observation', 'B': 'report_finding_or_observation'},
            }])
            with self.assertRaises(SystemExit):
                mv152._verify_inputs_blind(at)

    def test_score_end_to_end_synthetic(self) -> None:
        """Exercise score() end-to-end with synthetic fold-{k}/oof_preds.json + ood_preds.json
        and schema-exact upstream JSONs (zero real data, zero GPU, blocked LLAMASWAP_URL).
        """
        with tempfile.TemporaryDirectory() as td:
            at = _build_synthetic_workspace(Path(td))
            rng = np.random.default_rng(2026)

            # Build synthetic Discovery feature records (zero real data)
            disc_recs: list[dict] = []
            row_idx = 0
            with Path(at.mv84_sections).open('r', encoding='utf-8') as fh:
                for raw in fh:
                    if not raw.strip():
                        continue
                    obj = json.loads(raw)
                    doc = str(obj['doc'])
                    sec = str(obj['section'])
                    fold = int(doc.split('_')[-1])
                    sent_i = 0
                    total_sents = sum(len(p['frame']) for p in obj['paragraphs'])
                    for p_idx, p in enumerate(obj['paragraphs']):
                        for local_j, _s_text in enumerate(p['frame']):
                            role_vec = np.zeros(6, dtype=np.float64)
                            role_vec[0] = 1.0
                            disc_recs.append({
                                'row_idx': row_idx,
                                'doc': doc,
                                'section': sec,
                                'fold': fold,
                                'sentence': sent_i,
                                'para_idx': p_idx,
                                'is_para_start': local_j == 0,
                                'total_frame_sentences': total_sents,
                                'third': 0,
                                'role': 'claim',
                                'role_vec': role_vec,
                                'hard_role_idx': 0,
                                'vectors': {
                                    'bge_centered': rng.normal(size=(4,)).astype(np.float64),
                                    'roles_plus_marks': rng.normal(size=(9,)).astype(np.float64),
                                },
                            })
                            sent_i += 1
                            row_idx += 1

            with (
                mock.patch.dict(os.environ, {'LLAMASWAP_URL': 'http://127.0.0.1:9', 'LLAMASWAP_API_KEY': 'none'}),
                mock.patch.object(mv152.mv145, '_load_all_records', return_value=(disc_recs, [])),
            ):
                frz = mv152.freeze(at)
                frz_sha = frz['freeze_sha256']

                disc_eval = mv152._build_discovery_oof_top4_eval_sections(at)
                pub_eval = mv152._build_public_top4_eval_sections(at)

                for k in range(mv152.N_FOLDS):
                    fdir = at.out / f'fold-{k}'
                    fdir.mkdir(parents=True, exist_ok=True)
                    oof_logits = {}
                    for sec in disc_eval:
                        if int(sec['fold']) != k:
                            continue
                        planted = sec['planted_display_sid']
                        oof_logits[sec['section_item_id']] = {
                            sid: (3.0 if (sec['is_perturbed'] and sid == planted) else -2.0 - 0.1 * i)
                            for i, sid in enumerate(sec['top4_sids'])
                        }
                    ood_logits = {}
                    for sec in pub_eval:
                        planted = sec['planted_display_sid']
                        ood_logits[sec['section_item_id']] = {
                            sid: (
                                3.5 + 0.05 * k
                                if (sec['is_perturbed'] and (sid == planted or i == 0))
                                else -2.0 - 0.1 * i
                            )
                            for i, sid in enumerate(sec['top4_sids'])
                        }
                    _write_json(fdir / 'oof_preds.json', {
                        'row': mv152.ROW,
                        'gate': mv152.GATE,
                        'freeze_sha256': frz_sha,
                        'fold': k,
                        'n_sections': len(oof_logits),
                        'infer_seconds': 0.05,
                        'logits': oof_logits,
                    })
                    _write_json(fdir / 'ood_preds.json', {
                        'row': mv152.ROW,
                        'gate': mv152.GATE,
                        'freeze_sha256': frz_sha,
                        'fold': k,
                        'n_sections': len(ood_logits),
                        'n_docs': 4,
                        'infer_seconds': 0.04,
                        'ms_per_doc': 10.0,
                        'logits': ood_logits,
                    })

                res = mv152.score(at, bootstrap_draws=100)
                self.assertEqual(res['row'], mv152.ROW)
                self.assertEqual(res['freeze_sha256'], frz_sha)
                self.assertTrue((at.out / 'results.json').is_file())
                self.assertIn('comp_xenc_operational_verdict', res['verdicts'])
                self.assertEqual(len(res['hybrid_3feature_full_discovery_fit']['w']), 3)
                for arm_name in mv152.PRIMARY_ARMS:
                    arm = res['arms'][arm_name]
                    self.assertIn('delta_r_exact_vs_mv149_qwen_top4_argmax_fixed_ge6', arm)
                    self.assertIn('delta_pr_auc_vs_mv148_local_coherence_full', arm)
                    self.assertTrue(np.isfinite(arm['r_exact']['figure']))
                    self.assertTrue(np.isfinite(arm['p_op']['figure']))
                self.assertTrue(mv152.verify_freeze(at, allow_step2=True)['ok'])


if __name__ == '__main__':
    unittest.main()
