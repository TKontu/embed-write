"""Tests for MV-114 Step 1: D-112 G-07.3 Fast-Layer MV-84-Init ModernBERT-large Unsupported-Claim &
Evidence-Ablation Detector + Two-Layer Decoupled-Grounding Fusion (100% synthetic offline).
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_g07_fast_unsupported_ablation as mod
from experiments import d112_mv99_funnel_and_decoupled_grounding as mv103
from experiments import move_tagger_multi as mtm


ROLES_9 = [
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'compare_or_contrast',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
    'provide_background_or_context',
    'other',
]


def _write_dummy_upstream(root: Path) -> dict[str, Path]:
    """Create unparseable raw-byte upstream files to verify strict Step-1 blindness."""
    mv84 = root / 'mv84'
    mv94 = root / 'mv94'
    mv103_dir = root / 'mv103'
    mv104_dir = root / 'mv104'
    units_dir = root / 'v3_units'
    model_dir = root / 'modernbert_large'
    for d in (mv84, mv94, mv103_dir, mv104_dir, units_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    for fname in mod.MV84_PINNED_FILES:
        p = mv84 / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f'UNPARSEABLE_RAW_MV84_{fname}'.encode('utf-8'))
    for fname in mod.MV94_PINNED_FILES:
        (mv94 / fname).write_bytes(f'UNPARSEABLE_RAW_MV94_{fname}'.encode('utf-8'))
    for fname in mod.MV103_PINNED_FILES:
        (mv103_dir / fname).write_bytes(f'UNPARSEABLE_RAW_MV103_{fname}'.encode('utf-8'))
    for fname in mod.MV104_PINNED_FILES:
        (mv104_dir / fname).write_bytes(f'UNPARSEABLE_RAW_MV104_{fname}'.encode('utf-8'))
    units_path = units_dir / mod.V3_UNITS_FILENAME
    units_path.write_bytes(b'UNPARSEABLE_RAW_V3_UNITS')
    for fname in mod.MODERNBERT_LARGE_PINNED_FILES:
        (model_dir / fname).write_bytes(f'UNPARSEABLE_RAW_MB_{fname}'.encode('utf-8'))

    return {
        'mv84_dir': mv84,
        'mv94_dir': mv94,
        'mv103_dir': mv103_dir,
        'mv104_dir': mv104_dir,
        'units_path': units_path,
        'model_dir': model_dir,
    }


def _build_synthetic_fixture(
    root: Path,
    *,
    n_docs: int = 10,
    pairs_per_doc: int = 3,
    b2_pairs_per_doc: int = 2,
    b1_per_doc: int = 2,
) -> dict:
    """Build a complete 100% synthetic MV-84 + MV-94 + MV-103 + MV-104 fixture for Step-2 tests."""
    rng = np.random.default_rng(114999)
    mv84 = root / 'mv84'
    mv94 = root / 'mv94'
    mv103_dir = root / 'mv103'
    mv104_dir = root / 'mv104'
    units_dir = root / 'v3_units'
    model_dir = root / 'modernbert_large'
    for d in (mv84, mv94, mv103_dir, mv104_dir, units_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    plan = {'heads': {'role': {'classes': ROLES_9}, 'marks': {}}}
    (mv84 / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')
    np.savez(mv84 / 'predictions.npz', shared__role=np.zeros((1, 1, len(ROLES_9)), dtype=np.float32))
    for f in range(5):
        fdir = mv84 / f'fold-{f}'
        fdir.mkdir(parents=True, exist_ok=True)
        (fdir / f'shared-s{mod.MV84_INIT_SEED}.safetensors').write_bytes(f'SYNTH_CKPT_{f}'.encode('utf-8'))
        (fdir / f'shared-s{mod.MV84_INIT_SEED}.json').write_text(
            json.dumps({'fold': f, 'arm': 'shared', 'seed': mod.MV84_INIT_SEED}),
            encoding='utf-8',
        )

    for fname in mod.MODERNBERT_LARGE_PINNED_FILES:
        (model_dir / fname).write_bytes(f'SYNTH_MB_{fname}'.encode('utf-8'))
    units_path = units_dir / mod.V3_UNITS_FILENAME
    units_path.write_text('{"id": "synth_u0"}\n', encoding='utf-8')

    all_docs = [f'synth_doc_{d:02d}' for d in range(n_docs)]
    fold_of_doc = {d: idx % 5 for idx, d in enumerate(all_docs)}

    table_lines: list[str] = []
    sec_lines: list[str] = []
    queries: list[dict] = []
    b2_items: list[dict] = []
    b1_items: list[dict] = []

    eval_idx = 0
    q_counter = 0
    b2_counter = 0
    b1_counter = 0

    for d_idx, doc in enumerate(all_docs):
        fold = fold_of_doc[doc]
        sec = f'sec_{d_idx:02d}_0'
        paragraphs: list[dict] = []
        local_sent = 0

        # Eligible claim+evidence paragraphs
        for p_idx in range(pairs_per_doc):
            claim_sent = f'Synthetic finding {d_idx}-{p_idx}: alloy conductivity rises sharply under load.'
            supp_sent = f'Measurements across 24 specimens showed a 18.4% increase (Smith 2022, p < 0.01).'
            paragraphs.append({'frame': [claim_sent, supp_sent]})

            rem_ei = eval_idx
            table_lines.append(json.dumps({'doc': doc, 'section': sec, 'sentence': local_sent, 'fold': fold}))
            eval_idx += 1
            local_sent += 1

            pos_ei = eval_idx
            table_lines.append(json.dumps({'doc': doc, 'section': sec, 'sentence': local_sent, 'fold': fold}))
            eval_idx += 1
            local_sent += 1

            in_b2 = p_idx < b2_pairs_per_doc
            queries.append({
                'query_id': f'Q_{q_counter:04d}',
                'query_idx': q_counter,
                'doc': doc,
                'section': sec,
                'para_idx': p_idx,
                'fold': fold,
                'in_mv94_b2_slice': in_b2,
                'query_text': claim_sent,
                'remaining_eval_idxs': [rem_ei],
                'pos_eval_idxs': [pos_ei],
            })
            q_counter += 1

            if in_b2:
                pid = f'B2_{b2_counter:04d}'
                b2_counter += 1
                intact_paras = [[claim_sent, supp_sent]]
                ablated_paras = [[claim_sent]]
                b2_items.append({
                    'item_id': f'{pid}__intact',
                    'pair_id': pid,
                    'subtask': 'B2',
                    'condition': 'intact',
                    'doc': doc,
                    'section': sec,
                    'target_para_idx': 0,
                    'orig_para_idx': p_idx,
                    'paragraphs': intact_paras,
                })
                b2_items.append({
                    'item_id': f'{pid}__ablated',
                    'pair_id': pid,
                    'subtask': 'B2',
                    'condition': 'ablated',
                    'doc': doc,
                    'section': sec,
                    'target_para_idx': 0,
                    'orig_para_idx': p_idx,
                    'paragraphs': ablated_paras,
                })

        # Unperturbed B1 paragraphs
        for b_idx in range(b1_per_doc):
            p_idx = pairs_per_doc + b_idx
            b1_sent = f'Synthetic unperturbed claim {d_idx}-{b_idx}: the mechanism drives rapid convergence.'
            paragraphs.append({'frame': [b1_sent]})
            table_lines.append(json.dumps({'doc': doc, 'section': sec, 'sentence': local_sent, 'fold': fold}))
            eval_idx += 1
            local_sent += 1

            b1_items.append({
                'item_id': f'B1_{b1_counter:04d}',
                'subtask': 'B1',
                'condition': 'unperturbed_c5_high_conf',
                'doc': doc,
                'section': sec,
                'target_para_idx': 0,
                'orig_para_idx': p_idx,
                'paragraphs': [[b1_sent]],
            })
            b1_counter += 1

        sec_lines.append(json.dumps({'doc': doc, 'section': sec, 'paragraphs': paragraphs}))

    # Fix target_para_idx on b2_items and b1_items to match MV-94 convention where paragraphs is section paragraphs
    # Wait: in MV-94, target_para_idx indexes into item['paragraphs'] AND equals para_idx in the section!
    # Let's build full section paragraphs for each item so target_para_idx == para_idx seamlessly!
    sec_paras_by_doc = {
        json.loads(line)['doc']: [p['frame'] for p in json.loads(line)['paragraphs']]
        for line in sec_lines
    }
    for it in b2_items:
        p_idx = int(it.pop('orig_para_idx'))
        full_paras = [list(p) for p in sec_paras_by_doc[it['doc']]]
        if it['condition'] == 'ablated':
            full_paras[p_idx] = [full_paras[p_idx][0]]
        it['target_para_idx'] = p_idx
        it['paragraphs'] = full_paras
    for it in b1_items:
        p_idx = int(it.pop('orig_para_idx'))
        it['target_para_idx'] = p_idx
        it['paragraphs'] = [list(p) for p in sec_paras_by_doc[it['doc']]]

    (mv84 / 'table_compat.jsonl').write_text('\n'.join(table_lines) + '\n', encoding='utf-8')
    (mv84 / 'sections_compat.jsonl').write_text('\n'.join(sec_lines) + '\n', encoding='utf-8')

    funnel_manifest = {
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'part_b': {
            'b1_items': b1_items,
            'b2_items': b2_items,
        },
    }
    (mv94 / 'funnel_manifest.json').write_text(json.dumps(funnel_manifest), encoding='utf-8')
    (mv94 / 'results.json').write_text(json.dumps({'row': 'MV-94', 'ok': True}), encoding='utf-8')
    (mv103_dir / 'funnel_manifest.json').write_text(json.dumps(funnel_manifest), encoding='utf-8')

    # Synthetic MV-103 Part B decoupled journals (exact mv96._load_ok_journal schema: item_id, status, parsed)
    q4_journal: list[dict] = []
    q38_journal: list[dict] = []
    for it in b1_items:
        s4 = int(rng.integers(1, 7))
        s38 = int(rng.integers(2, 8))
        q4_journal.append({
            'item_id': it['item_id'],
            'status': 'ok',
            'parsed': {
                'makes_substantive_claim': True,
                'evidence_support_score': s4,
                'local_evidence_present': s4 >= 4,
                'evidence_count': max(0, s4 - 3),
                'unsupported': s4 <= 3,
                'reason_code': 'no_local_evidence' if s4 <= 3 else 'partial_evidence',
            },
        })
        q38_journal.append({
            'item_id': it['item_id'],
            'status': 'ok',
            'parsed': {
                'makes_substantive_claim': True,
                'evidence_support_score': s38,
                'local_evidence_present': s38 >= 4,
                'evidence_count': max(0, s38 - 3),
                'unsupported': s38 <= 3,
                'reason_code': 'no_local_evidence' if s38 <= 3 else 'partial_evidence',
            },
        })
    for it in b2_items:
        is_abl = it['condition'] == 'ablated'
        s4 = int(rng.integers(0, 4)) if is_abl else int(rng.integers(5, 10))
        s38 = int(rng.integers(0, 5)) if is_abl else int(rng.integers(5, 10))
        q4_journal.append({
            'item_id': it['item_id'],
            'status': 'ok',
            'parsed': {
                'makes_substantive_claim': True,
                'evidence_support_score': s4,
                'local_evidence_present': not is_abl,
                'evidence_count': 0 if is_abl else 2,
                'unsupported': s4 <= 3,
                'reason_code': 'no_local_evidence' if s4 <= 3 else 'grounded',
            },
        })
        q38_journal.append({
            'item_id': it['item_id'],
            'status': 'ok',
            'parsed': {
                'makes_substantive_claim': True,
                'evidence_support_score': s38,
                'local_evidence_present': not is_abl,
                'evidence_count': 0 if is_abl else 2,
                'unsupported': s38 <= 3,
                'reason_code': 'no_local_evidence' if s38 <= 3 else 'grounded',
            },
        })

    (mv103_dir / 'part_b_qwen4_35b.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in q4_journal) + '\n', encoding='utf-8',
    )
    (mv103_dir / 'part_b_qwen38_27b.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in q38_journal) + '\n', encoding='utf-8',
    )

    # Compute exact MV-103 Part B results.json for <= 1e-12 parity check
    j4 = {r['item_id']: r['parsed'] for r in q4_journal}
    j38 = {r['item_id']: r['parsed'] for r in q38_journal}
    b1_docs = [it['doc'] for it in b1_items]
    pairs_map: dict[str, dict[str, dict]] = {}
    for it in b2_items:
        pairs_map.setdefault(it['pair_id'], {})[it['condition']] = it
    pair_ids = sorted(pairs_map)
    pair_docs = [pairs_map[pid]['intact']['doc'] for pid in pair_ids]
    b2_y = np.asarray([0] * len(pair_ids) + [1] * len(pair_ids), dtype=np.int8)

    arms_b_ref: dict[str, dict] = {}
    dec_raw: dict[str, dict[str, np.ndarray]] = {}
    for short_tag, jm in (('qwen4', j4), ('qwen38', j38)):
        b1_u = np.asarray([1 if jm[it['item_id']]['unsupported'] else 0 for it in b1_items], dtype=np.int8)
        b1_ea = np.asarray([(10.0 - float(jm[it['item_id']]['evidence_support_score'])) / 10.0 for it in b1_items])
        b1_cg = np.asarray([
            ((10.0 - float(jm[it['item_id']]['evidence_support_score'])) / 10.0)
            if jm[it['item_id']]['makes_substantive_claim'] else 0.0
            for it in b1_items
        ])
        b2_iu = np.asarray([1.0 if jm[pairs_map[pid]['intact']['item_id']]['unsupported'] else 0.0 for pid in pair_ids])
        b2_au = np.asarray([1.0 if jm[pairs_map[pid]['ablated']['item_id']]['unsupported'] else 0.0 for pid in pair_ids])
        b2_iea = np.asarray([(10.0 - float(jm[pairs_map[pid]['intact']['item_id']]['evidence_support_score'])) / 10.0 for pid in pair_ids])
        b2_aea = np.asarray([(10.0 - float(jm[pairs_map[pid]['ablated']['item_id']]['evidence_support_score'])) / 10.0 for pid in pair_ids])
        b2_icg = np.asarray([
            ((10.0 - float(jm[pairs_map[pid]['intact']['item_id']]['evidence_support_score'])) / 10.0)
            if jm[pairs_map[pid]['intact']['item_id']]['makes_substantive_claim'] else 0.0
            for pid in pair_ids
        ])
        b2_acg = np.asarray([
            ((10.0 - float(jm[pairs_map[pid]['ablated']['item_id']]['evidence_support_score'])) / 10.0)
            if jm[pairs_map[pid]['ablated']['item_id']]['makes_substantive_claim'] else 0.0
            for pid in pair_ids
        ])
        dec_raw[short_tag] = {
            'b1_u': b1_u, 'b1_ea': b1_ea, 'b1_cg': b1_cg,
            'b2_iu': b2_iu, 'b2_au': b2_au,
            'b2_iea': b2_iea, 'b2_aea': b2_aea,
            'b2_icg': b2_icg, 'b2_acg': b2_acg,
        }
        for fam, b1_sc, b2_i_sc, b2_a_sc in (
            (f'decoupled_claim_gated_{short_tag}', b1_cg, b2_icg, b2_acg),
            (f'decoupled_evidence_absence_{short_tag}', b1_ea, b2_iea, b2_aea),
        ):
            arms_b_ref[fam] = mv103._eval_decoupled_part_b_arm(
                b1_bin=b1_u,
                b1_score_ge_07=(b1_sc >= 0.7 - 1e-12).astype(np.int8),
                b1_score_ge_08=(b1_sc >= 0.8 - 1e-12).astype(np.int8),
                b1_docs=b1_docs,
                b1_reasons=None,
                intact_flag=b2_iu,
                ablated_flag=b2_au,
                b2_scores=np.concatenate([b2_i_sc, b2_a_sc]),
                b2_y=b2_y,
                pair_docs=pair_docs,
                all_docs=all_docs,
                draws=20,
                seed=mv103.BOOT_SEED_B,
            )

    b1_both = (dec_raw['qwen4']['b1_u'] == 1) & (dec_raw['qwen38']['b1_u'] == 1)
    b2_ib = (dec_raw['qwen4']['b2_iu'] + dec_raw['qwen38']['b2_iu']) >= 2.0
    b2_ab = (dec_raw['qwen4']['b2_au'] + dec_raw['qwen38']['b2_au']) >= 2.0
    for fam, k1, ki, ka in (
        ('decoupled_claim_gated_2m_qwen', 'b1_cg', 'b2_icg', 'b2_acg'),
        ('decoupled_evidence_absence_2m_qwen', 'b1_ea', 'b2_iea', 'b2_aea'),
    ):
        b1_sc = 0.5 * (dec_raw['qwen4'][k1] + dec_raw['qwen38'][k1])
        b1_bin = (b1_both | (b1_sc >= 0.7 - 1e-12)).astype(np.int8)
        b2_isc = 0.5 * (dec_raw['qwen4'][ki] + dec_raw['qwen38'][ki])
        b2_asc = 0.5 * (dec_raw['qwen4'][ka] + dec_raw['qwen38'][ka])
        b2_i = (b2_ib | (b2_isc >= 0.7 - 1e-12)).astype(np.float64)
        b2_a = (b2_ab | (b2_asc >= 0.7 - 1e-12)).astype(np.float64)
        arms_b_ref[fam] = mv103._eval_decoupled_part_b_arm(
            b1_bin=b1_bin,
            b1_score_ge_07=(b1_sc >= 0.7 - 1e-12).astype(np.int8),
            b1_score_ge_08=(b1_sc >= 0.8 - 1e-12).astype(np.int8),
            b1_docs=b1_docs,
            b1_reasons=None,
            intact_flag=b2_i,
            ablated_flag=b2_a,
            b2_scores=np.concatenate([b2_isc, b2_asc]),
            b2_y=b2_y,
            pair_docs=pair_docs,
            all_docs=all_docs,
            draws=20,
            seed=mv103.BOOT_SEED_B,
        )

    (mv103_dir / 'results.json').write_text(
        json.dumps({'row': 'MV-103', 'part_b_unsupported': {'arms': arms_b_ref}}),
        encoding='utf-8',
    )

    cand_manifest = {
        'row': 'MV-104',
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'part_a': {
            'n_all_eligible': len(queries),
            'n_mv94_b2_slice': sum(1 for q in queries if q['in_mv94_b2_slice']),
            'queries': queries,
        },
        'part_b': {
            'n_b1': len(b1_items),
            'n_b2_ablated': len(pair_ids),
        },
    }
    (mv104_dir / 'candidates_manifest.json').write_text(json.dumps(cand_manifest), encoding='utf-8')
    (mv104_dir / 'results.json').write_text(
        json.dumps({
            'row': 'MV-104',
            'part_a': {
                'all_eligible': {'n_queries': len(queries)},
                'mv94_b2_74_slice': {'n_queries': sum(1 for q in queries if q['in_mv94_b2_slice'])},
            },
            'part_b': {
                'n_b1_items': len(b1_items),
                'n_b2_ablated_items': len(pair_ids),
            },
        }),
        encoding='utf-8',
    )

    return {
        'mv84_dir': mv84,
        'mv94_dir': mv94,
        'mv103_dir': mv103_dir,
        'mv104_dir': mv104_dir,
        'units_path': units_path,
        'model_dir': model_dir,
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'queries': queries,
        'b1_items': b1_items,
        'b2_items': b2_items,
    }


class TestMV114FastUnsupportedAblation(unittest.TestCase):
    def test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            up = _write_dummy_upstream(root)
            out = root / 'mv114_out'
            rec = root / 'prereg.json'

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mod.freeze(
                    **up,
                    out=out,
                    record_path=rec,
                    expected_sha256=None,
                )
                ver = mod.verify_freeze(
                    out=out,
                    **up,
                    record_path=rec,
                    expected_sha256=None,
                )

            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])
            self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])
            self.assertFalse(frz['step2_run'])
            self.assertFalse(frz['upstream_json_parsed'])
            self.assertFalse(frz['np_load_called'])
            self.assertFalse(frz['model_weights_loaded'])
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertEqual(
                set(frz['upstream_sha256']),
                {'mv84', 'mv94', 'mv103', 'mv104', 'v3_units', 'modernbert_large'},
            )
            self.assertEqual(
                sum(len(v) for v in frz['upstream_sha256'].values()),
                len(mod.MV84_PINNED_FILES)
                + len(mod.MV94_PINNED_FILES)
                + len(mod.MV103_PINNED_FILES)
                + len(mod.MV104_PINNED_FILES)
                + 1
                + len(mod.MODERNBERT_LARGE_PINNED_FILES),
            )

            # Extra file in Step-1 out dir -> refused
            extra = out / 'extra.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(out=out, **up, record_path=rec, expected_sha256=None)
            extra.unlink()

            # Tampered upstream file -> refused
            orig_bytes = (up['mv103_dir'] / 'results.json').read_bytes()
            (up['mv103_dir'] / 'results.json').write_bytes(orig_bytes + b'TAMPER')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(out=out, **up, record_path=rec, expected_sha256=None)
            (up['mv103_dir'] / 'results.json').write_bytes(orig_bytes)

            # Tampered preregistration record -> refused
            rec_obj = json.loads(rec.read_text(encoding='utf-8'))
            rec_obj['bootstrap_draws'] = 123
            rec.write_text(json.dumps(rec_obj), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(out=out, **up, record_path=rec, expected_sha256=None)

            # Existing Step-2 output refuses re-freeze
            (out / 'results.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.freeze(**up, out=out, record_path=None, expected_sha256=None)

    def test_mv84_fold_alignment_and_encoder_key_extraction(self) -> None:
        mv84_folds = {f'd{i}': i % 5 for i in range(10)}
        train_docs = [d for d, f in mv84_folds.items() if f != 0]
        val_docs = [d for d, f in mv84_folds.items() if f == 0]
        meta = {'fold': 0, 'arm': 'shared', 'seed': mod.MV84_INIT_SEED}
        mod.assert_mv84_fold_match(0, train_docs, val_docs, mv84_folds, meta)

        # Leakage: validation doc in train_docs -> refused
        with self.assertRaises(SystemExit):
            mod.assert_mv84_fold_match(0, train_docs + [val_docs[0]], val_docs, mv84_folds, meta)

        # Wrong fold in meta -> refused
        with self.assertRaises(SystemExit):
            mod.assert_mv84_fold_match(0, train_docs, val_docs, mv84_folds, {**meta, 'fold': 1})

        # Encoder key extraction: ignores heads.* only, enforces exact count
        exp_keys = {f'layer.{i}.weight' for i in range(4)}
        raw_sd = {f'encoder.layer.{i}.weight': i for i in range(4)}
        raw_sd['heads.role.weight'] = 99
        raw_sd['heads.cites_source.bias'] = 100
        enc_sd, ignored = mod.extract_mv84_encoder_state_dict(raw_sd, exp_keys, expected_key_count=4)
        self.assertEqual(set(enc_sd.keys()), exp_keys)
        self.assertEqual(sorted(ignored), ['heads.cites_source.bias', 'heads.role.weight'])

        # Wrong key count -> refused
        with self.assertRaises(SystemExit):
            mod.extract_mv84_encoder_state_dict(raw_sd, exp_keys, expected_key_count=5)

        # Unexpected non-heads key -> refused
        with self.assertRaises(SystemExit):
            mod.extract_mv84_encoder_state_dict({**raw_sd, 'other.weight': 1}, exp_keys, expected_key_count=4)

    def test_dataset_reconstruction_and_ablation_pair_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_fixture(Path(td), n_docs=10, pairs_per_doc=3, b2_pairs_per_doc=2, b1_per_doc=2)
            ds = mod._load_mv114_dataset(
                mv84_dir=fx['mv84_dir'],
                mv94_dir=fx['mv94_dir'],
                mv103_dir=fx['mv103_dir'],
                mv104_dir=fx['mv104_dir'],
            )
            self.assertEqual(len(ds['all_docs']), 10)
            self.assertEqual(len(ds['pairs']), 30)
            self.assertEqual(sum(1 for p in ds['pairs'] if p['in_mv94_b2_slice']), 20)
            self.assertEqual(len(ds['b1_items']), 20)
            for p in ds['pairs']:
                self.assertNotEqual(p['intact_text'], p['ablated_text'])
                self.assertIn(p['ablated_text'], p['intact_text'])

            # Tamper MV-103 b2_item text -> fail-closed
            m103_path = fx['mv103_dir'] / 'funnel_manifest.json'
            m103 = json.loads(m103_path.read_text(encoding='utf-8'))
            m103['part_b']['b2_items'][0]['paragraphs'][0][0] = 'TAMPERED TEXT'
            m103_path.write_text(json.dumps(m103), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod._load_mv114_dataset(
                    mv84_dir=fx['mv84_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv103_dir=fx['mv103_dir'],
                    mv104_dir=fx['mv104_dir'],
                )

    def test_dataset_reconstruction_preserves_unindexed_frame_sentences(self) -> None:
        """Paragraphs with non-eval sentences in sections_compat para['frame'] preserve them in intact/ablated texts."""
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_fixture(Path(td), n_docs=10, pairs_per_doc=3, b2_pairs_per_doc=2, b1_per_doc=2)
            unindexed_b2 = 'Unindexed transitional sentence in B2 paragraph.'
            unindexed_non_b2 = 'Unindexed contextual sentence in non-B2 paragraph.'

            # Inject unindexed (non-eval) sentences into doc 0's p_idx=0 (in_b2) and p_idx=2 (non-b2)
            sec_path = fx['mv84_dir'] / 'sections_compat.jsonl'
            sec_objs = [json.loads(line) for line in sec_path.read_text(encoding='utf-8').splitlines() if line.strip()]
            doc0 = sec_objs[0]['doc']
            sec0 = sec_objs[0]['section']
            # Insert unindexed sentence between claim (idx 0) and support (idx 1) in p_idx=0,
            # and append unindexed sentence at the end of p_idx=2.
            sec_objs[0]['paragraphs'][0]['frame'].insert(1, unindexed_b2)
            sec_objs[0]['paragraphs'][2]['frame'].append(unindexed_non_b2)
            sec_path.write_text('\n'.join(json.dumps(o) for o in sec_objs) + '\n', encoding='utf-8')

            # Shift sentence indices in table_compat.jsonl for (doc0, sec0) to skip the 2 unindexed sentences:
            # original local_sent: p0=[0,1], p1=[2,3], p2=[4,5], b1=[6,7]
            # new local_sent:      p0=[0,(1 unidx),2], p1=[3,4], p2=[5,6,(7 unidx)], b1=[8,9]
            sent_remap = {0: 0, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 8, 7: 9}
            tbl_path = fx['mv84_dir'] / 'table_compat.jsonl'
            tbl_objs = [json.loads(line) for line in tbl_path.read_text(encoding='utf-8').splitlines() if line.strip()]
            for row in tbl_objs:
                if row['doc'] == doc0 and row['section'] == sec0:
                    row['sentence'] = sent_remap[int(row['sentence'])]
            tbl_path.write_text('\n'.join(json.dumps(o) for o in tbl_objs) + '\n', encoding='utf-8')

            # Update mv94 and mv103 funnel manifests for doc0 p_idx=0 B2 pair so intact & ablated preserve unindexed_b2
            for man_path in (fx['mv94_dir'] / 'funnel_manifest.json', fx['mv103_dir'] / 'funnel_manifest.json'):
                man = json.loads(man_path.read_text(encoding='utf-8'))
                for it in man['part_b']['b2_items']:
                    if it['doc'] == doc0 and int(it['target_para_idx']) == 0:
                        if it['condition'] == 'intact':
                            it['paragraphs'][0].insert(1, unindexed_b2)
                        else:
                            it['paragraphs'][0].append(unindexed_b2)
                man_path.write_text(json.dumps(man), encoding='utf-8')

            ds = mod._load_mv114_dataset(
                mv84_dir=fx['mv84_dir'],
                mv94_dir=fx['mv94_dir'],
                mv103_dir=fx['mv103_dir'],
                mv104_dir=fx['mv104_dir'],
            )
            by_key = {(p['doc'], p['section'], p['para_idx']): p for p in ds['pairs']}

            # B2 pair (p_idx=0): intact has [claim, unindexed_b2, supp], ablated has [claim, unindexed_b2]
            p0 = by_key[(doc0, sec0, 0)]
            self.assertIn(unindexed_b2, p0['intact_text'])
            self.assertIn(unindexed_b2, p0['ablated_text'])
            self.assertEqual(p0['intact_text'], ' '.join(sec_objs[0]['paragraphs'][0]['frame']))
            self.assertEqual(
                p0['ablated_text'],
                f"{sec_objs[0]['paragraphs'][0]['frame'][0]} {unindexed_b2}",
            )

            # Non-B2 pair (p_idx=2): intact has [claim, supp, unindexed_non_b2], ablated has [claim, unindexed_non_b2]
            p2 = by_key[(doc0, sec0, 2)]
            self.assertIn(unindexed_non_b2, p2['intact_text'])
            self.assertIn(unindexed_non_b2, p2['ablated_text'])
            self.assertEqual(p2['intact_text'], ' '.join(sec_objs[0]['paragraphs'][2]['frame']))
            self.assertEqual(
                p2['ablated_text'],
                f"{sec_objs[0]['paragraphs'][2]['frame'][0]} {unindexed_non_b2}",
            )

    def test_synthetic_end_to_end_evaluate_oof_fusion_and_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root, n_docs=10, pairs_per_doc=3, b2_pairs_per_doc=2, b1_per_doc=2)
            up = {k: fx[k] for k in ('mv84_dir', 'mv94_dir', 'mv103_dir', 'mv104_dir', 'units_path', 'model_dir')}
            out = root / 'mv114_out'
            rec = root / 'prereg.json'

            mod.freeze(**up, out=out, record_path=rec, expected_sha256=None)
            ver = mod.verify_freeze(out=out, **up, record_path=rec, expected_sha256=None)
            frz_sha = ver['freeze_sha256']

            ds = mod._load_mv114_dataset(
                mv84_dir=fx['mv84_dir'],
                mv94_dir=fx['mv94_dir'],
                mv103_dir=fx['mv103_dir'],
                mv104_dir=fx['mv104_dir'],
            )
            rng = np.random.default_rng(114777)
            n_pairs = len(ds['pairs'])
            n_b1 = len(ds['b1_items'])
            intact_logits = rng.normal(loc=-1.4, scale=0.5, size=n_pairs)
            ablated_logits = rng.normal(loc=+1.6, scale=0.5, size=n_pairs)
            b1_logits = rng.normal(loc=-0.3, scale=0.8, size=n_b1)

            npz_path = out / 'oof_predictions.npz'
            np.savez(
                npz_path,
                pair_ids=np.asarray([p['query_id'] for p in ds['pairs']]),
                pair_docs=np.asarray([p['doc'] for p in ds['pairs']]),
                pair_folds=np.asarray([p['fold'] for p in ds['pairs']], dtype=np.int64),
                in_mv94_b2_slice=np.asarray([p['in_mv94_b2_slice'] for p in ds['pairs']], dtype=bool),
                mv94_pair_ids=np.asarray([p['mv94_pair_id'] or '' for p in ds['pairs']]),
                intact_logits=intact_logits,
                ablated_logits=ablated_logits,
                intact_probs=1.0 / (1.0 + np.exp(-intact_logits)),
                ablated_probs=1.0 / (1.0 + np.exp(-ablated_logits)),
                b1_item_ids=np.asarray([it['item_id'] for it in ds['b1_items']]),
                b1_docs=np.asarray([it['doc'] for it in ds['b1_items']]),
                b1_folds=np.asarray([it['fold'] for it in ds['b1_items']], dtype=np.int64),
                b1_logits=b1_logits,
                b1_probs=1.0 / (1.0 + np.exp(-b1_logits)),
            )
            latency_obj = {
                'row': mod.ROW,
                'gate': mod.GATE,
                'freeze_sha256': frz_sha,
                'median_ms': 24.5,
                'median_ms_per_paragraph': 24.5,
                'p95_ms': 38.2,
                'mean_ms': 25.1,
                'pct_under_100ms': 100.0,
                'share_under_100ms': 1.0,
                'peak_vram_mb': 2100.0,
                'n_warmup': 10,
                'n_paragraphs': 12,
                'batch_size': 1,
                'pure_inference_mode': True,
            }
            (out / 'latency.json').write_text(json.dumps(latency_obj), encoding='utf-8')
            (out / 'fit_summary.json').write_text(
                json.dumps({
                    'row': mod.ROW,
                    'gate': mod.GATE,
                    'freeze_sha256': frz_sha,
                    'oof_predictions_sha256': mtm._sha256_file(npz_path),
                    'n_docs': len(ds['all_docs']),
                    'n_all_eligible_pairs': n_pairs,
                    'n_mv94_b2_pairs': sum(1 for p in ds['pairs'] if p['in_mv94_b2_slice']),
                    'n_b1_paragraphs': n_b1,
                    'latency': latency_obj,
                }),
                encoding='utf-8',
            )

            res = mod.evaluate(
                out=out,
                **up,
                record_path=rec,
                expected_sha256=None,
                bootstrap_draws=20,
            )
            self.assertTrue(res['parity_checks']['ok'])
            self.assertLessEqual(res['parity_checks']['max_abs_diff'], mod.PARITY_ATOL)
            self.assertGreater(res['parity_checks']['n_checked'], 0)

            for arm in ('mv114_modernbert_large_oof', 'mv114_modernbert_large_cal_oof'):
                self.assertIn(arm, res['all_eligible_250']['arms'])
                blk = res['all_eligible_250']['arms'][arm]
                for mk in (
                    'ablation_roc_auc', 'ablation_pr_auc', 'within_pair_acc',
                    'intact_flag_rate', 'ablated_flag_rate', 'delta_flag_rate', 'paired_flip_rate',
                ):
                    self.assertTrue(math.isfinite(float(blk[mk]['figure'])))

            for arm in mod.PRIMARY_ARMS:
                self.assertIn(arm, res['mv94_b2_74_slice']['arms'])
                self.assertIn(arm, res['b1_unperturbed']['arms'])
                self.assertIn(f'{arm}_minus_mv103_decoupled_qwen38_27b', res['mv94_b2_74_slice']['paired_diffs'])
                b1_blk = res['b1_unperturbed']['arms'][arm]
                self.assertTrue(math.isfinite(float(b1_blk['p_ge_050']['flags_per_doc']['mean'])))
                self.assertTrue(math.isfinite(float(b1_blk['p_ge_070']['flags_per_doc']['mean'])))

            self.assertEqual(
                set(res['verdicts'].keys()),
                {
                    'g07_3_fast_ablation_verdict',
                    'g07_3_fast_vs_slow_verdict',
                    'g07_3_b1_volume_verdict',
                    'trained_latency_viability_verdict',
                },
            )
            self.assertEqual(res['verdicts']['trained_latency_viability_verdict'], 'under_100ms_per_paragraph')

            # OOF fold isolation check: mutating fold 0 validation features does NOT alter fold 0 weights
            b2_mask = np.asarray([p['in_mv94_b2_slice'] for p in ds['pairs']], dtype=bool)
            b2_folds = np.asarray([p['fold'] for p in ds['pairs']], dtype=np.int64)[b2_mask]
            x_int = np.column_stack([intact_logits[b2_mask], np.linspace(0.0, 0.4, int(b2_mask.sum()))])
            x_abl = np.column_stack([ablated_logits[b2_mask], np.linspace(0.6, 1.0, int(b2_mask.sum()))])
            x_b1 = np.column_stack([b1_logits, np.linspace(0.1, 0.9, n_b1)])
            b1_folds = np.asarray([it['fold'] for it in ds['b1_items']], dtype=np.int64)
            _, _, _, f1 = mod._fit_oof_l2_logistic(x_int, x_abl, b2_folds, x_b1, b1_folds)
            x_int_mut = x_int.copy()
            x_int_mut[b2_folds == 0] += 50.0
            _, _, _, f2 = mod._fit_oof_l2_logistic(x_int_mut, x_abl, b2_folds, x_b1, b1_folds)
            self.assertEqual(f1['0']['weights'], f2['0']['weights'])
            self.assertEqual(f1['0']['intercept'], f2['0']['intercept'])

            # Tampering mv103/results.json breaks parity check (fail-closed)
            m103_res_path = fx['mv103_dir'] / 'results.json'
            m103_res = json.loads(m103_res_path.read_text(encoding='utf-8'))
            m103_res['part_b_unsupported']['arms']['decoupled_evidence_absence_qwen38']['b2_ablation']['ablation_roc_auc']['figure'] += 1e-4
            m103_res_path.write_text(json.dumps(m103_res), encoding='utf-8')
            # Re-freeze so freeze check passes and parity check itself fires
            (out / 'results.json').unlink()
            (out / 'oof_predictions.npz').unlink()
            (out / 'fit_summary.json').unlink()
            (out / 'latency.json').unlink()
            mod.freeze(**up, out=out, record_path=rec, expected_sha256=None)
            ver2 = mod.verify_freeze(out=out, **up, record_path=rec, expected_sha256=None)
            frz_sha2 = ver2['freeze_sha256']
            np.savez(
                npz_path,
                pair_ids=np.asarray([p['query_id'] for p in ds['pairs']]),
                pair_docs=np.asarray([p['doc'] for p in ds['pairs']]),
                pair_folds=np.asarray([p['fold'] for p in ds['pairs']], dtype=np.int64),
                in_mv94_b2_slice=np.asarray([p['in_mv94_b2_slice'] for p in ds['pairs']], dtype=bool),
                mv94_pair_ids=np.asarray([p['mv94_pair_id'] or '' for p in ds['pairs']]),
                intact_logits=intact_logits,
                ablated_logits=ablated_logits,
                intact_probs=1.0 / (1.0 + np.exp(-intact_logits)),
                ablated_probs=1.0 / (1.0 + np.exp(-ablated_logits)),
                b1_item_ids=np.asarray([it['item_id'] for it in ds['b1_items']]),
                b1_docs=np.asarray([it['doc'] for it in ds['b1_items']]),
                b1_folds=np.asarray([it['fold'] for it in ds['b1_items']], dtype=np.int64),
                b1_logits=b1_logits,
                b1_probs=1.0 / (1.0 + np.exp(-b1_logits)),
            )
            latency_obj['freeze_sha256'] = frz_sha2
            (out / 'latency.json').write_text(json.dumps(latency_obj), encoding='utf-8')
            (out / 'fit_summary.json').write_text(
                json.dumps({
                    'row': mod.ROW, 'gate': mod.GATE, 'freeze_sha256': frz_sha2,
                    'oof_predictions_sha256': mtm._sha256_file(npz_path), 'latency': latency_obj,
                }),
                encoding='utf-8',
            )
            with self.assertRaises(SystemExit):
                mod.evaluate(out=out, **up, record_path=rec, expected_sha256=None, bootstrap_draws=20)

    def test_evaluate_verdicts_exhaustive_and_fail_closed(self) -> None:
        def _mk(
            *,
            ae_auc=0.72, ae_lo=0.62,
            b2_auc=0.70, b2_lo=0.60,
            slow_auc=0.775,
            d_fast_lo=-0.04,
            d_tl38_lo=-0.02,
            d_tl2m_lo=-0.02,
            b1_05=8.5, b1_07=5.0,
            med_ms=42.0,
        ):
            all_elig = {
                'arms': {
                    'mv114_modernbert_large_oof': {
                        'ablation_roc_auc': {'figure': ae_auc, 'ci_lo': ae_lo, 'ci_hi': 0.80},
                    },
                },
            }
            b2_slice = {
                'arms': {
                    'mv114_modernbert_large_oof': {
                        'ablation_roc_auc': {'figure': b2_auc, 'ci_lo': b2_lo, 'ci_hi': 0.80},
                    },
                    'mv103_decoupled_qwen38_27b': {
                        'ablation_roc_auc': {'figure': slow_auc, 'ci_lo': 0.72, 'ci_hi': 0.83},
                    },
                },
                'paired_diffs': {
                    'mv114_modernbert_large_oof_minus_mv103_decoupled_qwen38_27b': {
                        'delta_ablation_roc_auc': {'figure': -0.02, 'ci_lo': d_fast_lo, 'ci_hi': 0.03},
                    },
                    'two_layer_mv114_decoupled_qwen38_oof_minus_mv103_decoupled_qwen38_27b': {
                        'delta_ablation_roc_auc': {'figure': 0.01, 'ci_lo': d_tl38_lo, 'ci_hi': 0.05},
                    },
                    'two_layer_mv114_decoupled_qwen2m_oof_minus_mv103_decoupled_qwen38_27b': {
                        'delta_ablation_roc_auc': {'figure': 0.01, 'ci_lo': d_tl2m_lo, 'ci_hi': 0.05},
                    },
                },
            }
            b1_unp = {
                'arms': {
                    'mv114_modernbert_large_oof': {
                        'p_ge_050': {'flags_per_doc': {'mean': b1_05}},
                        'p_ge_070': {'flags_per_doc': {'mean': b1_07}},
                    },
                },
            }
            lat = {'median_ms_per_paragraph': med_ms, 'median_ms': med_ms}
            return all_elig, b2_slice, b1_unp, lat

        # Case 1: All best branches
        v = mod.evaluate_verdicts(*_mk())
        self.assertEqual(v, {
            'g07_3_fast_ablation_verdict': 'fast_clears_ablation_bar',
            'g07_3_fast_vs_slow_verdict': 'fast_matches_or_beats_slow_mv103',
            'g07_3_b1_volume_verdict': 'fast_reduces_b1_to_actionable_bar',
            'trained_latency_viability_verdict': 'under_100ms_per_paragraph',
        })

        # Case 2: Middle branches (all_eligible only, two_layer beats slow, high-conf B1, above 100ms)
        v2 = mod.evaluate_verdicts(*_mk(
            b2_auc=0.62, b2_lo=0.52,
            d_fast_lo=-0.12, d_tl2m_lo=0.01,
            b1_05=12.5, b1_07=9.2,
            med_ms=105.0,
        ))
        self.assertEqual(v2, {
            'g07_3_fast_ablation_verdict': 'fast_clears_all_eligible_only',
            'g07_3_fast_vs_slow_verdict': 'two_layer_beats_slow_mv103',
            'g07_3_b1_volume_verdict': 'fast_high_conf_reduces_b1_to_actionable_bar',
            'trained_latency_viability_verdict': 'above_100ms_per_paragraph',
        })

        # Case 3: Null/weak ablation forces B1 volume to unrescued even if B1 <= 10.0
        v3 = mod.evaluate_verdicts(*_mk(
            ae_auc=0.60, ae_lo=0.50, b2_auc=0.60, b2_lo=0.50,
            d_fast_lo=-0.15, d_tl38_lo=-0.01, d_tl2m_lo=0.0,
            b1_05=2.0, b1_07=1.0,
        ))
        self.assertEqual(v3['g07_3_fast_ablation_verdict'], 'fast_ablation_weak_or_null')
        self.assertEqual(v3['g07_3_fast_vs_slow_verdict'], 'slow_mv103_remains_superior')
        self.assertEqual(v3['g07_3_b1_volume_verdict'], 'fast_b1_unrescued_or_insensitive')

        # Case 4: Fail-closed on None, NaN, inf, -inf, bool across all 4 axes
        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False):
            vb = mod.evaluate_verdicts(*_mk(
                ae_auc=bad, ae_lo=bad, b2_auc=bad, b2_lo=bad,
                slow_auc=bad, d_fast_lo=bad, d_tl38_lo=bad, d_tl2m_lo=bad,
                b1_05=bad, b1_07=bad, med_ms=bad,
            ))
            self.assertEqual(vb, {
                'g07_3_fast_ablation_verdict': 'fast_ablation_weak_or_null',
                'g07_3_fast_vs_slow_verdict': 'slow_mv103_remains_superior',
                'g07_3_b1_volume_verdict': 'fast_b1_unrescued_or_insensitive',
                'trained_latency_viability_verdict': 'above_100ms_per_paragraph',
            })

        # Case 5: Non-positive latency is fail-closed
        for bad_lat in (0.0, -5.0):
            vl = mod.evaluate_verdicts(*_mk(med_ms=bad_lat))
            self.assertEqual(vl['trained_latency_viability_verdict'], 'above_100ms_per_paragraph')

    def test_cli_freeze_verify_freeze_and_step2_commands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            up = _write_dummy_upstream(root)
            out = root / 'mv114_cli'
            rec = root / 'prereg_cli.json'

            with mock.patch.object(mod, 'DEFAULT_EXPECTED_SHA256', None):
                buf1 = io.StringIO()
                with mock.patch('sys.stdout', buf1):
                    rc1 = mod.main([
                        'freeze',
                        '--out', str(out),
                        '--mv84-dir', str(up['mv84_dir']),
                        '--mv94-dir', str(up['mv94_dir']),
                        '--mv103-dir', str(up['mv103_dir']),
                        '--mv104-dir', str(up['mv104_dir']),
                        '--units-path', str(up['units_path']),
                        '--model-dir', str(up['model_dir']),
                        '--record', str(rec),
                    ])
                self.assertEqual(rc1, 0)
                out1 = json.loads(buf1.getvalue())
                self.assertTrue(out1['ok'])
                self.assertFalse(out1['step2_run'])

                buf2 = io.StringIO()
                with mock.patch('sys.stdout', buf2):
                    rc2 = mod.main([
                        'verify-freeze',
                        '--out', str(out),
                        '--mv84-dir', str(up['mv84_dir']),
                        '--mv94-dir', str(up['mv94_dir']),
                        '--mv103-dir', str(up['mv103_dir']),
                        '--mv104-dir', str(up['mv104_dir']),
                        '--units-path', str(up['units_path']),
                        '--model-dir', str(up['model_dir']),
                        '--record', str(rec),
                    ])
                self.assertEqual(rc2, 0)
                out2 = json.loads(buf2.getvalue())
                self.assertTrue(out2['ok'])
                self.assertEqual(out2['files'], ['freeze.json'])

            frz = json.loads((out / 'freeze.json').read_text(encoding='utf-8'))
            cmds = frz['step2_commands']
            self.assertEqual(set(cmds.keys()), {'verify_freeze', 'fit', 'evaluate'})
            self.assertIn('gpu.3090:1 cpu:4', cmds['fit'])
            self.assertIn('HF_HUB_OFFLINE=1', cmds['fit'])
            self.assertIn('TRANSFORMERS_OFFLINE=1', cmds['fit'])
            self.assertIn('USE_HUB_KERNELS=NO', cmds['fit'])
            self.assertIn('OPENBLAS_NUM_THREADS=4', cmds['fit'])
            self.assertNotIn('llm=', json.dumps(cmds))


if __name__ == '__main__':
    unittest.main()
