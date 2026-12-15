"""Tests-first unit suite for MV-76 Step 1 (experiments/d112_pooled_3x_large_rehearsal.py).

Runs completely offline in the gate .venv with zero skips, zero GPU/torch dependency,
and synthetic MV-64 + MV-67 + MV-73 + MV-33 + ModernBERT-large fixtures carrying distinct
private sentinel strings to verify:
- ModernBERT-large path/revision/SHA-256 pinning, lr=5e-5, seeds 76001..76003,
  replacement_seeds 76004..76006, stall max_replacements=3 (judge_ep=12), balanced 1/9 mark
  loss weights, and disjointness from all prior rehearsal seeds (including MV-75),
- fail-closed SHA-256 verification and explicit required freeze.json exclusion keys
  (mv33_docs_overlap, test_half_docs_overlap must be present and equal 0),
- shape-aware MV-33 overlap refusal and strict zero pairwise sentence-key overlap refusal,
- verbatim fold/slice parity with MV-75 and MV-74,
- per-fold unique section counting keyed by (doc, sec) rather than bare sec,
- deterministic byte-identical freeze() producing all 7 private files + preregistration JSON
  with 0 fits, 0 requests, $0.00 USD, and zero private token leaks,
- compare_subsets paired document-level bootstrap math verified against independent
  recomputation (including pooled_3x_vs_mv75, mv67/mv64/mv73 vs MV-75, MV-74, MV-69, MV-68,
  and negative tamper/incomplete checks on predictions.json),
- CLI freeze and compare argument forwarding.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_pooled_3x_large_rehearsal as d112p3l
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import d112_pooled_scaling_rehearsal as d112p
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_midweight_rehearsal as d112w3
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm
from experiments import moves_inventory as mi
from tests.test_d112_pooled_3x_rehearsal import (
    _make_synthetic_3x_fixture,
    _sha256_file,
    _write_predictions_pair,
)


def _independent_paired_bootstrap(
    eval_docs: list[str],
    p_preds: list[str],
    b_preds: list[str],
    eval_truth: list[str],
    draws: int,
    seed: int,
) -> dict[str, dict]:
    """Independent recomputation of paired document-level bootstrap kappa & delta."""
    def _fn(weights):
        kp = mi.kappa(p_preds, eval_truth, weights)
        kb = mi.kappa(b_preds, eval_truth, weights)
        return {'pooled': kp, 'baseline': kb, 'delta': kp - kb}

    return mtm._bootstrap_ci(eval_docs, draws, seed, _fn)


class D112Pooled3xLargeRehearsalTests(unittest.TestCase):
    def test_config_modernbert_large_lr_seeds_stall_and_disjoint_from_prior(self):
        self.assertEqual(d112p3l.ROW, 'MV-76')
        self.assertEqual(d112p3l.GATE, 'd112_pooled_3x_large_rehearsal')
        self.assertEqual(d112p3l.OUT, Path('/work/embed-write/output/moves/mv76-r313'))
        self.assertEqual(
            d112p3l.MODERNBERT_LARGE_DIR,
            Path('/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13'),
        )
        self.assertEqual(len(d112p3l.MODERNBERT_LARGE_SHA256), 5)
        self.assertEqual(
            set(d112p3l.MODERNBERT_LARGE_SHA256.keys()),
            {
                'config.json',
                'model.safetensors',
                'special_tokens_map.json',
                'tokenizer.json',
                'tokenizer_config.json',
            },
        )
        self.assertEqual(d112p3l.SELECTED_LR, 5e-5)
        self.assertEqual(d112p3l.EPOCHS, 24)
        self.assertEqual(d112p3l.WARMUP_SHARE, 0.1)
        self.assertEqual(d112p3l.BASE_SEEDS, [76001, 76002, 76003])
        self.assertEqual(d112p3l.REPLACEMENT_SEEDS, [76004, 76005, 76006])
        self.assertEqual(
            d112p3l.STALL_RULE,
            {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3},
        )
        self.assertEqual(d112p3l.STALL_JUDGE_EPOCH, 12)
        self.assertEqual(d112p3l.BOOTSTRAP_SEED, 76100)
        self.assertEqual(
            d112p3l.SUBSET_BOOTSTRAP_SEEDS,
            {
                'mv67_subset': 76100,
                'mv64_subset': 76200,
                'mv73_subset': 76300,
                'pooled_3x': 76100,
            },
        )

        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_3x_fixture(Path(td))
            cfg = d112p3l.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            validated = mtm.check_config(cfg, fx['mark_names'])

            self.assertEqual(validated['encoder']['kind'], 'hf')
            self.assertEqual(validated['encoder']['model_dir'], str(fx['model_dir'].resolve()))
            self.assertEqual(validated['encoder']['files_sha256'], fx['model_hashes'])
            self.assertEqual(validated['encoder']['attention'], 'sdpa')
            self.assertEqual(validated['encoder']['precision'], 'bf16')

            lw = validated['heads']['loss_weights']
            self.assertEqual(lw['role'], 1.0)
            for m in fx['mark_names']:
                self.assertAlmostEqual(lw[m], 1.0 / 9.0, places=12)
            self.assertAlmostEqual(sum(lw.values()), 2.0, places=12)

            self.assertEqual(validated['arms'], ['shared', 'only:role'])
            self.assertEqual(validated['training']['learning_rate'], 5e-5)
            self.assertEqual(validated['training']['epochs'], 24)
            self.assertEqual(validated['training']['warmup_share'], 0.1)
            self.assertEqual(validated['training']['sections_per_update'], 1)
            self.assertEqual(validated['training']['seeds'], [76001, 76002, 76003])
            self.assertEqual(validated['training']['replacement_seeds'], [76004, 76005, 76006])
            self.assertEqual(validated['evaluation']['bootstrap_seed'], 76100)
            for h in validated['heads']['active']:
                self.assertEqual(
                    validated['stall'][h],
                    {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3},
                )

            prior_seeds = (
                set(d112m.BASE_SEEDS) | set(d112m.REPLACEMENT_SEEDS) | {d112m.BOOTSTRAP_SEED}
                | set(d112b.BASE_SEEDS) | set(d112b.REPLACEMENT_SEEDS) | {d112b.BOOTSTRAP_SEED}
                | set(d112v3.BASE_SEEDS) | set(d112v3.REPLACEMENT_SEEDS) | {d112v3.BOOTSTRAP_SEED}
                | set(d112w3.BASE_SEEDS) | set(d112w3.REPLACEMENT_SEEDS) | {d112w3.BOOTSTRAP_SEED}
                | set(d112p.BASE_SEEDS) | set(d112p.REPLACEMENT_SEEDS) | {d112p.BOOTSTRAP_SEED}
                | set(d112p3.BASE_SEEDS) | set(d112p3.REPLACEMENT_SEEDS)
                | set(d112p3.SUBSET_BOOTSTRAP_SEEDS.values())
            )
            mv76_seeds = (
                set(validated['training']['seeds'])
                | set(validated['training']['replacement_seeds'])
                | set(d112p3l.SUBSET_BOOTSTRAP_SEEDS.values())
            )
            self.assertTrue(prior_seeds.isdisjoint(mv76_seeds))

    def test_verify_inputs_requires_explicit_exclusion_keys_and_refuses_mv33_overlap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_3x_fixture(root)
            verified = d112p3l.verify_inputs(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
            )
            self.assertEqual(verified['mv33_docs_overlap'], 0)
            self.assertEqual(verified['mv33_docs_checked'], 2)
            self.assertEqual(verified['sentence_key_overlap'], 0)

            # Nit #2 closed: missing required exclusion key in freeze.json must fail closed
            for missing_key in ('mv33_docs_overlap', 'test_half_docs_overlap'):
                frz_path = fx['mv73_dir'] / 'freeze.json'
                orig_frz = frz_path.read_text(encoding='utf-8')
                mutated = json.loads(orig_frz)
                del mutated['slice']['exclusions'][missing_key]
                frz_path.write_text(json.dumps(mutated, indent=2) + '\n', encoding='utf-8')
                mutated_hashes = dict(fx['mv73_hashes'])
                mutated_hashes['freeze.json'] = _sha256_file(frz_path)
                try:
                    with self.assertRaises(SystemExit) as ctx:
                        d112p3l.verify_inputs(
                            mv64_dir=fx['mv64_dir'],
                            mv67_dir=fx['mv67_dir'],
                            mv73_dir=fx['mv73_dir'],
                            model_dir=fx['model_dir'],
                            mv33_dir=fx['mv33_dir'],
                            mv74_table_compat_path=None,
                            expected_mv64_sha256=fx['mv64_hashes'],
                            expected_mv67_sha256=fx['mv67_hashes'],
                            expected_mv73_sha256=mutated_hashes,
                            expected_mv74_table_compat_sha256=None,
                            expected_model_sha256=fx['model_hashes'],
                        )
                    self.assertIn(missing_key, str(ctx.exception))
                finally:
                    frz_path.write_text(orig_frz, encoding='utf-8')

        # Shape-aware MV-33 doc overlap refusal
        with tempfile.TemporaryDirectory() as td:
            fx_ov = _make_synthetic_3x_fixture(Path(td), inject_mv33_overlap_doc=True)
            with self.assertRaises(SystemExit) as ctx:
                d112p3l.verify_inputs(
                    mv64_dir=fx_ov['mv64_dir'],
                    mv67_dir=fx_ov['mv67_dir'],
                    mv73_dir=fx_ov['mv73_dir'],
                    model_dir=fx_ov['model_dir'],
                    mv33_dir=fx_ov['mv33_dir'],
                    mv74_table_compat_path=None,
                    expected_mv64_sha256=fx_ov['mv64_hashes'],
                    expected_mv67_sha256=fx_ov['mv67_hashes'],
                    expected_mv73_sha256=fx_ov['mv73_hashes'],
                    expected_mv74_table_compat_sha256=None,
                    expected_model_sha256=fx_ov['model_hashes'],
                )
            self.assertIn('mv-33', str(ctx.exception).lower())

    def test_per_fold_unique_section_counts_keyed_by_doc_and_sec(self):
        """Nit #1 closed: two distinct docs in the same fold sharing a bare section name count as 2 sections."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            roles = [*d112p3l.D112_V3_ROLES, 'other']
            marks = list(d112p3l.D112_V3_MARKS)
            m_cells = {m: {'A': 'no', 'B': 'no', 'soft': 0.0} for m in marks}
            r_cell = {'A': roles[0], 'B': roles[0], 'soft': {roles[0]: 1.0}}

            rows = [
                {
                    'doc': 'biology/doc-a/paper.md',
                    'section': 'Introduction',
                    'sentence': 0,
                    'area': 'biology',
                    'use': 'main',
                    'counts': True,
                    'top_up': [],
                    'fold': 0,
                    'role': r_cell,
                    'marks': m_cells,
                },
                {
                    'doc': 'physics/doc-b/paper.md',
                    'section': 'Introduction',
                    'sentence': 0,
                    'area': 'physics',
                    'use': 'main',
                    'counts': True,
                    'top_up': [],
                    'fold': 0,
                    'role': r_cell,
                    'marks': m_cells,
                },
                {
                    'doc': 'physics/doc-b/paper.md',
                    'section': 'Introduction',
                    'sentence': 1,
                    'area': 'physics',
                    'use': 'main',
                    'counts': True,
                    'top_up': [],
                    'fold': 0,
                    'role': r_cell,
                    'marks': m_cells,
                },
            ]
            tbl_path = root / 'table_compat.jsonl'
            tbl_path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
            slice_path = root / 'slice_map.json'
            slice_path.write_text(json.dumps({
                'version': 1,
                'counts': {'mv67': 1, 'mv64': 2, 'mv73': 0, 'total': 3},
                'entries': {
                    'biology/doc-a/paper.md\tIntroduction\t0': 'mv67',
                    'physics/doc-b/paper.md\tIntroduction\t0': 'mv64',
                    'physics/doc-b/paper.md\tIntroduction\t1': 'mv64',
                },
            }), encoding='utf-8')

            fold_breakdown, _ = d112p3l._summarize_pooled_3x_by_source(
                tbl_path,
                slice_path,
                roles,
                marks,
                n_folds=1,
                mv67_docs={'biology/doc-a/paper.md'},
                mv73_docs=set(),
            )
            self.assertEqual(fold_breakdown['0']['sections'], 2)

    def test_freeze_verbatim_parity_with_mv75_deterministic_zero_fits_and_privacy_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_3x_fixture(root)
            out_mv75 = root / 'mv75'
            out_a = root / 'mv76_a'
            out_b = root / 'mv76_b'
            rec_a = root / 'prereg_a.json'
            rec_b = root / 'prereg_b.json'

            d112p3.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                out=out_mv75,
                record_path=None,
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res_a = d112p3l.freeze(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    mv73_dir=fx['mv73_dir'],
                    out=out_a,
                    record_path=rec_a,
                    model_dir=fx['model_dir'],
                    mv33_dir=fx['mv33_dir'],
                    mv69_table_compat_path=None,
                    mv74_table_compat_path=None,
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_mv73_sha256=fx['mv73_hashes'],
                    expected_mv74_table_compat_sha256=None,
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )
            res_b = d112p3l.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                out=out_b,
                record_path=rec_b,
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )

            # Verbatim data/fold/slice parity with MV-75
            for name in ('sections_compat.jsonl', 'table_compat.jsonl', 'slice_map.json'):
                self.assertEqual(
                    (out_a / name).read_bytes(),
                    (out_mv75 / name).read_bytes(),
                    f'{name} differs from MV-75',
                )

            # Byte-identical deterministic outputs across runs
            for name in ('sections_compat.jsonl', 'report_compat.json', 'table_compat.jsonl', 'slice_map.json', 'config.json'):
                self.assertEqual((out_a / name).read_bytes(), (out_b / name).read_bytes(), f'{name} not deterministic')
            self.assertEqual(res_a['plan_token_ids_sha256'], res_b['plan_token_ids_sha256'])
            self.assertEqual(res_a['plan_targets_sha256'], res_b['plan_targets_sha256'])

            # Zero fits, zero requests, $0.00 USD, max_with_replacements = 60
            self.assertEqual(res_a['row'], 'MV-76')
            self.assertEqual(res_a['fits_run'], 0)
            self.assertEqual(res_a['requests_sent'], 0)
            self.assertEqual(res_a['cloud_spend_usd'], 0.0)
            self.assertEqual(res_a['planned_fits']['base_final'], 30)
            self.assertEqual(res_a['planned_fits']['max_with_replacements'], 60)

            prereg_text = rec_a.read_text(encoding='utf-8')
            freeze_text = (out_a / 'freeze.json').read_text(encoding='utf-8')
            prereg_obj = json.loads(prereg_text)
            rules = prereg_obj['step2_comparison_rules']
            self.assertEqual(
                rules['subset_bootstrap_seeds'],
                {'mv67_subset': 76100, 'mv64_subset': 76200, 'mv73_subset': 76300, 'pooled_3x': 76100},
            )
            by_name = {c['name']: c for c in rules['comparisons']}
            self.assertEqual(by_name['pooled_3x_vs_mv75']['bootstrap_seed'], 76100)
            self.assertEqual(by_name['mv67_subset_vs_mv75']['bootstrap_seed'], 76100)
            self.assertEqual(by_name['mv64_subset_vs_mv75']['bootstrap_seed'], 76200)
            self.assertEqual(by_name['mv73_subset_vs_mv75']['bootstrap_seed'], 76300)

            # Privacy guard
            combined = '\n'.join([freeze_text, prereg_text, json.dumps(res_a, ensure_ascii=False), buf.getvalue()])
            for forbidden in [
                *fx['doc_ids'], *fx['doc_slugs'], *fx['section_ids'],
                fx['secret_corpus_token'],
                'Private Shared Heading Sentinel 75',
                'Private Extra Heading Sentinel 75',
            ]:
                self.assertNotIn(forbidden, combined, f'forbidden private token leaked: {forbidden}')

    def test_compare_subsets_pooled_3x_vs_mv75_exact_bootstrap_math_and_tamper_checks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_3x_fixture(root)
            out_mv76 = root / 'mv76'
            out_mv75 = root / 'mv75'
            out_mv74 = root / 'mv74'
            out_mv69 = root / 'mv69'
            out_mv68 = root / 'mv68'

            common_3x = dict(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                record_path=None,
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            d112p3l.freeze(out=out_mv76, **common_3x)
            d112p3.freeze(out=out_mv75, **common_3x)
            d112p.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                out=out_mv74,
                record_path=None,
                model_dir=fx['model_dir'],
                mv33_dir=None,
                mv69_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            d112v3.freeze(
                mv67_dir=fx['mv67_dir'],
                out=out_mv69,
                record_path=None,
                model_dir=fx['model_dir'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            d112b.freeze(
                mv64_dir=fx['mv64_dir'],
                out=out_mv68,
                record_path=None,
                model_dir=fx['model_dir'],
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )

            plan76, sha76 = mtm._planned(out_mv76)
            plan75, sha75 = mtm._planned(out_mv75)
            plan74, sha74 = mtm._planned(out_mv74)
            plan69, sha69 = mtm._planned(out_mv69)
            plan68, sha68 = mtm._planned(out_mv68)

            _write_predictions_pair(out_mv76, plan76, sha76, accuracy=0.98, seed=21)
            _write_predictions_pair(out_mv75, plan75, sha75, accuracy=0.60, seed=22)
            _write_predictions_pair(out_mv74, plan74, sha74, accuracy=0.55, seed=23)
            _write_predictions_pair(out_mv69, plan69, sha69, accuracy=0.40, seed=24)
            _write_predictions_pair(out_mv68, plan68, sha68, accuracy=1.00, seed=25)

            cmp_out = root / 'subset_compare.json'
            res = d112p3l.compare_subsets(
                pooled_dir=out_mv76,
                mv69_dir=out_mv69,
                mv68_dir=out_mv68,
                mv74_dir=out_mv74,
                mv75_dir=out_mv75,
                bootstrap_draws=150,
                out_path=cmp_out,
            )

            serialized = json.dumps(res, allow_nan=False)
            for forbidden in [*fx['doc_ids'], *fx['doc_slugs'], *fx['section_ids'], fx['secret_corpus_token']]:
                self.assertNotIn(forbidden, serialized)
            self.assertTrue(cmp_out.is_file())

            # Check pooled_3x_vs_mv75 exact bootstrap math against independent recomputation
            p3_cmp = res['comparisons']['pooled_3x_vs_mv75']
            self.assertEqual(p3_cmp['slice'], 'pooled_3x')
            self.assertTrue(p3_cmp['folds_identical'])
            self.assertEqual(p3_cmp['bootstrap_seed'], 76100)
            self.assertEqual(p3_cmp['documents'], 10)
            self.assertGreater(p3_cmp['metrics']['shared__role']['delta']['figure'], 0.0)

            slice_entries = json.loads((out_mv76 / 'slice_map.json').read_text(encoding='utf-8'))['entries']
            idx76 = d112p._plan_key_to_index(plan76)
            idx75 = d112p._plan_key_to_index(plan75)
            eval_docs, eval_truth, p_idx, b_idx = [], [], [], []
            for k_str in slice_entries:
                doc, sec, sent_s = k_str.split('\t')
                key = (doc, sec, int(sent_s))
                g76, g75 = idx76[key], idx75[key]
                if not plan76.eval_mask[g76]:
                    continue
                t76, t75 = plan76.truth['role'][g76], plan75.truth['role'][g75]
                if t76 is None or t75 is None:
                    continue
                eval_docs.append(doc)
                eval_truth.append(t76)
                p_idx.append(g76)
                b_idx.append(g75)
            with (
                np.load(out_mv76 / 'predictions.npz') as npz76,
                np.load(out_mv75 / 'predictions.npz') as npz75,
            ):
                p_preds = mtm._predicted_classes(npz76['shared__role'][:, p_idx, :].mean(axis=0), plan76.head_classes['role'])
                b_preds = mtm._predicted_classes(npz75['shared__role'][:, b_idx, :].mean(axis=0), plan75.head_classes['role'])
            indep = _independent_paired_bootstrap(eval_docs, p_preds, b_preds, eval_truth, draws=150, seed=76100)
            for field in ('pooled', 'baseline', 'delta'):
                self.assertAlmostEqual(
                    p3_cmp['metrics']['shared__role'][field]['figure'],
                    indep[field]['figure'],
                    places=12,
                )
                self.assertAlmostEqual(
                    p3_cmp['metrics']['shared__role'][field]['interval'][0],
                    indep[field]['interval'][0],
                    places=12,
                )
                self.assertAlmostEqual(
                    p3_cmp['metrics']['shared__role'][field]['interval'][1],
                    indep[field]['interval'][1],
                    places=12,
                )

            # Check all 4 MV-75 comparisons + MV-74 + MV-69 + MV-68 + standalone MV-73
            for key, expected_seed, expect_pos in (
                ('mv67_subset_vs_mv75', 76100, True),
                ('mv64_subset_vs_mv75', 76200, True),
                ('mv73_subset_vs_mv75', 76300, True),
                ('mv67_subset_vs_mv74', 76100, True),
                ('mv64_subset_vs_mv74', 76200, True),
                ('mv67_subset_vs_mv69', 76100, True),
                ('mv64_subset_vs_mv68', 76200, False),
            ):
                blk = res['comparisons'][key]
                self.assertEqual(blk['bootstrap_seed'], expected_seed)
                delta = blk['metrics']['shared__role']['delta']['figure']
                if expect_pos:
                    self.assertGreater(delta, 0.0, f'expected positive delta for {key}')
                else:
                    self.assertLess(delta, 0.0, f'expected negative delta for {key}')

            s73 = res['comparisons']['mv73_subset']
            self.assertEqual(s73['bootstrap_seed'], 76300)
            self.assertGreater(s73['metrics']['shared__role']['figure'], 0.5)
            for m in fx['mark_names']:
                self.assertTrue(math.isfinite(s73['metrics'][f'shared__{m}']['figure']))

            # Negative tamper checks on predictions.json (sha256 mismatch & incomplete)
            meta_path = out_mv75 / 'predictions.json'
            orig_meta = meta_path.read_text(encoding='utf-8')
            tampered = json.loads(orig_meta)
            tampered['predictions_sha256'] = '0' * 64
            meta_path.write_text(json.dumps(tampered), encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                d112p3l.compare_subsets(
                    pooled_dir=out_mv76,
                    mv69_dir=out_mv69,
                    mv68_dir=out_mv68,
                    mv75_dir=out_mv75,
                    bootstrap_draws=50,
                )
            self.assertIn('predictions.json', str(ctx.exception).lower())

            tampered2 = json.loads(orig_meta)
            tampered2['complete'] = False
            meta_path.write_text(json.dumps(tampered2), encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                d112p3l.compare_subsets(
                    pooled_dir=out_mv76,
                    mv69_dir=out_mv69,
                    mv68_dir=out_mv68,
                    mv75_dir=out_mv75,
                    bootstrap_draws=50,
                )
            self.assertIn('complete', str(ctx.exception).lower())

    def test_cli_freeze_and_compare_forward_arguments(self):
        fake_freeze = {'row': 'MV-76', 'fits_run': 0, 'requests_sent': 0}
        buf = io.StringIO()
        with mock.patch.object(d112p3l, 'freeze', return_value=fake_freeze) as m_freeze:
            with contextlib.redirect_stdout(buf):
                rc = d112p3l.main(['freeze', '--out', '/tmp/mv76-cli-smoke'])
        self.assertEqual(rc, 0)
        m_freeze.assert_called_once_with(
            mv64_dir=d112p3l.MV64_DIR,
            mv67_dir=d112p3l.MV67_DIR,
            mv73_dir=d112p3l.MV73_DIR,
            out=Path('/tmp/mv76-cli-smoke'),
            record_path=d112p3l.RECORD,
            model_dir=d112p3l.MODERNBERT_LARGE_DIR,
            mv33_dir=d112p3l.MV33_DIR,
            mv69_table_compat_path=d112p3l.MV69_DIR / 'table_compat.jsonl',
            mv74_table_compat_path=d112p3l.MV74_DIR / 'table_compat.jsonl',
        )
        self.assertEqual(json.loads(buf.getvalue()), fake_freeze)

        fake_cmp = {'row': 'MV-76', 'comparisons': {}}
        buf2 = io.StringIO()
        with mock.patch.object(d112p3l, 'compare_subsets', return_value=fake_cmp) as m_cmp:
            with contextlib.redirect_stdout(buf2):
                rc2 = d112p3l.main([
                    'compare',
                    '--out', '/tmp/mv76-cli-smoke',
                    '--mv74-dir', '/tmp/mv74-cli-smoke',
                    '--mv75-dir', '/tmp/mv75-cli-smoke',
                    '--write', '/tmp/mv76-cmp.json',
                ])
        self.assertEqual(rc2, 0)
        m_cmp.assert_called_once_with(
            pooled_dir=Path('/tmp/mv76-cli-smoke'),
            mv69_dir=d112p3l.MV69_DIR,
            mv68_dir=d112p3l.MV68_DIR,
            mv74_dir=Path('/tmp/mv74-cli-smoke'),
            mv75_dir=Path('/tmp/mv75-cli-smoke'),
            bootstrap_draws=2000,
            out_path=Path('/tmp/mv76-cmp.json'),
        )
        self.assertEqual(json.loads(buf2.getvalue()), fake_cmp)


if __name__ == '__main__':
    unittest.main()
