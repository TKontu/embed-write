"""Unit tests for MV-141 (D-171): blind public OOD-01 collapse check of the MV-135 production bundle.

All tests run on synthetic in-memory / temporary data only, with sockets blocked so no network or
gateway call is ever possible.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import socket
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d159_mv135_production as prod
from experiments import d171_mv141_prod_ood_check as m141
from experiments import move_tagger_multi as mtm


def _make_synthetic_env(root: Path, *, overlap_test_half: bool = False, overlap_discovery: bool = False) -> m141.At:
    """Build a minimal synthetic workspace for MV-141 end-to-end tests (no real data, no torch)."""
    out = root / 'mv141'
    bundle_dir = root / 'bundle'
    ood_dir = root / 'ood'
    docs_dir = root / 'docs' / 'discovery'
    for d in (bundle_dir, ood_dir, docs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Upstream records (synthetic text only)
    for name in m141.UPSTREAM_RECORDS:
        (docs_dir / name).write_text(f'# synthetic {name}\n', encoding='utf-8')

    # Synthetic bundle (kind='toy' avoids HF tokenizer/weights dependency in unit tests)
    weights_path = bundle_dir / 'model.safetensors'
    weights_path.write_bytes(b'synthetic-weights-bytes')
    calibration = {
        'schema': 'mv122-calibration/1',
        'temperatures': {h: (m141.EXPECTED_ROLE_TEMP if h == 'role' else 1.25) for h in m141.HEADS},
        'role_accept_tau': m141.EXPECTED_ROLE_TAU,
        'mark_thresholds': {m: 0.45 for m in m141.MARKS},
        'heads': {h: {'delta_nll': -0.01} for h in m141.HEADS},
    }
    mtm._atomic_json(bundle_dir / 'calibration.json', calibration)
    files = {
        'model.safetensors': mtm._sha256_file(weights_path),
        'calibration.json': mtm._sha256_file(bundle_dir / 'calibration.json'),
    }
    heads_read = {
        h: {'reading': ('usable' if h == 'states_own_conclusion' else 'kept'), 'shown': True}
        for h in m141.HEADS
    }
    manifest = {
        'schema': prod.BUNDLE_SCHEMA,
        'row': 'MV-135',
        'disclaimer': 'synthetic',
        'limits': ['synthetic'],
        'roles': list(mv122.ROLES),
        'role_classes': list(mv122.ROLE_CLASSES),
        'marks': list(m141.MARKS),
        'heads': list(m141.HEADS),
        'heads_read': heads_read,
        'no_head': {},
        'basis': {},
        'encoder': {'kind': 'tiny', 'precision': 'fp32', 'vocab_size': 64, 'hidden_size': 16},
        'input': {'max_tokens': 64, 'include_heading_and_para_marks': True},
        'dropout': 0.1,
        'files': files,
        'freeze_sha256': '0' * 64,
        'seed': 135101,
        'topup_used': False,
        'code_sha256': {},
    }
    manifest['bundle_sha256'] = mtm._sha256_obj(manifest)
    mtm._atomic_json(bundle_dir / 'bundle_manifest.json', manifest)

    # Synthetic mv40 freeze (2 locked test_half docs) and discovery table (2 training docs)
    test_docs = ['test_doc_0', 'test_doc_1']
    disc_docs = ['disc_doc_0', 'disc_doc_1']
    mtm._atomic_json(
        root / 'mv40_freeze.json',
        {'test': {'order': [{'section': [d, 's0']} for d in test_docs]}},
    )
    with (root / 'discovery_table.jsonl').open('w', encoding='utf-8') as fh:
        for d in disc_docs:
            fh.write(json.dumps({'doc': d, 'section': 's0', 'sentence': 0}) + '\n')

    # Synthetic public docs: 4 docs (2 arxiv, 2 gutenberg), 4 sentences each = 16 sentences
    pub_docs = ['pub_arxiv_0', 'pub_arxiv_1', 'pub_book_0', 'pub_book_1']
    if overlap_test_half:
        pub_docs[0] = test_docs[0]
    if overlap_discovery:
        pub_docs[1] = disc_docs[0]

    roles = list(m141.ROLE_CLASSES)
    sections_lines = []
    stretches = []
    table_lines = []
    for d_idx, doc in enumerate(pub_docs):
        source = 'arxiv' if d_idx < 2 else 'gutenberg'
        sents = [f'synthetic sentence {d_idx} {i}.' for i in range(4)]
        sections_lines.append(json.dumps({
            'doc': doc,
            'section': 'sec0',
            'paragraphs': [{'frame': sents}],
        }))
        stretches.append({'doc': doc, 'section': 'sec0', 'start': 0, 'end': 4})
        for i in range(4):
            role_label = roles[(d_idx * 4 + i) % len(roles)]
            # Make 1 sentence per doc a reader disagreement on role
            if i == 3:
                role_cell = {'A': role_label, 'B': roles[(d_idx * 4 + i + 1) % len(roles)], 'soft': {role_label: 0.5}}
            else:
                role_cell = {'A': role_label, 'B': role_label, 'soft': {role_label: 1.0}}
            marks = {}
            for m_idx, m in enumerate(m141.MARKS):
                val = 'yes' if ((d_idx + i + m_idx) % 2 == 0) else 'no'
                marks[m] = {'A': val, 'B': val, 'soft': 1.0 if val == 'yes' else 0.0}
            table_lines.append(json.dumps({
                'doc': doc,
                'section': 'sec0',
                'sentence': i,
                'area': source,
                'source': source,
                'use': 'main',
                'counts': False,
                'top_up': [],
                'fold': None,
                'training': 'never',
                'role': role_cell,
                'marks': marks,
            }))

    (ood_dir / 'sections.jsonl').write_text('\n'.join(sections_lines) + '\n', encoding='utf-8')
    mtm._atomic_json(ood_dir / 'eval_plan.json', {'stretches': stretches})
    table_public = root / 'table-public.jsonl'
    table_public.write_text('\n'.join(table_lines) + '\n', encoding='utf-8')

    return m141.At(
        out=out,
        bundle_dir=bundle_dir,
        table_public=table_public,
        ood_dir=ood_dir,
        mv40_freeze=root / 'mv40_freeze.json',
        discovery_table=root / 'discovery_table.jsonl',
        docs_dir=docs_dir,
        repo=m141.REPO,
        expected_bundle_sha256=manifest['bundle_sha256'],
        expected_test_half_docs=len(test_docs),
        expected_discovery_docs=len(disc_docs),
        expected_public_docs=len(pub_docs),
        expected_public_sentences=len(table_lines),
    )


class _FakeBundleEngine:
    """Deterministic fake serve engine returning high-confidence matching or collapsed probabilities."""

    def __init__(self, shim, bundle_dir: Path, device=None, *, collapse_role: bool = False):
        self.shim = shim
        self.bundle_dir = Path(bundle_dir)
        self.device = device or 'cpu'
        self.precision = 'fp32'
        self.card = 'synthetic-cpu'
        self.collapse_role = collapse_role
        self._sent_cursor = 0

    def load(self, weights_path: Path):
        if not Path(weights_path).is_file():
            raise FileNotFoundError(weights_path)
        self._sent_cursor = 0
        return {'loaded': str(weights_path)}

    def probabilities(self, net, units: list) -> dict[str, list[np.ndarray]]:
        out = {h: [] for h in self.shim.active_heads}
        n_roles = len(m141.ROLE_CLASSES)
        for u in units:
            n_s = len(u['marks'])
            role_p = np.full((n_s, n_roles), 0.0025, dtype=np.float32)
            for j in range(n_s):
                idx = self._sent_cursor + j
                if self.collapse_role:
                    role_p[j, 0] = 0.98
                else:
                    role_p[j, idx % n_roles] = 0.98
            role_p /= role_p.sum(axis=1, keepdims=True)
            out['role'].append(role_p)
            for m_idx, m in enumerate(m141.MARKS):
                mp = np.zeros((n_s, 2), dtype=np.float32)
                for j in range(n_s):
                    idx = self._sent_cursor + j
                    d_idx, i = divmod(idx, 4)
                    is_yes = ((d_idx + i + m_idx) % 2 == 0)
                    mp[j] = [0.05, 0.95] if is_yes else [0.95, 0.05]
                out[m].append(mp)
            self._sent_cursor += n_s
        return out

    def peak_vram_mb(self):
        return None


class TestMV141ProdOodCheck(unittest.TestCase):
    def setUp(self):
        # Block all network sockets so no test can ever touch the network or llama-swap.
        self._sock_patcher = mock.patch.object(
            socket, 'socket', side_effect=AssertionError('network sockets are blocked in tests')
        )
        self._sock_patcher.start()
        self.addCleanup(self._sock_patcher.stop)

    # --- Verdict tests (every branch & boundary, D-171 verbatim) ---

    def _good_marks(self, **overrides) -> dict[str, float | None]:
        base = {m: 0.82 for m in m141.MARKS}
        base.update(overrides)
        return base

    def test_verdict_no_collapse_detected_and_exact_boundaries(self):
        # Exact passing boundaries: role_kappa=0.65, states_own_conclusion=0.75, min mark=0.25, E=0.13
        marks = self._good_marks(hedged=0.25, states_own_conclusion=0.75)
        res = m141.evaluate_verdict(
            role_kappa=0.65,
            mark_f1s=marks,
            calibrated_error_accepted=0.13,
            n_accepted_agreed=100,
        )
        self.assertEqual(res['verdict'], m141.NO_COLLAPSE)
        self.assertIn('MV-123', res['leads_to'])

    def test_verdict_collapsed_on_role_kappa_below_055(self):
        res = m141.evaluate_verdict(
            role_kappa=0.549999,
            mark_f1s=self._good_marks(),
            calibrated_error_accepted=0.08,
            n_accepted_agreed=100,
        )
        self.assertEqual(res['verdict'], m141.COLLAPSED)
        self.assertIn('role_kappa', ' '.join(res['reasons']))

    def test_verdict_role_kappa_at_055_is_borderline_not_collapsed(self):
        res = m141.evaluate_verdict(
            role_kappa=0.55,
            mark_f1s=self._good_marks(),
            calibrated_error_accepted=0.08,
            n_accepted_agreed=100,
        )
        self.assertEqual(res['verdict'], m141.BORDERLINE)

    def test_verdict_collapsed_on_any_mark_f1_below_025(self):
        for mark in m141.MARKS:
            res = m141.evaluate_verdict(
                role_kappa=0.72,
                mark_f1s=self._good_marks(**{mark: 0.249999}),
                calibrated_error_accepted=0.08,
                n_accepted_agreed=100,
            )
            self.assertEqual(res['verdict'], m141.COLLAPSED, f'failed for mark {mark}')

    def test_verdict_collapsed_on_error_accepted_ge_020(self):
        res = m141.evaluate_verdict(
            role_kappa=0.72,
            mark_f1s=self._good_marks(),
            calibrated_error_accepted=0.20,
            n_accepted_agreed=100,
        )
        self.assertEqual(res['verdict'], m141.COLLAPSED)

    def test_verdict_borderline_on_error_between_013_and_020(self):
        res = m141.evaluate_verdict(
            role_kappa=0.72,
            mark_f1s=self._good_marks(),
            calibrated_error_accepted=0.1301,
            n_accepted_agreed=100,
        )
        self.assertEqual(res['verdict'], m141.BORDERLINE)

    def test_verdict_borderline_on_states_own_conclusion_between_025_and_075(self):
        res = m141.evaluate_verdict(
            role_kappa=0.72,
            mark_f1s=self._good_marks(states_own_conclusion=0.7499),
            calibrated_error_accepted=0.08,
            n_accepted_agreed=100,
        )
        self.assertEqual(res['verdict'], m141.BORDERLINE)

    def test_verdict_fail_closed_on_nan_none_missing_and_zero_accepted(self):
        # NaN role_kappa
        self.assertEqual(
            m141.evaluate_verdict(
                role_kappa=float('nan'),
                mark_f1s=self._good_marks(),
                calibrated_error_accepted=0.08,
                n_accepted_agreed=100,
            )['verdict'],
            m141.COLLAPSED,
        )
        # None / NaN mark F1
        self.assertEqual(
            m141.evaluate_verdict(
                role_kappa=0.72,
                mark_f1s=self._good_marks(quantified=float('nan')),
                calibrated_error_accepted=0.08,
                n_accepted_agreed=100,
            )['verdict'],
            m141.COLLAPSED,
        )
        # Missing mark head
        incomplete = self._good_marks()
        del incomplete['hedged']
        self.assertEqual(
            m141.evaluate_verdict(
                role_kappa=0.72,
                mark_f1s=incomplete,
                calibrated_error_accepted=0.08,
                n_accepted_agreed=100,
            )['verdict'],
            m141.COLLAPSED,
        )
        # 0 accepted roles or NaN error_accepted
        self.assertEqual(
            m141.evaluate_verdict(
                role_kappa=0.72,
                mark_f1s=self._good_marks(),
                calibrated_error_accepted=0.08,
                n_accepted_agreed=0,
            )['verdict'],
            m141.COLLAPSED,
        )
        self.assertEqual(
            m141.evaluate_verdict(
                role_kappa=0.72,
                mark_f1s=self._good_marks(),
                calibrated_error_accepted=float('nan'),
                n_accepted_agreed=10,
            )['verdict'],
            m141.COLLAPSED,
        )

    # --- Freeze, verify-freeze, tamper, and isolation refusal tests ---

    def test_freeze_and_verify_freeze_clean_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_env(Path(tmp))
            first = m141.freeze(at)
            second = m141.freeze(at)
            self.assertEqual(first['freeze_sha256'], second['freeze_sha256'])
            vf = m141.verify_freeze(at)
            self.assertTrue(vf['ok'])
            self.assertEqual(vf['files'], ['freeze.json'])
            self.assertEqual(vf['isolation']['test_half_overlap'], 0)
            self.assertEqual(vf['isolation']['discovery_overlap'], 0)

    def test_verify_freeze_refuses_tamper_and_unexpected_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_env(Path(tmp))
            m141.freeze(at)

            # Unexpected file in output folder
            extra = at.out / 'stray.txt'
            extra.write_text('oops', encoding='utf-8')
            with self.assertRaises(SystemExit):
                m141.verify_freeze(at)
            extra.unlink()
            self.assertTrue(m141.verify_freeze(at)['ok'])

            # Tamper upstream record
            rec = at.docs_dir / m141.UPSTREAM_RECORDS[0]
            orig_rec = rec.read_text(encoding='utf-8')
            rec.write_text(orig_rec + 'tamper\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                m141.verify_freeze(at)
            rec.write_text(orig_rec, encoding='utf-8')
            self.assertTrue(m141.verify_freeze(at)['ok'])

            # Tamper bundle weights
            weights = at.bundle_dir / 'model.safetensors'
            orig_w = weights.read_bytes()
            weights.write_bytes(orig_w + b'X')
            with self.assertRaises(SystemExit):
                m141.verify_freeze(at)
            weights.write_bytes(orig_w)
            self.assertTrue(m141.verify_freeze(at)['ok'])

            # Tamper table-public.jsonl
            orig_t = at.table_public.read_bytes()
            at.table_public.write_bytes(orig_t + b'\n')
            with self.assertRaises(SystemExit):
                m141.verify_freeze(at)
            at.table_public.write_bytes(orig_t)
            self.assertTrue(m141.verify_freeze(at)['ok'])

    def test_isolation_refuses_test_half_and_discovery_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            at_th = _make_synthetic_env(Path(tmp) / 'th', overlap_test_half=True)
            with self.assertRaises(SystemExit) as ctx:
                m141.freeze(at_th)
            self.assertIn('test_half', str(ctx.exception))

            at_disc = _make_synthetic_env(Path(tmp) / 'disc', overlap_discovery=True)
            with self.assertRaises(SystemExit) as ctx:
                m141.freeze(at_disc)
            self.assertIn('discovery', str(ctx.exception))

    # --- Synthetic end-to-end score + evaluate + deterministic bootstrap ---

    def test_synthetic_score_and_evaluate_no_collapse_and_deterministic_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_env(Path(tmp))
            m141.freeze(at)
            meta = m141.score(at, engine_factory=_FakeBundleEngine, device='cpu')
            self.assertEqual(meta['n_sentences'], 16)
            self.assertTrue((at.out / 'predictions.npz').is_file())
            self.assertTrue((at.out / 'score_meta.json').is_file())

            # Without --allow-step2, verify_freeze must refuse now that step 2 outputs exist
            with self.assertRaises(SystemExit):
                m141.verify_freeze(at, allow_step2=False)
            self.assertTrue(m141.verify_freeze(at, allow_step2=True)['ok'])

            res1 = m141.evaluate(at, draws=50, seed=141001)
            self.assertEqual(res1['verdict']['verdict'], m141.NO_COLLAPSE)
            self.assertAlmostEqual(res1['role']['kappa'], 1.0, places=6)
            self.assertAlmostEqual(res1['role']['macro_f1'], 1.0, places=6)
            self.assertAlmostEqual(res1['role']['calibrated_error_accepted'], 0.0, places=6)
            self.assertEqual(res1['role']['n_agreed_roles'], 12)
            self.assertIn('arxiv', res1['by_stratum'])
            self.assertIn('gutenberg', res1['by_stratum'])
            self.assertIn('states_own_conclusion', res1['marks'])
            self.assertEqual(res1['states_own_conclusion']['f1'], res1['marks']['states_own_conclusion']['f1'])
            self.assertIn('mv135_reference', res1)

            # Re-evaluating into same folder refuses; removing results.json reproduces identical bootstrap CIs
            with self.assertRaises(SystemExit):
                m141.evaluate(at, draws=50, seed=141001)
            (at.out / 'results.json').unlink()
            res2 = m141.evaluate(at, draws=50, seed=141001)
            self.assertEqual(res1['role'], res2['role'])
            self.assertEqual(res1['marks'], res2['marks'])

    def test_synthetic_score_and_evaluate_collapsed_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_env(Path(tmp))
            m141.freeze(at)
            m141.score(
                at,
                engine_factory=lambda shim, bdir, device=None: _FakeBundleEngine(
                    shim, bdir, device=device, collapse_role=True
                ),
                device='cpu',
            )
            res = m141.evaluate(at, draws=50, seed=141001)
            self.assertEqual(res['verdict']['verdict'], m141.COLLAPSED)
            self.assertLess(res['role']['kappa'], 0.55)

    def test_score_refuses_without_valid_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_env(Path(tmp))
            with self.assertRaises(SystemExit):
                m141.score(at, engine_factory=_FakeBundleEngine, device='cpu')

    def test_evaluate_refuses_tampered_predictions_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            at = _make_synthetic_env(Path(tmp))
            m141.freeze(at)
            m141.score(at, engine_factory=_FakeBundleEngine, device='cpu')
            npz_path = at.out / 'predictions.npz'
            npz_path.write_bytes(npz_path.read_bytes() + b'tamper')
            with self.assertRaises(SystemExit) as ctx:
                m141.evaluate(at, draws=20, seed=141001)
            self.assertIn('predictions.npz', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
