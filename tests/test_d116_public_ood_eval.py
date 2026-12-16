"""Offline TDD unit tests for OOD-01 (D-116 cross-domain public OOD evaluation)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import d116_public_ood_eval as ood


def _make_synthetic_corpus(base: Path) -> tuple[Path, Path, Path]:
    """Build a small deterministic synthetic 8-domain OOD pool + mock MV-84 dir."""
    out = base / 'output' / 'public-ood-eval'
    mv84 = base / 'output' / 'moves' / 'mv84-r313'
    prereg = base / 'prereg' / 'd116_public_ood_eval.json'
    out.mkdir(parents=True, exist_ok=True)
    mv84.mkdir(parents=True, exist_ok=True)
    prereg.parent.mkdir(parents=True, exist_ok=True)

    # Create mock MV-84 checkpoints (15 files x 2) + config.json + results.json
    cfg = {
        'encoder': {
            'kind': 'hf',
            'model_dir': str(base / 'mock-model'),
            'attention': 'sdpa',
            'precision': 'bf16',
        },
        'input': {'max_tokens': 2048, 'include_heading_and_para_marks': False},
        'heads': {'active': list(ood.ACTIVE_HEADS)},
        'arms': ['shared'],
        'training': {'dropout': 0.1, 'seeds': [84001, 84002, 84003]},
    }
    (mv84 / 'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    res = {
        'row': 'MV-58',
        'complete': True,
        'heads': {
            h: {'arms': {'shared': {'figure': 0.75, 'interval': [0.70, 0.80]}}}
            for h in ood.ACTIVE_HEADS
        },
        'mark_thresholds': {m: 0.35 for m in ood.D112_V3_MARKS},
    }
    (mv84 / 'results.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    for fold in range(5):
        fdir = mv84 / f'fold-{fold}'
        fdir.mkdir(parents=True, exist_ok=True)
        for seed in (84001, 84002, 84003):
            (fdir / f'shared-s{seed}.safetensors').write_bytes(f'fake-ckpt-{fold}-{seed}'.encode())
            (fdir / f'shared-s{seed}.json').write_text(
                json.dumps({'fold': fold, 'seed': seed, 'arm': 'shared'}), encoding='utf-8'
            )

    # Build synthetic 8-domain pool (2 docs per stratum = 16 docs, 4 sections x 30 sents = 120 sents/doc)
    docs_manifest = []
    sections_rows = []
    for stratum, meta in ood.DOMAIN_STRATA.items():
        super_domain = meta['super_domain']
        source_kind = meta['source']
        for d_idx in range(2):
            doc_id = f'{stratum}_doc{d_idx + 1}'
            raw_dir = out / 'raw'
            raw_dir.mkdir(parents=True, exist_ok=True)
            raw_file = raw_dir / f'{doc_id}.txt'
            raw_bytes = f'Synthetic public text for {doc_id}.\n'.encode('utf-8')
            raw_file.write_bytes(raw_bytes)
            doc_sents = 0
            for s_idx in range(4):
                sec_id = f'sec-{s_idx + 1}'
                paras = []
                for p_idx in range(3):
                    frame = [
                        f'Sentence {s_idx}-{p_idx}-{k} in {doc_id} discusses empirical observations.'
                        for k in range(10)
                    ]
                    doc_sents += len(frame)
                    paras.append({'paragraph': p_idx, 'frame': frame})
                sections_rows.append({
                    'doc': doc_id,
                    'domain': stratum,
                    'super_domain': super_domain,
                    'source': source_kind,
                    'section': sec_id,
                    'heading': f'Section {s_idx + 1}',
                    'paragraphs': paras,
                })
            docs_manifest.append({
                'doc_id': doc_id,
                'domain': stratum,
                'super_domain': super_domain,
                'source': source_kind,
                'source_id': f'synth-{doc_id}',
                'title': f'Synthetic Work {doc_id}',
                'url': f'https://example.org/{doc_id}',
                'license': 'CC BY 4.0' if source_kind == 'arxiv' else 'Public Domain (Project Gutenberg)',
                'license_url': (
                    'https://creativecommons.org/licenses/by/4.0/'
                    if source_kind == 'arxiv'
                    else 'https://www.gutenberg.org/policy/license.html'
                ),
                'verified_utc': '2026-12-16T15:00:00+00:00',
                'raw_path': f'raw/{doc_id}.txt',
                'raw_sha256': hashlib.sha256(raw_bytes).hexdigest(),
                'clean_sha256': hashlib.sha256(doc_id.encode()).hexdigest(),
                'n_sections': 4,
                'n_sentences': doc_sents,
            })

    with (out / 'sections.jsonl').open('w', encoding='utf-8') as f:
        for row in sections_rows:
            f.write(json.dumps(row) + '\n')

    manifest = {
        'row': ood.ROW,
        'decision': ood.DECISION,
        'version': ood.VERSION,
        'documents': docs_manifest,
        'sections_sha256': ood._sha256_file(out / 'sections.jsonl'),
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return out, mv84, prereg


class D116PublicOodEvalTest(unittest.TestCase):
    def test_fetch_refuses_without_allow_network(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / 'public-ood-eval'
            with self.assertRaises(SystemExit) as ctx:
                ood.fetch(out=out, allow_network=False)
            self.assertIn('--allow-network', str(ctx.exception))
            with self.assertRaises(SystemExit):
                ood.main(['fetch', '--out', str(out)])

    def test_arxiv_license_verifier_accepts_permissive_and_rejects_restricted(self) -> None:
        cc_by = '<div class="abs-license"><a href="http://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></div>'
        cc_bysa = '<div class="abs-license"><a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a></div>'
        cc0 = '<div class="abs-license"><a href="https://creativecommons.org/publicdomain/zero/1.0/">CC0 1.0</a></div>'
        pd = '<div class="abs-license"><a href="https://creativecommons.org/publicdomain/mark/1.0/">Public Domain</a></div>'

        for html, expected_code in (
            (cc_by, 'CC BY 4.0'),
            (cc_bysa, 'CC BY-SA 4.0'),
            (cc0, 'CC0'),
            (pd, 'publicdomain'),
        ):
            info = ood.verify_arxiv_license(html)
            self.assertIsNotNone(info)
            self.assertEqual(info['license'], expected_code)
            self.assertTrue(info['license_url'].startswith('http'))

        rejected_cases = [
            '<div class="abs-license"><a href="http://arxiv.org/licenses/nonexclusive-distrib/1.0/">arXiv non-exclusive</a></div>',
            '<div class="abs-license"><a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a></div>',
            '<div class="abs-license"><a href="https://creativecommons.org/licenses/by-nd/4.0/">CC BY-ND 4.0</a></div>',
            '<html><body>No license div at all</body></html>',
        ]
        for html in rejected_cases:
            self.assertIsNone(ood.verify_arxiv_license(html), msg=html)

    def test_gutenberg_stripper_and_segmentation(self) -> None:
        raw = (
            'The Project Gutenberg eBook of Sample Treatise\n'
            'Header license boilerplate.\n'
            '*** START OF THE PROJECT GUTENBERG EBOOK SAMPLE TREATISE ***\n\n'
            'CHAPTER I.\n\n'
            'The first paragraph states a clear premise. It adds a second sentence with Dr. Smith.\n\n'
            'The second paragraph elaborates further. It provides another empirical example.\n\n'
            'CHAPTER II.\n\n'
            'A later chapter examines institutional incentives. It contrasts two competing theories.\n\n'
            '*** END OF THE PROJECT GUTENBERG EBOOK SAMPLE TREATISE ***\n'
            'Footer Project Gutenberg legal text.\n'
        )
        body = ood.strip_gutenberg_boilerplate(raw)
        self.assertNotIn('Header license boilerplate', body)
        self.assertNotIn('Footer Project Gutenberg legal text', body)
        self.assertIn('CHAPTER I.', body)

        secs = ood.segment_gutenberg_text(body, doc_id='guten_test')
        self.assertGreaterEqual(len(secs), 2)
        all_sents = [s for sec in secs for p in sec['paragraphs'] for s in p['frame']]
        self.assertIn('It adds a second sentence with Dr. Smith.', all_sents)
        self.assertGreaterEqual(len(all_sents), 6)

        with self.assertRaises(ValueError):
            ood.strip_gutenberg_boilerplate('No start or end markers here.')

    def test_deterministic_stretch_selection_and_step1_blindness(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out, mv84, prereg = _make_synthetic_corpus(base)

            # Assert freeze never calls np.load and never imports torch
            orig_torch = sys.modules.pop('torch', None)
            try:
                with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                    res = ood.freeze(
                        out=out,
                        mv84_dir=mv84,
                        record_path=prereg,
                        min_docs=16,
                        min_per_stratum=2,
                        target_sents_per_doc=84,
                    )
                self.assertNotIn('torch', sys.modules)
            finally:
                if orig_torch is not None:
                    sys.modules['torch'] = orig_torch

            self.assertFalse(res['step2_run'])
            self.assertEqual(res['cloud_spend_usd'], 0.0)
            self.assertEqual(res['population']['n_documents'], 16)
            self.assertEqual(res['population']['n_domains'], 8)

            plan = json.loads((out / 'eval_plan.json').read_text(encoding='utf-8'))
            seen_keys = set()
            by_doc: dict[str, int] = {}
            for stretch in plan['stretches']:
                doc = stretch['doc']
                sec = stretch['section']
                a, b = stretch['start'], stretch['end']
                self.assertLess(a, b)
                for idx in range(a, b):
                    key = (doc, sec, idx)
                    self.assertNotIn(key, seen_keys, msg=f'Duplicate/overlapping sentence {key}')
                    seen_keys.add(key)
                by_doc[doc] = by_doc.get(doc, 0) + (b - a)
            for doc, cnt in by_doc.items():
                self.assertGreaterEqual(cnt, 70, msg=doc)
                self.assertLessEqual(cnt, 100, msg=doc)

            # verify-freeze succeeds on clean freeze
            vf = ood.verify_freeze(out=out, mv84_dir=mv84, record_path=prereg)
            self.assertTrue(vf['ok'])

            # Determinism check: identical stretches on re-selection
            secs = ood._read_jsonl(out / 'sections.jsonl', 'sections.jsonl')
            sel1 = ood.select_eval_stretches(secs, target_per_doc=84, seed=ood.STRETCH_SEED)
            sel2 = ood.select_eval_stretches(secs, target_per_doc=84, seed=ood.STRETCH_SEED)
            self.assertEqual(sel1, sel2)

    def test_freeze_rejects_private_corpus_overlap_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            input_dir = base / 'input'
            input_dir.mkdir()
            with self.assertRaises(SystemExit):
                ood._assert_disjoint_output_dir(input_dir, private_roots=(input_dir,))

    def test_score_offline_env_and_loading_guards(self) -> None:
        captured_kwargs: dict = {}

        class _FakeEncoder:
            def __init__(self, use_kernels: bool = False):
                self.use_kernels = use_kernels
                self.config = types.SimpleNamespace(hidden_size=8)

        def _make_fake_transformers(missing=None, mismatched=None, use_kernels=False):
            mod = types.ModuleType('transformers')

            class _FakeAutoModel:
                @staticmethod
                def from_pretrained(model_dir, **kwargs):
                    captured_kwargs.clear()
                    captured_kwargs.update(kwargs)
                    captured_kwargs['_env'] = {
                        'HF_HUB_OFFLINE': os.environ.get('HF_HUB_OFFLINE'),
                        'TRANSFORMERS_OFFLINE': os.environ.get('TRANSFORMERS_OFFLINE'),
                        'USE_HUB_KERNELS': os.environ.get('USE_HUB_KERNELS'),
                    }
                    return (
                        _FakeEncoder(use_kernels=use_kernels),
                        {'missing_keys': list(missing or []), 'mismatched_keys': list(mismatched or [])},
                    )

            mod.AutoModel = _FakeAutoModel
            return mod

        fake_torch = types.ModuleType('torch')
        fake_torch.float32 = 'float32'

        with mock.patch.dict(sys.modules, {'torch': fake_torch, 'transformers': _make_fake_transformers()}):
            enc = ood._load_hf_encoder_offline('/tmp/fake-model', attention='sdpa')
            self.assertEqual(enc.config.hidden_size, 8)
            self.assertEqual(captured_kwargs['_env']['HF_HUB_OFFLINE'], '1')
            self.assertEqual(captured_kwargs['_env']['TRANSFORMERS_OFFLINE'], '1')
            self.assertEqual(captured_kwargs['_env']['USE_HUB_KERNELS'], 'NO')
            self.assertTrue(captured_kwargs['local_files_only'])
            self.assertFalse(captured_kwargs['use_kernels'])
            self.assertTrue(captured_kwargs['output_loading_info'])

        # Fail closed on missing_keys
        with mock.patch.dict(sys.modules, {'torch': fake_torch, 'transformers': _make_fake_transformers(missing=['w'])}):
            with self.assertRaises(SystemExit):
                ood._load_hf_encoder_offline('/tmp/fake-model', attention='sdpa')

        # Fail closed on mismatched_keys
        with mock.patch.dict(sys.modules, {'torch': fake_torch, 'transformers': _make_fake_transformers(mismatched=['b'])}):
            with self.assertRaises(SystemExit):
                ood._load_hf_encoder_offline('/tmp/fake-model', attention='sdpa')

        # Fail closed on use_kernels=True
        with mock.patch.dict(sys.modules, {'torch': fake_torch, 'transformers': _make_fake_transformers(use_kernels=True)}):
            with self.assertRaises(SystemExit):
                ood._load_hf_encoder_offline('/tmp/fake-model', attention='sdpa')

    def test_verify_freeze_and_step2_fail_closed_on_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out, mv84, prereg = _make_synthetic_corpus(base)
            ood.freeze(out=out, mv84_dir=mv84, record_path=prereg, min_docs=16, min_per_stratum=2, target_sents_per_doc=84)

            # Mutate manifest.json -> verify_freeze, label, score, evaluate must all fail closed
            mpath = out / 'manifest.json'
            orig_manifest = mpath.read_text(encoding='utf-8')
            mpath.write_text(orig_manifest + '\n ', encoding='utf-8')
            for fn in (
                lambda: ood.verify_freeze(out=out, mv84_dir=mv84, record_path=prereg),
                lambda: ood.label(out=out, mv84_dir=mv84, record_path=prereg, reader='A'),
                lambda: ood.score(out=out, mv84_dir=mv84, record_path=prereg),
                lambda: ood.evaluate(out=out, mv84_dir=mv84, record_path=prereg),
            ):
                with self.assertRaises(SystemExit):
                    fn()
            mpath.write_text(orig_manifest, encoding='utf-8')

            # Mutate a checkpoint file -> verify_freeze must fail closed
            ckpt = mv84 / 'fold-0' / 'shared-s84001.safetensors'
            orig_ckpt = ckpt.read_bytes()
            ckpt.write_bytes(orig_ckpt + b'X')
            with self.assertRaises(SystemExit):
                ood.verify_freeze(out=out, mv84_dir=mv84, record_path=prereg)
            ckpt.write_bytes(orig_ckpt)

            # Mutate preregistration file -> verify_freeze must fail closed
            orig_prereg = prereg.read_text(encoding='utf-8')
            prereg.write_text(orig_prereg + '\n ', encoding='utf-8')
            with self.assertRaises(SystemExit):
                ood.verify_freeze(out=out, mv84_dir=mv84, record_path=prereg)
            prereg.write_text(orig_prereg, encoding='utf-8')

            self.assertTrue(ood.verify_freeze(out=out, mv84_dir=mv84, record_path=prereg)['ok'])

    def test_evaluate_synthetic_ood_metrics_and_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out, mv84, prereg = _make_synthetic_corpus(base)
            ood.freeze(out=out, mv84_dir=mv84, record_path=prereg, min_docs=16, min_per_stratum=2, target_sents_per_doc=84)
            plan = json.loads((out / 'eval_plan.json').read_text(encoding='utf-8'))

            rng = np.random.default_rng(42)
            roles = list(ood.ROLE_CLASSES)
            marks = list(ood.D112_V3_MARKS)
            n_roles = len(roles)

            # Synthesize table_compat.jsonl and mv84_predictions.npz
            table_rows = []
            for stretch in plan['stretches']:
                for idx in range(stretch['start'], stretch['end']):
                    true_r_idx = int(rng.integers(0, n_roles - 1))  # substantive role
                    role_a = roles[true_r_idx]
                    role_b = role_a if rng.random() < 0.90 else roles[(true_r_idx + 1) % (n_roles - 1)]
                    m_obj = {}
                    m_agreed = {}
                    for m in marks:
                        pos_p = 0.08 if m in ('boosted', 'scope_or_limitation') else 0.30
                        ans_a = 'yes' if rng.random() < pos_p else 'no'
                        ans_b = ans_a if rng.random() < 0.92 else ('no' if ans_a == 'yes' else 'yes')
                        m_obj[m] = {'A': ans_a, 'B': ans_b}
                        m_agreed[m] = ans_a if ans_a == ans_b else None
                    table_rows.append({
                        'doc': stretch['doc'],
                        'domain': stretch['domain'],
                        'super_domain': stretch['super_domain'],
                        'section': stretch['section'],
                        'index': idx,
                        'role': {'A': role_a, 'B': role_b},
                        'agreed_role': role_a if role_a == role_b else None,
                        'marks': m_obj,
                        'agreed_marks': m_agreed,
                    })

            with (out / 'table_compat.jsonl').open('w', encoding='utf-8') as f:
                for r in table_rows:
                    f.write(json.dumps(r) + '\n')

            n_eval = len(table_rows)
            arrays: dict[str, np.ndarray] = {}
            role_probs = np.full((5, 3, n_eval, n_roles), 0.01, dtype=np.float64)
            for i, r in enumerate(table_rows):
                target = r['agreed_role'] or r['role']['A']
                t_idx = roles.index(target)
                if rng.random() < 0.85:
                    role_probs[:, :, i, t_idx] = 0.85
                else:
                    role_probs[:, :, i, (t_idx + 1) % (n_roles - 1)] = 0.55
                    role_probs[:, :, i, t_idx] = 0.25
            role_probs /= role_probs.sum(axis=-1, keepdims=True)
            arrays['shared__role'] = role_probs

            for m in marks:
                mp = np.zeros((5, 3, n_eval, 2), dtype=np.float64)
                for i, r in enumerate(table_rows):
                    y = 1 if (r['agreed_marks'][m] or r['marks'][m]['A']) == 'yes' else 0
                    p1 = float(rng.uniform(0.75, 0.95)) if y == 1 else float(rng.uniform(0.05, 0.25))
                    mp[:, :, i, 1] = p1
                    mp[:, :, i, 0] = 1.0 - p1
                arrays[f'shared__{m}'] = mp

            np.savez_compressed(out / 'mv84_predictions.npz', **arrays)
            (out / 'mv84_predictions.json').write_text(
                json.dumps({'n_eval': n_eval, 'n_checkpoints': 15, 'complete': True}), encoding='utf-8'
            )

            results = ood.evaluate(
                out=out,
                mv84_dir=mv84,
                record_path=prereg,
                bootstrap_draws=200,
            )
            self.assertIn('teacher_agreement', results)
            self.assertIn('mv84_zero_shot', results)
            self.assertIn('triage', results)
            self.assertIn('verdicts', results)

            # Check per-domain and super-domain breakdowns
            self.assertEqual(len(results['teacher_agreement']['per_domain']), 8)
            self.assertIn('stem_arxiv', results['teacher_agreement']['per_super_domain'])
            self.assertIn('gutenberg_prose', results['teacher_agreement']['per_super_domain'])
            self.assertEqual(len(results['mv84_zero_shot']['per_domain']), 8)

            # Check all 9 marks at 0.50 AND t_in_domain + PR-AUC / ROC-AUC
            for m in marks:
                m_res = results['mv84_zero_shot']['marks'][m]
                self.assertIn('kappa_050', m_res)
                self.assertIn('kappa_t_in_domain', m_res)
                self.assertIn('pr_auc', m_res)
                self.assertIn('roc_auc', m_res)
                self.assertGreater(m_res['kappa_050'], 0.5)

            self.assertIn('error_auroc', results['triage'])
            self.assertIn('cov_070', results['triage'])
            self.assertEqual(results['verdicts']['ood_teacher_agreement_verdict'], 'ood_teachers_reliable')
            self.assertEqual(results['verdicts']['ood_role_generalization_verdict'], 'strong_ood_generalization')
            self.assertEqual(results['verdicts']['ood_marks_generalization_verdict'], 'all_7_passing_marks_generalize')
            self.assertEqual(results['verdicts']['ood_stem_vs_prose_gap_verdict'], 'transfers_across_stem_and_prose')

    def test_evaluate_verdicts_all_branches(self) -> None:
        base_marks = {m: 0.70 for m in ood.PASSING_MARKS}

        # 1. ood_teacher_agreement_verdict
        v = ood.evaluate_verdicts(
            teacher_role_kappa=0.65,
            teacher_role_kappa_ci_lo=0.55,
            outside_rate=0.10,
            mv84_role_kappa=0.70,
            mv84_role_kappa_ci_lo=0.65,
            passing_mark_kappas=base_marks,
            gutenberg_role_kappa=0.62,
            stem_minus_prose_ci_lo=0.01,
            stem_minus_prose_ci_hi=0.12,
        )
        self.assertEqual(v['ood_teacher_agreement_verdict'], 'ood_teachers_reliable')
        self.assertEqual(v['ood_role_generalization_verdict'], 'strong_ood_generalization')
        self.assertEqual(v['ood_marks_generalization_verdict'], 'all_7_passing_marks_generalize')
        self.assertEqual(v['ood_stem_vs_prose_gap_verdict'], 'transfers_across_stem_and_prose')

        # Moderate teacher, moderate role, majority marks (5 of 7), uncertain stem vs prose
        marks_5 = dict(base_marks)
        marks_5['hedged'] = 0.50
        marks_5['evaluative'] = 0.50
        v2 = ood.evaluate_verdicts(
            teacher_role_kappa=0.52,
            teacher_role_kappa_ci_lo=0.44,
            outside_rate=0.18,
            mv84_role_kappa=0.58,
            mv84_role_kappa_ci_lo=0.52,
            passing_mark_kappas=marks_5,
            gutenberg_role_kappa=0.52,
            stem_minus_prose_ci_lo=0.02,
            stem_minus_prose_ci_hi=0.18,
        )
        self.assertEqual(v2['ood_teacher_agreement_verdict'], 'ood_teachers_moderate')
        self.assertEqual(v2['ood_role_generalization_verdict'], 'moderate_ood_generalization')
        self.assertEqual(v2['ood_marks_generalization_verdict'], 'majority_passing_marks_generalize')
        self.assertEqual(v2['ood_stem_vs_prose_gap_verdict'], 'stem_vs_prose_gap_uncertain')

        # Unreliable teacher, weak role, marks degrade (4 of 7), stem-only prose degrades
        marks_4 = dict(marks_5)
        marks_4['quantified'] = 0.40
        v3 = ood.evaluate_verdicts(
            teacher_role_kappa=0.40,
            teacher_role_kappa_ci_lo=0.32,
            outside_rate=0.22,
            mv84_role_kappa=0.50,
            mv84_role_kappa_ci_lo=0.44,
            passing_mark_kappas=marks_4,
            gutenberg_role_kappa=0.45,
            stem_minus_prose_ci_lo=0.12,
            stem_minus_prose_ci_hi=0.25,
        )
        self.assertEqual(v3['ood_teacher_agreement_verdict'], 'ood_teachers_unreliable_on_ood')
        self.assertEqual(v3['ood_role_generalization_verdict'], 'weak_ood_generalization')
        self.assertEqual(v3['ood_marks_generalization_verdict'], 'marks_degrade_strongly_ood')
        self.assertEqual(v3['ood_stem_vs_prose_gap_verdict'], 'stem_only_prose_degrades')

        # Also check stem_only_prose_degrades triggered by stem_minus_prose_ci_lo > 0.10 alone
        v4 = ood.evaluate_verdicts(
            teacher_role_kappa=0.65,
            teacher_role_kappa_ci_lo=0.55,
            outside_rate=0.10,
            mv84_role_kappa=0.70,
            mv84_role_kappa_ci_lo=0.65,
            passing_mark_kappas=base_marks,
            gutenberg_role_kappa=0.58,
            stem_minus_prose_ci_lo=0.11,
            stem_minus_prose_ci_hi=0.20,
        )
        self.assertEqual(v4['ood_stem_vs_prose_gap_verdict'], 'stem_only_prose_degrades')


if __name__ == '__main__':
    unittest.main()
