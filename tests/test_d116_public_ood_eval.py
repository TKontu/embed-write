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


def _make_synthetic_corpus(base: Path) -> tuple[Path, Path, Path, Path]:
    """Build a small deterministic synthetic 8-domain OOD pool + realistic mock MV-84 & MV-90 dirs."""
    out = base / 'output' / 'public-ood-eval'
    mv84 = base / 'output' / 'moves' / 'mv84-r313'
    mv90_res = base / 'output' / 'moves' / 'mv90-r313' / 'results.json'
    prereg = base / 'prereg' / 'd116_public_ood_eval.json'
    out.mkdir(parents=True, exist_ok=True)
    mv84.mkdir(parents=True, exist_ok=True)
    mv90_res.parent.mkdir(parents=True, exist_ok=True)
    prereg.parent.mkdir(parents=True, exist_ok=True)

    # Create mock MV-84 checkpoints (15 files x 2) + config.json + results.json (realistic: NO mark_thresholds in mv84)
    cfg = {
        'encoder': {
            'kind': 'hf',
            'model_dir': str(base / 'mock-model'),
            'files_sha256': {},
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
    }
    (mv84 / 'results.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    # Realistic MV-90 results.json providing block1_visibility_audit.marks[m].at_t_oof.fold_thresholds
    res90 = {
        'row': 'MV-90',
        'block1_visibility_audit': {
            'marks': {
                m: {'at_t_oof': {'fold_thresholds': [0.30, 0.35, 0.35, 0.35, 0.40]}}
                for m in ood.D112_V3_MARKS
            }
        },
    }
    mv90_res.write_text(json.dumps(res90, indent=2), encoding='utf-8')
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
    return out, mv84, mv90_res, prereg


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
            out, mv84, mv90_res, prereg = _make_synthetic_corpus(base)

            # Assert freeze never calls np.load and never imports torch
            orig_torch = sys.modules.pop('torch', None)
            try:
                with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                    res = ood.freeze(
                        out=out,
                        mv84_dir=mv84,
                        mv90_results_path=mv90_res,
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
            self.assertEqual(res['t_in_domain_source'], 'mv90_results')
            self.assertAlmostEqual(res['t_in_domain']['hedged'], 0.35)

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

            # B3: chunk-level relabel subset covers all 8 domains and totals ~200 sentences (<= 210)
            rel_chunks = plan['relabel_chunks']
            self.assertGreaterEqual(len(rel_chunks), 16)
            self.assertTrue(all(ch['n_sentences'] <= ood.LABEL_CHUNK_SIZE for ch in rel_chunks))
            rel_domains = {ch['domain'] for ch in rel_chunks}
            self.assertEqual(rel_domains, set(ood.DOMAIN_STRATA))
            self.assertGreaterEqual(plan['n_relabel_sentences'], 190)
            self.assertLessEqual(plan['n_relabel_sentences'], 215)

            # verify-freeze succeeds on clean freeze
            vf = ood.verify_freeze(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg)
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
            out, mv84, mv90_res, prereg = _make_synthetic_corpus(base)
            ood.freeze(
                out=out,
                mv84_dir=mv84,
                mv90_results_path=mv90_res,
                record_path=prereg,
                min_docs=16,
                min_per_stratum=2,
                target_sents_per_doc=84,
            )

            # Mutate manifest.json -> verify_freeze, label, score, evaluate must all fail closed
            mpath = out / 'manifest.json'
            orig_manifest = mpath.read_text(encoding='utf-8')
            mpath.write_text(orig_manifest + '\n ', encoding='utf-8')
            for fn in (
                lambda: ood.verify_freeze(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg),
                lambda: ood.label(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg, reader='A'),
                lambda: ood.score(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg),
                lambda: ood.evaluate(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg),
            ):
                with self.assertRaises(SystemExit):
                    fn()
            mpath.write_text(orig_manifest, encoding='utf-8')

            # Mutate a checkpoint file -> verify_freeze must fail closed
            ckpt = mv84 / 'fold-0' / 'shared-s84001.safetensors'
            orig_ckpt = ckpt.read_bytes()
            ckpt.write_bytes(orig_ckpt + b'X')
            with self.assertRaises(SystemExit):
                ood.verify_freeze(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg)
            ckpt.write_bytes(orig_ckpt)

            # B4: Mutate mv90-r313/results.json -> verify_freeze must fail closed
            orig_mv90 = mv90_res.read_text(encoding='utf-8')
            mv90_res.write_text(orig_mv90 + ' ', encoding='utf-8')
            with self.assertRaises(SystemExit):
                ood.verify_freeze(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg)
            mv90_res.write_text(orig_mv90, encoding='utf-8')

            # M4: Mutate verdict_rules canonically in preregistration file -> verify_freeze must fail closed
            orig_prereg = prereg.read_text(encoding='utf-8')
            rec_mut = json.loads(orig_prereg)
            rec_mut['verdict_rules']['ood_role_generalization_verdict']['weak_ood_generalization'] = 'tampered'
            prereg.write_text(json.dumps(rec_mut, indent=2, sort_keys=False) + '\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                ood.verify_freeze(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg)
            prereg.write_text(orig_prereg, encoding='utf-8')

            # Mutate preregistration whitespace -> verify_freeze must fail closed
            prereg.write_text(orig_prereg + '\n ', encoding='utf-8')
            with self.assertRaises(SystemExit):
                ood.verify_freeze(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg)
            prereg.write_text(orig_prereg, encoding='utf-8')

            self.assertTrue(
                ood.verify_freeze(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg)['ok']
            )

            # B4: Missing mv90 results fails closed in freeze() (never defaults to 0.50)
            with self.assertRaises(SystemExit):
                ood.freeze(
                    out=out,
                    mv84_dir=mv84,
                    mv90_results_path=base / 'nonexistent-mv90.json',
                    record_path=prereg,
                    min_docs=16,
                    min_per_stratum=2,
                    target_sents_per_doc=84,
                )

    def test_evaluate_synthetic_ood_metrics_and_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out, mv84, mv90_res, prereg = _make_synthetic_corpus(base)
            ood.freeze(
                out=out,
                mv84_dir=mv84,
                mv90_results_path=mv90_res,
                record_path=prereg,
                min_docs=16,
                min_per_stratum=2,
                target_sents_per_doc=84,
            )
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
                        # M2: inject a few 'unsure' responses to test explicit unsure handling
                        if m == 'hedged' and idx == stretch['start']:
                            ans_a = 'unsure'
                        m_obj[m] = {'A': ans_a, 'B': ans_b}
                        m_agreed[m] = ans_a if (ans_a == ans_b and ans_a in ('yes', 'no')) else None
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

            # B3: Synthesize relabel_A.jsonl and relabel_B.jsonl matching relabel_chunks
            row_by_key = {(r['doc'], r['section'], r['index']): r for r in table_rows}
            for reader in ('A', 'B'):
                rel_entries = []
                for ch in plan['relabel_chunks']:
                    sents_out = []
                    for s_i in range(ch['start'], ch['end']):
                        orig = row_by_key[(ch['doc'], ch['section'], s_i)]
                        sents_out.append({
                            'index': s_i,
                            'role': orig['role'][reader],
                            'marks': {m: orig['marks'][m][reader] for m in marks},
                        })
                    rel_entries.append({
                        'chunk_id': ch['chunk_id'],
                        'stretch_id': ch['stretch_id'],
                        'doc': ch['doc'],
                        'section': ch['section'],
                        'start': ch['start'],
                        'end': ch['end'],
                        'reader': reader,
                        'status': 'ok',
                        'sentences': sents_out,
                    })
                ood._atomic_jsonl(out / f'relabel_{reader}.jsonl', rel_entries)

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
                mv90_results_path=mv90_res,
                record_path=prereg,
                bootstrap_draws=200,
            )
            self.assertIn('teacher_agreement', results)
            self.assertIn('mv84_zero_shot', results)
            self.assertIn('triage', results)
            self.assertIn('verdicts', results)

            # M2: explicit unsure handling in teacher_marks
            hedged_tm = results['teacher_agreement']['marks']['hedged']
            self.assertGreater(hedged_tm['n_unsure_any'], 0)
            self.assertGreater(hedged_tm['unsure_rate'], 0.0)
            self.assertEqual(hedged_tm['n_decisive'] + hedged_tm['n_unsure_any'], n_eval)

            # B3: intra-reader relabel metrics wired into evaluate()
            intra = results['teacher_agreement']['intra_reader_relabel']
            self.assertTrue(intra['A']['present'])
            self.assertTrue(intra['B']['present'])
            self.assertEqual(intra['A']['n_matched'], plan['n_relabel_sentences'])
            self.assertAlmostEqual(intra['A']['role_exact_match'], 1.0)
            self.assertAlmostEqual(intra['A']['role_kappa'], 1.0)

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
                self.assertAlmostEqual(m_res['t_in_domain'], 0.35)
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

    def test_gutenberg_bounds_long_chapters_and_excludes_toc_stubs(self) -> None:
        # Simulate a long Gutenberg work with TOC stubs followed by huge body chapters
        toc_blocks = [
            'CHAPTER 1. SHORT TOC SUMMARY.\n\nThis brief entry summarizes the first chapter only. It has two sentences.',
            'CHAPTER 2. ANOTHER TOC SUMMARY.\n\nThis brief entry summarizes the second chapter only. It has two sentences.',
            'CHAPTER 3. THIRD TOC SUMMARY.\n\nThis brief entry summarizes the third chapter only. It has two sentences.',
        ]
        big_para = ' '.join(
            f'Empirical observation number {i} demonstrates a clear causal mechanism in this treatise.'
            for i in range(120)
        )
        body_blocks = [
            f'CHAPTER I.\nFIRST BODY CHAPTER.\n\n{big_para}\n\n{big_para}',
            f'CHAPTER II.\nSECOND BODY CHAPTER.\n\n{big_para}\n\n{big_para}',
            f'CHAPTER III.\nTHIRD BODY CHAPTER.\n\n{big_para}',
        ]
        body_text = '\n\n'.join(toc_blocks + body_blocks)
        secs = ood.segment_gutenberg_text(body_text, doc_id='pg_long_test')
        self.assertGreaterEqual(len(secs), 3)
        for sec in secs:
            self.assertNotIn('TOC SUMMARY', sec['heading'])
            n_s = sum(len(p['frame']) for p in sec['paragraphs'])
            n_c = sum(len(s) for p in sec['paragraphs'] for s in p['frame'])
            self.assertLessEqual(n_s, ood.GUTENBERG_MAX_SECTION_SENTS)
            self.assertLessEqual(n_c, ood.GUTENBERG_MAX_SECTION_CHARS)

    def test_label_chunks_at_most_10_sentences_and_retries_transient_errors(self) -> None:
        from experiments import d112_v3_runner as v3run
        from experiments import d112_v3_scheme as v3

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out, mv84, mv90_res, prereg = _make_synthetic_corpus(base)
            ood.freeze(
                out=out,
                mv84_dir=mv84,
                mv90_results_path=mv90_res,
                record_path=prereg,
                min_docs=16,
                min_per_stratum=2,
                target_sents_per_doc=84,
            )

            seen_chunk_lens: list[int] = []
            seen_kinds: list[str] = []
            seen_chat_opts: list[tuple[int, float]] = []
            transient_raised = {'count': 0}
            orig_build_role = v3.build_role_prompt
            orig_build_mark = v3.build_mark_prompt
            first_role_name = v3.build_v3_scheme()['roles'][0]['name']

            def _spy_role(view, chunk, scheme):
                seen_chunk_lens.append(chunk[1] - chunk[0])
                seen_kinds.append('role')
                return orig_build_role(view, chunk, scheme)

            def _spy_mark(view, chunk, mark):
                seen_chunk_lens.append(chunk[1] - chunk[0])
                seen_kinds.append('mark')
                return orig_build_mark(view, chunk, mark)

            class _FakeClient:
                def __init__(self, base_url=None):
                    pass

                def chat(self, model, prompt, *, max_tokens=4096, timeout=300.0):
                    seen_chat_opts.append((max_tokens, float(timeout)))
                    if transient_raised['count'] < 2:
                        transient_raised['count'] += 1
                        raise v3run._TransientError('simulated transient 503')
                    n_s = seen_chunk_lens[-1]
                    if seen_kinds[-1] == 'mark':
                        lines = [f'{i + 1}: no' for i in range(n_s)]
                    else:
                        lines = [f'{i + 1}: {first_role_name}' for i in range(n_s)]
                    return {'text': '\n'.join(lines), 'finish_reason': 'stop', 'cut': False}

            with (
                mock.patch.object(v3, 'build_role_prompt', side_effect=_spy_role),
                mock.patch.object(v3, 'build_mark_prompt', side_effect=_spy_mark),
                mock.patch.object(v3run, 'LocalClient', _FakeClient),
            ):
                # Test relabel=True runs ONLY relabel_chunks (<= 10 sents each) and recovers from transient errors
                res_rel = ood.label(
                    out=out,
                    reader='A',
                    mv84_dir=mv84,
                    mv90_results_path=mv90_res,
                    record_path=prereg,
                    relabel=True,
                    backoff_base=0.0,
                )
                # Test relabel=False splits stretches (> 10 sents) into <= 10-sentence sub-chunks
                res_main = ood.label(
                    out=out,
                    reader='A',
                    mv84_dir=mv84,
                    mv90_results_path=mv90_res,
                    record_path=prereg,
                    relabel=False,
                    backoff_base=0.0,
                )

            plan = json.loads((out / 'eval_plan.json').read_text(encoding='utf-8'))
            self.assertTrue(any(st['n_sentences'] > ood.LABEL_CHUNK_SIZE for st in plan['stretches']))
            self.assertEqual(res_rel['ok_chunks'], len(plan['relabel_chunks']))
            self.assertEqual(res_rel['non_ok_chunks'], 0)
            expected_main_chunks = sum(
                len(ood._stretch_to_subchunks(st, chunk_size=ood.LABEL_CHUNK_SIZE))
                for st in plan['stretches']
            )
            self.assertEqual(res_main['ok_chunks'], expected_main_chunks)
            self.assertEqual(res_main['non_ok_chunks'], 0)
            self.assertGreaterEqual(transient_raised['count'], 2)
            self.assertTrue(seen_chunk_lens)
            self.assertTrue(all(1 <= n <= ood.LABEL_CHUNK_SIZE for n in seen_chunk_lens), msg=max(seen_chunk_lens))
            self.assertTrue(all(mt == 4096 and to == 300.0 for mt, to in seen_chat_opts))

    def test_step2_commands_relative_record_path_and_relabel_entries(self) -> None:
        cmds = ood._step2_commands(
            ood.DEFAULT_OUT,
            ood.DEFAULT_MV84_DIR,
            ood.DEFAULT_RECORD,
            ood.DEFAULT_MV90_RESULTS,
        )
        self.assertIn('relabel_A', cmds)
        self.assertIn('relabel_B', cmds)
        for name, cmd in cmds.items():
            self.assertNotIn('worktrees', cmd, msg=f'Worktree path leaked into {name}')
            if name not in ('unload_A', 'unload_B'):
                self.assertIn('--record experiments/preregistration/d116_public_ood_eval.json', cmd, msg=name)

    def test_triage_empty_agreed_guard_and_verdict_rules_kappa050(self) -> None:
        self.assertIn(
            'kappa_050',
            ood.VERDICT_RULES['ood_marks_generalization_verdict']['all_7_passing_marks_generalize'],
        )
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out, mv84, mv90_res, prereg = _make_synthetic_corpus(base)
            ood.freeze(
                out=out,
                mv84_dir=mv84,
                mv90_results_path=mv90_res,
                record_path=prereg,
                min_docs=16,
                min_per_stratum=2,
                target_sents_per_doc=84,
            )
            plan = json.loads((out / 'eval_plan.json').read_text(encoding='utf-8'))
            marks = list(ood.D112_V3_MARKS)
            table_rows = []
            for st in plan['stretches']:
                for idx in range(st['start'], st['end']):
                    table_rows.append({
                        'doc': st['doc'],
                        'domain': st['domain'],
                        'super_domain': st['super_domain'],
                        'section': st['section'],
                        'index': idx,
                        'role': {'A': ood.ROLE_CLASSES[0], 'B': ood.ROLE_CLASSES[1]},
                        'agreed_role': None,  # zero agreed roles -> empty ag_all
                        'marks': {m: {'A': 'unsure', 'B': 'unsure'} for m in marks},
                        'agreed_marks': {m: None for m in marks},
                    })
            ood._atomic_jsonl(out / 'table_compat.jsonl', table_rows)
            n_eval = len(table_rows)
            arrays = {'shared__role': np.full((5, 3, n_eval, len(ood.ROLE_CLASSES)), 1.0 / len(ood.ROLE_CLASSES))}
            for m in marks:
                arrays[f'shared__{m}'] = np.full((5, 3, n_eval, 2), 0.5)
            np.savez_compressed(out / 'mv84_predictions.npz', **arrays)

            res = ood.evaluate(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg, bootstrap_draws=20)
            self.assertEqual(res['triage']['cov_070']['n_accepted'], 0)
            self.assertTrue(np.isnan(res['triage']['error_auroc']))

    def test_verify_hf_model_files_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / 'hf-model'
            mdir.mkdir()
            f1 = mdir / 'config.json'
            f1.write_text('{"hidden_size": 8}\n', encoding='utf-8')
            enc_cfg = {'model_dir': str(mdir), 'files_sha256': {'config.json': ood._sha256_file(f1)}}
            ood._verify_hf_model_files(enc_cfg)

            # Mutated file fails closed
            f1.write_text('{"hidden_size": 16}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                ood._verify_hf_model_files(enc_cfg)

            # Missing files_sha256 fails closed
            with self.assertRaises(SystemExit):
                ood._verify_hf_model_files({'model_dir': str(mdir)})

    def test_partial_chunk_tolerance_build_table_and_evaluate(self) -> None:
        """D-034 Step 1b: partial chunks tolerated >= 0.95 coverage with exact denominators & 1:1 alignment."""
        self.assertAlmostEqual(ood.MIN_TEACHER_COVERAGE, 0.95)
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out, mv84, mv90_res, prereg = _make_synthetic_corpus(base)
            ood.freeze(
                out=out,
                mv84_dir=mv84,
                mv90_results_path=mv90_res,
                record_path=prereg,
                min_docs=16,
                min_per_stratum=2,
                target_sents_per_doc=84,
            )
            plan = json.loads((out / 'eval_plan.json').read_text(encoding='utf-8'))
            stretches = plan['stretches']
            all_chunks = [ch for st in stretches for ch in ood._stretch_to_subchunks(st, chunk_size=ood.LABEL_CHUNK_SIZE)]
            self.assertGreaterEqual(len(all_chunks), 100)

            # Mark 1 chunk partial for Reader A and 1 disjoint chunk partial for Reader B (~1-2% missing, >= 0.95)
            partial_a_id = all_chunks[0]['chunk_id']
            partial_b_id = all_chunks[1]['chunk_id']
            n_miss_a = all_chunks[0]['n_sentences']
            n_miss_b = all_chunks[1]['n_sentences']

            rng = np.random.default_rng(123)
            roles = list(ood.ROLE_CLASSES)
            marks = list(ood.D112_V3_MARKS)
            n_roles = len(roles)

            # Build labels_A.jsonl and labels_B.jsonl (including a sentence inside the partial chunk that MUST be ignored)
            labels_a_rows = []
            labels_b_rows = []
            gt_by_key: dict[tuple[str, str, int], tuple[str, dict[str, str]]] = {}
            for ch in all_chunks:
                sents_a = []
                sents_b = []
                for idx in range(ch['start'], ch['end']):
                    r_idx = int(rng.integers(0, n_roles - 1))
                    r_a = roles[r_idx]
                    r_b = r_a if rng.random() < 0.92 else roles[(r_idx + 1) % (n_roles - 1)]
                    m_a = {}
                    m_b = {}
                    for m in marks:
                        va = 'yes' if rng.random() < 0.30 else 'no'
                        vb = va if rng.random() < 0.92 else ('no' if va == 'yes' else 'yes')
                        if m == 'hedged' and idx == ch['start']:
                            va = 'unsure'
                        m_a[m] = va
                        m_b[m] = vb
                    gt_by_key[(ch['doc'], ch['section'], idx)] = (r_a, m_a)
                    sents_a.append({'index': idx, 'role': r_a, 'marks': m_a})
                    sents_b.append({'index': idx, 'role': r_b, 'marks': m_b})

                is_part_a = ch['chunk_id'] == partial_a_id
                is_part_b = ch['chunk_id'] == partial_b_id
                labels_a_rows.append({
                    'chunk_id': ch['chunk_id'],
                    'stretch_id': ch['stretch_id'],
                    'doc': ch['doc'],
                    'section': ch['section'],
                    'start': ch['start'],
                    'end': ch['end'],
                    'reader': 'A',
                    'status': 'partial' if is_part_a else 'ok',
                    # Even if partial chunk carried stray sentences, _index MUST ignore non-ok chunks
                    'sentences': sents_a[:1] if is_part_a else sents_a,
                })
                labels_b_rows.append({
                    'chunk_id': ch['chunk_id'],
                    'stretch_id': ch['stretch_id'],
                    'doc': ch['doc'],
                    'section': ch['section'],
                    'start': ch['start'],
                    'end': ch['end'],
                    'reader': 'B',
                    'status': 'partial' if is_part_b else 'ok',
                    'sentences': sents_b[:1] if is_part_b else sents_b,
                })

            ood._atomic_jsonl(out / 'labels_A.jsonl', labels_a_rows)
            ood._atomic_jsonl(out / 'labels_B.jsonl', labels_b_rows)

            # Build relabel_A.jsonl including the chunk that was partial in labels_A to verify None skipping
            rel_a_entries = []
            for ch in [all_chunks[0], *plan['relabel_chunks'][:5]]:
                sents_out = []
                for idx in range(ch['start'], ch['end']):
                    r_a, m_a = gt_by_key[(ch['doc'], ch['section'], idx)]
                    sents_out.append({'index': idx, 'role': r_a, 'marks': m_a})
                rel_a_entries.append({
                    'chunk_id': ch['chunk_id'],
                    'stretch_id': ch['stretch_id'],
                    'doc': ch['doc'],
                    'section': ch['section'],
                    'start': ch['start'],
                    'end': ch['end'],
                    'reader': 'A',
                    'status': 'ok',
                    'sentences': sents_out,
                })
            ood._atomic_jsonl(out / 'relabel_A.jsonl', rel_a_entries)

            # Run CLI build-table (pure CPU, 0 LLM calls)
            rc = ood.main([
                'build-table',
                '--out', str(out),
                '--mv84-dir', str(mv84),
                '--mv90-results', str(mv90_res),
                '--record', str(prereg),
            ])
            self.assertEqual(rc, 0)

            table_rows = ood._read_jsonl(out / 'table_compat.jsonl', 'table_compat.jsonl')
            n_eval = plan['n_eval_sentences']
            self.assertEqual(len(table_rows), n_eval)
            self.assertEqual(sum(1 for r in table_rows if not r['teacher_complete']), n_miss_a + n_miss_b)
            for r in table_rows:
                if not r['teacher_complete']:
                    self.assertIsNone(r['agreed_role'])
                    for m in marks:
                        self.assertIsNone(r['agreed_marks'][m])

            # Synthesize mv84_predictions.npz aligned 1:1 with n_eval
            arrays: dict[str, np.ndarray] = {}
            role_probs = np.full((5, 3, n_eval, n_roles), 0.01, dtype=np.float64)
            for i, r in enumerate(table_rows):
                t_role = r['agreed_role'] or r['role']['A'] or r['role']['B'] or roles[0]
                role_probs[:, :, i, roles.index(t_role)] = 0.85
            role_probs /= role_probs.sum(axis=-1, keepdims=True)
            arrays['shared__role'] = role_probs
            for m in marks:
                mp = np.zeros((5, 3, n_eval, 2), dtype=np.float64)
                for i, r in enumerate(table_rows):
                    y = 1 if (r['agreed_marks'][m] == 'yes') else 0
                    p1 = 0.85 if y == 1 else 0.15
                    mp[:, :, i, 1] = p1
                    mp[:, :, i, 0] = 1.0 - p1
                arrays[f'shared__{m}'] = mp
            np.savez_compressed(out / 'mv84_predictions.npz', **arrays)

            res = ood.evaluate(
                out=out,
                mv84_dir=mv84,
                mv90_results_path=mv90_res,
                record_path=prereg,
                bootstrap_draws=50,
            )
            cov = res['coverage']
            self.assertEqual(cov['n_eval_sentences'], n_eval)
            self.assertEqual(cov['n_reader_a_ok'], n_eval - n_miss_a)
            self.assertEqual(cov['n_reader_b_ok'], n_eval - n_miss_b)
            self.assertEqual(cov['n_both_ok'], n_eval - n_miss_a - n_miss_b)
            self.assertEqual(cov['n_missing_a'], n_miss_a)
            self.assertEqual(cov['n_missing_b'], n_miss_b)
            self.assertEqual(cov['n_missing_any'], n_miss_a + n_miss_b)
            self.assertAlmostEqual(cov['min_teacher_coverage'], 0.95)
            self.assertAlmostEqual(cov['teacher_coverage'], (n_eval - n_miss_a - n_miss_b) / n_eval)

            # Missing teacher rows MUST NOT be miscounted as 'unsure' in teacher_marks
            n_complete = n_eval - n_miss_a - n_miss_b
            for m in marks:
                tm = res['teacher_agreement']['marks'][m]
                self.assertEqual(tm['n_missing_teacher'], n_miss_a + n_miss_b)
                self.assertEqual(tm['n_decisive'] + tm['n_unsure_any'], n_complete)
            # Non-hedged marks had zero 'unsure' in synthetic labels -> unsure_rate MUST be 0.0
            self.assertAlmostEqual(res['teacher_agreement']['marks']['quantified']['unsure_rate'], 0.0)
            self.assertEqual(res['teacher_agreement']['marks']['quantified']['n_unsure_any'], 0)

            # Per-domain and per-super-domain include n_complete and teacher_coverage
            for dom, d_info in res['teacher_agreement']['per_domain'].items():
                self.assertIn('n_complete', d_info, msg=dom)
                self.assertIn('teacher_coverage', d_info, msg=dom)
            for sd, s_info in res['teacher_agreement']['per_super_domain'].items():
                self.assertIn('n_complete', s_info, msg=sd)
                self.assertIn('teacher_coverage', s_info, msg=sd)

            # Relabel skipped the partial chunk's None rows cleanly
            rel_a_res = res['teacher_agreement']['intra_reader_relabel']['A']
            self.assertTrue(rel_a_res['present'])
            self.assertGreater(rel_a_res['n_matched'], 0)
            self.assertAlmostEqual(rel_a_res['role_exact_match'], 1.0)
            self.assertAlmostEqual(rel_a_res['marks']['quantified']['exact_match'], 1.0)

    def test_coverage_below_threshold_fails_closed_in_build_table_and_evaluate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out, mv84, mv90_res, prereg = _make_synthetic_corpus(base)
            ood.freeze(
                out=out,
                mv84_dir=mv84,
                mv90_results_path=mv90_res,
                record_path=prereg,
                min_docs=16,
                min_per_stratum=2,
                target_sents_per_doc=84,
            )
            plan = json.loads((out / 'eval_plan.json').read_text(encoding='utf-8'))
            stretches = plan['stretches']
            all_chunks = [ch for st in stretches for ch in ood._stretch_to_subchunks(st, chunk_size=ood.LABEL_CHUNK_SIZE)]
            marks = list(ood.D112_V3_MARKS)

            # Make 10% of chunks partial for Reader A -> coverage ~0.90 < 0.95
            n_drop = max(1, len(all_chunks) // 10)
            drop_ids = {ch['chunk_id'] for ch in all_chunks[:n_drop]}
            la_rows, lb_rows = [], []
            for ch in all_chunks:
                sents = [
                    {'index': i, 'role': ood.ROLE_CLASSES[0], 'marks': {m: 'no' for m in marks}}
                    for i in range(ch['start'], ch['end'])
                ]
                la_rows.append({
                    'chunk_id': ch['chunk_id'], 'stretch_id': ch['stretch_id'],
                    'doc': ch['doc'], 'section': ch['section'], 'start': ch['start'], 'end': ch['end'],
                    'reader': 'A', 'status': 'partial' if ch['chunk_id'] in drop_ids else 'ok',
                    'sentences': [] if ch['chunk_id'] in drop_ids else sents,
                })
                lb_rows.append({
                    'chunk_id': ch['chunk_id'], 'stretch_id': ch['stretch_id'],
                    'doc': ch['doc'], 'section': ch['section'], 'start': ch['start'], 'end': ch['end'],
                    'reader': 'B', 'status': 'ok', 'sentences': sents,
                })
            ood._atomic_jsonl(out / 'labels_A.jsonl', la_rows)
            ood._atomic_jsonl(out / 'labels_B.jsonl', lb_rows)

            # _build_table_compat MUST fail closed below 0.95
            with self.assertRaises(SystemExit):
                ood._build_table_compat(out, stretches)

            # Even if table_compat.jsonl is built with relaxed min_coverage=0.0, evaluate() MUST fail closed < 0.95
            ood._build_table_compat(out, stretches, min_coverage=0.0)
            n_eval = plan['n_eval_sentences']
            arrays = {'shared__role': np.full((5, 3, n_eval, len(ood.ROLE_CLASSES)), 1.0 / len(ood.ROLE_CLASSES))}
            for m in marks:
                arrays[f'shared__{m}'] = np.full((5, 3, n_eval, 2), 0.5)
            np.savez_compressed(out / 'mv84_predictions.npz', **arrays)

            with self.assertRaises(SystemExit):
                ood.evaluate(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg, bootstrap_draws=10)

    def test_freeze_pin_step2_raw_blindness_and_mutation_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out, mv84, mv90_res, prereg = _make_synthetic_corpus(base)
            frz1 = ood.freeze(
                out=out,
                mv84_dir=mv84,
                mv90_results_path=mv90_res,
                record_path=prereg,
                min_docs=16,
                min_per_stratum=2,
                target_sents_per_doc=84,
            )
            orig_eval_plan_sha = frz1['pool_sha256']['eval_plan.json']
            orig_freeze_sha = frz1['freeze_sha256']

            # Write 6 dummy raw Step-2 files (opaque bytes; freeze must NEVER call np.load or parse them)
            raw_files = (
                'labels_A.jsonl',
                'relabel_A.jsonl',
                'labels_B.jsonl',
                'relabel_B.jsonl',
                'mv84_predictions.npz',
                'mv84_predictions.json',
            )
            for fname in raw_files:
                (out / fname).write_bytes(f'opaque-raw-bytes-for-{fname}\n'.encode('utf-8'))

            # Must refuse if table_compat.jsonl or results.json already exists
            (out / 'table_compat.jsonl').write_text('{}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                ood.freeze(
                    out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg,
                    min_docs=16, min_per_stratum=2, target_sents_per_doc=84, pin_step2_raw=True,
                )
            (out / 'table_compat.jsonl').unlink()

            (out / 'results.json').write_text('{}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                ood.freeze(
                    out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg,
                    min_docs=16, min_per_stratum=2, target_sents_per_doc=84, pin_step2_raw=True,
                )
            (out / 'results.json').unlink()

            # Blind re-freeze with --pin-step2-raw: zero np.load calls, preserves exact eval_plan.json SHA-256
            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in freeze --pin-step2-raw')):
                frz2 = ood.freeze(
                    out=out,
                    mv84_dir=mv84,
                    mv90_results_path=mv90_res,
                    record_path=prereg,
                    min_docs=16,
                    min_per_stratum=2,
                    target_sents_per_doc=84,
                    pin_step2_raw=True,
                )

            self.assertEqual(frz2['pool_sha256']['eval_plan.json'], orig_eval_plan_sha)
            self.assertEqual(set(frz2['step2_raw_sha256']), set(raw_files))
            self.assertEqual(frz2['d034_amendment']['original_step1_freeze_sha256'], orig_freeze_sha)
            self.assertAlmostEqual(frz2['min_teacher_coverage'], 0.95)
            self.assertFalse((out / 'table_compat.jsonl').exists())
            self.assertFalse((out / 'results.json').exists())

            # verify_freeze succeeds cleanly
            vf = ood.verify_freeze(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg)
            self.assertTrue(vf['ok'])

            # Mutating ANY of the 6 pinned raw files MUST fail closed in verify_freeze
            for fname in raw_files:
                fpath = out / fname
                orig_bytes = fpath.read_bytes()
                fpath.write_bytes(orig_bytes + b'X')
                with self.assertRaises(SystemExit, msg=f'verify_freeze failed to reject mutation of {fname}'):
                    ood.verify_freeze(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg)
                fpath.write_bytes(orig_bytes)

            self.assertTrue(
                ood.verify_freeze(out=out, mv84_dir=mv84, mv90_results_path=mv90_res, record_path=prereg)['ok']
            )


if __name__ == '__main__':
    unittest.main()
