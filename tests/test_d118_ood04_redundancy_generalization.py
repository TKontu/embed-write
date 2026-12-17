"""Tests for OOD-04 Step 1: D-118 Cross-Domain Public OOD Zero-Shot Generalization of
Audited MV-117 RD-01/RD-02 Redundancy vs Intentional Recap (100% synthetic offline).
"""
from __future__ import annotations

import http.server
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from experiments import d118_ood04_redundancy_generalization as mod
from experiments import move_tagger_multi as mtm


def _make_symlinked_hf_dir(
    root: Path, name: str, files: tuple[str, ...], tag: str,
) -> tuple[Path, dict[str, str]]:
    """Create a synthetic HF snapshot dir with symlinks to blobs/ to verify realpath hashing."""
    blobs = root / f'{name}_blobs'
    snap = root / f'{name}_snapshot'
    blobs.mkdir(parents=True, exist_ok=True)
    snap.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for fname in files:
        blob_path = blobs / f'blob_{fname}'
        blob_path.write_bytes(b'\x00\xffUNPARSEABLE_HF_' + f'{tag}_{fname}'.encode('utf-8'))
        link_path = snap / fname
        os.symlink(os.path.relpath(blob_path, snap), link_path)
        hashes[fname] = mtm._sha256_file(blob_path)
    return snap, hashes


def _write_unparseable_upstream(root: Path) -> dict:
    """Create unparseable raw-byte upstream files (including OOD-01) for strict Step-1 blindness."""
    ood_dir = root / 'public_ood_eval'
    ood_dir.mkdir(parents=True, exist_ok=True)
    for fname in mod.OOD01_PINNED_FILES:
        (ood_dir / fname).write_bytes(b'\x00\xffUNPARSEABLE_OOD01_' + fname.encode('utf-8'))

    bge_dir, bge_hashes = _make_symlinked_hf_dir(root, 'bge_m3', mod.BGE_M3_PINNED_FILES, 'bge_m3')
    factcg_dir, factcg_hashes = _make_symlinked_hf_dir(root, 'factcg', mod.HF_SNAPSHOT_PINNED_FILES, 'factcg')
    nli_dir, nli_hashes = _make_symlinked_hf_dir(root, 'deberta_nli', mod.HF_SNAPSHOT_PINNED_FILES, 'deberta_nli')

    expected_sha = {
        'ood01': {f: mtm._sha256_file(ood_dir / f) for f in mod.OOD01_PINNED_FILES},
        'bge_m3': bge_hashes,
        'factcg': factcg_hashes,
        'deberta_nli': nli_hashes,
    }
    return {
        'ood_dir': ood_dir,
        'bge_dir': bge_dir,
        'factcg_dir': factcg_dir,
        'nli_dir': nli_dir,
        'expected_sha256': expected_sha,
    }


def _build_synthetic_public_ood(root: Path, *, n_stem: int = 6, n_prose: int = 4) -> dict:
    """Build a complete 100% synthetic public OOD fixture with stem_arxiv + gutenberg_prose docs."""
    ood_dir = root / 'public_ood_eval'
    ood_dir.mkdir(parents=True, exist_ok=True)

    bge_dir, bge_hashes = _make_symlinked_hf_dir(root, 'bge_m3', mod.BGE_M3_PINNED_FILES, 'bge_m3')
    factcg_dir, factcg_hashes = _make_symlinked_hf_dir(root, 'factcg', mod.HF_SNAPSHOT_PINNED_FILES, 'factcg')
    nli_dir, nli_hashes = _make_symlinked_hf_dir(root, 'deberta_nli', mod.HF_SNAPSHOT_PINNED_FILES, 'deberta_nli')

    docs_meta: list[dict] = []
    sec_rows: list[dict] = []

    stem_domains = ('arxiv_cs', 'arxiv_physics', 'arxiv_stat')
    prose_domains = ('gutenberg_essays_humanities', 'gutenberg_social_treatises')

    doc_specs: list[tuple[str, str, str, str]] = []
    for i in range(n_stem):
        dom = stem_domains[i % len(stem_domains)]
        lic = 'CC BY-SA 4.0' if i == 0 else 'CC BY 4.0'
        doc_specs.append((f'{dom}__2501.{10000 + i}', dom, 'stem_arxiv', lic))
    for i in range(n_prose):
        dom = prose_domains[i % len(prose_domains)]
        lic = 'Public Domain (Project Gutenberg)' if i % 2 == 0 else 'Public Domain'
        doc_specs.append((f'{dom}__pg{2000 + i}', dom, 'gutenberg_prose', lic))

    for d_idx, (doc_id, domain, super_domain, lic) in enumerate(doc_specs):
        # 3 sections per doc: 2 body sections + 1 Conclusion (recap) section
        s1_sents = [
            f'Document {d_idx} introduces the primary empirical framework for measuring cross-section coherence across diverse texts.',
            f'Our experimental procedure evaluates calibrated baseline metrics across twelve independent benchmark trials in domain {domain}.',
            f'The observed variance declined substantially after applying the deterministic normalization filter to the training samples.',
            f'Quantitative diagnostics confirm that structural cues remain stable across multiple independent document collections.',
        ]
        s2_sents = [
            f'In this discussion section we examine how the experimental procedure handles domain shift in {domain} essays.',
            f'The deterministic normalization filter interacts with sentence length variation across all twelve benchmark trials.',
            f'Alternative baseline estimators exhibit higher sensitivity to stylistic conventions in long-form exposition.',
            f'Further ablation checks indicate that lexical overlap alone cannot separate topical similarity from repetition.',
        ]
        s3_sents = [
            f'In conclusion, the primary empirical framework measures cross-section coherence reliably across diverse texts in document {d_idx}.',
            f'To summarize, the calibrated baseline metrics and normalization filter reduced variance across twelve independent trials.',
        ]
        sections_for_doc = [
            ('sec-1', '1. Introduction and Methods', s1_sents),
            ('sec-2', '2. Analysis and Discussion', s2_sents),
            ('sec-3', '3. Conclusion', s3_sents),
        ]
        for sec_id, heading, sents in sections_for_doc:
            sec_rows.append({
                'doc': doc_id,
                'section': sec_id,
                'heading': heading,
                'domain': domain,
                'super_domain': super_domain,
                'source': 'arxiv' if super_domain == 'stem_arxiv' else 'gutenberg',
                'paragraphs': [{'paragraph': 0, 'text': ' '.join(sents), 'frame': sents}],
            })
        docs_meta.append({
            'doc_id': doc_id,
            'domain': domain,
            'super_domain': super_domain,
            'source': 'arxiv' if super_domain == 'stem_arxiv' else 'gutenberg',
            'title': f'Synthetic Public Work {d_idx}',
            'url': f'https://example.org/{doc_id}',
            'license': lic,
            'license_url': 'https://creativecommons.org/licenses/by/4.0/',
            'n_sections': len(sections_for_doc),
            'n_sentences': sum(len(x[2]) for x in sections_for_doc),
        })

    sec_path = ood_dir / 'sections.jsonl'
    with sec_path.open('w', encoding='utf-8') as fh:
        for row in sec_rows:
            fh.write(json.dumps(row) + '\n')
    sec_sha = mtm._sha256_file(sec_path)

    manifest = {
        'row': 'OOD-01',
        'gate': 'd116_public_ood_eval',
        'n_documents': len(docs_meta),
        'sections_sha256': sec_sha,
        'documents': docs_meta,
    }
    man_path = ood_dir / 'manifest.json'
    man_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')

    expected_sha = {
        'ood01': {
            'manifest.json': mtm._sha256_file(man_path),
            'sections.jsonl': sec_sha,
        },
        'bge_m3': bge_hashes,
        'factcg': factcg_hashes,
        'deberta_nli': nli_hashes,
    }
    return {
        'ood_dir': ood_dir,
        'bge_dir': bge_dir,
        'factcg_dir': factcg_dir,
        'nli_dir': nli_dir,
        'expected_sha256': expected_sha,
        'n_docs': len(docs_meta),
    }


def _fake_bge_encode(bge_dir: Path, texts: list[str], **kwargs) -> np.ndarray:
    """Deterministic synthetic BGE-M3 encoder: high cosine between related pairs, low otherwise."""
    dim = 16
    vecs = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        low = t.lower()
        v = np.zeros(dim, dtype=np.float32)
        if 'paraphrased:' in low:
            # Close to source topic vector
            v[0] = 0.90
            v[1] = 0.40
            v[2] = 0.15
        elif 'conclusion' in low or 'summarize' in low:
            # High cosine with sec-1 intro/method sentences (recap)
            v[0] = 0.88
            v[1] = 0.45
            v[2] = 0.10
        elif 'discussion' in low or 'alternative' in low or 'ablation' in low or 'interacts' in low:
            # Moderate-high cosine with sec-1 body sentences (topical overlap ~0.82 < 0.95)
            v[0] = 0.65
            v[1] = 0.45
            v[3] = 0.60
        else:
            v[0] = 0.86
            v[1] = 0.48
            v[2] = 0.14
        # Slight deterministic per-text variation
        v[4 + (i % 8)] += 0.08
        norm = float(np.linalg.norm(v))
        vecs[i] = v / (norm if norm > 0 else 1.0)
    return vecs


class _LoopbackLLMHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        length = int(self.headers.get('Content-Length', '0'))
        body = json.loads(self.rfile.read(length).decode('utf-8'))
        msgs = body.get('messages') or []
        sys_p = msgs[0]['content'] if msgs else ''
        usr_p = msgs[-1]['content'] if msgs else ''

        if 'paraphrase' in sys_p.lower():
            # Extract original sentence
            orig = 'This benchmark restates the same empirical finding across independent trials.'
            for line in usr_p.splitlines():
                if line.strip() and not line.startswith(('Source ', 'Target ', 'Original ', 'Return ')):
                    orig = line.strip()
            payload = {'paraphrase': f'Paraphrased: {orig}'}
        else:
            if 'paraphrased:' in usr_p.lower():
                payload = {
                    'label': 'repetition',
                    'repetition_score': 0.93,
                    'rationale': 'Restates the same substantive point in another body section.',
                }
            elif 'section type: conclusion' in usr_p.lower() or 'section type: summary' in usr_p.lower():
                payload = {
                    'label': 'intentional_recap',
                    'repetition_score': 0.08,
                    'rationale': 'Intentional summary in a recap section.',
                }
            else:
                payload = {
                    'label': 'topical_overlap',
                    'repetition_score': 0.14,
                    'rationale': 'Related topic but distinct point.',
                }

        resp = {
            'choices': [
                {
                    'message': {'content': json.dumps(payload)},
                    'finish_reason': 'stop',
                }
            ]
        }
        raw = json.dumps(resp).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TestOOD04RedundancyGeneralization(unittest.TestCase):
    def test_step1_blindness_raw_byte_hashing_only_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            up = _write_unparseable_upstream(root)
            out = root / 'out_ood04'
            rec = root / 'prereg.json'

            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mod.freeze(
                    ood_dir=up['ood_dir'],
                    bge_dir=up['bge_dir'],
                    factcg_dir=up['factcg_dir'],
                    nli_dir=up['nli_dir'],
                    out=out,
                    record_path=rec,
                    expected_sha256=up['expected_sha256'],
                )
                self.assertEqual(frz['row'], 'OOD-04')
                self.assertEqual(frz['gate'], 'd118_ood04_redundancy_generalization')
                self.assertFalse(frz['step2_run'])
                self.assertFalse(frz['upstream_json_parsed'])
                self.assertFalse(frz['np_load_called'])
                self.assertFalse(frz['model_weights_loaded'])
                self.assertEqual(frz['gpu_runs'], 0)
                self.assertEqual(frz['requests_sent'], 0)
                self.assertEqual(frz['cloud_spend_usd'], 0.0)
                expected_upstream_count = (
                    len(mod.OOD01_PINNED_FILES)
                    + len(mod.BGE_M3_PINNED_FILES)
                    + 2 * len(mod.HF_SNAPSHOT_PINNED_FILES)
                )
                self.assertEqual(
                    sum(len(v) for v in frz['upstream_sha256'].values()),
                    expected_upstream_count,
                )

                ver = mod.verify_freeze(
                    out=out,
                    ood_dir=up['ood_dir'],
                    bge_dir=up['bge_dir'],
                    factcg_dir=up['factcg_dir'],
                    nli_dir=up['nli_dir'],
                    record_path=rec,
                    expected_sha256=up['expected_sha256'],
                )
                self.assertTrue(ver['ok'])
                self.assertEqual(ver['files'], ['freeze.json'])

            # Extra file refusal
            extra = out / 'extra.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(
                    out=out,
                    ood_dir=up['ood_dir'],
                    bge_dir=up['bge_dir'],
                    factcg_dir=up['factcg_dir'],
                    nli_dir=up['nli_dir'],
                    record_path=rec,
                    expected_sha256=up['expected_sha256'],
                )
            extra.unlink()

            # Upstream tamper refusal (symlinked HF blob)
            blob = root / 'factcg_blobs' / 'blob_config.json'
            orig_bytes = blob.read_bytes()
            blob.write_bytes(orig_bytes + b'TAMPER')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(
                    out=out,
                    ood_dir=up['ood_dir'],
                    bge_dir=up['bge_dir'],
                    factcg_dir=up['factcg_dir'],
                    nli_dir=up['nli_dir'],
                    record_path=rec,
                    expected_sha256=up['expected_sha256'],
                )
            blob.write_bytes(orig_bytes)

            # Preregistration tamper refusal
            rec_obj = json.loads(rec.read_text(encoding='utf-8'))
            rec_obj['bootstrap_draws'] = 999
            rec.write_text(json.dumps(rec_obj), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(
                    out=out,
                    ood_dir=up['ood_dir'],
                    bge_dir=up['bge_dir'],
                    factcg_dir=up['factcg_dir'],
                    nli_dir=up['nli_dir'],
                    record_path=rec,
                    expected_sha256=up['expected_sha256'],
                )

    def test_i9_public_only_provenance_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_public_ood(root, n_stem=6, n_prose=4)

            # Valid passes when expected_n_docs matches
            man = mod._assert_public_ood_inputs(fx['ood_dir'], expected_n_docs=10)
            self.assertEqual(len(man['documents']), 10)

            # Wrong document count refused
            with self.assertRaises(SystemExit):
                mod._assert_public_ood_inputs(fx['ood_dir'], expected_n_docs=40)

            # Forbidden private root refused
            private_dir = root / 'fake_private_moves'
            private_dir.mkdir()
            with self.assertRaises(SystemExit):
                mod._assert_public_ood_inputs(
                    private_dir,
                    expected_n_docs=10,
                    forbidden_roots=(private_dir,),
                )

            # Disallowed license refused
            man_path = fx['ood_dir'] / 'manifest.json'
            orig_man = json.loads(man_path.read_text(encoding='utf-8'))
            bad_lic = json.loads(json.dumps(orig_man))
            bad_lic['documents'][0]['license'] = 'CC BY-NC 4.0'
            man_path.write_text(json.dumps(bad_lic), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod._assert_public_ood_inputs(fx['ood_dir'], expected_n_docs=10)

            # sections_sha256 mismatch refused
            bad_sha = json.loads(json.dumps(orig_man))
            bad_sha['sections_sha256'] = '0' * 64
            man_path.write_text(json.dumps(bad_sha), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod._assert_public_ood_inputs(fx['ood_dir'], expected_n_docs=10)

    def test_cross_model_routing_and_npz_metadata_crosscheck(self) -> None:
        for arm in mod.MODEL_ARMS:
            partner = mod.CROSS_MODEL_PARTNER[arm]
            self.assertNotEqual(arm, partner)
            self.assertIn(partner, mod.MODEL_ARMS)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_public_ood(root, n_stem=6, n_prose=4)
            out = root / 'out_ood04'
            rec = root / 'prereg.json'

            mod.freeze(
                ood_dir=fx['ood_dir'],
                bge_dir=fx['bge_dir'],
                factcg_dir=fx['factcg_dir'],
                nli_dir=fx['nli_dir'],
                out=out,
                record_path=rec,
                expected_sha256=fx['expected_sha256'],
            )
            with mock.patch.object(mod, '_encode_bge_m3_texts', side_effect=_fake_bge_encode):
                mod.build_pairs(
                    out=out,
                    ood_dir=fx['ood_dir'],
                    bge_dir=fx['bge_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha256'],
                    expected_n_docs=fx['n_docs'],
                )

            # Verify refuses when partner generator journal is missing
            with self.assertRaises(SystemExit):
                mod.verify(
                    model_arm='qwen4_35b',
                    out=out,
                    ood_dir=fx['ood_dir'],
                    bge_dir=fx['bge_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha256'],
                    base_url='http://127.0.0.1:9999',
                    allow_loopback_test=True,
                )

    def test_end_to_end_synthetic_build_generate_verify_score_evaluate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_public_ood(root, n_stem=6, n_prose=4)
            out = root / 'out_ood04'
            rec = root / 'prereg.json'

            mod.freeze(
                ood_dir=fx['ood_dir'],
                bge_dir=fx['bge_dir'],
                factcg_dir=fx['factcg_dir'],
                nli_dir=fx['nli_dir'],
                out=out,
                record_path=rec,
                expected_sha256=fx['expected_sha256'],
            )

            with mock.patch.object(mod, '_encode_bge_m3_texts', side_effect=_fake_bge_encode):
                bp = mod.build_pairs(
                    out=out,
                    ood_dir=fx['ood_dir'],
                    bge_dir=fx['bge_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha256'],
                    expected_n_docs=fx['n_docs'],
                )
            self.assertTrue(bp['ok'])
            self.assertEqual(bp['n_docs'], 10)
            self.assertGreater(bp['class_counts']['planted_repetition'], 0)
            self.assertGreater(bp['class_counts']['intentional_recap'], 0)
            self.assertGreater(bp['class_counts']['topical_overlap'], 0)

            # Check ood_bge_vectors.npz metadata
            with np.load(out / 'ood_bge_vectors.npz', allow_pickle=False) as vnpz:
                self.assertIn('sent_ids', vnpz)
                self.assertIn('doc_ids', vnpz)
                self.assertIn('vectors', vnpz)
                self.assertEqual(len(vnpz['sent_ids']), len(vnpz['doc_ids']))
                self.assertEqual(vnpz['vectors'].dtype, np.float32)

            # Check rd01_sweep.json includes stem_arxiv & gutenberg_prose strata
            sweep = json.loads((out / 'rd01_sweep.json').read_text(encoding='utf-8'))
            self.assertIn('stem_arxiv', sweep['strata'])
            self.assertIn('gutenberg_prose', sweep['strata'])

            # Check zero doc leakage across 5 folds
            manifest = json.loads((out / 'pairs_manifest.json').read_text(encoding='utf-8'))
            doc_folds: dict[str, set[int]] = {}
            for it in manifest['items']:
                doc_folds.setdefault(it['doc'], set()).add(int(it['fold']))
            for d, fset in doc_folds.items():
                self.assertEqual(len(fset), 1, f'doc {d} leaked across folds {fset}')

            # Start loopback LLM server for generate & verify
            server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _LoopbackLLMHandler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base_url = f'http://127.0.0.1:{port}'
            try:
                for arm in mod.MODEL_ARMS:
                    g_res = mod.generate(
                        model_arm=arm,
                        out=out,
                        ood_dir=fx['ood_dir'],
                        bge_dir=fx['bge_dir'],
                        factcg_dir=fx['factcg_dir'],
                        nli_dir=fx['nli_dir'],
                        record_path=rec,
                        expected_sha256=fx['expected_sha256'],
                        base_url=base_url,
                        allow_loopback_test=True,
                        backoff_base=0.0,
                    )
                    self.assertTrue(g_res['smoke_ok'])
                    self.assertEqual(g_res['n_valid'], g_res['n_total_class_a'])

                for arm in mod.MODEL_ARMS:
                    v_res = mod.verify(
                        model_arm=arm,
                        out=out,
                        ood_dir=fx['ood_dir'],
                        bge_dir=fx['bge_dir'],
                        factcg_dir=fx['factcg_dir'],
                        nli_dir=fx['nli_dir'],
                        record_path=rec,
                        expected_sha256=fx['expected_sha256'],
                        base_url=base_url,
                        allow_loopback_test=True,
                        backoff_base=0.0,
                    )
                    self.assertTrue(v_res['smoke_ok'])
                    self.assertTrue(v_res['zero_self_judging'])
                    self.assertEqual(v_res['n_ok'], v_res['n_total_items'])
            finally:
                server.shutdown()
                server.server_close()

            # Stub score-fast cross-encoders & BGE-M3
            def _fake_bidir_model(model_dir, model_key, pair_texts, **kwargs):
                n = len(pair_texts)
                if kwargs['polarity_kind'] == 'factcg':
                    logits = np.zeros((2 * n, 2), dtype=np.float64)
                    for i, (_s1, s2) in enumerate(pair_texts):
                        is_rep = 'paraphrased:' in s2.lower()
                        logits[2 * i] = [-2.0, 3.0] if is_rep else [2.0, -1.5]
                        logits[2 * i + 1] = [-2.0, 2.8] if is_rep else [2.0, -1.2]
                    pol = {'ok': True, 'grounded_idx': 1}
                else:
                    logits = np.zeros((2 * n, 3), dtype=np.float64)
                    for i, (_s1, s2) in enumerate(pair_texts):
                        is_rep = 'paraphrased:' in s2.lower()
                        logits[2 * i] = [3.5, 0.0, -2.5] if is_rep else [-2.0, 1.0, 2.5]
                        logits[2 * i + 1] = [3.2, 0.0, -2.2] if is_rep else [-1.8, 1.0, 2.2]
                    pol = {'ok': True, 'entail_idx': 0, 'contra_idx': 2}
                lat = {
                    'model_key': model_key,
                    'n_warmup': 2,
                    'n_bench': 5,
                    'median_ms': 14.5,
                    'p95_ms': 18.2,
                    'mean_ms': 15.0,
                    'pct_under_100ms': 100.0,
                    'peak_vram_mb': 1200.0,
                }
                return logits, pol, lat

            with (
                mock.patch.object(mod, '_score_bidir_and_benchmark_model', side_effect=_fake_bidir_model),
                mock.patch.object(mod, '_encode_bge_m3_texts', side_effect=_fake_bge_encode),
            ):
                sf = mod.score_fast(
                    out=out,
                    ood_dir=fx['ood_dir'],
                    bge_dir=fx['bge_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha256'],
                )
            self.assertGreater(sf['n_scored_pairs'], 0)

            # Check fast_scores.npz embedded pair_ids & doc_ids metadata
            with np.load(out / 'fast_scores.npz', allow_pickle=False) as fnpz:
                self.assertIn('pair_ids', fnpz)
                self.assertIn('doc_ids', fnpz)
                self.assertEqual(len(fnpz['pair_ids']), len(fnpz['pair_keys']))
                self.assertEqual(len(fnpz['doc_ids']), len(fnpz['pair_keys']))

            # Run evaluate
            ev = mod.evaluate(
                out=out,
                ood_dir=fx['ood_dir'],
                bge_dir=fx['bge_dir'],
                factcg_dir=fx['factcg_dir'],
                nli_dir=fx['nli_dir'],
                record_path=rec,
                expected_sha256=fx['expected_sha256'],
                bootstrap_draws=40,
            )
            self.assertEqual(ev['n_docs'], 10)
            for arm_name in mod.ALL_EVAL_ARMS:
                self.assertIn(arm_name, ev['arms'])
            self.assertIn('stem_arxiv', ev['strata'])
            self.assertIn('gutenberg_prose', ev['strata'])
            self.assertEqual(
                set(ev['verdicts'].keys()),
                {
                    'ood_rd02_generalization_verdict',
                    'ood_fast_vs_slow_verdict',
                    'ood_stem_vs_prose_gap_verdict',
                    'ood_rd01_volume_verdict',
                },
            )
            self.assertEqual(ev['verdicts']['ood_rd02_generalization_verdict'], 'strong_ood_rd02_generalization')
            self.assertEqual(ev['verdicts']['ood_stem_vs_prose_gap_verdict'], 'holds_across_stem_and_prose')

            # Tampered fast_scores.npz doc_ids must fail closed in evaluate()
            with np.load(out / 'fast_scores.npz', allow_pickle=False) as fnpz:
                data = {k: fnpz[k] for k in fnpz.files}
            bad_docs = list(data['doc_ids'])
            bad_docs[0] = 'tampered_doc_id'
            data['doc_ids'] = np.asarray(bad_docs, dtype=str)
            np.savez(out / 'fast_scores.npz', **data)
            with self.assertRaises(SystemExit):
                mod.evaluate(
                    out=out,
                    ood_dir=fx['ood_dir'],
                    bge_dir=fx['bge_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha256'],
                    bootstrap_draws=20,
                )

    def test_evaluate_verdicts_all_branches_and_fail_closed(self) -> None:
        def _arm(roc: float, ci_lo: float, rec_sp: float = 0.90, top_sp: float = 0.90) -> dict:
            return {
                'repetition_roc_auc': {'point': roc, 'ci_lo': ci_lo, 'ci_hi': min(1.0, roc + 0.03)},
                'recap_specificity': {'point': rec_sp},
                'topical_overlap_specificity': {'point': top_sp},
            }

        # Strong generalization + fast matches slow + holds across stem & prose + actionable volume
        arms = {
            'deberta_nli_bidir_min': _arm(0.92, 0.87, 0.88, 0.86),
            'fast_rd_ood_oof': _arm(0.90, 0.84, 0.85, 0.84),
            'slow_rd02_qwen4': _arm(0.91, 0.85, 0.88, 0.87),
            'slow_rd02_qwen38': _arm(0.93, 0.88, 0.90, 0.89),
            'slow_rd02_2m': _arm(0.94, 0.89, 0.91, 0.90),
            'two_layer_rd_ood_oof': _arm(0.95, 0.90, 0.92, 0.91),
        }
        strata = {
            'stem_arxiv': {'two_layer_rd_ood_oof': _arm(0.96, 0.91)},
            'gutenberg_prose': {'two_layer_rd_ood_oof': _arm(0.91, 0.84)},
        }
        deltas = {
            'deberta_nli_bidir_min_vs_slow_rd02_2m': {'delta_roc_auc': {'point': -0.02, 'ci_lo': -0.04}},
            'fast_rd_ood_oof_vs_slow_rd02_2m': {'delta_roc_auc': {'point': -0.04, 'ci_lo': -0.08}},
        }
        v1 = mod.evaluate_verdicts(
            arms=arms, strata=strata, paired_deltas=deltas, rd01_ff_per_doc_at_085=2.4,
        )
        self.assertEqual(v1['ood_rd02_generalization_verdict'], 'strong_ood_rd02_generalization')
        self.assertEqual(v1['ood_fast_vs_slow_verdict'], 'fast_matches_or_beats_slow_ood')
        self.assertEqual(v1['ood_stem_vs_prose_gap_verdict'], 'holds_across_stem_and_prose')
        self.assertEqual(v1['ood_rd01_volume_verdict'], 'actionable_ood_volume')

        # Partial generalization + slow beats fast + stem/prose gap > 0.10 + high volume
        arms_p = {
            'deberta_nli_bidir_min': _arm(0.75, 0.65, 0.70, 0.70),
            'fast_rd_ood_oof': _arm(0.76, 0.66, 0.72, 0.71),
            'slow_rd02_2m': _arm(0.82, 0.74, 0.75, 0.75),
            'two_layer_rd_ood_oof': _arm(0.83, 0.75, 0.76, 0.75),
        }
        strata_gap = {
            'stem_arxiv': {'two_layer_rd_ood_oof': _arm(0.90, 0.84)},
            'gutenberg_prose': {'two_layer_rd_ood_oof': _arm(0.74, 0.62)},
        }
        deltas_slow = {
            'fast_rd_ood_oof_vs_slow_rd02_2m': {'delta_roc_auc': {'point': -0.06, 'ci_lo': -0.12}},
        }
        v2 = mod.evaluate_verdicts(
            arms=arms_p, strata=strata_gap, paired_deltas=deltas_slow, rd01_ff_per_doc_at_085=7.5,
        )
        self.assertEqual(v2['ood_rd02_generalization_verdict'], 'partial_ood_rd02_signal')
        self.assertEqual(v2['ood_fast_vs_slow_verdict'], 'slow_beats_fast_ood')
        self.assertEqual(v2['ood_stem_vs_prose_gap_verdict'], 'stem_prose_gap_detected')
        self.assertEqual(v2['ood_rd01_volume_verdict'], 'high_ood_volume_needs_slow_filter')

        # Fail-closed on None, NaN, inf, -inf, bool
        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False):
            bad_arms = {
                'deberta_nli_bidir_min': {
                    'repetition_roc_auc': {'point': bad, 'ci_lo': bad},
                    'recap_specificity': {'point': bad},
                    'topical_overlap_specificity': {'point': bad},
                },
            }
            vf = mod.evaluate_verdicts(
                arms=bad_arms,
                strata={'stem_arxiv': bad_arms, 'gutenberg_prose': bad_arms},
                paired_deltas={'deberta_nli_bidir_min_vs_slow_rd02_2m': {'delta_roc_auc': {'ci_lo': bad}}},
                rd01_ff_per_doc_at_085=bad,
            )
            self.assertEqual(vf['ood_rd02_generalization_verdict'], 'ood_rd02_fails_to_generalize')
            self.assertEqual(vf['ood_fast_vs_slow_verdict'], 'slow_beats_fast_ood')
            self.assertEqual(vf['ood_stem_vs_prose_gap_verdict'], 'stem_prose_gap_detected')
            self.assertEqual(vf['ood_rd01_volume_verdict'], 'high_ood_volume_needs_slow_filter')

    def test_d089_unload_and_step2_commands_syntax(self) -> None:
        cmds = mod._step2_commands(mod.OUT, mod.RECORD)
        self.assertIn('gpu.3090:1 cpu:4', cmds['build_pairs'])
        self.assertIn('gpu.3090:1 cpu:4', cmds['score_fast'])
        self.assertIn('llm=qwen4-35b-a3b-iq4', cmds['generate_qwen4_35b'])
        self.assertIn('llm=qwen3.8-27b-hq', cmds['generate_qwen38_27b'])
        for name, cmd in cmds.items():
            proc = subprocess.run(['bash', '-n', '-c', cmd], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f'bash -n failed for {name}: {proc.stderr}')


if __name__ == '__main__':
    unittest.main()
