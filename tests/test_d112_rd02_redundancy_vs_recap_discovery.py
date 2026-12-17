"""Tests for MV-117 Step 1: D-112 RD-01/RD-02 Cross-Section Redundancy vs Intentional Recap Discovery
(100% synthetic offline).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from experiments import d112_rd02_redundancy_vs_recap_discovery as mod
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


def _make_symlinked_hf_dir(root: Path, name: str, files: tuple[str, ...], tag: str) -> tuple[Path, dict[str, str]]:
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


def _write_dummy_upstream(root: Path) -> dict:
    """Create unparseable raw-byte upstream files with symlinked HF snapshots for Step-1 blindness."""
    mv84 = root / 'mv84'
    mv92 = root / 'mv92'
    mv84.mkdir(parents=True, exist_ok=True)
    mv92.mkdir(parents=True, exist_ok=True)

    for fname in mod.MV84_PINNED_FILES:
        (mv84 / fname).write_bytes(b'\x00\xffUNPARSEABLE_MV84_' + fname.encode('utf-8'))
    for fname in mod.MV92_PINNED_FILES:
        (mv92 / fname).write_bytes(b'\x00\xffUNPARSEABLE_MV92_' + fname.encode('utf-8'))

    bge_dir, bge_hashes = _make_symlinked_hf_dir(root, 'bge_m3', mod.BGE_M3_PINNED_FILES, 'bge_m3')
    factcg_dir, factcg_hashes = _make_symlinked_hf_dir(root, 'factcg', mod.HF_SNAPSHOT_PINNED_FILES, 'factcg')
    nli_dir, nli_hashes = _make_symlinked_hf_dir(root, 'deberta_nli', mod.HF_SNAPSHOT_PINNED_FILES, 'deberta_nli')

    expected_sha = {
        'mv84': {f: mtm._sha256_file(mv84 / f) for f in mod.MV84_PINNED_FILES},
        'mv92': {f: mtm._sha256_file(mv92 / f) for f in mod.MV92_PINNED_FILES},
        'bge_m3': bge_hashes,
        'factcg': factcg_hashes,
        'deberta_nli': nli_hashes,
    }
    return {
        'mv84_dir': mv84,
        'mv92_dir': mv92,
        'bge_dir': bge_dir,
        'factcg_dir': factcg_dir,
        'nli_dir': nli_dir,
        'expected_sha256': expected_sha,
    }


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _build_synthetic_fixture(root: Path, *, n_docs: int = 10) -> dict:
    """Build a complete 100% synthetic MV-84 + MV-92 + HF fixture across 5 folds."""
    rng = np.random.default_rng(117999)
    mv84 = root / 'mv84'
    mv92 = root / 'mv92'
    mv84.mkdir(parents=True, exist_ok=True)
    mv92.mkdir(parents=True, exist_ok=True)

    bge_dir, bge_hashes = _make_symlinked_hf_dir(root, 'bge_m3', mod.BGE_M3_PINNED_FILES, 'bge_m3')
    factcg_dir, factcg_hashes = _make_symlinked_hf_dir(root, 'factcg', mod.HF_SNAPSHOT_PINNED_FILES, 'factcg')
    nli_dir, nli_hashes = _make_symlinked_hf_dir(root, 'deberta_nli', mod.HF_SNAPSHOT_PINNED_FILES, 'deberta_nli')

    # Use top-level plan["roles"] schema as in real MV-84
    plan = {'roles': ROLES_9, 'marks': []}
    (mv84 / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')

    all_docs = [f'synth_doc_{d:02d}' for d in range(n_docs)]
    fold_of_doc = {d: idx % 5 for idx, d in enumerate(all_docs)}

    dim = 16
    table_lines: list[str] = []
    sec_lines: list[str] = []
    role_rows: list[list[float]] = []
    bge_rows: list[np.ndarray] = []

    def _role_vec(primary_idx: int, p_main: float = 0.80) -> list[float]:
        vec = [(1.0 - p_main) / (len(ROLES_9) - 1)] * len(ROLES_9)
        vec[primary_idx] = p_main
        return vec

    for d_idx, doc in enumerate(all_docs):
        fold = fold_of_doc[doc]
        base_topic_a = _unit_vec(rng.normal(size=dim))
        base_topic_b = _unit_vec(rng.normal(size=dim))
        base_topic_c = _unit_vec(rng.normal(size=dim))

        # 3 sections per doc:
        #   sec_0 ("1. Methods"): non-recap body section
        #   sec_1 ("2. Results"): non-recap body section (with high-cosine topical overlap to sec_0)
        #   sec_2 ("3. Conclusion"): recap section (with high-cosine recap to sec_1)
        sections_spec = [
            (
                f'sec_{d_idx:02d}_0',
                '1. Methods',
                [
                    (
                        f'In study {d_idx}, we calibrated the synthetic sensor array across twelve controlled laboratory trials to reduce drift.',
                        _unit_vec(base_topic_a + 0.05 * rng.normal(size=dim)),
                        _role_vec(4),
                    ),
                    (
                        f'Each experimental run in study {d_idx} recorded temperature and pressure gradients at uniform intervals across the chamber.',
                        _unit_vec(base_topic_b + 0.05 * rng.normal(size=dim)),
                        _role_vec(4),
                    ),
                    (
                        f'The preprocessing pipeline for study {d_idx} normalized baseline signals before computing downstream spectral indicators.',
                        _unit_vec(base_topic_c + 0.05 * rng.normal(size=dim)),
                        _role_vec(4),
                    ),
                    (
                        f'Calibration checks in study {d_idx} verified stable repeatability across independent operator shifts and equipment setups.',
                        _unit_vec(rng.normal(size=dim)),
                        _role_vec(7),
                    ),
                ],
            ),
            (
                f'sec_{d_idx:02d}_1',
                '2. Results',
                [
                    (
                        f'Analysis of study {d_idx} shows that thermal stability improved substantially after applying the calibrated laboratory procedure.',
                        _unit_vec(base_topic_a + 0.25 * rng.normal(size=dim)),  # high-cosine topical overlap (~0.80-0.90)
                        _role_vec(5),
                    ),
                    (
                        f'Measurements in study {d_idx} revealed distinct pressure fluctuations along the boundary layer during rapid cooling phases.',
                        _unit_vec(base_topic_b + 0.28 * rng.normal(size=dim)),  # topical overlap
                        _role_vec(5),
                    ),
                    (
                        f'Spectral indicators from study {d_idx} diverged sharply whenever ambient humidity exceeded the nominal operating envelope.',
                        _unit_vec(base_topic_c + 0.26 * rng.normal(size=dim)),  # topical overlap
                        _role_vec(5),
                    ),
                    (
                        f'Across all replicates in study {d_idx}, variance remained tightly bounded within expected analytical tolerances.',
                        _unit_vec(rng.normal(size=dim)),
                        _role_vec(5),
                    ),
                ],
            ),
            (
                f'sec_{d_idx:02d}_2',
                '3. Conclusion',
                [
                    (
                        f'In summary for study {d_idx}, calibrated laboratory procedures substantially improved overall thermal stability across trials.',
                        _unit_vec(base_topic_a + 0.08 * rng.normal(size=dim)),  # high-cosine intentional recap
                        _role_vec(0),
                    ),
                    (
                        f'Concluding study {d_idx}, boundary-layer pressure fluctuations during cooling represent a key operational consideration.',
                        _unit_vec(base_topic_b + 0.08 * rng.normal(size=dim)),  # high-cosine intentional recap
                        _role_vec(0),
                    ),
                    (
                        f'Overall in study {d_idx}, maintaining ambient humidity inside nominal bounds preserves reliable spectral indicators.',
                        _unit_vec(base_topic_c + 0.08 * rng.normal(size=dim)),  # high-cosine intentional recap
                        _role_vec(0),
                    ),
                ],
            ),
        ]

        for sec_id, heading, sents in sections_spec:
            frame = [s[0] for s in sents]
            sec_lines.append(json.dumps({
                'area': 'synthetic',
                'doc': doc,
                'section': sec_id,
                'heading': heading,
                'paragraphs': [{'frame': frame}],
                'use': 'main',
            }))
            for local_sent, (_text, vec, r_vec) in enumerate(sents):
                table_lines.append(json.dumps({
                    'doc': doc,
                    'section': sec_id,
                    'sentence': local_sent,
                    'fold': fold,
                }))
                role_rows.append(r_vec)
                bge_rows.append(vec)

    (mv84 / 'sections_compat.jsonl').write_text('\n'.join(sec_lines) + '\n', encoding='utf-8')
    (mv84 / 'table_compat.jsonl').write_text('\n'.join(table_lines) + '\n', encoding='utf-8')
    role_arr = np.asarray(role_rows, dtype=np.float64)[None, :, :]  # (1, N, 9)
    np.savez(mv84 / 'predictions.npz', shared__role=role_arr)

    bge_mat = np.vstack(bge_rows).astype(np.float64)
    np.savez(mv92 / 'vectors.npz', bge_m3_indep=bge_mat, mv84_oof_hidden=bge_mat.copy())

    expected_sha = {
        'mv84': {f: mtm._sha256_file(mv84 / f) for f in mod.MV84_PINNED_FILES},
        'mv92': {f: mtm._sha256_file(mv92 / f) for f in mod.MV92_PINNED_FILES},
        'bge_m3': bge_hashes,
        'factcg': factcg_hashes,
        'deberta_nli': nli_hashes,
    }
    return {
        'mv84_dir': mv84,
        'mv92_dir': mv92,
        'bge_dir': bge_dir,
        'factcg_dir': factcg_dir,
        'nli_dir': nli_dir,
        'expected_sha256': expected_sha,
    }


class TestMV117RD02Discovery(unittest.TestCase):
    def test_step1_blindness_raw_byte_hashing_only_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            up = _write_dummy_upstream(root)
            out = root / 'out_mv117'
            rec = root / 'prereg.json'

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mod.freeze(
                    mv84_dir=up['mv84_dir'],
                    mv92_dir=up['mv92_dir'],
                    bge_dir=up['bge_dir'],
                    factcg_dir=up['factcg_dir'],
                    nli_dir=up['nli_dir'],
                    out=out,
                    record_path=rec,
                    expected_sha256=up['expected_sha256'],
                )
                ver = mod.verify_freeze(
                    out=out,
                    mv84_dir=up['mv84_dir'],
                    mv92_dir=up['mv92_dir'],
                    bge_dir=up['bge_dir'],
                    factcg_dir=up['factcg_dir'],
                    nli_dir=up['nli_dir'],
                    record_path=rec,
                    expected_sha256=up['expected_sha256'],
                )

            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])
            self.assertFalse(frz['step2_run'])
            self.assertFalse(frz['upstream_json_parsed'])
            self.assertFalse(frz['np_load_called'])
            self.assertFalse(frz['model_weights_loaded'])
            self.assertEqual(frz['gpu_runs'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertEqual(
                set(frz['upstream_sha256'].keys()),
                {'mv84', 'mv92', 'bge_m3', 'factcg', 'deberta_nli'},
            )

            # Extra file refusal
            (out / 'extra.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(
                    out=out,
                    mv84_dir=up['mv84_dir'],
                    mv92_dir=up['mv92_dir'],
                    bge_dir=up['bge_dir'],
                    factcg_dir=up['factcg_dir'],
                    nli_dir=up['nli_dir'],
                    record_path=rec,
                    expected_sha256=up['expected_sha256'],
                )
            (out / 'extra.json').unlink()

            # Upstream tamper refusal (even through symlink target blob)
            blob = root / 'factcg_blobs' / f'blob_{mod.HF_SNAPSHOT_PINNED_FILES[0]}'
            orig_bytes = blob.read_bytes()
            blob.write_bytes(orig_bytes + b'TAMPER')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(
                    out=out,
                    mv84_dir=up['mv84_dir'],
                    mv92_dir=up['mv92_dir'],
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
                    mv84_dir=up['mv84_dir'],
                    mv92_dir=up['mv92_dir'],
                    bge_dir=up['bge_dir'],
                    factcg_dir=up['factcg_dir'],
                    nli_dir=up['nli_dir'],
                    record_path=rec,
                    expected_sha256=up['expected_sha256'],
                )

    def test_heading_normalization_mv84_roles_and_polarity_controls(self) -> None:
        self.assertEqual(mod.normalize_heading_to_section_type('1. Introduction'), 'body')
        self.assertEqual(mod.normalize_heading_to_section_type('2.3 Experimental Methods'), 'body')
        self.assertEqual(mod.normalize_heading_to_section_type('5. Conclusion'), 'conclusion')
        self.assertEqual(mod.normalize_heading_to_section_type('VI. Conclusions and Outlook'), 'conclusions')
        self.assertEqual(mod.normalize_heading_to_section_type('Executive Summary'), 'executive_summary')
        self.assertEqual(mod.normalize_heading_to_section_type('6.2 Policy Recommendations'), 'recommendations')
        self.assertEqual(mod.normalize_heading_to_section_type('Abstract'), 'abstract')
        self.assertEqual(mod.normalize_heading_to_section_type('4. Summary of Findings'), 'summary')

        # MV-84 role extraction supports both top-level plan['roles'] and legacy heads.role.classes
        self.assertEqual(mod._extract_mv84_role_classes({'roles': ROLES_9}), ROLES_9)
        self.assertEqual(
            mod._extract_mv84_role_classes({'heads': {'role': {'classes': ROLES_9}}}),
            ROLES_9,
        )
        with self.assertRaises(SystemExit):
            mod._extract_mv84_role_classes({'roles': ['a'], 'heads': {'role': {'classes': ['b']}}})

        # Polarity controls pass on valid logits and fail-closed on inverted logits
        ok_fcg = np.array([[-2.0, 2.5], [2.5, -2.0]], dtype=np.float64)
        pol_fcg = mod.check_factcg_polarity_logits(ok_fcg, expected_grounded_idx=1)
        self.assertTrue(pol_fcg['ok'])
        with self.assertRaises(SystemExit):
            mod.check_factcg_polarity_logits(ok_fcg[::-1], expected_grounded_idx=1)

        ok_nli = np.array([[3.0, 0.0, -2.0], [-2.0, 0.0, 3.0]], dtype=np.float64)
        id2label = {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
        pol_nli = mod.check_nli_polarity_logits(ok_nli, id2label=id2label)
        self.assertTrue(pol_nli['ok'])
        with self.assertRaises(SystemExit):
            mod.check_nli_polarity_logits(ok_nli[::-1], id2label=id2label)

    def test_cross_model_invariant_and_validators(self) -> None:
        self.assertEqual(mod.CROSS_MODEL_PARTNER['qwen4_35b'], 'qwen38_27b')
        self.assertEqual(mod.CROSS_MODEL_PARTNER['qwen38_27b'], 'qwen4_35b')
        for arm, partner in mod.CROSS_MODEL_PARTNER.items():
            self.assertNotEqual(arm, partner)

        # Valid verify schema
        v = mod.validate_verify_schema({
            'label': 'repetition',
            'repetition_score': 0.85,
            'rationale': 'Restates the same claim in another body section.',
        })
        self.assertIsNotNone(v)
        assert v is not None
        self.assertEqual(v['label'], 'repetition')
        self.assertAlmostEqual(v['repetition_score'], 0.85)

        # Fail-closed verify schema checks
        for bad in (
            {'label': 'repetition', 'repetition_score': True, 'rationale': 'x'},
            {'label': 'repetition', 'repetition_score': float('nan'), 'rationale': 'x'},
            {'label': 'repetition', 'repetition_score': 1.5, 'rationale': 'x'},
            {'label': 'repetition', 'repetition_score': -0.1, 'rationale': 'x'},
            {'label': 'unknown_class', 'repetition_score': 0.5, 'rationale': 'x'},
            {'label': 'intentional_recap', 'repetition_score': 0.1, 'rationale': '   '},
        ):
            self.assertIsNone(mod.validate_verify_schema(bad))

        # Paraphrase validation rejects identical / too-short text
        src = 'The sensor array was calibrated across twelve laboratory trials to minimize thermal drift.'
        self.assertFalse(mod.validate_paraphrase(src, src)['valid'])
        self.assertFalse(mod.validate_paraphrase(src, 'Too short.')['valid'])
        self.assertTrue(
            mod.validate_paraphrase(
                src,
                'Across twelve controlled lab experiments, we adjusted the sensor array to limit temperature drift.',
            )['valid']
        )

    def test_synthetic_end_to_end_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root, n_docs=10)
            out = root / 'out_mv117'
            rec = root / 'prereg.json'

            mod.freeze(
                mv84_dir=fx['mv84_dir'],
                mv92_dir=fx['mv92_dir'],
                bge_dir=fx['bge_dir'],
                factcg_dir=fx['factcg_dir'],
                nli_dir=fx['nli_dir'],
                out=out,
                record_path=rec,
                expected_sha256=fx['expected_sha256'],
            )

            bp = mod.build_pairs(
                out=out,
                mv84_dir=fx['mv84_dir'],
                mv92_dir=fx['mv92_dir'],
                bge_dir=fx['bge_dir'],
                factcg_dir=fx['factcg_dir'],
                nli_dir=fx['nli_dir'],
                record_path=rec,
                expected_sha256=fx['expected_sha256'],
            )
            self.assertIn('0.85', bp['rd01_sweep']['thresholds'])
            self.assertGreater(bp['class_counts']['planted_repetition'], 0)
            self.assertGreater(bp['class_counts']['intentional_recap'], 0)
            self.assertGreater(bp['class_counts']['topical_overlap'], 0)

            # Verify zero-self-judging refusal when partner generator output is missing
            with self.assertRaises(SystemExit):
                mod.verify(
                    model_arm='qwen4_35b',
                    out=out,
                    mv84_dir=fx['mv84_dir'],
                    mv92_dir=fx['mv92_dir'],
                    bge_dir=fx['bge_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha256'],
                    base_url='http://127.0.0.1:19999',
                    allow_loopback_test=True,
                )

            # Mock local LLM client for both generate and verify (with <think> tags!)
            class FakeClient:
                def __init__(self, base_url: str, api_key: str) -> None:
                    self.base_url = base_url
                    self.api_key = api_key

                def chat_json(self, model: str, sys_p: str, usr_p: str, **kwargs):
                    if 'paraphrase' in sys_p.lower():
                        # Deterministic semantic-preserving synthetic paraphrase
                        tag = 'q4' if 'qwen4' in model else 'q38'
                        out_obj = {
                            'paraphrase': (
                                f'Restated ({tag}): the laboratory procedure adjusted sensor drift and '
                                'confirmed reproducible thermal measurements across trials.'
                            )
                        }
                        text = f'<think>planning paraphrase</think>\n{json.dumps(out_obj)}'
                        return {'text': text, 'finish_reason': 'stop', 'latency_s': 0.01}, None, False
                    else:
                        # Slow RD-02 verifier mock: separate Class A vs B vs C cleanly
                        if 'Restated (' in usr_p:
                            out_obj = {
                                'label': 'repetition',
                                'repetition_score': 0.92,
                                'rationale': 'Unintentional body-to-body paraphrased repetition.',
                            }
                        elif 'conclusion' in usr_p.lower() or 'summary' in usr_p.lower():
                            out_obj = {
                                'label': 'intentional_recap',
                                'repetition_score': 0.08,
                                'rationale': 'Intentional recap in a conclusion/summary section.',
                            }
                        else:
                            out_obj = {
                                'label': 'topical_overlap',
                                'repetition_score': 0.14,
                                'rationale': 'Related topic but distinct empirical point.',
                            }
                        text = f'<think>evaluating pair</think>\n{json.dumps(out_obj)}'
                        return {'text': text, 'finish_reason': 'stop', 'latency_s': 0.01}, None, False

            with mock.patch.object(mod.slow, '_LocalVerifierClient', FakeClient):
                for arm in mod.MODEL_ARMS:
                    gs = mod.generate(
                        model_arm=arm,
                        out=out,
                        mv84_dir=fx['mv84_dir'],
                        mv92_dir=fx['mv92_dir'],
                        bge_dir=fx['bge_dir'],
                        factcg_dir=fx['factcg_dir'],
                        nli_dir=fx['nli_dir'],
                        record_path=rec,
                        expected_sha256=fx['expected_sha256'],
                        base_url='http://127.0.0.1:19999',
                        allow_loopback_test=True,
                        backoff_base=0.0,
                    )
                    self.assertTrue(gs['smoke_ok'])
                    self.assertGreater(gs['n_valid'], 0)

                for arm in mod.MODEL_ARMS:
                    vs = mod.verify(
                        model_arm=arm,
                        out=out,
                        mv84_dir=fx['mv84_dir'],
                        mv92_dir=fx['mv92_dir'],
                        bge_dir=fx['bge_dir'],
                        factcg_dir=fx['factcg_dir'],
                        nli_dir=fx['nli_dir'],
                        record_path=rec,
                        expected_sha256=fx['expected_sha256'],
                        base_url='http://127.0.0.1:19999',
                        allow_loopback_test=True,
                        backoff_base=0.0,
                    )
                    self.assertTrue(vs['smoke_ok'])
                    self.assertEqual(vs['partner_generator_arm'], mod.CROSS_MODEL_PARTNER[arm])
                    self.assertNotEqual(vs['partner_generator_arm'], arm)
                    # Check journal rows enforce zero self-judging on Class A
                    j_rows = [
                        json.loads(line)
                        for line in (out / f'verify_{arm}.jsonl').read_text(encoding='utf-8').splitlines()
                        if line.strip()
                    ]
                    class_a_rows = [r for r in j_rows if r['true_class'] == 'planted_repetition']
                    self.assertGreater(len(class_a_rows), 0)
                    for r in class_a_rows:
                        self.assertEqual(r['generator_arm'], mod.CROSS_MODEL_PARTNER[arm])
                        self.assertNotEqual(r['generator_arm'], arm)

            # Mock score-fast (FactCG + DeBERTa-NLI + BGE-M3 paraphrase encoding)
            def _fake_score_cross_encoder(
                model_dir: Path,
                model_key: str,
                pair_texts: list[tuple[str, str]],
                *,
                batch_size: int,
                device,
                use_amp: bool,
                amp_dtype,
                polarity_kind: str,
            ):
                n = len(pair_texts)
                if polarity_kind == 'factcg':
                    logits = np.zeros((2 * n, 2), dtype=np.float64)
                    for i, (s1, s2) in enumerate(pair_texts):
                        is_rep = ('Restated (' in s2) or ('Restated (' in s1)
                        val = 2.5 if is_rep else -1.5
                        logits[2 * i] = [-val, val]
                        logits[2 * i + 1] = [-val, val]
                    pol = {'ok': True, 'entailed_margin': 4.5, 'contradicted_margin': -4.5}
                    lat = {
                        'model_key': model_key,
                        'n_warmup': 5,
                        'n_bench': 50,
                        'median_ms': 12.5,
                        'p95_ms': 18.0,
                        'mean_ms': 13.0,
                        'pct_under_100ms': 100.0,
                        'peak_vram_mb': 1800.0,
                    }
                    return logits, pol, lat
                else:
                    logits = np.zeros((2 * n, 3), dtype=np.float64)
                    for i, (s1, s2) in enumerate(pair_texts):
                        is_rep = ('Restated (' in s2) or ('Restated (' in s1)
                        if is_rep:
                            logits[2 * i] = [2.8, 0.0, -2.0]
                            logits[2 * i + 1] = [2.6, 0.0, -1.8]
                        else:
                            logits[2 * i] = [-1.0, 1.5, 0.5]
                            logits[2 * i + 1] = [-1.0, 1.5, 0.5]
                    pol = {'ok': True, 'entailed_margin': 5.0, 'contradicted_margin': -5.0}
                    lat = {
                        'model_key': model_key,
                        'n_warmup': 5,
                        'n_bench': 50,
                        'median_ms': 14.0,
                        'p95_ms': 20.0,
                        'mean_ms': 14.5,
                        'pct_under_100ms': 100.0,
                        'peak_vram_mb': 1950.0,
                    }
                    return logits, pol, lat

            def _fake_encode_bge(bge_dir: Path, texts: list[str], *, batch_size: int, device, use_amp: bool, amp_dtype):
                # Deterministic unit vectors in dim=16
                out_vecs = np.zeros((len(texts), 16), dtype=np.float64)
                for i, t in enumerate(texts):
                    seed = sum(ord(c) for c in t) % 10000 + 1
                    r = np.random.default_rng(seed)
                    out_vecs[i] = _unit_vec(r.normal(size=16))
                return out_vecs

            fake_torch = types.SimpleNamespace(
                cuda=types.SimpleNamespace(
                    is_available=lambda: False,
                    is_bf16_supported=lambda: False,
                    get_device_name=lambda _d: 'MockCPU',
                ),
                device=lambda s: types.SimpleNamespace(type=s),
                float32='float32',
                float16='float16',
                bfloat16='bfloat16',
            )
            with (
                mock.patch.dict(sys.modules, {'torch': fake_torch}),
                mock.patch.object(mod, '_score_bidir_and_benchmark_model', _fake_score_cross_encoder),
                mock.patch.object(mod, '_encode_bge_m3_texts', _fake_encode_bge),
            ):
                sf = mod.score_fast(
                    out=out,
                    mv84_dir=fx['mv84_dir'],
                    mv92_dir=fx['mv92_dir'],
                    bge_dir=fx['bge_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha256'],
                )
                self.assertEqual(sf['factcg_grounded_label_idx'], 1)
                self.assertTrue((out / 'fast_scores.npz').is_file())
                self.assertTrue((out / 'latency_benchmark.json').is_file())

            # Evaluate end-to-end
            res = mod.evaluate(
                out=out,
                mv84_dir=fx['mv84_dir'],
                mv92_dir=fx['mv92_dir'],
                bge_dir=fx['bge_dir'],
                factcg_dir=fx['factcg_dir'],
                nli_dir=fx['nli_dir'],
                record_path=rec,
                expected_sha256=fx['expected_sha256'],
                bootstrap_draws=200,
            )
            for arm_name in (
                'bge_cosine',
                'factcg_bidir_min',
                'deberta_nli_bidir_min',
                'fast_rd_oof',
                'slow_rd02_qwen4',
                'slow_rd02_qwen38',
                'slow_rd02_2m',
                'two_layer_rd_oof',
            ):
                self.assertIn(arm_name, res['arms'])
                m = res['arms'][arm_name]
                for mk in (
                    'repetition_roc_auc',
                    'repetition_pr_auc',
                    'balanced_accuracy',
                    'recap_specificity',
                    'topical_overlap_specificity',
                ):
                    self.assertIn(mk, m)
                    self.assertTrue(math.isfinite(m[mk]['point']))

            self.assertIn('rd01_ff_per_doc', res)
            verdicts = res['verdicts']
            self.assertEqual(
                set(verdicts.keys()),
                {
                    'rd02_repetition_bar_verdict',
                    'rd02_fast_vs_slow_verdict',
                    'rd01_unperturbed_volume_verdict',
                    'fast_rd_latency_viability_verdict',
                },
            )
            self.assertEqual(verdicts['rd02_repetition_bar_verdict'], 'clears_rd02_bar_cross_model')
            self.assertEqual(verdicts['fast_rd_latency_viability_verdict'], 'under_100ms_per_pair')

    def test_evaluate_verdicts_all_four_axes_and_fail_closed(self) -> None:
        def _arm(roc: float, ci_lo: float, recap_sp: float, top_sp: float) -> dict:
            return {
                'repetition_roc_auc': {'point': roc, 'ci_lo': ci_lo, 'ci_hi': min(1.0, roc + 0.05)},
                'recap_specificity': {'point': recap_sp, 'ci_lo': recap_sp - 0.05, 'ci_hi': 1.0},
                'topical_overlap_specificity': {'point': top_sp, 'ci_lo': top_sp - 0.05, 'ci_hi': 1.0},
            }

        # 1. All positive branches
        arms = {
            'fast_rd_oof': _arm(0.88, 0.83, 0.85, 0.82),
            'slow_rd02_qwen4': _arm(0.87, 0.82, 0.85, 0.83),
            'slow_rd02_qwen38': _arm(0.89, 0.84, 0.88, 0.86),
            'slow_rd02_2m': _arm(0.90, 0.85, 0.90, 0.88),
            'two_layer_rd_oof': _arm(0.92, 0.87, 0.91, 0.89),
        }
        deltas = {
            'fast_rd_oof_vs_slow_rd02_2m': {'delta_roc_auc': {'point': -0.02, 'ci_lo': -0.04, 'ci_hi': 0.01}},
            'fast_rd_oof_vs_slow_rd02_qwen38': {'delta_roc_auc': {'point': -0.01, 'ci_lo': -0.03, 'ci_hi': 0.02}},
            'fast_rd_oof_vs_slow_rd02_qwen4': {'delta_roc_auc': {'point': 0.01, 'ci_lo': -0.02, 'ci_hi': 0.04}},
        }
        v_pos = mod.evaluate_verdicts(
            arms=arms,
            paired_deltas=deltas,
            rd01_ff_per_doc_at_085=3.2,
            latency={'factcg': {'median_ms': 15.0}, 'deberta_nli': {'median_ms': 18.0}},
        )
        self.assertEqual(v_pos['rd02_repetition_bar_verdict'], 'clears_rd02_bar_cross_model')
        self.assertEqual(v_pos['rd02_fast_vs_slow_verdict'], 'fast_matches_or_beats_slow')
        self.assertEqual(v_pos['rd01_unperturbed_volume_verdict'], 'actionable_volume_after_section_rule')
        self.assertEqual(v_pos['fast_rd_latency_viability_verdict'], 'under_100ms_per_pair')

        # 2. Partial / negative branches
        arms_partial = {
            'fast_rd_oof': _arm(0.62, 0.52, 0.60, 0.60),
            'slow_rd02_qwen4': _arm(0.75, 0.65, 0.70, 0.70),
            'slow_rd02_qwen38': _arm(0.74, 0.64, 0.72, 0.68),
            'slow_rd02_2m': _arm(0.78, 0.68, 0.75, 0.75),
            'two_layer_rd_oof': _arm(0.79, 0.69, 0.76, 0.74),
        }
        deltas_slow_wins = {
            'fast_rd_oof_vs_slow_rd02_2m': {'delta_roc_auc': {'point': -0.16, 'ci_lo': -0.22, 'ci_hi': -0.10}},
        }
        v_part = mod.evaluate_verdicts(
            arms=arms_partial,
            paired_deltas=deltas_slow_wins,
            rd01_ff_per_doc_at_085=8.5,
            latency={'factcg': {'median_ms': 125.0}, 'deberta_nli': {'median_ms': 140.0}},
        )
        self.assertEqual(v_part['rd02_repetition_bar_verdict'], 'partial_signal_below_bar')
        self.assertEqual(v_part['rd02_fast_vs_slow_verdict'], 'slow_beats_fast_significantly')
        self.assertEqual(v_part['rd01_unperturbed_volume_verdict'], 'high_volume_needs_slow_filter')
        self.assertEqual(v_part['fast_rd_latency_viability_verdict'], 'above_100ms_per_pair')

        # 3. Fail-closed on None / NaN / inf / bool / negative
        for bad_val in (None, float('nan'), float('inf'), float('-inf'), True, False, -1.0):
            v_bad = mod.evaluate_verdicts(
                arms={
                    'fast_rd_oof': _arm(0.5, 0.4, 0.5, 0.5),
                    'slow_rd02_2m': {
                        'repetition_roc_auc': {'point': bad_val, 'ci_lo': bad_val},
                        'recap_specificity': {'point': bad_val},
                        'topical_overlap_specificity': {'point': bad_val},
                    },
                },
                paired_deltas={'fast_rd_oof_vs_slow_rd02_2m': {'delta_roc_auc': {'point': bad_val, 'ci_lo': bad_val}}},
                rd01_ff_per_doc_at_085=bad_val,
                latency={'factcg': {'median_ms': bad_val}, 'deberta_nli': {'median_ms': 15.0}},
            )
            self.assertEqual(v_bad['rd02_repetition_bar_verdict'], 'rd02_weak_or_null')
            self.assertEqual(v_bad['rd02_fast_vs_slow_verdict'], 'slow_beats_fast_significantly')
            self.assertEqual(v_bad['rd01_unperturbed_volume_verdict'], 'high_volume_needs_slow_filter')
            self.assertEqual(v_bad['fast_rd_latency_viability_verdict'], 'above_100ms_per_pair')


if __name__ == '__main__':
    unittest.main()
