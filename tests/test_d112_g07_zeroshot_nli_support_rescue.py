"""Tests for MV-115 Step 1: D-112 G-07.2 Zero-Shot Pretrained Factual-Grounding & NLI Cross-Encoder Support Retrieval Rescue."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_g07_modernbert_xenc_rescue as mv112
from experiments import d112_g07_zeroshot_nli_support_rescue as mv115
from tests.test_d112_5x_g05_operational_discovery import _sha256_file, _write_json
from tests.test_d112_g07_modernbert_xenc_rescue import _build_synthetic_mv112_fixture


def _make_symlinked_hf_dir(root: Path, name: str, files: tuple[str, ...], tag: str) -> tuple[Path, dict[str, str]]:
    """Create a synthetic HF snapshot dir with symlinks to a blobs/ dir to verify realpath hashing."""
    blobs = root / f'{name}_blobs'
    snap = root / f'{name}_snapshot'
    blobs.mkdir(parents=True, exist_ok=True)
    snap.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for fname in files:
        blob_path = blobs / f'blob_{fname}'
        blob_path.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_' + f'{tag}_{fname}'.encode('utf-8'))
        link_path = snap / fname
        os.symlink(os.path.relpath(blob_path, snap), link_path)
        hashes[fname] = _sha256_file(blob_path)
    return snap, hashes


def _build_synthetic_mv115_fixture(
    root: Path,
    *,
    opaque_bytes_for_blindness: bool = False,
    n_docs: int = 10,
    sections_per_doc: int = 2,
    paras_per_sec: int = 3,
    dim: int = 16,
    seed: int = 115901,
) -> dict:
    """Build synthetic upstream fixture (36 pinned files: mv84+mv90+mv92+mv94+mv104+mv110+mv112+factcg+deberta_nli)."""
    mv115_out = root / 'mv115-r313'
    record_path = root / 'mv115_prereg.json'
    factcg_dir, factcg_hashes = _make_symlinked_hf_dir(root, 'factcg', mv115.HF_SNAPSHOT_PINNED_FILES, 'factcg')
    nli_dir, nli_hashes = _make_symlinked_hf_dir(root, 'deberta_nli', mv115.HF_SNAPSHOT_PINNED_FILES, 'deberta_nli')

    if opaque_bytes_for_blindness:
        fx112 = _build_synthetic_mv112_fixture(root, opaque_bytes_for_blindness=True)
        mv84_hashes = {k: fx112['expected_sha256']['mv84'][k] for k in mv115.MV84_PINNED_FILES}
        mv112_dir = fx112['mv112_out']
        mv112_dir.mkdir(parents=True, exist_ok=True)
        mv112_hashes: dict[str, str] = {}
        for name in mv115.MV112_PINNED_FILES:
            p = mv112_dir / name
            p.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_mv112_' + name.encode('utf-8'))
            mv112_hashes[name] = _sha256_file(p)
        expected_sha256 = {
            'mv84': mv84_hashes,
            'mv90': dict(fx112['expected_sha256']['mv90']),
            'mv92': dict(fx112['expected_sha256']['mv92']),
            'mv94': dict(fx112['expected_sha256']['mv94']),
            'mv104': dict(fx112['expected_sha256']['mv104']),
            'mv110': dict(fx112['expected_sha256']['mv110']),
            'mv112': mv112_hashes,
            'factcg': factcg_hashes,
            'deberta_nli': nli_hashes,
        }
        return {
            'mv84_dir': fx112['mv84_dir'],
            'mv90_results_path': fx112['mv90_results_path'],
            'mv92_dir': fx112['mv92_dir'],
            'mv94_dir': fx112['mv94_dir'],
            'mv104_dir': fx112['mv104_dir'],
            'mv110_dir': fx112['mv110_dir'],
            'mv112_dir': mv112_dir,
            'factcg_dir': factcg_dir,
            'nli_dir': nli_dir,
            'mv115_out': mv115_out,
            'record_path': record_path,
            'expected_sha256': expected_sha256,
        }

    # Build full synthetic MV-112 upstream (including MV-84..MV-112 results)
    fx112 = _build_synthetic_mv112_fixture(
        root,
        opaque_bytes_for_blindness=False,
        n_docs=n_docs,
        sections_per_doc=sections_per_doc,
        paras_per_sec=paras_per_sec,
        dim=dim,
        seed=seed,
    )
    mv112.freeze(
        mv84_dir=fx112['mv84_dir'],
        mv90_results_path=fx112['mv90_results_path'],
        mv92_dir=fx112['mv92_dir'],
        mv94_dir=fx112['mv94_dir'],
        mv104_dir=fx112['mv104_dir'],
        mv110_dir=fx112['mv110_dir'],
        model_dir=fx112['model_dir'],
        out=fx112['mv112_out'],
        record_path=fx112['record_path'],
        expected_sha256=fx112['expected_sha256'],
    )
    man112 = mv112.build_candidates(
        out=fx112['mv112_out'],
        mv84_dir=fx112['mv84_dir'],
        mv90_results_path=fx112['mv90_results_path'],
        mv92_dir=fx112['mv92_dir'],
        mv94_dir=fx112['mv94_dir'],
        mv104_dir=fx112['mv104_dir'],
        mv110_dir=fx112['mv110_dir'],
        model_dir=fx112['model_dir'],
        record_path=fx112['record_path'],
        expected_sha256=fx112['expected_sha256'],
    )
    frz112_sha = man112['freeze_sha256']
    oof_scores_by_query = {}
    for q in man112['queries']:
        pos_set = set(q['pos_eval_idxs'])
        c_entries = []
        for c in q['xenc_candidates']:
            logit = 2.5 if c['eval_idx'] in pos_set else -1.5
            prob = 1.0 / (1.0 + math.exp(-logit))
            c_entries.append({
                'eval_idx': int(c['eval_idx']),
                'xenc_logit': float(logit),
                'xenc_prob': float(prob),
            })
        oof_scores_by_query[q['query_id']] = {'fold': int(q['fold']), 'candidates': c_entries}
    _write_json(fx112['mv112_out'] / 'oof_xenc_scores.json', {
        'row': mv112.ROW,
        'gate': mv112.GATE,
        'freeze_sha256': frz112_sha,
        'zero_doc_leakage': True,
        'queries': oof_scores_by_query,
    })
    _write_json(fx112['mv112_out'] / 'latency_benchmark.json', {
        'row': mv112.ROW,
        'gate': mv112.GATE,
        'freeze_sha256': frz112_sha,
        'n_warmup': 5,
        'n_bench': 50,
        'median_ms': 42.5,
        'p95_ms': 51.0,
        'mean_ms': 43.1,
        'pct_under_250ms': 100.0,
        'peak_vram_mb': 1850.0,
    })
    res112 = mv112.evaluate(
        out=fx112['mv112_out'],
        mv84_dir=fx112['mv84_dir'],
        mv90_results_path=fx112['mv90_results_path'],
        mv92_dir=fx112['mv92_dir'],
        mv94_dir=fx112['mv94_dir'],
        mv104_dir=fx112['mv104_dir'],
        mv110_dir=fx112['mv110_dir'],
        model_dir=fx112['model_dir'],
        record_path=fx112['record_path'],
        expected_sha256=fx112['expected_sha256'],
        bootstrap_draws=10,
    )

    mv84_hashes = {k: fx112['expected_sha256']['mv84'][k] for k in mv115.MV84_PINNED_FILES}
    mv112_dir = fx112['mv112_out']
    mv112_hashes = {f: _sha256_file(mv112_dir / f) for f in mv115.MV112_PINNED_FILES}
    expected_sha256 = {
        'mv84': mv84_hashes,
        'mv90': dict(fx112['expected_sha256']['mv90']),
        'mv92': dict(fx112['expected_sha256']['mv92']),
        'mv94': dict(fx112['expected_sha256']['mv94']),
        'mv104': dict(fx112['expected_sha256']['mv104']),
        'mv110': dict(fx112['expected_sha256']['mv110']),
        'mv112': mv112_hashes,
        'factcg': factcg_hashes,
        'deberta_nli': nli_hashes,
    }
    return {
        'mv84_dir': fx112['mv84_dir'],
        'mv90_results_path': fx112['mv90_results_path'],
        'mv92_dir': fx112['mv92_dir'],
        'mv94_dir': fx112['mv94_dir'],
        'mv104_dir': fx112['mv104_dir'],
        'mv110_dir': fx112['mv110_dir'],
        'mv112_dir': mv112_dir,
        'factcg_dir': factcg_dir,
        'nli_dir': nli_dir,
        'mv115_out': mv115_out,
        'record_path': record_path,
        'expected_sha256': expected_sha256,
        'man112': man112,
        'res112': res112,
    }


def _make_verdict_slices(
    *,
    primary_r5_all: float = 0.70,
    primary_r5_lo: float = 0.62,
    delta_vs_mv110_lo: float = -0.01,
    fast_nli_r5_all: float | None = None,
    slow_mv110_r5_all: float = 0.6863,
    fast_minus_slow_lo: float = -0.01,
    primary_r5_b2: float = 0.72,
) -> dict:
    fast_r5 = primary_r5_all if fast_nli_r5_all is None else fast_nli_r5_all
    all_arms = {
        'mv104_evprior_oof': {'recall_at_5': {'figure': 0.6140, 'ci_lo': 0.55}},
        'mv110_evprior_rerank_2m_qwen': {'recall_at_5': {'figure': 0.6800, 'ci_lo': 0.60}},
        'mv110_two_layer_evprior_qwen38_oof': {'recall_at_5': {'figure': slow_mv110_r5_all, 'ci_lo': 0.62}},
        'mv110_two_layer_evprior_2m_oof': {'recall_at_5': {'figure': 0.6837, 'ci_lo': 0.62}},
        'mv112_two_layer_evprior_xenc_qwen2m_oof': {'recall_at_5': {'figure': 0.6930, 'ci_lo': 0.63}},
        'factcg_zeroshot_top40': {'recall_at_5': {'figure': primary_r5_all, 'ci_lo': primary_r5_lo}},
        'deberta_nli_zeroshot_top40': {'recall_at_5': {'figure': primary_r5_all, 'ci_lo': primary_r5_lo}},
        'two_layer_evprior_nli_fast_oof': {'recall_at_5': {'figure': fast_r5, 'ci_lo': primary_r5_lo}},
        'two_layer_evprior_nli_qwen38_oof': {'recall_at_5': {'figure': primary_r5_all, 'ci_lo': primary_r5_lo}},
        'two_layer_evprior_nli_qwen2m_oof': {'recall_at_5': {'figure': primary_r5_all, 'ci_lo': primary_r5_lo}},
    }
    all_deltas = {}
    for arm in mv115.PRIMARY_ARMS:
        lo_val = fast_minus_slow_lo if arm == 'two_layer_evprior_nli_fast_oof' else delta_vs_mv110_lo
        all_deltas[f'{arm}_minus_mv110_two_layer_evprior_qwen38_oof'] = {
            'recall_at_5': {'figure': 0.01, 'ci_lo': lo_val},
        }
    b2_arms = {
        arm: {'recall_at_5': {'figure': primary_r5_b2, 'ci_lo': primary_r5_b2 - 0.05}}
        for arm in mv115.ALL_ARMS
    }
    return {
        'all_eligible': {'arms': all_arms, 'deltas': all_deltas},
        'mv94_b2_74_slice': {'arms': b2_arms, 'deltas': {}},
    }


class TestMV115ZeroShotNLISupportRescue(unittest.TestCase):
    def test_step1_blindness_hashes_36_opaque_bytes_only_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv115_fixture(Path(td), opaque_bytes_for_blindness=True)
            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mv115.freeze(
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    mv112_dir=fx['mv112_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    out=fx['mv115_out'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
                ver = mv115.verify_freeze(
                    out=fx['mv115_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    mv112_dir=fx['mv112_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

            self.assertTrue(ver['ok'])
            self.assertEqual(sorted(p.name for p in fx['mv115_out'].iterdir()), ['freeze.json'])
            self.assertIs(frz['step2_run'], False)
            self.assertIs(frz['upstream_json_parsed'], False)
            self.assertIs(frz['np_load_called'], False)
            self.assertIs(frz['model_weights_loaded'], False)
            self.assertEqual(frz['gpu_runs'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertEqual(frz['scoring_spec']['factcg_grounded_label_idx'], 1)

            total_files = sum(len(v) for v in frz['upstream_sha256'].values())
            self.assertEqual(total_files, 36)
            self.assertEqual(
                set(frz['upstream_sha256'].keys()),
                {'mv84', 'mv90', 'mv92', 'mv94', 'mv104', 'mv110', 'mv112', 'factcg', 'deberta_nli'},
            )

            # Fail closed on extra file in Step 1 out dir
            extra = fx['mv115_out'] / 'stray.txt'
            extra.write_text('stray', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv115.verify_freeze(
                    out=fx['mv115_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    mv112_dir=fx['mv112_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            extra.unlink()

            # Fail closed on tampered symlink target in HF snapshot dir
            real_target = Path(os.path.realpath(fx['factcg_dir'] / 'config.json'))
            real_target.write_bytes(b'TAMPERED')
            with self.assertRaises(SystemExit):
                mv115.verify_freeze(
                    out=fx['mv115_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    mv112_dir=fx['mv112_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

    def test_factcg_and_nli_polarity_check_logic_and_fail_closed(self) -> None:
        self.assertEqual(mv115.FACTCG_GROUNDED_LABEL_IDX, 1)
        self.assertEqual(mv115.FACTCG_UNGROUNDED_LABEL_IDX, 0)
        self.assertEqual(mv115.NLI_ENTAIL_LABEL_IDX, 0)
        self.assertEqual(mv115.NLI_CONTRA_LABEL_IDX, 2)

        ok_f = mv115.check_factcg_polarity_logits(
            np.asarray([[-0.32, 0.47], [0.21, -0.19]], dtype=np.float64),
            expected_grounded_idx=1,
        )
        self.assertTrue(ok_f['ok'])
        self.assertEqual(ok_f['grounded_label_idx'], 1)
        self.assertGreater(ok_f['entailed_grounded_logit'], 0.0)
        self.assertLess(ok_f['contradicted_grounded_logit'], 0.0)

        # Flipped polarity must fail closed
        with self.assertRaises(SystemExit):
            mv115.check_factcg_polarity_logits(
                np.asarray([[0.47, -0.32], [-0.19, 0.21]], dtype=np.float64),
                expected_grounded_idx=1,
            )
        # Non-finite or wrong shape must fail closed
        with self.assertRaises(SystemExit):
            mv115.check_factcg_polarity_logits(
                np.asarray([[float('nan'), 0.5], [0.2, -0.2]], dtype=np.float64),
                expected_grounded_idx=1,
            )
        with self.assertRaises(SystemExit):
            mv115.check_factcg_polarity_logits(np.asarray([[0.1, 0.2, 0.3]], dtype=np.float64))

        # DeBERTa-NLI polarity & id2label check
        id2label_ok = {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
        ok_n = mv115.check_nli_polarity_logits(
            np.asarray([[5.1, -2.0, -3.3], [-3.1, -2.6, 5.6]], dtype=np.float64),
            id2label=id2label_ok,
        )
        self.assertTrue(ok_n['ok'])
        with self.assertRaises(SystemExit):
            mv115.check_nli_polarity_logits(
                np.asarray([[5.1, -2.0, -3.3], [-3.1, -2.6, 5.6]], dtype=np.float64),
                id2label={0: 'contradiction', 1: 'neutral', 2: 'entailment'},
            )
        with self.assertRaises(SystemExit):
            mv115.check_nli_polarity_logits(
                np.asarray([[-3.1, -2.6, 5.6], [5.1, -2.0, -3.3]], dtype=np.float64),
                id2label=id2label_ok,
            )

    def test_factcg_polarity_real_local_snapshot_cpu(self) -> None:
        """Pure-CPU synthetic polarity check on actual local offline FactCG-DeBERTa-v3-Large snapshot (0 private data)."""
        if not mv115.FACTCG_MODEL_DIR.is_dir():
            self.skipTest('local offline FactCG snapshot not present')
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            in_proc = True
        except ImportError:
            in_proc = False

        if in_proc:
            res = mv115.verify_factcg_snapshot_polarity_cpu(mv115.FACTCG_MODEL_DIR)
            self.assertTrue(res['ok'])
            self.assertEqual(res['grounded_label_idx'], mv115.FACTCG_GROUNDED_LABEL_IDX)
            return

        if not mv115.TRAIN_PYTHON.is_file():
            self.skipTest('torch/transformers not installed and train venv not present')

        env = {
            **os.environ,
            'PYTHONPATH': '.',
            'OPENBLAS_NUM_THREADS': '2',
            'OMP_NUM_THREADS': '2',
            'MKL_NUM_THREADS': '2',
            'HF_HUB_OFFLINE': '1',
            'TRANSFORMERS_OFFLINE': '1',
            'USE_HUB_KERNELS': 'NO',
        }
        proc = subprocess.run(
            [
                str(mv115.TRAIN_PYTHON),
                '-c',
                (
                    'import json; from experiments import d112_g07_zeroshot_nli_support_rescue as m; '
                    'print(json.dumps(m.verify_factcg_snapshot_polarity_cpu()))'
                ),
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f'FactCG polarity subprocess failed: {proc.stderr}')
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload['ok'])
        self.assertEqual(payload['grounded_label_idx'], mv115.FACTCG_GROUNDED_LABEL_IDX)
        self.assertGreater(payload['entailed_grounded_logit'], 0.0)
        self.assertLess(payload['contradicted_grounded_logit'], 0.0)

    def test_evaluate_end_to_end_5_primary_arms_parity_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv115_fixture(Path(td))
            frz = mv115.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                mv112_dir=fx['mv112_dir'],
                factcg_dir=fx['factcg_dir'],
                nli_dir=fx['nli_dir'],
                out=fx['mv115_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            frz_sha = _sha256_file(fx['mv115_out'] / 'freeze.json')
            man112 = fx['man112']

            # Write synthetic zeroshot_scores.npz, score_summary.json, and latency_benchmark.json
            q_ids: list[str] = []
            q_offsets: list[int] = [0]
            cand_eis: list[int] = []
            fcg_logit: list[float] = []
            fcg_prob: list[float] = []
            nli_ent: list[float] = []
            nli_con: list[float] = []
            nli_eprob: list[float] = []
            nli_diff: list[float] = []

            for q in man112['queries']:
                q_ids.append(q['query_id'])
                pos_set = set(q['pos_eval_idxs'])
                for c in q['xenc_candidates']:
                    ei = int(c['eval_idx'])
                    is_pos = ei in pos_set
                    fl = 3.2 if is_pos else -1.8
                    fp = 1.0 / (1.0 + math.exp(-fl))
                    ne = 4.0 if is_pos else -1.5
                    nc = -2.5 if is_pos else 2.2
                    ep = math.exp(ne) / (math.exp(ne) + math.exp(0.0) + math.exp(nc))
                    cand_eis.append(ei)
                    fcg_logit.append(fl)
                    fcg_prob.append(fp)
                    nli_ent.append(ne)
                    nli_con.append(nc)
                    nli_eprob.append(ep)
                    nli_diff.append(ne - nc)
                q_offsets.append(len(cand_eis))

            npz_path = fx['mv115_out'] / 'zeroshot_scores.npz'
            np.savez(
                npz_path,
                freeze_sha256=np.asarray(frz_sha),
                query_ids=np.asarray(q_ids, dtype=object),
                query_offsets=np.asarray(q_offsets, dtype=np.int64),
                candidate_eval_idxs=np.asarray(cand_eis, dtype=np.int64),
                factcg_grounded_logit=np.asarray(fcg_logit, dtype=np.float64),
                factcg_grounded_prob=np.asarray(fcg_prob, dtype=np.float64),
                nli_entail_logit=np.asarray(nli_ent, dtype=np.float64),
                nli_contra_logit=np.asarray(nli_con, dtype=np.float64),
                nli_entail_prob=np.asarray(nli_eprob, dtype=np.float64),
                nli_entail_minus_contra=np.asarray(nli_diff, dtype=np.float64),
            )
            lat_payload = {
                'row': mv115.ROW,
                'gate': mv115.GATE,
                'freeze_sha256': frz_sha,
                'n_warmup': 5,
                'n_bench': 50,
                'factcg': {
                    'median_ms': 85.0,
                    'p95_ms': 95.0,
                    'mean_ms': 86.2,
                    'pct_under_250ms': 100.0,
                    'peak_vram_mb': 1900.0,
                },
                'deberta_nli': {
                    'median_ms': 88.0,
                    'p95_ms': 99.0,
                    'mean_ms': 89.1,
                    'pct_under_250ms': 100.0,
                    'peak_vram_mb': 1920.0,
                },
                'min_median_ms': 85.0,
            }
            _write_json(fx['mv115_out'] / 'latency_benchmark.json', lat_payload)
            _write_json(fx['mv115_out'] / 'score_summary.json', {
                'row': mv115.ROW,
                'gate': mv115.GATE,
                'freeze_sha256': frz_sha,
                'zeroshot_scores_sha256': _sha256_file(npz_path),
                'n_queries': len(q_ids),
                'n_pairs': len(cand_eis),
                'factcg_grounded_label_idx': mv115.FACTCG_GROUNDED_LABEL_IDX,
                'latency_benchmark': lat_payload,
            })

            res1 = mv115.evaluate(
                out=fx['mv115_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                mv112_dir=fx['mv112_dir'],
                factcg_dir=fx['factcg_dir'],
                nli_dir=fx['nli_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
                bootstrap_draws=20,
            )
            res2 = mv115.evaluate(
                out=fx['mv115_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                mv112_dir=fx['mv112_dir'],
                factcg_dir=fx['factcg_dir'],
                nli_dir=fx['nli_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
                bootstrap_draws=20,
            )
            self.assertEqual(res1, res2)
            self.assertTrue(res1['mv104_parity']['ok'])
            self.assertLessEqual(res1['mv104_parity']['max_abs_diff'], 1e-12)
            self.assertTrue(res1['mv110_parity']['ok'])
            self.assertLessEqual(res1['mv110_parity']['max_abs_diff'], 1e-12)
            self.assertTrue(res1['mv112_parity']['ok'])
            self.assertLessEqual(res1['mv112_parity']['max_abs_diff'], 1e-12)
            self.assertIs(frz['step2_run'], False)

            expected_metrics = {
                'recall_at_5',
                'hit_at_5',
                'recall_at_1',
                'recall_at_20',
                'recall_at_40',
                'mrr',
                'ndcg_at_5',
                'same_section_hit_share',
            }
            for sl_name in ('all_eligible', 'mv94_b2_74_slice'):
                sl = res1['slices'][sl_name]
                self.assertEqual(set(sl['arms'].keys()), set(mv115.ALL_ARMS))
                for arm in mv115.ALL_ARMS:
                    self.assertEqual(set(sl['arms'][arm].keys()), expected_metrics)
                self.assertIn('two_layer_evprior_nli_fast_oof_minus_mv110_two_layer_evprior_qwen38_oof', sl['deltas'])
                self.assertIn('two_layer_evprior_nli_qwen2m_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof', sl['deltas'])

            expected_n_feats = {
                'two_layer_evprior_nli_fast_oof': 4,
                'two_layer_evprior_nli_qwen38_oof': 6,
                'two_layer_evprior_nli_qwen2m_oof': 7,
            }
            for arm, nf in expected_n_feats.items():
                finfo = res1['two_layer_oof_fold_info'][arm]
                self.assertEqual(len(finfo), 5)
                for fold_k, info in finfo.items():
                    self.assertTrue(info['converged'], f'{arm} fold {fold_k} did not converge')
                    self.assertLessEqual(info['grad_norm'], 1e-12)
                    self.assertEqual(len(info['weights']), nf)

            self.assertEqual(res1['verdicts']['nli_latency_viability_verdict'], 'under_250ms_per_query')

            # Fail closed on freeze_sha256 mismatch in score_summary.json
            _write_json(fx['mv115_out'] / 'score_summary.json', {
                'row': mv115.ROW,
                'gate': mv115.GATE,
                'freeze_sha256': '0' * 64,
                'zeroshot_scores_sha256': _sha256_file(npz_path),
            })
            with self.assertRaises(SystemExit):
                mv115.evaluate(
                    out=fx['mv115_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    mv112_dir=fx['mv112_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    bootstrap_draws=10,
                )

    def test_evaluate_verdicts_exhaustive_4_axes_and_fail_closed(self) -> None:
        # 1. Rescues G-07.2 bar + fast clears slow + b2 clears + under 250ms
        v1 = mv115.evaluate_verdicts(
            _make_verdict_slices(primary_r5_all=0.82, primary_r5_lo=0.76, primary_r5_b2=0.81),
            {'factcg': {'median_ms': 120.0}, 'deberta_nli': {'median_ms': 130.0}},
        )
        self.assertEqual(v1, {
            'g07_2_nli_rescue_bar_verdict': 'rescues_g07_2_bar',
            'g07_2_fast_nli_vs_slow_llm_verdict': 'fast_nli_clears_or_matches_slow_llm',
            'g07_2_b2_slice_nli_verdict': 'b2_slice_clears_g07_2_bar',
            'nli_latency_viability_verdict': 'under_250ms_per_query',
        })

        # 2. Beats MV-110 below bar + fast matches via ci_lo >= -0.02 + b2 below + over 250ms
        v2 = mv115.evaluate_verdicts(
            _make_verdict_slices(
                primary_r5_all=0.75,
                primary_r5_lo=0.70,
                delta_vs_mv110_lo=0.01,
                fast_nli_r5_all=0.68,
                slow_mv110_r5_all=0.6863,
                fast_minus_slow_lo=-0.015,
                primary_r5_b2=0.79,
            ),
            {'factcg': {'median_ms': 250.1}, 'deberta_nli': {'median_ms': 300.0}},
        )
        self.assertEqual(v2, {
            'g07_2_nli_rescue_bar_verdict': 'beats_mv110_below_g07_2_bar',
            'g07_2_fast_nli_vs_slow_llm_verdict': 'fast_nli_clears_or_matches_slow_llm',
            'g07_2_b2_slice_nli_verdict': 'b2_slice_below_g07_2_bar',
            'nli_latency_viability_verdict': 'over_250ms_per_query',
        })

        # 3. No gain over MV-110 + slow LLM beats fast significantly + exact 250.0ms boundary via min()
        v3 = mv115.evaluate_verdicts(
            _make_verdict_slices(
                primary_r5_all=0.64,
                primary_r5_lo=0.58,
                delta_vs_mv110_lo=-0.05,
                fast_nli_r5_all=0.64,
                slow_mv110_r5_all=0.6863,
                fast_minus_slow_lo=-0.03,
                primary_r5_b2=0.65,
            ),
            {'factcg': {'median_ms': 250.0}, 'deberta_nli': {'median_ms': 310.0}},
        )
        self.assertEqual(v3, {
            'g07_2_nli_rescue_bar_verdict': 'no_gain_over_mv110',
            'g07_2_fast_nli_vs_slow_llm_verdict': 'slow_llm_beats_fast_nli_significantly',
            'g07_2_b2_slice_nli_verdict': 'b2_slice_below_g07_2_bar',
            'nli_latency_viability_verdict': 'under_250ms_per_query',
        })

        # 4. Fail-closed if either model median_ms is <= 0.0, None, NaN, inf, bool, or string
        for bad in (None, 0.0, -5.0, float('nan'), float('inf'), float('-inf'), True, False, '100.0'):
            vf_lat = mv115.evaluate_verdicts(
                _make_verdict_slices(),
                {'factcg': {'median_ms': 100.0}, 'deberta_nli': {'median_ms': bad}},
            )
            self.assertEqual(vf_lat['nli_latency_viability_verdict'], 'over_250ms_per_query')

        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False, '0.99'):
            bad_slices = {
                'all_eligible': {
                    'arms': {
                        arm: {'recall_at_5': {'figure': bad, 'ci_lo': bad}}
                        for arm in mv115.ALL_ARMS
                    },
                    'deltas': {
                        f'{arm}_minus_mv110_two_layer_evprior_qwen38_oof': {
                            'recall_at_5': {'figure': bad, 'ci_lo': bad},
                        }
                        for arm in mv115.PRIMARY_ARMS
                    },
                },
                'mv94_b2_74_slice': {
                    'arms': {
                        arm: {'recall_at_5': {'figure': bad, 'ci_lo': bad}}
                        for arm in mv115.ALL_ARMS
                    },
                },
            }
            vf = mv115.evaluate_verdicts(
                bad_slices,
                {'factcg': {'median_ms': bad}, 'deberta_nli': {'median_ms': bad}},
            )
            self.assertEqual(vf, {
                'g07_2_nli_rescue_bar_verdict': 'no_gain_over_mv110',
                'g07_2_fast_nli_vs_slow_llm_verdict': 'slow_llm_beats_fast_nli_significantly',
                'g07_2_b2_slice_nli_verdict': 'b2_slice_below_g07_2_bar',
                'nli_latency_viability_verdict': 'over_250ms_per_query',
            })

    def test_cli_subcommands_freeze_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv115_fixture(Path(td), opaque_bytes_for_blindness=True)
            common = [
                '--out', str(fx['mv115_out']),
                '--mv84-dir', str(fx['mv84_dir']),
                '--mv90-results', str(fx['mv90_results_path']),
                '--mv92-dir', str(fx['mv92_dir']),
                '--mv94-dir', str(fx['mv94_dir']),
                '--mv104-dir', str(fx['mv104_dir']),
                '--mv110-dir', str(fx['mv110_dir']),
                '--mv112-dir', str(fx['mv112_dir']),
                '--factcg-dir', str(fx['factcg_dir']),
                '--nli-dir', str(fx['nli_dir']),
                '--record', str(fx['record_path']),
            ]
            with mock.patch.object(mv115, 'DEFAULT_EXPECTED_SHA256', fx['expected_sha256']):
                rc1 = mv115.main(['freeze', *common])
                rc2 = mv115.main(['verify-freeze', *common])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            self.assertEqual(sorted(p.name for p in fx['mv115_out'].iterdir()), ['freeze.json'])


if __name__ == '__main__':
    unittest.main()
