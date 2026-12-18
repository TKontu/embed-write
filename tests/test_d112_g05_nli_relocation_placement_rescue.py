"""Tests for MV-121 Step 1: D-112 G-05 Placement Cross-Paragraph Discourse-NLI Relocation-Margin
& Two-Layer Rescue (100% synthetic offline).
"""
from __future__ import annotations

import copy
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

from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g05_contrastive_placement_verifier as mv111
from experiments import d112_g05_nli_relocation_placement_rescue as mod
from experiments import d112_mv97_funnel_and_local_grounding as mv100
from experiments import move_tagger_multi as mtm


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
    """Create 23 unparseable raw-byte upstream files with symlinked HF snapshots for Step-1 blindness."""
    mv84 = root / 'mv84'
    mv102 = root / 'mv102'
    mv103 = root / 'mv103'
    mv108 = root / 'mv108'
    mv111_dir = root / 'mv111'
    for d in (mv84, mv102, mv103, mv108, mv111_dir):
        d.mkdir(parents=True, exist_ok=True)

    for fname in mod.MV84_PINNED_FILES:
        (mv84 / fname).write_bytes(b'\x00\xffUNPARSEABLE_MV84_' + fname.encode('utf-8'))
    for fname in mod.MV102_PINNED_FILES:
        (mv102 / fname).write_bytes(b'\x00\xffUNPARSEABLE_MV102_' + fname.encode('utf-8'))
    for fname in mod.MV103_PINNED_FILES:
        (mv103 / fname).write_bytes(b'\x00\xffUNPARSEABLE_MV103_' + fname.encode('utf-8'))
    for fname in mod.MV108_PINNED_FILES:
        (mv108 / fname).write_bytes(b'\x00\xffUNPARSEABLE_MV108_' + fname.encode('utf-8'))
    for fname in mod.MV111_PINNED_FILES:
        (mv111_dir / fname).write_bytes(b'\x00\xffUNPARSEABLE_MV111_' + fname.encode('utf-8'))

    factcg_dir, factcg_hashes = _make_symlinked_hf_dir(root, 'factcg', mod.HF_SNAPSHOT_PINNED_FILES, 'factcg')
    nli_dir, nli_hashes = _make_symlinked_hf_dir(root, 'deberta_nli', mod.HF_SNAPSHOT_PINNED_FILES, 'deberta_nli')

    expected_sha = {
        'mv84': {f: mtm._sha256_file(mv84 / f) for f in mod.MV84_PINNED_FILES},
        'mv102': {f: mtm._sha256_file(mv102 / f) for f in mod.MV102_PINNED_FILES},
        'mv103': {f: mtm._sha256_file(mv103 / f) for f in mod.MV103_PINNED_FILES},
        'mv108': {f: mtm._sha256_file(mv108 / f) for f in mod.MV108_PINNED_FILES},
        'mv111': {f: mtm._sha256_file(mv111_dir / f) for f in mod.MV111_PINNED_FILES},
        'factcg': factcg_hashes,
        'deberta_nli': nli_hashes,
    }
    return {
        'mv84_dir': mv84,
        'mv102_dir': mv102,
        'mv103_dir': mv103,
        'mv108_dir': mv108,
        'mv111_dir': mv111_dir,
        'factcg_dir': factcg_dir,
        'nli_dir': nli_dir,
        'expected_sha256': expected_sha,
    }


def _build_synthetic_fixture(root: Path, *, n_docs: int = 10) -> dict:
    """Build a complete 100% synthetic upstream fixture for MV-121 Step 2 score + evaluate tests."""
    rng = np.random.default_rng(121999)
    mv84 = root / 'mv84'
    mv102 = root / 'mv102'
    mv103 = root / 'mv103'
    mv108 = root / 'mv108'
    mv111_dir = root / 'mv111'
    for d in (mv84, mv102, mv103, mv108, mv111_dir):
        d.mkdir(parents=True, exist_ok=True)

    factcg_dir, factcg_hashes = _make_symlinked_hf_dir(root, 'factcg', mod.HF_SNAPSHOT_PINNED_FILES, 'factcg')
    nli_dir, nli_hashes = _make_symlinked_hf_dir(root, 'deberta_nli', mod.HF_SNAPSHOT_PINNED_FILES, 'deberta_nli')

    all_docs = [f'synth_doc_{d:02d}' for d in range(n_docs)]
    fold_of_doc = {d: idx % 5 for idx, d in enumerate(all_docs)}

    (mv84 / 'plan.json').write_text(json.dumps({'roles': ['other'], 'marks': []}), encoding='utf-8')
    (mv84 / 'sections_compat.jsonl').write_text('', encoding='utf-8')
    (mv84 / 'table_compat.jsonl').write_text('', encoding='utf-8')

    pa_all_meta: list[dict] = []
    funnel_items: list[dict] = []
    j_mv108_q4: list[dict] = []
    j_mv108_q38: list[dict] = []
    j_mv111_q4: list[dict] = []
    j_mv111_q38: list[dict] = []

    for d_idx, doc in enumerate(all_docs):
        fold = fold_of_doc[doc]
        sec = f'sec_{d_idx:02d}_0'
        # 3 paragraphs per section; topic tokens encode true paragraph affinity for deterministic stub scoring
        # Include one 1-sentence paragraph case on even docs to exercise curr_para_len == 1
        p0 = [f'TOPIC_A alpha sentence {d_idx}-0.', f'TOPIC_A alpha sentence {d_idx}-1.']
        p1 = [f'TOPIC_B beta sentence {d_idx}-0.', f'TOPIC_B beta sentence {d_idx}-1.']
        p2 = [f'TOPIC_C gamma sentence {d_idx}-0.'] if d_idx % 2 == 0 else [
            f'TOPIC_C gamma sentence {d_idx}-0.', f'TOPIC_C gamma sentence {d_idx}-1.'
        ]
        base_paras = [p0, p1, p2]

        # 6 items per doc: 2 planted positives (in_funnel=True) + 2 funnel negatives + 2 non-funnel negatives
        item_specs = [
            # (iid, y, in_funnel, target_p, target_s, true_home_0, paras)
            (
                f'A_d{d_idx:02d}_pos0', 1, True, 1, 0, 0,
                [[p0[1]], [p0[0], p1[0], p1[1]], list(p2)],
            ),
            (
                f'A_d{d_idx:02d}_pos1', 1, True, 2, 0, 1,
                [list(p0), [p1[1]], [p1[0]] + list(p2)],
            ),
            (
                f'A_d{d_idx:02d}_fneg0', 0, True, 0, 0, 0,
                copy.deepcopy(base_paras),
            ),
            (
                f'A_d{d_idx:02d}_fneg1', 0, True, 2, 0, 2,
                copy.deepcopy(base_paras),
            ),
            (
                f'A_d{d_idx:02d}_nfneg0', 0, False, 0, 1, 0,
                copy.deepcopy(base_paras),
            ),
            (
                f'A_d{d_idx:02d}_nfneg1', 0, False, 1, 1, 1,
                copy.deepcopy(base_paras),
            ),
        ]

        for iid, y, in_fun, t_p, t_s, home_0, paras in item_specs:
            bge = float(rng.normal(1.2 if y else -0.4, 0.3))
            mv97_mb = float(rng.normal(1.0 if y else -0.5, 0.3))
            mv102_ens3 = float(rng.normal(1.3 if y else -0.6, 0.3))
            mv102_hyb = float(1.0 / (1.0 + math.exp(-(0.8 * mv102_ens3 + 0.3 * bge))))
            pa_all_meta.append({
                'item_id': iid,
                'doc': doc,
                'section': sec,
                'fold': fold,
                'y': y,
                'in_funnel': in_fun,
                'bge_centred_loo': bge,
                'mv97_trained_modernbert_base': mv97_mb,
                'mv102_longctx_large_ens3': mv102_ens3,
                'hybrid_mv102_mv97_bge_oof': mv102_hyb,
                'n_paragraphs': len(paras),
                'target_para_idx': t_p,
                'target_sent_idx': t_s,
                'true_home_paragraph': home_0 + 1,
            })
            if in_fun:
                funnel_items.append({
                    'item_id': iid,
                    'doc': doc,
                    'section': sec,
                    'fold': fold,
                    'y': y,
                    'n_paragraphs': len(paras),
                    'target_para_idx': t_p,
                    'target_sent_idx': t_s,
                    'true_home_paragraph': home_0 + 1,
                    'paragraphs': paras,
                })
                # MV-108 generic scores (0..5 scale, 1-based better_paragraph)
                s108_4 = int(rng.integers(3, 6)) if y else int(rng.integers(0, 3))
                s108_38 = int(rng.integers(3, 6)) if y else int(rng.integers(0, 3))
                best_p_108 = home_0 + 1 if y else t_p + 1
                j_mv108_q4.append({
                    'item_id': iid,
                    'status': 'ok',
                    'parsed': {
                        'misplaced': bool(y),
                        'score': s108_4,
                        'better_paragraph': best_p_108,
                        'reason': 'synthetic',
                    },
                })
                j_mv108_q38.append({
                    'item_id': iid,
                    'status': 'ok',
                    'parsed': {
                        'misplaced': bool(y),
                        'score': s108_38,
                        'better_paragraph': best_p_108,
                        'reason': 'synthetic',
                    },
                })
                # MV-111 contrastive scores
                alt_idx = home_0 if y else -1
                cur_fit = int(rng.integers(1, 4)) if y else int(rng.integers(7, 10))
                alt_fit = int(rng.integers(7, 10)) if y else int(rng.integers(1, 4))
                rem_imp = int(rng.integers(7, 10)) if y else int(rng.integers(1, 4))
                for j_list in (j_mv111_q4, j_mv111_q38):
                    j_list.append({
                        'item_id': iid,
                        'status': 'ok',
                        'parsed': {
                            'current_para_fit': cur_fit,
                            'best_alt_para_idx': alt_idx,
                            'best_alt_para_fit': alt_fit,
                            'removal_improves_current_para': rem_imp,
                            'misplaced_flag': bool(y),
                            'reason_code': (
                                'clear_topic_mismatch_better_alt' if y else 'belongs_in_current_paragraph'
                            ),
                        },
                    })

    n_total = len(pa_all_meta)
    n_pos = sum(1 for m in pa_all_meta if m['y'] == 1)
    n_funnel_pos = sum(1 for m in pa_all_meta if m['in_funnel'] and m['y'] == 1)
    manifest108 = {
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'part_a': {
            'n_total': n_total,
            'n_pos': n_pos,
            'n_neg': n_total - n_pos,
            'n_funnel_candidates': len(funnel_items),
            'n_funnel_pos': n_funnel_pos,
            'n_funnel_neg': len(funnel_items) - n_funnel_pos,
            'funnel_recall_target_used': 0.85,
            'all_items_meta': pa_all_meta,
            'funnel_items': funnel_items,
        },
    }
    (mv108 / 'funnel_manifest.json').write_text(json.dumps(manifest108), encoding='utf-8')
    (mv108 / 'part_a_qwen4_35b.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in j_mv108_q4) + '\n', encoding='utf-8',
    )
    (mv108 / 'part_a_qwen38_27b.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in j_mv108_q38) + '\n', encoding='utf-8',
    )
    (mv111_dir / 'contrastive_qwen4_35b.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in j_mv111_q4) + '\n', encoding='utf-8',
    )
    (mv111_dir / 'contrastive_qwen38_27b.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in j_mv111_q38) + '\n', encoding='utf-8',
    )

    # Save mv102 oof_predictions.npz
    mv102_hyb_arr = np.asarray([m['hybrid_mv102_mv97_bge_oof'] for m in pa_all_meta], dtype=np.float64)
    np.savez(mv102 / 'oof_predictions.npz', hybrid_mv102_mv97_bge_oof=mv102_hyb_arr)

    # Compute exact reference parity metrics for mv102, mv108, mv111
    bge_a = np.asarray([m['bge_centred_loo'] for m in pa_all_meta], dtype=np.float64)
    mv97_a = np.asarray([m['mv97_trained_modernbert_base'] for m in pa_all_meta], dtype=np.float64)
    mv102_e3 = np.asarray([m['mv102_longctx_large_ens3'] for m in pa_all_meta], dtype=np.float64)
    funnel_ind = np.asarray([1.0 if m['in_funnel'] else 0.0 for m in pa_all_meta], dtype=np.float64)
    y_a = np.asarray([int(m['y']) for m in pa_all_meta], dtype=np.int8)
    folds_a = np.asarray([int(m['fold']) for m in pa_all_meta], dtype=np.int64)
    docs_a = [m['doc'] for m in pa_all_meta]
    funnel_by_id = {it['item_id']: it for it in funnel_items}

    jm108_4 = {r['item_id']: r['parsed'] for r in j_mv108_q4}
    jm108_38 = {r['item_id']: r['parsed'] for r in j_mv108_q38}
    raw108_4, _, _ = mv100._extract_part_a_scores_and_hits(pa_all_meta, jm108_4, funnel_key='in_funnel', label='q4')
    raw108_38, _, _ = mv100._extract_part_a_scores_and_hits(pa_all_meta, jm108_38, funnel_key='in_funnel', label='q38')
    raw108_2m = 0.5 * (raw108_4 + raw108_38)
    oof_mv108_2m, _ = mv100._fit_multi_feature_oof_logistic([bge_a, mv97_a, mv102_e3, raw108_2m], y_a, folds_a)

    jm111_4 = {r['item_id']: r['parsed'] for r in j_mv111_q4}
    jm111_38 = {r['item_id']: r['parsed'] for r in j_mv111_q38}
    con4 = mv111._extract_contrastive_features_and_hits(pa_all_meta, funnel_by_id, jm111_4, label='c4')
    con38 = mv111._extract_contrastive_features_and_hits(pa_all_meta, funnel_by_id, jm111_38, label='c38')
    oof_mv111_comb, _ = mv100._fit_multi_feature_oof_logistic(
        [
            mv102_hyb_arr, funnel_ind,
            raw108_4, raw108_38,
            con4['fit_margin'], con4['removal'], con4['current_fit'], con4['best_alt_fit'],
            con38['fit_margin'], con38['removal'], con38['current_fit'], con38['best_alt_fit'],
        ],
        y_a, folds_a, n_folds=5, lam=1.0,
    )

    m_hyb = rescue.evaluate_oof_operational_metrics_safe(
        mv102_hyb_arr, y_a, docs_a, folds_a,
        all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=5, bootstrap_draws=10, bootstrap_seed=121100,
    )
    m_108 = rescue.evaluate_oof_operational_metrics_safe(
        oof_mv108_2m, y_a, docs_a, folds_a,
        all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=5, bootstrap_draws=10, bootstrap_seed=121100,
    )
    m_111 = rescue.evaluate_oof_operational_metrics_safe(
        oof_mv111_comb, y_a, docs_a, folds_a,
        all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=5, bootstrap_draws=10, bootstrap_seed=121100,
    )

    (mv102 / 'results.json').write_text(
        json.dumps({'row': 'MV-102', 'arms': {'hybrid_mv102_mv97_bge_oof': m_hyb}}), encoding='utf-8',
    )
    (mv103 / 'results.json').write_text(json.dumps({'row': 'MV-103', 'ok': True}), encoding='utf-8')
    (mv108 / 'results.json').write_text(
        json.dumps({
            'row': 'MV-108',
            'part_a_placement': {
                'arms': {
                    'hybrid_mv102_mv97_bge_oof': m_hyb,
                    'two_layer_mv102_qwen2m_oof': m_108,
                },
            },
        }),
        encoding='utf-8',
    )
    (mv111_dir / 'results.json').write_text(
        json.dumps({
            'row': 'MV-111',
            'part_a_placement': {
                'arms': {
                    'hybrid_mv102_mv97_bge_oof': m_hyb,
                    'two_layer_mv102_qwen2m_oof': m_108,
                    'two_layer_combined_generic_plus_contrastive_oof': m_111,
                },
            },
        }),
        encoding='utf-8',
    )

    expected_sha = {
        'mv84': {f: mtm._sha256_file(mv84 / f) for f in mod.MV84_PINNED_FILES},
        'mv102': {f: mtm._sha256_file(mv102 / f) for f in mod.MV102_PINNED_FILES},
        'mv103': {f: mtm._sha256_file(mv103 / f) for f in mod.MV103_PINNED_FILES},
        'mv108': {f: mtm._sha256_file(mv108 / f) for f in mod.MV108_PINNED_FILES},
        'mv111': {f: mtm._sha256_file(mv111_dir / f) for f in mod.MV111_PINNED_FILES},
        'factcg': factcg_hashes,
        'deberta_nli': nli_hashes,
    }
    return {
        'mv84_dir': mv84,
        'mv102_dir': mv102,
        'mv103_dir': mv103,
        'mv108_dir': mv108,
        'mv111_dir': mv111_dir,
        'factcg_dir': factcg_dir,
        'nli_dir': nli_dir,
        'expected_sha256': expected_sha,
    }


def _make_stub_torch_and_transformers(event_log: list[str] | None = None) -> tuple[types.ModuleType, types.ModuleType]:
    """Build deterministic CPU stub torch & transformers modules for offline synthetic scoring tests."""
    stub_torch = types.ModuleType('torch')

    class _NoGrad:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    class _Autocast:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    class _Device:
        def __init__(self, s: str):
            self.type = s.split(':')[0]

    class _Cuda:
        @staticmethod
        def is_available():
            return False
        @staticmethod
        def is_bf16_supported():
            return False
        @staticmethod
        def empty_cache():
            pass
        @staticmethod
        def reset_peak_memory_stats(dev):
            pass
        @staticmethod
        def synchronize(dev):
            pass
        @staticmethod
        def max_memory_allocated(dev):
            return 0

    class _Tensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)
        def to(self, dev):
            return self
        def float(self):
            return self
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self._arr

    stub_torch.device = _Device
    stub_torch.cuda = _Cuda
    stub_torch.bfloat16 = 'bfloat16'
    stub_torch.float16 = 'float16'
    stub_torch.no_grad = _NoGrad
    stub_torch.autocast = _Autocast

    stub_tf = types.ModuleType('transformers')

    class _StubTokenizer:
        def __init__(self, path_str: str):
            self.path_str = path_str
        @classmethod
        def from_pretrained(cls, path_str: str, *, local_files_only: bool = False):
            assert local_files_only is True
            return cls(path_str)
        def __call__(self, premises, hypotheses, **kwargs):
            return {
                'input_ids': _Tensor(list(zip(premises, hypotheses))),
                'attention_mask': _Tensor([1] * len(premises)),
            }

    class _StubOut:
        def __init__(self, arr):
            self.logits = _Tensor(arr)

    class _StubModel:
        def __init__(self, is_nli: bool):
            self.is_nli = is_nli
            self.config = types.SimpleNamespace(
                id2label={0: 'entailment', 1: 'neutral', 2: 'contradiction'} if is_nli else {0: 'LABEL_0', 1: 'LABEL_1'}
            )
        @classmethod
        def from_pretrained(cls, path_str: str, *, local_files_only: bool = False):
            assert local_files_only is True
            is_nli = 'deberta_nli' in path_str or 'mnli' in path_str.lower()
            return cls(is_nli=is_nli)
        def to(self, dev):
            return self
        def eval(self):
            return self
        def __call__(self, input_ids, attention_mask):
            pairs = list(input_ids._arr)
            rows = []
            for prem, hyp in pairs:
                p_s, h_s = str(prem), str(hyp)
                if (p_s, h_s) == mod.POLARITY_ENTAILED_PAIR:
                    if event_log is not None:
                        event_log.append(f'polarity_entailed:{"nli" if self.is_nli else "factcg"}')
                    rows.append([3.5, 0.1, -2.5] if self.is_nli else [-2.0, 3.0])
                elif (p_s, h_s) == mod.POLARITY_CONTRADICTED_PAIR:
                    if event_log is not None:
                        event_log.append(f'polarity_contradicted:{"nli" if self.is_nli else "factcg"}')
                    rows.append([-2.5, 0.1, 3.5] if self.is_nli else [2.5, -2.5])
                else:
                    # Same TOPIC_* prefix => high cohesion; mismatch => low cohesion / high contradiction
                    same_topic = False
                    for tok in ('TOPIC_A', 'TOPIC_B', 'TOPIC_C'):
                        if tok in p_s and tok in h_s:
                            same_topic = True
                            break
                    if self.is_nli:
                        rows.append([2.8, 0.2, -2.0] if same_topic else [-1.8, 0.4, 2.2])
                    else:
                        rows.append([-1.5, 2.5] if same_topic else [1.8, -1.6])
            return _StubOut(np.asarray(rows, dtype=np.float32))

    stub_tf.AutoTokenizer = _StubTokenizer
    stub_tf.AutoModelForSequenceClassification = _StubModel
    return stub_torch, stub_tf


class TestMV121Step1FreezeAndPipeline(unittest.TestCase):
    def test_step1_blindness_hashes_23_opaque_bytes_only_via_realpath_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            up = _write_dummy_upstream(root)
            out = root / 'mv121-out'
            rec = root / 'prereg.json'

            total_files = sum(len(v) for v in up['expected_sha256'].values())
            self.assertEqual(total_files, 23)

            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mod.freeze(
                    mv84_dir=up['mv84_dir'],
                    mv102_dir=up['mv102_dir'],
                    mv103_dir=up['mv103_dir'],
                    mv108_dir=up['mv108_dir'],
                    mv111_dir=up['mv111_dir'],
                    factcg_dir=up['factcg_dir'],
                    nli_dir=up['nli_dir'],
                    out=out,
                    record_path=rec,
                    expected_sha256=up['expected_sha256'],
                )
                ver = mod.verify_freeze(
                    out=out,
                    mv84_dir=up['mv84_dir'],
                    mv102_dir=up['mv102_dir'],
                    mv103_dir=up['mv103_dir'],
                    mv108_dir=up['mv108_dir'],
                    mv111_dir=up['mv111_dir'],
                    factcg_dir=up['factcg_dir'],
                    nli_dir=up['nli_dir'],
                    record_path=rec,
                    expected_sha256=up['expected_sha256'],
                )

            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])
            self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])
            self.assertIs(frz['step2_run'], False)
            self.assertIs(frz['upstream_json_parsed'], False)
            self.assertIs(frz['np_load_called'], False)
            self.assertIs(frz['model_weights_loaded'], False)
            self.assertEqual(frz['gpu_runs'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertEqual(frz['upstream_sha256'], up['expected_sha256'])

            # Extra file in out dir must fail closed when allow_step2_outputs=False
            extra = out / 'stray.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(
                    out=out,
                    mv84_dir=up['mv84_dir'],
                    mv102_dir=up['mv102_dir'],
                    mv103_dir=up['mv103_dir'],
                    mv108_dir=up['mv108_dir'],
                    mv111_dir=up['mv111_dir'],
                    factcg_dir=up['factcg_dir'],
                    nli_dir=up['nli_dir'],
                    record_path=rec,
                    expected_sha256=up['expected_sha256'],
                )
            extra.unlink()

            # Tampering with a symlinked HF blob must fail closed
            blob = root / 'factcg_blobs' / 'blob_config.json'
            blob.write_bytes(b'TAMPERED')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(
                    out=out,
                    mv84_dir=up['mv84_dir'],
                    mv102_dir=up['mv102_dir'],
                    mv103_dir=up['mv103_dir'],
                    mv108_dir=up['mv108_dir'],
                    mv111_dir=up['mv111_dir'],
                    factcg_dir=up['factcg_dir'],
                    nli_dir=up['nli_dir'],
                    record_path=rec,
                    expected_sha256=up['expected_sha256'],
                )

    def test_polarity_controls_pass_and_fail_closed(self) -> None:
        good_nli = np.asarray([[3.0, 0.2, -2.5], [-2.0, 0.1, 3.2]], dtype=np.float64)
        id2label = {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
        res_nli = mod.check_nli_polarity_logits(good_nli, id2label=id2label)
        self.assertTrue(res_nli['ok'])

        bad_nli = np.asarray([[-2.0, 0.1, 3.2], [3.0, 0.2, -2.5]], dtype=np.float64)
        with self.assertRaises(SystemExit):
            mod.check_nli_polarity_logits(bad_nli, id2label=id2label)

        good_fcg = np.asarray([[-1.5, 2.5], [2.0, -2.0]], dtype=np.float64)
        res_fcg = mod.check_factcg_polarity_logits(good_fcg, expected_grounded_idx=1)
        self.assertTrue(res_fcg['ok'])

        bad_fcg = np.asarray([[2.0, -2.0], [-1.5, 2.5]], dtype=np.float64)
        with self.assertRaises(SystemExit):
            mod.check_factcg_polarity_logits(bad_fcg, expected_grounded_idx=1)

    def test_zero_oracle_feature_extraction_single_sent_para_and_origin_mutation_invariance(self) -> None:
        # 1-sentence current paragraph (p=0) with 2 alternative paragraphs (p=1, p=2)
        item_single = {
            'item_id': 'C_single',
            'doc': 'd0',
            'section': 's0',
            'fold': 0,
            'paragraphs': [
                ['Target solo sentence.'],
                ['Alt para 1 sent A.', 'Alt para 1 sent B.'],
                ['Alt para 2 sent A.'],
            ],
            'target_para_idx': 0,
            'target_sent_idx': 0,
            'origin_para_idx': 1,
            'true_home_paragraph': 2,
            'is_planted': True,
            'label': 1,
            'y': 1,
        }
        item_mutated = copy.deepcopy(item_single)
        item_mutated['origin_para_idx'] = 2
        item_mutated['true_home_paragraph'] = 3
        item_mutated['is_planted'] = False
        item_mutated['label'] = 0
        item_mutated['y'] = 0

        spec_a = mod.extract_candidate_zero_oracle_spec(item_single)
        spec_b = mod.extract_candidate_zero_oracle_spec(item_mutated)
        self.assertEqual(spec_a, spec_b)
        self.assertEqual(spec_a['curr_para_len'], 1)
        self.assertEqual(len(spec_a['other_sents']), 3)

        # Deterministic tie-breaking: give p=1 and p=2 identical NLI logits -> must pick earliest p=1
        n_other = len(spec_a['other_sents'])
        nli_logits = np.tile(np.asarray([[2.0, 0.0, -1.0]], dtype=np.float64), (2 * n_other, 1))
        fcg_logits = np.tile(np.asarray([[-1.0, 1.5]], dtype=np.float64), (2 * n_other, 1))

        feats_a, best_alt_a = mod.aggregate_relocation_features([spec_a], nli_logits, fcg_logits)
        feats_b, best_alt_b = mod.aggregate_relocation_features([spec_b], nli_logits, fcg_logits)

        for k in mod.FEATURE_KEYS:
            self.assertTrue(np.all(np.isfinite(feats_a[k])), f'Non-finite value in {k}')
            self.assertEqual(float(feats_a[k][0]), float(feats_b[k][0]))
        self.assertEqual(int(best_alt_a[0]), 1)
        self.assertEqual(int(best_alt_b[0]), 1)

        # Verify 1-sentence paragraph indicators & clean 0.0 fallbacks
        self.assertEqual(float(feats_a['has_prev'][0]), 0.0)
        self.assertEqual(float(feats_a['has_next'][0]), 0.0)
        self.assertEqual(float(feats_a['curr_para_has_other'][0]), 0.0)
        self.assertEqual(float(feats_a['curr_nli_max'][0]), 0.0)
        self.assertEqual(float(feats_a['curr_nli_mean'][0]), 0.0)
        self.assertEqual(float(feats_a['curr_adj_contra_max'][0]), 0.0)
        self.assertAlmostEqual(float(feats_a['log1p_curr_para_len'][0]), math.log1p(1.0), places=12)

    def test_npz_metadata_crosscheck_refuses_mismatch_or_nan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root, n_docs=10)
            out = root / 'mv121-out'
            rec = root / 'prereg.json'
            mod.freeze(
                mv84_dir=fx['mv84_dir'], mv102_dir=fx['mv102_dir'], mv103_dir=fx['mv103_dir'],
                mv108_dir=fx['mv108_dir'], mv111_dir=fx['mv111_dir'],
                factcg_dir=fx['factcg_dir'], nli_dir=fx['nli_dir'],
                out=out, record_path=rec, expected_sha256=fx['expected_sha256'],
            )

            stub_torch, stub_tf = _make_stub_torch_and_transformers()
            with mock.patch.dict(sys.modules, {'torch': stub_torch, 'transformers': stub_tf}):
                mod.score(
                    out=out,
                    mv84_dir=fx['mv84_dir'], mv102_dir=fx['mv102_dir'], mv103_dir=fx['mv103_dir'],
                    mv108_dir=fx['mv108_dir'], mv111_dir=fx['mv111_dir'],
                    factcg_dir=fx['factcg_dir'], nli_dir=fx['nli_dir'],
                    record_path=rec, expected_sha256=fx['expected_sha256'],
                )

            # Corrupt item_ids in NPZ -> evaluate must refuse
            npz_path = out / 'nli_relocation_scores.npz'
            with np.load(npz_path, allow_pickle=False) as d:
                payload = {k: np.array(d[k]) for k in d.files}
            bad_ids = payload.copy()
            bad_ids['item_ids'] = np.array(['WRONG_ID'] + list(payload['item_ids'][1:]), dtype=str)
            np.savez(npz_path, **bad_ids)
            with self.assertRaises(SystemExit):
                mod.evaluate(
                    out=out,
                    mv84_dir=fx['mv84_dir'], mv102_dir=fx['mv102_dir'], mv103_dir=fx['mv103_dir'],
                    mv108_dir=fx['mv108_dir'], mv111_dir=fx['mv111_dir'],
                    factcg_dir=fx['factcg_dir'], nli_dir=fx['nli_dir'],
                    record_path=rec, expected_sha256=fx['expected_sha256'],
                    bootstrap_draws=10,
                )

            # Inject NaN in a feature -> evaluate must refuse
            bad_nan = payload.copy()
            arr = bad_nan['alt_minus_curr_nli_max'].copy()
            arr[0] = np.nan
            bad_nan['alt_minus_curr_nli_max'] = arr
            np.savez(npz_path, **bad_nan)
            with self.assertRaises(SystemExit):
                mod.evaluate(
                    out=out,
                    mv84_dir=fx['mv84_dir'], mv102_dir=fx['mv102_dir'], mv103_dir=fx['mv103_dir'],
                    mv108_dir=fx['mv108_dir'], mv111_dir=fx['mv111_dir'],
                    factcg_dir=fx['factcg_dir'], nli_dir=fx['nli_dir'],
                    record_path=rec, expected_sha256=fx['expected_sha256'],
                    bootstrap_draws=10,
                )

    def test_synthetic_end_to_end_score_and_evaluate_with_parity_and_target_para_hit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root, n_docs=10)
            out = root / 'mv121-out'
            rec = root / 'prereg.json'

            mod.freeze(
                mv84_dir=fx['mv84_dir'], mv102_dir=fx['mv102_dir'], mv103_dir=fx['mv103_dir'],
                mv108_dir=fx['mv108_dir'], mv111_dir=fx['mv111_dir'],
                factcg_dir=fx['factcg_dir'], nli_dir=fx['nli_dir'],
                out=out, record_path=rec, expected_sha256=fx['expected_sha256'],
            )

            events: list[str] = []
            stub_torch, stub_tf = _make_stub_torch_and_transformers(event_log=events)
            orig_load = mod._load_funnel_candidates_zero_oracle

            def _tracked_load(*args, **kwargs):
                events.append('load_real_funnel')
                return orig_load(*args, **kwargs)

            with mock.patch.dict(sys.modules, {'torch': stub_torch, 'transformers': stub_tf}):
                with mock.patch.object(mod, '_load_funnel_candidates_zero_oracle', side_effect=_tracked_load):
                    sc_res = mod.score(
                        out=out,
                        mv84_dir=fx['mv84_dir'], mv102_dir=fx['mv102_dir'], mv103_dir=fx['mv103_dir'],
                        mv108_dir=fx['mv108_dir'], mv111_dir=fx['mv111_dir'],
                        factcg_dir=fx['factcg_dir'], nli_dir=fx['nli_dir'],
                        record_path=rec, expected_sha256=fx['expected_sha256'],
                    )

            # Polarity check must execute BEFORE real funnel data is loaded
            self.assertIn('load_real_funnel', events)
            self.assertLess(events.index('polarity_entailed:nli'), events.index('load_real_funnel'))
            self.assertLess(events.index('polarity_contradicted:nli'), events.index('load_real_funnel'))
            self.assertTrue((out / 'nli_relocation_scores.npz').is_file())
            self.assertTrue((out / 'score_summary.json').is_file())
            self.assertTrue((out / 'latency_benchmark.json').is_file())
            self.assertEqual(sc_res['n_funnel_candidates'], 40)

            ev = mod.evaluate(
                out=out,
                mv84_dir=fx['mv84_dir'], mv102_dir=fx['mv102_dir'], mv103_dir=fx['mv103_dir'],
                mv108_dir=fx['mv108_dir'], mv111_dir=fx['mv111_dir'],
                factcg_dir=fx['factcg_dir'], nli_dir=fx['nli_dir'],
                record_path=rec, expected_sha256=fx['expected_sha256'],
                bootstrap_draws=20,
            )

            self.assertTrue(ev['parity_check']['ok'])
            self.assertGreaterEqual(ev['parity_check']['checked_fields'], 24)
            self.assertLessEqual(ev['parity_check']['max_abs_diff'], mod.PARITY_ATOL)

            arms = ev['part_a_placement']['arms']
            for arm in mod.PRIMARY_ARMS:
                self.assertIn(arm, arms)
            # With our topic-matched stub, every planted positive's argmax alt paragraph is its true home
            hit = ev['part_a_placement']['target_paragraph_hit_rate']['nli_best_alt_para_argmax_hit']
            self.assertAlmostEqual(hit['all_funnel_positives']['rate'], 1.0, places=12)
            self.assertEqual(ev['verdicts']['mv121_target_para_hit_verdict'], 'nli_target_para_hit_clears_80pct')
            self.assertIn(ev['verdicts']['mv121_placement_g05_rescue_verdict'], {
                'clears_g05_placement_bar', 'beats_mv108_and_mv111_below_bar', 'no_gain_over_mv108_and_mv111',
            })
            self.assertIn(ev['verdicts']['mv121_fast_nli_vs_stage1_verdict'], {
                'fast_nli_beats_mv102_stage1', 'fast_nli_neutral_or_worse',
            })
            self.assertIn(ev['verdicts']['nli_relocation_latency_viability_verdict'], {
                'under_250ms_per_candidate', 'over_250ms_per_candidate',
            })

    def test_evaluate_verdicts_all_four_axes_and_fail_closed(self) -> None:
        def _arm(p50=0.50, r50=0.40, ff50=1.5):
            return {
                'precision_at_r50': {'figure': p50},
                'recall_at_r50': {'figure': r50},
                'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
            }

        def _diff(pr_lo=-0.05, r1_lo=-0.05):
            return {
                'delta_pr_auc': {'ci_lo': pr_lo},
                'delta_recall_at_1ff': {'ci_lo': r1_lo},
            }

        def _base_payload():
            part_a = {
                'arms': {a: _arm() for a in mod.PRIMARY_ARMS},
                'paired_diffs_vs_mv108_two_layer': {
                    f'{a}_minus_two_layer_mv102_qwen2m_oof': _diff() for a in mod.PRIMARY_ARMS
                },
                'paired_diffs_vs_mv111_combined': {
                    f'{a}_minus_two_layer_combined_generic_plus_contrastive_oof': _diff() for a in mod.PRIMARY_ARMS
                },
                'paired_diffs_vs_mv102_stage1': {
                    f'{a}_minus_hybrid_mv102_mv97_bge_oof': _diff() for a in mod.PRIMARY_ARMS
                },
                'target_paragraph_hit_rate': {
                    'nli_best_alt_para_argmax_hit': {
                        'all_funnel_positives': {'hits': 10, 'total': 20, 'rate': 0.50},
                        'detected_positives_at_r50': {
                            a: {'hits': 5, 'total': 10, 'rate': 0.50} for a in mod.PRIMARY_ARMS
                        },
                    },
                },
            }
            lat = {
                'models': {
                    'deberta_nli': {'median_ms': 300.0},
                    'factcg': {'median_ms': 280.0},
                },
            }
            return part_a, lat

        # 1. All negative / baseline
        pa, lat = _base_payload()
        v = mod.evaluate_verdicts(pa, lat)
        self.assertEqual(v['mv121_placement_g05_rescue_verdict'], 'no_gain_over_mv108_and_mv111')
        self.assertEqual(v['mv121_fast_nli_vs_stage1_verdict'], 'fast_nli_neutral_or_worse')
        self.assertEqual(v['mv121_target_para_hit_verdict'], 'nli_target_para_hit_below_80pct')
        self.assertEqual(v['nli_relocation_latency_viability_verdict'], 'over_250ms_per_candidate')

        # 2. Clears G-05 bar + fast NLI beats stage1 + target para hit >= 0.80 (detected @R50) + latency <= 250ms
        pa, lat = _base_payload()
        pa['arms']['two_layer_mv111_combined_nli_oof'] = _arm(p50=0.72, r50=0.52, ff50=0.95)
        pa['paired_diffs_vs_mv102_stage1']['two_layer_mv102_nli_fast_oof_minus_hybrid_mv102_mv97_bge_oof'] = _diff(
            pr_lo=0.01, r1_lo=-0.02,
        )
        pa['target_paragraph_hit_rate']['nli_best_alt_para_argmax_hit']['detected_positives_at_r50'][
            'two_layer_mv111_combined_nli_oof'
        ]['rate'] = 0.81
        lat['models']['deberta_nli']['median_ms'] = 120.0
        v = mod.evaluate_verdicts(pa, lat)
        self.assertEqual(v['mv121_placement_g05_rescue_verdict'], 'clears_g05_placement_bar')
        self.assertEqual(v['mv121_fast_nli_vs_stage1_verdict'], 'fast_nli_beats_mv102_stage1')
        self.assertEqual(v['mv121_target_para_hit_verdict'], 'nli_target_para_hit_clears_80pct')
        self.assertEqual(v['nli_relocation_latency_viability_verdict'], 'under_250ms_per_candidate')

        # 3. Beats BOTH MV-108 and MV-111 below bar (must require BOTH!)
        pa, lat = _base_payload()
        pa['paired_diffs_vs_mv108_two_layer']['two_layer_mv108_qwen2m_nli_oof_minus_two_layer_mv102_qwen2m_oof'] = _diff(
            pr_lo=0.02,
        )
        # Only MV-108 positive -> still no_gain
        self.assertEqual(mod.evaluate_verdicts(pa, lat)['mv121_placement_g05_rescue_verdict'], 'no_gain_over_mv108_and_mv111')
        # Both MV-108 and MV-111 positive -> beats_mv108_and_mv111_below_bar
        pa['paired_diffs_vs_mv111_combined'][
            'two_layer_mv108_qwen2m_nli_oof_minus_two_layer_combined_generic_plus_contrastive_oof'
        ] = _diff(pr_lo=0.01)
        self.assertEqual(
            mod.evaluate_verdicts(pa, lat)['mv121_placement_g05_rescue_verdict'],
            'beats_mv108_and_mv111_below_bar',
        )

        # 4. Fail-closed on None / NaN / inf / -inf / bool
        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False):
            pa, lat = _base_payload()
            pa['arms']['two_layer_mv111_combined_nli_oof'] = _arm(p50=bad, r50=0.80, ff50=0.50)
            pa['paired_diffs_vs_mv102_stage1']['two_layer_mv102_nli_fast_oof_minus_hybrid_mv102_mv97_bge_oof'] = _diff(
                pr_lo=bad, r1_lo=bad,
            )
            pa['target_paragraph_hit_rate']['nli_best_alt_para_argmax_hit']['all_funnel_positives']['rate'] = bad
            lat['models']['deberta_nli']['median_ms'] = bad
            lat['models']['factcg']['median_ms'] = 100.0
            v = mod.evaluate_verdicts(pa, lat)
            self.assertEqual(v['mv121_placement_g05_rescue_verdict'], 'no_gain_over_mv108_and_mv111')
            self.assertEqual(v['mv121_fast_nli_vs_stage1_verdict'], 'fast_nli_neutral_or_worse')
            self.assertEqual(v['mv121_target_para_hit_verdict'], 'nli_target_para_hit_below_80pct')
            self.assertEqual(v['nli_relocation_latency_viability_verdict'], 'over_250ms_per_candidate')

    def test_factcg_log_odds_gauge_invariance_and_sign_flip_counterexample(self) -> None:
        item = {
            'item_id': 'C_fcg_gauge',
            'doc': 'd0',
            'section': 's0',
            'fold': 0,
            'paragraphs': [
                ['Target sentence.', 'Curr para peer sentence.'],
                ['Alt para sentence.'],
            ],
            'target_para_idx': 0,
            'target_sent_idx': 0,
        }
        spec = mod.extract_candidate_zero_oracle_spec(item)
        # 2 other sentences (curr peer at p=0, alt at p=1) => 4 bidirectional pairs
        nli_logits = np.tile(np.asarray([[1.0, 0.0, -1.0]], dtype=np.float64), (4, 1))
        # Sign-flip counterexample:
        # curr=[-1.0, 1.5] -> log-odds = +2.50; alt=[5.0, 2.0] -> log-odds = -3.00
        # alt_minus_curr_factcg_max must be -3.00 - 2.50 = -5.50 (raw logit[:,1] gave +0.50)
        fcg_logits = np.asarray(
            [
                [-1.0, 1.5],
                [-1.0, 1.5],
                [5.0, 2.0],
                [5.0, 2.0],
            ],
            dtype=np.float64,
        )
        feats_base, _ = mod.aggregate_relocation_features([spec], nli_logits, fcg_logits)
        self.assertAlmostEqual(float(feats_base['curr_factcg_max'][0]), 2.5, places=12)
        self.assertAlmostEqual(float(feats_base['alt_factcg_max'][0]), -3.0, places=12)
        self.assertAlmostEqual(float(feats_base['alt_minus_curr_factcg_max'][0]), -5.5, places=12)
        self.assertAlmostEqual(float(feats_base['alt_minus_curr_factcg_mean'][0]), -5.5, places=12)

        # Arbitrary per-pair additive gauge shift [c_i, c_i] must leave all FactCG features invariant
        shifts = np.asarray([[3.7], [-11.2], [42.0], [-0.25]], dtype=np.float64)
        fcg_shifted = fcg_logits + shifts
        feats_shifted, _ = mod.aggregate_relocation_features([spec], nli_logits, fcg_shifted)
        for key in (
            'curr_factcg_max',
            'curr_factcg_mean',
            'alt_factcg_max',
            'alt_factcg_mean',
            'alt_minus_curr_factcg_max',
            'alt_minus_curr_factcg_mean',
        ):
            self.assertAlmostEqual(float(feats_shifted[key][0]), float(feats_base[key][0]), places=12)

    def test_verify_freeze_rejects_bool_zero_and_records_factcg_spec_and_lease_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            up = _write_dummy_upstream(root)
            out = root / 'mv121-out'
            rec = root / 'prereg.json'
            frz = mod.freeze(
                mv84_dir=up['mv84_dir'],
                mv102_dir=up['mv102_dir'],
                mv103_dir=up['mv103_dir'],
                mv108_dir=up['mv108_dir'],
                mv111_dir=up['mv111_dir'],
                factcg_dir=up['factcg_dir'],
                nli_dir=up['nli_dir'],
                out=out,
                record_path=rec,
                expected_sha256=up['expected_sha256'],
            )
            self.assertEqual(frz['scoring_spec'].get('factcg_score_definition'), 'logits[:, 1] - logits[:, 0]')

            frz_path = out / 'freeze.json'
            orig_frz = json.loads(frz_path.read_text(encoding='utf-8'))
            for bad_field in ('gpu_runs', 'requests_sent', 'cloud_spend_usd'):
                tampered = copy.deepcopy(orig_frz)
                tampered[bad_field] = False
                frz_path.write_text(json.dumps(tampered), encoding='utf-8')
                with self.assertRaises(SystemExit, msg=f'verify_freeze must reject {bad_field}=False'):
                    mod.verify_freeze(
                        out=out,
                        mv84_dir=up['mv84_dir'],
                        mv102_dir=up['mv102_dir'],
                        mv103_dir=up['mv103_dir'],
                        mv108_dir=up['mv108_dir'],
                        mv111_dir=up['mv111_dir'],
                        factcg_dir=up['factcg_dir'],
                        nli_dir=up['nli_dir'],
                        record_path=None,
                        expected_sha256=up['expected_sha256'],
                    )
            frz_path.write_text(json.dumps(orig_frz), encoding='utf-8')

            # Also verify score() records lease_id in score_summary.json
            fx = _build_synthetic_fixture(root / 'fx', n_docs=10)
            out2 = root / 'mv121-out2'
            rec2 = root / 'prereg2.json'
            mod.freeze(
                mv84_dir=fx['mv84_dir'], mv102_dir=fx['mv102_dir'], mv103_dir=fx['mv103_dir'],
                mv108_dir=fx['mv108_dir'], mv111_dir=fx['mv111_dir'],
                factcg_dir=fx['factcg_dir'], nli_dir=fx['nli_dir'],
                out=out2, record_path=rec2, expected_sha256=fx['expected_sha256'],
            )
            stub_torch, stub_tf = _make_stub_torch_and_transformers()
            with mock.patch.dict(sys.modules, {'torch': stub_torch, 'transformers': stub_tf}):
                with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'test-lease-121'}, clear=False):
                    sc_res = mod.score(
                        out=out2,
                        mv84_dir=fx['mv84_dir'], mv102_dir=fx['mv102_dir'], mv103_dir=fx['mv103_dir'],
                        mv108_dir=fx['mv108_dir'], mv111_dir=fx['mv111_dir'],
                        factcg_dir=fx['factcg_dir'], nli_dir=fx['nli_dir'],
                        record_path=rec2, expected_sha256=fx['expected_sha256'],
                    )
            self.assertEqual(sc_res.get('lease_id'), 'test-lease-121')
            summary_disk = json.loads((out2 / 'score_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary_disk.get('lease_id'), 'test-lease-121')


if __name__ == '__main__':
    unittest.main()
