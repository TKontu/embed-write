"""Tests for MV-116 Step 1: D-112 G-07.3 Zero-Shot Pretrained FactCG-DeBERTa-v3-Large +
DeBERTa-v3-large-mnli-fever-anli-ling-wanli Unsupported-Claim & Evidence-Ablation Rescue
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

from experiments import d112_g07_zeroshot_nli_ablation_rescue as mod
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
    """Create unparseable raw-byte upstream files (22 total) with symlinked HF snapshots for Step-1 blindness."""
    mv84 = root / 'mv84'
    mv94 = root / 'mv94'
    mv103_dir = root / 'mv103'
    mv104_dir = root / 'mv104'
    for d in (mv84, mv94, mv103_dir, mv104_dir):
        d.mkdir(parents=True, exist_ok=True)

    for fname in mod.MV84_PINNED_FILES:
        (mv84 / fname).write_bytes(b'\x00\xffUNPARSEABLE_MV84_' + fname.encode('utf-8'))
    for fname in mod.MV94_PINNED_FILES:
        (mv94 / fname).write_bytes(b'\x00\xffUNPARSEABLE_MV94_' + fname.encode('utf-8'))
    for fname in mod.MV103_PINNED_FILES:
        (mv103_dir / fname).write_bytes(b'\x00\xffUNPARSEABLE_MV103_' + fname.encode('utf-8'))
    for fname in mod.MV104_PINNED_FILES:
        (mv104_dir / fname).write_bytes(b'\x00\xffUNPARSEABLE_MV104_' + fname.encode('utf-8'))

    factcg_dir, factcg_hashes = _make_symlinked_hf_dir(root, 'factcg', mod.HF_SNAPSHOT_PINNED_FILES, 'factcg')
    nli_dir, nli_hashes = _make_symlinked_hf_dir(root, 'deberta_nli', mod.HF_SNAPSHOT_PINNED_FILES, 'deberta_nli')

    expected_sha = {
        'mv84': {f: mtm._sha256_file(mv84 / f) for f in mod.MV84_PINNED_FILES},
        'mv94': {f: mtm._sha256_file(mv94 / f) for f in mod.MV94_PINNED_FILES},
        'mv103': {f: mtm._sha256_file(mv103_dir / f) for f in mod.MV103_PINNED_FILES},
        'mv104': {f: mtm._sha256_file(mv104_dir / f) for f in mod.MV104_PINNED_FILES},
        'factcg': factcg_hashes,
        'deberta_nli': nli_hashes,
    }
    return {
        'mv84_dir': mv84,
        'mv94_dir': mv94,
        'mv103_dir': mv103_dir,
        'mv104_dir': mv104_dir,
        'factcg_dir': factcg_dir,
        'nli_dir': nli_dir,
        'expected_sha256': expected_sha,
    }


def _build_synthetic_fixture(
    root: Path,
    *,
    n_docs: int = 10,
    pairs_per_doc: int = 3,
    b2_pairs_per_doc: int = 2,
    b1_per_doc: int = 2,
) -> dict:
    """Build a complete 100% synthetic MV-84 + MV-94 + MV-103 + MV-104 + HF fixture for Step-2 tests.

    Includes BOTH len(ablated)==1 paragraphs (p_idx == 0) AND len(ablated)>=2 paragraphs (p_idx >= 1)
    so the length-controlled len_ge2_both slice is non-empty and exercised.
    """
    rng = np.random.default_rng(116999)
    mv84 = root / 'mv84'
    mv94 = root / 'mv94'
    mv103_dir = root / 'mv103'
    mv104_dir = root / 'mv104'
    for d in (mv84, mv94, mv103_dir, mv104_dir):
        d.mkdir(parents=True, exist_ok=True)

    factcg_dir, factcg_hashes = _make_symlinked_hf_dir(root, 'factcg', mod.HF_SNAPSHOT_PINNED_FILES, 'factcg')
    nli_dir, nli_hashes = _make_symlinked_hf_dir(root, 'deberta_nli', mod.HF_SNAPSHOT_PINNED_FILES, 'deberta_nli')

    plan = {'roles': ROLES_9, 'marks': []}
    (mv84 / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')

    all_docs = [f'synth_doc_{d:02d}' for d in range(n_docs)]
    fold_of_doc = {d: idx % 5 for idx, d in enumerate(all_docs)}

    table_lines: list[str] = []
    sec_lines: list[str] = []
    role_rows: list[list[float]] = []
    queries: list[dict] = []
    b2_items: list[dict] = []
    b1_items: list[dict] = []

    finding_idx = ROLES_9.index('report_finding_or_observation')
    bg_idx = ROLES_9.index('provide_background_or_context')
    method_idx = ROLES_9.index('describe_method_or_procedure')

    def _role_vec(primary_idx: int, p_main: float = 0.80) -> list[float]:
        vec = [(1.0 - p_main) / (len(ROLES_9) - 1)] * len(ROLES_9)
        vec[primary_idx] = p_main
        return vec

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
            if p_idx == 0:
                # 2 sentences intact -> 1 sentence ablated (para_context_empty=True on ablated)
                claim_sent = f'Synthetic claim {d_idx}-{p_idx}: composite stiffness increases under load.'
                supp_sent = f'Synthetic evidence {d_idx}-{p_idx}: 24 trials measured a 19% rise.'
                frame = [claim_sent, supp_sent]
                r_vecs = [_role_vec(finding_idx, 0.85), _role_vec(method_idx, 0.85)]
                rem_offsets = [0]
                pos_offsets = [1]
            else:
                # 3 sentences intact -> 2 sentences ablated (belongs to len_ge2_both slice)
                bg_sent = f'Synthetic background {d_idx}-{p_idx}: prior studies examined thermal fatigue.'
                claim_sent = f'Synthetic claim {d_idx}-{p_idx}: alloy conductivity rises sharply at 400K.'
                supp_sent = f'Synthetic evidence {d_idx}-{p_idx}: measurements across 18 specimens confirmed +14%.'
                frame = [bg_sent, claim_sent, supp_sent]
                r_vecs = [_role_vec(bg_idx, 0.85), _role_vec(finding_idx, 0.90), _role_vec(method_idx, 0.85)]
                rem_offsets = [0, 1]
                pos_offsets = [2]

            paragraphs.append({'frame': frame})
            para_eis: list[int] = []
            for s_off in range(len(frame)):
                table_lines.append(json.dumps({'doc': doc, 'section': sec, 'sentence': local_sent, 'fold': fold}))
                role_rows.append(r_vecs[s_off])
                para_eis.append(eval_idx)
                eval_idx += 1
                local_sent += 1

            rem_eis = [para_eis[o] for o in rem_offsets]
            pos_eis = [para_eis[o] for o in pos_offsets]
            rem_text = ' '.join(frame[o] for o in rem_offsets)

            in_b2 = p_idx < b2_pairs_per_doc
            queries.append({
                'query_id': f'Q_{q_counter:04d}',
                'query_idx': q_counter,
                'doc': doc,
                'section': sec,
                'para_idx': p_idx,
                'fold': fold,
                'in_mv94_b2_slice': in_b2,
                'query_text': rem_text,
                'remaining_eval_idxs': rem_eis,
                'pos_eval_idxs': pos_eis,
            })
            q_counter += 1

            if in_b2:
                pid = f'B2_{b2_counter:04d}'
                b2_counter += 1
                b2_items.append({
                    'item_id': f'{pid}__intact',
                    'pair_id': pid,
                    'subtask': 'B2',
                    'condition': 'intact',
                    'doc': doc,
                    'section': sec,
                    'target_para_idx': p_idx,
                    'rem_offsets': rem_offsets,
                })
                b2_items.append({
                    'item_id': f'{pid}__ablated',
                    'pair_id': pid,
                    'subtask': 'B2',
                    'condition': 'ablated',
                    'doc': doc,
                    'section': sec,
                    'target_para_idx': p_idx,
                    'rem_offsets': rem_offsets,
                })

        # Unperturbed B1 paragraphs
        for b_idx in range(b1_per_doc):
            p_idx = pairs_per_doc + b_idx
            b1_sent = f'Synthetic unperturbed claim {d_idx}-{b_idx}: the mechanism drives rapid convergence.'
            paragraphs.append({'frame': [b1_sent]})
            table_lines.append(json.dumps({'doc': doc, 'section': sec, 'sentence': local_sent, 'fold': fold}))
            role_rows.append(_role_vec(finding_idx, 0.88))
            eval_idx += 1
            local_sent += 1

            b1_items.append({
                'item_id': f'B1_{b1_counter:04d}',
                'subtask': 'B1',
                'condition': 'unperturbed_c5_high_conf',
                'doc': doc,
                'section': sec,
                'target_para_idx': p_idx,
            })
            b1_counter += 1

        sec_lines.append(json.dumps({'doc': doc, 'section': sec, 'paragraphs': paragraphs}))

    sec_paras_by_doc = {
        json.loads(line)['doc']: [p['frame'] for p in json.loads(line)['paragraphs']]
        for line in sec_lines
    }
    for it in b2_items:
        p_idx = int(it['target_para_idx'])
        rem_offsets = it.pop('rem_offsets')
        full_paras = [list(p) for p in sec_paras_by_doc[it['doc']]]
        if it['condition'] == 'ablated':
            full_paras[p_idx] = [full_paras[p_idx][o] for o in rem_offsets]
        it['paragraphs'] = full_paras
    for it in b1_items:
        it['paragraphs'] = [list(p) for p in sec_paras_by_doc[it['doc']]]

    # Save MV-84 predictions.npz with shape (2, total_sec_sents, 9)
    role_arr = np.asarray(role_rows, dtype=np.float32)
    shared_role = np.stack([role_arr, role_arr], axis=0)
    np.savez(mv84 / 'predictions.npz', shared__role=shared_role)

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

    # Synthetic MV-103 Part B decoupled journals
    q4_journal: list[dict] = []
    q38_journal: list[dict] = []
    for it in b1_items:
        s4 = int(rng.integers(2, 8))
        s38 = int(rng.integers(3, 9))
        q4_journal.append({
            'item_id': it['item_id'],
            'status': 'ok',
            'parsed': {
                'makes_substantive_claim': True,
                'evidence_support_score': s4,
                'unsupported': s4 <= 3,
            },
        })
        q38_journal.append({
            'item_id': it['item_id'],
            'status': 'ok',
            'parsed': {
                'makes_substantive_claim': True,
                'evidence_support_score': s38,
                'unsupported': s38 <= 3,
            },
        })
    for it in b2_items:
        is_abl = it['condition'] == 'ablated'
        s4 = int(rng.integers(1, 5)) if is_abl else int(rng.integers(6, 10))
        s38 = int(rng.integers(1, 4)) if is_abl else int(rng.integers(7, 10))
        q4_journal.append({
            'item_id': it['item_id'],
            'status': 'ok',
            'parsed': {
                'makes_substantive_claim': True,
                'evidence_support_score': s4,
                'unsupported': s4 <= 3,
            },
        })
        q38_journal.append({
            'item_id': it['item_id'],
            'status': 'ok',
            'parsed': {
                'makes_substantive_claim': True,
                'evidence_support_score': s38,
                'unsupported': s38 <= 3,
            },
        })

    (mv103_dir / 'part_b_qwen4_35b.jsonl').write_text('\n'.join(json.dumps(r) for r in q4_journal) + '\n', encoding='utf-8')
    (mv103_dir / 'part_b_qwen38_27b.jsonl').write_text('\n'.join(json.dumps(r) for r in q38_journal) + '\n', encoding='utf-8')

    # Compute exact MV-103 reference results for parity lock
    b1_docs = [it['doc'] for it in b1_items]
    by_pid: dict[str, dict[str, dict]] = {}
    for it in b2_items:
        by_pid.setdefault(it['pair_id'], {})[it['condition']] = it
    pids = sorted(by_pid)
    b2_pair_docs = [by_pid[pid]['intact']['doc'] for pid in pids]
    b2_y = np.asarray([0] * len(pids) + [1] * len(pids), dtype=np.int8)

    j_map = {
        'qwen4': {r['item_id']: r['parsed'] for r in q4_journal},
        'qwen38': {r['item_id']: r['parsed'] for r in q38_journal},
    }
    dec_raw: dict[str, dict[str, np.ndarray]] = {}
    ref_arms: dict[str, dict] = {}
    eps = 1e-12
    for short_tag, jm in j_map.items():
        b1_u = np.asarray([1 if jm[it['item_id']]['unsupported'] else 0 for it in b1_items], dtype=np.int8)
        b1_ea = np.asarray([(10.0 - float(jm[it['item_id']]['evidence_support_score'])) / 10.0 for it in b1_items], dtype=np.float64)
        b1_cg = np.asarray([
            ((10.0 - float(jm[it['item_id']]['evidence_support_score'])) / 10.0)
            if jm[it['item_id']]['makes_substantive_claim'] else 0.0
            for it in b1_items
        ], dtype=np.float64)
        b2_iu = np.asarray([1.0 if jm[by_pid[pid]['intact']['item_id']]['unsupported'] else 0.0 for pid in pids], dtype=np.float64)
        b2_au = np.asarray([1.0 if jm[by_pid[pid]['ablated']['item_id']]['unsupported'] else 0.0 for pid in pids], dtype=np.float64)
        b2_iea = np.asarray([(10.0 - float(jm[by_pid[pid]['intact']['item_id']]['evidence_support_score'])) / 10.0 for pid in pids], dtype=np.float64)
        b2_aea = np.asarray([(10.0 - float(jm[by_pid[pid]['ablated']['item_id']]['evidence_support_score'])) / 10.0 for pid in pids], dtype=np.float64)
        b2_icg = np.asarray([
            ((10.0 - float(jm[by_pid[pid]['intact']['item_id']]['evidence_support_score'])) / 10.0)
            if jm[by_pid[pid]['intact']['item_id']]['makes_substantive_claim'] else 0.0
            for pid in pids
        ], dtype=np.float64)
        b2_acg = np.asarray([
            ((10.0 - float(jm[by_pid[pid]['ablated']['item_id']]['evidence_support_score'])) / 10.0)
            if jm[by_pid[pid]['ablated']['item_id']]['makes_substantive_claim'] else 0.0
            for pid in pids
        ], dtype=np.float64)
        dec_raw[short_tag] = {
            'b1_u': b1_u, 'b1_ea': b1_ea, 'b1_cg': b1_cg,
            'b2_iu': b2_iu, 'b2_au': b2_au,
            'b2_iea': b2_iea, 'b2_aea': b2_aea,
            'b2_icg': b2_icg, 'b2_acg': b2_acg,
        }
        for fam, b1_sc, b2_isc, b2_asc in (
            (f'decoupled_claim_gated_{short_tag}', b1_cg, b2_icg, b2_acg),
            (f'decoupled_evidence_absence_{short_tag}', b1_ea, b2_iea, b2_aea),
        ):
            ref_arms[fam] = mv103._eval_decoupled_part_b_arm(
                b1_bin=b1_u,
                b1_score_ge_07=(b1_sc >= 0.7 - eps).astype(np.int8),
                b1_score_ge_08=(b1_sc >= 0.8 - eps).astype(np.int8),
                b1_docs=b1_docs,
                b1_reasons=None,
                intact_flag=b2_iu,
                ablated_flag=b2_au,
                b2_scores=np.concatenate([b2_isc, b2_asc]),
                b2_y=b2_y,
                pair_docs=b2_pair_docs,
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
        b1_bin = (b1_both | (b1_sc >= 0.7 - eps)).astype(np.int8)
        b2_isc = 0.5 * (dec_raw['qwen4'][ki] + dec_raw['qwen38'][ki])
        b2_asc = 0.5 * (dec_raw['qwen4'][ka] + dec_raw['qwen38'][ka])
        b2_i = (b2_ib | (b2_isc >= 0.7 - eps)).astype(np.float64)
        b2_a = (b2_ab | (b2_asc >= 0.7 - eps)).astype(np.float64)
        ref_arms[fam] = mv103._eval_decoupled_part_b_arm(
            b1_bin=b1_bin,
            b1_score_ge_07=(b1_sc >= 0.7 - eps).astype(np.int8),
            b1_score_ge_08=(b1_sc >= 0.8 - eps).astype(np.int8),
            b1_docs=b1_docs,
            b1_reasons=None,
            intact_flag=b2_i,
            ablated_flag=b2_a,
            b2_scores=np.concatenate([b2_isc, b2_asc]),
            b2_y=b2_y,
            pair_docs=b2_pair_docs,
            all_docs=all_docs,
            draws=20,
            seed=mv103.BOOT_SEED_B,
        )

    (mv103_dir / 'results.json').write_text(
        json.dumps({'row': 'MV-103', 'part_b_unsupported': {'arms': ref_arms}}),
        encoding='utf-8',
    )

    mv104_manifest = {
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'part_a': {'queries': queries},
    }
    (mv104_dir / 'candidates_manifest.json').write_text(json.dumps(mv104_manifest), encoding='utf-8')
    (mv104_dir / 'results.json').write_text(
        json.dumps({
            'row': 'MV-104',
            'part_a': {
                'all_eligible': {'n_queries': len(queries)},
                'mv94_b2_74_slice': {'n_queries': len(pids)},
            },
            'part_b': {
                'n_b1_items': len(b1_items),
                'n_b2_ablated_items': len(pids),
            },
        }),
        encoding='utf-8',
    )

    expected_sha = {
        'mv84': {f: mtm._sha256_file(mv84 / f) for f in mod.MV84_PINNED_FILES},
        'mv94': {f: mtm._sha256_file(mv94 / f) for f in mod.MV94_PINNED_FILES},
        'mv103': {f: mtm._sha256_file(mv103_dir / f) for f in mod.MV103_PINNED_FILES},
        'mv104': {f: mtm._sha256_file(mv104_dir / f) for f in mod.MV104_PINNED_FILES},
        'factcg': factcg_hashes,
        'deberta_nli': nli_hashes,
    }
    return {
        'mv84_dir': mv84,
        'mv94_dir': mv94,
        'mv103_dir': mv103_dir,
        'mv104_dir': mv104_dir,
        'factcg_dir': factcg_dir,
        'nli_dir': nli_dir,
        'expected_sha256': expected_sha,
        'n_pairs': len(queries),
        'n_b2': len(pids),
        'n_b1': len(b1_items),
    }


def _make_fake_torch_and_transformers():
    """Build lightweight fake torch + transformers modules to unit-test score() and _score_and_benchmark_model()."""
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def to(self, _device):
            return self

        def float(self):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

        @property
        def shape(self):
            return self._arr.shape

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *_exc):
            return False

    class _Device:
        def __init__(self, dev_type: str) -> None:
            self.type = dev_type

    fake_torch = types.ModuleType('torch')
    fake_torch.float32 = 'float32'
    fake_torch.float16 = 'float16'
    fake_torch.bfloat16 = 'bfloat16'
    fake_torch.device = lambda s: _Device(str(s).split(':')[0])
    fake_torch.no_grad = lambda: _NoGrad()
    fake_torch.autocast = lambda *_a, **_kw: _NoGrad()
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: False,
        is_bf16_supported=lambda: False,
        synchronize=lambda *_a, **_kw: None,
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda *_a, **_kw: None,
        max_memory_allocated=lambda *_a, **_kw: 0,
        get_device_name=lambda *_a, **_kw: 'FakeGPU',
    )
    fake_torch.cuda = fake_cuda

    class _FakeTokenizer:
        def __call__(self, premises, hypotheses, **_kw):
            # Encode simple signal: 1 if premise mentions "evidence" and shares claim id, else 0;
            # special-case polarity controls.
            flags = []
            for prem, hyp in zip(premises, hypotheses):
                if prem == hyp:
                    flags.append(2.0)  # entailed control
                elif '100 meters' in hyp:
                    flags.append(-2.0)  # contradicted control
                elif 'Synthetic evidence ' in prem and 'Synthetic claim ' in hyp:
                    prem_id = prem.split('Synthetic evidence ', 1)[1].split(':', 1)[0]
                    hyp_id = hyp.split('Synthetic claim ', 1)[1].split(':', 1)[0]
                    flags.append(1.5 if prem_id == hyp_id else -0.5)
                else:
                    flags.append(-0.5)  # weak background
            arr = np.asarray(flags, dtype=np.float32)[:, None]
            return {'input_ids': _FakeTensor(arr), 'attention_mask': _FakeTensor(np.ones_like(arr))}

    class _FakeModel:
        def __init__(self, is_nli: bool) -> None:
            self._is_nli = is_nli
            self.config = types.SimpleNamespace(
                id2label={0: 'entailment', 1: 'neutral', 2: 'contradiction'} if is_nli else {0: 'LABEL_0', 1: 'LABEL_1'}
            )

        def to(self, _device):
            return self

        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask=None):
            sig = input_ids.numpy().reshape(-1)
            if self._is_nli:
                ent = sig * 2.0
                neu = np.zeros_like(sig)
                con = -sig * 2.0
                logits = np.stack([ent, neu, con], axis=1)
            else:
                # FactCG: label 1 = grounded, label 0 = ungrounded
                ungr = -sig * 1.5
                gr = sig * 1.5
                logits = np.stack([ungr, gr], axis=1)
            return types.SimpleNamespace(logits=_FakeTensor(logits))

    fake_tf = types.ModuleType('transformers')
    fake_tf.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda path, local_files_only=False: (
            _FakeTokenizer() if local_files_only else (_ for _ in ()).throw(AssertionError('local_files_only must be True'))
        )
    )
    fake_tf.AutoModelForSequenceClassification = types.SimpleNamespace(
        from_pretrained=lambda path, local_files_only=False: (
            _FakeModel('nli' in str(path).lower())
            if local_files_only
            else (_ for _ in ()).throw(AssertionError('local_files_only must be True'))
        )
    )
    return fake_torch, fake_tf


class TestMV116ZeroshotNliAblationRescue(unittest.TestCase):
    def test_step1_blindness_hashes_22_opaque_bytes_only_via_realpath_and_verify_freeze(self) -> None:
        """Step 1 freeze/verify-freeze MUST hash 22 raw-byte files via realpath with 0 JSON/NPZ/weight reads."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _write_dummy_upstream(root)
            out = root / 'mv116-r313'
            rec = root / 'mv116_prereg.json'

            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mod.freeze(
                    mv84_dir=fx['mv84_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv103_dir=fx['mv103_dir'],
                    mv104_dir=fx['mv104_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    out=out,
                    record_path=rec,
                    expected_sha256=fx['expected_sha256'],
                )

            self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])
            self.assertEqual(frz['row'], 'MV-116')
            self.assertIs(frz['step2_run'], False)
            self.assertIs(frz['upstream_json_parsed'], False)
            self.assertIs(frz['np_load_called'], False)
            self.assertIs(frz['model_weights_loaded'], False)
            self.assertEqual(frz['gpu_runs'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            total_pinned = sum(len(v) for v in frz['upstream_sha256'].values())
            self.assertEqual(total_pinned, 22)

            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in verify-freeze')):
                ver = mod.verify_freeze(
                    out=out,
                    mv84_dir=fx['mv84_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv103_dir=fx['mv103_dir'],
                    mv104_dir=fx['mv104_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha256'],
                )
            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])

            # Fail-closed if an extra file is present in out dir during Step 1
            (out / 'stray.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(
                    out=out,
                    mv84_dir=fx['mv84_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv103_dir=fx['mv103_dir'],
                    mv104_dir=fx['mv104_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha256'],
                )
            (out / 'stray.json').unlink()

            # Fail-closed if an upstream HF blob changes behind its symlink
            blob = root / 'factcg_blobs' / 'blob_config.json'
            blob.write_bytes(b'TAMPERED')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(
                    out=out,
                    mv84_dir=fx['mv84_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv103_dir=fx['mv103_dir'],
                    mv104_dir=fx['mv104_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha256'],
                )

    def test_polarity_checks_pass_and_fail_closed(self) -> None:
        """Synthetic polarity checks MUST pass on valid logits and fail-closed on inverted/bad logits."""
        ok_fcg = mod.check_factcg_polarity_logits(np.array([[-2.0, 2.5], [2.2, -1.8]]))
        self.assertTrue(ok_fcg['ok'])
        self.assertEqual(ok_fcg['grounded_label_idx'], 1)
        with self.assertRaises(SystemExit):
            mod.check_factcg_polarity_logits(np.array([[2.5, -2.0], [-1.8, 2.2]]))
        with self.assertRaises(SystemExit):
            mod.check_factcg_polarity_logits(np.array([[float('nan'), 1.0], [1.0, -1.0]]))

        good_id2label = {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
        ok_nli = mod.check_nli_polarity_logits(
            np.array([[3.0, 0.0, -2.0], [-2.0, 0.0, 3.0]]),
            id2label=good_id2label,
        )
        self.assertTrue(ok_nli['ok'])
        with self.assertRaises(SystemExit):
            mod.check_nli_polarity_logits(
                np.array([[-2.0, 0.0, 3.0], [3.0, 0.0, -2.0]]),
                id2label=good_id2label,
            )
        with self.assertRaises(SystemExit):
            mod.check_nli_polarity_logits(
                np.array([[3.0, 0.0, -2.0], [-2.0, 0.0, 3.0]]),
                id2label={0: 'contradiction', 1: 'neutral', 2: 'entailment'},
            )

    def test_zero_leakage_primary_claim_selection_and_contexts(self) -> None:
        """Primary claim c* MUST be chosen strictly by MV-84 OOF role prob, tie-broken by earliest index,
        with deterministic ablated-to-intact mapping and section/intra-paragraph contexts.
        """
        orig_para = ['Background sentence.', 'Primary claim A.', 'Evidence sentence.']
        orig_probs = [0.10, 0.85, 0.20]
        other_para = ['Other section sentence 1.', 'Other section sentence 2.']

        # Intact paragraph
        res_int = mod.select_primary_claim_and_contexts(
            target_para_sentences=orig_para,
            section_paragraphs=[orig_para, other_para],
            target_para_idx=0,
            orig_para_sentences=orig_para,
            orig_para_claim_probs=orig_probs,
        )
        self.assertEqual(res_int['primary_claim'], 'Primary claim A.')
        self.assertEqual(res_int['primary_local_idx'], 1)
        self.assertFalse(res_int['para_context_empty'])
        self.assertEqual(res_int['para_context'], ['Background sentence.', 'Evidence sentence.'])
        self.assertEqual(
            res_int['sec_context'],
            ['Background sentence.', 'Evidence sentence.', 'Other section sentence 1.', 'Other section sentence 2.'],
        )
        self.assertEqual(res_int['sec_in_para_mask'], [True, True, False, False])

        # Ablated paragraph (1 sentence left -> para_context_empty=True, section context still non-empty!)
        abl_para = ['Primary claim A.']
        res_abl = mod.select_primary_claim_and_contexts(
            target_para_sentences=abl_para,
            section_paragraphs=[abl_para, other_para],
            target_para_idx=0,
            orig_para_sentences=orig_para,
            orig_para_claim_probs=orig_probs,
        )
        self.assertEqual(res_abl['primary_claim'], 'Primary claim A.')
        self.assertTrue(res_abl['para_context_empty'])
        self.assertEqual(res_abl['para_context'], [])
        self.assertEqual(res_abl['sec_context'], ['Other section sentence 1.', 'Other section sentence 2.'])
        self.assertEqual(res_abl['sec_in_para_mask'], [False, False])

        # Tie-breaking: earliest in_para_idx wins
        tie_res = mod.select_primary_claim_and_contexts(
            target_para_sentences=['Claim first.', 'Claim second.'],
            section_paragraphs=[['Claim first.', 'Claim second.']],
            target_para_idx=0,
            orig_para_sentences=['Claim first.', 'Claim second.'],
            orig_para_claim_probs=[0.75, 0.75],
        )
        self.assertEqual(tie_res['primary_claim'], 'Claim first.')
        self.assertEqual(tie_res['primary_local_idx'], 0)

        # Fail-closed when target sentence is not in orig_para_sentences
        with self.assertRaises(SystemExit):
            mod.select_primary_claim_and_contexts(
                target_para_sentences=['Unseen sentence.'],
                section_paragraphs=[['Unseen sentence.']],
                target_para_idx=0,
                orig_para_sentences=orig_para,
                orig_para_claim_probs=orig_probs,
            )

    def test_mocked_score_and_end_to_end_evaluate_with_len_ge2_both_and_parity(self) -> None:
        """Mocked score() -> evaluate() end-to-end on synthetic fixture verifies scoring, latency,
        MV-103/MV-104 parity, len_ge2_both diagnostic slice, all 6 primary arms, and 4-axis verdicts.
        """
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root, n_docs=10, pairs_per_doc=3, b2_pairs_per_doc=2, b1_per_doc=2)
            out = root / 'mv116-r313'
            rec = root / 'mv116_prereg.json'

            mod.freeze(
                mv84_dir=fx['mv84_dir'],
                mv94_dir=fx['mv94_dir'],
                mv103_dir=fx['mv103_dir'],
                mv104_dir=fx['mv104_dir'],
                factcg_dir=fx['factcg_dir'],
                nli_dir=fx['nli_dir'],
                out=out,
                record_path=rec,
                expected_sha256=fx['expected_sha256'],
            )

            fake_torch, fake_tf = _make_fake_torch_and_transformers()
            with mock.patch.dict(sys.modules, {'torch': fake_torch, 'transformers': fake_tf}):
                sc_sum = mod.score(
                    out=out,
                    mv84_dir=fx['mv84_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv103_dir=fx['mv103_dir'],
                    mv104_dir=fx['mv104_dir'],
                    factcg_dir=fx['factcg_dir'],
                    nli_dir=fx['nli_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha256'],
                    batch_size=8,
                )

            self.assertEqual(sc_sum['n_pairs'], fx['n_pairs'])
            self.assertEqual(sc_sum['n_b1_items'], fx['n_b1'])
            self.assertTrue(sc_sum['factcg_polarity_check']['ok'])
            self.assertTrue(sc_sum['deberta_nli_polarity_check']['ok'])
            self.assertTrue((out / 'zeroshot_ablation_scores.npz').is_file())
            self.assertTrue((out / 'latency_benchmark.json').is_file())
            self.assertTrue((out / 'score_summary.json').is_file())

            res = mod.evaluate(
                out=out,
                mv84_dir=fx['mv84_dir'],
                mv94_dir=fx['mv94_dir'],
                mv103_dir=fx['mv103_dir'],
                mv104_dir=fx['mv104_dir'],
                factcg_dir=fx['factcg_dir'],
                nli_dir=fx['nli_dir'],
                record_path=rec,
                expected_sha256=fx['expected_sha256'],
                bootstrap_draws=20,
            )

            self.assertTrue(res['parity_checks']['ok'])
            self.assertLessEqual(res['parity_checks']['max_abs_diff'], mod.PARITY_ATOL)
            self.assertEqual(res['all_eligible_250']['n_pairs'], fx['n_pairs'])
            self.assertEqual(res['mv94_b2_74_slice']['n_pairs'], fx['n_b2'])
            self.assertEqual(res['b1_unperturbed_374']['n_candidates'], fx['n_b1'])
            # 2 of 3 pairs per doc have len(ablated)==2 >= 2
            self.assertEqual(res['len_ge2_both']['n_pairs'], 20)
            self.assertEqual(set(res['all_eligible_250']['arms'].keys()), set(mod.FAST_ZEROSHOT_ARMS))
            self.assertEqual(set(res['len_ge2_both']['arms'].keys()), set(mod.FAST_ZEROSHOT_ARMS))
            self.assertEqual(
                set(res['mv94_b2_74_slice']['arms'].keys()),
                set(mod.PRIMARY_ARMS) | set(mod.MV103_BASELINE_ARMS),
            )
            self.assertEqual(
                set(res['b1_unperturbed_374']['arms'].keys()),
                set(mod.PRIMARY_ARMS) | set(mod.MV103_BASELINE_ARMS),
            )
            # In our synthetic fixture, intact has 'Synthetic evidence' (+1.5) and ablated does not (-0.5),
            # so standalone zero-shot FactCG and DeBERTa-NLI should achieve ROC-AUC == 1.0!
            self.assertAlmostEqual(
                res['all_eligible_250']['arms']['factcg_sec_zeroshot']['ablation_roc_auc']['figure'], 1.0, places=9,
            )
            self.assertAlmostEqual(
                res['all_eligible_250']['arms']['deberta_nli_sec_zeroshot']['ablation_roc_auc']['figure'], 1.0, places=9,
            )
            self.assertAlmostEqual(
                res['len_ge2_both']['arms']['factcg_sec_zeroshot']['ablation_roc_auc']['figure'], 1.0, places=9,
            )
            self.assertEqual(
                set(res['verdicts'].keys()),
                {
                    'g07_3_zeroshot_nli_ablation_verdict',
                    'g07_3_zeroshot_nli_vs_slow_verdict',
                    'g07_3_zeroshot_nli_b1_volume_verdict',
                    'nli_ablation_latency_viability_verdict',
                },
            )

            # Fail-closed parity check if MV-103 results.json is perturbed
            res103_path = fx['mv103_dir'] / 'results.json'
            res103 = json.loads(res103_path.read_text(encoding='utf-8'))
            res103['part_b_unsupported']['arms']['decoupled_evidence_absence_qwen38']['b2_ablation']['ablation_roc_auc']['figure'] = 0.12345
            res103_path.write_text(json.dumps(res103), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod._verify_upstream_parity(
                    res103,
                    json.loads((fx['mv104_dir'] / 'results.json').read_text(encoding='utf-8')),
                    fx['n_pairs'],
                    fx['n_b2'],
                    res['mv103_recomputed_summary'],
                    n_b1_items=fx['n_b1'],
                )

    def test_evaluate_verdicts_exhaustive_and_fail_closed(self) -> None:
        """Every verdict branch across all 4 axes + fail-closed on None/NaN/inf/bool."""
        def _mk_arm(auc: float, lo: float) -> dict:
            return {'ablation_roc_auc': {'figure': auc, 'ci_lo': lo}}

        def _mk_b1(v05: float, v07: float) -> dict:
            return {'b1_flags_per_doc': v05, 'b1_flags_per_doc_at_07': v07}

        # 1. All green: clears both slices, matches slow, B1 <= 10 at 0.50, latency <= 250ms
        ae = {'arms': {'factcg_sec_zeroshot': _mk_arm(0.75, 0.62)}}
        b2 = {
            'arms': {
                'factcg_sec_zeroshot': _mk_arm(0.79, 0.65),
                'mv103_decoupled_qwen38_27b': _mk_arm(0.7867, 0.70),
            },
            'paired_diffs': {},
        }
        b1 = {'arms': {'factcg_sec_zeroshot': _mk_b1(8.5, 4.0)}}
        lat = {'factcg': {'median_ms': 45.0}, 'deberta_nli': {'median_ms': 48.0}}
        v = mod.evaluate_verdicts(ae, b2, b1, lat)
        self.assertEqual(v['g07_3_zeroshot_nli_ablation_verdict'], 'zeroshot_nli_clears_ablation_bar')
        self.assertEqual(v['g07_3_zeroshot_nli_vs_slow_verdict'], 'fast_nli_matches_or_beats_slow_mv103')
        self.assertEqual(v['g07_3_zeroshot_nli_b1_volume_verdict'], 'fast_nli_reduces_b1_to_actionable_bar')
        self.assertEqual(v['nli_ablation_latency_viability_verdict'], 'under_250ms_per_paragraph')

        # 2. Clears all_eligible_only, two_layer beats slow, high_conf reduces B1, latency over 250ms
        ae2 = {'arms': {'fast_zeroshot_nli_sec_oof': _mk_arm(0.70, 0.58)}}
        b2_2 = {
            'arms': {
                'fast_zeroshot_nli_sec_oof': _mk_arm(0.64, 0.52),
                'mv103_decoupled_qwen38_27b': _mk_arm(0.7867, 0.70),
            },
            'paired_diffs': {
                'fast_zeroshot_nli_sec_oof_minus_mv103_decoupled_qwen38_27b': {
                    'delta_ablation_roc_auc': {'ci_lo': -0.10},
                },
                'two_layer_nli_decoupled_qwen38_oof_minus_mv103_decoupled_qwen38_27b': {
                    'delta_ablation_roc_auc': {'ci_lo': 0.01},
                },
            },
        }
        b1_2 = {'arms': {'fast_zeroshot_nli_sec_oof': _mk_b1(12.5, 7.5)}}
        lat_2 = {'factcg': {'median_ms': 260.0}, 'deberta_nli': {'median_ms': 280.0}}
        v2 = mod.evaluate_verdicts(ae2, b2_2, b1_2, lat_2)
        self.assertEqual(v2['g07_3_zeroshot_nli_ablation_verdict'], 'zeroshot_nli_clears_all_eligible_only')
        self.assertEqual(v2['g07_3_zeroshot_nli_vs_slow_verdict'], 'two_layer_nli_beats_slow_mv103')
        self.assertEqual(v2['g07_3_zeroshot_nli_b1_volume_verdict'], 'fast_nli_high_conf_reduces_b1_to_actionable_bar')
        self.assertEqual(v2['nli_ablation_latency_viability_verdict'], 'over_250ms_per_paragraph')

        # 3. Fast non-inferior via delta ci_lo >= -0.05 even if point AUC < slow
        b2_ni = {
            'arms': {
                'deberta_nli_sec_zeroshot': _mk_arm(0.76, 0.65),
                'mv103_decoupled_qwen38_27b': _mk_arm(0.7867, 0.70),
            },
            'paired_diffs': {
                'deberta_nli_sec_zeroshot_minus_mv103_decoupled_qwen38_27b': {
                    'delta_ablation_roc_auc': {'ci_lo': -0.049},
                },
            },
        }
        v_ni = mod.evaluate_verdicts(ae, b2_ni, b1, lat)
        self.assertEqual(v_ni['g07_3_zeroshot_nli_vs_slow_verdict'], 'fast_nli_matches_or_beats_slow_mv103')

        # 4. Weak/null: B1 stays unrescued even if B1 <= 10 because ablation is NOT verified
        ae_null = {'arms': {'factcg_sec_zeroshot': _mk_arm(0.60, 0.50)}}
        b2_null = {
            'arms': {
                'factcg_sec_zeroshot': _mk_arm(0.60, 0.50),
                'mv103_decoupled_qwen38_27b': _mk_arm(0.7867, 0.70),
            },
            'paired_diffs': {},
        }
        b1_low = {'arms': {'factcg_sec_zeroshot': _mk_b1(2.0, 1.0)}}
        v_null = mod.evaluate_verdicts(ae_null, b2_null, b1_low, lat)
        self.assertEqual(v_null['g07_3_zeroshot_nli_ablation_verdict'], 'zeroshot_nli_ablation_weak_or_null')
        self.assertEqual(v_null['g07_3_zeroshot_nli_vs_slow_verdict'], 'slow_mv103_remains_superior')
        self.assertEqual(v_null['g07_3_zeroshot_nli_b1_volume_verdict'], 'fast_nli_b1_unrescued_or_insensitive')

        # 5. Fail-closed on None / NaN / inf / bool / <= 0 latency
        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False):
            v_bad = mod.evaluate_verdicts(
                {'arms': {'factcg_sec_zeroshot': _mk_arm(bad, bad)}},  # type: ignore[arg-type]
                {
                    'arms': {
                        'factcg_sec_zeroshot': _mk_arm(bad, bad),  # type: ignore[arg-type]
                        'mv103_decoupled_qwen38_27b': _mk_arm(0.78, 0.70),
                    },
                    'paired_diffs': {
                        'factcg_sec_zeroshot_minus_mv103_decoupled_qwen38_27b': {
                            'delta_ablation_roc_auc': {'ci_lo': bad},
                        },
                        'two_layer_nli_decoupled_qwen38_oof_minus_mv103_decoupled_qwen38_27b': {
                            'delta_ablation_roc_auc': {'ci_lo': bad},
                        },
                    },
                },
                {'arms': {'factcg_sec_zeroshot': _mk_b1(bad, bad)}},  # type: ignore[arg-type]
                {'factcg': {'median_ms': bad}, 'deberta_nli': {'median_ms': 40.0}},
            )
            self.assertEqual(v_bad['g07_3_zeroshot_nli_ablation_verdict'], 'zeroshot_nli_ablation_weak_or_null')
            self.assertEqual(v_bad['g07_3_zeroshot_nli_vs_slow_verdict'], 'slow_mv103_remains_superior')
            self.assertEqual(v_bad['g07_3_zeroshot_nli_b1_volume_verdict'], 'fast_nli_b1_unrescued_or_insensitive')
            self.assertEqual(v_bad['nli_ablation_latency_viability_verdict'], 'over_250ms_per_paragraph')

        # Latency <= 0.0 must also fail closed
        v_zero_lat = mod.evaluate_verdicts(ae, b2, b1, {'factcg': {'median_ms': 0.0}, 'deberta_nli': {'median_ms': 40.0}})
        self.assertEqual(v_zero_lat['nli_ablation_latency_viability_verdict'], 'over_250ms_per_paragraph')

    def test_extract_mv84_role_classes_schemas_and_fail_closed(self) -> None:
        """_extract_mv84_role_classes MUST accept top-level roles, legacy heads.role.classes,
        agreeing dual-schema plans, and fail closed when missing, invalid, or disagreeing.
        """
        # (a) Real MV-84 schema: top-level plan["roles"] with no "heads" key
        self.assertEqual(
            mod._extract_mv84_role_classes({'roles': list(ROLES_9), 'marks': []}),
            ROLES_9,
        )
        # (b) Legacy schema: plan["heads"]["role"]["classes"]
        self.assertEqual(
            mod._extract_mv84_role_classes({'heads': {'role': {'classes': list(ROLES_9)}}}),
            ROLES_9,
        )
        # Both present and agreeing
        self.assertEqual(
            mod._extract_mv84_role_classes({
                'roles': list(ROLES_9),
                'heads': {'role': {'classes': list(ROLES_9)}},
            }),
            ROLES_9,
        )
        # (c) Missing both or invalid/empty -> fail-closed SystemExit
        for bad_plan in (
            {},
            {'marks': []},
            {'roles': []},
            {'roles': ['ok', 123]},
            {'roles': 'not_a_list'},
            {'heads': {}},
            {'heads': {'role': {'classes': []}}},
            {'heads': {'role': {'classes': ['ok', '']}}},
        ):
            with self.assertRaises(SystemExit):
                mod._extract_mv84_role_classes(bad_plan)
        # (d) Both present and disagreeing -> fail-closed SystemExit
        with self.assertRaises(SystemExit):
            mod._extract_mv84_role_classes({
                'roles': list(ROLES_9),
                'heads': {'role': {'classes': list(reversed(ROLES_9))}},
            })


if __name__ == '__main__':
    unittest.main()
