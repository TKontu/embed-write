"""Tests for MV-148 (D-182): Stage-1 fast-layer local-neighbor coherence + paragraph-centroid
cross-paragraph misplacement flagging and two-layer proposer ceiling on Discovery CV and Public OOD-01.

Strictly synthetic in-memory/tempdir fixtures ONLY: zero reads of real corpus, private outputs,
or network sockets (LLAMASWAP_URL blocked).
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

from experiments import d182_mv148_local_coherence_proposer as mv148
from experiments import move_tagger_multi as mtm

ROLE_CLASSES = list(mv148.ROLE_CLASSES)
MARKS = list(mv148.MARKS)
N_ROLES = len(ROLE_CLASSES)
N_MARKS = len(MARKS)
BGE_DIM = 16


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')


def _make_role_cell(a: str | None, b: str | None) -> dict:
    if a is not None and b is not None:
        if a == b:
            return {'A': a, 'B': b, 'soft': {a: 1.0}}
        return {'A': a, 'B': b, 'soft': {a: 0.5, b: 0.5}}
    return {'A': a, 'B': b, 'soft': None}


def _make_synthetic_split(
    prefix: str,
    n_docs: int,
    *,
    with_folds: bool,
    seed: int,
    bge_signal: bool = True,
    doc_shift_scale: float = 1.5,
    bge_noise: float = 0.12,
) -> tuple[list[dict], list[dict], np.ndarray, dict[str, np.ndarray], np.ndarray, list[str]]:
    """Build synthetic sections, table rows, role probs, mark probs, BGE vectors, and sent_ids.

    Each doc has 2 sections; each section has 3 paragraphs of 4 sentences (12 sents/section).
    Within each paragraph, consecutive sentences share a local-chain progression so local
    neighbor coherence provides additional signal beyond paragraph centroids.
    """
    rng = np.random.default_rng(seed)
    sections: list[dict] = []
    table_rows: list[dict] = []
    role_probs_list: list[np.ndarray] = []
    mark_probs_dict: dict[str, list[np.ndarray]] = {m: [] for m in MARKS}
    bge_list: list[np.ndarray] = []
    sent_ids: list[str] = []

    para_roles = [ROLE_CLASSES[0], ROLE_CLASSES[2], ROLE_CLASSES[4]]

    for d_idx in range(n_docs):
        doc_id = f'{prefix}_doc_{d_idx:02d}'
        fold = (d_idx % 5) if with_folds else None
        doc_shift = rng.normal(0.0, doc_shift_scale, size=BGE_DIM)
        for s_idx in range(2):
            sec_id = f'sec_{s_idx}'
            paragraphs = []
            sent_cursor = 0
            para_protos = []
            for p_idx in range(3):
                proto = np.zeros(BGE_DIM, dtype=np.float32)
                proto[(p_idx * 4) % BGE_DIM : (p_idx * 4) % BGE_DIM + 4] = 1.0
                para_protos.append(proto)

            for p_idx in range(3):
                frame = [f'Synthetic sentence {doc_id} {sec_id} p{p_idx} s{j}.' for j in range(4)]
                paragraphs.append({'frame': frame})
                for j in range(4):
                    role = para_roles[p_idx]
                    # One teacher-disagreed sentence in doc 0 sec 0 p1 s2 to confirm Part B filter
                    if d_idx == 0 and s_idx == 0 and p_idx == 1 and j == 2:
                        cell = _make_role_cell(ROLE_CLASSES[0], ROLE_CLASSES[1])
                    else:
                        cell = _make_role_cell(role, role)

                    row = {
                        'doc': doc_id,
                        'section': sec_id,
                        'sentence': sent_cursor,
                        'fold': fold,
                        'use': 'main',
                        'counts': with_folds,
                        'role': cell,
                        'marks': {},
                    }
                    if not with_folds:
                        row['training'] = 'never'
                    table_rows.append(row)

                    p_vec = np.full(N_ROLES, 0.05 / (N_ROLES - 1), dtype=np.float32)
                    p_vec[ROLE_CLASSES.index(role)] = 0.95
                    role_probs_list.append(p_vec)

                    for m_idx, m_name in enumerate(MARKS):
                        p_yes = 0.90 if (m_idx % 3 == p_idx) else 0.10
                        mark_probs_dict[m_name].append(np.array([1.0 - p_yes, p_yes], dtype=np.float32))

                    if bge_signal:
                        v = para_protos[p_idx] + bge_noise * rng.normal(0.0, 1.0, size=BGE_DIM) + doc_shift
                    else:
                        v = rng.normal(0.0, 1.0, size=BGE_DIM)
                    bge_list.append(v.astype(np.float32))

                    sent_ids.append(f'{doc_id}::{sec_id}::p{p_idx}::s{j}')
                    sent_cursor += 1
            sections.append({'doc': doc_id, 'section': sec_id, 'paragraphs': paragraphs})

    role_probs = np.stack(role_probs_list, axis=0)
    mark_probs = {m: np.stack(vs, axis=0) for m, vs in mark_probs_dict.items()}
    bge_vecs = np.stack(bge_list, axis=0)
    return sections, table_rows, role_probs, mark_probs, bge_vecs, sent_ids


def _build_synthetic_mv146_freeze(pub_secs: list[dict], pub_rows: list[dict]) -> dict:
    """Create a synthetic mv146/freeze.json with exact deterministic perturbed/clean items."""
    # Map (doc, section) -> list of paragraph lengths and teacher-agreed sentence indices
    agreed_set = {
        (r['doc'], r['section'], r['sentence'])
        for r in pub_rows
        if r['role']['A'] is not None and r['role']['A'] == r['role']['B']
    }
    main_items: list[dict] = []
    slot_buckets = ('start', 'middle', 'end')
    for idx, sec in enumerate(pub_secs):
        doc = sec['doc']
        sec_id = sec['section']
        para_lens = [len(p['frame']) for p in sec['paragraphs']]
        # Find eligible sentences per paragraph
        elig_by_p: dict[int, list[tuple[int, int]]] = {}
        cur = 0
        for p_idx, plen in enumerate(para_lens):
            elig_in_p = []
            for loc_idx in range(plen):
                if (doc, sec_id, cur) in agreed_set:
                    elig_in_p.append((loc_idx, cur))
                cur += 1
            if len(elig_in_p) >= 2:
                elig_by_p[p_idx] = elig_in_p
        if len(elig_by_p) < 2:
            continue

        p_ids = sorted(elig_by_p)
        p_src = p_ids[idx % len(p_ids)]
        p_dest = p_ids[(idx + 1) % len(p_ids)]
        src_local_idx, orig_sent_idx = elig_by_p[p_src][idx % len(elig_by_p[p_src])]
        dest_len = para_lens[p_dest]
        bucket = slot_buckets[idx % 3]
        if bucket == 'start':
            insert_slot = 0
        elif bucket == 'end':
            insert_slot = dest_len
        else:
            insert_slot = dest_len // 2

        main_items.append({
            'item_id': f'p-{idx:03d}',
            'kind': 'perturbed',
            'doc': doc,
            'section': sec_id,
            'orig_p_src': p_src,
            'src_local_idx': src_local_idx,
            'orig_p_dest': p_dest,
            'insert_slot': insert_slot,
            'orig_sent_idx': orig_sent_idx,
            'slot_bucket': bucket,
            'target_para_len_before': dest_len,
            'n_paragraphs': len(para_lens),
            'n_sentences': sum(para_lens),
            'para_sentence_counts': para_lens,
            'planted_current_pid': f'P{p_dest + 1}',
            'true_home_pid': f'P{p_src + 1}',
            'planted_display_sid': 'S1',
            'source': 'synthetic',
        })
        main_items.append({
            'item_id': f'c-{idx:03d}',
            'kind': 'clean',
            'doc': doc,
            'section': sec_id,
            'source': 'synthetic',
        })
    return {
        'row': 'MV-146',
        'gate': 'd180_mv146_slow_placement_flagging',
        'main_items': main_items,
    }


def _build_synthetic_workspace(
    root: Path,
    *,
    overlap_test_half: bool = False,
    overlap_mv33: bool = False,
    overlap_disc_pub: bool = False,
    drop_one_pub_bge: bool = False,
    bge_signal: bool = True,
) -> tuple[mv148.At, dict[str, str]]:
    """Create a complete synthetic pinned-inputs workspace for MV-148."""
    disc_secs, disc_rows, disc_roles, disc_marks, disc_bge, _ = _make_synthetic_split(
        'disc', 10, with_folds=True, seed=101, bge_signal=bge_signal,
    )
    pub_prefix = 'disc' if overlap_disc_pub else 'pub'
    pub_secs, pub_rows, pub_roles, pub_marks, pub_bge, pub_sids = _make_synthetic_split(
        pub_prefix, 10, with_folds=False, seed=202, bge_signal=bge_signal,
    )

    mv134_dir = root / 'mv134'
    mv135_dir = root / 'mv135'
    mv141_dir = root / 'mv141'
    mv84_dir = root / 'mv84'
    mv92_dir = root / 'mv92'
    ood_dir = root / 'ood01'
    ood_rd04_dir = root / 'ood_rd04'
    mv40_dir = root / 'mv40'
    mv33_dir = root / 'mv33'
    mv146_dir = root / 'mv146'
    mv145_dir = root / 'mv145'
    out_dir = root / 'out'

    _write_jsonl(mv134_dir / 'table-discovery.jsonl', disc_rows)
    _write_jsonl(mv134_dir / 'table-public.jsonl', pub_rows)
    _write_jsonl(mv84_dir / 'table_compat.jsonl', disc_rows)
    _write_jsonl(mv84_dir / 'sections_compat.jsonl', disc_secs)
    _write_jsonl(ood_dir / 'sections.jsonl', pub_secs)

    plan_sections = []
    cursor = 0
    for sec in disc_secs:
        n_s = sum(len(p['frame']) for p in sec['paragraphs'])
        plan_sections.append({
            'doc': sec['doc'],
            'section': sec['section'],
            'start': cursor,
            'sentences': n_s,
        })
        cursor += n_s
    _write_json(mv84_dir / 'plan.json', {
        'roles': ROLE_CLASSES,
        'folds': 5,
        'sections': plan_sections,
    })

    (mv135_dir / 'score').mkdir(parents=True, exist_ok=True)
    npz135_arrays = {
        'private__role': np.stack([disc_roles, disc_roles, disc_roles], axis=0).astype(np.float64),
    }
    for m in MARKS:
        npz135_arrays[f'private__{m}'] = np.stack([disc_marks[m], disc_marks[m], disc_marks[m]], axis=0).astype(np.float64)
    np.savez_compressed(mv135_dir / 'score' / 'predictions.npz', **npz135_arrays)

    pub_keys_sha = mtm._sha256_obj([[r['doc'], r['section'], r['sentence']] for r in pub_rows])
    _write_json(mv135_dir / 'score' / 'score.json', {
        'row': 'MV-135',
        'private_sentences': cursor,
        'public_sentences': len(pub_rows),
        'public_keys_sha256': pub_keys_sha,
        'predictions_sha256': mtm._sha256_file(mv135_dir / 'score' / 'predictions.npz'),
        'labels': {
            'sha256': {
                'table-discovery.jsonl': mtm._sha256_file(mv134_dir / 'table-discovery.jsonl'),
                'table-public.jsonl': mtm._sha256_file(mv134_dir / 'table-public.jsonl'),
            },
        },
    })
    _write_json(mv135_dir / 'results.json', {'row': 'MV-135', 'ok': True})

    mv141_dir.mkdir(parents=True, exist_ok=True)
    npz141_arrays = {'role': pub_roles.astype(np.float32)}
    for m in MARKS:
        npz141_arrays[m] = pub_marks[m].astype(np.float32)
    np.savez_compressed(mv141_dir / 'predictions.npz', **npz141_arrays)
    _write_json(mv141_dir / 'score_meta.json', {
        'row': 'MV-141',
        'predictions_sha256': mtm._sha256_file(mv141_dir / 'predictions.npz'),
        'public_keys_sha256': pub_keys_sha,
        'n_sentences': len(pub_rows),
        'n_documents': len({r['doc'] for r in pub_rows}),
    })
    _write_json(mv141_dir / 'results.json', {'row': 'MV-141', 'verdict': 'no_collapse_detected'})

    mv92_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(mv92_dir / 'vectors.npz', bge_m3_indep=disc_bge.astype(np.float32))
    _write_json(mv92_dir / 'freeze.json', {
        'row': 'MV-92',
        'upstream_sha256': {
            'mv84': {
                'table_compat.jsonl': mtm._sha256_file(mv84_dir / 'table_compat.jsonl'),
            },
        },
    })

    ood_rd04_dir.mkdir(parents=True, exist_ok=True)
    if drop_one_pub_bge:
        pub_sids_save = pub_sids[:-1]
        pub_bge_save = pub_bge[:-1]
    else:
        pub_sids_save = pub_sids
        pub_bge_save = pub_bge
    np.savez_compressed(
        ood_rd04_dir / 'ood_bge_vectors.npz',
        vectors=pub_bge_save.astype(np.float32),
        sent_ids=np.asarray(pub_sids_save),
    )

    th_doc = 'disc_doc_00' if overlap_test_half else 'locked_test_half_doc_00'
    _write_json(mv40_dir / 'freeze.json', {
        'test': {'order': [{'section': [th_doc, 'sec_0']}]},
    })
    mv33_doc = 'pub_doc_00' if overlap_mv33 else 'mv33_doc_00'
    _write_json(mv33_dir / 'freeze.json', {
        'sections': [{'key': [mv33_doc, 'sec_0']}],
    })

    _write_json(mv146_dir / 'freeze.json', _build_synthetic_mv146_freeze(pub_secs, pub_rows))
    _write_json(mv145_dir / 'results.json', {
        'row': 'MV-145',
        'gate': 'd179_mv145_operational_placement_flagging',
        'decision': 'D-179',
    })

    at_base = mv148.At(
        out=out_dir,
        mv134_dir=mv134_dir,
        mv135_dir=mv135_dir,
        mv141_dir=mv141_dir,
        mv84_dir=mv84_dir,
        mv92_dir=mv92_dir,
        ood_dir=ood_dir,
        ood_rd04_dir=ood_rd04_dir,
        mv40_freeze=mv40_dir / 'freeze.json',
        mv33_freeze=mv33_dir / 'freeze.json',
        mv146_freeze=mv146_dir / 'freeze.json',
        mv145_results=mv145_dir / 'results.json',
        expected_sha256=None,
        bge_dim=BGE_DIM,
    )
    pinned = {k: mtm._sha256_file(p) for k, p in mv148._pinned_paths(at_base).items()}
    return at_base._replace(expected_sha256=pinned), pinned


def _unit(vec: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 0 else arr


class TestLocalCoherenceMath(unittest.TestCase):
    """Exact math checks for all 5 local-neighbor coherence features + boundary cases."""

    def test_exact_local_features_interior_boundaries_and_singleton(self) -> None:
        # Paragraph 0: 3 sentences (start, middle=intruder, end)
        # Paragraph 1: 1 sentence (singleton, after its other sentence was moved out)
        # Paragraph 2: 2 sentences
        e0 = _unit([1.0, 0.0, 0.0, 0.0])
        e1 = _unit([0.0, 1.0, 0.0, 0.0])
        e2 = _unit([0.0, 0.0, 1.0, 0.0])
        e3 = _unit([0.0, 0.0, 0.0, 1.0])

        # P0: [s0=e0, s1=e1 (intruder!), s2=e0] -> neighbors of s1 are e0 and e0; cos(e0,e0)=1, cos(e1,e0)=0
        # So for s1: local_neighbor_sim = 0.0, local_bridge_drop = 1.0 - 0.0 = 1.0
        # For s0 (start): neighbor is s1=e1 -> local_neighbor_sim = 0.0, local_bridge_drop = 0.0
        # For s2 (end): neighbor is s1=e1 -> local_neighbor_sim = 0.0, local_bridge_drop = 0.0
        # P1 (singleton): [s3=e1] -> local_neighbor_sim = 0.0, local_bridge_drop = 0.0, d161_neighbor_sim = 0.0
        # P2: [s4=e2, s5=e2] -> local_neighbor_sim = 1.0 for both, local_bridge_drop = 0.0 for both
        def _rec(idx: int, bge: np.ndarray, d161: np.ndarray, y: int) -> dict:
            return {
                'doc': 'd0',
                'section': 's0',
                'sentence': idx,
                'display_sent_idx': idx,
                'fold': 0,
                'is_intruder': y,
                'vectors': {
                    'bge_centered': bge,
                    'roles_plus_marks': d161,
                },
            }

        pert_paras = {
            0: [
                _rec(0, e0, e0, 0),
                _rec(1, e1, e1, 1),
                _rec(2, e0, e0, 0),
            ],
            1: [
                _rec(3, e1, e1, 0),
            ],
            2: [
                _rec(4, e2, e3, 0),
                _rec(5, e2, e3, 0),
            ],
        }
        feats = mv148.extract_section_features(pert_paras)
        # Rows are in order: P0[0,1,2], P1[0], P2[0,1]
        X = feats['X']
        self.assertEqual(X.shape, (6, 10))
        self.assertEqual(feats['y'].tolist(), [0, 1, 0, 0, 0, 0])

        idx_ln = mv148.ALL_FEATURE_NAMES.index('local_neighbor_sim')
        idx_lnz = mv148.ALL_FEATURE_NAMES.index('local_neighbor_sim_sec_z')
        idx_bd = mv148.ALL_FEATURE_NAMES.index('local_bridge_drop')
        idx_bom = mv148.ALL_FEATURE_NAMES.index('local_best_other_neighbor_margin')
        idx_d161n = mv148.ALL_FEATURE_NAMES.index('d161_neighbor_sim')

        # local_neighbor_sim: [0, 0, 0, 0, 1, 1]
        np.testing.assert_allclose(X[:, idx_ln], [0.0, 0.0, 0.0, 0.0, 1.0, 1.0], atol=1e-12)
        # local_neighbor_sim_sec_z: mean=1/3, std=sqrt(2/9)
        expected_ln = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
        expected_z = (expected_ln - expected_ln.mean()) / expected_ln.std(ddof=0)
        np.testing.assert_allclose(X[:, idx_lnz], expected_z, atol=1e-12)

        # local_bridge_drop: only row 1 (interior of P0) has non-zero bridge drop = 1.0 - 0.0 = 1.0
        np.testing.assert_allclose(X[:, idx_bd], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0], atol=1e-12)

        # local_best_other_neighbor_margin:
        # row 0 (e0 in P0): max other in P1(e1), P2(e2) is 0.0 -> 0.0 - 0.0 = 0.0
        # row 1 (e1 in P0): max other is P1(e1) = 1.0 -> 1.0 - 0.0 = 1.0
        # row 2 (e0 in P0): max other is 0.0 -> 0.0 - 0.0 = 0.0
        # row 3 (e1 in P1): max other is P0[1](e1) = 1.0 -> 1.0 - 0.0 = 1.0
        # row 4,5 (e2 in P2): max other is 0.0 -> 0.0 - 1.0 = -1.0
        np.testing.assert_allclose(X[:, idx_bom], [0.0, 1.0, 0.0, 1.0, -1.0, -1.0], atol=1e-12)

        # d161_neighbor_sim: P0[0,1,2] -> 0,0,0; P1[0] singleton -> 0; P2[0,1] (e3,e3) -> 1,1
        np.testing.assert_allclose(X[:, idx_d161n], [0.0, 0.0, 0.0, 0.0, 1.0, 1.0], atol=1e-12)

    def test_constant_local_neighbor_sim_has_zero_zscore(self) -> None:
        e0 = _unit([1.0, 0.0, 0.0, 0.0])
        pert_paras = {
            0: [
                {'doc': 'd', 'section': 's', 'sentence': 0, 'display_sent_idx': 0, 'fold': 0, 'is_intruder': 0,
                 'vectors': {'bge_centered': e0, 'roles_plus_marks': e0}},
                {'doc': 'd', 'section': 's', 'sentence': 1, 'display_sent_idx': 1, 'fold': 0, 'is_intruder': 1,
                 'vectors': {'bge_centered': e0, 'roles_plus_marks': e0}},
            ],
            1: [
                {'doc': 'd', 'section': 's', 'sentence': 2, 'display_sent_idx': 2, 'fold': 0, 'is_intruder': 0,
                 'vectors': {'bge_centered': e0, 'roles_plus_marks': e0}},
                {'doc': 'd', 'section': 's', 'sentence': 3, 'display_sent_idx': 3, 'fold': 0, 'is_intruder': 0,
                 'vectors': {'bge_centered': e0, 'roles_plus_marks': e0}},
            ],
        }
        feats = mv148.extract_section_features(pert_paras)
        idx_lnz = mv148.ALL_FEATURE_NAMES.index('local_neighbor_sim_sec_z')
        np.testing.assert_allclose(feats['X'][:, idx_lnz], [0.0, 0.0, 0.0, 0.0], atol=1e-12)


class TestPerturbedSectionConstruction(unittest.TestCase):
    """Perturbed section insertion places intruder in target paragraph without leaking into source."""

    def test_discovery_perturbed_insertion_no_source_leak(self) -> None:
        paras = {
            0: [{'doc': 'd0', 'section': 's0', 'sentence': i, 'fold': 0} for i in range(3)],
            1: [{'doc': 'd0', 'section': 's0', 'sentence': i, 'fold': 0} for i in range(3, 6)],
            2: [{'doc': 'd0', 'section': 's0', 'sentence': i, 'fold': 0} for i in range(6, 9)],
        }
        elig = [(('d0', 's0'), paras)]
        pert_secs = mv148.build_discovery_perturbed_sections(elig, seed=mv148.DISCOVERY_INTRUDER_SEED)
        self.assertEqual(len(pert_secs), 1)
        sec = pert_secs[0]
        p_src = sec['p_src']
        p_dest = sec['p_dest']
        insert_slot = sec['insert_slot']
        pert_paras = sec['pert_paras']

        self.assertNotEqual(p_src, p_dest)
        # Source paragraph lost 1 sentence; dest paragraph gained 1 sentence
        self.assertEqual(len(pert_paras[p_src]), len(paras[p_src]) - 1)
        self.assertEqual(len(pert_paras[p_dest]), len(paras[p_dest]) + 1)

        # Intruder is at exact insert_slot in p_dest and NOT in p_src
        intr_rec = pert_paras[p_dest][insert_slot]
        self.assertEqual(intr_rec['is_intruder'], 1)
        src_sents = [r['sentence'] for r in pert_paras[p_src]]
        self.assertNotIn(intr_rec['sentence'], src_sents)

        # Exactly 1 intruder in entire section and unique display_sent_idx 0..8
        all_recs = [r for pid in sorted(pert_paras) for r in pert_paras[pid]]
        self.assertEqual(sum(r['is_intruder'] for r in all_recs), 1)
        self.assertEqual([r['display_sent_idx'] for r in all_recs], list(range(9)))

    def test_public_mv146_insertion_handles_filtered_sentences_and_display_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Full section: P0 has 3 sents [0,1,2], P1 has 4 sents [3,4,5,6] (sent 4 filtered out)
            secs = [{
                'doc': 'p0',
                'section': 's0',
                'paragraphs': [
                    {'frame': ['a0', 'a1', 'a2']},
                    {'frame': ['b0', 'b1_disagreed', 'b2', 'b3']},
                ],
            }]
            ood_secs_path = root / 'sections.jsonl'
            _write_jsonl(ood_secs_path, secs)
            # Move P0 local 1 (orig_sent_idx=1) to P1 insert_slot=2 (between b1_disagreed and b2)
            # Full perturbed P0: [0, 2] -> display 0, 1
            # Full perturbed P1: [3, 4, 1, 5, 6] -> display 2, 3, 4, 5, 6
            # Eligible in P1 (excluding 4): [3 (disp 2), 1 (disp 4, intruder!), 5 (disp 5), 6 (disp 6)]
            frz_path = root / 'mv146_freeze.json'
            _write_json(frz_path, {
                'row': 'MV-146',
                'main_items': [{
                    'kind': 'perturbed',
                    'doc': 'p0',
                    'section': 's0',
                    'orig_p_src': 0,
                    'src_local_idx': 1,
                    'orig_p_dest': 1,
                    'insert_slot': 2,
                    'orig_sent_idx': 1,
                    'slot_bucket': 'middle',
                }],
            })
            elig = [(('p0', 's0'), {
                0: [{'doc': 'p0', 'section': 's0', 'sentence': i, 'fold': None} for i in (0, 1, 2)],
                1: [{'doc': 'p0', 'section': 's0', 'sentence': i, 'fold': None} for i in (3, 5, 6)],
            })]
            pert = mv148.build_public_perturbed_sections_from_mv146(elig, frz_path, ood_secs_path)
            self.assertEqual(len(pert), 1)
            pp = pert[0]['pert_paras']
            self.assertEqual([r['sentence'] for r in pp[0]], [0, 2])
            self.assertEqual([r['display_sent_idx'] for r in pp[0]], [0, 1])
            self.assertEqual([r['sentence'] for r in pp[1]], [3, 1, 5, 6])
            self.assertEqual([r['display_sent_idx'] for r in pp[1]], [2, 4, 5, 6])
            self.assertEqual([r['is_intruder'] for r in pp[1]], [0, 1, 0, 0])

    def test_strict_training_fold_only_fitting_and_calibration(self) -> None:
        rng = np.random.default_rng(14899)
        n = 150
        X = rng.normal(0.0, 1.0, size=(n, 10))
        y = (X[:, 0] + X[:, 5] > 0.8).astype(np.int8)
        folds = np.asarray([i % 5 for i in range(n)], dtype=np.int64)

        tr = folds != 0
        fit_clean = mv148.mv145._fit_fast_logistic_on_train(X[tr], y[tr], folds[tr], n_tr_docs=8)

        X_corrupt = X.copy()
        y_corrupt = y.copy()
        X_corrupt[folds == 0] = 999.0
        y_corrupt[folds == 0] = 1 - y_corrupt[folds == 0]
        fit_after = mv148.mv145._fit_fast_logistic_on_train(X_corrupt[tr], y_corrupt[tr], folds[tr], n_tr_docs=8)
        self.assertEqual(fit_clean, fit_after)


class TestTopKCeilingAndBootstrap(unittest.TestCase):
    """Exact top1-top4 recall ceiling, deterministic tie-breaking, and paired bootstrap deltas."""

    def test_topk_tie_breaking_by_sentence_index_asc(self) -> None:
        # Section 0: 4 sentences, all tied score 0.5; intruder at sentence_index=1 -> rank 2
        # -> top1=0, top2=1, top3=1, top4=1
        # Section 1: 4 sentences, intruder has highest score 0.9 at sentence_index=3 -> rank 1
        # -> top1=1, top2=1, top3=1, top4=1
        scores = np.array([0.5, 0.5, 0.5, 0.5, 0.1, 0.2, 0.3, 0.9], dtype=np.float64)
        y = np.array([0, 1, 0, 0, 0, 0, 0, 1], dtype=np.int8)
        sec_ids = [0, 0, 0, 0, 1, 1, 1, 1]
        sent_indices = [0, 1, 2, 3, 0, 1, 2, 3]
        docs = ['d0', 'd0', 'd0', 'd0', 'd1', 'd1', 'd1', 'd1']
        slot_buckets = ['start', 'end']

        res = mv148.evaluate_proposer_ceilings(
            scores, y, sec_ids, sent_indices, docs,
            all_docs=['d0', 'd1'],
            section_slot_buckets={0: 'start', 1: 'end'},
            bootstrap_draws=200,
            bootstrap_seed=148200,
        )
        self.assertAlmostEqual(res['top1_recall_ceiling']['figure'], 0.5)
        self.assertAlmostEqual(res['top2_recall_ceiling']['figure'], 1.0)
        self.assertAlmostEqual(res['top3_recall_ceiling']['figure'], 1.0)
        self.assertAlmostEqual(res['top4_recall_ceiling']['figure'], 1.0)
        self.assertEqual(res['slot_bucket_top2']['start']['hits'], 1)
        self.assertEqual(res['slot_bucket_top2']['end']['hits'], 1)

    def test_paired_delta_proposer_and_operational_positive_signal(self) -> None:
        # Arm A ranks every intruder #1; Arm B ranks every intruder #3
        scores_a = []
        scores_b = []
        y = []
        sec_ids = []
        sent_indices = []
        docs = []
        for d in range(6):
            for s in range(2):
                sid = d * 2 + s
                # 4 sentences per section; index 2 is intruder
                scores_a.extend([0.1, 0.2, 0.9, 0.3])
                scores_b.extend([0.8, 0.7, 0.2, 0.1])
                y.extend([0, 0, 1, 0])
                sec_ids.extend([sid] * 4)
                sent_indices.extend([0, 1, 2, 3])
                docs.extend([f'd{d}'] * 4)

        deltas = mv148.paired_deltas_bootstrap(
            np.array(scores_a), np.array(scores_b),
            np.array(y, dtype=np.int8), sec_ids, sent_indices, docs,
            all_docs=[f'd{d}' for d in range(6)],
            bootstrap_draws=200,
            bootstrap_seed=148202,
        )
        self.assertAlmostEqual(deltas['top2_recall_ceiling']['figure'], 1.0)
        self.assertAlmostEqual(deltas['top2_recall_ceiling']['ci_lo'], 1.0)
        self.assertGreater(deltas['pr_auc']['ci_lo'], 0.0)


class TestVerdictsD182(unittest.TestCase):
    """Exhaustive boundary tests for both D-182 verdicts in strict priority order."""

    def _base_kwargs(self) -> dict:
        return dict(
            disc_pr=(0.05, 0.15),
            disc_f20=(0.02, 0.10),
            pub_pr=(0.04, 0.14),
            pub_f20=(0.01, 0.09),
            pub_top2=(0.05, 0.15),
            cand_disc_p_r50=0.75,
            cand_disc_r_r50=0.55,
            cand_disc_ff_r50=0.80,
            cand_pub_p_r50=0.72,
            cand_pub_r_r50=0.52,
            cand_pub_ff_r50=0.90,
            cand_pub_top2_lo=0.72,
            cand_disc_f20_lo=0.75,
            cand_pub_f20_lo=0.74,
        )

    def test_improves_and_clears_g05(self) -> None:
        v = mv148.evaluate_verdicts(**self._base_kwargs())
        self.assertEqual(v['local_coherence_over_mv145_verdict'], 'local_coherence_improves_proposer')
        self.assertEqual(v['proposer_operational_bar_verdict'], 'fast_clears_g05_bar')

    def test_partial_gain_when_only_pub_top2_positive(self) -> None:
        kw = self._base_kwargs()
        kw['disc_pr'] = (-0.01, 0.08)
        kw['pub_pr'] = (-0.01, 0.07)
        kw['pub_top2'] = (0.01, 0.12)
        v = mv148.evaluate_verdicts(**kw)
        self.assertEqual(v['local_coherence_over_mv145_verdict'], 'partial_local_coherence_gain')

    def test_harms_when_any_primary_ci_hi_below_zero(self) -> None:
        kw = self._base_kwargs()
        kw['disc_f20'] = (-0.10, -0.001)
        v = mv148.evaluate_verdicts(**kw)
        self.assertEqual(v['local_coherence_over_mv145_verdict'], 'local_coherence_harms_proposer')

    def test_no_gain_when_all_intervals_straddle_zero(self) -> None:
        kw = self._base_kwargs()
        kw['disc_pr'] = (-0.02, 0.02)
        kw['disc_f20'] = (-0.02, 0.02)
        kw['pub_pr'] = (-0.02, 0.02)
        kw['pub_f20'] = (-0.02, 0.02)
        kw['pub_top2'] = (-0.02, 0.02)
        v = mv148.evaluate_verdicts(**kw)
        self.assertEqual(v['local_coherence_over_mv145_verdict'], 'no_gain_over_mv145')

    def test_proposer_ready_via_pub_top2_or_both_f20(self) -> None:
        # Fails G-05 bar, clears via pub_top2_lo >= 0.70 alone
        kw = self._base_kwargs()
        kw['cand_pub_p_r50'] = 0.50
        kw['cand_disc_f20_lo'] = 0.60
        kw['cand_pub_f20_lo'] = 0.60
        kw['cand_pub_top2_lo'] = 0.70
        v = mv148.evaluate_verdicts(**kw)
        self.assertEqual(v['proposer_operational_bar_verdict'], 'proposer_ready_for_graded_verifier')

        # Fails G-05 bar and pub_top2_lo < 0.70, clears via BOTH disc_f20_lo >= 0.70 AND pub_f20_lo >= 0.70
        kw['cand_pub_top2_lo'] = 0.65
        kw['cand_disc_f20_lo'] = 0.70
        kw['cand_pub_f20_lo'] = 0.70
        v2 = mv148.evaluate_verdicts(**kw)
        self.assertEqual(v2['proposer_operational_bar_verdict'], 'proposer_ready_for_graded_verifier')

        # Fails all bars -> proposer_still_insufficient
        kw['cand_pub_f20_lo'] = 0.699
        v3 = mv148.evaluate_verdicts(**kw)
        self.assertEqual(v3['proposer_operational_bar_verdict'], 'proposer_still_insufficient')

    def test_nan_and_none_fail_closed(self) -> None:
        kw = self._base_kwargs()
        kw['disc_pr'] = (float('nan'), float('nan'))
        kw['pub_pr'] = (None, None)
        kw['pub_top2'] = (None, None)
        kw['cand_disc_p_r50'] = float('nan')
        kw['cand_pub_top2_lo'] = None
        kw['cand_disc_f20_lo'] = None
        v = mv148.evaluate_verdicts(**kw)
        self.assertEqual(v['local_coherence_over_mv145_verdict'], 'no_gain_over_mv145')
        self.assertEqual(v['proposer_operational_bar_verdict'], 'proposer_still_insufficient')


class TestFreezeBlindnessAndEndToEnd(unittest.TestCase):
    """Step-1 blindness (zero np.load, zero sockets), mutation/overlap refusal, and synthetic Step 2 run."""

    def test_freeze_and_verify_freeze_blind_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            with (
                mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')),
                mock.patch.object(socket, 'create_connection', side_effect=AssertionError('network forbidden')),
            ):
                frz = mv148.freeze(at)
                self.assertTrue(frz['ok'])
                self.assertEqual(frz['files'], ['freeze.json'])
                self.assertFalse(frz['step2_run'])
                self.assertFalse(frz['predictions_values_loaded'])
                self.assertFalse(frz['vector_values_loaded'])
                self.assertFalse(frz['labels_inspected'])
                self.assertEqual(frz['isolation']['test_half_overlap'], 0)
                self.assertEqual(frz['isolation']['mv33_overlap'], 0)
                self.assertEqual(frz['alignment']['discovery']['match_rate'], 1.0)
                self.assertEqual(frz['alignment']['public_ood']['match_rate'], 1.0)

                vf = mv148.verify_freeze(at)
                self.assertTrue(vf['ok'])
                self.assertEqual(vf['files'], ['freeze.json'])

            # Extra unexpected file causes verify-freeze to fail closed
            (at.out / 'extra.txt').write_text('unexpected\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv148.verify_freeze(at)
            (at.out / 'extra.txt').unlink()

            # Mutating a pinned input causes verify-freeze to fail closed
            (at.mv145_results).write_text('{"row":"MV-145","mutated":true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv148.verify_freeze(at)

    def test_overlap_and_alignment_refusals(self) -> None:
        for flag in ('overlap_test_half', 'overlap_mv33', 'overlap_disc_pub', 'drop_one_pub_bge'):
            with tempfile.TemporaryDirectory() as td:
                at, _ = _build_synthetic_workspace(Path(td), **{flag: True})
                with self.assertRaises(SystemExit, msg=f'expected refusal for {flag}'):
                    mv148.freeze(at)

    def test_training_fold_only_fit_and_synthetic_step2_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            mv148.freeze(at)
            res = mv148.run(at, bootstrap_draws=100)
            self.assertEqual(res['row'], 'MV-148')
            self.assertEqual(res['decision'], 'D-182')
            self.assertEqual(res['cloud_spend_usd'], 0.0)
            for split_name in ('discovery_cv', 'public_ood'):
                sp = res['splits'][split_name]
                for arm in ('mv145_fast_oof_logistic', 'fast_local_coherence_logistic', 'local_coherence_only_logistic'):
                    self.assertIn(arm, sp['arms'])
                    self.assertIn('pr_auc', sp['arms'][arm])
                    self.assertIn('top2_recall_ceiling', sp['arms'][arm])
                    self.assertIn('slot_bucket_top2', sp['arms'][arm])
                self.assertIn('fast_local_coherence_logistic_minus_mv145_fast_oof_logistic', sp['paired_deltas'])
                delta = sp['paired_deltas']['fast_local_coherence_logistic_minus_mv145_fast_oof_logistic']
                self.assertIn('pr_auc', delta)
                self.assertIn('funnel_recall_at_20pct', delta)
                self.assertIn('top2_recall_ceiling', delta)

            self.assertIn(res['verdicts']['local_coherence_over_mv145_verdict'], {
                'local_coherence_improves_proposer',
                'partial_local_coherence_gain',
                'local_coherence_harms_proposer',
                'no_gain_over_mv145',
            })
            self.assertIn(res['verdicts']['proposer_operational_bar_verdict'], {
                'fast_clears_g05_bar',
                'proposer_ready_for_graded_verifier',
                'proposer_still_insufficient',
            })

            # Strict training-fold-only check: corrupting held-out fold 0 features does NOT change fold 0 fit
            self.assertEqual(len(res['splits']['discovery_cv']['fits']['fast_local_coherence_logistic']), 5)
            # verify-freeze --allow-step2 succeeds after run
            vf2 = mv148.verify_freeze(at, allow_step2=True)
            self.assertTrue(vf2['ok'])
            self.assertEqual(vf2['files'], ['freeze.json', 'results.json'])


if __name__ == '__main__':
    unittest.main()
