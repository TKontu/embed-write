"""Tests for MV-82: D-112 zero-shot external validation on audited MV-78 (Step 1 freeze + Step 2 score/evaluate)."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import d112_mark_threshold_calibration as d112cal
from experiments import d112_mv78_external_eval as ev
from experiments import move_tagger_multi as mtm

ROLES = [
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
MARKS = list(d112cal.D112_V3_MARKS)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return mtm._sha256_file(path)


def _write_json(path: Path, obj: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')
    return path


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    return path


def _make_config(seeds: list[int], rseeds: list[int]) -> dict:
    active = ['role', *MARKS]
    return {
        'encoder': {
            'kind': 'tiny',
            'precision': 'fp32',
            'vocab_size': 64,
            'hidden_size': 8,
            'num_layers': 1,
            'num_heads': 2,
        },
        'input': {
            'max_tokens': 256,
            'include_heading_and_para_marks': False,
        },
        'heads': {
            'active': active,
            'skip_marks': [],
            'loss_weights': {'role': 1.0, **{m: 1.0 / len(MARKS) for m in MARKS}},
        },
        'top_up_in_train': False,
        'arms': ['shared', 'only:role'],
        'training': {
            'learning_rate': 1e-4,
            'epochs': 2,
            'warmup_share': 0.1,
            'sections_per_update': 1,
            'weight_decay': 0.01,
            'betas': [0.9, 0.999],
            'epsilon': 1e-8,
            'clip_grad_norm': 1.0,
            'dropout': 0.1,
            'seeds': seeds,
            'replacement_seeds': rseeds,
        },
        'stall': {
            h: {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': len(rseeds)}
            for h in active
        },
        'evaluation': {
            'role_other_is_miss': False,
            'bars': {h: 0.60 for h in active},
            'margins': {h: 0.02 for h in active},
            'min_train_floor': 0.70,
            'bootstrap_draws': 20,
            'bootstrap_seed': 100,
        },
    }


def _make_upstream_fixture(root: Path, *, replace_seed_in_mv76_fold1: bool = True) -> dict:
    """Create a complete synthetic 5-fold mv75/mv76/mv78/mv79/mv33 workspace on disk."""
    # 5 folds, 2 docs per fold (10 docs total in mv75/mv76; 9 of them in mv78: {0:2,1:2,2:2,3:1,4:2})
    doc_folds = {
        'doc_f0_a': 0, 'doc_f0_b': 0,
        'doc_f1_a': 1, 'doc_f1_b': 1,
        'doc_f2_a': 2, 'doc_f2_b': 2,
        'doc_f3_a': 3, 'doc_f3_b': 3,
        'doc_f4_a': 4, 'doc_f4_b': 4,
    }
    mv78_docs = [
        'doc_f0_a', 'doc_f0_b',
        'doc_f1_a', 'doc_f1_b',
        'doc_f2_a', 'doc_f2_b',
        'doc_f3_a',
        'doc_f4_a', 'doc_f4_b',
    ]

    # Build mv75/mv76 shared training sections & table (sentences 0..1 of sec_train)
    train_sections = []
    train_table = []
    for idx, (doc, fold) in enumerate(doc_folds.items()):
        train_sections.append({
            'doc': doc,
            'section': 'sec_train',
            'area': f'area_{fold % 4}',
            'heading': f'Train Heading {idx}',
            'use': 'main',
            'paragraphs': [{'text': 'alpha beta. gamma delta.', 'frame': ['alpha beta.', 'gamma delta.']}],
        })
        for s_i in range(2):
            role = ROLES[(idx + s_i) % (len(ROLES) - 1)]
            train_table.append({
                'doc': doc,
                'section': 'sec_train',
                'sentence': s_i,
                'area': f'area_{fold % 4}',
                'use': 'main',
                'counts': True,
                'top_up': [],
                'fold': fold,
                'role': {'A': role, 'B': role, 'soft': {role: 1.0}},
                'marks': {
                    m: {
                        'A': 'yes' if (idx + s_i + m_i) % 3 == 0 else 'no',
                        'B': 'yes' if (idx + s_i + m_i) % 3 == 0 else 'no',
                        'soft': 1.0 if (idx + s_i + m_i) % 3 == 0 else 0.0,
                    }
                    for m_i, m in enumerate(MARKS)
                },
            })

    report_compat = {'roles': ROLES, 'marks': MARKS}

    def _build_run(run_dir: Path, seeds: list[int], rseeds: list[int], *, replace_fold1: bool, base_kappa: float):
        run_dir.mkdir(parents=True, exist_ok=True)
        sec_path = _write_jsonl(run_dir / 'sections_compat.jsonl', train_sections)
        tbl_path = _write_jsonl(run_dir / 'table_compat.jsonl', train_table)
        rep_path = _write_json(run_dir / 'report_compat.json', report_compat)
        cfg_path = _write_json(run_dir / 'config.json', _make_config(seeds, rseeds))
        built = mtm.build_plan({
            'table': tbl_path,
            'sections': sec_path,
            'report': rep_path,
            'config': cfg_path,
        })
        # Simulate archived plan with an older move_tagger_multi.py code_sha256
        snap = json.loads(json.dumps(built.snapshot))
        snap['code_sha256']['move_tagger_multi.py'] = 'a' * 64
        plan_path = _write_json(run_dir / 'plan.json', snap)
        plan_sha = _sha256_file(plan_path)

        selected_models = {
            f'{arm}__{h}': {}
            for arm in ('shared', 'only:role')
            for h in (['role', *MARKS] if arm == 'shared' else ['role'])
        }
        for f in range(5):
            fdir = run_dir / f'fold-{f}'
            fdir.mkdir(parents=True, exist_ok=True)
            for arm in ('shared', 'only:role'):
                chosen_seeds = list(seeds)
                if replace_fold1 and arm == 'shared' and f == 1:
                    chosen_seeds = [seeds[0], seeds[1], rseeds[0]]
                recs = []
                for s in chosen_seeds:
                    stem = mtm._model_stem(arm, s)
                    wpath = fdir / f'{stem}.safetensors'
                    wbytes = f'FAKE_WEIGHTS:{run_dir.name}:{arm}:f{f}:s{s}'.encode('utf-8')
                    wpath.write_bytes(wbytes)
                    wsha = _sha256_bytes(wbytes)
                    meta = {
                        'plan_sha256': plan_sha,
                        'arm': arm,
                        'fold': f,
                        'seed': s,
                        'active_heads': ['role', *MARKS] if arm == 'shared' else ['role'],
                        'finite': True,
                        'weights_sha256': wsha,
                    }
                    _write_json(fdir / f'{stem}.json', meta)
                    recs.append({'seed': s, 'stem': stem, 'weights_sha256': wsha})
                for h in (['role', *MARKS] if arm == 'shared' else ['role']):
                    selected_models[f'{arm}__{h}'][str(f)] = list(recs)

        _write_json(run_dir / 'predictions.json', {
            'plan_sha256': plan_sha,
            'predictions_sha256': 'b' * 64,
            'complete': True,
            'short': [],
            'nonfinite': [],
            'selected_models': selected_models,
        })
        heads_res = {}
        for h_i, h in enumerate(['role', *MARKS]):
            arms_res = {
                'shared': {'figure': round(base_kappa + 0.01 * (h_i % 3), 4), 'interval': [0.55, 0.75]},
            }
            interference = {}
            if h == 'role':
                arms_res['only:role'] = {'figure': round(base_kappa - 0.01, 4), 'interval': [0.54, 0.74]}
                interference['D'] = {'figure': 0.01, 'interval': [-0.02, 0.04]}
            heads_res[h] = {'arms': arms_res, 'interference': interference}
        _write_json(run_dir / 'results.json', {
            'row': 'MV-58',
            'plan_sha256': plan_sha,
            'complete': True,
            'heads': heads_res,
        })

    mv75_dir = root / 'mv75-r313'
    mv76_dir = root / 'mv76-r313'
    _build_run(mv75_dir, [75001, 75002, 75003], [75004, 75005, 75006], replace_fold1=False, base_kappa=0.64)
    _build_run(
        mv76_dir, [76001, 76002, 76003], [76004, 76005, 76006],
        replace_fold1=replace_seed_in_mv76_fold1, base_kappa=0.69,
    )

    # Build mv78 sections (including duplicate section line + non-eval context sentence 0!) and table
    mv78_dir = root / 'mv78-r313'
    mv78_sections = []
    mv78_table = []
    fold_doc_counts = {str(f): set() for f in range(5)}
    fold_sent_counts = {str(f): 0 for f in range(5)}
    for d_i, doc in enumerate(mv78_docs):
        f = doc_folds[doc]
        area = f'area_{f % 4}'
        # 4 sentences in sec_ext: sentence 0 is a NON-EVAL context sentence, sentences 1..3 are eval rows!
        sec_obj = {
            'doc': doc,
            'section': 'sec_ext',
            'area': area,
            'heading': f'Ext Heading {d_i}',
            'use': 'main',
            'stretch': f'st_{d_i}_0',
            'paragraphs': [
                {'text': 'ctx zero. eval one.', 'frame': ['ctx zero.', 'eval one.']},
                {'text': 'eval two. eval three.', 'frame': ['eval two.', 'eval three.']},
            ],
        }
        mv78_sections.append(sec_obj)
        if d_i == 0:
            # Duplicate (doc, section) with different stretch id (must deduplicate cleanly!)
            sec_dup = dict(sec_obj, stretch='st_0_1')
            mv78_sections.append(sec_dup)

        fold_doc_counts[str(f)].add(doc)
        for s_i in (1, 2, 3):
            fold_sent_counts[str(f)] += 1
            # Make sentence 3 of doc 0 have disagreed role and None mark for hedged to test filtering
            if d_i == 0 and s_i == 3:
                role_cell = {'A': ROLES[0], 'B': ROLES[1], 'soft': None}
            else:
                rname = ROLES[(d_i + s_i) % (len(ROLES) - 1)]
                role_cell = {'A': rname, 'B': rname, 'soft': {rname: 1.0}}
            marks_cell = {}
            for m_i, m in enumerate(MARKS):
                if d_i == 0 and s_i == 3 and m == 'hedged':
                    marks_cell[m] = {'A': None, 'B': 'no', 'soft': None}
                else:
                    ans = 'yes' if (d_i + s_i + m_i) % 2 == 0 else 'no'
                    marks_cell[m] = {'A': ans, 'B': ans, 'soft': 1.0 if ans == 'yes' else 0.0}
            mv78_table.append({
                'doc': doc,
                'section': 'sec_ext',
                'sentence': s_i,
                'area': area,
                'role': role_cell,
                'marks': marks_cell,
            })

    _write_jsonl(mv78_dir / 'sections.jsonl', mv78_sections)
    _write_jsonl(mv78_dir / 'run' / 'table.jsonl', mv78_table)
    mv75_folds_summary = {
        str(f): {
            'documents': len(fold_doc_counts[str(f)]),
            'stretches': len(fold_doc_counts[str(f)]),
            'sentences': fold_sent_counts[str(f)],
        }
        for f in range(5)
    }
    _write_json(mv78_dir / 'freeze.json', {
        'row': 'MV-78',
        'mv75_folds': mv75_folds_summary,
        'population': {
            'main': {
                'documents': len(mv78_docs),
                'areas': 4,
                'sections': len(mv78_docs),
                'stretches': len(mv78_sections),
                'sentences': len(mv78_table),
            },
        },
        'slice': {
            'exclusions': {
                'mv33_docs_overlap': 0,
                'test_half_docs_overlap': 0,
                'sentence_keys_overlap': 0,
            },
        },
    })
    _write_json(mv78_dir / 'run' / 'report.json', {
        'row': 'MV-78',
        'overall_role_kappa': {'kappa': 0.6525, 'kappa_ci_95': [0.58, 0.69], 'n_both': len(mv78_table)},
        'mean_mark_kappa': 0.6502,
        'marks': [
            {'number': i + 1, 'name': m, 'kappa': 0.65, 'kappa_ci_95': [0.55, 0.75]}
            for i, m in enumerate(MARKS)
        ],
    })

    # Build mv79 freeze & calibration_results
    mv79_dir = root / 'mv79-r313'
    _write_json(mv79_dir / 'freeze.json', {'row': 'MV-79', 'gate': 'd112_mark_threshold_calibration'})
    _write_json(mv79_dir / 'calibration_results.json', {
        'row': 'MV-79',
        'runs': {
            run_name: {
                'marks': {
                    m: {
                        'fold_thresholds': {
                            'values': [0.30, 0.35, 0.30, 0.35, 0.30] if m == 'boosted' else [0.40, 0.40, 0.40, 0.40, 0.40],
                            'mean': 0.32 if m == 'boosted' else 0.40,
                        },
                    }
                    for m in MARKS
                },
            }
            for run_name in ('mv75', 'mv76')
        },
    })

    # Build mv33 dir with disjoint docs
    mv33_dir = root / 'mv33-r313'
    _write_json(mv33_dir / 'freeze.json', {
        'row': 'MV-33',
        'sections': [{'key': ['mv33_only_doc_1', 's1']}, {'key': ['mv33_only_doc_2', 's1']}],
    })

    return {
        'mv75_dir': mv75_dir,
        'mv76_dir': mv76_dir,
        'mv78_dir': mv78_dir,
        'mv79_dir': mv79_dir,
        'mv33_dir': mv33_dir,
        'out_dir': root / 'mv82-r313',
        'record_path': root / 'prereg.json',
        'doc_folds': doc_folds,
        'mv78_table': mv78_table,
    }


class TestLoadArchivedPlan(unittest.TestCase):
    def test_accepts_prior_code_sha256_and_refuses_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _make_upstream_fixture(Path(tmp))
            mv75_dir = fx['mv75_dir']

            # Accepts simulated prior move_tagger_multi.py code_sha256 ('a' * 64)
            plan, digest = ev._load_archived_plan(mv75_dir, 'mv75')
            self.assertEqual(plan.folds, 5)
            self.assertEqual(digest, _sha256_file(mv75_dir / 'plan.json'))

            # Refuses files_sha256 tampering (modify file on disk)
            orig_cfg = (mv75_dir / 'config.json').read_text(encoding='utf-8')
            (mv75_dir / 'config.json').write_text(orig_cfg + ' ', encoding='utf-8')
            with self.assertRaises(SystemExit):
                ev._load_archived_plan(mv75_dir, 'mv75')
            (mv75_dir / 'config.json').write_text(orig_cfg, encoding='utf-8')

            # Refuses snapshot tampering on non-code_sha256 key
            plan_path = mv75_dir / 'plan.json'
            orig_plan = json.loads(plan_path.read_text(encoding='utf-8'))
            bad_snap = json.loads(json.dumps(orig_plan))
            bad_snap['counts']['documents'] = 999
            _write_json(plan_path, bad_snap)
            with self.assertRaises(SystemExit):
                ev._load_archived_plan(mv75_dir, 'mv75')

            # Refuses malformed code_sha256 structures
            for bad_code in ({}, 'not-a-dict', {'move_tagger_multi.py': 'short'}, {'move_tagger_multi.py': 'z' * 64}):
                bad_snap = json.loads(json.dumps(orig_plan))
                bad_snap['code_sha256'] = bad_code
                _write_json(plan_path, bad_snap)
                with self.assertRaises(SystemExit):
                    ev._load_archived_plan(mv75_dir, 'mv75')


class TestOverlapAndFoldConsistency(unittest.TestCase):
    def test_refuses_sentence_overlap_mv33_overlap_and_fold_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _make_upstream_fixture(Path(tmp))

            # Clean fixture verifies
            res = ev.verify_inputs(
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv79_dir=fx['mv79_dir'],
                mv33_dir=fx['mv33_dir'],
                expected_sha256=None,
            )
            self.assertEqual(res['sentence_key_overlap_mv75'], 0)
            self.assertEqual(res['sentence_key_overlap_mv76'], 0)
            self.assertEqual(res['mv33_docs_overlap'], 0)

            # 1) Sentence-key overlap with mv75 -> refused
            tbl_path = fx['mv78_dir'] / 'run' / 'table.jsonl'
            orig_tbl = tbl_path.read_text(encoding='utf-8')
            rows = [json.loads(l) for l in orig_tbl.splitlines() if l.strip()]
            overlap_row = dict(rows[0], section='sec_train', sentence=0)
            _write_jsonl(tbl_path, [overlap_row, *rows[1:]])
            with self.assertRaises(SystemExit):
                ev.verify_inputs(
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv79_dir=fx['mv79_dir'],
                    mv33_dir=fx['mv33_dir'],
                    expected_sha256=None,
                )
            tbl_path.write_text(orig_tbl, encoding='utf-8')

            # 2) MV-33 doc overlap -> refused
            mv33_frz = fx['mv33_dir'] / 'freeze.json'
            orig_mv33 = mv33_frz.read_text(encoding='utf-8')
            _write_json(mv33_frz, {'sections': [{'key': ['doc_f0_a', 's1']}]})
            with self.assertRaises(SystemExit):
                ev.verify_inputs(
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv79_dir=fx['mv79_dir'],
                    mv33_dir=fx['mv33_dir'],
                    expected_sha256=None,
                )
            mv33_frz.write_text(orig_mv33, encoding='utf-8')

            # 3) Fold summary mismatch in mv78 freeze.json -> refused
            frz78_path = fx['mv78_dir'] / 'freeze.json'
            orig_frz78 = json.loads(frz78_path.read_text(encoding='utf-8'))
            bad_frz78 = json.loads(json.dumps(orig_frz78))
            bad_frz78['mv75_folds']['0']['documents'] = 99
            _write_json(frz78_path, bad_frz78)
            with self.assertRaises(SystemExit):
                ev.verify_inputs(
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv79_dir=fx['mv79_dir'],
                    mv33_dir=fx['mv33_dir'],
                    expected_sha256=None,
                )


class TestZeroCheckpointLoadAndEndToEnd(unittest.TestCase):
    def test_freeze_never_loads_checkpoints_and_writes_strictly_3_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _make_upstream_fixture(Path(tmp))

            def _forbid(*args, **kwargs):
                raise AssertionError('checkpoint loading is forbidden in Step 1 freeze/verify_freeze')

            fake_st_torch = types.SimpleNamespace(load_file=_forbid)
            fake_torch = types.SimpleNamespace(load=_forbid)
            patches = []
            if 'torch' in sys.modules:
                patches.append(mock.patch('torch.load', side_effect=_forbid))
            else:
                patches.append(mock.patch.dict(sys.modules, {'torch': fake_torch}))
            if 'safetensors.torch' in sys.modules:
                patches.append(mock.patch('safetensors.torch.load_file', side_effect=_forbid))
            else:
                patches.append(mock.patch.dict(sys.modules, {'safetensors.torch': fake_st_torch}))

            with patches[0], patches[1]:
                res = ev.freeze(
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv79_dir=fx['mv79_dir'],
                    mv33_dir=fx['mv33_dir'],
                    out=fx['out_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                )
                vf = ev.verify_freeze(
                    out=fx['out_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv79_dir=fx['mv79_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                )

            self.assertTrue(vf['ok'])
            files = sorted(p.name for p in fx['out_dir'].iterdir())
            self.assertEqual(files, ['freeze.json', 'sections_compat.jsonl', 'table_compat.jsonl'])
            frz = json.loads((fx['out_dir'] / 'freeze.json').read_text(encoding='utf-8'))
            self.assertFalse(frz['gpu_inference_run'])
            self.assertFalse(frz['checkpoints_loaded'])
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            # Replaced seed in mv76 shared fold 1 must be recorded
            f1_stems = [c['stem'] for c in frz['selected_checkpoints']['mv76']['shared']['1']]
            self.assertEqual(f1_stems, ['shared-s76001', 'shared-s76002', 'shared-s76004'])
            self.assertEqual(res['checkpoints_pinned'], 60)

    def test_synthetic_end_to_end_score_and_evaluate(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = _make_upstream_fixture(Path(tmp))
            ev.freeze(
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv79_dir=fx['mv79_dir'],
                mv33_dir=fx['mv33_dir'],
                out=fx['out_dir'],
                record_path=fx['record_path'],
                expected_sha256=None,
            )

            routed_calls: list[tuple[str, str, set[int]]] = []
            # Build lookup of ground-truth per (doc, section, local_idx) so fake engine outputs deterministic probs
            truth_lookup = {
                (r['doc'], r['section'], r['sentence']): r
                for r in fx['mv78_table']
            }

            class FakeEngine:
                def __init__(self, run_name: str, plan_obj: mtm.Plan):
                    self.run_name = run_name
                    self.plan = plan_obj
                    self.device = 'cpu'
                    self.precision = '32-bit'
                    self.card = None

                def load(self, path: Path):
                    return {'run': self.run_name, 'path': str(path), 'fold_dir': path.parent.name}

                def probabilities(self, model, units):
                    routed_calls.append((model['run'], model['fold_dir'], {u['fold'] for u in units}))
                    # Strict fold-k-only routing invariant
                    for u in units:
                        assert model['fold_dir'] == f"fold-{u['fold']}", (model['fold_dir'], u['fold'])
                    out = {h: [] for h in self.plan.active_heads}
                    for u in units:
                        la, lb = u['local_span']
                        n_s = lb - la
                        role_probs = np.full((n_s, len(ROLES)), 0.01, dtype=np.float64)
                        mark_probs = {m: np.zeros((n_s, 2), dtype=np.float64) for m in MARKS}
                        for offset in range(n_s):
                            local_i = la + offset
                            row = truth_lookup.get((u['doc'], u['section'], local_i))
                            if row is None:
                                # Non-eval context sentence
                                role_probs[offset] = 1.0 / len(ROLES)
                                for m in MARKS:
                                    mark_probs[m][offset] = [0.5, 0.5]
                                continue
                            # Make mv76 slightly sharper than mv75; for boosted give p_yes=0.40 on positives
                            # so 0.50 misses them but MV-79 threshold (0.30/0.35) catches them!
                            r_idx = ROLES.index(row['role']['A'])
                            p_true = 0.90 if self.run_name == 'mv76' else 0.70
                            role_probs[offset] = (1.0 - p_true) / (len(ROLES) - 1)
                            role_probs[offset, r_idx] = p_true
                            for m in MARKS:
                                ans = row['marks'][m]['A']
                                if m == 'boosted':
                                    p_yes = 0.42 if ans == 'yes' else 0.10
                                else:
                                    p_yes = (0.85 if self.run_name == 'mv76' else 0.75) if ans == 'yes' else 0.15
                                mark_probs[m][offset] = [1.0 - p_yes, p_yes]
                        out['role'].append(role_probs)
                        for m in MARKS:
                            out[m].append(mark_probs[m])
                    return out

            def _factory(run_name, plan_obj, device):
                return FakeEngine(run_name, plan_obj)

            score_res = ev.score(
                out=fx['out_dir'],
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv79_dir=fx['mv79_dir'],
                mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'],
                expected_sha256=None,
                engine_factory=_factory,
            )
            self.assertTrue(score_res['complete'])
            self.assertEqual(len(routed_calls), 60)
            self.assertEqual(score_res['n_eval_sentences'], len(fx['mv78_table']))
            self.assertGreater(score_res['n_total_section_sentences'], score_res['n_eval_sentences'])

            eval_res = ev.evaluate(
                out=fx['out_dir'],
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv79_dir=fx['mv79_dir'],
                mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'],
                expected_sha256=None,
                bootstrap_draws=50,
            )
            self.assertTrue(eval_res['complete'])
            # Disagreed role (1 row) and None hedged (1 row) must be excluded from those heads
            self.assertEqual(eval_res['mv76_external']['heads']['role']['arms']['shared']['sentences'], len(fx['mv78_table']) - 1)
            self.assertEqual(eval_res['mv76_external']['heads']['hedged']['arms']['shared']['sentences'], len(fx['mv78_table']) - 1)
            self.assertEqual(eval_res['mv76_external']['heads']['quantified']['arms']['shared']['sentences'], len(fx['mv78_table']))
            # Boosted at 0.50 gets 0.0 kappa (p_yes=0.42 < 0.50), while MV-79 threshold (0.30/0.35) gets 1.0!
            b_res = eval_res['mv79_threshold_transfer']['mv76']['marks']['boosted']
            self.assertAlmostEqual(b_res['kappa_050']['figure'], 0.0, places=6)
            self.assertAlmostEqual(b_res['kappa_mv79']['figure'], 1.0, places=6)
            self.assertAlmostEqual(b_res['delta_mv79_vs_050']['figure'], 1.0, places=6)
            self.assertIn('pr_auc', b_res['threshold_free'])
            self.assertIn('roc_auc', b_res['threshold_free'])
            self.assertIn('brier', b_res['threshold_free'])
            self.assertIn('ece_10', b_res['threshold_free'])
            # Check all top-level result sections and verdicts exist
            self.assertIn('mv76_vs_mv75_external', eval_res)
            self.assertIn('only:role__role', eval_res['mv76_vs_mv75_external'])
            self.assertIn('verdicts', eval_res)


class TestEvaluateVerdicts(unittest.TestCase):
    def _passing_marks(self, val: float) -> dict[str, float]:
        return {m: val for m in ev.PASSING_MARKS}

    def _transfer_cis(self, lo: float, hi: float) -> dict[str, tuple[float, float]]:
        return {m: (lo, hi) for m in ev.PASSING_MARKS}

    def test_external_generalization_all_branches(self):
        # 1) holds_externally
        v = ev.evaluate_verdicts(
            mv76_shared_role=0.65,
            mv76_internal_role=0.69,
            mv76_mark_050=self._passing_marks(0.65),
            scaling_role_ci=(0.01, 0.08),
            mv75_transfer_ci=self._transfer_cis(-0.01, 0.02),
            mv76_transfer_ci=self._transfer_cis(-0.01, 0.02),
        )
        self.assertEqual(v['external_generalization'], 'holds_externally')

        # 2) partial_external_generalization (drop > 0.05 fails holds, but role >= 0.55)
        v2 = ev.evaluate_verdicts(
            mv76_shared_role=0.62,
            mv76_internal_role=0.69,
            mv76_mark_050=self._passing_marks(0.65),
            scaling_role_ci=(-0.01, 0.05),
            mv75_transfer_ci=self._transfer_cis(-0.01, 0.02),
            mv76_transfer_ci=self._transfer_cis(-0.01, 0.02),
        )
        self.assertEqual(v2['external_generalization'], 'partial_external_generalization')

        # 3) partial_external_generalization (role < 0.55, but >= 4 passing marks >= 0.60)
        marks4 = {m: (0.62 if i < 4 else 0.50) for i, m in enumerate(ev.PASSING_MARKS)}
        v3 = ev.evaluate_verdicts(
            mv76_shared_role=0.50,
            mv76_internal_role=0.69,
            mv76_mark_050=marks4,
            scaling_role_ci=(-0.01, 0.05),
            mv75_transfer_ci=self._transfer_cis(-0.01, 0.02),
            mv76_transfer_ci=self._transfer_cis(-0.01, 0.02),
        )
        self.assertEqual(v3['external_generalization'], 'partial_external_generalization')

        # 4) degrades_externally (role < 0.55 and < 4 passing marks >= 0.60)
        marks3 = {m: (0.62 if i < 3 else 0.50) for i, m in enumerate(ev.PASSING_MARKS)}
        v4 = ev.evaluate_verdicts(
            mv76_shared_role=0.54,
            mv76_internal_role=0.69,
            mv76_mark_050=marks3,
            scaling_role_ci=(-0.08, -0.01),
            mv75_transfer_ci=self._transfer_cis(-0.01, 0.02),
            mv76_transfer_ci=self._transfer_cis(-0.01, 0.02),
        )
        self.assertEqual(v4['external_generalization'], 'degrades_externally')

    def test_external_backbone_scaling_all_branches(self):
        base_kwargs = dict(
            mv76_shared_role=0.65,
            mv76_internal_role=0.69,
            mv76_mark_050=self._passing_marks(0.65),
            mv75_transfer_ci=self._transfer_cis(-0.01, 0.02),
            mv76_transfer_ci=self._transfer_cis(-0.01, 0.02),
        )
        self.assertEqual(
            ev.evaluate_verdicts(**base_kwargs, scaling_role_ci=(0.001, 0.05))['external_backbone_scaling'],
            'large_beats_base_externally',
        )
        self.assertEqual(
            ev.evaluate_verdicts(**base_kwargs, scaling_role_ci=(0.0, 0.05))['external_backbone_scaling'],
            'large_neutral_externally',
        )
        self.assertEqual(
            ev.evaluate_verdicts(**base_kwargs, scaling_role_ci=(-0.05, 0.0))['external_backbone_scaling'],
            'large_neutral_externally',
        )
        self.assertEqual(
            ev.evaluate_verdicts(**base_kwargs, scaling_role_ci=(-0.05, -0.001))['external_backbone_scaling'],
            'base_beats_large_externally',
        )

    def test_mv79_threshold_transfer_all_branches(self):
        base_kwargs = dict(
            mv76_shared_role=0.65,
            mv76_internal_role=0.69,
            mv76_mark_050=self._passing_marks(0.65),
            scaling_role_ci=(-0.01, 0.02),
        )
        gain_ci = self._transfer_cis(-0.01, 0.02)
        gain_ci['hedged'] = (0.005, 0.05)
        neutral_ci = self._transfer_cis(-0.01, 0.02)
        regress_ci = self._transfer_cis(-0.01, 0.02)
        regress_ci['cites_source'] = (-0.08, -0.021)

        v1 = ev.evaluate_verdicts(**base_kwargs, mv75_transfer_ci=gain_ci, mv76_transfer_ci=neutral_ci)
        self.assertEqual(v1['mv79_threshold_transfer']['mv75'], 'thresholds_transfer_safely_with_gain')
        self.assertEqual(v1['mv79_threshold_transfer']['mv76'], 'thresholds_transfer_safely_neutral')

        v2 = ev.evaluate_verdicts(**base_kwargs, mv75_transfer_ci=regress_ci, mv76_transfer_ci=gain_ci)
        self.assertEqual(v2['mv79_threshold_transfer']['mv75'], 'thresholds_regressed_keep_050')
        self.assertEqual(v2['mv79_threshold_transfer']['mv76'], 'thresholds_transfer_safely_with_gain')


if __name__ == '__main__':
    unittest.main()
