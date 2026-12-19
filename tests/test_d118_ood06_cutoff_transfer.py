"""Tests for OOD-06 Step 1: one repetition cut-off frozen from MV-117 alone, to be applied
unchanged to OOD-04's stored public scores (synthetic fixtures only; no private or public
output file is read here).
"""
from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d118_ood06_cutoff_transfer as mod

REPO = Path(__file__).resolve().parent.parent
RUNBOOK = REPO / 'docs' / 'discovery' / 'd118-ood06-cutoff-transfer-r313.md'
# Copy of CLAIM_RE in /work/gpuqueue/gpuqueue/core.py (compared with the file when it is present).
CLAIM_RE_SOURCE = (
    r"^(?P<name>[a-z0-9._-]+)"
    r"(?:#(?P<dev>\d+))?"
    r"(?:=(?P<key>[A-Za-z0-9._:/@+-]+))?"
    r"(?::(?P<amt>\d+(?:\.\d+)?)(?P<unit>GB|gb|G)?)?$"
)
GQ_CORE = Path('/work/gpuqueue/gpuqueue/core.py')

GEN_ARMS = ('qwen4_35b', 'qwen38_27b')


def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _make_repo(root: Path) -> Path:
    """A throwaway repo root holding copies of the pinned code files and a synthetic MV-117 record."""
    repo = root / 'repo'
    for rel in mod.CODE_FILES:
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, dst)
    rec = repo / 'experiments' / 'preregistration' / 'd112_rd02_redundancy_vs_recap_discovery.json'
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps({
        'row': 'MV-117',
        'pair_build_spec': {'rd01_thresholds': [0.75, 0.8, 0.85, 0.9], 'rd01_primary_threshold': 0.85},
        'evaluation_spec': {'fast_arms': list(mod.ARMS)},
    }), encoding='utf-8')
    return repo


def _mv117_rows() -> list[tuple[str, float, float, float]]:
    """(pair key, nli, bge, factcg). NLI: positives 5..8, negatives 1, 2, 3 and 5.5 (a false alarm)."""
    rows = []
    nli_pos = [5.0, 6.0, 7.0, 8.0]
    for i, s in enumerate(nli_pos):
        rows.append((f'mv117_A_{i // 2 + 1:04d}::{GEN_ARMS[i % 2]}', s, 0.90 + 0.01 * i, 0.5 - i))
    nli_recap = [1.0, 2.0]
    for i, s in enumerate(nli_recap):
        rows.append((f'mv117_B_{i + 11:04d}::natural', s, 0.70 + 0.01 * i, 0.25 + i))
    nli_top = [3.0, 5.5]
    for i, s in enumerate(nli_top):
        rows.append((f'mv117_C_{i + 21:04d}::natural', s, 0.80 + 0.01 * i, -0.25 + i))
    return rows


def _make_mv117(root: Path, *, results: dict | None = None, rows=None) -> Path:
    d = root / 'mv117'
    d.mkdir(parents=True, exist_ok=True)
    rows = _mv117_rows() if rows is None else rows
    np.savez(
        d / 'fast_scores.npz',
        freeze_sha256=np.asarray('f' * 64),
        pair_keys=np.asarray([r[0] for r in rows], dtype=str),
        deberta_nli_bidir_min=np.asarray([r[1] for r in rows], dtype=np.float64),
        bge_cosine=np.asarray([r[2] for r in rows], dtype=np.float64),
        factcg_bidir_min=np.asarray([r[3] for r in rows], dtype=np.float64),
    )
    if results is None:
        results = {
            'row': 'MV-117',
            'rd01_ff_per_doc': {'sweep': {'0.85': {'threshold': 0.85}}},
            'arms': {a: {'recap_specificity': {'point': 0.9}} for a in mod.ARMS},
        }
    (d / 'results.json').write_text(json.dumps(results), encoding='utf-8')
    return d


def _ood04_items() -> tuple[list[dict], dict[str, str]]:
    """Synthetic public benchmark: 3 arXiv-like and 2 prose-like documents."""
    sd = {'s1': 'stem_arxiv', 's2': 'stem_arxiv', 's3': 'stem_arxiv',
          'g1': 'gutenberg_prose', 'g2': 'gutenberg_prose'}
    items: list[dict] = []
    seq = 0
    for doc in sd:
        for _ in range(2):
            seq += 1
            items.append({'item_id': f'ood04_A_{seq:04d}', 'doc': doc, 'super_domain': sd[doc],
                          'true_class': 'planted_repetition', 'label': 1,
                          'first_text': 'a public sentence', 'second_text': None})
    for doc in ('s1', 's2', 'g1'):
        for _ in range(2):
            seq += 1
            items.append({'item_id': f'ood04_B_{seq:04d}', 'doc': doc, 'super_domain': sd[doc],
                          'true_class': 'intentional_recap', 'label': 0,
                          'first_text': 'a public sentence', 'second_text': 'another one'})
    for doc in sd:
        for _ in range(2):
            seq += 1
            items.append({'item_id': f'ood04_C_{seq:04d}', 'doc': doc, 'super_domain': sd[doc],
                          'true_class': 'topical_overlap', 'label': 0,
                          'first_text': 'a public sentence', 'second_text': 'another one'})
    return items, sd


def _make_ood04(root: Path, *, garbage: bool = False, mutate=None) -> Path:
    d = root / 'ood04'
    d.mkdir(parents=True, exist_ok=True)
    if garbage:
        (d / 'fast_scores.npz').write_bytes(b'\x00\xffNOT_A_ZIP_FILE')
        (d / 'pairs_manifest.json').write_bytes(b'\x00\xffNOT_JSON{')
        return d
    items, sd = _ood04_items()
    keys, pids, dids, nli, bge, fcg = [], [], [], [], [], []
    rng = np.random.default_rng(7)
    for it in items:
        arms = GEN_ARMS if it['true_class'] == 'planted_repetition' else ('natural',)
        for arm in arms:
            keys.append(f"{it['item_id']}::{arm}")
            pids.append(it['item_id'])
            dids.append(it['doc'])
            base = 6.0 if it['label'] == 1 else 2.0
            nli.append(float(base + rng.normal(0.0, 2.0)))
            bge.append(float(np.clip(0.8 + 0.1 * it['label'] + rng.normal(0.0, 0.08), 0.0, 1.0)))
            fcg.append(float(rng.normal(0.0, 1.0)))
    manifest = {
        'row': 'OOD-04', 'freeze_sha256': 'e' * 64,
        'all_docs': list(sd), 'super_domain_of_doc': sd, 'items': items,
    }
    arrays = dict(
        freeze_sha256=np.asarray('e' * 64),
        pair_keys=np.asarray(keys, dtype=str), pair_ids=np.asarray(pids, dtype=str),
        doc_ids=np.asarray(dids, dtype=str),
        deberta_nli_bidir_min=np.asarray(nli), bge_cosine=np.asarray(bge), factcg_bidir_min=np.asarray(fcg),
    )
    if mutate is not None:
        mutate(manifest, arrays)
    np.savez(d / 'fast_scores.npz', **arrays)
    (d / 'pairs_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return d


def _population(items: list[dict], sd: dict[str, str]) -> dict:
    pop = {}
    for scope in ('all',) + tuple(mod.STRATA):
        docs = [d for d in sd if scope == 'all' or sd[d] == scope]
        row = {'docs': len(docs)}
        for cls in mod.CLASSES:
            mult = 2 if cls == 'planted_repetition' else 1
            row[cls] = mult * sum(1 for it in items if it['true_class'] == cls and it['doc'] in docs)
        pop[scope] = row
    return pop


class _Env:
    """Fixture bundle: throwaway repo, synthetic MV-117 and OOD-04 folders and the keyword arguments."""

    def __init__(self, root: Path, *, ood04_garbage: bool = False, results: dict | None = None,
                 mv117_rows=None, ood04_mutate=None) -> None:
        self.root = root
        self.repo = _make_repo(root)
        self.mv117 = _make_mv117(root, results=results, rows=mv117_rows)
        self.ood04 = _make_ood04(root, garbage=ood04_garbage, mutate=ood04_mutate)
        self.out = root / 'out' / 'ood06'
        self.record = self.repo / 'experiments' / 'preregistration' / 'd118_ood06_cutoff_transfer.json'
        self.mv117_record = (
            self.repo / 'experiments' / 'preregistration' / 'd112_rd02_redundancy_vs_recap_discovery.json'
        )
        self.expected = {
            'mv117': {f: _sha(self.mv117 / f) for f in mod.MV117_FILES},
            'mv117_record': {self.mv117_record.name: _sha(self.mv117_record)},
            'ood04': {f: _sha(self.ood04 / f) for f in mod.OOD04_FILES},
        }

    def fit_kwargs(self) -> dict:
        return dict(out=self.out, mv117_dir=self.mv117, mv117_record=self.mv117_record,
                    expected_sha256=self.expected, repo_root=self.repo)

    def kwargs(self) -> dict:
        return dict(out=self.out, mv117_dir=self.mv117, ood04_dir=self.ood04,
                    mv117_record=self.mv117_record, record_path=self.record,
                    expected_sha256=self.expected, repo_root=self.repo)

    def apply_kwargs(self, **over) -> dict:
        items, sd = _ood04_items()
        kw = dict(self.kwargs(), expected_population=_population(items, sd),
                  expected_ood04_freeze_sha256='e' * 64)
        kw.update(over)
        return kw


class CutoffRuleTests(unittest.TestCase):
    def test_youden_unique_maximum_is_an_observed_score(self) -> None:
        scores = np.asarray([5.0, 6.0, 7.0, 1.0, 2.0, 3.0])
        y = np.asarray([1, 1, 1, 0, 0, 0])
        got = mod.youden_cutoff(scores, y)
        self.assertEqual(got['cutoff'], 5.0)
        self.assertEqual(got['youden_j'], 1.0)
        self.assertEqual(got['recall'], 1.0)
        self.assertEqual(got['specificity'], 1.0)
        self.assertEqual(got['n_tied_maxima'], 1)

    def test_youden_ties_go_to_the_higher_cutoff(self) -> None:
        # J = 2/3 at cut-off 3 (recall 1, specificity 2/3) and at cut-off 4 (recall 2/3, specificity 1).
        scores = np.asarray([3.0, 4.0, 5.0, 1.0, 2.0, 3.5])
        y = np.asarray([1, 1, 1, 0, 0, 0])
        got = mod.youden_cutoff(scores, y)
        self.assertEqual(got['cutoff'], 4.0)
        self.assertEqual(got['n_tied_maxima'], 2)
        self.assertAlmostEqual(got['youden_j'], 2.0 / 3.0)
        self.assertAlmostEqual(got['recall'], 2.0 / 3.0)
        self.assertEqual(got['specificity'], 1.0)
        # The same data in another order gives the same cut-off.
        perm = np.asarray([5, 2, 0, 4, 1, 3])
        self.assertEqual(mod.youden_cutoff(scores[perm], y[perm])['cutoff'], 4.0)

    def test_youden_equal_scores_in_both_classes(self) -> None:
        got = mod.youden_cutoff(np.asarray([2.0, 2.0, 2.0, 1.0]), np.asarray([1, 1, 0, 0]))
        self.assertEqual(got['cutoff'], 2.0)
        self.assertAlmostEqual(got['youden_j'], 0.5)

    def test_youden_is_stored_to_full_precision(self) -> None:
        v = 0.1 + 0.2  # 0.30000000000000004
        got = mod.youden_cutoff(np.asarray([v, 1.0, 0.0, 0.1]), np.asarray([1, 1, 0, 0]))
        self.assertEqual(got['cutoff'], v)
        self.assertEqual(float.fromhex(got['cutoff_hex']), v)

    def test_youden_refuses_unusable_input(self) -> None:
        bad = [
            (np.asarray([1.0, float('nan')]), np.asarray([1, 0])),
            (np.asarray([1.0, float('inf')]), np.asarray([1, 0])),
            (np.asarray([1.0, 2.0]), np.asarray([1, 1])),
            (np.asarray([1.0, 2.0]), np.asarray([0, 0])),
            (np.asarray([1.0, 2.0]), np.asarray([1, 2])),
            (np.asarray([1.0, 2.0, 3.0]), np.asarray([1, 0])),
            (np.asarray([]), np.asarray([])),
        ]
        for scores, y in bad:
            with self.assertRaises(SystemExit):
                mod.youden_cutoff(scores, y)

    def test_labels_come_from_the_pair_key_and_bad_keys_are_refused(self) -> None:
        y, classes = mod.labels_from_mv117_pair_keys([
            'mv117_A_0001::qwen4_35b', 'mv117_A_0001::qwen38_27b',
            'mv117_B_0002::natural', 'mv117_C_0003::natural',
        ])
        self.assertEqual(list(y), [1, 1, 0, 0])
        self.assertEqual(classes, ['planted_repetition', 'planted_repetition',
                                   'intentional_recap', 'topical_overlap'])
        for bad in (
            ['mv117_A_0001::natural'],          # a planted pair needs a generator
            ['mv117_B_0001::qwen4_35b'],        # a natural pair has none
            ['mv117_D_0001::natural'],
            ['ood04_A_0001::qwen4_35b'],
            ['mv117_A_0001'],
            ['mv117_B_0002::natural', 'mv117_B_0002::natural'],  # every pair once
        ):
            with self.assertRaises(SystemExit):
                mod.labels_from_mv117_pair_keys(bad)

    def test_named_cutoff_is_found_only_when_named_for_the_arm(self) -> None:
        arm = 'deberta_nli_bidir_min'
        sources = {
            'mv117/results.json': {
                'rd01_ff_per_doc': {'sweep': {'0.85': {'threshold': 0.85}}},
                'arms': {arm: {'operating_cutoff': 1.25, 'recap_specificity': {'point': 0.9}},
                         'bge_cosine': {'recap_specificity': {'point': 0.7}}},
            },
            'mv117 record': {'pair_build_spec': {'rd01_primary_threshold': 0.85}},
        }
        got = mod.find_named_cutoff(arm, sources)
        self.assertEqual(got['cutoff'], 1.25)
        self.assertEqual(got['where'], 'mv117/results.json:arms/deberta_nli_bidir_min/operating_cutoff')
        # The RD-01 mining threshold is not named for any arm: no hit for bge_cosine.
        self.assertIsNone(mod.find_named_cutoff('bge_cosine', sources))
        # The same value named in two places is one cut-off; two values are refused.
        sources['mv117 record']['operating_thresholds'] = {arm: 1.25}
        self.assertEqual(mod.find_named_cutoff(arm, sources)['cutoff'], 1.25)
        sources['mv117 record']['operating_thresholds'] = {arm: 1.5}
        with self.assertRaises(SystemExit):
            mod.find_named_cutoff(arm, sources)
        # A named value that is not a finite number is refused, never skipped.
        for bad in (float('nan'), float('inf'), True, None, 'high'):
            with self.assertRaises(SystemExit):
                mod.find_named_cutoff(arm, {'r': {'arms': {arm: {'threshold': bad}}}})

    def test_fit_cutoff_takes_the_youden_branch_when_nothing_is_named(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td), ood04_garbage=True)
            got = mod.fit_cutoff(**env.fit_kwargs())
            self.assertEqual(sorted(p.name for p in env.out.iterdir()), ['cutoffs.json'])
            stored = json.loads((env.out / 'cutoffs.json').read_text(encoding='utf-8'))
            self.assertEqual(stored, got)
            self.assertEqual(sorted(stored['arms']), sorted(mod.ARMS))
            nli = stored['arms']['deberta_nli_bidir_min']
            # Positives 5,6,7,8; negatives 1,2,3,5.5: J = 0.75 at 5.0 and at 6.0 -> the higher, 6.0.
            self.assertEqual(nli['branch'], 'youden_j')
            self.assertEqual(nli['cutoff'], 6.0)
            self.assertEqual(nli['n_tied_maxima'], 2)
            self.assertAlmostEqual(nli['mv117_at_cutoff']['recall_paraphrase'], 0.75)
            self.assertEqual(nli['mv117_at_cutoff']['recap_specificity'], 1.0)
            self.assertEqual(nli['mv117_at_cutoff']['topical_overlap_specificity'], 1.0)
            self.assertEqual(nli['mv117_at_cutoff']['n'],
                             {'planted_repetition': 4, 'intentional_recap': 2, 'topical_overlap': 2})
            self.assertEqual(stored['n_pairs'], 8)
            self.assertEqual(stored['primary_arm'], 'deberta_nli_bidir_min')
            self.assertEqual(stored['code_sha256'], {rel: _sha(env.repo / rel) for rel in mod.CODE_FILES})
            # Nothing that names a pair leaves the score table.
            self.assertIsNone(re.search(r'mv117_[ABC]_\d', json.dumps(stored)))

    def test_fit_cutoff_takes_a_named_cutoff_unchanged(self) -> None:
        results = {'arms': {'deberta_nli_bidir_min': {'operating_cutoff': 1.25}}}
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td), ood04_garbage=True, results=results)
            got = mod.fit_cutoff(**env.fit_kwargs())
            nli = got['arms']['deberta_nli_bidir_min']
            self.assertEqual(nli['branch'], 'named_operating_cutoff')
            self.assertEqual(nli['cutoff'], 1.25)
            self.assertIn('results.json:arms/deberta_nli_bidir_min/operating_cutoff', nli['where'])
            self.assertAlmostEqual(nli['mv117_at_cutoff']['recall_paraphrase'], 1.0)
            self.assertAlmostEqual(nli['mv117_at_cutoff']['recap_specificity'], 0.5)
            self.assertEqual(got['arms']['bge_cosine']['branch'], 'youden_j')

    def test_fit_cutoff_refuses_changed_or_unusable_mv117_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td), ood04_garbage=True)
            kw = env.fit_kwargs()
            wrong = json.loads(json.dumps(env.expected))
            wrong['mv117']['fast_scores.npz'] = '0' * 64
            with self.assertRaises(SystemExit):
                mod.fit_cutoff(**dict(kw, expected_sha256=wrong))
            self.assertFalse((env.out / 'cutoffs.json').exists())
        with tempfile.TemporaryDirectory() as td:
            rows = _mv117_rows()
            rows[0] = (rows[0][0], float('nan'), rows[0][2], rows[0][3])
            env = _Env(Path(td), ood04_garbage=True, mv117_rows=rows)
            with self.assertRaises(SystemExit):
                mod.fit_cutoff(**env.fit_kwargs())


class FreezeTests(unittest.TestCase):
    def _frozen(self, td: str, **env_kw) -> _Env:
        env = _Env(Path(td), **env_kw)
        mod.fit_cutoff(**env.fit_kwargs())
        mod.freeze(**env.kwargs())
        return env

    def test_fit_and_freeze_never_parse_an_ood04_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td), ood04_garbage=True)  # neither file can be parsed at all
            opened: list[str] = []
            real_np_load, real_load_json = np.load, mod._load_json

            def spy_np_load(path, *a, **k):
                opened.append(os.path.realpath(str(path)))
                return real_np_load(path, *a, **k)

            def spy_load_json(path, *a, **k):
                opened.append(os.path.realpath(str(path)))
                return real_load_json(path, *a, **k)

            with mock.patch.object(np, 'load', side_effect=spy_np_load), \
                    mock.patch.object(mod, '_load_json', side_effect=spy_load_json):
                mod.fit_cutoff(**env.fit_kwargs())
                frz = mod.freeze(**env.kwargs())
                ver = mod.verify_freeze(**env.kwargs())
            ood04_real = os.path.realpath(str(env.ood04))
            self.assertTrue(opened)
            self.assertEqual([p for p in opened if p.startswith(ood04_real)], [])
            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['cutoffs.json', 'freeze.json'])
            self.assertFalse(frz['step2_run'])
            self.assertFalse(frz['ood04_files_parsed'])
            self.assertEqual(frz['upstream_sha256']['ood04'], env.expected['ood04'])
            self.assertEqual(frz['model_runs'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)

    def test_ood04_files_are_hashed_through_realpath(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td), ood04_garbage=True)
            blob = Path(td) / 'blobs' / 'scores.bin'
            blob.parent.mkdir()
            shutil.move(str(env.ood04 / 'fast_scores.npz'), blob)
            os.symlink(blob, env.ood04 / 'fast_scores.npz')
            mod.fit_cutoff(**env.fit_kwargs())
            frz = mod.freeze(**env.kwargs())
            self.assertEqual(frz['upstream_sha256']['ood04']['fast_scores.npz'], _sha(blob))
            blob.write_bytes(blob.read_bytes() + b'TAMPER')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(**env.kwargs())

    def test_freeze_pins_rule_cutoffs_code_and_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td, ood04_garbage=True)
            frz = json.loads((env.out / 'freeze.json').read_text(encoding='utf-8'))
            rec = json.loads(env.record.read_text(encoding='utf-8'))
            self.assertEqual(rec['freeze_sha256'], _sha(env.out / 'freeze.json'))
            self.assertEqual(rec['status'], 'frozen')
            self.assertEqual({k: v for k, v in rec.items() if k not in ('freeze_sha256', 'status')},
                             {k: v for k, v in frz.items() if k != 'status'})
            self.assertEqual(frz['rule'], mod.rule_spec())
            self.assertEqual(frz['cutoffs_sha256'], _sha(env.out / 'cutoffs.json'))
            self.assertEqual(frz['code_sha256'], {rel: _sha(env.repo / rel) for rel in mod.CODE_FILES})
            self.assertEqual(frz['cutoffs']['deberta_nli_bidir_min']['cutoff'], 6.0)
            self.assertEqual(frz['cutoffs']['deberta_nli_bidir_min']['branch'], 'youden_j')
            self.assertEqual(sorted(frz['cutoffs']), sorted(mod.ARMS))
            self.assertEqual(frz['upstream_sha256'], env.expected)
            self.assertIsNone(re.search(r'mv117_[ABC]_\d', json.dumps(rec)))

    def test_freeze_refuses_without_cutoffs_or_twice(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td), ood04_garbage=True)
            with self.assertRaises(SystemExit):
                mod.freeze(**env.kwargs())
            mod.fit_cutoff(**env.fit_kwargs())
            mod.freeze(**env.kwargs())
            with self.assertRaises(SystemExit):
                mod.freeze(**env.kwargs())
            with self.assertRaises(SystemExit):
                mod.fit_cutoff(**env.fit_kwargs())  # the cut-offs are not refit once frozen

    def test_verify_freeze_refuses_a_changed_code_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td, ood04_garbage=True)
            self.assertTrue(mod.verify_freeze(**env.kwargs())['ok'])
            target = env.repo / 'experiments' / 'd118_ood06_cutoff_transfer.py'
            target.write_text(target.read_text(encoding='utf-8') + '\n# changed\n', encoding='utf-8')
            with self.assertRaises(SystemExit) as cm:
                mod.verify_freeze(**env.kwargs())
            self.assertIn('code', str(cm.exception))

    def test_verify_freeze_refuses_a_changed_upstream_hash(self) -> None:
        for sub, name in (('mv117', 'fast_scores.npz'), ('mv117', 'results.json'),
                          ('ood04', 'fast_scores.npz'), ('ood04', 'pairs_manifest.json')):
            with tempfile.TemporaryDirectory() as td:
                env = self._frozen(td, ood04_garbage=True)
                path = (env.mv117 if sub == 'mv117' else env.ood04) / name
                path.write_bytes(path.read_bytes() + b' ')
                with self.assertRaises(SystemExit, msg=f'{sub}/{name}'):
                    mod.verify_freeze(**env.kwargs())
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td, ood04_garbage=True)
            env.mv117_record.write_bytes(env.mv117_record.read_bytes() + b' ')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(**env.kwargs())
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td, ood04_garbage=True)
            wrong = json.loads(json.dumps(env.expected))
            wrong['ood04']['pairs_manifest.json'] = '0' * 64
            with self.assertRaises(SystemExit):
                mod.verify_freeze(**dict(env.kwargs(), expected_sha256=wrong))

    def test_verify_freeze_refuses_a_changed_cutoff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td, ood04_garbage=True)
            path = env.out / 'cutoffs.json'
            obj = json.loads(path.read_text(encoding='utf-8'))
            obj['arms']['deberta_nli_bidir_min']['cutoff'] = 0.0
            path.write_text(json.dumps(obj), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(**env.kwargs())
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td, ood04_garbage=True)
            path = env.out / 'freeze.json'
            obj = json.loads(path.read_text(encoding='utf-8'))
            obj['cutoffs']['deberta_nli_bidir_min']['cutoff'] = 0.0
            path.write_text(json.dumps(obj), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(**env.kwargs())

    def test_verify_freeze_refuses_an_extra_or_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td, ood04_garbage=True)
            extra = env.out / 'extra.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(**env.kwargs())
            extra.unlink()
            # A Step 2 output is an extra file too, until Step 2 asks for it.
            (env.out / 'results.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(**env.kwargs())
            self.assertTrue(mod.verify_freeze(**dict(env.kwargs(), allow_step2_outputs=True))['ok'])
            (env.out / 'results.json').unlink()
            (env.out / 'cutoffs.json').unlink()
            with self.assertRaises(SystemExit):
                mod.verify_freeze(**env.kwargs())

    def test_verify_freeze_refuses_a_changed_record(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td, ood04_garbage=True)
            rec = json.loads(env.record.read_text(encoding='utf-8'))
            rec['rule']['bars']['recap_specificity_min'] = 0.5
            env.record.write_text(json.dumps(rec), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(**env.kwargs())
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td, ood04_garbage=True)
            rec = json.loads(env.record.read_text(encoding='utf-8'))
            rec['cutoffs']['deberta_nli_bidir_min']['cutoff'] = 0.0
            env.record.write_text(json.dumps(rec), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(**env.kwargs())
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td, ood04_garbage=True)
            env.record.unlink()
            with self.assertRaises(SystemExit):
                mod.verify_freeze(**env.kwargs())

    def test_module_imports_no_other_project_file(self) -> None:
        """The freeze pins CODE_FILES; that list is complete only if the module imports nothing else here."""
        tree = ast.parse((REPO / 'experiments' / 'd118_ood06_cutoff_transfer.py').read_text(encoding='utf-8'))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(a.name.split('.')[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                roots.add((node.module or '').split('.')[0])
        outside = {r for r in roots if r not in sys.stdlib_module_names and r != 'numpy'}
        self.assertEqual(outside, set())
        self.assertEqual(tuple(mod.CODE_FILES),
                         ('experiments/__init__.py', 'experiments/d118_ood06_cutoff_transfer.py'))

    def test_cli_verify_freeze_prints_ok(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td, ood04_garbage=True)
            with mock.patch.object(mod, 'DEFAULT_EXPECTED_SHA256', env.expected), \
                    mock.patch.object(mod, 'REPO_ROOT', env.repo), \
                    mock.patch('builtins.print') as out:
                rc = mod.main([
                    'verify-freeze', '--out', str(env.out), '--mv117-dir', str(env.mv117),
                    '--ood04-dir', str(env.ood04), '--mv117-record', str(env.mv117_record),
                    '--record', str(env.record),
                ])
            self.assertEqual(rc, 0)
            printed = json.loads(out.call_args[0][0])
            self.assertTrue(printed['ok'])
            self.assertEqual(printed['files'], ['cutoffs.json', 'freeze.json'])


class VerdictTests(unittest.TestCase):
    BAD = (None, float('nan'), float('inf'), float('-inf'), True, False, '0.9', -0.1, 1.1, [0.9])

    def test_bars_are_ood04s_two_specificity_bars_and_the_recall_bar(self) -> None:
        bars = mod.rule_spec()['bars']
        self.assertEqual(bars['recap_specificity_min'], 0.80)
        self.assertEqual(bars['topical_overlap_specificity_min'], 0.80)
        self.assertEqual(bars['recall_paraphrase_min'], 0.80)
        self.assertEqual(mod.rule_spec()['primary_arm'], 'deberta_nli_bidir_min')
        self.assertEqual(mod.rule_spec()['bootstrap'], {'draws': 2000, 'seed': mod.BOOT_SEED,
                                                        'unit': 'whole document'})

    def test_every_branch_of_the_transfer_reading(self) -> None:
        v = mod.transfer_verdict
        self.assertEqual(v(0.9, 0.9, 0.9), 'cutoff_transfers')
        self.assertEqual(v(0.80, 0.80, 0.80), 'cutoff_transfers')  # the bars are inclusive
        self.assertEqual(v(0.9, 0.9, 0.79), 'cutoff_transfers_in_part')
        self.assertEqual(v(0.9, 0.79, 0.9), 'cutoff_transfers_in_part')
        self.assertEqual(v(0.9, 0.79, 0.79), 'cutoff_does_not_transfer')
        self.assertEqual(v(0.79, 0.9, 0.9), 'cutoff_does_not_transfer')
        self.assertEqual(v(0.79, 0.9, 0.1), 'cutoff_does_not_transfer')
        # The two trivial cut-offs never read as a transfer, in whole or in part.
        self.assertEqual(v(1.0, 0.0, 0.0), 'cutoff_does_not_transfer')
        self.assertEqual(v(0.0, 1.0, 1.0), 'cutoff_does_not_transfer')
        self.assertEqual(sorted(mod.TRANSFER_VERDICTS),
                         ['cutoff_does_not_transfer', 'cutoff_transfers', 'cutoff_transfers_in_part'])

    def test_transfer_reading_fails_closed(self) -> None:
        for bad in self.BAD:
            for pos in range(3):
                args = [0.99, 0.99, 0.99]
                args[pos] = bad
                self.assertEqual(mod.transfer_verdict(*args), 'cutoff_does_not_transfer', msg=(bad, pos))

    def test_prose_reading_has_no_recap_input_and_fails_closed(self) -> None:
        p = mod.prose_reading
        self.assertEqual(p(0.9, 0.9), 'transfers_against_topical_overlap_recap_unmeasured')
        self.assertEqual(p(0.9, 0.79), 'does_not_transfer_against_topical_overlap_recap_unmeasured')
        self.assertEqual(p(0.79, 0.9), 'does_not_transfer_against_topical_overlap_recap_unmeasured')
        for bad in self.BAD:
            self.assertEqual(p(bad, 0.99), 'does_not_transfer_against_topical_overlap_recap_unmeasured')
            self.assertEqual(p(0.99, bad), 'does_not_transfer_against_topical_overlap_recap_unmeasured')

    @staticmethod
    def _metrics(recall: object, recap: object, topical: object) -> dict:
        return {'recall_paraphrase': {'point': recall}, 'recap_specificity': {'point': recap},
                'topical_overlap_specificity': {'point': topical}}

    def _arms(self, primary_all=(0.9, 0.9, 0.9), prose=(0.9, 0.0, 0.9), other=(0.0, 0.0, 0.0)) -> dict:
        arms = {}
        for arm in mod.ARMS:
            if arm == mod.PRIMARY_ARM:
                arms[arm] = {'all': self._metrics(*primary_all), 'stem_arxiv': self._metrics(0.9, 0.9, 0.5),
                             'gutenberg_prose': self._metrics(*prose)}
            else:
                arms[arm] = {s: self._metrics(*other) for s in ('all', 'stem_arxiv', 'gutenberg_prose')}
        return arms

    def test_summary_reads_the_primary_arm_only_and_never_recap_in_prose(self) -> None:
        got = mod.evaluate_verdicts(self._arms())
        self.assertEqual(got['ood06_cutoff_transfer_verdict'], 'cutoff_transfers')
        self.assertEqual(got['primary_arm'], mod.PRIMARY_ARM)
        self.assertEqual(got['stratum_readings']['stem_arxiv'], 'cutoff_transfers_in_part')
        self.assertEqual(got['stratum_readings']['gutenberg_prose'],
                         'transfers_against_topical_overlap_recap_unmeasured')
        self.assertEqual(got['recap_in_prose'], 'unmeasured')
        # Whatever the prose recap figure is, including an unusable one, no reading changes.
        for prose_recap in (0.0, 1.0, None, float('nan')):
            again = mod.evaluate_verdicts(self._arms(prose=(0.9, prose_recap, 0.9)))
            self.assertEqual(again, got)
        # Other arms, good or bad, do not move the summary.
        better = mod.evaluate_verdicts(self._arms(other=(1.0, 1.0, 1.0)))
        self.assertEqual(better['ood06_cutoff_transfer_verdict'], 'cutoff_transfers')
        self.assertEqual(better['stratum_readings'], got['stratum_readings'])
        self.assertEqual(better['other_arm_readings']['bge_cosine']['all'], 'cutoff_transfers')
        self.assertEqual(got['other_arm_readings']['bge_cosine']['all'], 'cutoff_does_not_transfer')
        self.assertNotIn(mod.PRIMARY_ARM, got['other_arm_readings'])

    def test_summary_fails_closed_on_missing_or_unusable_primary_figures(self) -> None:
        for bad in self.BAD:
            for pos in range(3):
                vals = [0.99, 0.99, 0.99]
                vals[pos] = bad
                got = mod.evaluate_verdicts(self._arms(primary_all=tuple(vals)))
                self.assertEqual(got['ood06_cutoff_transfer_verdict'], 'cutoff_does_not_transfer')
        arms = self._arms()
        del arms[mod.PRIMARY_ARM]['all']['recall_paraphrase']
        self.assertEqual(mod.evaluate_verdicts(arms)['ood06_cutoff_transfer_verdict'],
                         'cutoff_does_not_transfer')
        self.assertEqual(mod.evaluate_verdicts({})['ood06_cutoff_transfer_verdict'],
                         'cutoff_does_not_transfer')
        self.assertEqual(mod.evaluate_verdicts(None)['ood06_cutoff_transfer_verdict'],
                         'cutoff_does_not_transfer')


class ApplyTests(unittest.TestCase):
    def _frozen(self, td: str, **env_kw) -> _Env:
        env = _Env(Path(td), **env_kw)
        mod.fit_cutoff(**env.fit_kwargs())
        mod.freeze(**env.kwargs())
        return env

    @staticmethod
    def _reference(env: _Env, arm: str, cutoff: float, scope: str) -> dict:
        """Plain recount of the three rates from the fixture files."""
        manifest = json.loads((env.ood04 / 'pairs_manifest.json').read_text(encoding='utf-8'))
        by_id = {it['item_id']: it for it in manifest['items']}
        with np.load(env.ood04 / 'fast_scores.npz', allow_pickle=False) as z:
            pids = [str(x) for x in z['pair_ids']]
            scores = [float(x) for x in z[arm]]
        hit = {c: 0 for c in mod.CLASSES}
        tot = {c: 0 for c in mod.CLASSES}
        for pid, s in zip(pids, scores):
            it = by_id[pid]
            if scope != 'all' and it['super_domain'] != scope:
                continue
            tot[it['true_class']] += 1
            flagged = s >= cutoff
            hit[it['true_class']] += int(flagged if it['label'] == 1 else not flagged)
        return {c: hit[c] / tot[c] for c in mod.CLASSES}

    def test_apply_reports_the_three_rates_at_the_frozen_cutoff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td)
            res = mod.apply(**env.apply_kwargs())
            self.assertEqual(sorted(p.name for p in env.out.iterdir()),
                             ['cutoffs.json', 'freeze.json', 'results.json'])
            self.assertEqual(json.loads((env.out / 'results.json').read_text(encoding='utf-8')), res)
            self.assertEqual(res['freeze_sha256'], _sha(env.out / 'freeze.json'))
            self.assertEqual(res['bootstrap'], {'draws': 2000, 'seed': mod.BOOT_SEED, 'unit': 'whole document'})
            frz = json.loads((env.out / 'freeze.json').read_text(encoding='utf-8'))
            for arm in mod.ARMS:
                cutoff = frz['cutoffs'][arm]['cutoff']
                self.assertEqual(res['cutoffs'][arm]['cutoff'], cutoff)
                for scope in ('all', 'stem_arxiv', 'gutenberg_prose'):
                    ref = self._reference(env, arm, cutoff, scope)
                    got = res['arms'][arm][scope]
                    self.assertAlmostEqual(got['recall_paraphrase']['point'], ref['planted_repetition'])
                    self.assertAlmostEqual(got['recap_specificity']['point'], ref['intentional_recap'])
                    self.assertAlmostEqual(got['topical_overlap_specificity']['point'], ref['topical_overlap'])
                    for m in ('recall_paraphrase', 'recap_specificity', 'topical_overlap_specificity'):
                        cell = got[m]
                        self.assertLessEqual(cell['ci_lo'], cell['ci_hi'])
                        self.assertGreaterEqual(cell['ci_lo'], 0.0)
                        self.assertLessEqual(cell['ci_hi'], 1.0)
                        self.assertLessEqual(cell['n_valid_draws'], 2000)
            nli = res['arms'][mod.PRIMARY_ARM]
            self.assertEqual(res['population']['all'], {'docs': 5, 'planted_repetition': 20,
                                                        'intentional_recap': 6, 'topical_overlap': 10})
            self.assertEqual(nli['all']['recall_paraphrase']['n_valid_draws'], 2000)
            # Recap pairs sit in one of the two prose documents: about a quarter of the
            # whole-document draws hold none of them (0.5 ** 2), so the draws are by document.
            n_valid = nli['gutenberg_prose']['recap_specificity']['n_valid_draws']
            self.assertTrue(0.70 * 2000 < n_valid < 0.80 * 2000, n_valid)
            self.assertEqual(nli['gutenberg_prose']['recap_specificity']['status'], 'unmeasured')
            self.assertEqual(nli['stem_arxiv']['recap_specificity']['status'], 'measured')
            self.assertEqual(res['verdicts'], mod.evaluate_verdicts(res['arms']))
            self.assertEqual(res['verdicts']['recap_in_prose'], 'unmeasured')
            self.assertIn(res['verdicts']['ood06_cutoff_transfer_verdict'], mod.TRANSFER_VERDICTS)
            # Aggregates only: no pair, document or text leaves the stored tables.
            dumped = json.dumps(res)
            self.assertIsNone(re.search(r'(ood04|mv117)_[ABC]_\d', dumped))
            for needle in ('a public sentence', '"s1"', '"g1"'):
                self.assertNotIn(needle, dumped)
            # A second run gives the same file (fixed seed).
            self.assertEqual(mod.apply(**env.apply_kwargs()), res)

    def test_apply_uses_the_frozen_cutoff_and_not_a_refit(self) -> None:
        results = {'arms': {'deberta_nli_bidir_min': {'operating_cutoff': -1000.0}}}
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td, results=results)
            res = mod.apply(**env.apply_kwargs(bootstrap_draws=50))
            nli = res['arms'][mod.PRIMARY_ARM]['all']
            self.assertEqual(res['cutoffs'][mod.PRIMARY_ARM]['branch'], 'named_operating_cutoff')
            self.assertEqual(nli['recall_paraphrase']['point'], 1.0)
            self.assertEqual(nli['recap_specificity']['point'], 0.0)
            self.assertEqual(nli['topical_overlap_specificity']['point'], 0.0)
            self.assertEqual(nli['recall_paraphrase']['ci_lo'], 1.0)
            self.assertEqual(res['verdicts']['ood06_cutoff_transfer_verdict'], 'cutoff_does_not_transfer')

    def test_apply_refuses_without_a_valid_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            with self.assertRaises(SystemExit):
                mod.apply(**env.apply_kwargs())
            mod.fit_cutoff(**env.fit_kwargs())
            with self.assertRaises(SystemExit):
                mod.apply(**env.apply_kwargs())
            mod.freeze(**env.kwargs())
            path = env.ood04 / 'pairs_manifest.json'
            path.write_bytes(path.read_bytes() + b' ')
            with self.assertRaises(SystemExit):
                mod.apply(**env.apply_kwargs())
            self.assertFalse((env.out / 'results.json').exists())

    def test_apply_refuses_a_population_other_than_the_frozen_one(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._frozen(td)
            items, sd = _ood04_items()
            pop = _population(items, sd)
            pop['gutenberg_prose']['intentional_recap'] += 1
            with self.assertRaises(SystemExit):
                mod.apply(**env.apply_kwargs(expected_population=pop))
            with self.assertRaises(SystemExit):
                mod.apply(**env.apply_kwargs(expected_ood04_freeze_sha256='0' * 64))
            self.assertFalse((env.out / 'results.json').exists())

    def test_apply_refuses_inconsistent_public_tables(self) -> None:
        def wrong_class(manifest, arrays):
            manifest['items'][0]['true_class'] = 'topical_overlap'

        def wrong_label(manifest, arrays):
            manifest['items'][0]['label'] = 0

        def wrong_doc(manifest, arrays):
            arrays['doc_ids'][0] = 'g2'

        def duplicate_key(manifest, arrays):
            arrays['pair_keys'][1] = arrays['pair_keys'][0]

        def nan_score(manifest, arrays):
            arrays['deberta_nli_bidir_min'][0] = float('nan')

        def unknown_stratum(manifest, arrays):
            manifest['super_domain_of_doc']['s1'] = 'elsewhere'

        def other_freeze(manifest, arrays):
            arrays['freeze_sha256'] = np.asarray('d' * 64)

        for mutate in (wrong_class, wrong_label, wrong_doc, duplicate_key, nan_score,
                       unknown_stratum, other_freeze):
            with tempfile.TemporaryDirectory() as td:
                env = self._frozen(td, ood04_mutate=mutate)
                with self.assertRaises(SystemExit, msg=mutate.__name__):
                    mod.apply(**env.apply_kwargs(bootstrap_draws=20))
                self.assertFalse((env.out / 'results.json').exists())


class RecordAndRunbookTests(unittest.TestCase):
    def test_tracked_record_states_the_rule_the_arms_and_the_bars(self) -> None:
        rec = json.loads(mod.RECORD.read_text(encoding='utf-8'))
        self.assertEqual(rec['row'], 'OOD-06')
        self.assertEqual(rec['gate'], 'd118_ood06_cutoff_transfer')
        self.assertEqual(rec['rule'], mod.rule_spec())
        self.assertEqual(rec['status'], 'frozen')
        rule = rec['rule']
        self.assertEqual(rule['arms'], list(mod.ARMS))
        self.assertEqual(sorted(rule['arms_left_out']),
                         ['fast_rd_oof', 'slow_rd02_2m', 'slow_rd02_qwen38', 'slow_rd02_qwen4',
                          'two_layer_rd_oof'])
        self.assertIn('ties to the higher cut-off', rule['cutoff_rule']['branch_2'])
        dumped = json.dumps(rec)
        self.assertIsNone(re.search(r'(mv117|ood04)_[ABC]_\d{4}', dumped))

    def test_step2_block_parses_and_every_claim_is_one_valid_claim(self) -> None:
        text = RUNBOOK.read_text(encoding='utf-8')
        blocks = re.findall(r'```sh\n(.*?)```', text, flags=re.S)
        step2 = [b for b in blocks if 'verify-freeze' in b and ' apply' in b]
        self.assertEqual(len(step2), 1)
        block = step2[0]
        done = subprocess.run(['bash', '-n'], input=block, text=True, capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        claim_re = re.compile(CLAIM_RE_SOURCE)
        if GQ_CORE.is_file():
            core = GQ_CORE.read_text(encoding='utf-8')
            body = core.split('CLAIM_RE = re.compile(', 1)[1].split('\n)', 1)[0]
            self.assertEqual(''.join(re.findall(r'r"([^"]*)"', body)), CLAIM_RE_SOURCE)
        commands = [c for c in re.split(r'\n(?=/work/gpuqueue/bin/gq run )', block) if 'gq run' in c]
        self.assertEqual(len(commands), 2)
        for cmd, sub in zip(commands, ('verify-freeze', 'apply')):
            claims = re.findall(r'(?<=\s)-c\s+(\S+)', cmd)
            self.assertEqual(claims, ['cpu:2'], cmd)
            self.assertIsNotNone(claim_re.match(claims[0]))
            self.assertIn('OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2', cmd)
            self.assertRegex(cmd, r'-n "embed-write OOD-06 [^"]*"')
            self.assertIn(f'-m experiments.d118_ood06_cutoff_transfer {sub}', cmd)
            self.assertIn('--out /work/embed-write/output/public-ood/ood06-r313', cmd)
        self.assertEqual(str(mod.OUT), '/work/embed-write/output/public-ood/ood06-r313')

    def test_runbook_says_what_is_known_and_what_is_unmeasured(self) -> None:
        text = RUNBOOK.read_text(encoding='utf-8')
        for needle in ('not blind', '0.435', '0.404', 'unmeasured', 'Youden', 'ties to the higher cut-off',
                       'recap_specificity >= 0.80', 'topical_overlap_specificity >= 0.80',
                       'no bar for recall'):
            self.assertIn(needle, text)
        self.assertIsNone(re.search(r'(mv117|ood04)_[ABC]_\d{4}', text))

    def test_runbook_gives_the_frozen_cutoffs_and_hashes_of_the_record(self) -> None:
        text = RUNBOOK.read_text(encoding='utf-8')
        rec = json.loads(mod.RECORD.read_text(encoding='utf-8'))
        self.assertEqual(sorted(rec['cutoffs']), sorted(mod.ARMS))
        for arm in mod.ARMS:
            entry = rec['cutoffs'][arm]
            self.assertEqual(float.fromhex(entry['cutoff_hex']), entry['cutoff'])
            self.assertIn(f"`{entry['cutoff']!r}`", text)
            self.assertIn(f"`{entry['cutoff_hex']}`", text)
            at = entry['mv117_at_cutoff']
            for metric in ('recall_paraphrase', 'recap_specificity', 'topical_overlap_specificity',
                           'non_paraphrase_specificity', 'youden_j'):
                self.assertIn(f'`{at[metric]:.4f}`', text, msg=(arm, metric))
        hashes = [rec['freeze_sha256'], rec['cutoffs_sha256'], _sha(mod.RECORD)]
        hashes += list(rec['code_sha256'].values())
        hashes += [h for group in rec['upstream_sha256'].values() for h in group.values()]
        for h in hashes:
            self.assertIn(h, text)
        self.assertEqual(rec['code_sha256'], {rel: _sha(REPO / rel) for rel in mod.CODE_FILES})
        self.assertEqual(rec['upstream_sha256'], mod.DEFAULT_EXPECTED_SHA256)


if __name__ == '__main__':
    unittest.main()
