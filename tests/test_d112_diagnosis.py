"""Offline unit tests for experiments.d112_diagnosis (MV-63 Part A)."""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from experiments import d112_diagnosis as diag


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj) -> str:
    raw = json.dumps(obj, indent=2, sort_keys=True).encode('utf-8')
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    raw = ''.join(json.dumps(r) + '\n' for r in rows).encode('utf-8')
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _make_synthetic_mv42(tmpdir: Path) -> tuple[Path, dict[str, str]]:
    """Create a minimal synthetic MV-42 directory with 3 roles (role-3 passing, role-1 & role-12 dropped)
    and 2 marks (mark-1 passing, mark-2 boosted failing) across 10 sentences in set 1 and 10 in set 2."""
    mv42 = tmpdir / 'mv42-r313'
    mv42.mkdir(parents=True)

    roles_list = [
        dict(number=1, kind='role', name='SynthRoleOne', definition='def1', test='test1', source='discovery', source_number=1),
        dict(number=3, kind='role', name='SynthRoleThree', definition='def3', test='test3', source='discovery', source_number=3),
        dict(number=12, kind='role', name='SynthRoleTwelve', definition='def12', test='test12', source='discovery', source_number=12),
    ]
    marks_list = [
        dict(number=1, kind='mark', name='SynthMarkOne', definition='mdef1', test='mtest1', source='list 2', source_number=1),
        dict(number=2, kind='mark', name='SynthMarkTwo', definition='mdef2', test='mtest2', source='list 2', source_number=2),
    ]
    list_obj = dict(row='MV-42', roles=roles_list, marks=marks_list, examples=False)
    freeze_obj = dict(row='MV-42', population={'set 1': {'sentences': 10}, 'set 2': {'sentences': 10}})
    revisions_obj = dict(
        row='MV-42',
        stand=[
            {'kind': 'role', 'number': 1, 'new': {'definition': 'rev1', 'test': 'rtest1'}},
            {'kind': 'role', 'number': 12, 'new': {'definition': 'rev12', 'test': 'rtest12'}},
            {'kind': 'mark', 'number': 2, 'new': {'definition': 'mrev2', 'test': 'mrtest2'}},
        ],
        asks={'roles': [1, 3, 12], 'marks': [2]},
    )

    # Set 1 labels (10 sentences):
    # Indices: 0=other, 1=role-1, 3=role-3, 12=role-12
    # Sentences 0..3: both role-3 (passing)
    # Sentence 4: M=role-3, D=other (asymmetric outside: M passing, D other)
    # Sentence 5: M=other, D=role-3 (asymmetric outside: M other, D passing)
    # Sentences 6..7: both role-12 (symmetric outside: both dropped)
    # Sentence 8: M=role-1, D=other (symmetric outside: one dropped, one other)
    # Sentence 9: M=other, D=other (symmetric outside: both other)
    s1_roles_M = [3, 3, 3, 3, 3, 0, 12, 12, 1, 0]
    s1_roles_D = [3, 3, 3, 3, 0, 3, 12, 12, 0, 0]

    # Set 2 labels (10 sentences):
    # Sentences 0..2: both role-3 (3 both passing)
    # Sentence 3: M=role-3, D=other (1 M passing, D outside)
    # Sentence 4: M=role-3, D=role-12 (1 M passing, D dropped)
    # Sentence 5: M=role-12, D=role-3 (1 M dropped, D passing)
    # Sentences 6..7: M=role-12, D=role-1 (2 symmetric outside, both dropped)
    # Sentence 8: M=role-12, D=other (1 symmetric outside, one other one dropped)
    # Sentence 9: M=other, D=other (1 symmetric outside, both other)
    s2_roles_M = [3, 3, 3, 3, 3, 12, 12, 12, 12, 0]
    s2_roles_D = [3, 3, 3, 0, 12, 3, 1, 1, 0, 0]

    # Marks: mark-1 (passing on set 1), mark-2 (boosted, fails with asymmetric threshold on set 2)
    s1_m1_M = ['yes', 'yes', 'yes', 'no', 'no', 'no', 'no', 'no', 'no', 'yes']
    s1_m1_D = ['yes', 'yes', 'yes', 'no', 'no', 'no', 'no', 'no', 'no', 'yes']
    s1_m2_M = ['yes', 'no', 'no', 'no', 'no', 'no', 'yes', 'no', 'no', 'no']
    s1_m2_D = ['yes', 'no', 'no', 'no', 'no', 'no', 'no', 'yes', 'no', 'no']
    s2_m2_M = ['yes', 'yes', 'yes', 'yes', 'no', 'no', 'no', 'no', 'no', 'no']
    s2_m2_D = ['yes', 'no', 'no', 'no', 'no', 'no', 'no', 'no', 'no', 'no']

    def _journal(roles1, roles2, m1, m2_1, m2_2):
        return [
            {'event': 'sent', 'arm': 'set1:roles', 'job': 0, 'attempt': 1},
            {'event': 'reply', 'arm': 'set1:roles', 'job': 0, 'attempt': 1, 'cut': False},
            {'event': 'outcome', 'arm': 'set1:roles', 'job': 0, 'attempt': 1, 'labels': roles1},
            {'event': 'sent', 'arm': 'set1:mark 1', 'job': 0, 'attempt': 1},
            {'event': 'reply', 'arm': 'set1:mark 1', 'job': 0, 'attempt': 1, 'cut': False},
            {'event': 'outcome', 'arm': 'set1:mark 1', 'job': 0, 'attempt': 1, 'labels': m1},
            {'event': 'sent', 'arm': 'set1:mark 2', 'job': 0, 'attempt': 1},
            {'event': 'reply', 'arm': 'set1:mark 2', 'job': 0, 'attempt': 1, 'cut': False},
            {'event': 'outcome', 'arm': 'set1:mark 2', 'job': 0, 'attempt': 1, 'labels': m2_1},
            {'event': 'sent', 'arm': 'set2:roles', 'job': 0, 'attempt': 1},
            {'event': 'reply', 'arm': 'set2:roles', 'job': 0, 'attempt': 1, 'cut': False},
            {'event': 'outcome', 'arm': 'set2:roles', 'job': 0, 'attempt': 1, 'labels': roles2},
            {'event': 'sent', 'arm': 'set2:mark 2', 'job': 0, 'attempt': 1},
            {'event': 'reply', 'arm': 'set2:mark 2', 'job': 0, 'attempt': 1, 'cut': False},
            {'event': 'outcome', 'arm': 'set2:mark 2', 'job': 0, 'attempt': 1, 'labels': m2_2},
        ]

    # Build confusion matrices matching the synthetic labels
    def _conf(rM, rD):
        order = ['other', 'SynthRoleOne', 'SynthRoleThree', 'SynthRoleTwelve']
        idx = {0: 0, 1: 1, 3: 2, 12: 3}
        mat = [[0] * 4 for _ in range(4)]
        for a, b in zip(rM, rD):
            mat[idx[a]][idx[b]] += 1
        return {'order': order, 'm_by_d': mat}

    candidates = [
        {
            'kind': 'role', 'number': 1, 'name': 'SynthRoleOne', 'decided_on_set': 2,
            'outcome': 'to be dropped', 'reason': 'failed on kappa, and the joined role fails',
            'figures': {
                'set 1': {'kappa': 0.0, 'kappa_ci': [0.0, 0.0], 'share': {'M': 0.1, 'D': 0.0}, 'mean_share': 0.05},
                'set 2': {'kappa': 0.0, 'kappa_ci': [0.0, 0.0], 'share': {'M': 0.0, 'D': 0.2}, 'mean_share': 0.10},
            },
        },
        {
            'kind': 'role', 'number': 3, 'name': 'SynthRoleThree', 'decided_on_set': 1,
            'outcome': 'passed', 'reason': None,
            'figures': {
                'set 1': {'kappa': 0.65, 'kappa_ci': [0.4, 0.9], 'share': {'M': 0.5, 'D': 0.5}, 'mean_share': 0.50},
                'set 2': {'kappa': 0.60, 'kappa_ci': [0.3, 0.8], 'share': {'M': 0.5, 'D': 0.4}, 'mean_share': 0.45},
            },
        },
        {
            'kind': 'role', 'number': 12, 'name': 'SynthRoleTwelve', 'decided_on_set': 2,
            'outcome': 'to be dropped', 'reason': 'failed on kappa, and the joined role fails',
            'figures': {
                'set 1': {'kappa': 1.0, 'kappa_ci': [1.0, 1.0], 'share': {'M': 0.2, 'D': 0.2}, 'mean_share': 0.20},
                'set 2': {'kappa': -0.2, 'kappa_ci': [-0.5, 0.1], 'share': {'M': 0.4, 'D': 0.1}, 'mean_share': 0.25},
            },
        },
        {
            'kind': 'mark', 'number': 1, 'name': 'SynthMarkOne', 'decided_on_set': 1,
            'outcome': 'passed', 'reason': None,
            'figures': {
                'set 1': {'kappa': 1.0, 'kappa_ci': [1.0, 1.0], 'share': {'M': 0.4, 'D': 0.4}, 'mean_share': 0.40},
            },
        },
        {
            'kind': 'mark', 'number': 2, 'name': 'SynthMarkTwo', 'decided_on_set': 2,
            'outcome': 'to be dropped', 'reason': 'failed on kappa',
            'figures': {
                'set 1': {'kappa': 0.375, 'kappa_ci': [0.0, 0.7], 'share': {'M': 0.2, 'D': 0.2}, 'mean_share': 0.20},
                'set 2': {'kappa': 0.2857, 'kappa_ci': [0.0, 0.6], 'share': {'M': 0.4, 'D': 0.1}, 'mean_share': 0.25},
            },
        },
    ]

    results_obj = dict(
        row='MV-42',
        candidates=candidates,
        roles={'sets': {'set 1': {}, 'set 2': {}}},
        beside={
            'confusion': {'set 1': _conf(s1_roles_M, s1_roles_D), 'set 2': _conf(s2_roles_M, s2_roles_D)},
            'mark_pairs': {'M': {'1+2': 1}, 'D': {'1+2': 1}},
        },
    )

    pinned = {
        'list.json': _write_json(mv42 / 'list.json', list_obj),
        'freeze.json': _write_json(mv42 / 'freeze.json', freeze_obj),
        'revisions.json': _write_json(mv42 / 'revisions.json', revisions_obj),
        'results.json': _write_json(mv42 / 'results.json', results_obj),
    }
    _write_jsonl(mv42 / 'requests-M.jsonl', _journal(s1_roles_M, s2_roles_M, s1_m1_M, s1_m2_M, s2_m2_M))
    _write_jsonl(mv42 / 'requests-D.jsonl', _journal(s1_roles_D, s2_roles_D, s1_m1_D, s1_m2_D, s2_m2_D))
    return mv42, pinned


class TestD112Diagnosis(unittest.TestCase):
    def test_diagnose_synthetic_confusion_and_outside_decomposition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mv42, pinned = _make_synthetic_mv42(root)
            out_file = root / 'mv63-r313' / 'diagnosis.json'

            buf = io.StringIO()
            with redirect_stdout(buf):
                result = diag.diagnose(mv42_dir=mv42, out_path=out_file, pinned_hashes=pinned)

            self.assertTrue(out_file.is_file())
            written = json.loads(out_file.read_text(encoding='utf-8'))

            # Set 2 outside decomposition: n=10, both_passing=3, symmetric_outside=4 (both_other=1, both_dropped=2, one_other_one_dropped=1),
            # asymmetric_outside=3 (m_passing_d_outside=2, m_outside_d_passing=1)
            out2 = written['outside_breakdown']['set 2']
            self.assertEqual(out2['n_answered_both'], 10)
            self.assertEqual(out2['both_passing']['count'], 3)
            self.assertEqual(out2['symmetric_outside']['count'], 4)
            self.assertEqual(out2['symmetric_outside']['both_other']['count'], 1)
            self.assertEqual(out2['symmetric_outside']['both_dropped_role']['count'], 2)
            self.assertEqual(out2['symmetric_outside']['one_other_one_dropped']['count'], 1)
            self.assertEqual(out2['asymmetric_outside']['count'], 3)
            self.assertEqual(out2['asymmetric_outside']['m_passing_d_outside']['count'], 2)
            self.assertEqual(out2['asymmetric_outside']['m_outside_d_passing']['count'], 1)

            # Role confusion top pair on set 2 includes role-1 <-> role-12 (count=2)
            top2 = written['role_confusion']['set 2']['top_pairs']
            pair_map = {(p['slot_a'], p['slot_b']): p['total'] for p in top2}
            self.assertEqual(pair_map.get(('role-1', 'role-12')), 2)

            # Mark-2 diagnosis captures asymmetric threshold (M=4 vs D=1 on set 2)
            m2 = written['mark2_diagnosis']
            self.assertEqual(m2['set 2']['contingency']['both_yes'], 1)
            self.assertEqual(m2['set 2']['contingency']['m_yes_d_no'], 3)
            self.assertEqual(m2['set 2']['contingency']['m_no_d_yes'], 0)
            self.assertGreater(m2['set 2']['rate_ratio_M_over_D'], 2.0)

            # Candidate failure modes include asymmetric_threshold for mark-2
            by_slot = {c['slot']: c for c in written['candidates']}
            self.assertIn('asymmetric_threshold', by_slot['mark-2']['failure_modes'])
            self.assertEqual(by_slot['role-3']['failure_modes'], [])

            # ZERO candidate names leaked into written JSON or stdout summary
            serialized = json.dumps(written) + json.dumps(result) + buf.getvalue()
            for secret_name in ('SynthRoleOne', 'SynthRoleThree', 'SynthRoleTwelve', 'SynthMarkOne', 'SynthMarkTwo'):
                self.assertNotIn(secret_name, serialized)

    def test_refuses_tampered_mv42_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mv42, pinned = _make_synthetic_mv42(root)
            # Tamper with results.json after pinning
            (mv42 / 'results.json').write_text('{"tampered": true}', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                diag.diagnose(mv42_dir=mv42, out_path=root / 'out.json', pinned_hashes=pinned)
            self.assertIn('refused', str(ctx.exception).lower())

    def test_refuses_missing_mv42_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mv42, pinned = _make_synthetic_mv42(root)
            (mv42 / 'revisions.json').unlink()
            with self.assertRaises(SystemExit) as ctx:
                diag.diagnose(mv42_dir=mv42, out_path=root / 'out.json', pinned_hashes=pinned)
            self.assertIn('refused', str(ctx.exception).lower())


if __name__ == '__main__':
    unittest.main()
