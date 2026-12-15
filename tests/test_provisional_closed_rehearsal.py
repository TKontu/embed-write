"""Tests for MV-61 step 1: provisional-scheme closed-labelling rehearsal freeze (zero model requests)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from experiments import closed_labelling as cl
from experiments import provisional_closed_rehearsal as pcr


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')
    return _sha(path)


def _make_fixture(tmp: Path, *, fewer_examples: bool = False):
    """Build an invented, self-contained upstream fixture under tmp/output/moves/."""
    root = tmp / 'output'
    moves = root / 'moves'

    # Invented doc IDs and secret sentinel strings that must NEVER appear in preregistration or stdout
    secret_role_names = ['AlphaRoleSentinel', 'BetaRoleSentinel']
    secret_mark_names = ['GammaMarkSentinel']
    secret_doc_prefix = 'SECRET_DOC_TOKEN_'
    secret_text_token = 'SECRET_CORPUS_PHRASE_XYZ'

    # 6 discovery docs (5 eligible + 1 in MV-33), 2 test-half docs (1 in MV-43), 1 extra MV-42 doc
    disc_docs = [f'{secret_doc_prefix}D{i}' for i in range(1, 7)]  # D1..D5 eligible, D6 in MV-33
    test_docs = [f'{secret_doc_prefix}T1', f'{secret_doc_prefix}T2']
    mv42_extra_doc = f'{secret_doc_prefix}M42'

    # Build stretches:
    # MV-40 discovery drawn: 2 stretches from D1
    mv40_drawn = [
        {'section': [disc_docs[0], 's0'], 'start': 0, 'end': 4},
        {'section': [disc_docs[0], 's1'], 'start': 0, 'end': 4},
    ]
    # MV-56 drawn: 1 stretch from D1
    mv56_drawn = [
        {'section': [disc_docs[0], 's2'], 'start': 0, 'end': 4},
    ]
    # Unread stretches after MV-56 stop (mix of excluded and eligible):
    # - D6 (MV-33 doc) -> excluded at doc level
    # - T1 (test-half doc) -> excluded at doc level
    # - M42 (MV-42 doc) -> excluded at doc level
    # - D1/s0 [0,4] (MV-40 stretch) -> excluded at stretch level
    # - D1/s2 [0,4] (MV-56 stretch) -> excluded at stretch level
    # - D2/s_mv51 (MV-51 section) -> excluded at section level
    # - D2/s_mv37 (MV-37 section) -> excluded at section level
    # - Eligible stretches across D1..D5 (each 6 sentences -> 5 docs * 2 stretches * 6 = 60 sentences)
    unread_after_mv56 = [
        {'section': [disc_docs[5], 's0'], 'start': 0, 'end': 5},       # MV-33 doc
        {'section': [test_docs[0], 's0'], 'start': 0, 'end': 5},       # test-half / MV-43 doc
        {'section': [mv42_extra_doc, 's0'], 'start': 0, 'end': 5},     # MV-42 doc
        {'section': [disc_docs[0], 's0'], 'start': 0, 'end': 4},       # MV-40 drawn stretch
        {'section': [disc_docs[0], 's2'], 'start': 0, 'end': 4},       # MV-56 drawn stretch
        {'section': [disc_docs[1], 's_mv51'], 'start': 0, 'end': 5},   # MV-51 section
        {'section': [disc_docs[1], 's_mv37'], 'start': 0, 'end': 5},   # MV-37 section
    ]
    eligible_stretches = []
    for i in range(5):
        doc = disc_docs[i]
        eligible_stretches.append({'section': [doc, 'sa'], 'start': 0, 'end': 6})
        eligible_stretches.append({'section': [doc, 'sb'], 'start': 0, 'end': 6})
    unread_after_mv56.extend(eligible_stretches)

    mv40_disc_order = mv40_drawn + mv56_drawn + unread_after_mv56
    mv56_disc_order = mv56_drawn + unread_after_mv56
    mv40_test_order = [
        {'section': [test_docs[0], 't0'], 'start': 0, 'end': 6},
        {'section': [test_docs[1], 't0'], 'start': 0, 'end': 6},
    ]

    hashes = {}
    hashes['mv40-r313/freeze.json'] = _write_json(moves / 'mv40-r313/freeze.json', {
        'row': 'MV-40',
        'discovery': {'drawn': len(mv40_drawn), 'order': mv40_disc_order},
        'test': {'drawn': 1, 'order': mv40_test_order},
    })
    hashes['mv56-r313/freeze.json'] = _write_json(moves / 'mv56-r313/freeze.json', {
        'row': 'MV-56',
        'discovery': {'drawn': len(mv56_drawn), 'order': mv56_disc_order},
    })
    hashes['mv33-r313/freeze.json'] = _write_json(moves / 'mv33-r313/freeze.json', {
        'row': 'MV-33',
        'sections': [{'key': [disc_docs[5], 's0'], 'sentences': 5}],
    })
    hashes['mv51-r313/freeze.json'] = _write_json(moves / 'mv51-r313/freeze.json', {
        'row': 'MV-51',
        'sections': [{'section': [disc_docs[1], 's_mv51'], 'sentences': 5}],
    })
    hashes['mv37-r313/freeze.json'] = _write_json(moves / 'mv37-r313/freeze.json', {
        'row': 'MV-37',
        'sections': [{'section': [disc_docs[1], 's_mv37'], 'sentences': 5}],
    })
    hashes['mv42-r313/freeze.json'] = _write_json(moves / 'mv42-r313/freeze.json', {
        'row': 'MV-42',
        'inputs_sha256': {
            'mv40_freeze': hashes['mv40-r313/freeze.json'],
            'mv33_freeze': hashes['mv33-r313/freeze.json'],
        },
        'texts': {'other': 'Use other when no role fits the sentence.'},
        'sections': [{'section': [mv42_extra_doc, 's0']}],
    })
    hashes['mv42-r313/list.json'] = _write_json(moves / 'mv42-r313/list.json', {
        'row': 'MV-42',
        'examples': False,
        'roles': [
            {'number': 1, 'kind': 'role', 'name': secret_role_names[0], 'definition': 'Original alpha def.', 'test': 'Alpha test.'},
            {'number': 2, 'kind': 'role', 'name': secret_role_names[1], 'definition': 'Old beta def.', 'test': 'Old beta test.'},
            {'number': 3, 'kind': 'role', 'name': 'DroppedRole', 'definition': 'Drop def.', 'test': 'Drop test.'},
        ],
        'marks': [
            {'number': 1, 'kind': 'mark', 'name': secret_mark_names[0], 'definition': 'Gamma def.', 'test': 'Gamma test.',
             'no': 'Answer no if gamma is absent.', 'source': 'list 1'},
            {'number': 2, 'kind': 'mark', 'name': 'DroppedMark', 'definition': 'Drop mark.', 'test': 'Drop mark test.',
             'no': 'No.', 'source': 'list 1'},
        ],
    })
    hashes['mv42-r313/revisions.json'] = _write_json(moves / 'mv42-r313/revisions.json', {
        'row': 'MV-42',
        'stand': [
            {'kind': 'role', 'number': 2, 'new': {'definition': 'Revised beta def.', 'test': 'Revised beta test.'}},
        ],
    })
    hashes['mv42-r313/results.json'] = _write_json(moves / 'mv42-r313/results.json', {
        'row': 'MV-42',
        'candidates': [
            {'kind': 'role', 'number': 1, 'name': secret_role_names[0], 'definition': 'Original alpha def.', 'test': 'Alpha test.', 'outcome': 'passed'},
            {'kind': 'role', 'number': 2, 'name': secret_role_names[1], 'definition': 'Old beta def.', 'test': 'Old beta test.', 'outcome': 'passed after one revision', 'revision': 'stands'},
            {'kind': 'role', 'number': 3, 'name': 'DroppedRole', 'definition': 'Drop def.', 'test': 'Drop test.', 'outcome': 'to be dropped'},
            {'kind': 'mark', 'number': 1, 'name': secret_mark_names[0], 'definition': 'Gamma def.', 'test': 'Gamma test.', 'outcome': 'passed'},
            {'kind': 'mark', 'number': 2, 'name': 'DroppedMark', 'definition': 'Drop mark.', 'test': 'Drop mark test.', 'outcome': 'to be dropped'},
        ],
    })

    # MV-43 freeze with 3 examples per passing role and mark (or 1 if fewer_examples=True)
    n_ex = 1 if fewer_examples else 3
    mv43_sentences = []
    for k in range(n_ex):
        mv43_sentences.append({'text': f'{secret_text_token} alpha example {k}.', 'role': secret_role_names[0], 'marks': [secret_mark_names[0]]})
        mv43_sentences.append({'text': f'{secret_text_token} beta example {k}.', 'role': secret_role_names[1]})
    hashes['mv43-r313/freeze.json'] = _write_json(moves / 'mv43-r313/freeze.json', {
        'candidates': [
            {'kind': 'role', 'name': secret_role_names[0], 'definition': 'Original alpha def.', 'test': 'Alpha test.'},
            {'kind': 'role', 'name': secret_role_names[1], 'definition': 'Revised beta def.', 'test': 'Revised beta test.'},
            {'kind': 'mark', 'name': secret_mark_names[0], 'definition': 'Gamma def.', 'test': 'Gamma test.'},
        ],
        'sections': [
            {
                'document': test_docs[0],
                'heading': 'Test Heading One',
                'paragraphs': [{'text': ' '.join(s['text'] for s in mv43_sentences), 'sentences': mv43_sentences}],
            },
        ],
    })

    # Build synthetic views and area_of for all sections
    area_of = {doc: f'Area_{(i % 3) + 1}' for i, doc in enumerate(disc_docs)}
    area_of[test_docs[0]] = 'Area_1'
    area_of[test_docs[1]] = 'Area_2'
    area_of[mv42_extra_doc] = 'Area_3'

    def views_loader(_root, keys):
        views = {}
        sizes = {}
        for doc, sec in keys:
            sents = [f'{secret_text_token} sentence {j} of {doc} {sec}.' for j in range(6)]
            views[(doc, sec)] = {
                'heading': f'Heading {sec}',
                'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
            }
            sizes[(doc, sec)] = len(sents)
        return views, area_of, sizes

    secrets = secret_role_names + secret_mark_names + [secret_doc_prefix, secret_text_token]
    return root, hashes, views_loader, secrets, disc_docs[:5]


class TestProvisionalClosedRehearsal(unittest.TestCase):
    def test_scheme_applies_revision_and_validates_with_check_scheme(self):
        with tempfile.TemporaryDirectory() as td:
            root, hashes, _, _, _ = _make_fixture(Path(td))
            upstream, _ = pcr.load_verified(root, hashes)
            scheme, meta = pcr.build_scheme(
                upstream['mv42-r313/results.json'],
                upstream['mv42-r313/list.json'],
                upstream['mv42-r313/revisions.json'],
                upstream['mv42-r313/freeze.json'],
                upstream['mv43-r313/freeze.json'],
            )
            cl.check_scheme(scheme)
            self.assertEqual(len(scheme['roles']), 2)
            self.assertEqual(len(scheme['marks']), 1)
            # Standing revision must be used for role-2
            self.assertEqual(scheme['roles'][1]['definition'], 'Revised beta def.')
            self.assertEqual(scheme['roles'][1]['test'], 'Revised beta test.')
            # Strictly 2 to 3 examples per role and mark
            for r in scheme['roles']:
                self.assertIn(len(r['examples']), (2, 3))
            for m in scheme['marks']:
                self.assertIn(len(m['examples']), (2, 3))
            self.assertEqual(meta['revised_slots'], ['role-2'])

    def test_scheme_refuses_too_few_examples(self):
        with tempfile.TemporaryDirectory() as td:
            root, hashes, _, _, _ = _make_fixture(Path(td), fewer_examples=True)
            upstream, _ = pcr.load_verified(root, hashes)
            with self.assertRaises(SystemExit):
                pcr.build_scheme(
                    upstream['mv42-r313/results.json'],
                    upstream['mv42-r313/list.json'],
                    upstream['mv42-r313/revisions.json'],
                    upstream['mv42-r313/freeze.json'],
                    upstream['mv43-r313/freeze.json'],
                )

    def test_strict_exclusions_and_deterministic_draw(self):
        with tempfile.TemporaryDirectory() as td:
            root, hashes, _, _, eligible_docs = _make_fixture(Path(td))
            upstream, _ = pcr.load_verified(root, hashes)
            drawn1, meta1 = pcr.select_stretches(upstream, target_sentences=30)
            drawn2, meta2 = pcr.select_stretches(upstream, target_sentences=30)
            self.assertEqual(drawn1, drawn2)
            self.assertEqual(meta1, meta2)
            # 30 sentences = 5 stretches of 6 sentences (one from each of D1..D5? Wait: order is D1 sa, D1 sb, D2 sa, D2 sb, D3 sa)
            self.assertEqual(sum(x['end'] - x['start'] for x in drawn1), 30)
            # Every drawn doc must be strictly in eligible_docs
            for x in drawn1:
                self.assertIn(x['section'][0], eligible_docs)
            # Verify all exclusion proofs are zero
            for k, v in meta1['overlap_checks'].items():
                self.assertEqual(v, 0, f'overlap check failed for {k}')
            # Excluded counts recorded
            self.assertEqual(meta1['excluded_from_mv56_rest']['mv33_docs'], 1)
            self.assertEqual(meta1['excluded_from_mv56_rest']['test_half_docs'], 1)
            self.assertEqual(meta1['excluded_from_mv56_rest']['mv42_docs'], 1)
            self.assertEqual(meta1['excluded_from_mv56_rest']['mv40_stretches'], 1)
            self.assertEqual(meta1['excluded_from_mv56_rest']['mv56_stretches'], 1)
            self.assertEqual(meta1['excluded_from_mv56_rest']['mv51_sections'], 1)
            self.assertEqual(meta1['excluded_from_mv56_rest']['mv37_sections'], 1)

    def test_end_to_end_freeze_plan_privacy_and_zero_requests(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            root, hashes, views_loader, secrets, _ = _make_fixture(tmp)
            out = tmp / 'output/moves/mv61-r313'
            record = tmp / 'preregistration/provisional_closed_rehearsal.json'
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                result = pcr.freeze(
                    root=root,
                    out=out,
                    record_path=record,
                    target_sentences=54,
                    expected_hashes=hashes,
                    views_loader=views_loader,
                )
            # Private files and plan.json created cleanly
            self.assertTrue((out / 'scheme.json').is_file())
            self.assertTrue((out / 'config.json').is_file())
            self.assertTrue((out / 'sections.jsonl').is_file())
            self.assertTrue((out / 'freeze.json').is_file())
            self.assertTrue((out / 'run' / 'plan.json').is_file())
            # Strictly ZERO model requests: no journal files exist
            self.assertFalse((out / 'run' / 'requests-A.jsonl').exists())
            self.assertFalse((out / 'run' / 'requests-B.jsonl').exists())
            self.assertEqual(result['requests_sent'], 0)
            self.assertTrue(result['provisional_rehearsal'])
            self.assertTrue(result['not_mv44_final_scheme'])

            # Tracked preregistration record and stdout/result contain ZERO secrets
            rec_text = record.read_text(encoding='utf-8')
            res_text = json.dumps(result)
            out_text = buf.getvalue()
            for secret in secrets:
                self.assertNotIn(secret, rec_text, f'secret leaked into preregistration: {secret}')
                self.assertNotIn(secret, res_text, f'secret leaked into return value: {secret}')
                self.assertNotIn(secret, out_text, f'secret leaked into stdout: {secret}')

            # Re-running freeze must refuse to overwrite
            with self.assertRaises(SystemExit):
                pcr.freeze(
                    root=root,
                    out=out,
                    record_path=record,
                    target_sentences=54,
                    expected_hashes=hashes,
                    views_loader=views_loader,
                )

    def test_refuses_missing_or_tampered_upstream_hash(self):
        with tempfile.TemporaryDirectory() as td:
            root, hashes, _, _, _ = _make_fixture(Path(td))
            # Tamper with one file
            p = root / 'moves/mv43-r313/freeze.json'
            p.write_text(p.read_text(encoding='utf-8') + '\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                pcr.load_verified(root, hashes)
            # Delete one file
            p.unlink()
            with self.assertRaises(SystemExit):
                pcr.load_verified(root, hashes)


if __name__ == '__main__':
    unittest.main()
