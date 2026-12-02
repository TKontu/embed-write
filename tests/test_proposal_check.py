"""LLM-built synthetic fixtures; no private corpus access."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.splits import split_documents


class ProposalCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.corpus = self.root / 'corpus'
        self.corpus.mkdir()
        ids = [f'private-folder/private-document-{i}.md' for i in range(8)]
        split = split_documents(ids, 0.5, 0)
        self.train = sorted(split.train_ids)
        self.test = sorted(split.test_ids)
        self.genre = {'genre': 'Private synthetic reports', 'version': 1,
                      'description': 'A synthetic kind of report.', 'moves': [],
                      'legend': {'colors': {}, 'other': '#888888'},
                      '_evidence': {'sentences_labelled': 100, 'documents': 4,
                                    'other_count': 10, 'method': 'Synthetic counts'}}
        self.prov = {'corpus': str(self.corpus), 'examples': []}
        bodies = {d: [] for d in ids}
        for i in range(3):
            mid = f'private-move-{i}'
            texts = [f'The synthetic instrument records signal {i} during phase {j}.'
                     for j in range(3)]
            self.genre['moves'].append({
                'id': mid, 'name': f'Private move name {i}',
                'definition': 'Records a synthetic measurement.',
                'when_to_use': 'When describing measurements.',
                'differs_from': [{'move': 'other', 'how': 'Provides measurements.'}],
                'near_miss_why': 'Describes a different function.',
                'positive_examples': texts[:2], 'near_miss': texts[2],
                '_evidence': {'count': 30, 'of': 100, 'documents': 2,
                              'of_documents': 4, 'position_bins': [3] * 10,
                              'basis': 'Synthetic labels'}})
            self.genre['legend']['colors'][mid] = '#112233'
            for j, text in enumerate(texts):
                doc = self.train[j % 2]
                bodies[doc].append(text)
                self.prov['examples'].append({'move': mid, 'kind': 'positive' if j < 2 else 'near_miss',
                                              'text': text, 'doc_id': doc})
        for doc, texts in bodies.items():
            path = self.corpus / doc
            path.parent.mkdir(exist_ok=True)
            path.write_text('\n\n'.join(texts), encoding='utf-8')
        self.gpath = self.root / 'proposal.json'
        self.ppath = self.root / 'provenance.json'
        self.out = self.root / 'counts.json'

    def run_check(self, expected=0, failed=None, extra=()):
        self.gpath.write_text(json.dumps(self.genre), encoding='utf-8')
        self.ppath.write_text(json.dumps(self.prov), encoding='utf-8')
        proc = subprocess.run([sys.executable, '-m', 'experiments.proposal_check',
                               str(self.gpath), '--provenance', str(self.ppath),
                               '--corpus', str(self.corpus), '--json', str(self.out), *extra],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, expected, proc.stdout + proc.stderr)
        output = proc.stdout + proc.stderr
        if self.out.exists():
            output += self.out.read_text()
        for secret in [self.genre['genre'], *self.train, *self.test,
                       *[m['name'] for m in self.genre['moves']],
                       *[e['text'] for e in self.prov['examples']]]:
            self.assertNotIn(secret, output)
        if failed:
            self.assertIn(f'{failed}: fail', proc.stdout)
        return json.loads(self.out.read_text()) if self.out.exists() else proc

    def test_optional_comment_contract(self):
        mid = self.genre['moves'][0]['id']
        valid = {
            '_procedure': [{'ask': 'Is it observed?', 'then': mid},
                           {'ask': 'Otherwise', 'then': 'other'}],
            '_supersedes': {'what': 'Earlier proposal', 'why': 'Clearer classes.',
                'moves': [{'name': 'Earlier class', 'of': 3,
                          'went_to': [{'move': mid, 'count': 2}, {'move': 'other', 'count': 1}]}]},
        }
        self.genre.update(valid)
        self.genre['_evidence']['reliability'] = {
            'labellers': 3, 'per_class': [{'move': mid, 'agree': 2, 'of': 3}]}
        self.genre['_evidence']['largest_share_note'] = 'Description is common.'
        self.run_check()
        for key, bad in [('_procedure', None), ('_procedure', []),
                         ('_procedure', [{'ask': 'Question?', 'then': []}] * 2),
                         ('_procedure', [{'ask': '', 'then': mid}] * 2),
                         ('_procedure', [{'ask': 'Question?', 'then': 'missing'}] * 2),
                         ('_supersedes', None),
                         ('_supersedes', {'what': 'Earlier', 'why': 'Reason', 'moves': [
                             {'name': 'Old', 'of': 3, 'went_to': [{'move': mid, 'count': 2}]}]})]:
            with self.subTest(key=key, bad=bad):
                self.genre[key] = bad
                self.run_check(1, 'evidence')
                self.genre[key] = valid[key]
        reliability = self.genre['_evidence']['reliability']
        for field, bad in [('labellers', True), ('labellers', 0), ('per_class', None),
                           ('per_class', [{'move': mid, 'agree': 4, 'of': 3}]),
                           ('per_class', [{'move': [], 'agree': 0, 'of': 0}]),
                           ('per_class', [{'move': 'missing', 'agree': 0, 'of': 0}])]:
            old = reliability[field]
            reliability[field] = bad
            self.run_check(1, 'evidence')
            reliability[field] = old
        self.genre['_evidence']['largest_share_note'] = 7
        self.run_check(1, 'evidence')

    def test_max_share_override_and_bounds(self):
        for move, count in zip(self.genre['moves'], (50, 20, 20)):
            move['_evidence'].update(count=count, position_bins=[count // 10] * 10)
        self.run_check(1, 'evidence')
        self.run_check(extra=['--max-share', '0.5'])
        for value in ('nan', 'inf', '-0.1', '1.1'):
            self.run_check(2, extra=['--max-share', value])

    def test_command_is_available(self):
        self.assertIsNotNone(importlib.util.find_spec('experiments.proposal_check'))

    def test_complete_proposal_passes(self):
        report = self.run_check()
        self.assertEqual(len(report['checks']), 8)
        self.assertEqual(report['checks']['provenance']['exact'], 9)

    def test_schema_and_todo_fail(self):
        self.genre['_note'] = 'TODO'
        self.run_check(1, 'schema')

    def test_invalid_genre_fails_without_exposing_validation_error(self):
        self.genre['version'] = 0
        self.run_check(1, 'schema')

    def test_scaffold_name_fails(self):
        self.genre['genre'] = 'candidate-3'
        self.run_check(1, 'identity')

    def test_description_required(self):
        del self.genre['description']
        self.run_check(1, 'identity')

    def test_move_contract_required(self):
        for field in ('when_to_use', 'differs_from', 'near_miss_why'):
            with self.subTest(field=field):
                value = self.genre['moves'][0].pop(field)
                self.run_check(1, 'moves')
                self.genre['moves'][0][field] = value

    def test_differs_from_must_name_another_move(self):
        self.genre['moves'][0]['differs_from'][0]['move'] = 'private-move-0'
        self.run_check(1, 'moves')

    def test_missing_provenance(self):
        self.prov['examples'].pop()
        self.run_check(1, 'provenance')

    def test_substring_and_absent_are_not_sentences(self):
        entry = self.prov['examples'][0]
        text = entry['text']
        path = self.corpus / entry['doc_id']
        path.write_text(path.read_text().replace(text, 'Before ' + text.lower()))
        self.run_check(1, 'provenance')
        path.write_text(path.read_text().replace('Before ' + text.lower(), 'Before ' + text))
        report = self.run_check(1, 'provenance')
        self.assertEqual(report['checks']['provenance']['substring'], 1)

    def test_whitespace_normalisation(self):
        entry = self.prov['examples'][0]
        path = self.corpus / entry['doc_id']
        path.write_text(path.read_text().replace(entry['text'], entry['text'].replace(' ', '  ')))
        self.run_check()

    def test_positive_document_diversity(self):
        entry = self.prov['examples'][1]
        entry['doc_id'] = self.train[0]
        with (self.corpus / self.train[0]).open('a') as fh:
            fh.write('\n\n' + entry['text'])
        self.run_check(1, 'diversity')

    def test_cross_move_duplicate(self):
        self.genre['moves'][1]['positive_examples'][0] = self.genre['moves'][0]['positive_examples'][0]
        self.run_check(1, 'diversity')

    def test_near_miss_positive_overlap(self):
        self.genre['moves'][0]['near_miss'] = self.genre['moves'][0]['positive_examples'][0]
        self.run_check(1, 'diversity')

    def test_test_document_leaks(self):
        entry = self.prov['examples'][0]
        entry['doc_id'] = self.test[0]
        (self.corpus / self.test[0]).write_text(entry['text'])
        self.run_check(1, 'leakage')

    def test_evidence_contract(self):
        for value in (None, {}, {'count': True}):
            with self.subTest(value=value):
                self.genre['moves'][0]['_evidence'] = value
                self.run_check(1, 'evidence')

    def test_evidence_bins_totals_and_shares(self):
        evidence = self.genre['moves'][0]['_evidence']
        for field, value in [('position_bins', [True] * 10), ('of', 99),
                             ('basis', ''), ('count', 41)]:
            with self.subTest(field=field):
                old = evidence[field]
                evidence[field] = value
                self.run_check(1, 'evidence')
                evidence[field] = old
        self.genre['_evidence']['other_count'] = 16
        self.run_check(1, 'evidence')

    def test_example_length(self):
        self.genre['moves'][0]['positive_examples'][0] = 'Too short.'
        self.run_check(1, 'length')

    def test_traversal_and_external_symlinks_are_not_read(self):
        self.prov['examples'][0]['doc_id'] = '../outside.md'
        self.run_check(1, 'provenance')
        external = self.root / 'outside.md'
        external.write_text(self.prov['examples'][0]['text'])
        doc = self.corpus / self.train[0]
        doc.unlink()
        doc.symlink_to(external)
        self.prov['examples'][0]['doc_id'] = self.train[0]
        self.run_check(1, 'provenance')

    def test_input_errors_are_fixed_and_private(self):
        from experiments.proposal_check import main
        for args in ([str(self.gpath)], ['--secret-argument'],
                     [str(self.gpath), '--provenance', str(self.ppath), '--corpus', str(self.corpus)]):
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main(args)
            self.assertEqual(code, 2)
            self.assertEqual(stdout.getvalue() + stderr.getvalue(), 'proposal_check: input_error\n')
        self.run_check()
        with patch('pathlib.Path.open', side_effect=PermissionError('private error')):
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main([str(self.gpath), '--provenance', str(self.ppath), '--corpus', str(self.corpus)])
            self.assertEqual(code, 2)
            self.assertEqual(stdout.getvalue() + stderr.getvalue(), 'proposal_check: input_error\n')


if __name__ == '__main__':
    unittest.main()
