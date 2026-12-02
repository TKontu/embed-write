"""LLM-built synthetic review import checks; no private data."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from service.genre import load_genre, version_key, check_version_bump
from service.annotation_store import AnnotationStore
from experiments.annotate import labels_for_pass

FIXTURE = Path(__file__).parent / 'fixtures/genre_synthetic.json'


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.genre = self.root / 'genre.json'
        self.genre.write_bytes(FIXTURE.read_bytes())
        self.original = load_genre(self.genre)
        self.answers = self.root / 'answers.json'
        self.store = self.root / 'labels.jsonl'

    def run_import(self, kind, answer, ok=True, extra=()):
        self.answers.write_text(json.dumps({kind if kind == 'genre-moves' else 'labels-first': answer}))
        cmd = [sys.executable, '-m', 'service.review_import',
               'genre' if kind == 'genre-moves' else 'labels', '--root', str(self.root),
               '--genre', str(self.genre)]
        if kind != 'genre-moves':
            cmd += ['--store', str(self.store)]
        result = subprocess.run(cmd + list(extra), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0 if ok else 2, result.stderr)
        return result

    def test_genre_changes_once_and_preserves_comments(self):
        answer = {'genre': copy.deepcopy(self.original)}
        answer['genre']['moves'][0]['name'] = 'Revised name'
        self.run_import('genre-moves', answer)
        changed = load_genre(self.genre)
        self.assertEqual(changed['version'], 2)
        self.assertEqual(changed['_note'], self.original['_note'])
        check_version_bump(self.original, changed)
        self.run_import('genre-moves', answer)
        self.assertEqual(load_genre(self.genre), changed)

    def test_proposal_comments_survive_edits_and_drop_removed_references(self):
        g = self.original
        g['_procedure'] = [{'ask': 'Observed?', 'then': 'alpha'},
                           {'ask': 'Reasoned?', 'then': 'beta'},
                           {'ask': 'Otherwise', 'then': 'other'}]
        g['_supersedes'] = {'what': 'Earlier', 'why': 'Clearer.', 'moves': [
            {'name': 'Old', 'of': 3, 'went_to': [{'move': 'alpha', 'count': 1},
                                               {'move': 'beta', 'count': 2}]}]}
        g['_evidence'] = {'largest_share_note': 'Common.', 'reliability': {
            'labellers': 3, 'per_class': [{'move': 'alpha', 'agree': 1, 'of': 2},
                                        {'move': 'beta', 'agree': 2, 'of': 2}]}}
        self.genre.write_text(json.dumps(g))
        answer = copy.deepcopy(g)
        answer['moves'] = [answer['moves'][0]]
        answer['moves'][0]['name'] = 'Renamed class'
        del answer['legend']['colors']['beta']
        if 'dark' in answer['legend']:
            del answer['legend']['dark']['colors']['beta']
        for key in ('_procedure', '_supersedes', '_evidence'):
            del answer[key]
        self.run_import('genre-moves', {'genre': answer})
        new = load_genre(self.genre)
        self.assertEqual([x['then'] for x in new['_procedure']], ['alpha', 'other'])
        self.assertEqual(new['_supersedes']['moves'][0]['went_to'], [{'move': 'alpha', 'count': 1}])
        self.assertEqual(new['_supersedes']['moves'][0]['of'], 3)  # historical denominator
        self.assertEqual(new['_evidence']['reliability']['labellers'], 3)
        self.assertEqual(len(new['_evidence']['reliability']['per_class']), 1)
        self.assertEqual(new['_evidence']['largest_share_note'], 'Common.')

    def test_invalid_genre_is_atomic(self):
        old = self.genre.read_bytes()
        self.run_import('genre-moves', {'genre': dict(self.original, moves=[])}, False)
        self.assertEqual(self.genre.read_bytes(), old)

    def answer(self):
        return {'version_key': version_key(self.original), 'annotator': 'EXPERT',
                'pass': 'first', 'labels': {'s1': {'label': 'alpha', 'doc_id': 'a.md',
                'section_type': 'unknown', 'timestamp': '2026-12-01T00:00:00Z'}}}

    def test_labels_idempotent_and_undo(self):
        answer = self.answer()
        self.run_import('labels', answer)
        saved = self.store.read_bytes()
        self.run_import('labels', answer)
        self.assertEqual(self.store.read_bytes(), saved)
        records = labels_for_pass(AnnotationStore(self.store), self.original, 'first')
        self.assertEqual(records[0]['label'], 'alpha')
        answer['labels']['s1'].pop('label')
        answer['labels']['s1']['retracted'] = True
        self.run_import('labels', answer)
        self.assertEqual(labels_for_pass(AnnotationStore(self.store), self.original, 'first'), [])
        saved = self.store.read_bytes()
        self.run_import('labels', answer)
        self.assertEqual(self.store.read_bytes(), saved)
        self.assertTrue(AnnotationStore(self.store).history('s1')[-1]['retracted'])

    def test_version_mismatch_and_invalid_batch_write_nothing(self):
        answer = self.answer()
        answer['version_key']['genre_version'] += 1
        self.run_import('labels', answer, False)
        self.assertFalse(self.store.exists())
        answer = self.answer()
        answer['labels']['s2'] = dict(answer['labels']['s1'], label='bogus')
        self.run_import('labels', answer, False)
        self.assertFalse(self.store.exists())

    def test_out_path_reimport_does_not_increment_again(self):
        from service.review_import import import_genre
        out = self.root / 'out.json'
        changed = copy.deepcopy(self.original)
        changed['genre'] = 'Renamed'
        del changed['_note']
        first = import_genre({'genre': changed}, self.genre, out)
        second = import_genre({'genre': changed}, self.genre, out)
        self.assertEqual(first, second)
        self.assertEqual(second['version'], 2)
        self.assertIn('_note', second)
        self.assertEqual(load_genre(self.genre), self.original)

    def test_repeat_and_other_annotator_remain_separate(self):
        from service.review_import import import_labels
        store = AnnotationStore(self.store)
        answer = self.answer()
        import_labels(answer, self.original, store, 'first')
        answer['pass'] = 'repeat'
        answer['labels']['s1']['label'] = 'beta'
        import_labels(answer, self.original, store, 'repeat')
        answer['annotator'] = 'SECOND'
        import_labels(answer, self.original, store, 'repeat')
        self.assertEqual(labels_for_pass(store, self.original, 'first')[0]['label'], 'alpha')
        self.assertEqual(len(labels_for_pass(store, self.original, 'repeat')), 2)

    def test_blank_examples_dropped_and_error_names_field(self):
        answer = {'genre': copy.deepcopy(self.original)}
        answer['genre']['moves'][0]['positive_examples'] += ['', '   ']
        self.run_import('genre-moves', answer)
        self.assertNotIn('', [e.strip() for m in load_genre(self.genre)['moves']
                              for e in m['positive_examples']])
        answer['genre']['moves'][1]['positive_examples'] = ['only one', ' ']
        result = self.run_import('genre-moves', answer, False)
        self.assertIn('import refused: moves[1].positive_examples:', result.stderr)
        self.assertNotIn('only one', result.stderr)

    def test_success_prints_counts(self):
        self.assertIn('1 label', self.run_import('labels', self.answer()).stdout)
        answer = {'genre': copy.deepcopy(self.original)}
        answer['genre']['genre'] = 'Renamed'
        out = self.run_import('genre-moves', answer).stdout
        self.assertIn('placeholder field(s) remain', out)

    def test_labels_checked_against_manifest(self):
        manifest = self.root / 'manifest.json'
        entry = {'sentence_id': 's1', 'doc_id': 'a.md', 'section_type': 'unknown'}
        manifest.write_text(json.dumps({'entries': [entry]}))
        self.run_import('labels', self.answer(), extra=['--manifest', str(manifest)])
        for bad in (dict(entry, sentence_id='other'), dict(entry, doc_id='b.md'),
                    dict(entry, section_type='methods')):
            manifest.write_text(json.dumps({'entries': [bad]}))
            store = self.root / 'fresh.jsonl'
            self.store = store
            self.run_import('labels', self.answer(), False, ['--manifest', str(manifest)])
            self.assertFalse(store.exists())

    def test_non_object_manifest_label_is_clean(self):
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'entries': [{'sentence_id': 's1'}]}))
        for value in (None, [], 'private-value', 1):
            answer = self.answer()
            answer['labels']['s1'] = value
            result = self.run_import('labels', answer, False, ['--manifest', str(manifest)])
            self.assertNotIn('Traceback', result.stderr)
            self.assertNotIn('private-value', result.stderr)
        self.assertFalse(self.store.exists())

    def test_manifest_respects_repeat_subset(self):
        from service.review_import import import_labels
        answer = self.answer()
        answer['pass'] = 'repeat'
        manifest = {'entries': [dict(answer['labels']['s1'], sentence_id='s1')], 'repeat': []}
        with self.assertRaises(ValueError):
            import_labels(answer, self.original, AnnotationStore(self.store), 'repeat', manifest)
        self.assertFalse(self.store.exists())
        manifest['repeat'] = ['s1']
        self.assertEqual(import_labels(answer, self.original, AnnotationStore(self.store),
                                       'repeat', manifest), 1)

    def test_manifest_file_size_bound(self):
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'entries': [], 'padding': 'x' * (4 * 1024 * 1024)}))
        answer = self.answer()
        answer['labels'] = {}
        result = self.run_import('labels', answer, False, ['--manifest', str(manifest)])
        self.assertNotIn('Traceback', result.stderr)
        self.assertFalse(self.store.exists())

    def test_genre_errors_do_not_echo_ids_or_headings(self):
        for kind in ('move', 'section', 'heading', 'dark'):
            genre = copy.deepcopy(self.original)
            secret = 'private-synthetic-marker'
            if kind == 'move':
                for move in genre['moves']:
                    move['id'] = secret
            elif kind in ('section', 'heading'):
                genre['section_types'] = [
                    {'id': secret, 'name': 'One', 'headings': [secret]},
                    {'id': secret if kind == 'section' else 'second',
                     'name': 'Two', 'headings': [secret]}]
            else:
                genre['legend']['dark'] = copy.deepcopy(genre['legend'])
                genre['legend']['dark']['colors'][secret] = '#000000'
            with self.subTest(kind=kind):
                result = self.run_import('genre-moves', {'genre': genre}, False)
                self.assertNotIn(secret, result.stderr)
                self.assertIn('import refused:', result.stderr)

    def test_atomic_write_preserves_mode(self):
        from service.review_import import atomic_write
        target = self.root / 'm.txt'
        target.write_text('x')
        target.chmod(0o640)
        atomic_write(target, 'y')
        self.assertEqual(target.stat().st_mode & 0o777, 0o640)


class ProposalImportTests(unittest.TestCase):
    def test_accepted_proposal_preserves_contract_and_evidence(self):
        from service.review_import import import_genre
        fixture = Path('tests/fixtures/genre_proposal_synthetic.json')
        genre = json.loads(fixture.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'genre.json'
            result = import_genre({'genre': genre, 'accepted': True}, fixture, out)
            self.assertEqual(result, genre)
            genre['moves'][0]['when_to_use'] = 'Edited synthetic guidance.'
            result = import_genre({'genre': genre, 'accepted': False}, fixture, out)
            self.assertEqual(result['moves'], genre['moves'])
            self.assertEqual(result['_evidence'], genre['_evidence'])
            self.assertEqual(result['version'], 2)
