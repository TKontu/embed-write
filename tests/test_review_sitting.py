"""LLM-built synthetic sitting; no server or private inputs."""
import contextlib
import errno
import fcntl
import hashlib
import io
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from service import review_sitting, review_pages, review_import
from experiments import annotation_sample
from service.genre import load_genre, version_key
from service.genre_scaffold import placeholders

FIXTURE = Path(__file__).parent / 'fixtures/genre_synthetic.json'


class SittingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / 'review'
        self.sitting = self.base / 'sitting'
        self.corpus = self.base / 'corpus'
        self.corpus.mkdir()
        for i in range(8):
            (self.corpus / f'{i}.md').write_text(
                '# Secret heading\n\nSynthetic private sentence one. Synthetic private sentence two.')
        self.answers = {}

    def argv(self, *extra):
        return ['advance', '--root', str(self.root), '--sitting', str(self.sitting),
                '--corpus', str(self.corpus), '--genre-draft', str(FIXTURE),
                '--n', '4', '--max-per-document', '2', '--repeat-fraction', '0.5', *extra]

    def run_step(self, *extra, command='advance'):
        args = self.argv(*extra)
        args[0] = command
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            result = review_sitting.main(args)
        return result, out.getvalue()

    def save(self, page, answer):
        self.root.mkdir(exist_ok=True)
        self.answers[page] = answer
        (self.root / 'answers.json').write_text(json.dumps(self.answers))

    def prepare(self):
        self.run_step()
        self.save('genre-moves', {'genre': load_genre(FIXTURE)})
        self.run_step()

    def labels(self, pass_name='first', n=None):
        manifest = json.loads((self.sitting / 'manifest.json').read_text())
        entries = manifest['entries']
        if pass_name == 'repeat':
            entries = [e for e in entries if e['sentence_id'] in manifest['repeat']]
        if n is not None:
            entries = entries[:n]
        return {'version_key': version_key(load_genre(self.sitting / 'genre.json')),
                'annotator': 'EXPERT', 'pass': pass_name,
                'labels': {e['sentence_id']: dict(doc_id=e['doc_id'],
                    section_type=e['section_type'], label='alpha', timestamp='2026-12-01T00:00:00Z')
                    for e in entries}}

    def digest(self):
        return {str(p.relative_to(self.base)): (hashlib.sha256(p.read_bytes()).hexdigest(),
                p.stat().st_mtime_ns) for p in self.base.rglob('*') if p.is_file()}

    def test_supersede_dry_run_and_go_preserve_history(self):
        self.prepare()
        self.save('labels-first', self.labels(n=1))
        self.save('unrelated', {'keep': True})
        self.run_step()
        before = self.digest()
        code, out = self.run_step('--as', 'retired', command='supersede')
        self.assertEqual(code, 0, out)
        self.assertEqual(before, self.digest())
        saved = (self.root / 'answers.json').read_bytes()
        files = {p.relative_to(self.sitting): p.read_bytes()
                 for p in self.sitting.rglob('*') if p.is_file()}
        code, out = self.run_step('--as', 'retired', '--go', command='supersede')
        self.assertEqual(code, 0, out)
        self.assertNotIn('Secret', out)
        self.assertFalse(self.sitting.exists())
        for path, data in files.items():
            self.assertEqual((self.base / 'retired' / path).read_bytes(), data)
        history = list((self.root / 'history').glob('*superseded*'))
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].read_bytes(), saved)
        self.assertEqual(json.loads((self.root / 'answers.json').read_text()), {'unrelated': {'keep': True}})
        pages = json.loads((self.root / 'pages.json').read_text())
        self.assertFalse(any(k.startswith('labels-') for k in pages))
        self.assertEqual(pages['genre-moves'], 'In preparation')
        self.assertTrue((self.root / 'pages/labels-first.html').exists())
        replacement = self.base / 'replacement.json'
        draft = load_genre(FIXTURE)
        draft['genre'] = 'Replacement synthetic reports'
        replacement.write_text(json.dumps(draft))
        self.assertEqual(self.run_step('--genre-draft', str(replacement))[0], 0)
        self.assertEqual(load_genre(self.sitting / 'genre.json')['genre'], draft['genre'])
        self.assertFalse((self.sitting / 'manifest.json').exists())
        self.assertEqual(json.loads((self.root / 'pages.json').read_text())['genre-moves'], 'Genre and moves')

    def test_supersede_existing_lock_supports_nfs_without_changing_bytes(self):
        self.prepare()
        lock_path = self.sitting / '.advance.lock'
        lock_bytes = b'existing lock content\x00\xff\n'
        lock_path.write_bytes(lock_bytes)
        before = self.digest()
        real_flock = fcntl.flock

        def nfs_flock(lock, operation):
            mode = fcntl.fcntl(lock, fcntl.F_GETFL) & os.O_ACCMODE
            if operation & fcntl.LOCK_EX and mode == os.O_RDONLY:
                raise OSError(errno.EBADF, 'synthetic private lock path')
            return real_flock(lock, operation)

        with patch.object(review_sitting.fcntl, 'flock', side_effect=nfs_flock):
            for extra in ((), ('--go',)):
                with self.subTest(extra=extra):
                    code, out = self.run_step('--as', 'retired', *extra, command='supersede')
                    self.assertEqual(code, 0, out)
                    if not extra:
                        self.assertEqual(before, self.digest())
                    folder = self.base / 'retired' if extra else self.sitting
                    self.assertEqual((folder / '.advance.lock').read_bytes(), lock_bytes)

    def test_supersede_io_refusal_is_counts_only(self):
        self.prepare()
        before = self.digest()
        with patch.object(review_sitting.fcntl, 'flock',
                          side_effect=OSError(errno.EBADF, 'PRIVATE /secret/path')):
            code, out = self.run_step('--as', 'retired', command='supersede')
        self.assertEqual(code, 2)
        self.assertEqual(out, 'supersede refused: io_errors=1\n')
        self.assertEqual(before, self.digest())

    def test_supersede_refuses_existing_destination_and_busy_lock(self):
        self.prepare()
        (self.base / 'retired').mkdir()
        before = self.digest()
        self.assertEqual(self.run_step('--as', 'retired', '--go', command='supersede')[0], 2)
        self.assertEqual(before, self.digest())
        with (self.sitting / '.advance.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(self.run_step('--as', 'another', '--go', command='supersede')[0], 75)
        self.assertEqual(before, self.digest())
        for name in ('../escape', '.', 'sitting'):
            self.assertEqual(self.run_step('--as', name, '--go', command='supersede')[0], 2)

    def test_supersede_bad_registry_refuses_before_mutation(self):
        self.prepare()
        (self.root / 'pages.json').write_text('{"bad/id": "Invalid"}')
        before = self.digest()
        self.assertEqual(self.run_step('--as', 'retired', '--go', command='supersede')[0], 2)
        self.assertEqual(before, self.digest())

    def test_supersede_history_failure_leaves_answers_and_sitting(self):
        self.prepare()
        before = self.digest()
        with patch.object(review_sitting.os, 'fsync', side_effect=OSError):
            self.assertEqual(self.run_step('--as', 'retired', '--go', command='supersede')[0], 2)
        after = self.digest()
        self.assertTrue(all(after[k] == v for k, v in before.items()))
        self.assertTrue(self.sitting.exists())

    def _unsafe(self, target):
        """Sitting moved aside while answers.json still holds the genre answer."""
        answers = json.loads((self.root / 'answers.json').read_text())
        return (not self.sitting.exists() and target.exists()) and 'genre-moves' in answers

    def _supersede_failing_at(self, owner, name):
        target = self.base / 'retired'
        real = getattr(owner, name)
        seen = []

        def boom(*a, **k):
            seen.append(self._unsafe(target))
            raise OSError('injected')
        with patch.object(owner, name, boom):
            code = self.run_step('--as', 'retired', '--go', command='supersede')[0]
        self.assertEqual(code, 2)
        self.assertFalse(self._unsafe(target))
        return real

    def test_supersede_failure_at_each_step_is_safe_and_resumable(self):
        steps = [(review_sitting, '_strip_answers'), (review_sitting, '_unregister_labels'),
                 (review_pages, 'hold'), (review_sitting, '_move_aside')]
        for owner, name in steps:
            with self.subTest(step=name):
                self.tmp.cleanup()
                self.setUp()
                self.prepare()
                self.save('labels-first', self.labels(n=1))
                self.save('unrelated', {'keep': True})
                self.run_step()
                original = (self.root / 'answers.json').read_bytes()
                self._supersede_failing_at(owner, name)
                self.assertFalse(self._unsafe(self.base / 'retired'))
                code, out = self.run_step('--as', 'retired', '--go', command='supersede')
                self.assertEqual(code, 0, out)
                self.assertNotIn('Secret', out)
                self.assertFalse(self.sitting.exists())
                self.assertTrue((self.base / 'retired' / 'manifest.json').exists())
                history = list((self.root / 'history').glob('*superseded*'))
                self.assertEqual([h.read_bytes() for h in history], [original])
                self.assertEqual(json.loads((self.root / 'answers.json').read_text()),
                                 {'unrelated': {'keep': True}})
                pages = json.loads((self.root / 'pages.json').read_text())
                self.assertFalse(any(k.startswith('labels-') for k in pages))
                self.assertEqual(pages['genre-moves'], 'In preparation')
                # Both present is still refused.
                self.sitting.mkdir()
                self.assertEqual(self.run_step('--as', 'retired', '--go', command='supersede')[0], 2)

    def test_supersede_history_failure_then_rerun_keeps_original_copy(self):
        self.prepare()
        original = (self.root / 'answers.json').read_bytes()
        with patch.object(review_sitting, '_strip_answers', side_effect=OSError):
            self.assertEqual(self.run_step('--as', 'retired', '--go', command='supersede')[0], 2)
        self.assertTrue(self.sitting.exists())
        self.assertEqual(self.run_step('--as', 'retired', '--go', command='supersede')[0], 0)
        history = list((self.root / 'history').glob('*superseded*'))
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].read_bytes(), original)

    def test_supersede_without_lock_file_is_not_refused(self):
        self.prepare()
        (self.sitting / '.advance.lock').unlink()
        before = self.digest()
        self.assertEqual(self.run_step('--as', 'retired', command='supersede')[0], 0)
        self.assertEqual(before, self.digest())
        self.assertEqual(self.run_step('--as', 'retired', '--go', command='supersede')[0], 0)
        self.assertFalse(self.sitting.exists())

    def test_whole_sitting(self):
        code, out = self.run_step()
        self.assertIn('expert: edit and save Genre and moves', out)
        self.assertEqual(code, 0)
        self.assertTrue((self.sitting / 'manifest-draft.json').exists())
        self.assertIn('genre-moves', json.loads((self.root / 'pages.json').read_text()))
        genre = load_genre(FIXTURE)
        genre['moves'][0]['definition'] = 'TODO-move-definition'
        self.save('genre-moves', {'genre': genre})
        self.assertIn(f'expert: {len(placeholders(genre))} placeholder fields left', self.run_step()[1])
        self.assertFalse((self.sitting / 'manifest.json').exists())
        self.save('genre-moves', {'genre': load_genre(FIXTURE)})
        self.assertIn('expert: Sentence labels - first', self.run_step()[1])
        self.save('labels-first', self.labels(n=1))
        self.assertIn('first: 1 / 4 labelled', self.run_step()[1])
        self.save('labels-first', self.labels())
        self.assertIn('first pass complete; `advance --repeat`', self.run_step()[1])
        self.assertNotIn('labels-repeat', json.loads((self.root / 'pages.json').read_text()))
        self.assertIn('expert: Sentence labels - repeat', self.run_step('--repeat')[1])
        self.save('labels-repeat', self.labels('repeat'))
        self.assertIn('repeat: 2 / 2 labelled', self.run_step()[1])
        records = [json.loads(s) for s in (self.sitting / 'annotations.jsonl').read_text().splitlines()]
        self.assertEqual([r['pass'] for r in records].count('repeat'), 2)

    def test_reuses_existing_steps(self):
        with patch.object(annotation_sample, 'build_manifest', wraps=annotation_sample.build_manifest) as draw, \
             patch.object(review_pages, 'build', wraps=review_pages.build) as build, \
             patch.object(review_import, 'import_genre', wraps=review_import.import_genre) as genre, \
             patch.object(review_import, 'import_labels', wraps=review_import.import_labels) as labels:
            self.run_step()
            self.assertTrue(draw.called)
            self.save('genre-moves', {'genre': load_genre(FIXTURE)})
            self.run_step()
            self.save('labels-first', self.labels())
            self.run_step()
            self.assertEqual(draw.call_count, 2)
            self.assertEqual(build.call_count, 2)
            self.assertEqual(genre.call_count, 1)
            self.assertTrue(labels.called)

    def test_frozen_manifest_and_later_genre(self):
        self.prepare()
        final = self.sitting / 'manifest.json'
        self.assertTrue(final.exists())
        before = final.read_bytes()
        genre_before = (self.sitting / 'genre.json').read_bytes()
        changed = load_genre(FIXTURE)
        changed['moves'][0]['name'] = 'PRIVATE MOVE'
        self.save('genre-moves', {'genre': changed})
        with patch.object(annotation_sample, 'build_manifest', side_effect=AssertionError('redraw')):
            _, out = self.run_step('--n', '8')
        self.assertIn('genre changed after the labels page was built: no further labels will be collected', out)
        self.assertIn('operator: start a new sitting folder', out)
        code, status = self.run_step(command='status')
        self.assertEqual(code, 2)
        self.assertIn('operator: start a new sitting folder', status)
        self.assertNotIn('PRIVATE', out + status)
        self.assertEqual(final.read_bytes(), before)
        self.assertEqual((self.sitting / 'genre.json').read_bytes(), genre_before)

    def _in_genre(self, members_extra=True):
        from experiments.splits import split_documents
        from experiments.annotation_sample import document_sentences
        ids = sorted(f'{i}.md' for i in range(8))
        test = sorted(split_documents(ids, 0.5, 0).test_ids)
        members = test[:2] + ([sorted(set(ids) - set(test))[0]] if members_extra else [])
        frame = []
        for name in test[:2]:
            text = '# Secret heading\n\n' + ' '.join(f'Synthetic body sentence {k}.' for k in range(6))
            (self.corpus / name).write_text(text)
            frame += [r['sentence_id'] for r in document_sentences(name, text, {})[1:]]
        (self.base / 'members.txt').write_text('\n'.join(members) + '\n')
        (self.base / 'frame.jsonl').write_text(
            ''.join(json.dumps({'sentence_id': sid}) + '\n' for sid in frame))
        return test[:2], set(frame)

    def test_in_genre_draw_raises_cap_to_reach_n(self):
        docs, frame = self._in_genre()
        code, out = self.run_step('--n', '8', '--documents', str(self.base / 'members.txt'),
                                  '--frame', str(self.base / 'frame.jsonl'))
        self.assertEqual(code, 0)
        self.assertIn('cap raised: 2 -> 4 per document', out)
        manifest = json.loads((self.sitting / 'manifest-draft.json').read_text())
        self.assertEqual(len(manifest['entries']), 8)
        self.assertTrue(all(e['doc_id'] in docs and e['sentence_id'] in frame
                            for e in manifest['entries']))
        self.assertEqual(manifest['max_per_document_raised_from'], 2)
        self.assertEqual(manifest['excluded_frame'], 2)
        self.assertFalse(manifest['exhausted'])
        self.assertNotIn('Synthetic', out)

    def test_in_genre_short_draw_takes_what_exists_and_says_so(self):
        self._in_genre()
        extra = ('--n', '20', '--documents', str(self.base / 'members.txt'),
                 '--frame', str(self.base / 'frame.jsonl'))
        code, out = self.run_step(*extra)
        self.assertEqual(code, 0)
        self.assertIn('draw short: 10 / 20; all in-genre body sentences of 2 test-half documents drawn', out)
        self.assertIn('genre-moves', json.loads((self.root / 'pages.json').read_text()))
        self.save('genre-moves', {'genre': load_genre(FIXTURE)})
        code, out = self.run_step(*extra)
        self.assertEqual(code, 0)
        self.assertIn('expert: Sentence labels - first', out)
        final = json.loads((self.sitting / 'manifest.json').read_text())
        self.assertEqual((len(final['entries']), final['n_requested'], final['exhausted']), (10, 20, True))

    def test_large_frame_with_extra_keys_is_accepted(self):
        docs, frame = self._in_genre()
        pad = 'x' * 4096
        with (self.base / 'frame.jsonl').open('w') as stream:
            for sid in sorted(frame):
                stream.write(json.dumps({'sentence_id': sid, 'text': pad, 'context': {}}) + '\n')
            for k in range(1100):  # ids outside the corpus: harmless, they only enlarge the file
                stream.write(json.dumps({'sentence_id': f'none:{k}', 'text': pad}) + '\n')
        self.assertGreater((self.base / 'frame.jsonl').stat().st_size, review_sitting.BOUND)
        code, out = self.run_step('--n', '8', '--documents', str(self.base / 'members.txt'),
                                  '--frame', str(self.base / 'frame.jsonl'))
        self.assertEqual(code, 0, out)
        manifest = json.loads((self.sitting / 'manifest-draft.json').read_text())
        self.assertEqual(len(manifest['entries']), 8)
        self.assertTrue(all(e['sentence_id'] in frame for e in manifest['entries']))

    def assert_refused(self, reason, *extra):
        code, out = self.run_step('--n', '8', *extra)
        self.assertEqual(code, 2)
        self.assertIn('advance refused: ' + reason, out)
        self.assertFalse(self.sitting.exists())
        self.assertFalse(self.root.exists())
        self.assertNotIn('Synthetic', out)
        self.assertNotIn(str(self.base), out)

    def test_frame_and_documents_refusals_name_the_bound_and_leave_nothing(self):
        self._in_genre()
        members = ('--documents', str(self.base / 'members.txt'))
        bad = self.base / 'bad.jsonl'
        bad.write_text('{"sentence_id": "a:1"}\n{"text": "Synthetic"}\n')
        self.assert_refused('--frame: line 2 has no sentence_id', *members, '--frame', str(bad))
        with patch.object(review_sitting, 'FRAME_IDS', 3):
            bad.write_text(''.join(json.dumps({'sentence_id': f'a:{k}'}) + '\n' for k in range(4)))
            self.assert_refused('--frame: more than 3 ids', *members, '--frame', str(bad))
        with patch.object(review_sitting, 'FRAME_LINE', 10):
            bad.write_text(json.dumps({'sentence_id': 'a:1', 'text': 'Synthetic long'}) + '\n')
            self.assert_refused('--frame: line 1 longer than 10 bytes', *members, '--frame', str(bad))
        big = self.base / 'big.txt'
        big.write_bytes(b'x' * (review_sitting.BOUND + 1))
        self.assert_refused(f'--documents: file larger than {review_sitting.BOUND} bytes',
                            '--documents', str(big), '--frame', str(self.base / 'frame.jsonl'))
        self.assert_refused('--documents: file unreadable', '--documents', str(self.base / 'none.txt'))

    def test_deeply_nested_frame_line_gets_specific_refusal(self):
        self._in_genre()
        bad = self.base / 'deep.jsonl'
        bad.write_text('[' * 200000 + ']' * 200000 + '\n')
        self.assert_refused('--frame: line 1 nested too deeply', '--frame', str(bad))

    def test_missing_genre_draft_refused_before_folder_or_lock(self):
        self.assert_refused('--genre-draft: file unreadable',
                            '--genre-draft', str(self.base / 'missing.json'))

    def test_held_page_next_action_names_the_audit(self):
        self.run_step()
        review_pages.hold(self.root)
        for command in ('advance', 'status'):
            out = self.run_step(command=command)[1]
            self.assertIn('operator: genre page held; after the D-023 audit passes', out)
            self.assertNotIn('\nexpert: edit and save', '\n' + out)

    def test_status_after_acceptance_names_label_preparation(self):
        self.run_step()
        self.save('genre-moves', {'genre': load_genre(FIXTURE)})
        out = self.run_step(command='status')[1]
        self.assertIn('operator: advance imports the saved genre and prepares labels; '
                      'next expert: Sentence labels - first', out)
        self.assertNotIn('edit and save', out)

    def test_refusal_leaves_existing_sitting_unchanged(self):
        self._in_genre()
        self.sitting.mkdir()
        (self.sitting / 'keep.txt').write_text('x')
        bad = self.base / 'bad.jsonl'
        bad.write_text('not json\n')
        before = self.digest()
        code, out = self.run_step('--frame', str(bad))
        self.assertEqual((code, 'advance refused: --frame: line 1 is not JSON' in out), (2, True))
        self.assertEqual(self.digest(), before)

    def test_provenance_beside_draft_is_copied_into_sitting(self):
        draft = self.base / 'draft'
        draft.mkdir()
        (draft / 'genre.json').write_bytes(FIXTURE.read_bytes())
        (draft / 'provenance.json').write_text('{"examples": []}')
        code, out = self.run_step('--genre-draft', str(draft / 'genre.json'))
        self.assertEqual(code, 0)
        self.assertIn('copied provenance', out)
        self.assertEqual((self.sitting / 'provenance.json').read_text(), '{"examples": []}')

    def test_changed_genre_file_rebuilds_registered_page(self):
        self.run_step()
        review_pages.hold(self.root)
        with patch.object(review_pages, 'build', wraps=review_pages.build) as build:
            self.run_step()
            self.assertEqual(build.call_count, 0)  # held page, unchanged genre: kept
            genre = json.loads((self.sitting / 'genre.json').read_text())
            genre['moves'][0]['definition'] = 'A replaced synthetic definition.'
            (self.sitting / 'genre.json').write_text(json.dumps(genre))
            _, out = self.run_step()
            self.assertIn('rebuilt genre-moves: genre file changed', out)
            self.assertEqual(build.call_count, 1)
            self.run_step()
            self.assertEqual(build.call_count, 1)

    def test_short_draw_stops_without_relaxing_cap(self):
        code, out = self.run_step('--n', '100')
        self.assertIn('8 / 100', out)
        self.assertNotEqual(code, 0)
        manifest = json.loads((self.sitting / 'manifest-draft.json').read_text())
        self.assertEqual(manifest['max_per_document'], 2)
        self.assertFalse((self.root / 'pages.json').exists())

    def test_short_final_draw_is_not_frozen(self):
        self.run_step()
        self.save('genre-moves', {'genre': load_genre(FIXTURE)})
        real = annotation_sample.build_manifest
        def short(*a, **k):
            manifest = real(*a, **k)
            manifest['entries'] = manifest['entries'][:2]
            return manifest
        with patch.object(annotation_sample, 'build_manifest', short):
            code, out = self.run_step()
        self.assertEqual(code, 2)
        self.assertIn('draw short: 2 / 4', out)
        self.assertNotIn(str(self.base), out)
        self.assertFalse((self.sitting / 'manifest.json').exists())
        self.assertTrue((self.sitting / 'manifest-draft.json').exists())
        code, out = self.run_step()
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads((self.sitting / 'manifest.json').read_text())['entries']), 4)

    def test_lock_excludes_second_process(self):
        self.sitting.mkdir()
        with (self.sitting / '.advance.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = subprocess.run([sys.executable, '-m', 'service.review_sitting', *self.argv()],
                                    capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('advance already running', result.stderr)
        self.assertFalse((self.sitting / 'genre.json').exists())

    def test_no_server_control(self):
        with patch('subprocess.Popen', side_effect=AssertionError('server control')):
            self.assertIn('expert: edit and save', self.run_step()[1])
        source = Path(review_sitting.__file__).read_text()
        self.assertNotIn('review_server', source)

    def test_output_and_errors_do_not_disclose_content(self):
        self.assertIn('expert:', self.run_step()[1])
        self.save('genre-moves', {'genre': {'PRIVATE GENRE': 'PRIVATE MOVE'}})
        code, out = self.run_step()
        self.assertNotEqual(code, 0)
        for secret in ('PRIVATE GENRE', 'PRIVATE MOVE', 'Secret heading', 'Synthetic private'):
            self.assertNotIn(secret, out)
        self.assertIn('advance refused', out)

    def test_status_changes_nothing_even_in_fresh_folder(self):
        before = self.digest()
        code, out = self.run_step(command='status')
        self.assertIn('expert:', out)
        self.assertEqual(code, 0)
        self.assertEqual(self.digest(), before)
        self.prepare()
        self.save('labels-first', self.labels(n=1))
        before = self.digest()
        self.run_step(command='status')
        self.assertEqual(self.digest(), before)

    def test_unchanged_advance_changes_no_file(self):
        self.assertIn('expert:', self.run_step()[1])
        before = self.digest()
        self.run_step()
        self.assertEqual(self.digest(), before)
        self.prepare()
        self.save('labels-first', self.labels())
        self.run_step()
        before = self.digest()
        self.run_step()
        self.assertEqual(self.digest(), before)

    def test_repeat_requires_complete_first_pass(self):
        self.assertIn('expert:', self.run_step('--repeat')[1])
        self.prepare()
        _, out = self.run_step('--repeat')
        self.assertIn('expert: Sentence labels - first', out)
        self.assertNotIn('labels-repeat', json.loads((self.root / 'pages.json').read_text()))


class _ScriptedStop:
    """Event stand-in: each wait() runs the next scripted step; stops when exhausted."""
    def __init__(self, steps):
        self.steps = list(steps)
        self.waits = []
        self.flag = False

    def is_set(self):
        return self.flag

    def set(self):
        self.flag = True

    def wait(self, timeout):
        self.waits.append(timeout)
        if self.steps:
            self.steps.pop(0)()
        else:
            self.flag = True


class WatchTests(SittingTests):
    def watch(self, steps, *extra):
        args = self.argv(*extra)
        args[0] = 'watch'
        stop = _ScriptedStop(steps)
        calls = []
        real = review_sitting._run
        def counted(a, write):
            calls.append(write)
            return real(a, write)
        out = io.StringIO()
        with patch.object(review_sitting, 'watch',
                          lambda a, stop_=None, w=review_sitting.watch: w(a, stop)), \
                patch.object(review_sitting, '_run', counted), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = review_sitting.main(args)
        return code, out.getvalue(), calls, stop

    def test_save_triggers_exactly_one_advance(self):
        self.run_step()
        steps = [lambda: None, lambda: self.save('genre-moves', {'genre': load_genre(FIXTURE)}),
                 lambda: None, lambda: None]
        code, out, calls, stop = self.watch(steps)
        self.assertEqual(code, 0)
        self.assertEqual(calls, [True, True])
        self.assertTrue((self.sitting / 'manifest.json').exists())
        self.assertIn('labels-first', json.loads((self.root / 'pages.json').read_text()))
        self.assertEqual(stop.waits, [5.0] * 5)
        self.assertIn('watch: stopped', out)

    def test_busy_lock_save_is_retried_next_poll(self):
        self.run_step()
        self.save('genre-moves', {'genre': load_genre(FIXTURE)})
        lock = (self.sitting / '.advance.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def release():
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
        code, out, calls, stop = self.watch([release, lambda: None, lambda: None])
        self.assertEqual(code, 0)
        self.assertIn('advance exit 75', out)
        self.assertEqual(calls, [True])
        self.assertTrue((self.sitting / 'manifest.json').exists())

    def test_same_content_rewritten_does_not_advance(self):
        self.prepare()
        text = (self.root / 'answers.json').read_text()
        steps = [lambda: (self.root / 'answers.json').write_text(text)] * 3
        _, _, calls, _ = self.watch(steps)
        self.assertEqual(calls, [True])

    def test_failed_advance_reported_once_and_watch_continues(self):
        self.run_step()
        steps = [lambda: self.save('genre-moves', {'genre': {'bad': 1}}), lambda: None,
                 lambda: None, lambda: self.save('genre-moves', {'genre': load_genre(FIXTURE)})]
        code, out, calls, _ = self.watch(steps)
        self.assertEqual(code, 0)
        self.assertEqual(calls, [True, True, True])
        self.assertEqual(out.count('watch: advance refused'), 1)
        self.assertTrue((self.sitting / 'manifest.json').exists())

    def test_unexpected_exception_refused_once_and_watch_continues(self):
        self.run_step()
        class Unlisted(Exception):
            pass
        boom = Unlisted('PRIVATE /secret/path text')
        calls = []
        real = review_sitting._guarded
        def guarded(a, write, label):
            calls.append(label)
            if len(calls) == 1:
                raise boom
            return real(a, write, label)
        steps = [lambda: None, lambda: None,
                 lambda: self.save('genre-moves', {'genre': load_genre(FIXTURE)}), lambda: None]
        with patch.object(review_sitting, '_guarded', guarded):
            code, out, _, _ = self.watch(steps)
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(out.count('watch: advance refused'), 1)
        self.assertNotIn('PRIVATE', out)
        self.assertNotIn('secret', out)
        self.assertTrue((self.sitting / 'manifest.json').exists())

    def test_unlisted_exception_refused_without_traceback(self):
        class Unlisted(Exception):
            pass
        for exc in (Unlisted('PRIVATE secret detail'), ZeroDivisionError('PRIVATE')):
            for command in ('status', 'advance'):
                with self.subTest(exc=type(exc).__name__, command=command):
                    err = io.StringIO()
                    with patch.object(review_sitting, '_run', side_effect=exc), \
                            contextlib.redirect_stdout(io.StringIO()), \
                            contextlib.redirect_stderr(err):
                        args = self.argv()
                        args[0] = command
                        code = review_sitting.main(args)
                    self.assertEqual(code, 2)
                    self.assertEqual(
                        err.getvalue(),
                        command + ' refused; check sitting inputs and saved answers\n')
        code, out = self.run_step()
        self.assertNotEqual(code, review_sitting.BUSY)
        self.assertNotIn('already running', out)

    def test_base_exceptions_propagate_from_one_shot(self):
        for exc in (KeyboardInterrupt, SystemExit):
            with self.subTest(exc=exc.__name__), \
                    patch.object(review_sitting, '_run', side_effect=exc):
                with self.assertRaises(exc):
                    self.run_step()

    def test_base_exceptions_propagate_from_watch(self):
        for exc in (KeyboardInterrupt, SystemExit):
            with self.subTest(exc=exc.__name__), \
                    patch.object(review_sitting, '_guarded', side_effect=exc):
                with self.assertRaises(exc):
                    self.watch([], '--once')

    def test_once_single_check(self):
        code, out, calls, stop = self.watch([], '--once')
        self.assertEqual((code, calls, stop.waits), (0, [True], []))
        self.assertTrue((self.sitting / 'genre.json').exists())

    def test_interval_bounds(self):
        self.assertEqual(self.run_step('--interval', '0.5', command='watch')[0], 2)
        _, _, _, stop = self.watch([], '--interval', '1')
        self.assertEqual(stop.waits, [1.0])

    def test_signal_exits_cleanly(self):
        for sig in ('SIGINT', 'SIGTERM'):
            with self.subTest(sig=sig):
                proc = subprocess.Popen(
                    [sys.executable, '-m', 'service.review_sitting', 'watch',
                     *self.argv('--interval', '1')[1:]],
                    cwd=Path(__file__).parent.parent, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True)
                for line in proc.stdout:
                    if 'watch: advance exit' in line:
                        break
                else:
                    self.fail('watch never advanced')
                proc.send_signal(getattr(signal, sig))
                rest, _ = proc.communicate(timeout=20)
                self.assertEqual(proc.returncode, 0, rest)
                self.assertIn('watch: stopped', rest)
