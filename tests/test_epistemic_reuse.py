"""EP-11 vector reuse by exact text on synthetic texts and a stub embedder (LLM-built); offline."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_reuse as er
from service.embedder import HashEmbedder

KINDS = ec.eu.TYPES


class Stub:
    """Hash vectors; records every text it is given and can fail after some calls."""

    model_id, model_version, dims = 'stub', '1', 8

    def __init__(self, fail_after=None):
        self.seen, self.calls, self.fail_after = [], 0, fail_after
        self._hash = HashEmbedder(dims=self.dims)

    def embed(self, texts, level):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise KeyboardInterrupt
        self.calls += 1
        self.seen += texts
        return self._hash.embed(texts, level)


def write_units(folder, texts):
    """Unit folder with the given {type: texts}; the other types have one text of their own."""
    folder.mkdir(parents=True, exist_ok=True)
    texts = {t: texts.get(t, [f'Only {t} in {folder.name}.']) for t in KINDS}
    for t in KINDS:
        (folder / f'units-{t}.jsonl').write_text(
            ''.join(json.dumps({'type': t, 'text': x}) + '\n' for x in texts[t]))
    meta = {'units': {t: len(texts[t]) for t in KINDS},
            'units_sha256': {t: ec.sha256(folder / f'units-{t}.jsonl') for t in KINDS}}
    (folder / 'units.json').write_text(json.dumps(meta))
    return meta


class ReuseTests(unittest.TestCase):
    OLD = {'sentence': [f'Old lamp {i}.' for i in range(20)] + ['Old lamp 3.'],
           'window2': ['The gate is shut. The road is dry.']}
    NEW = {'sentence': ['Old lamp 7.', 'Old lamp 7!', 'A new door.', 'The gate is shut. The road is dry.',
                        'Old lamp 3.', 'A new door.'] + [f'Fresh wall {i}.' for i in range(40)]
                       + ['Old lamp 19.', 'Fresh wall 2.']}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.units, self.old, self.out, self.model = (root / n for n in ('new', 'old', 'vec', 'model'))
        self.model.mkdir()
        (self.model / 'model.onnx').write_text('stub')
        meta = write_units(self.old, self.OLD)
        with contextlib.redirect_stdout(io.StringIO()):
            ec.embed_units(self.old, Stub())
        # old vectors that a fresh embedding would not give: only copying can return them
        self.source = np.load(self.old / 'vectors-sentence.npy')
        (self.old / 'freeze.json').write_text(json.dumps(
            {'units': meta, 'model_sha256': {'model.onnx': ec.sha256(self.model / 'model.onnx')}}))
        write_units(self.units, self.NEW)

    def embed(self, stub=None, out=None, **kw):
        stub = stub or Stub()
        with contextlib.redirect_stdout(io.StringIO()):
            marks = er.embed_units(self.units, self.old, out or self.out, stub, self.model, ('sentence',), **kw)
        return stub, marks['sentence']

    def check(self, stub=None):
        return er.check(self.units, self.old, self.out, stub or Stub(), self.model, ('sentence',))['sentence']

    def load(self, folder=None):
        return np.load((folder or self.out) / 'vectors-sentence.npy')

    def test_identical_text_is_copied_and_never_embedded(self):
        path = self.old / 'vectors-sentence.npy'
        marked = self.source.copy()
        marked[7] = np.roll(marked[7], 1)
        np.save(path, marked)
        stub, mark = self.embed()
        got = self.load()
        np.testing.assert_array_equal(got[0], marked[7])
        np.testing.assert_array_equal(got[4], marked[3])  # the first of two old copies
        np.testing.assert_array_equal(got[3], np.load(self.old / 'vectors-window2.npy')[0])  # another type
        self.assertFalse(set(stub.seen) & set(self.OLD['sentence'] + self.OLD['window2']))
        self.assertEqual(mark['reused'], 4)

    def test_one_character_more_or_less_is_embedded(self):
        stub, _ = self.embed()
        self.assertIn('Old lamp 7!', stub.seen)
        want = ec.vectors(Stub(), ['Old lamp 7!'])[0]
        np.testing.assert_array_equal(self.load()[1], want)

    def test_duplicate_text_is_embedded_once(self):
        for rows in (2048, 4):  # in one chunk, and across chunks
            with self.subTest(rows=rows), mock.patch.object(er, 'ROWS', rows):
                out = self.out / str(rows)
                stub, mark = self.embed(out=out)
                self.assertEqual(stub.seen.count('A new door.'), 1)
                self.assertEqual(len(stub.seen), len(set(stub.seen)))
                got = self.load(out)
                np.testing.assert_array_equal(got[2], got[5])
                np.testing.assert_array_equal(got[8], got[47])
                self.assertEqual((mark['reused'], mark['embedded'], mark['repeated']), (4, 42, 2))

    def test_mark_has_the_keys_the_pilot_reads(self):
        _, mark = self.embed()
        stored = json.loads((self.out / 'vectors-sentence.json').read_text())
        self.assertEqual(stored, mark)
        meta = json.loads((self.units / 'units.json').read_text())
        self.assertEqual((stored['units_sha256'], stored['model'], stored['done']),
                         (meta['units_sha256']['sentence'], 'stub', 48))
        self.assertIn('seconds', stored)
        self.assertEqual(stored['model_sha256'], {'model.onnx': ec.sha256(self.model / 'model.onnx')})
        self.assertEqual(stored['vectors_sha256'], ec.sha256(self.out / 'vectors-sentence.npy'))

    def refused(self, reason, stub=None):
        for call in (self.embed, self.check):
            with self.subTest(call=call.__name__), self.assertRaisesRegex(SystemExit, reason):
                call(stub or Stub())
        self.assertFalse((self.out / 'vectors-sentence.npy').exists())

    def test_changed_old_unit_file_is_refused(self):
        with (self.old / 'units-window3.jsonl').open('a') as fh:
            fh.write('{"text": "x"}\n')
        self.refused('unit files')

    def test_old_units_rebuilt_after_the_freeze_are_refused(self):
        write_units(self.old, self.OLD | {'window3': ['Built later.']})  # units.json fits its files again
        self.refused('freeze.json')

    def test_changed_new_unit_file_is_refused(self):
        with (self.units / 'units-sentence.jsonl').open('a') as fh:
            fh.write('{"text": "x"}\n')
        self.refused('unit files')

    def test_incomplete_or_foreign_old_vectors_are_refused(self):
        path = self.old / 'vectors-window2.json'
        saved = path.read_text()
        for change in ({'done': 0}, {'units_sha256': '0' * 64}):
            path.write_text(json.dumps(json.loads(saved) | change))
            self.refused('incomplete or of other units')
        path.write_text(saved)
        np.save(self.old / 'vectors-sentence.npy', self.source[:-1])
        self.refused('incomplete or of other units')

    def test_other_model_id_is_refused(self):
        stub = Stub()
        stub.model_id = 'other'
        self.refused('model id', stub)

    def test_other_model_files_are_refused(self):
        (self.model / 'model.onnx').write_text('changed')
        self.refused('model files')

    def test_resumed_run_equals_an_uninterrupted_one(self):
        with mock.patch.object(er, 'ROWS', 16), mock.patch.object(er, 'FRESH', 5):
            _, whole = self.embed(out=self.out / 'whole')
            with self.assertRaises(KeyboardInterrupt):
                self.embed(Stub(fail_after=3))
            partial = json.loads((self.out / 'vectors-sentence.json').read_text())
            self.assertTrue(0 < partial['done'] < 48)
            self.assertNotIn('vectors_sha256', partial)
            self.assertFalse(self.check()['passed'])
            stub, mark = self.embed()
            self.assertLess(len(stub.seen), 42)
        self.assertEqual((self.out / 'vectors-sentence.npy').read_bytes(),
                         (self.out / 'whole' / 'vectors-sentence.npy').read_bytes())
        self.assertEqual({k: v for k, v in mark.items() if k != 'seconds'},
                         {k: v for k, v in whole.items() if k != 'seconds'})

    def test_time_limit_stops_after_a_chunk_and_a_later_call_goes_on(self):
        with mock.patch.object(er, 'FRESH', 5):
            _, mark = self.embed(minutes=0)
            self.assertTrue(0 < mark['done'] < 48)
            _, mark = self.embed()
        self.assertEqual(mark['done'], 48)
        self.assertTrue(self.check()['passed'])

    def test_finished_vectors_are_not_embedded_again(self):
        self.embed()
        stub, _ = self.embed()
        self.assertEqual(stub.seen, [])

    def test_check_passes_and_reports_its_samples(self):
        self.embed()
        got = self.check()
        self.assertTrue(got['passed'], got)
        self.assertEqual((got['rows'], got['reused_rows_differing'], got['reused_sampled'],
                          got['embedded_sampled']), (48, 0, 4, 42))
        self.assertGreater(min(got['reused_lowest_cosine'], got['embedded_lowest_cosine']), er.FLOOR)

    def damage(self, change):
        """Change the vectors and give the mark their new hash, so that only the content can fail."""
        self.embed()
        v = self.load()
        change(v)
        np.save(self.out / 'vectors-sentence.npy', v)
        self.assertFalse(self.check()['passed'])  # the recorded hash no longer fits
        path = self.out / 'vectors-sentence.json'
        path.write_text(json.dumps(json.loads(path.read_text()) | {
            'vectors_sha256': ec.sha256(self.out / 'vectors-sentence.npy')}))
        return self.check()

    def test_check_fails_on_a_zero_row_and_a_nonfinite_row(self):
        for value in (0, np.nan):
            with self.subTest(value=value):
                got = self.damage(lambda v: v.__setitem__(20, value))
                self.assertFalse(got['passed'])
                self.assertEqual(got['bad_rows'], 1)
                (self.out / 'vectors-sentence.json').unlink()

    def test_check_fails_on_swapped_rows(self):
        def swap(a, b):
            return lambda v: v.__setitem__([a, b], v[[b, a]])
        got = self.damage(swap(0, 4))  # two reused rows
        self.assertEqual((got['passed'], got['reused_rows_differing'], got['bad_rows']), (False, 2, 0))
        (self.out / 'vectors-sentence.json').unlink()
        got = self.damage(swap(10, 11))  # two embedded rows
        self.assertFalse(got['passed'])
        self.assertLess(got['embedded_lowest_cosine'], er.FLOOR)

    def test_rows_outside_the_samples_are_checked_too(self):
        def zero(v):
            v[20] = 0

        def copy_of_another(v):
            v[4] = v[0]

        def repeated(v):
            v[5] = v[0]
        for change, field in ((zero, 'bad_rows'), (copy_of_another, 'reused_rows_differing'),
                              (repeated, 'repeated_rows_differing')):
            with self.subTest(field=field), mock.patch.object(er, 'SAMPLE', 2):
                got = self.damage(change)
                self.assertEqual((got['passed'], got[field]), (False, 1))
                self.assertGreater(min(got['reused_lowest_cosine'], got['embedded_lowest_cosine']), er.FLOOR)
                (self.out / 'vectors-sentence.json').unlink()

    def test_command_line_runs_both_steps(self):
        args = ['--units', str(self.units), '--reuse', str(self.old), '--out', str(self.out),
                '--model-dir', str(self.model), '--types', 'sentence', 'window3', '--threads', '2']
        out = io.StringIO()
        with mock.patch.object(ec, 'bge_m3', return_value=Stub()) as load, contextlib.redirect_stdout(out):
            self.assertEqual(er.main(['check', *args]), 1)  # nothing there yet
            self.assertEqual(er.main(['embed', *args, '--minutes', '0']), 3)  # more to do
            self.assertEqual(er.main(['embed', *args]), 0)
            self.assertEqual(er.main(['check', *args]), 0)
        load.assert_called_with(self.model, 2)


if __name__ == '__main__':
    unittest.main()
