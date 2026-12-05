"""EP-29 (EP-22 part 2): frame version 3 in the freeze of the dimension run, and its vectors (LLM-built); offline.

Synthetic texts and stub embedders only."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_dims as dims
from experiments import epistemic_vectors_v3 as ev
from tests.test_epistemic_dims import synthetic_freeze
from tests.test_epistemic_reuse import Stub

KINDS = ('sentence', 'window2', 'window3')


def v3_stats(root, frame, n):
    (root / 'words.txt').write_text('gate\nlamp\nroad\n')
    return {'rules': 'v3', 'kept': n, 'code_sha256': ec.sha256(dims.BUILDERS[3]), 'frame_sha256': ec.sha256(frame),
            'files_sha256': {name: ec.sha256(path) for name, path in dims.FRAME_CODE.items()},
            'inputs_sha256': {'words': ec.sha256(root / 'words.txt'), 'bounds': None, 'boilerplate': None}}


class FreezeV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        for name in ('v2', 'v3'):
            (cls.root / name).mkdir()
        cls.paths, _, _ = synthetic_freeze(cls.root / 'v3', v3_stats)
        cls.old, _, _ = synthetic_freeze(cls.root / 'v2')

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def record(self, paths=None):
        return json.loads((Path((paths or self.paths)['out']) / 'freeze.json').read_text())

    def test_v3_freeze_records_version_splitter_reader_and_word_list(self):
        record = self.record()
        self.assertEqual(record['frame_version'], 3)
        self.assertEqual(set(record['frame_code']), {'service/segment.py', 'experiments/annotation_sample.py'})
        self.assertEqual(record['word_list_sha256'], ec.sha256(self.root / 'v3' / 'words.txt'))
        self.assertEqual(record['frame_builder_sha256'], ec.sha256(dims.BUILDERS[3]))
        self.assertEqual(dims.frame_version(dims.check_freeze(self.paths)), 3)

    def test_units_definition_names_the_frame_version_used(self):  # EP-29 residual, EP-30
        self.assertTrue(self.record()['definitions']['units'].startswith('Version-3 sentences'))
        self.assertTrue(self.record(self.old)['definitions']['units'].startswith('Version-2 sentences'))
        self.assertEqual(self.record(self.old)['definitions'], dims.DEFINITIONS)  # version-2 freezes keep their text

    def test_changed_splitter_or_reader_is_refused(self):
        for name in dims.FRAME_CODE:
            copy = self.root / f'changed-{Path(name).name}'
            copy.write_bytes(dims.FRAME_CODE[name].read_bytes() + b'\n')
            with self.subTest(name), mock.patch.dict(dims.FRAME_CODE, {name: copy}):
                with self.assertRaisesRegex(SystemExit, 'frame_code differs from freeze.json'):
                    dims.check_freeze(self.paths)
                with self.assertRaisesRegex(SystemExit, f'{name} differs from the frame build'):
                    dims.freeze(self.paths)
        dims.check_freeze(self.paths)

    def test_changed_word_list_is_refused(self):
        words = self.root / 'v3' / 'words.txt'
        saved = words.read_bytes()
        try:
            words.write_bytes(saved + b'mill\n')
            with self.assertRaisesRegex(SystemExit, 'word_list_sha256 differs from freeze.json'):
                dims.check_freeze(self.paths)
            with self.assertRaisesRegex(SystemExit, 'word list differs from the frame build'):
                dims.freeze(self.paths)
        finally:
            words.write_bytes(saved)
        dims.check_freeze(self.paths)

    def test_other_frame_version_is_refused(self):
        stats = self.root / 'v3' / 'stats.json'
        saved = stats.read_text()
        try:  # the same frame, read as version 2
            stats.write_text(json.dumps(json.loads(saved) | {'rules': 'v2', 'code_sha256': ec.sha256(dims.BUILDER)}))
            with self.assertRaisesRegex(SystemExit, 'frame version 3 in freeze.json, 2 here'):
                dims.check_freeze(self.paths)
        finally:
            stats.write_text(saved)
        freeze = Path(self.paths['out']) / 'freeze.json'
        saved = freeze.read_text()
        try:
            freeze.write_text(json.dumps(json.loads(saved) | {'frame_version': 4}))
            with self.assertRaisesRegex(SystemExit, 'frame version 4 in freeze.json, 3 here'):
                dims.check_freeze(self.paths)
        finally:
            freeze.write_text(saved)
        stats.write_text(json.dumps(json.loads(saved := stats.read_text()) | {'rules': 'v9'}))
        try:
            with self.assertRaisesRegex(SystemExit, 'unknown frame rules'):
                dims.check_freeze(self.paths)
        finally:
            stats.write_text(saved)

    def test_v2_freeze_is_refused_on_v3_inputs(self):
        paths = self.old | {k: self.paths[k] for k in ('units', 'vectors', 'frame')}
        with self.assertRaisesRegex(SystemExit, 'frame version 2 in freeze.json, 3 here'):
            dims.check_freeze(paths)

    def test_old_freeze_without_the_new_fields_checks_as_version_2(self):
        record = self.record(self.old)
        self.assertFalse({'frame_version', 'frame_code', 'word_list_sha256'} & set(record))
        self.assertEqual(dims.frame_version(dims.check_freeze(self.old)), 2)

    def test_a_splitter_change_does_not_touch_a_version_2_freeze(self):
        copy = self.root / 'changed-segment.py'
        copy.write_bytes(dims.FRAME_CODE['service/segment.py'].read_bytes() + b'\n')
        with mock.patch.dict(dims.FRAME_CODE, {'service/segment.py': copy}):
            dims.check_freeze(self.old)


def write_units(folder, texts):
    folder.mkdir(parents=True, exist_ok=True)
    for t in KINDS:
        (folder / f'units-{t}.jsonl').write_text(''.join(json.dumps({'type': t, 'text': x}) + '\n' for x in texts[t]))
    meta = {'units': {t: len(texts[t]) for t in KINDS}, 'units_sha256': {t: ec.sha256(folder / f'units-{t}.jsonl') for t in KINDS}}
    (folder / 'units.json').write_text(json.dumps(meta))


class VectorsV3Tests(unittest.TestCase):
    OLD = {'sentence': [f'Old lamp {i}.' for i in range(30)], 'window2': ['The gate is shut. The road is dry.'],
           'window3': ['A. B. C.']}
    NEW = {'sentence': ['Old lamp 7.', 'Old lamp 7!', 'A new door.', 'The gate is shut. The road is dry.', 'A new door.']
                       + [f'Old lamp {i}.' for i in range(10, 30)],
           'window2': ['The gate is shut. The road is dry.', 'Old lamp 2.', 'A new window.'], 'window3': ['A. B. C.']}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.old_units, self.old_vec, self.units, self.out, self.model = (
            root / n for n in ('old-units', 'old-vec', 'new-units', 'vec', 'model'))
        self.model.mkdir()
        (self.model / 'model.onnx').write_text('stub')
        write_units(self.old_units, self.OLD)
        write_units(self.units, self.NEW)
        with contextlib.redirect_stdout(io.StringIO()):
            ec.embed_units(self.old_units, Stub(), KINDS)
        self.old_vec.mkdir()
        for t in KINDS:  # old vectors a fresh embedding would not give: only a copy returns them
            v = np.load(self.old_units / f'vectors-{t}.npy')
            v = (v * np.float32(1.0000003)).astype(np.float32)
            np.save(self.old_vec / f'vectors-{t}.npy', v)
            mark = json.loads((self.old_units / f'vectors-{t}.json').read_text())
            (self.old_vec / f'vectors-{t}.json').write_text(json.dumps(mark | {
                'model_sha256': dims.model_files(self.model), 'vectors_sha256': ec.sha256(self.old_vec / f'vectors-{t}.npy')}))

    def embed(self, stub=None, **kw):
        stub = stub or Stub()
        with contextlib.redirect_stdout(io.StringIO()):
            return stub, ev.embed_units(self.units, self.old_units, self.old_vec, self.out, stub, self.model, **kw)

    def test_identical_texts_are_copied_bit_for_bit_and_the_rest_embedded(self):
        stub, marks = self.embed()
        self.assertEqual(sorted(stub.seen), ['A new door.', 'A new window.', 'Old lamp 7!'])
        old = {t: np.load(self.old_vec / f'vectors-{t}.npy') for t in KINDS}
        where = {x: (t, i) for t in reversed(KINDS) for i, x in enumerate(self.OLD[t])}
        for t in KINDS:
            got = np.load(self.out / f'vectors-{t}.npy')
            for i, x in enumerate(self.NEW[t]):
                if x in where:
                    s, r = where[x]
                    self.assertEqual(got[i].tobytes(), old[s][r].tobytes(), (t, i))
        self.assertEqual({t: (m['reused'], m['embedded'], m['repeated']) for t, m in marks.items()},
                         {'sentence': (22, 2, 1), 'window2': (2, 1, 0), 'window3': (1, 0, 0)})
        for t, m in marks.items():
            self.assertEqual(m['vectors_sha256'], ec.sha256(self.out / f'vectors-{t}.npy'))
            self.assertEqual(m['done'], len(self.NEW[t]))
            self.assertEqual(m['model_sha256'], dims.model_files(self.model))
            self.assertEqual(m['units_sha256'], ec.sha256(self.units / f'units-{t}.jsonl'))
            self.assertEqual(set(m['reused_sha256']), {'units.json', *(f'vectors-{k}.npy' for k in KINDS)})
        summary = json.loads((self.out / 'vectors.json').read_text())
        self.assertEqual(summary['counts']['sentence'], {'units': 25, 'reused': 22, 'embedded': 2, 'repeated': 1})
        self.assertEqual(summary['vectors_sha256'], {t: marks[t]['vectors_sha256'] for t in KINDS})

    def test_check_passes_and_fails_on_a_changed_row(self):
        self.embed()
        result = ev.check(self.units, self.old_units, self.old_vec, self.out, Stub(), self.model)
        self.assertTrue(all(r['passed'] for r in result.values()), result)
        v = np.load(self.out / 'vectors-sentence.npy')
        v[0] = v[1]
        np.save(self.out / 'vectors-sentence.npy', v)
        self.assertFalse(ev.check(self.units, self.old_units, self.old_vec, self.out, Stub(), self.model)['sentence']['passed'])

    def test_resumed_run_equals_an_uninterrupted_one(self):
        with mock.patch.object(ev, 'FRESH', 1), mock.patch.object(ev, 'ROWS', 4):
            with self.assertRaises(KeyboardInterrupt):
                self.embed(Stub(fail_after=1))
            _, marks = self.embed()
            first = {t: np.load(self.out / f'vectors-{t}.npy') for t in KINDS}
            shutil.rmtree(self.out)
            _, again = self.embed()
        for t in KINDS:
            self.assertEqual(first[t].tobytes(), np.load(self.out / f'vectors-{t}.npy').tobytes())
            self.assertEqual(marks[t]['vectors_sha256'], again[t]['vectors_sha256'])

    def refused(self, reason):
        with self.assertRaisesRegex(SystemExit, reason):
            self.embed()

    def test_old_vectors_that_do_not_match_their_units_or_model_are_refused(self):
        mark = self.old_vec / 'vectors-window2.json'
        saved = mark.read_text()
        for change, reason in (({'done': 0}, 'old vectors of window2'), ({'units_sha256': 'x'}, 'old vectors of window2'),
                               ({'vectors_sha256': 'x'}, 'old vectors of window2'), ({'model': 'other'}, 'model id'),
                               ({'model_sha256': {}}, 'model files')):
            mark.write_text(json.dumps(json.loads(saved) | change))
            with self.subTest(change):
                self.refused(reason)
        mark.write_text(saved)
        with (self.units / 'units-sentence.jsonl').open('a') as fh:
            fh.write('{"text": "x"}\n')
        self.refused('unit files differ')


if __name__ == '__main__':
    unittest.main()
