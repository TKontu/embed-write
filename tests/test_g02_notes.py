"""G-02.2 notes runner. LLM-built synthetic fixtures and a fake model only."""
import json
import os
import tempfile
import unittest

from experiments import g02_generate as gen
from experiments import g02_notes as notes
from experiments.splits import DocumentSplit, SplitLeakError
from service.network_guard import NetworkGuardError

GENRE = {'section_types': [
    {'id': 'intro', 'headings': ['Introduction']},
    {'id': 'method', 'headings': ['Method']},
    {'id': 'result', 'headings': ['Results']},
]}
BODY = ' '.join(f'word{i}' for i in range(50))


def doc(r):
    return (f'# Introduction\n\n{r} intro {BODY}\n\n# Method\n\n{r} method {BODY}\n\n'
            f'# Results\n\n{r} result {BODY}\n\n# Misc\n\nunmapped {BODY}\n\n# Method\n\nshort\n')


IDS = [f'r{i:02d}' for i in range(40)]
SPLIT = DocumentSplit(['train1'], IDS)


def docs(ids=IDS):
    return lambda: ((d, doc(d)) for d in ids)


class FakeModel:
    model_id = 'fake-notes'

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return '- a neutral fact\n- another fact'


def read(path):
    with open(path, encoding='utf-8') as fh:
        return [json.loads(l) for l in fh if l.strip()]


class SelectTest(unittest.TestCase):
    def test_train_doc_refused(self):
        with self.assertRaises(SplitLeakError):
            notes.select_sections(docs(IDS[:3] + ['train1']), SPLIT, GENRE, n=3)
        with self.assertRaises(SplitLeakError):
            notes.select_sections(docs(['stranger']), SPLIT, GENRE, n=1)

    def test_count_stratified_one_per_report_and_deterministic(self):
        a = notes.select_sections(docs(), SPLIT, GENRE, n=30, seed=1)
        self.assertEqual(len(a), 30)
        counts = {}
        for s in a:
            counts[s['section_type']] = counts.get(s['section_type'], 0) + 1
        self.assertEqual(counts, {'intro': 10, 'method': 10, 'result': 10})
        self.assertEqual(len({s['report_id'] for s in a}), 30)
        self.assertTrue(all(len(s['text'].split()) >= 40 for s in a))
        self.assertEqual(a, notes.select_sections(docs(), SPLIT, GENRE, n=30, seed=1))
        self.assertNotEqual(a, notes.select_sections(docs(), SPLIT, GENRE, n=30, seed=2))

    def test_reports_reused_only_when_needed(self):
        a = notes.select_sections(docs(IDS[:4]), SPLIT, GENRE, n=6, seed=0)
        self.assertEqual(len(a), 6)
        self.assertEqual(len({s['section_id'] for s in a}), 6)


class RunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.out = os.path.join(self.tmp, 'notes.jsonl')

    def test_records_feed_generate_and_resume(self):
        sections = notes.select_sections(docs(), SPLIT, GENRE, n=5, seed=0)
        model = FakeModel()
        recs = notes.extract_notes(sections, model, out_path=self.out)
        self.assertEqual(len(recs), 5)
        self.assertNotIn(sections[0]['text'], model.prompts[0].split('SECTION:')[0])
        for r in read(self.out):
            self.assertTrue({'section_id', 'report_id', 'section_type', 'notes'} <= set(r))
        again = notes.extract_notes(sections, model, out_path=self.out)
        self.assertEqual(again, [])
        self.assertEqual(len(model.prompts), 5)
        gout = os.path.join(self.tmp, 'gen.jsonl')
        g = list(gen.iter_generate(read(self.out), [], lambda p: 'x', out_path=gout,
                                   critic=lambda c, ctx: 0.0, n_candidates=1))
        self.assertEqual(len(g), 15)

    def test_leak_check(self):
        src = 'the pump failed after nine hundred hours of continuous running in the cold'
        sec = [{'section_id': 's1', 'text': src}, {'section_id': 's2', 'text': src}]
        recs = [{'section_id': 's1', 'notes': '- pump failed after nine hundred hours of continuous use'},
                {'section_id': 's2', 'notes': '- pump broke at 900 h; ran nonstop; cold site'}]
        review = notes.leak_review(sec, recs, n=6, sample_size=1, seed=0)
        self.assertEqual([f['section_id'] for f in review['flagged']], ['s1'])
        self.assertIn('pump failed after nine hundred hours', review['flagged'][0]['shared_ngrams'])
        self.assertEqual(len(review['expert_sample']), 1)


class CliTest(unittest.TestCase):
    def test_refuses_remote_model(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(NetworkGuardError):
                notes.main(['--corpus', d, '--genre', 'x', '--split-seed', '0',
                            '--test-fraction', '0.5', '--model-url', 'https://api.example.com/v1',
                            '--out', os.path.join(d, 'o.jsonl')])

    def test_cli_with_injected_model(self):
        with tempfile.TemporaryDirectory() as d:
            for r in IDS[:10]:
                with open(os.path.join(d, f'{r}.md'), 'w') as fh:
                    fh.write(doc(r))
            gpath = os.path.join(d, 'genre.json')
            with open(gpath, 'w') as fh:
                json.dump(GENRE, fh)
            out = os.path.join(d, 'out', 'notes.jsonl')
            os.makedirs(os.path.dirname(out))
            rc = notes.main(['--corpus', d, '--split-seed', '0', '--test-fraction', '0.5',
                             '--n', '3', '--out', out, '--genre', gpath], model=FakeModel(),
                            genre=GENRE)
            self.assertEqual(rc, 0)
            self.assertEqual(len(read(out)), 3)
            self.assertTrue(os.path.exists(out + '.review.json'))


    def test_cli_sections_out_writes_originals(self):
        with tempfile.TemporaryDirectory() as d:
            for r in IDS[:10]:
                with open(os.path.join(d, f'{r}.md'), 'w') as fh:
                    fh.write(doc(r))
            out = os.path.join(d, 'notes.jsonl')
            sec = os.path.join(d, 'originals.jsonl')
            argv = ['--corpus', d, '--split-seed', '0', '--test-fraction', '0.5', '--n', '3',
                    '--out', out, '--genre', 'g', '--sections-out', sec]
            self.assertEqual(notes.main(argv, model=FakeModel(), genre=GENRE), 0)
            rows = read(sec)
            self.assertEqual(len(rows), 3)
            self.assertEqual({tuple(sorted(r)) for r in rows},
                             {('report_id', 'section_id', 'section_type', 'text')})
            self.assertEqual({r['section_id'] for r in rows}, {r['section_id'] for r in read(out)})
            self.assertTrue(all(BODY in r['text'] for r in rows))
            with open(sec, 'w') as fh:
                fh.write('keep')
            with self.assertRaises(SystemExit) as cm:
                notes.main(argv, model=FakeModel(), genre=GENRE)
            self.assertEqual(cm.exception.code, 2)
            with open(sec) as fh:
                self.assertEqual(fh.read(), 'keep')

    def test_cli_prints_generate_line_with_actual_paths(self):
        import contextlib, io, shlex
        with tempfile.TemporaryDirectory() as d:
            for r in IDS[:10]:
                with open(os.path.join(d, f'{r}.md'), 'w') as fh:
                    fh.write(doc(r))
            out = os.path.join(d, 'n o', 'notes.jsonl')
            os.makedirs(os.path.dirname(out))
            sec = os.path.join(d, 'originals.jsonl')
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = notes.main(['--corpus', d, '--split-seed', '0', '--test-fraction', '0.5',
                                 '--n', '3', '--out', out, '--genre', 'g', '--sections-out', sec,
                                 '--model-url', 'http://127.0.0.1:9/v1', '--model-name', 'm x'],
                                model=FakeModel(), genre=GENRE)
            self.assertEqual(rc, 0)
            lines = buf.getvalue().splitlines()
            json.loads(lines[-1])  # summary stays the last line
            nxt = [l for l in lines if l.startswith('next: ')]
            self.assertEqual(len(nxt), 1)
            argv = shlex.split(nxt[0][len('next: '):])
            self.assertEqual(argv[:3], ['python', '-m', 'experiments.g02_generate'])
            o = dict(zip(argv[3::2], argv[4::2]))
            pool_out = os.path.join(d, 'n o', 'g02_pool.jsonl')
            pl = [l for l in lines if l.startswith('pool: ')]
            self.assertEqual(len(pl), 1)
            self.assertLess(lines.index(pl[0]), lines.index(nxt[0]))
            self.assertNotIn('POOL_JSONL', buf.getvalue())
            pargv = shlex.split(pl[0][len('pool: '):])
            self.assertEqual(pargv[:3], ['python', '-m', 'experiments.g02_pool'])
            self.assertEqual(dict(zip(pargv[3::2], pargv[4::2])),
                             {'--corpus': d, '--genre': 'g', '--split-seed': '0',
                              '--test-fraction': '0.5', '--min-words': '40', '--out': pool_out})
            self.assertEqual(o, {'--notes': out, '--pool': pool_out,
                                 '--out': os.path.join(d, 'n o', 'g02_generations.jsonl'),
                                 '--originals': sec, '--expected-sections': '3',
                                 '--model-url': 'http://127.0.0.1:9/v1', '--model-name': 'm x'})

    def test_incomplete_run_prints_no_next(self):
        import contextlib, io
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            for r in IDS[:10]:
                with open(os.path.join(d, f'{r}.md'), 'w') as fh:
                    fh.write(doc(r))
            out = os.path.join(d, 'notes.jsonl')
            open(out, 'w').close()
            buf = io.StringIO()
            with mock.patch.object(notes, 'extract_notes', lambda *a, **k: []), \
                    contextlib.redirect_stdout(buf):
                rc = notes.main(['--corpus', d, '--split-seed', '0', '--test-fraction', '0.5',
                                 '--n', '3', '--out', out, '--genre', 'g'],
                                model=FakeModel(), genre=GENRE)
            self.assertEqual(rc, 1)
            self.assertNotIn('next:', buf.getvalue())
            self.assertNotIn('pool:', buf.getvalue())
            json.loads(buf.getvalue().splitlines()[-1])

    def test_no_typed_section_refuses_without_next(self):
        # R279/A1: a genre file without section_types makes every section `unknown`; the run
        # selected 0 sections, exited 0 and printed next: with --expected-sections 0.
        import contextlib, io
        with tempfile.TemporaryDirectory() as d:
            for r in IDS[:10]:
                with open(os.path.join(d, f'{r}.md'), 'w') as fh:
                    fh.write(doc(r))
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = notes.main(['--corpus', d, '--split-seed', '0', '--test-fraction', '0.5',
                                 '--out', os.path.join(d, 'notes.jsonl'), '--genre', 'g'],
                                model=FakeModel(), genre={'moves': []})
            self.assertEqual(rc, 1)
            self.assertNotIn('next:', out.getvalue())
            self.assertNotIn('pool:', out.getvalue())
            self.assertEqual(json.loads(out.getvalue().splitlines()[-1])['selected'], 0)
            self.assertIn('no section selected', err.getvalue())
            self.assertIn('section_types', err.getvalue())

    def test_empty_selection_leaves_no_files_and_rerun_works(self):
        # PR #709 review F3: an empty selection left notes, originals and review files, so the
        # rerun of the same command refused with "exists".
        import contextlib, io
        with tempfile.TemporaryDirectory() as d:
            for r in IDS[:10]:
                with open(os.path.join(d, f'{r}.md'), 'w') as fh:
                    fh.write(doc(r))
            o = os.path.join(d, 'o')
            os.mkdir(o)
            argv = ['--corpus', d, '--split-seed', '0', '--test-fraction', '0.5', '--genre', 'g',
                    '--out', os.path.join(o, 'notes.jsonl'),
                    '--sections-out', os.path.join(o, 'originals.jsonl')]
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = notes.main(argv + ['--n', '0'], model=FakeModel(), genre=GENRE)
            self.assertEqual(rc, 1)
            self.assertEqual(os.listdir(o), [])
            self.assertIn('--n', err.getvalue())  # names other causes, not only section_types
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = notes.main(argv, model=FakeModel(), genre=GENRE)
            self.assertEqual(rc, 0)


KEYS = ['test_documents', 'train_documents', 'held_out_sections', 'typed_sections',
        'eligible_sections', 'requested', 'selectable', 'section_types_covered',
        'reports_covered']


class CountOnlyTest(unittest.TestCase):
    """R281/A1: --count-only says how many a real run would select, before any model exists."""

    def corpus(self, d, ids):
        for r in ids:
            with open(os.path.join(d, f'{r}.md'), 'w') as fh:
                fh.write(doc(r))

    def run_main(self, argv, **kw):
        import contextlib, io
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = notes.main(argv, **kw)
        return rc, out.getvalue(), err.getvalue()

    def base(self, d):
        return ['--corpus', d, '--split-seed', '0', '--test-fraction', '0.5', '--genre', 'g']

    def test_count_only_needs_no_model_no_out_and_writes_nothing(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:10])
            before = sorted(os.listdir(d))
            with mock.patch.object(notes, 'local_model', side_effect=AssertionError('model')):
                rc, out, err = self.run_main(self.base(d) + ['--count-only', '--n', '3'],
                                             genre=GENRE)
            self.assertEqual(rc, 0)
            self.assertEqual(sorted(os.listdir(d)), before)
            lines = out.splitlines()
            self.assertEqual(len(lines), 1)
            c = json.loads(lines[0])
            self.assertEqual(list(c), KEYS)
            self.assertTrue(all(type(v) is int for v in c.values()))
            self.assertEqual(c['test_documents'] + c['train_documents'], 10)
            t = c['test_documents']
            self.assertEqual((c['held_out_sections'], c['typed_sections'], c['eligible_sections']),
                             (5 * t, 4 * t, 3 * t))
            self.assertEqual((c['requested'], c['selectable']), (3, 3))
            self.assertNotIn('r0', out + err)
            self.assertNotIn('intro', out + err)

    def test_count_only_shortfall_and_zero_exit_1(self):
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:4])
            rc, out, _ = self.run_main(self.base(d) + ['--count-only', '--n', '30'], genre=GENRE)
            self.assertEqual(rc, 1)
            c = json.loads(out)
            self.assertLess(c['selectable'], 30)
            rc, out, _ = self.run_main(self.base(d) + ['--count-only', '--n', '0'], genre=GENRE)
            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(out)['selectable'], 0)

    def test_selectable_equals_real_selection_full_and_short(self):
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:20])
            for n in (5, 300):  # full, short
                with self.subTest(n=n):
                    _, out, _ = self.run_main(self.base(d) + ['--count-only', '--n', str(n)],
                                              genre=GENRE)
                    c = json.loads(out)
                    o = os.path.join(d, f'o{n}')
                    os.mkdir(o)
                    rc, out, _ = self.run_main(
                        self.base(d) + ['--n', str(n), '--out', os.path.join(o, 'n.jsonl')],
                        model=FakeModel(), genre=GENRE)
                    s = json.loads(out.splitlines()[-1])
                    self.assertEqual(c['selectable'], s['selected'])
                    self.assertEqual(s['requested'], n)
                    self.assertEqual(c['selectable'] >= n, n == 5)

    def test_count_sections_matches_select_sections(self):
        for n in (4, 300):
            c = notes.count_sections(docs(IDS[:20]), SPLIT, GENRE, n=n, seed=2)
            sel = notes.select_sections(docs(IDS[:20]), SPLIT, GENRE, n=n, seed=2)
            self.assertEqual(c['selectable'], len(sel))
            self.assertEqual(c['section_types_covered'], len({s['section_type'] for s in sel}))
            self.assertEqual(c['reports_covered'], len({s['report_id'] for s in sel}))

    def test_short_run_warns_with_counts_and_keeps_exit(self):
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:4])
            rc, out, err = self.run_main(
                self.base(d) + ['--n', '30', '--out', os.path.join(d, 'n.jsonl')],
                model=FakeModel(), genre=GENRE)
            self.assertEqual(rc, 0)
            s = json.loads(out.splitlines()[-1])
            self.assertEqual(s['requested'], 30)
            w = [l for l in err.splitlines() if l.startswith('warning: selected ')]
            self.assertEqual(len(w), 1)
            self.assertIn(f"selected {s['selected']} of 30 requested", w[0])
            for k in ('held-out', 'typed', 'eligible', '0.1'):
                self.assertIn(k, w[0])

    def test_full_run_no_warning(self):
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:10])
            rc, _, err = self.run_main(
                self.base(d) + ['--n', '3', '--out', os.path.join(d, 'n.jsonl')],
                model=FakeModel(), genre=GENRE)
            self.assertEqual(rc, 0)
            self.assertNotIn('warning', err)

    def test_out_still_required_without_count_only(self):
        import contextlib, io
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:4])
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()) as e:
                notes.main(self.base(d), model=FakeModel(), genre=GENRE)
            self.assertEqual(cm.exception.code, 2)
            self.assertIn('--out', e.getvalue())


def valid_genre_file(section_types):
    return {'genre': 'synthetic', 'version': 1,
            'moves': [{'id': 'm1', 'name': 'M one', 'definition': 'd', 'near_miss': 'n',
                       'positive_examples': ['a', 'b']}],
            'legend': {'colors': {'m1': '#112233'}, 'other': '#445566'},
            'section_types': section_types}


VALID_TYPES = [{'id': 'intro', 'name': 'Intro', 'headings': ['Introduction']},
               {'id': 'method', 'name': 'Method', 'headings': ['Method']},
               {'id': 'result', 'name': 'Results', 'headings': ['Results']}]
DUP_ID = 'zqxdupsectionidzq'
DUP_HEAD = 'Qzwduplicateheadingqz'


class CountOnlyErrorTest(unittest.TestCase):
    """R282/A1: the count-only error paths print one usage line, never a traceback or a value."""

    corpus, run_main, base = CountOnlyTest.corpus, CountOnlyTest.run_main, CountOnlyTest.base

    def expect_usage(self, argv, **kw):
        import contextlib, io
        out, err = io.StringIO(), io.StringIO()
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            notes.main(argv, **kw)
        self.assertEqual(cm.exception.code, 2)
        return out.getvalue(), err.getvalue()

    def genre_path(self, d, obj=None, raw=None):
        p = os.path.join(d, 'genre.json')
        with open(p, 'w', encoding='utf-8') as fh:
            fh.write(raw if raw is not None else json.dumps(obj))
        return p

    def test_negative_n_is_usage_error_both_modes(self):
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:4])
            before = sorted(os.listdir(d))
            for extra in (['--count-only'], ['--out', os.path.join(d, 'n.jsonl'),
                                             '--sections-out', os.path.join(d, 's.jsonl')]):
                with self.subTest(extra=extra):
                    out, err = self.expect_usage(self.base(d) + extra + ['--n', '-1'],
                                                 model=FakeModel(), genre=GENRE)
                    self.assertEqual(out, '')
                    self.assertNotIn('Traceback', err)
                    self.assertTrue([l for l in err.splitlines() if 'error:' in l], err)
                    self.assertEqual([l for l in err.splitlines() if 'error:' in l],
                                     [l for l in err.splitlines() if l.startswith(
                                         'python -m experiments.g02_notes: error: --n')])
                    self.assertEqual(sorted(os.listdir(d)), before)

    def test_negative_n_subprocess_no_traceback(self):
        import subprocess, sys
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:4])
            g = self.genre_path(d, valid_genre_file(VALID_TYPES))
            argv = self.base(d)
            argv[argv.index('g')] = g
            r = subprocess.run([sys.executable, '-m', 'experiments.g02_notes', *argv,
                                '--count-only', '--n', '-1'], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertEqual(r.stdout, '')
            self.assertNotIn('Traceback', r.stderr)

    def genre_error(self, d, g):
        argv = self.base(d)
        argv[argv.index('g')] = g
        out, err = self.expect_usage(argv + ['--count-only', '--n', '3'])
        self.assertEqual(out, '')
        self.assertNotIn('Traceback', err)
        lines = err.splitlines()
        self.assertEqual(len(lines), 1, err)
        self.assertTrue(lines[0].startswith('error: genre file:'), lines[0])
        self.assertIn('service.genre_scaffold check', lines[0])
        return lines[0]

    def test_count_only_genre_missing_and_not_json(self):
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:4])
            self.genre_error(d, os.path.join(d, 'nope.json'))
            line = self.genre_error(d, self.genre_path(d, raw='{"genre": "' + DUP_ID))
            self.assertNotIn(DUP_ID, line)

    def test_count_only_genre_schema_invalid_names_field_not_value(self):
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:4])
            types = VALID_TYPES + [{'id': DUP_ID, 'name': 'x', 'headings': ['h']},
                                   {'id': DUP_ID, 'name': 'y', 'headings': ['h2']}]
            line = self.genre_error(d, self.genre_path(d, valid_genre_file(types)))
            self.assertIn('section_types[4].id', line)
            self.assertNotIn(DUP_ID, line)
            types = VALID_TYPES + [{'id': 'a', 'name': 'x', 'headings': [DUP_HEAD]},
                                   {'id': 'b', 'name': 'y', 'headings': ['z', DUP_HEAD]}]
            line = self.genre_error(d, self.genre_path(d, valid_genre_file(types)))
            self.assertIn('section_types[4].headings[1]', line)
            self.assertNotIn(DUP_HEAD.lower(), line.lower())

    def test_count_only_genre_legend_error_hides_move_id(self):
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:4])
            g = valid_genre_file(VALID_TYPES)
            g['legend']['colors'][DUP_ID] = '#000000'
            line = self.genre_error(d, self.genre_path(d, g))
            self.assertIn('legend.colors:', line)
            self.assertNotIn(DUP_ID, line)

    def test_count_only_legend_newline_in_id_does_not_leak(self):
        secret = 'ZQSECRETVALUEQZ'
        for label in ('legend key', 'move id missing from legend'):
            with self.subTest(label), tempfile.TemporaryDirectory() as d:
                self.corpus(d, IDS[:4])
                g = valid_genre_file(VALID_TYPES)
                if label == 'legend key':
                    g['legend']['colors']['x\n' + secret] = '#000000'
                else:
                    g['moves'].append(dict(g['moves'][0], id='a\n' + secret))
                import contextlib, io
                gp = self.genre_path(d, g)
                argv = self.base(d)
                argv[argv.index('g')] = gp
                out, err = io.StringIO(), io.StringIO()
                with self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(out), \
                        contextlib.redirect_stderr(err):
                    notes.main(argv + ['--count-only', '--n', '3'])
                self.assertEqual(cm.exception.code, 2)
                self.assertEqual(out.getvalue(), '')
                lines = err.getvalue().splitlines()
                self.assertEqual(len(lines), 1, err.getvalue())
                self.assertTrue(lines[0].startswith('error: genre file:'), lines[0])
                self.assertIn('legend.colors:', lines[0])
                self.assertNotIn('Traceback', err.getvalue())
                self.assertNotIn(secret, out.getvalue() + err.getvalue())
                self.assertNotIn('ZQSECRET', out.getvalue() + err.getvalue())

    def test_count_only_valid_genre_file_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:10])
            g = self.genre_path(d, valid_genre_file(VALID_TYPES))
            argv = self.base(d)
            argv[argv.index('g')] = g
            rc, out, _ = self.run_main(argv + ['--count-only', '--n', '3'])
            rc2, out2, _ = self.run_main(self.base(d) + ['--count-only', '--n', '3'], genre=GENRE)
            self.assertEqual((rc, out), (rc2, out2))
            self.assertEqual(rc, 0)

    def test_count_only_ignores_existing_out_and_sections_out(self):
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:10])
            o, s = os.path.join(d, 'n.jsonl'), os.path.join(d, 's.jsonl')
            for p in (o, s):
                with open(p, 'wb') as fh:
                    fh.write(b'keep me\n')
            rc0, out0, _ = self.run_main(self.base(d) + ['--count-only', '--n', '3'], genre=GENRE)
            rc, out, _ = self.run_main(self.base(d) + ['--count-only', '--n', '3', '--out', o,
                                                      '--sections-out', s], genre=GENRE)
            self.assertEqual((rc, out), (rc0, out0))
            for p in (o, s):
                with open(p, 'rb') as fh:
                    self.assertEqual(fh.read(), b'keep me\n')

    def test_normal_run_still_refuses_existing_sections_out(self):
        with tempfile.TemporaryDirectory() as d:
            self.corpus(d, IDS[:4])
            s = os.path.join(d, 's.jsonl')
            open(s, 'w').close()
            _, err = self.expect_usage(self.base(d) + ['--out', os.path.join(d, 'n.jsonl'),
                                                       '--sections-out', s],
                                       model=FakeModel(), genre=GENRE)
            self.assertIn('refusing to overwrite', err)


if __name__ == '__main__':
    unittest.main()
