"""LLM-built synthetic calibration fixtures; no corpus material."""
import http.client
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

GENRE = Path('tests/fixtures/genre_synthetic.json')
# sha256 of the two reports for the synthetic fixture, measured at base 4965992.
BASE_HASHES = {
    'comparison.json': '6c1e94ab6277c394bf3e7350214a7d81dac041455065ceed08dec71dab8c26f9',
    'comparison.txt': '4927c38518c1fafdbae5e961a8016def4e1d04e656607598e5073a0ce0b9b327'}


# LLM-built DOM double: reject HTML insertion so text-only rendering is enforced.
def run_dom(html, assertions, saved=None):
    script = html.split('<script>')[1].split('</script>')[0]
    harness = r"""
const assert=require('node:assert/strict');
const nodes={},handlers={};
function element(tag){return {tag,children:[],textContent:undefined,
 set innerHTML(value){throw Error('HTML insertion forbidden')},
 append(e){this.children.push(e)},replaceChildren(){this.children=[]},
 setAttribute(){},classList:{toggle(){}}};}
global.document={getElementById(id){return nodes[id]??=element('div')},createElement:element,addEventListener(k,f){handlers[k]=f}};
global.window={addEventListener(){}};
const flat=e=>[e,...e.children.flatMap(flat)];
const texts=()=>flat(nodes.app).filter(e=>e.textContent!==undefined).map(e=>e.textContent);
global.fetch=async()=>({ok:true,json:async()=>(SAVED)});
""".replace('SAVED', json.dumps(saved))
    return subprocess.run(['node', '-e', harness + script +
                          '\n(async()=>{await new Promise(r=>setImmediate(r));' + assertions +
                          '})().catch(e=>{console.error(e);process.exitCode=1});'],
                          capture_output=True, text=True)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / 'review'
        self.items = self.base / 'items.jsonl'
        self.rows = [dict(sentence_id=f's{i}', text=f'Invented sentence {i}.',
                          doc_id='invented.md', section_type='intro',
                          context=dict(heading='Invented heading', previous='Before.', next='After.',
                                       model='SECRET_MODEL_LABEL'),
                          candidate3='SECRET_MODEL_LABEL', label='SECRET_MODEL_LABEL')
                     for i in range(5)]
        self.write_rows(self.items, self.rows)

    def write_rows(self, path, rows):
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))

    def cli(self, *args):
        return subprocess.run([sys.executable, '-m', 'service.review_calibration', *map(str, args)],
                              capture_output=True, text=True)

    def build(self):
        return self.cli('build', '--root', self.root, '--page', 'calibration',
                        '--genre', GENRE, '--items', self.items, '--seed', 17)

    def built_data(self):
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, 'items: 5; refused: 0\nheadings hidden: 0\n')
        html = (self.root / 'pages/calibration.html').read_text()
        data = json.JSONDecoder().raw_decode(html.split('const initial=', 1)[1])[0]
        return html, data

    def serve(self):
        from service.review_server import _make_handler
        srv = ThreadingHTTPServer(('127.0.0.1', 0), _make_handler(self.root))
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv.server_address[1]

    def request(self, port, method, path, body=None):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
        try:
            conn.request(method, path, body, {'Content-Type': 'application/json'})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def test_build_context_shuffle_and_blind_served_files(self):
        html, data = self.built_data()
        expected = [r['sentence_id'] for r in self.rows]
        random.Random(17).shuffle(expected)
        self.assertEqual([r['sentence_id'] for r in data['items']], expected)
        self.assertEqual(data['seed'], 17)
        self.assertEqual(data['items'][0]['context'],
                         dict(heading='Invented heading', previous='Before.', next='After.'))
        self.assertEqual(json.loads((self.root / 'pages.json').read_text()).keys(), {'calibration'})
        port = self.serve()
        for path in ('/', '/p/calibration', '/api/answer/calibration'):
            status, body = self.request(port, 'GET', path)
            self.assertEqual(status, 200)
            self.assertNotIn(b'SECRET_MODEL_LABEL', body)
        for file in self.root.rglob('*'):
            if file.is_file():
                self.assertNotIn('SECRET_MODEL_LABEL', file.read_text())
        for path in ('/items.jsonl', '/pages/calibration.html'):
            self.assertEqual(self.request(port, 'GET', path)[0], 404)
        self.assertEqual(self.build().returncode, 0)
        self.assertEqual(html, (self.root / 'pages/calibration.html').read_text())

    def test_refusals_are_one_line_and_do_not_create_page(self):
        cases = [[], self.rows + [self.rows[0]],
                 [dict(text='No id.')], [dict(sentence_id='missing-text')],
                 [dict(sentence_id=str(i), text='Invented.') for i in range(1001)],
                 [dict(sentence_id='large', text='x' * (4 * 1024 * 1024))]]
        for rows in cases:
            with self.subTest(count=len(rows)):
                self.write_rows(self.items, rows)
                result = self.build()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(len(result.stderr.splitlines()), 1)
                self.assertIn('calibration refused:', result.stderr)
                self.assertEqual(result.stdout, '')
                self.assertFalse(self.root.exists())

    def test_save_compare_missing_majority_skip_and_rebuild_refusal(self):
        _, data = self.built_data()
        answer = dict(version_key=data['version_key'], annotator=data['annotator'],
                      **{'pass': data['pass']}, cursor=5, stack=[0, 1, 2],
                      labels={'s0': {'label': 'alpha'}, 's1': {'label': 'beta'},
                              's2': {'label': 'other'}, 's3': {'retracted': True}})
        port = self.serve()
        self.assertEqual(self.request(port, 'POST', '/api/answer/calibration', json.dumps(answer))[0], 200)
        before = (self.root / 'pages/calibration.html').read_bytes()
        refusal = self.build()
        self.assertNotEqual(refusal.returncode, 0)
        self.assertEqual(len(refusal.stderr.splitlines()), 1)
        self.assertEqual(before, (self.root / 'pages/calibration.html').read_bytes())
        models = []
        for index, labels in enumerate((['alpha', 'alpha', None], ['alpha', 'beta', 'other'],
                                        ['beta', 'other', 'other'])):
            path = self.base / f'model{index}.jsonl'
            self.write_rows(path, [dict(sentence_id=f's{i}', label=label) for i, label in enumerate(labels)
                                   if label is not None] + [dict(sentence_id='irrelevant', label='ignored')])
            models.append(path)
        out = self.base / 'report'
        result = self.cli('compare', '--answers', self.root / 'answers.json', '--page', 'calibration',
                          '--items', self.items, '--models', *models, '--out', out)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout, r'^models: 3; items: 5; labelled: 3; skipped: 2\n$')
        report = json.loads((out / 'comparison.json').read_text())
        first = report['models'][0]
        self.assertEqual((first['labelled'], first['skipped'], first['agreements'], first['missing']), (3, 2, 1, 1))
        self.assertEqual(first['table'], {'alpha': {'alpha': 1}, 'beta': {'alpha': 1}})
        self.assertEqual(first['disagreements'], [{'sentence_id': 's1', 'operator': 'beta', 'model': 'alpha'}])
        self.assertEqual(first['missing_ids'], ['s2', 's3', 's4'])
        majority = report['majority']
        self.assertEqual((majority['agreements'], majority['no_majority'], majority['missing']), (1, 1, 1))
        self.assertEqual(majority['disagreements'], [])
        text = (out / 'comparison.txt').read_text()
        self.assertIn('Sample is small', text)
        self.assertIn('1 of 3', text)
        self.assertNotIn('kappa', text.lower())
        self.assertNotIn('Invented sentence', text)

    def test_labels_script_keyboard_skip_save_and_resume(self):
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        html, _ = self.built_data()
        script = html.split('<script>')[1].split('</script>')[0]
        harness = r'''
const assert=require('node:assert/strict');
const handlers={}, nodes={};
function element(){return {children:[],append(e){this.children.push(e)},replaceChildren(){this.children=[]},setAttribute(){},classList:{toggle(){}}};}
global.document={getElementById(id){return nodes[id]??=element()},createElement:element,addEventListener(k,f){handlers[k]=f}};
global.window={addEventListener(){}};
let saves=[];
global.fetch=async (url,options)=>{if(options?.method!=='POST')return {ok:true,json:async()=>null};saves.push(JSON.parse(options.body));return {ok:true};};
'''
        assertions = r'''
(async()=>{
 await new Promise(r=>setImmediate(r));
 const key=k=>handlers.keydown({key:k,preventDefault(){}});
 const first=initial.items[0].sentence_id, second=initial.items[1].sentence_id;
 key('s');assert.equal(answer.labels[first],undefined);
 key('1');await new Promise(r=>setImmediate(r));
 assert.equal(answer.labels[second].label,'alpha');assert.equal(saves.at(-1).cursor,2);
 validateResume(saves.at(-1));key('u');assert.equal(answer.labels[second].retracted,true);
 assert.equal(answer.labels[first],undefined);
})().catch(e=>{console.error(e);process.exitCode=1});
'''
        result = subprocess.run(['node', '-e', harness + script + assertions], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


    def test_calibration_wording_context_and_actions(self):
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        for count in (5, 10):
            genre = json.loads(GENRE.read_text())
            template = genre['moves'][0]
            genre['moves'] = [dict(template, id=f'class{i}', name=f'Class {i}') for i in range(count)]
            genre['legend']['colors'] = {m['id']: '#112233' for m in genre['moves']}
            path = self.base / 'genre.json'
            path.write_text(json.dumps(genre))
            result = self.cli('build', '--root', self.root, '--page', 'calibration',
                              '--genre', path, '--items', self.items)
            self.assertEqual(result.returncode, 0, result.stderr)
            html = (self.root / 'pages/calibration.html').read_text()
            data = json.JSONDecoder().raw_decode(html.split('const initial=', 1)[1])[0]
            self.assertEqual(data.get('kind'), 'calibration')
            result = run_dom(html, r"""
assert.equal(document.title,'Sentence labels — calibration');
assert.equal(nodes['page-title'].textContent,document.title);
assert.ok(!texts().some(t=>/move/i.test(t)));
const n=initial.moves.length;
assert.ok(texts().includes('Number keys 1 to '+(n===10?9:n)+' choose a class'+(n===10?' (0 = class 10)':'')+'; o = other; u = undo; s = skip.'));
for(const label of ['Heading','Sentence before','Sentence after','Label this sentence'])assert.ok(texts().includes(label));
assert.ok(texts().includes('Class definitions'));
const tree=flat(app),undo=tree.find(e=>e.textContent==='u — undo'),skip=tree.find(e=>e.textContent==='s — skip');
const row=tree.find(e=>e.children.includes(skip));assert.ok(row.children.includes(undo));
assert.ok(tree.indexOf(undo)<tree.findIndex(e=>e.tag==='details'));
initial.items[0].context={heading:'',previous:'',next:''};render();
assert.ok(texts().includes('(No heading)'));
assert.ok(!texts().includes('Sentence before'));assert.ok(!texts().includes('Sentence after'));
answer.cursor=initial.items.length;render();assert.ok(texts().includes('u — undo'));
""")
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_intro_cli_text_and_bounds(self):
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        for intro in (None, '<b>Invented introduction</b>\nSecond line.', 'x' * 600):
            args = [] if intro is None else ['--intro', intro]
            result = self.cli('build', '--root', self.root, '--page', 'calibration',
                              '--genre', GENRE, '--items', self.items, *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            html = (self.root / 'pages/calibration.html').read_text()
            data = json.JSONDecoder().raw_decode(html.split('const initial=', 1)[1])[0]
            if intro is None:
                self.assertNotIn('intro', data)
            else:
                self.assertEqual(data['intro'], intro)
            result = run_dom(html, """
const paragraphs=flat(app).filter(e=>e.tag==='p'&&e.textContent!==undefined&&e.textContent===initial.intro);
assert.equal(paragraphs.length,initial.intro===undefined?0:1);
if(initial.intro!==undefined)assert.equal(app.children[0],paragraphs[0]);
assert.ok(!flat(app).some(e=>e.tag==='b'));
""")
            self.assertEqual(result.returncode, 0, result.stderr)
        for intro in ('x' * 601, 'tab\t', 'return\r', 'delete\x7f', 'control\x85'):
            result = self.cli('build', '--root', self.base / 'refused', '--page', 'calibration',
                              '--genre', GENRE, '--items', self.items, '--intro', intro)
            self.assertEqual(result.returncode, 2)
            self.assertFalse((self.base / 'refused').exists())

    def test_prechange_answer_resumes_rebuilt_page(self):
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        html, data = self.built_data()
        # Frozen pre-change answer schema: no kind or intro in saved answers.
        saved = dict(version_key=data['version_key'], annotator='OPERATOR',
                     labels={data['items'][0]['sentence_id']: {'label': 'alpha'}},
                     cursor=1, stack=[0], **{'pass': 'first'})
        answer_file = self.base / 'old-answers.json'
        answer_file.write_text(json.dumps({'calibration': saved}))
        html, rebuilt = self.built_data()
        self.assertEqual(data['version_key'], rebuilt['version_key'])
        result = run_dom(html, """
assert.equal(ready,true);assert.equal(answer.cursor,1);
assert.equal(answer.labels[initial.items[0].sentence_id].label,'alpha');
undo();assert.equal(answer.cursor,0);
assert.equal(answer.labels[initial.items[0].sentence_id].retracted,true);
assert.deepEqual(Object.keys(fresh()).sort(),['annotator','cursor','labels','pass','stack','version_key']);
""", json.loads(answer_file.read_text())['calibration'])
        self.assertEqual(result.returncode, 0, result.stderr)


class CalibrationContextTests(unittest.TestCase):
    """R310/A4: labels set apart by layout; headings that are not words are hidden."""
    setUp, write_rows, cli = CalibrationTests.setUp, CalibrationTests.write_rows, CalibrationTests.cli
    build, built_data = CalibrationTests.build, CalibrationTests.built_data

    def test_context_labels_are_separate_elements(self):
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        html, _ = self.built_data()
        self.assertIn('.calib-label', html.split('<script>')[0])
        result = run_dom(html, r"""
const labels=['Heading','Sentence before','Label this sentence','Sentence after'];
const tree=flat(app);
for(const name of labels){
 const label=tree.find(e=>e.textContent===name);
 assert.ok(label,name);assert.equal(label.className,'calib-label');assert.notEqual(label.tag,'p');
 assert.ok(app.children.includes(label));assert.equal(label.children.length,0);
 const next=app.children[app.children.indexOf(label)+1];
 assert.equal(next.tag,'p');assert.equal(next.children.length,0);
 for(const other of labels)assert.ok(!next.textContent.includes(other));
}
assert.ok(!tree.some(e=>e.tag==='strong'));
const it=initial.items[0];
assert.deepEqual(texts().slice(2,10),['Heading',it.context.heading,'Sentence before',it.context.previous,
 'Label this sentence',it.text,'Sentence after',it.context.next]);
""")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_headings_that_are_not_words_are_hidden(self):
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        # LLM-built synthetic headings.
        hidden = ['a b c d e f', '1.2 - 3.4 (5)', '', 'A B Cd', 'x 2 y']
        kept = ['Methods', 'Data collection', '2.1 Study design', 'Élan és változás', 'Ab cd efg']
        rows = [dict(sentence_id=f'h{i}', text=f'Invented sentence {i}.',
                     context=dict(heading=h, previous='', next=''))
                for i, h in enumerate(hidden + kept)]
        self.write_rows(self.items, rows)
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f'items: {len(rows)}; refused: 0\nheadings hidden: 4\n')
        for h in hidden + kept:
            if h:
                self.assertNotIn(h, result.stdout)
        html = (self.root / 'pages/calibration.html').read_text()
        data = json.JSONDecoder().raw_decode(html.split('const initial=', 1)[1])[0]
        ids = [r['sentence_id'] for r in rows]
        random.Random(17).shuffle(ids)
        self.assertEqual([i['sentence_id'] for i in data['items']], ids)
        by_id = {i['sentence_id']: i['context']['heading'] for i in data['items']}
        for i, h in enumerate(hidden + kept):
            self.assertEqual(by_id[f'h{i}'], h if h in kept else '')
        result = run_dom(html, r"""
for(let i=0;i<initial.items.length;i++){
 answer.cursor=i;render();const it=initial.items[i];
 const t=texts();assert.equal(t[t.indexOf('Heading')+1],it.context.heading||'(No heading)');
}
""")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_blank_intro_is_no_intro(self):
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        for intro in ('', '  '):
            result = self.cli('build', '--root', self.root, '--page', 'calibration',
                              '--genre', GENRE, '--items', self.items, '--intro', intro)
            self.assertEqual(result.returncode, 0, result.stderr)
            html = (self.root / 'pages/calibration.html').read_text()
            data = json.JSONDecoder().raw_decode(html.split('const initial=', 1)[1])[0]
            self.assertNotIn('intro', data)
            result = run_dom(html, "assert.ok(texts()[0].startsWith('Number keys'));")
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_prechange_answer_resumes_with_hidden_heading(self):
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        self.rows[0]['context']['heading'] = 'a b c'
        self.write_rows(self.items, self.rows)
        _, data = self.built_data_hidden(1)
        # Answer shape saved by a page built at 6668414 (version key from the genre only).
        saved = dict(version_key=data['version_key'], annotator='OPERATOR',
                     labels={'s0': {'label': 'alpha'}}, cursor=1, stack=[0], **{'pass': 'first'})
        html = (self.root / 'pages/calibration.html').read_text()
        result = run_dom(html, """
assert.equal(ready,true);assert.equal(answer.cursor,1);assert.equal(answer.labels.s0.label,'alpha');
""", saved)
        self.assertEqual(result.returncode, 0, result.stderr)

    def built_data_hidden(self, n):
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f'items: 5; refused: 0\nheadings hidden: {n}\n')
        html = (self.root / 'pages/calibration.html').read_text()
        return html, json.JSONDecoder().raw_decode(html.split('const initial=', 1)[1])[0]


class CalibrationRefusalTests(unittest.TestCase):
    """R311/A1: each refusal names its cause without private content; reports land as a pair.
    LLM-built synthetic fixtures only."""
    setUp, write_rows, cli = CalibrationTests.setUp, CalibrationTests.write_rows, CalibrationTests.cli

    def compare_args(self, answers=None, models=None, items=None, out=None, page='calibration'):
        if answers is None:
            answers = self.base / 'answers.json'
            answers.write_text(json.dumps({page: dict(labels={'s0': {'label': 'alpha'},
                                                             's1': {'label': 'beta'}})}))
        if models is None:
            models = []
            for i in range(3):
                path = self.base / f'model{i}.jsonl'
                self.write_rows(path, [dict(sentence_id=f's{j}', label=l)
                                       for j, l in enumerate(('alpha', 'alpha', 'other'))])
                models.append(path)
        return ['compare', '--answers', answers, '--page', 'calibration', '--items', items or self.items,
                '--models', *models, '--out', out or self.base / 'report']

    def assertRefused(self, result, *needles, private=()):
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, '')
        self.assertEqual(len(result.stderr.splitlines()), 1, result.stderr)
        self.assertTrue(result.stderr.startswith('calibration refused: '), result.stderr)
        for needle in needles:
            self.assertIn(str(needle), result.stderr)
        for text in ('Invented sentence', 'Invented heading', 'SECRET_MODEL_LABEL', 'PRIVATE_VALUE',
                     '{', *private):
            self.assertNotIn(text, result.stderr)
        self.assertNotIn('check private inputs', result.stderr)

    def test_missing_page_in_answers_names_page(self):
        answers = self.base / 'answers.json'
        answers.write_text(json.dumps({'other': dict(labels={})}))
        self.assertRefused(self.cli(*self.compare_args(answers=answers)), 'calibration', 'no saved answer')

    def test_answer_shapes_and_unknown_ids_give_counts(self):
        answers = self.base / 'answers.json'
        for saved, needle in (([], 'expected shape'), ({'calibration': 'PRIVATE_VALUE'}, 'expected shape'),
                              ({'calibration': dict(labels={'s0': 'PRIVATE_VALUE'})}, 'expected shape')):
            with self.subTest(saved=saved):
                answers.write_text(json.dumps(saved))
                self.assertRefused(self.cli(*self.compare_args(answers=answers)), needle)
        answers.write_text(json.dumps({'calibration': dict(labels={
            's0': {'label': 'alpha'}, 'PRIVATE_VALUE_1': {'label': 'a'}, 'PRIVATE_VALUE_2': {'label': 'a'}})}))
        self.assertRefused(self.cli(*self.compare_args(answers=answers)), '2 sentence ids not in the list')
        answers.write_text(json.dumps({'calibration': dict(labels={'s0': {'label': 'alpha'}, 's1': {'label': '  '}})}))
        self.assertRefused(self.cli(*self.compare_args(answers=answers)), 'invalid operator label')

    def test_model_file_problems_name_file_and_line_not_label(self):
        models = self.compare_args()[8:11]
        bad = self.base / 'bad.jsonl'
        bad.write_text(json.dumps(dict(sentence_id='s0', label='alpha')) + '\n\n' +
                       json.dumps(dict(sentence_id='s1', label='  ')) + '\n')
        result = self.cli(*self.compare_args(models=[bad]))
        self.assertRefused(result, bad, 'line 3', 'invalid label')
        bad.write_text('PRIVATE_VALUE not json\n')
        self.assertRefused(self.cli(*self.compare_args(models=[bad])), bad, 'line 1')
        missing = self.base / 'missing.jsonl'
        result = self.cli(*self.compare_args(models=[missing]))
        self.assertRefused(result, missing, 'No such file')
        self.assertEqual(len(models), 3)

    def test_no_models_and_overwrite_and_bounds(self):
        import service.review_calibration as cal
        with self.assertRaises(cal.Refusal) as ctx:
            cal.compare(self.base / 'answers.json', 'calibration', self.items, [], self.base / 'r')
        self.assertIn('no model files', str(ctx.exception))
        self.compare_args()
        report = self.base / 'report'
        report.mkdir()
        link = report / 'comparison.json'
        link.write_text('{}')
        self.assertRefused(self.cli(*self.compare_args(models=[link])), link, 'overwrite')
        link.unlink()
        self.write_rows(self.items, [dict(sentence_id=str(i), text='Invented.') for i in range(1001)])
        self.assertRefused(self.cli(*self.compare_args()), '1000 items')
        self.write_rows(self.items, [dict(sentence_id='a', text='Invented sentence.'),
                                     dict(sentence_id='a', text='Invented sentence.')])
        self.assertRefused(self.cli(*self.compare_args()), self.items, 'line 2', 'duplicate')

    def test_build_refusals_name_cause(self):
        base = ['build', '--root', self.root, '--page', 'calibration', '--genre', GENRE, '--items', self.items]
        self.assertRefused(self.cli('build', '--root', self.root, '--page', 'calibration',
                                    '--genre', GENRE, '--items', self.base / 'nope.jsonl'),
                           'nope.jsonl', 'No such file')
        self.assertRefused(self.cli('build', '--root', self.root, '--page', 'calibration',
                                    '--genre', self.base / 'nogenre.json', '--items', self.items),
                           'nogenre.json')
        bad = self.base / 'genre.json'
        bad.write_text('{"PRIVATE_VALUE": ')
        self.assertRefused(self.cli('build', '--root', self.root, '--page', 'calibration',
                                    '--genre', bad, '--items', self.items), 'genre.json')
        self.assertRefused(self.cli(*base, '--intro', 'x' * 601), 'introduction')
        self.write_rows(self.items, [dict(sentence_id=str(i), text='Invented.') for i in range(1001)])
        self.assertRefused(self.cli(*base), '1000 items')
        self.assertFalse(self.root.exists())

    def prepare_pair(self):
        out = self.base / 'report'
        self.assertEqual(self.cli(*self.compare_args(out=out)).returncode, 0)
        return out

    def test_pair_failure_between_writes_keeps_old_or_new_pair(self):
        import service.review_calibration as cal
        out = self.prepare_pair()
        old = {n: (out / n).read_bytes() for n in ('comparison.json', 'comparison.txt')}
        answers = self.base / 'answers.json'
        answers.write_text(json.dumps({'calibration': dict(labels={'s0': {'label': 'beta'}})}))
        args = self.compare_args(answers=answers, out=out)
        real = cal._replace

        def failing(src, dst):
            if Path(dst).name == 'comparison.json':
                raise OSError(28, 'No space left on device', str(dst))
            real(src, dst)
        cal._replace = failing
        try:
            with self.assertRaisesRegex(cal.Refusal, 'No space left on device'):
                cal.compare(answers, 'calibration', self.items, args[args.index('--models') + 1:args.index('--out')], out)
        finally:
            cal._replace = real
        self.assertEqual({n: (out / n).read_bytes() for n in old}, old)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ['comparison.json', 'comparison.txt'])
        # Same failure with no previous reports leaves none.
        fresh = self.base / 'fresh'
        cal._replace = failing
        try:
            with self.assertRaisesRegex(cal.Refusal, 'No space left on device'):
                cal.compare(answers, 'calibration', self.items, args[args.index('--models') + 1:args.index('--out')], fresh)
        finally:
            cal._replace = real
        self.assertEqual(list(fresh.iterdir()), [])
        # Failure while staging (before any replace) also leaves the old pair.
        result = self.cli(*self.compare_args(answers=answers, out=out))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotEqual({n: (out / n).read_bytes() for n in old}, old)

    def test_success_output_bytes_unchanged_from_base(self):
        out = self.prepare_pair()
        result = self.cli(*self.compare_args(out=out))
        self.assertEqual(result.stdout, 'models: 3; items: 5; labelled: 2; skipped: 3\n')
        import hashlib
        self.assertEqual({n: hashlib.sha256((out / n).read_bytes()).hexdigest()
                          for n in ('comparison.json', 'comparison.txt')}, BASE_HASHES)
