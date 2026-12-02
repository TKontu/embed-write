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
