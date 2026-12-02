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
        self.assertEqual(result.stdout, 'items: 5; refused: 0\n')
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
