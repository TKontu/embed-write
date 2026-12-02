"""Synthetic page contract checks."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from experiments.annotation_sample import document_sentences
from service.genre import load_genre, version_key

FIXTURE = Path(__file__).parent / 'fixtures/genre_synthetic.json'


class PageTests(unittest.TestCase):
    def test_raw_scaffold_placeholder_count_matches_importer(self):
        import shutil
        from service.genre_scaffold import scaffold, placeholders
        from service.review_pages import _page
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        genre = scaffold('Synthetic genre', 2, ['intro'])
        genre['_note'] = 'TODO-move-ignore'
        genre['legend']['dark'] = dict(colors=dict(genre['legend']['colors']), other='#808080')
        html = _page('genre-moves', {'genre': genre}, 'genre.js')
        script = html.split('<script>')[1].split('</script>')[0]
        # Execute declarations without the shell's asynchronous browser startup.
        counter = script[script.index('function placeholders('):script.index('function refreshCount(')]
        prelude = script[:script.index('const app=')]
        result = subprocess.run(['node', '-e', prelude + counter +
                                 'console.log(placeholders(initial.genre));'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = len(placeholders(genre))
        self.assertEqual(int(result.stdout), expected)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'genre.json').write_text(json.dumps(genre))
            (root / 'answers.json').write_text(json.dumps({'genre-moves': {'genre': genre}}))
            result = subprocess.run([sys.executable, '-m', 'service.review_import', 'genre',
                                     '--root', str(root), '--genre', str(root / 'genre.json')],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f'{expected} placeholder field(s) remain', result.stdout)

    def test_genre_page_flags_moves_the_importer_refuses_for_short_examples(self):
        # R295 rehearsal: one example per move showed "0 remaining" and "Saved",
        # but review_import refused it (validate_genre needs >= 2 examples).
        import shutil
        from service.genre_scaffold import scaffold
        from service.review_pages import _page
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        genre = scaffold('Synthetic genre', 3, ['intro'])
        genre['moves'][0]['positive_examples'] = ['Only one example.']
        genre['moves'][2]['positive_examples'] = []
        html = _page('genre-moves', {'genre': genre}, 'genre.js')
        script = html.split('<script>')[1].split('</script>')[0]
        prelude = script[:script.index('const app=')]
        body = script[script.index('function placeholders('):script.index('function field(')]
        js = (prelude + body + "answer=initial;const nodes={};global.document={getElementById(i){return nodes[i]??={}}};"
              "refreshCount();console.log(nodes.remaining.textContent);")
        result = subprocess.run(['node', '-e', js], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('2 moves need at least two positive examples', result.stdout)
        genre['moves'][0]['positive_examples'] = ['One.', 'Two.']
        genre['moves'][2]['positive_examples'] = ['One.', 'Two.']
        html = _page('genre-moves', {'genre': genre}, 'genre.js')
        script = html.split('<script>')[1].split('</script>')[0]
        js = (script[:script.index('const app=')] +
              script[script.index('function placeholders('):script.index('function field(')] +
              "answer=initial;const nodes={};global.document={getElementById(i){return nodes[i]??={}}};"
              "refreshCount();console.log(nodes.remaining.textContent);")
        result = subprocess.run(['node', '-e', js], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('positive examples', result.stdout)

    def test_build_registers_self_contained_blind_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / 'corpus'
            corpus.mkdir()
            text = 'Invented sentence one. Invented sentence two.'
            (corpus / 'a.md').write_text(text)
            entries = [dict(s, doc_id='a.md') for s in document_sentences('a.md', text, {})]
            manifest = {'genre': version_key(load_genre(FIXTURE)), 'entries': entries,
                        'repeat': [entries[0]['sentence_id']], 'prelabels': 'SECRET_SUGGESTION'}
            path = root / 'manifest.json'
            path.write_text(json.dumps(manifest))
            for pass_name in ('first', 'repeat'):
                result = subprocess.run([sys.executable, '-m', 'service.review_pages', 'build',
                    '--root', str(root), '--genre', str(FIXTURE), '--manifest', str(path),
                    '--corpus', str(corpus), '--pass', pass_name], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            pages = json.loads((root / 'pages.json').read_text())
            self.assertEqual(set(pages), {'genre-moves', 'labels-first', 'labels-repeat'})
            for page_id in pages:
                self.assertRegex(page_id, r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')
                html = (root / 'pages' / (page_id + '.html')).read_text()
                self.assertNotRegex(html, r'https?://|src=|href=')
                self.assertIn('/api/answer/', html)
                self.assertIn('POST', html)
                self.assertNotIn('SECRET_SUGGESTION', html)
            # LLM-built fixtures; pin the full base visible-string sequence for both passes.
            from tests.test_review_calibration import run_dom
            for pass_name in ('first', 'repeat'):
                html = (root / f'pages/labels-{pass_name}.html').read_text()
                check = run_dom(html, r"""
assert.equal(document.title,'Sentence labelling — '+initial.pass+' pass');
assert.equal(nodes['page-title'].textContent,document.title);
const it=initial.items[0];
assert.deepEqual(texts(),[
 'Number keys choose moves (0 = move 10); o = other; u = undo; s = skip.',
 '0 / '+initial.items.length+' labelled',it.context.heading||'(No heading)',
 it.context.previous||'',it.text,it.context.next||'',
 ...initial.moves.map((m,i)=>((i+1)%10)+' — '+m.name),
 'o — other','s — skip','Move definitions',
 ...initial.moves.flatMap((m,i)=>[((i+1)%10)+' — '+m.name,m.definition]),'u — undo']);
answer.cursor=initial.items.length;render();
assert.deepEqual(texts(),[
 'Number keys choose moves (0 = move 10); o = other; u = undo; s = skip.',
 '0 / '+initial.items.length+' labelled',
 'End of this pass. Return to skipped or undone sentences.',
 'Return to unlabelled','u — undo']);
""")
                self.assertEqual(check.returncode, 0, check.stderr)
                check = run_dom(html, "assert.ok(!flat(app).some(e=>/calib-/.test(e.className||'')));")
                self.assertEqual(check.returncode, 0, check.stderr)
            repeat = (root / 'pages/labels-repeat.html').read_text()
            self.assertNotIn('labels-first', repeat)
            self.assertNotIn(entries[1]['sentence_id'], repeat)

    def test_browser_keyboard_undo_resume_and_serial_save(self):
        import shutil
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        from service.review_pages import _page
        data = {'version_key': {'genre_version': 1, 'genre_hash': 'hash'},
                'annotator': 'EXPERT', 'pass': 'repeat',
                'moves': [{'id': 'alpha', 'name': 'Alpha', 'definition': 'Opening'}],
                'items': [{'sentence_id': 's1', 'doc_id': 'a.md', 'section_type': 'unknown',
                           'text': 'Synthetic sentence.', 'context': {'heading': '', 'previous': '', 'next': ''}}]}
        html = _page('labels-repeat', data, 'labels.js')
        script = html.split('<script>')[1].split('</script>')[0]
        harness = r'''
const assert=require('node:assert/strict');
const handlers={}, nodes={};
function element(){return {children:[],append(e){this.children.push(e)},replaceChildren(){this.children=[]},setAttribute(){},classList:{toggle(){}}};}
global.document={getElementById(id){return nodes[id]??=element()},createElement:element,addEventListener(k,f){handlers[k]=f}};
global.window={addEventListener(){}};
let requests=[], release;
global.fetch=async (url,options)=>{
 if(options?.method!=='POST')return {status:404};
 requests.push(JSON.parse(options.body));
 if(requests.length===1)await new Promise(r=>release=r);
 return {ok:true};
};
'''
        assertions = r'''
(async()=>{
 await new Promise(r=>setImmediate(r));
 const key=k=>handlers.keydown({key:k,preventDefault(){}});
 key('1');assert.equal(answer.labels.s1.label,'alpha');
 key('u');assert.equal(answer.labels.s1.retracted,true);
 assert.equal(requests.length,1);
 release();await new Promise(r=>setImmediate(r));
 assert.equal(requests.length,2);assert.equal(requests[1].labels.s1.retracted,true);
 const resumed=JSON.parse(JSON.stringify(answer));
 resumed.version_key={genre_hash:'hash',genre_version:1};
 validateResume(resumed);
 resumed.version_key.genre_version=2;assert.throws(()=>validateResume(resumed));
 key('o');await new Promise(r=>setImmediate(r));assert.equal(answer.labels.s1.label,'other');
 // Header names the task, not "Expert review" / "Ready"; definitions reachable while labelling.
 assert.equal(nodes['page-title'].textContent,'Sentence labelling — repeat pass');
 assert.equal(nodes.status.hidden,false);assert.notEqual(nodes.status.textContent,'Ready');
 answer.cursor=0;render();
 const flat=e=>[e,...e.children.flatMap(flat)],tree=flat(nodes.app);
 const details=tree.find(e=>e.className==='definitions');assert.ok(details);
 assert.deepEqual(flat(details).filter(e=>e.textContent!==undefined).map(e=>e.textContent),['Move definitions','1 — Alpha','Opening']);
})().catch(e=>{console.error(e);process.exitCode=1});
'''
        result = subprocess.run(['node', '-e', harness + script + assertions], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_escapes_embedded_script_and_refuses_git_output(self):
        from service.review_pages import _page, build
        html = _page('genre-moves', {'genre': {'genre': '</script><script>BAD /*PAGE*/'}}, 'genre.js')
        self.assertEqual(html.count('</script>'), 1)
        self.assertIn('BAD /*PAGE*/', html)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / '.git').mkdir()
            with self.assertRaisesRegex(ValueError, 'not gitignored'):
                build(root / 'private', FIXTURE)
            self.assertFalse((root / 'private').exists())

    def test_builds_under_gitignored_dir_in_git_repo(self):
        from service.review_pages import build
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(['git', 'init', '-q', str(repo)], check=True)
            (repo / '.gitignore').write_text('output/\n')
            build(repo / 'output' / 'review-server', FIXTURE)
            self.assertTrue((repo / 'output/review-server/pages.json').exists())
            with self.assertRaisesRegex(ValueError, 'not gitignored'):
                build(repo / 'tracked', FIXTURE)


class ProposalPageTests(unittest.TestCase):
    def test_supplied_genre_basis_replaces_generated_text(self):
        self._check_basis_contract(True)

    def test_missing_or_invalid_genre_basis_preserves_base_text(self):
        self._check_basis_contract(False)

    def _check_basis_contract(self, supplied):
        # LLM-built stand-ins only; execute the production renderer with a tiny DOM.
        from service.review_pages import build
        genre = load_genre('tests/fixtures/genre_epistemic_synthetic.json')
        genre['_evidence'].pop('method', None)
        genre['_evidence']['reliability'].pop('basis', None)
        for move in genre['moves']:
            move.get('_evidence', {}).pop('basis', None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'genre.json'
            path.write_text(json.dumps(genre))
            build(Path(tmp) / 'page', path)
            html = (Path(tmp) / 'page/pages/genre-moves.html').read_text()
        script = html.split('<script>')[1].split('</script>')[0]
        harness = r"""
const assert=require('node:assert/strict'),nodes={};
function element(tag){return {tag,children:[],dataset:{},style:{},value:'',append(e){this.children.push(e)},replaceChildren(){this.children=[]},setAttribute(){},classList:{toggle(){}}};}
global.document={getElementById(id){return nodes[id]??=element('div')},createElement:element};
global.window={addEventListener(){}};
global.fetch=()=>new Promise(()=>{});
function all(e){return [e,...e.children.flatMap(all)]}
function visible(e=app){return e.hidden?'':[e.textContent||'',...e.children.map(visible)].join('\n')}
"""
        assertions = r"""
const original=visible();
// Visible-text SHA-256 captured from c5a4c5f3e3f2e34876bf66a43d6390aae231151c.
assert.equal(require('node:crypto').createHash('sha256').update(original).digest('hex'),
 '4a91730a6363f79b631cd81a92f41ec09565fc4f1602a1db3706ce7f32d8bf73');
const method='LLM-built stand-in method <b>literal</b>.';
const reliability='LLM-built stand-in reliability <b>literal</b>.';
const perClass='LLM-built stand-in class <b>literal</b>.';
function assign(value){answer.genre._evidence.method=value;answer.genre._evidence.reliability.basis=value;answer.genre.moves[0]._evidence.basis=value;}
if(SUPPLIED){
 assign(method);answer.genre._evidence.reliability.basis=reliability;answer.genre.moves[0]._evidence.basis=perClass;render();
 const text=visible();
 for(const value of [method,reliability,perClass])assert.equal(text.split(value).length-1,1);
 assert.ok(!text.includes('with the machine'));
 assert.ok(!text.includes('Counts come from a machine labelling'));
 assert.ok(!all(app).some(e=>e.tag==='b'));
 assert.equal(evidenceText(answer.genre.moves[0]._evidence),perClass);
 // Each top-level override also works alone, including without numerical metadata.
 assert.equal(basisText({method}),method);
 assert.equal(basisText({reliability:{basis:reliability}}),reliability);
}else{
 for(const value of [null,42,{},[],true,'','   ','x'.repeat(2001)]){
  assign(value);render();assert.equal(visible(),original);
 }
 assign('x'.repeat(2000));render();assert.ok(visible().includes('x'.repeat(2000)));
}
process.exit(0);
""".replace('SUPPLIED', json.dumps(supplied))
        result = subprocess.run(['node', '-e', harness + script + assertions],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_hold_then_build(self):
        from service.review_pages import main, build
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(main(['hold', '--root', tmp]), 0)
            html = (root / 'pages/genre-moves.html').read_text()
            self.assertIn('In preparation', html)
            self.assertNotRegex(html, '<script|<form|<input|<button')
            self.assertEqual(json.loads((root / 'pages.json').read_text()),
                             {'genre-moves': 'In preparation'})
            build(root, Path('tests/fixtures/genre_proposal_synthetic.json'))
            html = (root / 'pages/genre-moves.html').read_text()
            self.assertIn('when_to_use', html)
            self.assertIn('position_bins', html)
            self.assertEqual(json.loads((root / 'pages.json').read_text())['genre-moves'], 'Genre and moves')

    def test_move_operations_preserve_proposal_fields_and_valid_references(self):
        import shutil
        from service.review_pages import _page
        from service.genre import validate_genre
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        genre = load_genre('tests/fixtures/genre_proposal_synthetic.json')
        script = _page('genre-moves', {'genre': genre}, 'genre.js').split('<script>')[1].split('</script>')[0]
        harness = r'''
const assert=require('node:assert/strict');
const nodes={};
function element(tag){return {tag,children:[],dataset:{},style:{},value:'',append(e){this.children.push(e);if(this.tag==='select'&&this.children.length===1)this.value=e.value},replaceChildren(){this.children=[]},setAttribute(){},classList:{toggle(){}}};}
global.document={getElementById(id){return nodes[id]??=element('div')},createElement:element};
global.window={addEventListener(){}};
global.fetch=()=>new Promise(()=>{});
'''
        assertions = r'''
function all(e){return [e,...e.children.flatMap(all)]}
function button(text){return all(app).find(e=>e.tag==='button'&&e.textContent===text)}
const outputs=[];
// Removing a referenced move retargets the comparison to other.
button('Remove move').onclick();outputs.push(structuredClone(answer.genre));
assert.equal(answer.genre.moves[0].differs_from[0].move,'other');
answer=fresh();render();
// The merge destination select is the final select in the first fieldset.
const group=all(app).find(e=>e.tag==='fieldset');
all(group).filter(e=>e.tag==='select').at(-1).value='beta';
button('Merge into selected move').onclick();outputs.push(structuredClone(answer.genre));
assert.equal(answer.genre.moves.length,1);
assert.ok(answer.genre.moves[0].when_to_use.includes(initial.genre.moves[0].when_to_use));
assert.ok(answer.genre.moves[0].near_miss_why.includes(initial.genre.moves[0].near_miss_why));
assert.equal(answer.genre.moves[0].positive_examples.length,4);
assert.deepEqual(answer.genre.moves[0]._evidence,initial.genre.moves[1]._evidence);
assert.deepEqual(answer.genre.moves[0]._merged_evidence,[initial.genre.moves[0]._evidence]);
assert.equal(answer.accepted,false);
button('Add move').onclick();outputs.push(structuredClone(answer.genre));
assert.ok(answer.genre.moves[1].when_to_use);
assert.ok(answer.genre.moves[1].near_miss_why);
console.log(JSON.stringify(outputs));
'''
        result = subprocess.run(['node', '-e', harness+script+assertions], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for draft in json.loads(result.stdout):
            validate_genre(draft)

    def test_accepted_answer_advances_sitting(self):
        from tests.test_review_sitting import SittingTests
        sitting = SittingTests()
        sitting.setUp()
        try:
            sitting.run_step()
            sitting.save('genre-moves', {'genre': load_genre(FIXTURE), 'accepted': True})
            code, output = sitting.run_step()
            self.assertEqual(code, 0)
            self.assertIn('expert: Sentence labels - first', output)
            self.assertTrue((sitting.sitting / 'manifest.json').exists())
        finally:
            sitting.doCleanups()

    def test_hold_preserves_registry_and_rejects_bad_ids(self):
        from service.review_pages import hold
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hold(root, 'labels-first')
            hold(root)
            self.assertEqual(set(json.loads((root / 'pages.json').read_text())),
                             {'genre-moves', 'labels-first'})
            with self.assertRaises(ValueError):
                hold(root, '../escape')
