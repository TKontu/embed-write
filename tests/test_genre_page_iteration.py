"""R300: LLM-built synthetic UI and data-boundary regressions."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from service.genre import load_genre, validate_genre, GenreFileError, content_hash
from service.review_pages import build
from service.review_import import import_genre

FIXTURE = Path('tests/fixtures/genre_page_long_synthetic.json')
SIDECAR = Path('tests/fixtures/genre_page_provenance_synthetic.json')


class IterationTests(unittest.TestCase):
    def test_display_name_validation_and_hash(self):
        genre = load_genre(FIXTURE)
        for value in ('', ' ', None, 1):
            with self.subTest(value=value), self.assertRaises(GenreFileError):
                validate_genre(dict(genre, display_name=value))
        old = copy.deepcopy(genre)
        del old['display_name']
        self.assertNotEqual(content_hash(old), content_hash(genre))
        self.assertEqual(validate_genre(old), old)

    def test_display_name_imported_and_versioned(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'genre.json'
            old = load_genre(FIXTURE)
            path.write_text(json.dumps(old))
            changed = dict(old, display_name='Revised workshop reports')
            result = import_genre({'genre': changed}, path)
            self.assertEqual(result['display_name'], changed['display_name'])
            self.assertEqual(result['version'], 2)
            self.assertEqual(import_genre({'genre': changed}, path)['version'], 2)

    def test_sidecar_only_embeds_matching_titles_without_document_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            genre = root / 'genre.json'
            genre.write_text(FIXTURE.read_text())
            sidecar = json.loads(SIDECAR.read_text())
            sidecar['examples'].append(dict(move='absent', kind='positive', text='unmatched', doc_title='UNMATCHED TITLE'))
            (root / 'provenance.json').write_text(json.dumps(sidecar))
            build(root / 'page', genre)
            html = (root / 'page/pages/genre-moves.html').read_text()
            self.assertIn('Invented workshop report 1', html)
            self.assertNotIn('synthetic-1.md', html)
            self.assertNotIn('UNMATCHED TITLE', html)
            (root / 'provenance.json').unlink()
            build(root / 'page', genre)
            self.assertNotIn('Invented workshop report 1', (root / 'page/pages/genre-moves.html').read_text())

    def test_sidecar_bound_before_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'genre.json').write_text(FIXTURE.read_text())
            (root / 'provenance.json').write_bytes(b' ' * (4 * 1024 * 1024 + 1))
            with self.assertRaisesRegex(ValueError, 'provenance exceeds'):
                build(root / 'page', root / 'genre.json')

    def test_sitting_help_explains_audited_rebuild(self):
        import sys
        result = subprocess.run([sys.executable, '-m', 'service.review_sitting', '--help'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn('service.review_pages build --root ROOT --genre SITTING/genre.json', result.stdout)
        self.assertIn('audit passes', result.stdout)


class BrowserUnitTests(unittest.TestCase):
    def run_js(self, assertions, startup=False):
        import shutil
        from service.review_pages import _page
        if not shutil.which('node'):
            self.skipTest('node unavailable')
        genre = load_genre(FIXTURE)
        titles = [dict(move=e['move'], kind=e['kind'], text=e['text'], titles=[e['doc_title']])
                  for e in json.loads(SIDECAR.read_text())['examples']]
        script = _page('genre-moves', {'genre': genre, 'example_titles': titles}, 'genre.js').split('<script>')[1].split('</script>')[0]
        if not startup:
            script = script.replace('start();', 'answer=fresh();ready=true;render();')
        harness = r'''
const assert=require('node:assert/strict');
const nodes={};
function element(tag){return {tag,children:[],dataset:{},style:{},value:'',hidden:false,
 append(e){this.children.push(e)},replaceChildren(){this.children=[]},setAttribute(){},classList:{toggle(){}}};}
function all(e){return [e,...e.children.flatMap(all)]}
function byId(id){return Object.values(nodes).flatMap(all).find(e=>e.id===id)}
global.document={getElementById(id){return byId(id)|| (nodes[id]??=element('div'))},createElement:element};
global.window={addEventListener(){}};
global.fetch=async()=>({status:404,ok:true});
const nativeTimeout=setTimeout;
global.setTimeout=(fn,ms)=>nativeTimeout(fn,ms===5000?20:ms);
'''
        result = subprocess.run(['node', '-e', harness + script + assertions], capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_read_first_cards_and_edit_controls(self):
        self.run_js(r'''
const card=all(app).find(e=>e.className==='move-card');
const editor=card.children.at(-1),button=card.children.find(e=>e.className==='edit-move');
assert.equal(editor.hidden,true);assert.ok(all(editor).some(e=>e.tag==='input'));
button.onclick();assert.equal(editor.hidden,false);assert.equal(button.textContent,'Done');
const name=all(editor).find(e=>e.tag==='input');name.value='Revised opening';name.oninput();
button.onclick();assert.ok(all(app).some(e=>e.tag==='legend'&&all(e).some(n=>n.textContent==='Revised opening')));
assert.equal(byId('overview').children[0].children.find(e=>e.className==='move-name').textContent,'Revised opening');
''')

    def test_overview_move_order_and_plain_evidence(self):
        self.run_js(r'''
const rows=byId('overview').children;
assert.deepEqual(rows.map(row=>row.children.find(e=>e.className==='move-name').textContent),initial.genre.moves.map(m=>m.name));
assert.equal(evidenceText(initial.genre.moves[0]._evidence),'about 1 sentence in 4; in 9 of 9 reports; mostly in the first third');
assert.equal(evidenceText({position_bins:Array(10).fill(1)}),'spread through the report');
assert.equal(evidenceText({position_bins:[0,0,0,0,5,5,0,0,0,0]}),'mostly in the middle third');
assert.equal(evidenceText({position_bins:[0,0,0,0,0,0,0,0,5,5]}),'mostly in the last third');
assert.equal(evidenceText({count:-1,of:0,position_bins:[1]}),'');
assert.equal(all(app).filter(e=>e.className==='evidence-basis').length,1);
assert.ok(!all(app).some(e=>String(e.textContent).includes('internal script')));
''')

    def test_title_and_no_zero_placeholder_line(self):
        self.run_js(r'''
assert.equal(byId('genre-title').textContent,initial.genre.display_name);
assert.equal(document.getElementById('page-title').hidden,true);
assert.equal(byId('remaining').hidden,true);
answer.genre.moves[0].definition='TODO-move-definition';refreshCount();
assert.equal(byId('remaining').hidden,false);
assert.equal(byId('remaining').textContent,'1 placeholder fields remaining');
''')

    def test_references_and_quotation_titles(self):
        self.run_js(r'''
assert.equal(readable('workshop_move_1, workshop_move_10.'),'Opening question, Next questions.');
assert.equal(readable('xworkshop_move_1'), 'xworkshop_move_1');
assert.equal(all(app).filter(e=>e.tag==='blockquote').length,30);
assert.equal(all(app).filter(e=>e.tag==='cite').length,30);
const parent=element('div');quotation(parent,answer.genre.moves[0],'positive','Edited example.');
assert.equal(all(parent).filter(e=>e.tag==='cite').length,0);
''')

    def test_accept_and_edit_clear_visible_acceptance(self):
        self.run_js(r'''
byId('accept').onclick();assert.equal(answer.accepted,true);assert.equal(byId('accepted').hidden,false);
const input=all(app).find(e=>e.dataset.field==='when_to_use');input.value='New guidance';input.oninput();
assert.equal(answer.accepted,false);assert.equal(byId('accepted').hidden,true);
answer.accepted=true;render();assert.equal(byId('accepted').hidden,false);
''')

    def test_never_resolving_resume_times_out_and_stays_readable(self):
        self.run_js(r'''
(async()=>{
 global.fetch=()=>new Promise(()=>{});ready=false;app.inert=true;
 await start();
 assert.equal(status.textContent,'Saving is unavailable; reload to try again.');
 assert.equal(ready,false);assert.equal(app.inert,true);
 assert.equal(all(app).filter(e=>e.className==='move-card').length,10);
 assert.equal(byId('accept').disabled,true);
})().catch(e=>{console.error(e);process.exitCode=1});
''')
