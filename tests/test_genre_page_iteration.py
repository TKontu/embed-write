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
assert.equal(evidenceText({...initial.genre.moves[0]._evidence,basis:undefined}),'about 1 sentence in 4; in 9 of 9 reports; mostly in the first third');
assert.equal(evidenceText({position_bins:Array(10).fill(1)}),'spread through the report');
assert.equal(evidenceText({position_bins:[0,0,0,0,5,5,0,0,0,0]}),'mostly in the middle third');
assert.equal(evidenceText({position_bins:[0,0,0,0,0,0,0,0,5,5]}),'mostly in the last third');
assert.equal(evidenceText({position_bins:[24,26,14,17,16,10,13,7,13,1]}),'nearly half in the first third');
assert.equal(evidenceText({position_bins:[4,4,4,3,3,3,3,3,3,3]}),'spread through the report');
assert.equal(evidenceText({count:-1,of:0,position_bins:[1]}),'');
assert.equal(all(app).filter(e=>e.className==='evidence-basis').length,1);
assert.ok(all(app).some(e=>String(e.textContent).includes('internal script')));
''')

    def test_plain_word_other_and_plain_move_ids_stay_in_prose(self):
        self.run_js(r'''
answer.genre.moves[1].id='history';initial.genre.moves[1].id='history';
assert.equal(readable('Conclusions of earlier or other investigations are history and related events.'),
 'Conclusions of earlier or other investigations are history and related events.');
assert.equal(readable('Unlike workshop_move_3, it is other.'),'Unlike '+initial.genre.moves[2].name+', it is other.');
assert.equal(moveLabel('other'),'other');assert.equal(moveLabel('history'),initial.genre.moves[1].name);
answer.genre.moves[0].differs_from=[{move:'other',how:'Prose that is not a sentence is other text.'},{move:'history',how:'Unlike history, it is current.'}];
render();
const texts=all(app).filter(e=>e.tag==='p').map(e=>String(e.textContent));
assert.ok(texts.includes('other: Prose that is not a sentence is other text.'));
assert.ok(texts.includes(initial.genre.moves[1].name+': Unlike history, it is current.'));
assert.ok(!texts.some(t=>/\S Other\b/.test(t)));
''')

    def test_basis_block_once_in_plain_words_and_hidden_when_absent(self):
        self.run_js(r'''
const basis=()=>all(app).filter(e=>e.className==='evidence-basis');
answer.genre._evidence={sentences_labelled:770,documents:7,reliability:{agree:101,of:139,kappa:0.6},example_documents:5};
render();
assert.equal(basis().length,1);
const full='Counts come from a machine labelling of 770 sentences of report text from 7 of the 8 reports, before your edits. They are approximate: when two other language models labelled 139 of these sentences blind, the labels agreed with the machine on about 7 sentences in 10 (101 of 139). The examples come from 5 of these reports. No person has checked these labels.';
answer.genre._evidence.reliability.who='two other language models';answer.genre._evidence.member_documents=8;render();
assert.equal(basis()[0].textContent,full);
answer.genre._evidence={sentences_labelled:770,documents:7,reliability:{agree:101,of:139},example_documents:5};render();
assert.equal(basis()[0].textContent,'Counts come from a machine labelling of 770 sentences of report text from the 7 reports, before your edits. They are approximate: when a second language model labelled 139 of these sentences blind, the labels agreed with the machine on about 7 sentences in 10 (101 of 139). The examples come from 5 of these reports. No person has checked these labels.');
assert.ok(!/a reader/.test(basis()[0].textContent));
answer.genre._evidence={sentences_labelled:770,documents:7,member_documents:7,reliability:{agree:1,of:2,who:' '}};render();
assert.match(basis()[0].textContent,/from the 7 reports, .* when a second language model labelled 2 /);
answer.genre._evidence={sentences_labelled:770};render();
assert.equal(basis()[0].textContent,'Counts come from a machine labelling of 770 sentences of report text, before your edits. No person has checked these labels.');
answer.genre._evidence={reliability:{agree:9,of:3},example_documents:0};render();
assert.equal(basis().length,0);
delete answer.genre._evidence;render();assert.equal(basis().length,0);
answer.genre._evidence={method:'internal method'};render();assert.equal(basis()[0].textContent,'internal method');
''')

    def test_overview_rows_show_three_band_shares(self):
        self.run_js(r'''
assert.deepEqual(bandShares([24,26,14,17,16,10,13,7,13,1]),[49,33,18]);
assert.deepEqual(bandShares([0,0,0,0,5,5,0,0,0,0]),[0,100,0]);
assert.equal(bandShares(Array(10).fill(1)).reduce((a,b)=>a+b),100);
assert.equal(bandShares([0,0,0,0,0,0,0,0,0,0]),null);assert.equal(bandShares([1]),null);
const rows=byId('overview').children;
rows.forEach((row,i)=>{const b=row.children.find(e=>e.className==='band-shares');
 assert.equal(b.textContent,bandText(initial.genre.moves[i]._evidence));assert.match(b.textContent,/^first third \d+ %, middle \d+ %, last \d+ %$/);});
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
answer.accepted=true;saveState='failed';render();assert.equal(byId('accepted').hidden,true);
saveState='saved';render();assert.equal(byId('accepted').hidden,false);
assert.equal(byId('accept').disabled,true);assert.equal(byId('accept').textContent,'Accepted');
assert.match(byId('accepted').textContent,/^Accepted and saved\. Next: /);
answer.accepted=false;render();assert.equal(byId('accept').disabled,false);assert.equal(byId('accept').textContent,'Accept as is');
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
