"""LLM-built synthetic checks of optional comment rendering and labels payloads."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from service import review_pages
from service.genre import content_hash, load_genre

FIXTURE = Path('tests/fixtures/genre_epistemic_synthetic.json')


class CommentPagesTests(unittest.TestCase):
    def test_comments_leave_content_hash_unchanged(self):
        genre = load_genre(FIXTURE)
        before = content_hash(genre)
        for key in ('_procedure', '_supersedes'):
            genre.pop(key)
        genre['_evidence'].pop('largest_share_note')
        genre['_evidence']['reliability'].pop('per_class')
        genre['_evidence']['reliability'].pop('labellers')
        self.assertEqual(content_hash(genre), before)

    def test_labels_payload_carries_procedure_only_when_present(self):
        genre = load_genre(FIXTURE)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, manifest = root / 'genre.json', root / 'manifest.json'
            manifest.write_text(json.dumps({'entries': []}))
            for present in (True, False):
                if not present:
                    genre.pop('_procedure')
                path.write_text(json.dumps(genre))
                with patch.object(review_pages, 'resolve_items', return_value=iter([])), \
                     patch.object(review_pages, 'pass_ids', return_value=set()), \
                     patch.object(review_pages, '_page', return_value='page') as page:
                    review_pages.build(root / 'review', path, manifest, root)
                data = page.call_args.args[1]
                self.assertEqual('_procedure' in data, present)
                if present:
                    self.assertEqual(data['_procedure'], genre['_procedure'])

    @unittest.skipUnless(shutil.which('node'), 'node unavailable')
    def test_present_absent_malformed_and_unknown_comment_rendering(self):
        assets = review_pages.ASSETS
        shell = (assets / 'shell.html').read_text()
        procedure = shell[shell.index('function decisionProcedure('):shell.index('function changed(')]
        script = (assets / 'genre.js').read_text()
        helpers = script[script.index('function classReliability('):script.index('function evidenceText(')]
        # Tiny DOM stand-in exercises the same production functions without a browser dependency.
        prelude = '''
const assert=require('node:assert/strict');
function el(tag,text,parent){const n={tag,text,children:[]};parent.children.push(n);return n;}
let answer={genre:{moves:[{id:'one',name:'First class'}]}};
const root=()=>({children:[]});
'''
        checks = '''
for(const bad of [undefined,null,7,{},[]]){
 let p=root();decisionProcedure(p,bad,answer.genre.moves);assert.equal(p.children.length,0);
 p=root();proposalChanges(p,bad);assert.equal(p.children.length,0);
 p=root();classReliability(p,bad);assert.equal(p.children.length,0);
}
let p=root();decisionProcedure(p,[null,{}, {ask:'Unknown?',then:'gone'},
 {ask:'Question?',then:'one'},{ask:'Otherwise',then:'other'}],answer.genre.moves);
assert.equal(p.children[0].children[1].children.length,2);
assert.equal(p.children[0].children[1].children[0].text,'Question? → First class');
p=root();proposalChanges(p,{what:'Earlier',why:'Reason',moves:[null,{},
 {name:'Former',of:3,went_to:[null,{move:'gone',count:1},{move:'one',count:2}]}]});
assert(JSON.stringify(p).includes('First class: 2 of 3'));assert(!JSON.stringify(p).includes('gone'));
p=root();classReliability(p,{reliability:{labellers:3,per_class:[null,{},
 {move:'gone',agree:0,of:1},{move:'one',agree:2,of:3},{move:'other',agree:0,of:0}]}});
assert(JSON.stringify(p).includes('Weakest agreement: First class.'));
assert(!JSON.stringify(p).includes('gone'));
'''
        result = subprocess.run(['node', '-e', prelude + procedure + helpers + checks],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
