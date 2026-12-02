"""LLM-built synthetic fixtures only; no corpus or human labels."""
import copy
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


def fixture(full=True):
    d = dict(id='attributed_own', name='Attributed vs own', pole_high='attributed',
             pole_low='own', definition='Is the source someone else?', units={'sentence': {}}, examples=[])
    data = dict(version=1, run='synthetic', basis=dict(documents=65, built_by='LLM-built; no human labels'), dimensions=[d])
    if full:
        data['basis'].update(embedder='synthetic-model', units={'sentence': 12}, pairs={'writers': 3, 'per_dimension': 4})
        d.update(markers='Reporting words', heldout_pairs={'direction': .8, 'markers': .7, 'marker_ties': .1})
        d['units']['sentence'] = dict(n=12, agreement=dict(spearman=.7, ci=[.5,.9], null=.02, docs_positive_share=.8), stability=dict(split_half_min=.8, between_writers_min=.7), marker_coverage=.5)
        d['examples'] = [dict(kind=k, unit='sentence', text=f'Synthetic example {i} <script> & end', context_before='Before.', context_after='After.', marker_score=.5, direction_score=-.2, marker_hits=['said'], area='synthetic') for i,k in enumerate(['both_high','both_low','disagree'])]
        data.update(unit_comparison=dict(favoured='sentence', rows=[dict(unit='sentence', agreement=.7, stability=.8, coherence=.6)], note='Synthetic comparison'), dimension_overlap=dict(ids=['attributed_own'], cosine=[[1.0]]), position=dict(r2=.2,r2_shuffled=.01), caveats=['Synthetic only'])
    return data


class DimensionsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.results = self.root/'results.json'
        self.data = fixture()
        self.write()

    def write(self):
        self.results.write_text(json.dumps(self.data))

    def cli(self, *args):
        return subprocess.run([sys.executable,'-m','service.review_dimensions',*args],capture_output=True,text=True)

    def build(self):
        result = self.cli('build','--root',str(self.root/'review'),'--page','dimensions','--results',str(self.results))
        self.assertEqual(result.returncode,0,result.stderr)
        return (self.root/'review/pages/dimensions.html').read_text()

    def test_full_build(self):
        html = self.build()
        registry = json.loads((self.root/'review/pages.json').read_text())
        self.assertIn('dimensions',registry)
        for d in self.data['dimensions']:
            for k in ('name','pole_high','pole_low'):
                self.assertIn(d[k],html)
            for e in d['examples']:
                self.assertEqual(html.count(e['text'].replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')),1)
        self.browser(html, "assert.ok(texts().includes('Synthetic only'));assert.ok(texts().includes('Reporting words'));assert.ok(!/spearman|cosine|projection/i.test(texts()));")

    def test_required_only(self):
        self.data = fixture(False); self.write(); self.build()

    def test_validation(self):
        changes = [('version',lambda d:d.update(version=2)),('definition',lambda d:d['dimensions'][0].pop('definition')),('marker_score',lambda d:d['dimensions'][0]['examples'][0].update(marker_score=float('nan'))),('examples',lambda d:d['dimensions'][0].update(examples=d['dimensions'][0]['examples']*21))]
        for field, change in changes:
            with self.subTest(field=field):
                self.data=fixture();change(self.data);self.write()
                r=self.cli('build','--root',str(self.root/'review'),'--page','dimensions','--results',str(self.results))
                self.assertEqual(r.returncode,2,r.stderr);self.assertEqual(len(r.stderr.splitlines()),1)
                self.assertIn(field,r.stderr);self.assertNotIn('Synthetic example',r.stderr+r.stdout)
        self.results.write_bytes(b' '*(2*1024*1024+1))
        r=self.cli('build','--root',str(self.root/'review'),'--page','dimensions','--results',str(self.results))
        self.assertEqual(r.returncode,2);self.assertIn('2 MiB',r.stderr)

    def test_text_safety(self):
        html=self.build(); self.assertEqual(html.count('</script>'),1)
        self.browser(html,"assert.equal(flat(nodes.app).filter(e=>e.textContent===initial.results.dimensions[0].examples[0].text).length,1);")

    def browser(self, html, checks):
        script=html.split('<script>')[1].split('</script>')[0]
        harness=r'''
const assert=require('node:assert/strict'),vm=require('node:vm');
const nodes={},handlers={};
function element(tag){return {tagName:tag.toUpperCase(),children:[],style:{},append(e){this.children.push(e)},replaceChildren(){this.children=[]},setAttribute(){},scrollIntoView(){},focus(){},classList:{toggle(){}}};}
global.document={getElementById(id){return nodes[id]??=element('div')},createElement:element,addEventListener(k,f){handlers[k]=f}};
global.window={addEventListener(){}};
let requests=[],saved=null;
global.fetch=async(url,options)=>{if(options?.method==='POST'){saved=JSON.parse(options.body);requests.push({url,body:saved});return {ok:true}}return {ok:true,status:200,json:async()=>saved}};
const flat=e=>[e,...e.children.flatMap(flat)],texts=()=>flat(nodes.app).map(e=>e.textContent||'').join(' ');
'''
        r=subprocess.run(['node','-e',harness+script+'\n(async()=>{await new Promise(r=>setImmediate(r));'+checks+'})().catch(e=>{console.error(e);process.exitCode=1});'],capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stderr)

    def test_tick_resume_submission(self):
        self.browser(self.build(),r'''
handlers.keydown({key:'1',preventDefault(){}});
await new Promise(r=>setImmediate(r));
assert.equal(requests[0].url,'/api/answer/dimensions');
assert.equal(requests[0].body.ticks['0:0'],'fits');
assert.equal(nodes.status.textContent,'Saved');
answer=fresh();await start();assert.equal(answer.ticks['0:0'],'fits');
assert.ok(flat(nodes.app).some(e=>e.textContent==='1 — fits'&&e.pressed));
handlers.keydown({key:'j',preventDefault(){}});handlers.keydown({key:'3',preventDefault(){}});
await new Promise(r=>setImmediate(r));assert.equal(saved.ticks['0:1'],'unsure');
''')

    def test_summary_private_free(self):
        # Fingerprint binds ticks to exactly the built input, including example order.
        import hashlib
        digest=hashlib.sha256(json.dumps(self.data,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
        answers=self.root/'answers.json'
        answers.write_text(json.dumps({'dimensions':dict(version=1,results_sha256=digest,ticks={'0:0':'fits','0:1':'unsure'},comments={'0':'PRIVATE COMMENT'})}))
        r=self.cli('summary','--answers',str(answers),'--page','dimensions','--results',str(self.results))
        self.assertEqual(r.returncode,0,r.stderr)
        report=json.loads(r.stdout)
        self.assertEqual(report['dimensions'][0]['groups']['both_high']['fits'],1)
        self.assertEqual(report['dimensions'][0]['groups']['both_low']['unsure'],1)
        self.assertEqual(report['dimensions'][0]['groups']['disagree']['unanswered'],1)
        self.assertTrue(report['dimensions'][0]['comment_exists'])
        self.assertNotIn('PRIVATE COMMENT',r.stdout);self.assertNotIn('Synthetic example',r.stdout)

    def test_multiple_dimensions_and_safe_refusals(self):
        other=copy.deepcopy(self.data['dimensions'][0]);other.update(id='hedged',name='Hedged vs asserted',pole_high='hedged',pole_low='asserted',examples=[])
        self.data['dimensions'].append(other);self.write()
        html=self.build();self.assertIn('Hedged vs asserted',html)
        for mutate,field in [(lambda d:d['basis'].update(documents=True),'basis.documents'),(lambda d:d['dimensions'][0]['units'].update(sentence=[]),'units.sentence'),(lambda d:d.update(position={'r2':float('inf')}),'position.r2'),(lambda d:d['dimensions'][0]['examples'][0].update(text='x'*2001),'text'),(lambda d:d.update(dimension_overlap={'ids':['attributed_own'],'cosine':[[1,2]]}),'dimension_overlap.cosine')]:
            with self.subTest(field=field):
                self.data=fixture();mutate(self.data);self.write()
                r=self.cli('build','--root',str(self.root/'review'),'--page','other','--results',str(self.results))
                self.assertEqual(r.returncode,2);self.assertEqual(len(r.stderr.splitlines()),1);self.assertIn(field,r.stderr)

    def test_preserves_saved_pages_and_rejects_bad_page_and_root(self):
        self.build()
        (self.root/'review/answers.json').write_text('{"dimensions": {}}')
        for root,page,cause in [(self.root/'review','dimensions','saved answers'),(self.root/'review','../escape','page name'),(Path.cwd()/'not-ignored-review','dimensions','review root')]:
            r=self.cli('build','--root',str(root),'--page',page,'--results',str(self.results))
            self.assertEqual(r.returncode,2);self.assertIn(cause,r.stderr)

    def test_save_serializes_retries_and_resume_failure_is_readable(self):
        self.browser(self.build(),r'''
let release;fetch=async(url,options)=>{requests.push(JSON.parse(options.body));if(requests.length===1)await new Promise(r=>release=r);return {ok:true}};
tick('fits');tick('unsure');assert.equal(requests.length,1);release();await new Promise(r=>setImmediate(r));assert.equal(requests.length,2);assert.equal(requests[1].ticks['0:0'],'unsure');
fetch=async()=>({ok:false});tick('fits');await new Promise(r=>setImmediate(r));assert.equal(dirty,true);assert.equal(nodes.retry.hidden,false);
fetch=async()=>({ok:true});await save();assert.equal(dirty,false);assert.equal(nodes.status.textContent,'Saved');
fetch=async()=>({ok:false});await start();assert.equal(ready,false);assert.ok(texts().includes('Is the source someone else?'));assert.ok(nodes.status.textContent.includes('readable'));
''')

    def test_summary_rejects_changed_results(self):
        answers=self.root/'answers.json';answers.write_text(json.dumps({'dimensions':{'version':1,'results_sha256':'wrong','ticks':{},'comments':{}}}))
        r=self.cli('summary','--answers',str(answers),'--page','dimensions','--results',str(self.results))
        self.assertEqual(r.returncode,2);self.assertIn('results_sha256',r.stderr)

    def test_dimension_shows_one_example_at_a_time(self):
        self.browser(self.build(),"assert.equal(flat(nodes.app).filter(e=>e.className==='example').length,1);")
