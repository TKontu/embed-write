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

    def v2(self):
        from experiments.epistemic_results import EXAMPLE
        self.data = json.loads(EXAMPLE.read_text())
        self.write()

    def test_v2_example_groups_figures_and_shape(self):
        self.v2()
        self.browser(self.build(), r"""
assert.equal(groups.length,5);
assert.ok(texts().includes('High vs marker-free'));
assert.ok(texts().includes('Marker-free vs low'));
assert.ok(texts().includes('High vs low'));
assert.ok(texts().includes('Shape: one-sided (high)'));
assert.ok(texts().includes('Shape: not distinct'));
assert.ok(!/EP-\d+|G-\d+|D-\d+/.test(texts()));
for(const kind of ['agreement','coverage','heldout'])assert.equal(flat(nodes.app).filter(e=>e.className==='reading-'+kind).length,1);
const row=flat(nodes.app).find(e=>e.className==='example-groups');row.children[4].onclick();
const box=flat(nodes.app).find(e=>e.className==='example-group');
assert.ok(flat(box).some(e=>e.textContent==='Pole measured: no'));
assert.ok(flat(box).some(e=>e.textContent==='The markers do not measure this pole. These examples show only what the scores do here.'));
assert.ok(!flat(box).some(e=>/Both say/.test(e.textContent||'')));
assert.ok(!texts().includes('Outcome:'));
tick('fits');await new Promise(r=>setImmediate(r));assert.ok(Object.keys(saved.ticks).length);
""")

    def v3(self):
        from experiments.epistemic_page_results import EXAMPLE
        self.data = json.loads(EXAMPLE.read_text())
        self.write()

    def lean_build(self):
        r = self.cli('build', '--root', str(self.root/'review'), '--page', 'lean',
                     '--results', str(self.results), '--lean')
        self.assertEqual(r.returncode, 0, r.stderr)
        return (self.root/'review/pages/lean.html').read_text()

    def test_original_build_bytes_unchanged(self):
        import hashlib
        hashes = ['2d1af55e264ce7e539c1fd0dc3ed7a7f81c5f7d23e90cc98b1429dcc9c0c37a8',
                  '387fa4bd37383700dbfb2db08005903c5d322fd5dcb0f5e6944781ad09abdead',
                  'f75bc516f6302350bc6a7f3be534cfbc8580db14833a0ff1e9cf8dfd7d91ac62',
                  '754bbad21a46a8d334963b7494c1f8100cbda056f9f3b7b20d613cdc5d77b733']
        # Captured at c46dcf0, before EP-36, with these same synthetic fixtures.
        for version, digest in enumerate(hashes, 1):
            if version == 2: self.v2()
            if version == 3: self.v3()
            if version == 4:
                self.data['version'] = 4
                self.write()
            self.assertEqual(hashlib.sha256(self.build().encode()).hexdigest(), digest)

    def test_lean_order_closed_details_and_all_text_retained(self):
        self.v3()
        self.data['version'] = 4
        self.write()
        old = self.build()
        html = self.lean_build()
        self.assertEqual((self.root/'review/pages/dimensions.html').read_text(), old)
        registry=json.loads((self.root/'review/pages.json').read_text()) if (self.root/'review/pages.json').exists() else None
        self.assertIsNotNone(registry, 'registry file')
        titles={k:(v if isinstance(v,str) else v.get('title')) for k,v in registry.items()}
        self.assertEqual(titles['dimensions'],'Measured epistemic dimensions')
        self.assertEqual(titles['lean'],'Measured epistemic dimensions (lean)')
        self.browser(html, r"""
const HINT='The tables, provenance and caveats are in “Details” at the bottom.';
const SAMPLE='The examples are a seeded random sample, not the best cases; this is a sanity check, not labelling.';
const leafText=()=>flat(nodes.app).map(e=>e.textContent).filter(t=>typeof t==='string'&&t);
const tokens=lines=>new Set(lines.join(' ').match(/[\p{L}\p{N}]+(?:[.,][0-9]+)*/gu));
for(let n=0;n<positions.length;n++){
 moveTo(n);
 const leanText=leafText(),details=flat(nodes.app).filter(e=>e.tagName==='DETAILS');
 assert.equal(details.length,1);assert.ok(!details[0].open);assert.ok(!('open' in details[0].attributes));
 assert.equal(details[0].children[0].textContent,'Details');
 assert.equal(nodes.app.children[0].textContent,'LLM-built, no human labels; detector only');
 assert.equal(nodes.app.children[1].textContent,HINT);
 for(const [i,d] of results.dimensions.entries()){
  const section=nodes.app.children.find(e=>e.id==='dimension-'+i);
  assert.equal(section.children[0].textContent,d.name);
  assert.equal(section.children[1].textContent,d.definition);
  const why=[['T1',d.t1.pass?'passed':'failed'],['T2',d.t2.pass?'passed':'failed'],['T3',d.t3.state],['T4',d.t4.state]].filter(([,s])=>s!=='passed').map(([t,s])=>t+' '+s).join(', ');
  assert.ok(why.length);
  assert.equal(section.children[2].textContent,'Outcome: '+d.outcome+' (provisional: '+why+') · Separation '+num(d.t1.raw.auc)+' (0.5 means no separation; marked against reference sentences)');
  let k=3;
  if(i===0){assert.equal(section.children[3].textContent,SAMPLE);k=4;}
  assert.equal(section.children[k].className,'example-groups');
  assert.equal(section.children[k+1].className,'example-group');
  assert.equal(flat(section).filter(e=>e.tagName==='TABLE').length,0);
  for(const choice of choices)assert.ok(flat(section).some(e=>e.textContent?.endsWith('— '+choice)));
 }
 assert.ok(flat(details[0]).some(e=>e.textContent==='T4 outside check'));
 assert.ok(flat(details[0]).some(e=>e.textContent==='Marker family'));
 renderFull();const fullText=leafText();
 // Every original text node survives verbatim. Compare vocabulary sets too,
 // allowing only the two new labels and repeated summary fragments.
 for(const t of fullText)assert.ok(leanText.includes(t),'missing text: '+t);
 assert.deepEqual(tokens(leanText),tokens([...fullText,'Details','LLM-built, no human labels; detector only',HINT,SAMPLE,
  ...results.dimensions.map(d=>'provisional T1 T2 T3 T4 '+d.t3.state+' '+d.t4.state+' passed failed (0.5 means no separation; marked against reference sentences)')]));
 for(const t of [HINT,SAMPLE])assert.equal(leanText.filter(x=>x===t).length,1);
 render();
}
const details=flat(nodes.app).find(e=>e.tagName==='DETAILS');details.open=true;
moveTo(0);assert.equal(flat(nodes.app).find(e=>e.tagName==='DETAILS').open,true);
const button=flat(nodes.app).find(e=>e.textContent==='1 — fits');button.onclick();
await new Promise(r=>setImmediate(r));assert.equal(saved.ticks['0:0'],'fits');
assert.equal(requests.at(-1).url,'/api/answer/lean');
answer=fresh();await start();assert.equal(answer.ticks['0:0'],'fits');
""")

    def test_lean_requires_new_address_and_detector_results(self):
        self.v3();self.build()
        before=(self.root/'review/pages/dimensions.html').read_bytes()
        r=self.cli('build','--root',str(self.root/'review'),'--page','dimensions',
                   '--results',str(self.results),'--lean')
        self.assertEqual(r.returncode,2)
        self.assertIn('new page name',r.stderr)
        self.assertEqual((self.root/'review/pages/dimensions.html').read_bytes(),before)
        self.data=fixture();self.write()
        r=self.cli('build','--root',str(self.root/'review'),'--page','lean',
                   '--results',str(self.results),'--lean')
        self.assertEqual(r.returncode,2)
        self.assertIn('version 3 or 4',r.stderr)

    def test_v3_detectors_figures_level_and_groups(self):
        self.v3()
        self.browser(self.build(), r"""
const t=texts();
assert.deepEqual(groups,['agrees','disagrees']);
for(const s of ['0.730','0.710 to 0.745','modal word (matched)','Outcome: detector (provisional)','Provisional level','EP-06','frame version 3','lexicon 6',
 'LLM-built, no expert judgment','synthetic-a','aaaaaaaaaaaa','bare plural subject','Obligation wording','Hedging wording','parked','Inferred vs observed',
 'For comparison','removes','T3','failed','open','seed 20261206'])assert.ok(t.includes(s),s);
assert.ok(!/Pole measured|Two sentences|Three sentences|NaN|undefined/.test(t));
for(const kind of ['agreement','stability','heldout'])assert.equal(flat(nodes.app).filter(e=>e.className==='reading-'+kind).length,0);
assert.ok(flat(nodes.app).some(e=>/changed in EP-06/.test(e.textContent||'')));
const row=flat(nodes.app).find(e=>e.className==='example-groups');
assert.equal(row.children.length,2);
assert.ok(row.children[0].textContent.startsWith('Marker fires and the direction agrees'));
row.children[1].onclick();
const box=flat(nodes.app).find(e=>e.className==='example-group');
assert.ok(flat(box).some(e=>/direction disagrees/.test(e.textContent||'')));
tick('fits');await new Promise(r=>setImmediate(r));assert.ok(Object.keys(saved.ticks).length);
""")

    def test_v3_rendered_text_reads_cleanly(self):
        self.v3()
        self.data['dimensions'][0]['t2']['undecided_in']=['all_writers']
        self.data['dimensions'][1]['t2']['not_distinct_in']=['a','b']
        self.data['dimensions'][0]['t4']['basis']='The outside check is still running (EP-31).'
        self.write()
        self.browser(self.build(), r"""
assert.equal(document.title,'Epistemic dimensions: two provisional detectors');
const seen=[];
const check=()=>{for(const e of flat(nodes.app)){const t=e.textContent;if(typeof t!=='string'||!t)continue;seen.push(t);
 assert.ok(!t.includes('  '),'double space: '+t);assert.ok(!t.includes(' .'),'space dot: '+t);assert.ok(!/\(\s*\)/.test(t),'empty parenthesis: '+t);
 assert.ok(!t.includes('_'),'underscore: '+t);assert.ok(!/default_rng|per_document|epistemic_examples|numpy/.test(t),'jargon: '+t);}};
check();for(let n=0;n<positions.length;n++){moveTo(n);check();}
const t=seen.join('\n');
assert.ok(t.includes('outside the G-01 claim'));assert.ok(t.includes('is still running (EP-31).'));
assert.ok(t.includes('at most 2 per document within each group (a document can appear in several groups)'));
assert.ok(t.includes('The detector can fire on 90 sentences (9 %), the high-pole marked group; 71 (7.1 %) remain after the provisional level. For comparison, 11 % carry a marker of this dimension on either pole and 30 % a marker of any dimension.'));
assert.ok(!t.includes('to be settled in'));assert.ok(!t.includes('How to read this'));assert.ok(!t.includes('Pole separation'));
assert.ok(/Separation: /.test(t));
assert.ok(t.includes('Separation on the learned direction (not used)'));
assert.ok(t.includes('1,000'));assert.ok(t.includes('undecided in 1 variant'));assert.ok(t.includes('not distinct in 2 variants'));assert.ok(!t.includes('variant(s)'));
assert.ok(t.includes('Sentences the provisional level removes can still be the pole; this group is there to check.'));
assert.ok(t.includes('past auxiliary'));
for(const s of ['EP-06 is the later task','Source runs (','lexicon 6 (','frame version 3 ('])assert.ok(t.includes(s),s);
""")

    def test_v3_summary_counts_its_groups(self):
        self.v3()
        import hashlib
        digest=hashlib.sha256(json.dumps(self.data,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
        answers=self.root/'answers.json'
        answers.write_text(json.dumps({'dimensions':dict(version=1,results_sha256=digest,ticks={'0:0':'fits','0:3':'does not fit'},comments={})}))
        r=self.cli('summary','--answers',str(answers),'--page','dimensions','--results',str(self.results))
        self.assertEqual(r.returncode,0,r.stderr)
        g=json.loads(r.stdout)['dimensions'][0]['groups']
        self.assertEqual(set(g),{'agrees','disagrees'})
        self.assertEqual(g['agrees']['fits'],1);self.assertEqual(g['disagrees']['does not fit'],1)

    def test_v3_refuses_hostile_and_malformed(self):
        def ex(d):return d['dimensions'][0]['examples'][0]
        changes=[('unknown_field',lambda d:d['dimensions'][0].update(window_figures={})),
                 ('direction_score',lambda d:ex(d).update(direction_score=float('nan'))),
                 ('repeated',lambda d:d['dimensions'][1]['examples'][0].update(text=ex(d)['text'])),
                 ('pole_measured',lambda d:ex(d).update(pole_measured=True)),
                 ('provisional',lambda d:d['level'].update(provisional=False)),
                 ('outcome',lambda d:d['dimensions'][0].update(outcome='score')),
                 ('kind',lambda d:ex(d).update(kind='free_high')),
                 ('freeze_sha256',lambda d:d['basis']['runs'][0].update(freeze_sha256='<script>')),
                 ('built_by',lambda d:d['basis'].update(built_by='expert')),
                 ('dimensions',lambda d:d['dimensions'].append(copy.deepcopy(d['dimensions'][0]))),
                 ('text',lambda d:ex(d).update(text='x'*2001)),
                 ('families',lambda d:ex(d).update(families=['not_a_family'])),
                 ('removed',lambda d:d['dimensions'][0]['level_removal']['all'].update(removed=10**6)),
                 ('removed_share',lambda d:d['dimensions'][0]['level_removal']['families'][0].update(removed_share=.5)),
                 ('removed_share all',lambda d:d['dimensions'][0]['level_removal']['all'].update(removed_share=.5)),
                 ('all marked',lambda d:d['dimensions'][0]['level_removal']['all'].update(marked=91,removed_share=round(19/91,4))),
                 ('family marked',lambda d:d['dimensions'][0]['level_removal']['families'][0].update(marked=41,removed_share=round(4/41,4))),
                 ('auc outside interval',lambda d:d['dimensions'][0]['t1']['raw'].update(auc=.8)),
                 ('word list auc outside interval',lambda d:d['word_lists'][0]['t1_raw'].update(auc=.9)),
                 ('kept above sentences',lambda d:d['basis'].update(sentences_kept=2000)),
                 ('marked above kept',lambda d:d['dimensions'][0]['fires_on'].update(marked=1001)),
                 ('kept differs',lambda d:d['dimensions'][0]['fires_on'].update(kept=999)),
                 ('t1 n',lambda d:d['dimensions'][0]['t1']['raw'].update(n=89)),
                 ('one run',lambda d:d['basis'].update(runs=d['basis']['runs'][:1])),
                 ('same run twice',lambda d:d['basis']['runs'][1].update(run=d['basis']['runs'][0]['run']))]
        for field,change in changes:
            with self.subTest(field=field):
                self.v3();change(self.data);self.write()
                r=self.cli('build','--root',str(self.root/'review'),'--page','dimensions','--results',str(self.results))
                self.assertEqual(r.returncode,2,r.stderr);self.assertEqual(len(r.stderr.splitlines()),1)
                self.assertNotIn('Synthetic:',r.stderr+r.stdout)

    def v4(self):
        self.v3()
        self.data['version']=4
        for d in self.data['dimensions']:
            d['t4']={'state':'not decided','basis':'Synthetic: not decided on 10 of 10 fold-seed pairs.'}
        self.data['dimensions'][0]['examples'][3]['direction_score']=-0.0001
        self.data['dimensions'][0]['examples'][3]['document_level']=0.0
        self.write()

    def test_v4_not_decided_and_page_lines(self):
        self.v4()
        self.browser(self.build(), r"""
const seen=[];const grab=()=>{for(const e of flat(nodes.app)){const t=e.textContent;if(typeof t==='string'&&t)seen.push(t);}};
grab();for(let n=0;n<positions.length;n++){moveTo(n);grab();}
const t=seen.join('\n');
assert.ok(t.includes('Two separate measurements'));assert.ok(!t.includes('Two independent measurements'));
assert.ok(t.includes('Example text is shown as converted from the source documents; conversion slips are left as they are.'));
assert.ok(t.includes('not decided'));
assert.ok(!t.includes('-0.000'),'negative zero');assert.ok(t.includes('0.000'));
assert.ok(!/Check pole: [^·\n]*:/.test(t),'double colon');assert.ok(!/High: [^·\n]*:/.test(t),'double colon high');assert.ok(t.includes('Check the high pole — general'));
assert.ok(t.includes('passed (floor 0.65; at least 0.60 with each rival matched or removed)'));
""")

    def test_v3_page_unchanged_by_v4_lines(self):
        self.v3()
        self.browser(self.build(), r"""
const t=texts();assert.ok(t.includes('Two independent measurements'));assert.ok(!t.includes('Example text is shown as converted'));
assert.ok(!t.includes('passed (floor'));
""")

    def test_not_decided_only_in_v4_and_zero_kept_refused(self):
        def zero(d):
            d['basis']['sentences_kept']=0
            for x in d['dimensions']:
                x['fires_on'].update(kept=0,marked=0);x['t1']['raw']['n']=0
                for f in x['fires_on']['families']:f['marked']=0
                for f in [*x['level_removal']['families'],x['level_removal']['all']]:f.update(marked=0,removed=0,removed_share=None)
        for name,setup,change in [('v3 not decided',self.v3,lambda d:d['dimensions'][0]['t4'].update(state='not decided')),
                                  ('v3 zero kept',self.v3,zero),('v4 zero kept',self.v4,zero),
                                  ('v5',self.v4,lambda d:d.update(version=5))]:
            with self.subTest(name):
                setup();change(self.data);self.write()
                r=self.cli('build','--root',str(self.root/'review'),'--page','dimensions','--results',str(self.results))
                self.assertEqual(r.returncode,2,r.stderr)

    def test_v1_and_v2_still_accepted_beside_v3(self):
        self.build()
        self.v2()
        r=self.cli('build','--root',str(self.root/'review2'),'--page','dimensions','--results',str(self.results))
        self.assertEqual(r.returncode,0,r.stderr)

    def test_v2_undefined_figures_and_stability_labels(self):
        self.v2()
        self.browser(self.build(), "assert.ok(!/NaN|undefined|\\bnull\\b/.test(texts()));assert.ok(texts().includes('Different seeds, median agreement'));assert.ok(texts().includes('not computed in this run'));")

    def test_v2_outcomes_are_optional_and_validated(self):
        self.v2()
        self.browser(self.build(), "assert.ok(!texts().includes('Outcome:'));")
        for outcome in ('detector', 'score', 'marker score only (word list)', 'parked'):
            with self.subTest(outcome=outcome):
                self.data['dimensions'][0]['outcome'] = outcome
                self.write()
                self.browser(self.build(), "assert.ok(texts().includes('Outcome: " + outcome + "'));")
        for outcome in ('unknown', None, True, []):
            with self.subTest(outcome=outcome):
                self.data['dimensions'][0]['outcome'] = outcome
                self.write()
                result = self.cli('build','--root',str(self.root/'review'),'--page','dimensions','--results',str(self.results))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('outcome', result.stderr)

    def test_attribution_not_distinct_is_withheld(self):
        self.v2()
        self.data['dimensions'][0]['shape'] = 'not_distinct'
        self.write()
        self.browser(self.build(), "const section=nodes.app.children.find(e=>e.id==='dimension-0');assert.ok(!flat(section).some(e=>(e.textContent||'').includes('not distinct')));assert.ok(flat(section).some(e=>e.textContent==='Shape: not reported for attribution'));")

    def test_bars_scale_to_largest_absolute_example_score(self):
        self.data['dimensions'][0]['examples'][0].update(marker_score=1, direction_score=-3.5)
        self.write()
        self.browser(self.build(), "const fills=flat(nodes.app).filter(e=>e.className==='bar-fill');assert.equal(fills[1].style.width,'50%');assert.equal(fills[1].style.left,'0%');assert.ok(Math.abs(parseFloat(fills[0].style.width)-50/3.5)<1e-8);")

    def test_null_clause_coherence_builds(self):
        self.data['unit_comparison']['rows'][0].update(unit='clause', coherence=None)
        self.write()
        self.browser(self.build(), "assert.ok(texts().includes('not defined for this unit'));assert.ok(texts().includes('a clause has no smaller member'));")

    def test_undefined_agreement_and_stability(self):
        stats = self.data['dimensions'][0]['units']['sentence']
        stats['agreement'] = dict.fromkeys(stats['agreement'])
        stats['stability'] = dict.fromkeys(stats['stability'])
        self.data['unit_comparison']['rows'][0].update(agreement=None, stability=None)
        self.write()
        self.browser(self.build(), "assert.ok(texts().includes('not defined for this unit'));assert.ok(!/NaN|\\bnull\\b/.test(texts()));")
        # An interval can also have undefined endpoints, without losing its shape check.
        stats['agreement']['ci'] = [None, None]
        self.write()
        self.build()

    def test_nullable_fields_do_not_relax_schema(self):
        for mutate, field in [
            (lambda d: d['unit_comparison']['rows'][0].update(extra=None), 'unknown_field'),
            (lambda d: d['unit_comparison']['rows'][0].pop('unit'), '.unit'),
            (lambda d: d['dimensions'][0].pop('definition'), '.definition'),
            (lambda d: d['dimensions'][0]['units']['sentence'].update(marker_coverage=None), 'marker_coverage'),
            (lambda d: d['dimensions'][0]['units']['sentence']['stability'].update(split_half_min='undefined'), 'split_half_min'),
        ]:
            with self.subTest(field=field):
                self.data = fixture(); mutate(self.data); self.write()
                r = self.cli('build', '--root', str(self.root/'review'), '--page', 'dimensions', '--results', str(self.results))
                self.assertEqual(r.returncode, 2)
                self.assertIn(field, r.stderr)

    def test_figures_have_reading_aids_and_percentages(self):
        self.browser(self.build(), r'''
for(const [kind,words] of Object.entries({agreement:'what shuffled directions give',stability:'built from different writers',coverage:'no marker',heldout:'unseen example pairs',position:'predict document position',overlap:'distinct',coherence:'smaller members'})){
 const nodesOfKind=flat(nodes.app).filter(e=>e.className==='reading-'+kind);
 assert.ok(nodesOfKind.length,kind);assert.ok(nodesOfKind.some(e=>e.textContent.includes(words)),kind);
}
assert.ok(!texts().includes('net of'));assert.ok(texts().includes('floor: 0.020'));
for(const share of ['50 %','80 %','70 %','10 %'])assert.ok(texts().includes(share),share);
assert.ok(texts().includes('two random halves of the example pairs'));
assert.ok(texts().includes('writers understood the contrast differently'));
assert.ok(!/\bchance\b|\bnull\b/.test(texts()));
const intro=nodes.app.children[0];
assert.ok(intro.children.findIndex(e=>e.tagName==='NAV')<intro.children.findIndex(e=>e.className==='caveats'));
assert.ok(texts().includes('What this does not show'));
''')

    def test_summary_rules_on_contrasting_dimensions(self):
        other = copy.deepcopy(self.data['dimensions'][0])
        other.update(id='weak', name='Weak synthetic')
        other['units']['sentence'].update(marker_coverage=.22)
        other['units']['sentence']['agreement']['spearman'] = .25
        other['units']['sentence']['stability']['between_writers_min'] = .5
        self.data['dimensions'].append(other); self.write()
        self.browser(self.build(), r'''
const summaries=flat(nodes.app).filter(e=>e.className==='dimension-summary').map(e=>e.textContent);
assert.equal(summaries.length,2);
assert.ok(summaries[0].includes('Markers fire on 50 % of sentences'));
assert.ok(summaries[0].includes('agree strongly'));
assert.ok(summaries[1].includes('Markers fire on 22 % of sentences'));
assert.ok(summaries[1].includes('agree weakly'));
assert.ok(summaries[1].includes('agree moderately'));
for(const [value,word] of [[.7,'strongly'],[.4,'moderately'],[.2,'weakly'],[-.1,'not at all']])assert.equal(strength(value),word);
''')

    def test_groups_comment_and_signed_bars(self):
        self.browser(self.build(), r'''
const row=flat(nodes.app).find(e=>e.className==='example-groups');
assert.equal(row.children.length,3);
assert.deepEqual(row.children.map(e=>e.attributes['aria-pressed']),['true','false','false']);
const section=nodes.app.children.find(e=>e.id==='dimension-0');
assert.ok(section.children.indexOf(row)<section.children.findIndex(e=>e.className==='example-group'));
const label=section.children.find(e=>e.className==='comment-label');
assert.equal(label.children.length,0);assert.equal(label.htmlFor,'comment-0');
assert.ok(section.children.some(e=>e.tagName==='TEXTAREA'&&e.id===label.htmlFor));
const bars=flat(nodes.app).filter(e=>e.className==='signed-bar');assert.equal(bars.length,2);
assert.ok(bars.every(e=>e.children.some(c=>c.className==='bar-centre')));
assert.equal(bars[0].children.find(e=>e.className==='bar-fill').style.left,'50%');
assert.equal(bars[1].children.find(e=>e.className==='bar-fill').style.left,'30%');
assert.ok(flat(nodes.app).some(e=>e.className==='bar-poles'&&e.children.map(c=>c.textContent).join('|')==='own|attributed'));
row.children[1].onclick();
assert.deepEqual(flat(nodes.app).find(e=>e.className==='example-groups').children.map(e=>e.attributes['aria-pressed']),['false','true','false']);
''')

    def test_tick_preserves_nodes_and_vertical_arrow_scrolling(self):
        self.browser(self.build(), r'''
const before=flat(nodes.app);const button=before.find(e=>e.textContent==='1 — fits');
button.onclick();const after=flat(nodes.app);assert.equal(after.length,before.length);before.forEach((node,i)=>assert.equal(after[i],node));
assert.equal(button.attributes['aria-pressed'],'true');
for(const key of ['ArrowUp','ArrowDown'])handlers.keydown({key,preventDefault(){assert.fail('native scrolling suppressed')}});
assert.equal(active,0);
handlers.keydown({key:'ArrowRight',preventDefault(){}});assert.equal(active,1);
''')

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
        changes = [('version',lambda d:d.update(version=5)),('definition',lambda d:d['dimensions'][0].pop('definition')),('marker_score',lambda d:d['dimensions'][0]['examples'][0].update(marker_score=float('nan'))),('examples',lambda d:d['dimensions'][0].update(examples=d['dimensions'][0]['examples']*21))]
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
function element(tag){return {tagName:tag.toUpperCase(),children:[],style:{},append(e){if(e.parentNode)e.parentNode.children=e.parentNode.children.filter(c=>c!==e);e.parentNode=this;this.children.push(e)},replaceChildren(){this.children=[]},attributes:{},setAttribute(k,v){this.attributes[k]=v},scrollIntoView(){},focus(){},classList:{toggle(){}}};}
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
