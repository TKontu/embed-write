const app=document.getElementById('app'),status=document.getElementById('status');
const endpoint='/api/answer/'+initial.page,results=initial.results;
const choices=['fits','does not fit','unsure'],v3=results.version===3||results.version===4,v4=results.version===4,groups=v3?['agrees','disagrees']:results.version===2?['both_high','both_low','disagree','free_high','free_low']:['both_high','both_low','disagree'];
const unitNames={clause:'Clause',sentence:'Sentence',window2:'Two sentences',window3:'Three sentences'};
let answer=fresh(),ready=false,dirty=false,saving=false,active=0;
const positions=results.dimensions.flatMap((d,i)=>groups.flatMap(g=>d.examples.map((e,j)=>({i,j,e})).filter(p=>p.e.kind===g)));
const visibleGroup=results.dimensions.map(d=>groups.find(g=>d.examples.some(e=>e.kind===g)));
const selected=results.dimensions.map(d=>groups.map(g=>d.examples.findIndex(e=>e.kind===g)));
function fresh(){return {version:1,results_sha256:initial.results_sha256,ticks:{},comments:{}};}
function el(tag,text,parent=app,verbatim=false){const e=document.createElement(tag);if(text!==undefined)e.textContent=verbatim?String(text):String(text).replace(/\b(?:EP|G|D)-\d+\b/g,'').replace(/\(\s*\)/g,'');parent.append(e);return e;}
function num(n){if(n===null)return 'not defined for this unit';if(n===undefined)return '—';const s=Number(n).toFixed(3);return v4&&s==='-0.000'?'0.000':s;}
// Reading aids only; thresholds belong to the operator.
// Summary rule: prefer sentences, otherwise the first supplied unit; describe coverage,
// agreement over that unit population, then the lowest between-writer stability.
const READING={strong:.7,moderate:.4,weak:.2};
const unitPlurals={clause:'clauses',sentence:'sentences',window2:'two-sentence windows',window3:'three-sentence windows'};
const defined=n=>typeof n==='number'&&Number.isFinite(n);
function strength(n){return n>=READING.strong?'strongly':n>=READING.moderate?'moderately':n>=READING.weak?'weakly':'not at all';}
function pct(n){return defined(n)?(100*n).toFixed(1).replace(/\.0$/,'')+' %':num(n);}
function agree(n){return defined(n)?'The two measurements agree '+strength(n)+' ('+num(n)+')':num(n);}
function reading(parent,kind,text){const p=el('p',text,parent);p.className='reading-'+kind;return p;}
function summaryLine(d){
 const unit=Object.hasOwn(d.units,'sentence')?'sentence':Object.keys(d.units)[0],s=d.units[unit],a=s.agreement?.spearman,w=s.stability?.between_writers_min;
 return (s.marker_coverage!==undefined?'Markers fire on '+pct(s.marker_coverage)+' of '+unitPlurals[unit]+'. ':'')+
  (defined(a)?'Across these '+unitPlurals[unit]+', the measurements agree '+strength(a)+'. ':'Agreement: '+num(a)+'. ')+
  (defined(w)?"Different writers’ directions agree "+strength(w)+'.':"Different writers’ agreement: "+num(w)+'.');
}
function agreementText(a){
 return agree(a.spearman)+(a.ci!==undefined?' · uncertainty interval: '+(Array.isArray(a.ci)?a.ci.map(num).join(' to '):num(a.ci)):'')+
  (a.null!==undefined?' · shuffled floor: '+num(a.null)+' (average size, ignoring sign)':'')+
  (a.docs_positive_share!==undefined?' · documents with positive agreement: '+pct(a.docs_positive_share):'');
}
function shapeLabel(d){
 if(d.shape==='not_distinct'&&['attributed_own','attribution_frame'].includes(d.id))return 'not reported for attribution';
 return {two_sided:'two-sided',one_sided_high:'one-sided (high)',one_sided_low:'one-sided (low)',not_distinct:'not distinct'}[d.shape];
}
function groupLabel(d,g){
 if(v3)return {agrees:'Marker fires and the direction agrees (the detector’s set)',disagrees:'Marker fires, the direction disagrees (outside the detector’s set)'}[g];
 return {both_high:'High scores: '+d.pole_high,both_low:'Low scores: '+d.pole_low,disagree:'The measurements disagree',free_high:'Marker-free, high direction: '+d.pole_high,free_low:'Marker-free, low direction: '+d.pole_low}[g];
}
const tickButtons=new Map();
function updateTick(key){for(const [choice,b] of tickButtons.get(key)||[]){b.pressed=answer.ticks[key]===choice;b.setAttribute('aria-pressed',String(b.pressed));}}
function table(parent,headers,rows,verbatim=false){const wrap=el('div',undefined,parent);wrap.className='table-wrap';const t=el('table',undefined,wrap),h=el('tr',undefined,t);headers.forEach(x=>el('th',x,h,verbatim));rows.forEach(row=>{const tr=el('tr',undefined,t);row.forEach(x=>el('td',x,tr,verbatim));});}
function validateResume(a){
 if(!a||a.version!==1||a.results_sha256!==initial.results_sha256||!a.ticks||typeof a.ticks!=='object'||Array.isArray(a.ticks)||!a.comments||typeof a.comments!=='object'||Array.isArray(a.comments))throw Error('Mismatch');
 const ids=new Set(positions.map(p=>p.i+':'+p.j));
 if(Object.entries(a.ticks).some(([k,v])=>!ids.has(k)||!choices.includes(v)))throw Error('Ticks');
 if(Object.entries(a.comments).some(([k,v])=>!results.dimensions.some((_,i)=>String(i)===k)||typeof v!=='string'||v.length>4000))throw Error('Comments');
}
function render(){
 app.replaceChildren();tickButtons.clear();
 const intro=el('section');intro.id='intro';el('h2','What you are checking',intro);
 el('p',(v4?'Two separate':'Two independent')+' measurements describe each dimension: marker words and a learned direction. There are no human labels. Built by: '+results.basis.built_by,intro);
 if(v3)introV3(intro);else el('p',results.basis.documents+' documents'+(results.basis.units?' · '+Object.entries(results.basis.units).map(([u,n])=>n+' '+unitNames[u].toLowerCase()).join(' · '):''),intro);
 if(results.basis.embedder)el('small','Text model: '+results.basis.embedder,intro);
 if(results.basis.pairs)el('small','Contrast pairs: '+Object.entries(results.basis.pairs).map(([k,v])=>(k==='writers'?'writers':'pairs per dimension')+' '+v).join(' · '),intro);
 el('p',v3?'Look at each example and tick whether it reads as the high pole of its dimension. The examples are a seeded random sample, not the best cases. This is a sanity check, not ground-truth labelling.':'Look at each example and tick whether it fits the pole shown. For disagreements, check the high pole named on the example. This is a sanity check, not ground-truth labelling.',intro);
 el('p','1 = fits · 2 = does not fit · 3 = unsure. Left/right arrow keys or j/k move between examples. Each dimension shows one example at a time; use the group buttons to see the rest.',intro);
 if(v3)el('p','Separation: the chance that a marked sentence scores higher on the learned direction than a reference sentence of the same document; 0.5 means no separation, 1 means complete separation.',intro);
 else{const note=el('details',undefined,intro);el('summary','How to read this',note);
 el('p',`Reading aids: strongly ≥ ${READING.strong}; moderately ≥ ${READING.moderate}; weakly ≥ ${READING.weak}; not at all below ${READING.weak}, including negative values. These are reading aids, not acceptance thresholds. Bars share a scale set by the largest absolute example score in each dimension, with zero at the centre; the exact number is beside each bar. Higher scores mean the high pole, not better writing.`,note);
 reading(note,'agreement','Agreement measures whether markers and directions rank the same passages alike; higher is better, while a weak figure limits trust in a shared signal. The interval shows uncertainty across documents: wider means less certainty. The floor is what shuffled directions give, shown separately; it is not subtracted. The percentage of documents with positive agreement shows how widely the pattern holds; higher is better, but barely positive still counts.');
 reading(note,'stability',"Stability checks the same direction built from two random halves of the example pairs, and built from different writers’ pairs; higher is better, and the lowest agreement is shown. A low between-writer figure means the writers understood the contrast differently.");
 reading(note,'coverage','Marker coverage is the percentage of passages with a marker; higher means wider coverage, not better accuracy, and no marker does not prove the low pole.');
  reading(note,'heldout','These scores show how often the high pole scores above the low pole on example pairs: higher is better, but success on constructed pairs does not prove accuracy on corpus passages. The learned direction uses unseen example pairs; markers are checked on all pairs. Marker ties are pairs the markers cannot distinguish; fewer ties is better.');
 reading(note,'poles','Pole separation is the share of pairs where the first group scores above the second: 0.5 means no separation, higher means more separation. Groups measured gives their passage counts. The interval resamples whole documents; lowest-document figures use documents with at least 30 passages in each group.');}
 const nav=el('nav',undefined,intro);results.dimensions.forEach((d,i)=>{const a=el('a',d.name,nav);a.href='#dimension-'+i;});
 const caveats=el('aside',undefined,intro);caveats.className='caveats';el('h3','What this does not show',caveats);
 (results.caveats||[]).forEach(c=>el('p',c,caveats,v3));
 results.dimensions.forEach((d,i)=>{
  const section=el('section');section.id='dimension-'+i;el('h2',d.name,section);el('p',v4?'High pole — '+d.pole_high+' · Low pole — '+d.pole_low:'High: '+d.pole_high+' · Low: '+d.pole_low,section);el('p',d.definition,section);if(d.markers)el('small','Marker families: '+d.markers,section);
  if(v3)dimensionV3(section,d);else{el('p',summaryLine(d),section).className='dimension-summary';
  table(section,['Unit and passages measured','Agreement','Stability','Marker coverage'],Object.entries(d.units).map(([u,s])=>{
   const a=s.agreement||{},st=s.stability||{};
   return [unitNames[u]+(s.n!==undefined?' ('+s.n+' passages)':''),agreementText(a),Object.entries(st).filter(([k])=>k!=='not_defined').map(([k,v])=>({split_half_min:'Random halves, lowest agreement',between_writers_min:'Different writers, lowest agreement',between_writers_median:'Different writers, median agreement',between_seeds_min:'Different seeds, lowest agreement',between_seeds_median:'Different seeds, median agreement'}[k])+': '+num(v)).join(' · ')||'—',pct(s.marker_coverage)];
  }));
  if(results.version===2){
   table(section,['Unit','Pole comparison','Separation','Uncertainty interval','Groups measured','Lowest area','Lowest document','Within document'],Object.entries(d.units).flatMap(([u,s])=>Object.entries(s.poles).map(([k,p])=>[
    unitNames[u],{high_vs_free:'High vs marker-free',free_vs_low:'Marker-free vs low',high_vs_low:'High vs low'}[k],num(p.auc),Array.isArray(p.ci)?p.ci.map(num).join(' to '):num(p.ci),p.n+' vs '+p.n_reference,num(p.lowest_area),num(p.lowest_document),num(p.within_document)+(p.not_defined?' · '+p.not_defined:'')
   ])));
  }
  if(d.heldout_pairs){
   el('small','Pair checks: '+Object.entries(d.heldout_pairs).filter(([k])=>k!=='not_defined').map(([k,v])=>({direction:'learned direction (held out)',markers:'markers (all pairs)',marker_ties:'marker ties'}[k])+': '+pct(v)).join(' · '),section);
  }
  }
  if(d.outcome&&!v3)el('p','Outcome: '+d.outcome,section);
  if(d.shape)el('p','Shape: '+shapeLabel(d),section);
  const scale=d.examples.reduce((m,e)=>Math.max(m,Math.abs(e.marker_score||0),Math.abs(e.direction_score||0)),0)||1;
  if(v4)el('p','Example text is shown as converted from the source documents; conversion slips are left as they are.',section);
  const groupRow=el('div',undefined,section);groupRow.className='example-groups';groupRow.setAttribute('aria-label','Example groups');
  groups.forEach((g,gi)=>{
   const count=d.examples.filter(e=>e.kind===g).length;
   const b=el('button',groupLabel(d,g)+' ('+count+')',groupRow);
   b.setAttribute('aria-pressed',String(visibleGroup[i]===g));b.disabled=!count;
   b.onclick=()=>moveTo(positions.findIndex(p=>p.i===i&&p.j===selected[i][gi]));
  });
  groups.forEach((g,gi)=>{
   const members=d.examples.map((e,j)=>({e,j})).filter(p=>p.e.kind===g);if(!members.length)return;
   if(visibleGroup[i]!==g)return;
   const box=el('div',undefined,section);box.className='example-group';el('h3',groupLabel(d,g),box);
   if(d.shape)el('p','Shape: '+shapeLabel(d),box);
   if(v3&&g==='disagrees')el('p','Sentences the provisional level removes can still be the pole; this group is there to check.',box);
   const measured=d.example_groups?.[g]?.pole_measured;
   if(measured!==undefined)el('p','Pole measured: '+(measured===null?'not applicable':measured?'yes':'no'),box);
   if(measured===false)el('p','The markers do not measure this pole. These examples show only what the scores do here.',box);
   const index=members.findIndex(p=>p.j===selected[i][gi]),p=members[Math.max(0,index)],e=p.e,j=p.j;
   el('small','Example '+(Math.max(0,index)+1)+' of '+members.length+(v4?' · Check the high pole — ':' · Check pole: ')+(g==='both_low'||g==='free_low'?d.pole_low:d.pole_high)+(e.unit?' · '+unitNames[e.unit]:'')+(e.area?' · '+e.area:''),box);
   const card=el('div',undefined,box);card.className='example';card.id='example-'+i+'-'+j;
   function context(label,text){if(!text)return;const c=el('div',undefined,card);c.className='context';el('strong',label,c);el('span',text,c,true);}
   context('Context before',e.context_before);el('p',e.text,card,true).className='example-text';context('Context after',e.context_after);
   const bars=el('div',undefined,card);bars.className='bars';
   ['marker_score','direction_score'].forEach(k=>{
    if(e[k]===undefined||v3)return;
    const item=el('div',undefined,bars);el('span',(k==='marker_score'?'Markers':'Learned direction')+' '+num(e[k]),item);
    const poles=el('div',undefined,item);poles.className='bar-poles';el('span',d.pole_low,poles);el('span',d.pole_high,poles);
    const bar=el('div',undefined,item);bar.className='signed-bar';bar.setAttribute('role','img');bar.setAttribute('aria-label',d.pole_low+' to '+d.pole_high+', score '+num(e[k])+', centre zero');
    const value=e[k]/scale,fill=el('span',undefined,bar);fill.className='bar-fill';fill.style.left=(50+Math.min(0,value)*50)+'%';fill.style.width=(Math.abs(value)*50)+'%';
    el('span',undefined,bar).className='bar-centre';
   });
   if(v3){el('small','Marker families: '+e.families.map(plain).join(', '),card);el('small','Direction score '+num(e.direction_score)+(e.direction_score>=e.document_level?' at or above':' below')+' the level of its document ('+num(e.document_level)+')',card);}
   if(e.marker_hits)el('small','Marker words: '+(e.marker_hits.map(h=>v3?String(h).replace(/^([a-z_]+):/,(m,f)=>plain(f)+':'):h).join(', ')||'none'),card);
   const key=i+':'+j;tickButtons.set(key,[]);
   choices.forEach((choice,c)=>{const b=el('button',(c+1)+' — '+choice,box);b.disabled=!ready;tickButtons.get(key).push([choice,b]);b.pressed=answer.ticks[key]===choice;b.setAttribute('aria-pressed',String(b.pressed));b.onclick=()=>{active=positions.findIndex(p=>p.i===i&&p.j===j);tick(choice);};});
   members.forEach((p,n)=>{const b=el('button',String(n+1),box);b.setAttribute('aria-label','Show example '+(n+1));b.onclick=()=>moveTo(positions.findIndex(q=>q.i===i&&q.j===p.j));});
  });
  const label=el('label','Comment on this dimension (optional)',section);label.className='comment-label';label.htmlFor='comment-'+i;const comment=el('textarea',undefined,section);comment.id=label.htmlFor;comment.maxLength=4000;comment.value=answer.comments[i]||'';comment.disabled=!ready;comment.oninput=()=>{answer.comments[i]=comment.value;changed();};
 });
 if(v3){listsV3();return;}
 const last=el('section');el('h2','Comparing the measurements',last);
 if(results.unit_comparison){
  const c=results.unit_comparison;el('p',c.favoured?'Favoured unit: '+unitNames[c.favoured]:'The figures do not separate the units',last);
  reading(last,'unit-agreement','Unit agreement averages marker–direction agreement across dimensions; higher is better, but a high average can hide a weak dimension.');
  reading(last,'unit-stability','Unit stability averages each dimension’s lower stability figure; higher is better, but inspect the individual dimensions before trusting the average.');
  reading(last,'coherence','Coherence is the percentage of sampled units whose smaller members do not span opposing poles, averaged across dimensions; higher means less mixing, not necessarily better measurement.');
  if(c.rows)table(last,['Unit','Agreement','Stability','Coherence'],c.rows.map(r=>[unitNames[r.unit],num(r.agreement),num(r.stability),pct(r.coherence)+(r.coherence===null&&r.unit==='clause'?' — a clause has no smaller member':'')]));
  if(c.note)el('p',c.note,last);
 }
 const o=results.dimension_overlap;if(o?.ids&&o.cosine){
  el('h3','Overlap between dimensions',last);
  reading(last,'overlap','Overlap measures how similarly two directions point: near 1 means alike, near 0 means distinct, and near −1 means opposite. Higher is not better: large values in either direction may mean dimensions repeat each other; a dimension compared with itself is always 1.');
  const names=o.ids.map(id=>results.dimensions.find(d=>d.id===id).name);table(last,['Dimension',...names],o.cosine.map((row,i)=>[names[i],...row.map(num)]));
 }
 if(results.position){
  el('h3','Position in the document',last);
  reading(last,'position','These figures measure how well dimension scores predict document position in held-out documents; higher is better, 1 is perfect, 0 gives no improvement over the mean, and negative is worse. Compare with shuffled positions: a small advantage gives little evidence of document structure.');
  if(results.position.not_defined)el('p',results.position.not_defined,last);
  Object.entries(results.position).filter(([k])=>k!=='not_defined').forEach(([k,v])=>el('p',(k==='r2'?'Position prediction':'Prediction after shuffling positions')+': '+num(v),last));
 }

}
const plain=f=>String(f).replace(/_/g,' ');
const count=n=>String(n).replace(/\B(?=(\d{3})+(?!\d))/g,',');
const variants=n=>n+(n===1?' variant':' variants');
if(v3)document.title='Epistemic dimensions: two provisional detectors';
function introV3(intro){
 const b=results.basis,h=document.querySelector?.('h1');if(h)h.textContent=document.title;
 el('p',count(b.documents)+' documents · '+count(b.sentences)+' sentences ('+count(b.sentences_kept)+' after exact duplicates) · frame version '+b.frame_version+' (the version of the corpus split into sentences) · lexicon '+b.lexicon+' (the version of the marker word lists)',intro);
 el('small','Source runs (the two frozen experiment runs the figures are copied from): '+b.runs.map(r=>r.run+' (freeze '+r.freeze_sha256.slice(0,12)+')').join(' · ')+' · this file’s freeze '+b.page_freeze_sha256.slice(0,12),intro,true);
 const l=el('div',undefined,intro);l.className='caveats';el('h3','Provisional level: when “the direction agrees”',l);
 el('p',results.level.rule,l);el('p',results.level.note,l,true);el('small',results.level.confirmed_in+' is the later task in the plan that settles this level.',l,true);
 const s=results.sample;el('small','Examples: seed '+s.seed+' · per dimension up to '+s.agrees+' where the direction agrees and '+s.disagrees+' where it disagrees · at most '+s.per_document+' per document within each group (a document can appear in several groups) · no sentence twice. A seeded random order spread over the marker families; scores play no part in the choice, so these are not the best cases.',intro);
}
function dimensionV3(section,d){
 el('p','Outcome: '+d.outcome+(d.outcome_provisional?' (provisional)':'')+'. '+d.outcome_reason,section).className='dimension-summary';
 const t1=d.t1,r=t1.raw,lo=t1.lowest_rival;
 table(section,['Test','Answer','Figure and basis'],[
  ['T1 holds under controls',t1.pass?(v4?'passed (floor 0.65; at least 0.60 with each rival matched or removed)':'passed'):'failed','Separation '+num(r.auc)+' (interval '+r.ci.map(num).join(' to ')+'), '+count(r.n)+' marked sentences against '+count(r.n_reference)+' reference sentences (marker-free, and without a past auxiliary or a negation), inside documents. Lowest under a rival: '+num(lo.auc)+', '+lo.rival+' ('+lo.form+')'],
  ['T2 distinct',d.t2.pass?'passed':'failed','Rule answer: '+d.t2.answer+(d.t2.not_distinct_in.length?' · not distinct in '+variants(d.t2.not_distinct_in.length):'')+(d.t2.undecided_in.length?' · undecided in '+variants(d.t2.undecided_in.length):'')],
  ['T3 agrees beyond the marker words',d.t3.state,d.t3.basis],
  ['T4 outside check',d.t4.state,d.t4.basis]],true);
 const f=d.fires_on;
 el('h3','What the detector fires on',section);
 const lr=d.level_removal,left=f.marked-lr.all.removed;
 el('p','The detector can fire on '+count(f.marked)+' sentences ('+pct(f.marked/f.kept)+'), the high-pole marked group; '+count(left)+' ('+pct(left/f.kept)+') remain after the provisional level. For comparison, '+pct(f.coverage_dimension)+' carry a marker of this dimension on either pole and '+pct(f.coverage_any)+' a marker of any dimension. Shares are of the '+count(f.kept)+' kept sentences.',section);
 table(section,['Marker family','Marked sentences','The provisional level removes'],[
  ...lr.families.map(x=>[plain(x.family),count(x.marked),count(x.removed)+' ('+pct(x.removed_share)+')']),
  ['All marked sentences',count(lr.all.marked),count(lr.all.removed)+' ('+pct(lr.all.removed_share)+')'+(lr.no_level?' · '+count(lr.no_level)+' in documents without a level':'')]],true);
 el('small','A sentence may carry more than one family. Candidates for the examples: '+count(d.candidates.agrees)+' agree, '+count(d.candidates.disagrees)+' disagree.',section);
}
function listsV3(){
 const last=el('section');el('h2','Not shown as detectors',last);
 el('h3','Word lists (marker score only, outside the G-01 claim)',last,true);
 table(last,['Name','Status','Recorded figures'],results.word_lists.map(w=>[w.name,w.status,'Separation on the learned direction (not used): '+num(w.t1_raw.auc)+' (interval '+w.t1_raw.ci.map(num).join(' to ')+', '+count(w.t1_raw.n)+' marked) · distinctness test '+(w.t2_pass?'passed':'failed')+' ('+w.t2_answer+')']),true);
 el('h3','Parked',last);
 results.parked.forEach(p=>el('p',p.name+': '+p.status,last));
}
function moveTo(n){if(n<0||n>=positions.length)return;active=n;const p=positions[n];visibleGroup[p.i]=p.e.kind;selected[p.i][groups.indexOf(p.e.kind)]=p.j;render();document.getElementById('example-'+p.i+'-'+p.j).scrollIntoView({block:'center'});}
function tick(choice){if(!ready||!positions[active])return;const p=positions[active];const key=p.i+':'+p.j;answer.ticks[key]=choice;updateTick(key);changed();}
function changed(){dirty=true;status.textContent='Saving…';save();}
async function save(){
 if(!ready||saving)return;saving=true;
 try{while(dirty){dirty=false;const response=await fetch(endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(answer)});if(!response.ok)throw Error('Save');}status.textContent='Saved';document.getElementById('retry').hidden=true;}
 catch(e){dirty=true;status.textContent='Not saved. Keep this page open and retry.';document.getElementById('retry').hidden=false;}
 finally{saving=false;}
}
document.getElementById('retry').onclick=save;
window.addEventListener('beforeunload',event=>{if(dirty||saving){event.preventDefault();event.returnValue='';}});
document.addEventListener('keydown',event=>{
 if(!ready||event.ctrlKey||event.metaKey||event.altKey||event.repeat||['TEXTAREA','INPUT','SELECT'].includes(event.target?.tagName))return;
 if(['1','2','3'].includes(event.key))tick(choices[Number(event.key)-1]);
 else if(['j','ArrowRight'].includes(event.key))moveTo(active+1);
 else if(['k','ArrowLeft'].includes(event.key))moveTo(active-1);else return;
 event.preventDefault();
});
async function start(){
 ready=false;render();let timer;const controller=new AbortController();
 try{
  const value=await Promise.race([(async()=>{const r=await fetch(endpoint,{signal:controller.signal});if(r.status===404)return null;if(!r.ok)throw Error('Resume');return r.json();})(),new Promise((_,reject)=>{timer=setTimeout(()=>{controller.abort();reject(Error('Timeout'));},5000);})]);
  if(value!==null){validateResume(value);answer=value;}else answer=fresh();ready=true;render();status.textContent=value?'Saved answers restored':'Ready — no answers saved yet';
 }catch(e){status.textContent='Saving unavailable. Results remain readable; reload to retry safely.';}
 finally{clearTimeout(timer);}
}
start();
// EP-36 lean extension
// Included only by build --lean. Reuse the complete renderer and its event handlers;
// move existing nodes so every figure, caveat and original text remains available.
const renderFull=render;
render=function(){
 const wasOpen=Array.from(app.children).find(e=>e.tagName==='DETAILS')?.open||false;
 renderFull();
 const original=Array.from(app.children);
 app.replaceChildren();
 el('p','LLM-built, no human labels; detector only');
 el('p','The tables, provenance and caveats are in “Details” at the bottom.');
 const details=document.createElement('details');details.open=wasOpen;
 el('summary','Details',details);
 for(const section of original){
  const i=results.dimensions.findIndex((d,i)=>section.id==='dimension-'+i);
  if(i<0){details.append(section);continue;}
  const d=results.dimensions[i],children=Array.from(section.children);
  const folded=el('section',undefined,details);el('h2',d.name,folded);
  section.replaceChildren();app.append(section);
  section.append(children[0]); // name
  section.append(children[2]); // definition
  // Why provisional: every test not passed, read from the results file.
  const why=[['T1',d.t1.pass?'passed':'failed'],['T2',d.t2.pass?'passed':'failed'],['T3',d.t3.state],['T4',d.t4.state]].filter(([,s])=>s!=='passed').map(([t,s])=>t+' '+s).join(', ');
  el('p','Outcome: '+d.outcome+(d.outcome_provisional?' (provisional'+(why?': '+why:'')+')':'')+' · Separation '+num(d.t1.raw.auc)+' (0.5 means no separation; marked against reference sentences)',section).className='dimension-summary';
  if(i===0)el('p','The examples are a seeded random sample, not the best cases; this is a sanity check, not labelling.',section);
  for(const node of children.slice(1)){
   if(node===children[2])continue;
   if(['example-groups','example-group','comment-label'].includes(node.className)||node.tagName==='TEXTAREA')section.append(node);
   else folded.append(node);
  }
 }
 app.append(details);
};
