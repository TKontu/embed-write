const app=document.getElementById('app'),status=document.getElementById('status');
const endpoint='/api/answer/'+initial.page,results=initial.results;
const choices=['fits','does not fit','unsure'],groups=['both_high','both_low','disagree'];
const unitNames={clause:'Clause',sentence:'Sentence',window2:'Two sentences',window3:'Three sentences'};
let answer=fresh(),ready=false,dirty=false,saving=false,active=0;
const positions=results.dimensions.flatMap((d,i)=>groups.flatMap(g=>d.examples.map((e,j)=>({i,j,e})).filter(p=>p.e.kind===g)));
const visibleGroup=results.dimensions.map(d=>groups.find(g=>d.examples.some(e=>e.kind===g)));
const selected=results.dimensions.map(d=>groups.map(g=>d.examples.findIndex(e=>e.kind===g)));
function fresh(){return {version:1,results_sha256:initial.results_sha256,ticks:{},comments:{}};}
function el(tag,text,parent=app){const e=document.createElement(tag);if(text!==undefined)e.textContent=String(text);parent.append(e);return e;}
function num(n){return n===undefined?'—':Number(n).toFixed(3);}
function agree(n){return n===undefined?'—':'The two measurements agree '+(n>=.7?'strongly':n>=.4?'moderately':n>=.2?'weakly':'not at all')+' ('+num(n)+')';}
function table(parent,headers,rows){const wrap=el('div',undefined,parent);wrap.className='table-wrap';const t=el('table',undefined,wrap),h=el('tr',undefined,t);headers.forEach(x=>el('th',x,h));rows.forEach(row=>{const tr=el('tr',undefined,t);row.forEach(x=>el('td',x,tr));});}
function validateResume(a){
 if(!a||a.version!==1||a.results_sha256!==initial.results_sha256||!a.ticks||typeof a.ticks!=='object'||Array.isArray(a.ticks)||!a.comments||typeof a.comments!=='object'||Array.isArray(a.comments))throw Error('Mismatch');
 const ids=new Set(positions.map(p=>p.i+':'+p.j));
 if(Object.entries(a.ticks).some(([k,v])=>!ids.has(k)||!choices.includes(v)))throw Error('Ticks');
 if(Object.entries(a.comments).some(([k,v])=>!results.dimensions.some((_,i)=>String(i)===k)||typeof v!=='string'||v.length>4000))throw Error('Comments');
}
function render(){
 app.replaceChildren();
 const intro=el('section');intro.id='intro';el('h2','What you are checking',intro);
 el('p','Two independent measurements describe each dimension: marker words and a learned direction. There are no human labels. Built by: '+results.basis.built_by,intro);
 el('p',results.basis.documents+' documents'+(results.basis.units?' · '+Object.entries(results.basis.units).map(([u,n])=>n+' '+unitNames[u].toLowerCase()).join(' · '):''),intro);
 if(results.basis.embedder)el('small','Text model: '+results.basis.embedder,intro);
 if(results.basis.pairs)el('small','Contrast pairs: '+Object.entries(results.basis.pairs).map(([k,v])=>(k==='writers'?'writers':'pairs per dimension')+' '+v).join(' · '),intro);
 el('p','Look at each example and tick whether it fits the pole shown. For disagreements, check the high pole named on the example. This is a sanity check, not ground-truth labelling.',intro);
 el('p','1 = fits · 2 = does not fit · 3 = unsure. Arrow keys or j/k move between examples. Each dimension shows one example at a time; use the group buttons to see the rest.',intro);
 const note=el('details',undefined,intro);el('summary','How to read this',note);
 el('p','Agreement cut-offs: strongly ≥ 0.70; moderately ≥ 0.40; weakly ≥ 0.20; not at all < 0.20 (including negative values). These are display guides, not gate verdicts. Intervals show uncertainty; chance is the shuffled comparison. Stability compares repeated measurements. Coverage is the share with marker words. Bars show scores clipped to −1 to +1; the exact number is beside each bar.',note);
 (results.caveats||[]).forEach(c=>el('p',c,intro));
 const nav=el('nav',undefined,intro);results.dimensions.forEach((d,i)=>{const a=el('a',d.name,nav);a.href='#dimension-'+i;});
 results.dimensions.forEach((d,i)=>{
  const section=el('section');section.id='dimension-'+i;el('h2',d.name,section);el('p','High: '+d.pole_high+' · Low: '+d.pole_low,section);el('p',d.definition,section);if(d.markers)el('small','Marker families: '+d.markers,section);
  table(section,['Unit','Agreement','Stability','Marker coverage'],Object.entries(d.units).map(([u,s])=>{
   const a=s.agreement||{},st=s.stability||{};
   return [unitNames[u]+(s.n!==undefined?' (n='+s.n+')':''),agree(a.spearman)+(a.ci?' · interval '+a.ci.map(num).join(' to '):'')+(a.null!==undefined?' · chance '+num(a.null):'')+(a.docs_positive_share!==undefined?' · share of documents with positive agreement '+num(a.docs_positive_share):''),Object.entries(st).map(([k,v])=>(k==='split_half_min'?'split halves minimum':'between writers minimum')+' '+num(v)).join(' · ')||'—',num(s.marker_coverage)];
  }));
  if(d.heldout_pairs)el('small','Held-out pairs: '+Object.entries(d.heldout_pairs).map(([k,v])=>({direction:'learned direction',markers:'markers',marker_ties:'marker ties'}[k])+' '+num(v)).join(' · '),section);
  groups.forEach((g,gi)=>{
   const members=d.examples.map((e,j)=>({e,j})).filter(p=>p.e.kind===g);if(!members.length)return;
   if(visibleGroup[i]!==g){const b=el('button',(g==='both_high'?'Both measurements say '+d.pole_high:g==='both_low'?'Both say '+d.pole_low:'The measurements disagree')+' ('+members.length+')',section);b.onclick=()=>moveTo(positions.findIndex(p=>p.i===i&&p.j===selected[i][gi]));return;}
   const box=el('div',undefined,section);el('h3',g==='both_high'?'Both measurements say '+d.pole_high:g==='both_low'?'Both say '+d.pole_low:'The measurements disagree',box);
   const index=members.findIndex(p=>p.j===selected[i][gi]),p=members[Math.max(0,index)],e=p.e,j=p.j;
   el('small','Example '+(Math.max(0,index)+1)+' of '+members.length+' · Check pole: '+(g==='both_low'?d.pole_low:d.pole_high)+(e.unit?' · '+unitNames[e.unit]:'')+(e.area?' · '+e.area:''),box);
   const card=el('div',undefined,box);card.className='example';card.id='example-'+i+'-'+j;
   function context(label,text){if(!text)return;const c=el('div',undefined,card);c.className='context';el('strong',label,c);el('span',text,c);}
   context('Context before',e.context_before);el('p',e.text,card).className='example-text';context('Context after',e.context_after);
   const bars=el('div',undefined,card);bars.className='bars';['marker_score','direction_score'].forEach(k=>{if(e[k]===undefined)return;const label=el('label',(k==='marker_score'?'Markers':'Learned direction')+' '+num(e[k]),bars);const bar=el('meter',undefined,label);bar.min=-1;bar.max=1;bar.value=Math.max(-1,Math.min(1,e[k]));});
   if(e.marker_hits)el('small','Marker words: '+(e.marker_hits.join(', ')||'none'),card);
   choices.forEach((choice,c)=>{const b=el('button',(c+1)+' — '+choice,box);b.disabled=!ready;b.pressed=answer.ticks[i+':'+j]===choice;b.setAttribute('aria-pressed',String(b.pressed));b.onclick=()=>{active=positions.findIndex(p=>p.i===i&&p.j===j);tick(choice);};});
   members.forEach((p,n)=>{const b=el('button',String(n+1),box);b.setAttribute('aria-label','Show example '+(n+1));b.onclick=()=>moveTo(positions.findIndex(q=>q.i===i&&q.j===p.j));});
  });
  const label=el('label','Comment on this dimension (optional)',section),comment=el('textarea',undefined,label);comment.maxLength=4000;comment.value=answer.comments[i]||'';comment.disabled=!ready;comment.oninput=()=>{answer.comments[i]=comment.value;changed();};
 });
 const last=el('section');el('h2','Comparing the measurements',last);
 if(results.unit_comparison){const c=results.unit_comparison;el('p',c.favoured?'Favoured unit: '+unitNames[c.favoured]:'The figures do not separate the units',last);if(c.rows)table(last,['Unit','Agreement','Stability','Coherence'],c.rows.map(r=>[unitNames[r.unit],num(r.agreement),num(r.stability),num(r.coherence)]));if(c.note)el('p',c.note,last);}
 const o=results.dimension_overlap;if(o?.ids&&o.cosine){el('h3','Overlap between dimensions',last);el('small','Closer to 1: similar measurements; closer to 0: less related; negative: opposite directions.',last);const names=o.ids.map(id=>results.dimensions.find(d=>d.id===id).name);table(last,['Dimension',...names],o.cosine.map((row,i)=>[names[i],...row.map(num)]));}
 if(results.position){el('h3','Position in the document',last);Object.entries(results.position).forEach(([k,v])=>el('p',(k==='r2'?'Position explained':'Position explained after shuffling')+': '+num(v),last));}
}
function moveTo(n){if(n<0||n>=positions.length)return;active=n;const p=positions[n];visibleGroup[p.i]=p.e.kind;selected[p.i][groups.indexOf(p.e.kind)]=p.j;render();document.getElementById('example-'+p.i+'-'+p.j).scrollIntoView({block:'center'});}
function tick(choice){if(!ready||!positions[active])return;const p=positions[active];answer.ticks[p.i+':'+p.j]=choice;render();changed();}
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
 else if(['j','ArrowRight','ArrowDown'].includes(event.key))moveTo(active+1);
 else if(['k','ArrowLeft','ArrowUp'].includes(event.key))moveTo(active-1);else return;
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
