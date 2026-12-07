// Zones and placement page (OP-01). Text is placed with textContent only; answers save to the review server.
const endpoint='/api/answer/'+initial.page,status=document.getElementById('status'),app=document.getElementById('app');
const zoneIds=[];initial.sections.forEach(s=>s.blocks.forEach(b=>{if(b.id)zoneIds.push(b.id);}));
const allIds=zoneIds.concat(initial.placement.map(i=>i.id)),total=allIds.length;
const defs={};initial.definitions.forEach(d=>{defs[d.name]=d.definition;});
let answer={version:1,page_sha256:initial.page_sha256,marks:{},notes:{}},dirty=false,saving=false,saveState='';
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
function progress(){const open=allIds.filter(i=>!answer.marks[i]),n=total-open.length;
 const done='All '+total+' answered. You are done and can close this page; you can still change an answer.';
 status.textContent=(saveState?saveState+' · ':'')+(open.length?n+' of '+total+' answered':done);
 const end=document.getElementById('end');if(end)end.textContent=open.length?'Not yet answered: '+open.length+' of '+total+'.':done;}
function setState(s){saveState=s;progress();}
async function save(){dirty=true;if(saving)return;saving=true;setState('Saving…');
 try{while(dirty){dirty=false;const r=await fetch(endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(answer)});if(!r.ok)throw Error('Save');}
  setState('Saved');document.getElementById('retry').hidden=true;}
 catch(e){setState('Not saved — check the connection, then retry');document.getElementById('retry').hidden=false;}
 finally{saving=false;}}
document.getElementById('retry').onclick=save;
function choices(id,list){const row=el('div','choices');
 for(const c of list){const b=el('button','',c.label);b.type='button';b.setAttribute('aria-pressed',String(answer.marks[id]===c.value));
  b.onclick=()=>{answer.marks[id]=c.value;row.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));progress();save();};row.append(b);}
 return row;}
function marked(text,span){const p=el('p','para');
 if(!span){p.textContent=text;return p;}
 p.append(document.createTextNode(text.slice(0,span[0])),el('mark','',text.slice(span[0],span[1])),document.createTextNode(text.slice(span[1])));return p;}
function render(){app.replaceChildren();
 const intro=el('section','intro');intro.append(el('h2','','What this is and what to do'));for(const line of initial.intro)intro.append(el('p','',line));app.append(intro);
 const z=el('section');z.append(el('h2','','Part 1: zones'));z.append(el('p','','For each paragraph, answer: '+initial.zone_question+' Greyed paragraphs between them were not given a zone (they hold no sentence of the analysis set); they are shown so you see the gaps.'));
 const f1=el('details');f1.append(el('summary','','Which reader is which'),el('p','',initial.reader_note));z.append(f1);
 const f2=el('details');f2.append(el('summary','','The zones and their definitions (frozen zone file)'));const dl=el('dl','defs');
 initial.definitions.forEach(d=>{dl.append(el('dt','',d.name),el('dd','',d.definition));});f2.append(dl);z.append(f2);
 initial.sections.forEach((s,k)=>{z.append(el('h3','','Section '+(k+1)+' of '+initial.sections.length));if(s.heading)z.append(el('p','heading',s.heading));
  s.blocks.forEach(b=>{if(!b.id){z.append(el('p','gap',b.text));return;}
   const d=el('div','zoned');d.append(el('p','para',b.text));
   d.append(el('p',b.agreed?'agree':'differ',b.agreed?'Both readers: '+b.a:'Readers differ: reader A '+b.a+', reader B '+b.b));
   (b.agreed?[b.a]:[b.a,b.b]).forEach(n=>d.append(el('p','def',n+': '+(defs[n]||''))));
   d.append(el('p','',initial.zone_question));d.append(choices(b.id,b.choices));z.append(d);});});
 app.append(z);
 const pl=el('section');pl.append(el('h2','','Part 2: placement'));pl.append(el('p','','Each item: a sentence (highlighted in its own paragraph) and another paragraph X of the same section. '+initial.place_question));app.append(pl);
 initial.placement.forEach((it,k)=>{const s=el('section','item');s.append(el('h3','','Item '+(k+1)+' of '+initial.placement.length));
  s.append(el('p','label','The sentence'));s.append(el('p','sentence',it.sentence));
  s.append(el('p','label','Its own paragraph'));s.append(marked(it.home.text,it.home.span));
  s.append(el('p','label','Paragraph X'));s.append(el('p','para',it.other.text));
  s.append(el('p','',initial.place_question));s.append(choices(it.id,initial.place_choices));app.append(s);});
 const end=el('section','end');end.append(el('h2','',initial.free_question));const t=el('textarea');t.maxLength=2000;t.value=answer.notes.useful||'';let timer=null;
 const keep=()=>{clearTimeout(timer);timer=null;if((answer.notes.useful||'')===t.value)return;answer.notes.useful=t.value;save();};
 t.oninput=()=>{clearTimeout(timer);timer=setTimeout(keep,800);};t.onblur=keep;end.append(t);const e=el('p','');e.id='end';end.append(e);app.append(end);
 progress();}
async function start(){render();
 try{const r=await fetch(endpoint);if(!r.ok)throw Error('Resume');const v=await r.json();
  if(v&&typeof v==='object'&&v.page_sha256===initial.page_sha256&&v.marks&&typeof v.marks==='object'){answer={version:1,page_sha256:initial.page_sha256,marks:v.marks,notes:(v.notes&&typeof v.notes==='object')?v.notes:{}};render();setState('Saved answers restored');}
  else setState('Ready — no answers saved yet');}
 catch(e){setState('Saved answers could not be read; answers will save when the server answers');}}
start();
