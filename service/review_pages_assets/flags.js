// EP-46 flag-usefulness page. Text is placed with textContent only; answers save to the review server.
const endpoint='/api/answer/'+initial.page,status=document.getElementById('status'),app=document.getElementById('app');
let answer={version:1,page_sha256:initial.page_sha256,marks:{},notes:{}},dirty=false,saving=false;
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
function highlighted(unit){const p=el('p');let at=0;
 for(const [s,e] of unit.marks){if(s<at)continue;p.append(document.createTextNode(unit.text.slice(at,s)));p.append(el('mark','',unit.text.slice(s,e)));at=e;}
 p.append(document.createTextNode(unit.text.slice(at)));return p;}
function progress(){const n=initial.items.filter(i=>answer.marks[i.id]).length;document.getElementById('count').textContent=n+' of '+initial.items.length+' answered';}
async function save(){dirty=true;if(saving)return;saving=true;status.textContent='Saving…';
 try{while(dirty){dirty=false;const r=await fetch(endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(answer)});if(!r.ok)throw Error('Save');}
  status.textContent='Saved';document.getElementById('retry').hidden=true;}
 catch(e){status.textContent='Not saved — check the connection, then retry';document.getElementById('retry').hidden=false;}
 finally{saving=false;}}
document.getElementById('retry').onclick=save;
function render(){app.replaceChildren();
 const intro=el('section','intro');intro.append(el('h2','','What this is'));for(const line of initial.intro)intro.append(el('p','',line));
 intro.append(el('p','legend',initial.legend));intro.append(el('p','count'));intro.lastChild.id='count';
 const doc=el('p','');doc.append(el('strong','','Document: '),document.createTextNode(initial.title));intro.append(doc);app.append(intro);
 initial.items.forEach((item,k)=>{const s=el('section','item');s.dataset.item=item.id;
  s.append(el('h3','','Item '+(k+1)+' of '+initial.items.length));s.append(el('p','flag',initial.wording));
  if(item.heading)s.append(el('p','heading',item.heading));
  const pass=el('div','passage');item.units.forEach((u,j)=>{const p=highlighted(u);if(j===item.at)p.className='marked';pass.append(p);});s.append(pass);
  s.append(el('p','',initial.question));const row=el('div','choices');
  for(const c of initial.choices){const b=el('button','',c);b.type='button';b.setAttribute('aria-pressed',String(answer.marks[item.id]===c));
   b.onclick=()=>{answer.marks[item.id]=c;row.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));progress();save();};row.append(b);}
  s.append(row);const lab=el('label','','Note (optional)');const t=el('textarea');t.maxLength=500;t.value=answer.notes[item.id]||'';
  t.onchange=()=>{answer.notes[item.id]=t.value;save();};lab.append(t);s.append(lab);app.append(s);});
 progress();}
async function start(){render();
 try{const r=await fetch(endpoint);if(!r.ok)throw Error('Resume');const v=await r.json();
  if(v&&typeof v==='object'&&v.marks&&typeof v.marks==='object'){answer={version:1,page_sha256:initial.page_sha256,marks:v.marks,notes:(v.notes&&typeof v.notes==='object')?v.notes:{}};render();status.textContent='Saved answers restored';}
  else status.textContent='Ready — no answers saved yet';}
 catch(e){status.textContent='Saved answers could not be read; answers will save when the server answers';}}
start();
