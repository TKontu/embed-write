// Flag-usefulness page. Text is placed with textContent only; answers save to the review server.
const endpoint='/api/answer/'+initial.page,status=document.getElementById('status'),app=document.getElementById('app');
const total=initial.items.length;
let answer={version:1,page_sha256:initial.page_sha256,marks:{},notes:{}},dirty=false,saving=false,saveState='';
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
function highlighted(unit){const p=el('p');let at=0;
 for(const [s,e] of unit.marks){if(s<at)continue;p.append(document.createTextNode(unit.text.slice(at,s)));p.append(el('mark','',unit.text.slice(s,e)));at=e;}
 p.append(document.createTextNode(unit.text.slice(at)));return p;}
function unanswered(){const out=[];initial.items.forEach((i,k)=>{if(!answer.marks[i.id])out.push(k+1);});return out;}
function progress(){const open=unanswered(),n=total-open.length;
 status.textContent=open.length===0?(saveState==='Saved'||saveState===''?'':saveState+' · ')+'All '+total+' answered. You are done and can close this page; you can still change an answer.'
  :(saveState?saveState+' · ':'')+n+' of '+total+' answered';
 const end=document.getElementById('end');if(end)end.textContent=open.length===0?'All '+total+' answered. You are done and can close this page; you can still change an answer.'
  :'Not yet answered: item'+(open.length>1?'s ':' ')+open.join(', ')+'.';}
function setState(s){saveState=s;progress();}
async function save(){dirty=true;if(saving)return;saving=true;setState('Saving…');
 try{while(dirty){dirty=false;const r=await fetch(endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(answer)});if(!r.ok)throw Error('Save');}
  setState('Saved');document.getElementById('retry').hidden=true;}
 catch(e){setState('Not saved — check the connection, then retry');document.getElementById('retry').hidden=false;}
 finally{saving=false;}}
document.getElementById('retry').onclick=save;
function render(){app.replaceChildren();
 const intro=el('section','intro');intro.append(el('h2','','What this is'));for(const line of initial.intro)intro.append(el('p','',line));
 if(initial.title){const doc=el('p','');doc.append(el('strong','','Document: '),document.createTextNode(initial.title));intro.append(doc);}
 app.append(intro);
 initial.items.forEach((item,k)=>{const s=el('section','item');s.dataset.item=item.id;
  s.append(el('h3','','Item '+(k+1)+' of '+total));s.append(el('p','flag',initial.wording));
  if(item.heading)s.append(el('p','heading',item.heading));
  const pass=el('div','passage');item.units.forEach((u,j)=>{const p=highlighted(u);if(j===item.at)p.className='marked';pass.append(p);});s.append(pass);
  s.append(el('p','',initial.question));const row=el('div','choices');
  for(const c of initial.choices){const b=el('button','',c);b.type='button';b.setAttribute('aria-pressed',String(answer.marks[item.id]===c));
   b.onclick=()=>{answer.marks[item.id]=c;row.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));progress();save();};row.append(b);}
  s.append(row);const lab=el('label','','Note (optional)');const t=el('textarea');t.maxLength=500;t.value=answer.notes[item.id]||'';let timer=null;
  const keep=()=>{clearTimeout(timer);timer=null;if((answer.notes[item.id]||'')===t.value)return;answer.notes[item.id]=t.value;save();};
  t.oninput=()=>{clearTimeout(timer);timer=setTimeout(keep,800);};t.onblur=keep;lab.append(t);s.append(lab);app.append(s);});
 const end=el('section','end');end.append(el('p','',''));end.lastChild.id='end';app.append(end);
 progress();}
async function start(){render();
 try{const r=await fetch(endpoint);if(!r.ok)throw Error('Resume');const v=await r.json();
  if(v&&typeof v==='object'&&v.page_sha256===initial.page_sha256&&v.marks&&typeof v.marks==='object'){answer={version:1,page_sha256:initial.page_sha256,marks:v.marks,notes:(v.notes&&typeof v.notes==='object')?v.notes:{}};render();setState('Saved answers restored');}
  else setState('Ready — no answers saved yet');}
 catch(e){setState('Saved answers could not be read; answers will save when the server answers');}}
start();
