// Review-comment page. Text is placed with textContent only; answers save to the review server (/api/answer/<page>).
const endpoint='/api/answer/'+initial.page,status=document.getElementById('status');
const doc=document.getElementById('doc'),margin=document.getElementById('margin'),lines=document.getElementById('lines');
const wrap=document.getElementById('wrap'),total=initial.items.length,NS='http://www.w3.org/2000/svg',GAP=10;
let answer={version:1,page_sha256:initial.page_sha256,marks:{},notes:{}},dirty=false,saving=false,saveState='',focused=null;
const params=new URLSearchParams(location.search),forced=params.get('theme');
function theme(){const dark=forced?forced==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
 document.documentElement.dataset.theme=dark?'dark':'light';}
theme();matchMedia('(prefers-color-scheme: dark)').addEventListener('change',()=>{theme();});
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
const hls={},cards={},paths={},cardHome={};
const DONE='All '+total+' answered. You are done and can close this page; you can still change an answer.';
function open(){return initial.items.filter(i=>!answer.marks[i.id]).length;}
function progress(){const left=open(),n=total-left;
 status.textContent=left===0?(saveState==='Saved'||saveState===''?'':saveState+' · ')+DONE
  :(saveState?saveState+' · ':'')+n+' of '+total+' answered';
 document.getElementById('end').textContent=left===0?DONE
  :'Not yet answered: '+left+' comment'+(left>1?'s':'')+' (no button pressed on '+(left>1?'their cards':'its card')+').';}
function setState(s){saveState=s;progress();}
async function save(){dirty=true;if(saving)return;saving=true;setState('Saving…');
 try{while(dirty){dirty=false;const r=await fetch(endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(answer)});if(!r.ok)throw Error('Save');}
  setState('Saved');document.getElementById('retry').hidden=true;}
 catch(e){setState('Not saved — check the connection, then retry');document.getElementById('retry').hidden=false;}
 finally{saving=false;}}
document.getElementById('retry').onclick=save;
function visible(e){const b=e.getBoundingClientRect(),top=document.getElementById('bar').getBoundingClientRect().bottom;
 return b.top>=top&&b.bottom<=innerHeight;}
function setFocus(id,from){if(focused&&focused!==id){hls[focused].classList.remove('focus');cards[focused].classList.remove('focus');paths[focused]?.classList.remove('focus');}
 focused=id;hls[id].classList.add('focus');cards[id].classList.add('focus');paths[id]?.classList.add('focus');
 const other=from==='card'?hls[id]:cards[id];if(!visible(other))other.scrollIntoView({block:'center'});}
function render(){document.getElementById('top').textContent=initial.top;
 if(initial.title)doc.append(el('h1','',initial.title));
 for(const b of initial.blocks){if(b.gap)doc.append(el('p','gap','· · ·'));if(b.heading)doc.append(el('h2','',b.heading));
  const p=el('p');p.dataset.block='';b.sentences.forEach((s,j)=>{if(j)p.append(document.createTextNode(' '));
   if(s.item){const h=el('span','hl',s.text);h.dataset.item=s.item;h.onclick=()=>setFocus(s.item,'hl');hls[s.item]=h;p.append(h);}
   else p.append(document.createTextNode(s.text));});doc.append(p);}
 for(const item of initial.items){const c=el('div','card');c.dataset.item=item.id;c.setAttribute('role','group');c.setAttribute('aria-label','Comment');
  c.append(el('p','who',initial.reviewer),el('p','comment',item.comment));const row=el('div','choices');
  for(const ch of initial.choices){const b=el('button','',ch);b.type='button';b.setAttribute('aria-pressed',String(answer.marks[item.id]===ch));
   b.onclick=(ev)=>{ev.stopPropagation();answer.marks[item.id]=ch;row.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));progress();save();setFocus(item.id,'card');};row.append(b);}
  c.append(row);c.onclick=()=>setFocus(item.id,'card');c.addEventListener('focusin',()=>setFocus(item.id,'card'));
  cards[item.id]=c;margin.append(c);
  const path=document.createElementNS(NS,'path');paths[item.id]=path;lines.append(path);}
 progress();}
function restore(){for(const item of initial.items)cards[item.id].querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(answer.marks[item.id]===b.textContent)));progress();}
function layout(){const narrow=innerWidth<900;
 if(narrow){for(const item of initial.items){const p=hls[item.id].closest('p');let after=p.nextElementSibling;
   while(after&&after.classList.contains('card'))after=after.nextElementSibling;
   p.parentNode.insertBefore(cards[item.id],after);cards[item.id].style.top='';}
  lines.replaceChildren(...Object.values(paths));return;}
 for(const item of initial.items)if(cards[item.id].parentNode!==margin)margin.append(cards[item.id]);
 const base=margin.getBoundingClientRect().top;let bottom=-Infinity;
 for(const item of initial.items){const r=hls[item.id].getClientRects()[0],want=r.top-base-6;
  const top=Math.max(want,bottom+GAP);cards[item.id].style.top=top+'px';bottom=top+cards[item.id].offsetHeight;}
 margin.style.minHeight=Math.max(bottom,0)+'px';
 const w=wrap.getBoundingClientRect(),dr=doc.getBoundingClientRect();
 lines.setAttribute('width',w.width);lines.setAttribute('height',Math.max(w.height,bottom));
 lines.style.width=w.width+'px';lines.style.height=Math.max(w.height,bottom)+'px';
 for(const item of initial.items){const rs=hls[item.id].getClientRects(),r=rs[rs.length-1],c=cards[item.id].getBoundingClientRect();
  const x1=r.right-w.left,y1=r.bottom-1-w.top,xm=dr.right-w.left+8,x2=c.left-w.left,y2=c.top-w.top+14;
  paths[item.id].setAttribute('d','M'+x1+' '+y1+' L'+xm+' '+y1+' L'+x2+' '+y2);}}
async function start(){render();layout();
 try{const r=await fetch(endpoint);if(!r.ok)throw Error('Resume');const v=await r.json();
  if(v&&typeof v==='object'&&v.page_sha256===initial.page_sha256&&v.marks&&typeof v.marks==='object'){answer={version:1,page_sha256:initial.page_sha256,marks:v.marks,notes:(v.notes&&typeof v.notes==='object')?v.notes:{}};restore();setState('Saved answers restored');}
  else setState('Ready — no answers saved yet');}
 catch(e){setState('Saved answers could not be read; answers will save when the server answers');}
 layout();}
let timer=null;addEventListener('resize',()=>{clearTimeout(timer);timer=setTimeout(layout,60);});
if(document.fonts)document.fonts.ready.then(layout);
start();
