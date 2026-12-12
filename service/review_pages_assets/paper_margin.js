// Paper with margin bubbles (D-079), the layout of an operator review page. Text is placed with textContent only.
// initial: {page, page_sha256, title, intro[], paper[], items[], folds{}, labels{}, free_question, made_summary, made[]}
//   paper: {heading: level, text} or {index, look, text} in reading order; look only sets the type (text, note, ...).
//   items: {id, style: 'passage'|'sentence', paragraph, span: [from, to]|null, notes[], question, choices[], fold, other}
//     anchored by paragraph index and character span (code points); other: a paragraph the bubble leads to, or null.
// Answers: {version, page_sha256, marks: {id: value}, notes: {useful}} at /api/answer/<page>.
const $=id=>document.getElementById(id),endpoint='/api/answer/'+initial.page,sheet=$('sheet'),GAP=10;
let answer={version:1,page_sha256:initial.page_sha256,marks:{},notes:{}},dirty=false,saving=false,loaded=false,saveState='';
let selected=null,byPointer=false;
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
function button(text,cls,act){const b=el('button',cls,text);b.type='button';b.onclick=act;return b;}

// --- answers ---
function progress(){const total=items.length,open=items.filter(i=>!answer.marks[i.id]).length;
 const done='All '+total+' answered. You are done and can close this page; you can still change an answer.';
 $('status').textContent=(open?total-open+' of '+total:'All '+total)+' answered'+(saveState?' · '+saveState:'');
 $('end').textContent=open?'Not yet answered: '+open+' of '+total+'.':done;
 $('prev').disabled=$('next').disabled=!open;}
function setState(s,failed){saveState=s;$('retry').hidden=!failed;progress();}
// Saved answers are read before the first save, so that a page opened while the server is away never replaces them.
async function load(){const r=await fetch(endpoint);if(!r.ok)throw Error('Resume');const v=await r.json();loaded=true;
 if(!v||typeof v!=='object'||v.page_sha256!==initial.page_sha256||!v.marks||typeof v.marks!=='object')return false;
 answer.marks={...v.marks,...answer.marks};answer.notes={...(v.notes&&typeof v.notes==='object'?v.notes:{}),...answer.notes};
 show();return true;}
async function save(){dirty=true;if(saving)return;saving=true;setState('Saving…');
 try{if(!loaded)await load();
  while(dirty){dirty=false;const r=await fetch(endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(answer)});if(!r.ok)throw Error('Save');}
  setState('Saved');}
 catch(e){setState('Not saved. Check the connection, then retry.',true);}
 finally{saving=false;}}
function show(){for(const i of items)for(const b of i.buttons)b.setAttribute('aria-pressed',String(answer.marks[i.id]===b.value));
 if(document.activeElement!==$('free'))$('free').value=answer.notes.useful||'';progress();}

// --- the paper ---
const blocks=new Map();
for(const b of initial.paper){
 if(b.heading){sheet.append(el('h'+Math.min(b.heading+1,4),'',b.text));continue;}
 const d=el('div','block '+b.look);d.append(el('p'));blocks.set(b.index,{...b,div:d,p:d.firstChild});sheet.append(d);}
const start=i=>i.span?i.span[0]:-1,place=new Map([...blocks.keys()].map((k,n)=>[k,n]));
const items=initial.items.map(i=>({...i,parts:[],buttons:[]}))
 .sort((a,b)=>place.get(a.paragraph)-place.get(b.paragraph)||start(a)-start(b)||(a.id<b.id?-1:1));
for(const b of blocks.values()){
 const here=items.filter(i=>i.paragraph===b.index),spans=here.filter(i=>i.span),chars=Array.from(b.text);
 const cuts=[...new Set([0,chars.length,...spans.flatMap(i=>i.span)])].sort((x,y)=>x-y);
 cuts.slice(0,-1).forEach((from,n)=>{const text=chars.slice(from,cuts[n+1]).join('');
  const over=spans.filter(i=>i.span[0]<=from&&i.span[1]>from);
  if(!over.length){b.p.append(text);return;}
  const m=el('mark','',text);m.dataset.items=over.map(i=>i.id).join(' ');over.forEach(i=>i.parts.push(m));
  m.onclick=e=>{e.stopPropagation();pick(over.includes(selected)?over[(over.indexOf(selected)+1)%over.length]:over[0]);};b.p.append(m);});
 for(const i of here.filter(i=>!i.span)){b.p.classList.add('passage');b.p.dataset.items=i.id;i.parts.push(b.p);b.p.onclick=()=>pick(i);}
 let last=b.div;for(const i of here){i.bubble=bubble(i);last.after(i.bubble);last=i.bubble;}}
function pick(i){if(getSelection().isCollapsed)select(i);}

// --- the bubbles ---
function bubble(i){const d=el('div','bubble '+i.style);d.dataset.item=i.id;d.tabIndex=-1;d.setAttribute('role','group');d.setAttribute('aria-label',i.question);
 for(const n of i.notes)d.append(el('p','label',n));
 d.append(el('p','question',i.question));const row=el('div','choices');
 for(const c of i.choices){const b=button(c.label,'',()=>{answer.marks[i.id]=c.value;show();save();});b.value=c.value;i.buttons.push(b);row.append(b);}
 d.append(row);
 if(i.other!==null){i.link=button(initial.labels.show_other,'link',e=>{e.stopPropagation();select(i);goOther(i);});d.append(i.link);}
 if(i.fold){const f=initial.folds[i.fold],o=el('details'),s=el('div','scroll'),dl=el('dl');o.append(el('summary','',f.summary));
  for(const x of f.entries)dl.append(el('dt','',x.name),el('dd','',x.definition));
  s.append(dl,el('p','',f.note));s.tabIndex=0;o.append(s);d.append(o);}
 // A pointer selects on click, after the button under it has acted: the bubble may move when it is selected.
 d.onclick=()=>select(i);d.addEventListener('focusin',()=>{if(!byPointer)select(i);});return d;}
addEventListener('pointerdown',()=>{byPointer=true;},true);addEventListener('keydown',e=>{byPointer=false;if(e.key==='Escape')select(null);},true);

const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.id='links';svg.setAttribute('aria-hidden','true');sheet.append(svg);
for(const i of items){i.line=document.createElementNS('http://www.w3.org/2000/svg','line');svg.append(i.line);}
const narrow=matchMedia('(max-width:999px)');
const firstRect=i=>i.parts[0].getClientRects()[0];
// Each bubble is level with its highlight; close ones stack in reading order, and the selected one keeps its level:
// the ones before it move up, the ones after it move down.
function layout(){if(narrow.matches){for(const i of items)i.bubble.style.top='';return;}
 const zero=sheet.getBoundingClientRect().top+sheet.clientTop,n=items.length,h=items.map(i=>i.bubble.offsetHeight);
 const want=items.map(i=>firstRect(i).top-zero),top=[...want],down=k=>{for(;k<n;k++)top[k]=Math.max(want[k],k?top[k-1]+h[k-1]+GAP:0);};
 down(0);const s=items.indexOf(selected);
 if(s>=0){top[s]=want[s];for(let k=s-1;k>=0;k--)top[k]=Math.min(top[k],top[k+1]-h[k]-GAP);
  if(top[0]<0){top[0]=0;down(1);}else down(s+1);}
 items.forEach((i,k)=>{i.bubble.style.top=top[k]+'px';const y=want[k]+Math.min(firstRect(i).height/2,16);
  i.line.setAttribute('x1','0');i.line.setAttribute('x2','100%');i.line.setAttribute('y1',y);i.line.setAttribute('y2',top[k]+16);
  i.line.setAttribute('class',i.style+'-line'+(i===selected?' on':''));});}

// --- selecting and moving ---
let tagged=null;
function select(i){if(i===selected)return;const keep=i&&firstRect(i).top;
 if(selected){selected.bubble.classList.remove('on');selected.parts.forEach(p=>p.classList.remove('on'));}
 if(tagged){tagged.div.classList.remove('other');tagged.div.querySelector('.tag').remove();tagged=null;}
 selected=i;
 if(i){i.bubble.classList.add('on');i.parts.forEach(p=>p.classList.add('on'));
  if(i.other!==null){tagged=blocks.get(i.other);tagged.div.classList.add('other');const t=el('div','tag');
   t.append(el('span','',initial.labels.other),button(initial.labels.back,'back',()=>{reveal(i);i.link.focus({preventScroll:true});}));tagged.div.prepend(t);}}
 layout();if(i){scrollBy(0,firstRect(i).top-keep);reveal(i);}}
// Scroll only when the box is not wholly in view; then put it a quarter down the window, or higher when it is tall.
function into(rects){const bar=$('bar').offsetHeight+12,top=Math.min(...rects.map(r=>r.top)),bottom=Math.max(...rects.map(r=>r.bottom));
 if(top>=bar&&bottom<=innerHeight-8)return;scrollBy(0,top-Math.max(bar,Math.min(innerHeight/4,innerHeight-16-(bottom-top))));}
function reveal(i){into([...i.parts,i.bubble].map(e=>e.getBoundingClientRect()));}
function goOther(i){into([blocks.get(i.other).div.getBoundingClientRect()]);blocks.get(i.other).div.querySelector('.back').focus({preventScroll:true});}
function step(by){const n=items.length,s=items.indexOf(selected);let k=s<0?(by>0?-1:n):s;
 for(let c=0;c<n;c++){k=(k+by+n)%n;if(!answer.marks[items[k].id]){select(items[k]);reveal(items[k]);items[k].bubble.focus({preventScroll:true});return;}}}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);$('retry').onclick=save;

// --- the frame of the page ---
document.title=initial.title;$('title').textContent=initial.title;for(const t of initial.intro)$('top').append(el('p','',t));
$('freeq').textContent=initial.free_question;$('madeq').textContent=initial.made_summary;for(const t of initial.made)$('made').append(el('p','',t));
let timer=null;const keepText=()=>{clearTimeout(timer);if((answer.notes.useful||'')===$('free').value)return;answer.notes.useful=$('free').value;save();};
$('free').oninput=()=>{clearTimeout(timer);timer=setTimeout(keepText,800);};$('free').onblur=keepText;
new ResizeObserver(layout).observe(sheet);const watch=new ResizeObserver(layout);items.forEach(i=>watch.observe(i.bubble));
document.fonts.ready.then(layout);addEventListener('resize',layout);
show();layout();
load().then(found=>{if(!saving&&!dirty&&saveState!=='Saved')setState(found?'Saved answers restored':'Ready, no answers saved yet');})
 .catch(()=>{if(!saving)setState('Saved answers could not be read. Retry before you answer.',true);});
