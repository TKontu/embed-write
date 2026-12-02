// Each label re-renders the page; the definitions panel keeps the expert's open/closed choice.
let definitionsOpen=false;
function fresh(){return {version_key:initial.version_key,annotator:initial.annotator,pass:initial.pass,labels:{},cursor:0,stack:[]};}
function validateResume(a){
 if(!a||!a.version_key||a.version_key.genre_version!==initial.version_key.genre_version||a.version_key.genre_hash!==initial.version_key.genre_hash||a.annotator!==initial.annotator||a.pass!==initial.pass||!a.labels||!Array.isArray(a.stack))throw Error('Session mismatch');
 const ids=new Set(initial.items.map(it=>it.sentence_id));
 if(Object.keys(a.labels).some(id=>!ids.has(id)))throw Error('Sample mismatch');
 if(!Number.isInteger(a.cursor)||a.cursor<0||a.cursor>initial.items.length||a.stack.some(i=>!Number.isInteger(i)||i<0||i>=initial.items.length))throw Error('Invalid position');
}
function render(){
 const task='Sentence labelling — '+(initial.pass==='repeat'?'repeat pass':'first pass');
 document.getElementById('page-title').textContent=task;document.title=task;
 app.replaceChildren();
 el('p','Number keys choose moves (0 = move 10); o = other; u = undo; s = skip.');
 const done=Object.values(answer.labels).filter(r=>r.label).length;
 el('p',done+' / '+initial.items.length+' labelled');
 const it=initial.items[answer.cursor];
 if(it){
  el('p',it.context.heading||'(No heading)').className='context';
  el('p',it.context.previous||'').className='context';
  el('p',it.text).id='sentence';
  el('p',it.context.next||'').className='context';
  initial.moves.forEach((move,i)=>{const b=el('button',((i+1)%10)+' — '+move.name);b.title=move.definition;b.onclick=()=>label(move.id);});
  el('button','o — other').onclick=()=>label('other');
  el('button','s — skip').onclick=skip;
  // The move definitions stay reachable while labelling (collapsed by default).
  const details=el('details');details.className='definitions';details.open=definitionsOpen;details.ontoggle=()=>{definitionsOpen=details.open;};el('summary','Move definitions',details);
  decisionProcedure(details,initial._procedure,initial.moves);
  const list=el('dl',undefined,details);
  initial.moves.forEach((move,i)=>{el('dt',((i+1)%10)+' — '+move.name,list);el('dd',move.definition,list);});
 }else{
  el('p',done===initial.items.length?'All sentences labelled.':'End of this pass. Return to skipped or undone sentences.');
  el('button','Return to unlabelled').onclick=()=>{answer.cursor=initial.items.findIndex(it=>!answer.labels[it.sentence_id]?.label);if(answer.cursor<0)answer.cursor=initial.items.length;render();changed();};
 }
 el('button','u — undo').onclick=undo;
}
function advance(){answer.cursor++;while(answer.cursor<initial.items.length&&answer.labels[initial.items[answer.cursor].sentence_id]?.label)answer.cursor++;render();changed();}
function record(it){return {doc_id:it.doc_id,section_type:it.section_type,timestamp:new Date().toISOString()};}
function label(move){const it=initial.items[answer.cursor];if(!it)return;answer.labels[it.sentence_id]={...record(it),label:move};answer.stack.push(answer.cursor);advance();}
function skip(){if(initial.items[answer.cursor])advance();}
function undo(){if(!answer.stack.length)return;answer.cursor=answer.stack.pop();const it=initial.items[answer.cursor];answer.labels[it.sentence_id]={...record(it),retracted:true};render();changed();}
document.addEventListener('keydown',event=>{
 if(!ready||event.ctrlKey||event.metaKey||event.altKey||event.repeat)return;
 const key=event.key.toLowerCase();
 if(key==='u')undo();else if(key==='s')skip();else if(key==='o')label('other');
 else if(/^[0-9]$/.test(key)){const index=key==='0'?9:Number(key)-1;if(initial.moves[index])label(initial.moves[index].id);}else return;
 event.preventDefault();
});
