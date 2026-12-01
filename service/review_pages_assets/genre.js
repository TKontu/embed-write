function fresh(){return structuredClone(initial);}
function validateResume(a){if(!a||!a.genre||!Array.isArray(a.genre.moves)||!a.genre.legend)throw Error('Invalid draft');}
function placeholders(value){
 if(typeof value==='string')return new RegExp(placeholderRule.pattern).test(value)?1:0;
 if(Array.isArray(value))return value.reduce((n,v)=>n+placeholders(v),0);
 if(value&&typeof value==='object')return Object.entries(value).reduce((n,[k,v])=>n+(k.startsWith(placeholderRule.commentPrefix)?0:placeholders(k)+placeholders(v)),0);
 return 0;
}
// The importer (validate_genre) refuses a move with fewer than two positive examples.
function shortExamples(genre){return genre.moves.filter(m=>!Array.isArray(m.positive_examples)||m.positive_examples.length<2).length;}
function refreshCount(){const s=shortExamples(answer.genre);document.getElementById('remaining').textContent=placeholders(answer.genre)+' placeholder fields remaining'+(s?'; '+s+(s===1?' move needs':' moves need')+' at least two positive examples (one per line)':'');}
function field(parent,title,value,update,multiline=false){
 const label=el('label',title,parent),input=el(multiline?'textarea':'input',undefined,label);
 input.value=value;if(multiline)input.rows=Math.max(2,value.split('\n').length);input.classList.toggle('placeholder',placeholders(value)>0);
 input.oninput=()=>{if(multiline){input.style.height='auto';input.style.height=input.scrollHeight+'px';}answer.accepted=false;update(input.value);input.classList.toggle('placeholder',placeholders(input.value)>0);refreshCount();changed();};
 return input;
}
function palettes(){return [answer.genre.legend,...(answer.genre.legend.dark?[answer.genre.legend.dark]:[])];}
function remove(move, replacement='other'){
 answer.accepted=false;
 answer.genre.moves=answer.genre.moves.filter(m=>m.id!==move.id);
 answer.genre.moves.forEach(m=>{if(m.differs_from)m.differs_from.forEach(d=>{
  if(d.move===move.id)d.move=replacement===m.id?'other':replacement;
 });});
 palettes().forEach(p=>delete p.colors[move.id]);render();changed();
}
function evidence(parent, data){
 // Comment keys are not schema-validated. Ignore malformed optional display data.
 if(!data||typeof data!=='object')return;
 const count=n=>Number.isSafeInteger(n)&&n>=0;
 if(['count','of','documents','of_documents'].every(k=>count(data[k])))
  el('p',`${data.count} / ${data.of} labelled sentences; ${data.documents} / ${data.of_documents} documents.`,parent);
 if(typeof data.basis==='string')el('p',data.basis,parent);
 if(Array.isArray(data.position_bins)&&data.position_bins.length===10&&data.position_bins.every(count)){
  el('p','Position from start to end (10 bins): '+data.position_bins.join(', '),parent);
  const strip=el('div',undefined,parent);strip.className='position-strip';strip.setAttribute('aria-hidden','true');
  const maximum=Math.max(1,...data.position_bins);
  data.position_bins.forEach(n=>{const bar=el('span',undefined,strip);bar.style.height=(n/maximum*40)+'px';});
 }
}
function render(){
 app.replaceChildren();el('h2','Genre and moves');
 el('p','An LLM-built proposal for this kind of writing, derived from the documents: yours to accept, change or reject. Edit any field in place; changes save automatically.').id='intro';
 field(app,'Name of this kind of writing',answer.genre.genre,v=>answer.genre.genre=v);
 if('description' in answer.genre)field(app,'Description',answer.genre.description,v=>answer.genre.description=v,true);
 const accept=el('button','Accept as is');accept.id='accept';
 accept.onclick=()=>{answer.accepted=true;changed();};
 const edit=el('button','Edit in place');edit.id='edit';
 edit.onclick=()=>app.querySelector('input').focus();
 el('p','').id='remaining';
 answer.genre.moves.forEach(move=>{
  const group=el('fieldset');group.className='move-card';const heading=el('legend',undefined,group);const swatch=el('span',undefined,heading);swatch.className='swatch';swatch.style.backgroundColor=answer.genre.legend.colors[move.id];el('span',move.name,heading);
  field(group,'Move name',move.name,v=>move.name=v);
  field(group,'Definition',move.definition,v=>move.definition=v,true);
  if('when_to_use' in move){const input=field(group,'When to use',move.when_to_use,v=>move.when_to_use=v,true);input.dataset.field='when_to_use';}
  if(move.differs_from){
   el('h3','How it differs from its neighbours',group);
   move.differs_from.forEach(d=>{
    const label=el('label','Compared with',group),select=el('select',undefined,label);
    [...answer.genre.moves.filter(m=>m.id!==move.id),{id:'other',name:'Other'}].forEach(m=>{
     const option=el('option',m.name,select);option.value=m.id;
    });
    select.value=d.move;select.onchange=()=>{d.move=select.value;answer.accepted=false;changed();};
    field(group,'Difference',d.how,v=>d.how=v,true);
   });
  }
  field(group,'Positive examples (one per line)',move.positive_examples.join('\n'),v=>move.positive_examples=v.split('\n').filter(l=>l.trim()),true);
  field(group,'Near miss',move.near_miss,v=>move.near_miss=v,true);
  if('near_miss_why' in move)field(group,'Why this is a near miss',move.near_miss_why,v=>move.near_miss_why=v,true);
  if(move._evidence||move._merged_evidence)el('h3','Original proposal evidence (before edits)',group);
  evidence(group,move._evidence);
  if(Array.isArray(move._merged_evidence))move._merged_evidence.forEach(data=>evidence(group,data));
  const color=field(group,'Colour',answer.genre.legend.colors[move.id],v=>answer.genre.legend.colors[move.id]=v);color.type='color';
  if(answer.genre.legend.dark){const dark=field(group,'Dark colour',answer.genre.legend.dark.colors[move.id],v=>answer.genre.legend.dark.colors[move.id]=v);dark.type='color';}
  const select=el('select',undefined,group);select.setAttribute('aria-label','Merge destination');
  answer.genre.moves.filter(m=>m.id!==move.id).forEach(m=>{const option=el('option',m.name,select);option.value=m.id;});
  const merge=el('button','Merge into selected move',group);merge.disabled=answer.genre.moves.length<2;
  merge.onclick=()=>{const target=answer.genre.moves.find(m=>m.id===select.value);if(!target)return;target.definition+=' '+move.definition;target.positive_examples.push(...move.positive_examples);target.near_miss+=' '+move.near_miss;
   for(const key of ['when_to_use','near_miss_why'])if(move[key])target[key]=[target[key],move[key]].filter(Boolean).join(' ');
   if(move.differs_from)target.differs_from=[...(target.differs_from||[]),...structuredClone(move.differs_from)];
   if(target.differs_from)target.differs_from.forEach(d=>{if(d.move===target.id)d.move='other';});
   // Document overlap is unknown: preserve source evidence without inventing merged counts.
   if(move._evidence||move._merged_evidence)target._merged_evidence=[...(target._merged_evidence||[]),...(move._merged_evidence||[]),...[move._evidence].filter(Boolean)];
   Object.entries(move).filter(([k])=>k.startsWith('_')).forEach(([k,v])=>{if(k!=='_evidence'&&!(k in target))target[k]=v;});remove(move,target.id);};
  const del=el('button','Remove move',group);del.disabled=answer.genre.moves.length<2;del.onclick=()=>remove(move);
 });
 const add=el('button','Add move');add.disabled=answer.genre.moves.length>=10;
 add.onclick=()=>{answer.accepted=false;let n=1;while(answer.genre.moves.some(m=>m.id==='move-'+n))n++;const id='move-'+n;answer.genre.moves.push({id,name:'TODO-move-name',definition:'TODO-move-definition',positive_examples:['TODO-move-example-one','TODO-move-example-two'],near_miss:'TODO-move-near-miss',when_to_use:'TODO-when-to-use',near_miss_why:'TODO-near-miss-why',differs_from:[{move:'other',how:'TODO-difference'}]});palettes().forEach(p=>p.colors[id]='#808080');render();changed();};
 refreshCount();
 if(app.querySelectorAll)app.querySelectorAll('textarea').forEach(input=>{input.style.height='auto';input.style.height=input.scrollHeight+'px';});
}
