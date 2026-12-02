let editingAll=false;
function fresh(){return {genre:structuredClone(initial.genre)};}
function validateResume(a){if(!a||!a.genre||!Array.isArray(a.genre.moves)||!a.genre.legend)throw Error('Invalid draft');}
function placeholders(value){
 if(typeof value==='string')return new RegExp(placeholderRule.pattern).test(value)?1:0;
 if(Array.isArray(value))return value.reduce((n,v)=>n+placeholders(v),0);
 if(value&&typeof value==='object')return Object.entries(value).reduce((n,[k,v])=>n+(k.startsWith(placeholderRule.commentPrefix)?0:placeholders(k)+placeholders(v)),0);
 return 0;
}
// The importer (validate_genre) refuses a move with fewer than two positive examples.
function shortExamples(genre){return genre.moves.filter(m=>!Array.isArray(m.positive_examples)||m.positive_examples.length<2).length;}
function refreshCount(){const s=shortExamples(answer.genre),n=placeholders(answer.genre),node=document.getElementById('remaining');node.hidden=!n&&!s;node.textContent=(n?n+' placeholder fields remaining':'')+(s?(n?'; ':'')+s+(s===1?' move needs':' moves need')+' at least two positive examples (one per line)':'');}
function field(parent,title,value,update,multiline=false){
 const label=el('label',title,parent),input=el(multiline?'textarea':'input',undefined,label);
 input.value=value;if(multiline)input.rows=Math.max(2,value.split('\n').length);input.classList.toggle('placeholder',placeholders(value)>0);
 input.oninput=()=>{if(multiline)fit(input);answer.accepted=false;update(input.value);input.classList.toggle('placeholder',placeholders(input.value)>0);refreshCount();acceptedState();changed();};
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
function moveNames(){return new Map([...initial.genre.moves,...answer.genre.moves].map(m=>[m.id,m.name]));}
function moveLabel(id){
 // A stored move reference (differs_from[].move): any id, including the plain word "other".
 const names=moveNames();return names.has(id)?names.get(id):id==='other'?'other':String(id);
}
function readable(text){
 // In prose only explicit id tokens (with an underscore) are references; ordinary words stay.
 const names=moveNames();
 const ids=[...names.keys()].filter(id=>id.includes('_')).sort((a,b)=>b.length-a.length);
 if(!ids.length)return String(text);
 const escaped=ids.map(id=>id.replace(/[.*+?^${}()|[\]\\]/g,'\\$&'));
 return String(text).replace(new RegExp('(?<![\\w-])('+escaped.join('|')+')(?![\\w-])','g'),id=>names.get(id));
}
function bandShares(bins){
 // Whole-percent shares of the first, middle and last third (largest remainder, sum 100).
 const count=n=>Number.isSafeInteger(n)&&n>=0;
 if(!Array.isArray(bins)||bins.length!==10||!bins.every(count))return null;
 const bands=[0,0,0];
 bins.forEach((n,i)=>bands.forEach((_,j)=>{bands[j]+=n*Math.max(0,Math.min((i+1)/10,(j+1)/3)-Math.max(i/10,j/3))*10;}));
 const total=bands.reduce((a,b)=>a+b,0);if(!total)return null;
 const raw=bands.map(b=>b/total*100),out=raw.map(Math.floor);
 raw.map((r,i)=>[r-out[i],i]).sort((a,b)=>b[0]-a[0]).slice(0,100-out.reduce((a,b)=>a+b,0)).forEach(([,i])=>out[i]++);
 return out;
}
function bandText(data){
 const shares=bandShares(data&&data.position_bins);
 return shares?'first third '+shares[0]+' %, middle '+shares[1]+' %, last '+shares[2]+' %':'';
}
function basisText(evidence){
 // One short plain-words block from the genre's top-level _evidence; absent fields are skipped.
 // A figure says who built it: the blind checks were models, never "a reader"; no person checked.
 if(!evidence||typeof evidence!=='object')return '';
 const count=n=>Number.isSafeInteger(n)&&n>0,parts=[],reports=k=>k+(k===1?' report':' reports');
 const n=evidence.sentences_labelled,docs=evidence.documents,members=evidence.member_documents;
 const counted=count(docs)?(count(members)&&members>docs?docs+' of the '+members+' reports':'the '+reports(docs)):'';
 const method=suppliedBasis(evidence.method);
 if(method)parts.push(method);
 else if(count(n))parts.push('Counts come from a machine labelling of '+n+' sentences of report text'+(counted?' from '+counted:'')+', before your edits.');
 else if(counted)parts.push('Counts come from a machine labelling of '+counted+', before your edits.');
 const r=evidence.reliability;
 const reliability=suppliedBasis(r&&r.basis);
 if(reliability)parts.push(reliability);
 else if(r&&count(r.of)&&Number.isSafeInteger(r.agree)&&r.agree>=0&&r.agree<=r.of){
  const who=typeof r.who==='string'&&r.who.trim()?r.who.trim():'a second language model';
  parts.push('They are approximate: when '+who+' labelled '+r.of+' of these sentences blind, the labels agreed with the machine on about '+Math.round(r.agree/r.of*10)+' sentences in 10 ('+r.agree+' of '+r.of+').');
 }
 const ex=evidence.example_documents;
 if(!method&&count(ex))parts.push('The examples come from '+(count(docs)&&ex<=docs?ex+' of these reports.':reports(ex)+'.'));
 if(!method&&!reliability&&parts.length)parts.push('No person has checked these labels.');
 return parts.join(' ');
}
function classReliability(parent,evidence){
 const r=evidence&&evidence.reliability;
 if(!r||!Array.isArray(r.per_class))return;
 const names=new Map(answer.genre.moves.map(m=>[m.id,m.name]));names.set('other','other');
 const rows=r.per_class.filter(x=>x&&names.has(x.move)&&Number.isSafeInteger(x.agree)&&Number.isSafeInteger(x.of)&&x.agree>=0&&x.of>=x.agree);
 if(!rows.length)return;
 const block=el('div',undefined,parent);block.className='reliability-basis';
 if(!suppliedBasis(r.basis)&&Number.isSafeInteger(r.labellers)&&r.labellers>0)el('p',r.labellers+' independent language models labelled the blind-check sentences.',block);
 rows.forEach(x=>{el('p',names.get(x.move)+': applied the same way on '+x.agree+' of '+x.of+' sentences that at least one labeller gave this class.',block).className='class-reliability';});
 const measured=rows.filter(x=>x.of>0).sort((a,b)=>a.agree/a.of-b.agree/b.of);
 if(measured.length){const weakest=measured.filter(x=>x.agree*measured[0].of===measured[0].agree*x.of);el('p','Weakest agreement: '+weakest.map(x=>names.get(x.move)).join(', ')+'.',block);}
}
function proposalChanges(parent,previous){
 if(!previous||typeof previous.what!=='string'||typeof previous.why!=='string'||!Array.isArray(previous.moves))return;
 const names=new Map(answer.genre.moves.map(m=>[m.id,m.name]));names.set('other','other');
 const section=el('section',undefined,parent);section.className='proposal-changes';
 el('h2','What changed from the earlier proposal',section);el('p',previous.what,section);el('p',previous.why,section);
 previous.moves.forEach(row=>{
  if(!row||typeof row.name!=='string'||!Number.isSafeInteger(row.of)||row.of<0||!Array.isArray(row.went_to))return;
  el('h3',row.name,section);
  row.went_to.filter(d=>d&&names.has(d.move)&&Number.isSafeInteger(d.count)&&d.count>=0).sort((a,b)=>b.count-a.count).forEach(d=>el('p',names.get(d.move)+': '+d.count+' of '+row.of,section));
  if(typeof row.note==='string')el('p',row.note,section);
 });
}
function suppliedBasis(value){
 return typeof value==='string'&&value.trim()&&value.length<=2000?value:'';
}
function evidenceText(data){
 if(!data||typeof data!=='object')return '';
 const basis=suppliedBasis(data.basis);if(basis)return basis;
 const count=n=>Number.isSafeInteger(n)&&n>=0, parts=[];
 if(count(data.count)&&count(data.of)&&data.of>0&&data.count<=data.of){
  parts.push(data.count===0?'no labelled sentences':data.count===data.of?'all labelled sentences':
   data.count/data.of<=0.5?'about 1 sentence in '+Math.round(data.of/data.count):'about '+Math.round(data.count/data.of*100)+' in 100 sentences');
 }
 if(count(data.documents)&&count(data.of_documents)&&data.documents<=data.of_documents)
  parts.push('in '+data.documents+' of '+data.of_documents+' reports');
 if(Array.isArray(data.position_bins)&&data.position_bins.length===10&&data.position_bins.every(count)){
  // Allocate each decile by its overlap with exact thirds (no four-bin middle bias).
  const bands=[0,0,0];
  data.position_bins.forEach((n,i)=>bands.forEach((_,j)=>{bands[j]+=n*Math.max(0,Math.min((i+1)/10,(j+1)/3)-Math.max(i/10,j/3))*10;}));
  const total=bands.reduce((a,b)=>a+b,0),max=Math.max(...bands);
  // "Spread" only when no third holds 45 % or more; otherwise name that third.
  const band=['first','middle','last'][bands.indexOf(max)];
  if(total)parts.push(max/total>0.5?'mostly in the '+band+' third':max/total>=0.45?'nearly half in the '+band+' third':'spread through the report');
 }
 return parts.join('; ');
}
function evidence(parent,data){const text=evidenceText(data);if(text)el('p',text,parent);}
function acceptedState(){
 const node=document.getElementById('accepted'),accept=document.getElementById('accept');// The line keeps its space (no layout shift) and claims "saved" only after the save succeeded;
 // on a failed save the status bar shows the error and the retry button instead.
 node.textContent=!answer.accepted||saveState==='failed'?'':saveState==='saved'?'Accepted and saved. Next: the operator opens the sentence labelling page; editing here withdraws the acceptance.':'Accepted; saving…';node.hidden=!node.textContent;
 if(accept){accept.disabled=!ready||!!answer.accepted;accept.textContent=answer.accepted?'Accepted':'Accept as is';}
}
function quotation(parent,move,kind,text){
 const quote=el('blockquote',undefined,parent);el('p',text,quote);
 const source=(initial.example_titles||[]).find(e=>e.move===move.id&&e.kind===kind&&e.text===text);
 if(source)el('cite',source.titles.join('; '),quote);
}
function readMove(parent,move){
 el('p',readable(move.definition),parent);
 if(move.when_to_use){el('h3','When to use',parent);el('p',readable(move.when_to_use),parent);}
 if(move.differs_from){el('h3','How it differs',parent);move.differs_from.forEach(d=>el('p',moveLabel(d.move)+': '+readable(d.how),parent));}
 el('h3','Examples',parent);move.positive_examples.forEach(text=>quotation(parent,move,'positive',text));
 el('h3','Near miss',parent);quotation(parent,move,'near_miss',move.near_miss);
 if(move.near_miss_why)el('p',readable(move.near_miss_why),parent);
 evidence(parent,move._evidence);
 if(Array.isArray(move._merged_evidence))move._merged_evidence.forEach(data=>evidence(parent,data));
}
// Border-box height must include the borders, or a 2 px inner scrollbar appears.
function fit(input){input.style.height='auto';input.style.height=input.scrollHeight+input.offsetHeight-input.clientHeight+'px';}
function sizeEditors(parent){
 if(parent.querySelectorAll)parent.querySelectorAll('textarea').forEach(input=>{
  if(input.getClientRects().length)fit(input);
 });
}
function render(){
 app.replaceChildren();
 const title=answer.genre.display_name||answer.genre.genre;
 document.getElementById('page-title').textContent=readable(title);document.getElementById('page-title').hidden=true;
 document.title=title;
 el('h1',readable(title)).id='genre-title';
 el('p','Read this LLM-built proposal, then accept it as is or edit it. Changes save automatically.').id='intro';
 const actions=el('div');actions.className='actions';
 const accept=el('button','Accept as is',actions);accept.id='accept';
 accept.onclick=()=>{answer.accepted=true;acceptedState();changed();};
 const edit=el('button',editingAll?'Finish editing':'Edit proposal',actions);edit.id='edit';edit.disabled=!ready;
 edit.onclick=()=>{editingAll=!editingAll;render();};
 const line=el('div','',actions);line.className='accepted-line';el('p','',line).id='accepted';
 el('p','').id='remaining';acceptedState();
 if(answer.genre.description)el('p',readable(answer.genre.description)).className='genre-description';
 const genreEditor=el('div');genreEditor.hidden=!editingAll;
 const nameKey='display_name' in answer.genre?'display_name':'genre';
 field(genreEditor,'Name of this kind of writing',answer.genre[nameKey],v=>answer.genre[nameKey]=v);
 if('description' in answer.genre)field(genreEditor,'Description',answer.genre.description,v=>answer.genre.description=v,true);
 el('h2','How the report unfolds');
 if(answer.genre._evidence||answer.genre.moves.some(m=>m._evidence))
  {const basis=basisText(answer.genre._evidence);if(basis)el('p',basis).className='evidence-basis';}
 classReliability(app,answer.genre._evidence);
 const note=answer.genre._evidence?.largest_share_note;
 if(typeof note==='string'&&note.trim())el('p',note).className='largest-share-note';
 const overview=el('ol');overview.id='overview';
 answer.genre.moves.forEach(move=>{
  const row=el('li',undefined,overview),swatch=el('span',undefined,row);swatch.className='swatch';swatch.style.backgroundColor=answer.genre.legend.colors[move.id];
  el('strong',move.name,row).className='move-name';el('span',readable(move.definition),row).className='overview-definition';
  // Supplied class wording lives on the card, once in the visible page.
  if(!suppliedBasis(move._evidence?.basis))el('small',evidenceText(move._evidence),row);
  const bands=bandText(move._evidence);if(bands)el('small',bands,row).className='band-shares';
 });
 decisionProcedure(app,answer.genre._procedure,answer.genre.moves);
 answer.genre.moves.forEach(move=>{
  const card=el('fieldset');card.className='move-card';const heading=el('legend',undefined,card);const swatch=el('span',undefined,heading);swatch.className='swatch';swatch.style.backgroundColor=answer.genre.legend.colors[move.id];el('span',move.name,heading);
  const read=el('div',undefined,card);read.hidden=editingAll;readMove(read,move);
  const toggle=el('button',editingAll?'Done':'Edit',card);toggle.className='edit-move';toggle.disabled=!ready;
  const group=el('div',undefined,card);group.hidden=!editingAll;
  toggle.onclick=()=>{if(group.hidden){group.hidden=false;read.hidden=true;toggle.textContent='Done';sizeEditors(group);}else{editingAll=false;render();}};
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
 proposalChanges(app,answer.genre._supersedes);
 const add=el('button','Add move');add.hidden=!editingAll;add.disabled=answer.genre.moves.length>=10;
 add.onclick=()=>{answer.accepted=false;let n=1;while(answer.genre.moves.some(m=>m.id==='move-'+n))n++;const id='move-'+n;answer.genre.moves.push({id,name:'TODO-move-name',definition:'TODO-move-definition',positive_examples:['TODO-move-example-one','TODO-move-example-two'],near_miss:'TODO-move-near-miss',when_to_use:'TODO-when-to-use',near_miss_why:'TODO-near-miss-why',differs_from:[{move:'other',how:'TODO-difference'}]});palettes().forEach(p=>p.colors[id]='#808080');render();changed();};
 refreshCount();
 sizeEditors(app);
}
