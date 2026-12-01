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
 input.value=value;input.classList.toggle('placeholder',placeholders(value)>0);
 input.oninput=()=>{update(input.value);input.classList.toggle('placeholder',placeholders(input.value)>0);refreshCount();changed();};
 return input;
}
function palettes(){return [answer.genre.legend,...(answer.genre.legend.dark?[answer.genre.legend.dark]:[])];}
function remove(move){answer.genre.moves=answer.genre.moves.filter(m=>m.id!==move.id);palettes().forEach(p=>delete p.colors[move.id]);render();changed();}
function render(){
 app.replaceChildren();el('h2','Genre and moves');
 el('p','Edit the draft in your own words. Tab moves between fields and buttons; Enter activates buttons. Highlighted fields still contain placeholders.');
 el('p','').id='remaining';
 field(app,'Name of this kind of writing',answer.genre.genre,v=>answer.genre.genre=v);
 answer.genre.moves.forEach(move=>{
  const group=el('fieldset');el('legend',move.name,group);
  field(group,'Move name',move.name,v=>move.name=v);
  field(group,'Definition',move.definition,v=>move.definition=v,true);
  field(group,'Positive examples (one per line)',move.positive_examples.join('\n'),v=>move.positive_examples=v.split('\n').filter(l=>l.trim()),true);
  field(group,'Near miss',move.near_miss,v=>move.near_miss=v,true);
  const color=field(group,'Colour',answer.genre.legend.colors[move.id],v=>answer.genre.legend.colors[move.id]=v);color.type='color';
  if(answer.genre.legend.dark){const dark=field(group,'Dark colour',answer.genre.legend.dark.colors[move.id],v=>answer.genre.legend.dark.colors[move.id]=v);dark.type='color';}
  const select=el('select',undefined,group);select.setAttribute('aria-label','Merge destination');
  answer.genre.moves.filter(m=>m.id!==move.id).forEach(m=>{const option=el('option',m.name,select);option.value=m.id;});
  const merge=el('button','Merge into selected move',group);merge.disabled=answer.genre.moves.length<2;
  merge.onclick=()=>{const target=answer.genre.moves.find(m=>m.id===select.value);if(!target)return;target.definition+=' '+move.definition;target.positive_examples.push(...move.positive_examples);target.near_miss+=' '+move.near_miss;Object.entries(move).filter(([k])=>k.startsWith('_')).forEach(([k,v])=>{if(!(k in target))target[k]=v;});remove(move);};
  const del=el('button','Remove move',group);del.disabled=answer.genre.moves.length<2;del.onclick=()=>remove(move);
 });
 const add=el('button','Add move');add.disabled=answer.genre.moves.length>=10;
 add.onclick=()=>{let n=1;while(answer.genre.moves.some(m=>m.id==='move-'+n))n++;const id='move-'+n;answer.genre.moves.push({id,name:'TODO-move-name',definition:'TODO-move-definition',positive_examples:['TODO-move-example-one','TODO-move-example-two'],near_miss:'TODO-move-near-miss'});palettes().forEach(p=>p.colors[id]='#808080');render();changed();};
 refreshCount();
}
