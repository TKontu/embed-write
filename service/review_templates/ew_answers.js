// embed-write answer adapter for the shared review templates (vendored in this folder).
// The templates sync with GET /api/answers/<page> and POST /api/submit/<page> in their own export shape;
// embed-write's review_server stores {version:1, page_sha256, marks:{id:choice}, notes:{id:text}} at
// /api/answer/<page>, which the importers read (review_flags.summary/tally). This shim translates both ways,
// so the stored shape is unchanged. A stored answer from another build (page_sha256 differs) is not loaded.
(function(){
 var D=JSON.parse(document.getElementById('review-data').textContent),E=D.embed_write||{},F=window.fetch.bind(window);
 function own(o){return o&&typeof o==='object'&&!Array.isArray(o)?o:{};}
 window.fetch=function(url,opt){
  var m=/^\/api\/(answers|submit)\/([A-Za-z0-9._-]+)$/.exec(String(url));
  if(!m)return F(url,opt);
  var ep='/api/answer/'+m[2];
  if(m[1]==='answers')return F(ep,{cache:'no-store'}).then(function(r){
   if(!r.ok)return r;
   return r.json().then(function(v){
    if(!v||v.page_sha256!==E.page_sha256)return new Response(null,{status:204});
    var marks=own(v.marks),notes=own(v.notes),out={};
    Object.keys(marks).forEach(function(k){if(typeof marks[k]==='string')out[k]={choice:marks[k]};});
    Object.keys(notes).forEach(function(k){if(typeof notes[k]==='string'&&notes[k])(out[k]=out[k]||{}).note=notes[k];});
    return new Response(JSON.stringify({doc_id:D.id,answers:out}),{status:200,headers:{'Content-Type':'application/json'}});
   });});
  var x=own(JSON.parse(opt.body).answers),marks={},notes={};
  Object.keys(x).forEach(function(k){if(x[k].choice)marks[k]=x[k].choice;if(x[k].note)notes[k]=x[k].note;});
  return F(ep,{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({version:1,page_sha256:E.page_sha256,marks:marks,notes:notes})});
 };
})();
