#!/usr/bin/env node
// RS-02 developer rehearsal, unwired by design. No dependencies or private output.
// Operator commands follow docs/expert-first-sitting.md; this is NOT gate evidence.
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, readdirSync, mkdirSync, mkdtempSync, rmSync, copyFileSync, statSync, readFileSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
const python = '/work/embed-write/.venv/bin/python';
// Synthetic by default: safe in isolated checkouts without private corpus access.
const base = join(tmpdir(), 'r306-review_sitting_smoke-'+process.pid), root = `${base}/root`, sitting = `${base}/sitting`;
const corpus = `${base}/corpus`;
const genre = `${sitting}/genre.json`, manifest = `${sitting}/manifest.json`, store = `${sitting}/annotations.jsonl`;
const marker = "STAND-IN (not an expert's wording)";
const origin = 'http://127.0.0.1:8783';
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
let chrome, profile, socket, started = false, stage = 'prepare', debugPort;
const began = Date.now();
function check(ok) { if (!ok) throw Error('check failed'); }
function run(args, expected = 0) {
  // Capture all child output: even errors can contain private paths or content.
  const r = spawnSync(python, args, { encoding: 'utf8', timeout: 60000, maxBuffer: 1024 * 1024 });
  check(!r.error && r.status === expected);
  return r.stdout;
}
const cli = (module, ...args) => run(['-m', module, ...args]);
function findChrome() {
  if (process.env.CHROME_BIN) return existsSync(process.env.CHROME_BIN) ? process.env.CHROME_BIN : null;
  const dir = join(homedir(), '.cache/ms-playwright');
  return readdirSync(dir).filter(x => /^chromium-\d+$/.test(x))
    .sort((a,b) => Number(b.split('-')[1])-Number(a.split('-')[1]))
    .map(x => join(dir,x,'chrome-linux/chrome')).find(existsSync);
}
async function until(fn) {
  const deadline = Date.now() + 15000;
  while (Date.now() < deadline) { if (await fn()) return; await sleep(50); }
  throw Error('timeout');
}
async function launch(noSandbox = false) {
  const args = ['--headless=new','--remote-debugging-port=8784','--remote-debugging-address=127.0.0.1',
    `--user-data-dir=${profile}`,'--no-first-run','--no-default-browser-check','--disable-extensions',
    '--disable-background-networking','--disable-sync','--disable-component-update',
    '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1','about:blank'];
  if (noSandbox) args.unshift('--no-sandbox');
  chrome = spawn(findChrome(), args, { stdio:['ignore','ignore','pipe'], detached:true });
  let stderr = '';
  chrome.stderr.on('data', data => { stderr = (stderr + data).slice(-16000); });
  await until(() => /DevTools listening/.test(stderr) || chrome.exitCode !== null || chrome.signalCode !== null);
  const match = /DevTools listening on ws:\/\/127.0.0.1:(\d+)\//.exec(stderr);
  if (!match && !noSandbox && /No usable sandbox/.test(stderr)) return launch(true);
  check(match); debugPort = Number(match[1]);
}
class Cdp {
  constructor(ws) {
    this.ws=ws; this.id=0; this.pending=new Map(); this.errors=0;
    ws.addEventListener('message', e => {
      const m=JSON.parse(String(e.data)), p=this.pending.get(m.id);
      // Console errors, uncaught exceptions and failed loads (404) count; never their text.
      if (m.method==='Runtime.exceptionThrown' || (m.method==='Log.entryAdded' && m.params.entry.level==='error')
        || (m.method==='Runtime.consoleAPICalled' && m.params.type==='error')) this.errors++;
      if (!p) return;
      this.pending.delete(m.id); clearTimeout(p.timer);
      if (m.error) p.reject(Error('CDP error')); else p.resolve(m.result);
    });
  }
  send(method, params={}) {
    return new Promise((resolve,reject) => {
      const id=++this.id;
      const timer=setTimeout(() => { this.pending.delete(id); reject(Error('CDP timeout')); },15000);
      this.pending.set(id,{resolve,reject,timer}); this.ws.send(JSON.stringify({id,method,params}));
    });
  }
  async eval(expression) {
    const r=await this.send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
    check(!r.exceptionDetails); return r.result.value;
  }
}
async function tab() {
  const target=await (await fetch(`http://127.0.0.1:${debugPort}/json/new?about:blank`,{method:'PUT'})).json();
  socket=new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve,reject) => { socket.addEventListener('open',resolve,{once:true}); socket.addEventListener('error',()=>reject(Error('socket')),{once:true}); });
  const c=new Cdp(socket);
  await c.send('Page.enable'); await c.send('Runtime.enable'); await c.send('Log.enable'); return c;
}
async function open(c, id) {
  await c.send('Page.navigate',{url:origin+'/'});
  await until(()=>c.eval(`!!document.querySelector('a[href="/p/${id}"]')`));
  await c.eval(`document.querySelector('a[href="/p/${id}"]').click(); true`);
  await until(()=>c.eval(`typeof ready !== 'undefined' && ready && pageId === '${id}'`));
}
async function key(c,key,modifiers=0) {
  const vk=key==='Tab'?9:key==='a'?65:key.toUpperCase().charCodeAt(0);
  const code=key==='Tab'?'Tab':/\d/.test(key)?'Digit'+key:'Key'+key.toUpperCase();
  await c.send('Input.dispatchKeyEvent',{type:'rawKeyDown',key,code,windowsVirtualKeyCode:vk,modifiers});
  await c.send('Input.dispatchKeyEvent',{type:'keyUp',key,code,windowsVirtualKeyCode:vk,modifiers});
}
const saved=c=>until(()=>c.eval(`document.getElementById('status').textContent === 'Saved' && !dirty && !saving`));
const state=c=>c.eval(`({cursor:answer.cursor,total:initial.items.length,done:Object.values(answer.labels).filter(x=>x.label).length,moves:initial.moves.length})`);
function sample(out) {
  cli('experiments.annotation_sample','--corpus',corpus,'--genre',genre,'--split-seed','0','--test-fraction','0.5','--n','100','--max-per-document','20','--repeat-fraction','0.1','--seed','0','--out',out);
  // Only counts leave the process, never entries.
  const counts=JSON.parse(run(['-c',`import json; from experiments.annotate import pass_ids; m=json.load(open(${JSON.stringify(out)})); print(json.dumps([len(pass_ids(m,'first')),len(pass_ids(m,'repeat'))]))`]));
  check(counts[0]===100 && counts[1]===10);
}
function build(pass) {
  cli('service.review_pages','build','--root',root,'--genre',genre,...(pass?['--manifest',manifest,'--corpus',corpus,'--annotator','EXPERT','--pass',pass]:[]));
}
function imports(pass) {
  const result=cli('service.review_import','labels','--root',root,'--genre',genre,'--manifest',manifest,'--store',store,'--pass',pass);
  const count=/imported (\d+) label record/.exec(result); check(count); return Number(count[1]);
}
function pass(name,counts) { console.log(`PASS ${name} ${counts}`); }
async function cleanup() {
  socket?.close();
  if (chrome?.pid) {
    try { process.kill(-chrome.pid,'SIGTERM'); } catch {}
    await sleep(300);
    try { process.kill(-chrome.pid,'SIGKILL'); } catch {}
    await sleep(100);
  }
  if (started) { cli('service.review_server','stop','--root',root); started=false; }
  if (profile) { rmSync(profile,{recursive:true,force:true,maxRetries:20,retryDelay:100}); check(!existsSync(profile)); }
}
async function main() {
  check(findChrome());
  // Refuse to erase prior artifacts or an active session: archive the previous run explicitly.
  check(!existsSync(base));

  mkdirSync(sitting,{recursive:true}); copyFileSync('examples/candidate-3/genre.json',genre);
  mkdirSync(corpus,{recursive:true});
  for(let i=0;i<20;i++)writeFileSync(`${corpus}/synthetic-${i}.md`, '# Invented workshop\n\n'+Array.from({length:30},(_,j)=>`In fictional session ${i+1}, observation ${j+1} describes an invented activity for testing the review interface.`).join('\n\n'));
  sample(`${sitting}/manifest-draft.json`); build();
  pass(stage,'drawn=100 repeat=10 genre_bytes='+statSync(`${root}/pages/genre-moves.html`).size);
  stage='server';
  started=true;
  cli('service.review_server','start','--root',root,'--host','127.0.0.1','--port','8783');
  check(/running pid/.test(cli('service.review_server','status','--root',root)));
  pass(stage,'running=1');
  stage='genre'; profile=mkdtempSync(join(tmpdir(),'review-sitting-')); await launch(); let c=await tab();
  await open(c,'genre-moves'); await sleep(300);
  check(c.errors===0); pass('first-load','console_errors=0');
  await c.eval(`document.getElementById('edit').click()`);
  const fields=await c.eval(`document.querySelectorAll('.placeholder').length`);
  await c.eval(`document.querySelector('#app input').focus(); true`);
  await key(c,'a',2); await c.send('Input.insertText',{text:marker});
  await key(c,'Tab'); check(await c.eval(`document.activeElement !== document.querySelector('#app input')`));
  for(let i=0;i<fields+1;i++) {
    if(!await c.eval(`!!document.querySelector('.placeholder')`)) break;
    // Examples are one per line and the importer needs two; keep two stand-in lines.
    const multi=await c.eval(`(e=>{e.focus();return e.closest('label').firstChild.textContent.startsWith('Positive examples')})(document.querySelector('.placeholder'))`);
    await key(c,'a',2); await c.send('Input.insertText',{text:multi?marker+'\n'+marker:marker});
  }
  check(await c.eval(`placeholders(answer.genre)===0 && shortExamples(answer.genre)===0`)); await saved(c);
  const marked=await c.eval(`[...document.querySelectorAll('input,textarea')].filter(e=>e.value.split('\\n').includes(${JSON.stringify(marker)})).length`);
  await c.send('Page.reload'); await until(()=>c.eval(`typeof ready !== 'undefined' && ready`));
  await c.eval(`document.getElementById('edit').click()`);
  check(await c.eval(`placeholders(answer.genre)===0 && [...document.querySelectorAll('input,textarea')].filter(e=>e.value.split('\\n').includes(${JSON.stringify(marker)})).length===${marked}`));
  pass(stage,`placeholder_fields=0 marker_fields=${marked} tab=1 resumed=1`);
  stage='final-sample';
  check(/0 placeholder field/.test(cli('service.review_import','genre','--root',root,'--genre',genre)));
  const helpGenre=JSON.parse(readFileSync(genre,'utf8'));
  helpGenre._procedure=[{ask:'Is this the first synthetic class?',then:helpGenre.moves[0].id},{ask:'Otherwise',then:'other'}];
  writeFileSync(genre,JSON.stringify(helpGenre));
  sample(manifest); build('first'); pass(stage,'drawn=100 repeat=10 first_bytes='+statSync(`${root}/pages/labels-first.html`).size);
  stage='first-labels'; c.errors=0; await open(c,'labels-first'); await sleep(300);
  check(c.errors===0 && await c.eval(`document.getElementById('page-title').textContent==='Sentence labelling — first pass' && !document.body.innerText.includes('Expert review') && document.getElementById('status').textContent!=='Ready'`));
  check(await c.eval(`(()=>{const d=document.querySelector('details.definitions');if(!d||d.open)return false;d.querySelector('summary').click();return d.open && d.querySelectorAll('dd').length===initial.moves.length && initial.moves.every((m,i)=>d.querySelectorAll('dd')[i].textContent===m.definition)})()`));
  check(await c.eval(`document.querySelector('details.definitions .decision-procedure').querySelectorAll('li').length===2`));
  pass('labels-header','task_title=1 ready_word=0 definitions='+await c.eval('initial.moves.length')+' console_errors=0');
  let skips=0,undos=0,events=0;
  // Audit-4 minor: label keys must not close the opened definitions panel.
  await key(c,'1'); events++; await key(c,'o'); events++;
  check(await c.eval(`answer.cursor===2 && document.querySelector('details.definitions').open`));
  pass('labels-definitions','open_after_label_keys=1');
  while((await state(c)).cursor<100) {
    const s=await state(c);
    if(s.cursor<40 && skips<5 && s.cursor%7===0) { await key(c,'s'); skips++; }
    else { await key(c,events%9===0?'o':String(events%s.moves+1)); events++; }
    if(events>0 && events%10===0 && undos<3) { await key(c,'u'); await key(c,'s'); undos++; skips++; }
    if((await state(c)).cursor>=40 && !main.resumed) {
      await saved(c); const before=await state(c);
      await c.send('Page.close'); socket.close(); c=await tab(); await open(c,'labels-first');
      check(JSON.stringify(before)===JSON.stringify(await state(c))); main.resumed=true;
    }
  }
  await c.eval(`[...document.querySelectorAll('button')].find(e=>e.textContent==='Return to unlabelled').click(); true`);
  for(let i=0;i<100 && (await state(c)).done<100;i++) { await key(c,String(i%(await state(c)).moves+1)); events++; }
  check((await state(c)).done===100 && skips>=5 && undos>=3 && main.resumed); await saved(c);
  pass(stage,`labelled=100 skip_events=${skips} undo_events=${undos} label_events=${events} resumed=1`);
  stage='imports-repeat'; const first=imports('first'), delta=imports('first'); check(first===100 && delta===0);
  build('repeat'); await open(c,'labels-repeat');
  check(await c.eval(`initial.items.length===10 && Object.keys(answer.labels).length===0 && !JSON.stringify(initial).includes('"label":') && !JSON.stringify(initial).includes('"prelabel":')`));
  for(let i=0;i<10;i++) await key(c,i%3===0?'o':String(i%(await state(c)).moves+1));
  check((await state(c)).done===10); await saved(c); const repeat=imports('repeat'); check(repeat===10);
  pass(stage,`first=${first} reimport_delta=${delta} repeat=${repeat} repeat_bytes=${statSync(`${root}/pages/labels-repeat.html`).size} first_answers_shown=0`);
  stage='draft';
  const prelabel=`${sitting}/prelabels.jsonl`;
  writeFileSync(prelabel,'');
  const compatible=Number(run(['-c',`import json\nfrom service.genre import load_genre\nfrom experiments.g01_inputs import iter_llm_records\nfrom experiments.annotate import pass_ids\ng=load_genre(${JSON.stringify(genre)})\nm=json.load(open(${JSON.stringify(manifest)}))\nprint(len(list(iter_llm_records(${JSON.stringify(prelabel)},g,None,pass_ids(m,'first')))))`]));
  if(!compatible) pass(stage,'compatible_prelabels=0 accepted=0 draft_runs=0 residual=no-synthetic-prelabels');
  else {
    const r=spawnSync(python,['-m','experiments.g01_draft','--store',store,'--genre',genre,'--manifest',manifest,'--prelabel',prelabel,'--out',`${sitting}/g01-draft`,'--seed','0'],{encoding:'utf8',timeout:60000});
    check(r.status===0); pass(stage,`compatible_prelabels=${compatible} accepted=1 exit=0`);
  }
}
let finishing=false;
async function finish(code) {
  if(finishing) return; finishing=true; clearTimeout(timer);
  try { await cleanup(); pass('cleanup',`server=0 profiles=0 wall_ms=${Date.now()-began}`); }
  catch { console.log('FAIL cleanup count=1'); code=1; }
  process.exit(code);
}
const timer=setTimeout(()=>{console.log(`FAIL ${stage} timeout=1`);void finish(1);},240000);
for(const signal of ['SIGINT','SIGTERM']) process.on(signal,()=>{console.log(`FAIL ${stage} interrupted=1`);void finish(1);});
try { await main(); await finish(0); }
catch (e) {
  // Only the driver line number leaves the process, never a message or page value.
  const line=[...String(e?.stack).matchAll(/review_sitting_smoke\.mjs:(\d+)/g)].map(m=>m[1]).filter(n=>n!=="17"&&n!=="34").join(",")||0;
  console.log(`FAIL ${stage} count=1 driver_line=${line}`); await finish(1);
}
