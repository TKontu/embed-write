#!/usr/bin/env node
// RS-02 developer rehearsal, unwired by design. No dependencies or private output.
// Operator commands follow docs/expert-first-sitting.md; this is NOT gate evidence.
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, readdirSync, mkdirSync, mkdtempSync, rmSync, copyFileSync, readFileSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
const python = '/work/embed-write/.venv/bin/python';

const base = join(tmpdir(), 'r306-genre_page_smoke-'+process.pid), root = `${base}/root`, sitting = `${base}/sitting`;
const genre = `${sitting}/genre.json`;
const origin = 'http://127.0.0.1:8781';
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
  const args = ['--headless=new','--remote-debugging-port=8782','--remote-debugging-address=127.0.0.1',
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
function pass(name,counts) { console.log(`PASS ${name} ${counts}`); }
async function cleanup() {
  socket?.close();
  if (chrome?.pid) {
    try { process.kill(-chrome.pid,'SIGTERM'); } catch {}
    await sleep(300);
    try { process.kill(-chrome.pid,'SIGKILL'); } catch {}
    await sleep(100);
  }
  try {
    if (started) {
      cli('service.review_server','stop','--root',root);
      check(run(['-m','service.review_server','status','--root',root],1).trim()==='not running'); started=false;
    }
  } finally {
    if (profile) { rmSync(profile,{recursive:true,force:true,maxRetries:20,retryDelay:100}); check(!existsSync(profile)); }
  }
}
async function main() {
  check(findChrome()); check(!existsSync(base));

  mkdirSync(sitting,{recursive:true});
  // Legacy stand-in explicitly lacks the newly supported wording keys.
  const legacy=JSON.parse(readFileSync('tests/fixtures/genre_page_long_synthetic.json','utf8'));
  delete legacy._evidence.method; delete legacy._evidence.reliability.basis;
  legacy.moves.forEach(m=>{delete m._evidence.basis;});
  writeFileSync(genre,JSON.stringify(legacy));
  copyFileSync('tests/fixtures/genre_page_provenance_synthetic.json',`${sitting}/provenance.json`);
  cli('service.review_pages','build','--root',root,'--genre',genre);
  started=true; cli('service.review_server','start','--root',root,'--host','127.0.0.1','--port','8781');
  profile=mkdtempSync(join(tmpdir(),'genre-page-')); await launch(); const c=await tab();
  await c.send('Emulation.setDeviceMetricsOverride',{width:1366,height:768,deviceScaleFactor:1,mobile:false});
  stage='first-paint';
  const injected=await c.send('Page.addScriptToEvaluateOnNewDocument',{source:`window.fetch=()=>new Promise(()=>{});`});
  await c.send('Page.navigate',{url:origin+'/p/genre-moves'});
  await until(()=>c.eval(`document.readyState==='complete'`));
  check(await c.eval(`typeof initial!=='undefined' && document.querySelectorAll('.move-card').length===10 &&
    initial.genre.moves.every(m=>document.body.innerText.includes(m.name) && document.body.innerText.includes(m.positive_examples[0])) && !ready && app.inert`));
  const gapAt=`Math.round(document.querySelector('.genre-description,#app h2').getBoundingClientRect().top-document.getElementById('accept').getBoundingClientRect().bottom)`;
  for(const [width,height] of [[1366,768],[1280,720]]) {
    await c.send('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:false});
    check(await c.eval(`['genre-title','intro','accept','edit'].every(id=>{const e=document.getElementById(id);return e && e.getBoundingClientRect().top>=0 && e.getBoundingClientRect().bottom<=${height}})`));
    check(await c.eval(`document.querySelector('h1').textContent===initial.genre.display_name && document.getElementById('accept').disabled && getComputedStyle(document.getElementById('accept')).opacity < 1`));
    // R304: no blank band between the actions and the next content block before acceptance.
    const gap=await c.eval(gapAt); console.log(`gap ${stage} ${width}x${height} ${gap}px`); check(gap<=24);
    const shot=await c.send('Page.captureScreenshot',{format:'png'});
    writeFileSync(`${base}/first-screen-${width}x${height}.png`,Buffer.from(shot.data,'base64'));
  }
  check(await c.eval(`[...document.querySelectorAll('.move-card input,.move-card textarea')].every(e=>e.getClientRects().length===0) && document.getElementById('remaining').hidden`));
  assert.deepEqual(await c.eval(`[...document.querySelectorAll('#overview .move-name')].map(e=>e.textContent)`),await c.eval('initial.genre.moves.map(m=>m.name)'));
  check(await c.eval(`document.querySelectorAll('blockquote cite').length===30 && !document.body.innerText.includes('workshop_move_') && !document.body.innerText.includes('Expert review') && document.querySelectorAll('.evidence-basis').length===1`));
  // Audit-2 page findings: no capitalised "Other" mid-sentence, one basis block, band shares per row.
  check(await c.eval(`!/\\S Other\\b/.test(document.getElementById('app').innerText) && document.getElementById('app').innerText.includes('before other questions follow')`));
  check(await c.eval(`(()=>{const b=document.querySelectorAll('.evidence-basis');return b.length===1 && /when a second language model labelled 70 of these sentences blind, the labels agreed with the machine on about 7 sentences in 10 \\(52 of 70\\)\\./.test(b[0].textContent) && /The examples come from 5 of these reports\\./.test(b[0].textContent) && /from the 9 reports, before/.test(b[0].textContent) && b[0].textContent.endsWith('No person has checked these labels.') && !/a reader/.test(b[0].textContent) && !document.body.innerText.includes('Synthetic internal')})()`));
  check(await c.eval(`[...document.querySelectorAll('#overview li')].every(li=>/^first third \\d+ %, middle \\d+ %, last \\d+ %$/.test(li.querySelector('.band-shares')?.textContent||''))`));
  pass('audit2-page','other_midsentence=0 basis_blocks=1 band_rows=10');
  // Audit-3 page minors: description not smaller than the basis paragraph.
  check(await c.eval(`parseFloat(getComputedStyle(document.querySelector('.genre-description')).fontSize)>=parseFloat(getComputedStyle(document.querySelector('.evidence-basis')).fontSize)`));
  pass('audit3-basis','reliability_sentence=1 reader=0 no_person_line=1 description_not_smaller=1');
  const layout=await c.send('Page.getLayoutMetrics');
  const shot=await c.send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,clip:{x:0,y:0,width:1280,height:layout.cssContentSize.height,scale:1}});
  writeFileSync(`${base}/full-page.png`,Buffer.from(shot.data,'base64'));
  pass(stage,'moves=10 quotations=30 actions=2 viewports=2 editing=0');
  stage='resume-timeout';
  await until(()=>c.eval(`document.getElementById('status').textContent==='Saving is unavailable; reload to try again.'`));
  check(await c.eval('!ready && app.inert'));
  pass(stage,'timeout=1 editing=0');
  await c.send('Page.removeScriptToEvaluateOnNewDocument',{identifier:injected.identifier});
  stage='failed-resume';
  const failed=await c.send('Page.addScriptToEvaluateOnNewDocument',{source:`window.fetch=async()=>{throw Error('synthetic failure')};`});
  await c.send('Page.reload'); await until(()=>c.eval(`document.getElementById('status').textContent.includes('Saving is unavailable')`));
  check(await c.eval(`app.inert && !ready && document.querySelectorAll('#app fieldset').length===10`));
  pass(stage,'moves=10 editing=0');
  await c.send('Page.removeScriptToEvaluateOnNewDocument',{identifier:failed.identifier});
  stage='accept';
  c.errors=0;
  await open(c,'genre-moves'); await sleep(300);
  check(c.errors===0 && await c.eval(`answer.accepted!==true && !document.getElementById('accept').disabled`));
  const baseScript=spawnSync('git',['show','c5a4c5f3e3f2e34876bf66a43d6390aae231151c:service/review_pages_assets/genre.js'],{encoding:'utf8'}).stdout;
  const currentText=await c.eval('app.innerText');
  const currentMarkup=await c.eval('app.innerHTML');
  const baseMarkup=await c.eval('(()=>{'+baseScript+';render();return app.innerHTML;})()');
  check(currentMarkup===baseMarkup);
  check(currentText===await c.eval('app.innerText'));
  pass('absent-keys','base_dom_identical=1');
  pass('first-load','console_errors=0');
  stage='ready';
  for(const [width,height] of [[1366,768],[1280,720]]) {
    await c.send('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:false});
    // R304: no blank band between the actions and the next content block before acceptance.
    const gap=await c.eval(gapAt); console.log(`gap ${stage} ${width}x${height} ${gap}px`); check(gap<=24);
    const shot=await c.send('Page.captureScreenshot',{format:'png'});
    writeFileSync(`${base}/ready-first-screen-${width}x${height}.png`,Buffer.from(shot.data,'base64'));
  }
  const readyLayout=await c.send('Page.getLayoutMetrics');
  const readyShot=await c.send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,clip:{x:0,y:0,width:1280,height:readyLayout.cssContentSize.height,scale:1}});
  writeFileSync(`${base}/ready-full-page.png`,Buffer.from(readyShot.data,'base64'));
  pass('accepted-line-gap','viewports=2 max_gap_px<=24'); stage='accept';
  await c.send('Emulation.setDeviceMetricsOverride',{width:1366,height:768,deviceScaleFactor:1,mobile:false});
  // Audit-4 minors: accept while scrolled and the save fails; nothing claims "saved", the retry is
  // visible in the viewport; after retry the saved text shows and nothing below the actions moves.
  const layoutAt=`JSON.stringify(['accept','remaining'].map(id=>document.getElementById(id).getBoundingClientRect().top).concat(document.querySelector('.genre-description,#app h2').getBoundingClientRect().top))`;
  const before=await c.eval(layoutAt);
  await c.eval(`window.realFetch=window.fetch; window.fetch=(u,o)=>o&&o.method==='POST'?Promise.resolve(new Response('',{status:500})):realFetch(u,o); window.scrollTo(0,document.body.scrollHeight); document.getElementById('accept').click(); true`);
  await until(()=>c.eval(`document.getElementById('status').textContent.startsWith('Not saved') && !saving`));
  check(await c.eval(`window.scrollY>500 && !/saved/i.test(document.getElementById('accepted').textContent) && (()=>{const r=document.getElementById('retry'),b=r.getBoundingClientRect();return r.getClientRects().length>0 && b.top>=0 && b.bottom<=innerHeight && document.elementFromPoint((b.left+b.right)/2,(b.top+b.bottom)/2)===r})()`));
  await c.eval(`window.fetch=window.realFetch; document.getElementById('retry').click(); true`); await saved(c);
  check(await c.eval(`document.getElementById('retry').hidden && /Accepted and saved/.test(document.getElementById('accepted').textContent)`));
  await c.eval('window.scrollTo(0,0); true');
  check(await c.eval(layoutAt)===before);
  pass('save-failure','saved_claim_on_failure=0 retry_in_view=1 retry_saved=1 layout_shift_px=0');
  check(await c.eval(`(()=>{const a=document.getElementById('accept'),n=document.getElementById('accepted');return a.disabled && a.textContent==='Accepted' && !n.hidden && /Next: /.test(n.textContent) && n.textContent.split('\\n').length===1})()`));
  pass('accepted-state','button_disabled=1 next_step=1 saved_bar_shift_px=0');
  await c.eval('ready=false'); await c.send('Page.reload'); await until(()=>c.eval(`typeof ready!=='undefined' && ready`));
  check(await c.eval(`answer.accepted===true && document.getElementById('accepted').textContent.includes('Accepted') && document.getElementById('accept').disabled`));
  check(c.errors===0);
  assert.deepEqual(await c.eval('answer.genre'), await c.eval('initial.genre'));
  pass(stage,'saved=1 resumed=1');
  stage='edit-import';
  await c.eval(`document.querySelector('.move-card .edit-move').click(); document.querySelector('[data-field="when_to_use"]').focus()`);
  check(await c.eval(`document.querySelector('[data-field="when_to_use"]').getClientRects().length>0 && [...document.querySelector('.move-card').querySelectorAll('textarea')].every(e=>e.clientHeight>=e.scrollHeight)`));
  await key(c,'a',2); await c.send('Input.insertText',{text:'Edited synthetic guidance.\nA second synthetic line.'});
  check(await c.eval(`(e=>e.clientHeight>=e.scrollHeight)(document.querySelector('[data-field="when_to_use"]'))`));
  await key(c,'a',2); await c.send('Input.insertText',{text:'Edited synthetic guidance.'}); await saved(c);
  pass('edit-boxes','textarea_overflow_px=0');
  await c.eval('ready=false'); await c.send('Page.reload'); await until(()=>c.eval(`typeof ready!=='undefined' && ready`));
  check(await c.eval(`answer.accepted===false && answer.genre.moves[0].when_to_use==='Edited synthetic guidance.'`));
  cli('service.review_import','genre','--root',root,'--genre',genre);
  const imported=JSON.parse(readFileSync(genre,'utf8'));
  check(imported.moves[0].when_to_use==='Edited synthetic guidance.' && imported.moves[0]._evidence.position_bins.length===10 && imported.display_name==='Workshop learning reports');
  pass(stage,'saved=1 resumed=1 imported=1');
  stage='epistemic-contract';
  // LLM-built stand-in wording; no corpus content.
  const supplied=JSON.parse(readFileSync('tests/fixtures/genre_epistemic_synthetic.json','utf8'));
  supplied._evidence.method='Synthetic method <b>literal</b>: counts from a separate model-labelled sample.';
  supplied._evidence.reliability.basis='Synthetic reliability: three independent models all agreed on the held-back sample.';
  supplied.moves.forEach(m=>{delete m._evidence.basis;});
  supplied.moves[0]._evidence.basis='Synthetic class <b>literal</b>: figures from the separate sample.';
  writeFileSync(genre,JSON.stringify(supplied));
  // Retire only this synthetic browser answer before displaying the next fixture.
  writeFileSync(`${root}/answers.json`,'{}');
  cli('service.review_pages','build','--root',root,'--genre',genre);
  await open(c,'genre-moves');
  await c.send('Emulation.setDeviceMetricsOverride',{width:1366,height:768,deviceScaleFactor:1,mobile:false});
  check(await c.eval(`(()=>{const p=document.querySelector('.decision-procedure'),cards=[...document.querySelectorAll('.move-card')],w=document.querySelector('.proposal-changes');return p?.querySelectorAll('li').length===3 && p.getBoundingClientRect().bottom<=cards[0].getBoundingClientRect().top && w.getBoundingClientRect().top>=cards.at(-1).getBoundingClientRect().bottom && w.innerText.includes('6 of 10') && w.innerText.includes('3 of 10') && w.innerText.includes('1 of 10') && document.querySelectorAll('.class-reliability').length===3 && document.body.innerText.includes(initial.genre._evidence.reliability.basis) && document.body.innerText.includes('Weakest agreement:') && document.body.innerText.includes(initial.genre._evidence.largest_share_note) && ['#genre-title','.genre-description','.actions'].every(q=>document.querySelector(q).getBoundingClientRect().bottom<768)})()`));
  check(await c.eval(`(()=>{const text=document.body.innerText,e=initial.genre._evidence,m=initial.genre.moves[0]._evidence;return [e.method,e.reliability.basis,m.basis].every(s=>text.split(s).length===2) && !text.includes('with the machine') && !text.includes('Counts come from a machine labelling') && document.querySelectorAll('#app b').length===0})()`));
  pass('supplied-basis','supplied_once=3 generated_claims=0 html_elements=0');
  check(await c.eval(`(()=>{const id=answer.genre.moves[0].id;answer.genre.moves[0].name='Renamed synthetic class';render();return document.querySelector('.decision-procedure').innerText.includes('Renamed synthetic class') && document.querySelector('.proposal-changes').innerText.includes('Renamed synthetic class')})()`));
  check(await c.eval(`(()=>{const id=answer.genre.moves[0].id;answer.genre.moves=answer.genre.moves.filter(m=>m.id!==id);render();return document.querySelector('.decision-procedure li').textContent.includes(answer.genre.moves[0].name) && !document.querySelector('.proposal-changes').innerText.includes('Renamed synthetic class')})()`));
  check(c.errors===0);
  pass(stage,'procedure=3 destinations_total=10 per_class=3 first_screen_complete=1 rename_remove=1 console_errors=0');
  stage='hold';
  cli('service.review_pages','hold','--root',root);
  await c.send('Page.reload'); await until(()=>c.eval(`document.body.textContent.includes('In preparation')`));
  check(await c.eval(`document.querySelectorAll('input,textarea,button,form').length===0`));
  pass(stage,'held=1 forms=0');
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
  const line=[...String(e?.stack).matchAll(/genre_page_smoke\.mjs:(\d+)/g)].map(m=>m[1]).filter(n=>n!=="17"&&n!=="34").join(",")||0;
  console.log(`FAIL ${stage} count=1 driver_line=${line}`); await finish(1);
}
