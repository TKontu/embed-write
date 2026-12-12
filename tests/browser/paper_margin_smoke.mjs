#!/usr/bin/env node
// Browser check of a paper-with-margin-bubbles page (D-079, service/review_pages_assets/paper_margin.*).
// node tests/browser/paper_margin_smoke.mjs PAGE_URL OUT_DIR [ITEMS]
// PAGE_URL: a page on a scratch review server (its answers are overwritten). OUT_DIR: private; gets screenshots and
// run.json. Prints counts only, never text of the page. Exit 1 when a check fails. Developer tool, run by hand.
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { connect, findChrome, press, removeDir, res, sleep, stopChrome, waitFor } from '../../editor/demo/cdp.js';

const [url, out, wanted = '15'] = process.argv.slice(2);
if (!url || !out || !/^http:\/\/127\.0\.0\.1:\d+\/p\//.test(url) || new URL(url).port === '8742') {
  console.error('usage: paper_margin_smoke.mjs http://127.0.0.1:PORT/p/PAGE OUT_DIR [ITEMS] (a scratch server)'); process.exit(2);
}
const api = url.replace('/p/', '/api/answer/'), expected = Number(wanted);
const VIEWS = [[1280, 900], [1366, 768], [1920, 1080], [800, 900]];
mkdirSync(out, { recursive: true });

// Helpers living in the page; they read positions only.
const HELPERS = `window.T={
 bar:()=>document.getElementById('bar').getBoundingClientRect().bottom,
 parts:id=>[...document.querySelectorAll('[data-items~="'+id+'"]')],
 bubble:id=>document.querySelector('.bubble[data-item="'+id+'"]'),
 ids:()=>[...document.querySelectorAll('.bubble')].map(b=>b.dataset.item),
 seen:r=>r.top>=T.bar()-1&&r.bottom<=innerHeight+1&&r.left>=0&&r.right<=innerWidth,
 clash:(a,b)=>a.left<b.right-.5&&b.left<a.right-.5&&a.top<b.bottom-.5&&b.top<a.bottom-.5,
 overlaps:()=>{const b=[...document.querySelectorAll('.bubble')].map(x=>x.getBoundingClientRect());
  const t=[...document.querySelectorAll('#sheet .block,#sheet h2,#sheet h3,#sheet h4,#after,#top')].map(x=>x.getBoundingClientRect());let n=0;
  b.forEach((x,i)=>{b.slice(i+1).forEach(y=>{n+=T.clash(x,y);});t.forEach(y=>{n+=T.clash(x,y);});});return n;},
 at:id=>{const p=T.parts(id),f=p[0].getClientRects()[0],b=T.bubble(id).getBoundingClientRect(),wide=innerWidth>=1000;
  const block=p[0].closest('.block').getBoundingClientRect();
  let above=block.bottom;for(let e=T.bubble(id).previousElementSibling;e&&e.classList.contains('bubble');e=e.previousElementSibling)above=Math.max(above,e.getBoundingClientRect().bottom);
  return {highlight:p.every(x=>T.seen(x.getBoundingClientRect())),bubble:T.seen(b),level:wide?Math.abs(b.top-f.top)<=2:b.top>=above&&b.top-above<40,
   on:T.bubble(id).classList.contains('on')&&p.every(x=>x.classList.contains('on'))&&document.querySelectorAll('.bubble.on').length===1};},
 point:e=>{const r=e.getClientRects()[0];return {x:r.left+Math.min(r.width/2,60),y:r.top+Math.min(r.height/2,12)};},
 sideways:()=>document.documentElement.scrollWidth>innerWidth};0`;

const fails = [], rows = [];
let cdp, errors;
const js = (expression) => cdp.eval(expression);
const q = JSON.stringify;
async function click(target) {  // a real mouse click on an element given as an expression; scrolled into view first
  await js(`(()=>{const e=${target},r=e.getBoundingClientRect();if(r.top<T.bar()+5||r.bottom>innerHeight-5)scrollBy(0,r.top-innerHeight/3);})()`);
  await sleep(30);
  const p = await js(`T.point(${target})`);
  for (const type of ['mousePressed', 'mouseReleased']) await cdp.send('Input.dispatchMouseEvent', { type, ...p, button: 'left', clickCount: 1 });
  await sleep(40);
}
async function shot(name) {
  const r = await cdp.send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(out, name), Buffer.from(r.data, 'base64'));
}
async function open() {
  await cdp.send('Page.navigate', { url: 'about:blank' });
  await cdp.send('Page.navigate', { url });
  await waitFor(cdp, () => js(`document.readyState==='complete'&&/restored|Ready/.test(document.getElementById('status')?.textContent||'')`), 'the page');
  await js(HELPERS);
}

async function view(width, height, round) {
  const name = `${width}x${height}`, row = { view: name };
  const need = (what, ok) => { if (!ok) fails.push(`${name}: ${what}`); };
  await cdp.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
  await open();
  const ids = await js('T.ids()'), n = ids.length;
  row.bubbles = n;
  row.highlights = await js(`new Set([...document.querySelectorAll('[data-items]')].flatMap(e=>e.dataset.items.split(' '))).size`);
  row.outlinedBefore = await js(`document.querySelectorAll('.other,.tag').length`);
  row.overlaps = 0; row.scrolls = 0; row.sideways = 0;
  const look = async () => { row.overlaps += await js('T.overlaps()'); row.sideways += Number(await js('T.sideways()')); row.scrolls++; };
  await shot(`top-${name}.png`);
  for (let y = 0, end = await js('document.documentElement.scrollHeight'); y < end; y += height) { await js(`scrollTo(0,${y})`); await look(); }
  // Select by the highlight, then (after deselecting) by the bubble.
  row.level = 0; row.byBubble = 0;
  for (const id of ids) {
    await click(`T.parts(${q(id)})[0]`);
    const a = await js(`T.at(${q(id)})`);
    if (a.highlight && a.bubble && a.level && a.on) row.level++; else need(`${id} by highlight ${q(a)}`, false);
    await look();
    const kind = id[0] === 'z' ? 'zone' : 'placement';
    if (!row[kind]) { row[kind] = id; await shot(`${kind}-${name}.png`); }
    await press(cdp, 'Escape');
    await click(`T.bubble(${q(id)}).querySelector('.question')`);
    const b = await js(`T.at(${q(id)})`);
    if (b.highlight && b.bubble && b.level && b.on) row.byBubble++; else need(`${id} by bubble ${q(b)}`, false);
    await look();
  }
  // The other paragraph and back.
  row.other = 0; row.back = 0; row.placements = 0;
  for (const id of ids) {
    if (!(await js(`!!T.bubble(${q(id)}).querySelector('.link')`))) continue;
    row.placements++;
    await click(`T.bubble(${q(id)}).querySelector('.link')`);
    if (await js(`(()=>{const o=[...document.querySelectorAll('.other')];return o.length===1&&T.seen(o[0].getBoundingClientRect())&&document.activeElement.className==='back';})()`)) row.other++;
    else need(`${id} other paragraph`, false);
    await look();
    if (row.placements === 1) await shot(`other-${name}.png`);
    await click(`document.querySelector('.back')`);
    const a = await js(`T.at(${q(id)})`);
    if (a.highlight && a.bubble && a.level && a.on) row.back++; else need(`${id} back ${q(a)}`, false);
  }
  // Keyboard only: next unanswered, Tab to the first choice, Space.
  await press(cdp, 'Escape');
  row.outlinedAfter = await js(`document.querySelectorAll('.other,.tag').length`);
  if (round === 0) {
    await js(`document.getElementById('next').focus()`);
    await press(cdp, 'Enter'); await press(cdp, 'Tab'); await press(cdp, ' ');
    row.keyboard = await js(`T.bubble(${q(ids[0])}).querySelector('.choices button').getAttribute('aria-pressed')==='true'`);
    need('keyboard answer', row.keyboard);
  }
  // Answer all, a different choice per viewport; write the free text; reload; compare.
  const want = {};
  for (const [k, id] of ids.entries()) {
    const c = `T.bubble(${q(id)}).querySelectorAll('.choices button')`;
    const at = (k + round) % await js(`${c}.length`);
    want[id] = await js(`${c}[${at}].value`);
    await click(`${c}[${at}]`);
    const a = await js(`T.at(${q(id)})`);
    if (!(a.highlight && a.bubble && a.level && a.on)) need(`${id} after answering ${q(a)}`, false);
  }
  const note = `synthetic note ${round} <b>&`;
  await js(`(()=>{const t=document.getElementById('free');t.focus();t.select();})()`);
  await cdp.send('Input.insertText', { text: note });
  const stored = async () => (await fetch(api)).json();
  await waitFor(cdp, async () => (await stored())?.notes?.useful === note && js(`/Saved$/.test(document.getElementById('status').textContent)`), 'the save');
  const got = await stored();
  row.saved = ids.filter((id) => got.marks[id] === want[id]).length;
  need('answer shape', Object.keys(got).sort().join() === 'marks,notes,page_sha256,version' && Object.keys(got.marks).length === n);
  await open();
  const back = await js(`Object.fromEntries(T.ids().map(id=>[id,[...T.bubble(id).querySelectorAll('[aria-pressed=true]')].map(b=>b.value).join('|')]))`);
  row.restored = ids.filter((id) => back[id] === want[id]).length;
  row.text = await js(`document.getElementById('free').value`) === note;
  need('counts', row.bubbles === expected && row.highlights === expected && row.level === expected && row.byBubble === expected
    && row.saved === expected && row.restored === expected && row.text);
  need('other and back', row.other === row.placements && row.back === row.placements);
  need('outline only while selected', row.outlinedBefore === 0 && row.outlinedAfter === 0);
  need('overlap', row.overlaps === 0); need('sideways scroll', row.sideways === 0);
  row.errors = errors.length; need('console errors', errors.length === 0);
  rows.push(row); console.log(JSON.stringify(row));
}

// The answers API away at load and at the first answer: nothing stored is replaced, and Retry merges and saves.
async function away() {
  const before = await (await fetch(api)).json(), ids = Object.keys(before.marks), id = ids[0];
  await cdp.send('Network.enable'); await cdp.send('Network.setBlockedURLs', { urls: ['*/api/answer/*'] });
  await cdp.send('Page.navigate', { url: 'about:blank' }); await cdp.send('Page.navigate', { url });
  await waitFor(cdp, () => js(`/could not be read/.test(document.getElementById('status')?.textContent||'')`), 'the failed read');
  await js(HELPERS);
  const c = `[...T.bubble(${q(id)}).querySelectorAll('.choices button')].find(b=>b.value!==${q(before.marks[id])})`;
  const value = await js(`${c}.value`);
  await click(c);
  await waitFor(cdp, () => js(`/^1 of .*Not saved/.test(document.getElementById('status').textContent)`), 'the failed save');
  const held = JSON.stringify(await (await fetch(api)).json()) === JSON.stringify(before);
  await cdp.send('Network.setBlockedURLs', { urls: [] });
  await click(`document.getElementById('retry')`);
  await waitFor(cdp, () => js(`/Saved$/.test(document.getElementById('status').textContent)`), 'the retry');
  const after = await (await fetch(api)).json();
  const merged = after.marks[id] === value && ids.every((k) => k === id || after.marks[k] === before.marks[k]) && after.notes.useful === before.notes.useful;
  if (!held || !merged) fails.push(`server away: held ${held}, merged ${merged}`);
  const row = { view: 'server away', held, merged }; rows.push(row); console.log(JSON.stringify(row));
}

let code = 1;
try {
  const bin = findChrome();
  if (!bin) throw new Error('no Chromium');
  ({ cdp, errors } = await connect(bin, 'paper-margin-'));
  for (const [round, [w, h]] of VIEWS.entries()) await view(w, h, round);
  const seen = [...errors];  // the blocked requests below log their own errors
  await away(); errors = seen;
  code = fails.length ? 1 : 0;
} catch (err) { fails.push(String(err)); } finally {
  res.ws?.close(); await stopChrome(res.chrome); if (res.profile) removeDir(res.profile);
}
writeFileSync(join(out, 'run.json'), JSON.stringify({ rows, fails, errors }, null, 1));
for (const f of fails) console.log('FAIL', f);
console.log(`${rows.length} rows, ${fails.length} failed checks`);
process.exit(code);
