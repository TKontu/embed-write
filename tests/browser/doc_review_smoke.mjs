#!/usr/bin/env node
// Run only on a private scratch server. Saves synthetic choices, screenshots and counts.
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { connect, findChrome, removeDir, res, sleep, stopChrome, waitFor } from '../../editor/demo/cdp.js';

const [url, out] = process.argv.slice(2);
if (!out || !/^http:\/\/127\.0\.0\.1:\d+\/p\/placement-r313-d$/.test(url) || new URL(url).port === '8742') {
  throw Error('Expected the loopback scratch URL for placement-r313-d and a private screenshot directory');
}
const api = url.replace('/p/', '/api/answers/');
const views = [[1440, 900], [1000, 800], [390, 844]];
mkdirSync(out, { recursive: true });

function installProbes() {
  const d = JSON.parse(document.querySelector('#review-data').textContent);
  const highlights = id => [...document.querySelectorAll('.hl[data-ids~="' + id + '"]')];
  const bubble = id => document.querySelector((innerWidth < 761 ? '#sheet-b ' : '#stage ') + '.bub[data-id="' + id + '"]');
  function select(id) {
    const h = highlights(id)[0];
    h.scrollIntoView({block: 'center'});
    // One span can serve several items. Click as a reader would until this one is selected.
    for (let n = 0; n <= h.dataset.ids.split(' ').length; n++) {
      h.click();
      if (bubble(id)?.classList.contains('on') &&
          document.querySelector('#stage .bub.on')?.dataset.id === id) return;
    }
    throw Error('Could not select ' + id);
  }
  function geometry(id) {
    const rect = e => e.getBoundingClientRect();
    const positions = [...document.querySelectorAll('#stage .bub')].map(rect).filter(r => r.width && r.height);
    let overlaps = 0;
    positions.forEach((a, i) => positions.slice(i+1).forEach(b => {
      if (a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom) overlaps++;
    }));
    return {overlaps, sideways: document.documentElement.scrollWidth > innerWidth,
      level: id && Math.abs(rect(bubble(id)).top - rect(highlights(id)[0]).top) <= 5};
  }
  function anchorMatches(a) {
    const block = d.blocks.find(b => b.id === a.block);
    const expected = a.quote ?? block.text.slice(a.start ?? 0, a.end);
    return highlights(a.id).length > 0 && highlights(a.id).every(h => h.parentNode.id === 'blk-' + block.id) &&
      highlights(a.id).map(h => h.textContent).join('') === expected;
  }
  const questions = d.annotations.filter(a => a.side === 'right');
  window.probe = {d, select, bubble, geometry, questions,
    anchors: d.annotations.filter(anchorMatches).length,
    paper: d.blocks.every(b => document.getElementById('blk-' + b.id)?.textContent === b.text)};
}

const rows = [];
try {
  const {cdp, errors} = await connect(findChrome(), 'a228-');
  const js = exp => cdp.eval(exp);
  const requests = new Set();
  await cdp.send('Network.enable');
  cdp.listeners.push((method, p) => {
    if (method === 'Network.requestWillBeSent') requests.add(p.request.url);
  });
  // Only the two template font families may leave loopback, including their font files.
  await cdp.send('Fetch.enable', {patterns: [{urlPattern: 'http*'}]});
  cdp.listeners.push((method, p) => {
    if (method !== 'Fetch.requestPaused') return;
    const u = new URL(p.request.url);
    const allowed = u.origin === new URL(url).origin ||
      u.origin === 'https://cdn.jsdelivr.net' && /^\/npm\/@fontsource-variable\/(inter|source-serif-4)@5\//.test(u.pathname);
    cdp.send(allowed ? 'Fetch.continueRequest' : 'Fetch.failRequest',
      allowed ? {requestId:p.requestId} : {requestId:p.requestId,errorReason:'BlockedByClient'});
  });
  await cdp.send('Emulation.setEmulatedMedia', {features: [{name:'prefers-reduced-motion',value:'reduce'}]});
  async function ready() {
    await waitFor(cdp, () => js("document.querySelector('#sync')?.textContent === 'Connected to review server'"), 'server connection');
    await js('document.fonts.ready.then(() => true)');
    await js('(' + installProbes.toString() + ')()');
  }
  for (const [width, height] of views) {
    const name = width + 'x' + height;
    await cdp.send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor:1, mobile:false});
    await cdp.send('Page.navigate', {url});
    await ready();
    const row = {view:name, anchors:await js('probe.anchors'), questions:await js('probe.questions.length'),
      checks:0, level:0, overlaps:0, sideways:0};
    assert.equal(row.anchors, 23);
    assert.equal(row.questions, 16);
    assert.ok(await js('probe.paper'));
    const snapshot = async label => {
      const shot = await cdp.send('Page.captureScreenshot', {format:'png'});
      writeFileSync(join(out, name + '-' + label + '.png'), Buffer.from(shot.data, 'base64'));
    };
    await js('scrollTo(0,0)');
    await snapshot('top');
    const ids = await js('probe.d.annotations.map(a => a.id)');
    for (const id of ids) {
      const q = JSON.stringify(id);
      await js('probe.select(' + q + ')');
      await sleep(50);
      const g = await js('probe.geometry(' + q + ')');
      row.checks++;
      row.overlaps += g.overlaps;
      row.sideways += Number(g.sideways);
      if (width > 760 && g.level) row.level++;
      const label = {z01:'zone', p01:'placement', 'other-p01':'comparison'}[id];
      if (label) await snapshot(label);
    }
    const option = width === 1000 ? 'last' : 'first';
    const note = 'Synthetic scratch check ' + name;
    const idsToMark = await js('probe.questions.filter(a=>a.options.length).map(a=>a.id)');
    assert.equal(idsToMark.length, 15);
    const expected = {};
    for (const id of idsToMark) {
      expected[id] = await js('(()=>{probe.select(' + JSON.stringify(id) + ');const b=probe.bubble(' +
        JSON.stringify(id) + '),o=b.querySelector(".opt:' + option + '-child");' +
        'if(o.getAttribute("aria-pressed")!=="true")o.click();return o.dataset.v})()');
    }
    await js('probe.select("useful");var box=probe.bubble("useful").querySelector("textarea");box.value=' +
      JSON.stringify(note) + ';box.dispatchEvent(new Event("input",{bubbles:true}))');
    await waitFor(cdp, async () => {
      const response = await fetch(api);
      if (response.status !== 200) return false;
      const saved = (await response.json()).answers;
      return saved.useful.note === note && Object.entries(expected).every(([id, choice]) => saved[id].choice === choice);
    }, '15 choices and note stored');
    row.saved = Object.keys(expected).length;
    await js('localStorage.clear()');
    await cdp.send('Page.reload', {ignoreCache:true});
    await ready();
    const restored = await js('Object.fromEntries([...document.querySelectorAll("#stage .bub")].map(b=>' +
      '[b.dataset.id,b.querySelector(".opt[aria-pressed=true]")?.dataset.v]))');
    row.restored = Object.entries(expected).filter(([id, choice]) => restored[id] === choice).length;
    row.noteRestored = await js('document.querySelector("#stage .bub[data-id=useful] textarea").value') === note;
    rows.push(row);
    console.log(JSON.stringify(row));
  }
  writeFileSync(join(out, 'run.json'), JSON.stringify({rows, errors, requestOrigins:[...new Set([...requests].map(u => new URL(u).origin))]}, null, 2));
  for (const r of rows) {
    assert.equal(r.overlaps, 0);
    assert.equal(r.sideways, 0);
    if (!r.view.startsWith('390')) assert.equal(r.level, r.checks);
    assert.equal(r.restored, 15);
    assert.ok(r.noteRestored);
  }
  console.log('Console errors:', errors.length);
} finally {
  res.ws?.close();
  await stopChrome(res.chrome);
  if (res.profile) removeDir(res.profile);
}
