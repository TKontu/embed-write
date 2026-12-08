// DE-12: the characterisation on the static placement page. Zone bands (agreed solid, probe lighter,
// none where the sidecar has none), epistemic highlights each toggled on its own, the legends with
// every zone, dimension and threshold, a suggestion's sentence highlighted with a coloured ◆, and the
// page opened scrolled to the first suggestion. Synthetic, invented text and synthetic sidecars only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { setupDom } from './dom.js';

const w = setupDom();
const noRect = { top: 0, bottom: 0, left: 0, right: 0, height: 0, width: 0, x: 0, y: 0 };
w.Range.prototype.getClientRects = () => [];
w.Range.prototype.getBoundingClientRect = () => noRect;
const scrolls = [];
w.scrollTo = (x, y) => { scrolls.push([x, y]); };
globalThis.scrollTo = w.scrollTo;

const source = [
  '# Invented heading',
  '',
  'Harbour cranes lift crates at dawn over the quay. Gulls circle the tall masts at noon.',   // agreed
  '',
  'Bakers knead rye dough in the old town. Ovens warm the street long before sunrise.',       // probe
  '',
  'Lanterns glow along the canal at night. Boats drift past the sleeping houses slowly.',     // none
  '',
].join('\n');
const at = (s) => { const k = source.indexOf(s); assert.ok(k >= 0 && source.indexOf(s, k + 1) < 0, s); return { start: k, end: k + s.length }; };
const sha = createHash('sha256').update(source).digest('hex');
const S1 = 'Harbour cranes lift crates at dawn over the quay.';
const S2 = 'Gulls circle the tall masts at noon.';
const S3 = 'Bakers knead rye dough in the old town.';
const S4 = 'Boats drift past the sleeping houses slowly.';
const side = {
  schema: 1, row: 'DE-10', list: 'N', report_sha256: sha,
  wording: { label: 'machine suggestion', limits: 'Each machine suggestion is computed from sentence vectors; no person has judged them.' },
  items: [{ list: 'N', score: 0.9, sentence: { paragraph: 2, ...at(S4) }, other: { paragraph: 1, ...at(S3) } }],
};
const ZONES = ['frame', 'grounding', 'method', 'findings', 'reasoning', 'verdict', 'other'];
const DIMS = ['general_particular', 'attribution_frame', 'prescriptive_descriptive', 'hedged_asserted'];
const NAMES = ['general against particular', 'attribution', 'prescriptive', 'hedged'];
const car = {
  schema: 1, row: 'DE-12', report_sha256: sha,
  wording: { zone_label: 'LLM-read zone, weak', score_label: 'LLM-built scores, no person has judged them' },
  zones: ZONES,
  zone_probe: { arm: 'D', kappas: [{ train_half: 0, kappa: 0.267 }, { train_half: 1, kappa: 0.248 }], pass_kappa: 0.4, passed: false },
  dimensions: DIMS.map((key, k) => ({ key, name: NAMES[k], threshold: 0.5, threshold_source: 'fallback' })),
  fallback_threshold_dimensions: DIMS,
  score_scale: 'linear probe score (log-odds), probe_gate_run.heldout_scores',
  paragraphs: [{ ...at(S1), zone: 'findings', source: 'agreed' }, { ...at(S3), zone: 'method', source: 'probe' }],
  sentences: [
    { ...at(S1), scores: [0.9, -1, -1, -1] },   // general only
    { ...at(S2), scores: [-1, 0.5, -1, -1] },   // attribution only (at the threshold)
    { ...at(S3), scores: [-1, -1, 2, 0.49] },   // prescriptive only (hedged just under)
    { ...at(S4), scores: [-1, -1, -1, 1] },     // hedged only, the suggestion's sentence
  ],
};

const tmp = mkdtempSync(join(tmpdir(), 'de12-'));
writeFileSync(join(tmp, 'report.md'), source);
writeFileSync(join(tmp, 'side.json'), JSON.stringify(side));
writeFileSync(join(tmp, 'car.json'), JSON.stringify(car));
const { buildStaticPage } = await import('../demo/build-static.js');
const html = await buildStaticPage({ report: join(tmp, 'report.md'), placement: join(tmp, 'side.json'), characterisation: join(tmp, 'car.json') });
writeFileSync(join(tmp, 'car-bad.json'), JSON.stringify({ ...car, report_sha256: 'b'.repeat(64) }));
const refused = await buildStaticPage({ report: join(tmp, 'report.md'), placement: join(tmp, 'side.json'), characterisation: join(tmp, 'car-bad.json') })
  .then(() => null, (err) => err);
rmSync(tmp, { recursive: true, force: true });

const requests = [];
globalThis.fetch = async (url) => { requests.push(String(url)); throw new Error('no network'); };
w.XMLHttpRequest.prototype.open = function open(_m, url) { requests.push(String(url)); throw new Error('no network'); };
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script(?![^>]*id="demo-static")[\s\S]*?<\/script>/g, '');
const css = [...html.matchAll(/<style>([\s\S]*?)<\/style>/g)].map((m) => m[1]).join('\n');

const { demoState } = await import('../demo/app.js');
for (let i = 0; i < 300 && !(demoState.editor && document.querySelector('.char-legends')); i += 1) {
  await new Promise((r) => setTimeout(r, 10));
}
const tick = () => new Promise((r) => setTimeout(r, 0));
const blocks = () => [...document.querySelectorAll('#editor .ProseMirror > *')];
const hl = (dim) => [...document.querySelectorAll(`#editor .ProseMirror .ep-${dim}`)].map((e) => e.textContent);

test('a mismatched characterisation file is refused by the build', () => {
  assert.ok(refused instanceof Error && refused.exitCode === 2);
});

test('an agreed paragraph gets its zone colour, a probe paragraph the lighter one, a paragraph with neither none', () => {
  const [, p1, p2, p3] = blocks();
  const b1 = p1.querySelector('.zone-band'), b2 = p2.querySelector('.zone-band');
  assert.ok(b1 && b1.classList.contains('zone-src-agreed') && b1.dataset.zone === 'findings');
  assert.equal(b1.style.getPropertyValue('--zone-colour'), 'var(--zone-findings)');
  assert.ok(b2 && b2.classList.contains('zone-src-probe') && b2.dataset.zone === 'method');
  assert.equal(b2.style.getPropertyValue('--zone-colour'), 'var(--zone-method)');
  assert.match(css, /\.zone-band\.zone-src-probe \{[^}]*opacity: var\(--probe-alpha\)/);
  assert.equal(p3.querySelector('.zone-band'), null);
  assert.equal(blocks()[0].querySelector('.zone-band'), null);
  assert.equal(requests.length, 0, 'no request');
  assert.equal(document.getElementById('save-btn'), null, 'no Save');
});

test('each epistemic toggle hides and shows only its own highlights', async () => {
  const want = { general_particular: [S1], attribution_frame: [S2], prescriptive_descriptive: [S3], hedged_asserted: [S4] };
  for (const d of DIMS) assert.deepEqual(hl(d), want[d], d);
  for (const d of DIMS) {
    const box = document.querySelector(`.char-toggle[data-dim="${d}"]`);
    box.checked = false; box.dispatchEvent(new w.Event('change')); await tick();
    for (const e of DIMS) assert.deepEqual(hl(e), e === d ? [] : want[e], `${d} off: ${e}`);
    box.checked = true; box.dispatchEvent(new w.Event('change')); await tick();
    for (const e of DIMS) assert.deepEqual(hl(e), want[e], `${d} on again: ${e}`);
  }
});

test('the legends list every zone and dimension, the threshold, the labels and the stored kappas', () => {
  const zones = document.querySelector('.char-legend-zones');
  const scores = document.querySelector('.char-legend-scores');
  assert.deepEqual([...zones.querySelectorAll('li')].map((li) => li.dataset.zone), ZONES);
  assert.equal(zones.querySelector('h3').textContent, 'LLM-read zone, weak');
  assert.match(zones.textContent, /held-out kappa 0\.27 and 0\.25, bar 0\.40/);
  assert.match(zones.textContent, /below ZP-01's pass bar/);
  assert.deepEqual([...scores.querySelectorAll('li')].map((li) => li.dataset.dim), DIMS);
  assert.equal(scores.querySelector('h3').textContent, 'LLM-built scores, no person has judged them');
  for (const li of scores.querySelectorAll('li')) assert.match(li.textContent, /≥ 0\.5/);
  assert.match(scores.textContent, /None is stored in EP-52 for any of the four: 0\.5 used/);
  assert.equal(document.querySelector('.placement-banner-line')?.textContent,
    'Machine suggestions from sentence vectors; no person has judged them; many will be wrong.');
});

test('a suggestion sentence is highlighted and its ◆ coloured', () => {
  const s = document.querySelector('#editor .placement-suggestion');
  assert.ok(s && s.textContent.includes(S4));
  const mark = document.querySelector('#editor .placement-mark');
  assert.equal(mark.textContent, '◆');
  assert.match(css, /\.placement-suggestion \{[^}]*outline: 2px solid var\(--sugg\)/);
  assert.match(css, /\.placement-mark \{ color: var\(--sugg\)/);
});

test('the page loads scrolled to the first suggestion, the selection untouched', () => {
  assert.ok(scrolls.length >= 1, 'window.scrollTo called on load');
  assert.equal(demoState.editor.view.state.selection.empty, true);
});

// DE-13 (1): the scores are log-odds, so the 0.5 cut says so (wording only, no new figure).
test('the score legend prints (log-odds) beside each 0.5 cut', () => {
  const scores = document.querySelector('.char-legend-scores');
  for (const th of scores.querySelectorAll('.char-threshold')) assert.equal(th.textContent, ' ≥ 0.5 (log-odds)');
  assert.doesNotMatch(scores.textContent, /0\.62/, 'no new figure');
});

// DE-13 (2): DE-11's one-line banner stays in view after the load-time scroll: it sticks under the
// header, and the legend strip sticks under the banner (jsdom has no layout: heights are stubbed).
test('the one-line banner sticks under the header, the legend strip under the banner', async () => {
  assert.match(css, /\.placement-limits \{[^}]*position: sticky/);
  const banner = document.getElementById('placement-limits');
  const bar = document.querySelector('.bar');
  const legends = document.querySelector('.char-legends');
  const rect = (h) => () => ({ top: 0, bottom: h, left: 0, right: 0, height: h, width: 0, x: 0, y: 0 });
  bar.getBoundingClientRect = rect(40); banner.getBoundingClientRect = rect(30); legends.getBoundingClientRect = rect(50);
  w.dispatchEvent(new w.Event('resize')); await tick();
  assert.equal(banner.hidden, false);
  assert.equal(banner.style.top, '40px');
  assert.equal(legends.style.top, '70px');
  assert.equal(document.documentElement.style.getPropertyValue('--placement-banner-bottom'), '70px', 'the side panel sticks below the banner');
  assert.match(css, /\.legend\.placement-side \{ top: calc\(var\(--placement-banner-bottom/);
  const { legendsBottom } = await import('../demo/app.js');
  assert.equal(legendsBottom(), 120);
});

// DE-14 (3): opening or closing "How good are these?" changes the banner's height; the legend strip
// is re-placed under it at once (not only on load and resize), so the fold never overlaps it.
test('the legend strip is re-placed when the limits fold opens or closes', async () => {
  const banner = document.getElementById('placement-limits');
  const bar = document.querySelector('.bar');
  const legends = document.querySelector('.char-legends');
  const fold = document.querySelector('#placement-limits details');
  const rect = (h) => () => ({ top: 0, bottom: h, left: 0, right: 0, height: h, width: 0, x: 0, y: 0 });
  bar.getBoundingClientRect = rect(40); banner.getBoundingClientRect = rect(30); legends.getBoundingClientRect = rect(50);
  w.dispatchEvent(new w.Event('resize')); await tick();
  assert.equal(legends.style.top, '70px');
  banner.getBoundingClientRect = rect(130);
  fold.open = true;
  fold.dispatchEvent(new w.Event('toggle')); await tick();
  assert.equal(legends.style.top, '170px', 'opened: the strip sits under the opened fold');
  assert.equal(document.documentElement.style.getPropertyValue('--placement-banner-bottom'), '170px');
  banner.getBoundingClientRect = rect(30);
  fold.open = false;
  fold.dispatchEvent(new w.Event('toggle')); await tick();
  assert.equal(legends.style.top, '70px', 'closed: back under the one-line banner');
});
