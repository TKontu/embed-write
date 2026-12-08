// DE-16 (1): with `?noscroll=1` in the page's address the static placement page makes no load-time scroll
// (it opens at its top, so a plain CLI capture paints the first screen); without the switch the scroll is
// made as before (demo-characterisation.test.js). Synthetic, invented text and sidecars only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { setupDom } from './dom.js';

const w = setupDom({ url: 'http://127.0.0.1/p/demo-invented?noscroll=1' });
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

test('with ?noscroll=1 the page loads at its top: no load-time scroll', () => {
  assert.equal(location.search, '?noscroll=1');
  assert.ok(demoState.editor && document.querySelector('.char-legends'), 'the page loaded with its legends');
  assert.equal(document.querySelectorAll('#editor .zone-band').length, 2, 'bands drawn as without the switch');
  assert.deepEqual(scrolls, [], 'window.scrollTo not called');
});
