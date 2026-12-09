// DE-21: the strength line names the rank step's own figure (no interval computed for it) beside the
// model score's; the zone legend's order sentence only when a mark is actually drawn; the unplaced
// count's decision as a pure function (demo/order.js orderPlacement, called by demo/app.js load()).
// Invented text and sidecars only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { setupDom } from './dom.js';

setupDom();
const { renderCharacterisationLegends } = await import('../src/characterisation.js');
const order = await import('../demo/order.js');
const { parseMarkdown } = await import('docmodel');

// The record: docs/discovery/zone-flag-r313.md — main table (AUC, interval) and "Beside, deciding nothing" (rank-only AUC).
const record = readFileSync(new URL('../../docs/discovery/zone-flag-r313.md', import.meta.url), 'utf8');
const FIG = {
  engineering: { row: /\| engineering \| 0\.5700 \| 0\.5303 – 0\.6032 \|/, rank: /\| engineering \| [\d.]+ \| [\d.]+ \| 0\.5819 \|/, model: ['0.57', '0.53 to 0.60'], step: '0.58' },
  'social-science': { row: /\| social-science \| 0\.6762 \| 0\.6069 – 0\.7437 \|/, rank: /\| social-science \| [\d.]+ \| [\d.]+ \| 0\.6610 \|/, model: ['0.68', '0.61 to 0.74'], step: '0.66' },
};

test('each strength line gives the rank step\'s figure, says no interval was computed, keeps the model score', () => {
  for (const [kind, f] of Object.entries(FIG)) {
    assert.match(record, f.row, `${kind}: model-score row in the record`);
    assert.match(record, f.rank, `${kind}: rank-only AUC in the record`);
    const line = order.strengthLine(kind);
    assert.match(line, /simpler rank step/, kind);
    assert.ok(line.includes(`AUC ${f.step}`), `${kind}: rank figure`);
    assert.match(line, /no interval was computed/, kind);
    for (const s of f.model) assert.ok(line.includes(s), `${kind}: ${s}`);
    assert.match(line, /fuller/, kind);
    assert.ok(line.endsWith('A test figure only: ZP-14 found it noise on real paragraphs.'), kind);
    assert.ok(line.includes('The zones are LLM-built and agreed by two readers; no expert has judged them.'), kind);
  }
});

const source = ['# Invented heading', '', 'Harbour cranes lift crates at dawn.', '', 'Bakers knead rye dough in the old town.', ''].join('\n');
const car = {
  schema: 1, row: 'DE-12', report_sha256: 'x', report: 'engineering/invented.md',
  wording: { zone_label: 'LLM-read zone, weak', score_label: 'LLM-built scores, no person has judged them' },
  zones: ['frame', 'grounding', 'method', 'findings', 'reasoning', 'verdict', 'other'],
  zone_probe: { arm: 'D', kappas: [{ train_half: 0, kappa: 0.267 }], pass_kappa: 0.4, passed: false },
  dimensions: [], fallback_threshold_dimensions: [], paragraphs: [], sentences: [],
};
const legend = (shown) => renderCharacterisationLegends(document, car, () => {}, shown ? { orderShown: true } : undefined).outerHTML;
const view = (paragraphs) => order.orderView({ kind: 'engineering', paragraphs });
const p = (paragraph, flagged) => ({ paragraph, zone: 'frame', flagged, against: flagged ? ['method'] : [] });

test('orderPlacement: legend order sentence only when a mark is drawn; unplaced counted', () => {
  const doc = parseMarkdown(source);
  const none = renderCharacterisationLegends(document, car, () => {}).outerHTML;
  let r = order.orderPlacement(doc, view([p(0, false), p(1, false)]));
  assert.deepEqual(r, { placed: 0, unplaced: 0, orderShown: false });
  assert.equal(legend(r.orderShown), none, 'no flagged paragraph: same legend as without a sidecar');
  r = order.orderPlacement(doc, view([p(5, true), p(9, true)]));
  assert.deepEqual(r, { placed: 0, unplaced: 2, orderShown: false });
  assert.equal(legend(r.orderShown), none, 'every mark beyond the text: same legend as without a sidecar');
  r = order.orderPlacement(doc, view([p(1, true), p(9, true)]));
  assert.deepEqual(r, { placed: 1, unplaced: 1, orderShown: true });
  assert.match(legend(r.orderShown), /Order: see the margin marks and their strength line\./);
  r = order.orderPlacement(null, view([p(1, true)]));
  assert.deepEqual(r, { placed: 0, unplaced: 0, orderShown: false }, 'unparsed: nothing drawn');
  r = order.orderPlacement(doc, order.orderView(null));
  assert.deepEqual(r, { placed: 0, unplaced: 0, orderShown: false });
});
