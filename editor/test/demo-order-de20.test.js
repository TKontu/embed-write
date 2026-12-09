// DE-20: the order mark's honesty and data path. The zone legend stops saying "No claim about order"
// when order marks are drawn; the order sidecar is tied to the report text (build-static and the
// report-mode server refuse one without the report's sha); a mark beyond the text is counted in the
// panel, not dropped silently; the DE-12 -> builder adapter. Invented text and sidecars only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { setupDom } from './dom.js';

setupDom();
const { renderCharacterisationLegends } = await import('../src/characterisation.js');
const order = await import('../demo/order.js');
const { parseMarkdown } = await import('docmodel');

const source = ['# Invented heading', '', 'Harbour cranes lift crates at dawn.', '', 'Bakers knead rye dough in the old town.', ''].join('\n');
const sha = createHash('sha256').update(source).digest('hex');
const at = (s) => ({ start: source.indexOf(s), end: source.indexOf(s) + s.length });
const ZONES = ['frame', 'grounding', 'method', 'findings', 'reasoning', 'verdict', 'other'];
const DIMS = ['general_particular', 'attribution_frame', 'prescriptive_descriptive', 'hedged_asserted'];
const car = {
  schema: 1, row: 'DE-12', report_sha256: sha, report: 'engineering/invented.md',
  wording: { zone_label: 'LLM-read zone, weak', score_label: 'LLM-built scores, no person has judged them' },
  zones: ZONES,
  zone_probe: { arm: 'D', kappas: [{ train_half: 0, kappa: 0.267 }, { train_half: 1, kappa: 0.248 }], pass_kappa: 0.4, passed: false },
  dimensions: DIMS.map((key) => ({ key, name: key, threshold: 0.5, threshold_source: 'fallback' })),
  fallback_threshold_dimensions: DIMS,
  paragraphs: [{ ...at('Harbour cranes lift crates at dawn.'), zone: 'findings', source: 'agreed' }],
  sentences: [],
};
const zoneSource = (el) => el.querySelector('.char-legend-zones .char-source').textContent;

test('legend: "No claim about order" stays without order marks, is replaced when they are drawn', () => {
  const plain = renderCharacterisationLegends(document, car, () => {});
  assert.match(zoneSource(plain), /No claim about order or structure\.$/);
  const same = renderCharacterisationLegends(document, car, () => {}, {});
  assert.equal(same.outerHTML, plain.outerHTML, 'absent option: byte-identical');
  const withOrder = renderCharacterisationLegends(document, car, () => {}, { orderShown: true });
  assert.doesNotMatch(zoneSource(withOrder), /No claim about order/);
  assert.match(zoneSource(withOrder), /Order: see the margin marks and their strength line\.$/);
  assert.equal(zoneSource(withOrder).replace('Order: see the margin marks and their strength line.', ''), zoneSource(plain).replace('No claim about order or structure.', ''));
});

test('panel: marks beyond the text are counted in one plain line; none when all are placed', () => {
  const doc = parseMarkdown(source);
  const marks = [{ paragraph: 1, zone: 'method', against: ['findings'] }, { paragraph: 2, zone: 'frame', against: ['method'] },
    { paragraph: 9, zone: 'frame', against: ['verdict'] }];
  assert.equal(order.unplacedMarks(doc, marks), 2);
  assert.equal(order.unplacedMarks(doc, marks.slice(0, 1)), 0);
  const view = order.orderView({ kind: 'engineering', paragraphs: [] });
  const panel = document.createElement('div');
  order.renderOrderPanel(panel, view, 2);
  const lines = [...panel.querySelectorAll('p')].map((p) => p.textContent);
  assert.deepEqual(lines, [order.ORDER_TEST_WORDS, view.line, '2 order marks could not be placed in the text as shown.']);
  order.renderOrderPanel(panel, view, 1);
  assert.equal(panel.querySelectorAll('p')[2].textContent, '1 order mark could not be placed in the text as shown.');
  order.renderOrderPanel(panel, view, 0);
  assert.equal(panel.querySelectorAll('p').length, 2, 'DE-22: the test-only words and the strength line');
  order.renderOrderPanel(panel, view);
  assert.equal(panel.querySelectorAll('p').length, 2, 'DE-22: the test-only words and the strength line');
});

const placement = { schema: 1, row: 'DE-10', list: 'N', report_sha256: sha,
  wording: { label: 'machine suggestion', limits: 'Each machine suggestion is computed; no person has judged them.' },
  items: [{ list: 'N', score: 0.9, sentence: { paragraph: 1, ...at('Bakers knead rye dough in the old town.') }, other: { paragraph: 0, ...at('Harbour cranes lift crates at dawn.') } }] };
const body = { schema: 1, kind: 'engineering', paragraphs: [{ paragraph: 1, zone: 'frame', flagged: true, against: ['method'] }] };

function reportDir(orderBody) {
  const dir = mkdtempSync(join(tmpdir(), 'de20-'));
  writeFileSync(join(dir, 'report.md'), source);
  writeFileSync(join(dir, 'report.placement.json'), JSON.stringify(placement));
  if (orderBody) writeFileSync(join(dir, 'report.order.json'), JSON.stringify(orderBody));
  return dir;
}

test('build-static --order refuses an order sidecar without the report sha, or with another (exit 2)', async () => {
  const { buildStaticPage } = await import('../demo/build-static.js');
  for (const bad of [body, { ...body, report_sha256: '0'.repeat(64) }]) {
    const dir = reportDir(bad);
    try {
      await assert.rejects(buildStaticPage({ report: join(dir, 'report.md'), placement: join(dir, 'report.placement.json'), order: join(dir, 'report.order.json') }),
        (err) => /different text/.test(err.message) && err.exitCode === 2);
    } finally { rmSync(dir, { recursive: true, force: true }); }
  }
});

test('report-mode /api/order/ answers 409 without the report sha or with another; 200 with it', async () => {
  const { startServer } = await import('../demo/server.js');
  for (const [b, status] of [[body, 409], [{ ...body, report_sha256: '0'.repeat(64) }, 409], [{ ...body, report_sha256: sha }, 200]]) {
    const dir = reportDir(b);
    const run = await startServer({ report: join(dir, 'report.md'), port: 0 });
    try {
      const res = await fetch(new URL('api/order/report.md', run.url));
      assert.equal(res.status, status, JSON.stringify(b));
      if (status === 409) assert.match((await res.json()).error, /order file was built for a different text/);
    } finally { await run.close(); rmSync(dir, { recursive: true, force: true }); }
  }
});

test('adapter: agreed zones only, grouped by heading-bounded section, with counts', async () => {
  const { adaptCharacterisation } = await import('../demo/order-adapt.js');
  const md = ['# One', '', 'Invented frame of the quay.', '', 'Invented findings on crates.', '', '- an invented list item', '',
    '## Two', '', 'Invented verdict on gulls.', '', 'Invented probe guess on rye.', '', 'Invented reasoning about ovens.', ''].join('\n');
  const span = (s) => ({ start: md.indexOf(s), end: md.indexOf(s) + s.length });
  const side = { ...car, report_sha256: 'b'.repeat(64), paragraphs: [
    { ...span('Invented frame of the quay.'), zone: 'frame', source: 'agreed' },
    { ...span('Invented findings on crates.'), zone: 'findings', source: 'agreed' },
    { ...span('an invented list item'), zone: 'method', source: 'agreed' },
    { ...span('Invented verdict on gulls.'), zone: 'verdict', source: 'agreed' },
    { ...span('Invented probe guess on rye.'), zone: 'grounding', source: 'probe' },
    { ...span('Invented reasoning about ovens.'), zone: 'reasoning', source: 'agreed' }] };
  const { input, counts } = adaptCharacterisation(md, side);
  assert.deepEqual(input, { kind: 'engineering', report_sha256: 'b'.repeat(64), sections: [
    [{ paragraph: 0, zone: 'frame' }, { paragraph: 1, zone: 'findings' }],
    [{ paragraph: 2, zone: 'verdict' }, { paragraph: 4, zone: 'reasoning' }]] });
  assert.deepEqual(counts, { agreed: 5, placed: 4, not_placeable: { 'not a top-level paragraph': 1 }, sections: 2 });
});
