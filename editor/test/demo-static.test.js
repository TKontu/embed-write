// DE-11 (reach and banner): `node editor/demo/build-static.js --report R --placement P --out FILE`
// writes one self-contained HTML page of the placement demo: the editor bundle, the report and the
// sidecar inlined, no request to any other address, no Save control and no write path. Above the text
// one line only; the old limits text is folded, word for word, behind "How good are these?".
// Synthetic, invented text and a synthetic sidecar only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { setupDom } from './dom.js';
import { BANNER_LINE, BANNER_MORE, buildStaticPage } from '../demo/build-static.js';

const w = setupDom();
const source = [
  '# Invented heading',
  '',
  'Harbour cranes lift crates at dawn over the quay. Gulls circle the masts while ropes creak.',
  '',
  'Bakers knead rye dough in the old town. Ovens warm the street long before sunrise.',
  '',
].join('\n');
const at = (s) => ({ start: source.indexOf(s), end: source.indexOf(s) + s.length });
const LIMITS = 'Each machine suggestion is computed from sentence vectors; no person has judged them, and many will be wrong. Invented figures.';
const side = {
  schema: 1, row: 'DE-11', list: 'N', report_sha256: createHash('sha256').update(source).digest('hex'),
  wording: { label: 'machine suggestion', limits: LIMITS },
  items: [
    { list: 'N', score: 0.41, sentence: { paragraph: 0, ...at('Gulls circle the masts while ropes creak.') }, other: { paragraph: 1, ...at('Bakers knead rye dough in the old town.') } },
  ],
};
const tmp = mkdtempSync(join(tmpdir(), 'de11-'));
const reportFile = join(tmp, 'report.md');
const placementFile = join(tmp, 'report.placement.json');
writeFileSync(reportFile, source);
writeFileSync(placementFile, JSON.stringify(side));
const html = await buildStaticPage({ report: reportFile, placement: placementFile });

test('the built file loads nothing from any address: every src and href is inline or data:', () => {
  const refs = [...html.matchAll(/\b(?:src|href)\s*=\s*["']([^"']*)["']/g)].map((m) => m[1]);
  assert.deepEqual(refs.filter((r) => !r.startsWith('data:') && !r.startsWith('#')), []);
  const map = JSON.parse(/<script type="importmap">([\s\S]*?)<\/script>/.exec(html)[1]);
  const targets = Object.values(map.imports);
  assert.ok(targets.length > 20, 'the editor bundle is inlined');
  assert.deepEqual(targets.filter((t) => !t.startsWith('data:text/javascript')), []);
  assert.doesNotMatch(html, /<link[^>]+stylesheet/);
  assert.match(html, /<link rel="icon" href="data:,">/, 'not even a favicon request');
});

test('the built file has no Save control and no write path', () => {
  assert.doesNotMatch(html, /id="save-btn"/);
  assert.doesNotMatch(html, />Save</);
  assert.doesNotMatch(html, /<form[^>]+method/i);
});

test('the report and the sidecar are inlined as given', () => {
  const data = JSON.parse(/<script type="application\/json" id="demo-static">([\s\S]*?)<\/script>/.exec(html)[1]);
  assert.equal(data.report, source);
  assert.deepEqual(JSON.parse(data.placement), side);
});

test('a sidecar built for another text is refused: exit 2, nothing written', () => {
  const other = join(tmp, 'other.json');
  writeFileSync(other, JSON.stringify({ ...side, report_sha256: 'b'.repeat(64) }));
  const out = join(tmp, 'out.html');
  const r = spawnSync(process.execPath, [fileURLToPath(new URL('../demo/build-static.js', import.meta.url)),
    '--report', reportFile, '--placement', other, '--out', out], { encoding: 'utf8' });
  assert.equal(r.status, 2);
  assert.throws(() => readFileSync(out));
});

// The page itself, in jsdom: the built markup and data, fetch and XHR stubbed to fail.
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1]
  .replace(/<script(?![^>]*id="demo-static")[\s\S]*?<\/script>/g, '');
const requests = [];
globalThis.fetch = async (url) => { requests.push(String(url)); throw new Error('no network'); };
w.XMLHttpRequest.prototype.open = function open(_m, url) { requests.push(String(url)); throw new Error('no network'); };
globalThis.XMLHttpRequest = w.XMLHttpRequest;
const { demoState } = await import('../demo/app.js');
for (let i = 0; i < 300 && !(demoState.editor && document.querySelector('.placement-mark')); i += 1) {
  await new Promise((r) => setTimeout(r, 10));
}
rmSync(tmp, { recursive: true, force: true });

test('the static page loads the report and its suggestion with no request at all', () => {
  assert.ok(demoState.editor, 'the editor opened');
  assert.equal(demoState.editor.getMarkdown(), source);
  assert.equal(document.querySelectorAll('#editor .placement-mark').length, 1);
  assert.deepEqual(requests, []);
});

test('the static page has no Save button and refuses any write', async () => {
  assert.equal(document.getElementById('save-btn'), null);
  const { pageRequest } = await import('../demo/app.js');
  await assert.rejects(pageRequest('/api/sample/report.md', { method: 'PUT', body: 'x' }));
  await assert.rejects(pageRequest('/api/sample/report.md', { method: 'POST', body: 'x' }));
  assert.deepEqual(requests, []);
});

test('above the text one line only; the old limits text is folded behind "How good are these?"', () => {
  assert.equal(BANNER_LINE, 'Machine suggestions from sentence vectors; no person has judged them; many will be wrong.');
  assert.equal(BANNER_MORE, 'How good are these?');
  const banner = document.getElementById('placement-limits');
  assert.ok(banner && !banner.hidden);
  assert.equal(banner.querySelector('.placement-banner-line').textContent, BANNER_LINE);
  const fold = banner.querySelector('details');
  assert.ok(fold, 'a details control');
  assert.equal(fold.open, false, 'closed by default');
  const summary = fold.querySelector('summary');
  assert.equal(summary.textContent, BANNER_MORE);
  assert.equal(fold.querySelector('.placement-banner-more').textContent, LIMITS, 'the old text, exactly');
  assert.equal(banner.textContent, BANNER_LINE + BANNER_MORE + LIMITS, 'nothing else');
});

test('DE-19: --order inlines the order sidecar; one built for another text is refused', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'de19-'));
  const rep = join(dir, 'report.md'), plc = join(dir, 'report.placement.json'), orderFile = join(dir, 'report.order.json');
  writeFileSync(rep, source);
  writeFileSync(plc, JSON.stringify(side));
  const body = { schema: 1, kind: 'engineering', report_sha256: side.report_sha256,
    paragraphs: [{ paragraph: 1, zone: 'frame', flagged: true, against: ['method'] }] };
  writeFileSync(orderFile, JSON.stringify(body));
  const page = await buildStaticPage({ report: rep, placement: plc, order: orderFile });
  const data = JSON.parse(/<script type="application\/json" id="demo-static">([\s\S]*?)<\/script>/.exec(page)[1].replace(/\\u003c/g, '<'));
  assert.deepEqual(JSON.parse(data.order), body);
  writeFileSync(orderFile, JSON.stringify({ ...body, report_sha256: '0'.repeat(64) }));
  await assert.rejects(buildStaticPage({ report: rep, placement: plc, order: orderFile }), /different text/);
  rmSync(dir, { recursive: true, force: true });
});
