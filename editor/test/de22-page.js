// DE-22 helper: build a static demo page with an order sidecar (invented text only) and load app.js on it.
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { setupDom } from './dom.js';

export const TEST_WORDS = 'Test only: on real text this mark was not shown to point at paragraphs a reader would move (ZP-14).';

/** @param {{ orderTest?: boolean }} opts */
export async function loadOrderPage(opts) {
  const w = setupDom();
  const noRect = { top: 0, bottom: 0, left: 0, right: 0, height: 0, width: 0, x: 0, y: 0 };
  w.Range.prototype.getClientRects = () => [];
  w.Range.prototype.getBoundingClientRect = () => noRect;
  w.scrollTo = () => {}; globalThis.scrollTo = w.scrollTo;
  const source = ['# Invented heading', '', 'Harbour cranes lift crates at dawn over the quay.', '',
    'Bakers knead rye dough in the old town.', '', 'Lanterns glow along the canal at night.', ''].join('\n');
  const at = (s) => ({ start: source.indexOf(s), end: source.indexOf(s) + s.length });
  const sha = createHash('sha256').update(source).digest('hex');
  const side = { schema: 1, row: 'DE-10', list: 'N', report_sha256: sha,
    wording: { label: 'machine suggestion', limits: 'Invented.' },
    items: [{ list: 'N', score: 0.9, sentence: { paragraph: 2, ...at('Lanterns glow along the canal at night.') }, other: { paragraph: 1, ...at('Bakers knead rye dough in the old town.') } }] };
  const ZONES = ['frame', 'grounding', 'method', 'findings', 'reasoning', 'verdict', 'other'];
  const car = { schema: 1, row: 'DE-12', report_sha256: sha,
    wording: { zone_label: 'LLM-read zone, weak', score_label: 'LLM-built scores, no person has judged them' },
    zones: ZONES, zone_probe: { arm: 'D', kappas: [{ train_half: 0, kappa: 0.267 }], pass_kappa: 0.4, passed: false },
    dimensions: [], fallback_threshold_dimensions: [], paragraphs: [{ ...at('Harbour cranes lift crates at dawn over the quay.'), zone: 'findings', source: 'agreed' }], sentences: [] };
  const ord = { schema: 1, kind: 'engineering', report_sha256: sha,
    paragraphs: [{ paragraph: 1, zone: 'frame', flagged: true, against: ['method'] }, { paragraph: 2, zone: 'method', flagged: false, against: [] }] };
  const tmp = mkdtempSync(join(tmpdir(), 'de22-'));
  for (const [f, v] of [['report.md', source], ['side.json', JSON.stringify(side)], ['car.json', JSON.stringify(car)], ['report.order.json', JSON.stringify(ord)]]) writeFileSync(join(tmp, f), v);
  const { buildStaticPage } = await import('../demo/build-static.js');
  const html = await buildStaticPage({ report: join(tmp, 'report.md'), placement: join(tmp, 'side.json'), characterisation: join(tmp, 'car.json'),
    [opts.orderTest ? 'orderTest' : 'order']: join(tmp, 'report.order.json') });
  rmSync(tmp, { recursive: true, force: true });
  globalThis.fetch = async () => { throw new Error('no network'); };
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script(?![^>]*id="demo-static")[\s\S]*?<\/script>/g, '');
  const { demoState } = await import('../demo/app.js');
  for (let i = 0; i < 300 && !(demoState.editor && document.querySelector('.char-legends')); i += 1) await new Promise((r) => setTimeout(r, 10));
  await new Promise((r) => setTimeout(r, 20));
  return { html };
}
