// BH-08 slice 1 (A181): the static placement page build-static.js writes shows no insert bar,
// neither in its markup nor once its app has run.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setupDom } from './dom.js';
import { buildStaticPage } from '../demo/build-static.js';

setupDom();
const source = '# Invented heading\n\nHarbour cranes lift crates at dawn. Gulls circle the masts.\n\nBakers knead rye dough in the old town.\n';
const at = (s) => ({ start: source.indexOf(s), end: source.indexOf(s) + s.length });
const side = {
  schema: 1, row: 'DE-11', list: 'N', report_sha256: createHash('sha256').update(source).digest('hex'),
  wording: { label: 'machine suggestion', limits: 'Invented limits text.' },
  items: [{ list: 'N', score: 0.4, sentence: { paragraph: 0, ...at('Gulls circle the masts.') }, other: { paragraph: 1, ...at('Bakers knead rye dough in the old town.') } }],
};
const tmp = mkdtempSync(join(tmpdir(), 'bh08-'));
writeFileSync(join(tmp, 'report.md'), source);
writeFileSync(join(tmp, 'side.json'), JSON.stringify(side));
const html = await buildStaticPage({ report: join(tmp, 'report.md'), placement: join(tmp, 'side.json') });
rmSync(tmp, { recursive: true, force: true });

test('the static page markup has no insert bar and no figure dialog', () => {
  const markup = html.replace(/<(script|style)[\s\S]*?<\/\1>/g, '');
  assert.doesNotMatch(markup, /insert-bar|figure-dialog|insert-table|name-dialog|ref-dialog|xref-status|name-target|insert-ref/);
});

test('the static page, once its app has run, shows no insert bar', async () => {
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script(?![^>]*id="demo-static")[\s\S]*?<\/script>/g, '');
  globalThis.fetch = async () => { throw new Error('no network'); };
  const { demoState } = await import('../demo/app.js');
  for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
  assert.ok(demoState.editor, 'the static page loaded');
  assert.equal(document.getElementById('insert-bar'), null);
  assert.equal(document.getElementById('figure-dialog'), null);
  assert.equal(document.querySelectorAll('#insert-table, #insert-figure, #name-target, #insert-ref, #name-dialog, #ref-dialog, #xref-status').length, 0);
});
