// IN-06: the correction control stands right after the "Method" link, before the evidence sections, and the demo
// page puts the inspector first in the side column. jsdom: order only, nothing is laid out. Made-up labels and flags.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

setupDom();
const demoDir = fileURLToPath(new URL('../demo/', import.meta.url));
const dataDir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');
const genre = JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8'));

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(genre);
  if (u === '/api/samples') return json({ mode: 'report', samples: ['report.md'] });
  if (u === '/api/sample/report.md') return new Response('# Invented heading\n\nHarbour cranes lift crates at dawn.\n');
  if (u === '/api/corrections/report.md') return json([]);
  return json({ error: 'not found' }, 404);
};
const { mountInspector } = await import('../src/inspector.js');

const EVIDENCE = { from: 'context', to: 'method', count: 1, of: 1 };
const SUPPORT = { evidence: { block: 1, candidates: [{ block: 3, score: 0.4 }] }, excerptOf: () => 'a passage' };
const REGISTER = { block: 1, feature: 'sentence length' };

/** The panel after selecting (IN-10) and pointing at the second of two marks, with or without the three sections. */
function pointed({ sections, previous, onCorrect = () => {} }) {
  const dom = document.createElement('div');
  const mount = document.createElement('div');
  for (const kind of ['context', 'method']) {
    const p = dom.appendChild(document.createElement('p'));
    p.setAttribute('data-signal-kind', kind);
    p.setAttribute('data-signal-overlay', 'moves');
  }
  const mark = dom.lastElementChild;
  if (previous) mark.setAttribute('data-signal-previous', previous);
  const give = (value) => () => (sections ? value : null);
  const inspector = mountInspector(dom, mount, () => genre, give(EVIDENCE), give(SUPPORT), give(REGISTER), onCorrect);
  inspector.update({ domAtPos: () => ({ node: mark, offset: 0 }), state: { selection: { from: 1 } } });
  mark.dispatchEvent(new window.MouseEvent('mouseover', { bubbles: true }));
  const panel = mount.querySelector('.inspector');
  return { panel, mark, inspector, order: [...panel.children].map((el) => el.className || el.tagName.toLowerCase()) };
}

test('with the three sections the correction control stands after the Method link and before them', () => {
  assert.deepEqual(pointed({ sections: true }).order,
    ['dl', 'inspector-note', 'a', 'inspector-correct', 'inspector-evidence', 'inspector-support', 'inspector-register']);
});

test('without a section the correction control is the last child', () => {
  assert.deepEqual(pointed({ sections: false }).order, ['dl', 'inspector-note', 'a', 'inspector-correct']);
});

test('the "Corrected by expert" line stays between the values and the note', () => {
  const { order, panel } = pointed({ sections: true, previous: 'finding' });
  assert.deepEqual(order.slice(0, 3), ['dl', 'inspector-corrected', 'inspector-note']);
  assert.match(panel.querySelector('.inspector-corrected').textContent, /^Corrected by expert \(was /);
});

test('Save calls the correction with the pointed block and the chosen label', () => {
  const calls = [];
  const { panel, mark } = pointed({ sections: true, onCorrect: (el, label) => calls.push([el, label]) });
  panel.querySelector('.inspector-correct-select').value = 'finding';
  panel.querySelector('.inspector-correct-save').click();
  assert.equal(calls.length, 1);
  assert.equal(calls[0][0], mark);
  assert.equal(calls[0][1], 'finding');
});

test('the demo page', async (t) => {
  const { demoState } = await import('../demo/app.js');
  for (let i = 0; i < 300 && !(demoState.editor && /Loaded/.test(document.getElementById('status').textContent)); i += 1) {
    await new Promise((r) => setTimeout(r, 10));
  }
  const issuesBody = document.querySelector('#drawer-issues .drawer-body');
  await t.test('the inspector\'s mount is inside the Issues drawer, keeping the Legend popover clean (D-218)', () => {
    assert.ok(issuesBody?.querySelector('.inspector-mount'), 'inspector-mount should live inside #drawer-issues');
    assert.equal(document.querySelector('#legend-panel-popover .inspector-mount'), null, 'Legend popover must stay clean');
  });
  await t.test('the method texts stay beside the inspector mount inside Issues drawer', () => {
    assert.equal(document.querySelector('.inspector-mount')?.nextElementSibling?.className, 'method-texts');
  });
});
