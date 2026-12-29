// IN-07: the "Method" link brings the method text into view by scrolling only what must scroll, the side column
// goes back to its top on a change of selection, and demo.css gives that column a scroll of its own on the pages
// that show the legend. jsdom lays nothing out: scrollIntoView and scrollTop are stubbed or set here; the real page
// is bench/inspector-browser.js's. Synthetic LLM-built text and made-up labels only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { setupDom } from './dom.js';
import { SAMPLE, markdown, moves } from '../bench/overview-rule.js';

const w = setupDom();
const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');
const genre = JSON.parse(read('../../examples/demo/genre.json'));
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(read('../demo/index.html'))[1].replace(/<script[\s\S]*?<\/script>/g, '');

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/legend' || u === '/api/genre') return json(JSON.parse(read(`../../examples/demo/${u.slice(5)}.json`)));
  if (u === '/api/samples') return json({ mode: 'report', samples: [SAMPLE] });
  if (u === `/api/sample/${SAMPLE}`) return new Response(markdown());
  if (u === `/api/moves/${SAMPLE}`) return json(moves());
  if (u === `/api/corrections/${SAMPLE}`) return json([]);
  return json({ error: 'not found' }, 404);
};
const { inspectSignal, renderInspector, renderMethodTexts } = await import('../src/inspector.js');
const { TextSelection } = await import('@milkdown/prose/state');

/** Clicks the "Method" link of a panel for the move "finding" in a document of its own. */
function press({ target, scrolls }) {
  const page = document.implementation.createHTMLDocument('');
  const calls = [];
  if (target) {
    page.body.append(renderMethodTexts(page, genre));
    const dt = page.getElementById('method-finding');
    for (const [name, el] of [['dt', dt], ['dd', dt.nextElementSibling]]) {
      if (scrolls) el.scrollIntoView = (opts) => { calls.push([name, opts]); };
    }
  }
  const panel = renderInspector(page, inspectSignal({ 'data-signal-kind': 'finding', 'data-signal-overlay': 'moves' }, genre));
  page.body.append(panel);
  const link = [...panel.querySelectorAll('a')].find((a) => a.textContent === 'Method');
  const event = new w.MouseEvent('click', { bubbles: true, cancelable: true });
  link.dispatchEvent(event);
  return { prevented: event.defaultPrevented, calls, href: link.getAttribute('href') };
}

test('a press brings the definition and then the name into view, each only as far as it must', () => {
  const { prevented, calls } = press({ target: true, scrolls: true });
  assert.equal(prevented, true);
  assert.deepEqual(calls, [['dd', { block: 'nearest' }], ['dt', { block: 'nearest' }]]);
});

test('without the method text in the document the default is left alone', () => {
  assert.deepEqual(press({ target: false }), { prevented: false, calls: [], href: '#method-finding' });
});

test('with a target that cannot scroll into view the default is left alone', () => {
  assert.equal(w.Element.prototype.scrollIntoView, undefined, 'premise: jsdom has none');
  assert.equal(press({ target: true, scrolls: false }).prevented, false);
});

test('the link keeps its href', () => {
  assert.equal(press({ target: true, scrolls: true }).href, '#method-finding');
});

test('the demo page\'s side column', async (t) => {
  const { demoState } = await import('../demo/app.js');
  for (let i = 0; i < 300 && !(demoState.editor && document.querySelector('.issues-mount > .issues')); i += 1) await new Promise((r) => setTimeout(r, 10));
  const { view } = demoState.editor;
  const aside = document.querySelector('aside.legend');
  const start = (index) => {
    let pos = 1;
    for (let i = 0; i < index; i += 1) pos += view.state.doc.child(i).nodeSize;
    return pos;
  };
  const select = (index) => view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, start(index))));

  await t.test('a selection moved to another block sets it back to its top', () => {
    select(10);
    aside.scrollTop = 120;
    assert.equal(aside.scrollTop, 120, 'premise: the test can set it');
    select(30);
    assert.equal(aside.scrollTop, 0);
  });
  await t.test('a transaction that changes no selection leaves it', () => {
    select(10);
    aside.scrollTop = 120;
    view.dispatch(view.state.tr.setMeta('test:nothing', true));
    assert.equal(aside.scrollTop, 120);
    // A change of the document behind the selection.
    const { selection } = view.state;
    view.dispatch(view.state.tr.insertText('x', start(20)));
    assert.ok(view.state.selection.eq(selection), 'premise: the selection has not changed');
    assert.equal(aside.scrollTop, 120);
  });
  await t.test('pointing alone leaves it', () => {
    const granSelect = /** @type {HTMLSelectElement} */ (document.getElementById('granularity-select'));
    granSelect.value = 'paragraph';
    granSelect.dispatchEvent(new w.Event('change', { bubbles: true }));
    select(10);
    aside.scrollTop = 120;
    const block = view.dom.children[21];
    const mark = block.matches('[data-signal-kind]') ? block : block.querySelector('[data-signal-kind]');
    mark.dispatchEvent(new w.MouseEvent('mouseover', { bubbles: true }));
    assert.equal(document.querySelector('.inspector dd[data-field="value"]').textContent, 'Context', 'premise: the panel follows the mouse');
    assert.equal(aside.scrollTop, 120);
  });
});

test('demo.css gives the side column one rule for a scroll of its own, not on a placement page', () => {
  const css = read('../demo/demo.css').replace(/\/\*[\s\S]*?\*\//g, '');
  const own = [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map((m) => [m[1].trim(), m[2].trim()])
    .filter(([selector]) => selector.includes('.legend:not('));
  assert.equal(own.length, 1);
  assert.equal(own[0][0], '.legend:not(.placement-side)');
  assert.match(own[0][1], /(^|;)\s*overflow-y:\s*auto\s*(;|$)/);
  assert.match(own[0][1], /(^|;)\s*max-height:\s*[^;]+/);
});

test('the rules of a placement page\'s side column are byte for byte as they were', () => {
  const placement = read('../demo/demo.css').split('\n').filter((line) => line.includes('.legend.placement-side'));
  assert.equal(placement.length, 3);
  assert.equal(createHash('sha256').update(placement.join('\n')).digest('hex'), 'b708c1d45e4afb731540beaf809c9108f6250b74038e7dcd85330ad3da46d58b');
});
