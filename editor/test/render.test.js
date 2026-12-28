// @ts-check
// D-211 M1a: editor/src/render.js DOM rendering for html_inline and strike (zero inline styles I3, zero innerHTML XSS).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { views, clipboardSerializer } = await import('../src/render.js');
const { schema } = await import('docmodel');

test('render.js views: strike renders <del> with zero inline styles', () => {
  const { markViews, markNames } = views(document);
  assert.ok(markNames.includes('strike'), 'strike registered in markNames');
  const entry = markViews.find(([name]) => name === 'strike');
  assert.ok(entry, 'strike markView present');
  const view = entry[1](schema.marks.strike.create());
  assert.equal(view.dom.tagName, 'DEL');
  assert.equal(view.contentDOM, view.dom);
  assert.equal(view.dom.getAttribute('style'), null, 'I3: zero inline styles');
});

test('render.js views: html_inline renders <br> leaf for <br> variants and safe <span> text for <sup>/<sub>', () => {
  const { nodeViews, nodeNames } = views(document);
  assert.ok(nodeNames.includes('html_inline'), 'html_inline registered in nodeNames');
  const entry = nodeViews.find(([name]) => name === 'html_inline');
  assert.ok(entry, 'html_inline nodeView present');

  for (const br of ['<br>', '<br/>', '<br />', '<BR />']) {
    const view = entry[1](schema.nodes.html_inline.create({ value: br }));
    assert.equal(view.dom.tagName, 'BR', br);
    assert.equal(view.dom.getAttribute('data-type'), 'html_inline');
    assert.equal(view.dom.textContent, '', '<br> leaf has no textContent');
    assert.equal(view.dom.getAttribute('style'), null, 'I3: zero inline styles');
    assert.equal(view.contentDOM, undefined);
  }

  for (const tag of ['<sup>', '</sup>', '<sub>', '</sub>']) {
    const view = entry[1](schema.nodes.html_inline.create({ value: tag }));
    assert.equal(view.dom.tagName, 'SPAN', tag);
    assert.equal(view.dom.getAttribute('data-type'), 'html_inline');
    assert.equal(view.dom.textContent, tag);
    assert.equal(view.dom.childElementCount, 0, 'rendered as text, never innerHTML');
    assert.equal(view.dom.getAttribute('style'), null, 'I3: zero inline styles');
  }

  // Defense-in-depth XSS check: even a malicious value injected into schema node renders as plain text, zero child elements.
  const xss = entry[1](schema.nodes.html_inline.create({ value: '<img src=x onerror=alert(1)>' }));
  assert.equal(xss.dom.tagName, 'SPAN');
  assert.equal(xss.dom.childElementCount, 0, 'no HTML parsed via innerHTML');
  assert.equal(xss.dom.textContent, '<img src=x onerror=alert(1)>');
});

test('render.js clipboardSerializer: serializes strike and html_inline safely', () => {
  const ser = clipboardSerializer(schema);
  const p = schema.nodes.paragraph.create(null, [
    schema.text('del', [schema.marks.strike.create()]),
    schema.nodes.html_inline.create({ value: '<br />' }),
    schema.nodes.html_inline.create({ value: '<sup>' }),
    schema.text('1'),
    schema.nodes.html_inline.create({ value: '</sup>' }),
  ]);
  const frag = ser.serializeFragment(p.content, { document });
  const wrap = document.createElement('div');
  wrap.appendChild(frag);
  assert.equal(wrap.querySelector('del')?.textContent, 'del');
  const br = wrap.querySelector('br[data-type="html_inline"]');
  assert.ok(br, '<br> serialized');
  assert.equal(br.textContent, '');
  const spans = [...wrap.querySelectorAll('span[data-type="html_inline"]')];
  assert.deepEqual(spans.map((s) => s.textContent), ['<sup>', '</sup>']);
  assert.ok(spans.every((s) => s.childElementCount === 0 && s.getAttribute('style') === null));
});
