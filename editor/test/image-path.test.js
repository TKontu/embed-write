// BH-05: images enter only as a Markdown reference by path, never as base64 / data: URLs.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { createEditor } = await import('../src/index.js');
const { Slice } = await import('@milkdown/prose/model');

const mount = () => document.body.appendChild(document.createElement('div'));
const B64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';
const DATA = `data:image/png;base64,${B64}`;
const file = (name, type, path) => Object.assign({ name, type, size: 3 }, path ? { path } : {});
function paste(ed, data, files = []) {
  const ev = { clipboardData: { getData: (t) => data[t] ?? '', types: Object.keys(data), files }, preventDefault() {} };
  return ed.view.someProp('handlePaste', (f) => f(ed.view, /** @type {any} */ (ev), Slice.empty)) ?? false;
}
function drop(ed, files) {
  const ev = { dataTransfer: { files, getData: () => '', types: ['Files'] }, clientX: 0, clientY: 0, preventDefault() {} };
  return ed.view.someProp('handleDrop', (f) => f(ed.view, /** @type {any} */ (ev), Slice.empty, false)) ?? false;
}
async function withEd(md, fn) {
  const ed = await createEditor({ root: mount(), markdown: md });
  try { return await fn(ed); } finally { await ed.destroy(); }
}
const noData = (out) => { assert.doesNotMatch(out, /base64/); assert.doesNotMatch(out, /data:image/); };
const srcs = (ed) => { const s = []; ed.view.state.doc.descendants((n) => { if (n.type.name === 'image') s.push(n.attrs.src); }); return s; };

test('HTML paste with a data: image keeps the text and drops the image (nothing replaces it)', () => withEd('', (ed) => {
  assert.equal(paste(ed, { 'text/html': `<p>Before <img src="${DATA}" alt="dot"> after</p>` }), true);
  const out = ed.getMarkdown();
  noData(out);
  assert.deepEqual(srcs(ed), []);
  assert.match(out, /Before\s+after/);
}));

test('HTML paste with a path image yields ![A](figures/a.png)', () => withEd('', (ed) => {
  assert.equal(paste(ed, { 'text/html': '<p>See <img src="figures/a.png" alt="A"></p>' }), true);
  assert.match(ed.getMarkdown(), /!\[A\]\(figures\/a\.png\)/);
}));

test('pasted image File with a path inserts ![name](path)', () => withEd('', (ed) => {
  assert.equal(paste(ed, {}, [file('a.png', 'image/png', 'figures/a.png')]), true);
  const out = ed.getMarkdown();
  noData(out);
  assert.match(out, /!\[a\.png\]\(figures\/a\.png\)/);
}));

test('pasted image File without a path inserts nothing; document unchanged', () => withEd('Text.\n', (ed) => {
  const before = ed.view.state.doc;
  assert.equal(paste(ed, {}, [file('a.png', 'image/png')]), true);
  assert.ok(ed.view.state.doc.eq(before));
  assert.equal(ed.getMarkdown(), 'Text.\n');
}));

test('dropped image File with a path inserts ![name](path); without a path nothing', () => withEd('', (ed) => {
  assert.equal(drop(ed, [file('b.png', 'image/png', '/tmp/x/b.png')]), true);
  const out = ed.getMarkdown();
  noData(out);
  assert.match(out, /!\[b\.png\]\(\/tmp\/x\/b\.png\)/);
  const before = ed.view.state.doc;
  assert.equal(drop(ed, [file('c.png', 'image/png')]), true);
  assert.ok(ed.view.state.doc.eq(before));
}));

test('a file already holding a data-URI image round-trips byte-identical when unedited', () => {
  const md = `Intro ![dot](${DATA}) end.\n`;
  return withEd(md, (ed) => assert.equal(ed.getMarkdown(), md));
});

const { isPathSrc } = await import('../src/paste.js');

test('Markdown-looking text/plain with an inline data: image inserts no image', () => withEd('', (ed) => {
  assert.equal(paste(ed, { 'text/plain': '![x](data:image/png;base64,AAAA)' }), true);
  assert.deepEqual(srcs(ed), []);
  assert.doesNotMatch(ed.getMarkdown(), /data:/);
}));

test('Markdown-looking text/plain with a path image keeps the image', () => withEd('', (ed) => {
  assert.equal(paste(ed, { 'text/plain': '![x](figs/a.png)' }), true);
  assert.deepEqual(srcs(ed), ['figs/a.png']);
  assert.match(ed.getMarkdown(), /figs\/a\.png/);
}));

test('text around a dropped data: image in Markdown text/plain survives', () => withEd('', (ed) => {
  assert.equal(paste(ed, { 'text/plain': '# T\n\nbefore ![x](data:image/png;base64,AAAA) after' }), true);
  const out = ed.getMarkdown();
  assert.doesNotMatch(out, /data:/);
  assert.match(out, /before/);
  assert.match(out, /after/);
}));

test('isPathSrc rejects tab-split and control-prefixed schemes, accepts paths', () => {
  assert.equal(isPathSrc('da\tta:image/png;base64,AAAA'), false);
  assert.equal(isPathSrc('\u0001data:image/png;base64,AAAA'), false);
  assert.equal(isPathSrc('java\nscript:alert(1)'), false);
  assert.equal(isPathSrc('\u0001\u0002'), false);
  for (const ok of ['figs/a.png', '/abs/a.png', 'https://e.org/a.png']) assert.equal(isPathSrc(ok), true);
});
