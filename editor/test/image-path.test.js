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

// A166: raw HTML <img> typed inside a text paste, and items left empty by a removed image.
const RAW = [
  `<img src="${DATA}">`,
  `<IMG SRC='DATA:image/png;base64,AAAA'>`,
  '<img   src = data:image/png;base64,AAAA  alt=x >',
  '<img src="&#100;ata:image/png;base64,AAAA">',
  '<img src="&#x64;&#x61;ta:image/png;base64,AAAA">',
  '<img src="da&#9;ta:image/png;base64,AAAA">',
  '<img src="\u0001data:image/png;base64,AAAA">',
  '<img src="blob:https://e.org/1">',
  '<img src="javascript:alert(1)">',
  '<img alt=">" src="data:image/png;base64,AAAA">',
  '<img\nsrc="data:image/png;base64,AAAA">',
];
const htmlVals = (ed) => { const v = []; ed.view.state.doc.descendants((n) => { if (n.type.name === 'html_block') v.push(n.attrs.value); }); return v; };
const noBad = (ed) => {
  const out = ed.getMarkdown();
  assert.doesNotMatch(out, /base64|blob:|javascript:|&#/i, out);
  for (const v of htmlVals(ed)) assert.doesNotMatch(v, /<img/i, v);
};
for (const [i, tag] of RAW.entries()) {
  for (const [label, text] of [['block', `# T\n\n${tag}\n`], ['inline md', `**a** ${tag} b`], ['plain', `a ${tag} b`]]) {
    test(`raw HTML image ${i} (${label}) in a text paste leaves no non-path image`, () => withEd('', (ed) => {
      paste(ed, { 'text/plain': text });
      noBad(ed);
    }));
  }
}

test('raw HTML img with a path src in a Markdown paste stays as written', () => withEd('', (ed) => {
  assert.equal(paste(ed, { 'text/plain': '# T\n\n<img src="figs/a.png" alt="A">\n' }), true);
  assert.match(ed.getMarkdown(), /<img src="figs\/a\.png" alt="A">/);
}));

test('a list item that held only a removed image is removed', () => withEd('', (ed) => {
  for (const text of ['- ![x](data:image/png;base64,AAAA)\n- ok\n', `- <img src="${DATA}">\n- ok\n`]) {
    ed.view.dispatch(ed.view.state.tr.delete(0, ed.view.state.doc.content.size));
    assert.equal(paste(ed, { 'text/plain': text }), true);
    let items = 0; ed.view.state.doc.descendants((n) => { if (n.type.name === 'list_item') items++; });
    assert.equal(items, 1, text);
    assert.doesNotMatch(ed.getMarkdown(), /^-\s*$/m);
  }
}));

test('a quote that held only a removed image is removed; text after stays', () => withEd('', (ed) => {
  assert.equal(paste(ed, { 'text/plain': '> ![x](data:image/png;base64,AAAA)\n\n**kept**\n' }), true);
  let q = 0; ed.view.state.doc.descendants((n) => { if (n.type.name === 'blockquote') q++; });
  assert.equal(q, 0);
  assert.match(ed.getMarkdown(), /kept/);
}));

test('an HTML list item holding only a data image is removed', () => withEd('', (ed) => {
  assert.equal(paste(ed, { 'text/html': `<ul><li><img src="${DATA}"></li><li>ok</li></ul><blockquote><img src="${DATA}"></blockquote><p>end</p>` }), true);
  let n = 0; ed.view.state.doc.descendants((x) => { if (x.type.name === 'list_item' || x.type.name === 'blockquote') n++; });
  assert.equal(n, 1);
}));

test('an intentionally empty pasted list item without images is untouched', () => withEd('', (ed) => {
  assert.equal(paste(ed, { 'text/plain': '- a\n-\n- b\n' }), true);
  let items = 0; ed.view.state.doc.descendants((n) => { if (n.type.name === 'list_item') items++; });
  assert.equal(items, 3);
}));
