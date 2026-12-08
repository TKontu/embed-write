// BH-05 (A167): image paths relative to the document folder (createEditor docDir); malformed raw
// <img> data URIs in text pastes.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { createEditor } = await import('../src/index.js');
const { relativeImagePath } = await import('../src/paste.js');
const { Slice } = await import('@milkdown/prose/model');

const mount = () => document.body.appendChild(document.createElement('div'));
const B64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';
const DATA = `data:image/png;base64,${B64}`;
function paste(ed, data, files = []) {
  const ev = { clipboardData: { getData: (t) => data[t] ?? '', types: Object.keys(data), files }, preventDefault() {} };
  return ed.view.someProp('handlePaste', (f) => f(ed.view, /** @type {any} */ (ev), Slice.empty)) ?? false;
}
function drop(ed, files) {
  const ev = { dataTransfer: { files, getData: () => '', types: ['Files'] }, clientX: 0, clientY: 0, preventDefault() {} };
  return ed.view.someProp('handleDrop', (f) => f(ed.view, /** @type {any} */ (ev), Slice.empty, false)) ?? false;
}
async function withEd(md, fn, opts = {}) {
  const ed = await createEditor({ root: mount(), markdown: md, ...opts });
  try { return await fn(ed); } finally { await ed.destroy(); }
}
const srcs = (ed) => { const s = []; ed.view.state.doc.descendants((n) => { if (n.type.name === 'image') s.push(n.attrs.src); }); return s; };
const noData = (out) => { assert.doesNotMatch(out, /base64/); assert.doesNotMatch(out, /data:/); };

// (1) pure helper
test('relativeImagePath: inside docDir → relative, forward slashes', () => {
  assert.equal(relativeImagePath('/home/u/doc/figs/a.png', '/home/u/doc'), 'figs/a.png');
  assert.equal(relativeImagePath('/home/u/doc/a.png', '/home/u/doc/'), 'a.png');
});
test('relativeImagePath: beside docDir (sibling folder) → ../', () => {
  assert.equal(relativeImagePath('/home/u/img/a.png', '/home/u/doc'), '../img/a.png');
});
test('relativeImagePath: far outside docDir stays absolute', () => {
  assert.equal(relativeImagePath('/etc/x/a.png', '/home/u/doc'), '/etc/x/a.png');
});
test('relativeImagePath: file:// URL decoded and made relative; spaces percent-encoded', () => {
  assert.equal(relativeImagePath('file:///home/u/doc/my%20figs/a%20b.png', '/home/u/doc'), 'my%20figs/a%20b.png');
  assert.equal(relativeImagePath('/home/u/doc/my figs/a.png', '/home/u/doc'), 'my%20figs/a.png');
});
test('relativeImagePath: http(s) and relative paths stay as written', () => {
  assert.equal(relativeImagePath('https://x.org/a.png', '/home/u/doc'), 'https://x.org/a.png');
  assert.equal(relativeImagePath('http://x.org/a.png', '/home/u/doc'), 'http://x.org/a.png');
  assert.equal(relativeImagePath('figs/a.png', '/home/u/doc'), 'figs/a.png');
  assert.equal(relativeImagePath('../a.png', '/home/u/doc'), '../a.png');
});
test('relativeImagePath: no docDir → unchanged', () => {
  assert.equal(relativeImagePath('/home/u/doc/a.png', undefined), '/home/u/doc/a.png');
  assert.equal(relativeImagePath('file:///home/u/doc/a.png', null), 'file:///home/u/doc/a.png');
});
test('relativeImagePath: Windows drive paths and file:///C:/ rejected (unchanged)', () => {
  assert.equal(relativeImagePath('C:\\docs\\a.png', 'C:\\docs'), 'C:\\docs\\a.png');
  assert.equal(relativeImagePath('C:/docs/a.png', '/home/u/doc'), 'C:/docs/a.png');
  assert.equal(relativeImagePath('file:///C:/docs/a.png', 'C:/docs'), 'file:///C:/docs/a.png');
});
test('relativeImagePath: dot segments are resolved before comparison', () => {
  assert.equal(relativeImagePath('/home/u/doc/x/../figs/a.png', '/home/u/doc'), 'figs/a.png');
});

// (1) wired through createEditor
const DIR = '/home/u/doc';
test('HTML paste: absolute and file:// img src become relative to docDir', () => withEd('', (ed) => {
  assert.equal(paste(ed, { 'text/html': '<p>A <img src="/home/u/doc/figs/a.png"> B <img src="file:///home/u/img/b.png"> C <img src="https://x.org/c.png"></p>' }), true);
  assert.deepEqual(srcs(ed), ['figs/a.png', '../img/b.png', 'https://x.org/c.png']);
}, { docDir: DIR }));
test('Markdown text paste: absolute image path becomes relative to docDir', () => withEd('', (ed) => {
  assert.equal(paste(ed, { 'text/plain': '# T\n\n![a](/home/u/doc/figs/a.png)\n' }), true);
  assert.deepEqual(srcs(ed), ['figs/a.png']);
}, { docDir: DIR }));
test('pasted and dropped Files with a path become relative to docDir', () => withEd('', (ed) => {
  assert.equal(paste(ed, {}, [{ name: 'a.png', type: 'image/png', path: '/home/u/doc/figs/a.png' }]), true);
  assert.equal(drop(ed, [{ name: 'b.png', type: 'image/png', path: '/home/u/doc/b.png' }]), true);
  assert.deepEqual(srcs(ed).sort(), ['b.png', 'figs/a.png']);
  assert.match(ed.getMarkdown(), /!\[a\.png\]\(figs\/a\.png\)/);
}, { docDir: DIR }));
test('without docDir, absolute paths are kept as before', () => withEd('', (ed) => {
  assert.equal(paste(ed, { 'text/html': '<p><img src="/home/u/doc/figs/a.png"></p>' }), true);
  assert.deepEqual(srcs(ed), ['/home/u/doc/figs/a.png']);
}));

// (2) malformed raw <img> data URIs
test('Markdown text paste with an unterminated <img data:> leaves no data URI', () => withEd('', (ed) => {
  paste(ed, { 'text/plain': `# T\n\nBefore <img src="${DATA}" alt="x"\n\n**after**\n` });
  const out = ed.getMarkdown();
  noData(out);
  assert.match(out, /Before/); assert.match(out, /after/);
}));
test('Markdown text paste with an unquoted, unterminated <img src=data:...> leaves no data URI', () => withEd('', (ed) => {
  paste(ed, { 'text/plain': `**bold** <img src=${DATA}` });
  const out = ed.getMarkdown();
  noData(out);
  assert.match(out, /bold/);
}));
test('Markdown text paste with an <img> attribute spanning blank lines leaves no data URI', () => withEd('', (ed) => {
  paste(ed, { 'text/plain': `# T\n\n<img\n\nsrc="${DATA}">\n\n**after**\n` });
  const out = ed.getMarkdown();
  noData(out);
  assert.match(out, /after/);
}));
test('plain (non-Markdown) text paste with raw <img data:> inserts no data URI; rest kept', () => withEd('', (ed) => {
  for (const text of [`hello <img src="${DATA}"> world`, `hello <img src="${DATA}" world`, `hello <img\n\nsrc="${DATA}"> world`]) {
    ed.view.dispatch(ed.view.state.tr.delete(0, ed.view.state.doc.content.size));
    paste(ed, { 'text/plain': text });
    const out = ed.getMarkdown();
    noData(out);
    assert.match(out, /hello/, text); assert.match(out, /world/, text);
  }
}));

// round-trip
test('a document already holding a data-URI image round-trips byte-identical with docDir', () => {
  const md = `# T\n\n![dot](${DATA})\n`;
  return withEd(md, (ed) => { assert.equal(ed.getMarkdown(), md); }, { docDir: DIR });
});

// repair 1 (review M1): malformed raw <img> forms the attribute regex missed
for (const [name, text] of [
  ['bare attribute', `**b** <img loading src="${DATA}"`],
  ['"/" separator', `**b** <img/src="${DATA}"`],
  ['plain text, bare attribute', `hello <img loading src="${DATA}" world`],
  ['entity-encoded scheme', `**b** <img src="data&colon;image/png;base64,${B64}"`],
]) {
  test(`malformed raw <img> (${name}) leaves no data URI; rest kept`, () => withEd('', (ed) => {
    paste(ed, { 'text/plain': text });
    const out = ed.getMarkdown();
    noData(out);
    assert.match(out, /\*\*b\*\*|b\b|hello/, text);
  }, { docDir: DIR }));
}

test('relativeImagePath: file: URL re-encodes # and ? in the result', () => {
  assert.equal(relativeImagePath('file:///d/rep/a%23b.png', '/d/rep'), 'a%23b.png');
  assert.equal(relativeImagePath('file:///d/rep/a%3Fb.png', '/d/rep'), 'a%3Fb.png');
});

// repair 2 (review M1'): attribute on a following line; minor: ordinary words are kept
for (const [name, text, keep] of [
  ['newline, Markdown', `**b** <img\nsrc="${DATA}" tail`, /tail/],
  ['newline, plain', `hello <img\nsrc="${DATA}" world`, /world/],
  ['blank line, plain', `hello <img\n\nsrc="${DATA}" world`, /world/],
  ['blank line, Markdown', `**b** <img\n\nsrc="${DATA}" tail`, /tail/],
]) {
  test(`unclosed raw <img> with data attribute on a later line (${name}) leaves no data URI`, () => withEd('', (ed) => {
    paste(ed, { 'text/plain': text });
    const out = ed.getMarkdown();
    noData(out);
    assert.match(out, keep, text);
  }, { docDir: DIR }));
}
test('unclosed <img> with a path src keeps the words "see data:" after it', () => withEd('', (ed) => {
  paste(ed, { 'text/plain': '**b** <img src="/home/u/docs/rep/a.png" alt="x" see data: here' });
  assert.match(ed.getMarkdown(), /see data: here/);
}, { docDir: DIR }));

// repair 3 (review M2): prose is not attributes
test('unclosed "<img tag" in prose keeps all later paragraphs', () => withEd('', (ed) => {
  paste(ed, { 'text/plain': '**b** use the <img tag for pictures.\n\nA long paragraph of my own prose here.\n\nSet x=data:foo in config.' });
  const out = ed.getMarkdown();
  assert.match(out, /A long paragraph of my own prose here\./);
  assert.match(out, /Set x=data:foo in config\./);
  assert.match(out, /pictures\./);
}, { docDir: DIR }));
test('unclosed <img src="x.png"> then a blank line keeps a later paragraph with href="javascript:"', () => withEd('', (ed) => {
  paste(ed, { 'text/plain': '**b** <img src="x.png"\n\nnext para mentions href="javascript:void" ok' });
  assert.match(ed.getMarkdown(), /next para mentions href="javascript:void" ok/);
}, { docDir: DIR }));
test('partial <img> with bad attribute keeps bare words between and after it', () => withEd('', (ed) => {
  paste(ed, { 'text/plain': `hello <img loading src="${DATA}" alt="x" world` });
  const out = ed.getMarkdown();
  noData(out);
  assert.match(out, /loading/); assert.match(out, /alt="x"/); assert.match(out, /world/);
}, { docDir: DIR }));

// repair 4 (review M3): punctuation before the bad attribute
for (const text of [`**b** <img alt="x". src="${DATA}" tail`, `**b** <img alt="x" ok. src="${DATA}" tail`]) {
  test(`punctuation before a data attribute still strips the URI: ${text.slice(0, 30)}`, () => withEd('', (ed) => {
    paste(ed, { 'text/plain': text });
    const out = ed.getMarkdown();
    noData(out);
    assert.match(out, /tail/);
  }, { docDir: DIR }));
}
test('head deletion at a line end leaves no hard break', () => withEd('', (ed) => {
  paste(ed, { 'text/plain': `hello <img\nsrc="${DATA}" world` });
  const out = ed.getMarkdown();
  noData(out);
  assert.match(out, /hello/); assert.match(out, /world/);
  assert.doesNotMatch(out, /hello[ \\]+(\n|$)/);
}, { docDir: DIR }));
