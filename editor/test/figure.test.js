// BH-02: insertFigure, setCaption, figureNumbers. Figure = paragraph whose only child is an image
// (docmodel blocks.js isFigure); caption = the image title: ![alt](src "Caption").
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const ed0 = await import('../src/index.js');
const { createEditor, undo, insertFigure, setCaption, figureNumbers } = ed0;
const { TextSelection } = await import('@milkdown/prose/state');
const { parseMarkdown, serializeMarkdown } = await import('docmodel');

const mount = () => document.body.appendChild(document.createElement('div'));
function find(ed, s) {
  let r = null;
  ed.view.state.doc.descendants((n, pos) => {
    if (r || !n.isText) return !r;
    const i = n.text.indexOf(s);
    if (i >= 0) r = { from: pos + i, to: pos + i + s.length };
    return false;
  });
  assert.ok(r, s);
  return r;
}
const caret = (ed, pos) => ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, pos)));
const run = (ed, cmd) => cmd(ed.view.state, ed.view.dispatch);
const md = (ed) => serializeMarkdown(ed.view.state.doc);
const shape = (doc) => figureNumbers(doc).map((f) => [f.number, f.src, f.caption]);
async function withEd(markdown, fn) {
  const ed = await createEditor({ root: mount(), markdown });
  try { await fn(ed); } finally { await ed.destroy(); }
}

test('insertFigure: after the current paragraph, numbered; undo restores exactly', () => withEd('Intro.\n\n![](a.png "Alpha")\n\nOutro.\n', (ed) => {
  const before = ed.view.state.doc;
  caret(ed, find(ed, 'Outro').to);
  assert.equal(run(ed, insertFigure('b.png', 'Beta "q"')), true);
  assert.deepEqual(shape(ed.view.state.doc), [[1, 'a.png', 'Alpha'], [2, 'b.png', 'Beta "q"']]);
  assert.match(md(ed), /Outro\.\n\n!\[\]\(b\.png "Beta \\"q\\""\)\n$/);
  undo(ed);
  assert.ok(ed.view.state.doc.eq(before), 'one undo step');
}));

test('numbering: insert before an existing figure renumbers; delete renumbers', () => withEd('Intro.\n\n![](a.png "Alpha")\n\nOutro.\n', (ed) => {
  caret(ed, find(ed, 'Intro').to);
  assert.equal(run(ed, insertFigure('z.png', 'Zero')), true);
  assert.deepEqual(shape(ed.view.state.doc), [[1, 'z.png', 'Zero'], [2, 'a.png', 'Alpha']]);
  const f = figureNumbers(ed.view.state.doc)[0];
  ed.view.dispatch(ed.view.state.tr.delete(f.pos, f.pos + ed.view.state.doc.nodeAt(f.pos).nodeSize));
  assert.deepEqual(shape(ed.view.state.doc), [[1, 'a.png', 'Alpha']]);
}));

test('setCaption: edits the caption of the figure at the cursor; empty removes; undo restores', () => withEd('![](a.png "Alpha")\n\nText.\n', (ed) => {
  const before = ed.view.state.doc;
  caret(ed, 1);
  assert.equal(run(ed, setCaption('New one')), true);
  assert.equal(md(ed), '![](a.png "New one")\n\nText.\n');
  undo(ed);
  assert.ok(ed.view.state.doc.eq(before));
  caret(ed, 1);
  assert.equal(run(ed, setCaption('')), true);
  assert.equal(md(ed), '![](a.png)\n\nText.\n');
  caret(ed, find(ed, 'Text').to);
  assert.equal(run(ed, setCaption('x')), false, 'not in a figure');
}));

test('Markdown re-parses to the same figures and captions', () => withEd('A.\n\n![x](a.png "One")\n\nB.\n', (ed) => {
  caret(ed, find(ed, 'B.').to);
  run(ed, insertFigure('c d.png', 'Two [with] *stars* \\ and "quotes"'));
  caret(ed, find(ed, 'A.').to);
  run(ed, insertFigure('z.png', 'Zero'));
  const want = shape(ed.view.state.doc);
  assert.equal(want.length, 3);
  assert.deepEqual(shape(parseMarkdown(md(ed))), want);
}));

test('refused inside code', () => withEd('Use `code` here.\n\n```\nblock\n```\n', (ed) => {
  caret(ed, find(ed, 'block').from + 2);
  assert.equal(run(ed, insertFigure('a.png', 'A')), false);
  caret(ed, find(ed, 'code').from + 2);
  assert.equal(run(ed, insertFigure('a.png', 'A')), false);
}));

test('an inline image among text is not a figure', () => withEd('See ![](i.png "t") here.\n', (ed) => {
  assert.deepEqual(figureNumbers(ed.view.state.doc), []);
}));

test('a document holding images round-trips byte-identical without edit', () => {
  const src = '# T\n\n![alt](a.png "Cap one")\n\nSee ![i][r] inline.\n\n![](b.png)\n\n[r]: c.png "T"\n';
  return withEd(src, (ed) => { assert.equal(ed.getMarkdown(), src); });
});
