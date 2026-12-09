// BH-04 (footnote half): insertFootnote, deleteFootnote, footnoteDefinitionFor/ReferencesFor, goToFootnote.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const ed0 = await import('../src/index.js');
const { createEditor, undo, insertFootnote, deleteFootnote, footnoteDefinitionFor, footnoteReferencesFor, goToFootnote } = ed0;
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
/** Labels of references in order and of definitions in order: the structure a re-parse must keep. */
function shape(doc) {
  const refs = []; const defs = [];
  doc.descendants((n) => {
    if (n.type.name === 'footnote_definition') defs.push(n.attrs.label);
    const m = n.isText && n.marks.find((k) => k.type.name === 'footnote_reference');
    if (m) refs.push(m.attrs.label);
  });
  return { refs, defs };
}
async function withEd(markdown, fn) {
  const ed = await createEditor({ root: mount(), markdown });
  try { await fn(ed); } finally { await ed.destroy(); }
}

const cases = [
  ['no footnotes', 'Alpha beta.\n', '1', 'Alpha[^1] beta.\n\n[^1]:\n'],
  ['[^1] and [^2]', 'Alpha[^1] beta[^2].\n\n[^1]: One.\n\n[^2]: Two.\n', '3', 'Alpha[^1][^3] beta[^2].\n\n[^1]: One.\n\n[^2]: Two.\n\n[^3]:\n'],
  ['[^note] only', 'Alpha[^note] beta.\n\n[^note]: N.\n', '1', 'Alpha[^note][^1] beta.\n\n[^note]: N.\n\n[^1]:\n'],
  ['[^1] and [^note]', 'Alpha[^1] beta[^note].\n\n[^1]: One.\n\n[^note]: N.\n', '2', 'Alpha[^1][^2] beta[^note].\n\n[^1]: One.\n\n[^note]: N.\n\n[^2]:\n'],
];
for (const [name, src, label, want] of cases) {
  test(`insertFootnote: ${name} gets [^${label}], an empty definition last, cursor in it; undo restores`, () => withEd(src, (ed) => {
    const before = ed.view.state.doc;
    const a = find(ed, 'Alpha');
    caret(ed, name === 'no footnotes' ? a.to : footnoteReferencesFor(ed.view.state, name === '[^note] only' ? 'note' : '1')[0].to);
    assert.equal(run(ed, insertFootnote()), true);
    assert.equal(md(ed), want);
    const doc = ed.view.state.doc;
    const def = doc.lastChild;
    assert.equal(def.type.name, 'footnote_definition');
    assert.equal(def.attrs.label, label);
    assert.equal(def.childCount, 1);
    assert.equal(def.firstChild.type.name, 'paragraph');
    assert.equal(def.firstChild.content.size, 0);
    assert.ok(typeof def.attrs.id === 'string' && def.attrs.id.length === 26, 'idPlugin gives the definition a ULID');
    const $c = ed.view.state.selection.$head;
    assert.equal($c.parent, def.firstChild, 'cursor in the definition');
    assert.deepEqual(shape(parseMarkdown(md(ed))), shape(doc), 're-parses to the same references and definitions');
    undo(ed);
    assert.ok(ed.view.state.doc.eq(before), 'one undo step restores the exact prior document');
  }));
}

test('insertFootnote: refused inside a code span, a code block and a reference', () => withEd('Use `code` here[^long].\n\n```\nblock\n```\n\n[^long]: L.\n', (ed) => {
  const before = ed.view.state.doc;
  caret(ed, find(ed, 'code').from + 2);
  assert.equal(run(ed, insertFootnote()), false);
  caret(ed, find(ed, 'block').from + 2);
  assert.equal(run(ed, insertFootnote()), false);
  caret(ed, find(ed, 'long').from + 2);
  assert.equal(run(ed, insertFootnote()), false);
  assert.ok(ed.view.state.doc.eq(before));
}));

test('deleteFootnote: a label used twice loses both references and its definition; undo restores', () => withEd('A[^1] b[^2] c[^1].\n\n[^1]: One.\n\n[^2]: Two.\n', (ed) => {
  const before = ed.view.state.doc;
  assert.equal(run(ed, deleteFootnote('1')), true);
  assert.equal(md(ed), 'A b[^2] c.\n\n[^2]: Two.\n');
  undo(ed);
  assert.ok(ed.view.state.doc.eq(before));
  assert.equal(run(ed, deleteFootnote('nope')), false);
}));

test('deleteFootnote: neighbours with one label that come together stay two references', () => withEd('A[^1][^2][^1].\n\n[^1]: One.\n\n[^2]: Two.\n', (ed) => {
  assert.equal(run(ed, deleteFootnote('2')), true);
  assert.equal(md(ed), 'A[^1][^1].\n\n[^1]: One.\n');
}));

test('footnoteDefinitionFor / footnoteReferencesFor give positions', () => withEd('A[^x] b[^x].\n\n[^x]: X.\n', (ed) => {
  const doc = ed.view.state.doc;
  const refs = footnoteReferencesFor(ed.view.state, 'x');
  assert.equal(refs.length, 2);
  for (const r of refs) assert.equal(doc.textBetween(r.from, r.to), 'x');
  const d = footnoteDefinitionFor(ed.view.state, 'x');
  assert.equal(doc.nodeAt(d.from).type.name, 'footnote_definition');
  assert.equal(d.to, d.from + doc.nodeAt(d.from).nodeSize);
  assert.equal(footnoteDefinitionFor(ed.view.state, 'y'), null);
  assert.deepEqual(footnoteReferencesFor(ed.view.state, 'y'), []);
}));

test('goToFootnote: reference to definition and definition to its first reference', () => withEd('A[^x] b[^x].\n\n[^x]: Xdef.\n', (ed) => {
  const refs = footnoteReferencesFor(ed.view.state, 'x');
  caret(ed, refs[1].from);
  assert.equal(run(ed, goToFootnote), true);
  assert.equal(ed.view.state.selection.$head.node(1).type.name, 'footnote_definition');
  caret(ed, find(ed, 'Xdef').from + 2);
  assert.equal(run(ed, goToFootnote), true);
  assert.equal(ed.view.state.selection.head, refs[0].from);
  caret(ed, find(ed, 'A').from);
  assert.equal(run(ed, goToFootnote), false);
}));

test('a document holding footnotes round-trips byte-identical without edit', () => {
  const src = 'Text[^1] and[^note] more[^1].\n\n[^1]: First\n    with more.\n\n[^note]: Named.\n';
  return withEd(src, (ed) => { assert.equal(ed.getMarkdown(), src); });
});

// A178: a definition holding a reference (to its own label or another) must not leave a stale range.
const delCases = [
  ['a single reference', 'A[^1] b.\n\nTail.\n\n[^1]: One.\n', '1', 'A b.\n\nTail.\n'],
  ['multiple references', 'A[^1] b[^1] c[^2].\n\n[^1]: One.\n\n[^2]: Two.\n\nTail.\n', '1', 'A b c[^2].\n\n[^2]: Two.\n\nTail.\n'],
  ['a definition referencing its own label', 'A[^1] b.\n\n[^1]: One[^1] more.\n\nTail.\n', '1', 'A b.\n\nTail.\n'],
  ['a self-referencing definition before other text', 'A[^1] b[^2].\n\n[^1]: See[^1] and[^2].\n\n[^2]: Two.\n\nTail words.\n', '1', 'A b[^2].\n\n[^2]: Two.\n\nTail words.\n'],
  ['a definition referencing its own long label', 'A[^note] b.\n\n[^note]: One[^note] more.\n\nTail words.\n', 'note', 'A b.\n\nTail words.\n'],
  ['a long self-referencing definition last', 'A[^note] b[^x].\n\n[^x]: X.\n\n[^note]: One[^note] more.\n', 'note', 'A b[^x].\n\n[^x]: X.\n'],
  ['a definition referencing another label', 'A[^1] b[^2].\n\n[^1]: See[^2] x.\n\n[^2]: Two.\n\nTail.\n', '1', 'A b[^2].\n\n[^2]: Two.\n\nTail.\n'],
  ['another definition referencing the label', 'A[^1] b[^2].\n\n[^1]: One.\n\n[^2]: See[^1] y.\n\nTail.\n', '1', 'A b[^2].\n\n[^2]: See y.\n\nTail.\n'],
];
for (const [name, src, label, want] of delCases) {
  test(`deleteFootnote: ${name}; nothing else changes; one undo step restores`, () => withEd(src, (ed) => {
    const before = ed.view.state.doc;
    assert.equal(run(ed, deleteFootnote(label)), true);
    assert.equal(md(ed), want);
    undo(ed);
    assert.ok(ed.view.state.doc.eq(before), 'one undo step restores the exact prior document');
    assert.equal(ed.getMarkdown(), src);
  }));
}
