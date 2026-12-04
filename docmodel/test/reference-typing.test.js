// DM-09: text typed or pasted beside or inside a footnote reference is never dropped on save
// (referencePlugin). Synthetic sources only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EditorState, TextSelection } from 'prosemirror-state';
import { history, undo, redo } from 'prosemirror-history';
import { Fragment, Slice } from 'prosemirror-model';
import * as model from '../src/index.js';
import { makeRand, mulberry32 } from './fuzz-gen.js';

const { schema, parseMarkdown, serializeMarkdown } = model;
const D = '\n\n[^1]: One.\n\n[^12]: Twelve.\n';
const ref = (label, again = false) => schema.text(label, [schema.marks.footnote_reference.create({ label, again })]);
const slice = (...nodes) => new Slice(Fragment.from(nodes), 0, 0);

/** Applies `edits` (each a function of the state giving a transaction), then undoes and redoes them. */
function run(src, ...edits) {
  let state = EditorState.create({
    doc: parseMarkdown(src),
    // Without the plugin the tests show the loss.
    plugins: [history({ newGroupDelay: -1 }), ...(model.referencePlugin ? [model.referencePlugin()] : [])],
  });
  const docs = [state.doc];
  const dispatch = (tr) => { state = state.apply(tr); state.doc.check(); };
  for (const edit of edits) { dispatch(edit(state)); docs.push(state.doc); }
  const end = state;
  for (let i = docs.length - 2; i >= 0; i--) {
    assert.ok(undo(state, dispatch));
    assert.deepEqual(state.doc.toJSON(), docs[i].toJSON(), `undo to ${i}`);
  }
  for (let i = 1; i < docs.length; i++) {
    assert.ok(redo(state, dispatch));
    assert.deepEqual(state.doc.toJSON(), docs[i].toJSON(), `redo to ${i}`);
  }
  return { out: serializeMarkdown(end.doc), state: end };
}
const at = (from, to = from) => (s) => s.tr.setSelection(TextSelection.create(s.doc, from, to));
const key = (c) => (s) => s.tr.insertText(c);
/** Select and type in one step, so that each edit is one undo step. */
const over = (from, to, c) => (s) => at(from, to)(s).insertText(c);
const del = (from, to) => (s) => at(from, to)(s).deleteSelection();
const paste = (pos, sl) => (s) => at(pos)(s).replaceSelection(sl).setMeta('uiEvent', 'paste');

for (const [name, src, edits, want] of [
  // 1. The text between two references with one label is deleted.
  ['join', `[^1]x[^1]${D}`, [del(2, 3)], `[^1][^1]${D}`],
  ['join, then type', `[^1]x[^1]${D}`, [del(2, 3), over(2, 2, 'Y')], `[^1]Y[^1]${D}`],
  ['join, then type at once', `[^1]x[^1]${D}`, [del(2, 3), key('Y')], `[^1]Y[^1]${D}`],
  ['join, then type a copy of the label', `[^1]x[^1]${D}`, [del(2, 3), over(2, 2, '1'), key('1')], `[^1]11[^1]${D}`],
  ['join before a third', `[^1]x[^1][^1]${D}`, [del(2, 3), over(2, 2, 'Y')], `[^1]Y[^1][^1]${D}`],
  ['join before a third, then type at the second join', `[^1]x[^1][^1]${D}`, [del(2, 3), over(3, 3, 'Y')], `[^1][^1]Y[^1]${D}`],
  ['join across emphasis', `A *b[^1]* [^1]${D}`, [del(5, 6), over(5, 5, 'Y')], `A *b[^1]Y*[^1]${D}`],
  ['join of two paragraphs', `A[^1]\n\n[^1]B${D}`, [(s) => s.tr.join(4), over(3, 3, 'Y')], `A[^1]Y[^1]B${D}`],
  ['join that cuts both labels', `[^12]x[^12]${D}`, [del(2, 5)], `[^12][^12]${D}`],
  ['join that cuts both labels, replaced by a character', `[^12]x[^12]${D}`, [over(2, 5, 'Y')], `[^12]Y[^12]${D}`],
  ['typing over a reference and the text after it', `[^12]x[^12]${D}`, [over(1, 4, 'Y'), key('1')], `Y1[^12]${D}`],
  ['typing over the end of the second of two', `A[^12][^12]${D}`, [over(5, 6, 'X')], `A[^12][^12]X${D}`],
  // 2. Typing inside a label.
  ['inside a label', `A[^12]B${D}`, [over(3, 3, 'X')], `A[^12]XB${D}`],
  ['several characters inside a label', `A[^12]B${D}`, [over(3, 3, 'X'), key('Y'), key('1')], `A[^12]XY1B${D}`],
  ['a character of the label inside it', `A[^12]B${D}`, [over(3, 3, '1')], `A[^12]1B${D}`],
  ['a copy of the label inside it', `A[^12]B${D}`, [over(3, 3, '12')], `A[^12]12B${D}`],
  ['over the first character of a label', `A[^12]B${D}`, [over(2, 3, 'X')], `AX[^12]B${D}`],
  ['over the last character of a label', `A[^12]B${D}`, [over(3, 4, 'X')], `A[^12]XB${D}`],
  ['inside an emphasised, linked label', `*A [b[^12]](/u) c*${D}`, [over(5, 5, 'X')], `*A [b[^12]X](/u) c*${D}`],
  ['inside the first of two with one label', `A[^12][^12]B${D}`, [over(3, 3, 'X')], `A[^12]X[^12]B${D}`],
  ['two insertions in one transaction', `A[^12][^12]B${D}`, [(s) => s.tr.insertText('X', 3).insertText('Y', 6)], `A[^12]X[^12]YB${D}`],
  ['two insertions in one label', 'A[^123]B\n\n[^123]: x\n', [(s) => s.tr.insertText('X', 3).insertText('Y', 5)], 'A[^123]XYB\n\n[^123]: x\n'],
  ['a paragraph break inside a label', `A[^12]B${D}`, [(s) => s.tr.split(3)], `A[^12]\n\nB${D}`],
  ['a hard break inside a label', `A[^12]B${D}`, [(s) => s.tr.insert(3, schema.nodes.hard_break.create())], `A[^12]\\\nB${D}`],
  // 3. Pasting inside a label.
  ['paste another reference', `A[^12]B${D}`, [paste(3, slice(ref('1')))], `A[^12][^1]B${D}`],
  ['paste the same reference', `A[^12]B${D}`, [paste(3, slice(ref('12')))], `A[^12][^12]B${D}`],
  ['paste the same reference before one with that label', `A[^12][^12]B${D}`, [paste(3, slice(ref('12', true)))], `A[^12][^12][^12]B${D}`],
  ['paste text and references', `A[^12]B${D}`, [paste(3, slice(schema.text('x'), ref('1'), schema.text('y')))], `A[^12]x[^1]yB${D}`],
  ['paste plain text', `A[^12]B${D}`, [paste(3, slice(schema.text('12')))], `A[^12]12B${D}`],
  ['paste two paragraphs', `A[^12]B${D}`, [paste(3, new Slice(parseMarkdown('x\n\ny\n').content, 1, 1))], `A[^12]x\n\nyB${D}`],
  ['paste the same reference beside it', `A[^1]B${D}`, [paste(3, slice(ref('1'))), key('Y')], `A[^1][^1]YB${D}`],
  ['paste the same reference before it, then type between', `A[^1]B${D}`, [paste(2, slice(ref('1'))), over(3, 3, 'Y')], `A[^1]Y[^1]B${D}`],
  // Unchanged: a partly deleted label is still the reference.
  ['delete a part of a label', `A[^12]B${D}`, [del(3, 4)], `A[^12]B${D}`],
  ['delete a part of the second label', `A[^12][^12]B${D}`, [del(5, 6)], `A[^12][^12]B${D}`],
]) {
  test(`${name}: ${JSON.stringify(want)}`, () => assert.equal(run(src, ...edits).out, want));
}

test('the cursor stays behind the typed character', () => {
  const { state } = run(`A[^12]B${D}`, over(3, 3, 'X'));
  assert.equal(state.selection.from, 5);
  assert.equal(state.doc.textBetween(1, 5), 'A12X');
});

test('replacing the whole document keeps its references', () => {
  const next = parseMarkdown(`[^1][^1] a[^12]${D}`);
  const { out } = run(`A[^12]B${D}`, (s) => s.tr.replaceWith(0, s.doc.content.size, next.content));
  assert.equal(out, `[^1][^1] a[^12]${D}`);
});

/** Plain text and references of the saved document, against what the edited model shows. */
function shown(doc) {
  const out = [];
  let prev = null;
  doc.descendants((n) => {
    if (n.isTextblock) { prev = null; return; }
    const m = n.marks.find((x) => x.type.name === 'footnote_reference');
    if (m) { if (!prev || !prev.eq(m)) out.push(`[${m.attrs.label}]`); } else if (n.isText) out.push(...n.text.replace(/\s/g, ''));
    prev = m ?? null;
  });
  return out.join('');
}

test('random edits: every typed character and reference is saved, in order, and undo restores', () => {
  const r = makeRand(mulberry32(313));
  for (let i = 0; i < Number(process.env.DOCMODEL_FUZZ_RUNS ?? 500); i++) {
    const piece = () => r.pick(['[^1]', '[^12]', '[^12]', '[^1][^1]', 'a', 'b', ' c ', ' *d[^12]* ', '[e[^1]](/u)']);
    const src = `A${Array.from({ length: r.range(1, 5) }, piece).join('')}Z\n\nP[^12][^12]Q${D}`;
    let typed = [];
    const edits = Array.from({ length: r.range(1, 5) }, () => (s) => {
      const end = s.doc.child(0).nodeSize + s.doc.child(1).nodeSize;
      const spot = () => { for (;;) { const p = r.range(1, end - 1); if (s.doc.resolve(p).parent.isTextblock) return p; } };
      const p = spot();
      const q = r.chance(0.5) && s.doc.resolve(p).end() >= p + 2 ? p + r.range(1, 2) : p;
      switch (r.int(5)) {
        case 0: return q > p ? del(p, q)(s) : s.tr.insertText('v', p);
        case 1: return paste(p, slice(ref(r.pick(['1', '12']), r.chance(0.5))))(s);
        case 2: return s.doc.child(1).type.name === 'paragraph' && r.chance(0.5) ? s.tr.join(s.doc.child(0).nodeSize) : s.tr.split(p);
        default: { const c = r.pick(['X', 'Y', '1', '2', '12']); typed.push([c, p, q]); return over(p, q, c)(s); }
      }
    });
    const before = [];
    const { out, state } = run(src, ...edits.map((e) => (s) => {
      const n = typed.length, tr = e(s);
      before.push([s.doc, typed.length > n ? typed[n] : null]);
      return tr;
    }));
    assert.equal(shown(parseMarkdown(out)), shown(state.doc), `case ${i}: ${JSON.stringify(src)} -> ${JSON.stringify(out)}`);
    // No character vanishes from the model either: typing changes the text only by what was typed.
    before.forEach(([doc, t], k) => {
      if (!t) return;
      const [c, p, q] = t, next = before[k + 1]?.[0] ?? state.doc;
      const sorted = (s) => [...s].sort().join('');
      assert.equal(sorted(next.textContent), sorted(doc.textBetween(0, p) + c + doc.textBetween(q, doc.content.size)), `case ${i}`);
      const plain = (d) => { let s = ''; d.descendants((n) => { if (n.isText && !n.marks.some((m) => m.type.name === 'footnote_reference')) s += n.text; }); return s; };
      const gone = plain(doc.cut(p, q));
      assert.equal(sorted(plain(next) + gone), sorted(plain(doc) + c), `case ${i}: typed ${c} is plain`);
    });
  }
});
