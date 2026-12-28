import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Transform } from 'prosemirror-transform';
import * as api from '../src/index.js';

const doc = (md) => api.assignIds(api.parseMarkdown(md));
const entries = (d) => {
  const found = [];
  d.descendants((node, pos) => found.push({ node, pos }));
  return found;
};
const ids = (...nodes) => new Set(nodes.map(n => n.attrs.id));

test('typing changes only its paragraph and id-bearing ancestors', () => {
  assert.equal(typeof api.dirtySet, 'function');
  for (const md of ['one\n\ntwo', '- one\n- two', '> one\n>\n> two']) {
    const d = doc(md);
    const target = entries(d).find(e => e.node.type.name === 'paragraph');
    const tr = new Transform(d).insert(target.pos + 2, api.schema.text('X'));
    const expected = new Set();
    const resolved = d.resolve(target.pos + 1);
    for (let depth = 1; depth <= resolved.depth; depth++) expected.add(resolved.node(depth).attrs.id);
    assert.deepEqual(api.dirtySet(tr), expected);
  }
});

test('table edits dirty only the cell, row and table', () => {
  const d = doc('| a | b |\n| - | - |\n| c | d |');
  const cell = entries(d).find(e => e.node.type.name === 'table_cell');
  const tr = new Transform(d).insert(cell.pos + 1, api.schema.text('X'));
  assert.deepEqual(api.dirtySet(tr), ids(d.firstChild, d.firstChild.firstChild, cell.node));
});

test('no-op and equal replacement have no dirty ids', () => {
  const d = doc('one\n\ntwo');
  assert.deepEqual(api.dirtySet(new Transform(d)), new Set());
  assert.deepEqual(api.dirtyRanges(new Transform(d)), []);
  const tr = new Transform(d).replaceWith(0, d.firstChild.nodeSize, d.firstChild);
  assert.deepEqual(api.dirtySet(tr), new Set());
});

test('separate edits map earlier ranges forward and leave other blocks clean', () => {
  const d = doc('one\n\ntwo\n\nthree');
  const tr = new Transform(d).insert(12, api.schema.text('X')).insert(2, api.schema.text('YY'));
  assert.deepEqual(api.dirtySet(tr), ids(d.firstChild, d.lastChild));
  assert.deepEqual(api.dirtyRanges(tr), [{ from: 2, to: 4 }, { from: 14, to: 15 }]);
});

test('overlapping and touching mapped ranges merge', () => {
  const d = doc('one');
  const tr = new Transform(d).insert(2, api.schema.text('X')).insert(3, api.schema.text('Y'));
  assert.deepEqual(api.dirtyRanges(tr), [{ from: 2, to: 4 }]);
});

test('deleting a block reports only its surviving parent', () => {
  for (const md of ['one\n\ntwo\n\nthree', '> one\n>\n> two\n>\n> three']) {
    const d = doc(md);
    const target = entries(d).filter(e => e.node.type.name === 'paragraph')[1];
    const tr = new Transform(d).delete(target.pos, target.pos + target.node.nodeSize);
    assert.deepEqual(api.dirtySet(tr), md.startsWith('>') ? ids(d.firstChild) : new Set());
    assert.deepEqual(api.dirtyRanges(tr), [{ from: target.pos, to: target.pos }]);
  }
});

test('inserting a fresh block reports it without touching adjacent siblings', () => {
  const d = doc('one\n\ntwo');
  const fresh = doc('new').firstChild;
  const tr = new Transform(d).insert(d.firstChild.nodeSize, fresh);
  assert.deepEqual(api.dirtySet(tr), ids(fresh));
});

test('markup-only edits report the node but not unchanged children', () => {
  const d = doc('> one\n>\n> two');
  const tr = new Transform(d).setNodeMarkup(0, undefined, { ...d.firstChild.attrs, id: 'fresh' });
  assert.deepEqual(api.dirtySet(tr), new Set(['fresh']));
  const p = doc('one\n\ntwo');
  const changed = new Transform(p).setNodeMarkup(0, api.schema.nodes.heading, { ...p.firstChild.attrs, level: 2 });
  assert.deepEqual(api.dirtySet(changed), ids(p.firstChild));
});

test('mark-only steps dirty their containing block despite empty maps and equal hashes', () => {
  const d = doc('one\n\ntwo');
  const tr = new Transform(d).addMark(1, 3, api.schema.marks.em.create());
  assert.deepEqual(api.dirtyRanges(tr), []);
  assert.deepEqual(api.dirtySet(tr), ids(d.firstChild));
  assert.equal(api.nodeHash(d.firstChild), api.nodeHash(tr.doc.firstChild));
});

test('null-id edited nodes report the nearest id-bearing ancestor', () => {
  const original = doc('> one\n>\n> two');
  const target = entries(original).find(e => e.node.type.name === 'paragraph');
  const d = new Transform(original).setNodeMarkup(target.pos, undefined, { ...target.node.attrs, id: null }).doc;
  const tr = new Transform(d).insert(target.pos + 1, api.schema.text('X'));
  assert.deepEqual(api.dirtySet(tr), ids(d.firstChild));
});

test('insertion then deletion back to the original leaves only the mapped point', () => {
  const d = doc('one\n\ntwo');
  const tr = new Transform(d).insert(2, api.schema.text('X')).delete(2, 3);
  assert.deepEqual(api.dirtySet(tr), new Set());
  assert.deepEqual(api.dirtyRanges(tr), [{ from: 2, to: 2 }]);
});

test('HS-02: single-paragraph edit in a 1000-paragraph doc prunes untouched subtrees', () => {
  const md = Array.from({ length: 1000 }, (_, i) => `Paragraph ${i} body text.`).join('\n\n');
  const d = doc(md);
  let targetPos = 0;
  for (let i = 0; i < 500; i++) targetPos += d.child(i).nodeSize;
  const targetNode = d.child(500);
  const tr = new Transform(d).insert(targetPos + 2, api.schema.text('X'));

  // Instrument tr.before.descendants to confirm dirtySet does NOT do a full-doc before scan.
  let beforeDescendantsCalls = 0;
  const origBeforeDescendants = tr.before.descendants;
  tr.before.descendants = function (...args) {
    beforeDescendantsCalls++;
    return origBeforeDescendants.apply(this, args);
  };
  try {
    const dirty = api.dirtySet(tr);
    assert.deepEqual(dirty, new Set([targetNode.attrs.id]));
    assert.equal(beforeDescendantsCalls, 0, 'dirtySet must not call tr.before.descendants on full doc');
  } finally {
    tr.before.descendants = origBeforeDescendants;
  }
});

test('HS-02: pruned dirtySet matches full-doc recompute across edit kinds', () => {
  const fullRecompute = (beforeDoc, afterDoc) => {
    const before = new Map();
    beforeDoc.descendants((node) => { if (node.attrs.id != null) before.set(node.attrs.id, node); });
    const out = new Set();
    const walk = (node, anc) => {
      const id = node.attrs.id;
      let next = anc;
      if (id != null) {
        if (!before.get(id)?.eq(node)) { out.add(id); anc.forEach((a) => out.add(a)); }
        next = [...anc, id];
      }
      node.forEach((c) => walk(c, next));
    };
    walk(afterDoc, []);
    return out;
  };

  const base = doc('# Heading\n\nAlpha one\n\n> Beta two\n>\n> Gamma three\n\nDelta four');

  // 1. Single edit inside nested blockquote
  const bqPos = base.child(0).nodeSize + base.child(1).nodeSize;
  const trEdit = new Transform(base).insert(bqPos + 3, api.schema.text('Z'));
  assert.deepEqual(api.dirtySet(trEdit), fullRecompute(trEdit.before, trEdit.doc));

  // 2. Split a paragraph (and assign distinct id to second half)
  const p1Pos = base.child(0).nodeSize;
  const trSplit = new Transform(base).split(p1Pos + 5);
  trSplit.setNodeAttribute(p1Pos + trSplit.doc.child(1).nodeSize, 'id', 'split-new-id');
  assert.deepEqual(api.dirtySet(trSplit), fullRecompute(trSplit.before, trSplit.doc));

  // 3. Join two paragraphs inside blockquote
  const bqFirstSize = base.child(2).child(0).nodeSize;
  const trJoin = new Transform(base).join(bqPos + 1 + bqFirstSize);
  assert.deepEqual(api.dirtySet(trJoin), fullRecompute(trJoin.before, trJoin.doc));

  // 4. Mark-only edit
  const trMark = new Transform(base).addMark(p1Pos + 1, p1Pos + 4, api.schema.marks.em.create());
  assert.deepEqual(api.dirtySet(trMark), fullRecompute(trMark.before, trMark.doc));

  // 5. Attr-only edit on heading
  const trAttr = new Transform(base).setNodeAttribute(0, 'level', 3);
  assert.deepEqual(api.dirtySet(trAttr), fullRecompute(trAttr.before, trAttr.doc));

  // 6. Block move (move last paragraph before second child)
  const last = base.lastChild;
  const lastStart = base.content.size - last.nodeSize;
  const trMove = new Transform(base).delete(lastStart, base.content.size).insert(p1Pos, last);
  assert.deepEqual(api.dirtySet(trMove), fullRecompute(trMove.before, trMove.doc));
});
