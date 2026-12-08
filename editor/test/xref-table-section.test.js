// BH-03 (tables and sections): a table's or heading's name is an html_block `<!-- tbl:<name> -->` /
// `<!-- sec:<name> -->` right before it; a reference is a link `#tbl:<name>` / `#sec:<name>`.
// Numbers are resolved at read time, never stored.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { createEditor, undo, insertTable, tableNumbers, sectionNumbers, tableRefs, sectionRefs,
  insertTableRef, insertSectionRef, setTableName, setSectionName, figureRefs } = await import('../src/index.js');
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
const pairs = (list) => list.map((r) => [r.name, r.number]);
async function withEd(markdown, fn) {
  const ed = await createEditor({ root: mount(), markdown });
  try { await fn(ed); } finally { await ed.destroy(); }
}
const TBL = '| h |\n| --- |\n| c |\n';
const TDOC = `See [Table](#tbl:b) here.\n\n<!-- tbl:a -->\n\n${TBL}\n<!-- tbl:b -->\n\n${TBL.replace('c', 'd')}\nEnd.\n`;

test('tables: renumbering on insert before and delete', () => withEd(TDOC, (ed) => {
  assert.deepEqual(pairs(tableRefs(ed.view.state.doc)), [['b', 2]]);
  caret(ed, find(ed, 'here').to);
  assert.equal(run(ed, insertTable(2, 2)), true);
  assert.deepEqual(pairs(tableRefs(ed.view.state.doc)), [['b', 3]]);
  const t = tableNumbers(ed.view.state.doc)[0];
  ed.view.dispatch(ed.view.state.tr.delete(t.pos, t.pos + ed.view.state.doc.nodeAt(t.pos).nodeSize));
  assert.deepEqual(pairs(tableRefs(ed.view.state.doc)), [['b', 2]]);
  assert.match(md(ed), /\[Table\]\(#tbl:b\)/, 'no number stored');
}));

const SDOC = 'See [Section](#sec:m) here.\n\n# One\n\n<!-- sec:m -->\n\n## Mid\n\n### Deep\n\n# Two\n\n<!-- sec:t -->\n\n## Tail\n';

test('sections: hierarchical numbers from heading levels', () => withEd(SDOC, (ed) => {
  assert.deepEqual(sectionNumbers(ed.view.state.doc).map((s) => [s.text, s.number]),
    [['One', '1'], ['Mid', '1.1'], ['Deep', '1.1.1'], ['Two', '2'], ['Tail', '2.1']]);
  assert.deepEqual(pairs(sectionRefs(ed.view.state.doc)), [['m', '1.1']]);
}));

test('sections: renumbering on insert before and delete', () => withEd(SDOC, (ed) => {
  const one = find(ed, 'One');
  const h = ed.view.state.schema.nodes.heading.create({ level: 2 }, ed.view.state.schema.text('New'));
  ed.view.dispatch(ed.view.state.tr.insert(ed.view.state.doc.resolve(one.to).after(), h));
  assert.deepEqual(pairs(sectionRefs(ed.view.state.doc)), [['m', '1.2']]);
  const s = sectionNumbers(ed.view.state.doc).find((x) => x.text === 'New');
  ed.view.dispatch(ed.view.state.tr.delete(s.pos, s.pos + ed.view.state.doc.nodeAt(s.pos).nodeSize));
  assert.deepEqual(pairs(sectionRefs(ed.view.state.doc)), [['m', '1.1']]);
}));

test('dangling table and section references are reported, not thrown', () =>
  withEd('[Table](#tbl:x) [Section](#sec:y)\n\n# H\n', (ed) => {
    const t = tableRefs(ed.view.state.doc); const s = sectionRefs(ed.view.state.doc);
    assert.deepEqual([t.length, t[0].number, t[0].dangling], [1, null, true]);
    assert.deepEqual([s.length, s[0].number, s[0].dangling], [1, null, true]);
  }));

test('untouched documents are byte-identical; figure refs ignore tbl/sec links', async () => {
  await withEd(TDOC, (ed) => { assert.equal(md(ed), TDOC); assert.deepEqual(figureRefs(ed.view.state.doc), []); });
  await withEd(SDOC, (ed) => assert.equal(md(ed), SDOC));
});

test('insertTableRef / insertSectionRef: one undo step, typing after is its own step, round-trips', () =>
  withEd(TDOC + '\n<!-- sec:e -->\n\n# E\n', async (ed) => {
    for (const [cmd, word, re] of [[insertTableRef('a'), 'Table', /\[Table\]\(#tbl:a\)End/], [insertSectionRef('e'), 'Section', /\[Section\]\(#sec:e\)/]]) {
      const before = ed.view.state.doc;
      caret(ed, find(ed, 'End').from);
      assert.equal(run(ed, cmd), true);
      assert.match(md(ed), re);
      const mid = ed.view.state.doc;
      ed.view.dispatch(ed.view.state.tr.insertText('X'));
      undo(ed);
      assert.ok(ed.view.state.doc.eq(mid), `typing after ${word} is its own step`);
      undo(ed);
      assert.ok(ed.view.state.doc.eq(before), `${word} insert is one step`);
    }
    caret(ed, find(ed, 'End').from);
    run(ed, insertTableRef('a')); run(ed, insertSectionRef('e'));
    const doc = ed.view.state.doc;
    const out = parseMarkdown(md(ed));
    assert.deepEqual(pairs(tableRefs(out)), pairs(tableRefs(doc)));
    assert.deepEqual(pairs(sectionRefs(out)), pairs(sectionRefs(doc)));
    assert.deepEqual(pairs(sectionRefs(doc)), [['e', '1']]);
  }));

test('insert refs refuse unknown or invalid names', () => withEd(TDOC + '\n# E\n', (ed) => {
  caret(ed, find(ed, 'End').from);
  for (const c of [insertTableRef('nope'), insertTableRef('a b'), insertSectionRef('nope'), insertSectionRef('')]) {
    assert.equal(run(ed, c), false);
  }
}));

test('setTableName / setSectionName: add or replace the name block; one undo step', () =>
  withEd(`# H\n\n${TBL}\nText.\n`, (ed) => {
    const before = ed.view.state.doc;
    caret(ed, find(ed, 'c').from);
    assert.equal(run(ed, setTableName('t1')), true);
    assert.equal(md(ed), `# H\n\n<!-- tbl:t1 -->\n\n${TBL}\nText.\n`);
    undo(ed);
    assert.ok(ed.view.state.doc.eq(before));
    run(ed, setTableName('t1'));
    caret(ed, find(ed, 'c').from);
    assert.equal(run(ed, setTableName('t2')), true);
    assert.equal(md(ed), `# H\n\n<!-- tbl:t2 -->\n\n${TBL}\nText.\n`, 'replaced, not stacked');
    caret(ed, find(ed, 'H').from);
    assert.equal(run(ed, setSectionName('h')), true);
    assert.match(md(ed), /^<!-- sec:h -->\n\n# H\n/);
    caret(ed, find(ed, 'Text').from);
    assert.equal(run(ed, setTableName('x')), false, 'not in a table');
    assert.equal(run(ed, setSectionName('x')), false, 'not in a heading');
  }));
