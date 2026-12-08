// BH-07: typing runs coalesce into one undo step; each formatting command is its own step.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { createEditor, undo } = await import('../src/index.js');
const { TextSelection } = await import('@milkdown/prose/state');

const mount = () => document.body.appendChild(document.createElement('div'));

/** Three insertText transactions at the end of the first paragraph, back to back. */
function typeAbc(ed) {
  for (const ch of 'abc') {
    const { state } = ed.view;
    ed.view.dispatch(state.tr.insertText(ch, state.selection.from));
  }
}
const atEndOfFirst = (ed) => {
  const end = ed.view.state.doc.firstChild.nodeSize - 1;
  ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, end)));
};
const selectAbc = (ed) => {
  const end = ed.view.state.doc.firstChild.nodeSize - 1;
  ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, end - 3, end)));
};
function press(ed, key, code = `Key${key.toUpperCase()}`) {
  const ev = new window.KeyboardEvent('keydown', { key, code, keyCode: key.toUpperCase().charCodeAt(0), ctrlKey: true, bubbles: true, cancelable: true });
  return ed.view.someProp('handleKeyDown', (f) => f(ed.view, ev)) ?? false;
}
const open = () => createEditor({ root: mount(), markdown: 'x\n' });

test('three typed characters undo as one step', async () => {
  const ed = await open();
  try {
    atEndOfFirst(ed);
    typeAbc(ed);
    assert.equal(ed.getMarkdown(), 'xabc\n');
    assert.equal(undo(ed), true);
    assert.equal(ed.getMarkdown(), 'x\n');
  } finally { await ed.destroy(); }
});

for (const [key, want] of [['b', 'x**abc**\n'], ['i', 'x*abc*\n'], ['e', 'x`abc`\n'], ['2', '## xabc\n']]) {
  test(`Mod-${key} right after typing is its own undo step`, async () => {
    const ed = await open();
    try {
      atEndOfFirst(ed);
      typeAbc(ed);
      selectAbc(ed);
      assert.equal(press(ed, key, /\d/.test(key) ? `Digit${key}` : undefined), true);
      assert.equal(ed.getMarkdown(), want);
      assert.equal(undo(ed), true);
      assert.equal(ed.getMarkdown(), 'xabc\n');
      assert.equal(undo(ed), true);
      assert.equal(ed.getMarkdown(), 'x\n');
    } finally { await ed.destroy(); }
  });
}

test('two formatting commands in a row are two undo steps', async () => {
  const ed = await open();
  try {
    atEndOfFirst(ed);
    typeAbc(ed);
    selectAbc(ed);
    press(ed, 'b');
    press(ed, 'i');
    assert.match(ed.getMarkdown(), /\*\*\*abc\*\*\*|\*\*_abc_\*\*|_\*\*abc\*\*_|\*\*\*abc\*\*\*/);
    undo(ed);
    assert.equal(ed.getMarkdown(), 'x**abc**\n');
    undo(ed);
    assert.equal(ed.getMarkdown(), 'xabc\n');
  } finally { await ed.destroy(); }
});

// BH-07 residual (A174): text typed right after a block command is its own undo step, not part of
// the command's step (their ranges are adjacent, so history would otherwise join them).
const m = await import('../src/index.js');
const typeXyz = (ed) => { for (const ch of 'xyz') { const { state } = ed.view; ed.view.dispatch(state.tr.insertText(ch)); } };
const run = (cmd) => (ed) => cmd(ed.view.state, ed.view.dispatch);
/** @type {[string, string, (ed: any) => void, (ed: any) => boolean][]} */
const blockCases = [
  ['heading Mod-2', 'x\n', atEndOfFirst, (ed) => press(ed, '2', 'Digit2')],
  ['insertFigure', 'x\n', atEndOfFirst, run(m.insertFigure('a.png', 'A'))],
  ['insertFootnote', 'x\n', atEndOfFirst, run(m.insertFootnote())],
  ['setLink', 'a [link](https://x.test) e\n', (ed) => setCaret(ed, 5), run(m.setLink('https://y.test'))],
  ['insertTable', 'x\n', atEndOfFirst, run(m.insertTable(2, 2))],
  ['addRowAfter', '| a | b |\n| --- | --- |\n| c | d |\n', (ed) => setCaret(ed, 4), run(m.addRowAfter)],
  ['insertFigureRef', 'x\n\n![fig:a](a.png "A")\n', atEndOfFirst, run(m.insertFigureRef('a'))],
];
function setCaret(ed, pos) {
  ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, pos)));
}
for (const [name, md, place, cmd] of blockCases) {
  test(`${name}: one undo step, and typing right after it is a separate step`, async () => {
    const ed = await createEditor({ root: mount(), markdown: md });
    try {
      place(ed);
      typeAbc(ed);
      const typed = ed.getMarkdown();
      assert.equal(cmd(ed), true);
      const afterCmd = ed.getMarkdown();
      assert.notEqual(afterCmd, typed);
      typeXyz(ed);
      assert.notEqual(ed.getMarkdown(), afterCmd);
      assert.equal(undo(ed), true);
      assert.equal(ed.getMarkdown(), afterCmd, 'undo removes only the text typed after the command');
      assert.equal(undo(ed), true);
      assert.equal(ed.getMarkdown(), typed, 'the command is one step of its own');
      assert.equal(undo(ed), true);
      assert.equal(ed.getMarkdown(), md);
    } finally { await ed.destroy(); }
  });
}
