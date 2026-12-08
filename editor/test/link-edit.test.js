// BH-04 (link half): linkAt/setLink/removeLink over a link's full extent, and Mod-k on a cursor in a link.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { createEditor, undo, linkAt, setLink, removeLink } = await import('../src/index.js');
const { TextSelection } = await import('@milkdown/prose/state');

const mount = () => document.body.appendChild(document.createElement('div'));
const tick = () => new Promise((r) => setTimeout(r, 0));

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
function press(ed, key) {
  const ev = new window.KeyboardEvent('keydown', { key, code: `Key${key.toUpperCase()}`, keyCode: key.toUpperCase().charCodeAt(0), ctrlKey: true, bubbles: true, cancelable: true });
  return ed.view.someProp('handleKeyDown', (f) => f(ed.view, ev)) ?? false;
}
async function withEd(markdown, fn, opts = {}) {
  const ed = await createEditor({ root: mount(), markdown, ...opts });
  try { await fn(ed); } finally { await ed.destroy(); }
}

test('linkAt: cursor at start, middle and end of a link gives the whole extent', () => withEd('a [bcd](https://x.test) e\n', (ed) => {
  const { from, to } = find(ed, 'bcd');
  for (const p of [from, from + 1, to]) {
    caret(ed, p);
    assert.deepEqual(linkAt(ed.view.state), { from, to, href: 'https://x.test', title: null }, `pos ${p}`);
  }
}));

test('linkAt: a link spanning strong and plain text is one extent; selection inside also counts', () => withEd('a [**bo**ld](https://x.test "T") e\n', (ed) => {
  const from = find(ed, 'bo').from; const to = find(ed, 'ld').to;
  caret(ed, from + 1);
  assert.deepEqual(linkAt(ed.view.state), { from, to, href: 'https://x.test', title: 'T' });
  ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, from + 1, to - 1)));
  assert.deepEqual(linkAt(ed.view.state), { from, to, href: 'https://x.test', title: 'T' });
}));

test('linkAt: adjacent links with different hrefs are separate; boundary picks the left one', () => withEd('[ab](https://1.test)[cd](https://2.test)\n', (ed) => {
  const a = find(ed, 'ab'); const c = find(ed, 'cd');
  caret(ed, a.from + 1);
  assert.deepEqual(linkAt(ed.view.state), { from: a.from, to: a.to, href: 'https://1.test', title: null });
  caret(ed, c.from + 1);
  assert.deepEqual(linkAt(ed.view.state), { from: c.from, to: c.to, href: 'https://2.test', title: null });
  caret(ed, a.to);
  assert.equal(linkAt(ed.view.state).href, 'https://1.test');
}));

test('linkAt: outside links is null', () => withEd('ab [c](https://x.test) de\n', (ed) => {
  caret(ed, find(ed, 'ab').from + 1);
  assert.equal(linkAt(ed.view.state), null);
  caret(ed, find(ed, 'de').to);
  assert.equal(linkAt(ed.view.state), null);
}));

test('setLink keeps text, title and other marks; one undo restores the exact document', () => withEd('a [**bo**ld](https://x.test "T") e\n', (ed) => {
  const doc0 = ed.view.state.doc;
  caret(ed, find(ed, 'ld').from);
  assert.equal(setLink('https://new.test')(ed.view.state, ed.view.dispatch), true);
  assert.equal(ed.getMarkdown(), 'a [**bo**ld](https://new.test "T") e\n');
  assert.equal(undo(ed), true);
  assert.ok(ed.view.state.doc.eq(doc0));
  caret(ed, find(ed, 'ld').from);
  setLink('https://n2.test', 'U')(ed.view.state, ed.view.dispatch);
  assert.equal(ed.getMarkdown(), 'a [**bo**ld](https://n2.test "U") e\n');
}));

test('removeLink keeps text and other marks; one undo restores the exact document', () => withEd('a [**bo**ld](https://x.test) e\n', (ed) => {
  const doc0 = ed.view.state.doc;
  caret(ed, find(ed, 'bo').from);
  assert.equal(removeLink(ed.view.state, ed.view.dispatch), true);
  assert.equal(ed.getMarkdown(), 'a **bo**ld e\n');
  assert.equal(undo(ed), true);
  assert.ok(ed.view.state.doc.eq(doc0));
  caret(ed, 1);
  assert.equal(removeLink(ed.view.state, ed.view.dispatch), false);
}));

test('Mod-k on a cursor in a link: edit, remove, cancel', async () => {
  for (const [ret, want] of [['https://new.test', 'a [bcd](https://new.test "T") e\n'], [Promise.resolve(''), 'a bcd e\n'], [null, 'a [bcd](https://x.test "T") e\n'], [undefined, 'a [bcd](https://x.test "T") e\n']]) {
    const asked = [];
    await withEd('a [bcd](https://x.test "T") e\n', async (ed) => {
      caret(ed, find(ed, 'bcd').from + 1);
      assert.equal(press(ed, 'k'), true);
      await tick();
      assert.deepEqual(asked, [['bcd', { href: 'https://x.test', title: 'T' }]]);
      assert.equal(ed.getMarkdown(), want);
    }, { onLinkRequest: (t, cur) => { asked.push([t, cur]); return ret; } });
  }
});

test('Mod-k on a link cursor: an edit after the request cancels it', async () => {
  let resolve;
  await withEd('a [bcd](https://x.test) e\n', async (ed) => {
    caret(ed, find(ed, 'bcd').from + 1);
    press(ed, 'k');
    ed.view.dispatch(ed.view.state.tr.insertText('z', 1));
    resolve('https://new.test');
    await tick();
    assert.equal(ed.getMarkdown(), 'za [bcd](https://x.test) e\n');
  }, { onLinkRequest: () => new Promise((r) => { resolve = r; }) });
});

test('a document with links round-trips byte-identical without edit', () => {
  const md = 'a [x](https://x.test "T") and [**y**z](<b c.md>) and <https://auto.test> [r][ref]\n\n[ref]: https://r.test\n';
  return withEd(md, (ed) => assert.equal(ed.getMarkdown(), md));
});
