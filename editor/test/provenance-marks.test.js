// RE-12: provenance marks. Which blocks carry one, the toggle and its shortcut, and that after any change the
// marks are those of a fresh build. The stylesheet's stated values are in provenance-css.test.js.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { provenanceMarksPlugin, toggleProvenanceMarks, areProvenanceMarksOn, provenanceMarksKey,
  DEFAULT_PROVENANCE_SHORTCUT, createEditor } = await import('../src/index.js');
const { provenanceDecorations } = await import('../src/provenance-marks.js');
const { EditorState, TextSelection } = await import('@milkdown/prose/state');
const { splitBlock, joinBackward } = await import('@milkdown/prose/commands');
const { history, undo, redo } = await import('@milkdown/prose/history');
const { parseMarkdown, assignIds, idPlugin, provenancePlugin, provenanceKey, currentProvenance } = await import('docmodel');

// LLM-built synthetic document: every container kind, so that "its own entry" can be told from "its parent's".
const MARKDOWN = '# Title\n\nFirst para.\n\nSecond para.\n\n- item one\n- item two\n\n> quoted\n\n```\ncode\n```\n\n| a | b |\n| --- | --- |\n| c | d |\n';
const doc = assignIds(parseMarkdown(MARKDOWN));
const nodes = (d = doc) => { const out = []; d.descendants((n, pos) => { if (n.attrs.id) out.push({ id: n.attrs.id, pos, node: n }); }); return out; };
const find = (text, d = doc) => nodes(d).find((b) => b.node.isTextblock && b.node.textContent === text);
const entry = (b, kind = 'machine') => ({ node: b.id, kind, run: 'run-1' });
const start = ({ opts = { initiallyOn: true }, plugins } = {}) => EditorState.create({ doc,
  plugins: plugins ?? [history(), idPlugin(), provenancePlugin(), provenanceMarksPlugin(opts)] });
const restore = (state, entries) => state.apply(state.tr.setMeta(provenanceKey, { restore: entries }));
const ran = (state, command) => { let next = null; assert.equal(command(state, (tr) => { next = state.apply(tr); }), true); return next; };
const plain = (set) => set.find().map((d) => ({ from: d.from, to: d.to, attrs: d.type.attrs })).sort((a, b) => a.from - b.from);
const drawn = (state) => plain(provenanceMarksKey.get(state).props.decorations(state));
const shown = (state) => drawn(state).map((d) => [state.doc.nodeAt(d.from).textContent, d.attrs['data-provenance']]);
/** The marks are a fresh build, and say what currentProvenance says of each textblock. */
const fresh = (state) => {
  assert.deepEqual(drawn(state), plain(provenanceDecorations(state)));
  const kinds = new Map(currentProvenance(state).map((e) => [e.node, e.kind]));
  assert.deepEqual(drawn(state), nodes(state.doc).filter((b) => b.node.isTextblock && kinds.has(b.id))
    .map((b) => ({ from: b.pos, to: b.pos + b.node.nodeSize, attrs: { 'data-provenance': kinds.get(b.id) } })));
};
const BOTH = [entry(find('First para.')), entry(find('Second para.'), 'machine-edited')];

test('off at start: nothing is built or drawn; the toggle turns the marks on and off', () => {
  let s = restore(start({ opts: {} }), BOTH);
  assert.equal(areProvenanceMarksOn(s), false);
  assert.deepEqual(drawn(s), []);
  s = ran(s, toggleProvenanceMarks);
  assert.equal(areProvenanceMarksOn(s), true);
  assert.deepEqual(shown(s), [['First para.', 'machine'], ['Second para.', 'machine-edited']]);
  s = ran(s, toggleProvenanceMarks);
  assert.equal(areProvenanceMarksOn(s), false);
  assert.deepEqual(drawn(s), []);
});

test('off, the plugin state is untouched by typing and by provenance changes', () => {
  const s = restore(start({ opts: {} }), BOTH);
  const typed = s.apply(s.tr.insertText('x', find('First para.').pos + 3));
  assert.notEqual(provenanceMarksKey.getState(s), undefined);
  assert.equal(provenanceMarksKey.getState(typed), provenanceMarksKey.getState(s));
});

test('initiallyOn: true starts on; a value that is not a boolean throws', () => {
  assert.equal(areProvenanceMarksOn(start()), true);
  assert.equal(areProvenanceMarksOn(start({ opts: { initiallyOn: false } })), false);
  for (const v of [1, 0, 'true', null, {}]) assert.throws(() => provenanceMarksPlugin({ initiallyOn: v }), /initiallyOn/);
});

test('the toggle is meta only: no step, the document and the provenance as before; no plugin, no command', () => {
  const s = restore(start(), BOTH);
  let sent = null;
  assert.equal(toggleProvenanceMarks(s, (tr) => { sent = tr; }), true);
  assert.equal(sent.steps.length, 0);
  const next = s.apply(sent);
  assert.equal(next.doc, s.doc);
  assert.deepEqual(currentProvenance(next), currentProvenance(s));
  assert.equal(toggleProvenanceMarks(s), true, 'a dry run');
  const without = start({ plugins: [provenancePlugin()] });
  assert.equal(toggleProvenanceMarks(without, () => assert.fail('dispatched')), false);
  assert.equal(areProvenanceMarksOn(without), false);
});

test('each textblock with its own entry is marked, with one attribute and no class', () => {
  const texts = ['Title', 'First para.', 'item one', 'quoted', 'code', 'c'];
  const s = restore(start(), texts.map((t, i) => entry(find(t), i % 2 ? 'machine-edited' : 'machine')));
  assert.deepEqual(shown(s), texts.map((t, i) => [t, i % 2 ? 'machine-edited' : 'machine']));
  for (const d of drawn(s)) assert.deepEqual(Object.keys(d.attrs), ['data-provenance']);
  fresh(s);
});

test('an entry on a container is neither drawn nor passed down', () => {
  const containers = nodes().filter((b) => !b.node.isTextblock);
  assert.deepEqual([...new Set(containers.map((b) => b.node.type.name))].sort(), ['blockquote', 'bullet_list', 'list_item', 'table', 'table_row']);
  const s = restore(start(), containers.map((b) => entry(b)));
  assert.equal(currentProvenance(s).length, containers.length);
  assert.deepEqual(drawn(s), []);
});

test('without provenancePlugin nothing is shown', () => {
  const s = start({ plugins: [provenanceMarksPlugin({ initiallyOn: true })] });
  assert.equal(areProvenanceMarksOn(s), true);
  assert.deepEqual(drawn(s), []);
  assert.deepEqual(drawn(s.apply(s.tr.insertText('x', find('First para.').pos + 3))), []);
});

test('typing in a machine block makes its mark machine-edited; typing in human text marks nothing', () => {
  let s = restore(start(), BOTH);
  s = s.apply(s.tr.insertText('x', find('First para.').pos + 3));
  assert.deepEqual(shown(s), [['Fixrst para.', 'machine-edited'], ['Second para.', 'machine-edited']]);
  fresh(s);
  s = s.apply(s.tr.insertText('x', find('Title').pos + 1));
  assert.equal(drawn(s).length, 2);
  fresh(s);
});

test('split, join, undo and redo: the marks equal a fresh build after each', () => {
  let s = restore(start(), BOTH);
  s = s.apply(s.tr.setSelection(TextSelection.create(s.doc, find('First para.').pos + 6)));
  s = ran(s, splitBlock);
  assert.deepEqual(shown(s), [['First', 'machine'], [' para.', 'machine'], ['Second para.', 'machine-edited']]);
  fresh(s);
  s = ran(s, joinBackward);
  assert.deepEqual(shown(s), [['First para.', 'machine'], ['Second para.', 'machine-edited']]);
  fresh(s);
  s = s.apply(s.tr.setSelection(TextSelection.create(s.doc, find('Second para.', s.doc).pos + 1)));
  s = ran(s, joinBackward);
  assert.deepEqual(shown(s), [['First para.Second para.', 'machine-edited']]);
  fresh(s);
  for (const command of [undo, redo, undo]) { s = ran(s, command); fresh(s); }
  const first = find('Second para.');
  let t = restore(start(), BOTH);
  t = t.apply(t.tr.delete(first.pos, first.pos + first.node.nodeSize));
  assert.equal(drawn(t).length, 1);
  fresh(t);
  t = ran(t, undo);
  assert.equal(drawn(t).length, 2);
  fresh(t);
});

test('machine, accept, reject and restore without a document change redraw the marks', () => {
  const [a, b] = [find('First para.'), find('Second para.')];
  const meta = (s, m) => { const n = s.apply(s.tr.setMeta(provenanceKey, m)); assert.equal(n.doc, s.doc); fresh(n); return n; };
  let s = meta(start(), { machine: { run: 'run-2', ids: [a.id, b.id] } });
  assert.deepEqual(shown(s), [['First para.', 'machine'], ['Second para.', 'machine']]);
  s = meta(s, { accept: [a.id] });
  assert.equal(drawn(s).length, 2);
  s = meta(s, { reject: [b.id] });
  assert.deepEqual(shown(s), [['First para.', 'machine']]);
  s = meta(s, { restore: [entry(b, 'machine-edited')] });
  assert.deepEqual(shown(s), [['Second para.', 'machine-edited']]);
  s = meta(s, { restore: [] });
  assert.deepEqual(shown(s), []);
});

test('turned on late, the marks show the provenance of that moment', () => {
  let s = restore(start({ opts: {} }), BOTH);
  s = s.apply(s.tr.insertText('x', find('First para.').pos + 3));
  s = ran(s, toggleProvenanceMarks);
  assert.deepEqual(shown(s), [['Fixrst para.', 'machine-edited'], ['Second para.', 'machine-edited']]);
  fresh(s);
});

// --- the shortcut --------------------------------------------------------------------------------------------
/** A key press as ProseMirror's keymap reads it. Mod is Ctrl here (jsdom's platform is no Mac). */
const press = (state, plugin, key) => {
  let next = state;
  const handled = plugin.props.handleKeyDown({ state, dispatch: (tr) => { next = state.apply(tr); } },
    { key: key.toUpperCase(), keyCode: key.toUpperCase().charCodeAt(0), ctrlKey: true, shiftKey: true, altKey: false, metaKey: false });
  return { handled, next };
};

test('the default shortcut is Mod-Shift-h; another one can be given', () => {
  assert.equal(DEFAULT_PROVENANCE_SHORTCUT, 'Mod-Shift-h');
  const s = start({ opts: {} });
  const p = provenanceMarksKey.get(s);
  const on = press(s, p, 'h');
  assert.equal(on.handled, true);
  assert.equal(areProvenanceMarksOn(on.next), true);
  assert.equal(areProvenanceMarksOn(press(on.next, p, 'h').next), false);
  assert.equal(press(s, p, 'j').handled, false);
  const other = start({ opts: { shortcut: 'Mod-Shift-j' } });
  assert.equal(press(other, provenanceMarksKey.get(other), 'j').handled, true);
  assert.equal(press(other, provenanceMarksKey.get(other), 'h').handled, false);
});

test('taken shortcuts are refused however they are written, and so is what is no shortcut', () => {
  for (const key of ['o', 'p', 'm']) {
    for (const shortcut of [`Mod-Shift-${key}`, `mod-shift-${key}`, `Shift-Mod-${key}`, `Mod-Shift-${key.toUpperCase()}`, `Ctrl-Shift-${key}`, `Cmd-Shift-${key}`, `Mod-${key.toUpperCase()}`]) {
      assert.throws(() => provenanceMarksPlugin({ shortcut }), /shortcut/, shortcut);
    }
  }
  for (const shortcut of ['', null, 7, {}]) assert.throws(() => provenanceMarksPlugin({ shortcut }), /shortcut/, String(shortcut));
  for (const shortcut of ['Mod-Alt-o', 'Mod-Shift-k', 'Mod-m']) assert.doesNotThrow(() => provenanceMarksPlugin({ shortcut }), shortcut);
});

test('in the editor: the attribute is on the elements, createEditor installs nothing, the Markdown stays', async () => {
  const ed = await createEditor({ root: document.body.appendChild(document.createElement('div')), markdown: MARKDOWN });
  try {
    const { view } = ed;
    assert.equal(provenanceMarksKey.get(view.state), undefined);
    assert.equal(provenanceKey.get(view.state), undefined);
    view.dispatch(view.state.tr.setMeta('touch', true)); // let idPlugin assign ids
    view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins, provenancePlugin(), provenanceMarksPlugin()] }));
    const before = ed.getMarkdown();
    view.dispatch(view.state.tr.setMeta(provenanceKey, { restore: [entry(find('First para.', view.state.doc)), entry(find('code', view.state.doc), 'machine-edited'), entry(find('c', view.state.doc))] }));
    const marked = () => [...view.dom.querySelectorAll('[data-provenance]')].map((e) => [e.tagName, e.getAttribute('data-provenance')]);
    assert.deepEqual(marked(), []);
    toggleProvenanceMarks(view.state, view.dispatch);
    assert.deepEqual(marked(), [['P', 'machine'], ['PRE', 'machine-edited'], ['TD', 'machine']]);
    assert.equal(ed.getMarkdown(), before);
    toggleProvenanceMarks(view.state, view.dispatch);
    assert.deepEqual(marked(), []);
    assert.equal(ed.getMarkdown(), before);
  } finally { await ed.destroy(); }
});
