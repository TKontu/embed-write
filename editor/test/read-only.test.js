// AP-08: createEditor opens through openMarkdown. A source that is not supported, or that does not
// round-trip, cannot be changed and getMarkdown() stays the source byte for byte.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

const w = setupDom();
const { createEditor, acceptProposal, showProposal, insertSectionTemplate, undo } = await import('../src/index.js');
const { serializeMarkdown } = await import('docmodel');
const { Slice } = await import('@milkdown/prose/model');
const { TextSelection, AllSelection } = await import('@milkdown/prose/state');

const mount = () => document.body.appendChild(document.createElement('div'));
const textarea = (root) => root.querySelector('textarea.md-source');
const key = (view, k, mods = {}) => {
  const ev = new w.KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true, ...mods });
  view.dom.dispatchEvent(ev);
  view.someProp('handleKeyDown', (f) => f(view, ev)); // also past the view's own editable check
};

/** Every way in that the editor offers; none may throw or change anything. */
function tryToChange(ed, root, source) {
  const { view } = ed;
  const doc = view.state.doc;
  const same = (how) => {
    assert.ok(view.state.doc.eq(doc), `${how}: document unchanged`);
    assert.equal(ed.getMarkdown(), source, `${how}: text unchanged`);
  };
  view.dispatch(view.state.tr.setSelection(new AllSelection(view.state.doc)));
  key(view, 'b', { ctrlKey: true }); same('Ctrl+B');
  key(view, '2', { ctrlKey: true }); same('Ctrl+2');
  key(view, 'Backspace'); same('Backspace');
  key(view, 'Enter'); same('Enter');
  view.dispatch(view.state.tr.setSelection(TextSelection.atStart(view.state.doc)));
  const at = view.state.selection.from;
  view.someProp('handleTextInput', (f) => f(view, at, at, 'x', () => view.state.tr.insertText('x')));
  view.dispatch(view.state.tr.insertText('typed ')); same('typing');
  const data = { 'text/plain': '# Pasted\n\n- a\n', 'text/html': '<p><b>x</b></p>' };
  const ev = { clipboardData: { getData: (t) => data[t] ?? '', types: Object.keys(data) }, preventDefault() {} };
  view.someProp('handlePaste', (f) => f(view, ev, Slice.empty)); same('paste event');
  view.pasteText('pasted text', ev); same('pasteText');
  assert.equal(acceptProposal(ed, { from: at, to: at, text: 'proposed' }), false, 'proposal refused'); same('proposal');
  const actions = [];
  const panel = showProposal(ed, { from: at, to: at, original: '', text: 'p', ops: [] }, { onAction: (a) => actions.push(a) });
  panel.querySelector('[data-action=accept]').click();
  assert.deepEqual(actions, [], 'no accept is reported'); same('proposal panel');
  insertSectionTemplate(ed, [{ id: 'a', label: 'A', headings: ['A'] }]); same('template');
  undo(ed); same('undo');
  ed.showSource(); same('source view');
  const ta = textarea(root);
  assert.equal(ta.readOnly, true);
  assert.equal(ta.value, source.replace(/\r\n/g, '\n'));
  ta.value = 'edited in source view\n'; same('source edit');
  ed.showRich(); same('back from source view');
}

const UNSUPPORTED = {
  'inline HTML span': 'A <span>inline</span> word.\n',
  'inline HTML script': 'one<script>two</script>\r\n\r\n\r\nthree',
  'inline HTML emphasis': 'A <em>soft</em> word.\n',
};
for (const [name, source] of Object.entries(UNSUPPORTED)) {
  test(`unsupported (${name}): plain read-only text with the reason`, async () => {
    const root = mount();
    const ed = await createEditor({ root, markdown: source });
    try {
      assert.equal(ed.readOnly, true);
      assert.equal(ed.parsed, false);
      assert.equal(ed.warnings.length, 1);
      assert.match(ed.warnings[0], /^Opened read-only: /);
      assert.equal(ed.isSourceView(), true, 'the source is what is shown');
      assert.equal(textarea(root).hidden, false);
      assert.equal(ed.view.dom.hidden, true);
      tryToChange(ed, root, source);
      assert.equal(ed.isSourceView(), true, 'there is no rich view to go to');
      assert.equal(ed.snapshot().markdown, source);
      assert.equal(ed.snapshot().sidecar, null);
    } finally { await ed.destroy(); }
  });
}

test('parsed but not round-tripping: shown rich, read-only, source kept byte for byte', async () => {
  const root = mount();
  // Setext heading, `+` bullets, trailing blank lines: the serializer would not give these bytes back.
  const source = 'Title\n=====\n\n+ one\n+ two\n\n\nA  word.\n\n\n';
  const ed = await createEditor({ root, markdown: source, serialize: (d) => `${serializeMarkdown(d)}\nextra\n` });
  try {
    assert.equal(ed.readOnly, true);
    assert.equal(ed.parsed, true);
    assert.match(ed.warnings.join(), /does not round-trip/);
    assert.equal(ed.isSourceView(), false);
    assert.equal(ed.view.editable, false);
    assert.match(ed.view.dom.textContent, /Title/);
    tryToChange(ed, root, source);
    assert.equal(ed.isSourceView(), false);
  } finally { await ed.destroy(); }
});

test('a supported, round-tripping source opens editable without a warning', async () => {
  const ed = await createEditor({ root: mount(), markdown: '# T\n\nOne.\n' });
  try {
    assert.equal(ed.readOnly, false);
    assert.equal(ed.parsed, true);
    assert.deepEqual(ed.warnings, []);
    ed.view.dispatch(ed.view.state.tr.insertText('New ', 1));
    assert.equal(ed.getMarkdown(), '# New T\n\nOne.\n');
  } finally { await ed.destroy(); }
});
