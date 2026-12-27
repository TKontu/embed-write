// UX-02: showProposal panel — diff visible before action; accept / edit / reject (Escape) once.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { createEditor, acceptProposal, showProposal, undo } = await import('../src/index.js');
const { renderVerificationPanel } = await import('../src/proposal.js');
const { provenanceOf, provenancePlugin } = await import('docmodel');

const MD = '# Title\n\nThe cat sat on the mat.\n';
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
// Rows as service/word_diff.py would emit for 'cat' -> 'dog'.
const ops = [{ kind: 'replace', original_text: 'cat', candidate_text: 'dog' }];

async function setup() {
  const ed = await createEditor({ root: mount(), markdown: MD });
  const calls = [];
  const panel = showProposal(ed, { ...find(ed, 'cat'), original: 'cat', text: 'dog', ops },
    { onAction: (a) => calls.push(a) });
  document.body.appendChild(panel);
  const q = (s) => panel.querySelector(s);
  return { ed, calls, panel, q, accept: q('button[data-action="accept"]'),
    reject: q('button[data-action="reject"]'), field: q('textarea') };
}
const key = (el, init) => el.dispatchEvent(new window.KeyboardEvent('keydown', { bubbles: true, ...init }));

test('diff is rendered in the panel before any action', async () => {
  const { ed, panel, q, field, calls } = await setup();
  try {
    assert.equal(q('del').textContent, 'cat');
    assert.equal(q('ins').textContent, 'dog');
    assert.equal(field.value, 'dog');
    assert.equal(ed.getMarkdown(), MD);
    assert.equal(calls.length, 0);
    assert.ok(panel.isConnected);
  } finally { await ed.destroy(); }
});

test('Accept applies the candidate and reports accept', async () => {
  const { ed, accept, calls } = await setup();
  try {
    const r = find(ed, 'cat');
    accept.click();
    assert.equal(ed.getMarkdown(), MD.replace('cat', 'dog'));
    assert.deepEqual(calls, [{ action: 'accept', original: 'cat', candidate: 'dog', final: 'dog', ...r }]);
  } finally { await ed.destroy(); }
});

test('edit then Accept applies the edited text and reports edit', async () => {
  const { ed, accept, field, calls } = await setup();
  try {
    field.value = 'bird';
    accept.click();
    assert.equal(ed.getMarkdown(), MD.replace('cat', 'bird'));
    assert.equal(calls.length, 1);
    assert.equal(calls[0].action, 'edit');
    assert.equal(calls[0].candidate, 'dog');
    assert.equal(calls[0].final, 'bird');
  } finally { await ed.destroy(); }
});

test('Reject button leaves the document unchanged', async () => {
  const { ed, reject, calls } = await setup();
  try {
    reject.click();
    assert.equal(ed.getMarkdown(), MD);
    assert.equal(calls.length, 1);
    assert.equal(calls[0].action, 'reject');
    assert.equal(calls[0].final, null);
  } finally { await ed.destroy(); }
});

test('a single Escape inside the panel rejects', async () => {
  const { ed, field, calls } = await setup();
  try {
    key(field, { key: 'Escape' });
    assert.equal(ed.getMarkdown(), MD);
    assert.deepEqual(calls.map((c) => c.action), ['reject']);
  } finally { await ed.destroy(); }
});

test('Ctrl+Enter accepts', async () => {
  const { ed, field, calls } = await setup();
  try {
    key(field, { key: 'Enter', ctrlKey: true });
    assert.equal(ed.getMarkdown(), MD.replace('cat', 'dog'));
    assert.deepEqual(calls.map((c) => c.action), ['accept']);
  } finally { await ed.destroy(); }
});

test('a second action after the first does nothing', async () => {
  const { ed, accept, reject, field, calls, panel } = await setup();
  try {
    accept.click();
    accept.click();
    reject.click();
    key(field, { key: 'Escape' });
    assert.equal(calls.length, 1);
    assert.equal(ed.getMarkdown(), MD.replace('cat', 'dog'));
    assert.equal(panel.isConnected, false);
  } finally { await ed.destroy(); }
});

test('accept then undo restores the original markdown exactly', async () => {
  const { ed, accept } = await setup();
  try {
    accept.click();
    assert.equal(undo(ed), true);
    assert.equal(ed.getMarkdown(), MD);
  } finally { await ed.destroy(); }
});

const SAMPLE_PANEL = {
  axes: [
    {
      axis: 'Move preserved',
      status: 'not_available',
      value: null,
      confidence: null,
      method_link: 'docs/architecture.md#59-proposals-and-verification',
      implementation: null,
      note: 'no implementation yet (VF-01)',
    },
    {
      axis: 'Meaning preserved',
      status: 'not_available',
      value: null,
      confidence: null,
      method_link: 'docs/architecture.md#59-proposals-and-verification',
      implementation: null,
      note: 'no implementation yet (VF-02)',
    },
    {
      axis: 'Support preserved',
      status: 'ok',
      value: { preserved: false, missing: { 'num:5 kg': 1 }, added: { 'num:6 kg': 1 } },
      confidence: 'deterministic-literal',
      method_link: 'docs/architecture.md#59-proposals-and-verification',
      implementation: 'service/support_check.py',
      note: 'literal token diff only',
    },
    {
      axis: 'Register fit',
      status: 'not_available',
      value: null,
      confidence: null,
      method_link: 'docs/architecture.md#59-proposals-and-verification',
      implementation: null,
      note: 'no implementation yet (VF-04)',
    },
    {
      axis: 'Grammar',
      status: 'not_available',
      value: null,
      confidence: null,
      method_link: 'docs/architecture.md#59-proposals-and-verification',
      implementation: null,
      note: 'no implementation yet (VF-05)',
    },
    {
      axis: 'Length delta',
      status: 'ok',
      value: {
        original_words: 10,
        candidate_words: 12,
        word_delta: 2,
        word_ratio: 1.2,
        original_chars: 50,
        candidate_chars: 58,
        char_delta: 8,
        char_ratio: 1.16,
      },
      confidence: 'deterministic',
      method_link: 'docs/architecture.md#59-proposals-and-verification',
      implementation: 'service/length_delta.py',
      note: 'reported counts and deltas',
    },
  ],
  methods: ['docs/methods/llm-not-final-judge.md'],
};

test('VF-07: renderVerificationPanel renders all 6 §5.9 axes, VF-11 methods, zero inline styles, zero mutation controls, and XSS-safe textContent', () => {
  assert.equal(typeof renderVerificationPanel, 'function');
  const xssPanel = {
    ...SAMPLE_PANEL,
    axes: SAMPLE_PANEL.axes.map((a) => (
      a.axis === 'Support preserved'
        ? {
            ...a,
            value: { preserved: false, missing: { '<img src=x onerror=alert(1)>': 1 }, added: {} },
            method_link: '<script>alert(1)</script>docs/architecture.md#59-proposals-and-verification',
          }
        : a
    )),
    methods: ['docs/methods/llm-not-final-judge.md', '<b>unsafe</b>'],
  };

  const el = renderVerificationPanel(xssPanel, document);
  assert.equal(el.className, 'proposal-verification-panel');

  const rows = [...el.querySelectorAll('.proposal-axis')];
  assert.equal(rows.length, 6);
  assert.deepEqual(
    rows.map((r) => r.getAttribute('data-axis')),
    ['Move preserved', 'Meaning preserved', 'Support preserved', 'Register fit', 'Grammar', 'Length delta'],
  );
  assert.deepEqual(
    rows.map((r) => r.getAttribute('data-status')),
    ['not_available', 'not_available', 'ok', 'not_available', 'not_available', 'ok'],
  );

  // Support preserved & Length delta values rendered human-readably
  const supportRow = rows[2];
  assert.match(supportRow.querySelector('.proposal-axis-value').textContent, /missing/i);
  assert.match(supportRow.querySelector('.proposal-axis-value').textContent, /<img src=x onerror=alert\(1\)>/);
  assert.equal(supportRow.querySelector('.proposal-axis-confidence').textContent, 'deterministic-literal');

  const lengthRow = rows[5];
  assert.match(lengthRow.querySelector('.proposal-axis-value').textContent, /\+2 words/);
  assert.match(lengthRow.querySelector('.proposal-axis-value').textContent, /\+8 chars/);
  assert.equal(lengthRow.querySelector('.proposal-axis-confidence').textContent, 'deterministic');

  // 4 gated axes show not available
  for (const idx of [0, 1, 3, 4]) {
    assert.match(rows[idx].querySelector('.proposal-axis-value').textContent, /not available/i);
  }

  // VF-11 methods reference rendered as plain text
  const methodsEl = el.querySelector('.proposal-verification-methods');
  assert.ok(methodsEl);
  assert.match(methodsEl.textContent, /docs\/methods\/llm-not-final-judge\.md/);

  // Zero innerHTML/XSS injection, zero mutation controls (I5), zero inline styles (I3), zero banned I8 words
  assert.equal(el.querySelectorAll('img, script, b, button, input, textarea, select, a').length, 0);
  const inlineStyled = [el, ...el.querySelectorAll('*')].filter((n) => Boolean(n.getAttribute('style')));
  assert.equal(inlineStyled.length, 0);
  assert.equal(/quality|score|coherence|correct/i.test(el.textContent), false);
  assert.equal(/\bundefined\b/.test(el.textContent), false);
});

test('VF-07: showProposal renders verification panel when proposal.panel is provided and omits it when absent', async () => {
  const ed = await createEditor({ root: mount(), markdown: MD });
  try {
    const r = find(ed, 'cat');
    const withoutPanel = showProposal(ed, { ...r, original: 'cat', text: 'dog', ops });
    assert.equal(withoutPanel.querySelector('.proposal-verification-panel'), null);

    const withPanel = showProposal(ed, { ...r, original: 'cat', text: 'dog', ops, panel: SAMPLE_PANEL });
    const vp = withPanel.querySelector('.proposal-verification-panel');
    assert.ok(vp, 'verification panel must render when proposal.panel is provided');
    assert.equal(vp.querySelectorAll('.proposal-axis').length, 6);
    assert.match(vp.textContent, /docs\/methods\/llm-not-final-judge\.md/);
    assert.equal(ed.getMarkdown(), MD);
  } finally { await ed.destroy(); }
});

test('PR #1999 nit: renderVerificationPanel handles nullish and malformed axis entries safely without throwing', () => {
  const malformedPanel = {
    axes: [
      null,
      undefined,
      {},
      { axis: 'Move preserved' },
      { axis: 'Support preserved', status: 'ok', value: null },
      42,
    ],
    methods: ['docs/methods/llm-not-final-judge.md'],
  };
  const el = renderVerificationPanel(/** @type {any} */ (malformedPanel), document);
  const rows = [...el.querySelectorAll('.proposal-axis')];
  assert.equal(rows.length, 6);
  for (const row of rows) {
    assert.equal(row.querySelector('.proposal-axis-value')?.textContent, 'not available');
  }
  assert.equal(/\bundefined\b/.test(el.textContent ?? ''), false);
});

test('EL-02 / UX-04: acceptProposal and showProposal tag machine / machine-edited provenance in one undo step while staying backward-compatible', async () => {
  const ed = await createEditor({ root: mount(), markdown: MD });
  try {
    ed.view.updateState(ed.view.state.reconfigure({
      plugins: [...ed.view.state.plugins, provenancePlugin()],
    }));
    const blockIdOfCat = () => {
      let id = null;
      ed.view.state.doc.descendants((node) => {
        if (!id && node.isTextblock && node.textContent.includes('sat on the mat')) id = node.attrs.id;
      });
      return id;
    };
    const id = blockIdOfCat();
    assert.ok(id);

    // Backward-compatible call without provenance leaves block human
    const r0 = find(ed, 'cat');
    assert.equal(acceptProposal(ed, { ...r0, text: 'fox' }), true);
    assert.deepEqual(provenanceOf(ed.view.state, id), { kind: 'human', run: null });
    assert.equal(undo(ed), true);
    assert.equal(ed.getMarkdown(), MD);

    // Accept via showProposal with generationRunId -> 'machine' in 1 undo step
    const r1 = find(ed, 'cat');
    const p1 = showProposal(ed, { ...r1, original: 'cat', text: 'dog', ops, generationRunId: 'run-el02-accept' });
    document.body.appendChild(p1);
    p1.querySelector('button[data-action="accept"]').click();
    assert.equal(ed.getMarkdown(), MD.replace('cat', 'dog'));
    assert.deepEqual(provenanceOf(ed.view.state, id), { kind: 'machine', run: 'run-el02-accept' });
    assert.equal(undo(ed), true);
    assert.equal(ed.getMarkdown(), MD);

    // Edit-then-accept via showProposal with generationRunId -> 'machine-edited' in 1 undo step
    const r2 = find(ed, 'cat');
    const p2 = showProposal(ed, { ...r2, original: 'cat', text: 'dog', ops, generationRunId: 'run-el02-edit' });
    document.body.appendChild(p2);
    p2.querySelector('textarea').value = 'owl';
    p2.querySelector('button[data-action="accept"]').click();
    assert.equal(ed.getMarkdown(), MD.replace('cat', 'owl'));
    assert.deepEqual(provenanceOf(ed.view.state, id), { kind: 'machine-edited', run: 'run-el02-edit' });
    assert.equal(undo(ed), true);
    assert.equal(ed.getMarkdown(), MD);
  } finally { await ed.destroy(); }
});
