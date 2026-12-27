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

// ---------------------------------------------------------------------------
// VF-08 / VF-09 / UX-01 / UX-02 / EL-02: Multi-candidate switcher, hidden
// candidate counter/toggle, and non-directive default-ordering note
// ---------------------------------------------------------------------------

function makePanel(wordDelta, missingToken = null) {
  return {
    axes: [
      {
        axis: 'Move preserved',
        status: 'ok',
        value: { preserved: true, confidence: 0.9 },
        confidence: 'calibrated',
        method_link: 'docs/architecture.md#59-proposals-and-verification',
      },
      {
        axis: 'Meaning preserved',
        status: 'ok',
        value: { preserved: true, entailment: 0.92 },
        confidence: 'calibrated',
        method_link: 'docs/architecture.md#59-proposals-and-verification',
      },
      {
        axis: 'Support preserved',
        status: 'ok',
        value: {
          preserved: !missingToken,
          missing: missingToken ? { [missingToken]: 1 } : {},
          added: {},
        },
        confidence: 'deterministic-literal',
        method_link: 'docs/architecture.md#59-proposals-and-verification',
      },
      {
        axis: 'Register fit',
        status: 'ok',
        value: { distance_before: 0.5, distance_after: 0.3 },
        confidence: 'calibrated',
        method_link: 'docs/architecture.md#59-proposals-and-verification',
      },
      {
        axis: 'Grammar',
        status: 'not_available',
        value: null,
        confidence: null,
        method_link: 'docs/architecture.md#59-proposals-and-verification',
      },
      {
        axis: 'Length delta',
        status: 'ok',
        value: {
          original_words: 1,
          candidate_words: 1 + wordDelta,
          word_delta: wordDelta,
          original_chars: 3,
          candidate_chars: 3 + wordDelta * 4,
          char_delta: wordDelta * 4,
        },
        confidence: 'deterministic',
        method_link: 'docs/architecture.md#59-proposals-and-verification',
      },
    ],
    methods: ['docs/methods/llm-not-final-judge.md'],
  };
}

test('VF-08/VF-09: single-candidate backward compatibility renders no candidate switcher bar', async () => {
  const ed = await createEditor({ root: mount(), markdown: MD });
  try {
    const r = find(ed, 'cat');
    const p1 = showProposal(ed, { ...r, original: 'cat', text: 'dog', ops, panel: SAMPLE_PANEL });
    assert.equal(p1.querySelector('.proposal-candidates-bar'), null);
    assert.equal(p1.querySelector('.proposal-candidate-btn'), null);
    assert.equal(p1.querySelector('.proposal-hidden-counter'), null);
    assert.equal(p1.querySelector('.proposal-ordering-note'), null);

    // Explicit single visible candidate + 0 hidden also omits switcher bar
    const p2 = showProposal(ed, {
      ...r,
      original: 'cat',
      text: 'dog',
      ops,
      candidates: [{ text: 'dog', ops, panel: SAMPLE_PANEL, hidden: false, index: 0 }],
      hiddenCount: 0,
    });
    assert.equal(p2.querySelector('.proposal-candidates-bar'), null);
  } finally { await ed.destroy(); }
});

test('VF-09 / UX-04 / EL-02: switching candidates updates diff, verification panel, and textarea with 0 doc steps; accepting Candidate 2 applies in 1 undo step with machine provenance', async () => {
  const ed = await createEditor({ root: mount(), markdown: MD });
  try {
    ed.view.updateState(ed.view.state.reconfigure({
      plugins: [...ed.view.state.plugins, provenancePlugin()],
    }));
    let blockId = null;
    ed.view.state.doc.descendants((node) => {
      if (!blockId && node.isTextblock && node.textContent.includes('sat on the mat')) blockId = node.attrs.id;
    });
    assert.ok(blockId);

    const panel1 = makePanel(0);
    const panel2 = makePanel(2, 'num:5 kg');
    const ops1 = [{ kind: 'replace', original_text: 'cat', candidate_text: 'dog' }];
    const ops2 = [{ kind: 'replace', original_text: 'cat', candidate_text: 'hound' }];
    const calls = [];
    const r = find(ed, 'cat');
    const panel = showProposal(ed, {
      ...r,
      original: 'cat',
      text: 'dog',
      ops: ops1,
      panel: panel1,
      generationRunId: 'run-multi-cand',
      candidates: [
        { text: 'dog', ops: ops1, panel: panel1, hidden: false, index: 0 },
        { text: 'hound', ops: ops2, panel: panel2, hidden: false, index: 1 },
      ],
    }, { onAction: (a) => calls.push(a) });
    document.body.appendChild(panel);

    const bar = panel.querySelector('.proposal-candidates-bar');
    assert.ok(bar, 'candidate switcher bar must render for >1 visible candidate');
    // Bar must appear above the word-level diff
    const diffEl = panel.querySelector('.diff');
    assert.ok(diffEl);
    assert.ok(bar.compareDocumentPosition(diffEl) & window.Node.DOCUMENT_POSITION_FOLLOWING);

    const btns = [...panel.querySelectorAll('.proposal-candidate-btn')];
    assert.equal(btns.length, 2);
    assert.equal(btns[0].getAttribute('aria-pressed'), 'true');
    assert.equal(btns[1].getAttribute('aria-pressed'), 'false');
    assert.equal(btns[0].getAttribute('data-candidate-index'), '0');
    assert.equal(btns[1].getAttribute('data-candidate-index'), '1');

    // Candidate 1 shown initially
    assert.equal(panel.querySelector('.diff ins').textContent, 'dog');
    assert.equal(panel.querySelector('textarea').value, 'dog');
    assert.match(panel.querySelector('.proposal-verification-panel').textContent, /0 words/);

    // Switch to Candidate 2 -> 0 doc steps (I5)
    btns[1].click();
    assert.equal(ed.getMarkdown(), MD);
    assert.equal(undo(ed), false, 'switching candidates must create 0 undo steps');
    assert.equal(btns[0].getAttribute('aria-pressed'), 'false');
    assert.equal(btns[1].getAttribute('aria-pressed'), 'true');
    assert.equal(panel.querySelector('.diff ins').textContent, 'hound');
    assert.equal(panel.querySelector('textarea').value, 'hound');
    assert.match(panel.querySelector('.proposal-verification-panel').textContent, /\+2 words/);
    assert.match(panel.querySelector('.proposal-verification-panel').textContent, /num:5 kg/);

    // Accept Candidate 2 -> 1 undo step, machine provenance, Candidate 2 metadata in onAction
    panel.querySelector('button[data-action="accept"]').click();
    assert.equal(ed.getMarkdown(), MD.replace('cat', 'hound'));
    assert.deepEqual(provenanceOf(ed.view.state, blockId), { kind: 'machine', run: 'run-multi-cand' });
    assert.equal(calls.length, 1);
    assert.equal(calls[0].action, 'accept');
    assert.equal(calls[0].candidate, 'hound');
    assert.equal(calls[0].final, 'hound');
    assert.equal(calls[0].candidateIndex, 1);
    assert.equal(calls[0].wasHidden, false);
    assert.deepEqual(calls[0].panel, panel2);

    // Undo restores original in one step
    assert.equal(undo(ed), true);
    assert.equal(ed.getMarkdown(), MD);
  } finally { await ed.destroy(); }
});

test('VF-08: hidden-candidate counter, Show hidden / Hide filtered toggle, inspecting hidden candidate, and all-hidden disables Accept while keeping Escape reject working', async () => {
  const ed = await createEditor({ root: mount(), markdown: MD });
  try {
    const panelVis = makePanel(0);
    const panelHid = makePanel(3);
    const opsVis = [{ kind: 'replace', original_text: 'cat', candidate_text: 'dog' }];
    const opsHid = [{ kind: 'replace', original_text: 'cat', candidate_text: 'dragon' }];
    const calls = [];
    const r = find(ed, 'cat');

    // Case A: 1 visible + 1 hidden
    const panel = showProposal(ed, {
      ...r,
      original: 'cat',
      text: 'dog',
      ops: opsVis,
      panel: panelVis,
      candidates: [
        { text: 'dog', ops: opsVis, panel: panelVis, hidden: false, index: 0 },
        {
          text: 'dragon',
          ops: opsHid,
          panel: panelHid,
          hidden: true,
          filterReason: 'meaning_preservation_below_threshold',
          index: 1,
        },
      ],
      hiddenCount: 1,
    }, { onAction: (a) => calls.push(a) });
    document.body.appendChild(panel);

    const counter = panel.querySelector('.proposal-hidden-counter');
    assert.ok(counter);
    assert.match(counter.textContent, /1 hidden/i);

    const toggle = panel.querySelector('.proposal-hidden-toggle');
    assert.ok(toggle);
    assert.equal(toggle.getAttribute('aria-expanded'), 'false');
    assert.equal(panel.querySelectorAll('.proposal-candidate-btn[data-hidden="true"]').length, 0);

    // Reveal hidden candidates -> 0 doc steps
    toggle.click();
    assert.equal(toggle.getAttribute('aria-expanded'), 'true');
    assert.match(toggle.textContent, /Hide filtered/i);
    const hiddenBtns = [...panel.querySelectorAll('.proposal-candidate-btn[data-hidden="true"]')];
    assert.equal(hiddenBtns.length, 1);
    assert.match(hiddenBtns[0].textContent, /meaning_preservation_below_threshold/);

    // Select hidden candidate -> diff, panel, textarea switch with 0 doc steps
    hiddenBtns[0].click();
    assert.equal(ed.getMarkdown(), MD);
    assert.equal(panel.querySelector('.diff ins').textContent, 'dragon');
    assert.equal(panel.querySelector('textarea').value, 'dragon');
    assert.match(panel.querySelector('.proposal-verification-panel').textContent, /\+3 words/);

    // Hide filtered again -> falls back cleanly to first visible candidate
    toggle.click();
    assert.equal(toggle.getAttribute('aria-expanded'), 'false');
    assert.equal(panel.querySelectorAll('.proposal-candidate-btn[data-hidden="true"]').length, 0);
    assert.equal(panel.querySelector('.diff ins').textContent, 'dog');
    assert.equal(panel.querySelector('textarea').value, 'dog');

    // Reveal again, select hidden candidate, and accept -> wasHidden: true
    toggle.click();
    panel.querySelector('.proposal-candidate-btn[data-hidden="true"]').click();
    panel.querySelector('button[data-action="accept"]').click();
    assert.equal(ed.getMarkdown(), MD.replace('cat', 'dragon'));
    assert.equal(calls.length, 1);
    assert.equal(calls[0].candidate, 'dragon');
    assert.equal(calls[0].candidateIndex, 1);
    assert.equal(calls[0].wasHidden, true);
    assert.deepEqual(calls[0].panel, panelHid);

    // Restore original for Case B
    assert.equal(undo(ed), true);
    assert.equal(ed.getMarkdown(), MD);

    // Case B: All candidates hidden -> Accept disabled until revealed & selected; Escape reject always enabled
    const callsAllHidden = [];
    const r2 = find(ed, 'cat');
    const allHiddenPanel = showProposal(ed, {
      ...r2,
      original: 'cat',
      text: '',
      ops: [],
      candidates: [
        {
          text: 'dragon',
          ops: opsHid,
          panel: panelHid,
          hidden: true,
          filterReason: 'meaning_preservation_below_threshold',
          index: 0,
        },
      ],
      hiddenCount: 1,
    }, { onAction: (a) => callsAllHidden.push(a) });
    document.body.appendChild(allHiddenPanel);

    const acceptBtn = allHiddenPanel.querySelector('button[data-action="accept"]');
    const rejectBtn = allHiddenPanel.querySelector('button[data-action="reject"]');
    assert.equal(acceptBtn.disabled, true, 'Accept must be disabled when all candidates are hidden');
    assert.equal(rejectBtn.disabled, false, 'Reject must remain enabled when all candidates are hidden');
    assert.match(allHiddenPanel.textContent, /All candidates hidden/i);

    // Ctrl+Enter must not accept while Accept is disabled
    key(allHiddenPanel, { key: 'Enter', ctrlKey: true });
    assert.equal(callsAllHidden.length, 0);
    assert.equal(ed.getMarkdown(), MD);

    // Escape rejects cleanly
    key(allHiddenPanel, { key: 'Escape' });
    assert.equal(callsAllHidden.length, 1);
    assert.equal(callsAllHidden[0].action, 'reject');
    assert.equal(ed.getMarkdown(), MD);
  } finally { await ed.destroy(); }
});

test('VF-09 / D-197 / I3 / I8: ordering note is non-directive, zero banned words, zero inline styles, XSS-safe textContent', async () => {
  const ed = await createEditor({ root: mount(), markdown: MD });
  try {
    const r = find(ed, 'cat');
    const ops1 = [{ kind: 'replace', original_text: 'cat', candidate_text: 'dog' }];
    const ops2 = [{ kind: 'replace', original_text: 'cat', candidate_text: 'fox' }];

    // Default ordering note
    const pDefault = showProposal(ed, {
      ...r,
      original: 'cat',
      text: 'dog',
      ops: ops1,
      candidates: [
        { text: 'dog', ops: ops1, hidden: false, index: 0 },
        { text: 'fox', ops: ops2, hidden: false, index: 1 },
      ],
    });
    const noteEl = pDefault.querySelector('.proposal-ordering-note');
    assert.ok(noteEl, 'ordering note must render for >1 visible candidate');
    assert.match(noteEl.textContent, /not a verdict/i);
    assert.equal(/quality|score|coherence|correct|should|must|recommend|best|fix|wrong/i.test(noteEl.textContent), false);

    // Custom ordering note + filterReason XSS safety + zero inline styles
    const pXss = showProposal(ed, {
      ...r,
      original: 'cat',
      text: 'dog',
      ops: ops1,
      orderingNote: '<img src=x onerror=alert(1)> default order, not a verdict',
      candidates: [
        { text: 'dog', ops: ops1, hidden: false, index: 0 },
        { text: 'fox', ops: ops2, hidden: true, filterReason: '<script>alert(1)</script>', index: 1 },
      ],
      hiddenCount: 1,
    });
    pXss.querySelector('.proposal-hidden-toggle').click();
    assert.equal(pXss.querySelectorAll('img, script').length, 0);
    assert.match(pXss.querySelector('.proposal-ordering-note').textContent, /<img src=x onerror=alert\(1\)>/);
    const inlineStyled = [pXss, ...pXss.querySelectorAll('*')].filter((n) => Boolean(n.getAttribute('style')));
    assert.equal(inlineStyled.length, 0, 'zero inline styles allowed (I3)');
  } finally { await ed.destroy(); }
});
