// @ts-check
// R313/A913 (VF-08, VF-09, UX-01, UX-02, EL-02, I3, I5, I7, I8, DE-17):
// End-to-end jsdom app.js multi-candidate wiring tests + CSS token compliance check.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { TextSelection } from '@milkdown/prose/state';
import { setupDom } from './dom.js';
import { undo } from '../src/index.js';

const DEMO_DIR = fileURLToPath(new URL('../demo/', import.meta.url));
const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const LEGEND = JSON.parse(readFileSync(join(DATA_DIR, 'legend.json'), 'utf8'));
const GENRE = JSON.parse(readFileSync(join(DATA_DIR, 'genre.json'), 'utf8'));
const REAL_FETCH = globalThis.fetch;

const FORBIDDEN_I8_KEY_RE = /quality_score|overall_score|combined_score|aggregate_score|composite_score|total_score|weighted_sum|score_mean/i;

const jsonRes = (body, status = 200) => new Response(JSON.stringify(body), {
  status,
  headers: { 'content-type': 'application/json' },
});
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

function currentBodyHtml() {
  const html = readFileSync(join(DEMO_DIR, 'index.html'), 'utf8');
  return /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');
}

function findTextRange(doc, needle) {
  let found = null;
  doc.descendants((node, pos) => {
    if (!found && node.isTextblock) {
      const idx = node.textContent.indexOf(needle);
      if (idx >= 0) {
        found = { from: pos + 1 + idx, to: pos + 1 + idx + needle.length };
      }
    }
  });
  return found;
}

function pressModShiftP(view) {
  const isMac = /Mac|iP(hone|ad|od)/.test(navigator.platform);
  const event = new window.KeyboardEvent('keydown', {
    key: 'P',
    code: 'KeyP',
    keyCode: 80,
    shiftKey: true,
    ctrlKey: !isMac,
    metaKey: isMac,
    bubbles: true,
    cancelable: true,
  });
  return view.someProp('handleKeyDown', (f) => f(view, event));
}

function makeCandidatePanel(wordDelta, entailment, missingToken = null) {
  return {
    axes: [
      {
        axis: 'Move preserved',
        status: 'ok',
        value: { preserved: true, confidence: 0.91 },
        confidence: 'calibrated',
        method_link: 'docs/architecture.md#59-proposals-and-verification',
      },
      {
        axis: 'Meaning preserved',
        status: 'ok',
        value: { preserved: entailment >= 0.7, entailment },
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
        value: { distance_before: 0.45, distance_after: 0.28 },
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
          original_words: 6,
          candidate_words: 6 + wordDelta,
          word_delta: wordDelta,
          original_chars: 48,
          candidate_chars: 48 + wordDelta * 5,
          char_delta: wordDelta * 5,
        },
        confidence: 'deterministic',
        method_link: 'docs/architecture.md#59-proposals-and-verification',
      },
    ],
    methods: ['docs/methods/llm-not-final-judge.md'],
  };
}

async function bootMultiCandidateDemo(caseTag, proposalPayloadBuilder) {
  setupDom({ url: 'http://localhost/?autosave=0&watch=0' });
  if (window.Range && !window.Range.prototype.getClientRects) {
    window.Range.prototype.getClientRects = () => /** @type {any} */ ({ length: 0, item: () => null, [Symbol.iterator]: function* () {} });
    window.Range.prototype.getBoundingClientRect = () => /** @type {any} */ ({ top: 0, left: 0, right: 0, bottom: 0, width: 0, height: 0 });
  }
  if (window.Element && !window.Element.prototype.getClientRects) {
    window.Element.prototype.getClientRects = () => /** @type {any} */ ({ length: 0, item: () => null, [Symbol.iterator]: function* () {} });
  }
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = currentBodyHtml();

  const samples = {
    'alpha.md': '# Alpha Report\n\nInitial synthetic paragraph for testing proposals.\n',
  };
  const postedEditLogs = [];

  globalThis.fetch = async (url, init) => {
    const parsed = new URL(String(url), 'http://localhost');
    const pathname = parsed.pathname;
    const method = (init?.method ?? 'GET').toUpperCase();

    if (pathname === '/api/legend') return jsonRes(LEGEND);
    if (pathname === '/api/genre') return jsonRes(GENRE);
    if (pathname === '/api/samples') return jsonRes({ samples: Object.keys(samples) });
    if (pathname === '/api/proposals/status') return jsonRes({ enabled: true });
    if (pathname === '/api/proposals' && method === 'POST') {
      const body = JSON.parse(String(init?.body ?? '{}'));
      return jsonRes(proposalPayloadBuilder(body));
    }
    if (pathname === '/api/edit-log') {
      if (method === 'GET') {
        return jsonRes({ schema_version: 1, count: postedEditLogs.length, entries: postedEditLogs });
      }
      if (method === 'POST') {
        const entry = JSON.parse(String(init?.body ?? '{}'));
        postedEditLogs.push(entry);
        return jsonRes({ id: postedEditLogs.length, count: postedEditLogs.length }, 201);
      }
    }
    if (pathname.startsWith('/api/sample/')) {
      const name = decodeURIComponent(pathname.slice('/api/sample/'.length));
      if (name in samples) return new Response(samples[name], { status: 200 });
      return jsonRes({ error: 'not found' }, 404);
    }
    if (pathname.startsWith('/api/sidecar/')) return new Response(null, { status: 204 });
    if (pathname.startsWith('/api/moves/')) return jsonRes([{ block: 1, move: 'context' }]);
    if (pathname.startsWith('/api/corrections/')) return jsonRes([]);
    return jsonRes({ error: 'not found' }, 404);
  };

  const { demoState } = await import(`../demo/app.js?${caseTag}`);
  for (let i = 0; i < 300 && !(demoState.editor && /^Loaded/.test(document.getElementById('status')?.textContent ?? '')); i += 1) {
    await wait(10);
  }
  await wait(40);
  assert.ok(demoState.editor, `editor should mount (${caseTag})`);

  return {
    demoState,
    postedEditLogs,
    cleanup: () => { globalThis.fetch = REAL_FETCH; },
  };
}

test('VF-08/VF-09/EL-02 app.js wiring: multi-candidate switcher, revealing hidden candidate (0 doc steps), and accepting Candidate 2 logs Candidate 2 text and VF-07 panel_values', async () => {
  const panel1 = makeCandidatePanel(0, 0.94);
  const panel2 = makeCandidatePanel(3, 0.89, 'num:12%');
  const panelHidden = makeCandidatePanel(-2, 0.41);

  const ctx = await bootMultiCandidateDemo('vf08-vf09-multi-cand', (body) => ({
    from: body.from,
    to: body.to,
    original: body.text,
    candidate: 'Candidate one revised paragraph.',
    ops: [{ kind: 'replace', original_text: body.text, candidate_text: 'Candidate one revised paragraph.' }],
    panel: panel1,
    generation_run_id: 'run-vf08-09-e2e',
    hidden_count: 1,
    ordering_note: 'Default order by move and register fit, not a verdict.',
    candidates: [
      {
        index: 0,
        text: 'Candidate one revised paragraph.',
        ops: [{ kind: 'replace', original_text: body.text, candidate_text: 'Candidate one revised paragraph.' }],
        panel: panel1,
        hidden: false,
      },
      {
        index: 1,
        text: 'Candidate two alternative phrasing.',
        ops: [{ kind: 'replace', original_text: body.text, candidate_text: 'Candidate two alternative phrasing.' }],
        panel: panel2,
        hidden: false,
      },
      {
        index: 2,
        text: 'Hidden candidate drifting meaning.',
        ops: [{ kind: 'replace', original_text: body.text, candidate_text: 'Hidden candidate drifting meaning.' }],
        panel: panelHidden,
        hidden: true,
        filterReason: 'meaning_preservation_below_threshold',
      },
    ],
  }));

  try {
    const { demoState, postedEditLogs } = ctx;
    const view = demoState.editor.view;
    const origMd = demoState.editor.getMarkdown();
    const range = findTextRange(view.state.doc, 'Initial synthetic paragraph for testing proposals.');
    assert.ok(range);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));

    pressModShiftP(view);
    for (let i = 0; i < 150 && !demoState.activeProposalPanel; i += 1) await wait(10);
    const panel = demoState.activeProposalPanel;
    assert.ok(panel, 'proposal panel must mount');

    // Verify switcher bar, ordering note, and hidden counter
    assert.ok(panel.querySelector('.proposal-candidates-bar'));
    assert.match(panel.querySelector('.proposal-ordering-note')?.textContent ?? '', /not a verdict/i);
    assert.match(panel.querySelector('.proposal-hidden-counter')?.textContent ?? '', /1 hidden/i);

    // Reveal hidden candidate -> 0 doc steps (I5)
    const toggle = /** @type {HTMLButtonElement} */ (panel.querySelector('.proposal-hidden-toggle'));
    assert.ok(toggle);
    toggle.click();
    const hiddenBtn = /** @type {HTMLButtonElement} */ (panel.querySelector('.proposal-candidate-btn[data-hidden="true"]'));
    assert.ok(hiddenBtn, 'hidden candidate button must appear after clicking Show hidden');
    hiddenBtn.click();
    assert.equal(demoState.editor.getMarkdown(), origMd);
    assert.equal(undo(demoState.editor), false, 'revealing and inspecting hidden candidate must create 0 doc steps');
    assert.equal(/** @type {HTMLTextAreaElement} */ (panel.querySelector('textarea')).value, 'Hidden candidate drifting meaning.');

    // Switch to Candidate 2 -> 0 doc steps -> Accept -> edit-log records Candidate 2 text + Candidate 2 VF-07 panel_values
    const cand2Btn = /** @type {HTMLButtonElement} */ (panel.querySelector('.proposal-candidate-btn[data-candidate-index="1"]'));
    assert.ok(cand2Btn);
    cand2Btn.click();
    assert.equal(demoState.editor.getMarkdown(), origMd);
    assert.equal(undo(demoState.editor), false);

    /** @type {HTMLButtonElement} */ (panel.querySelector('button[data-action="accept"]')).click();
    await demoState.flushEditLog();

    assert.ok(demoState.editor.getMarkdown().includes('Candidate two alternative phrasing.'));
    assert.equal(postedEditLogs.length, 1);
    const log = postedEditLogs[0];
    assert.equal(log.action, 'accept');
    assert.equal(log.candidate, 'Candidate two alternative phrasing.');
    assert.equal(log.final_text, 'Candidate two alternative phrasing.');
    assert.equal(log.generation_run_id, 'run-vf08-09-e2e');
    assert.equal(log.panel_values['Length delta']?.value?.word_delta, 3);
    assert.equal(log.panel_values['Support preserved']?.value?.preserved, false);
    assert.deepEqual(log.panel_values['Support preserved']?.value?.missing, { 'num:12%': 1 });
    assert.equal(FORBIDDEN_I8_KEY_RE.test(JSON.stringify(log)), false);
  } finally {
    ctx.cleanup();
  }
});

test('PR #2003 nit #1: hiddenCount > 0 with zero hidden candidate objects renders counter without no-op Show hidden button or empty group', async () => {
  const panel1 = makeCandidatePanel(0, 0.93);
  const ctx = await bootMultiCandidateDemo('pr2003-nit1-hidden-count-only', (body) => ({
    from: body.from,
    to: body.to,
    original: body.text,
    candidate: 'Candidate one revised paragraph.',
    ops: [{ kind: 'replace', original_text: body.text, candidate_text: 'Candidate one revised paragraph.' }],
    panel: panel1,
    generation_run_id: 'run-pr2003-nit1',
    hidden_count: 2,
    ordering_note: 'Default order by move and register fit, not a verdict.',
    candidates: [
      {
        index: 0,
        text: 'Candidate one revised paragraph.',
        ops: [{ kind: 'replace', original_text: body.text, candidate_text: 'Candidate one revised paragraph.' }],
        panel: panel1,
        hidden: false,
      },
    ],
  }));

  try {
    const { demoState } = ctx;
    const view = demoState.editor.view;
    const range = findTextRange(view.state.doc, 'Initial synthetic paragraph for testing proposals.');
    assert.ok(range);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));

    pressModShiftP(view);
    for (let i = 0; i < 150 && !demoState.activeProposalPanel; i += 1) await wait(10);
    const panel = demoState.activeProposalPanel;
    assert.ok(panel, 'proposal panel must mount');

    const counter = panel.querySelector('.proposal-hidden-counter');
    assert.ok(counter, '.proposal-hidden-counter must render when hiddenCount > 0');
    assert.equal(counter.textContent, '2 hidden (meaning preservation)');
    assert.equal(panel.querySelector('.proposal-hidden-toggle'), null, 'must NOT render no-op Show hidden button when zero hidden candidate objects are present');
    assert.equal(panel.querySelector('.proposal-hidden-group'), null, 'must NOT render empty .proposal-hidden-group when zero hidden candidate objects are present');
  } finally {
    ctx.cleanup();
  }
});

test('DE-17 CSS token compliance: new .proposal-* rules in editor/demo/demo.css contain zero literal hex/rgb/hsl colours', () => {
  const css = readFileSync(join(DEMO_DIR, 'demo.css'), 'utf8');
  const requiredSelectors = [
    '.proposal-candidates-bar',
    '.proposal-candidate-btn',
    '.proposal-candidate-btn[aria-pressed="true"]',
    '.proposal-candidate-btn[data-hidden="true"]',
    '.proposal-hidden-counter',
    '.proposal-hidden-toggle',
    '.proposal-hidden-group',
    '.proposal-ordering-note',
  ];
  for (const sel of requiredSelectors) {
    assert.ok(css.includes(sel), `demo.css must define selector ${sel}`);
  }
  // Extract the proposal CSS section starting at .proposal-mount[hidden]
  const startIdx = css.indexOf('.proposal-mount[hidden]');
  assert.ok(startIdx >= 0, 'proposal CSS section must exist in demo.css');
  const proposalCss = css.slice(startIdx);
  assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(proposalCss), false, 'proposal CSS must not contain literal hex colours');
  assert.equal(/\brgba?\s*\(/i.test(proposalCss), false, 'proposal CSS must not contain literal rgb()/rgba() colours');
  assert.equal(/\bhsla?\s*\(/i.test(proposalCss), false, 'proposal CSS must not contain literal hsl()/hsla() colours');
});
