// @ts-check
// R313/A952 (D-216 Milestone N1): TDD unit tests for the framework-free
// completed-sentence-only writing-mode engine (editor/src/writing-mode.js).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_TIMINGS,
  SENTENCE_STATES,
  WRITING_MODE_TRIGGERS,
  createWritingModeController,
  splitCompletedSentences,
} from '../src/index.js';
import { endsWithTerminalPunctuation } from '../src/writing-mode.js';
import { createLiveAnalysisClient, selectParagraphGuidingNote } from '../demo/live-analysis.js';

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------------------------------------------------------------------------
// 1. splitCompletedSentences
// ---------------------------------------------------------------------------

test('splitCompletedSentences ignores academic abbreviations and decimals', () => {
  const cases = [
    [
      'See Fig. 1 and Eq. 2 in Sec. 3 for details. The next sentence follows.',
      ['See Fig. 1 and Eq. 2 in Sec. 3 for details.', 'The next sentence follows.'],
      null,
    ],
    [
      'As shown in Ref. 4 and Tab. 1, Smith et al. found 0.95 precision. Another finding holds.',
      ['As shown in Ref. 4 and Tab. 1, Smith et al. found 0.95 precision.', 'Another finding holds.'],
      null,
    ],
    [
      'Common methods (e.g. regression, i.e. linear fits, cf. ridge vs. lasso, etc.) work well. Done!',
      ['Common methods (e.g. regression, i.e. linear fits, cf. ridge vs. lasso, etc.) work well.', 'Done!'],
      null,
    ],
    [
      'Dr. A. B. Smith and Prof. J. Doe edited Vol. 12, No. 3 of the journal. Is it ready?',
      ['Dr. A. B. Smith and Prof. J. Doe edited Vol. 12, No. 3 of the journal.', 'Is it ready?'],
      null,
    ],
    [
      'The F1 reached 0.95. Then we tested 1.25 on held-out data.',
      ['The F1 reached 0.95.', 'Then we tested 1.25 on held-out data.'],
      null,
    ],
  ];

  for (const [input, expectedCompleted, expectedIncomplete] of cases) {
    const res = splitCompletedSentences(input);
    assert.deepEqual(
      res.completed.map((s) => s.text),
      expectedCompleted,
      `failed on: ${input}`,
    );
    assert.equal(res.incomplete, expectedIncomplete, `unexpected incomplete on: ${input}`);
    for (const s of res.completed) {
      assert.equal(input.slice(s.start, s.end), s.text);
    }
  }
});

test('splitCompletedSentences handles quoted/bracketed punctuation and incomplete trailing fragments', () => {
  const quoted = 'She wrote "done." Then he asked "why?" Finally they agreed [see Fig. 2]. Next draft';
  const res = splitCompletedSentences(quoted);
  assert.deepEqual(
    res.completed.map((s) => s.text),
    ['She wrote "done."', 'Then he asked "why?"', 'Finally they agreed [see Fig. 2].'],
  );
  assert.ok(res.incomplete);
  assert.equal(res.incomplete.text, 'Next draft');
  assert.equal(quoted.slice(res.incomplete.start, res.incomplete.end), 'Next draft');

  const partialAbbrev = 'As noted by Smith et al. in Fig. 1 we observe';
  const resPartial = splitCompletedSentences(partialAbbrev);
  assert.deepEqual(resPartial.completed, []);
  assert.ok(resPartial.incomplete);
  assert.equal(resPartial.incomplete.text, partialAbbrev);

  // requireTrailingSpace mode treats terminal punctuation at EOF without trailing space as incomplete
  const noTrailing = splitCompletedSentences('Hello world.', { requireTrailingSpace: true });
  assert.deepEqual(noTrailing.completed, []);
  assert.equal(noTrailing.incomplete?.text, 'Hello world.');

  const withTrailing = splitCompletedSentences('Hello world. ', { requireTrailingSpace: true });
  assert.deepEqual(withTrailing.completed.map((s) => s.text), ['Hello world.']);
  assert.equal(withTrailing.incomplete, null);
});

// ---------------------------------------------------------------------------
// 2. Writing-mode state machine & 4 sealed dispatch triggers
// ---------------------------------------------------------------------------

test('writing-mode controller: 0 mid-sentence fetches, preserves cached overlays on untouched SCORED sentences', async () => {
  const dispatches = [];
  const ctrl = createWritingModeController({
    timings: { punctuationSpaceMs: 30, cursorExitDwellMs: 40, pasteUndoMs: 25, saveBlurMs: 0, cursorExitMinWords: 3 },
    dispatchBatch: async (payload) => {
      dispatches.push(payload);
      return {
        results: payload.items.map((item) => ({
          id: item.node_id,
          signals: [{ node_id: item.node_id, kind: 'move', value: { role: 'background' } }],
        })),
      };
    },
  });

  try {
    assert.equal(DEFAULT_TIMINGS.punctuationSpaceMs, 350);
    assert.equal(DEFAULT_TIMINGS.cursorExitDwellMs, 400);
    assert.equal(DEFAULT_TIMINGS.cursorExitMinWords, 3);
    assert.equal(DEFAULT_TIMINGS.pasteUndoMs, 250);
    assert.equal(DEFAULT_TIMINGS.saveBlurMs, 0);

    // Initial load seals existing completed sentence and caches its overlay
    await ctrl.analyzeInitial({
      blocks: [
        { nodeId: 'p1', text: 'First completed sentence.' },
        { nodeId: 'p2', text: 'Second completed sentence.' },
      ],
    });
    assert.equal(dispatches.length, 1);
    assert.equal(dispatches[0].reqSeq, 1);
    assert.equal(ctrl.getSentenceStates('p1')[0].state, SENTENCE_STATES.SCORED);
    assert.equal(ctrl.getSentenceStates('p2')[0].state, SENTENCE_STATES.SCORED);
    const cachedP1 = ctrl.getCachedOverlay('p1');
    assert.ok(cachedP1);

    // Type mid-sentence in p2 (without punctuation+space): 0 fetches, p2 sentence becomes EDITING_MUTED, p1 stays SCORED
    ctrl.onInput({
      blocks: [
        { nodeId: 'p1', text: 'First completed sentence.' },
        { nodeId: 'p2', text: 'Second completed sentence. Typing a new frag' },
      ],
      caret: { nodeId: 'p2', offset: 44 },
      kind: 'typing',
    });
    await wait(80);
    assert.equal(dispatches.length, 1, 'must NOT dispatch mid-sentence');
    assert.equal(ctrl.getActiveParagraphId(), 'p2');
    const p2States = ctrl.getSentenceStates('p2');
    assert.equal(p2States[0].state, SENTENCE_STATES.SCORED);
    assert.equal(p2States[1].state, SENTENCE_STATES.COMPOSING);
    // Untouched p1 keeps cached overlay identically
    assert.deepEqual(ctrl.getCachedOverlay('p1'), cachedP1);

    // Edit an already-SCORED sentence in p1: becomes EDITING_MUTED, 0 fetches mid-sentence
    ctrl.onInput({
      blocks: [
        { nodeId: 'p1', text: 'First edited sentence' },
        { nodeId: 'p2', text: 'Second completed sentence.' },
      ],
      caret: { nodeId: 'p1', offset: 21 },
      kind: 'typing',
    });
    await wait(80);
    assert.equal(dispatches.length, 1, 'editing an existing sentence mid-sentence must NOT dispatch');
    assert.equal(ctrl.getSentenceStates('p1')[0].state, SENTENCE_STATES.EDITING_MUTED);

    // Complete sentence with punctuation + space -> triggers after punctuationSpaceMs (30 ms)
    ctrl.onInput({
      blocks: [
        { nodeId: 'p1', text: 'First edited sentence. ' },
        { nodeId: 'p2', text: 'Second completed sentence.' },
      ],
      caret: { nodeId: 'p1', offset: 23 },
      kind: 'typing',
    });
    await wait(10);
    assert.equal(dispatches.length, 1, 'must wait for punctuationSpaceMs debounce');
    await wait(45);
    assert.equal(dispatches.length, 2, 'must dispatch after punctuation + space debounce');
    assert.equal(dispatches[1].trigger, WRITING_MODE_TRIGGERS.PUNCTUATION_SPACE);
    assert.equal(dispatches[1].reqSeq, 2);
  } finally {
    ctrl.dispose();
  }
});

test('writing-mode controller: cursor exit dwell (>= 3 words), paste/undo debounce, save/blur immediate', async () => {
  const dispatches = [];
  const ctrl = createWritingModeController({
    timings: { punctuationSpaceMs: 35, cursorExitDwellMs: 40, pasteUndoMs: 25, saveBlurMs: 0, cursorExitMinWords: 3 },
    dispatchBatch: async (payload) => {
      dispatches.push(payload);
      return { results: [] };
    },
  });

  try {
    // Edit a short (< 3 words) fragment and move cursor out -> should NOT dispatch
    ctrl.onInput({
      blocks: [
        { nodeId: 'p1', text: 'Too short' },
        { nodeId: 'p2', text: 'Target paragraph here.' },
      ],
      caret: { nodeId: 'p1', offset: 9 },
      kind: 'typing',
    });
    ctrl.onCursorMove({
      blocks: [
        { nodeId: 'p1', text: 'Too short' },
        { nodeId: 'p2', text: 'Target paragraph here.' },
      ],
      caret: { nodeId: 'p2', offset: 5 },
    });
    await wait(70);
    assert.equal(dispatches.length, 0, 'cursor exit with < 3 words must not dispatch');

    // Edit >= 3 words and move cursor out -> dispatches after cursorExitDwellMs (40 ms)
    ctrl.onInput({
      blocks: [
        { nodeId: 'p1', text: 'Now this has four words' },
        { nodeId: 'p2', text: 'Target paragraph here.' },
      ],
      caret: { nodeId: 'p1', offset: 23 },
      kind: 'typing',
    });
    ctrl.onCursorMove({
      blocks: [
        { nodeId: 'p1', text: 'Now this has four words' },
        { nodeId: 'p2', text: 'Target paragraph here.' },
      ],
      caret: { nodeId: 'p2', offset: 5 },
    });
    await wait(15);
    assert.equal(dispatches.length, 0, 'must wait for cursorExitDwellMs');
    await wait(45);
    assert.equal(dispatches.length, 1);
    assert.equal(dispatches[0].trigger, WRITING_MODE_TRIGGERS.CURSOR_EXIT);

    // Paste triggers after pasteUndoMs (25 ms)
    ctrl.onInput({
      blocks: [
        { nodeId: 'p1', text: 'Pasted full sentence here.' },
        { nodeId: 'p2', text: 'Target paragraph here.' },
      ],
      caret: { nodeId: 'p1', offset: 26 },
      kind: 'paste',
    });
    await wait(50);
    assert.equal(dispatches.length, 2);
    assert.equal(dispatches[1].trigger, WRITING_MODE_TRIGGERS.PASTE_UNDO);

    // Save/blur dispatches immediately (0 ms)
    ctrl.onBlur({
      blocks: [
        { nodeId: 'p1', text: 'Pasted full sentence here.' },
        { nodeId: 'p2', text: 'Target paragraph updated on blur.' },
      ],
    });
    await wait(5);
    assert.equal(dispatches.length, 3);
    assert.equal(dispatches[2].trigger, WRITING_MODE_TRIGGERS.SAVE_BLUR);
    assert.equal(ctrl.getActiveParagraphId(), null);
  } finally {
    ctrl.dispose();
  }
});

test('writing-mode controller: monotonic req_seq, AbortController cancels stale in-flight requests, dispose cleans timers', async () => {
  const abortedSeqs = [];
  const appliedSeqs = [];
  /** @type {Array<{ reqSeq: number, signal: AbortSignal, resolve: (v: any) => void }>} */
  const inFlight = [];

  const ctrl = createWritingModeController({
    timings: { punctuationSpaceMs: 20, cursorExitDwellMs: 20, pasteUndoMs: 20, saveBlurMs: 0, cursorExitMinWords: 3 },
    dispatchBatch: (payload) => new Promise((resolve, reject) => {
      payload.signal.addEventListener('abort', () => {
        abortedSeqs.push(payload.reqSeq);
        const err = new Error('aborted');
        err.name = 'AbortError';
        reject(err);
      });
      inFlight.push({ reqSeq: payload.reqSeq, signal: payload.signal, resolve });
    }),
    onBatchResult: (_res, meta) => {
      appliedSeqs.push(meta.reqSeq);
    },
    onError: (err) => {
      assert.fail(`unexpected onError for intentional abort: ${err.message}`);
    },
  });

  try {
    // Trigger 1 (in-flight)
    const p1 = ctrl.onSave({ blocks: [{ nodeId: 'p1', text: 'Version one.' }] });
    assert.equal(inFlight.length, 1);
    assert.equal(inFlight[0].reqSeq, 1);

    // Trigger 2 supersedes Trigger 1 -> Trigger 1 AbortController must abort!
    const p2 = ctrl.onSave({ blocks: [{ nodeId: 'p1', text: 'Version two.' }] });
    assert.equal(inFlight.length, 2);
    assert.equal(inFlight[1].reqSeq, 2);
    assert.deepEqual(abortedSeqs, [1]);

    // Resolve Trigger 2
    inFlight[1].resolve({ results: [] });
    await Promise.all([p1, p2]);
    assert.deepEqual(appliedSeqs, [2]);

    // Schedule a pending timer then dispose -> must NOT fire
    ctrl.onInput({
      blocks: [{ nodeId: 'p1', text: 'Version three. ' }],
      caret: { nodeId: 'p1', offset: 15 },
      kind: 'typing',
    });
    ctrl.dispose();
    await wait(45);
    assert.equal(inFlight.length, 2, 'disposed controller must not fire pending timers');
  } finally {
    ctrl.dispose();
  }
});

// ---------------------------------------------------------------------------
// 3. R313/A954 PR #2045 follow-ups: AbortSignal forwarding, Enter-split, nested pair.anchor_b
// ---------------------------------------------------------------------------

test('PR #2045 Minor 1: dispatchBatch forwards AbortSignal through liveAnalysisClient.analyzeNow to fetchImpl', async () => {
  const abortedUrls = [];
  const appliedBatches = [];
  const errors = [];
  /** @type {Array<{ signal: AbortSignal | undefined, resolve: (v: Response) => void }>} */
  const pendingFetches = [];

  const mockDoc = {
    descendants(fn) {
      fn({ isTextblock: true, type: { name: 'paragraph' }, attrs: { id: 'p1' }, textContent: 'Completed sentence one.' });
    },
  };

  const client = createLiveAnalysisClient({
    endpoint: '/api/analysis/batch',
    fetchImpl: (url, init) => new Promise((resolve, reject) => {
      const sig = init?.signal;
      if (sig) {
        sig.addEventListener('abort', () => {
          abortedUrls.push(String(url));
          const err = new Error('The operation was aborted');
          err.name = 'AbortError';
          reject(err);
        });
      }
      pendingFetches.push({ signal: sig, resolve });
    }),
    onSignals: (signals) => { appliedBatches.push(signals); },
    onError: (err) => { errors.push(err); },
  });

  const ctrl = createWritingModeController({
    timings: { punctuationSpaceMs: 20, cursorExitDwellMs: 20, pasteUndoMs: 20, saveBlurMs: 0, cursorExitMinWords: 3 },
    dispatchBatch: async ({ signal }) => client.analyzeNow(/** @type {any} */ (mockDoc), { signal }),
    onError: (err) => { errors.push(err); },
  });

  try {
    const p1 = ctrl.onSave({ blocks: [{ nodeId: 'p1', text: 'First version.' }] });
    // Wait a tick for async computeNodeHash inside extractBatchItems to reach fetchImpl
    for (let i = 0; i < 40 && pendingFetches.length < 1; i += 1) await wait(5);
    assert.equal(pendingFetches.length, 1);
    assert.ok(pendingFetches[0].signal instanceof AbortSignal, 'fetchImpl must receive AbortSignal');

    // Second save supersedes first -> first fetchImpl AbortSignal MUST abort with 0 errors
    const p2 = ctrl.onSave({ blocks: [{ nodeId: 'p1', text: 'Second version.' }] });
    for (let i = 0; i < 40 && pendingFetches.length < 2; i += 1) await wait(5);
    assert.equal(pendingFetches.length, 2);
    assert.equal(pendingFetches[0].signal.aborted, true, 'superseded fetch signal must be aborted');
    assert.deepEqual(abortedUrls, ['/api/analysis/batch']);

    pendingFetches[1].resolve(new Response(JSON.stringify({
      results: [{
        id: 'p1',
        signals: [{
          node_id: 'p1',
          level: 'paragraph',
          kind: 'move',
          value: { role: 'finding' },
          confidence: 0.9,
          method_ref: 'test/move@v1',
          layer: 'confirmed',
        }],
      }],
    }), { status: 200, headers: { 'content-type': 'application/json' } }));

    await Promise.all([p1, p2]);
    assert.deepEqual(errors, [], 'intentional AbortError must not trigger onError');
    assert.equal(appliedBatches.length, 1, 'only the latest non-aborted batch must apply');
  } finally {
    ctrl.dispose();
    client.cancel();
  }
});

test('PR #2045 Nit 3: ProseMirror Enter-split after terminal punctuation triggers sealed punctuation_space dispatch', async () => {
  assert.equal(endsWithTerminalPunctuation('Hello world.'), true);
  assert.equal(endsWithTerminalPunctuation('Is this done?'), true);
  assert.equal(endsWithTerminalPunctuation('She said "done."'), true);
  assert.equal(endsWithTerminalPunctuation('See Fig.'), false);
  assert.equal(endsWithTerminalPunctuation('Smith et al.'), false);
  assert.equal(endsWithTerminalPunctuation('Incomplete clause'), false);

  const dispatches = [];
  const ctrl = createWritingModeController({
    timings: { punctuationSpaceMs: 25, cursorExitDwellMs: 40, pasteUndoMs: 25, saveBlurMs: 0, cursorExitMinWords: 3 },
    dispatchBatch: async (payload) => {
      dispatches.push(payload);
      return { results: [] };
    },
  });

  try {
    // User types "Hello world." (no trailing space) -> 0 dispatches
    ctrl.onInput({
      blocks: [{ nodeId: 'p1', text: 'Hello world.' }],
      caret: { nodeId: 'p1', offset: 12 },
      kind: 'typing',
    });
    await wait(50);
    assert.equal(dispatches.length, 0, 'period without trailing space must not dispatch yet');

    // User presses Enter -> ProseMirror splits into p1 ("Hello world.") and new empty p2 ("") with caret at offset 0
    ctrl.onInput({
      blocks: [
        { nodeId: 'p1', text: 'Hello world.' },
        { nodeId: '__block_14', text: '' },
      ],
      caret: { nodeId: '__block_14', offset: 0 },
      kind: 'typing',
    });
    await wait(10);
    assert.equal(dispatches.length, 0, 'must respect punctuationSpaceMs debounce');
    await wait(35);
    assert.equal(dispatches.length, 1, 'Enter-split after terminal punctuation must trigger sealed dispatch');
    assert.equal(dispatches[0].trigger, WRITING_MODE_TRIGGERS.PUNCTUATION_SPACE);
    assert.equal(dispatches[0].items.length, 1);
    assert.equal(dispatches[0].items[0].node_id, 'p1');

    // Enter-split after an academic abbreviation ("See Fig.") must NOT trigger punctuation_space
    ctrl.onInput({
      blocks: [
        { nodeId: 'p1', text: 'Hello world.' },
        { nodeId: 'p2', text: 'See Fig.' },
      ],
      caret: { nodeId: 'p2', offset: 8 },
      kind: 'typing',
    });
    ctrl.onInput({
      blocks: [
        { nodeId: 'p1', text: 'Hello world.' },
        { nodeId: 'p2', text: 'See Fig.' },
        { nodeId: '__block_24', text: '' },
      ],
      caret: { nodeId: '__block_24', offset: 0 },
      kind: 'typing',
    });
    await wait(50);
    assert.equal(dispatches.length, 1, 'Enter-split after abbreviation must NOT trigger sealed dispatch');
  } finally {
    ctrl.dispose();
  }
});

test('PR #2045 Minor 2: selectParagraphGuidingNote extracts nested val.pair.anchor_b for cross_section_consistency and redundancy', () => {
  const consistencySignal = {
    node_id: 'p1',
    level: 'paragraph',
    kind: 'cross_section_consistency',
    subkind: 'quantity_conflict',
    confidence: 0.89,
    method_ref: 'd192/consistency@v2',
    layer: /** @type {const} */ ('confirmed'),
    value: {
      observation: 'quantity_conflict',
      pair: {
        anchor_a: {
          node_id: 'p1',
          sentence_text: 'We measured 12 samples in the control group.',
          context_text: 'We measured 12 samples in the control group.',
        },
        anchor_b: {
          node_id: 'p4',
          sentence_text: 'Results report 18 samples in the control group.',
          context_text: 'In Discussion, Results report 18 samples in the control group.',
        },
      },
    },
  };

  const noteA = selectParagraphGuidingNote('p1', [consistencySignal]);
  assert.ok(noteA);
  assert.equal(noteA.kind, 'cross_section_consistency');
  assert.equal(noteA.peerText, 'Results report 18 samples in the control group.');
  assert.deepEqual(noteA.suppressionPair, { first: 'p1', second: 'p4' });

  // Also test redundancy with nested anchor_b.context_text fallback when sentence_text is absent
  const redundancySignal = {
    node_id: 'p2',
    level: 'paragraph',
    kind: 'redundancy',
    subkind: 'repeated_passage',
    confidence: 0.91,
    method_ref: 'd192/redundancy@v2',
    layer: /** @type {const} */ ('confirmed'),
    value: {
      observation: 'repeated_passage',
      similarity: 0.91,
      pair: {
        anchor_a: { node_id: 'p2', context_text: 'Calibrated probes logged steady output.' },
        anchor_b: { node_id: 'p5', context_text: 'Calibrated probes recorded steady output across runs.' },
      },
    },
  };

  const noteRed = selectParagraphGuidingNote('p2', [redundancySignal]);
  assert.ok(noteRed);
  assert.equal(noteRed.kind, 'redundancy');
  assert.equal(noteRed.peerText, 'Calibrated probes recorded steady output across runs.');
  assert.deepEqual(noteRed.suppressionPair, { first: 'p2', second: 'p5' });
});
