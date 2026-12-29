import { describe, expect, it } from 'vitest';
import {
  createWritingModeController,
  endsWithCompletedSentenceBoundary,
  SENTENCE_STATES,
  splitCompletedSentences,
  WRITING_MODE_TRIGGERS,
} from '../src/writing-mode';

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

describe('splitCompletedSentences (D-216 shared contract)', () => {
  it('ignores academic abbreviations, single-capital initials, and decimals', () => {
    const text =
      'See Fig. 1 and Eq. 2 in Sec. 3 (Ref. 4, Tab. 5) by J. Smith et al. (e.g. cold vs. warm, i.e. cf. etc. Dr. Prof. No. 7 Vol. 9) at 0.95 accuracy. Next sentence starts here';
    const res = splitCompletedSentences(text);
    expect(res.completed).toHaveLength(1);
    expect(res.completed[0].text).toContain('0.95 accuracy.');
    expect(res.incomplete?.text).toBe('Next sentence starts here');
  });

  it('handles quoted terminal punctuation and trailing incomplete fragments', () => {
    const text = 'The report noted "stability held." Another clause is still in progress';
    const res = splitCompletedSentences(text);
    expect(res.completed).toHaveLength(1);
    expect(res.completed[0].text).toBe('The report noted "stability held."');
    expect(res.incomplete?.text).toBe('Another clause is still in progress');
  });

  it('respects requireTrailingSpace when caret is in the paragraph', () => {
    const text = 'First sentence. Second sentence.';
    const res = splitCompletedSentences(text, { requireTrailingSpace: true });
    expect(res.completed).toHaveLength(1);
    expect(res.completed[0].text).toBe('First sentence.');
    expect(res.incomplete?.text).toBe('Second sentence.');
  });

  it('detects completed sentence boundary on punctuation + whitespace only', () => {
    expect(endsWithCompletedSentenceBoundary('Done. ', 6)).toBe(true);
    expect(endsWithCompletedSentenceBoundary('Done.', 5)).toBe(false);
    expect(endsWithCompletedSentenceBoundary('See Fig. ', 9)).toBe(false);
    expect(endsWithCompletedSentenceBoundary('Smith et al. ', 13)).toBe(false);
    expect(endsWithCompletedSentenceBoundary('Ratio 0.95 ', 11)).toBe(false);
  });
});

describe('createWritingModeController (4 sealed triggers, req_seq, AbortController)', () => {
  it('dispatches 0 mid-sentence fetches and 1 sealed batch after punctuation + space debounce', async () => {
    const calls: Array<{ reqSeq: number; trigger: string; items: number }> = [];
    const ctrl = createWritingModeController({
      timings: {
        punctuationSpaceMs: 40,
        cursorExitDwellMs: 50,
        cursorExitMinWords: 3,
        pasteUndoMs: 30,
        saveBlurMs: 0,
      },
      dispatchBatch: async ({ reqSeq, trigger, items }) => {
        calls.push({ reqSeq, trigger, items: items.length });
        return { results: items.map((i) => ({ node_id: i.node_id, signals: [] })) };
      },
    });

    try {
      await ctrl.analyzeInitial({
        blocks: [{ nodeId: 'p1', text: 'Initial scored sentence.' }],
      });
      expect(calls).toHaveLength(1);
      expect(calls[0].trigger).toBe(WRITING_MODE_TRIGGERS.INITIAL);

      // Type incomplete sentence mid-sentence -> 0 fetches
      const partial = 'Initial scored sentence. Adding a new incomplete clause';
      ctrl.onInput({
        blocks: [{ nodeId: 'p1', text: partial }],
        caret: { nodeId: 'p1', offset: partial.length },
        kind: 'typing',
      });
      await sleep(80);
      expect(calls).toHaveLength(1);

      const states = ctrl.getSentenceStates('p1');
      expect(states[0].state).toBe(SENTENCE_STATES.SCORED);
      expect(states[1].state).toBe(SENTENCE_STATES.COMPOSING);

      // Complete sentence with punctuation + space -> 1 sealed batch
      const completed = `${partial}. `;
      ctrl.onInput({
        blocks: [{ nodeId: 'p1', text: completed }],
        caret: { nodeId: 'p1', offset: completed.length },
        kind: 'typing',
      });
      await sleep(80);
      expect(calls).toHaveLength(2);
      expect(calls[1].trigger).toBe(WRITING_MODE_TRIGGERS.PUNCTUATION_SPACE);
    } finally {
      ctrl.dispose();
    }
  });

  it('triggers on cursor exit (>= 3 words dwell), paste/undo, and save/blur (0 ms)', async () => {
    const triggers: string[] = [];
    const ctrl = createWritingModeController({
      timings: {
        punctuationSpaceMs: 40,
        cursorExitDwellMs: 45,
        cursorExitMinWords: 3,
        pasteUndoMs: 30,
        saveBlurMs: 0,
      },
      dispatchBatch: async ({ trigger, items }) => {
        triggers.push(trigger);
        return { results: items.map((i) => ({ node_id: i.node_id, signals: [] })) };
      },
    });

    try {
      // Edit a 4-word incomplete sentence then move cursor to another paragraph
      const b1 = { nodeId: 'p1', text: 'Four clear drafted words' };
      const b2 = { nodeId: 'p2', text: 'Second paragraph stays calm.' };
      ctrl.onInput({ blocks: [b1, b2], caret: { nodeId: 'p1', offset: b1.text.length }, kind: 'typing' });
      ctrl.onCursorMove({ blocks: [b1, b2], caret: { nodeId: 'p2', offset: 2 } });
      await sleep(80);
      expect(triggers).toContain(WRITING_MODE_TRIGGERS.CURSOR_EXIT);

      // Paste trigger
      ctrl.onInput({ blocks: [b1, b2], caret: { nodeId: 'p2', offset: 5 }, kind: 'paste' });
      await sleep(60);
      expect(triggers).toContain(WRITING_MODE_TRIGGERS.PASTE_UNDO);

      // Save / blur immediate trigger
      await ctrl.onSave({ blocks: [b1, b2] });
      expect(triggers[triggers.length - 1]).toBe(WRITING_MODE_TRIGGERS.SAVE_BLUR);
    } finally {
      ctrl.dispose();
    }
  });

  it('discards stale responses with monotonic req_seq and aborts in-flight requests on dispose', async () => {
    const receivedSeqs: number[] = [];
    let firstAborted = false;
    let resolveFirst!: (v: unknown) => void;

    const ctrl = createWritingModeController({
      dispatchBatch: ({ reqSeq, signal }) =>
        new Promise((resolve) => {
          signal.addEventListener('abort', () => {
            if (reqSeq === 1) firstAborted = true;
          });
          if (reqSeq === 1) {
            resolveFirst = resolve;
          } else {
            resolve({ results: [] });
          }
        }),
      onBatchResult: (_res, meta) => {
        receivedSeqs.push(meta.reqSeq);
      },
    });

    try {
      const p1 = ctrl.onSave({ blocks: [{ nodeId: 'p1', text: 'First save.' }] });
      const p2 = ctrl.onSave({ blocks: [{ nodeId: 'p1', text: 'Second save.' }] });
      await p2;
      resolveFirst({ results: [] });
      await p1;

      expect(firstAborted).toBe(true);
      expect(receivedSeqs).toEqual([2]);
    } finally {
      ctrl.dispose();
    }
  });
});
