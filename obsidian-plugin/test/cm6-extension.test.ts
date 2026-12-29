import { describe, expect, it } from 'vitest';
import { EditorState } from '@codemirror/state';
import {
  analysisStateField,
  buildWorkbenchDecorations,
  markIntentionalEffect,
  parseMarkdownParagraphs,
  sentenceStateField,
  setAnalysisResultsEffect,
  setOpenPopoverEffect,
} from '../src/cm6-extension';
import { createWritingModeController } from '../src/writing-mode';

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

describe('CM6 SentenceStateField Markdown parsing', () => {
  it('skips YAML frontmatter, fenced code blocks, display math blocks, and Markdown tables', () => {
    const md = [
      '---',
      'title: Calm Study',
      'tags: [draft, test]',
      '---',
      '',
      '# Methods',
      '',
      'Thermal conductivity remained stable in Fig. 1. Sensors were calibrated daily.',
      '',
      '```python',
      'def ignored_code():',
      '    return "Not a paragraph."',
      '```',
      '',
      '~~~bash',
      'echo "Also ignored."',
      '~~~',
      '',
      '$$',
      'E = mc^2',
      '$$',
      '',
      '$$ a + b = c $$',
      '',
      '| Metric | Value |',
      '| ------ | ----- |',
      '| Temp   | 298 K |',
      '',
      '## Findings',
      '',
      'Independent checks agreed closely.',
    ].join('\n');

    const state = EditorState.create({
      doc: md,
      extensions: [sentenceStateField],
    });
    const parsed = state.field(sentenceStateField);

    expect(parsed.paragraphs).toHaveLength(2);
    expect(parsed.paragraphs[0].sectionHeading).toBe('Methods');
    expect(parsed.paragraphs[0].text).toBe(
      'Thermal conductivity remained stable in Fig. 1. Sensors were calibrated daily.',
    );
    expect(parsed.paragraphs[0].sentences).toHaveLength(2);
    expect(parsed.paragraphs[1].sectionHeading).toBe('Findings');
    expect(parsed.paragraphs[1].text).toBe('Independent checks agreed closely.');
    expect(parsed.paragraphs[1].sentences).toHaveLength(1);
  });
});

describe('CM6 typing-stream invariants (0 mid-sentence fetches, 0 active-sentence churn)', () => {
  it('keeps untouched SCORED decorations intact while typing mid-sentence and dispatches 1 batch on completion', async () => {
    const initialDoc = [
      'First paragraph is complete. Second sentence is also complete.',
      '',
      'Another completed paragraph here.',
    ].join('\n');

    const batchCalls: Array<{ reqSeq: number; trigger: string }> = [];
    const controller = createWritingModeController({
      timings: {
        punctuationSpaceMs: 40,
        cursorExitDwellMs: 50,
        cursorExitMinWords: 3,
        pasteUndoMs: 30,
        saveBlurMs: 0,
      },
      dispatchBatch: async ({ reqSeq, trigger, items }) => {
        batchCalls.push({ reqSeq, trigger });
        return {
          results: items.map((item, idx) => ({
            node_id: item.node_id,
            signals: [
              {
                node_id: item.node_id,
                level: 'paragraph',
                kind: 'move',
                value: { role: idx === 0 ? 'background' : 'finding', confidence: 0.881 },
                confidence: 0.881,
              },
              ...(idx === 1
                ? [
                    {
                      node_id: item.node_id,
                      level: 'paragraph',
                      kind: 'redundancy',
                      value: { peer_node_id: 'p1', similarity: 0.905 },
                      confidence: 0.905,
                    },
                  ]
                : []),
            ],
          })),
        };
      },
    });

    try {
      let state = EditorState.create({
        doc: initialDoc,
        selection: { anchor: 0 },
        extensions: [sentenceStateField, analysisStateField],
      });

      const initBlocks = parseMarkdownParagraphs(state.doc, null).map((p) => ({
        nodeId: p.nodeId,
        text: p.text,
        sectionId: p.sectionId,
        sectionHeading: p.sectionHeading,
      }));
      await controller.analyzeInitial({ blocks: initBlocks });
      expect(batchCalls).toHaveLength(1);

      // Apply initial analysis results into CM6 state
      state = state.update({
        effects: setAnalysisResultsEffect.of({
          signals: [
            {
              node_id: 'p1',
              level: 'paragraph',
              kind: 'move',
              value: { role: 'background', confidence: 0.881 },
              confidence: 0.881,
            },
            {
              node_id: 'p2',
              level: 'paragraph',
              kind: 'move',
              value: { role: 'finding', confidence: 0.892 },
              confidence: 0.892,
            },
            {
              node_id: 'p2',
              level: 'paragraph',
              kind: 'redundancy',
              value: { peer_node_id: 'p1', similarity: 0.905 },
              confidence: 0.905,
            },
          ],
          sourcesAttached: false,
          scoredBlocks: initBlocks,
        }),
      }).state;

      // Move caret to end of p1 and type an incomplete sentence character-by-character
      const p1End = state.doc.line(1).to;
      state = state.update({ selection: { anchor: p1End } }).state;

      const typed = ' Typing an incomplete sentence without period';
      for (const ch of typed) {
        const pos = state.selection.main.head;
        state = state.update({
          changes: { from: pos, to: pos, insert: ch },
          selection: { anchor: pos + 1 },
        }).state;
        const sf = state.field(sentenceStateField);
        const blocks = sf.paragraphs.map((p) => ({
          nodeId: p.nodeId,
          text: p.text,
          sectionId: p.sectionId,
          sectionHeading: p.sectionHeading,
        }));
        const p1 = sf.paragraphs[0];
        controller.onInput({
          blocks,
          caret: { nodeId: 'p1', offset: state.selection.main.head - p1.from },
          kind: 'typing',
        });

        // Verify decorations on every keystroke:
        // - Active incomplete sentence has 0 Decoration.mark ranges
        // - Untouched SCORED sentence 0 in p1 STILL has its Decoration.mark
        const decos = buildWorkbenchDecorations(state, () => {});
        const activeSentence = p1.sentences[p1.sentences.length - 1];
        let activeSentenceMarks = 0;
        let firstSentenceMarks = 0;
        decos.between(0, state.doc.length, (from, to) => {
          if (from >= activeSentence.from && to <= activeSentence.to && from < to) {
            activeSentenceMarks += 1;
          }
          if (from === p1.sentences[0].from && to === p1.sentences[0].to) {
            firstSentenceMarks += 1;
          }
        });
        expect(activeSentenceMarks).toBe(0);
        expect(firstSentenceMarks).toBe(1);
      }

      await sleep(80);
      expect(batchCalls).toHaveLength(1); // Still 0 mid-sentence fetches

      // Now complete the sentence with ". " -> 1 sealed batch after debounce
      for (const ch of '. ') {
        const pos = state.selection.main.head;
        state = state.update({
          changes: { from: pos, to: pos, insert: ch },
          selection: { anchor: pos + 1 },
        }).state;
      }
      const sfDone = state.field(sentenceStateField);
      const p1Done = sfDone.paragraphs[0];
      controller.onInput({
        blocks: sfDone.paragraphs.map((p) => ({
          nodeId: p.nodeId,
          text: p.text,
          sectionId: p.sectionId,
          sectionHeading: p.sectionHeading,
        })),
        caret: { nodeId: 'p1', offset: state.selection.main.head - p1Done.from },
        kind: 'typing',
      });

      await sleep(80);
      expect(batchCalls).toHaveLength(2);
    } finally {
      controller.dispose();
    }
  });

  it('clears openPopoverNodeId when caret enters the open popover paragraph or document changes', () => {
    const doc = [
      'First paragraph is complete.',
      '',
      'Second paragraph is complete.',
    ].join('\n');

    let state = EditorState.create({
      doc,
      selection: { anchor: doc.length },
      extensions: [sentenceStateField, analysisStateField],
    });

    // Open popover for p1 while caret is in p2
    state = state.update({ effects: setOpenPopoverEffect.of('p1') }).state;
    expect(state.field(analysisStateField).openPopoverNodeId).toBe('p1');

    // Moving caret within p2 keeps p1 popover open
    state = state.update({ selection: { anchor: doc.indexOf('Second') + 2 } }).state;
    expect(state.field(analysisStateField).openPopoverNodeId).toBe('p1');

    // Moving caret into p1 closes p1 popover
    state = state.update({ selection: { anchor: 5 } }).state;
    expect(state.field(analysisStateField).openPopoverNodeId).toBeNull();

    // Open popover for p2 while caret is in p1, then edit document -> closes popover
    state = state.update({ effects: setOpenPopoverEffect.of('p2') }).state;
    expect(state.field(analysisStateField).openPopoverNodeId).toBe('p2');
    state = state.update({ changes: { from: 0, to: 0, insert: 'A' } }).state;
    expect(state.field(analysisStateField).openPopoverNodeId).toBeNull();

    // markIntentionalEffect also clears openPopoverNodeId and records suppressed pair
    state = state.update({ effects: setOpenPopoverEffect.of('p2') }).state;
    state = state.update({
      effects: markIntentionalEffect.of({ first: 'p1', second: 'p2' }),
    }).state;
    expect(state.field(analysisStateField).openPopoverNodeId).toBeNull();
    expect(state.field(analysisStateField).suppressedPairKeys.size).toBe(1);
  });
});
