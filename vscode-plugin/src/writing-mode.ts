// D-217 / D-216: Thin VS Code writing-mode adapter over editor/src/writing-mode.js.
// Zero duplicated state-machine or sentence-splitting logic.

import {
  SENTENCE_STATES,
  WRITING_MODE_TRIGGERS,
  DEFAULT_TIMINGS,
  splitCompletedSentences,
  countWords,
  endsWithCompletedSentenceBoundary,
  endsWithTerminalPunctuation,
  createWritingModeController,
  type WritingModeController,
  type WritingModeTimings,
  type SentenceStateEntry,
} from '../../editor/src/writing-mode.js';
import type { StwSignal } from '../../editor/src/ux-core.js';
import { LoopbackAnalysisClient } from './client';
import {
  mapDocumentText,
  mapSourceOffsetToCaret,
  type MappedDocument,
  type SupportedLanguageId,
} from './latex-mapper';

export {
  SENTENCE_STATES,
  WRITING_MODE_TRIGGERS,
  DEFAULT_TIMINGS,
  splitCompletedSentences,
  countWords,
  endsWithCompletedSentenceBoundary,
  endsWithTerminalPunctuation,
  createWritingModeController,
};

export interface DocumentSessionSnapshot {
  mapped: MappedDocument;
  signals: StwSignal[];
  sourcesAttached: boolean;
  activeParagraphId: string | null;
  sentenceStatesByNode: Map<string, SentenceStateEntry[]>;
  statusMessage: string | null;
}

export interface DocumentWritingSessionOptions {
  languageId: SupportedLanguageId;
  client: LoopbackAnalysisClient;
  timings?: Partial<WritingModeTimings>;
  onSnapshot?: (snapshot: DocumentSessionSnapshot) => void;
  onError?: (err: Error) => void;
}

/**
 * Per-document writing-mode session connecting `latex-mapper.ts`, `editor/src/writing-mode.js`,
 * and `LoopbackAnalysisClient` (`I9`). Ensures 0 mid-sentence `/v1/batch` fetches and
 * 0 active-sentence decoration churn while typing.
 */
export class DocumentWritingSession {
  private readonly languageId: SupportedLanguageId;
  private readonly client: LoopbackAnalysisClient;
  private readonly controller: WritingModeController;
  private readonly onSnapshot?: (snapshot: DocumentSessionSnapshot) => void;
  private readonly onError?: (err: Error) => void;

  private mapped: MappedDocument;
  private signals: StwSignal[] = [];
  private sourcesAttached = false;
  private statusMessage: string | null = null;
  private disposed = false;

  constructor(opts: DocumentWritingSessionOptions) {
    this.languageId = opts.languageId;
    this.client = opts.client;
    this.onSnapshot = opts.onSnapshot;
    this.onError = opts.onError;
    this.mapped = mapDocumentText('', this.languageId);

    this.controller = createWritingModeController({
      timings: opts.timings,
      dispatchBatch: async ({ items, reqSeq, signal }) => {
        const res = await this.client.postBatch(items, { reqSeq, signal });
        if (!res) return null;
        this.signals = res.signals;
        if (res.sourcesAttached) this.sourcesAttached = true;
        this.statusMessage = null;
        return res.response;
      },
      onBatchResult: () => {
        this.emitSnapshot();
      },
      onError: (err) => {
        this.statusMessage = `Local analysis server unavailable (${err.message}).`;
        this.onError?.(err);
        this.emitSnapshot();
      },
      onStateChange: () => {
        this.emitSnapshot();
      },
    });
  }

  async analyzeInitial(sourceText: string): Promise<void> {
    if (this.disposed) return;
    this.mapped = mapDocumentText(sourceText, this.languageId);
    await this.controller.analyzeInitial({ blocks: this.mapped.blocks });
    this.emitSnapshot();
  }

  onTextChange(
    sourceText: string,
    cursorSourceOffset: number | null,
    kind: 'typing' | 'paste' | 'undo' = 'typing',
  ): void {
    if (this.disposed) return;
    this.mapped = mapDocumentText(sourceText, this.languageId);
    let caret = cursorSourceOffset !== null
      ? mapSourceOffsetToCaret(this.mapped.paragraphs, cursorSourceOffset)
      : null;

    let blocks = this.mapped.blocks;
    // If the caret sits on trailing whitespace immediately after a paragraph's last character
    // (e.g. user just typed ". " at the end of a sentence), preserve that trailing space so
    // writing-mode.js's endsWithCompletedSentenceBoundary triggers cleanly.
    if (cursorSourceOffset !== null && caret === null) {
      for (const p of this.mapped.paragraphs) {
        if (cursorSourceOffset > p.sourceEnd) {
          const gap = sourceText.slice(p.sourceEnd, cursorSourceOffset);
          if (/^[ \t]+$/.test(gap)) {
            caret = { nodeId: p.nodeId, offset: p.text.length + 1 };
            blocks = this.mapped.blocks.map((b) =>
              b.nodeId === p.nodeId ? { ...b, text: `${b.text} ` } : b,
            );
            break;
          }
        }
      }
    }

    this.controller.onInput({ blocks, caret, kind });
  }

  onSelectionChange(cursorSourceOffset: number | null): void {
    if (this.disposed) return;
    const caret = cursorSourceOffset !== null
      ? mapSourceOffsetToCaret(this.mapped.paragraphs, cursorSourceOffset)
      : null;
    this.controller.onCursorMove({ blocks: this.mapped.blocks, caret });
  }

  async onSave(sourceText?: string): Promise<void> {
    if (this.disposed) return;
    if (typeof sourceText === 'string') {
      this.mapped = mapDocumentText(sourceText, this.languageId);
    }
    await this.controller.onSave({ blocks: this.mapped.blocks });
  }

  async onBlur(sourceText?: string): Promise<void> {
    if (this.disposed) return;
    if (typeof sourceText === 'string') {
      this.mapped = mapDocumentText(sourceText, this.languageId);
    }
    await this.controller.onBlur({ blocks: this.mapped.blocks });
  }

  setSourcesAttached(attached: boolean): void {
    if (this.sourcesAttached === attached) return;
    this.sourcesAttached = attached;
    this.emitSnapshot();
  }

  getSnapshot(): DocumentSessionSnapshot {
    const sentenceStatesByNode = new Map<string, SentenceStateEntry[]>();
    for (const p of this.mapped.paragraphs) {
      sentenceStatesByNode.set(p.nodeId, this.controller.getSentenceStates(p.nodeId));
    }
    return {
      mapped: this.mapped,
      signals: this.signals,
      sourcesAttached: this.sourcesAttached,
      activeParagraphId: this.controller.getActiveParagraphId(),
      sentenceStatesByNode,
      statusMessage: this.statusMessage,
    };
  }

  getReqSeq(): number {
    return this.controller.getReqSeq();
  }

  dispose(): void {
    this.disposed = true;
    this.controller.dispose();
  }

  private emitSnapshot(): void {
    if (this.disposed) return;
    this.onSnapshot?.(this.getSnapshot());
  }
}
