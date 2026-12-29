// D-217 / D-216: Companion TypeScript declarations for editor/src/writing-mode.js.
// Single source of truth for the completed-sentence-only writing-mode engine.

export declare const SENTENCE_STATES: Readonly<{
  COMPOSING: 'COMPOSING';
  EDITING_MUTED: 'EDITING_MUTED';
  SCORED: 'SCORED';
}>;

export type SentenceLifecycleState = (typeof SENTENCE_STATES)[keyof typeof SENTENCE_STATES];

export declare const WRITING_MODE_TRIGGERS: Readonly<{
  PUNCTUATION_SPACE: 'punctuation_space';
  CURSOR_EXIT: 'cursor_exit';
  PASTE_UNDO: 'paste_undo';
  SAVE_BLUR: 'save_blur';
  INITIAL: 'initial';
}>;

export type WritingModeTrigger = (typeof WRITING_MODE_TRIGGERS)[keyof typeof WRITING_MODE_TRIGGERS];

export interface WritingModeTimings {
  punctuationSpaceMs: number;
  cursorExitDwellMs: number;
  cursorExitMinWords: number;
  pasteUndoMs: number;
  saveBlurMs: number;
}

export declare const DEFAULT_TIMINGS: Readonly<WritingModeTimings>;

export interface SentenceSpan {
  text: string;
  start: number;
  end: number;
}

export interface SplitSentencesResult {
  completed: SentenceSpan[];
  incomplete: SentenceSpan | null;
}

export interface BlockInput {
  nodeId: string;
  text: string;
  sectionId?: string;
  sectionHeading?: string;
}

export interface CaretInput {
  nodeId: string;
  offset: number;
}

export interface SentenceStateEntry {
  index: number;
  start: number;
  end: number;
  text: string;
  state: SentenceLifecycleState;
  completed: boolean;
  cachedOverlay: unknown;
}

export interface BatchRequestItem {
  node_id: string;
  text: string;
  level: 'paragraph';
  section_id: string;
  section_heading: string;
}

export interface DispatchBatchPayload {
  items: BatchRequestItem[];
  reqSeq: number;
  trigger: WritingModeTrigger;
  signal: AbortSignal;
}

export interface WritingModeControllerOptions {
  endpoint?: string;
  fetchImpl?: typeof fetch;
  dispatchBatch?: (payload: DispatchBatchPayload) => Promise<unknown>;
  timings?: Partial<WritingModeTimings>;
  onBatchResult?: (response: unknown, meta: { reqSeq: number; trigger: WritingModeTrigger; items: number }) => void;
  onError?: (err: Error) => void;
  onStateChange?: (snapshot: { activeParagraphId: string | null }) => void;
}

export interface WritingModeController {
  analyzeInitial(params: { blocks: BlockInput[] }): Promise<unknown>;
  onInput(params: { blocks: BlockInput[]; caret?: CaretInput | null; kind?: 'typing' | 'paste' | 'undo' }): void;
  onCursorMove(params: { blocks?: BlockInput[]; caret: CaretInput | null }): void;
  onSave(params?: { blocks?: BlockInput[] }): Promise<unknown>;
  onBlur(params?: { blocks?: BlockInput[] }): Promise<unknown>;
  getActiveParagraphId(): string | null;
  getSentenceStates(nodeId: string): SentenceStateEntry[];
  getCachedOverlay(nodeId: string): unknown;
  getReqSeq(): number;
  dispose(): void;
  destroy(): void;
}

export declare function splitCompletedSentences(
  text: string,
  opts?: { requireTrailingSpace?: boolean },
): SplitSentencesResult;

export declare function countWords(text: string): number;

export declare function endsWithCompletedSentenceBoundary(text: string, offset: number): boolean;

export declare function endsWithTerminalPunctuation(text: string): boolean;

export declare function createWritingModeController(opts?: WritingModeControllerOptions): WritingModeController;
