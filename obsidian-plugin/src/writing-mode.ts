// D-217: Thin adapter re-export over the single shared framework-free writing-mode core.
// Zero duplicated runtime logic; all edits happen in editor/src/writing-mode.js.

export {
  SENTENCE_STATES,
  WRITING_MODE_TRIGGERS,
  DEFAULT_TIMINGS,
  splitCompletedSentences,
  countWords,
  endsWithCompletedSentenceBoundary,
  endsWithTerminalPunctuation,
  createWritingModeController,
} from '../../editor/src/writing-mode.js';

export type {
  SentenceLifecycleState,
  WritingModeTrigger,
  WritingModeTimings,
  SentenceSpan,
  SplitSentencesResult,
  BlockInput,
  CaretInput,
  SentenceStateEntry,
  BatchRequestItem,
  DispatchBatchPayload,
  WritingModeControllerOptions,
  WritingModeController,
} from '../../editor/src/writing-mode.js';
