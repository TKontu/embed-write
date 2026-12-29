// D-216 Milestone N2: Completed-sentence-only writing-mode engine.
// Mirrors editor/src/writing-mode.js with zero DOM or Node built-in dependencies.

export const SENTENCE_STATES = Object.freeze({
  COMPOSING: 'COMPOSING',
  EDITING_MUTED: 'EDITING_MUTED',
  SCORED: 'SCORED',
} as const);

export type SentenceLifecycleState = (typeof SENTENCE_STATES)[keyof typeof SENTENCE_STATES];

export const WRITING_MODE_TRIGGERS = Object.freeze({
  PUNCTUATION_SPACE: 'punctuation_space',
  CURSOR_EXIT: 'cursor_exit',
  PASTE_UNDO: 'paste_undo',
  SAVE_BLUR: 'save_blur',
  INITIAL: 'initial',
} as const);

export type WritingModeTrigger = (typeof WRITING_MODE_TRIGGERS)[keyof typeof WRITING_MODE_TRIGGERS];

export interface WritingModeTimings {
  punctuationSpaceMs: number;
  cursorExitDwellMs: number;
  cursorExitMinWords: number;
  pasteUndoMs: number;
  saveBlurMs: number;
}

export const DEFAULT_TIMINGS: Readonly<WritingModeTimings> = Object.freeze({
  punctuationSpaceMs: 350,
  cursorExitDwellMs: 400,
  cursorExitMinWords: 3,
  pasteUndoMs: 250,
  saveBlurMs: 0,
});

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
  dispatchBatch: (payload: DispatchBatchPayload) => Promise<unknown>;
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

// Academic abbreviations that must NOT trigger a sentence split when followed by whitespace.
const ABBREV_SINGLE_RE = /(?:^|[\s(\["'—–-])(?:fig|eq|sec|ref|tab|vs|cf|etc|dr|prof|no|vol)\.$/i;
const ABBREV_DOTTED_RE = /(?:^|[\s(\["'—–-])(?:e\.g|i\.e)\.$/i;
const ABBREV_ET_AL_RE = /(?:^|[\s(\["'—–-])et\s+al\.$/i;
const SINGLE_CAPITAL_INITIAL_RE = /(?:^|[\s(\["'—–-])[A-Z]\.$/;

// Matches terminal punctuation + optional closing quotes/brackets followed by whitespace or EOF.
const BOUNDARY_RE = /([.?!])(["')\]]*)(\s+|$)/g;

function isIgnoredPeriod(text: string, punctIndex: number, punctChar: string): boolean {
  if (punctChar !== '.') return false;
  if (
    punctIndex > 0 &&
    /\d/.test(text[punctIndex - 1]) &&
    punctIndex + 1 < text.length &&
    /\d/.test(text[punctIndex + 1])
  ) {
    return true;
  }
  const prefix = text.slice(0, punctIndex + 1);
  if (ABBREV_ET_AL_RE.test(prefix)) return true;
  if (ABBREV_DOTTED_RE.test(prefix)) return true;
  if (ABBREV_SINGLE_RE.test(prefix)) return true;
  if (SINGLE_CAPITAL_INITIAL_RE.test(prefix)) return true;
  return false;
}

function trimSpan(text: string, rawStart: number, rawEnd: number): SentenceSpan | null {
  let start = rawStart;
  let end = rawEnd;
  while (start < end && /\s/.test(text[start])) start += 1;
  while (end > start && /\s/.test(text[end - 1])) end -= 1;
  if (start >= end) return null;
  return { text: text.slice(start, end), start, end };
}

/**
 * Split `text` into completed sentences and an optional unterminated trailing fragment.
 * Exact contract from `editor/src/writing-mode.js`.
 */
export function splitCompletedSentences(
  text: string,
  opts: { requireTrailingSpace?: boolean } = {},
): SplitSentencesResult {
  if (typeof text !== 'string' || text.trim().length === 0) {
    return { completed: [], incomplete: null };
  }
  const requireTrailingSpace = opts.requireTrailingSpace === true;
  const completed: SentenceSpan[] = [];
  let cursor = 0;

  BOUNDARY_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = BOUNDARY_RE.exec(text)) !== null) {
    const punctChar = match[1];
    const closers = match[2] ?? '';
    const trailingWs = match[3] ?? '';
    const punctIndex = match.index;
    const isEof = trailingWs.length === 0;

    if (isEof && requireTrailingSpace) continue;
    if (isIgnoredPeriod(text, punctIndex, punctChar)) continue;

    const sentEnd = punctIndex + 1 + closers.length;
    const span = trimSpan(text, cursor, sentEnd);
    if (span) completed.push(span);
    cursor = sentEnd + trailingWs.length;
  }

  const incomplete = cursor < text.length ? trimSpan(text, cursor, text.length) : null;
  return { completed, incomplete };
}

export function countWords(text: string): number {
  if (typeof text !== 'string') return 0;
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).filter(Boolean).length;
}

export function endsWithCompletedSentenceBoundary(text: string, offset: number): boolean {
  if (typeof text !== 'string' || typeof offset !== 'number' || offset <= 0) return false;
  const clamped = Math.min(text.length, Math.max(0, offset));
  const before = text.slice(0, clamped);
  const m = /([.?!])(["')\]]*)(\s+)$/.exec(before);
  if (!m) return false;
  return !isIgnoredPeriod(before, m.index, m[1]);
}

export function createWritingModeController(opts: WritingModeControllerOptions): WritingModeController {
  const customDispatch = opts.dispatchBatch;
  const timings: WritingModeTimings = { ...DEFAULT_TIMINGS, ...(opts.timings ?? {}) };
  const onBatchResult = opts.onBatchResult;
  const onError = opts.onError;
  const onStateChange = opts.onStateChange;

  let disposed = false;
  let reqSeq = 0;
  let activeAbort: AbortController | null = null;
  let dispatchTimer: ReturnType<typeof setTimeout> | null = null;
  let cursorExitTimer: ReturnType<typeof setTimeout> | null = null;
  let pendingExitKey: string | null = null;

  let activeParagraphId: string | null = null;
  let activeCaret: CaretInput | null = null;
  let lastDirtySentence: { nodeId: string; sentenceIndex: number; text: string } | null = null;

  let latestBlocks: BlockInput[] = [];
  const scoredTextsByNode = new Map<string, Set<string>>();
  const cachedOverlayByNode = new Map<string, unknown>();
  const sentenceStatesByNode = new Map<string, SentenceStateEntry[]>();

  function clearDispatchTimer(): void {
    if (dispatchTimer !== null) {
      clearTimeout(dispatchTimer);
      dispatchTimer = null;
    }
  }

  function clearCursorExitTimer(): void {
    if (cursorExitTimer !== null) {
      clearTimeout(cursorExitTimer);
      cursorExitTimer = null;
    }
    pendingExitKey = null;
  }

  function abortInFlight(): void {
    if (activeAbort) {
      try {
        activeAbort.abort();
      } catch {
        // already aborted
      }
      activeAbort = null;
    }
  }

  function findSentenceAtOffset(entries: SentenceStateEntry[], offset: number): SentenceStateEntry | null {
    for (const e of entries) {
      if (offset >= e.start && offset <= e.end) return e;
    }
    return entries.length > 0 ? entries[entries.length - 1] : null;
  }

  function syncBlockStates(blocks: BlockInput[], caret: CaretInput | null, markCaretDirty: boolean): void {
    latestBlocks = blocks.map((b) => ({
      nodeId: String(b.nodeId ?? ''),
      text: typeof b.text === 'string' ? b.text : '',
      sectionId: typeof b.sectionId === 'string' ? b.sectionId : 'doc',
      sectionHeading: typeof b.sectionHeading === 'string' ? b.sectionHeading : '',
    }));

    activeCaret = caret ? { nodeId: caret.nodeId, offset: caret.offset } : null;
    activeParagraphId = caret?.nodeId ?? null;

    const liveNodeIds = new Set<string>();
    for (const block of latestBlocks) {
      liveNodeIds.add(block.nodeId);
      const isCaretBlock = caret !== null && caret.nodeId === block.nodeId;
      const split = splitCompletedSentences(block.text, { requireTrailingSpace: isCaretBlock });
      const scoredSet = scoredTextsByNode.get(block.nodeId) ?? new Set<string>();
      const prevStates = sentenceStatesByNode.get(block.nodeId) ?? [];
      const cachedOverlay = cachedOverlayByNode.get(block.nodeId) ?? null;

      const entries: SentenceStateEntry[] = [];
      let idx = 0;

      for (const s of split.completed) {
        const caretInside = isCaretBlock && caret !== null && caret.offset >= s.start && caret.offset <= s.end;
        const wasScored = scoredSet.has(s.text);
        const prevAtIdx = prevStates[idx];
        let state: SentenceLifecycleState = SENTENCE_STATES.SCORED;
        if (caretInside && markCaretDirty && !wasScored) {
          state =
            prevAtIdx?.state === SENTENCE_STATES.SCORED || scoredSet.size > 0
              ? SENTENCE_STATES.EDITING_MUTED
              : SENTENCE_STATES.COMPOSING;
        } else if (!wasScored && prevAtIdx && prevAtIdx.state !== SENTENCE_STATES.SCORED) {
          state = prevAtIdx.state;
        } else if (!wasScored && scoredSet.size === 0 && isCaretBlock && caretInside) {
          state = SENTENCE_STATES.COMPOSING;
        }
        entries.push({
          index: idx,
          start: s.start,
          end: s.end,
          text: s.text,
          state,
          completed: true,
          cachedOverlay: state === SENTENCE_STATES.SCORED ? cachedOverlay : null,
        });
        idx += 1;
      }

      if (split.incomplete) {
        const s = split.incomplete;
        const prevAtIdx = prevStates[idx];
        const hadScoredHere =
          prevAtIdx?.state === SENTENCE_STATES.SCORED ||
          (idx === 0 && scoredSet.size > 0 && split.completed.length === 0);
        const state: SentenceLifecycleState = hadScoredHere
          ? SENTENCE_STATES.EDITING_MUTED
          : SENTENCE_STATES.COMPOSING;
        entries.push({
          index: idx,
          start: s.start,
          end: s.end,
          text: s.text,
          state,
          completed: false,
          cachedOverlay: null,
        });
      }

      sentenceStatesByNode.set(block.nodeId, entries);

      if (isCaretBlock && markCaretDirty && caret !== null) {
        const activeEntry = findSentenceAtOffset(entries, caret.offset);
        if (activeEntry && activeEntry.state !== SENTENCE_STATES.SCORED) {
          lastDirtySentence = {
            nodeId: block.nodeId,
            sentenceIndex: activeEntry.index,
            text: activeEntry.text,
          };
        }
      }
    }

    for (const oldId of [...sentenceStatesByNode.keys()]) {
      if (!liveNodeIds.has(oldId)) {
        sentenceStatesByNode.delete(oldId);
      }
    }

    onStateChange?.({ activeParagraphId });
  }

  function recordScoredResponse(response: unknown, sealedBlocks: BlockInput[]): void {
    for (const b of sealedBlocks) {
      const split = splitCompletedSentences(b.text);
      const set = new Set(split.completed.map((s) => s.text));
      if (split.incomplete && split.incomplete.text) {
        set.add(split.incomplete.text);
      }
      scoredTextsByNode.set(b.nodeId, set);
    }

    if (response && typeof response === 'object') {
      const obj = response as Record<string, unknown>;
      const results = Array.isArray(response)
        ? response
        : Array.isArray(obj.results)
          ? obj.results
          : [];
      for (const entry of results) {
        if (!entry || typeof entry !== 'object') continue;
        const rec = entry as Record<string, unknown>;
        const inner = rec.result && typeof rec.result === 'object' ? (rec.result as Record<string, unknown>) : rec;
        const nodeId =
          typeof inner.node_id === 'string'
            ? inner.node_id
            : typeof rec.id === 'string'
              ? rec.id
              : '';
        if (nodeId && Array.isArray(inner.signals)) {
          cachedOverlayByNode.set(nodeId, inner.signals);
        }
      }
    }

    for (const b of latestBlocks) {
      const entries = sentenceStatesByNode.get(b.nodeId);
      if (!entries) continue;
      const scoredSet = scoredTextsByNode.get(b.nodeId) ?? new Set<string>();
      const overlay = cachedOverlayByNode.get(b.nodeId) ?? null;
      for (const e of entries) {
        if (scoredSet.has(e.text)) {
          e.state = SENTENCE_STATES.SCORED;
          e.cachedOverlay = overlay;
        }
      }
    }
  }

  async function dispatchSealed(blocks: BlockInput[], trigger: WritingModeTrigger): Promise<unknown> {
    if (disposed) return null;
    clearDispatchTimer();
    clearCursorExitTimer();
    abortInFlight();

    const mySeq = ++reqSeq;
    const controller = new AbortController();
    activeAbort = controller;

    const nonEmpty = blocks.filter((b) => typeof b.text === 'string' && b.text.trim().length > 0);
    const items: BatchRequestItem[] = nonEmpty.map((b) => ({
      node_id: b.nodeId,
      text: b.text,
      level: 'paragraph',
      section_id: b.sectionId ?? 'doc',
      section_heading: b.sectionHeading ?? '',
    }));

    try {
      const response = await customDispatch({
        items,
        reqSeq: mySeq,
        trigger,
        signal: controller.signal,
      });
      if (disposed || mySeq !== reqSeq || controller.signal.aborted) return null;
      activeAbort = null;
      lastDirtySentence = null;
      recordScoredResponse(response, nonEmpty);
      onBatchResult?.(response, { reqSeq: mySeq, trigger, items: items.length });
      return response;
    } catch (err) {
      const isAbort =
        err instanceof Error && err.name === 'AbortError';
      if (disposed || mySeq !== reqSeq || controller.signal.aborted || isAbort) {
        return null;
      }
      onError?.(err instanceof Error ? err : new Error(String(err)));
      return null;
    }
  }

  function scheduleSealed(blocks: BlockInput[], trigger: WritingModeTrigger, delayMs: number): void {
    if (disposed) return;
    clearDispatchTimer();
    const snapshot = blocks.map((b) => ({ ...b }));
    if (delayMs <= 0) {
      void dispatchSealed(snapshot, trigger);
      return;
    }
    dispatchTimer = setTimeout(() => {
      dispatchTimer = null;
      void dispatchSealed(snapshot, trigger);
    }, delayMs);
    (dispatchTimer as unknown as { unref?: () => void })?.unref?.();
  }

  function teardown(): void {
    disposed = true;
    clearDispatchTimer();
    clearCursorExitTimer();
    abortInFlight();
  }

  return {
    async analyzeInitial({ blocks }) {
      if (disposed) return null;
      syncBlockStates(blocks, null, false);
      return dispatchSealed(latestBlocks, WRITING_MODE_TRIGGERS.INITIAL);
    },

    onInput({ blocks, caret = null, kind = 'typing' }) {
      if (disposed) return;
      clearCursorExitTimer();
      syncBlockStates(blocks, caret, kind === 'typing');

      if (kind === 'paste' || kind === 'undo') {
        scheduleSealed(latestBlocks, WRITING_MODE_TRIGGERS.PASTE_UNDO, timings.pasteUndoMs);
        return;
      }

      if (caret) {
        const block = latestBlocks.find((b) => b.nodeId === caret.nodeId);
        if (block && endsWithCompletedSentenceBoundary(block.text, caret.offset)) {
          scheduleSealed(latestBlocks, WRITING_MODE_TRIGGERS.PUNCTUATION_SPACE, timings.punctuationSpaceMs);
        } else {
          // Resumed typing mid-sentence: cancel any pending boundary debounce so no fetch fires mid-sentence.
          clearDispatchTimer();
        }
      }
    },

    onCursorMove({ blocks, caret }) {
      if (disposed) return;
      const nextBlocks = blocks ?? latestBlocks;
      const prevDirty = lastDirtySentence;
      syncBlockStates(nextBlocks, caret, false);

      if (!prevDirty) return;
      const stillInDirty =
        caret !== null &&
        caret.nodeId === prevDirty.nodeId &&
        (() => {
          const entries = sentenceStatesByNode.get(prevDirty.nodeId) ?? [];
          const active = findSentenceAtOffset(entries, caret.offset);
          return active !== null && active.index === prevDirty.sentenceIndex;
        })();

      const exitKey = `${prevDirty.nodeId}:${prevDirty.sentenceIndex}`;
      if (stillInDirty) {
        if (pendingExitKey === exitKey) clearCursorExitTimer();
        return;
      }

      if (countWords(prevDirty.text) < timings.cursorExitMinWords) {
        return;
      }

      clearCursorExitTimer();
      pendingExitKey = exitKey;
      const snapshot = latestBlocks.map((b) => ({ ...b }));
      cursorExitTimer = setTimeout(() => {
        cursorExitTimer = null;
        pendingExitKey = null;
        void dispatchSealed(snapshot, WRITING_MODE_TRIGGERS.CURSOR_EXIT);
      }, timings.cursorExitDwellMs);
      (cursorExitTimer as unknown as { unref?: () => void })?.unref?.();
    },

    onSave(params = {}) {
      if (disposed) return Promise.resolve(null);
      const nextBlocks = params.blocks ?? latestBlocks;
      syncBlockStates(nextBlocks, activeCaret, false);
      return dispatchSealed(latestBlocks, WRITING_MODE_TRIGGERS.SAVE_BLUR);
    },

    onBlur(params = {}) {
      if (disposed) return Promise.resolve(null);
      const nextBlocks = params.blocks ?? latestBlocks;
      syncBlockStates(nextBlocks, null, false);
      return dispatchSealed(latestBlocks, WRITING_MODE_TRIGGERS.SAVE_BLUR);
    },

    getActiveParagraphId() {
      return activeParagraphId;
    },

    getSentenceStates(nodeId) {
      return (sentenceStatesByNode.get(nodeId) ?? []).map((e) => ({ ...e }));
    },

    getCachedOverlay(nodeId) {
      return cachedOverlayByNode.get(nodeId) ?? null;
    },

    getReqSeq() {
      return reqSeq;
    },

    dispose: teardown,
    destroy: teardown,
  };
}
