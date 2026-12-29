// @ts-check
// D-216 Milestone N1: Framework-free completed-sentence-only writing-mode engine.
// Zero DOM, framework, or Node built-in dependencies so both the Web shell (editor/demo/)
// and Milestone N2's Obsidian plugin can share or port the exact contract.

export const SENTENCE_STATES = Object.freeze({
  COMPOSING: 'COMPOSING',
  EDITING_MUTED: 'EDITING_MUTED',
  SCORED: 'SCORED',
});

export const WRITING_MODE_TRIGGERS = Object.freeze({
  PUNCTUATION_SPACE: 'punctuation_space',
  CURSOR_EXIT: 'cursor_exit',
  PASTE_UNDO: 'paste_undo',
  SAVE_BLUR: 'save_blur',
  INITIAL: 'initial',
});

export const DEFAULT_TIMINGS = Object.freeze({
  punctuationSpaceMs: 350,
  cursorExitDwellMs: 400,
  cursorExitMinWords: 3,
  pasteUndoMs: 250,
  saveBlurMs: 0,
});

// Academic abbreviations that must NOT trigger a sentence split when followed by whitespace.
const ABBREV_SINGLE_RE = /(?:^|[\s(\["'—–-])(?:fig|eq|sec|ref|tab|vs|cf|etc|dr|prof|no|vol)\.$/i;
const ABBREV_DOTTED_RE = /(?:^|[\s(\["'—–-])(?:e\.g|i\.e)\.$/i;
const ABBREV_ET_AL_RE = /(?:^|[\s(\["'—–-])et\s+al\.$/i;
const SINGLE_CAPITAL_INITIAL_RE = /(?:^|[\s(\["'—–-])[A-Z]\.$/;

// Matches terminal punctuation + optional closing quotes/brackets followed by whitespace or EOF.
const BOUNDARY_RE = /([.?!])(["')\]]*)(\s+|$)/g;

/**
 * Return true if the period at `punctIndex` in `text` belongs to an academic abbreviation
 * or single-capital initial (e.g. `Fig.`, `et al.`, `e.g.`, `J.`).
 * @param {string} text
 * @param {number} punctIndex
 * @param {string} punctChar
 * @returns {boolean}
 */
function isIgnoredPeriod(text, punctIndex, punctChar) {
  if (punctChar !== '.') return false;
  // Decimal check: digit immediately before and after (already avoided by \s+|$ unless malformed).
  if (punctIndex > 0 && /\d/.test(text[punctIndex - 1]) && punctIndex + 1 < text.length && /\d/.test(text[punctIndex + 1])) {
    return true;
  }
  const prefix = text.slice(0, punctIndex + 1);
  if (ABBREV_ET_AL_RE.test(prefix)) return true;
  if (ABBREV_DOTTED_RE.test(prefix)) return true;
  if (ABBREV_SINGLE_RE.test(prefix)) return true;
  if (SINGLE_CAPITAL_INITIAL_RE.test(prefix)) return true;
  return false;
}

/**
 * Trim whitespace from a substring range `[rawStart, rawEnd)` and return `{ text, start, end }`
 * or `null` if empty.
 * @param {string} text
 * @param {number} rawStart
 * @param {number} rawEnd
 * @returns {{ text: string, start: number, end: number } | null}
 */
function trimSpan(text, rawStart, rawEnd) {
  let start = rawStart;
  let end = rawEnd;
  while (start < end && /\s/.test(text[start])) start += 1;
  while (end > start && /\s/.test(text[end - 1])) end -= 1;
  if (start >= end) return null;
  return { text: text.slice(start, end), start, end };
}

/**
 * Split `text` into completed sentences and an optional unterminated trailing fragment.
 * Splits on `[.?!]["')\]]*\s+` (and terminal punctuation at EOF unless `requireTrailingSpace` is true)
 * while ignoring academic abbreviations (`e.g.`, `i.e.`, `et al.`, `Fig.`, `Eq.`, `Sec.`, `Ref.`,
 * `Tab.`, `vs.`, `cf.`, `etc.`, `Dr.`, `Prof.`, `No.`, `Vol.`, single capital initials, and decimals).
 *
 * @param {string} text
 * @param {{ requireTrailingSpace?: boolean }} [opts]
 * @returns {{ completed: Array<{ text: string, start: number, end: number }>, incomplete: { text: string, start: number, end: number } | null }}
 */
export function splitCompletedSentences(text, opts = {}) {
  if (typeof text !== 'string' || text.trim().length === 0) {
    return { completed: [], incomplete: null };
  }
  const requireTrailingSpace = opts.requireTrailingSpace === true;
  /** @type {Array<{ text: string, start: number, end: number }>} */
  const completed = [];
  let cursor = 0;

  BOUNDARY_RE.lastIndex = 0;
  /** @type {RegExpExecArray | null} */
  let match;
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

/**
 * Count whitespace-delimited words in `text`.
 * @param {string} text
 * @returns {number}
 */
export function countWords(text) {
  if (typeof text !== 'string') return 0;
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).filter(Boolean).length;
}

/**
 * Return true if the characters immediately before `offset` in `text` end with
 * non-abbreviation terminal punctuation followed by whitespace (space or Enter).
 * @param {string} text
 * @param {number} offset
 * @returns {boolean}
 */
export function endsWithCompletedSentenceBoundary(text, offset) {
  if (typeof text !== 'string' || typeof offset !== 'number' || offset <= 0) return false;
  const clamped = Math.min(text.length, Math.max(0, offset));
  const before = text.slice(0, clamped);
  const m = /([.?!])(["')\]]*)(\s+)$/.exec(before);
  if (!m) return false;
  const punctIndex = m.index;
  const punctChar = m[1];
  return !isIgnoredPeriod(before, punctIndex, punctChar);
}

/**
 * Return true if `text` (ignoring trailing whitespace) ends with non-abbreviation terminal
 * punctuation (e.g. `Hello world.` right before ProseMirror splits the paragraph on Enter).
 * @param {string} text
 * @returns {boolean}
 */
export function endsWithTerminalPunctuation(text) {
  if (typeof text !== 'string') return false;
  const trimmed = text.trimEnd();
  if (!trimmed) return false;
  const m = /([.?!])(["')\]]*)$/.exec(trimmed);
  if (!m) return false;
  return !isIgnoredPeriod(trimmed, m.index, m[1]);
}

/**
 * @typedef {{ nodeId: string, text: string, sectionId?: string, sectionHeading?: string }} BlockInput
 * @typedef {{ nodeId: string, offset: number }} CaretInput
 * @typedef {{ index: number, start: number, end: number, text: string, state: 'COMPOSING' | 'EDITING_MUTED' | 'SCORED', completed: boolean, cachedOverlay: unknown }} SentenceStateEntry
 */

/**
 * Create a framework-free completed-sentence-only writing-mode controller.
 *
 * Invariants (D-216):
 * - The sentence containing the caret (`COMPOSING` / `EDITING_MUTED`) never triggers `/v1/batch`,
 *   flashes tint, or shifts margin pills mid-sentence.
 * - Untouched `SCORED` sentences preserve their cached overlays (`0` flicker).
 * - Seals and dispatches a full-sealed batch (`req_seq` + `AbortController`) only on:
 *   1. Punctuation + space/Enter (`350 ms` debounce)
 *   2. Cursor exit from an edited sentence (`400 ms` dwell, `>= 3` words)
 *   3. Paste/undo diff (`250 ms` debounce)
 *   4. Save or editor blur (`0 ms` immediate)
 * - `.dispose()` / `.destroy()` clears all timers and aborts pending requests cleanly.
 *
 * @param {{
 *   endpoint?: string,
 *   fetchImpl?: typeof fetch,
 *   dispatchBatch?: (payload: { items: Array<{ node_id: string, text: string, level: 'paragraph', section_id: string, section_heading: string }>, reqSeq: number, trigger: string, signal: AbortSignal }) => Promise<unknown>,
 *   timings?: Partial<typeof DEFAULT_TIMINGS>,
 *   onBatchResult?: (response: unknown, meta: { reqSeq: number, trigger: string, items: number }) => void,
 *   onError?: (err: Error) => void,
 *   onStateChange?: (snapshot: { activeParagraphId: string | null }) => void,
 * }} [opts]
 */
export function createWritingModeController(opts = {}) {
  const endpoint = opts.endpoint ?? 'http://127.0.0.1:8765/v1/batch';
  const fetchImpl = opts.fetchImpl ?? globalThis.fetch;
  const customDispatch = opts.dispatchBatch;
  const timings = { ...DEFAULT_TIMINGS, ...(opts.timings ?? {}) };
  const onBatchResult = opts.onBatchResult;
  const onError = opts.onError;
  const onStateChange = opts.onStateChange;

  let disposed = false;
  let reqSeq = 0;
  /** @type {AbortController | null} */
  let activeAbort = null;
  /** @type {ReturnType<typeof setTimeout> | null} */
  let dispatchTimer = null;
  /** @type {ReturnType<typeof setTimeout> | null} */
  let cursorExitTimer = null;
  /** @type {string | null} */
  let pendingExitKey = null;

  /** @type {string | null} */
  let activeParagraphId = null;
  /** @type {CaretInput | null} */
  let activeCaret = null;
  /** @type {{ nodeId: string, sentenceIndex: number, text: string } | null} */
  let lastDirtySentence = null;

  /** @type {BlockInput[]} */
  let latestBlocks = [];
  /** @type {Map<string, Set<string>>} */
  const scoredTextsByNode = new Map();
  /** @type {Map<string, unknown>} */
  const cachedOverlayByNode = new Map();
  /** @type {Map<string, SentenceStateEntry[]>} */
  const sentenceStatesByNode = new Map();

  function clearDispatchTimer() {
    if (dispatchTimer !== null) {
      clearTimeout(dispatchTimer);
      dispatchTimer = null;
    }
  }

  function clearCursorExitTimer() {
    if (cursorExitTimer !== null) {
      clearTimeout(cursorExitTimer);
      cursorExitTimer = null;
    }
    pendingExitKey = null;
  }

  function abortInFlight() {
    if (activeAbort) {
      try { activeAbort.abort(); } catch { /* already aborted */ }
      activeAbort = null;
    }
  }

  /**
   * Recompute sentence states for all `blocks` given `caret`.
   * @param {BlockInput[]} blocks
   * @param {CaretInput | null} caret
   * @param {boolean} markCaretDirty
   */
  function syncBlockStates(blocks, caret, markCaretDirty) {
    latestBlocks = blocks.map((b) => ({
      nodeId: String(b.nodeId ?? ''),
      text: typeof b.text === 'string' ? b.text : '',
      sectionId: typeof b.sectionId === 'string' ? b.sectionId : 'doc',
      sectionHeading: typeof b.sectionHeading === 'string' ? b.sectionHeading : '',
    }));

    activeCaret = caret ? { nodeId: caret.nodeId, offset: caret.offset } : null;
    activeParagraphId = caret?.nodeId ?? null;

    const liveNodeIds = new Set();
    for (const block of latestBlocks) {
      liveNodeIds.add(block.nodeId);
      const isCaretBlock = caret !== null && caret.nodeId === block.nodeId;
      const split = splitCompletedSentences(block.text, { requireTrailingSpace: isCaretBlock });
      const scoredSet = scoredTextsByNode.get(block.nodeId) ?? new Set();
      const prevStates = sentenceStatesByNode.get(block.nodeId) ?? [];
      const cachedOverlay = cachedOverlayByNode.get(block.nodeId) ?? null;

      /** @type {SentenceStateEntry[]} */
      const entries = [];
      let idx = 0;

      for (const s of split.completed) {
        const caretInside = isCaretBlock && caret.offset >= s.start && caret.offset <= s.end;
        const wasScored = scoredSet.has(s.text);
        const prevAtIdx = prevStates[idx];
        let state = SENTENCE_STATES.SCORED;
        if (caretInside && markCaretDirty && !wasScored) {
          state = prevAtIdx?.state === SENTENCE_STATES.SCORED || scoredSet.size > 0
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
        const hadScoredHere = prevAtIdx?.state === SENTENCE_STATES.SCORED
          || (idx === 0 && scoredSet.size > 0 && split.completed.length === 0);
        const state = hadScoredHere ? SENTENCE_STATES.EDITING_MUTED : SENTENCE_STATES.COMPOSING;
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

      if (isCaretBlock && markCaretDirty) {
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

  /**
   * @param {SentenceStateEntry[]} entries
   * @param {number} offset
   * @returns {SentenceStateEntry | null}
   */
  function findSentenceAtOffset(entries, offset) {
    for (const e of entries) {
      if (offset >= e.start && offset <= e.end) return e;
    }
    return entries.length > 0 ? entries[entries.length - 1] : null;
  }

  /**
   * Extract overlays per node from a standard `/v1/batch` response and cache them.
   * @param {unknown} response
   * @param {BlockInput[]} sealedBlocks
   */
  function recordScoredResponse(response, sealedBlocks) {
    for (const b of sealedBlocks) {
      const split = splitCompletedSentences(b.text);
      const set = new Set(split.completed.map((s) => s.text));
      if (split.incomplete && split.incomplete.text) {
        set.add(split.incomplete.text);
      }
      scoredTextsByNode.set(b.nodeId, set);
    }

    if (response && typeof response === 'object') {
      const results = Array.isArray(response)
        ? response
        : (Array.isArray(/** @type {any} */ (response).results) ? /** @type {any} */ (response).results : []);
      for (const entry of results) {
        if (!entry || typeof entry !== 'object') continue;
        const inner = entry.result && typeof entry.result === 'object' ? entry.result : entry;
        const nodeId = typeof inner.node_id === 'string'
          ? inner.node_id
          : (typeof entry.id === 'string' ? entry.id : '');
        if (nodeId && Array.isArray(inner.signals)) {
          cachedOverlayByNode.set(nodeId, inner.signals);
        }
      }
    }

    // Promote sealed sentences to SCORED while preserving active composing sentence if caret moved on.
    for (const b of latestBlocks) {
      const entries = sentenceStatesByNode.get(b.nodeId);
      if (!entries) continue;
      const scoredSet = scoredTextsByNode.get(b.nodeId) ?? new Set();
      const overlay = cachedOverlayByNode.get(b.nodeId) ?? null;
      for (const e of entries) {
        if (scoredSet.has(e.text)) {
          e.state = SENTENCE_STATES.SCORED;
          e.cachedOverlay = overlay;
        }
      }
    }
  }

  /**
   * Seal and dispatch a full-sealed batch immediately with monotonic `req_seq` + `AbortController`.
   * @param {BlockInput[]} blocks
   * @param {string} trigger
   */
  async function dispatchSealed(blocks, trigger) {
    if (disposed) return null;
    clearDispatchTimer();
    clearCursorExitTimer();
    abortInFlight();

    const mySeq = ++reqSeq;
    const controller = new AbortController();
    activeAbort = controller;

    const nonEmpty = blocks.filter((b) => typeof b.text === 'string' && b.text.trim().length > 0);
    const items = nonEmpty.map((b) => ({
      node_id: b.nodeId,
      text: b.text,
      level: /** @type {const} */ ('paragraph'),
      section_id: b.sectionId ?? 'doc',
      section_heading: b.sectionHeading ?? '',
    }));

    try {
      let response;
      if (customDispatch) {
        response = await customDispatch({ items, reqSeq: mySeq, trigger, signal: controller.signal });
      } else {
        const res = await fetchImpl(endpoint, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ req_seq: mySeq, items }),
          signal: controller.signal,
        });
        if (!res.ok) throw new Error(`writing-mode batch failed (HTTP ${res.status})`);
        response = await res.json();
      }
      if (disposed || mySeq !== reqSeq || controller.signal.aborted) return null;
      activeAbort = null;
      lastDirtySentence = null;
      recordScoredResponse(response, nonEmpty);
      onBatchResult?.(response, { reqSeq: mySeq, trigger, items: items.length });
      return response;
    } catch (err) {
      if (disposed || mySeq !== reqSeq || controller.signal.aborted || (err && /** @type {any} */ (err).name === 'AbortError')) {
        return null;
      }
      onError?.(err instanceof Error ? err : new Error(String(err)));
      return null;
    }
  }

  /**
   * Schedule a debounced sealed dispatch.
   * @param {BlockInput[]} blocks
   * @param {string} trigger
   * @param {number} delayMs
   */
  function scheduleSealed(blocks, trigger, delayMs) {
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
    /** @type {any} */ (dispatchTimer)?.unref?.();
  }

  return {
    /**
     * Initial document load: seals all existing completed blocks and dispatches once.
     * @param {{ blocks: BlockInput[] }} params
     */
    async analyzeInitial({ blocks }) {
      if (disposed) return null;
      syncBlockStates(blocks, null, false);
      return dispatchSealed(latestBlocks, WRITING_MODE_TRIGGERS.INITIAL);
    },

    /**
     * Handle typing, paste, or undo input.
     * Never dispatches mid-sentence during normal typing.
     * @param {{ blocks: BlockInput[], caret?: CaretInput | null, kind?: 'typing' | 'paste' | 'undo' }} params
     */
    onInput({ blocks, caret = null, kind = 'typing' }) {
      if (disposed) return;
      clearCursorExitTimer();
      const prevCaretNodeId = activeCaret?.nodeId ?? null;
      const prevBlockCount = latestBlocks.length;
      syncBlockStates(blocks, caret, kind === 'typing');

      if (kind === 'paste' || kind === 'undo') {
        scheduleSealed(latestBlocks, WRITING_MODE_TRIGGERS.PASTE_UNDO, timings.pasteUndoMs);
        return;
      }

      if (caret) {
        const caretIdx = latestBlocks.findIndex((b) => b.nodeId === caret.nodeId);
        const block = caretIdx >= 0 ? latestBlocks[caretIdx] : null;
        if (block && endsWithCompletedSentenceBoundary(block.text, caret.offset)) {
          scheduleSealed(latestBlocks, WRITING_MODE_TRIGGERS.PUNCTUATION_SPACE, timings.punctuationSpaceMs);
          return;
        }
        // ProseMirror Enter-split immediately after terminal punctuation (e.g. "Hello world." -> Enter -> new empty paragraph):
        // detect the completed previous paragraph and trigger the sealed punctuation-space dispatch.
        if (
          caret.offset === 0
          && caretIdx > 0
          && (latestBlocks.length > prevBlockCount || (prevCaretNodeId !== null && prevCaretNodeId !== caret.nodeId))
        ) {
          const prevBlock = latestBlocks[caretIdx - 1];
          if (prevBlock && endsWithTerminalPunctuation(prevBlock.text)) {
            scheduleSealed(latestBlocks, WRITING_MODE_TRIGGERS.PUNCTUATION_SPACE, timings.punctuationSpaceMs);
            return;
          }
        }
        // Resumed typing mid-sentence: cancel any pending boundary debounce so no fetch fires mid-sentence.
        clearDispatchTimer();
      }
    },

    /**
     * Handle caret movement. If the caret exits an edited sentence with >= 3 words,
     * schedules a sealed batch after `cursorExitDwellMs` (400 ms).
     * @param {{ blocks?: BlockInput[], caret: CaretInput | null }} params
     */
    onCursorMove({ blocks, caret }) {
      if (disposed) return;
      const nextBlocks = blocks ?? latestBlocks;
      const prevDirty = lastDirtySentence;
      syncBlockStates(nextBlocks, caret, false);

      if (!prevDirty) return;
      const stillInDirty = caret !== null
        && caret.nodeId === prevDirty.nodeId
        && (() => {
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
      /** @type {any} */ (cursorExitTimer)?.unref?.();
    },

    /**
     * Immediate (0 ms) sealed dispatch on explicit Save.
     * @param {{ blocks?: BlockInput[] }} [params]
     */
    onSave(params = {}) {
      if (disposed) return Promise.resolve(null);
      const nextBlocks = params.blocks ?? latestBlocks;
      syncBlockStates(nextBlocks, activeCaret, false);
      return dispatchSealed(latestBlocks, WRITING_MODE_TRIGGERS.SAVE_BLUR);
    },

    /**
     * Immediate (0 ms) sealed dispatch on editor blur (clears active paragraph so pills can appear).
     * @param {{ blocks?: BlockInput[] }} [params]
     */
    onBlur(params = {}) {
      if (disposed) return Promise.resolve(null);
      const nextBlocks = params.blocks ?? latestBlocks;
      syncBlockStates(nextBlocks, null, false);
      return dispatchSealed(latestBlocks, WRITING_MODE_TRIGGERS.SAVE_BLUR);
    },

    /** @returns {string | null} */
    getActiveParagraphId() {
      return activeParagraphId;
    },

    /** @param {string} nodeId @returns {SentenceStateEntry[]} */
    getSentenceStates(nodeId) {
      return (sentenceStatesByNode.get(nodeId) ?? []).map((e) => ({ ...e }));
    },

    /** @param {string} nodeId @returns {unknown} */
    getCachedOverlay(nodeId) {
      return cachedOverlayByNode.get(nodeId) ?? null;
    },

    /** @returns {number} */
    getReqSeq() {
      return reqSeq;
    },

    /** Clear all timers and abort any in-flight request. */
    dispose() {
      disposed = true;
      clearDispatchTimer();
      clearCursorExitTimer();
      abortInFlight();
    },

    /** Alias for dispose(). */
    destroy() {
      disposed = true;
      clearDispatchTimer();
      clearCursorExitTimer();
      abortInFlight();
    },
  };
}
