// D-216 Milestone N2: CodeMirror 6 SentenceStateField, BatchSyncPlugin,
// non-reflowing Decoration.mark role tints, and <= 1 quiet paragraph margin pill.

import {
  EditorState,
  RangeSetBuilder,
  StateEffect,
  StateField,
  type Extension,
  type Text,
} from '@codemirror/state';
import {
  Decoration,
  EditorView,
  ViewPlugin,
  WidgetType,
  type DecorationSet,
  type ViewUpdate,
} from '@codemirror/view';
import {
  createWritingModeController,
  splitCompletedSentences,
  type BlockInput,
  type CaretInput,
  type WritingModeController,
  type WritingModeTimings,
} from './writing-mode';
import {
  extractParagraphRole,
  flattenBatchSignals,
  makePairKey,
  selectParagraphGuidingNote,
  type BatchResponse,
  type ParagraphGuidingNote,
  type RoleSpec,
  type StwSignal,
} from './signals';
import type { LoopbackAnalysisClient } from './client';

export interface ParsedSentence {
  index: number;
  from: number;
  to: number;
  localStart: number;
  localEnd: number;
  text: string;
  completed: boolean;
}

export interface ParsedParagraph {
  nodeId: string;
  from: number;
  to: number;
  text: string;
  sectionId: string;
  sectionHeading: string;
  sentences: ParsedSentence[];
}

export interface SentenceFieldState {
  paragraphs: ParsedParagraph[];
  activeParagraphId: string | null;
  activeSentenceKey: string | null;
}

const FENCE_OPEN_RE = /^\s{0,3}(`{3,}|~{3,})/;
const HEADING_RE = /^\s{0,3}(#{1,6})\s+(.*)$/;
const HR_RE = /^\s{0,3}(?:[-*_]\s*){3,}$/;
const TABLE_SEP_RE = /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/;
const TABLE_PIPE_ROW_RE = /^\s*\|.*\|\s*$/;

function slugifyHeading(heading: string, index: number): string {
  const slug = heading
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return slug ? `sec-${slug}` : `sec-${index}`;
}

/**
 * Parse Markdown prose paragraphs from a CM6 `Text` document while skipping:
 * - YAML frontmatter (`--- ... ---`)
 * - Fenced code blocks (```` ``` ```` / `~~~`)
 * - Display math blocks (`$$ ... $$`)
 * - Markdown tables (`| ... |` and separator rows)
 * - Headings (tracked as section context for subsequent paragraphs)
 */
export function parseMarkdownParagraphs(doc: Text, caretPos: number | null = null): ParsedParagraph[] {
  const totalLines = doc.lines;
  let lineNo = 1;

  // 1. Skip YAML frontmatter if document starts with `---`
  if (totalLines >= 1 && /^---\s*$/.test(doc.line(1).text)) {
    let closedAt = -1;
    for (let i = 2; i <= totalLines; i += 1) {
      const t = doc.line(i).text;
      if (/^(?:---|\.\.\.)\s*$/.test(t)) {
        closedAt = i;
        break;
      }
    }
    if (closedAt > 0) {
      lineNo = closedAt + 1;
    }
  }

  let sectionId = 'doc';
  let sectionHeading = '';
  let sectionCounter = 0;
  let paraCounter = 0;
  const paragraphs: ParsedParagraph[] = [];

  let inFence = false;
  let fenceChar = '';
  let fenceLen = 0;
  let inMath = false;

  let bufFrom = -1;
  let bufTo = -1;

  const flushParagraph = (): void => {
    if (bufFrom < 0 || bufTo <= bufFrom) {
      bufFrom = -1;
      bufTo = -1;
      return;
    }
    const text = doc.sliceString(bufFrom, bufTo);
    if (!text.trim()) {
      bufFrom = -1;
      bufTo = -1;
      return;
    }
    paraCounter += 1;
    const nodeId = `p${paraCounter}`;
    const isCaretPara = caretPos !== null && caretPos >= bufFrom && caretPos <= bufTo;
    const split = splitCompletedSentences(text, { requireTrailingSpace: isCaretPara });
    const sentences: ParsedSentence[] = [];
    let sIdx = 0;
    for (const s of split.completed) {
      sentences.push({
        index: sIdx,
        from: bufFrom + s.start,
        to: bufFrom + s.end,
        localStart: s.start,
        localEnd: s.end,
        text: s.text,
        completed: true,
      });
      sIdx += 1;
    }
    if (split.incomplete) {
      sentences.push({
        index: sIdx,
        from: bufFrom + split.incomplete.start,
        to: bufFrom + split.incomplete.end,
        localStart: split.incomplete.start,
        localEnd: split.incomplete.end,
        text: split.incomplete.text,
        completed: false,
      });
    }

    paragraphs.push({
      nodeId,
      from: bufFrom,
      to: bufTo,
      text,
      sectionId,
      sectionHeading,
      sentences,
    });
    bufFrom = -1;
    bufTo = -1;
  };

  while (lineNo <= totalLines) {
    const line = doc.line(lineNo);
    const text = line.text;
    const trimmed = text.trim();

    // Fenced code block handling
    if (inFence) {
      const closeRe = new RegExp(`^\\s{0,3}${fenceChar}{${fenceLen},}\\s*$`);
      if (closeRe.test(text)) {
        inFence = false;
        fenceChar = '';
        fenceLen = 0;
      }
      lineNo += 1;
      continue;
    }

    const fenceMatch = FENCE_OPEN_RE.exec(text);
    if (fenceMatch) {
      flushParagraph();
      inFence = true;
      fenceChar = fenceMatch[1][0];
      fenceLen = fenceMatch[1].length;
      lineNo += 1;
      continue;
    }

    // Display math block (`$$ ... $$`)
    if (inMath) {
      if (trimmed.endsWith('$$')) {
        inMath = false;
      }
      lineNo += 1;
      continue;
    }

    if (trimmed.startsWith('$$')) {
      flushParagraph();
      // Single-line `$$ a + b = c $$` vs multi-line `$$`
      if (trimmed.length === 2 || !trimmed.endsWith('$$')) {
        inMath = true;
      }
      lineNo += 1;
      continue;
    }

    // Blank line or horizontal rule
    if (!trimmed || HR_RE.test(text)) {
      flushParagraph();
      lineNo += 1;
      continue;
    }

    // Heading
    const headingMatch = HEADING_RE.exec(text);
    if (headingMatch) {
      flushParagraph();
      sectionCounter += 1;
      sectionHeading = headingMatch[2].trim();
      sectionId = slugifyHeading(sectionHeading, sectionCounter);
      lineNo += 1;
      continue;
    }

    // Markdown table: either pipe-delimited row or header row followed by table separator
    const nextLineText = lineNo < totalLines ? doc.line(lineNo + 1).text : '';
    const isTableStart =
      TABLE_PIPE_ROW_RE.test(text) ||
      TABLE_SEP_RE.test(text) ||
      (text.includes('|') && TABLE_SEP_RE.test(nextLineText));
    if (isTableStart) {
      flushParagraph();
      lineNo += 1;
      while (lineNo <= totalLines) {
        const t = doc.line(lineNo).text;
        if (!t.trim() || (!t.includes('|') && !TABLE_SEP_RE.test(t))) break;
        lineNo += 1;
      }
      continue;
    }

    // Regular prose line
    if (bufFrom < 0) {
      bufFrom = line.from;
    }
    bufTo = line.to;
    lineNo += 1;
  }

  flushParagraph();
  return paragraphs;
}

function computeSentenceFieldState(state: EditorState): SentenceFieldState {
  const caretPos = state.selection.main.head;
  const paragraphs = parseMarkdownParagraphs(state.doc, caretPos);
  let activeParagraphId: string | null = null;
  let activeSentenceKey: string | null = null;

  for (const para of paragraphs) {
    if (caretPos >= para.from && caretPos <= para.to) {
      activeParagraphId = para.nodeId;
      for (const s of para.sentences) {
        if (caretPos >= s.from && caretPos <= s.to) {
          activeSentenceKey = `${para.nodeId}:${s.index}`;
          break;
        }
      }
      if (!activeSentenceKey && para.sentences.length > 0) {
        const last = para.sentences[para.sentences.length - 1];
        activeSentenceKey = `${para.nodeId}:${last.index}`;
      }
      break;
    }
  }

  return { paragraphs, activeParagraphId, activeSentenceKey };
}

/**
 * CodeMirror 6 `SentenceStateField` parsing Markdown paragraphs (skipping YAML frontmatter,
 * fenced code blocks, display math blocks, and tables) and tracking active caret sentence.
 */
export const sentenceStateField = StateField.define<SentenceFieldState>({
  create(state) {
    return computeSentenceFieldState(state);
  },
  update(value, tr) {
    if (!tr.docChanged && !tr.selection) {
      return value;
    }
    return computeSentenceFieldState(tr.state);
  },
});

export interface AnalysisOverlayConfig {
  overlaysEnabled: boolean;
  showRoleTints: boolean;
  showMarginNotes: boolean;
}

export interface AnalysisStatePayload {
  signals: StwSignal[];
  sourcesAttached: boolean;
  scoredBlocks: BlockInput[];
}

export const setAnalysisResultsEffect = StateEffect.define<AnalysisStatePayload>();
export const setOverlayConfigEffect = StateEffect.define<Partial<AnalysisOverlayConfig>>();
export const markIntentionalEffect = StateEffect.define<{ first: string; second: string }>();
export const setOpenPopoverEffect = StateEffect.define<string | null>();

export interface AnalysisFieldState {
  signals: StwSignal[];
  sourcesAttached: boolean;
  suppressedPairKeys: ReadonlySet<string>;
  overlaysEnabled: boolean;
  showRoleTints: boolean;
  showMarginNotes: boolean;
  scoredSentenceTexts: ReadonlyMap<string, ReadonlySet<string>>;
  roleByNodeId: ReadonlyMap<string, RoleSpec>;
  openPopoverNodeId: string | null;
}

export const analysisStateField = StateField.define<AnalysisFieldState>({
  create() {
    return {
      signals: [],
      sourcesAttached: false,
      suppressedPairKeys: new Set<string>(),
      overlaysEnabled: true,
      showRoleTints: true,
      showMarginNotes: true,
      scoredSentenceTexts: new Map<string, ReadonlySet<string>>(),
      roleByNodeId: new Map<string, RoleSpec>(),
      openPopoverNodeId: null,
    };
  },
  update(value, tr) {
    let next = value;
    for (const effect of tr.effects) {
      if (effect.is(setAnalysisResultsEffect)) {
        const { signals, sourcesAttached, scoredBlocks } = effect.value;
        const scoredMap = new Map<string, ReadonlySet<string>>(next.scoredSentenceTexts);
        for (const b of scoredBlocks) {
          const split = splitCompletedSentences(b.text);
          const set = new Set<string>(split.completed.map((s) => s.text));
          if (split.incomplete?.text) set.add(split.incomplete.text);
          scoredMap.set(b.nodeId, set);
        }
        const roleMap = new Map<string, RoleSpec>();
        const nodeIds = new Set(signals.map((s) => s.node_id));
        for (const nodeId of nodeIds) {
          const role = extractParagraphRole(nodeId, signals);
          if (role) roleMap.set(nodeId, role);
        }
        next = {
          ...next,
          signals,
          sourcesAttached,
          scoredSentenceTexts: scoredMap,
          roleByNodeId: roleMap,
        };
      } else if (effect.is(setOverlayConfigEffect)) {
        next = {
          ...next,
          ...effect.value,
        };
      } else if (effect.is(markIntentionalEffect)) {
        const key = makePairKey(effect.value.first, effect.value.second);
        const updated = new Set(next.suppressedPairKeys);
        if (key) updated.add(key);
        next = {
          ...next,
          suppressedPairKeys: updated,
          openPopoverNodeId: null,
        };
      } else if (effect.is(setOpenPopoverEffect)) {
        next = {
          ...next,
          openPopoverNodeId: effect.value,
        };
      }
    }
    if (next.openPopoverNodeId !== null) {
      if (tr.docChanged) {
        next = { ...next, openPopoverNodeId: null };
      } else if (tr.selection) {
        const activeParagraphId =
          tr.state.field(sentenceStateField, false)?.activeParagraphId ?? null;
        if (activeParagraphId === next.openPopoverNodeId) {
          next = { ...next, openPopoverNodeId: null };
        }
      }
    }
    return next;
  },
});

/**
 * Quiet inline-end margin pill widget (<= 1 per completed paragraph, hidden when caret is inside).
 */
class ParagraphNotePillWidget extends WidgetType {
  constructor(
    private readonly note: ParagraphGuidingNote,
    private readonly isExpanded: boolean,
    private readonly onToggle: (note: ParagraphGuidingNote, anchor: HTMLElement) => void,
  ) {
    super();
  }

  eq(other: ParagraphNotePillWidget): boolean {
    return (
      other.note.nodeId === this.note.nodeId &&
      other.note.kind === this.note.kind &&
      other.note.pillLabel === this.note.pillLabel &&
      other.isExpanded === this.isExpanded
    );
  }

  toDOM(): HTMLElement {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'stw-para-note-pill';
    btn.dataset.nodeId = this.note.nodeId;
    btn.dataset.noteKind = this.note.kind;
    btn.setAttribute('aria-expanded', String(this.isExpanded));
    btn.setAttribute('aria-label', `${this.note.title} (${this.note.tier})`);

    const dot = document.createElement('span');
    dot.className = 'stw-pill-dot';
    dot.setAttribute('aria-hidden', 'true');

    const label = document.createElement('span');
    label.className = 'stw-pill-label';
    label.textContent = this.note.pillLabel;

    btn.append(dot, label);
    btn.addEventListener('mousedown', (ev) => {
      // Prevent stealing editor focus / moving caret into this paragraph before click opens popover
      ev.preventDefault();
    });
    btn.addEventListener('click', (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      this.onToggle(this.note, btn);
    });
    return btn;
  }

  ignoreEvent(): boolean {
    return true;
  }
}

/**
 * Render a calm, strictly non-directive peer-context popover (`D-197`/`I8`/`D-213`: never strikethrough diffs).
 */
export function renderPeerContextPopover(
  popoverEl: HTMLElement,
  note: ParagraphGuidingNote,
  opts: {
    onMarkIntentional: (pair: { first: string; second: string }) => void;
    onClose: () => void;
  },
): void {
  popoverEl.className = 'stw-para-note-popover';
  popoverEl.dataset.nodeId = note.nodeId;
  popoverEl.dataset.noteKind = note.kind;

  const head = document.createElement('div');
  head.className = 'stw-popover-head';

  const title = document.createElement('span');
  title.className = 'stw-popover-title';
  title.textContent = note.title;

  const tier = document.createElement('span');
  tier.className = 'stw-popover-tier';
  tier.textContent = note.tier;

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'stw-popover-close';
  closeBtn.textContent = 'Close';
  closeBtn.addEventListener('click', () => opts.onClose());

  head.append(title, tier, closeBtn);

  const summary = document.createElement('p');
  summary.className = 'stw-popover-summary';
  summary.textContent = note.summary;

  const peerGrid = document.createElement('div');
  peerGrid.className = 'stw-peer-comparison';

  if (note.currentText) {
    const currentBox = document.createElement('div');
    currentBox.className = 'stw-peer-card';
    const currentLabel = document.createElement('div');
    currentLabel.className = 'stw-peer-label';
    currentLabel.textContent = 'This passage';
    const currentBody = document.createElement('p');
    currentBody.className = 'stw-peer-text';
    currentBody.textContent = note.currentText;
    currentBox.append(currentLabel, currentBody);
    peerGrid.append(currentBox);
  }

  const peerBox = document.createElement('div');
  peerBox.className = 'stw-peer-card';
  const peerLabel = document.createElement('div');
  peerLabel.className = 'stw-peer-label';
  peerLabel.textContent = note.peerLabel;
  const peerBody = document.createElement('p');
  peerBody.className = 'stw-peer-text';
  peerBody.textContent = note.peerText;
  peerBox.append(peerLabel, peerBody);
  peerGrid.append(peerBox);

  const actions = document.createElement('div');
  actions.className = 'stw-popover-actions';

  const intentionalBtn = document.createElement('button');
  intentionalBtn.type = 'button';
  intentionalBtn.className = 'stw-btn-intentional';
  intentionalBtn.textContent = 'Mark intentional';
  intentionalBtn.addEventListener('click', () => {
    opts.onMarkIntentional(note.suppressionPair);
  });

  actions.append(intentionalBtn);
  popoverEl.replaceChildren(head, summary, peerGrid, actions);
  popoverEl.hidden = false;
}

export function buildWorkbenchDecorations(
  state: EditorState,
  onTogglePill: (note: ParagraphGuidingNote, anchor: HTMLElement) => void,
): DecorationSet {
  const analysis = state.field(analysisStateField, false);
  const sentenceField = state.field(sentenceStateField, false);
  if (!analysis || !sentenceField || !analysis.overlaysEnabled) {
    return Decoration.none;
  }

  const textById = new Map<string, string>();
  for (const para of sentenceField.paragraphs) {
    textById.set(para.nodeId, para.text);
  }

  const builder = new RangeSetBuilder<Decoration>();

  for (const para of sentenceField.paragraphs) {
    const isCaretPara = sentenceField.activeParagraphId === para.nodeId;
    const role = analysis.showRoleTints ? analysis.roleByNodeId.get(para.nodeId) ?? null : null;
    const scoredSet = analysis.scoredSentenceTexts.get(para.nodeId) ?? null;

    // Non-reflowing Decoration.mark role tints ONLY on untouched, completed, SCORED sentences
    // (zero active-sentence decoration churn mid-sentence).
    if (role && scoredSet) {
      for (const s of para.sentences) {
        const sentenceKey = `${para.nodeId}:${s.index}`;
        const isActiveSentence = sentenceField.activeSentenceKey === sentenceKey;
        if (isActiveSentence) continue;
        if (!s.completed) continue;
        if (!scoredSet.has(s.text)) continue;
        if (s.from >= s.to) continue;

        builder.add(
          s.from,
          s.to,
          Decoration.mark({
            class: `stw-role-tint stw-role-${role.cssSlug}`,
            attributes: {
              'data-stw-role': role.cssSlug,
              'data-stw-node-id': para.nodeId,
            },
          }),
        );
      }
    }

    // At most ONE quiet margin pill per completed paragraph, ONLY when caret is outside P.
    if (
      analysis.showMarginNotes &&
      !isCaretPara &&
      para.sentences.length > 0 &&
      para.sentences.every((s) => s.completed)
    ) {
      const note = selectParagraphGuidingNote(para.nodeId, analysis.signals, {
        sourcesAttached: analysis.sourcesAttached,
        suppressedPairKeys: analysis.suppressedPairKeys,
        textById,
      });
      if (note) {
        const isExpanded = analysis.openPopoverNodeId === para.nodeId;
        builder.add(
          para.to,
          para.to,
          Decoration.widget({
            widget: new ParagraphNotePillWidget(note, isExpanded, onTogglePill),
            side: 1,
          }),
        );
      }
    }
  }

  return builder.finish();
}

export interface BatchSyncPluginOptions {
  getClient: () => LoopbackAnalysisClient;
  getInitialConfig?: () => AnalysisOverlayConfig;
  timings?: Partial<WritingModeTimings>;
  analyzeOnInit?: boolean;
  onAnalysisUpdate?: (snapshot: {
    signals: StwSignal[];
    sourcesAttached: boolean;
    textById: Map<string, string>;
    suppressedPairKeys: ReadonlySet<string>;
  }) => void;
  onError?: (err: Error) => void;
}

export interface BatchSyncHandle {
  forceAnalyze(view: EditorView): Promise<void>;
  markIntentional(view: EditorView, pair: { first: string; second: string }): void;
  setConfig(view: EditorView, cfg: Partial<AnalysisOverlayConfig>): void;
}

function toBlocksAndCaret(state: EditorState): { blocks: BlockInput[]; caret: CaretInput | null; textById: Map<string, string> } {
  const sf = state.field(sentenceStateField);
  const caretPos = state.selection.main.head;
  const blocks: BlockInput[] = [];
  const textById = new Map<string, string>();
  let caret: CaretInput | null = null;

  for (const para of sf.paragraphs) {
    blocks.push({
      nodeId: para.nodeId,
      text: para.text,
      sectionId: para.sectionId,
      sectionHeading: para.sectionHeading,
    });
    textById.set(para.nodeId, para.text);
    if (caretPos >= para.from && caretPos <= para.to) {
      caret = {
        nodeId: para.nodeId,
        offset: Math.max(0, Math.min(para.text.length, caretPos - para.from)),
      };
    }
  }
  return { blocks, caret, textById };
}

/**
 * Create the complete CM6 extension bundle: `SentenceStateField`, `analysisStateField`,
 * and `BatchSyncPlugin` (non-reflowing role tints + `<= 1` paragraph margin pill + popover).
 */
export function createWorkbenchCM6Extension(options: BatchSyncPluginOptions): {
  extension: Extension;
  handle: BatchSyncHandle;
} {
  const controllersByView = new WeakMap<EditorView, WritingModeController>();

  const plugin = ViewPlugin.fromClass(
    class BatchSyncPlugin {
      decorations: DecorationSet;
      private readonly controller: WritingModeController;
      private readonly popoverEl: HTMLElement | null;
      private readonly onBlurListener: () => void;
      private latestSourcesAttached = false;
      private openPopoverNodeId: string | null = null;

      constructor(private readonly view: EditorView) {
        this.popoverEl = typeof document !== 'undefined' ? document.createElement('div') : null;
        if (this.popoverEl) {
          this.popoverEl.className = 'stw-para-note-popover';
          this.popoverEl.hidden = true;
          this.view.dom.appendChild(this.popoverEl);
        }

        if (options.getInitialConfig) {
          const cfg = options.getInitialConfig();
          queueMicrotask(() => {
            if (!this.view.dom.isConnected) return;
            this.view.dispatch({ effects: setOverlayConfigEffect.of(cfg) });
          });
        }

        this.controller = createWritingModeController({
          timings: options.timings,
          dispatchBatch: async ({ items, reqSeq, signal }) => {
            const client = options.getClient();
            return client.postBatch(items, { reqSeq, signal });
          },
          onBatchResult: (response) => {
            const batchRes = response as BatchResponse | null;
            const signals = flattenBatchSignals(batchRes);
            if (batchRes?.sources_attached !== undefined) {
              this.latestSourcesAttached = batchRes.sources_attached === true;
            }
            const { blocks, textById } = toBlocksAndCaret(this.view.state);
            this.view.dispatch({
              effects: setAnalysisResultsEffect.of({
                signals,
                sourcesAttached: this.latestSourcesAttached,
                scoredBlocks: blocks,
              }),
            });
            const analysis = this.view.state.field(analysisStateField);
            options.onAnalysisUpdate?.({
              signals: analysis.signals,
              sourcesAttached: analysis.sourcesAttached,
              textById,
              suppressedPairKeys: analysis.suppressedPairKeys,
            });
          },
          onError: (err) => {
            options.onError?.(err);
          },
        });

        controllersByView.set(view, this.controller);

        this.onBlurListener = () => {
          const { blocks } = toBlocksAndCaret(this.view.state);
          void this.controller.onBlur({ blocks });
        };
        this.view.contentDOM.addEventListener('blur', this.onBlurListener);

        this.decorations = buildWorkbenchDecorations(view.state, this.handleTogglePill);

        if (options.analyzeOnInit !== false) {
          const { blocks } = toBlocksAndCaret(view.state);
          if (blocks.length > 0) {
            void this.controller.analyzeInitial({ blocks });
          }
        }
      }

      private readonly handleTogglePill = (note: ParagraphGuidingNote, anchor: HTMLElement): void => {
        if (!this.popoverEl) return;
        const current = this.view.state.field(analysisStateField).openPopoverNodeId;
        if (current === note.nodeId && !this.popoverEl.hidden) {
          this.closePopover();
          return;
        }
        this.openPopoverNodeId = note.nodeId;
        this.view.dispatch({ effects: setOpenPopoverEffect.of(note.nodeId) });
        renderPeerContextPopover(this.popoverEl, note, {
          onMarkIntentional: (pair) => {
            this.hidePopoverDom();
            this.view.dispatch({ effects: markIntentionalEffect.of(pair) });
          },
          onClose: () => this.closePopover(),
        });

        // Position calmly below the clicked pill without reflowing text
        try {
          const hostRect = this.view.dom.getBoundingClientRect();
          const btnRect = anchor.getBoundingClientRect();
          const top = Math.max(8, Math.round(btnRect.bottom - hostRect.top + 6));
          this.popoverEl.style.top = `${top}px`;
        } catch {
          // jsdom / detached fallback
        }
      };

      private hidePopoverDom(): void {
        if (this.popoverEl) {
          this.popoverEl.hidden = true;
          this.popoverEl.replaceChildren();
        }
        this.openPopoverNodeId = null;
      }

      private closePopover(): void {
        this.hidePopoverDom();
        const current = this.view.state.field(analysisStateField, false)?.openPopoverNodeId ?? null;
        if (current !== null) {
          this.view.dispatch({ effects: setOpenPopoverEffect.of(null) });
        }
      }

      update(update: ViewUpdate): void {
        const hasMarkIntentional = update.transactions.some((tr) =>
          tr.effects.some((e) => e.is(markIntentionalEffect)),
        );
        const effectsChanged =
          hasMarkIntentional ||
          update.transactions.some((tr) =>
            tr.effects.some(
              (e) =>
                e.is(setAnalysisResultsEffect) ||
                e.is(setOverlayConfigEffect) ||
                e.is(setOpenPopoverEffect),
            ),
          );

        if (this.popoverEl && !this.popoverEl.hidden && this.openPopoverNodeId !== null) {
          const activeParagraphId =
            update.state.field(sentenceStateField, false)?.activeParagraphId ?? null;
          const fieldOpenPopover =
            update.state.field(analysisStateField, false)?.openPopoverNodeId ?? null;
          if (
            update.docChanged ||
            activeParagraphId === this.openPopoverNodeId ||
            fieldOpenPopover === null
          ) {
            this.hidePopoverDom();
          }
        }

        if (hasMarkIntentional) {
          const analysis = update.state.field(analysisStateField);
          const { textById } = toBlocksAndCaret(update.state);
          options.onAnalysisUpdate?.({
            signals: analysis.signals,
            sourcesAttached: analysis.sourcesAttached,
            textById,
            suppressedPairKeys: analysis.suppressedPairKeys,
          });
        }

        if (update.docChanged) {
          const { blocks, caret } = toBlocksAndCaret(update.state);
          const isPaste = update.transactions.some((tr) => tr.isUserEvent('input.paste'));
          const isUndo = update.transactions.some(
            (tr) => tr.isUserEvent('undo') || tr.isUserEvent('redo'),
          );
          const kind = isPaste ? 'paste' : isUndo ? 'undo' : 'typing';
          this.controller.onInput({ blocks, caret, kind });
        } else if (update.selectionSet) {
          const { blocks, caret } = toBlocksAndCaret(update.state);
          this.controller.onCursorMove({ blocks, caret });
        }

        if (update.docChanged || update.selectionSet || effectsChanged) {
          this.decorations = buildWorkbenchDecorations(update.state, this.handleTogglePill);
        }
      }

      destroy(): void {
        this.view.contentDOM.removeEventListener('blur', this.onBlurListener);
        this.controller.dispose();
        controllersByView.delete(this.view);
        if (this.popoverEl && this.popoverEl.parentNode) {
          this.popoverEl.parentNode.removeChild(this.popoverEl);
        }
      }
    },
    {
      decorations: (v) => v.decorations,
    },
  );

  const handle: BatchSyncHandle = {
    async forceAnalyze(view: EditorView): Promise<void> {
      const controller = controllersByView.get(view);
      if (!controller) return;
      const { blocks } = toBlocksAndCaret(view.state);
      await controller.onSave({ blocks });
    },
    markIntentional(view: EditorView, pair: { first: string; second: string }): void {
      view.dispatch({ effects: markIntentionalEffect.of(pair) });
    },
    setConfig(view: EditorView, cfg: Partial<AnalysisOverlayConfig>): void {
      view.dispatch({ effects: setOverlayConfigEffect.of(cfg) });
    },
  };

  return {
    extension: [sentenceStateField, analysisStateField, plugin],
    handle,
  };
}
