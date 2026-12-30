// @ts-check
// DE-02: the thin demo page. One document at a time; no corpus loop.
import { createEditor, createWritingModeController, SENTENCE_STATES, showProposal } from '../src/index.js';
import { isMoveOverlayOn, moveOverlayPlugin, selectedMoveGranularity, selectedMoveOverlaySelection,
  setMoveGranularity, setMoveOverlaySelection, toggleMoveOverlay, updateOverlayButton } from './overlay.js';
import { DEFAULT_GRANULARITY, DEFAULT_OFF_SHORTCUT, DEFAULT_OVERLAY, DEFAULT_WEAK_BELOW, GRANULARITIES, OVERLAYS, signalDecorations } from '../src/decorations.js';
import { buildDescriptiveObservations, buildLiveBlockMoves, buildLiveRegisterFlags, buildLiveSentenceOverlays,
  buildLiveSupportFlags, buildPairedObservations, computeVisibleDocViewport, createLiveAnalysisClient,
  filterLiveNonMoveSignals, filterSuppressedRedundancy, formatConfidenceTier, formatPercent, getLegendSpec,
  makePairKey, renderPairedPanel, selectParagraphGuidingNote, stripSentenceSuffix, viewportsEqual } from './live-analysis.js';
import { mountCollapsibleDebugPanel } from '../src/debug-panel.js';
import { mountCollapsibleSettingsPanel } from '../src/settings-panel.js';
import { mountGenreSelector } from '../src/genre-selector.js';
import { mountDocumentIoBar, RECENT_FILES_SCHEMA_VERSION, validateExternalChange, validateRecentFiles } from '../src/document-io-bar.js';
import { isBlockMove } from '../src/block-moves.js';
import { legendCss } from '../src/legend.js';
import { refreshOverview } from '../src/overview.js';
import { blockEvidence, moveSequence, mountComparison, sectionMoveSequence, sectionTransitionStats,
  transitionStats, typicalSequenceFromStats } from '../src/comparison.js';
import { Plugin, PluginKey, Selection } from '@milkdown/prose/state';
import { Decoration, DecorationSet } from '@milkdown/prose/view';
import { keymap } from '@milkdown/prose/keymap';
import { redo, undo } from '@milkdown/prose/history';
import { inspectorPlugin, mountInspector, registerFlag, renderMethodTexts, supportEvidence } from '../src/inspector.js';
import { addCorrection, applyCorrections } from '../src/corrections.js';
import { lineStarts, sectionMarkerPlugin, sectionMarkers } from './sections.js';
import { orderPlacement, orderPlugin, orderTestOn, orderView, renderOrderPanel } from './order.js';
import { addBoundary, createSectionDraft, keepBoundary, removeBoundary, sectionPayload } from './section-draft.js';
import { MISMATCH_TEXT, checkPlacement, placementAtSelection, placementEntries, placementOutlinedFor, placementPlugin, renderPlacementInspector,
  resolvePlacement, selectPlacement, showOtherParagraph } from '../src/placement.js';
import { BANNER_LINE, BANNER_MORE } from './banner.js';
import { paletteCss, themeFromSearch } from '../src/palette.js';
import { createAutosave } from '../src/autosave-core.js';
import { characterisationPlugin, checkCharacterisation, renderCharacterisationLegends, resolveCharacterisation,
  setDimension } from '../src/characterisation.js';
import { currentProvenance, parseMarkdown, parseSidecar, provenanceKey, provenancePlugin } from 'docmodel';
import { editLogHookPlugin } from '../src/edit-log.js';
import { computeAcceptanceStats, renderAcceptanceStats } from '../src/acceptance-stats.js';
import { selectionHookKey, selectionHookPlugin } from '../src/selection.js';

const byId = (id) => /** @type {HTMLElement} */ (document.getElementById(id));

/**
 * DE-11: a page written by build-static.js carries the report, the sidecar, the legend and the genre
 * file inline; it makes no request and has no write path. Null on a page the demo server serves.
 * @type {{ name: string, report: string, placement: string | null, characterisation?: string | null, order?: string | null, orderTest?: boolean, legend: any, genre: any } | null}
 */
const STATIC = (() => {
  const el = document.getElementById('demo-static');
  return el ? JSON.parse(el.textContent ?? '') : null;
})();

/**
 * Every request of this page goes through here. On the static page reads are answered from the
 * inlined data (anything else is 404) and any other method is refused: nothing leaves the page.
 * @param {string} url @param {RequestInit} [init] @returns {Promise<Response>}
 */
export async function pageRequest(url, init) {
  if (!STATIC) return fetch(url, init);
  const method = (init?.method ?? 'GET').toUpperCase();
  if (method !== 'GET' && method !== 'HEAD') throw new Error('this page has no write path; edits live only in the open page');
  const json = (/** @type {any} */ body) => new Response(JSON.stringify(body), { headers: { 'content-type': 'application/json' } });
  const name = encodeURIComponent(STATIC.name);
  if (url === '/api/legend') return json(STATIC.legend);
  if (url === '/api/genre' || url.startsWith('/api/genre?')) return json(STATIC.genre);
  if (url === '/api/samples') return json({ mode: 'report', samples: [STATIC.name] });
  if (url === `/api/sample/${name}`) return new Response(STATIC.report);
  if (url === `/api/placement/${name}` && STATIC.placement !== null) {
    return new Response(STATIC.placement, { headers: { 'content-type': 'application/json' } });
  }
  if (url === `/api/characterisation/${name}` && STATIC.characterisation) {
    return new Response(STATIC.characterisation, { headers: { 'content-type': 'application/json' } });
  }
  if (url === `/api/order/${name}` && STATIC.order) {
    return new Response(STATIC.order, { headers: { 'content-type': 'application/json' } });
  }
  return new Response('not found', { status: 404 });
}
const ui = {
  samples: /** @type {HTMLSelectElement} */ (byId('samples')),
  // DE-11: absent on the static page.
  save: /** @type {HTMLButtonElement | null} */ (byId('save-btn')),
  source: /** @type {HTMLButtonElement} */ (byId('source-btn')),
  overlay: /** @type {HTMLButtonElement} */ (byId('overlay-btn')),
  granularity: /** @type {HTMLSelectElement} */ (byId('granularity-select')),
  overlaySelect: /** @type {HTMLSelectElement} */ (byId('overlay-select')),
  status: byId('status'),
  statusDot: /** @type {HTMLElement | null} */ (document.getElementById('status-dot')),
  cleanBtn: /** @type {HTMLButtonElement | null} */ (document.getElementById('clean-btn')),
  legendToggleBtn: /** @type {HTMLButtonElement | null} */ (document.getElementById('legend-toggle-btn')),
  legendPopover: /** @type {HTMLElement | null} */ (document.getElementById('legend-panel-popover')),
  filtersToggleBtn: /** @type {HTMLButtonElement | null} */ (document.getElementById('filters-toggle-btn')),
  filtersPopover: /** @type {HTMLElement | null} */ (document.getElementById('filters-popover')),
  issuesDrawerBtn: /** @type {HTMLButtonElement | null} */ (document.getElementById('issues-drawer-btn')),
  issuesDrawer: /** @type {HTMLElement | null} */ (document.getElementById('drawer-issues')),
  issuesBadge: /** @type {HTMLElement | null} */ (document.getElementById('issues-badge')),
  sourcesDrawerBtn: /** @type {HTMLButtonElement | null} */ (document.getElementById('sources-drawer-btn')),
  sourcesDrawer: /** @type {HTMLElement | null} */ (document.getElementById('drawer-sources')),
  sourcesBadge: /** @type {HTMLElement | null} */ (document.getElementById('sources-badge')),
  settingsDrawerBtn: /** @type {HTMLButtonElement | null} */ (document.getElementById('settings-drawer-btn')),
  settingsDrawer: /** @type {HTMLElement | null} */ (document.getElementById('drawer-settings')),
  exportDrawer: /** @type {HTMLElement | null} */ (document.getElementById('drawer-export')),
  themeToggleBtn: /** @type {HTMLButtonElement | null} */ (document.getElementById('theme-toggle-btn')),
  marginRoles: /** @type {HTMLElement | null} */ (document.getElementById('margin-roles')),
  marginNotes: /** @type {HTMLElement | null} */ (document.getElementById('margin-notes')),
  paraNotePopover: /** @type {HTMLElement | null} */ (document.getElementById('para-note-popover')),
  warning: /** @type {HTMLElement | null} */ (document.getElementById('doc-warning')),
  limits: /** @type {HTMLElement | null} */ (document.getElementById('placement-limits')),
  analysisFlagsNotice: /** @type {HTMLElement | null} */ (document.getElementById('analysis-flags-notice')),
  root: byId('editor'),
  minimap: byId('minimap'),
  legendMount: byId('legend-panel'),
  selectionHookPanel: /** @type {HTMLElement | null} */ (document.getElementById('selection-hook-panel')),
  pairedSignals: /** @type {HTMLElement | null} */ (document.getElementById('paired-signals-panel')),
  suppressedPairsStatus: /** @type {HTMLElement | null} */ (document.getElementById('suppressed-pairs-status')),
  sourceCoveragePanel: /** @type {HTMLElement | null} */ (document.getElementById('source-coverage-panel')),
  exportContextBtn: /** @type {HTMLButtonElement | null} */ (document.getElementById('export-context-btn')),
  exportContextPanel: /** @type {HTMLElement | null} */ (document.getElementById('export-context-panel')),
  descriptiveSignals: /** @type {HTMLElement | null} */ (document.getElementById('descriptive-signals-panel')),
  debugPanelHost: /** @type {HTMLElement | null} */ (document.getElementById('debug-panel-host')),
  settingsPanelHost: /** @type {HTMLElement | null} */ (document.getElementById('settings-panel-host')),
  genreSelectorHost: /** @type {HTMLElement | null} */ (document.getElementById('genre-selector-host')),
  documentIoBarHost: /** @type {HTMLElement | null} */ (document.getElementById('document-io-bar-host')),
  legendStyle: /** @type {HTMLStyleElement} */ (byId('legend-css')),
  bar: /** @type {HTMLElement} */ (document.querySelector('header.bar')),
  aside: /** @type {HTMLElement} */ (document.querySelector('aside.legend')),
};

/** @type {{
 *   editor: Awaited<ReturnType<typeof createEditor>> | null,
 *   sample: string | null,
 *   docDir: string | null,
 *   comparisonSectionType: string | null,
 *   lastSequenceEvidence: import('../src/inspector.js').SequenceEvidence | null,
 *   selectionSnapshot: import('../src/selection.js').SelectionSnapshot | null,
 *   checkExternalChange: () => Promise<import('../src/document-io-bar.js').ExternalChangePayload | null>,
 *   refreshRecentFiles: () => Promise<void>,
 *   editLogPending: Set<Promise<void>>,
 *   editLogEntries: Array<Record<string, unknown>>,
 *   editLogErrors: string[],
 *   flushEditLog: () => Promise<void>,
 *   lastAcceptanceStats: import('../src/acceptance-stats.js').AcceptanceStats | null,
 *   refreshAcceptanceStats: () => Promise<import('../src/acceptance-stats.js').AcceptanceStats | null>,
 *   lastDebugPayload: Record<string, any> | null,
 *   refreshLiveDebugPanel: () => Promise<Record<string, any> | null>,
 *   provenance: () => import('docmodel').SidecarProvenance[],
 *   markMachine: (run: string, ids: string[]) => boolean,
 *   acceptMachine: (ids: string[]) => boolean,
 *   rejectMachine: (ids: string[]) => boolean,
 *   readonly suppressedPairs: Array<[string, string]>,
 *   readonly proposalsEnabled: boolean,
 *   readonly proposalsStreaming: boolean,
 *   readonly activeProposalPanel: HTMLElement | null,
 * }} */
const state = {
  editor: null,
  sample: null,
  docDir: null,
  comparisonSectionType: null,
  lastSequenceEvidence: null,
  selectionSnapshot: null,
  checkExternalChange: () => checkExternalChange(),
  refreshRecentFiles: () => refreshRecentFiles(),
  editLogPending: new Set(),
  editLogEntries: [],
  editLogErrors: [],
  flushEditLog: () => flushEditLog(),
  lastAcceptanceStats: null,
  refreshAcceptanceStats: () => refreshAcceptanceStats(),
  lastDebugPayload: null,
  lastExportedContext: null,
  refreshLiveDebugPanel: () => refreshLiveDebugPanel(),
  provenance: () => (state.editor && !STATIC && !placementActive ? currentProvenance(state.editor.view.state) : []),
  markMachine: (run, ids) => dispatchProvenanceMeta({ machine: { run, ids } }),
  acceptMachine: (ids) => dispatchProvenanceMeta({ accept: ids }),
  rejectMachine: (ids) => dispatchProvenanceMeta({ reject: ids }),
  get suppressedPairs() {
    if (!canUseSuppressions()) return [];
    return [...suppressedPairKeys]
      .sort()
      .map((key) => {
        const [first, second] = key.split('\0');
        return /** @type {[string, string]} */ ([first, second]);
      });
  },
  get proposalsEnabled() {
    return proposalsEnabled && !STATIC && !placementActive;
  },
  get proposalsStreaming() {
    return proposalsEnabled && proposalsStreaming && !STATIC && !placementActive;
  },
  get activeProposalPanel() {
    return activeProposalPanel;
  },
};
/** Read-only handle for the jsdom demo tests (editor/test/demo-link-prompt.test.js); no other caller. */
export const demoState = state;
/** D-216 Milestone N1: completed-sentence-only writing-mode controller (disposed on doc switch). */
/** @type {ReturnType<typeof createWritingModeController> | null} */
let writingMode = null;
/** @type {'typing' | 'paste' | 'undo'} */
let lastInputKind = 'typing';
/** @type {string | null} */
let openParaNoteId = null;
/** @type {Map<string, ReturnType<typeof buildLiveSentenceOverlays>[number]>} */
let sentenceOverlayById = new Map();

/**
 * Compute the set of `${nodeId}::s${index}` keys currently muted under the active caret (D-216).
 * @param {import('prosemirror-model').Node | null | undefined} doc
 * @returns {Set<string>}
 */
function getMutedSentenceKeys(doc) {
  /** @type {Set<string>} */
  const muted = new Set();
  if (!writingMode || !doc || typeof doc.forEach !== 'function') return muted;
  doc.forEach((node, offset) => {
    if (node.type?.name !== 'paragraph') return;
    const nodeId = typeof node.attrs?.id === 'string' && node.attrs.id.trim()
      ? node.attrs.id.trim()
      : `__block_${offset}`;
    for (const entry of writingMode.getSentenceStates(nodeId)) {
      if (entry.state !== SENTENCE_STATES.SCORED) {
        muted.add(`${nodeId}::s${entry.index}`);
      }
    }
  });
  return muted;
}

/**
 * Open a calm, non-directive sentence detail popover on single-clicking any sentence highlight
 * or left-margin role pill (D-218: zero selection required, never hidden behind Issues).
 * @param {ReturnType<typeof buildLiveSentenceOverlays>[number]} entry
 */
function openSentenceDetailPopover(entry) {
  const pop = ui.paraNotePopover;
  if (!pop || !entry) return;
  closeAllCalmPopovers(pop.id);
  openParaNoteId = entry.id;

  const head = document.createElement('div');
  head.className = 'para-note-head';
  const rolePill = document.createElement('span');
  rolePill.className = `role-pill ${entry.isHighConfidence ? 'solid' : 'soft'}`;
  rolePill.style.setProperty('--rc', entry.roleSpec.color);
  rolePill.textContent = entry.roleSpec.short;
  const tier = document.createElement('span');
  tier.className = 'para-note-tier';
  tier.textContent = formatConfidenceTier(entry.confidence);
  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'ib';
  closeBtn.textContent = 'Close';
  closeBtn.addEventListener('click', () => closeParagraphNotePopover());
  head.append(rolePill, tier, closeBtn);

  const summary = document.createElement('p');
  summary.className = 'para-note-summary';
  summary.textContent = entry.roleSpec.description;

  /** @type {Node[]} */
  const children = [head, summary];

  if (entry.marks.length > 0) {
    const markBox = document.createElement('div');
    markBox.className = 'para-note-peer-box';
    const markLabel = document.createElement('p');
    markLabel.className = 'para-note-peer-label';
    markLabel.textContent = 'Discourse marks';
    const markList = document.createElement('div');
    markList.className = 'mark-tags';
    markList.style.justifyContent = 'flex-start';
    for (const m of entry.marks) {
      const tag = document.createElement('span');
      tag.className = 'mark-tag';
      tag.title = m.description;
      tag.textContent = m.label;
      markList.append(tag);
    }
    markBox.append(markLabel, markList);
    children.push(markBox);
  }

  const textBox = document.createElement('div');
  textBox.className = 'para-note-peer-box';
  const textLabel = document.createElement('p');
  textLabel.className = 'para-note-peer-label';
  textLabel.textContent = 'Sentence';
  const textBody = document.createElement('p');
  textBody.className = 'para-note-peer-text';
  textBody.textContent = entry.text;
  textBox.append(textLabel, textBody);
  children.push(textBox);

  pop.replaceChildren(...children);
  pop.hidden = false;
}

/**
 * D-218: Render always-visible left-margin sentence rhetorical role pills (solid >= tau, soft outline
 * for moderate) and discourse-mark micro-tags in `#margin-roles` aligned beside their sentences
 * with deterministic non-overlapping vertical layout and 0 px horizontal text reflow.
 * @param {typeof state.editor} editor
 */
function renderLeftMarginPills(editor) {
  const rail = ui.marginRoles;
  if (!rail) return;
  if (
    STATIC
    || placementActive
    || !editor
    || !editor.parsed
    || !overlayOn
    || overlayName !== 'moves'
    || granularity !== 'sentence'
  ) {
    rail.replaceChildren();
    return;
  }

  const doc = editor.view.state.doc;
  const overlays = buildLiveSentenceOverlays(liveSignals, doc, {
    staticMoves: moves,
    mutedSentenceKeys: getMutedSentenceKeys(doc),
    activeParagraphId: writingMode?.getActiveParagraphId() ?? null,
  });
  sentenceOverlayById = new Map(overlays.map((e) => [e.id, e]));

  if (overlays.length === 0) {
    rail.replaceChildren();
    return;
  }

  const railRect = typeof rail.getBoundingClientRect === 'function' ? rail.getBoundingClientRect() : null;
  let lastBottom = 0;
  /** @type {HTMLElement[]} */
  const cards = [];

  for (const entry of overlays) {
    const card = document.createElement('div');
    card.className = 'role-margin-card';
    card.dataset.sentenceId = entry.id;
    card.dataset.nodeId = entry.nodeId;

    const pill = document.createElement('button');
    pill.type = 'button';
    pill.className = `role-pill ${entry.isHighConfidence ? 'solid' : 'soft'}`;
    pill.style.setProperty('--rc', entry.roleSpec.color);
    pill.dataset.sentenceId = entry.id;
    pill.dataset.roleKey = entry.roleSpec.key;
    pill.title = `${entry.roleSpec.label} (${formatConfidenceTier(entry.confidence)})`;
    pill.textContent = entry.roleSpec.short;
    pill.addEventListener('click', () => {
      if (openParaNoteId === entry.id) {
        closeParagraphNotePopover();
      } else {
        openSentenceDetailPopover(entry);
      }
    });
    card.append(pill);

    if (entry.marks.length > 0) {
      const tags = document.createElement('div');
      tags.className = 'mark-tags';
      for (const m of entry.marks) {
        const tag = document.createElement('span');
        tag.className = 'mark-tag';
        tag.dataset.markKey = m.key;
        tag.title = m.description;
        tag.textContent = m.label;
        tags.append(tag);
      }
      card.append(tags);
    }

    try {
      const coords = editor.view.coordsAtPos(entry.from);
      if (coords && railRect && Number.isFinite(coords.top)) {
        const rawTop = Math.max(0, Math.round(coords.top - railRect.top));
        const top = Math.max(rawTop, lastBottom);
        card.style.top = `${top}px`;
        const estHeight = entry.marks.length > 0 ? 46 : 28;
        lastBottom = top + estHeight;
      }
    } catch { /* jsdom fallback */ }

    cards.push(card);
  }

  rail.replaceChildren(...cards);
}

/**
 * Extract writing-mode block inputs `{ nodeId, text, sectionId, sectionHeading }` from a ProseMirror doc.
 * @param {import('prosemirror-model').Node} doc
 */
function extractWritingModeBlocks(doc) {
  /** @type {Array<{ nodeId: string, text: string, sectionId: string, sectionHeading: string }>} */
  const blocks = [];
  let currentSectionId = 'doc';
  let currentSectionHeading = '';
  doc.descendants((node, pos) => {
    const rawId = typeof node.attrs?.id === 'string' ? node.attrs.id.trim() : '';
    if (node.type?.name === 'heading') {
      if (rawId) currentSectionId = rawId;
      currentSectionHeading = typeof node.textContent === 'string' ? node.textContent.trim() : '';
    }
    if (node.isTextblock) {
      const id = rawId || `__block_${pos}`;
      blocks.push({
        nodeId: id,
        text: typeof node.textContent === 'string' ? node.textContent : '',
        sectionId: currentSectionId,
        sectionHeading: currentSectionHeading,
      });
      return false;
    }
    return true;
  });
  return blocks;
}

/**
 * Extract caret `{ nodeId, offset }` within the active textblock from a ProseMirror EditorState.
 * @param {import('@milkdown/prose/state').EditorState} editorState
 */
function extractWritingModeCaret(editorState) {
  const { $from } = editorState.selection;
  for (let d = $from.depth; d >= 1; d -= 1) {
    const node = $from.node(d);
    if (node.isTextblock) {
      const rawId = typeof node.attrs?.id === 'string' ? node.attrs.id.trim() : '';
      const id = rawId || `__block_${$from.before(d)}`;
      return { nodeId: id, offset: $from.parentOffset };
    }
  }
  return null;
}

/** Close all floating calm popovers and drawers. */
function closeAllCalmPopovers(exceptId = null) {
  /** @type {Array<[HTMLButtonElement | null, HTMLElement | null]>} */
  const pairs = [
    [ui.legendToggleBtn, ui.legendPopover],
    [ui.filtersToggleBtn, ui.filtersPopover],
    [ui.issuesDrawerBtn, ui.issuesDrawer],
    [ui.sourcesDrawerBtn, ui.sourcesDrawer],
    [ui.settingsDrawerBtn, ui.settingsDrawer],
    [ui.exportContextBtn, ui.exportDrawer],
  ];
  for (const [btn, panel] of pairs) {
    if (!panel) continue;
    if (exceptId && panel.id === exceptId) continue;
    panel.hidden = true;
    btn?.setAttribute('aria-expanded', 'false');
  }
  if (ui.paraNotePopover && exceptId !== ui.paraNotePopover.id) {
    ui.paraNotePopover.hidden = true;
    openParaNoteId = null;
  }
}

/** Toggle one floating popover or drawer cleanly without paper reflow. */
function toggleCalmPopover(btn, panel) {
  if (!panel) return;
  const willOpen = panel.hidden;
  closeAllCalmPopovers(willOpen ? panel.id : null);
  panel.hidden = !willOpen;
  btn?.setAttribute('aria-expanded', String(willOpen));
}

/** Close the paragraph guiding-note peer-context popover. */
function closeParagraphNotePopover() {
  if (!ui.paraNotePopover) return;
  ui.paraNotePopover.hidden = true;
  ui.paraNotePopover.replaceChildren();
  openParaNoteId = null;
  if (ui.marginNotes) {
    for (const pill of ui.marginNotes.querySelectorAll('.para-note-pill')) {
      pill.setAttribute('aria-expanded', 'false');
    }
  }
}

/**
 * Open the calm, strictly non-directive peer-context popover (D-197/I8/D-213: NEVER <del> diff).
 * @param {NonNullable<ReturnType<typeof selectParagraphGuidingNote>>} note
 * @param {string} nodeId
 * @param {NonNullable<typeof state.editor>} editor
 */
function openParagraphNotePopover(note, nodeId, editor) {
  const pop = ui.paraNotePopover;
  if (!pop) return;
  closeAllCalmPopovers(pop.id);
  openParaNoteId = nodeId;

  const head = document.createElement('div');
  head.className = 'para-note-head';
  const title = document.createElement('p');
  title.className = 'para-note-title';
  title.textContent = note.title;
  const tier = document.createElement('span');
  tier.className = 'para-note-tier';
  tier.textContent = note.tier;
  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'ib';
  closeBtn.textContent = 'Close';
  closeBtn.addEventListener('click', () => closeParagraphNotePopover());
  head.append(title, tier, closeBtn);

  const summary = document.createElement('p');
  summary.className = 'para-note-summary';
  summary.textContent = note.summary;

  const peerBox = document.createElement('div');
  peerBox.className = 'para-note-peer-box';
  const peerLabel = document.createElement('p');
  peerLabel.className = 'para-note-peer-label';
  peerLabel.textContent = note.peerLabel;
  const peerText = document.createElement('p');
  peerText.className = 'para-note-peer-text';
  peerText.textContent = note.peerText;
  peerBox.append(peerLabel, peerText);

  const actions = document.createElement('div');
  actions.className = 'para-note-actions';
  const intentionalBtn = document.createElement('button');
  intentionalBtn.type = 'button';
  intentionalBtn.className = 'para-note-btn';
  intentionalBtn.textContent = 'Mark intentional';
  intentionalBtn.addEventListener('click', () => {
    const key = makePairKey(note.suppressionPair.first, note.suppressionPair.second);
    if (suppressionApiEnabled) {
      void handleSuppressPair(note.suppressionPair);
    } else if (key) {
      suppressedPairKeys.add(key);
      persistLocalSuppressionFallback(state.sample, note.suppressionPair);
      updateSuppressedPairsStatus();
      refreshVisibleLiveSignals();
    }
    closeParagraphNotePopover();
    renderParagraphGuidingNotes(editor);
  });
  actions.append(intentionalBtn);

  pop.replaceChildren(head, summary, peerBox, actions);
  pop.hidden = false;
}

/**
 * D-216: Render at most ONE quiet margin pill per completed paragraph in `#margin-notes`,
 * ONLY when the caret is outside paragraph P, Overlays mode is active, and >= 1 concrete finding applies.
 * @param {typeof state.editor} editor
 */
function renderParagraphGuidingNotes(editor) {
  const rail = ui.marginNotes;
  if (!rail) return;
  if (STATIC || placementActive || !liveAnalysisEnabled || !editor || !editor.parsed || !overlayOn) {
    rail.replaceChildren();
    closeParagraphNotePopover();
    return;
  }

  const doc = editor.view.state.doc;
  const activeParaId = writingMode?.getActiveParagraphId() ?? null;
  /** @type {Map<string, string>} */
  const textById = new Map();
  /** @type {Map<string, string>} */
  const sectionTitleById = new Map();
  /** @type {Array<{ nodeId: string, pos: number, text: string }>} */
  const paragraphs = [];
  let currentSectionTitle = '';

  doc.descendants((node, pos) => {
    if (node.type?.name === 'heading') {
      const hText = typeof node.textContent === 'string' ? node.textContent.trim() : '';
      if (hText) currentSectionTitle = hText;
    }
    if (node.isTextblock) {
      const id = typeof node.attrs?.id === 'string' ? node.attrs.id.trim() : '';
      const text = typeof node.textContent === 'string' ? node.textContent.trim() : '';
      if (id && text) {
        textById.set(id, text);
        if (currentSectionTitle) sectionTitleById.set(id, currentSectionTitle);
        if (node.type?.name === 'paragraph') {
          paragraphs.push({ nodeId: id, pos, text });
        }
      }
      return false;
    }
    return true;
  });

  /** @type {HTMLElement[]} */
  const pills = [];
  const railRect = typeof rail.getBoundingClientRect === 'function' ? rail.getBoundingClientRect() : null;
  let lastBottom = 0;

  for (const para of paragraphs) {
    // D-216 invariant: never show/shift margin pill on the paragraph containing the caret.
    if (activeParaId && para.nodeId === activeParaId) continue;

    const note = selectParagraphGuidingNote(para.nodeId, liveSignals, {
      sourcesAttached,
      suppressedPairKeys,
      textById,
      sectionTitleById,
    });
    if (!note) continue;

    const pill = document.createElement('button');
    pill.type = 'button';
    pill.className = 'para-note-pill';
    pill.dataset.nodeId = para.nodeId;
    pill.dataset.noteKind = note.kind;
    pill.setAttribute('aria-expanded', String(openParaNoteId === para.nodeId));
    const dot = document.createElement('span');
    dot.className = 'pill-dot';
    dot.setAttribute('aria-hidden', 'true');
    const lbl = document.createElement('span');
    lbl.textContent = note.pillLabel;
    pill.append(dot, lbl);

    // Position calmly beside the paragraph without shifting layout
    try {
      const domNode = /** @type {HTMLElement | null} */ (editor.view.nodeDOM(para.pos));
      if (domNode && railRect && typeof domNode.getBoundingClientRect === 'function') {
        const paraTop = Math.max(0, Math.round(domNode.getBoundingClientRect().top - railRect.top));
        const top = Math.max(paraTop, lastBottom);
        pill.style.top = `${top}px`;
        lastBottom = top + 30;
      }
    } catch { /* jsdom fallback */ }

    pill.addEventListener('click', () => {
      if (openParaNoteId === para.nodeId) {
        closeParagraphNotePopover();
      } else {
        openParagraphNotePopover(note, para.nodeId, editor);
        pill.setAttribute('aria-expanded', 'true');
      }
    });
    pills.push(pill);
  }

  rail.replaceChildren(...pills);
  if (openParaNoteId && !pills.some((p) => p.dataset.nodeId === openParaNoteId)) {
    closeParagraphNotePopover();
  }
}

/** Update top-bar drawer badges cleanly (zero raw floats). */
function updateDrawerBadges(pairsCount, descriptiveCount, sourcesCount) {
  const issuesTotal = pairsCount + descriptiveCount;
  if (ui.issuesBadge) {
    ui.issuesBadge.textContent = String(issuesTotal);
    ui.issuesBadge.hidden = issuesTotal <= 0;
  }
  if (ui.sourcesDrawerBtn) {
    ui.sourcesDrawerBtn.hidden = !sourcesAttached;
  }
  if (ui.sourcesBadge) {
    ui.sourcesBadge.textContent = String(sourcesCount);
    ui.sourcesBadge.hidden = !sourcesAttached || sourcesCount <= 0;
  }
}

/**
 * FM-01 (demo): the in-page link dialog behind createEditor's onLinkRequest. Resolves the trimmed
 * href on OK/Enter, null on Cancel, Escape or an empty field; never uses window.prompt. While open,
 * Tab / Shift+Tab wrap among the dialog's visible controls, and Escape cancels from any of them (R250).
 * A pointer press outside the dialog cancels it too (R251).
 * BH-04 (A188): with `current` (formatKeymap's Mod-k with the caret in a link) the dialog edits that
 * link: the title says so, the field holds the current href, selected, and a "Remove link" button
 * (hidden otherwise) resolves '' (remove). An emptied field also resolves '' (remove); an unchanged
 * address resolves null, so formatKeymap dispatches nothing and no undo step is added.
 * @param {string} text @param {{ href: string, title: string | null }} [current]
 * @returns {Promise<string | null>}
 */
function requestLink(text, current) {
  const dialog = byId('link-dialog');
  const form = /** @type {HTMLFormElement} */ (byId('link-form'));
  const input = /** @type {HTMLInputElement} */ (byId('link-href'));
  const cancel = byId('link-cancel');
  const remove = byId('link-remove');
  const editing = !!current;
  byId('link-verb').textContent = editing ? 'Edit the link on' : 'Link';
  byId('link-tail').textContent = editing ? '' : ' to';
  byId('link-text').textContent = text;
  remove.hidden = !editing;
  input.value = editing ? current.href : '';
  dialog.hidden = false;
  input.focus();
  input.select();
  return new Promise((resolve) => {
    /** @param {string | null} href */
    const done = (href) => {
      form.removeEventListener('submit', onSubmit);
      cancel.removeEventListener('click', onCancel);
      remove.removeEventListener('click', onRemove);
      input.removeEventListener('keydown', onKey);
      dialog.removeEventListener('keydown', onDialogKey);
      document.removeEventListener('mousedown', onOutside, true);
      dialog.hidden = true;
      remove.hidden = true;
      state.editor?.view.focus();
      resolve(href);
    };
    /** OK / Enter: new link -> href or null; existing link -> '' removes, unchanged -> null. */
    const submit = () => {
      const href = input.value.trim();
      if (!editing) done(href || null);
      else done(href === current.href ? null : href);
    };
    /** @param {Event} e */
    const onSubmit = (e) => { e.preventDefault(); submit(); };
    const onCancel = () => done(null);
    const onRemove = () => done('');
    /** @param {KeyboardEvent} e */
    const onKey = (e) => {
      if (e.key === 'Enter') { e.preventDefault(); submit(); }
    };
    /** Focus trap + Escape for the whole dialog. @param {KeyboardEvent} e */
    const onDialogKey = (e) => {
      if (e.key === 'Escape') { e.preventDefault(); done(null); return; }
      if (e.key !== 'Tab') return;
      const controls = /** @type {HTMLElement[]} */ ([...dialog.querySelectorAll('input, button')]).filter((el) => !el.hidden);
      const first = controls[0], last = controls[controls.length - 1];
      if (e.target === (e.shiftKey ? first : last)) {
        e.preventDefault();
        (e.shiftKey ? last : first).focus();
      }
    };
    /** Press outside the dialog = Cancel. @param {MouseEvent} e */
    const onOutside = (e) => {
      if (!dialog.contains(/** @type {Node} */ (e.target))) done(null);
    };
    form.addEventListener('submit', onSubmit);
    document.addEventListener('mousedown', onOutside, true);
    cancel.addEventListener('click', onCancel);
    remove.addEventListener('click', onRemove);
    input.addEventListener('keydown', onKey);
    dialog.addEventListener('keydown', onDialogKey);
  });
}
/** @type {{ block: number, move: string }[]} */
let moves = [];
/** @type {any} */
let genre = null;
let loadToken = 0;
/** RE-11: overlay on/off survives switching samples. */
let overlayOn = true;
/** RE-09 / D-218: default to sentence granularity in the Web shell (survives switching samples). */
let granularity = 'sentence';
/** RE-10: the selected overlay survives switching samples too. */
let overlayName = DEFAULT_OVERLAY;

/** RE-10: overlay and level for the status line; says so when the sample has no entries for it. */
function overlaySummary() {
  const staticN = moves.filter((e) => (e.overlay ?? DEFAULT_OVERLAY) === overlayName).length;
  const liveN = liveAnalysisEnabled && !placementActive && overlayName !== 'moves'
    ? filterLiveNonMoveSignals(liveSignals, { on: true, overlay: overlayName, granularity }).length
    : 0;
  const n = staticN + liveN;
  return n ? `${overlayName} overlay, ${granularity} level` : `${overlayName} overlay has no entries in this sample, ${granularity} level`;
}

/** @param {string} message @param {boolean} [bad] */
function setStatus(message, bad = false) {
  ui.status.textContent = message;
  ui.status.dataset.bad = bad ? '1' : '0';
  if (ui.statusDot) {
    ui.statusDot.title = message;
    ui.statusDot.dataset.state = bad
      ? 'error'
      : (/^Saved\b/i.test(message) ? 'saved' : 'idle');
  }
}

/** @param {string} url @returns {Promise<any>} */
async function getJson(url) {
  const res = await pageRequest(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res.json();
}

/**
 * D-218 / D-208: Render the clean 2-section plain-English Legend (`Rhetorical Roles` +
 * `Discourse Marks`) from the shared `ux-core` specification (zero tables, zero internal IDs),
 * while keeping LG-02 `legendCss` for genre-defined move hues.
 */
function renderLegend() {
  ui.legendStyle.textContent = legendCss(genre);
  const spec = getLegendSpec();
  const frag = document.createDocumentFragment();

  const rolesSec = document.createElement('section');
  rolesSec.className = 'd208-legend-sec';
  rolesSec.setAttribute('aria-label', spec.rolesTitle);
  const rolesHeading = document.createElement('h3');
  rolesHeading.textContent = spec.rolesTitle;
  rolesSec.append(rolesHeading);

  const confKey = document.createElement('div');
  confKey.className = 'legend-conf-key';
  for (const item of spec.confidenceKey) {
    const wrap = document.createElement('span');
    wrap.className = 'legend-conf-item';
    const sample = document.createElement('span');
    sample.className = `role-pill ${item.variant === 'soft' ? 'soft' : 'solid'}`;
    sample.style.setProperty('--rc', item.sampleColor);
    sample.textContent = item.sampleLabel;
    const label = document.createElement('span');
    label.textContent = item.text;
    wrap.append(sample, label);
    confKey.append(wrap);
  }
  rolesSec.append(confKey);

  const rolesList = document.createElement('ul');
  rolesList.className = 'legend-list';
  for (const role of spec.roles) {
    const li = document.createElement('li');
    li.className = 'legend-row';
    const badgeCell = document.createElement('span');
    badgeCell.className = 'legend-badge-cell';
    const pill = document.createElement('span');
    pill.className = 'role-pill solid';
    pill.style.setProperty('--rc', role.color);
    pill.textContent = role.short;
    badgeCell.append(pill);
    const desc = document.createElement('span');
    desc.className = 'legend-desc';
    desc.textContent = role.description;
    li.append(badgeCell, desc);
    rolesList.append(li);
  }
  rolesSec.append(rolesList);
  frag.append(rolesSec);

  const marksSec = document.createElement('section');
  marksSec.className = 'd208-legend-sec';
  marksSec.setAttribute('aria-label', spec.marksTitle);
  const marksHeading = document.createElement('h3');
  marksHeading.textContent = spec.marksTitle;
  marksSec.append(marksHeading);

  const marksList = document.createElement('ul');
  marksList.className = 'legend-list';
  for (const mark of spec.marks) {
    const li = document.createElement('li');
    li.className = 'legend-row';
    const badgeCell = document.createElement('span');
    badgeCell.className = 'legend-badge-cell';
    const tag = document.createElement('span');
    tag.className = 'mark-tag';
    tag.textContent = mark.label;
    badgeCell.append(tag);
    const desc = document.createElement('span');
    desc.className = 'legend-desc';
    desc.textContent = mark.description;
    li.append(badgeCell, desc);
    marksList.append(li);
  }
  marksSec.append(marksList);
  frag.append(marksSec);

  ui.legendMount.replaceChildren(frag);
}

function updateSourceButton() {
  ui.source.textContent = state.editor?.isSourceView() ? 'Rich view' : 'Source view';
}

/** Sync the [Overlays | Clean] segmented toggle with 0 px paper reflow. @param {boolean} on */
function syncOverlayToggleUi(on) {
  document.body.dataset.overlayMode = on ? 'overlays' : 'clean';
  if (ui.cleanBtn) {
    ui.overlay.setAttribute('aria-pressed', String(on));
    ui.overlay.textContent = 'Overlays';
    ui.cleanBtn.setAttribute('aria-pressed', String(!on));
  } else {
    updateOverlayButton(ui.overlay, on);
  }
  if (state.editor) {
    renderLeftMarginPills(state.editor);
    renderParagraphGuidingNotes(state.editor);
  }
}

/** @param {boolean} on */
function overlayChanged(on) {
  syncOverlayToggleUi(on);
  setStatus(on ? `Overlay on (${overlaySummary()})` : `Overlay off (${DEFAULT_OFF_SHORTCUT} to show)`);
}

/** @param {string} name */
function granularityChanged(name) {
  const prevGranularity = granularity;
  granularity = name;
  ui.granularity.value = name;
  if (state.editor) {
    renderLeftMarginPills(state.editor);
    inspector?.update(state.editor.view);
    if (
      prevGranularity !== name
      && liveAnalysisEnabled
      && liveAnalysisClient
      && !STATIC
      && !placementActive
      && state.editor.parsed
    ) {
      void liveAnalysisClient.analyzeNow(state.editor.view.state.doc);
    }
  }
  setStatus(`Showing ${name}-level labels (${overlaySummary()})`);
}

/** @param {string} name */
function overlaySelectionChanged(name) {
  overlayName = name;
  ui.overlaySelect.value = name;
  if (state.editor) renderLeftMarginPills(state.editor);
  setStatus(`Showing ${overlaySummary()}`);
}

function selectOverlay() {
  if (!state.editor) return;
  setMoveOverlaySelection(ui.overlaySelect.value)(state.editor.view.state, state.editor.view.dispatch);
  state.editor.view.focus();
}

function selectGranularity() {
  if (!state.editor) return;
  setMoveGranularity(ui.granularity.value)(state.editor.view.state, state.editor.view.dispatch);
  state.editor.view.focus();
}

function toggleOverlay() {
  if (!state.editor) return;
  toggleMoveOverlay(state.editor.view.state, state.editor.view.dispatch);
  state.editor.view.focus();
}

/** AP-07: why this document's stored sidecar must not be replaced, or null. @type {string | null} */
let sidecarBlocked = null;
/** The save in progress, if any. @type {Promise<void> | null} */
let saving = null;

/** AP-08: a read-only document cannot be saved. */
function updateSaveButton() {
  if (ui.save) ui.save.disabled = saving !== null || state.editor?.readOnly === true;
}

/**
 * AP-07: the stored id sidecar; none (204, or 404 from a server without the route) is normal. Any other failure never blocks the text, but
 * then a save must not replace a file this page has not seen.
 * @param {string} name @returns {Promise<{ text: string | null, blocked: string | null }>}
 */
async function fetchSidecar(name) {
  try {
    const res = await pageRequest(`/api/sidecar/${encodeURIComponent(name)}`);
    if (res.status === 204 || res.status === 404) return { text: null, blocked: null };
    return res.ok ? { text: await res.text(), blocked: null } : { text: null, blocked: `HTTP ${res.status}` };
  } catch (err) {
    return { text: null, blocked: err instanceof Error ? err.message : String(err) };
  }
}

/** AP-14: recent documents in localStorage, newest first, at most 5, no duplicates. */
const RECENT_KEY = 'embed-write.recent';
const RECENT_MAX = 5;

/** Unreadable, non-list or throwing storage reads as empty. @returns {string[]} */
function readRecent() {
  try {
    const list = JSON.parse(globalThis.localStorage?.getItem(RECENT_KEY) ?? '[]');
    if (!Array.isArray(list) || !list.every((x) => typeof x === 'string')) return [];
    return [...new Set(list)].slice(0, RECENT_MAX);
  } catch { return []; }
}

/** @param {string[]} list */
function writeRecent(list) {
  try { globalThis.localStorage?.setItem(RECENT_KEY, JSON.stringify(list.slice(0, RECENT_MAX))); } catch { /* private mode: not remembered */ }
}

/** @param {string} name  recorded after its load succeeds */
function rememberRecent(name) {
  writeRecent([name, ...readRecent().filter((x) => x !== name)]);
}

/** AP-02: Stage-1 document I/O bar live wiring (recent files + non-mutating external-change notice). */
const DOC_SHA256_RE = /^[0-9a-fA-F]{64}$/;
/** @type {ReturnType<typeof mountDocumentIoBar> | null} */
let documentIoBar = null;
let recentFilesEnabled = false;
/** @type {import('../src/document-io-bar.js').RecentFilesPayload} */
let recentFilesState = { schema_version: RECENT_FILES_SCHEMA_VERSION, entries: [] };
/** @type {import('../src/document-io-bar.js').ExternalChangePayload | null} */
let externalChangeState = null;
/** Per-editor server SHA-256 hex digest from GET/PUT /api/sample/<name>. @type {WeakMap<object, string>} */
const docSha256s = new WeakMap();
let recentFilesFetchToken = 0;
let externalChangeCheckToken = 0;

/** @param {unknown} raw @returns {string | null} */
function parseSha256Hex(raw) {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  const unquoted = trimmed.startsWith('"') && trimmed.endsWith('"') ? trimmed.slice(1, -1) : trimmed;
  return DOC_SHA256_RE.test(unquoted) ? unquoted.toLowerCase() : null;
}

/**
 * Extract a 64-char hex SHA-256 digest from a Response's headers or parsed JSON body.
 * @param {Response | null | undefined} res
 * @param {any} [body]
 * @returns {string | null}
 */
function extractSampleSha256(res, body = null) {
  return (
    parseSha256Hex(body?.sha256)
    ?? parseSha256Hex(res?.headers?.get?.('x-content-sha256'))
    ?? parseSha256Hex(body?.version)
    ?? parseSha256Hex(res?.headers?.get?.('etag'))
  );
}

/** @param {string} filePath @returns {string} */
function pathBasename(filePath) {
  const normalized = filePath.replace(/\\/g, '/').replace(/\/+$/, '');
  const idx = normalized.lastIndexOf('/');
  return idx >= 0 ? normalized.slice(idx + 1) : normalized;
}

/** Resolve the active path matching the current sample in `recentFilesState`. @returns {string | null} */
function activeRecentPath() {
  if (!state.sample) return null;
  const match = recentFilesState.entries.find((e) => pathBasename(e.path) === state.sample);
  return match ? match.path : state.sample;
}

/** Destroy and hide `#document-io-bar-host` (used on static/placement pages). */
function destroyDocumentIoBar() {
  documentIoBar?.destroy();
  documentIoBar = null;
  const host = ui.documentIoBarHost;
  if (host) {
    host.replaceChildren();
    host.hidden = true;
  }
}

/** Mount or update `#document-io-bar-host` in live demo mode; stays hidden/unmounted on static/placement pages. */
function syncDocumentIoBar() {
  const host = ui.documentIoBarHost;
  if (!host || STATIC || placementActive) {
    destroyDocumentIoBar();
    return;
  }
  const barState = {
    recentFiles: recentFilesState,
    externalChange: externalChangeState,
    activePath: activeRecentPath(),
  };
  if (!documentIoBar) {
    documentIoBar = mountDocumentIoBar(host, {
      state: barState,
      document,
      onOpen: (entry) => { void handleDocumentIoOpen(entry); },
      onReload: () => { void handleDocumentIoReload(); },
      onOverwrite: () => { void handleDocumentIoSaveAnyway(); },
    });
  } else {
    documentIoBar.update(barState);
  }
  host.hidden = !(recentFilesEnabled || externalChangeState !== null);
}

/** @param {import('../src/document-io-bar.js').RecentFileEntry} entry */
async function handleDocumentIoOpen(entry) {
  const name = pathBasename(entry.path);
  if (!name) return;
  try {
    await load(name);
  } catch (err) {
    setStatus(`Load failed: ${err instanceof Error ? err.message : String(err)}`, true);
  }
}

/** AP-02: "Reload from disk" re-fetches GET /api/sample/<name>, updates sha256, clears banner, refreshes recents. */
async function handleDocumentIoReload() {
  const sample = state.sample;
  if (!sample) return;
  try {
    await load(sample);
  } catch (err) {
    setStatus(`Reload failed: ${err instanceof Error ? err.message : String(err)}`, true);
  }
}

/** AP-02: "Save anyway" performs an explicit force PUT without If-Match, updates sha256, clears banner, refreshes recents. */
async function handleDocumentIoSaveAnyway() {
  const editor = state.editor;
  const sample = state.sample;
  if (!editor || !sample) return;
  await saveDoc(editor, sample, false, { force: true });
}

/**
 * AP-02: Probe GET /api/recent-files on startup and after open/save.
 * Treats 503/404 gracefully as disabled/empty with zero console errors (I6 opt-in).
 */
async function refreshRecentFiles() {
  if (STATIC || placementActive) return;
  const reqToken = ++recentFilesFetchToken;
  try {
    const res = await pageRequest('/api/recent-files');
    if (reqToken !== recentFilesFetchToken || STATIC || placementActive) return;
    if (res.status === 503 || res.status === 404) {
      recentFilesEnabled = false;
      recentFilesState = { schema_version: RECENT_FILES_SCHEMA_VERSION, entries: [] };
      syncDocumentIoBar();
      return;
    }
    if (!res.ok) return;
    const data = await res.json();
    if (reqToken !== recentFilesFetchToken || STATIC || placementActive) return;
    recentFilesState = validateRecentFiles(data);
    recentFilesEnabled = true;
    syncDocumentIoBar();
  } catch {
    // Absent endpoint or offline mock fetch: degrade cleanly with zero console errors.
  }
}

/**
 * AP-02: Check GET /api/external-change?name=<name>&sha256=<sha256> when a document and its
 * server sha256 are known. Never overwrites disk; surfaces the banner on changed/missing.
 * @returns {Promise<import('../src/document-io-bar.js').ExternalChangePayload | null>}
 */
async function checkExternalChange() {
  const editor = state.editor;
  const sample = state.sample;
  if (STATIC || placementActive || saving || !editor || !sample) return null;
  const expectedSha = docSha256s.get(editor);
  if (!expectedSha) return null;
  const reqToken = ++externalChangeCheckToken;
  const gen = saveGen;
  try {
    const res = await pageRequest(
      `/api/external-change?name=${encodeURIComponent(sample)}&sha256=${encodeURIComponent(expectedSha)}`,
    );
    if (
      reqToken !== externalChangeCheckToken
      || gen !== saveGen
      || saving
      || state.editor !== editor
      || state.sample !== sample
    ) return null;
    if (!res.ok) return null;
    const payload = validateExternalChange(await res.json());
    if (
      reqToken !== externalChangeCheckToken
      || gen !== saveGen
      || saving
      || state.editor !== editor
      || state.sample !== sample
    ) return null;
    if (payload.status === 'changed' || payload.status === 'missing') {
      externalChangeState = payload;
      syncDocumentIoBar();
    } else if (externalChangeState !== null) {
      externalChangeState = null;
      syncDocumentIoBar();
    }
    return payload;
  } catch {
    return null;
  }
}

/** IA-05: live edit-log hook state (I6 opt-in, I7 append-only, I8 zero aggregate keys, I9 offline-only). */
const EDIT_LOG_SESSION_MAX = 500;
const FORBIDDEN_PANEL_KEY_RE = /quality_score|overall_score|combined_score|aggregate_score|composite_score|total_score|weighted_sum|score_mean/i;
/** @type {'unknown' | 'enabled' | 'disabled'} */
let editLogEnabled = STATIC ? 'disabled' : 'unknown';
/** @type {Promise<void> | null} */
let editLogProbePromise = null;
let editLogSessionToken = 0;
/** EL-02: per-node proposal context so subsequent manual edits retain original_text, candidate, and VF-07 panel_values. @type {Map<string, { original_text: string, candidate: string, panel_values: Record<string, unknown> }>} */
const proposalContextByNode = new Map();
/** Guard suppressing duplicate editLogHookPlugin emission during acceptProposal transactions. */
let inProposalAcceptTx = false;

/** Reset per-document edit-log session state on sample switch or teardown. */
function resetEditLogSession() {
  editLogSessionToken += 1;
  proposalContextByNode.clear();
  inProposalAcceptTx = false;
  state.editLogEntries.length = 0;
  state.editLogErrors.length = 0;
}

/** @param {unknown} err @param {number} sessionToken */
function recordEditLogError(err, sessionToken) {
  if (sessionToken !== editLogSessionToken) return;
  const msg = err instanceof Error ? err.message : String(err);
  if (state.editLogErrors.length >= 100) state.editLogErrors.shift();
  state.editLogErrors.push(msg);
}

/** UX-05: read-only collapsible local acceptance statistics panel backed by GET /api/edit-log. */
const ACCEPTANCE_STATS_CSS = `
.acceptance-stats-panel {
  margin-top: 0.75rem;
  padding-top: 0.6rem;
  border-top: 1px solid var(--line, currentColor);
  font-size: 0.76rem;
  min-width: 0;
  max-width: 100%;
}
.acceptance-stats-panel > summary {
  cursor: pointer;
  font-weight: 600;
  padding: 0.15rem 0;
}
.acceptance-stats-host {
  margin-top: 0.45rem;
  min-width: 0;
  max-width: 100%;
  overflow-x: auto;
}
.acceptance-stats {
  min-width: 0;
  max-width: 100%;
}
.acceptance-stats h3 {
  font-size: 0.8rem;
  margin: 0 0 0.25rem;
}
.acceptance-stats-empty,
.acceptance-stats-caption {
  margin: 0.25rem 0;
  font-size: 0.72rem;
  opacity: 0.85;
  overflow-wrap: anywhere;
}
.acceptance-stats-table {
  width: 100%;
  border-collapse: collapse;
  table-layout: fixed;
  font-size: 0.7rem;
  margin: 0.25rem 0;
}
.acceptance-stats-table th,
.acceptance-stats-table td {
  border: 1px solid var(--line, currentColor);
  padding: 0.18rem 0.24rem;
  text-align: left;
  vertical-align: top;
  overflow-wrap: anywhere;
}
.acceptance-stats-table th {
  font-weight: 600;
}
.acceptance-stats-all td {
  font-weight: 600;
}
`;

/** @type {{ details: HTMLDetailsElement, host: HTMLElement } | null} */
let acceptanceStatsPanel = null;
let acceptanceStatsToken = 0;

/** Unmount the collapsible acceptance-stats panel and reset diagnostic state. */
function unmountAcceptanceStatsPanel() {
  acceptanceStatsToken += 1;
  if (acceptanceStatsPanel) {
    acceptanceStatsPanel.details.remove();
    acceptanceStatsPanel = null;
  }
  state.lastAcceptanceStats = null;
}

/** Ensure the stylesheet and collapsed-by-default <details> container exist inside ui.aside. */
function ensureAcceptanceStatsPanel() {
  if (STATIC || placementActive || !ui.aside) return null;
  if (!document.getElementById('acceptance-stats-css')) {
    const style = document.createElement('style');
    style.id = 'acceptance-stats-css';
    style.textContent = ACCEPTANCE_STATS_CSS;
    document.head.append(style);
  }
  if (acceptanceStatsPanel && acceptanceStatsPanel.details.isConnected) {
    return acceptanceStatsPanel;
  }
  const details = document.createElement('details');
  details.className = 'acceptance-stats-panel';
  const summary = document.createElement('summary');
  summary.textContent = 'Acceptance statistics';
  const host = document.createElement('div');
  host.className = 'acceptance-stats-host';
  details.append(summary, host);
  if (ui.debugPanelHost && ui.debugPanelHost.parentElement === ui.aside) {
    ui.debugPanelHost.after(details);
  } else {
    ui.aside.append(details);
  }
  acceptanceStatsPanel = { details, host };
  return acceptanceStatsPanel;
}

/**
 * Compute and render acceptance statistics from a GET /api/edit-log JSON payload.
 * Preserves the user's open/closed <details> toggle state across refreshes.
 * @param {any} data
 * @returns {import('../src/acceptance-stats.js').AcceptanceStats | null}
 */
function applyAcceptanceStatsPayload(data) {
  if (STATIC || placementActive || !data || !Array.isArray(data.entries)) {
    unmountAcceptanceStatsPanel();
    return null;
  }
  try {
    const stats = computeAcceptanceStats(data.entries);
    const panel = ensureAcceptanceStatsPanel();
    if (!panel) {
      state.lastAcceptanceStats = null;
      return null;
    }
    panel.host.replaceChildren(renderAcceptanceStats(document, stats));
    state.lastAcceptanceStats = stats;
    return stats;
  } catch {
    unmountAcceptanceStatsPanel();
    return null;
  }
}

/**
 * UX-05: fetch GET /api/edit-log and update the local read-only acceptance statistics panel.
 * No-ops cleanly with 0 network calls in static or placement mode, and hides cleanly on 503/404.
 * @returns {Promise<import('../src/acceptance-stats.js').AcceptanceStats | null>}
 */
async function refreshAcceptanceStats() {
  if (STATIC || placementActive) {
    unmountAcceptanceStatsPanel();
    return null;
  }
  const reqToken = ++acceptanceStatsToken;
  try {
    const res = await pageRequest('/api/edit-log');
    if (reqToken !== acceptanceStatsToken) return null;
    if (STATIC || placementActive) {
      unmountAcceptanceStatsPanel();
      return null;
    }
    if (res.status === 503 || res.status === 404) {
      editLogEnabled = 'disabled';
      unmountAcceptanceStatsPanel();
      return null;
    }
    if (!res.ok) {
      unmountAcceptanceStatsPanel();
      return null;
    }
    editLogEnabled = 'enabled';
    const data = await res.json();
    if (reqToken !== acceptanceStatsToken) return null;
    if (STATIC || placementActive) {
      unmountAcceptanceStatsPanel();
      return null;
    }
    return applyAcceptanceStatsPayload(data);
  } catch {
    if (reqToken === acceptanceStatsToken) unmountAcceptanceStatsPanel();
    return null;
  }
}

/**
 * IA-05 / UX-05: non-blocking startup probe of GET /api/edit-log.
 * Treats 503/404 gracefully as disabled with zero console errors (I6 opt-in, IA-03 non-blocking),
 * and populates the local acceptance-stats panel on 200.
 */
function probeEditLog() {
  if (STATIC || placementActive) {
    editLogEnabled = 'disabled';
    unmountAcceptanceStatsPanel();
    return Promise.resolve();
  }
  const reqToken = ++acceptanceStatsToken;
  const run = (async () => {
    try {
      const res = await pageRequest('/api/edit-log');
      if (res.status === 503 || res.status === 404) {
        editLogEnabled = 'disabled';
        if (reqToken === acceptanceStatsToken) unmountAcceptanceStatsPanel();
        return;
      }
      if (!res.ok) {
        editLogEnabled = 'disabled';
        if (reqToken === acceptanceStatsToken) unmountAcceptanceStatsPanel();
        return;
      }
      editLogEnabled = 'enabled';
      const data = await res.json();
      if (reqToken === acceptanceStatsToken) applyAcceptanceStatsPayload(data);
    } catch {
      editLogEnabled = 'disabled';
      if (reqToken === acceptanceStatsToken) unmountAcceptanceStatsPanel();
    } finally {
      if (editLogProbePromise === run) editLogProbePromise = null;
    }
  })();
  editLogProbePromise = run;
  return run;
}

/** Deterministically await startup probe and all in-flight POST /api/edit-log requests. */
async function flushEditLog() {
  if (editLogProbePromise) await editLogProbePromise;
  while (state.editLogPending.size > 0) {
    await Promise.all([...state.editLogPending]);
  }
}

/** @param {Record<string, unknown>} meta @returns {boolean} */
function dispatchProvenanceMeta(meta) {
  const editor = state.editor;
  if (!editor || !editor.view || editor.view.isDestroyed || STATIC || placementActive) return false;
  editor.view.dispatch(editor.view.state.tr.setMeta(provenanceKey, meta));
  return true;
}

/**
 * IA-05: deterministic EL-01 context fields from current demo state (zero I8 aggregate keys).
 * @param {string} nodeId
 * @param {import('prosemirror-state').EditorState} editorState
 */
function editLogContextFor(nodeId, editorState) {
  const activeGenre = (typeof genre?.genre === 'string' && genre.genre.trim())
    ? genre.genre.trim()
    : (typeof genre?.id === 'string' && genre.id.trim() ? genre.id.trim() : 'unknown');
  let sectionType = 'unknown';
  let moveLabel = 'unknown';

  const baseNodeId = stripSentenceSuffix(nodeId);
  for (const sig of liveSignals) {
    if (!sig || !baseNodeId || stripSentenceSuffix(sig.node_id) !== baseNodeId) continue;
    const rawVal = typeof sig.value === 'string'
      ? sig.value.trim()
      : (sig.value && typeof sig.value === 'object' && typeof /** @type {any} */ (sig.value).label === 'string'
        ? /** @type {any} */ (sig.value).label.trim()
        : '');
    if ((sig.kind === 'section_type' || sig.kind === 'section') && rawVal) {
      sectionType = rawVal;
    } else if (sig.kind === 'move' && rawVal) {
      moveLabel = rawVal;
    }
  }

  if (moveLabel === 'unknown' && editorState?.doc) {
    let blockIdx = -1;
    editorState.doc.forEach((child, _offset, idx) => {
      if (blockIdx === -1 && child.attrs?.id === nodeId) blockIdx = idx;
    });
    if (blockIdx >= 0) {
      const match = moves.find((m) => isBlockMove(m) && m.block === blockIdx);
      if (match && typeof match.move === 'string' && match.move.trim()) {
        moveLabel = match.move.trim();
      }
    }
  }

  const proposalCtx = nodeId ? proposalContextByNode.get(nodeId) : undefined;
  return {
    genre: activeGenre,
    section_type: sectionType,
    move: moveLabel,
    ...(proposalCtx ? { original_text: proposalCtx.original_text, candidate: proposalCtx.candidate } : {}),
    panel_values: proposalCtx ? { ...proposalCtx.panel_values } : {},
  };
}

/**
 * IA-05: fire-and-forget POST /api/edit-log handler (never blocks typing IA-03, never mutates doc IA-02).
 * @param {import('../src/edit-log.js').EditLogHookEntry} entry
 * @param {NonNullable<typeof state.editor>} editor
 * @param {number} sessionToken
 */
function handleEditLogEntry(entry, editor, sessionToken) {
  if (STATIC || placementActive || sessionToken !== editLogSessionToken || state.editor !== editor || editor.view?.isDestroyed) {
    return;
  }
  const payload = {
    genre: entry.genre,
    section_type: entry.section_type,
    move: entry.move,
    original_text: entry.original_text,
    candidate: entry.candidate,
    final_text: entry.final_text,
    action: entry.action,
    panel_values: entry.panel_values,
    generation_run_id: entry.generation_run_id,
    timestamp: entry.timestamp,
  };
  if (state.editLogEntries.length >= EDIT_LOG_SESSION_MAX) state.editLogEntries.shift();
  state.editLogEntries.push(payload);
  if (editLogEnabled === 'disabled') return;

  const task = (async () => {
    if (editLogProbePromise) await editLogProbePromise;
    if (editLogEnabled === 'disabled' || sessionToken !== editLogSessionToken || editor.view?.isDestroyed) return;
    try {
      const res = await pageRequest('/api/edit-log', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (res.status === 503 || res.status === 404) {
        editLogEnabled = 'disabled';
        unmountAcceptanceStatsPanel();
        return;
      }
      if (!res.ok) {
        recordEditLogError(`HTTP ${res.status}`, sessionToken);
        return;
      }
      await refreshAcceptanceStats();
    } catch (err) {
      recordEditLogError(err, sessionToken);
    }
  })();
  state.editLogPending.add(task);
  task.finally(() => { state.editLogPending.delete(task); });
}

/** LY-01: opt-in live analysis bridge state; disabled unless /api/analysis/status reports enabled: true. */
const liveAnalysisKey = new PluginKey('demoLiveAnalysis');
/** D-199: transient, non-mutating dual-block ProseMirror highlight when inspecting a paired card. */
const pairedHighlightKey = new PluginKey('demoPairedHighlight');
/** IA-04: I8 safety filter for selection signal labels (zero aggregate score wording). */
const SELECTION_FORBIDDEN_I8_RE = /quality|score|coherence|correct/i;
/** @type {{ btn: HTMLButtonElement, status: HTMLElement, list: HTMLElement, empty: HTMLElement } | null} */
let selectionHookUi = null;

/**
 * IA-04: active signals for selectionHookPlugin — live signals when live analysis is enabled,
 * otherwise static overlay moves mapped to their block node_id. Returns [] on static/placement pages.
 * @param {import('prosemirror-state').EditorState} editorState
 */
function activeSelectionSignals(editorState) {
  if (STATIC || placementActive) return [];
  if (liveAnalysisEnabled) return liveSignals;
  const doc = editorState.doc;
  /** @type {Array<{ node_id: string, kind: string, level: string, layer: string, overlay: string, method_ref?: string }>} */
  const out = [];
  for (const entry of moves) {
    if (!entry || !Number.isInteger(entry.block) || entry.block < 0 || entry.block >= doc.childCount) continue;
    const node = doc.child(entry.block);
    const nodeId = typeof node.attrs?.id === 'string' ? node.attrs.id.trim() : '';
    if (!nodeId) continue;
    const e = /** @type {any} */ (entry);
    out.push({
      node_id: nodeId,
      kind: typeof entry.move === 'string' && entry.move ? entry.move : 'move',
      level: typeof e.level === 'string' && e.level ? e.level : 'paragraph',
      layer: typeof e.layer === 'string' && e.layer ? e.layer : 'provisional',
      overlay: typeof e.overlay === 'string' && e.overlay ? e.overlay : DEFAULT_OVERLAY,
      ...(typeof e.method_ref === 'string' && e.method_ref ? { method_ref: e.method_ref } : {}),
    });
  }
  return out;
}

/**
 * IA-04 / D-197 / I8: format one overlapping signal as a plain descriptive label.
 * @param {import('../src/selection.js').SelectionSignal} sig
 * @returns {{ kind: string, layer: string, level: string, text: string }}
 */
function formatSelectionSignal(sig) {
  const s = /** @type {any} */ (sig);
  const kind = typeof s.kind === 'string' && s.kind.trim() ? s.kind.trim() : 'signal';
  const layer = typeof s.layer === 'string' && s.layer.trim() ? s.layer.trim() : 'provisional';
  const level = typeof s.level === 'string' && s.level.trim() ? s.level.trim() : 'paragraph';
  let detail = '';
  if (typeof s.value === 'string' && s.value.trim()) {
    detail = s.value.trim();
  } else if (s.value && typeof s.value === 'object') {
    if (typeof s.value.feature === 'string' && s.value.feature.trim()) {
      detail = s.value.feature.trim();
    } else if (typeof s.value.label === 'string' && s.value.label.trim()) {
      detail = s.value.label.trim();
    } else if (kind === 'redundancy') {
      detail = 'repeated content';
    } else if (kind === 'support' && Array.isArray(s.value.candidates)) {
      detail = s.value.candidates.length === 0
        ? 'no candidate evidence found'
        : `${s.value.candidates.length} candidate evidence passage${s.value.candidates.length === 1 ? '' : 's'}`;
    }
  }
  if (detail && SELECTION_FORBIDDEN_I8_RE.test(detail)) detail = '';
  const text = detail ? `${kind} (${level}, ${layer}) — ${detail}` : `${kind} (${level}, ${layer})`;
  return { kind, layer, level, text };
}

/** IA-04: reset and hide the selection hook panel (used on sample switch, destroy, and static/placement pages). */
function resetSelectionHookPanel() {
  state.selectionSnapshot = null;
  selectionHookUi = null;
  const host = ui.selectionHookPanel;
  if (!host) return;
  host.replaceChildren();
  host.hidden = true;
}

/**
 * IA-04: mount the selection hook panel inside `#selection-hook-panel` using strictly createElement/textContent
 * (zero innerHTML, XSS-safe, I9 offline-only). Never mounts on static or placement pages.
 */
function mountSelectionHookPanel() {
  const host = ui.selectionHookPanel;
  if (!host || STATIC || placementActive) {
    resetSelectionHookPanel();
    return;
  }
  const heading = document.createElement('h3');
  heading.className = 'selection-hook-heading';
  heading.textContent = 'Selected passage';

  const actions = document.createElement('div');
  actions.className = 'selection-hook-actions';
  const btn = document.createElement('button');
  btn.id = 'propose-rewrite-btn';
  btn.type = 'button';
  btn.className = 'propose-rewrite-btn';
  btn.textContent = 'Propose rewrite';
  btn.disabled = true;
  btn.addEventListener('click', () => {
    const snap = state.selectionSnapshot;
    if (!snap || !snap.canProposeRewrite || !selectionHookUi) return;
    const blockCount = snap.nodeIds.length;
    const signalCount = snap.signals.length;
    selectionHookUi.status.textContent =
      `Proposals for this passage are gated behind G-02 (default-OFF). Selection spans ${blockCount} block${blockCount === 1 ? '' : 's'} with ${signalCount} signal${signalCount === 1 ? '' : 's'}; document unchanged and no network request sent.`;
    selectionHookUi.status.hidden = false;
  });
  actions.append(btn);

  const status = document.createElement('p');
  status.id = 'selection-rewrite-status';
  status.className = 'selection-rewrite-status';
  status.setAttribute('role', 'status');
  status.setAttribute('aria-live', 'polite');
  status.hidden = true;

  const list = document.createElement('ul');
  list.id = 'selection-signals-list';
  list.className = 'selection-signals-list';
  list.setAttribute('aria-label', 'Signals for selected passage');
  list.hidden = true;

  const empty = document.createElement('p');
  empty.id = 'selection-signals-empty';
  empty.className = 'selection-signals-empty';
  empty.textContent = 'Select a passage in the editor to inspect its signals.';
  empty.hidden = false;

  host.replaceChildren(heading, actions, status, list, empty);
  host.hidden = false;
  selectionHookUi = { btn, status, list, empty };
}

/**
 * IA-04: update the selection hook panel from a frozen SelectionSnapshot (0 doc steps, 0 network calls).
 * @param {import('../src/selection.js').SelectionSnapshot | null} snapshot
 */
function renderSelectionHookSnapshot(snapshot) {
  state.selectionSnapshot = snapshot;
  if (!selectionHookUi) return;
  const { btn, status, list, empty } = selectionHookUi;
  status.textContent = '';
  status.hidden = true;
  if (!snapshot) {
    btn.disabled = true;
    list.replaceChildren();
    list.hidden = true;
    empty.textContent = 'Select a passage in the editor to inspect its signals.';
    empty.hidden = false;
    return;
  }
  btn.disabled = !snapshot.canProposeRewrite;
  const hasPassage = !snapshot.empty && snapshot.text.trim().length > 0;
  if (!hasPassage) {
    list.replaceChildren();
    list.hidden = true;
    empty.textContent = 'Select a passage in the editor to inspect its signals.';
    empty.hidden = false;
    return;
  }
  if (snapshot.signals.length === 0) {
    list.replaceChildren();
    list.hidden = true;
    empty.textContent = 'No signals overlap the selected passage.';
    empty.hidden = false;
    return;
  }
  const items = snapshot.signals.map((sig) => {
    const formatted = formatSelectionSignal(sig);
    const li = document.createElement('li');
    li.dataset.signalKind = formatted.kind;
    li.dataset.signalLayer = formatted.layer;
    li.dataset.signalLevel = formatted.level;
    li.textContent = formatted.text;
    return li;
  });
  list.replaceChildren(...items);
  list.hidden = false;
  empty.hidden = true;
}
let liveAnalysisEnabled = false;
/** @type {ReturnType<typeof createLiveAnalysisClient> | null} */
let liveAnalysisClient = null;
/** @type {Array<{ node_id: string, kind: string, level: string, value: unknown, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed' }>} */
let rawLiveSignals = [];
/** @type {Array<{ node_id: string, kind: string, level: string, value: unknown, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed' }>} */
let liveSignals = [];
/** RD-03: per-document redundancy pair suppression state (opt-in via /api/suppressions). */
let suppressionApiEnabled = false;
/** @type {Set<string>} */
let suppressedPairKeys = new Set();
let suppressionLoadToken = 0;
/** D-211 M2b: true when server advertises --sources-attached in /api/analysis/status. */
let sourcesAttached = false;
/** @type {ReturnType<typeof buildLiveBlockMoves>} */
let liveBlockMoves = [];
/** @type {ReturnType<typeof buildLiveSupportFlags>} */
let liveSupportFlags = [];
/** @type {ReturnType<typeof buildLiveRegisterFlags>} */
let liveRegisterFlags = [];
/** True while the currently loaded document is in placement-report mode (DE-07). */
let placementActive = false;

/**
 * Base paragraph/non-paragraph move entries before expert corrections.
 * In static mode (or placement mode, or before live moves arrive), returns `sidecarMoves` unchanged (I6).
 */
function effectiveBaseMoves() {
  if (!liveAnalysisEnabled || placementActive || liveBlockMoves.length === 0) return sidecarMoves;
  const liveBlocks = new Set(liveBlockMoves.map((e) => e.block));
  const keptSidecar = sidecarMoves.filter((e) => !(isBlockMove(e) && liveBlocks.has(e.block)));
  return [...keptSidecar, ...liveBlockMoves];
}

/**
 * IN-05 / DS-02: merge live/static moves with expert corrections so expert corrections outrank
 * both `provisional` and `confirmed` live signals while preserving `confirmed` on uncorrected live moves.
 */
function computeEffectiveMoves() {
  const base = effectiveBaseMoves();
  const applied = applyCorrections(base, corrections);
  if (!liveAnalysisEnabled || placementActive || liveBlockMoves.length === 0) return applied;
  return applied.map((entry, idx) => {
    if (entry.layer === 'expert correction') return entry;
    const origLayer = base[idx]?.layer;
    return origLayer === 'confirmed' || origLayer === 'provisional'
      ? { ...entry, layer: origLayer }
      : entry;
  });
}

const STATIC_OVERLAY_SLUG_RE = /^[a-z][a-z0-9-]*$/;

/**
 * Filter `genre.moves` to hyphen-slug IDs accepted by `overlay.js:moveOverlayPlugin` so
 * underscore-named genres (such as `d161-academic`) do not throw inside the static sidecar
 * overlay plugin while live moves render through `buildLiveMoveDecorations`.
 */
function staticOverlayGenre() {
  if (!genre || typeof genre !== 'object' || !Array.isArray(genre.moves)) return genre;
  const filtered = genre.moves.filter((/** @type {any} */ m) => typeof m?.id === 'string' && STATIC_OVERLAY_SLUG_RE.test(m.id));
  if (filtered.length === genre.moves.length) return genre;
  return { ...genre, moves: filtered };
}

/**
 * Entries passed to `moveOverlayPlugin`: in static mode, identical to `moves` (excluding any
 * non-slug move IDs not accepted by `overlay.js`); when live moves are active, excludes
 * live-covered blocks so `liveAnalysisPlugin` renders them with exact live confidence, layer
 * (`provisional` / `confirmed` / `expert correction`), and method_ref.
 */
function staticOverlayMoves() {
  const base = (!liveAnalysisEnabled || placementActive || liveBlockMoves.length === 0)
    ? moves
    : (() => {
      const liveBlocks = new Set(liveBlockMoves.map((e) => e.block));
      return moves.filter((e) => !(isBlockMove(e) && liveBlocks.has(e.block)));
    })();
  return base.filter((e) => {
    const ov = /** @type {any} */ (e)?.overlay ?? 'moves';
    if (ov !== 'moves') return true;
    return typeof e?.move === 'string' && STATIC_OVERLAY_SLUG_RE.test(e.move);
  });
}

/**
 * Build non-mutating ProseMirror decorations for live+corrected block moves (only when active).
 * @param {import('prosemirror-model').Node} doc
 * @returns {DecorationSet}
 */
function buildLiveMoveDecorations(doc) {
  if (placementActive || liveBlockMoves.length === 0) return DecorationSet.empty;

  const liveBlocks = new Set(liveBlockMoves.map((e) => e.block));
  const resolvedLive = moves.filter((e) => isBlockMove(e) && liveBlocks.has(e.block));
  if (resolvedLive.length === 0) return DecorationSet.empty;

  /** @type {Array<{ node: import('prosemirror-model').Node, offset: number }>} */
  const top = [];
  doc.forEach((node, offset) => top.push({ node, offset }));

  /** @type {Decoration[]} */
  const moveDecos = [];
  for (const entry of resolvedLive) {
    const idx = entry.block;
    if (!Number.isInteger(idx) || idx < 0 || idx >= top.length) continue;
    const { node, offset } = top[idx];
    const id = node.attrs?.id;
    if (typeof id !== 'string' || !id) continue;
    const e = /** @type {any} */ (entry);
    const confidence = typeof e.confidence === 'number' && Number.isFinite(e.confidence) ? e.confidence : 1;
    const strength = confidence < DEFAULT_WEAK_BELOW ? 'weak' : 'strong';
    const layer = typeof e.layer === 'string' && e.layer ? e.layer : 'provisional';
    const layerClass = layer === 'confirmed' ? 'confirmed' : 'provisional';
    /** @type {Record<string, string>} */
    const attrs = {
      class: `signal signal-${layerClass} signal-${strength} move move-${entry.move}`,
      'data-signal-kind': entry.move,
      'data-move': entry.move,
      'data-signal-layer': layer,
      'data-signal-confidence': String(confidence),
      'data-signal-strength': strength,
      'data-signal-overlay': 'moves',
      'data-signal-level': 'paragraph',
    };
    if (typeof e.method_ref === 'string' && e.method_ref) {
      attrs['data-signal-method-ref'] = e.method_ref;
    }
    if (layer === 'expert correction' && typeof e.previous === 'string' && e.previous) {
      attrs['data-signal-previous'] = e.previous;
    }
    moveDecos.push(Decoration.node(offset, offset + node.nodeSize, attrs));
  }
  return moveDecos.length > 0 ? DecorationSet.create(doc, moveDecos) : DecorationSet.empty;
}

/**
 * D-218: Build non-mutating sentence-level inline decorations for all completed sentences
 * across the visible paper (always visible in Overlays mode, zero selection required,
 * muted only on the single active composing sentence under D-216).
 * @param {import('prosemirror-model').Node} doc
 * @returns {DecorationSet}
 */
function buildLiveSentenceDecorations(doc) {
  if (placementActive) return DecorationSet.empty;
  const overlays = buildLiveSentenceOverlays(liveSignals, doc, {
    staticMoves: moves,
    mutedSentenceKeys: getMutedSentenceKeys(doc),
    activeParagraphId: writingMode?.getActiveParagraphId() ?? null,
  });
  sentenceOverlayById = new Map(overlays.map((e) => [e.id, e]));
  if (overlays.length === 0) return DecorationSet.empty;
  /** @type {Decoration[]} */
  const decos = [];
  for (const entry of overlays) {
    const strength = entry.isHighConfidence ? 'strong' : 'weak';
    decos.push(Decoration.inline(entry.from, entry.to, {
      class: `signal sentence-signal signal-${entry.layer} signal-${strength} move move-${entry.roleSpec.cssSlug}`,
      'data-signal-kind': entry.roleSpec.cssSlug,
      'data-move': entry.roleSpec.cssSlug,
      'data-signal-layer': entry.layer,
      'data-signal-confidence': String(entry.confidence),
      'data-signal-strength': strength,
      'data-signal-overlay': 'moves',
      'data-signal-level': 'sentence',
      'data-sentence-id': entry.id,
      'data-node-id': entry.nodeId,
      style: `--signal-color: ${entry.roleSpec.color};`,
    }));
  }
  return DecorationSet.create(doc, decos);
}

/**
 * LY-01 / RE-02 / RE-09 / RE-10 / RE-11 / RE-14 / D-218: render normalized live signals as non-mutating
 * ProseMirror decorations (zero doc steps, I3/I8-clean), strictly obeying Overlay off,
 * Overlay selector, Granularity selector, and visible viewport scoping when layout is available.
 */
function liveAnalysisPlugin() {
  /** @type {{ from: number, to: number, margin: number } | null} */
  let liveViewport = null;
  /** @type {{ doc: any, signals: any, overlay: string, gran: string, viewport: { from: number, to: number, margin: number } | null, set: DecorationSet } | null} */
  let nonMoveCache = null;
  return new Plugin({
    key: liveAnalysisKey,
    state: {
      init: () => DecorationSet.empty,
      apply: (tr, prev) => {
        const nextViewport = tr.getMeta('demo:liveViewport');
        if (nextViewport !== undefined) {
          liveViewport = nextViewport;
          nonMoveCache = null;
          return prev;
        }
        if (tr.getMeta(liveAnalysisKey) !== undefined || tr.getMeta('demo:corrected')) {
          nonMoveCache = null;
          return buildLiveMoveDecorations(tr.doc);
        }
        if (tr.docChanged) {
          nonMoveCache = null;
          if (liveViewport !== null) {
            const maxPos = tr.doc.content.size;
            const mappedFrom = Math.max(0, Math.min(maxPos, tr.mapping.map(liveViewport.from, -1)));
            const mappedTo = Math.max(mappedFrom, Math.min(maxPos, tr.mapping.map(liveViewport.to, 1)));
            liveViewport = { from: mappedFrom, to: mappedTo, margin: liveViewport.margin };
          }
          return prev.map(tr.mapping, tr.doc);
        }
        return prev;
      },
    },
    view: (editorView) => {
      /** @type {number | null} */
      let rafId = null;
      let destroyed = false;
      liveViewport = computeVisibleDocViewport(editorView, globalThis.window);
      const syncViewport = () => {
        rafId = null;
        if (destroyed) return;
        const next = computeVisibleDocViewport(editorView, globalThis.window);
        if (viewportsEqual(liveViewport, next)) return;
        editorView.dispatch(editorView.state.tr.setMeta('demo:liveViewport', next));
      };
      const scheduleSync = () => {
        if (destroyed || rafId !== null) return;
        const raf = globalThis.requestAnimationFrame;
        if (typeof raf === 'function') {
          rafId = raf(syncViewport);
        } else {
          syncViewport();
        }
      };
      const win = globalThis.window;
      win?.addEventListener?.('scroll', scheduleSync, { passive: true });
      win?.addEventListener?.('resize', scheduleSync, { passive: true });
      return {
        destroy: () => {
          destroyed = true;
          if (rafId !== null && typeof globalThis.cancelAnimationFrame === 'function') {
            globalThis.cancelAnimationFrame(rafId);
          }
          rafId = null;
          win?.removeEventListener?.('scroll', scheduleSync);
          win?.removeEventListener?.('resize', scheduleSync);
        },
      };
    },
    props: {
      decorations: (editorState) => {
        if (!isMoveOverlayOn(editorState)) return DecorationSet.empty;
        const overlay = selectedMoveOverlaySelection(editorState);
        const gran = selectedMoveGranularity(editorState);
        if (overlay === 'moves') {
          if (gran === 'sentence') {
            return buildLiveSentenceDecorations(editorState.doc);
          }
          if (gran !== 'paragraph') return DecorationSet.empty;
          return liveAnalysisKey.getState(editorState) ?? DecorationSet.empty;
        }
        if (
          nonMoveCache
          && nonMoveCache.doc === editorState.doc
          && nonMoveCache.signals === liveSignals
          && nonMoveCache.overlay === overlay
          && nonMoveCache.gran === gran
          && viewportsEqual(nonMoveCache.viewport, liveViewport)
        ) {
          return nonMoveCache.set;
        }
        const filtered = filterLiveNonMoveSignals(liveSignals, { on: true, overlay, granularity: gran });
        const set = filtered.length > 0
          ? signalDecorations(editorState.doc, filtered, { viewport: liveViewport })
          : DecorationSet.empty;
        nonMoveCache = { doc: editorState.doc, signals: liveSignals, overlay, gran, viewport: liveViewport, set };
        return set;
      },
    },
  });
}

/**
 * Locate the document position of a block node by its `attrs.id`, or -1 if absent.
 * @param {import('prosemirror-model').Node} doc
 * @param {string} nodeId
 * @returns {number}
 */
function findNodePosById(doc, nodeId) {
  const baseId = stripSentenceSuffix(nodeId);
  let found = -1;
  doc.descendants((node, pos) => {
    if (found >= 0) return false;
    const id = typeof node.attrs?.id === 'string' ? node.attrs.id.trim() : '';
    if (id && (id === nodeId || (baseId && id === baseId))) {
      found = pos;
      return false;
    }
    return true;
  });
  return found;
}

/**
 * Non-mutating jump to a paired segment's block in the editor.
 * @param {NonNullable<typeof state.editor>} editor
 * @param {string} nodeId
 */
function scrollToPairedSegment(editor, nodeId) {
  const pos = findNodePosById(editor.view.state.doc, nodeId);
  if (pos < 0) return;
  try {
    const dom = editor.view.nodeDOM(pos);
    if (dom instanceof Element) {
      revealBelowHeader(dom.getBoundingClientRect());
      return;
    }
    const coords = editor.view.coordsAtPos(pos + 1);
    revealBelowHeader({ top: coords.top, bottom: coords.bottom });
  } catch { /* no layout (jsdom) */ }
}

/**
 * D-199: transient, non-mutating ProseMirror decoration plugin highlighting BOTH paired blocks
 * in-place inside the editor (0 doc steps, 0 px layout reflow) while a paired card is hovered,
 * focused, or clicked. Clears on blur/mouseleave or document switch.
 */
function pairedHighlightPlugin() {
  return new Plugin({
    key: pairedHighlightKey,
    state: {
      init: () => ({ pairId: /** @type {string | null} */ (null), decos: DecorationSet.empty }),
      apply: (tr, prev) => {
        const meta = tr.getMeta(pairedHighlightKey);
        if (meta !== undefined) {
          if (!meta || !Array.isArray(meta.nodeIds) || meta.nodeIds.length === 0) {
            return { pairId: null, decos: DecorationSet.empty };
          }
          const wanted = new Set();
          for (const id of meta.nodeIds) {
            if (typeof id === 'string' && id.trim()) {
              wanted.add(id.trim());
              const base = stripSentenceSuffix(id);
              if (base) wanted.add(base);
            }
          }
          if (wanted.size === 0) return { pairId: null, decos: DecorationSet.empty };
          const pairId = typeof meta.pairId === 'string' && meta.pairId ? meta.pairId : 'active';
          /** @type {Decoration[]} */
          const decos = [];
          tr.doc.descendants((node, pos) => {
            const id = typeof node.attrs?.id === 'string' ? node.attrs.id.trim() : '';
            if (id && wanted.has(id)) {
              decos.push(Decoration.node(pos, pos + node.nodeSize, {
                class: 'paired-highlight-active',
                'data-paired-highlight': pairId,
              }));
              return false;
            }
            return true;
          });
          return {
            pairId,
            decos: decos.length > 0 ? DecorationSet.create(tr.doc, decos) : DecorationSet.empty,
          };
        }
        if (tr.docChanged) {
          return { pairId: prev.pairId, decos: prev.decos.map(tr.mapping, tr.doc) };
        }
        return prev;
      },
    },
    props: {
      decorations: (editorState) => pairedHighlightKey.getState(editorState)?.decos ?? DecorationSet.empty,
    },
  });
}

/**
 * Dispatch a transient, non-mutating paired highlight (0 document steps) or clear when `pair` is null.
 * @param {typeof state.editor} editor
 * @param {ReturnType<typeof buildPairedObservations>[number] | null} pair
 */
function setPairedHighlight(editor, pair) {
  if (!editor || !editor.view) return;
  const pluginState = pairedHighlightKey.getState(editor.view.state);
  if (!pluginState) return;
  if (!pair) {
    if (pluginState.pairId === null) return;
    editor.view.dispatch(editor.view.state.tr.setMeta(pairedHighlightKey, null));
    return;
  }
  if (pluginState.pairId === pair.id) return;
  editor.view.dispatch(editor.view.state.tr.setMeta(pairedHighlightKey, {
    pairId: pair.id,
    nodeIds: [pair.segmentA.nodeId, pair.segmentB.nodeId],
  }));
}

/**
 * RD-03: check whether localStorage fallback is available when `/api/suppressions` is not configured.
 * @returns {boolean}
 */
function hasLocalSuppressionFallback() {
  try {
    return typeof globalThis.localStorage?.getItem === 'function'
      && typeof globalThis.localStorage?.setItem === 'function';
  } catch {
    return false;
  }
}

/**
 * RD-03: suppressions are active in live mode when backed by `/api/suppressions` or localStorage fallback.
 * @returns {boolean}
 */
function canUseSuppressions() {
  return !STATIC && !placementActive && liveAnalysisEnabled
    && (suppressionApiEnabled || hasLocalSuppressionFallback());
}

/**
 * RD-03: update the quiet, non-directive suppressed-pairs counter (hidden when 0 or disabled).
 */
function updateSuppressedPairsStatus() {
  const el = ui.suppressedPairsStatus;
  if (!el) return;
  const count = canUseSuppressions() ? suppressedPairKeys.size : 0;
  if (count <= 0) {
    el.textContent = '';
    el.hidden = true;
    return;
  }
  el.textContent = `${count} intentional pair${count === 1 ? '' : 's'} hidden for this document`;
  el.hidden = false;
}

/**
 * RD-03: fallback persistence in localStorage ONLY when `/api/suppressions` is not configured (404).
 * When `/api/suppressions` is enabled, the server JSONL store is authoritative.
 * @param {string | null} docKey
 * @returns {Set<string>}
 */
function readLocalSuppressionFallback(docKey) {
  const out = new Set();
  if (!docKey) return out;
  try {
    const raw = globalThis.localStorage?.getItem(`stw:intentional:${docKey}`);
    if (!raw) return out;
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      for (const pair of parsed) {
        if (Array.isArray(pair) && pair.length === 2) {
          const key = makePairKey(pair[0], pair[1]);
          if (key) out.add(key);
        }
      }
    }
  } catch { /* storage unavailable */ }
  return out;
}

/**
 * @param {string | null} docKey
 * @param {{ first: string, second: string }} pair
 */
function persistLocalSuppressionFallback(docKey, pair) {
  if (!docKey) return;
  try {
    const storageKey = `stw:intentional:${docKey}`;
    const existing = [];
    const seen = new Set();
    const raw = globalThis.localStorage?.getItem(storageKey);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        for (const p of parsed) {
          if (Array.isArray(p) && p.length === 2) {
            const k = makePairKey(p[0], p[1]);
            if (k && !seen.has(k)) {
              seen.add(k);
              existing.push([p[0], p[1]]);
            }
          }
        }
      }
    }
    const nextKey = makePairKey(pair.first, pair.second);
    if (nextKey && !seen.has(nextKey)) {
      existing.push([pair.first, pair.second]);
    }
    globalThis.localStorage?.setItem(storageKey, JSON.stringify(existing));
  } catch { /* storage unavailable */ }
}

/**
 * @param {string | null} docKey
 * @param {{ first: string, second: string }} pair
 */
function removeLocalSuppressionFallback(docKey, pair) {
  if (!docKey) return;
  const dropKey = makePairKey(pair.first, pair.second);
  if (!dropKey) return;
  try {
    const storageKey = `stw:intentional:${docKey}`;
    const raw = globalThis.localStorage?.getItem(storageKey);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return;
    const kept = [];
    for (const p of parsed) {
      if (Array.isArray(p) && p.length === 2) {
        const k = makePairKey(p[0], p[1]);
        if (k && k !== dropKey) kept.push([p[0], p[1]]);
      }
    }
    globalThis.localStorage?.setItem(storageKey, JSON.stringify(kept));
  } catch { /* storage unavailable */ }
}

/**
 * RD-03: load per-document suppressed pairs from `GET /api/suppressions?doc=<docKey>`.
 * Clears any previous document's suppressions before loading; falls back cleanly on 404.
 * @param {string} docKey
 * @param {number} docLoadToken
 */
async function loadSuppressions(docKey, docLoadToken) {
  if (STATIC || placementActive || !liveAnalysisEnabled || !docKey) return;
  const reqToken = ++suppressionLoadToken;
  try {
    const res = await pageRequest(`/api/suppressions?doc=${encodeURIComponent(docKey)}`);
    if (reqToken !== suppressionLoadToken || docLoadToken !== loadToken || state.sample !== docKey) return;
    if (!res.ok) {
      if (res.status === 404) {
        suppressionApiEnabled = false;
        suppressedPairKeys = readLocalSuppressionFallback(docKey);
        updateSuppressedPairsStatus();
        if (rawLiveSignals.length > 0 || suppressedPairKeys.size > 0) {
          refreshVisibleLiveSignals();
        }
      }
      return;
    }
    const data = await res.json();
    if (reqToken !== suppressionLoadToken || docLoadToken !== loadToken || state.sample !== docKey) return;
    suppressionApiEnabled = true;
    const nextKeys = new Set();
    if (Array.isArray(data?.pairs)) {
      for (const pair of data.pairs) {
        if (Array.isArray(pair) && pair.length === 2) {
          const key = makePairKey(pair[0], pair[1]);
          if (key) nextKeys.add(key);
        }
      }
    }
    suppressedPairKeys = nextKeys;
    updateSuppressedPairsStatus();
    if (rawLiveSignals.length > 0 || nextKeys.size > 0) {
      refreshVisibleLiveSignals();
    }
  } catch {
    // Absent endpoint or mock fetch without /api/suppressions: stay disabled silently.
  }
}

/**
 * RD-03: mark a redundancy pair as intentional for the active document.
 * Immediately hides the pair with 0 ProseMirror doc steps and persists via POST /api/suppressions.
 * @param {{ first: string, second: string }} pair
 */
async function handleSuppressPair({ first, second }) {
  const docKey = state.sample;
  if (!docKey || !canUseSuppressions()) return;
  const key = makePairKey(first, second);
  if (!key) return;
  suppressedPairKeys.add(key);
  if (!suppressionApiEnabled) {
    persistLocalSuppressionFallback(docKey, { first, second });
    updateSuppressedPairsStatus();
    refreshVisibleLiveSignals();
    return;
  }
  updateSuppressedPairsStatus();
  refreshVisibleLiveSignals();
  try {
    const res = await pageRequest('/api/suppressions', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: docKey, first, second }),
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        if (errBody && typeof errBody.error === 'string') detail = `${detail}: ${errBody.error}`;
      } catch { /* non-JSON error body */ }
      setStatus(`Could not save intentional pair (${detail})`, true);
    }
  } catch (err) {
    setStatus(`Could not save intentional pair: ${err instanceof Error ? err.message : String(err)}`, true);
  }
}

/**
 * RD-03: restore a previously suppressed redundancy pair for the active document.
 * Sends DELETE /api/suppressions?doc=<docKey> with JSON body `{ document, first, second }`,
 * guards against stale/out-of-order responses across document switches, removes the canonical
 * key only on res.ok, re-renders the paired panel with 0 ProseMirror doc steps (I5), and
 * preserves persisted suppression state on HTTP/network failure.
 * @param {{ first: string, second: string }} pair
 */
async function unsuppressRedundancyPair({ first, second }) {
  const docKey = state.sample;
  if (!docKey || !canUseSuppressions()) return;
  const key = makePairKey(first, second);
  if (!key) return;
  if (!suppressionApiEnabled) {
    suppressedPairKeys.delete(key);
    removeLocalSuppressionFallback(docKey, { first, second });
    updateSuppressedPairsStatus();
    refreshVisibleLiveSignals();
    return;
  }
  const docLoadToken = loadToken;
  try {
    const res = await pageRequest(`/api/suppressions?doc=${encodeURIComponent(docKey)}`, {
      method: 'DELETE',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: docKey, first, second }),
    });
    if (docLoadToken !== loadToken || state.sample !== docKey) return;
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        if (errBody && typeof errBody.error === 'string') detail = `${detail}: ${errBody.error}`;
      } catch { /* non-JSON error body */ }
      setStatus(`Could not restore intentional pair (${detail})`, true);
      return;
    }
    suppressedPairKeys.delete(key);
    updateSuppressedPairsStatus();
    refreshVisibleLiveSignals();
  } catch (err) {
    if (docLoadToken !== loadToken || state.sample !== docKey) return;
    setStatus(`Could not restore intentional pair: ${err instanceof Error ? err.message : String(err)}`, true);
  }
}

/**
 * LY-01 / D-198 / D-199 / D-197 / RD-03: render both paired segments side-by-side inside
 * `#paired-signals-panel` with full surrounding paragraph context and `<mark>` highlights.
 * Keeps the panel visible when suppressed pairs exist so the writer can restore them.
 * Stays hidden whenever live analysis is off or zero active and suppressed pairs exist (I6).
 * @param {ReturnType<typeof buildPairedObservations>} pairs
 * @param {typeof state.editor} editor
 */
function renderPairedSignalsPanel(pairs, editor) {
  const mount = ui.pairedSignals;
  if (!mount) return;
  if (STATIC || placementActive || !liveAnalysisEnabled || !editor) {
    setPairedHighlight(editor ?? state.editor, null);
    mount.replaceChildren();
    mount.hidden = true;
    return;
  }
  const canSuppress = canUseSuppressions();
  renderPairedPanel(mount, pairs, {
    document,
    onHighlight: (pair) => setPairedHighlight(editor, pair),
    onJump: (_pair, nodeId) => scrollToPairedSegment(editor, nodeId),
    onSuppressPair: canSuppress ? (pair) => { void handleSuppressPair(pair); } : undefined,
    suppressedPairs: canSuppress ? suppressedPairKeys : undefined,
    onUnsuppressPair: canSuppress ? (pair) => { void unsuppressRedundancyPair(pair); } : undefined,
  });
}

/**
 * D-211 M2b / D-192 P3: extract normalized source-coverage entries from live signals.
 * @param {Array<{ node_id: string, kind: string, subkind?: string, level: string, value: unknown, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed' }>} signals
 * @param {import('prosemirror-model').Node} doc
 */
function buildSourceCoverageItems(signals, doc) {
  /** @type {Map<string, string>} */
  const textById = new Map();
  doc.descendants((node) => {
    const id = typeof node.attrs?.id === 'string' ? node.attrs.id.trim() : '';
    if (id && node.isTextblock && !textById.has(id)) {
      textById.set(id, typeof node.textContent === 'string' ? node.textContent.trim() : '');
    }
    return true;
  });

  /** @type {Array<{ factId: string, factText: string, sourceId: string, heading: string, observation: string, bestSimilarity: number | null, bestMatchUnitId: string | null, matchedDraftText: string, numericMismatches: Array<Record<string, unknown>>, confidence: number, layer: string, suppressionPair: { first: string, second: string } }>} */
  const items = [];
  for (const sig of signals) {
    if (!sig || sig.kind !== 'source_coverage') continue;
    const val = sig.value && typeof sig.value === 'object' && !Array.isArray(sig.value)
      ? /** @type {Record<string, any>} */ (sig.value)
      : {};
    const ev = val.evidence && typeof val.evidence === 'object' && !Array.isArray(val.evidence)
      ? /** @type {Record<string, any>} */ (val.evidence)
      : {};
    const observation = typeof sig.subkind === 'string' && sig.subkind
      ? sig.subkind
      : (typeof val.observation === 'string' && val.observation ? val.observation : 'unaddressed_source_item');
    const factId = String(val.fact_id ?? ev.fact_id ?? sig.node_id ?? '').trim() || 'source_fact';
    const factText = String(val.fact_text ?? ev.fact_text ?? '').trim();
    const sourceId = String(val.source_id ?? ev.source_id ?? '').trim();
    const heading = String(val.heading ?? ev.heading ?? '').trim();
    const rawBestUnit = val.best_match_unit_id ?? ev.best_match_unit_id;
    const bestMatchUnitId = typeof rawBestUnit === 'string' && rawBestUnit.trim() ? rawBestUnit.trim() : null;
    const rawBestSim = val.best_similarity ?? ev.best_similarity;
    const bestSimilarity = typeof rawBestSim === 'number' && Number.isFinite(rawBestSim) ? rawBestSim : null;
    const matchedDraftText = bestMatchUnitId ? (textById.get(bestMatchUnitId) ?? '') : '';
    const rawMismatches = Array.isArray(ev.numeric_mismatches)
      ? ev.numeric_mismatches
      : (Array.isArray(val.numeric_mismatches) ? val.numeric_mismatches : []);
    const numericMismatches = rawMismatches.filter((m) => m && typeof m === 'object' && !Array.isArray(m));
    const first = `source_coverage:${factId}`;
    const second = bestMatchUnitId && bestMatchUnitId !== first
      ? bestMatchUnitId
      : `source:${sourceId || 'pack'}`;
    items.push({
      factId,
      factText,
      sourceId,
      heading,
      observation,
      bestSimilarity,
      bestMatchUnitId,
      matchedDraftText,
      numericMismatches,
      confidence: sig.confidence,
      layer: sig.layer,
      suppressionPair: { first, second },
    });
  }
  return items;
}

const SOURCE_COVERAGE_GROUPS = Object.freeze([
  { key: 'unaddressed_source_item', title: 'Unaddressed source items' },
  { key: 'partial_source_coverage', title: 'Partial source coverage' },
  { key: 'addressed_source_item', title: 'Addressed source items' },
]);

/**
 * D-211 M2b / D-192 P3 / D-199 / RD-03: render source coverage panel with side-by-side source fact
 * and matched draft passage, SP-04 numeric mismatch details, and "Mark intentional" suppression.
 * Strictly XSS-safe (`createElement` + `textContent`), CSS-only (`I3`), non-directive (`I8`/`D-197`).
 * @param {typeof liveSignals} signals
 * @param {typeof state.editor} editor
 */
function renderSourceCoveragePanel(signals, editor) {
  const mount = ui.sourceCoveragePanel;
  if (!mount) return;
  if (STATIC || placementActive || !liveAnalysisEnabled || !editor) {
    mount.replaceChildren();
    mount.hidden = true;
    return;
  }
  const allItems = buildSourceCoverageItems(signals, editor.view.state.doc);
  if (!sourcesAttached && allItems.length === 0) {
    mount.replaceChildren();
    mount.hidden = true;
    return;
  }

  const canSuppress = canUseSuppressions();
  /** @type {typeof allItems} */
  const activeItems = [];
  /** @type {typeof allItems} */
  const suppressedItems = [];
  for (const item of allItems) {
    const key = makePairKey(item.suppressionPair.first, item.suppressionPair.second);
    if (canSuppress && key && suppressedPairKeys.has(key)) {
      suppressedItems.push(item);
    } else {
      activeItems.push(item);
    }
  }

  const heading = document.createElement('h3');
  heading.className = 'source-coverage-heading';
  heading.textContent = `Source coverage (${activeItems.length})`;

  /** @type {HTMLElement[]} */
  const nodes = [heading];

  if (activeItems.length === 0 && suppressedItems.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'source-coverage-empty';
    empty.textContent = 'Source pack attached — no unaddressed or partial items in current draft.';
    nodes.push(empty);
  } else {
    for (const group of SOURCE_COVERAGE_GROUPS) {
      const groupItems = activeItems.filter((item) => item.observation === group.key);
      if (groupItems.length === 0) continue;

      const section = document.createElement('div');
      section.className = 'source-coverage-group';
      section.dataset.coverageGroup = group.key;

      const groupTitle = document.createElement('h4');
      groupTitle.className = 'source-coverage-group-title';
      groupTitle.textContent = `${group.title} (${groupItems.length})`;
      section.append(groupTitle);

      for (const item of groupItems) {
        const card = document.createElement('article');
        card.className = 'source-coverage-card';
        card.dataset.factId = item.factId;
        card.dataset.observation = item.observation;

        const meta = document.createElement('p');
        meta.className = 'source-coverage-meta';
        const metaParts = [item.factId];
        if (item.sourceId) metaParts.push(item.sourceId);
        if (item.heading) metaParts.push(item.heading);
        if (item.bestSimilarity !== null) {
          const pct = formatPercent(item.bestSimilarity);
          if (pct) metaParts.push(`${pct} overlap`);
        }
        metaParts.push(item.layer);
        meta.textContent = metaParts.join(' · ');

        const grid = document.createElement('div');
        grid.className = 'source-coverage-grid';

        const srcCol = document.createElement('div');
        srcCol.className = 'source-coverage-col source-coverage-source';
        const srcLabel = document.createElement('p');
        srcLabel.className = 'source-coverage-col-label';
        srcLabel.textContent = 'Source fact';
        const srcBody = document.createElement('p');
        srcBody.className = 'source-coverage-col-text';
        srcBody.textContent = item.factText || '(source fact text unavailable)';
        srcCol.append(srcLabel, srcBody);

        const draftCol = document.createElement('div');
        draftCol.className = 'source-coverage-col source-coverage-draft';
        const draftLabel = document.createElement('p');
        draftLabel.className = 'source-coverage-col-label';
        draftLabel.textContent = 'Matched draft passage';
        const draftBody = document.createElement('p');
        draftBody.className = 'source-coverage-col-text';
        draftBody.textContent = item.matchedDraftText || 'No matched draft passage';
        draftCol.append(draftLabel, draftBody);
        if (item.bestMatchUnitId) {
          const jumpBtn = document.createElement('button');
          jumpBtn.type = 'button';
          jumpBtn.className = 'source-coverage-jump-btn';
          jumpBtn.textContent = 'Jump to passage';
          jumpBtn.addEventListener('click', () => scrollToPairedSegment(editor, item.bestMatchUnitId ?? ''));
          draftCol.append(jumpBtn);
        }

        grid.append(srcCol, draftCol);
        card.append(meta, grid);

        if (item.numericMismatches.length > 0) {
          const mmList = document.createElement('ul');
          mmList.className = 'source-coverage-mismatches';
          for (const mm of item.numericMismatches) {
            const li = document.createElement('li');
            const srcVal = typeof mm.source_quantity === 'string' && mm.source_quantity.trim()
              ? mm.source_quantity.trim()
              : [mm.source_value, mm.source_unit].filter((v) => v !== undefined && v !== null && String(v).trim()).join(' ');
            const draftVal = typeof mm.claim_quantity === 'string' && mm.claim_quantity.trim()
              ? mm.claim_quantity.trim()
              : [mm.draft_value, mm.draft_unit].filter((v) => v !== undefined && v !== null && String(v).trim()).join(' ');
            const reason = typeof mm.reason === 'string' && mm.reason.trim() ? mm.reason.trim() : 'numeric difference between draft and source fact';
            li.textContent = srcVal || draftVal
              ? `Numeric mismatch: source ${srcVal || '?'} vs draft ${draftVal || '?'} — ${reason}`
              : `Numeric mismatch: ${reason}`;
            mmList.append(li);
          }
          card.append(mmList);
        }

        if (canSuppress && (item.observation === 'partial_source_coverage' || item.observation === 'unaddressed_source_item')) {
          const actions = document.createElement('div');
          actions.className = 'source-coverage-actions';
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'source-coverage-suppress-btn';
          btn.textContent = 'Mark intentional';
          btn.addEventListener('click', () => {
            void handleSuppressPair(item.suppressionPair);
          });
          actions.append(btn);
          card.append(actions);
        }

        section.append(card);
      }
      nodes.push(section);
    }
  }

  if (suppressedItems.length > 0) {
    const supSec = document.createElement('div');
    supSec.className = 'source-coverage-suppressed';
    const supLabel = document.createElement('p');
    supLabel.className = 'source-coverage-suppressed-label';
    supLabel.textContent = `${suppressedItems.length} intentional source item${suppressedItems.length === 1 ? '' : 's'} hidden`;
    supSec.append(supLabel);
    for (const item of suppressedItems) {
      const row = document.createElement('div');
      row.className = 'source-coverage-suppressed-row';
      const idSpan = document.createElement('span');
      idSpan.textContent = item.factId;
      const restoreBtn = document.createElement('button');
      restoreBtn.type = 'button';
      restoreBtn.className = 'source-coverage-restore-btn';
      restoreBtn.textContent = 'Restore';
      restoreBtn.addEventListener('click', () => {
        void unsuppressRedundancyPair(item.suppressionPair);
      });
      row.append(idSpan, restoreBtn);
      supSec.append(row);
    }
    nodes.push(supSec);
  }

  mount.replaceChildren(...nodes);
  mount.hidden = false;
}

const SIGNAL_V2_LABELS = Object.freeze({
  redundancy: 'Repeated passage',
  contextual_density: 'Contextual density',
  section_pacing: 'Section pacing',
  cross_section_consistency: 'Cross-section consistency',
  source_coverage: 'Source coverage',
});

const SIGNAL_V2_DEFAULT_SUBKINDS = Object.freeze({
  redundancy: 'repeated_passage',
  contextual_density: 'low_concrete_density',
  section_pacing: 'section_pacing_envelope',
  cross_section_consistency: 'quantity_conflict',
  source_coverage: 'unaddressed_source_item',
});

/**
 * Build canonical `stw.signal/v2` dicts from current live signals for `POST /api/analysis/export-context`.
 * Filters to the 5 v2 kinds and preserves evidence/pair fields without mutating liveSignals.
 * @param {typeof liveSignals} signals
 * @returns {Array<Record<string, unknown>>}
 */
function buildExportContextSignals(signals) {
  /** @type {Array<Record<string, unknown>>} */
  const out = [];
  const fallbackIso = new Date().toISOString();
  for (const sig of signals) {
    if (!sig || !Object.prototype.hasOwnProperty.call(SIGNAL_V2_LABELS, sig.kind)) continue;
    const kind = /** @type {keyof typeof SIGNAL_V2_LABELS} */ (sig.kind);
    const val = sig.value && typeof sig.value === 'object' && !Array.isArray(sig.value)
      ? /** @type {Record<string, any>} */ (sig.value)
      : {};
    const isPaired = kind === 'redundancy' || kind === 'cross_section_consistency';
    if (isPaired && (!val.pair || typeof val.pair !== 'object')) continue;

    let level = sig.level === 'paragraph' ? 'block' : sig.level;
    if (kind === 'section_pacing') level = 'section';
    else if (kind === 'source_coverage') level = 'document';
    else if (!['sentence', 'block', 'section', 'document'].includes(level)) level = 'block';

    const subkind = typeof sig.subkind === 'string' && sig.subkind.trim()
      ? sig.subkind.trim()
      : (typeof val.observation === 'string' && val.observation.trim()
        ? val.observation.trim()
        : SIGNAL_V2_DEFAULT_SUBKINDS[kind]);
    const observation = typeof val.observation === 'string' && val.observation.trim()
      ? val.observation.trim()
      : subkind;
    const evidence = val.evidence && typeof val.evidence === 'object' && !Array.isArray(val.evidence)
      ? { ...val.evidence }
      : {};

    /** @type {Record<string, unknown>} */
    const v2Value = {
      observation,
      section_id: typeof val.section_id === 'string' ? val.section_id : '',
      section_heading: typeof val.section_heading === 'string' ? val.section_heading : '',
      section_type: typeof val.section_type === 'string' && val.section_type ? val.section_type : 'other',
      span: Array.isArray(val.span) ? val.span : null,
      writer_note: typeof val.writer_note === 'string' ? val.writer_note : '',
      evidence,
    };
    if (isPaired) v2Value.pair = val.pair;

    out.push({
      schema: 'stw.signal/v2',
      node_id: sig.node_id,
      level,
      kind,
      subkind,
      label: SIGNAL_V2_LABELS[kind],
      confidence: sig.confidence,
      method_ref: sig.method_ref,
      layer: sig.layer,
      computed_at: typeof sig.computed_at === 'string' && sig.computed_at ? sig.computed_at : fallbackIso,
      provenance: { basis: 'LLM-built provisional', expert_count: 0 },
      value: v2Value,
    });
  }
  return out;
}

/**
 * D-211 M2b / D-216 N3: call `POST /api/analysis/export-context` with current live signals and render
 * the returned `stw.signal/v2` JSON envelope cleanly inside `#drawer-export` with Copy JSON,
 * Download `.json`, and graceful offline status feedback (CSS-only, XSS-safe, non-directive).
 */
async function handleExportLlmContext() {
  if (STATIC || placementActive || !liveAnalysisEnabled) return;
  const signals = buildExportContextSignals(liveSignals);
  const panel = ui.exportContextPanel;
  const renderOfflineStatus = (msg) => {
    if (!panel) return;
    const heading = document.createElement('h3');
    heading.className = 'export-context-heading';
    heading.textContent = 'Exported LLM context (stw.signal/v2)';
    const statusLine = document.createElement('p');
    statusLine.className = 'export-context-status';
    statusLine.setAttribute('role', 'status');
    statusLine.setAttribute('aria-live', 'polite');
    statusLine.textContent = msg;
    panel.replaceChildren(heading, statusLine);
    panel.hidden = false;
  };

  setStatus('Exporting LLM context…');
  if (panel) {
    renderOfflineStatus('Exporting LLM context…');
  }
  try {
    const res = await pageRequest('/api/analysis/export-context', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ signals }),
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        if (errBody && typeof errBody.error === 'string') detail = `${detail}: ${errBody.error}`;
      } catch { /* non-JSON error */ }
      const msg = `Could not export LLM context (${detail})`;
      setStatus(msg, true);
      renderOfflineStatus(msg);
      return;
    }
    const envelope = await res.json();
    state.lastExportedContext = envelope;
    const formatted = JSON.stringify(envelope, null, 2);
    if (panel) {
      const heading = document.createElement('h3');
      heading.className = 'export-context-heading';
      heading.textContent = 'Exported LLM context (stw.signal/v2)';

      const statusLine = document.createElement('p');
      statusLine.className = 'export-context-status';
      statusLine.setAttribute('role', 'status');
      statusLine.setAttribute('aria-live', 'polite');
      statusLine.textContent = 'Ready to copy or download.';

      const actions = document.createElement('div');
      actions.className = 'export-context-actions';

      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'export-context-copy-btn';
      copyBtn.textContent = 'Copy JSON';
      copyBtn.addEventListener('click', async () => {
        try {
          if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
            await navigator.clipboard.writeText(formatted);
            statusLine.textContent = 'Copied LLM context JSON to clipboard.';
            setStatus('Copied LLM context JSON to clipboard');
          } else {
            statusLine.textContent = 'Clipboard unavailable — select or download the JSON below.';
            setStatus('LLM context JSON is shown in the drawer');
          }
        } catch {
          statusLine.textContent = 'Clipboard unavailable — select or download the JSON below.';
          setStatus('LLM context JSON is shown in the drawer');
        }
      });

      const downloadBtn = document.createElement('button');
      downloadBtn.type = 'button';
      downloadBtn.className = 'export-context-download-btn';
      downloadBtn.dataset.exportDownload = '';
      downloadBtn.textContent = 'Download .json';
      downloadBtn.addEventListener('click', () => {
        const baseName = String(state.sample || 'document').replace(/[^a-zA-Z0-9._-]+/g, '-').replace(/\.md$/i, '');
        const fileName = `${baseName || 'document'}-context.json`;
        try {
          const blob = new Blob([formatted], { type: 'application/json' });
          const url = typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function'
            ? URL.createObjectURL(blob)
            : '';
          if (url) {
            const a = document.createElement('a');
            a.href = url;
            a.download = fileName;
            a.style.display = 'none';
            document.body.append(a);
            a.click();
            a.remove();
            setTimeout(() => { try { URL.revokeObjectURL(url); } catch { /* ignore */ } }, 100);
            statusLine.textContent = `Downloaded ${fileName}.`;
            setStatus(`Downloaded ${fileName}`);
          } else {
            statusLine.textContent = 'Download unavailable in this environment.';
          }
        } catch {
          statusLine.textContent = 'Download unavailable in this environment.';
        }
      });

      const closeBtn = document.createElement('button');
      closeBtn.type = 'button';
      closeBtn.className = 'export-context-close-btn';
      closeBtn.textContent = 'Close';
      closeBtn.addEventListener('click', () => {
        panel.replaceChildren();
        panel.hidden = true;
        if (ui.exportDrawer) {
          ui.exportDrawer.hidden = true;
          ui.exportContextBtn?.setAttribute('aria-expanded', 'false');
        }
      });

      actions.append(copyBtn, downloadBtn, closeBtn);

      const pre = document.createElement('pre');
      pre.className = 'export-context-json';
      pre.textContent = formatted;

      panel.replaceChildren(heading, statusLine, actions, pre);
      panel.hidden = false;
    }
    setStatus('Exported LLM context (stw.signal/v2)');
  } catch (err) {
    const msg = `Could not export LLM context (offline): ${err instanceof Error ? err.message : String(err)}`;
    setStatus(msg, true);
    renderOfflineStatus(msg);
  }
}

/**
 * LY-01 / D-192 P1 / D-197: render unpaired descriptive observations inside `#descriptive-signals-panel`
 * using strictly XSS-safe DOM APIs (`createElement` + `textContent`).
 * Stays hidden whenever live analysis is off or zero descriptive observations exist (I6).
 * @param {ReturnType<typeof buildDescriptiveObservations>} items
 * @param {typeof state.editor} editor
 */
function renderDescriptiveSignalsPanel(items, editor) {
  const mount = ui.descriptiveSignals;
  if (!mount) return;
  if (!liveAnalysisEnabled || !editor || !items.length) {
    mount.replaceChildren();
    mount.hidden = true;
    return;
  }
  const heading = document.createElement('h3');
  heading.className = 'descriptive-signals-heading';
  heading.textContent = `Descriptive observations (${items.length})`;
  const cards = items.map((item) => {
    const card = document.createElement('article');
    card.className = 'descriptive-signal-card';
    card.dataset.observationId = item.id;
    card.addEventListener('click', () => scrollToPairedSegment(editor, item.nodeId));

    const meta = document.createElement('p');
    meta.className = 'descriptive-signal-meta';
    meta.textContent = item.meta;

    const jump = document.createElement('button');
    jump.type = 'button';
    jump.className = 'descriptive-signal-jump';
    jump.textContent = item.sectionLabel;
    jump.addEventListener('click', (event) => {
      event.stopPropagation();
      scrollToPairedSegment(editor, item.nodeId);
    });

    const body = document.createElement('p');
    body.className = 'descriptive-signal-text';
    body.textContent = item.text || '(passage text unavailable)';

    card.append(meta, jump, body);

    if (item.reasons.length > 0) {
      const list = document.createElement('ul');
      list.className = 'descriptive-signal-reasons';
      for (const reason of item.reasons) {
        const li = document.createElement('li');
        li.textContent = reason;
        list.append(li);
      }
      card.append(list);
    }

    return card;
  });
  mount.replaceChildren(heading, ...cards);
  mount.hidden = false;
}

/** AP-05 / CE-03 / LY-08: opt-in read-only collapsible local debug panel state. */
const EMPTY_DEBUG_PAYLOAD = Object.freeze({
  caches: [],
  latency: [],
  disagreement: [],
  gates: {
    passed_count: 0,
    total_gates: 0,
    results_dir_present: false,
    note: 'Waiting for local analysis debug snapshot.',
    violations: [],
    gates: [],
    flags: [],
  },
});
/** @type {ReturnType<typeof mountCollapsibleDebugPanel> | null} */
let liveDebugPanel = null;
let debugFetchToken = 0;

/** @param {any} value @param {WeakSet<object>} [seen] @returns {any} */
function deepFreezeReadOnly(value, seen = new WeakSet()) {
  if (value && typeof value === 'object' && !seen.has(value)) {
    seen.add(value);
    if (!Object.isFrozen(value)) Object.freeze(value);
    for (const child of Object.values(value)) {
      deepFreezeReadOnly(child, seen);
    }
  }
  return value;
}

/** Destroy and hide `#debug-panel-host`, resetting read-only diagnostic state. */
function destroyLiveDebugPanel() {
  debugFetchToken += 1;
  liveDebugPanel?.destroy();
  liveDebugPanel = null;
  state.lastDebugPayload = null;
  const host = ui.debugPanelHost;
  if (host) {
    host.replaceChildren();
    host.hidden = true;
  }
}

/**
 * Fetch the read-only local debug snapshot from `/api/analysis/debug` and update the panel.
 * Ignores stale, failed, malformed, or I8-violating payloads cleanly without disrupting editing (I5/I6/I8/I9).
 * @returns {Promise<Record<string, any> | null>}
 */
async function refreshLiveDebugPanel() {
  if (STATIC || placementActive || !liveAnalysisEnabled || !liveDebugPanel) {
    if (STATIC || placementActive || !liveAnalysisEnabled) {
      state.lastDebugPayload = null;
    }
    return state.lastDebugPayload;
  }
  const reqToken = ++debugFetchToken;
  try {
    const res = await pageRequest('/api/analysis/debug');
    if (
      !res.ok
      || reqToken !== debugFetchToken
      || STATIC
      || placementActive
      || !liveAnalysisEnabled
      || !liveDebugPanel
    ) {
      return state.lastDebugPayload;
    }
    const payload = await res.json();
    if (
      reqToken !== debugFetchToken
      || STATIC
      || placementActive
      || !liveAnalysisEnabled
      || !liveDebugPanel
    ) {
      return state.lastDebugPayload;
    }
    try {
      liveDebugPanel.update(payload);
    } catch {
      // Malformed, hostile, or I8-violating payload: leave lastDebugPayload unchanged and never disrupt editing.
      return state.lastDebugPayload;
    }
    state.lastDebugPayload = deepFreezeReadOnly(payload);
    return state.lastDebugPayload;
  } catch {
    // Read-only telemetry: never break editing when debug snapshot is unavailable.
    return state.lastDebugPayload;
  }
}

/**
 * Mount the read-only collapsible debug panel inside `#debug-panel-host` when live analysis is active.
 */
function initLiveDebugPanel() {
  const host = ui.debugPanelHost;
  if (STATIC || placementActive || !liveAnalysisEnabled || !host) {
    destroyLiveDebugPanel();
    return;
  }
  if (liveDebugPanel) return;
  host.hidden = false;
  liveDebugPanel = mountCollapsibleDebugPanel(host, EMPTY_DEBUG_PAYLOAD, {
    document,
    initialOpen: false,
  });
  const toggleBtn = host.querySelector('.debug-panel-toggle');
  if (toggleBtn) {
    toggleBtn.addEventListener('click', () => {
      if (liveDebugPanel?.isOpen()) {
        void refreshLiveDebugPanel();
      }
    });
  }
  void refreshLiveDebugPanel();
}

/**
 * Recompute visible live signals (applying RD-03 per-document redundancy suppressions),
 * update non-mutating ProseMirror decorations (0 doc steps), and re-render panels.
 */
function refreshVisibleLiveSignals() {
  const editor = state.editor;
  if (!editor || !editor.parsed) return;
  if (!liveAnalysisKey.getState(editor.view.state)) return;
  liveSignals = filterSuppressedRedundancy(rawLiveSignals, suppressedPairKeys);
  if (liveAnalysisEnabled && !placementActive) {
    liveBlockMoves = buildLiveBlockMoves(liveSignals, editor.view.state.doc);
    liveSupportFlags = buildLiveSupportFlags(liveSignals, editor.view.state.doc);
    liveRegisterFlags = buildLiveRegisterFlags(liveSignals, editor.view.state.doc);
    moves = computeEffectiveMoves();
  }
  editor.view.dispatch(editor.view.state.tr.setMeta(liveAnalysisKey, liveSignals));
  if (liveAnalysisEnabled && !placementActive) {
    mountComparisonStrip();
    mountIssues(editor);
    inspector?.update(editor.view);
  }
  const pairs = buildPairedObservations(liveSignals, editor.view.state.doc);
  renderPairedSignalsPanel(pairs, editor);
  updateSuppressedPairsStatus();
  renderSourceCoveragePanel(liveSignals, editor);
  const descriptive = buildDescriptiveObservations(liveSignals, editor.view.state.doc);
  renderDescriptiveSignalsPanel(descriptive, editor);
  const sourcesCount = sourcesAttached ? liveSignals.filter((s) => s.kind === 'source_coverage').length : 0;
  updateDrawerBadges(pairs.length, descriptive.length, sourcesCount);
  renderLeftMarginPills(editor);
  renderParagraphGuidingNotes(editor);
}

/** @param {Array<{ node_id: string, kind: string, level: string, value: unknown, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed' }>} signals */
function applyLiveSignals(signals) {
  if (STATIC || placementActive || !liveAnalysisEnabled) return;
  const editor = state.editor;
  if (!editor || !editor.parsed) return;
  if (!liveAnalysisKey.getState(editor.view.state)) return;
  rawLiveSignals = Array.isArray(signals) ? signals : [];
  refreshVisibleLiveSignals();
  if (liveSignals.length > 0) {
    const kinds = [...new Set(liveSignals.map((s) => s.kind))].sort().join(', ');
    setStatus(`Live analysis: ${liveSignals.length} signal${liveSignals.length === 1 ? '' : 's'} (${kinds})`);
  }
  if (liveAnalysisEnabled && !STATIC && !placementActive && liveDebugPanel) {
    void refreshLiveDebugPanel();
  }
}

/** AP-04: opt-in local settings panel state; stays hidden unless GET /api/settings returns enabled: true (I6). */
/** @type {ReturnType<typeof mountCollapsibleSettingsPanel> | null} */
let localSettingsPanel = null;
/** @type {HTMLElement | null} */
let settingsStatusEl = null;
let settingsSaveToken = 0;
/** Serializes PUT /api/settings so rapid changes never race on disk. */
let settingsWriteChain = Promise.resolve();

/**
 * Apply theme setting to `document.documentElement.dataset.theme` without mutating the editor document (IA-02).
 * On initial load, `system` preserves an explicit `?theme=` URL override if present.
 * @param {string} theme
 * @param {{ fromInit?: boolean }} [opts]
 */
function applySettingsTheme(theme, opts = {}) {
  if (theme === 'light' || theme === 'dark') {
    document.documentElement.dataset.theme = theme;
  } else if (theme === 'system') {
    if (!opts.fromInit || !themeFromSearch(globalThis.location?.search ?? '')) {
      delete document.documentElement.dataset.theme;
    }
  }
}

/**
 * Apply granularity default without mutating the ProseMirror document (IA-02: plugin meta only).
 * @param {string} nextGranularity
 */
function applySettingsGranularity(nextGranularity) {
  if (!GRANULARITIES.includes(nextGranularity)) return;
  granularity = nextGranularity;
  ui.granularity.value = nextGranularity;
  if (state.editor && state.editor.view) {
    setMoveGranularity(nextGranularity)(state.editor.view.state, state.editor.view.dispatch);
  }
}

/** @param {string} message @param {boolean} [isError] */
function setSettingsStatus(message, isError = false) {
  if (!settingsStatusEl) return;
  settingsStatusEl.textContent = message;
  settingsStatusEl.dataset.error = isError ? '1' : '0';
  settingsStatusEl.hidden = message.length === 0;
}

/**
 * Persist updated settings via PUT /api/settings with serialized writes and monotonic token stale-response protection.
 * @param {any} nextSettings
 */
function saveLocalSettings(nextSettings) {
  const reqToken = ++settingsSaveToken;
  setSettingsStatus('Saving settings…', false);
  settingsWriteChain = settingsWriteChain.then(async () => {
    if (reqToken !== settingsSaveToken) return;
    try {
      const res = await pageRequest('/api/settings', {
        method: 'PUT',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(nextSettings),
      });
      if (reqToken !== settingsSaveToken) return;
      if (!res.ok) {
        let reason = `HTTP ${res.status}`;
        try {
          const body = await res.json();
          if (body && typeof body.error === 'string' && body.error) reason = body.error;
        } catch { /* fallback to status */ }
        setSettingsStatus(`Settings not saved: ${reason}`, true);
        return;
      }
      const data = await res.json();
      if (reqToken !== settingsSaveToken) return;
      const saved = data?.settings ?? nextSettings;
      applySettingsTheme(saved.theme);
      applySettingsGranularity(saved.overlay_defaults?.granularity);
      setSettingsStatus('Settings saved', false);
    } catch (err) {
      if (reqToken !== settingsSaveToken) return;
      setSettingsStatus(`Settings not saved: ${err instanceof Error ? err.message : String(err)}`, true);
    }
  });
  return settingsWriteChain;
}

/**
 * AP-04: probe GET /api/settings non-blocking on startup.
 * Stays hidden on 503/disabled/error (I6); mounts collapsed by default when enabled.
 */
async function probeSettingsPanel() {
  if (STATIC) return;
  const host = ui.settingsPanelHost;
  if (!host || localSettingsPanel) return;
  try {
    const res = await pageRequest('/api/settings');
    if (!res.ok) return;
    const data = await res.json();
    if (!data || data.enabled !== true || !data.settings) return;
    applySettingsTheme(data.settings.theme, { fromInit: true });
    applySettingsGranularity(data.settings.overlay_defaults?.granularity);

    const mountTarget = document.createElement('div');
    mountTarget.className = 'settings-panel-mount';
    settingsStatusEl = document.createElement('div');
    settingsStatusEl.className = 'settings-panel-status';
    settingsStatusEl.setAttribute('role', 'status');
    settingsStatusEl.setAttribute('aria-live', 'polite');
    settingsStatusEl.hidden = true;

    localSettingsPanel = mountCollapsibleSettingsPanel(mountTarget, data.settings, {
      document,
      initialOpen: false,
      signalGates: data.signal_gates,
      passedGates: data.passed_gates,
      onChange: (next) => { void saveLocalSettings(next); },
    });
    host.replaceChildren(mountTarget, settingsStatusEl);
    host.hidden = false;
  } catch {
    // Absent endpoint or mock fetch without /api/settings: stay hidden silently.
  }
}

/**
 * AP-03: opt-in per-document genre selector state; stays hidden unless GET /api/genre-selection
 * returns enabled: true (I6). Changing or clearing a genre never mutates the ProseMirror doc (IA-02)
 * and never invents legend colours (I3).
 */
/** @type {ReturnType<typeof mountGenreSelector> | null} */
let localGenreSelector = null;
/** @type {HTMLElement | null} */
let genreSelectorMountEl = null;
/** @type {HTMLElement | null} */
let genreSelectorFeedbackEl = null;
let genreSelectorToken = 0;
let activeGenreReloadToken = 0;
let genreWriteChain = Promise.resolve();

/**
 * D-211 M1b: Reload the active genre from `/api/genre` (with `?genre=<id>` or `?doc=<docKey>`,
 * falling back cleanly to `/api/genre` when a static bundle or mock fetch only handles `/api/genre`),
 * rebuild `#legend-css`, `#legend-panel`, and `#method-texts` (CSS-only, I3), and refresh the
 * IN-05 inspector dropdown without mutating the ProseMirror document (IA-02).
 * @param {{ genreId?: string | null, docKey?: string | null }} [opts]
 * @returns {Promise<boolean>}
 */
async function reloadActiveGenre(opts = {}) {
  const token = ++activeGenreReloadToken;
  const genreId = typeof opts.genreId === 'string' && opts.genreId.trim() ? opts.genreId.trim() : null;
  const docKey = typeof opts.docKey === 'string' && opts.docKey.trim() ? opts.docKey.trim() : null;
  const primaryUrl = genreId
    ? `/api/genre?genre=${encodeURIComponent(genreId)}`
    : (docKey ? `/api/genre?doc=${encodeURIComponent(docKey)}` : '/api/genre');
  let res = await pageRequest(primaryUrl);
  if (token !== activeGenreReloadToken) return false;
  if (!res.ok && primaryUrl !== '/api/genre') {
    res = await pageRequest('/api/genre');
    if (token !== activeGenreReloadToken) return false;
  }
  if (!res.ok) return false;
  const nextGenre = await res.json();
  if (token !== activeGenreReloadToken) return false;
  if (!nextGenre || typeof nextGenre !== 'object' || !Array.isArray(nextGenre.moves)) return false;
  genre = nextGenre;
  renderLegend();
  if (methodTextsEl) {
    const nextMethodTexts = renderMethodTexts(document, genre);
    methodTextsEl.replaceWith(nextMethodTexts);
    methodTextsEl = nextMethodTexts;
  }
  if (inspector && state.editor?.view) {
    inspector.update(state.editor.view);
  }
  return true;
}

/** @param {string} message @param {boolean} [isError] */
function setGenreSelectorFeedback(message, isError = false) {
  if (!genreSelectorFeedbackEl) return;
  genreSelectorFeedbackEl.textContent = message;
  genreSelectorFeedbackEl.dataset.error = isError ? '1' : '0';
  genreSelectorFeedbackEl.hidden = message.length === 0;
}

/**
 * Mount or update the genre selector UI inside `#genre-selector-host`.
 * @param {string} docKey
 * @param {any} catalog
 * @param {any} resolved
 */
function renderMountedGenreSelector(docKey, catalog, resolved) {
  const host = ui.genreSelectorHost;
  if (!host) return;
  const entries = Array.isArray(catalog) ? catalog : catalog?.entries;
  if (!Array.isArray(entries)) return;
  const opts = {
    docKey,
    catalog: entries,
    resolved,
    document,
    onSelect: (/** @type {string} */ genreId) => { void saveDocumentGenre(docKey, genreId); },
    onClear: () => { void clearDocumentGenre(docKey); },
  };
  if (!localGenreSelector || !genreSelectorMountEl || !genreSelectorFeedbackEl) {
    genreSelectorMountEl = document.createElement('div');
    genreSelectorMountEl.className = 'genre-selector-mount';
    genreSelectorFeedbackEl = document.createElement('div');
    genreSelectorFeedbackEl.className = 'genre-selector-feedback';
    genreSelectorFeedbackEl.setAttribute('role', 'status');
    genreSelectorFeedbackEl.setAttribute('aria-live', 'polite');
    genreSelectorFeedbackEl.hidden = true;
    localGenreSelector = mountGenreSelector(genreSelectorMountEl, opts);
    host.replaceChildren(genreSelectorMountEl, genreSelectorFeedbackEl);
  } else {
    localGenreSelector.update(opts);
  }
  host.hidden = false;
}

/**
 * Persist a document's genre selection via PUT /api/genre-selection?doc=<doc> with serialized writes
 * and monotonic token stale-response protection.
 * @param {string} docKey
 * @param {string} genreId
 */
function saveDocumentGenre(docKey, genreId) {
  const reqToken = ++genreSelectorToken;
  setGenreSelectorFeedback('Saving genre…', false);
  genreWriteChain = genreWriteChain.then(async () => {
    if (reqToken !== genreSelectorToken) return;
    try {
      const res = await pageRequest(`/api/genre-selection?doc=${encodeURIComponent(docKey)}`, {
        method: 'PUT',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ genre_id: genreId }),
      });
      if (reqToken !== genreSelectorToken) return;
      if (!res.ok) {
        let reason = `HTTP ${res.status}`;
        try {
          const body = await res.json();
          if (body && typeof body.error === 'string' && body.error) reason = body.error;
        } catch { /* fallback to status */ }
        setGenreSelectorFeedback(`Genre not saved: ${reason}`, true);
        return;
      }
      const data = await res.json();
      if (reqToken !== genreSelectorToken) return;
      if (data?.enabled === true && data.resolved) {
        renderMountedGenreSelector(data.doc_key ?? docKey, data.catalog, data.resolved);
        const savedGenreId = data.resolved?.entry?.genre_id ?? data.selection?.genre_id ?? genreId;
        await reloadActiveGenre({ genreId: savedGenreId, docKey: data.doc_key ?? docKey });
        if (reqToken !== genreSelectorToken) return;
        setGenreSelectorFeedback('Genre saved', false);
      }
    } catch (err) {
      if (reqToken !== genreSelectorToken) return;
      setGenreSelectorFeedback(`Genre not saved: ${err instanceof Error ? err.message : String(err)}`, true);
    }
  });
  return genreWriteChain;
}

/**
 * Clear a document's genre selection via DELETE /api/genre-selection?doc=<doc> with serialized writes
 * and monotonic token stale-response protection.
 * @param {string} docKey
 */
function clearDocumentGenre(docKey) {
  const reqToken = ++genreSelectorToken;
  setGenreSelectorFeedback('Clearing genre…', false);
  genreWriteChain = genreWriteChain.then(async () => {
    if (reqToken !== genreSelectorToken) return;
    try {
      const res = await pageRequest(`/api/genre-selection?doc=${encodeURIComponent(docKey)}`, {
        method: 'DELETE',
      });
      if (reqToken !== genreSelectorToken) return;
      if (!res.ok) {
        let reason = `HTTP ${res.status}`;
        try {
          const body = await res.json();
          if (body && typeof body.error === 'string' && body.error) reason = body.error;
        } catch { /* fallback to status */ }
        setGenreSelectorFeedback(`Genre not cleared: ${reason}`, true);
        return;
      }
      const data = await res.json();
      if (reqToken !== genreSelectorToken) return;
      if (data?.enabled === true && data.resolved) {
        renderMountedGenreSelector(data.doc_key ?? docKey, data.catalog, data.resolved);
        await reloadActiveGenre({ docKey: data.doc_key ?? docKey });
        if (reqToken !== genreSelectorToken) return;
        setGenreSelectorFeedback('Genre cleared', false);
      }
    } catch (err) {
      if (reqToken !== genreSelectorToken) return;
      setGenreSelectorFeedback(`Genre not cleared: ${err instanceof Error ? err.message : String(err)}`, true);
    }
  });
  return genreWriteChain;
}

/**
 * AP-03: non-blocking probe of GET /api/genre-selection?doc=<docKey> on startup and document switch.
 * Stays hidden on 503/disabled/error (I6).
 * @param {string} docKey
 */
async function probeGenreSelector(docKey) {
  if (STATIC) return;
  const host = ui.genreSelectorHost;
  if (!host || !docKey) return;
  const reqToken = ++genreSelectorToken;
  try {
    const res = await pageRequest(`/api/genre-selection?doc=${encodeURIComponent(docKey)}`);
    if (reqToken !== genreSelectorToken) return;
    if (!res.ok) {
      if (res.status === 503 || res.status === 404) {
        localGenreSelector?.destroy();
        localGenreSelector = null;
        genreSelectorMountEl = null;
        genreSelectorFeedbackEl = null;
        host.replaceChildren();
        host.hidden = true;
      } else {
        setGenreSelectorFeedback(`Genre status unavailable: HTTP ${res.status}`, true);
      }
      return;
    }
    const data = await res.json();
    if (reqToken !== genreSelectorToken) return;
    if (!data || data.enabled !== true || !data.resolved) {
      host.hidden = true;
      return;
    }
    renderMountedGenreSelector(data.doc_key ?? docKey, data.catalog, data.resolved);
    setGenreSelectorFeedback('', false);
    const resolvedGenreId = (
      typeof data.resolved?.entry?.genre_id === 'string' && data.resolved.entry.genre_id.trim()
        ? data.resolved.entry.genre_id.trim()
        : (typeof data.resolved?.selection?.genre_id === 'string' && data.resolved.selection.genre_id.trim()
          ? data.resolved.selection.genre_id.trim()
          : (typeof data.selection?.genre_id === 'string' && data.selection.genre_id.trim()
            ? data.selection.genre_id.trim()
            : null))
    );
    const entries = Array.isArray(data.catalog) ? data.catalog : data.catalog?.entries;
    const catalogDefaultId = Array.isArray(entries) && entries.length > 0
      ? (entries.find((/** @type {any} */ e) => e?.genre_id === 'd161-academic')?.genre_id ?? entries[0]?.genre_id ?? null)
      : null;
    if (resolvedGenreId && resolvedGenreId !== genre?.genre) {
      await reloadActiveGenre({ genreId: resolvedGenreId, docKey: data.doc_key ?? docKey });
    } else if (!resolvedGenreId && catalogDefaultId && catalogDefaultId !== genre?.genre) {
      await reloadActiveGenre({ docKey: data.doc_key ?? docKey });
    }
  } catch {
    // Absent endpoint or mock fetch without /api/genre-selection: stay hidden silently.
  }
}

/** LY-04: bounded provisional-to-confirmed confirmation poll interval from `?confirmPollMs=<ms>` (integer in [0, 60000]; 0 disables); default 1500 ms. */
function confirmPollIntervalMs() {
  const v = new URLSearchParams(globalThis.location?.search ?? '').get('confirmPollMs');
  if (v === null || v.trim() === '') return 1500;
  const n = Number(v);
  return Number.isInteger(n) && n >= 0 && n <= 60000 ? n : 1500;
}

/** D-211 M1b: concise, non-directive human labels for live-analysis signal flags (I8/D-197). */
const ACTIVE_FLAG_LABELS = Object.freeze({
  provisional_moves: 'provisional moves',
  marks: 'marks',
  contextual_density: 'contextual density',
  section_pacing: 'section pacing',
  cross_section_consistency: 'cross-section consistency',
  source_coverage: 'source coverage',
  nli: 'NLI',
  async_nli: 'async NLI',
});

/**
 * Format a signal flag token into a concise non-directive label.
 * @param {string} flag
 * @returns {string}
 */
function formatActiveFlagLabel(flag) {
  const key = String(flag ?? '').trim();
  if (!key) return '';
  if (Object.prototype.hasOwnProperty.call(ACTIVE_FLAG_LABELS, key)) {
    return ACTIVE_FLAG_LABELS[/** @type {keyof typeof ACTIVE_FLAG_LABELS} */ (key)];
  }
  return key.replace(/_/g, ' ');
}

/**
 * D-211 M1b: update the quiet, CSS-only active-flags notice (I3, I8, D-197).
 * Stays hidden when live analysis is disabled, in static/placement mode, or when active_flags is absent/null.
 * @param {{ enabled?: boolean, active_flags?: unknown } | null | undefined} data
 */
function updateAnalysisFlagsNotice(data) {
  const el = ui.analysisFlagsNotice;
  if (!el) return;
  if (STATIC || placementActive || !data || data.enabled !== true || !Array.isArray(data.active_flags)) {
    el.hidden = true;
    el.className = 'analysis-flags-notice';
    el.textContent = '';
    return;
  }
  const labels = data.active_flags
    .map((f) => formatActiveFlagLabel(String(f)))
    .filter(Boolean);
  if (labels.length === 0) {
    el.className = 'analysis-flags-notice is-empty';
    el.textContent = 'Live analysis connected — no signal overlays enabled (launch with --preset stage1-live or opt-in flags to show overlays).';
    el.hidden = false;
    return;
  }
  el.className = 'analysis-flags-notice is-active';
  el.textContent = `Live analysis active: ${labels.join(', ')}.`;
  el.hidden = false;
}

/** LY-01 / LY-04: probe /api/analysis/status silently on startup so existing demos/tests stay unchanged when absent or disabled. */
async function probeLiveAnalysis() {
  if (STATIC || placementActive) {
    updateAnalysisFlagsNotice(null);
    return;
  }
  try {
    const res = await pageRequest('/api/analysis/status');
    if (!res.ok) {
      updateAnalysisFlagsNotice(null);
      return;
    }
    const data = await res.json();
    if (data && data.enabled === true && !STATIC && !placementActive) {
      liveAnalysisEnabled = true;
      sourcesAttached = Boolean(data.sources_attached === true);
      if (ui.sourcesDrawerBtn) {
        ui.sourcesDrawerBtn.hidden = !sourcesAttached;
      }
      if (!sourcesAttached && ui.sourcesDrawer) {
        ui.sourcesDrawer.hidden = true;
      }
      if (ui.exportContextBtn) {
        ui.exportContextBtn.hidden = false;
      }
      liveAnalysisClient = createLiveAnalysisClient({
        fetchImpl: (url, init) => {
          if (ui.root && !ui.root.isConnected) {
            return Promise.reject(Object.assign(new Error('detached'), { name: 'AbortError' }));
          }
          return pageRequest(url, init);
        },
        confirmPollIntervalMs: confirmPollIntervalMs(),
        confirmPollMaxAttempts: 8,
        getGranularity: () => granularity,
        onSignals: (signals) => applyLiveSignals(signals),
        onError: (err) => setStatus(`Live analysis error: ${err.message}`, true),
      });
      updateAnalysisFlagsNotice(data);
      if (sourcesAttached && state.editor) {
        renderSourceCoveragePanel(liveSignals, state.editor);
      }
    } else {
      sourcesAttached = false;
      if (ui.sourcesDrawerBtn) ui.sourcesDrawerBtn.hidden = true;
      if (ui.sourcesDrawer) ui.sourcesDrawer.hidden = true;
      if (ui.exportContextBtn) ui.exportContextBtn.hidden = true;
      updateAnalysisFlagsNotice(null);
    }
  } catch {
    // Absent endpoint or mock fetch without /api/analysis/status: stay disabled silently.
    updateAnalysisFlagsNotice(null);
  }
}

/** UX-01/02/03 + D211-M4b: opt-in proposal flow state (I6 default-OFF until G-02 passes; never active in STATIC or placement mode). */
let proposalsEnabled = false;
let proposalsStreaming = false;
let proposalRequestToken = 0;
/** @type {HTMLElement | null} */
let activeProposalPanel = null;
/** @type {HTMLElement | null} */
let proposalMount = null;
/** @type {AbortController | null} */
let activeProposalAbortController = null;
/** @type {(() => void) | null} */
let activeProposalStreamCleanup = null;

/** UX-01/02/03 + GE-05: dismiss any active proposal panel/preview and abort in-flight proposal requests. */
function dismissActiveProposal() {
  proposalRequestToken += 1;
  if (activeProposalAbortController) {
    try { activeProposalAbortController.abort(); } catch { /* already aborted */ }
    activeProposalAbortController = null;
  }
  if (activeProposalStreamCleanup) {
    try { activeProposalStreamCleanup(); } catch { /* detached */ }
    activeProposalStreamCleanup = null;
  }
  if (activeProposalPanel) {
    activeProposalPanel.remove();
    activeProposalPanel = null;
  }
  if (proposalMount) {
    proposalMount.replaceChildren();
    proposalMount.hidden = true;
  }
}

/** Ensure the calm Mod+Shift+P proposal modal backdrop mounts outside ui.root with 0 px paper reflow. */
function ensureProposalMount() {
  if (proposalMount && proposalMount.isConnected) return proposalMount;
  proposalMount = document.createElement('div');
  proposalMount.className = 'proposal-mount';
  proposalMount.setAttribute('role', 'dialog');
  proposalMount.setAttribute('aria-modal', 'true');
  proposalMount.setAttribute('aria-label', 'Rewrite proposal');
  proposalMount.hidden = true;
  proposalMount.addEventListener('click', (event) => {
    if (event.target !== proposalMount) return;
    const rejectBtn = /** @type {HTMLButtonElement | null} */ (
      activeProposalPanel?.querySelector('button[data-action="reject"]') ?? null
    );
    if (rejectBtn) {
      rejectBtn.click();
    } else {
      dismissActiveProposal();
      setStatus('Proposal cancelled');
    }
  });
  ui.root.before(proposalMount);
  return proposalMount;
}

/**
 * I6: probe GET /api/proposals/status on startup. Proposals stay OFF unless the server explicitly
 * advertises enabled: true (even if ?proposals=1 is present in the URL) and the page is live (not STATIC/placement).
 */
async function probeProposals() {
  if (STATIC || placementActive) {
    proposalsEnabled = false;
    proposalsStreaming = false;
    return;
  }
  try {
    const res = await pageRequest('/api/proposals/status');
    if (!res.ok) {
      proposalsEnabled = false;
      proposalsStreaming = false;
      return;
    }
    const data = await res.json();
    if (data && data.enabled === true && !STATIC && !placementActive) {
      const q = new URLSearchParams(globalThis.location?.search ?? '').get('proposals');
      proposalsEnabled = q !== '0';
      proposalsStreaming = proposalsEnabled && data.streaming === true;
      return;
    }
    proposalsEnabled = false;
    proposalsStreaming = false;
  } catch {
    proposalsEnabled = false;
    proposalsStreaming = false;
  }
}

/**
 * D211-M4b: extract up to 3 adjacent non-empty paragraphs before and after the selected block
 * within the same section (stopping at heading boundaries), plus the selected block's node id.
 * @param {import('prosemirror-state').EditorState} editorState
 * @param {number} from
 * @param {number} to
 * @returns {{ nodeId: string, neighboursBefore: string[], neighboursAfter: string[] }}
 */
function extractProposalNeighbours(editorState, from, to) {
  const doc = editorState?.doc;
  if (!doc) return { nodeId: '', neighboursBefore: [], neighboursAfter: [] };
  /** @type {Array<{ node: any, start: number, end: number }>} */
  const blocks = [];
  doc.forEach((child, offset) => {
    blocks.push({ node: child, start: offset, end: offset + child.nodeSize });
  });
  let startIdx = -1;
  let endIdx = -1;
  for (let i = 0; i < blocks.length; i += 1) {
    const b = blocks[i];
    if (startIdx === -1 && from >= b.start && from <= b.end) startIdx = i;
    if (to >= b.start && to <= b.end) endIdx = i;
  }
  if (startIdx === -1) return { nodeId: '', neighboursBefore: [], neighboursAfter: [] };
  if (endIdx < startIdx) endIdx = startIdx;

  const nodeId = typeof blocks[startIdx].node?.attrs?.id === 'string' ? blocks[startIdx].node.attrs.id : '';
  const MAX_NEIGHBOURS = 3;
  const MAX_CHARS = 2000;

  /** @type {string[]} */
  const beforeRev = [];
  for (let i = startIdx - 1; i >= 0 && beforeRev.length < MAX_NEIGHBOURS; i -= 1) {
    const n = blocks[i].node;
    if (n.type?.name === 'heading') break;
    const txt = String(n.textContent ?? '').trim();
    if (txt) beforeRev.push(txt.slice(0, MAX_CHARS));
  }
  const neighboursBefore = beforeRev.reverse();

  /** @type {string[]} */
  const neighboursAfter = [];
  for (let i = endIdx + 1; i < blocks.length && neighboursAfter.length < MAX_NEIGHBOURS; i += 1) {
    const n = blocks[i].node;
    if (n.type?.name === 'heading') break;
    const txt = String(n.textContent ?? '').trim();
    if (txt) neighboursAfter.push(txt.slice(0, MAX_CHARS));
  }
  return { nodeId, neighboursBefore, neighboursAfter };
}

/**
 * D211-M4b / I8: recursively strip any forbidden aggregate/score keys from a plain value.
 * @param {unknown} value
 * @returns {unknown}
 */
function stripForbiddenSignalKeys(value) {
  if (value === null || value === undefined) return value;
  if (typeof value !== 'object') return value;
  if (Array.isArray(value)) return value.map(stripForbiddenSignalKeys);
  /** @type {Record<string, unknown>} */
  const out = {};
  for (const [k, v] of Object.entries(value)) {
    if (FORBIDDEN_PANEL_KEY_RE.test(k)) continue;
    out[k] = stripForbiddenSignalKeys(v);
  }
  return out;
}

/**
 * D211-M4b / I8: build a bounded, I8-clean `signals_context` object from active live signals
 * for the selected block (returns undefined when live analysis is inactive or no signals match).
 * @param {string} nodeId
 * @returns {Record<string, unknown> | undefined}
 */
function buildProposalSignalsContext(nodeId) {
  if (!liveAnalysisEnabled || !nodeId || !Array.isArray(liveSignals) || liveSignals.length === 0) {
    return undefined;
  }
  /** @type {Array<Record<string, unknown>>} */
  const matched = [];
  const baseNodeId = stripSentenceSuffix(nodeId);
  for (const sig of liveSignals) {
    if (!sig || !baseNodeId || stripSentenceSuffix(sig.node_id) !== baseNodeId) continue;
    matched.push(/** @type {Record<string, unknown>} */ (stripForbiddenSignalKeys({
      kind: sig.kind,
      value: sig.value ?? null,
      ...(typeof sig.confidence === 'string' ? { confidence: sig.confidence } : {}),
      ...(sig.evidence !== undefined ? { evidence: sig.evidence } : {}),
    })));
    if (matched.length >= 12) break;
  }
  if (matched.length === 0) return undefined;
  const ctx = { signals: matched };
  try {
    if (JSON.stringify(ctx).length > 16384) return { signals: matched.slice(0, 4) };
  } catch {
    return undefined;
  }
  return ctx;
}

/**
 * D211-M4b / GE-05 / I3 / I5 / I8 / D-197: mount a non-mutating, CSS-only streaming preview box
 * inside `ensureProposalMount()` with a Cancel button (`[data-proposal-cancel]`) and Escape shortcut.
 * @param {() => void} onCancel
 */
function mountStreamingProposalPreview(onCancel) {
  const mount = ensureProposalMount();
  const box = document.createElement('div');
  box.className = 'proposal proposal-streaming';
  box.setAttribute('role', 'status');
  box.setAttribute('aria-live', 'polite');

  const header = document.createElement('div');
  header.className = 'proposal-stream-header';

  const statusEl = document.createElement('span');
  statusEl.className = 'proposal-stream-status';
  statusEl.textContent = 'Drafting rewrite…';

  const cancelBtn = document.createElement('button');
  cancelBtn.type = 'button';
  cancelBtn.className = 'proposal-cancel-btn';
  cancelBtn.setAttribute('data-proposal-cancel', '');
  cancelBtn.textContent = 'Cancel';
  cancelBtn.addEventListener('click', () => onCancel());

  header.append(statusEl, cancelBtn);

  const previewEl = document.createElement('div');
  previewEl.className = 'proposal-stream-preview';
  previewEl.textContent = 'Waiting for local model…';

  box.append(header, previewEl);
  mount.replaceChildren(box);
  mount.hidden = false;

  /** @param {KeyboardEvent} ev */
  const onKeyDown = (ev) => {
    if (ev.key === 'Escape') {
      ev.preventDefault();
      ev.stopPropagation();
      onCancel();
    }
  };
  window.addEventListener('keydown', onKeyDown, true);

  const cleanup = () => {
    window.removeEventListener('keydown', onKeyDown, true);
  };
  activeProposalStreamCleanup = cleanup;
  return { box, statusEl, previewEl, cleanup };
}

/**
 * D211-M4b: parse one SSE event block into `{ event, data }`.
 * @param {string} block
 * @returns {{ event: string, data: any } | null}
 */
function parseSseEventBlock(block) {
  const trimmed = block.trim();
  if (!trimmed) return null;
  let event = 'message';
  /** @type {string[]} */
  const dataLines = [];
  for (const line of trimmed.split(/\r?\n/)) {
    if (line.startsWith(':')) continue;
    if (line.startsWith('event:')) event = line.slice('event:'.length).trim();
    else if (line.startsWith('data:')) dataLines.push(line.slice('data:'.length).trim());
  }
  if (dataLines.length === 0) return null;
  try {
    return { event, data: JSON.parse(dataLines.join('\n')) };
  } catch {
    return null;
  }
}

/**
 * D211-M4b: incrementally consume an SSE `Response` (supporting `res.body.getReader()` and
 * `res.text()` fallback for jsdom mocks).
 * @param {Response} res
 * @param {{
 *   onToken: (tok: { candidate_index: number, delta: string }) => void,
 *   onResult: (payload: any) => void,
 *   onError: (msg: string) => void,
 * }} callbacks
 */
async function consumeProposalSseResponse(res, callbacks) {
  /** @param {string} rawBlock */
  const dispatchBlock = (rawBlock) => {
    const parsed = parseSseEventBlock(rawBlock);
    if (!parsed) return;
    if (parsed.event === 'token' && parsed.data && typeof parsed.data.delta === 'string') {
      const idx = Number.isInteger(parsed.data.candidate_index) ? parsed.data.candidate_index : 0;
      callbacks.onToken({ candidate_index: idx, delta: parsed.data.delta });
    } else if (parsed.event === 'result') {
      callbacks.onResult(parsed.data);
    } else if (parsed.event === 'error') {
      const msg = typeof parsed.data?.error === 'string' && parsed.data.error.trim()
        ? parsed.data.error.trim()
        : 'Proposal stream failed';
      callbacks.onError(msg);
    }
  };

  if (res.body && typeof res.body.getReader === 'function') {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split(/\r?\n\r?\n/);
        buffer = parts.pop() ?? '';
        for (const part of parts) dispatchBlock(part);
      }
      buffer += decoder.decode();
      if (buffer.trim()) {
        for (const part of buffer.split(/\r?\n\r?\n/)) dispatchBlock(part);
      }
    } finally {
      try { reader.releaseLock(); } catch { /* closed */ }
    }
    return;
  }

  const fullText = await res.text();
  for (const part of fullText.split(/\r?\n\r?\n/)) {
    dispatchBlock(part);
  }
}

/**
 * EL-01 / VF-07 / I8: extract a per-axis panel_values map from VF-07 panel.axes.
 * Never emits aggregate/combined quality score keys.
 * @param {import('../src/proposal.js').VerificationPanelData | null | undefined} panel
 * @returns {Record<string, unknown>}
 */
function extractProposalPanelValues(panel) {
  /** @type {Record<string, unknown>} */
  const out = {};
  if (!panel || !Array.isArray(panel.axes)) return out;
  for (const entry of panel.axes) {
    if (!entry || typeof entry !== 'object') continue;
    const axis = typeof entry.axis === 'string' ? entry.axis.trim() : '';
    if (!axis || FORBIDDEN_PANEL_KEY_RE.test(axis)) continue;
    out[axis] = {
      status: typeof entry.status === 'string' ? entry.status : 'not_available',
      value: entry.value ?? null,
      confidence: typeof entry.confidence === 'string' ? entry.confidence : null,
    };
  }
  return out;
}

/**
 * VF-08/VF-09: validate optional multi-candidate entries from POST /api/proposals.
 * @param {unknown} raw
 * @returns {import('../src/proposal.js').ProposalCandidate[] | null}
 */
function normalizeProposalCandidates(raw) {
  if (!Array.isArray(raw) || raw.length === 0) return null;
  /** @type {import('../src/proposal.js').ProposalCandidate[]} */
  const out = [];
  for (let i = 0; i < raw.length; i += 1) {
    const item = raw[i];
    if (!item || typeof item !== 'object') continue;
    const rec = /** @type {Record<string, any>} */ (item);
    if (typeof rec.text !== 'string' || !Array.isArray(rec.ops)) continue;
    const rawReason = typeof rec.filterReason === 'string'
      ? rec.filterReason
      : (typeof rec.filter_reason === 'string'
        ? rec.filter_reason
        : (typeof rec.reason === 'string' ? rec.reason : null));
    out.push({
      text: rec.text,
      ops: rec.ops,
      panel: rec.panel && Array.isArray(rec.panel.axes) ? rec.panel : null,
      hidden: Boolean(rec.hidden),
      filterReason: rawReason && rawReason.trim() ? rawReason.trim() : null,
      index: Number.isInteger(rec.index) ? rec.index : i,
    });
  }
  return out.length > 0 ? out : null;
}

/**
 * UX-02 / EL-02 / I7 / UX-05: handle proposal accept / edit / reject without blocking or mutating the doc.
 * @param {import('../src/proposal.js').ProposalAction} action
 * @param {NonNullable<typeof state.editor>} editor
 * @param {string} generationRunId
 * @param {import('../src/proposal.js').VerificationPanelData | null | undefined} fallbackPanel
 * @param {number} sessionToken
 */
function handleProposalAction(action, editor, generationRunId, fallbackPanel, sessionToken, proposalId = generationRunId) {
  activeProposalPanel = null;
  if (proposalMount) {
    proposalMount.replaceChildren();
    proposalMount.hidden = true;
  }
  try { editor.view.focus(); } catch { /* jsdom */ }
  const label = action.action === 'accept'
    ? 'Proposal accepted'
    : (action.action === 'edit' ? 'Proposal edited and accepted' : 'Proposal rejected');
  setStatus(label);
  const panelValues = extractProposalPanelValues(action.panel !== undefined ? action.panel : fallbackPanel);
  const provenanceValues = {
    ...panelValues,
    proposal_id: proposalId || generationRunId,
    outcome: action.action,
  };
  if (!STATIC && !placementActive && !editor.view?.isDestroyed) {
    let nodeId = '';
    try {
      const doc = editor.view.state.doc;
      const safePos = Math.max(0, Math.min(action.from, doc.content.size));
      const $pos = doc.resolve(safePos);
      for (let d = $pos.depth; d >= 1; d -= 1) {
        const id = $pos.node(d)?.attrs?.id;
        if (typeof id === 'string' && id.length > 0) {
          nodeId = id;
          break;
        }
      }
    } catch { /* fallback to unknown context */ }
    if ((action.action === 'accept' || action.action === 'edit') && nodeId) {
      proposalContextByNode.set(nodeId, {
        original_text: action.original,
        candidate: action.candidate,
        panel_values: { ...provenanceValues },
      });
    }
    if (editLogEnabled !== 'disabled') {
      const ctx = editLogContextFor(nodeId, editor.view.state);
      handleEditLogEntry({
        genre: ctx.genre,
        section_type: ctx.section_type,
        move: ctx.move,
        original_text: action.original,
        candidate: action.candidate,
        final_text: action.final ?? action.original,
        action: action.action,
        panel_values: provenanceValues,
        generation_run_id: generationRunId,
        timestamp: new Date().toISOString(),
      }, editor, sessionToken);
    }
  }
}

/**
 * UX-01/02/03 + D211-M4b: request a word-diff proposal for an explicit non-empty selection (Mod-Shift-P).
 * Supports incremental SSE streaming with immediate Cancel (GE-05), falls back cleanly to POST /api/proposals,
 * guards against stale/overlapping responses with a monotonic request token, and never mutates the doc on open (I5).
 * @param {{ from: number, to: number, text: string }} req
 * @param {NonNullable<typeof state.editor>} editor
 * @param {number} docLoadToken
 */
async function handleProposalRequest(req, editor, docLoadToken) {
  if (!proposalsEnabled || STATIC || placementActive) return;
  if (state.editor !== editor || docLoadToken !== loadToken || editor.view?.isDestroyed) return;
  if (editor.readOnly || editor.isSourceView()) return;
  if (!req || typeof req.text !== 'string' || !req.text.trim()) return;
  if (!Number.isInteger(req.from) || !Number.isInteger(req.to) || req.from < 0 || req.to <= req.from) return;

  dismissActiveProposal();
  const reqToken = ++proposalRequestToken;
  const controller = new AbortController();
  activeProposalAbortController = controller;

  const isStale = () => (
    reqToken !== proposalRequestToken
    || docLoadToken !== loadToken
    || state.editor !== editor
    || editor.view?.isDestroyed
    || editor.isSourceView()
    || !proposalsEnabled
    || STATIC
    || placementActive
  );

  const { nodeId, neighboursBefore, neighboursAfter } = extractProposalNeighbours(editor.view.state, req.from, req.to);
  const elCtx = editLogContextFor(nodeId, editor.view.state);
  const signalsContext = buildProposalSignalsContext(nodeId);

  /** @type {Record<string, unknown>} */
  const basePayload = {
    from: req.from,
    to: req.to,
    text: req.text,
    sample: state.sample,
    ...(elCtx.section_type && elCtx.section_type !== 'unknown' ? { section_type: elCtx.section_type } : {}),
    ...(elCtx.move && elCtx.move !== 'unknown' ? { move: elCtx.move } : {}),
    ...(neighboursBefore.length > 0 ? { neighbours_before: neighboursBefore } : {}),
    ...(neighboursAfter.length > 0 ? { neighbours_after: neighboursAfter } : {}),
    ...(signalsContext ? { signals_context: signalsContext } : {}),
  };

  setStatus('Requesting proposal…');
  try {
    let data = null;

    if (proposalsStreaming) {
      const preview = mountStreamingProposalPreview(() => {
        dismissActiveProposal();
        setStatus('Proposal cancelled');
        try { editor.view.focus(); } catch { /* jsdom */ }
      });
      const streamPayload = {
        ...basePayload,
        prompt_format: 'structured_text',
        prefer_support_preserved: true,
        dedup_cutoff: 0.990,
      };
      const streamRes = await pageRequest('/api/proposals/stream', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(streamPayload),
        signal: controller.signal,
      });
      if (isStale()) return;

      if (streamRes.status === 404) {
        if (activeProposalStreamCleanup) {
          activeProposalStreamCleanup();
          activeProposalStreamCleanup = null;
        }
        if (proposalMount) {
          proposalMount.replaceChildren();
          proposalMount.hidden = true;
        }
        const fallbackRes = await pageRequest('/api/proposals', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify(basePayload),
          signal: controller.signal,
        });
        if (isStale()) return;
        if (!fallbackRes.ok) {
          setStatus(`Proposal request failed: HTTP ${fallbackRes.status}`, true);
          return;
        }
        data = await fallbackRes.json();
      } else if (!streamRes.ok) {
        dismissActiveProposal();
        setStatus(`Proposal request failed: HTTP ${streamRes.status}`, true);
        return;
      } else {
        let receivedFirstToken = false;
        let streamedText = '';
        let streamError = null;
        await consumeProposalSseResponse(streamRes, {
          onToken: ({ candidate_index: idx, delta }) => {
            if (isStale()) return;
            if (idx === 0) {
              if (!receivedFirstToken) {
                receivedFirstToken = true;
                streamedText = '';
              }
              streamedText += delta;
              preview.previewEl.textContent = streamedText;
            } else {
              preview.statusEl.textContent = `Drafting option ${idx + 1}…`;
            }
          },
          onResult: (payload) => {
            data = payload;
          },
          onError: (msg) => {
            streamError = msg;
          },
        });
        if (isStale()) return;
        if (activeProposalStreamCleanup) {
          activeProposalStreamCleanup();
          activeProposalStreamCleanup = null;
        }
        if (streamError) {
          dismissActiveProposal();
          setStatus(`Proposal request failed: ${streamError}`, true);
          return;
        }
      }
    } else {
      const res = await pageRequest('/api/proposals', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(basePayload),
        signal: controller.signal,
      });
      if (isStale()) return;
      if (!res.ok) {
        setStatus(`Proposal request failed: HTTP ${res.status}`, true);
        return;
      }
      data = await res.json();
    }

    if (isStale()) return;
    if (activeProposalAbortController === controller) {
      activeProposalAbortController = null;
    }
    const candidates = normalizeProposalCandidates(data?.candidates);
    const hasPrimaryCandidate = Boolean(data && typeof data.candidate === 'string' && Array.isArray(data.ops));
    if (!data || (!hasPrimaryCandidate && !candidates)) {
      dismissActiveProposal();
      setStatus('Proposal response was invalid', true);
      return;
    }
    if (req.to > editor.view.state.doc.content.size) {
      dismissActiveProposal();
      setStatus('Proposal range is no longer valid in the document', true);
      return;
    }
    const sessionToken = editLogSessionToken;
    const generationRunId = typeof data.generation_run_id === 'string' && data.generation_run_id.trim()
      ? data.generation_run_id.trim()
      : 'proposal-local';
    const proposalId = typeof data.proposal_id === 'string' && data.proposal_id.trim()
      ? data.proposal_id.trim()
      : generationRunId;
    const rawHiddenCount = Number.isInteger(data.hidden_count) && data.hidden_count > 0
      ? data.hidden_count
      : (Number.isInteger(data.hiddenCount) && data.hiddenCount > 0 ? data.hiddenCount : undefined);
    const rawOrderingNote = typeof data.ordering_note === 'string' && data.ordering_note.trim()
      ? data.ordering_note.trim()
      : (typeof data.orderingNote === 'string' && data.orderingNote.trim() ? data.orderingNote.trim() : undefined);
    const primaryText = hasPrimaryCandidate ? data.candidate : (candidates?.[0]?.text ?? '');
    const primaryOps = hasPrimaryCandidate ? data.ops : (candidates?.[0]?.ops ?? []);
    const fallbackPanel = data.panel && Array.isArray(data.panel.axes) ? data.panel : null;
    const panel = showProposal(
      editor,
      {
        from: req.from,
        to: req.to,
        original: typeof data.original === 'string' ? data.original : req.text,
        text: primaryText,
        ops: primaryOps,
        generationRunId,
        ...(fallbackPanel ? { panel: fallbackPanel } : {}),
        ...(candidates ? { candidates } : {}),
        ...(rawHiddenCount !== undefined ? { hiddenCount: rawHiddenCount } : {}),
        ...(rawOrderingNote !== undefined ? { orderingNote: rawOrderingNote } : {}),
      },
      {
        doc: document,
        onAction: (action) => handleProposalAction(action, editor, generationRunId, fallbackPanel, sessionToken, proposalId),
      },
    );
    const modalHead = document.createElement('div');
    modalHead.className = 'proposal-modal-head';
    const modalTitle = document.createElement('strong');
    modalTitle.className = 'proposal-modal-title';
    modalTitle.textContent = 'Original → Proposed Rewrite';
    const modalSubtitle = document.createElement('span');
    modalSubtitle.className = 'proposal-modal-subtitle';
    modalSubtitle.textContent = 'Selected passage only · Escape to cancel';
    modalHead.append(modalTitle, modalSubtitle);
    panel.prepend(modalHead);
    const mount = ensureProposalMount();
    mount.replaceChildren(panel);
    mount.hidden = false;
    activeProposalPanel = panel;
    setStatus('Proposal ready (Escape to reject, Ctrl+Enter to accept)');
    try { /** @type {HTMLElement | null} */ (panel.querySelector('textarea'))?.focus(); } catch { /* jsdom */ }
  } catch (err) {
    if (activeProposalAbortController === controller) {
      activeProposalAbortController = null;
    }
    const isAbort = Boolean(err && typeof err === 'object' && /** @type {any} */ (err).name === 'AbortError');
    if (isAbort || isStale()) return;
    dismissActiveProposal();
    setStatus(`Proposal request failed: ${err instanceof Error ? err.message : String(err)}`, true);
  }
}

/** @param {string} name */
async function load(name) {
  const token = ++loadToken;
  dismissActiveProposal();
  liveAnalysisClient?.cancel();
  rawLiveSignals = [];
  liveSignals = [];
  liveBlockMoves = [];
  liveSupportFlags = [];
  liveRegisterFlags = [];
  suppressedPairKeys = new Set();
  suppressionLoadToken += 1;
  placementActive = false;
  externalChangeState = null;
  externalChangeCheckToken += 1;
  resetEditLogSession();
  syncDocumentIoBar();
  resetSelectionHookPanel();
  renderPairedSignalsPanel([], null);
  updateSuppressedPairsStatus();
  renderDescriptiveSignalsPanel([], null);
  // ED-05: the old document's pending edit goes to the old file (or nowhere), never the new one.
  const closing = autosave;
  autosave = null;
  if (closing) await closing.close();
  if (saving) await saving; // never read the text and the sidecar between a save's two writes
  dropChoices(); // AP-12: after the flush above (held, no PUT); the choices belong to the old document
  if (token !== loadToken) return;
  setStatus(`Loading ${name}…`);
  const sampleRes = await pageRequest(`/api/sample/${encodeURIComponent(name)}`);
  if (!sampleRes.ok) throw new Error(`cannot load ${name}: HTTP ${sampleRes.status}`);
  const markdown = await sampleRes.text();
  const version = sampleRes.headers.get('etag');
  const sampleSha256 = extractSampleSha256(sampleRes, null);
  const idFile = await fetchSidecar(name);
  /** @type {import('docmodel').SidecarProvenance[]} */
  let initialProvenance = [];
  if (idFile.text !== null) {
    try {
      const parsedSidecar = parseSidecar(idFile.text);
      if (Array.isArray(parsedSidecar.provenance)) initialProvenance = parsedSidecar.provenance;
    } catch { /* createEditor surfaces malformed sidecar warnings */ }
  }
  let sidecar = [];
  const movesRes = await pageRequest(`/api/moves/${encodeURIComponent(name)}`);
  if (movesRes.ok) sidecar = await movesRes.json();
  else if (movesRes.status !== 404) throw new Error(`cannot load labels for ${name}: HTTP ${movesRes.status}`);
  let flags = [];
  const supportRes = await pageRequest(`/api/support/${encodeURIComponent(name)}`);
  if (supportRes.ok) flags = await supportRes.json();
  // IN-05: expert corrections for this sample (GET returns [] when none are stored).
  const corrRes = await pageRequest(`/api/corrections/${encodeURIComponent(name)}`);
  const corr = corrRes.ok ? await corrRes.json() : [];
  let regFlags = [];
  const registerRes = await pageRequest(`/api/register/${encodeURIComponent(name)}`);
  if (registerRes.ok) regFlags = await registerRes.json();
  // CO-14 (D-015): inferred sections (only with --report --sections); shown as provisional markers.
  let inferred = null;
  const sectionsRes = await pageRequest(`/api/sections/${encodeURIComponent(name)}`);
  if (sectionsRes.ok) inferred = await sectionsRes.json();
  // DE-07 (D-050): stored placement suggestions (only with --report --placement), machine suggestions.
  let placement = null;
  let placementProblem = null;
  // The server answers 409 when the sidecar's report_sha256 is not the served report's: nothing is drawn.
  let placementMismatch = false;
  const placementRes = await pageRequest(`/api/placement/${encodeURIComponent(name)}`);
  if (placementRes.ok) {
    try { placement = checkPlacement(await placementRes.json()); } catch (err) {
      if (/** @type {any} */ (err)?.code === 'PLACEMENT_MISMATCH') placementMismatch = true;
      else placementProblem = err instanceof Error ? err.message : String(err);
    }
  } else if (placementRes.status === 409) placementMismatch = true;
  else if (placementRes.status !== 404) placementProblem = `HTTP ${placementRes.status}`;
  // DE-12: zones and epistemic scores beside the placement suggestions (static page only).
  let characterisation = null;
  let characterisationProblem = null;
  if (placement && STATIC) {
    const charRes = await pageRequest(`/api/characterisation/${encodeURIComponent(name)}`);
    if (charRes.ok) {
      try {
        characterisation = checkCharacterisation(await charRes.json());
        if (characterisation.report_sha256 !== placement.report_sha256) { characterisation = null; characterisationProblem = 'built for a different text'; }
      } catch (err) { characterisationProblem = err instanceof Error ? err.message : String(err); }
    }
  }
  // DE-19: stored zone-order flags (`<report>.order.json`, experiments/demo_order.py); none is the normal case.
  let order = orderView(null);
  let orderProblem = null;
  // DE-22: off by default (ZP-14: noise on real text); only behind build-static --order-test or ?order-test=1.
  const orderTest = STATIC ? STATIC.orderTest === true : orderTestOn(location.search);
  if (orderTest) {
    const orderRes = await pageRequest(`/api/order/${encodeURIComponent(name)}`);
    if (orderRes.ok) {
      try { order = orderView(await orderRes.json()); } catch (err) { orderProblem = err instanceof Error ? err.message : String(err); }
    } else if (orderRes.status !== 404) orderProblem = `HTTP ${orderRes.status}`;
  }
  if (token !== loadToken) return;

  if (state.editor) await state.editor.destroy();
  writingMode?.dispose();
  writingMode = null;
  state.editor = null;
  state.docDir = null;
  currentSectionIndex = null;
  state.comparisonSectionType = null;
  state.lastSequenceEvidence = null;
  if (ui.warning) ui.warning.hidden = true;
  supportFlags = flags;
  registerFlags = regFlags;
  state.sample = name;
  // BH-05: forward document folder (absolute POSIX path) only in live non-placement mode.
  /** @type {string | undefined} */
  let docDir;
  if (!STATIC && !placement) {
    const rawDocDir = sampleRes.headers?.get?.('X-Doc-Dir');
    if (typeof rawDocDir === 'string' && rawDocDir.length > 0) {
      try {
        const decoded = decodeURIComponent(rawDocDir);
        if (decoded.startsWith('/')) docDir = decoded;
      } catch {
        // Ignore malformed URI encoding in X-Doc-Dir
      }
    }
  }
  state.docDir = docDir ?? null;
  ui.root.replaceChildren();
  /** @type {Awaited<ReturnType<typeof createEditor>> | null} */
  let createdEditor = null;
  const editor = await createEditor({
    root: ui.root,
    markdown,
    sidecar: idFile.text,
    docDir,
    onLinkRequest: requestLink,
    ...(proposalsEnabled && !STATIC && !placement
      ? { onRequest: (req) => { if (createdEditor) void handleProposalRequest(req, createdEditor, token); } }
      : {}),
  });
  createdEditor = editor;
  if (token !== loadToken) { await editor.destroy(); return; }
  // AP-08: a source shown as plain text has no blocks, so no labels or section markers either.
  sidecarMoves = editor.parsed ? sidecar : [];
  corrections = editor.parsed ? corr : [];
  moves = applyCorrections(sidecarMoves, corrections);
  sidecarBlocked = idFile.blocked;
  const warnings = [...editor.warnings, ...(idFile.blocked
    ? [`Block ids could not be read (${idFile.blocked}); a save will not change the stored ones. Reload to try again.`] : [])];
  if (ui.warning) {
    ui.warning.textContent = warnings.join(' — ');
    ui.warning.hidden = warnings.length === 0;
  } else if (warnings.length > 0) {
    setStatus(warnings.join(' — '), true);
  }
  const plugin = moveOverlayPlugin(() => staticOverlayMoves(), () => staticOverlayGenre(), {
    initiallyOn: overlayOn,
    initialGranularity: granularity,
    initialOverlay: overlayName,
    onToggle: (on) => { overlayOn = on; overlayChanged(on); },
    onGranularity: granularityChanged,
    onOverlay: overlaySelectionChanged,
  });
  // IN-01 (D-009 slice): hover or selection inside a move mark fills the inspector panel.
  inspector?.destroy();
  // IN-02 (D-009 slice): plus the sample support for (previous move -> this move).
  inspector = mountInspector(editor.view.dom, inspectorMount(), () => genre,
    (el) => evidenceFor(editor.view, el),
    // IN-03 (D-009 slice): synthetic, LLM-built support flags for this block (no support model).
    (el) => supportFor(editor.view, el),
    // IN-04 (D-009 slice): synthetic, LLM-built register flags for this block (no register model).
    (el) => registerFor(editor.view, el),
    // IN-05 (D-009 slice): the expert overrules a move label; stored, outranks the sidecar.
    (el, label) => { correctLabel(editor.view, el, label); });
  const current = inspector;
  // DE-07: no section badges on a placement report (none has labels the records support).
  // OV-02: /api/sections/<name> may also carry section_type ranges without CO-14 inferred boundaries.
  const isSectionTypeOnly = Array.isArray(inferred)
    && inferred.length > 0
    && inferred.every((s) => s && s.inferred !== true && !(s.inferred === false && s.method === 'expert')
      && (typeof s.section_type === 'string' || typeof s.type === 'string'));
  const markers = Array.isArray(inferred) && !isSectionTypeOnly && editor.parsed && !placement
    ? sectionMarkers(markdown, inferred)
    : null;
  mountSectionControls(name, markers);
  currentSectionIndex = editor.parsed && !placement
    ? buildSectionIndex(sidecarMoves, inferred, markdown, editor.view.state.doc.childCount)
    : null;
  const shown = placement && editor.parsed ? resolvePlacement(markdown, placement, editor.view.state.doc) : null;
  placementActive = Boolean(shown);
  // DE-17: the placement page takes its background and text from the palette; other pages keep the system's.
  document.body.classList.toggle('placement-page', Boolean(shown));
  mountPlacement(editor, placement, shown);
  if (!STATIC && !shown) {
    mountSelectionHookPanel();
    if (editLogEnabled === 'enabled' && !acceptanceStatsPanel) void refreshAcceptanceStats();
    if (liveAnalysisEnabled && !liveDebugPanel) initLiveDebugPanel();
  } else {
    resetSelectionHookPanel();
    unmountAcceptanceStatsPanel();
    destroyLiveDebugPanel();
  }
  const charShown = shown && characterisation ? resolveCharacterisation(markdown, characterisation, editor.view.state.doc) : null;
  // DE-20/21: the zone legend names order only when at least one order mark is drawn in the text shown.
  const placedOrder = orderPlacement(editor.parsed ? editor.view.state.doc : null, order);
  mountCharacterisation(editor, characterisation, charShown, placedOrder.orderShown);
  const orderPanel = document.getElementById('order-panel');
  if (orderPanel) {
    if (orderTest) renderOrderPanel(orderPanel, order, placedOrder.unplaced);
    else orderPanel.replaceChildren();
  }
  if (orderProblem && ui.warning) {
    ui.warning.textContent = [ui.warning.textContent, `Zone order could not be read (${orderProblem}).`].filter(Boolean).join(' — ');
    ui.warning.hidden = false;
  }
  if (characterisationProblem && ui.warning) {
    ui.warning.textContent = [ui.warning.textContent, `Zones and scores could not be read (${characterisationProblem}).`].filter(Boolean).join(' — ');
    ui.warning.hidden = false;
  }
  if ((placementMismatch || placementProblem || (shown && shown.dropped)) && ui.warning) {
    ui.warning.textContent = [ui.warning.textContent, placementMismatch ? MISMATCH_TEXT : placementProblem
      ? `Placement suggestions could not be read (${placementProblem}).`
      : `${shown?.dropped} machine suggestion(s) could not be placed in the text as shown and are not drawn.`].filter(Boolean).join(' — ');
    ui.warning.hidden = false;
  }
  const editLogToken = editLogSessionToken;
  editor.view.updateState(editor.view.state.reconfigure({
    // DE-10: undo and redo keys over the history src/index.js installs (never a second history plugin).
    plugins: [keymap({ 'Mod-z': undo, 'Mod-Shift-z': redo }), ...editor.view.state.plugins, plugin, inspectorPlugin(Plugin, () => current),
      // IN-07: a changed selection puts the side column back to its top, where the inspector is.
      new Plugin({ view: () => ({ update: (view, prev) => { if (!view.state.selection.eq(prev.selection)) ui.aside.scrollTop = 0; } }) }),
      // OV-02: refresh section-scoped comparison strip only when the active section type changes (0 doc steps).
      ...(!STATIC && !shown
        ? [
            new Plugin({
              view: () => ({
                update: (view, prev) => {
                  if (view.state.selection.eq(prev.selection)) return;
                  if (state.editor?.view !== view) return;
                  const nextSectionType = resolveActiveSectionType(state.editor);
                  if (nextSectionType !== state.comparisonSectionType) {
                    mountComparisonStrip();
                  }
                },
              }),
            }),
          ]
        : []),
      // ED-05: a changed document schedules the autosave; D-216 routes live analysis through writingMode.
      new Plugin({
        view: (editorView) => {
          const onBlur = () => {
            if (writingMode && state.editor?.view === editorView) {
              void writingMode.onBlur({ blocks: extractWritingModeBlocks(editorView.state.doc) });
            }
          };
          editorView.dom.addEventListener('blur', onBlur);
          return {
            update: (view, prev) => {
              if (!view.state.doc.eq(prev.doc)) {
                edited();
                if (writingMode && state.editor?.view === view) {
                  writingMode.onInput({
                    blocks: extractWritingModeBlocks(view.state.doc),
                    caret: extractWritingModeCaret(view.state),
                    kind: lastInputKind,
                  });
                  lastInputKind = 'typing';
                }
              } else if (!view.state.selection.eq(prev.selection)) {
                if (writingMode && state.editor?.view === view) {
                  writingMode.onCursorMove({
                    blocks: extractWritingModeBlocks(view.state.doc),
                    caret: extractWritingModeCaret(view.state),
                  });
                }
              }
            },
            destroy: () => {
              editorView.dom.removeEventListener('blur', onBlur);
            },
          };
        },
        state: {
          init: () => null,
          apply(tr) {
            if (tr.docChanged) {
              if (tr.getMeta('paste') || tr.getMeta('uiEvent') === 'paste') lastInputKind = 'paste';
              else if (tr.getMeta('history$')) lastInputKind = 'undo';
              else lastInputKind = 'typing';
            }
            return null;
          },
        },
      }),
      // IA-04 & IA-05: selection hook, provenancePlugin, and editLogHookPlugin in live demo mode only.
      ...(!STATIC && !shown
        ? [
            selectionHookPlugin({
              getSignals: (editorState) => activeSelectionSignals(editorState),
              isReadOnly: () => Boolean(editor.readOnly || !editor.view.editable),
              isSourceView: () => editor.isSourceView(),
              onSelectionChange: (snapshot) => {
                if (state.editor === editor || state.editor === null) {
                  renderSelectionHookSnapshot(snapshot);
                }
              },
            }),
            new Plugin({
              state: {
                init: () => null,
                apply(tr) {
                  inProposalAcceptTx = Boolean(tr.getMeta('proposalAccept'));
                  return null;
                },
              },
            }),
            provenancePlugin(),
            editLogHookPlugin({
              getContext: (nodeId, editorState) => editLogContextFor(nodeId, editorState),
              onEntry: (entry) => {
                if (inProposalAcceptTx) return;
                handleEditLogEntry(entry, editor, editLogToken);
              },
              onError: (err) => recordEditLogError(err, editLogToken),
            }),
            new Plugin({
              state: {
                init: () => null,
                apply() {
                  inProposalAcceptTx = false;
                  return null;
                },
              },
            }),
          ]
        : []),
      ...(liveAnalysisEnabled && editor.parsed ? [liveAnalysisPlugin(), pairedHighlightPlugin()] : []),
      ...(markers ? [sectionMarkerPlugin(markers)] : []),
      ...(editor.parsed && order.marks.length ? [orderPlugin(order.marks)] : []),
      ...(charShown ? [characterisationPlugin(charShown.bands, charShown.highlights, legendsBottom)] : []),
      ...(shown ? [placementPlugin(shown.items, { onSelect: (item) => showPlacementInspector(editor, item),
        onChange: () => showPlacementInspector(editor, currentPlacement(editor)) })] : [])],
  }));
  state.editor = editor;
  // A no-change transaction, so the overlay plugins added above draw (and sidecar provenance hydrates).
  const loadedTr = editor.view.state.tr.setMeta('demo:loaded', true);
  if (!STATIC && !shown && initialProvenance.length > 0) {
    loadedTr.setMeta(provenanceKey, { restore: initialProvenance });
  }
  editor.view.dispatch(loadedTr);
  if (!STATIC && !shown) {
    renderSelectionHookSnapshot(selectionHookKey.getState(editor.view.state) ?? null);
  }
  if (version) versions.set(editor, version);
  if (sampleSha256) docSha256s.set(editor, sampleSha256);
  cleanText.set(editor, editor.getMarkdown());
  if (!STATIC && !shown) {
    syncDocumentIoBar();
    void refreshRecentFiles();
  } else {
    destroyDocumentIoBar();
  }
  if (token === loadToken) autosave = startAutosave(editor, name, editor.getMarkdown());
  updateSaveButton();
  ui.source.disabled = !editor.parsed;
  if (shown) {
    // DE-07: no minimap, comparison strip or open-issues list on a placement report.
    ui.minimap.replaceChildren(); issuesMount?.replaceChildren(); comparisonMount?.replaceChildren();
    state.comparisonSectionType = null;
    state.lastSequenceEvidence = null;
  } else {
    // OV-02 (D-009 slice): the draft's move order beside the typical order of all demo samples.
    mountComparisonStrip();
    // OV-01/OV-04 minimap (collapsed until toggled) and OV-03 open issues under it.
    if (editor.parsed) mountIssues(editor);
    else { ui.minimap.replaceChildren(); issuesMount?.replaceChildren(); }
  }
  if (shown) { showPlacementInspector(editor, null); keepCurrentInList(); }
  // DE-12 (3): the page opens scrolled so that the first suggestion is in view (no selection change).
  // DE-16 (1): `?noscroll=1` in the page's address skips it, so the page opens at its top (a plain capture).
  if (shown && charShown && !noScroll()) scrollToFirstSuggestion(editor);
  ui.samples.value = name;
  rememberRecent(name);
  updateSourceButton();
  syncOverlayToggleUi(isMoveOverlayOn(editor.view.state));
  ui.granularity.value = selectedMoveGranularity(editor.view.state);
  ui.overlaySelect.value = selectedMoveOverlaySelection(editor.view.state);
  // DE-08: a placement page says only what belongs to it (no provisional labels, overlay or level).
  if (shown) setStatus(`Loaded ${name}${editor.readOnly ? ' (read-only)' : ''} — ${shown.items.length} machine suggestion${shown.items.length === 1 ? '' : 's'} shown`);
  else setStatus(`Loaded ${name}${editor.readOnly ? ' (read-only)' : ''} — ${moves.length} provisional label${moves.length === 1 ? '' : 's'}; ${overlaySummary()}${markers ? `; ${markers.length} provisional inferred section${markers.length === 1 ? '' : 's'}` : ''}${shown ? `; ${shown.items.length} machine suggestion${shown.items.length === 1 ? '' : 's'} shown` : ''}`);
  if (liveAnalysisEnabled && liveAnalysisClient && editor.parsed && !shown) {
    void loadSuppressions(name, token);
    writingMode?.dispose();
    writingMode = createWritingModeController({
      dispatchBatch: async ({ signal }) => {
        if (!liveAnalysisClient || state.editor !== editor) return null;
        return liveAnalysisClient.analyzeNow(editor.view.state.doc, { signal });
      },
      onStateChange: () => {
        if (state.editor === editor) {
          renderLeftMarginPills(editor);
          renderParagraphGuidingNotes(editor);
        }
      },
    });
    void writingMode.analyzeInitial({ blocks: extractWritingModeBlocks(editor.view.state.doc) });
  }
  void probeGenreSelector(name);
}

/** DE-12: the zone and score legends, a strip at the top of the text column that stays in view. @type {HTMLElement | null} */
let legendsEl = null;

/**
 * DE-12: the two legends above the placement panel, or none without a characterisation sidecar.
 * @param {any} editor @param {any} side @param {{ bands: any[], highlights: any[] } | null} shown @param {boolean} [orderShown]
 */
function mountCharacterisation(editor, side, shown, orderShown = false) {
  legendsEl?.remove();
  legendsEl = null;
  if (!shown) return;
  legendsEl = renderCharacterisationLegends(document, side, (dim, on) => setDimension(editor.view, dim, on),
    orderShown ? { orderShown: true } : undefined);
  ui.root.prepend(legendsEl);
  placeLegends();
}

/** DE-12: the strip sticks just under the header; its bottom is where the text is not covered. */
function placeLegends() {
  // DE-13 (2): DE-11's one-line banner sticks just under the header, so it stays in view after the
  // load-time scroll; the strip sticks under the banner.
  const bar = Math.round(document.querySelector('.bar')?.getBoundingClientRect().height ?? 0);
  if (ui.limits) ui.limits.style.top = `${bar}px`;
  // The side panel's sticky place is below the banner, so the banner never covers its top.
  // (the stylesheet reads --placement-banner-bottom on a placement page's side panel).
  document.documentElement.style.setProperty('--placement-banner-bottom', `${bar + bannerHeight()}px`);
  syncPanelTop();
  if (!legendsEl) return;
  legendsEl.style.top = `${bar + bannerHeight()}px`;
}
/** DE-13 (2): the sticky banner's height, 0 while it is hidden. */
function bannerHeight() {
  return !ui.limits || ui.limits.hidden ? 0 : Math.round(ui.limits.getBoundingClientRect().height);
}
window.addEventListener('resize', placeLegends);

/** DE-12: how far from the window's top a scrolled-to position must stay: below the header and the strip. */
export function legendsBottom() {
  if (!legendsEl) return 0;
  const bar = document.querySelector('.bar')?.getBoundingClientRect().height ?? 0;
  return Math.round(bar + bannerHeight() + legendsEl.getBoundingClientRect().height);
}

/** DE-16 (1): the page's address carries `noscroll=1`. */
function noScroll() {
  return new URLSearchParams(globalThis.location?.search ?? '').get('noscroll') === '1';
}

/**
 * DE-12 (3): scroll the window so the first suggestion's block (its margin mark) sits about a third
 * down the window. The selection is not changed.
 * @param {any} editor
 */
function scrollToFirstSuggestion(editor) {
  const first = placementEntries(editor.view.state)[0];
  if (!first) return;
  const $from = editor.view.state.doc.resolve(first.from);
  const node = editor.view.nodeDOM($from.before(1));
  const top = node instanceof Element ? node.getBoundingClientRect().top : editor.view.coordsAtPos(first.from).top;
  const y = Math.max(0, Math.round(window.scrollY + top - window.innerHeight / 3));
  try { window.scrollTo(0, y); } catch { /* no layout (jsdom) */ }
  syncPanelTop();
}

/** DE-07: the placement panel in the inspector column. @type {HTMLElement | null} */
let placementEl = null;
/** @type {{ label: string, limits: string } | null} */
let placementWording = null;
/** DE-09: opens or shuts the panel's whole limits text; null without a placement panel. @type {((on: boolean) => void) | null} */
let setLimitsOpen = null;

/**
 * DE-09: the side panel ends at the window's bottom wherever its top is: lower than its sticky place
 * until the window has scrolled past the lines above it. The stylesheet takes its height from this.
 */
function syncPanelTop() {
  if (!placementEl) return;
  // Never above its sticky place: at the document's end the layout's bottom pushes the panel up a little,
  // and a height taken from that smaller top would push it up again on every call.
  const sticky = parseFloat(getComputedStyle(ui.aside).top) || 0;
  const was = ui.aside.style.getPropertyValue('--placement-side-top');
  const now = `${Math.max(sticky, Math.round(ui.aside.getBoundingClientRect().top))}px`;
  ui.aside.style.setProperty('--placement-side-top', now);
  // DE-10: the list's height follows the panel's top; when it changes (the window scrolled back
  // toward the top, or a resize) the current entry is kept wholly in the list.
  if (was && was !== now) keepCurrentInList();
}
window.addEventListener('scroll', syncPanelTop, { passive: true });
window.addEventListener('resize', () => { syncPanelTop(); keepCurrentInList(); });
// DE-09: Escape shuts the opened limits text, from anywhere on the page.
document.addEventListener('keydown', (event) => { if (event.key === 'Escape') setLimitsOpen?.(false); });

/**
 * DE-07: the limits line above the editor and the placement panel, or neither without a sidecar.
 * @param {any} editor @param {any} placement @param {{ items: any[], dropped: number } | null} shown
 */
function mountPlacement(editor, placement, shown) {
  placementWording = shown ? placement.wording : null;
  if (ui.limits) {
    ui.limits.hidden = !shown;
    ui.limits.replaceChildren();
    if (shown) {
      // DE-11: one line above the text; the limits text, word for word, folded behind a control.
      const line = document.createElement('span');
      line.className = 'placement-banner-line';
      line.textContent = BANNER_LINE;
      const fold = document.createElement('details');
      fold.className = 'placement-banner-fold';
      const summary = document.createElement('summary');
      summary.textContent = BANNER_MORE;
      const more = document.createElement('p');
      more.className = 'placement-banner-more';
      more.textContent = placement.wording.limits;
      fold.append(summary, more);
      // DE-14 (3): the fold changes the banner's height; re-place the legend strip under it at once.
      fold.addEventListener('toggle', placeLegends);
      ui.limits.append(line, fold);
    }
  }
  setMoveUiHidden(Boolean(shown));
  if (!shown) { placementEl?.remove(); placementEl = null; setLimitsOpen = null; return; }
  if (!placementEl) {
    placementEl = document.createElement('div');
    placementEl.className = 'placement-mount';
    inspectorMount().before(placementEl);
  }
  // DE-08 (4): the limits text again at the top of the side panel, which stays in view.
  const limits = document.createElement('p');
  limits.className = 'placement-side-limits';
  limits.id = 'placement-side-limits';
  limits.textContent = placement.wording.limits;
  // DE-09: a short line plus a control that opens the whole text (the same words). Open, the text
  // fills the area of previous/next and the list (never the inspector's) and scrolls inside itself if
  // it is longer; what it covers is not shown and inert until it is shut again.
  const open = document.createElement('button');
  open.type = 'button';
  open.className = 'placement-limits-toggle';
  open.setAttribute('aria-controls', limits.id);
  const wrap = document.createElement('div');
  wrap.className = 'placement-limits-wrap';
  const inner = document.createElement('div');
  inner.className = 'placement-limits-inner';
  inner.append(limits, open);
  wrap.append(inner);
  const upper = document.createElement('div');
  upper.className = 'placement-upper';
  const nav = document.createElement('div');
  nav.className = 'placement-nav';
  const step = (/** @type {string} */ cls, /** @type {string} */ text, /** @type {number} */ by) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = cls;
    b.textContent = text;
    b.addEventListener('click', () => {
      const list = placementEntries(editor.view.state);
      const k = list.findIndex((e) => e.item.index === currentPlacement(editor)?.index);
      const next = list[k < 0 ? 0 : Math.min(list.length - 1, Math.max(0, k + by))];
      if (next) choosePlacement(editor, next.item.index);
    });
    return b;
  };
  nav.append(step('placement-prev', 'previous', -1), step('placement-next', 'next', 1));
  const list = document.createElement('ol');
  list.className = 'placement-list';
  const box = document.createElement('div');
  box.className = 'placement-box';
  upper.append(wrap, nav, list);
  placementEl.replaceChildren(upper, box);
  const setOpen = (/** @type {boolean} */ on) => {
    if (on === upper.classList.contains('open') && open.hasAttribute('aria-expanded')) return;
    // The short line keeps its room while the text lies over it, so the list below does not move.
    wrap.style.height = on ? `${wrap.offsetHeight}px` : '';
    limits.classList.toggle('open', on);
    upper.classList.toggle('open', on);
    for (const el of [nav, list]) el.toggleAttribute('inert', on);
    open.setAttribute('aria-expanded', String(on));
    open.textContent = on ? 'show less' : 'show the whole text';
    if (!on) limits.scrollTop = 0;
  };
  setOpen(false);
  open.addEventListener('click', () => setOpen(!upper.classList.contains('open')));
  setLimitsOpen = setOpen;
  // DE-09: a click on a margin mark is a choice too (the plugin has put the cursor on its sentence).
  // DE-10: so is a click on a dotted sentence; both shut the opened limits text.
  editor.view.dom.addEventListener('mousedown', (/** @type {MouseEvent} */ event) => {
    if (!(/** @type {HTMLElement} */ (event.target)).closest?.('.placement-mark, .placement-suggestion')) return;
    setLimitsOpen?.(false);
    keepCurrentInList();
  });
  syncPanelTop();
}

/**
 * DE-08 (5): on a placement page the move legend, its method texts, the move inspector and the
 * overlay and granularity controls are not shown; without a sidecar they are.
 * @param {boolean} hidden
 */
function setMoveUiHidden(hidden) {
  const els = [ui.overlay, ui.granularity.closest('label'), ui.overlaySelect.closest('label'),
    ...ui.aside.querySelectorAll(':scope > h2, :scope > .provisional, :scope > .note'), ui.legendMount,
    inspectorEl, methodTextsEl];
  for (const el of els) if (el) /** @type {HTMLElement} */ (el).hidden = hidden;
  if (hidden) {
    resetSelectionHookPanel();
    unmountAcceptanceStatsPanel();
  }
  ui.aside.classList.toggle('placement-side', hidden);
  ui.aside.setAttribute('aria-label', hidden ? 'Machine suggestions' : 'Provisional move legend');
}

/** DE-08: the suggestion the panel is about: under the cursor, else the one whose outline is shown. */
function currentPlacement(/** @type {any} */ editor) {
  return placementAtSelection(editor.view.state) ?? placementOutlinedFor(editor.view.state);
}

/**
 * DE-08 (3): scroll the window so a box's top sits just below the sticky header, when it is not
 * already wholly in view below it; a box taller than the space keeps its top in view.
 * @param {{ top: number, bottom: number } | null | undefined} box
 */
function revealBelowHeader(box) {
  if (!box) return;
  const top = ui.bar.getBoundingClientRect().bottom + 8;
  const bottom = window.innerHeight - 8;
  if (box.top >= top && box.bottom <= bottom) return;
  window.scrollBy?.(0, box.top - top);
}

/**
 * DE-09: scroll the list (and only the list) so that one entry is wholly in view in it.
 * @param {HTMLElement} list @param {HTMLElement | null | undefined} el
 */
function keepInList(list, el) {
  if (!el) return;
  const l = list.getBoundingClientRect(), r = el.getBoundingClientRect();
  if (r.top < l.top) list.scrollTop -= l.top - r.top;
  else if (r.bottom > l.bottom) list.scrollTop += Math.min(r.bottom - l.bottom, r.top - l.top);
}

/**
 * DE-09: bring the current entry into view in the list. Only after previous, next, a choice or the
 * first load: a list the reader scrolled by hand stays put on any other change.
 */
function keepCurrentInList() {
  const list = /** @type {HTMLElement | null} */ (placementEl?.querySelector('.placement-list'));
  if (list) keepInList(list, /** @type {HTMLElement | null} */ (list.querySelector('.placement-entry[aria-current="true"]')));
}

/** DE-08 (1): choose one suggestion from the list: cursor at its sentence's start (DE-10), its inspector, scroll to it. */
function choosePlacement(/** @type {any} */ editor, /** @type {number} */ index) {
  setLimitsOpen?.(false);
  // The list follows even where the view cannot scroll to the selection (no layout: jsdom throws there).
  try { selectPlacement(editor.view, index); } finally { keepCurrentInList(); }
  editor.view.focus();
  const entry = placementEntries(editor.view.state).find((e) => e.item.index === index);
  if (!entry) return;
  try {
    const a = editor.view.coordsAtPos(entry.from), b = editor.view.coordsAtPos(entry.to);
    revealBelowHeader({ top: a.top, bottom: b.bottom });
  } catch { /* no layout (jsdom) */ }
}

/** DE-07/DE-08: fill the placement panel: the list, and the inspector for the current suggestion (or a hint). */
function showPlacementInspector(/** @type {any} */ editor, /** @type {any} */ item) {
  if (!placementEl || !placementWording) return;
  const list = /** @type {HTMLElement | null} */ (placementEl.querySelector('.placement-list'));
  const box = /** @type {HTMLElement | null} */ (placementEl.querySelector('.placement-box'));
  if (!list || !box) return;
  const now = item ?? currentPlacement(editor);
  const entries = placementEntries(editor.view.state);
  const k = now ? entries.findIndex((e) => e.item.index === now.index) : -1;
  list.replaceChildren(...entries.map((e, n) => {
    const li = document.createElement('li');
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'placement-entry';
    if (n === k) b.setAttribute('aria-current', 'true');
    const part = (/** @type {string} */ cls, /** @type {string} */ text) => {
      const s = document.createElement('span');
      s.className = cls;
      s.textContent = text;
      return s;
    };
    b.append(part('entry-label', `${placementWording?.label} ${n + 1} of ${entries.length}`),
      part('entry-score', `match ${Math.round(e.item.score * 100)}%`),
      part('entry-words', `${e.words}${e.more ? '…' : ''}`),
      ...(e.distance ? [part('entry-distance', e.distance)] : []));
    b.addEventListener('click', () => choosePlacement(editor, e.item.index));
    li.append(b);
    return li;
  }));
  syncPanelTop();
  const prev = /** @type {HTMLButtonElement | null} */ (placementEl.querySelector('.placement-prev'));
  const next = /** @type {HTMLButtonElement | null} */ (placementEl.querySelector('.placement-next'));
  if (prev) prev.disabled = entries.length === 0 || k === 0;
  if (next) next.disabled = entries.length === 0 || k === entries.length - 1;
  if (!now || k < 0) {
    const hint = document.createElement('p');
    hint.className = 'placement-hint';
    hint.textContent = `Choose one from the list, or click a ◆ mark or a dotted sentence, to see its ${placementWording.label}.`;
    box.replaceChildren(hint);
    return;
  }
  const entry = entries[k];
  box.replaceChildren(renderPlacementInspector(document, entry.item, placementWording, () => {
    showOtherParagraph(editor.view, entry.item);
    editor.view.focus();
    showPlacementInspector(editor, entry.item);
    const el = editor.view.dom.querySelector('.placement-other');
    revealBelowHeader(el?.getBoundingClientRect());
  }, { nth: k + 1, total: entries.length, distance: entry.distance }));
}

/**
 * CO-14 (c, D-015): the expert keeps or removes each shown boundary and adds one at a source line;
 * "Save sections" stores the kept + added set (line numbers and levels only) as the document's
 * expert correction, which then replaces the inference. Reload shows them as expert boundaries.
 * @type {import('./section-draft.js').SectionDraft | null}
 */
let sectionDraft = null;
/** @type {HTMLElement | null} */
let sectionControls = null;

/** @param {string} name @param {Array<{ line: number, level: number }> | null} markers */
function mountSectionControls(name, markers) {
  sectionControls?.remove();
  sectionControls = null;
  sectionDraft = null;
  if (!markers) return;
  sectionDraft = createSectionDraft(name, markers);
  const box = document.createElement('span');
  box.className = 'section-controls';
  const line = document.createElement('input');
  line.type = 'number';
  line.min = '0';
  line.setAttribute('aria-label', 'Source line (0-based) for a new section boundary');
  const add = document.createElement('button');
  add.type = 'button';
  add.textContent = 'Add boundary';
  add.addEventListener('click', () => {
    const n = Number(line.value);
    if (!sectionDraft || !addBoundary(sectionDraft, n)) return setStatus('Enter a 0-based source line');
    setStatus(`Boundary at line ${n} added (unsaved)`);
  });
  const save = document.createElement('button');
  save.type = 'button';
  save.textContent = 'Save sections';
  save.addEventListener('click', () => { void saveSections(); });
  box.append(line, add, save);
  ui.status.before(box);
  sectionControls = box;
}

async function saveSections() {
  if (!sectionDraft) return;
  const { name } = sectionDraft;
  const { sections } = sectionPayload(sectionDraft);
  const res = await pageRequest(`/api/section-corrections/${encodeURIComponent(name)}`, {
    method: 'PUT', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ sections }) });
  if (!res.ok) return setStatus(`Section correction refused: ${(await res.json().catch(() => ({}))).error ?? res.status}`);
  await load(name);
  setStatus(`Saved ${sections.length} expert section boundar${sections.length === 1 ? 'y' : 'ies'} for ${name}`);
}

ui.root.addEventListener('click', (event) => {
  const button = /** @type {HTMLElement} */ (event.target).closest?.('.provisional-section button');
  if (!button || !sectionDraft) return;
  const badgeEl = /** @type {HTMLElement} */ (button.closest('.provisional-section'));
  const lineNo = Number(badgeEl.dataset.line);
  const remove = button.dataset.action === 'remove';
  if (remove) removeBoundary(sectionDraft, lineNo); else keepBoundary(sectionDraft, lineNo);
  badgeEl.classList.toggle('section-removed', remove);
  badgeEl.classList.toggle('section-confirmed', !remove);
  setStatus(`Boundary at line ${lineNo} ${remove ? 'removed' : 'kept'} (unsaved)`);
});

/** @type {HTMLElement | null} */
let issuesMount = null;
/** @type {HTMLElement | null} */
let comparisonMount = null;
/** OV-02: every demo sample's labels (synthetic, LLM-built), fetched once in init(). */
/** @type {Array<Array<{ block: number, move: string, section_type?: string }>>} */
let sampleMoves = [];
/** OV-02: section-scoped corpus transition stats built once in init() from sample moves + sections. */
/** @type {Map<string, import('../src/comparison.js').TransitionStats>} */
let sampleSectionStats = new Map();
/**
 * @typedef {{
 *   blockMap: Map<number, string>,
 *   boundaries: Array<{ startBlock: number, endBlock: number | null, sectionType: string }>,
 *   sectionTypes: string[],
 * }} SectionIndex
 */
/** OV-02: section metadata index for the currently loaded draft, or null when unavailable. @type {SectionIndex | null} */
let currentSectionIndex = null;

/** @param {unknown} value @returns {string | null} */
function normalizeSectionType(value) {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : null;
}

/**
 * OV-02: build a block-to-section lookup index from per-move `section_type` fields and optional
 * `/api/sections/<name>` entries (supporting `start_block`/`end_block`, `blocks`, `block`, or
 * `start_line` when `markdown` is available). Pure; O(moves + sections).
 * @param {any[]} movesList
 * @param {unknown} sectionsRaw
 * @param {string | null} [markdown]
 * @param {number | null} [docBlockCount]
 * @returns {SectionIndex | null}
 */
function buildSectionIndex(movesList, sectionsRaw, markdown = null, docBlockCount = null) {
  /** @type {Map<number, string>} */
  const blockMap = new Map();
  /** @type {Array<{ startBlock: number, endBlock: number | null, sectionType: string }>} */
  const explicitRanges = [];
  /** @type {Array<{ startBlock: number, endBlock: null, sectionType: string }>} */
  const openBoundaries = [];
  /** @type {string[]} */
  const sectionTypes = [];
  const addType = (/** @type {string} */ st) => { if (!sectionTypes.includes(st)) sectionTypes.push(st); };

  const rawList = Array.isArray(sectionsRaw)
    ? sectionsRaw
    : (sectionsRaw && typeof sectionsRaw === 'object' && Array.isArray(/** @type {any} */ (sectionsRaw).sections)
      ? /** @type {any} */ (sectionsRaw).sections
      : []);

  /** @type {number[] | null} */
  let mdLineStarts = null;
  /** @type {number | null} */
  let mdBlockTotal = docBlockCount;

  for (const entry of rawList) {
    if (!entry || typeof entry !== 'object') continue;
    const st = normalizeSectionType(entry.section_type ?? entry.type);
    if (!st) continue;
    addType(st);
    if (Array.isArray(entry.blocks)) {
      for (const b of entry.blocks) {
        if (Number.isInteger(b) && b >= 0) blockMap.set(b, st);
      }
      continue;
    }
    if (Number.isInteger(entry.start_block) && entry.start_block >= 0) {
      if (Number.isInteger(entry.end_block) && entry.end_block >= entry.start_block) {
        explicitRanges.push({ startBlock: entry.start_block, endBlock: entry.end_block, sectionType: st });
      } else {
        openBoundaries.push({ startBlock: entry.start_block, endBlock: null, sectionType: st });
      }
      continue;
    }
    if (Number.isInteger(entry.block) && entry.block >= 0) {
      blockMap.set(entry.block, st);
      continue;
    }
    if (Number.isInteger(entry.start_line) && entry.start_line >= 0 && typeof markdown === 'string') {
      if (!mdLineStarts) mdLineStarts = lineStarts(markdown);
      if (mdBlockTotal === null) mdBlockTotal = parseMarkdown(markdown).childCount;
      if (entry.start_line < mdLineStarts.length) {
        const block = entry.start_line === 0 ? 0 : parseMarkdown(markdown.slice(0, mdLineStarts[entry.start_line])).childCount;
        if (block < mdBlockTotal) {
          openBoundaries.push({ startBlock: block, endBlock: null, sectionType: st });
        }
      }
    }
  }

  for (const m of movesList ?? []) {
    if (!m || typeof m !== 'object') continue;
    const st = normalizeSectionType(m.section_type);
    if (!st || !Number.isInteger(m.block) || m.block < 0) continue;
    addType(st);
    if (!blockMap.has(m.block)) blockMap.set(m.block, st);
  }

  openBoundaries.sort((a, b) => a.startBlock - b.startBlock);
  const boundaries = [...explicitRanges, ...openBoundaries];
  if (blockMap.size === 0 && boundaries.length === 0) return null;
  return { blockMap, boundaries, sectionTypes };
}

/**
 * OV-02: resolve `section_type` for a top-level block index from a `SectionIndex`. Pure.
 * @param {SectionIndex | null} index
 * @param {number} block
 * @returns {string | null}
 */
function sectionTypeForBlock(index, block) {
  if (!index || !Number.isInteger(block) || block < 0) return null;
  const direct = index.blockMap.get(block);
  if (direct) return direct;
  for (const b of index.boundaries) {
    if (b.endBlock !== null && block >= b.startBlock && block <= b.endBlock) return b.sectionType;
  }
  /** @type {string | null} */
  let matched = null;
  for (const b of index.boundaries) {
    if (b.endBlock === null && b.startBlock <= block) matched = b.sectionType;
  }
  return matched;
}

/**
 * OV-02: attach `section_type` to each move entry from `sectionIndex` (preserving explicit
 * per-entry `section_type` if already present). Pure; inputs are not mutated.
 * @param {any[]} movesList
 * @param {SectionIndex | null} sectionIndex
 * @returns {any[]}
 */
function annotateMovesWithSections(movesList, sectionIndex) {
  return (movesList ?? []).map((e) => {
    if (!e || typeof e !== 'object') return e;
    const existing = normalizeSectionType(e.section_type);
    if (existing) return existing === e.section_type ? e : { ...e, section_type: existing };
    if (!sectionIndex || !Number.isInteger(e.block)) return e;
    const st = sectionTypeForBlock(sectionIndex, e.block);
    return st ? { ...e, section_type: st } : e;
  });
}

/**
 * OV-02: resolve the active section type for the current draft at the editor selection block
 * (falling back to the first section type present in the document that has corpus stats, or null).
 * @param {typeof state.editor} editor
 * @returns {string | null}
 */
function resolveActiveSectionType(editor) {
  if (STATIC || placementActive || !editor || !editor.parsed || sampleSectionStats.size === 0) return null;
  const doc = editor.view.state.doc;
  let activeBlock = 0;
  try {
    activeBlock = doc.resolve(editor.view.state.selection.from).index(0);
  } catch {
    activeBlock = 0;
  }
  let candidate = sectionTypeForBlock(currentSectionIndex, activeBlock);
  if (!candidate && liveAnalysisEnabled && activeBlock >= 0 && activeBlock < doc.childCount) {
    const nodeId = doc.child(activeBlock)?.attrs?.id;
    if (typeof nodeId === 'string' && nodeId) {
      for (const sig of liveSignals) {
        if (!sig || sig.node_id !== nodeId) continue;
        if (sig.kind !== 'section_type' && sig.kind !== 'section') continue;
        const val = typeof sig.value === 'string'
          ? normalizeSectionType(sig.value)
          : (sig.value && typeof sig.value === 'object' ? normalizeSectionType(/** @type {any} */ (sig.value).label) : null);
        if (val) { candidate = val; break; }
      }
    }
  }
  if (candidate && sampleSectionStats.has(candidate)) return candidate;
  for (const st of currentSectionIndex?.sectionTypes ?? []) {
    if (sampleSectionStats.has(st)) return st;
  }
  for (const m of moves) {
    if (!isBlockMove(m)) continue;
    const st = normalizeSectionType(/** @type {any} */ (m).section_type);
    if (st && sampleSectionStats.has(st)) return st;
  }
  return null;
}

function mountComparisonStrip() {
  if (STATIC || placementActive || sampleMoves.length === 0) {
    comparisonMount?.replaceChildren();
    state.comparisonSectionType = null;
    return;
  }
  if (!comparisonMount) {
    comparisonMount = document.createElement('div');
    comparisonMount.className = 'comparison-mount';
    ui.minimap.after(comparisonMount);
  }
  const sectionType = resolveActiveSectionType(state.editor);
  const corpusStats = sectionType ? sampleSectionStats.get(sectionType) : undefined;
  const order = (genre?.moves ?? []).map((/** @type {any} */ m) => m.id);
  if (sectionType && corpusStats && typicalSequenceFromStats(corpusStats, order).sequence.length > 0) {
    const annotatedDraft = annotateMovesWithSections(moves, currentSectionIndex);
    const sectionDraftMoves = annotatedDraft.filter((e) => e?.section_type === sectionType);
    state.comparisonSectionType = sectionType;
    mountComparison(comparisonMount, sectionDraftMoves, sampleMoves, genre, {
      corpusStats,
      sectionType,
    });
    return;
  }
  state.comparisonSectionType = null;
  mountComparison(comparisonMount, moves, sampleMoves, genre);
}

/** IN-02: transition stats over all demo samples (synthetic, LLM-built), built once in init(). */
let sampleStats = transitionStats([]);

/** IN-02: the top-level block index of a decorated element, then its section-scoped (or fallback whole-doc) sequence evidence. */
function evidenceFor(/** @type {any} */ view, /** @type {Element} */ el) {
  if (STATIC || placementActive) {
    state.lastSequenceEvidence = null;
    return null;
  }
  try {
    const block = view.state.doc.resolve(view.posAtDOM(el, 0)).index(0);
    const annotatedMoves = annotateMovesWithSections(moves, currentSectionIndex);
    const blockEntry = annotatedMoves.find((e) => e && e.block === block && isBlockMove(e));
    let sectionType = normalizeSectionType(blockEntry?.section_type)
      ?? sectionTypeForBlock(currentSectionIndex, block);
    if (!sectionType && liveAnalysisEnabled && block >= 0 && block < view.state.doc.childCount) {
      const nodeId = view.state.doc.child(block)?.attrs?.id;
      if (typeof nodeId === 'string' && nodeId) {
        for (const sig of liveSignals) {
          if (!sig || sig.node_id !== nodeId) continue;
          if (sig.kind !== 'section_type' && sig.kind !== 'section') continue;
          const val = typeof sig.value === 'string'
            ? normalizeSectionType(sig.value)
            : (sig.value && typeof sig.value === 'object' ? normalizeSectionType(/** @type {any} */ (sig.value).label) : null);
          if (val) { sectionType = val; break; }
        }
      }
    }
    const sectionStats = sectionType ? sampleSectionStats.get(sectionType) : undefined;
    if (sectionType && sectionStats && sectionStats.samples > 0) {
      const sectionDraftMoves = annotatedMoves.filter((e) => e?.section_type === sectionType || (blockEntry && e === blockEntry));
      const ev = blockEvidence(sectionStats, sectionDraftMoves, block, genre);
      const scoped = ev ? { ...ev, sectionType, unit: /** @type {'samples'} */ ('samples') } : null;
      state.lastSequenceEvidence = scoped;
      return scoped;
    }
    const fallback = blockEvidence(sampleStats, moves, block, genre);
    state.lastSequenceEvidence = fallback;
    return fallback;
  } catch {
    state.lastSequenceEvidence = null;
    return null;
  }
}

/** IN-03: this sample's support flags (synthetic, LLM-built), `<sample>.support.json`. */
/** @type {unknown} */
let supportFlags = [];

/** IN-03: a short text excerpt of a top-level block. */
function blockExcerpt(/** @type {any} */ doc, /** @type {number} */ block, max = 60) {
  if (block >= doc.childCount) return '(block not in document)';
  const t = doc.child(block).textContent.replace(/\s+/g, ' ').trim();
  return t.length > max ? `${t.slice(0, max - 1)}…` : t;
}

/** IN-03: the support view for a decorated element's top-level block, or null. */
function supportFor(/** @type {any} */ view, /** @type {Element} */ el) {
  try {
    const block = view.state.doc.resolve(view.posAtDOM(el, 0)).index(0);
    const live = liveAnalysisEnabled && !placementActive ? supportEvidence(liveSupportFlags, block) : null;
    const evidence = live ?? supportEvidence(supportFlags, block);
    return evidence ? { evidence, excerptOf: (/** @type {number} */ b) => blockExcerpt(view.state.doc, b) } : null;
  } catch { return null; }
}

/** IN-04: this sample's register flags (synthetic, LLM-built), `<sample>.register.json`. */
/** @type {unknown} */
let registerFlags = [];

/** IN-04: the register flag for a decorated element's top-level block, or null. */
function registerFor(/** @type {any} */ view, /** @type {Element} */ el) {
  try {
    const block = view.state.doc.resolve(view.posAtDOM(el, 0)).index(0);
    const live = liveAnalysisEnabled && !placementActive ? registerFlag(liveRegisterFlags, block) : null;
    return live ?? registerFlag(registerFlags, block);
  } catch { return null; }
}

/** IN-05: the sample's sidecar labels (fast layer) and the stored expert corrections. */
/** @type {any[]} */
let sidecarMoves = [];
/** @type {import('../src/corrections.js').Correction[]} */
let corrections = [];

/** IN-05: store an expert correction for the element's block, then relabel the mark. */
async function correctLabel(/** @type {any} */ view, /** @type {Element} */ el, /** @type {string} */ label) {
  const sample = state.sample;
  if (!sample) return;
  try {
    const block = view.state.doc.resolve(view.posAtDOM(el, 0)).index(0);
    const next = addCorrection(corrections, effectiveBaseMoves(), block, label);
    const res = await pageRequest(`/api/corrections/${encodeURIComponent(sample)}`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(next),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    if (state.sample !== sample || state.editor?.view !== view) return;
    corrections = next;
    moves = computeEffectiveMoves();
    view.dispatch(view.state.tr.setMeta('demo:corrected', true));
    inspector?.update(view);
    // OV-01/OV-03: the minimap and the open-issues list follow the corrected labels.
    if (state.editor && !placementActive) {
      mountComparisonStrip();
      mountIssues(state.editor);
    }
    setStatus(`Saved expert correction for block ${block}: ${label}`);
  } catch (err) {
    setStatus(`Correction failed: ${err instanceof Error ? err.message : String(err)}`, true);
  }
}

/**
 * OV-02: fetch per-sample moves (and, in live non-static mode, optional `/api/sections/<name>`
 * metadata) to compute both whole-doc and section-scoped corpus transition statistics.
 * @param {string[]} names
 * @returns {Promise<{ allMoves: Array<Array<{ block: number, move: string, section_type?: string }>>, sectionStats: Map<string, import('../src/comparison.js').TransitionStats> }>}
 */
async function loadSampleMoves(names) {
  /** @type {Array<Array<{ block: number, move: string, section_type?: string }>>} */
  const allMoves = [];
  /** @type {Array<{ section_type: string, sequence: string[] }>} */
  const sectionRecords = [];
  for (const name of names) {
    const res = await pageRequest(`/api/moves/${encodeURIComponent(name)}`);
    if (!res.ok) continue;
    const sampleMoveList = await res.json();
    allMoves.push(sampleMoveList);
    if (STATIC) continue;
    /** @type {unknown} */
    let sectionsRaw = null;
    try {
      const secRes = await pageRequest(`/api/sections/${encodeURIComponent(name)}`);
      if (secRes.ok) sectionsRaw = await secRes.json();
    } catch {
      sectionsRaw = null;
    }
    const rawEntries = Array.isArray(sectionsRaw)
      ? sectionsRaw
      : (sectionsRaw && typeof sectionsRaw === 'object' && Array.isArray(/** @type {any} */ (sectionsRaw).sections)
        ? /** @type {any} */ (sectionsRaw).sections
        : []);
    const needsMarkdown = rawEntries.some((s) =>
      s && typeof s === 'object'
      && normalizeSectionType(s.section_type ?? s.type)
      && !Array.isArray(s.blocks)
      && !Number.isInteger(s.start_block)
      && !Number.isInteger(s.block)
      && Number.isInteger(s.start_line));
    /** @type {string | null} */
    let sampleMd = null;
    if (needsMarkdown) {
      try {
        const mdRes = await pageRequest(`/api/sample/${encodeURIComponent(name)}`);
        if (mdRes.ok) sampleMd = await mdRes.text();
      } catch {
        sampleMd = null;
      }
    }
    const secIndex = buildSectionIndex(sampleMoveList, sectionsRaw, sampleMd);
    if (!secIndex) continue;
    const annotated = annotateMovesWithSections(sampleMoveList, secIndex);
    for (const st of secIndex.sectionTypes) {
      const seq = sectionMoveSequence(annotated, st);
      if (seq.length > 0) sectionRecords.push({ section_type: st, sequence: seq });
    }
  }
  return { allMoves, sectionStats: sectionTransitionStats(sectionRecords) };
}
/** @type {ReturnType<typeof mountInspector> | null} */
let inspector = null;
/** @type {HTMLElement | null} */
let inspectorEl = null;
/** @type {HTMLElement | null} */
let methodTextsEl = null;

/** IN-01/IN-06/D-218: mount legacy inspector & method texts inside Issues drawer (keeping Legend popover clean). */
function inspectorMount() {
  if (!inspectorEl) {
    inspectorEl = document.createElement('div');
    inspectorEl.className = 'inspector-mount';
    const issuesBody = ui.issuesDrawer?.querySelector('.drawer-body') ?? null;
    if (issuesBody) {
      issuesBody.append(inspectorEl);
      methodTextsEl = renderMethodTexts(document, genre);
      issuesBody.append(methodTextsEl);
    } else {
      ui.aside.prepend(inspectorEl);
      methodTextsEl = renderMethodTexts(document, genre);
      ui.legendMount.after(methodTextsEl);
    }
  }
  return inspectorEl;
}

/** OV-01/OV-03: render the minimap and the open-issues list; clicking a block issue selects and reveals its block. */
function mountIssues(/** @type {any} */ editor) {
  if (!issuesMount) {
    issuesMount = document.createElement('div');
    issuesMount.className = 'issues-mount';
    ui.minimap.after(issuesMount);
  }
  const liveOpts = liveAnalysisEnabled && !placementActive
    ? { supportFlags: liveSupportFlags, registerFlags: liveRegisterFlags }
    : {};
  refreshOverview({ minimapMount: ui.minimap, issuesMount, moves, blockCount: editor.view.state.doc.childCount, genre, ...liveOpts, onNavigate: (block) => {
    const view = editor.view;
    if (block >= view.state.doc.childCount) return;
    let pos = 0;
    for (let i = 0; i < block; i += 1) pos += view.state.doc.child(i).nodeSize;
    const sel = Selection.near(view.state.doc.resolve(pos + 1));
    view.dispatch(view.state.tr.setSelection(sel));
    view.focus();
    // OV-05: not scrollIntoView, which does nothing before the editor's first focus and ignores the sticky bar.
    revealBelowHeader(/** @type {HTMLElement | null} */ (view.nodeDOM(pos))?.getBoundingClientRect());
  } });
  // D-216: never spam "Unlabeled passage" entries in the calm UI.
  if (issuesMount) {
    for (const li of [...issuesMount.querySelectorAll('li')]) {
      if (/unlabeled passage/i.test(li.textContent ?? '')) li.remove();
    }
    const list = issuesMount.querySelector('ul, ol');
    if (list && list.children.length === 0) issuesMount.replaceChildren();
  }
}

/** AP-11: the version of the file each open document was read as (GET ETag), then last saved as. @type {WeakMap<object, string>} */
const versions = new WeakMap();

/**
 * @param {string} url @param {string} type @param {string} body @param {string} [ifMatch] AP-11 version
 * @returns {Promise<any>} throws `HTTP <status>: <reason>` (the server's `error` text when it gives one)
 */
async function put(url, type, body, ifMatch) {
  const res = await pageRequest(url, { method: 'PUT', headers: { 'content-type': type, ...(ifMatch ? { 'if-match': ifMatch } : {}) }, body });
  if (!res.ok) {
    const text = await res.text();
    let reason = text;
    let errBody = null;
    try {
      errBody = JSON.parse(text);
      reason = errBody?.error ?? text;
    } catch { /* plain text */ }
    throw Object.assign(new Error(`HTTP ${res.status}: ${reason}`), { status: res.status, body: errBody });
  }
  const data = await res.json();
  const headerSha = parseSha256Hex(res.headers.get('x-content-sha256'));
  if (headerSha && data && typeof data === 'object' && !('sha256' in data)) {
    data.sha256 = headerSha;
  }
  return data;
}

async function save() {
  if (!state.editor || !state.sample) return false;
  if (writingMode && liveAnalysisEnabled && !STATIC && !placementActive) {
    void writingMode.onSave({ blocks: extractWritingModeBlocks(state.editor.view.state.doc) });
  }
  return saveDoc(state.editor, state.sample, false);
}

/**
 * The one save path (Save button and ED-05 autosave). AP-08 refuses a read-only document; AP-09
 * (snapshot throws) refuses text that does not round-trip. One save at a time: a manual Save while
 * one runs does nothing; an autosave waits for it. Never rejects; true when the text was written.
 * @param {NonNullable<typeof state.editor>} editor @param {string} sample @param {boolean} auto
 * @param {{ force?: boolean }} [opts]
 */
async function saveDoc(editor, sample, auto, opts = {}) {
  const force = opts.force === true;
  if (STATIC) return false;
  if (saving && !auto && !force) return false;
  while (saving) await saving;
  if (state.editor !== editor) return false;
  if (editor.readOnly) { setStatus(`Not ${auto ? 'auto' : ''}saved: ${sample} is read-only`, true); return false; }
  if (force) {
    dropChoices();
  } else {
    // AP-12: after a 409 no PUT is sent until the writer reloads or overwrites.
    if (refused?.editor === editor && refused.clean) { setStatus(`${auto ? 'Autosave' : 'Save'} failed: not saved, ${sample} changed on disk since it was read; choose Reload`, true); return false; }
    if (refused?.editor === editor) { setStatus(`${auto ? 'Autosave' : 'Save'} failed: not saved, ${sample} changed on disk since it was read; choose Reload or Overwrite`, true); return false; }
  }
  saveGen += 1;
  const run = writeBoth(editor, sample, auto, { force });
  saving = run.then(() => {});
  updateSaveButton();
  const written = await run;
  saving = null;
  saveGen += 1;
  updateSaveButton();
  // ED-05: after a manual Save the autosave knows the saved text, so it sends no identical PUT.
  if (written !== false && !auto && autosave?.editor === editor) autosave.saved(written);
  return written !== false;
}

/** AP-12: the document whose save was refused (409) and the choice buttons, until one is taken; AP-13 `clean`: noticed on disk, Reload only. @type {{ editor: object, sample: string, clean?: boolean } | null} */
let refused = null;
/** @type {HTMLElement | null} */
let choicesEl = null;

function dropChoices() {
  refused = null;
  choicesEl?.remove();
  choicesEl = null;
}

/** AP-12: two plain buttons by the status text; no PUT for this document until one succeeds. @param {object} editor @param {string} sample */
function offerChoices(editor, sample, clean = false) {
  if (choicesEl && refused?.clean && !clean) dropChoices();
  refused = clean ? { editor, sample, clean } : { editor, sample };
  if (choicesEl) return;
  choicesEl = document.createElement('span');
  choicesEl.className = 'refused-choices';
  const button = (label, run) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = label;
    b.addEventListener('click', () => {
      if (choicesEl) for (const x of choicesEl.querySelectorAll('button')) x.disabled = true;
      run().catch((err) => setStatus(`${label} failed: ${err instanceof Error ? err.message : String(err)}`, true))
        .finally(() => { if (choicesEl) for (const x of choicesEl.querySelectorAll('button')) x.disabled = false; });
    });
    return b;
  };
  choicesEl.append(button('Reload from disk (discards my text)', () => reloadRefused()));
  if (!clean) choicesEl.append(button('Overwrite with my text (discards the change on disk)', () => overwriteRefused()));
  ui.status.after(choicesEl);
}

/** AP-12: reopen the document as the picker does (text, version, sidecar, labels); load drops the choices. */
async function reloadRefused() {
  if (!refused || refused.editor !== state.editor) return;
  await load(refused.sample);
}

/** AP-12: learn the file's present version (ETag, text unread), then PUT the typed text with it. */
async function overwriteRefused() {
  if (!refused || refused.editor !== state.editor) return;
  const { editor, sample } = refused;
  const res = await pageRequest(`/api/sample/${encodeURIComponent(sample)}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const version = res.headers.get('etag');
  await res.body?.cancel().catch(() => {});
  if (refused?.editor !== editor || state.editor !== editor) return;
  if (version) versions.set(editor, version);
  refused = null;
  const written = await saveDoc(/** @type {any} */ (editor), sample, false);
  if (written) { if (refused?.editor !== editor) dropChoices(); return; }
  // Refused again (409 re-offers itself) or for another reason (AP-09): the reason stays, the choices too.
  if (state.editor === editor && !refused) {
    refused = { editor, sample };
    setStatus(`${ui.status.textContent} — choose Reload or Overwrite`, true);
  }
}

/** AP-13: the text each open document was read as, then last saved as (unsaved edits differ). @type {WeakMap<object, string>} */
const cleanText = new WeakMap();
/** AP-13: counts saves started and finished; a check whose answer comes after a change is discarded. */
let saveGen = 0;
let checking = false;

/** ED-05 + AP-13 + D-216: mark unsaved edits; live analysis is routed through completed-sentence writingMode. */
function edited() {
  const editor = state.editor;
  if (editor && refused?.editor === editor && refused.clean) offerChoices(editor, refused.sample);
  if (ui.statusDot) ui.statusDot.dataset.state = 'dirty';
  autosave?.edited();
  if (!writingMode && liveAnalysisEnabled && !STATIC && !placementActive && liveAnalysisClient && editor && editor.parsed) {
    liveAnalysisClient.schedule(editor.view.state.doc);
  }
}

/** AP-13: pause between checks while visible, from `?watch=<ms>` (0 turns it off); default 5000 ms. Read at each tick. */
function watchDelay() {
  const v = new URLSearchParams(globalThis.location?.search ?? '').get('watch');
  const n = v === null ? 5000 : Number(v);
  return Number.isFinite(n) && n >= 0 ? n : 5000;
}

/** AP-13: ask for the open document's version (one GET, text unread); on a difference, AP-12's Reload (and Overwrite if edited). */
async function checkDisk() {
  const editor = state.editor;
  const sample = state.sample;
  if (STATIC || checking || saving || !editor || !sample || editor.readOnly || refused?.editor === editor) return;
  if (!versions.get(editor)) return;
  checking = true;
  const gen = saveGen;
  try {
    const res = await pageRequest(`/api/sample/${encodeURIComponent(sample)}`);
    const version = res.ok ? res.headers.get('etag') : null;
    await res.body?.cancel().catch(() => {});
    if (!version || version === versions.get(editor) || gen !== saveGen || saving || state.editor !== editor || refused?.editor === editor) return;
    let dirty = true;
    try { dirty = editor.getMarkdown() !== cleanText.get(editor); } catch { /* unreadable counts as edited */ }
    setStatus('Changed on disk', true);
    offerChoices(editor, sample, !dirty);
  } catch { /* network: no notice, the next check tries again */ } finally { checking = false; }
}

/** AP-13: check on focus, on becoming visible, and every watchDelay() ms while visible. */
function startWatch() {
  const tick = () => {
    const ms = watchDelay();
    if (ms === 0) return;
    if (document.visibilityState !== 'hidden') checkDisk();
    later(tick, ms);
  };
  // Under Node (the jsdom tests) the timer must not keep the process alive; a browser timer is a number.
  const later = (fn, ms) => { const t = setTimeout(fn, ms); /** @type {any} */ (t)?.unref?.(); };
  if (watchDelay() > 0) later(tick, watchDelay());
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
      checkDisk();
      void checkExternalChange();
    }
  });
  globalThis.addEventListener('focus', () => {
    checkDisk();
    void checkExternalChange();
  });
}

/** ED-05: pause before an autosave, from `?autosave=<ms>` (0 turns it off); default 1000 ms. */
function autosaveDelay() {
  const v = new URLSearchParams(globalThis.location?.search ?? '').get('autosave');
  const n = v === null ? 1000 : Number(v);
  return Number.isFinite(n) && n >= 0 ? n : 1000;
}
/** ED-05: the open document's autosave, bound to that editor and file. @type {{ editor: object, edited: () => void, saved: (text: string) => void, close: () => Promise<void> } | null} */
let autosave = null;

/**
 * ED-05: debounced, serialized autosave of one open document through saveDoc. A failed or refused
 * write throws inside createAutosave, so the state stays dirty and the next edit retries.
 * @param {NonNullable<typeof state.editor>} editor @param {string} sample @param {string} loaded
 */
function startAutosave(editor, sample, loaded) {
  const delayMs = autosaveDelay();
  if (STATIC || delayMs === 0) return null;
  let clean = loaded;
  let failures = 0;
  const auto = createAutosave({
    delayMs,
    // A text that cannot be read (AP-09) never equals the last written one, so it is always tried.
    getMarkdown: () => { try { return editor.getMarkdown(); } catch { failures += 1; return `\0unreadable ${failures}`; } },
    write: async (text) => {
      if (text === clean && !editor.readOnly) return setStatus(`Saved ${sample} (no changes)`);
      if (!(await saveDoc(editor, sample, true))) throw new Error('autosave failed');
      clean = text;
    },
  });
  return {
    editor,
    saved: (text) => { clean = text; },
    edited: () => {
      if (!/^Unsaved/.test(ui.status.textContent ?? '')) setStatus(`Unsaved changes in ${sample} (autosave after a pause)`);
      auto.schedule();
    },
    close: async () => { await auto.flush().catch(() => {}); auto.dispose(); },
  };
}

/**
 * AP-07: one snapshot, two atomic writes, the text first. If the second fails or never happens, the
 * file holds the new text beside the older sidecar; the next open matches what it can by content
 * and place, and the next Save writes both. Never rejects; the written Markdown, or false.
 * AP-11 / AP-02: sends the document's version as If-Match (omitted when `opts.force` is true);
 * a 409 (changed on disk) writes nothing and surfaces the external-change banner.
 * @param {NonNullable<typeof state.editor>} editor @param {string} sample @param {boolean} [auto]
 * @param {{ force?: boolean }} [opts]
 * @returns {Promise<string | false>}
 */
async function writeBoth(editor, sample, auto = false, opts = {}) {
  const name = encodeURIComponent(sample);
  const blocked = sidecarBlocked;
  const ifMatch = opts.force
    ? undefined
    : (versions.get(editor) ?? (docSha256s.get(editor) ? `"${docSha256s.get(editor)}"` : undefined));
  let saved;
  /** @type {import('../src/index.js').Snapshot} */
  let snap;
  try {
    snap = editor.snapshot();
    saved = await put(`/api/sample/${name}`, 'text/markdown; charset=utf-8', snap.markdown, ifMatch);
    if (saved.version) versions.set(editor, saved.version);
    const savedSha = extractSampleSha256(null, saved);
    if (savedSha) docSha256s.set(editor, savedSha);
    cleanText.set(editor, snap.markdown);
    externalChangeState = null;
    syncDocumentIoBar();
    void refreshRecentFiles();
  } catch (err) {
    setStatus(`${auto ? 'Autosave' : 'Save'} failed: ${err instanceof Error ? err.message : String(err)}`, true);
    if (/** @type {any} */ (err)?.status === 409) {
      const errBody = /** @type {any} */ (err)?.body;
      if (errBody && (errBody.error === 'external_change' || errBody.code === 'external_change')) {
        const expected = parseSha256Hex(errBody.expected_sha256) ?? docSha256s.get(editor);
        if (expected) {
          try {
            const current = errBody.current_sha256 === null ? null : parseSha256Hex(errBody.current_sha256);
            const status = current === null ? 'missing' : 'changed';
            externalChangeState = validateExternalChange({
              name: sample,
              status,
              expected_sha256: expected,
              current_sha256: current,
              mtime_ns: status === 'missing' ? null : (typeof errBody.mtime_ns === 'number' ? errBody.mtime_ns : null),
            });
            syncDocumentIoBar();
          } catch { /* ignore invalid 409 metadata */ }
        }
      }
      offerChoices(editor, sample);
    }
    return false;
  }
  try {
    if (blocked) throw new Error(`the stored ones could not be read at open: ${blocked}`);
    if (snap.sidecar === null) throw new Error(snap.sidecarError ?? 'no ids');
    const ids = await put(`/api/sidecar/${name}`, 'application/json', snap.sidecar);
    setStatus(`Saved ${saved.saved} (${saved.bytes} bytes)${ids.kept ? `; the unreadable id file is kept as ${ids.kept}` : ''}`);
  } catch (err) {
    setStatus(`Text of ${saved.saved} saved (${saved.bytes} bytes), but the block ids were not saved: ${err instanceof Error ? err.message : String(err)}`, true);
  }
  return snap.markdown;
}

function toggleSource() {
  if (!state.editor) return;
  if (!state.editor.parsed) return setStatus('This document can only be shown as source text', true);
  try {
    if (state.editor.isSourceView()) {
      state.editor.showRich();
      setStatus('Rich view');
    } else {
      dismissActiveProposal();
      state.editor.showSource();
      setStatus('Source view (raw Markdown, byte-for-byte)');
    }
    updateSourceButton();
    if (!STATIC && !placementActive && state.editor.view) {
      state.editor.view.dispatch(state.editor.view.state.tr.setMeta('demo:sourceView', state.editor.isSourceView()));
    }
  } catch (err) {
    setStatus(`Cannot leave source view: ${err instanceof Error ? err.message : String(err)}`, true);
  }
}

/** Mod-Shift-m anywhere on the page: same as the Source view button (inert under the link dialog). */
function onSourceShortcut(event) {
  const mod = /Mac|iP(hone|ad|od)/.test(navigator.platform) ? event.metaKey : event.ctrlKey;
  if (!mod || !event.shiftKey || event.altKey || event.key.toLowerCase() !== 'm') return;
  event.preventDefault();
  if (event.repeat || !byId('link-dialog').hidden) return;
  toggleSource();
}

async function init() {
  try {
    // legend.json stays the provisional-marking record (and a report folder's own override);
    // its colours are no longer read. The genre file drives panel and overlay colours.
    const legend = await getJson('/api/legend');
    if (legend.provisional !== true) setStatus('Legend is not marked provisional', true);
    genre = await getJson('/api/genre');
    renderLegend();
    for (const name of OVERLAYS) {
      const option = document.createElement('option');
      option.value = name;
      option.textContent = name;
      ui.overlaySelect.append(option);
    }
    ui.overlaySelect.value = overlayName;
    const listing = await getJson('/api/samples');
    // AP-14: recorded names still listed come first (newest first); unlisted ones are dropped.
    const recent = readRecent();
    const kept = recent.filter((x) => listing.samples.includes(x));
    if (kept.length !== recent.length) writeRecent(kept);
    const ordered = [...kept, ...listing.samples.filter((x) => !kept.includes(x))];
    for (const name of ordered) {
      const option = document.createElement('option');
      option.value = name;
      option.textContent = name;
      ui.samples.append(option);
    }
    if (!listing.samples.length) {
      setStatus('No .md samples in the demo folder', true);
      void refreshRecentFiles();
      return;
    }
    const loadedSamples = await loadSampleMoves(listing.samples);
    sampleMoves = loadedSamples.allMoves;
    sampleSectionStats = loadedSamples.sectionStats;
    sampleStats = transitionStats(sampleMoves.map(moveSequence));
    ui.samples.addEventListener('change', () => {
      load(ui.samples.value).catch((err) => setStatus(`Load failed: ${err.message}`, true));
    });
    ui.save?.addEventListener('click', () => { save(); });
    // ED-05: typing in the source view counts as an edit too.
    ui.root.addEventListener('input', (event) => {
      if (/** @type {HTMLElement} */ (event.target).matches?.('textarea')) edited();
    });
    ui.source.addEventListener('click', toggleSource);
    document.addEventListener('keydown', onSourceShortcut);
    if (ui.cleanBtn) {
      ui.overlay.addEventListener('click', () => {
        if (!overlayOn) toggleOverlay();
      });
      ui.cleanBtn.addEventListener('click', () => {
        if (overlayOn) toggleOverlay();
      });
    } else {
      ui.overlay.addEventListener('click', toggleOverlay);
    }
    ui.legendToggleBtn?.addEventListener('click', () => toggleCalmPopover(ui.legendToggleBtn, ui.legendPopover));
    ui.filtersToggleBtn?.addEventListener('click', () => toggleCalmPopover(ui.filtersToggleBtn, ui.filtersPopover));
    ui.issuesDrawerBtn?.addEventListener('click', () => toggleCalmPopover(ui.issuesDrawerBtn, ui.issuesDrawer));
    ui.sourcesDrawerBtn?.addEventListener('click', () => toggleCalmPopover(ui.sourcesDrawerBtn, ui.sourcesDrawer));
    ui.settingsDrawerBtn?.addEventListener('click', () => toggleCalmPopover(ui.settingsDrawerBtn, ui.settingsDrawer));
    for (const closeBtn of document.querySelectorAll('[data-close-popover]')) {
      closeBtn.addEventListener('click', () => closeAllCalmPopovers());
    }
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') closeAllCalmPopovers();
    });
    if (ui.themeToggleBtn) {
      const syncThemeBtn = () => {
        const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
        ui.themeToggleBtn?.setAttribute('aria-pressed', String(isDark));
        if (ui.themeToggleBtn) ui.themeToggleBtn.textContent = isDark ? 'Light' : 'Dark';
      };
      syncThemeBtn();
      ui.themeToggleBtn.addEventListener('click', () => {
        const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
        document.documentElement.setAttribute('data-theme', next);
        syncThemeBtn();
      });
    }
    ui.exportContextBtn?.addEventListener('click', () => {
      const willOpen = ui.exportDrawer ? ui.exportDrawer.hidden : true;
      if (ui.exportDrawer) toggleCalmPopover(ui.exportContextBtn, ui.exportDrawer);
      if (willOpen) void handleExportLlmContext();
    });
    ui.granularity.addEventListener('change', selectGranularity);
    ui.overlaySelect.addEventListener('change', selectOverlay);
    // D-218: single-clicking any highlighted sentence opens the calm detail popover (zero selection required).
    ui.root.addEventListener('click', (event) => {
      const target = /** @type {HTMLElement | null} */ (event.target);
      const span = target?.closest?.('.sentence-signal[data-sentence-id]');
      if (!span) return;
      const sentId = span.getAttribute('data-sentence-id');
      if (!sentId) return;
      const entry = sentenceOverlayById.get(sentId);
      if (entry) openSentenceDetailPopover(entry);
    });
    globalThis.window?.addEventListener?.('resize', () => {
      if (state.editor) {
        renderLeftMarginPills(state.editor);
        renderParagraphGuidingNotes(state.editor);
      }
    }, { passive: true });
    await probeLiveAnalysis();
    await probeProposals();
    void probeSettingsPanel();
    void probeEditLog();
    await load(ordered[0]);
    startWatch();
  } catch (err) {
    setStatus(`Demo failed: ${err instanceof Error ? err.message : String(err)}`, true);
  }
}

/** DE-17: the placement palette's custom properties; `?theme=dark` / `?theme=light` forces one, else prefers-color-scheme. */
function applyPalette() {
  const style = document.createElement('style');
  style.id = 'palette-css';
  style.textContent = paletteCss();
  document.head.append(style);
  const theme = themeFromSearch(globalThis.location?.search ?? '');
  if (theme) document.documentElement.setAttribute('data-theme', theme);
}

applyPalette();
init();
