// @ts-check
// ED-01: Milkdown editor over docmodel's schema.
// createEditor is the production entry for the app shell; unwired by design until the Tauri
// shell row wires it.
import {
  Editor, rootCtx, defaultValueCtx, schemaCtx, nodesCtx, marksCtx, prosePluginsCtx,
  nodeViewCtx, markViewCtx, editorViewCtx, SchemaReady, parserTimerCtx, serializerTimerCtx,
  editorStateTimerCtx, editorViewOptionsCtx,
} from '@milkdown/core';
import { createTimer } from '@milkdown/ctx';
import {
  schema, parseMarkdown, serializeMarkdown, overlayPlugin, idPlugin, referencePlugin, openMarkdown, assignIds,
  buildSidecar, parseSidecar, reattachIds, serializeSidecar, currentProvenance, provenanceKey,
} from 'docmodel';
import { Plugin } from '@milkdown/prose/state';
import { history, undo as pmUndo, closeHistory } from '@milkdown/prose/history';
import { views } from './render.js';
import { proposalRequestKeymap } from './request.js';
import { parseKeepingIds, sourceView } from './source.js';
import { pastePlugin } from './paste.js';
import { tableKeymap } from './table.js';
import { formatKeymap, headingKeymap, headingInputRule, blockInputRules, inlineInputRules, escapeKeymap } from './format.js';
import { undoStepPlugin } from './undostep.js';
import { nameCleanupPlugin } from './xref.js';

const DocmodelSchemaReady = createTimer('DocmodelSchemaReady');

/**
 * Milkdown always builds its own Schema from nodesCtx/marksCtx. We feed it docmodel's specs so
 * that build succeeds, then replace schemaCtx with docmodel's own Schema instance before the
 * parser, serializer and editor state read it; documents from parseMarkdown therefore belong
 * to the editor's schema (same object, same node/mark names and attrs).
 * @type {import('@milkdown/ctx').MilkdownPlugin}
 */
const docmodelSchema = (ctx) => {
  ctx.record(DocmodelSchemaReady);
  return async () => {
    await ctx.wait(SchemaReady);
    ctx.set(schemaCtx, schema);
    ctx.done(DocmodelSchemaReady);
    return () => ctx.clearTimer(DocmodelSchemaReady);
  };
};

/** @param {import('orderedmap').default<any>} om @returns {[string, any][]} */
const entries = (om) => { /** @type {[string, any][]} */ const out = []; om.forEach((k, v) => out.push([k, v])); return out; };

/** @param {unknown} err */
const reasonOf = (err) => (err instanceof Error ? err.message : String(err));

/**
 * Build a Milkdown editor in `root` holding `markdown`, parsed by docmodel.
 * One document in memory; no corpus loop.
 * FM-01: Mod-b/i/e/k format the selection (formatKeymap); `onLinkRequest(text)` supplies a link href.
 * FM-02: Mod-1..6 set/toggle heading level; `#`..`######` + space at paragraph start makes a heading.
 * FM-04: `*x*`, `_x_`, `**x**`, `__x__`, `` `x` `` convert live (inlineInputRules).
 * BH-01: Tab/Shift-Tab move between table cells (Tab at the last cell adds a row); table.js.
 * FM-06: Backspace right after an input rule restores the typed text (escapeKeymap).
 * FM-05: paste converts Markdown text / HTML to schema content; plain text stays literal (pastePlugin).
 * UX-03: when `onRequest` is given, Mod-Shift-p on a selection calls it (proposalRequestKeymap).
 * AP-08: opens through openMarkdown. When `readOnly`, no transaction changes the document and
 * getMarkdown returns `markdown` itself; `warnings` says why. When the source has no document
 * (`parsed` false) it is shown as plain read-only text in the source view.
 * AP-07: `sidecar` is the text of the stored sidecar file; its block ids are in the first state. A
 * malformed or unsupported one is a warning and the blocks get fresh ids. `snapshot` gives the text
 * to save with the sidecar that describes exactly that text (null plus the reason when none can be
 * made). The sidecar's genre, links and provenance are kept as recorded, also entries whose block
 * is gone: their readers skip an unknown id (docmodel resolveLinks).
 * DM-09: referencePlugin keeps text typed or pasted inside a footnote reference out of its label.
 * `serialize` is openMarkdown's test seam; no production caller.
 * BH-05 (A167): `docDir` is the document's folder as an absolute POSIX path; pasted/dropped image
 * paths inside it or beside it become relative (paste.js relativeImagePath). Omitted: paths kept.
 * No production caller passes it yet (the app shell / Tauri path source, BH-05 open).
 * @typedef {{ markdown: string, sidecar: string | null, sidecarError: string | null }} Snapshot
 * @param {{ root: HTMLElement, markdown: string, sidecar?: string | null, serialize?: (doc: import('prosemirror-model').Node) => string, onRequest?: (req: { from: number, to: number, text: string }) => void, onLinkRequest?: (text: string, current?: { href: string, title: string | null }) => string | null | undefined | Promise<string | null | undefined>, docDir?: string | null }} opts
 * @returns {Promise<{ editor: Editor, view: import('prosemirror-view').EditorView, readOnly: boolean, parsed: boolean, warnings: string[], getMarkdown: () => string, snapshot: () => Snapshot, destroy: () => Promise<void>, showSource: () => void, showRich: () => void, isSourceView: () => boolean }>}
 */
export async function createEditor({ root, markdown, sidecar = null, serialize, onRequest, onLinkRequest, docDir = null }) {
  /** @type {{ isSourceView: () => boolean } | null} */
  let srcRef = null;
  const opened = openMarkdown(markdown, { serialize });
  const { readOnly } = opened;
  const parsed = opened.doc !== null;
  const warnings = [...opened.warnings];
  /** @type {ReturnType<typeof parseSidecar> | null} */
  let stored = null;
  if (sidecar !== null) {
    try { stored = parseSidecar(sidecar); } catch (err) {
      warnings.push(`Block ids were not restored, the blocks have new ones (${reasonOf(err)})`);
    }
  }
  const blank = opened.doc ?? parseMarkdown('');
  const doc = stored && parsed ? reattachIds(blank, stored).doc : assignIds(blank);
  const { nodeViews, markViews } = views(root.ownerDocument);
  const editor = await Editor.make()
    .config((ctx) => {
      ctx.set(rootCtx, root);
      ctx.set(nodesCtx, entries(schema.spec.nodes));
      ctx.set(marksCtx, entries(schema.spec.marks));
      for (const t of [parserTimerCtx, serializerTimerCtx, editorStateTimerCtx]) {
        ctx.update(t, (xs) => [...xs, DocmodelSchemaReady]);
      }
      ctx.set(defaultValueCtx, { type: 'json', value: doc.toJSON() });
      ctx.update(editorViewOptionsCtx, (o) => ({ ...o, editable: () => !readOnly }));
      ctx.update(prosePluginsCtx, (xs) => [
        // `editable` stops input events only; commands and other callers dispatch directly.
        ...(readOnly ? [new Plugin({ filterTransaction: (tr) => !tr.docChanged })] : []),
        // FM-06: before every other Backspace binding (including Milkdown's base keymap).
        escapeKeymap({ isRich: () => !srcRef?.isSourceView() }),
        ...xs, history(), undoStepPlugin(), overlayPlugin(), referencePlugin(), idPlugin(), nameCleanupPlugin(),
        formatKeymap({ isRich: () => !srcRef?.isSourceView(), onLinkRequest }),
        headingKeymap({ isRich: () => !srcRef?.isSourceView() }),
        tableKeymap({ isRich: () => !srcRef?.isSourceView() }),
        headingInputRule({ isRich: () => !srcRef?.isSourceView() }),
        ...blockInputRules({ isRich: () => !srcRef?.isSourceView() }),
        inlineInputRules({ isRich: () => !srcRef?.isSourceView() }),
        pastePlugin({ isRich: () => !srcRef?.isSourceView(), docDir }),
        ...(onRequest ? [proposalRequestKeymap({ onRequest })] : []),
      ]);
      ctx.update(nodeViewCtx, (xs) => [...xs, .../** @type {any[]} */ (nodeViews)]);
      ctx.update(markViewCtx, (xs) => [...xs, .../** @type {any[]} */ (markViews)]);
    })
    .use(docmodelSchema)
    .create();
  const view = editor.ctx.get(editorViewCtx);
  // ED-04: while in source view, getMarkdown returns the textarea text verbatim.
  const src = sourceView(root, () => editor.ctx.get(editorViewCtx), { readOnlyText: readOnly ? markdown : null, parsed });
  srcRef = src;
  if (!parsed) src.showSource();
  const getMarkdown = () => (readOnly ? markdown
    : src.text() ?? serializeMarkdown(editor.ctx.get(editorViewCtx).state.doc));
  /** AP-09: source text that openMarkdown would open read-only or refuse is not taken in. */
  const checkSource = (/** @type {string} */ text) => {
    let opened;
    try { opened = openMarkdown(text, { serialize }); } catch (err) { throw new Error(`the source text cannot be opened (${reasonOf(err)})`); }
    if (opened.readOnly) throw new Error(`the source text does not round-trip; it is kept here, fix it or undo (${opened.warnings.join('; ')})`);
  };
  /** @returns {Snapshot} throws when the source view holds text that does not round-trip */
  const snapshot = () => {
    const text = getMarkdown();
    if (readOnly) return { markdown: text, sidecar: null, sidecarError: 'the document is read-only' };
    if (src.isSourceView()) checkSource(text);
    try {
      // From the saved text, not the rich document: Markdown drops e.g. an empty paragraph.
      const saved = src.isSourceView() ? src.read(text)
        : parseKeepingIds(text, editor.ctx.get(editorViewCtx).state.doc);
      return { markdown: text, sidecar: serializeSidecar({ ...stored, ...buildSidecar(saved) }), sidecarError: null };
    } catch (err) {
      return { markdown: text, sidecar: null, sidecarError: reasonOf(err) };
    }
  };
  return {
    editor,
    view,
    readOnly,
    parsed,
    warnings,
    getMarkdown,
    snapshot,
    showSource: src.showSource,
    showRich: () => {
      const text = readOnly || !parsed ? null : src.text();
      if (text !== null) checkSource(text); // throws: stay in source view, text kept
      src.showRich();
    },
    isSourceView: src.isSourceView,
    destroy: async () => { src.remove(); await editor.destroy(); },
  };
}

/**
 * Collect unique non-empty block ids touched by [from, to] in `doc`, in document order.
 * @param {import('prosemirror-model').Node} doc
 * @param {number} from
 * @param {number} to
 * @returns {string[]}
 */
function touchedBlockIds(doc, from, to) {
  /** @type {Set<string>} */
  const ids = new Set();
  const lo = Math.max(0, Math.min(from, doc.content.size));
  const hi = Math.max(lo, Math.min(to, doc.content.size));
  doc.nodesBetween(lo, hi, (node) => {
    const id = node.type.spec.attrs && 'id' in node.type.spec.attrs ? node.attrs.id : null;
    if (typeof id === 'string' && id.length > 0) ids.add(id);
    return !node.isTextblock;
  });
  if (ids.size === 0 && doc.content.size > 0) {
    const $pos = doc.resolve(lo);
    for (let d = $pos.depth; d >= 1; d -= 1) {
      const node = $pos.node(d);
      const id = node.type.spec.attrs && 'id' in node.type.spec.attrs ? node.attrs.id : null;
      if (typeof id === 'string' && id.length > 0) {
        ids.add(id);
        break;
      }
    }
  }
  return [...ids];
}

/**
 * UX-04: replace [from, to) with candidate `text` in one undoable transaction. closeHistory makes
 * each accept its own undo step even when accepts follow each other within history's group delay.
 * When `provenance` (`{ run, kind? }`) is supplied, updates affected blocks' docmodel provenance
 * in the same single-undo-step transaction (EL-02 / I7).
 * @param {{ view: import('prosemirror-view').EditorView }} ed
 * @param {{ from: number, to: number, text: string, provenance?: { run: string, kind?: 'machine' | 'machine-edited' } | null }} proposal
 * @returns {boolean} false, and no change, for a bad range or a read-only document (AP-08)
 */
export function acceptProposal({ view }, { from, to, text, provenance = null }) {
  if (view.editable === false) return false;
  const { state } = view;
  if (!(0 <= from && from <= to && to <= state.doc.content.size)) return false;
  const tr = text ? state.tr.insertText(text, from, to) : state.tr.delete(from, to);
  tr.setMeta('proposalAccept', true);
  if (provenance && typeof provenance.run === 'string' && provenance.run.trim()) {
    const run = provenance.run.trim();
    const kind = provenance.kind === 'machine-edited' ? 'machine-edited' : 'machine';
    const endPos = text ? from + text.length : from;
    const ids = touchedBlockIds(tr.doc, from, endPos);
    if (ids.length > 0) {
      const touched = new Set(ids);
      const restored = [
        ...currentProvenance(state).filter((e) => !touched.has(e.node)),
        ...ids.map((node) => ({ node, kind, run })),
      ];
      tr.setMeta(provenanceKey, { restore: restored });
    }
  }
  view.dispatch(closeHistory(tr).scrollIntoView());
  return true;
}

/**
 * UX-04: undo the last history step (one accepted proposal). Unwired by design until UX-02.
 * @param {{ view: import('prosemirror-view').EditorView }} ed
 * @returns {boolean} false when there is nothing to undo
 */
export function undo({ view }) {
  return pmUndo(view.state, view.dispatch);
}
export { linkAt, setLink, removeLink } from './link.js';
export { insertFigure, setCaption, figureNumbers } from './figure.js';
export { insertFigureRef, setFigureName, figureRefs, tableRefs, sectionRefs, insertTableRef, insertSectionRef,
  setTableName, setSectionName, detachedNames, duplicateNames, nameCleanupPlugin, namedTargets } from './xref.js';
export { sectionNumbers } from './sections.js';
export { insertFootnote, deleteFootnote, footnoteDefinitionFor, footnoteReferencesFor, goToFootnote, footnoteLabelAt } from './footnote.js';
export { insertSectionTemplate } from './template.js';
export { renderDiff } from './diff.js';
export { showProposal } from './proposal.js';
export { proposalRequestKeymap } from './request.js';
export { formatKeymap, headingKeymap, headingInputRule, blockInputRules, inlineInputRules, escapeKeymap } from './format.js';
// RE-02: DEFAULT_VIEWPORT_MARGIN, normalizeViewport, setSignalViewport, selectedSignalViewport are
// unwired by design until AP-01 / app shell binds scroll viewport coordinates to setSignalViewport.
// RE-03: SECTION_MARKERS is unwired from any live producer by design until G-05 is unparked (D-195).
export { signalDecorations, signalDecorationsPlugin, DEFAULT_WEAK_BELOW, DEFAULT_OFF_SHORTCUT,
  signalOverlayKey, toggleSignalOverlay, isSignalOverlayOn, OVERLAYS, DEFAULT_OVERLAY, setSignalOverlay,
  selectedSignalOverlay, GRANULARITIES, DEFAULT_GRANULARITY, setSignalGranularity,
  selectedSignalGranularity, FITS, SECTION_MARKERS, setSignals, updateSignalOverlay, DEFAULT_VIEWPORT_MARGIN,
  normalizeViewport, setSignalViewport, selectedSignalViewport } from './decorations.js';
export { analysisRequestPlugin } from './analysis.js';
export { pastePlugin, looksLikeMarkdown } from './paste.js';
export { legendCss, renderLegendPanel } from './legend.js';
export { insertTable, addRowBefore, addRowAfter, deleteRow, addColumnBefore, addColumnAfter, deleteColumn,
  nextCell, previousCell, tableKeymap, tableNumbers } from './table.js';
export { provenanceMarksPlugin, toggleProvenanceMarks, areProvenanceMarksOn, provenanceMarksKey,
  DEFAULT_PROVENANCE_SHORTCUT } from './provenance-marks.js';
// IA-05: unwired by design until AP-01 / app shell installs provenancePlugin and wires onEntry to the edit-log store.
export { editLogHookKey, EDIT_LOG_ACTIONS, editLogHookPlugin, assertProvenanceChangesLogged } from './edit-log.js';
// IA-04: unwired by design until AP-01 / app shell connects onSelectionChange to the propose-rewrite action and signal inspector.
export { selectionHookKey, selectionSnapshot, selectionHookPlugin } from './selection.js';
// AP-05 / CE-03 / LY-08: unwired by design until AP-01 / demo wiring mounts the read-only debug panel.
export { validateDebugPanel, renderDebugPanel, mountCollapsibleDebugPanel } from './debug-panel.js';
// AP-04: unwired by design until AP-01 / demo wiring mounts the Stage-1 settings panel.
export {
  SETTINGS_SCHEMA_VERSION,
  VALID_THEMES,
  VALID_PERFORMANCE_TIERS,
  VALID_GRANULARITIES,
  validateSettings,
  renderSettingsPanel,
  mountCollapsibleSettingsPanel,
} from './settings-panel.js';
// AP-03: unwired by design until AP-01 / demo wiring mounts the Stage-1 genre selector.
export {
  GENRE_STORE_SCHEMA_VERSION,
  GENRE_RESOLUTION_STATUSES,
  validateGenreCatalogEntry,
  validateGenreCatalog,
  validateDocumentGenreSelection,
  validateResolvedDocumentGenre,
  resolveDocumentGenre,
  renderGenreSelector,
  mountGenreSelector,
} from './genre-selector.js';
// AP-02: unwired from editor/demo/app.js by design until R313/A870 merges and a follow-up lane mounts #document-io-bar-host.
export {
  RECENT_FILES_SCHEMA_VERSION,
  EXTERNAL_CHANGE_STATUSES,
  validateRecentFiles,
  validateExternalChange,
  renderDocumentIoBar,
  mountDocumentIoBar,
} from './document-io-bar.js';
// D-216 Milestone N1 / D-217: framework-free completed-sentence-only writing-mode engine
// (wired into editor/demo/live-analysis.js, editor/demo/app.js, and obsidian-plugin/src/writing-mode.ts).
export {
  SENTENCE_STATES,
  WRITING_MODE_TRIGGERS,
  DEFAULT_TIMINGS,
  splitCompletedSentences,
  countWords,
  endsWithCompletedSentenceBoundary,
  endsWithTerminalPunctuation,
  createWritingModeController,
} from './writing-mode.js';
// D-217: single shared framework-free UX policy core over stw.signal/v2
// (wired into editor/demo/live-analysis.js and obsidian-plugin/src/{signals,client}.ts).
export {
  DEFAULT_BACKEND_URL,
  LoopbackGuardError,
  assertLoopbackUrl,
  ROLE_SPECS,
  MARK_SPECS,
  DEFAULT_ROLE_HIGH_CONFIDENCE,
  LEGEND_CONFIDENCE_KEY,
  LEGEND_SPEC,
  getLegendSpec,
  getRoleSpec,
  resolveRoleSpec,
  getMarkSpec,
  FORBIDDEN_I8_RE,
  FORBIDDEN_D197_RE,
  RAW_FLOAT_RE,
  isNonDirectiveText,
  sanitizeObjectiveText,
  hasRawFloat,
  formatConfidenceTier,
  formatPercent,
  GUIDING_NOTE_PRIORITY,
  makePairKey,
  flattenBatchSignals,
  extractParagraphRole,
  selectParagraphGuidingNote,
  extractAllIssues,
  extractSourceItems,
} from './ux-core.js';
