// @ts-check
// BH-08 slice 1 (A181): a row of buttons above the editor that calls the block commands exported
// from src/index.js, unchanged. A button is disabled while its command, asked without dispatch,
// refuses at the cursor; after a press the focus is back in the editor. Served demo only: app.js
// does not mount it on the static placement page (build-static.js).
import { insertTable, addRowAfter, addColumnAfter, deleteRow, deleteColumn, insertFigure, insertFootnote, goToFootnote, deleteFootnote, footnoteLabelAt } from '../src/index.js';
import { mountXrefBar } from './xref-bar.js';

/**
 * @typedef {import('prosemirror-state').Command} Command
 * @typedef {{ id: string, label: string, title: string, command: Command | null, ask?: true }} BarButton
 */
/**
 * BH-04 (A189): delete the footnote at the caret (footnoteLabelAt, src/footnote.js) by label; no
 * confirmation, one undo step. Refuses where the caret is at no footnote.
 * @type {Command}
 */
function deleteFootnoteAtCaret(state, dispatch) {
  const label = footnoteLabelAt(state);
  return label !== null && deleteFootnote(label)(state, dispatch);
}

/** `command` null: asked from the figure dialog; the button is enabled while insertFigure applies. */
export const INSERT_BUTTONS = /** @type {BarButton[]} */ ([
  { id: 'insert-table', label: 'Table', title: 'Insert a table (3 columns by 2 rows)', command: insertTable(2, 3) },
  { id: 'add-row', label: 'Row below', title: 'Add a row below', command: addRowAfter },
  { id: 'add-column', label: 'Column right', title: 'Add a column to the right', command: addColumnAfter },
  { id: 'delete-row', label: 'Delete row', title: 'Delete this row', command: deleteRow },
  { id: 'delete-column', label: 'Delete column', title: 'Delete this column', command: deleteColumn },
  { id: 'insert-figure', label: 'Figure…', title: 'Insert a figure (path and caption)', command: null, ask: true },
  { id: 'insert-footnote', label: 'Footnote', title: 'Insert a footnote', command: insertFootnote() },
  { id: 'goto-footnote', label: 'Go to footnote', title: 'Jump between a footnote reference and its text', command: goToFootnote },
  { id: 'delete-footnote', label: 'Delete footnote', title: 'Delete this footnote: every reference and its text (Ctrl+Z restores it)', command: deleteFootnoteAtCaret },
]);

/** Probe for the figure button: insertFigure refuses by position only, not by path. */
const figureProbe = insertFigure('x');

/** @param {Document} doc @param {string} tag @param {Record<string, string>} [attrs] @param {string} [text] */
const el = (doc, tag, attrs = {}, text) => {
  const e = doc.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

/**
 * The figure dialog, built like the link dialog (app.js requestLink): OK/Enter resolves the trimmed
 * path and caption, Cancel / Escape / an empty path / a press outside resolve null; Tab wraps.
 * @param {HTMLElement} dialog @returns {Promise<{ src: string, caption: string | null } | null>}
 */
function askFigure(dialog) {
  const doc = /** @type {Document} */ (dialog.ownerDocument);
  const form = /** @type {HTMLFormElement} */ (dialog.querySelector('form'));
  const path = /** @type {HTMLInputElement} */ (doc.getElementById('figure-path'));
  const caption = /** @type {HTMLInputElement} */ (doc.getElementById('figure-caption'));
  const cancel = /** @type {HTMLElement} */ (doc.getElementById('figure-cancel'));
  path.value = ''; caption.value = '';
  dialog.hidden = false;
  path.focus();
  return new Promise((resolve) => {
    /** @param {{ src: string, caption: string | null } | null} v */
    const done = (v) => {
      form.removeEventListener('submit', onSubmit);
      cancel.removeEventListener('click', onCancel);
      dialog.removeEventListener('keydown', onKey);
      doc.removeEventListener('mousedown', onOutside, true);
      dialog.hidden = true;
      resolve(v);
    };
    const ok = () => { const src = path.value.trim(); done(src ? { src, caption: caption.value.trim() || null } : null); };
    /** @param {Event} e */
    const onSubmit = (e) => { e.preventDefault(); ok(); };
    const onCancel = () => done(null);
    /** @param {KeyboardEvent} e */
    const onKey = (e) => {
      if (e.key === 'Escape') { e.preventDefault(); done(null); return; }
      if (e.key === 'Enter' && e.target !== cancel) { e.preventDefault(); ok(); return; }
      if (e.key !== 'Tab') return;
      if (e.target === (e.shiftKey ? path : cancel)) { e.preventDefault(); (e.shiftKey ? cancel : path).focus(); }
    };
    /** @param {MouseEvent} e */
    const onOutside = (e) => { if (!dialog.contains(/** @type {Node} */ (e.target))) done(null); };
    form.addEventListener('submit', onSubmit);
    cancel.addEventListener('click', onCancel);
    dialog.addEventListener('keydown', onKey);
    doc.addEventListener('mousedown', onOutside, true);
  });
}

/**
 * Mount the bar before `before` and the figure dialog at the end of the body.
 * @param {HTMLElement} before
 * @param {() => { view: import('prosemirror-view').EditorView, readOnly: boolean, parsed: boolean, isSourceView: () => boolean } | null} current
 * @returns {{ refresh: () => void }}
 */
export function mountInsertBar(before, current) {
  const doc = /** @type {Document} */ (before.ownerDocument);
  const bar = el(doc, 'div', { id: 'insert-bar', class: 'insert-bar', role: 'toolbar', 'aria-label': 'Insert' });
  /** @type {Map<string, HTMLButtonElement>} */
  const buttons = new Map();
  for (const b of INSERT_BUTTONS) {
    const btn = /** @type {HTMLButtonElement} */ (el(doc, 'button', { id: b.id, type: 'button', title: b.title }, b.label));
    btn.disabled = true;
    // Keep the editor's selection: a pointer press does not take the focus from it.
    btn.addEventListener('mousedown', (e) => e.preventDefault());
    btn.addEventListener('click', () => press(b));
    buttons.set(b.id, btn);
    bar.append(btn);
  }
  before.before(bar);

  const dialog = el(doc, 'div', { id: 'figure-dialog', class: 'link-dialog', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'figure-title' });
  dialog.hidden = true;
  const form = el(doc, 'form', { id: 'figure-form' });
  form.append(
    el(doc, 'p', { id: 'figure-title' }, 'Insert a figure'),
    el(doc, 'input', { id: 'figure-path', type: 'text', 'aria-label': 'Image path', placeholder: 'figures/image.png', autocomplete: 'off' }),
    el(doc, 'input', { id: 'figure-caption', type: 'text', 'aria-label': 'Caption (optional)', placeholder: 'Caption (optional)', autocomplete: 'off' }),
    el(doc, 'button', { id: 'figure-ok', type: 'submit' }, 'OK'),
    el(doc, 'button', { id: 'figure-cancel', type: 'button' }, 'Cancel'),
  );
  dialog.append(form);
  doc.body.append(dialog);

  /** The editor the bar may act on: rich view of an editable, parsed document. */
  const usable = () => {
    const ed = current();
    return ed && !ed.readOnly && ed.parsed && !ed.isSourceView() ? ed : null;
  };
  /** @param {BarButton} b */
  async function press(b) {
    const ed = usable();
    if (!ed) return;
    const { view } = ed;
    if (b.command) b.command(view.state, view.dispatch);
    else {
      const got = await askFigure(dialog);
      if (got && current() === ed) insertFigure(got.src, got.caption)(view.state, view.dispatch);
    }
    if (current() === ed) view.focus();
    refresh();
  }
  // BH-08 slice 2 (A182): names, references and the reference status.
  const xref = mountXrefBar(bar, usable, (ed) => current() === ed, () => refresh());
  function refresh() {
    xref.refresh();
    const ed = usable();
    for (const b of INSERT_BUTTONS) {
      const cmd = b.command ?? figureProbe;
      /** @type {HTMLButtonElement} */ (buttons.get(b.id)).disabled = !ed || !cmd(ed.view.state);
    }
  }
  return { refresh };
}
