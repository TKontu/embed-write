// @ts-check
// BH-08 slice 2 (A182): names and cross-references in the demo insert bar. "Name…" names the
// figure, table or top-level section at the cursor (setFigureName / setTableName / setSectionName,
// asked in an in-page dialog, never window.prompt); "Reference…" lists the document's named targets
// with their current numbers (namedTargets, xref.js: the bar never parses the name forms itself) and inserts the chosen one
// (insertFigureRef / insertTableRef / insertSectionRef); a status area beside the bar lists dangling
// references, duplicate names and detached names. Commands from src/index.js, unchanged; each is
// asked without dispatch to enable its button. Served demo only (mounted by insert-bar.js).
import { setFigureName, setTableName, setSectionName, insertFigureRef, insertTableRef, insertSectionRef,
  namedTargets as named, figureRefs, tableRefs, sectionRefs, duplicateNames, detachedNames } from '../src/index.js';

/** @typedef {import('prosemirror-model').Node} PMNode */
/** @typedef {import('prosemirror-view').EditorView} EditorView */
/** @typedef {{ kind: 'fig' | 'tbl' | 'sec', word: string, name: string, number: string }} Target */

const NAME = /^[A-Za-z0-9_-]+$/;
const SET = /** @type {const} */ ([['fig', setFigureName], ['tbl', setTableName], ['sec', setSectionName]]);
const INSERT = { fig: insertFigureRef, tbl: insertTableRef, sec: insertSectionRef };
const WORD = { fig: 'Figure', tbl: 'Table', sec: 'Section' };

/** @param {Document} doc @param {string} tag @param {Record<string, string>} [attrs] @param {string} [text] */
const el = (doc, tag, attrs = {}, text) => {
  const e = doc.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

/**
 * The document's named targets (xref.js namedTargets) with the word each reference shows.
 * @param {PMNode} doc @returns {Target[]}
 */
export const namedTargets = (doc) => named(doc).map((t) => ({ kind: t.kind, word: WORD[t.kind], name: t.name, number: String(t.number) }));

/** Status lines: dangling references, duplicate names, detached names. @param {PMNode} doc */
export function xrefProblems(doc) {
  const lines = [];
  for (const [kind, refs] of /** @type {const} */ ([['fig', figureRefs(doc)], ['tbl', tableRefs(doc)], ['sec', sectionRefs(doc)]])) {
    for (const r of refs) if (r.dangling) lines.push(`Dangling reference: ${WORD[kind]} #${kind}:${r.name} names nothing`);
  }
  for (const d of duplicateNames(doc)) lines.push(`Duplicate name: ${d.kind}:${d.name} (a later target loses it)`);
  for (const d of detachedNames(doc)) lines.push(`Detached name: ${d.kind}:${d.name} names no ${d.kind === 'tbl' ? 'table' : 'top-level heading'}`);
  return lines;
}

/**
 * Open a dialog: show it, wire Escape / outside press / Cancel to `done(null)`, Tab wrapping between
 * the first and last focusable controls. `onOpen(done)` wires the rest and returns the cleanup.
 * @template T
 * @param {HTMLElement} dialog @param {HTMLElement} cancel @param {HTMLElement} first
 * @param {(done: (v: T | null) => void) => () => void} onOpen @returns {Promise<T | null>}
 */
function openDialog(dialog, cancel, first, onOpen) {
  const doc = /** @type {Document} */ (dialog.ownerDocument);
  dialog.hidden = false;
  first.focus();
  return new Promise((resolve) => {
    /** @type {() => void} */
    let off = () => {};
    /** @param {T | null} v */
    const done = (v) => {
      off();
      cancel.removeEventListener('click', onCancel);
      dialog.removeEventListener('keydown', onKey);
      doc.removeEventListener('mousedown', onOutside, true);
      dialog.hidden = true;
      resolve(v);
    };
    const onCancel = () => done(null);
    /** @param {KeyboardEvent} e */
    const onKey = (e) => {
      if (e.key === 'Escape') { e.preventDefault(); done(null); return; }
      if (e.key !== 'Tab') return;
      const start = dialog.querySelector('input, button:not([disabled])');
      if (e.target === (e.shiftKey ? start : cancel)) { e.preventDefault(); /** @type {HTMLElement} */ (e.shiftKey ? cancel : start).focus(); }
    };
    /** @param {MouseEvent} e */
    const onOutside = (e) => { if (!dialog.contains(/** @type {Node} */ (e.target))) done(null); };
    cancel.addEventListener('click', onCancel);
    dialog.addEventListener('keydown', onKey);
    doc.addEventListener('mousedown', onOutside, true);
    off = onOpen(done);
  });
}

/**
 * Add the Name… and Reference… buttons to `bar`, the status area after it and both dialogs at the
 * end of the body.
 * @param {HTMLElement} bar
 * @param {() => { view: EditorView } | null} usable the editor the bar may act on, or null
 * @param {(ed: object) => boolean} stillCurrent
 * @param {() => void} after re-check every button
 * @returns {{ refresh: () => void }}
 */
export function mountXrefBar(bar, usable, stillCurrent, after) {
  const doc = /** @type {Document} */ (bar.ownerDocument);
  /** @param {string} id @param {string} label @param {string} title @param {() => void} onPress */
  const button = (id, label, title, onPress) => {
    const b = /** @type {HTMLButtonElement} */ (el(doc, 'button', { id, type: 'button', title }, label));
    b.disabled = true;
    b.addEventListener('mousedown', (e) => e.preventDefault());
    b.addEventListener('click', onPress);
    bar.append(b);
    return b;
  };
  const nameBtn = button('name-target', 'Name…', 'Name the figure, table or section at the cursor', () => pressName());
  const refBtn = button('insert-ref', 'Reference…', 'Insert a reference to a named figure, table or section', () => pressRef());

  const status = el(doc, 'ul', { id: 'xref-status', class: 'xref-status', 'aria-live': 'polite', 'aria-label': 'Reference problems' });
  bar.after(status);

  const nameDialog = el(doc, 'div', { id: 'name-dialog', class: 'link-dialog', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'name-title' });
  nameDialog.hidden = true;
  const nameForm = el(doc, 'form', { id: 'name-form' });
  const nameInput = /** @type {HTMLInputElement} */ (el(doc, 'input', { id: 'name-input', type: 'text', 'aria-label': 'Name', placeholder: 'letters, digits, - and _', autocomplete: 'off' }));
  const nameMsg = el(doc, 'p', { id: 'name-message', class: 'dialog-message', role: 'alert' });
  const nameCancel = el(doc, 'button', { id: 'name-cancel', type: 'button' }, 'Cancel');
  nameForm.append(el(doc, 'p', { id: 'name-title' }, 'Name this figure, table or section'), nameInput, nameMsg,
    el(doc, 'button', { id: 'name-ok', type: 'submit' }, 'OK'), nameCancel);
  nameDialog.append(nameForm);

  const refDialog = el(doc, 'div', { id: 'ref-dialog', class: 'link-dialog', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'ref-title' });
  refDialog.hidden = true;
  const refList = el(doc, 'div', { id: 'ref-list', class: 'ref-list' });
  const refCancel = el(doc, 'button', { id: 'ref-cancel', type: 'button' }, 'Cancel');
  refDialog.append(el(doc, 'p', { id: 'ref-title' }, 'Insert a reference to'), refList, refCancel);
  doc.body.append(nameDialog, refDialog);

  /** @param {EditorView} view @param {string} name */
  const applicable = (view, name) => SET.find(([, c]) => c(name)(view.state));

  /**
   * Position of the target at the cursor as namedTargets reports it (figure paragraph, table,
   * top-level heading), or -1.
   * @param {EditorView} view @param {'fig' | 'tbl' | 'sec'} kind
   */
  const ownTarget = (view, kind) => {
    const sel = view.state.selection;
    const $h = kind === 'fig' && sel.$from.parent !== sel.$head.parent ? sel.$from : sel.$head;
    if (kind === 'sec') return $h.depth >= 1 ? $h.before(1) : -1;
    // Figure branch mirrors the cursor logic of setFigureName (src/xref.js) and setCaption (src/figure.js).
    if (kind === 'fig') return $h.depth >= 1 ? $h.before($h.depth) : -1;
    for (let d = $h.depth; d > 0; d--) if ($h.node(d).type.name === 'table') return $h.before(d);
    return -1;
  };

  async function pressName() {
    const ed = usable();
    if (!ed) return;
    const { view } = ed;
    nameInput.value = ''; nameMsg.textContent = '';
    await openDialog(nameDialog, nameCancel, nameInput, (done) => {
      /** @param {Event} e */
      const onSubmit = (e) => {
        e.preventDefault();
        const name = nameInput.value.trim();
        if (!name) { nameMsg.textContent = 'The name is empty: type a name.'; nameInput.focus(); return; }
        if (!NAME.test(name)) { nameMsg.textContent = 'Use only letters, digits, - and _ (no spaces or other characters).'; nameInput.focus(); return; }
        const found = stillCurrent(ed) ? applicable(view, name) : undefined;
        if (!found) { nameMsg.textContent = 'Nothing to name at the cursor.'; return; }
        const [kind, cmd] = found;
        const here = ownTarget(view, kind);
        if (named(view.state.doc).some((t) => t.kind === kind && t.name === name && t.pos !== here)) {
          nameMsg.textContent = `Another ${WORD[kind].toLowerCase()} already has this name.`; nameInput.focus(); return;
        }
        cmd(name)(view.state, view.dispatch);
        done(true);
      };
      nameForm.addEventListener('submit', onSubmit);
      return () => nameForm.removeEventListener('submit', onSubmit);
    });
    if (stillCurrent(ed)) view.focus();
    after();
  }

  async function pressRef() {
    const ed = usable();
    if (!ed) return;
    const { view } = ed;
    const targets = namedTargets(view.state.doc);
    refList.replaceChildren();
    if (!targets.length) refList.append(el(doc, 'p', { id: 'ref-none' }, 'This document has no named figures, tables or sections.'));
    /** @type {HTMLButtonElement[]} */
    const items = targets.map((t) => {
      const b = /** @type {HTMLButtonElement} */ (el(doc, 'button', { type: 'button', 'data-kind': t.kind, 'data-name': t.name }, `${t.word} ${t.number} · ${t.name}`));
      b.disabled = !INSERT[t.kind](t.name)(view.state);
      refList.append(b);
      return b;
    });
    const got = await openDialog(refDialog, refCancel, items.find((b) => !b.disabled) ?? refCancel, (done) => {
      const offs = items.map((b, i) => {
        const on = () => done(targets[i]);
        b.addEventListener('click', on);
        return () => b.removeEventListener('click', on);
      });
      return () => offs.forEach((f) => f());
    });
    if (got && stillCurrent(ed)) INSERT[got.kind](got.name)(view.state, view.dispatch);
    if (stillCurrent(ed)) view.focus();
    after();
  }

  let shown = '';
  function refresh() {
    const ed = usable();
    nameBtn.disabled = !ed || !applicable(ed.view, 'x');
    const targets = ed ? namedTargets(ed.view.state.doc) : [];
    refBtn.disabled = !ed || !targets.some((t) => INSERT[t.kind](t.name)(ed.view.state));
    const lines = ed ? xrefProblems(ed.view.state.doc) : [];
    const key = lines.join('\n');
    if (key === shown) return;
    shown = key;
    status.replaceChildren(...lines.map((l) => el(doc, 'li', {}, l)));
  }
  return { refresh };
}
