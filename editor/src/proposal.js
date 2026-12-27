// @ts-check
// UX-02: accept / reject / edit-then-accept panel for one proposal. The word diff (UX-01) is in
// the panel before any button can act (invariant I5); the applied text goes through
// acceptProposal (UX-04) so each accept is one undo step. onAction reports the user action for
// the edit log (I7, EL-*); this module never writes the log itself.
// Unwired by design until the app shell / proposal flow (GE-*/UX-03) opens panels.
import { acceptProposal } from './index.js';
import { renderDiff } from './diff.js';

/**
 * @typedef {{ action: 'accept'|'reject'|'edit', original: string, candidate: string,
 *   final: string|null, from: number, to: number }} ProposalAction
 * @typedef {{ axis: string, status: string, value: Record<string, any> | null,
 *   confidence: string | null, method_link: string, implementation?: string | null,
 *   note?: string }} VerificationAxisEntry
 * @typedef {{ axes: VerificationAxisEntry[], methods?: string[] }} VerificationPanelData
 */

/** @param {number} n */
function signedInt(n) {
  return n > 0 ? `+${n}` : String(n);
}

/** @param {Record<string, number> | null | undefined} map */
function formatSupportMap(map) {
  if (!map || typeof map !== 'object') return { count: 0, text: '' };
  const entries = Object.entries(map);
  let count = 0;
  const parts = [];
  for (const [token, n] of entries) {
    const qty = typeof n === 'number' && Number.isFinite(n) ? n : 1;
    count += qty;
    parts.push(qty > 1 ? `${token} ×${qty}` : token);
  }
  return { count, text: parts.join(', ') };
}

/** @param {VerificationAxisEntry | null | undefined} entry */
function formatAxisValue(entry) {
  if (entry?.status === 'not_available' || entry?.value == null) return 'not available';
  const v = entry.value;
  if (entry.axis === 'Support preserved' && typeof v.preserved === 'boolean') {
    const missing = formatSupportMap(v.missing);
    const added = formatSupportMap(v.added);
    const missingPart = missing.text ? `${missing.count} missing (${missing.text})` : `${missing.count} missing`;
    const addedPart = added.text ? `${added.count} added (${added.text})` : `${added.count} added`;
    return `${v.preserved ? 'preserved' : 'changed'} — ${missingPart}, ${addedPart}`;
  }
  if (
    entry.axis === 'Length delta'
    && typeof v.word_delta === 'number'
    && typeof v.char_delta === 'number'
  ) {
    const ow = typeof v.original_words === 'number' ? v.original_words : 0;
    const cw = typeof v.candidate_words === 'number' ? v.candidate_words : 0;
    const oc = typeof v.original_chars === 'number' ? v.original_chars : 0;
    const cc = typeof v.candidate_chars === 'number' ? v.candidate_chars : 0;
    return `${signedInt(v.word_delta)} words (${ow}→${cw}), ${signedInt(v.char_delta)} chars (${oc}→${cc})`;
  }
  if (typeof v === 'object') {
    return Object.entries(v)
      .filter(([, val]) => val !== undefined)
      .map(([k, val]) => `${k}: ${String(val)}`)
      .join(', ');
  }
  return String(v);
}

/**
 * VF-07 / VF-10 / VF-11 / I3 / I5 / I8: render the 6-axis verification panel side by side in
 * §5.9 table order using textContent only (zero innerHTML, zero mutation controls, zero inline
 * colour styles, zero aggregate score).
 * @param {VerificationPanelData} panel
 * @param {Document} [doc]
 * @returns {HTMLElement}
 */
export function renderVerificationPanel(panel, doc = document) {
  const section = doc.createElement('section');
  section.className = 'proposal-verification-panel';
  section.setAttribute('aria-label', 'Verification axes');

  const heading = doc.createElement('div');
  heading.className = 'proposal-verification-heading';
  heading.textContent = 'Verification axes';
  section.appendChild(heading);

  const list = doc.createElement('ul');
  list.className = 'proposal-verification-axes';
  const axes = Array.isArray(panel?.axes) ? panel.axes : [];
  for (const entry of axes) {
    const item = doc.createElement('li');
    item.className = 'proposal-axis';
    const axisName = typeof entry?.axis === 'string' ? entry.axis : '';
    const status = typeof entry?.status === 'string' ? entry.status : 'not_available';
    item.dataset.axis = axisName;
    item.dataset.status = status;

    const nameEl = doc.createElement('span');
    nameEl.className = 'proposal-axis-name';
    nameEl.textContent = axisName;
    item.appendChild(nameEl);

    const statusEl = doc.createElement('span');
    statusEl.className = 'proposal-axis-status';
    statusEl.textContent = status === 'not_available' ? 'not available' : status;
    item.appendChild(statusEl);

    const valueEl = doc.createElement('span');
    valueEl.className = 'proposal-axis-value';
    valueEl.textContent = formatAxisValue(entry);
    item.appendChild(valueEl);

    const confEl = doc.createElement('span');
    confEl.className = 'proposal-axis-confidence';
    confEl.textContent = typeof entry?.confidence === 'string' && entry.confidence ? entry.confidence : '—';
    item.appendChild(confEl);

    const methodEl = doc.createElement('span');
    methodEl.className = 'proposal-axis-method';
    methodEl.textContent = typeof entry?.method_link === 'string' ? entry.method_link : '';
    item.appendChild(methodEl);

    list.appendChild(item);
  }
  section.appendChild(list);

  const methods = Array.isArray(panel?.methods)
    ? panel.methods.filter((m) => typeof m === 'string' && m.trim())
    : [];
  if (methods.length > 0) {
    const methodsEl = doc.createElement('div');
    methodsEl.className = 'proposal-verification-methods';
    methodsEl.textContent = `Methods: ${methods.join(', ')}`;
    section.appendChild(methodsEl);
  }
  return section;
}

/**
 * Build the panel for `proposal`. Escape inside the panel rejects; Ctrl/Cmd+Enter accepts.
 * Exactly one action is taken; the panel is then disabled and removed.
 * @param {{ view: import('prosemirror-view').EditorView }} ed
 * @param {{ from: number, to: number, original: string, text: string,
 *   ops: import('./diff.js').DiffOp[], panel?: VerificationPanelData | null,
 *   generationRunId?: string | null }} proposal
 * @param {{ doc?: Document, onAction?: (a: ProposalAction) => void }} [opts]
 * @returns {HTMLElement}
 */
export function showProposal(ed, proposal, { doc = document, onAction } = {}) {
  const { from, to, original, text, ops, panel: verificationPanel, generationRunId } = proposal;
  const panel = doc.createElement('div');
  panel.className = 'proposal';
  panel.appendChild(renderDiff(ops, doc));
  if (verificationPanel && Array.isArray(verificationPanel.axes)) {
    panel.appendChild(renderVerificationPanel(verificationPanel, doc));
  }
  const field = doc.createElement('textarea');
  field.value = text;
  panel.appendChild(field);
  /** @param {'accept'|'reject'} action @param {string} label */
  const button = (action, label) => {
    const b = doc.createElement('button');
    b.type = 'button';
    b.dataset.action = action;
    b.textContent = label;
    panel.appendChild(b);
    return b;
  };
  const acceptBtn = button('accept', 'Accept');
  const rejectBtn = button('reject', 'Reject');

  let done = false;
  /** @param {boolean} accept */
  const act = (accept) => {
    if (done) return;
    done = true;
    /** @type {string|null} */
    let final = null;
    /** @type {ProposalAction['action']} */
    let action = 'reject';
    if (accept) {
      final = field.value;
      action = final === text ? 'accept' : 'edit';
      const provenance = typeof generationRunId === 'string' && generationRunId.trim()
        ? {
            run: generationRunId.trim(),
            kind: /** @type {'machine' | 'machine-edited'} */ (action === 'edit' ? 'machine-edited' : 'machine'),
          }
        : undefined;
      if (!acceptProposal(ed, { from, to, text: final, ...(provenance ? { provenance } : {}) })) {
        done = false;
        return;
      }
    }
    field.disabled = acceptBtn.disabled = rejectBtn.disabled = true;
    panel.remove();
    onAction?.({ action, original, candidate: text, final, from, to });
  };
  acceptBtn.addEventListener('click', () => act(true));
  rejectBtn.addEventListener('click', () => act(false));
  panel.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { e.preventDefault(); act(false); }
    else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); act(true); }
  });
  return panel;
}
