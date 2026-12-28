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
 *   final: string|null, from: number, to: number, panel?: VerificationPanelData | null,
 *   candidateIndex?: number | null, wasHidden?: boolean }} ProposalAction
 * @typedef {{ axis: string, status: string, value: Record<string, any> | null,
 *   confidence: string | null, method_link: string, implementation?: string | null,
 *   note?: string }} VerificationAxisEntry
 * @typedef {{ axes: VerificationAxisEntry[], methods?: string[] }} VerificationPanelData
 * @typedef {{ text: string, ops: import('./diff.js').DiffOp[],
 *   panel?: VerificationPanelData | null, hidden?: boolean,
 *   filterReason?: string | null, reason?: string | null, index?: number }} ProposalCandidate
 */

const DEFAULT_ORDERING_NOTE = 'Default order by move and register fit, not a verdict.';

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
 *   generationRunId?: string | null, candidates?: ProposalCandidate[],
 *   hiddenCount?: number, orderingNote?: string | null }} proposal
 * @param {{ doc?: Document, onAction?: (a: ProposalAction) => void }} [opts]
 * @returns {HTMLElement}
 */
export function showProposal(ed, proposal, { doc = document, onAction } = {}) {
  const {
    from, to, original, text, ops, panel: verificationPanel, generationRunId,
    candidates: rawCandidates, hiddenCount: rawHiddenCount, orderingNote: rawOrderingNote,
  } = proposal;

  const hasCandidatesList = Array.isArray(rawCandidates) && rawCandidates.length > 0;
  /** @type {Array<{ text: string, ops: import('./diff.js').DiffOp[], panel: VerificationPanelData | null, hidden: boolean, filterReason: string | null, index: number }>} */
  const normalizedCandidates = hasCandidatesList
    ? rawCandidates.map((c, rawIdx) => ({
        text: typeof c?.text === 'string' ? c.text : '',
        ops: Array.isArray(c?.ops) ? c.ops : [],
        panel: c?.panel && Array.isArray(c.panel.axes) ? c.panel : null,
        hidden: Boolean(c?.hidden),
        filterReason: typeof c?.filterReason === 'string' && c.filterReason.trim()
          ? c.filterReason.trim()
          : (typeof c?.reason === 'string' && c.reason.trim() ? c.reason.trim() : null),
        index: Number.isInteger(c?.index) ? /** @type {number} */ (c.index) : rawIdx,
      }))
    : [{
        text,
        ops,
        panel: verificationPanel && Array.isArray(verificationPanel.axes) ? verificationPanel : null,
        hidden: false,
        filterReason: null,
        index: 0,
      }];

  const visibleCandidates = normalizedCandidates.filter((c) => !c.hidden);
  const hiddenCandidates = normalizedCandidates.filter((c) => c.hidden);
  const effectiveHiddenCount = Math.max(
    hiddenCandidates.length,
    Number.isInteger(rawHiddenCount) && /** @type {number} */ (rawHiddenCount) > 0
      ? /** @type {number} */ (rawHiddenCount)
      : 0,
  );
  const customOrderingNote = typeof rawOrderingNote === 'string' ? rawOrderingNote.trim() : '';
  const showCandidatesBar = visibleCandidates.length > 1 || effectiveHiddenCount > 0 || customOrderingNote.length > 0;
  const includeCandidateMeta = hasCandidatesList || effectiveHiddenCount > 0;

  let active = visibleCandidates.length > 0 ? visibleCandidates[0] : null;
  let showHidden = false;

  const panel = doc.createElement('div');
  panel.className = 'proposal';

  /** @type {HTMLElement | null} */
  let bar = null;
  /** @type {HTMLElement | null} */
  let hiddenBtnGroup = null;
  /** @type {HTMLButtonElement | null} */
  let hiddenToggleBtn = null;
  /** @type {Array<{ btn: HTMLButtonElement, cand: typeof normalizedCandidates[number] }>} */
  const visibleBtnPairs = [];
  /** @type {Array<{ btn: HTMLButtonElement, cand: typeof normalizedCandidates[number] }>} */
  const hiddenBtnPairs = [];

  if (showCandidatesBar) {
    bar = doc.createElement('div');
    bar.className = 'proposal-candidates-bar';

    for (let i = 0; i < visibleCandidates.length; i += 1) {
      const cand = visibleCandidates[i];
      const btn = doc.createElement('button');
      btn.type = 'button';
      btn.className = 'proposal-candidate-btn';
      btn.dataset.candidateIndex = String(cand.index);
      btn.setAttribute('aria-pressed', cand === active ? 'true' : 'false');
      btn.textContent = `Candidate ${i + 1}`;
      btn.addEventListener('click', () => selectCandidate(cand));
      bar.appendChild(btn);
      visibleBtnPairs.push({ btn, cand });
    }

    if (effectiveHiddenCount > 0) {
      const counter = doc.createElement('span');
      counter.className = 'proposal-hidden-counter';
      counter.textContent = `${effectiveHiddenCount} hidden (meaning preservation)`;
      bar.appendChild(counter);

      if (hiddenCandidates.length > 0) {
        hiddenToggleBtn = doc.createElement('button');
        hiddenToggleBtn.type = 'button';
        hiddenToggleBtn.className = 'proposal-hidden-toggle';
        hiddenToggleBtn.setAttribute('aria-expanded', 'false');
        hiddenToggleBtn.textContent = 'Show hidden';
        hiddenToggleBtn.addEventListener('click', () => toggleHiddenCandidates());
        bar.appendChild(hiddenToggleBtn);

        hiddenBtnGroup = doc.createElement('span');
        hiddenBtnGroup.className = 'proposal-hidden-group';
        bar.appendChild(hiddenBtnGroup);
      }
    }

    if (visibleCandidates.length > 1 || customOrderingNote.length > 0) {
      const noteEl = doc.createElement('div');
      noteEl.className = 'proposal-ordering-note';
      noteEl.textContent = customOrderingNote || DEFAULT_ORDERING_NOTE;
      bar.appendChild(noteEl);
    }

    panel.appendChild(bar);
  }

  /** @type {HTMLElement | null} */
  let allHiddenNotice = null;
  if (visibleCandidates.length === 0 && effectiveHiddenCount > 0) {
    allHiddenNotice = doc.createElement('div');
    allHiddenNotice.className = 'proposal-all-hidden-notice';
    allHiddenNotice.textContent = hiddenCandidates.length > 0
      ? 'All candidates hidden (meaning preservation). Use Show hidden to inspect.'
      : 'All candidates hidden (meaning preservation).';
    panel.appendChild(allHiddenNotice);
  }

  /** @type {HTMLElement} */
  let diffEl = active ? renderDiff(active.ops, doc) : doc.createElement('span');
  if (!active) diffEl.className = 'diff';
  panel.appendChild(diffEl);

  /** @type {HTMLElement | null} */
  let vpEl = null;
  if (active?.panel && Array.isArray(active.panel.axes)) {
    vpEl = renderVerificationPanel(active.panel, doc);
    panel.appendChild(vpEl);
  }

  const field = doc.createElement('textarea');
  field.value = active ? active.text : '';
  if (!active) field.disabled = true;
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
  if (!active) acceptBtn.disabled = true;

  function syncPressedStates() {
    for (const { btn, cand } of visibleBtnPairs) {
      btn.setAttribute('aria-pressed', cand === active ? 'true' : 'false');
    }
    for (const { btn, cand } of hiddenBtnPairs) {
      btn.setAttribute('aria-pressed', cand === active ? 'true' : 'false');
    }
  }

  /** @param {typeof normalizedCandidates[number] | null} next */
  function selectCandidate(next) {
    if (done) return;
    active = next;
    const nextDiff = active ? renderDiff(active.ops, doc) : doc.createElement('span');
    if (!active) nextDiff.className = 'diff';
    diffEl.replaceWith(nextDiff);
    diffEl = nextDiff;

    if (vpEl) {
      vpEl.remove();
      vpEl = null;
    }
    if (active?.panel && Array.isArray(active.panel.axes)) {
      vpEl = renderVerificationPanel(active.panel, doc);
      field.before(vpEl);
    }

    if (allHiddenNotice) {
      allHiddenNotice.hidden = active !== null;
    }
    field.value = active ? active.text : '';
    field.disabled = active === null;
    acceptBtn.disabled = active === null;
    syncPressedStates();
  }

  function toggleHiddenCandidates() {
    if (done || !hiddenToggleBtn || !hiddenBtnGroup) return;
    showHidden = !showHidden;
    hiddenToggleBtn.setAttribute('aria-expanded', showHidden ? 'true' : 'false');
    hiddenToggleBtn.textContent = showHidden ? 'Hide filtered' : 'Show hidden';
    hiddenBtnPairs.length = 0;
    hiddenBtnGroup.replaceChildren();
    if (showHidden) {
      for (let i = 0; i < hiddenCandidates.length; i += 1) {
        const cand = hiddenCandidates[i];
        const btn = doc.createElement('button');
        btn.type = 'button';
        btn.className = 'proposal-candidate-btn';
        btn.dataset.candidateIndex = String(cand.index);
        btn.dataset.hidden = 'true';
        btn.setAttribute('aria-pressed', cand === active ? 'true' : 'false');
        btn.textContent = cand.filterReason
          ? `Hidden ${i + 1} (${cand.filterReason})`
          : `Hidden ${i + 1}`;
        btn.addEventListener('click', () => selectCandidate(cand));
        hiddenBtnGroup.appendChild(btn);
        hiddenBtnPairs.push({ btn, cand });
      }
    } else if (active?.hidden) {
      selectCandidate(visibleCandidates.length > 0 ? visibleCandidates[0] : null);
    }
  }

  let done = false;
  /** @param {boolean} accept */
  const act = (accept) => {
    if (done) return;
    if (accept && !active) return;
    done = true;
    const candidateText = active ? active.text : text;
    /** @type {string|null} */
    let final = null;
    /** @type {ProposalAction['action']} */
    let action = 'reject';
    if (accept) {
      final = field.value;
      action = final === candidateText ? 'accept' : 'edit';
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
    for (const b of panel.querySelectorAll('button')) {
      /** @type {HTMLButtonElement} */ (b).disabled = true;
    }
    panel.remove();
    if (includeCandidateMeta) {
      onAction?.({
        action,
        original,
        candidate: candidateText,
        final,
        from,
        to,
        panel: active ? active.panel : null,
        candidateIndex: active ? active.index : null,
        wasHidden: Boolean(active?.hidden),
      });
    } else {
      onAction?.({ action, original, candidate: candidateText, final, from, to });
    }
  };
  acceptBtn.addEventListener('click', () => act(true));
  rejectBtn.addEventListener('click', () => act(false));
  panel.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { e.preventDefault(); act(false); }
    else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); act(true); }
  });
  return panel;
}
