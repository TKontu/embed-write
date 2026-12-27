// @ts-check
// IN-01 (D-009 thin-demo slice): hover or focus on a move mark shows its signal, value,
// confidence, layer and a link to its method text. Only move marks are inspected here; the
// app-shell wiring is owed to AP-01. Production caller: editor/demo/app.js. No colours (I3).

const NO_METHOD = 'No method text for this signal';
const NO_SIGNAL = 'No signal here';

// I8 + D-197: strictly non-directive vocabulary guard for non-move signal inspection.
const FORBIDDEN_NON_DIRECTIVE_RE = /quality|score|coherence|correct|(?<![A-Za-z])(?:qualities|coherent|fillers?|fluffy?|cuttable|trims?|trimmed|trimming|keeps?|keeping|cuts?|cutting|deletes?|deleted|deleting|removes?|removed|removing|rewrites?|rewritten|rewriting|throat[_ -]clearing|empty[_ -]metadiscourse|bloat(?:ed)?|verbose|verbosity|wordy|shortens?|shortened|shortening|condenses?|condensed|condensing|eliminates?|eliminated|eliminating|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))(?![A-Za-z])/i;

/** @type {Record<string, { signal: string, defaultValue: string, methodText: string }>} */
const NON_MOVE_SIGNALS = {
  redundancy: {
    signal: 'Repetition',
    defaultValue: 'Repeated passage',
    methodText: 'Objective semantic repetition across passages in the draft.',
  },
  support: {
    signal: 'Support',
    defaultValue: 'Candidate evidence check',
    methodText: 'Candidate supporting passages located elsewhere in the draft.',
  },
  register: {
    signal: 'Register fit',
    defaultValue: 'Register pattern',
    methodText: 'Stylistic register pattern relative to the genre profile.',
  },
};

/** @type {Record<string, string>} */
const FIT_LABELS = {
  unsupported: 'Unsupported',
  'off-register': 'Off-register',
  'out-of-place': 'Out-of-place',
};

/**
 * Format a raw non-move signal kind as a clean, non-directive label, or fallback if forbidden/empty.
 * @param {string} raw
 * @param {string} fallback
 * @returns {string}
 */
function formatNonMoveValue(raw, fallback) {
  const words = raw.replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim();
  if (!words || FORBIDDEN_NON_DIRECTIVE_RE.test(words)) return fallback;
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** @param {any} genre @param {string} id */
function findMove(genre, id) {
  const list = genre && Array.isArray(genre.moves) ? genre.moves : [];
  return list.find((/** @type {any} */ m) => m && m.id === id) ?? null;
}

/**
 * Pure: the inspector fields for one decorated element's data-signal-* attributes (I4).
 * Supports move marks and non-move overlays (`redundancy` -> "Repetition", `support` -> "Support",
 * `register` -> "Register fit") with strictly non-directive (D-197, I8) labels.
 * Returns null for absent or unrecognized overlays.
 * @param {Record<string, string | null | undefined> | null | undefined} attrs
 * @param {any} genre
 * @returns {{ signal: string, value: string, confidence: string, layer: string, methodId: string, methodText: string, previous?: string } | null}
 */
export function inspectSignal(attrs, genre) {
  if (!attrs) return null;
  const kind = attrs['data-signal-kind'];
  if (typeof kind !== 'string' || !kind) return null;
  const overlay = attrs['data-signal-overlay'];
  const nonMoveKey = typeof overlay === 'string' && overlay in NON_MOVE_SIGNALS
    ? overlay
    : (overlay == null && typeof attrs['data-move'] !== 'string' && kind in NON_MOVE_SIGNALS ? kind : null);

  if (nonMoveKey) {
    const spec = NON_MOVE_SIGNALS[nonMoveKey];
    const fit = typeof attrs['data-signal-fit'] === 'string' ? attrs['data-signal-fit'].trim() : '';
    const value = fit && fit in FIT_LABELS
      ? FIT_LABELS[fit]
      : (kind !== nonMoveKey ? formatNonMoveValue(kind, spec.defaultValue) : spec.defaultValue);
    return {
      signal: spec.signal,
      value,
      confidence: String(attrs['data-signal-confidence'] ?? 'unknown'),
      layer: String(attrs['data-signal-layer'] ?? 'unknown'),
      methodId: nonMoveKey,
      methodText: spec.methodText,
    };
  }

  const isMove = typeof attrs['data-move'] === 'string' || overlay === 'moves' || overlay == null;
  if (!isMove) return null;
  const move = findMove(genre, kind);
  const name = move && typeof move.name === 'string' && move.name ? move.name : kind;
  const def = move && typeof move.definition === 'string' && move.definition ? move.definition : NO_METHOD;
  /** @type {NonNullable<ReturnType<typeof inspectSignal>>} */
  const out = {
    signal: 'Move',
    value: name,
    confidence: String(attrs['data-signal-confidence'] ?? 'unknown'),
    layer: String(attrs['data-signal-layer'] ?? 'unknown'),
    methodId: kind,
    methodText: def,
  };
  // IN-05: an expert correction names the label it overruled.
  const prev = attrs['data-signal-previous'];
  if (typeof prev === 'string' && prev) {
    const was = findMove(genre, prev);
    out.previous = was && typeof was.name === 'string' && was.name ? was.name : prev;
  }
  return out;
}

/** The data-signal-* attribute map of an element (and data-move). @param {Element} el */
export function signalAttrs(el) {
  /** @type {Record<string, string>} */
  const out = {};
  for (const a of Array.from(el.attributes)) {
    if (a.name.startsWith('data-signal-') || a.name === 'data-move') out[a.name] = a.value;
  }
  return out;
}

/** @param {string} id */
const anchorId = (id) => `method-${id}`;

const DEFAULT_SEQUENCE_SOURCE = 'synthetic samples, LLM-built';
const DEFAULT_SUPPORT_SOURCE = 'synthetic support flags, LLM-built';
const DEFAULT_REGISTER_SOURCE = 'synthetic register flags, LLM-built';
const DEFAULT_REGISTER_FEATURE = 'Register pattern';
const VALID_SUPPORT_RELATIONS = new Set(['supports', 'contradicts', 'neutral']);

/**
 * Clean an optional inspector text field (`sectionType`, `sourceLabel`, `feature`, `note`, `layer`),
 * enforcing I8/D-197 non-directive phrasing. Returns `fallback` when absent, blank, or forbidden.
 * @param {string | null | undefined} value
 * @param {string} fallback
 * @returns {string}
 */
function sanitizeInspectorText(value, fallback) {
  const cleaned = typeof value === 'string' ? value.replace(/\s+/g, ' ').trim() : '';
  if (!cleaned || FORBIDDEN_NON_DIRECTIVE_RE.test(cleaned)) return fallback;
  return cleaned;
}

/**
 * @typedef {{ from: string | null, to: string, count: number, of: number,
 *   fromName?: string, toName?: string, unit?: 'samples' | 'reports',
 *   sectionType?: string, sourceLabel?: string }} SequenceEvidence
 */

/**
 * IN-02: the evidence sentence for one transition (pattern fit, not a verdict). Pure.
 * @param {SequenceEvidence} ev
 */
export function evidenceSentence(ev) {
  const to = ev.toName ?? ev.to;
  const from = ev.fromName ?? ev.from;
  const isReports = ev.unit === 'reports';
  const singular = isReports ? 'report' : 'sample';
  const plural = isReports ? 'reports' : 'samples';
  const section = sanitizeInspectorText(ev.sectionType, '');
  if (ev.from === null) {
    const target = section || 'the report';
    return `${to} opens ${target} in ${ev.count} of ${ev.of} ${plural}`;
  }
  const scope = section ? ` (${section})` : '';
  if (!ev.count) return `No ${singular} has ${to} after ${from}${scope}`;
  return `${to} follows ${from} in ${ev.count} of ${ev.of} ${plural}${scope}`;
}

/**
 * IN-02: the sequence-evidence section of the inspector. Labels say synthetic, LLM-built samples
 * (or supplied non-directive sourceLabel) and pattern fit, not a verdict (I8). No colours (I3).
 * @param {Document} doc @param {SequenceEvidence} ev
 */
export function renderSequenceEvidence(doc, ev) {
  const section = doc.createElement('section');
  section.className = 'inspector-evidence';
  const h = doc.createElement('h3');
  const source = sanitizeInspectorText(ev.sourceLabel, DEFAULT_SEQUENCE_SOURCE);
  h.textContent = `Sequence evidence (${source})`;
  const p = doc.createElement('p');
  p.className = 'inspector-evidence-text';
  p.textContent = evidenceSentence(ev);
  const note = doc.createElement('p');
  note.className = 'inspector-evidence-note';
  note.textContent = 'Pattern fit, not a verdict.';
  section.append(h, p, note);
  return section;
}

/**
 * @typedef {{ block: number, score: number, relation?: 'supports' | 'contradicts' | 'neutral' }} SupportCandidate
 * @typedef {{ block: number, candidates: SupportCandidate[], sourceLabel?: string }} SupportEvidence
 * @typedef {{ evidence: SupportEvidence, excerptOf: (block: number) => string }} SupportView
 */

/** @param {unknown} n */
const isBlock = (n) => Number.isInteger(n) && /** @type {number} */ (n) >= 0;

/**
 * IN-03: the support flag for one block from a support-flag list
 * `[{ block, candidates: [{ block, score, relation? }], sourceLabel? }]` (empty candidates = none
 * found). Pure; validates the whole list's shape and throws on malformed input. Candidates sorted
 * by score desc, ties by block. Null when the block has no flag. O(flags x candidates).
 * @param {unknown} flags @param {number} block @returns {SupportEvidence | null}
 */
export function supportEvidence(flags, block) {
  if (!Array.isArray(flags)) throw new TypeError('support flags must be an array');
  /** @type {SupportEvidence | null} */
  let found = null;
  for (const f of flags) {
    if (!f || typeof f !== 'object' || !isBlock(f.block) || !Array.isArray(f.candidates)) {
      throw new TypeError('support flag must be { block: int >= 0, candidates: [] }');
    }
    if (f.sourceLabel !== undefined && typeof f.sourceLabel !== 'string') {
      throw new TypeError('support flag sourceLabel must be a string');
    }
    const candidates = f.candidates.map((/** @type {any} */ c) => {
      if (!c || typeof c !== 'object' || !isBlock(c.block) || typeof c.score !== 'number'
        || !Number.isFinite(c.score) || c.score < 0 || c.score > 1) {
        throw new TypeError('support candidate must be { block: int >= 0, score: 0..1 }');
      }
      if (c.relation !== undefined && (typeof c.relation !== 'string' || !VALID_SUPPORT_RELATIONS.has(c.relation))) {
        throw new TypeError("support candidate relation must be 'supports', 'contradicts', or 'neutral'");
      }
      /** @type {SupportCandidate} */
      const cand = { block: c.block, score: c.score };
      if (c.relation !== undefined) cand.relation = /** @type {'supports' | 'contradicts' | 'neutral'} */ (c.relation);
      return cand;
    });
    if (f.block === block && !found) {
      candidates.sort((a, b) => b.score - a.score || a.block - b.block);
      /** @type {SupportEvidence} */
      const out = { block, candidates };
      if (f.sourceLabel !== undefined) out.sourceLabel = f.sourceLabel;
      found = out;
    }
  }
  return found;
}

/**
 * IN-03: the candidate-evidence section: each candidate's block number, a short excerpt, optional
 * relation, and score, or "No candidate evidence found". Labels say synthetic support flags,
 * LLM-built (or supplied non-directive sourceLabel), and pattern fit, not a verdict (I8). No colours (I3).
 * @param {Document} doc @param {SupportEvidence} ev @param {(block: number) => string} excerptOf
 */
export function renderSupportEvidence(doc, ev, excerptOf) {
  const section = doc.createElement('section');
  section.className = 'inspector-support';
  const h = doc.createElement('h3');
  const source = sanitizeInspectorText(ev.sourceLabel, DEFAULT_SUPPORT_SOURCE);
  h.textContent = `Candidate evidence (${source})`;
  section.append(h);
  if (!ev.candidates.length) {
    const p = doc.createElement('p');
    p.className = 'inspector-support-none';
    p.textContent = 'No candidate evidence found';
    section.append(p);
  } else {
    const ul = doc.createElement('ul');
    for (const c of ev.candidates) {
      const li = doc.createElement('li');
      li.className = 'inspector-support-candidate';
      li.dataset.block = String(c.block);
      const excerpt = excerptOf(c.block);
      const relation = typeof c.relation === 'string' && VALID_SUPPORT_RELATIONS.has(c.relation) ? c.relation : null;
      li.textContent = relation
        ? `Block ${c.block}: "${excerpt}" (${relation}, score ${c.score.toFixed(2)})`
        : `Block ${c.block}: "${excerpt}" (score ${c.score.toFixed(2)})`;
      ul.append(li);
    }
    section.append(ul);
  }
  const note = doc.createElement('p');
  note.className = 'inspector-support-note';
  note.textContent = 'Pattern fit, not a verdict.';
  section.append(note);
  return section;
}

/**
 * @typedef {{ block: number, feature: string, note?: string, distance?: number,
 *   layer?: string, sourceLabel?: string }} RegisterFlag
 */

/**
 * IN-04: the register flag for one block from a register-flag list
 * `[{ block, feature, note?, distance?, layer?, sourceLabel? }]` (the feature the slow layer named;
 * D-009 slice: a synthetic, LLM-built file). Pure; validates the whole list and throws on malformed
 * input or a duplicate block. Null when the block has no flag. O(flags).
 * @param {unknown} flags @param {number} block @returns {RegisterFlag | null}
 */
export function registerFlag(flags, block) {
  if (!Array.isArray(flags)) throw new TypeError('register flags must be an array');
  const seen = new Set();
  /** @type {RegisterFlag | null} */
  let found = null;
  for (const f of flags) {
    if (!f || typeof f !== 'object' || !isBlock(f.block) || typeof f.feature !== 'string'
      || !f.feature.trim()) {
      throw new TypeError('register flag must be { block: int >= 0, feature: non-empty string }');
    }
    if (f.note !== undefined && typeof f.note !== 'string') {
      throw new TypeError('register flag note must be a string');
    }
    if (f.distance !== undefined && (typeof f.distance !== 'number' || !Number.isFinite(f.distance)
      || f.distance < 0 || f.distance > 1)) {
      throw new TypeError('register flag distance must be a number 0..1');
    }
    if (f.layer !== undefined && (typeof f.layer !== 'string' || !f.layer.trim())) {
      throw new TypeError('register flag layer must be a non-empty string');
    }
    if (f.sourceLabel !== undefined && typeof f.sourceLabel !== 'string') {
      throw new TypeError('register flag sourceLabel must be a string');
    }
    if (seen.has(f.block)) throw new TypeError(`duplicate register flag for block ${f.block}`);
    seen.add(f.block);
    if (f.block === block) {
      /** @type {RegisterFlag} */
      const out = { block: f.block, feature: f.feature };
      if (f.note !== undefined) out.note = f.note;
      if (f.distance !== undefined) out.distance = f.distance;
      if (f.layer !== undefined) out.layer = f.layer;
      if (f.sourceLabel !== undefined) out.sourceLabel = f.sourceLabel;
      found = out;
    }
  }
  return found;
}

/**
 * IN-04: the register section: the named off-register feature, plus optional note, layer and
 * distance when given. Labels say synthetic register flags, LLM-built (or supplied non-directive
 * sourceLabel), and pattern fit, not a verdict (I8). No colours (I3).
 * @param {Document} doc @param {RegisterFlag} flag
 */
export function renderRegisterFlag(doc, flag) {
  const section = doc.createElement('section');
  section.className = 'inspector-register';
  const h = doc.createElement('h3');
  const source = sanitizeInspectorText(flag.sourceLabel, DEFAULT_REGISTER_SOURCE);
  h.textContent = `Register (${source})`;
  const feature = doc.createElement('p');
  feature.className = 'inspector-register-feature';
  feature.textContent = `Feature: ${sanitizeInspectorText(flag.feature, DEFAULT_REGISTER_FEATURE)}`;
  section.append(h, feature);
  if (flag.note !== undefined) {
    const detail = sanitizeInspectorText(flag.note, '');
    if (detail) {
      const p = doc.createElement('p');
      p.className = 'inspector-register-detail';
      p.textContent = `Note: ${detail}`;
      section.append(p);
    }
  }
  if (flag.layer !== undefined) {
    const layer = sanitizeInspectorText(flag.layer, '');
    if (layer) {
      const p = doc.createElement('p');
      p.className = 'inspector-register-layer';
      p.textContent = `Layer: ${layer}`;
      section.append(p);
    }
  }
  if (flag.distance !== undefined) {
    const p = doc.createElement('p');
    p.className = 'inspector-register-distance';
    p.textContent = `Distance: ${flag.distance.toFixed(2)}`;
    section.append(p);
  }
  const note = doc.createElement('p');
  note.className = 'inspector-register-note';
  note.textContent = 'Pattern fit, not a verdict.';
  section.append(note);
  return section;
}

/**
 * IN-05: the "Correct label" control: a labelled select of the genre's moves (current preselected)
 * and a Save button that calls `onSave(id)`. The expert's choice is stored by the caller. No colours.
 * @param {Document} doc
 * @param {{ moves: { id: string, name?: string }[], current: string, onSave: (id: string) => void }} opts
 */
export function renderCorrectionControl(doc, { moves, current, onSave }) {
  const section = doc.createElement('section');
  section.className = 'inspector-correct';
  const label = doc.createElement('label');
  label.textContent = 'Correct label';
  const select = doc.createElement('select');
  select.className = 'inspector-correct-select';
  for (const m of moves) {
    if (!m || typeof m.id !== 'string') continue;
    const o = doc.createElement('option');
    o.value = m.id;
    o.textContent = typeof m.name === 'string' && m.name ? m.name : m.id;
    select.append(o);
  }
  select.value = current;
  label.append(select);
  const btn = doc.createElement('button');
  btn.type = 'button';
  btn.className = 'inspector-correct-save';
  btn.textContent = 'Save';
  btn.addEventListener('click', () => onSave(select.value));
  section.append(label, btn);
  return section;
}

/**
 * The inspector panel for one signal, or "No signal here" for null. I8: says pattern fit.
 * IN-02: an optional `evidence` adds the sequence-evidence section.
 * @param {Document} doc
 * @param {ReturnType<typeof inspectSignal>} info
 * @param {SequenceEvidence | null} [evidence]
 * @param {SupportView | null} [support] IN-03: adds the candidate-evidence section.
 * @param {RegisterFlag | null} [register] IN-04: adds the register section.
 */
export function renderInspector(doc, info, evidence = null, support = null, register = null) {
  const aside = doc.createElement('aside');
  aside.className = 'inspector';
  aside.setAttribute('aria-live', 'polite');
  aside.setAttribute('aria-label', 'Signal inspector');
  if (!info) {
    const p = doc.createElement('p');
    p.className = 'inspector-empty';
    p.textContent = NO_SIGNAL;
    aside.append(p);
    return aside;
  }
  const dl = doc.createElement('dl');
  for (const [k, v] of [['Signal', info.signal], ['Value', info.value],
    ['Confidence', info.confidence], ['Layer', info.layer]]) {
    const dt = doc.createElement('dt');
    dt.textContent = k;
    const dd = doc.createElement('dd');
    dd.textContent = v;
    dd.dataset.field = k.toLowerCase();
    dl.append(dt, dd);
  }
  const note = doc.createElement('p');
  note.className = 'inspector-note';
  note.textContent = 'Pattern fit, not a verdict.';
  const link = doc.createElement('a');
  link.href = `#${anchorId(info.methodId)}`;
  link.textContent = 'Method';
  // IN-07: the browser's own jump would scroll the page and take the passage away; scroll only what must.
  link.addEventListener('click', (e) => {
    const name = doc.getElementById(anchorId(info.methodId));
    if (typeof name?.scrollIntoView !== 'function') return;
    e.preventDefault();
    const definition = name.nextElementSibling;
    if (definition?.matches('dd')) definition.scrollIntoView({ block: 'nearest' });
    name.scrollIntoView({ block: 'nearest' });
  });
  aside.append(dl);
  if (info.previous !== undefined) {
    const p = doc.createElement('p');
    p.className = 'inspector-corrected';
    p.textContent = `Corrected by expert (was ${info.previous})`;
    aside.append(p);
  }
  aside.append(note, link);
  if (evidence) aside.append(renderSequenceEvidence(doc, evidence));
  if (support) aside.append(renderSupportEvidence(doc, support.evidence, support.excerptOf));
  if (register) aside.append(renderRegisterFlag(doc, register));
  return aside;
}

/**
 * The anchored method-text list: one entry per genre move holding its definition.
 * @param {Document} doc @param {any} genre
 */
export function renderMethodTexts(doc, genre) {
  const section = doc.createElement('section');
  section.className = 'method-texts';
  const h = doc.createElement('h2');
  h.textContent = 'Method text';
  const dl = doc.createElement('dl');
  const list = genre && Array.isArray(genre.moves) ? genre.moves : [];
  for (const m of list) {
    if (!m || typeof m.id !== 'string') continue;
    const dt = doc.createElement('dt');
    dt.id = anchorId(m.id);
    dt.textContent = typeof m.name === 'string' && m.name ? m.name : m.id;
    const dd = doc.createElement('dd');
    dd.textContent = typeof m.definition === 'string' && m.definition ? m.definition : NO_METHOD;
    dl.append(dt, dd);
  }
  section.append(h, dl);
  return section;
}

/**
 * Wire an inspector panel to an editor DOM: mouseover shows the hovered mark, mouseleave falls
 * back to the selection's mark; `update(view)` reads the selection. O(1) per event.
 * IN-02: optional `getEvidence(el)` supplies sequence evidence for a move mark.
 * @param {HTMLElement} editorDom @param {HTMLElement} mount @param {() => any} getGenre
 * @param {(el: Element) => SequenceEvidence | null} [getEvidence]
 * @param {(el: Element) => SupportView | null} [getSupport] IN-03: support flag for a move mark.
 * @param {(el: Element) => RegisterFlag | null} [getRegister] IN-04: register flag for a move mark.
 * @param {(el: Element, label: string) => void} [onCorrect] IN-05: adds the "Correct label"
 *   control to the panel of the selected mark when it is paragraph-level (`data-signal-level`
 *   absent or `paragraph`); called with the chosen genre move id on Save. IN-10: a paragraph-level
 *   mark that is not the selected one gets a line saying to click it first. IN-09: a mark of any
 *   other level gets a line saying that labels are corrected at the paragraph level.
 */
export function mountInspector(editorDom, mount, getGenre, getEvidence, getSupport, getRegister, onCorrect) {
  const doc = mount.ownerDocument;
  /** @type {any} the view last given to `update` */
  let lastView = null;
  // IN-10: looked up each time, since the editor may have redrawn the mark's element since.
  /** @returns {Element | null} the mark at the selection's start */
  const selectedMark = () => {
    if (!lastView) return null;
    try {
      const { node } = lastView.domAtPos(lastView.state.selection.from);
      const base = node && node.nodeType === 1 ? node : node && node.parentElement;
      return base && typeof base.closest === 'function' ? base.closest('[data-signal-kind]') : null;
    } catch { return null; }
  };
  /** @param {Element | null} pointed the mark under the mouse, or null for the selected one */
  const show = (pointed) => {
    const selected = selectedMark();
    const el = pointed ?? selected;
    const info = el ? inspectSignal(signalAttrs(el), getGenre()) : null;
    const isMove = info?.signal === 'Move';
    const ev = el && isMove && getEvidence ? getEvidence(el) : null;
    const sup = el && info && getSupport ? getSupport(el) : null;
    const reg = el && info && getRegister ? getRegister(el) : null;
    const panel = renderInspector(doc, info, ev, sup, reg);
    // IN-08: a correction is a paragraph's move label, so non-move, section or sentence marks have no control.
    const level = el?.getAttribute('data-signal-level') ?? 'paragraph';
    if (el && isMove && onCorrect && level === 'paragraph' && el === selected) {
      const genre = getGenre();
      const moves = genre && Array.isArray(genre.moves) ? genre.moves : [];
      const target = el;
      // IN-06: right after the "Method" link, before any evidence section, so that Save stays in view.
      panel.querySelector(':scope > a')?.after(renderCorrectionControl(doc, { moves, current: info.methodId,
        onSave: (id) => onCorrect(target, id) }));
    } else if (el && isMove && onCorrect) {
      // IN-09, IN-10: say where or how a label is corrected, in the place of the control.
      const hint = doc.createElement('p');
      hint.className = 'inspector-correct-hint';
      hint.textContent = level === 'paragraph' ? 'Click the passage to correct its label.'
        : 'Labels are corrected at the paragraph level.';
      panel.querySelector(':scope > a')?.after(hint);
    }
    mount.replaceChildren(panel);
  };
  /** @param {Event} e */
  const over = (e) => {
    const t = /** @type {any} */ (e.target);
    const el = t && typeof t.closest === 'function' ? t.closest('[data-signal-kind]') : null;
    show(el && editorDom.contains(el) ? el : null);
  };
  const leave = () => show(null);
  editorDom.addEventListener('mouseover', over);
  editorDom.addEventListener('mouseleave', leave);
  show(null);
  return {
    /** @param {any} view */
    update(view) {
      lastView = view;
      show(null);
    },
    destroy() {
      editorDom.removeEventListener('mouseover', over);
      editorDom.removeEventListener('mouseleave', leave);
    },
  };
}

/**
 * A ProseMirror plugin whose view update re-reads the selection into the inspector. `PluginCtor`
 * is passed in so this module stays free of editor imports. @param {any} PluginCtor
 * @param {() => ReturnType<typeof mountInspector> | null} getInspector
 */
export function inspectorPlugin(PluginCtor, getInspector) {
  return new PluginCtor({
    view: (/** @type {any} */ view) => {
      getInspector()?.update(view);
      return {
        update: (/** @type {any} */ v, /** @type {any} */ prev) => {
          if (prev && v.state.selection.eq(prev.selection) && v.state.doc.eq(prev.doc)) return;
          getInspector()?.update(v);
        },
      };
    },
  });
}
