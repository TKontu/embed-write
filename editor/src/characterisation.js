// @ts-check
// DE-12 (D-050): the characterisation of a placement report, shown on the first screen. From the
// sidecar service/demo_characterisation.py writes (offsets, zone names, scores; no text):
// (1) a zone band in the left margin of each paragraph that has a zone: the ZP-01 agreed label, or
// the arm-D probe's prediction (lighter, striped); (2) epistemic highlights per sentence, one
// background colour per dimension, each dimension toggleable, a sentence highlighted when its score
// is at or above the dimension's stored threshold (never tuned here). Decorations only (IA-02): the
// document is never changed. Colours: the DE-17 palette (Okabe-Ito hues, per theme). Production caller: editor/demo/app.js.
import { Decoration, DecorationSet } from '@milkdown/prose/view';
import { Plugin, PluginKey } from '@milkdown/prose/state';
import { DIMS, ZONES } from './palette.js';

export const ZONE_LABEL = 'LLM-read zone, weak';
export const SCORE_LABEL = 'LLM-built scores, no person has judged them';
export const characterisationKey = new PluginKey('demoCharacterisation');
/** By zone: the palette's custom property per theme (DE-17, editor/src/palette.js; vermilion is the placement marks'). */
export const ZONE_COLOURS = Object.fromEntries(ZONES.map((z) => [z, `var(--zone-${z})`]));
/** By epistemic dimension: the palette's fill per theme (DE-17; demo.css draws `.ep-hl.ep-<key>` with it). */
export const DIM_COLOURS = Object.fromEntries(DIMS.map((d) => [d, `var(--hl-${d})`]));

/** @param {any} side */
export function checkCharacterisation(side) {
  if (!side || typeof side !== 'object' || side.row !== 'DE-12') throw new Error('characterisation sidecar must be DE-12\'s');
  if (side.wording?.zone_label !== ZONE_LABEL || side.wording?.score_label !== SCORE_LABEL) throw new Error('characterisation labels differ');
  if (typeof side.report_sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(side.report_sha256)) throw new Error('characterisation report_sha256 missing');
  if (!Array.isArray(side.zones) || !side.zones.every((z) => z in ZONE_COLOURS)) throw new Error('characterisation zones unknown');
  if (!Array.isArray(side.dimensions) || !side.dimensions.every((d) => d.key in DIM_COLOURS && typeof d.threshold === 'number')) {
    throw new Error('characterisation dimensions unknown');
  }
  const span = (p) => p && Number.isInteger(p.start) && Number.isInteger(p.end) && p.start >= 0 && p.end > p.start;
  if (!Array.isArray(side.paragraphs) || !side.paragraphs.every((p) => span(p) && side.zones.includes(p.zone) && ['agreed', 'probe'].includes(p.source))) {
    throw new Error('bad characterisation paragraph');
  }
  if (!Array.isArray(side.sentences) || !side.sentences.every((s) => span(s) && Array.isArray(s.scores) && s.scores.length === side.dimensions.length)) {
    throw new Error('bad characterisation sentence');
  }
  return side;
}

/**
 * The document's text with the position of each character; blocks joined by a newline (no position).
 * @param {import('@milkdown/prose/model').Node} doc
 */
function docText(doc) {
  let text = '';
  /** @type {number[]} */
  const pos = [];
  doc.forEach((block, offset) => {
    if (text) { text += '\n'; pos.push(-1); }
    block.descendants((n, p) => {
      if (n.isText && n.text) {
        for (let k = 0; k < n.text.length; k += 1) pos.push(offset + 1 + p + k);
        text += n.text;
      }
      return true;
    });
  });
  return { text, pos };
}

/**
 * @typedef {{ block: number, from: number, zone: string, source: string, anchor: { from: number, to: number } }} Band
 * @typedef {{ from: number, to: number, dims: string[] }} Highlight
 */

/** DE-15: a blank-line run in the Markdown, a paragraph break (the shown text joins blocks with one newline). */
const BLANK = /\n[ \t]*\n\s*/g;

/** DE-15: a slice as the page shows it: a backslash escape shows the escaped punctuation (CommonMark), other
 * inline marks are not shown, a crossed blank line is the blocks' line break. @param {string} slice */
function bare(slice) {
  return slice.replace(BLANK, '\n').replace(/\\([!-/:-@[-`{-~])|[*_`\\]/g, (_m, esc) => esc ?? '');
}

/** @param {string} hay @param {string} needle @returns {number[]} every start, overlapping */
function every(hay, needle) {
  const got = [];
  for (let k = hay.indexOf(needle); k >= 0; k = hay.indexOf(needle, k + 1)) got.push(k);
  return got;
}

/**
 * Resolve the sidecar against the opened document: each span's text (sliced from the Markdown) is found in the
 * document as shown, else dropped and counted (never guessed). DE-15: the slice as it stands, or, when it is not
 * in the shown text, with the inline marks removed and one crossed blank line as the blocks' line break (more
 * than one: dropped). A span with `occ`/`of` (the builder's k-th of n; absent: 1 of 1) is taken at the k-th
 * occurrence only when the shown text holds exactly n; DE-16: such a span is always matched with the marks removed,
 * the form in which the builder (`page_safe`) counted, never by the raw slice. A match across blocks is split into one range per block.
 * @param {string} markdown @param {any} side @param {import('@milkdown/prose/model').Node} doc
 * @returns {{ bands: Band[], highlights: Highlight[], dropped: { bands: number, highlights: number } }}
 */
export function resolveCharacterisation(markdown, side, doc) {
  const { text, pos } = docText(doc);
  const find = (/** @type {{ start: number, end: number, occ?: number, of?: number }} */ s) => {
    if (s.end > markdown.length) return null;
    let want = markdown.slice(s.start, s.end);
    // DE-16: the builder counts `occ`/`of` in the mark-free form, so a counted span is always matched in it.
    const counted = s.occ !== undefined || s.of !== undefined;
    if (counted || !text.includes(want)) {
      if ((want.match(BLANK) ?? []).length > 1) return null;
      want = bare(want);
    }
    const occ = s.occ ?? 1, of = s.of ?? 1;
    const at = want ? every(text, want) : [];
    if (at.length !== of || occ < 1 || occ > of) return null;
    const k = at[occ - 1];
    /** @type {{ from: number, to: number }[]} */
    const parts = [];
    for (let j = k; j < k + want.length; j += 1) {
      if (pos[j] < 0) continue;
      const last = parts[parts.length - 1];
      if (last && pos[j - 1] >= 0 && j > k) last.to = pos[j] + 1; else parts.push({ from: pos[j], to: pos[j] + 1 });
    }
    return parts.length ? parts : null;
  };
  /** @type {Band[]} */
  const bands = [];
  const seen = new Set();
  const dropped = { bands: 0, highlights: 0 };
  for (const p of side.paragraphs) {
    const at = find(p)?.[0];
    if (!at) { dropped.bands += 1; continue; }
    const $at = doc.resolve(at.from);
    const block = $at.index(0);
    if (seen.has(block)) { dropped.bands += 1; continue; }
    seen.add(block);
    bands.push({ block, from: $at.before(1) + 1, zone: p.zone, source: p.source, anchor: at });
  }
  /** @type {Highlight[]} */
  const highlights = [];
  for (const s of side.sentences) {
    const at = find(s);
    if (!at) { dropped.highlights += 1; continue; }
    const dims = side.dimensions.filter((/** @type {any} */ d, /** @type {number} */ k) => s.scores[k] >= d.threshold).map((/** @type {any} */ d) => d.key);
    if (dims.length) for (const part of at) highlights.push({ ...part, dims });
  }
  return { bands, highlights, dropped };
}

/** @param {Document} dom @param {Band} band */
function bandEl(dom, band) {
  const el = dom.createElement('span');
  el.className = `zone-band zone-${band.zone} zone-src-${band.source}`;
  el.setAttribute('contenteditable', 'false');
  el.setAttribute('aria-hidden', 'true');
  el.dataset.zone = band.zone;
  el.dataset.source = band.source;
  el.style.setProperty('--zone-colour', /** @type {any} */ (ZONE_COLOURS)[band.zone]);
  el.title = `${ZONE_LABEL}: ${band.zone} (${band.source === 'agreed' ? 'agreed by two LLM readers' : 'probe, did not reach the pass bar'})`;
  return el;
}

/**
 * Plugin state. `anchors` (one hidden range per band, over the sentence that located its paragraph)
 * and `hl` (the highlights) are made once from the document as opened and only mapped from then on;
 * the band widgets are rebuilt from the anchors after each change (as the placement marks are from
 * their underlines), so a paragraph split or joined and undone keeps its band. `off`: dimensions hidden.
 * @typedef {{ anchors: DecorationSet, hl: DecorationSet, off: Set<string>, shown: DecorationSet }} CharState
 */

/**
 * @param {import('@milkdown/prose/model').Node} doc @param {DecorationSet} anchors @param {DecorationSet} hl
 * @param {Set<string>} off @returns {CharState}
 */
function compose(doc, anchors, hl, off) {
  const seen = new Set();
  const widgets = [];
  for (const a of anchors.find()) {
    const $a = doc.resolve(a.from);
    if ($a.depth < 1) continue;
    const at = $a.before(1) + 1;
    if (seen.has(at)) continue;
    seen.add(at);
    const band = /** @type {Band} */ (a.spec.band);
    widgets.push(Decoration.widget(at, (view) => bandEl(view.dom.ownerDocument, band),
      { side: -2, ignoreSelection: true, key: `zone-${at}-${band.zone}-${band.source}` }));
  }
  const lit = [];
  for (const h of hl.find()) {
    const dims = /** @type {string[]} */ (h.spec.dims).filter((d) => !off.has(d));
    if (dims.length) lit.push(hlDecoration(h.from, h.to, dims));
  }
  return { anchors, hl, off, shown: DecorationSet.create(doc, [...widgets, ...lit]) };
}

/**
 * @param {Band[]} bands @param {Highlight[]} highlights
 * @param {() => number} [coveredTop] pixels at the window's top covered by the header and the legends:
 * scrolling a position into view keeps it below them (ProseMirror's scrollMargin, read on each scroll).
 */
export function characterisationPlugin(bands, highlights, coveredTop = () => 0) {
  return new Plugin({
    key: characterisationKey,
    state: {
      init: (_c, state) => {
        const anchors = DecorationSet.create(state.doc, bands.map((b) => Decoration.inline(b.anchor.from, b.anchor.to, {}, { band: b })));
        const hl = DecorationSet.create(state.doc,
          highlights.map((h) => Decoration.inline(h.from, h.to, {}, { dims: h.dims })));
        return compose(state.doc, anchors, hl, new Set());
      },
      apply: (tr, /** @type {CharState} */ value) => {
        let { anchors, hl, off } = value;
        const meta = tr.getMeta(characterisationKey);
        if (!tr.docChanged && !meta) return value;
        if (tr.docChanged) { anchors = anchors.map(tr.mapping, tr.doc); hl = hl.map(tr.mapping, tr.doc); }
        if (meta && typeof meta.dim === 'string') {
          off = new Set(off);
          if (meta.on) off.delete(meta.dim); else off.add(meta.dim);
        }
        return compose(tr.doc, anchors, hl, off);
      },
    },
    props: {
      decorations: (state) => characterisationKey.getState(state)?.shown,
      get scrollMargin() { return { top: coveredTop() + 8, bottom: 8, left: 5, right: 5 }; },
    },
  });
}

/**
 * Show or hide one dimension's highlights. Changes no text.
 * @param {import('@milkdown/prose/view').EditorView} view @param {string} dim @param {boolean} on
 */
export function setDimension(view, dim, on) {
  view.dispatch(view.state.tr.setMeta(characterisationKey, { dim, on }));
}

/**
 * DE-18: one band per dimension, equal and top to bottom in the order given (the legend's), as one
 * hard-stop linear-gradient over the palette's custom properties (no colour of its own).
 * @param {string[]} dims @returns {string}
 */
export function bandsBackground(dims) {
  const n = dims.length;
  const pc = (/** @type {number} */ k) => `${+((100 * k) / n).toFixed(4)}%`;
  return `linear-gradient(to bottom, ${dims.map((d, k) => `var(--hl-${d}) ${pc(k)} ${pc(k + 1)}`).join(', ')})`;
}

/**
 * The highlight decoration of one range for the dimensions shown: one dimension as before (its class); several
 * add `ep-bands` and the gradient (demo.css clears the single fill under it, so each pixel carries one fill).
 * @param {number} from @param {number} to @param {string[]} dims in the legend's order
 */
function hlDecoration(from, to, dims) {
  const cls = `ep-hl ${dims.map((d) => `ep-${d}`).join(' ')}`;
  const attrs = dims.length > 1 ? { class: `${cls} ep-bands`, style: `background-image: ${bandsBackground(dims)}` } : { class: cls };
  return Decoration.inline(from, to, attrs);
}

const fmt2 = (/** @type {number} */ x) => x.toFixed(2);

/**
 * The two legends: zones (with the source of the bands and the probe's stored kappas) and the
 * epistemic dimensions (each with its toggle and threshold). Every figure is the sidecar's.
 * DE-20: `opts.orderShown` (demo/app.js, when DE-19's order marks are drawn) replaces the source line's
 * "No claim about order or structure."; without it the output is unchanged.
 * @param {Document} dom @param {any} side @param {(dim: string, on: boolean) => void} onToggle
 * @param {{ orderShown?: boolean }} [opts]
 */
export function renderCharacterisationLegends(dom, side, onToggle, opts = {}) {
  const box = dom.createElement('div');
  box.className = 'char-legends';
  const zone = dom.createElement('section');
  zone.className = 'char-legend char-legend-zones';
  zone.setAttribute('aria-label', ZONE_LABEL);
  const zh = dom.createElement('h3');
  zh.textContent = ZONE_LABEL;
  const zl = dom.createElement('ul');
  zl.className = 'char-zone-list';
  for (const z of side.zones) {
    const li = dom.createElement('li');
    li.dataset.zone = z;
    const sw = dom.createElement('span');
    sw.className = `char-swatch zone-${z}`;
    sw.style.setProperty('--zone-colour', /** @type {any} */ (ZONE_COLOURS)[z]);
    li.append(sw, z);
    zl.append(li);
  }
  const k = side.zone_probe.kappas.map((/** @type {any} */ d) => fmt2(d.kappa)).join(' and ');
  const src = dom.createElement('p');
  src.className = 'char-source';
  const solid = dom.createElement('span');
  solid.className = 'char-swatch char-src-agreed';
  const light = dom.createElement('span');
  light.className = 'char-swatch char-src-probe';
  src.append(solid, ' agreed by two LLM readers; ', light,
    ` lighter: probe guess, below ZP-01's pass bar (held-out kappa ${k}, bar ${fmt2(side.zone_probe.pass_kappa)}). `
    + (opts.orderShown ? 'Order: see the margin marks and their strength line.' : 'No claim about order or structure.'));
  zone.append(zh, zl, src);

  const ep = dom.createElement('section');
  ep.className = 'char-legend char-legend-scores';
  ep.setAttribute('aria-label', SCORE_LABEL);
  const eh = dom.createElement('h3');
  eh.textContent = SCORE_LABEL;
  const el = dom.createElement('ul');
  el.className = 'char-dim-list';
  for (const d of side.dimensions) {
    const li = dom.createElement('li');
    li.dataset.dim = d.key;
    const lab = dom.createElement('label');
    const box2 = dom.createElement('input');
    box2.type = 'checkbox';
    box2.checked = true;
    box2.className = 'char-toggle';
    box2.dataset.dim = d.key;
    box2.addEventListener('change', () => onToggle(d.key, box2.checked));
    const sw = dom.createElement('span');
    sw.className = `char-swatch ep-hl ep-${d.key}`;
    lab.append(box2, sw, ` ${d.name}`);
    const th = dom.createElement('span');
    th.className = 'char-threshold';
    // DE-13 (1): the scores are the probe's log-odds, so the cut says its scale (wording only).
    th.textContent = ` ≥ ${d.threshold}${/log-odds/.test(side.score_scale ?? '') ? ' (log-odds)' : ''}`;
    li.append(lab, th);
    el.append(li);
  }
  const note = dom.createElement('p');
  note.className = 'char-source';
  const fb = (side.fallback_threshold_dimensions ?? []).map((/** @type {string} */ key) =>
    side.dimensions.find((/** @type {any} */ d) => d.key === key)?.name ?? key);
  note.textContent = 'EP-52 probe score at or above the threshold.'
    + (fb.length === side.dimensions.length ? ' None is stored in EP-52 for any of the four: 0.5 used.'
      : fb.length ? ` None is stored in EP-52 for ${fb.join(', ')}: 0.5 used.` : '');
  const pm = dom.createElement('p');
  pm.className = 'char-source';
  const dia = dom.createElement('span');
  dia.className = 'char-mark';
  dia.textContent = '◆';
  pm.append(dia, ' and outline: machine suggestion.');
  const sev = dom.createElement('p');
  sev.className = 'char-source char-several';
  sev.textContent = 'A sentence can carry several: one band each.';
  ep.append(eh, el, sev, note, pm);
  box.append(zone, ep);
  return box;
}
