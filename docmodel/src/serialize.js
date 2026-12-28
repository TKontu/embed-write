// @ts-check
/**
 * DM-02 serializer: ProseMirror doc under `schema` -> Markdown, reproducing the source-convention
 * attrs DM-01 records (em/strong marker, heading setext, code fence, bullet marker, link/image ref).
 * Unwired by design: DM-03 (round-trip suite) and ED-01 consume serializeMarkdown.
 */

/** @typedef {import('prosemirror-model').Node} PMNode */
/** @typedef {import('prosemirror-model').Mark} PMMark */
/** @typedef {{ wrapWidth?: number }} SerializeOptions */

const BREAK = '\u0000'; // breakable space placeholder (from text content only)
import { Mark } from 'prosemirror-model';
import { parseUnsettled } from './parse.js'; // used only at call time (parse.js imports this module)

/**
 * Serialize a ProseMirror doc back to Markdown.
 * @param {PMNode} doc
 * @param {SerializeOptions} [opts] wrapWidth: rewrap paragraphs at text spaces (default: no rewrap)
 * @returns {string}
 */
export function serializeMarkdown(doc, opts = {}) {
  /** @type {Map<string, {href: string, title: string|null}>} */
  const defs = new Map();
  // A label with `|` is written `\|` in a table cell, and all uses of a label must be spelled alike.
  let pipes = false;
  doc.descendants((n) => { if (n.type.name === 'table') pipes = true; return !pipes && !n.isTextblock; });
  const ctx = { opts, defs, pipes };
  const parts = children(doc, ctx);
  // FM-07: a leading thematic break keeps its source marker, but a leading `---` would reopen as
  // YAML front matter if a later line closed it (DM-04 fuzz finding), so that case uses `***`.
  const first = doc.firstChild;
  if (first?.type.name === 'thematic_break') {
    const marker = first.attrs.marker ?? '***';
    parts[0] = marker === '---' && /^---[ \t]*$/m.test(parts.slice(1).join('\n\n')) ? '***' : marker;
  }
  if (defs.size) {
    parts.push([...defs].map(([ref, d]) => `[${refLabel(ref, pipes)}]: ${destination(d.href)}${titlePart(d.title)}`).join('\n'));
  }
  return parts.length ? parts.join('\n\n') + '\n' : '';
}

/** @param {PMNode} node @param {any} ctx @returns {string[]} */
function children(node, ctx) {
  /** @type {string[]} */
  const out = [];
  node.forEach((child) => out.push(block(child, ctx)));
  return out;
}

/** List item blocks; a nested list directly follows its lead block (tight; spread is not recorded). */
/** @param {PMNode} item @param {any} ctx */
function itemBody(item, ctx) {
  const parts = children(item, ctx);
  let out = parts[0] ?? '';
  for (let i = 1; i < parts.length; i++) {
    const t = item.child(i).type.name;
    out += (t === 'bullet_list' || t === 'ordered_list' ? '\n' : '\n\n') + parts[i];
  }
  return out;
}

/** @param {string} text @param {string} first @param {string} rest */
function indent(text, first, rest) {
  return text.split('\n').map((l, i) => {
    const p = i === 0 ? first : rest;
    return l === '' ? p.trimEnd() : p + l;
  }).join('\n');
}

/** @param {PMNode} node @param {any} ctx @returns {string} */
function block(node, ctx) {
  switch (node.type.name) {
    case 'paragraph':
    case 'heading':
      return render(node, ctx, relaxedOk(node), ctx.opts.wrapWidth);
    case 'blockquote':
      return indent(children(node, ctx).join('\n\n'), '> ', '> ');
    case 'bullet_list':
    case 'ordered_list': {
      const items = [];
      let n = node.attrs.start ?? 1;
      for (let i = 0; i < node.childCount; i++) {
        const item = node.child(i);
        const marker = node.type.name === 'bullet_list' ? node.attrs.marker : `${n++}.`;
        const box = item.attrs.checked === true ? '[x] ' : item.attrs.checked === false ? '[ ] ' : '';
        const body = itemBody(item, ctx);
        const pad = ' '.repeat(marker.length + 1);
        items.push(body ? indent(box + body, marker + ' ', pad) : marker + (box ? ' ' + box.trimEnd() : ''));
      }
      return items.join('\n');
    }
    case 'code_block': {
      const text = node.textContent;
      const { fence, lang } = node.attrs;
      if (fence === '' && !lang && text.trim() !== '') return indent(text, '    ', '    ');
      const ch = fence && fence[0] === '~' ? '~' : '`';
      let len = Math.max(3, fence ? fence.length : 3);
      for (const m of text.match(new RegExp(`^ {0,3}${ch === '`' ? '`' : '~'}{3,}`, 'gm')) ?? []) {
        len = Math.max(len, m.trim().length + 1);
      }
      const f = ch.repeat(len);
      return `${f}${lang ?? ''}\n${text ? text + '\n' : ''}${f}`;
    }
    case 'thematic_break':
      return node.attrs.marker;
    case 'html_block':
      return node.attrs.value;
    case 'front_matter':
      return `---\n${node.attrs.value}\n---`;
    case 'footnote_definition': {
      const body = children(node, ctx).join('\n\n');
      return indent(body, `[^${node.attrs.label}]: `, '    ').replace(/[ \t\n]+$/, '');
    }
    case 'table': {
      const rows = [];
      node.forEach((row) => {
        const cells = [];
        // Cells hold inline content only: no block line-start escaping (DM-06).
        row.forEach((cell) => cells.push(render(cell, ctx, relaxedOk(cell))));
        rows.push(`| ${cells.join(' | ')} |`);
      });
      const aligns = [];
      node.firstChild?.forEach((cell) => {
        aligns.push({ left: ':--', right: '--:', center: ':-:' }[cell.attrs.align] ?? '---');
      });
      rows.splice(1, 0, `| ${aligns.join(' | ')} |`);
      return rows.join('\n');
    }
    default:
      throw new Error(`serializeMarkdown: unknown block node ${node.type.name}`);
  }
}

/** Escape line-start constructs, then wrap (optional) and resolve break placeholders. */
/** @param {string} s @param {number} [width] @param {boolean} [noLineStart] */
function finishInline(s, width, noLineStart) {
  let lines = s.split('\n');
  if (width && width > 0) lines = lines.flatMap((l) => wrap(l, width));
  return lines.map((l) => { const t = l.split(BREAK).join(' '); return noLineStart ? t : escapeLineStart(t); }).join('\n');
}

/** @param {string} line @param {number} width */
function wrap(line, width) {
  const words = line.split(BREAK);
  const out = [];
  let cur = '';
  for (const w of words) {
    if (cur && (cur + ' ' + w).length > width) { out.push(cur); cur = w; } else cur = cur ? cur + BREAK + w : w;
  }
  out.push(cur);
  return out;
}

/** @param {string} l */
function escapeLineStart(l) {
  return l
    .replace(/^(\s*)([#>+\-=])/, '$1\\$2')
    .replace(/^(\s*\d+)([.)])/, '$1\\$2');
}

/** Base escaping: every inline-significant character. @param {string} t @param {boolean} inTable */
function escapeStrict(t, inTable) {
  let s = t.replace(/[\\`*_[\]<~]/g, '\\$&').replace(/&(?=#?\w+;)/g, '\\&');
  if (inTable) s = s.replace(/\|/g, '\\|');
  return s;
}

const RELAXED = [/[\\`*[\]~_]/g, /[\\`*[\]~]|(?<![\p{L}\p{N}])_|_(?![\p{L}\p{N}])/gu];
const RELAXED_NO_TILDE = [/[\\`*[\]_]/g, /[\\`*[\]]|(?<![\p{L}\p{N}])_|_(?![\p{L}\p{N}])/gu];

const TILDE = '\uE000';
const PUNCT = /[\p{P}\p{S}]/u, SPACE = /\s/u;
const WORD_END = /[^\p{P}\p{S}\s\u0000]$/u; // \u0000 is BREAK

/**
 * Offsets (in `parent`'s content) of `~` that can neither open nor close strikethrough: in a run
 * of 1-2 (3+ could be a fence) with no same-length partner a GFM opener (left-flanking) or closer
 * (right-flanking) could pair with. Leaf nodes count as a space. One linear pass. Caller: inline.
 * @param {PMNode} parent @returns {Set<number>}
 */
function bareTildes(parent) {
  let s = '';
  parent.forEach((k) => { s += k.isText ? k.text : ' '.repeat(k.nodeSize); });
  const runs = [];
  for (const m of s.matchAll(/~+/g)) {
    const i = m.index, n = m[0].length;
    if (n > 2) continue;
    const b = s[i - 1] ?? ' ', a = s[i + n] ?? ' ';
    const left = !SPACE.test(a) && (!PUNCT.test(a) || SPACE.test(b) || PUNCT.test(b));
    const right = !SPACE.test(b) && (!PUNCT.test(b) || SPACE.test(a) || PUNCT.test(a));
    runs.push({ i, n, left, right });
  }
  const firstOpen = [Infinity, Infinity, Infinity], lastClose = [-1, -1, -1];
  for (const r of runs) {
    if (r.left) firstOpen[r.n] = Math.min(firstOpen[r.n], r.i);
    if (r.right) lastClose[r.n] = Math.max(lastClose[r.n], r.i);
  }
  const bare = new Set();
  for (const r of runs) {
    if ((r.left && lastClose[r.n] > r.i) || (r.right && firstOpen[r.n] < r.i)) continue;
    for (let j = 0; j < r.n; j++) bare.add(r.i + j);
  }
  return bare;
}

/**
 * Relaxed escaping, used only in a textblock whose relaxed form is verified by reparse (relaxedOk).
 * @param {string} t @param {boolean} inTable
 * @param {(i: number) => boolean} [bare] true for an offset in `t` whose `~` cannot pair (bareTildes)
 */
function escapeText(t, inTable, bare) {
  // Intraword `_` (alphanumerics both sides) can neither open nor close emphasis; `<` before
  // whitespace, a or digit cannot start an autolink or HTML. Both are left bare.
  // In a word holding `@` every `_` stays escaped: left bare, an escape after the word would make
  // the word an e-mail autolink. Word by word, so a long token costs linear time.
  // A `~` that cannot pair can open neither strikethrough nor a fence; the rest are marked with a
  // private-use placeholder and escaped last.
  const tilde = bare && !t.includes(TILDE);
  if (tilde) t = t.replace(/~/g, (c, i) => (bare(i) ? c : TILDE));
  const [at, plain] = tilde ? RELAXED_NO_TILDE : RELAXED;
  let s = t.replace(/\S+/g, (w) => w.replace(w.includes('@') ? at : plain, '\\$&'))
    .replace(/<(?!\d|[ \t]+\S)/g, '\\<').replace(/&(?=#?\w+;)/g, '\\&');
  if (inTable) s = s.replace(/\|/g, '\\|');
  return tilde ? s.replaceAll(TILDE, '\\~') : s;
}

/** @param {string} href */
function destination(href) {
  // A backslash before ASCII punctuation would be read back as an escape (DM-03 corpus finding).
  const h = href.replace(/\\(?=[!-/:-@[-`{-~]|$)/g, '\\\\');
  return /[\s<>]|^$/.test(h) || /[()]/.test(h) ? `<${h.replace(/[<>]/g, '\\$&')}>` : h;
}

/**
 * A reference label is stored unescaped; bare, a bracket in it would end the label (DM-08: the label
 * of a shortcut reference around a code span is the span). Callers: the references and definitions.
 * @param {string} ref @param {boolean} pipes also write `|` as `\|`
 */
function refLabel(ref, pipes) {
  const s = ref.replace(/\\(?=[!-/:-@[-`{-~]|$)/g, '\\\\').replace(/[[\]]/g, '\\$&').replace(/&(?=#?\w+;)/g, '\\&');
  return cellPipes(s, pipes);
}

/** @param {string|null} title */
function titlePart(title) {
  return title == null ? '' : ` "${title.replace(/["\\]/g, '\\$&')}"`;
}

/** @param {string} t @param {boolean} [inTable] */
function codeSpan(t, inTable) {
  const runs = t.match(/`+/g) ?? [];
  let n = 1;
  while (runs.some((r) => r.length === n)) n++;
  const tick = '`'.repeat(n);
  const pad = /^`|`$/.test(t) || (/^ .* $/.test(t) && t.trim() !== '') ? ' ' : '';
  // GFM splits table cells on `|` before parsing code spans; `\|` keeps one cell.
  const body = inTable ? t.replace(/\|/g, '\\|') : t;
  return tick + pad + body + pad + tick;
}

const ORDER = ['link', 'strike', 'em', 'strong'];

/**
 * The Markdown of one textblock (paragraph, heading, table cell) in its block form, before list or
 * quote indentation. `relaxed` writes literal autolinks bare and uses the relaxed escapes; strict is
 * the base serializer (links bracketed, every special character escaped).
 * @param {PMNode} node @param {any} ctx @param {boolean} relaxed @param {number} [width]
 */
function render(node, ctx, relaxed, width) {
  if (node.type.name === 'table_cell') return cellEdges(inline(node, ctx, true, relaxed)).split(BREAK).join(' ').replace(/\n/g, ' ');
  if (node.type.name === 'paragraph') return finishInline(inline(node, ctx, false, relaxed), width);
  // After `## ` no line-start construct can open, so the relaxed (reparse-verified) ATX form skips
  // the line-start escapes (R269/A3).
  const atx = !(node.attrs.setext && node.attrs.level <= 2);
  const text = finishInline(cellEdges(inline(node, ctx, false, relaxed)), undefined, relaxed && atx);
  if (node.attrs.setext && node.attrs.level <= 2 && text) {
    const last = text.split('\n').pop() ?? '';
    return `${text}\n${(node.attrs.level === 1 ? '=' : '-').repeat(Math.max(3, last.length))}`;
  }
  return `${'#'.repeat(node.attrs.level)} ${escapeClosingHashes(text).replace(/\n/g, ' ')}`.replace(/[ \t]+$/, '');
}

/**
 * GFM trims spaces and tabs at the edges of a table cell or heading, so text spaces (BREAK) and tabs
 * there are written as character references, which the parser decodes back into the same text.
 * Linear scan from both ends. Caller: render (table cells and headings).
 * @param {string} s @returns {string}
 */
function cellEdges(s) {
  const ref = (c) => (c === '\t' ? '&#9;' : '&#32;');
  const edge = (c) => c === BREAK || c === '\t';
  let a = 0, b = s.length;
  while (a < b && edge(s[a])) a++;
  while (b > a && edge(s[b - 1])) b--;
  if (a === 0 && b === s.length) return s;
  return [...s.slice(0, a)].map(ref).join('') + s.slice(a, b) + [...s.slice(b)].map(ref).join('');
}

/**
 * Same result as `text.replace(/(?<!\\)#+$/, (m) => '\\' + m)` in linear time: that regex
 * backtracks quadratically over long `#` runs not at the end (R262/A1). Caller: render.
 * @param {string} text @returns {string}
 */
export function escapeClosingHashes(text) {
  let s = text.length;
  while (s > 0 && text[s - 1] === '#') s--;
  if (s === text.length) return text;
  if (s > 0 && text[s - 1] === '\\') s++;
  if (s === text.length) return text;
  return text.slice(0, s) + '\\' + text.slice(s);
}

const MAX_VERIFY = 20000;

/** @type {WeakMap<PMNode, boolean>} */
const verified = new WeakMap();

/**
 * True when the relaxed form of textblock `node` parses back, on its own, to exactly the same
 * inline content (text, marks, hrefs, `literal`). Callers: block() above (chooses the form) and
 * parse.js settle step (keeps `literal` only where the bare form is chosen), so both agree.
 * Only blocks whose relaxed form differs from the strict one are reparsed; results are cached per
 * (immutable) node, so a no-edit save reuses what parsing decided.
 * @param {PMNode} node
 */
export function relaxedOk(node) {
  let ok = verified.get(node);
  if (ok !== undefined) return ok;
  const ctx = { opts: {}, defs: new Map(), pipes: node.type.name === 'table_cell' };
  const loose = render(node, ctx, true), strict = render(node, ctx, false);
  ok = false;
  // Blocks past MAX_VERIFY keep the strict form: remark's own parse can be superlinear on long tokens.
  if (loose !== strict && loose.length <= MAX_VERIFY) {
    const got = reparse(node, loose, ctx.defs);
    // Equal to the model; or, without literals, equal to what the strict (base) form parses to, so
    // a block that base itself does not round-trip gets no new difference.
    // In the second case the reparsed block must render to the same text, so the next save is stable.
    ok = got != null && (got.eq(node.content) || (!hasLiteral(node) && got.eq(reparse(node, strict, ctx.defs) ?? node.content) &&
      render(node.copy(got), { ...ctx, defs: new Map() }, true) === loose));
  }
  verified.set(node, ok);
  return ok;
}

/** @param {PMNode} node */
export function hasLiteral(node) {
  let has = false;
  node.forEach((k) => { if (k.marks.some((m) => m.type.name === 'link' && m.attrs.literal)) has = true; });
  return has;
}

/**
 * Inline content `md` parses back to when it is the whole of a block of `node`'s kind, or null.
 * @param {PMNode} node @param {string} md @param {Map<string, {href: string, title: string|null}>} defs
 * @returns {import('prosemirror-model').Fragment | null}
 */
function reparse(node, md, defs) {
  const cell = node.type.name === 'table_cell';
  let src = cell ? `| ${md} |\n| --- |` : md;
  const notes = new Set();
  node.forEach((k) => { const f = k.marks.find((m) => m.type.name === 'footnote_reference'); if (f) notes.add(f.attrs.label); });
  for (const [ref, d] of defs) src += `\n\n[${refLabel(ref, cell)}]: ${destination(d.href)}${titlePart(d.title)}`;
  for (const label of notes) src += `\n\n[^${label}]: x`;
  let doc;
  try { doc = parseUnsettled(src + '\n'); } catch { return null; }
  let got = doc.firstChild;
  if (cell) got = got?.type.name === 'table' && got.childCount === 1 && got.firstChild?.childCount === 1 ? got.firstChild.firstChild : null;
  if (!got || got.type !== node.type || doc.childCount !== 1 + notes.size) return null;
  if (node.type.name === 'heading' && (got.attrs.level !== node.attrs.level || got.attrs.setext !== node.attrs.setext)) return null;
  return got.content;
}

/** @param {PMMark} m @param {any} ctx */
function open(m) {
  if (m.type.name === 'link') return '[';
  if (m.type.name === 'strike') return m.attrs.marker === '~' ? '~' : '~~';
  const c = m.attrs.marker === '_' ? '_' : '*';
  return m.type.name === 'em' ? c : c + c;
}

/** @param {PMMark} m @param {any} ctx @param {boolean} [inTable] */
function close(m, ctx, inTable) {
  if (m.type.name !== 'link') return open(m);
  const { href, title, ref } = m.attrs;
  if (ref != null) {
    if (!ctx.defs.has(ref)) ctx.defs.set(ref, { href, title });
    return `][${refLabel(ref, ctx.pipes)}]`;
  }
  return `](${cellPipes(destination(href) + titlePart(title), inTable)})`;
}

/**
 * GFM splits table cells on `|` before inline parsing, also inside link destinations and titles;
 * `\|` keeps one cell and reads back as `|`. Callers: close, write (images), refLabel.
 * @param {string} s @param {boolean} [inTable]
 */
function cellPipes(s, inTable) {
  return inTable ? s.replace(/\|/g, '\\|') : s;
}

/**
 * One inline node (or a part of its text), the marks to write and, for a reference, how often.
 * @typedef {{ node: PMNode, off: number, marks: readonly PMMark[], refs?: number }} Seg
 */

/** A code span or footnote reference: its Markdown starts and ends with punctuation. @param {Seg} s */
const isSpan = (s) => s.marks.some((m) => m.type.name === 'code' || m.type.name === 'footnote_reference');

/**
 * Inline content of a textblock. CommonMark has no emphasis delimiter between a letter and a code
 * span or reference (``*`x`*b``); only an edit can put one there. The mark is then left off the spans
 * (and spaces) at that end, so that no delimiter turns into text (DM-07).
 * @param {PMNode} parent @param {any} ctx @param {boolean} inTable @param {boolean} relaxed
 */
function inline(parent, ctx, inTable, relaxed) {
  /** @type {Seg[]} */
  let segs = [];
  parent.forEach((node, off) => { segs.push({ node, off, marks: node.marks }); });
  segs = references(segs);
  // Linear: one pass over the block's text (R269/A3, R270/A2).
  const bare = relaxed ? bareTildes(parent) : null;
  for (let split = false; ; split = true) {
    const { out, bad } = write(segs, ctx, inTable, relaxed, bare);
    if (!bad.length) return out;
    if (!split) { segs = segs.flatMap(splitSpaces); continue; }
    for (const { mark, i, step } of bad) {
      for (let k = i; segs[k] && mark.isInSet(segs[k].marks) && (isSpan(segs[k]) || /^\s+$/.test(segs[k].node.text ?? '')); k += step) {
        segs[k] = { ...segs[k], marks: mark.removeFromSet(segs[k].marks) };
      }
    }
    segs = joinCode(segs);
  }
}

/**
 * True when `mark`, opening at `at`, must stand outside `inner`: it goes on after `inner` ends, and
 * cut there its delimiters would stand next to a space (`[*x*](u)* y*`), where they are text (DM-08).
 * Walks at most to the end of either mark. Caller: write.
 * @param {Seg[]} segs @param {number} at @param {PMMark} inner @param {PMMark} mark
 */
function outlives(segs, at, inner, mark) {
  let end = at;
  for (; segs[end] && inner.isInSet(segs[end].marks); end++) if (!mark.isInSet(segs[end].marks)) return false;
  const last = segs[end - 1], next = segs[end];
  return next !== undefined && mark.isInSet(next.marks) &&
    ((!isSpan(last) && /\s$/.test(last.node.text ?? '')) || (!isSpan(next) && /^\s/.test(next.node.text ?? '')));
}

/** Text with its leading and trailing spaces as segments of their own. @param {Seg} seg @returns {Seg[]} */
function splitSpaces(seg) {
  const t = seg.node.text;
  if (!t || isSpan(seg)) return [seg];
  const a = t.length - t.trimStart().length, b = t.trimEnd().length;
  const cuts = a >= b ? [0, t.length] : [...new Set([0, a, b, t.length])];
  return cuts.slice(1).map((to, k) => ({ node: seg.node.cut(cuts[k], to), off: seg.off + cuts[k], marks: seg.marks }));
}

/** Code spans that now differ in no mark are one span again: `` `a``b` `` would read as other code. @param {Seg[]} segs */
function joinCode(segs) {
  /** @type {Seg[]} */
  const out = [];
  /** @type {string[]} */
  let texts = [];
  const flush = () => {
    const last = out[out.length - 1];
    if (texts.length > 1) last.node = last.node.type.schema.text(texts.join(''), last.node.marks);
  };
  for (const s of segs) {
    const last = out[out.length - 1];
    const code = s.marks.some((m) => m.type.name === 'code');
    if (code && last && Mark.sameSet(last.marks, s.marks)) { texts.push(s.node.text ?? ''); continue; }
    flush();
    out.push({ ...s });
    texts = code ? [s.node.text ?? ''] : [];
  }
  flush();
  return out;
}

/**
 * Sets `refs` and drops reference text that writes nothing. Text with one mark is one reference, also
 * when a part of its label was deleted. In a model without `again` (DM-09) adjacent references are one
 * run (`[^1][^1]` is "11"), so a run that repeats the label is that many references, each written
 * where its label starts. Other text in the run is not written: referencePlugin keeps it out.
 * @param {Seg[]} segs @returns {Seg[]}
 */
function references(segs) {
  const ref = (/** @type {Seg|undefined} */ s) => s?.marks.find((m) => m.type.name === 'footnote_reference');
  /** @type {Seg[]} */
  const out = [];
  for (let i = 0, j; i < segs.length; i = j) {
    const mark = ref(segs[i]);
    if (!mark) { out.push(segs[i]); j = i + 1; continue; }
    const l = mark.attrs.label;
    let text = '';
    for (j = i; j < segs.length && ref(segs[j])?.eq(mark); j++) text += segs[j].node.text ?? '';
    const whole = l !== '' && text === l.repeat(Math.floor(text.length / l.length));
    for (let k = i, at = 0; k < j; k++) {
      const end = at + (segs[k].node.text ?? '').length;
      const refs = whole ? Math.ceil(end / l.length) - Math.ceil(at / l.length) : Number(k === i);
      if (refs) out.push({ ...segs[k], refs });
      at = end;
    }
  }
  return out;
}

/**
 * Segments with a mark stack; text spaces become BREAK placeholders. `bad` lists the em and strong
 * delimiters between a span and a letter: the mark, the span's index, the direction into the mark.
 * @param {Seg[]} segs @param {any} ctx @param {boolean} inTable @param {boolean} relaxed @param {Set<number>|null} bare
 */
function write(segs, ctx, inTable, relaxed, bare) {
  /** @type {PMMark[]} */
  const stack = [];
  let out = '';
  /** @type {{ mark: PMMark, i: number, step: 1|-1, at: number }[]} */
  const edges = [];
  const sync = (/** @type {readonly PMMark[]} */ marks, /** @type {number} */ at) => {
    const keep = marks.filter((m) => ORDER.includes(m.type.name));
    let i = 0;
    while (i < stack.length && stack[i].isInSet(keep)) i++;
    while (stack.length > i) {
      const mark = /** @type {PMMark} */ (stack.pop());
      out += close(mark, ctx, inTable);
      if (mark.type.name !== 'link' && isSpan(segs[at - 1])) edges.push({ mark, i: at - 1, step: -1, at: out.length });
    }
    const add = keep.filter((m) => !m.isInSet(stack))
      .sort((a, b) => ORDER.indexOf(a.type.name) - ORDER.indexOf(b.type.name));
    // A mark that outlives the open link: close the link here and open it again inside the mark.
    const l = add.length ? stack.findIndex((m) => m.type.name === 'link') : -1;
    if (l >= 0 && add.some((m) => outlives(segs, at, stack[l], m))) {
      const link = stack[l];
      while (stack.length > l) {
        const mark = /** @type {PMMark} */ (stack.pop());
        out += close(mark, ctx, inTable);
        if (mark !== link) add.push(mark);
      }
      add.unshift(link);
    }
    // ORDER, except that a mark goes outside one it outlives; after a letter only a link can open.
    for (let k = 1; k < add.length; k++) {
      for (let j = k; j > 0 && outlives(segs, at, add[j - 1], add[j]); j--) {
        if (add[j - 1].type.name === 'link' && WORD_END.test(out.slice(-2))) break;
        [add[j - 1], add[j]] = [add[j], add[j - 1]];
      }
    }
    for (const mark of add) {
      if (mark.type.name !== 'link' && isSpan(segs[at])) edges.push({ mark, i: at, step: 1, at: out.length - 1 });
      out += open(mark);
      stack.push(mark);
    }
  };
  segs.forEach((seg, i) => {
    const { node, off, marks } = seg;
    const lit = relaxed && node.isText && marks.find((k) => k.type.name === 'link' && k.attrs.literal);
    if (lit && !isSpan(seg)) {
      sync(marks.filter((k) => k !== lit), i); out += node.text; return;
    }
    sync(marks, i);
    const fn = marks.find((m) => m.type.name === 'footnote_reference');
    if (fn) {
      out += `[^${fn.attrs.label}]`.repeat(seg.refs ?? 1);
    } else if (node.isText) {
      const t = node.text ?? '';
      if (marks.some((m) => m.type.name === 'code')) out += codeSpan(t, inTable);
      else out += (relaxed ? escapeText(t, inTable, bare ? (j) => bare.has(off + j) : undefined) : escapeStrict(t, inTable)).replace(/ /g, BREAK);
    } else if (node.type.name === 'hard_break') {
      out += '\\\n';
    } else if (node.type.name === 'html_inline') {
      out += node.attrs.value;
    } else if (node.type.name === 'image') {
      const { src, alt, title, ref } = node.attrs;
      const a = (relaxed ? escapeText : escapeStrict)(alt ?? '', inTable);
      if (ref != null) {
        if (!ctx.defs.has(ref)) ctx.defs.set(ref, { href: src, title });
        out += `![${a}][${refLabel(ref, ctx.pipes)}]`;
      } else out += `![${a}](${cellPipes(destination(src) + titlePart(title), inTable)})`;
    } else {
      throw new Error(`serializeMarkdown: unknown inline node ${node.type.name}`);
    }
  });
  sync([], segs.length);
  // The character beyond the whole delimiter run, which may hold a neighbouring mark's delimiters.
  const bad = edges.filter(({ mark, step, at }) => {
    const c = open(mark)[0];
    let k = at;
    while (out[k] === c) k -= step;
    return out[k] !== undefined && out[k] !== BREAK && !SPACE.test(out[k]) && !PUNCT.test(out[k]);
  });
  return { out, bad };
}
