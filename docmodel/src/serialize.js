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

/**
 * Serialize a ProseMirror doc back to Markdown.
 * @param {PMNode} doc
 * @param {SerializeOptions} [opts] wrapWidth: rewrap paragraphs at text spaces (default: no rewrap)
 * @returns {string}
 */
export function serializeMarkdown(doc, opts = {}) {
  /** @type {Map<string, {href: string, title: string|null}>} */
  const defs = new Map();
  const ctx = { opts, defs };
  const parts = children(doc, ctx);
  // FM-07: a leading thematic break keeps its source marker, but a leading `---` would reopen as
  // YAML front matter if a later line closed it (DM-04 fuzz finding), so that case uses `***`.
  const first = doc.firstChild;
  if (first?.type.name === 'thematic_break') {
    const marker = first.attrs.marker ?? '***';
    parts[0] = marker === '---' && /^---[ \t]*$/m.test(parts.slice(1).join('\n\n')) ? '***' : marker;
  }
  if (defs.size) {
    parts.push([...defs].map(([ref, d]) => `[${ref}]: ${destination(d.href)}${titlePart(d.title)}`).join('\n'));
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
      return finishInline(inline(node, ctx, false), ctx.opts.wrapWidth);
    case 'heading': {
      const text = finishInline(inline(node, ctx, false));
      if (node.attrs.setext && node.attrs.level <= 2 && text) {
        const last = text.split('\n').pop() ?? '';
        return `${text}\n${(node.attrs.level === 1 ? '=' : '-').repeat(Math.max(3, last.length))}`;
      }
      return `${'#'.repeat(node.attrs.level)} ${text.replace(/(?<!\\)#+$/, (m) => '\\' + m).replace(/\n/g, ' ')}`.trimEnd();
    }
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
      return indent(body, `[^${node.attrs.label}]: `, '    ').trimEnd();
    }
    case 'table': {
      const rows = [];
      node.forEach((row) => {
        const cells = [];
        // Cells hold inline content only: no block line-start escaping (DM-06).
        row.forEach((cell) => cells.push(inline(cell, ctx, true).split(BREAK).join(' ').replace(/\n/g, ' ')));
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
/** @param {string} s @param {number} [width] */
function finishInline(s, width) {
  let lines = s.split('\n');
  if (width && width > 0) lines = lines.flatMap((l) => wrap(l, width));
  return lines.map((l) => escapeLineStart(l.split(BREAK).join(' '))).join('\n');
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

/** @param {string} t @param {boolean} inTable */
function escapeText(t, inTable) {
  // Intraword `_` (alphanumerics both sides) can neither open nor close emphasis; `<` before
  // whitespace, a or digit cannot start an autolink or HTML. Both are left bare.
  // In a word holding `@` every `_` stays escaped: left bare, an escape after the word would make
  // the word an e-mail autolink. Word by word, so a long token costs linear time.
  let s = t.replace(/\S+/g, (w) => w.replace(w.includes('@') ? /[\\`*[\]~_]/g : /[\\`*[\]~]|(?<![\p{L}\p{N}])_|_(?![\p{L}\p{N}])/gu, '\\$&'))
    .replace(/<(?![\s\d])/g, '\\<').replace(/&(?=#?\w+;)/g, '\\&');
  if (inTable) s = s.replace(/\|/g, '\\|');
  return s;
}

/** @param {string} href */
function destination(href) {
  // A backslash before ASCII punctuation would be read back as an escape (DM-03 corpus finding).
  const h = href.replace(/\\(?=[!-/:-@[-`{-~]|$)/g, '\\\\');
  return /[\s<>]|^$/.test(h) || /[()]/.test(h) ? `<${h.replace(/[<>]/g, '\\$&')}>` : h;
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

/**
 * True when `text` written unescaped reparses as a GFM autolink literal to `href`. Callers:
 * parse.js (sets the link `literal` attr) and inline() below (writes the link bare).
 * @param {string} text @param {string} href
 */
export function bareLiteral(text, href) {
  if (!text || /[\s`[\]\\<>*~;"'{}|^]/.test(text)) return false;
  if (href !== 'mailto:' + text && (text.includes('@') || !/^(https?:\/\/|www\.)/i.test(text))) return false;
  // A second autolink start inside the text, or an ending GFM may trim, reparses differently.
  if (/https?:\/\/|www\./i.test(text.replace(/^(https?:\/\/)?(www\.)?/i, ''))) return false;
  const balanced = text.split('(').length === text.split(')').length;
  if (!(/[\p{L}\p{N}/=%+-]$/u.test(text) || (/[\p{L}\p{N}/]\)$/u.test(text) && balanced))) return false;
  // Only the href the parser derives from this text: a hand-set one would be lost when written bare.
  if (/^https?:\/\//i.test(text)) return href === text;
  if (/^www\./i.test(text)) return href === 'http://' + text;
  return href === 'mailto:' + text && /^[A-Za-z0-9.+_-]+@[A-Za-z0-9._-]+$/.test(text);
}

/**
 * The text of child `i` of `parent` when it is a literal autolink that can be written bare, else
 * null. Callers: parse.js (clears `literal` where this is null, so parse and serialize agree) and
 * inline() below. What is written directly beside the literal must not join it on reparse: before
 * it only a character GFM accepts in front of that kind of literal; after it only whitespace or
 * closing punctuation that is never escaped (an escape's backslash would become part of the URL).
 * @param {PMNode} parent @param {number} i
 */
export function literalText(parent, i) {
  const node = parent.child(i);
  const m = node.marks.find((k) => k.type.name === 'link');
  if (!m?.attrs.literal || !node.isText || node.marks.some((k) => k.type.name === 'code' || k.type.name === 'footnote_reference')) return null;
  const prev = i > 0 ? parent.child(i - 1) : null;
  const next = i + 1 < parent.childCount ? parent.child(i + 1) : null;
  const plain = (/** @type {PMNode | null} */ k) => !k || (k.isText && !k.marks.some((x) => ['link', 'code', 'footnote_reference'].includes(x.type.name)));
  if (!plain(prev) || !plain(next)) return null;
  const t = node.text ?? '';
  if (!bareLiteral(t, m.attrs.href)) return null;
  const mail = m.attrs.href === 'mailto:' + t;
  if (prev && !(mail ? /[^A-Za-z0-9+\-._/@]$/ : t.startsWith('www.') ? /(?![@])[\s\p{P}\p{S}]$/u : /[^A-Za-z@]$/).test(prev.text ?? '')) return null;
  // Text that itself starts an autolink right before the literal would swallow it.
  if (prev && /(https?:\/\/|www\.|@)\S*$/i.test(prev.text ?? '')) return null;
  // Where the marks change beside the literal a marker is written against it: only whitespace on
  // the far side keeps that safe. An e-mail under a `_` marker must not be the first thing in it.
  const own = node.marks.filter((k) => k !== m);
  const sameMarks = (/** @type {PMNode} */ k) => k.marks.length === own.length && own.every((x) => x.isInSet(k.marks));
  if (prev && !sameMarks(prev) && !/\s$/.test(prev.text ?? '')) return null;
  if (next && !sameMarks(next) && !(/^\s/.test(next.text ?? '') && next.marks.every((x) => x.isInSet(own)))) return null;
  if (mail && own.some((k) => k.attrs.marker === '_') && !(prev && sameMarks(prev))) return null;
  const close = mail ? '[?!.,:;)]' : t.includes('(') ? '[?!.,:]' : '[?!.,:)]';
  // Punctuation up to the end of `next` is safe only when nothing (a hard break's backslash) follows.
  const last = i + 2 >= parent.childCount;
  if (next && !new RegExp('^' + close + (last ? '*(\\s|$)' : '*\\s')).test(next.text ?? '')) return null;
  return t;
}

const ORDER = ['link', 'em', 'strong'];

/** @param {PMMark} m @param {any} ctx */
function open(m) {
  if (m.type.name === 'link') return '[';
  const c = m.attrs.marker === '_' ? '_' : '*';
  return m.type.name === 'em' ? c : c + c;
}

/** @param {PMMark} m @param {any} ctx */
function close(m, ctx) {
  if (m.type.name !== 'link') return open(m);
  const { href, title, ref } = m.attrs;
  if (ref != null) {
    if (!ctx.defs.has(ref)) ctx.defs.set(ref, { href, title });
    return `][${ref}]`;
  }
  return `](${destination(href)}${titlePart(title)})`;
}

/**
 * Inline content with a mark stack; text spaces become BREAK placeholders.
 * @param {PMNode} parent @param {any} ctx @param {boolean} inTable
 */
function inline(parent, ctx, inTable) {
  /** @type {PMMark[]} */
  const stack = [];
  let out = '';
  /** @type {string|null} */
  let lastFootnote = null;
  const sync = (/** @type {readonly PMMark[]} */ marks) => {
    const keep = marks.filter((m) => ORDER.includes(m.type.name));
    let i = 0;
    while (i < stack.length && stack[i].isInSet(keep)) i++;
    while (stack.length > i) out += close(/** @type {PMMark} */ (stack.pop()), ctx);
    const add = keep.filter((m) => !m.isInSet(stack))
      .sort((a, b) => ORDER.indexOf(a.type.name) - ORDER.indexOf(b.type.name));
    for (const m of add) { out += open(m); stack.push(m); }
  };
  parent.forEach((node, _off, i) => {
    const bare = literalText(parent, i);
    if (bare != null) { sync(node.marks.filter((k) => k.type.name !== 'link')); lastFootnote = null; out += bare; return; }
    sync(node.marks);
    const fn = node.marks.find((m) => m.type.name === 'footnote_reference');
    if (!fn) lastFootnote = null;
    if (fn) {
      if (lastFootnote !== fn.attrs.label) out += `[^${fn.attrs.label}]`;
      lastFootnote = fn.attrs.label;
    } else if (node.isText) {
      const t = node.text ?? '';
      if (node.marks.some((m) => m.type.name === 'code')) out += codeSpan(t, inTable);
      else out += escapeText(t, inTable).replace(/ /g, BREAK);
    } else if (node.type.name === 'hard_break') {
      out += '\\\n';
    } else if (node.type.name === 'image') {
      const { src, alt, title, ref } = node.attrs;
      const a = escapeText(alt ?? '', inTable);
      if (ref != null) {
        if (!ctx.defs.has(ref)) ctx.defs.set(ref, { href: src, title });
        out += `![${a}][${ref}]`;
      } else out += `![${a}](${destination(src)}${titlePart(title)})`;
    } else {
      throw new Error(`serializeMarkdown: unknown inline node ${node.type.name}`);
    }
  });
  sync([]);
  return out;
}
