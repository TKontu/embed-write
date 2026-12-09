// @ts-check
// FM-05: paste into the rich editor. Production caller: createEditor (unwired in the app until AP-01).
// - text/html → ProseMirror DOMParser over docmodel's schema with the rules below: only
//   Markdown-representable structure survives; styles, classes and unknown tags are dropped and no
//   html_block is ever produced. Tables map to table/table_row/table_cell (GFM pipe table).
// - text/plain that looks like Markdown (LOOKS_MD) → docmodel parseMarkdown.
// - anything else (or Markdown that parseMarkdown rejects) → literal text, blank lines split paragraphs.
// BH-05: images enter only as a Markdown reference by path, never as base64. An HTML <img> with a
//   data:/blob:/javascript: (or missing) src is dropped, nothing replaces it; other srcs become an
//   image node. Pasted or dropped image Files insert ![name](file.path) when the File carries a
//   path (Tauri/Electron style), else nothing (the event is consumed; the document is unchanged).
// BH-01 (A187): with both selection ends in one table cell, the pasted content enters as inline
//   content of that cell only (cellInline), so the table keeps its shape; a selection across cells
//   or with one end outside the table refuses the paste (event consumed, document unchanged).
// A167: with pastePlugin's docDir (createEditor `docDir`), absolute local image paths are rewritten
//   relative to the document folder by relativeImagePath.
import { Plugin } from '@milkdown/prose/state';
import { DOMParser, Slice, Fragment } from '@milkdown/prose/model';
import { schema, parseMarkdown } from 'docmodel';
import { clipboardSerializer } from './render.js';

/** A src that references a file by path or URL, not inline bytes. @param {string} src */
export const isPathSrc = (src) => {
  // URL parsing drops tab/newline/CR anywhere and leading C0 controls and spaces: test what it would see.
  const s = String(src).replace(/[\t\n\r]/g, '').replace(/^[\u0000-\u0020]+/, '');
  return !!s && !/^(data|blob|javascript|filesystem):/i.test(s);
};

/** POSIX path → segments with `.`/`..` resolved. @param {string} p */
const segs = (p) => {
  /** @type {string[]} */
  const out = [];
  for (const seg of p.split('/')) { if (!seg || seg === '.') continue; if (seg === '..') out.pop(); else out.push(seg); }
  return out;
};

/**
 * BH-05 (A167): an absolute local image path (POSIX `/…`, or a `file:` URL, percent-decoded) → a
 * path relative to docDir (absolute POSIX folder of the document) when the image is inside docDir
 * or inside its parent folder ("beside", one `../`); further away it stays absolute. Output uses
 * forward slashes with spaces percent-encoded as `%20` (a `file:` URL's other characters are
 * re-encoded `%` → `%25`); no angle-bracket form. http(s) and other URLs, already-relative paths,
 * protocol-relative `//host` and every Windows drive path (`C:\`, `C:/`, `file:///C:/`) are returned
 * unchanged, as is everything when docDir is missing or not absolute POSIX.
 * @param {string} src @param {string | null | undefined} docDir @returns {string}
 */
export function relativeImagePath(src, docDir) {
  if (!docDir || typeof src !== 'string' || !docDir.startsWith('/')) return src;
  let p;
  if (/^file:/i.test(src)) {
    try {
      const u = new URL(src);
      if (u.host && u.host !== 'localhost') return src;
      p = decodeURIComponent(u.pathname).replace(/%/g, '%25').replace(/#/g, '%23').replace(/\?/g, '%3F');
    } catch { return src; }
    if (/^\/[A-Za-z]:/.test(p)) return src; // file:///C:/ (Windows): not rewritten
  } else if (src.startsWith('/') && !src.startsWith('//')) p = src;
  else return src;
  const a = segs(p), d = segs(docDir);
  let i = 0;
  while (i < d.length && i < a.length - 1 && a[i] === d[i]) i++;
  const up = d.length - i;
  if (up > 1) return src;
  return ('../'.repeat(up) + a.slice(i).join('/')).replace(/ /g, '%20');
}

/** Containers removed when an image removal leaves them with nothing but empty paragraphs. */
const PRUNE = new Set(['paragraph', 'list_item', 'blockquote', 'bullet_list', 'ordered_list']);
/** @param {import('prosemirror-model').Node} n */
const isBlank = (n) => n.childCount === 0 || (n.type.name !== 'paragraph' && PRUNE.has(n.type.name) && n.content.content.every(isBlank));

/**
 * Remove image nodes whose src is not a path, recursively; other content stays. A paragraph, list
 * item, quote or list that held content and is left blank by a removal is removed too (A166); a
 * table cell keeps its empty paragraph (the schema needs one).
 * @param {import('prosemirror-model').Fragment} frag @param {string | null} [docDir]
 * @returns {import('prosemirror-model').Fragment}
 */
const stripNonPathImages = (frag, docDir = null) => {
  /** @type {import('prosemirror-model').Node[]} */
  const out = [];
  frag.forEach((n) => {
    if (n.type.name === 'image') {
      const src = String(n.attrs.src ?? '');
      if (!isPathSrc(src)) return;
      const rel = n.attrs.ref ? src : relativeImagePath(src, docDir);
      out.push(rel === src ? n : n.type.create({ ...n.attrs, src: rel }, null, n.marks));
      return;
    }
    if (n.isLeaf) { out.push(n); return; }
    const c = stripNonPathImages(n.content, docDir);
    const m = n.copy(c);
    if (c.size !== n.content.size && PRUNE.has(n.type.name) && isBlank(m)) return;
    out.push(m);
  });
  return Fragment.fromArray(out);
};

/**
 * Remove blank list items, quotes and lists (A166: used only when raw image tags were deleted from
 * the pasted text, so an intentionally empty item in an image-free paste stays).
 * @param {import('prosemirror-model').Fragment} frag @returns {import('prosemirror-model').Fragment}
 */
const pruneBlank = (frag) => {
  /** @type {import('prosemirror-model').Node[]} */
  const out = [];
  frag.forEach((n) => {
    if (n.isLeaf || n.isTextblock) { out.push(n); return; }
    const m = n.copy(pruneBlank(n.content));
    if (n.type.name !== 'paragraph' && PRUNE.has(n.type.name) && isBlank(m)) return;
    out.push(m);
  });
  return Fragment.fromArray(out);
};

/** An <img>/<image> start tag, quote-aware. */
const IMG_TAG = /<(?:img|image)\b(?:[^>"']|"[^"]*"|'[^']*')*>/gi;
/** Start of an <img>/<image> tag (head only); used to find tags IMG_TAG could not match. */
const IMG_HEAD = /<(?:img|image)\b/gi;
/**
 * A167: attribute tokens after an unterminated tag head: name, or name=value (quoted values may span
 * lines; an unclosed quote runs to the line end), separated by whitespace or `/`.
 */
const ATTR = /[\s/]*(?:(?:[^\s"'=<>/]+(?:\s*=\s*(?:"[^"<]*"|'[^'<]*'|"[^<\n]*|'[^<\n]*|[^\s"'<>]*))?)|"[^"<]*"|'[^'<]*'|"[^<\n]*|'[^<\n]*)/y;
/** A name=value token found by the end-of-line look-ahead; group 1 is the value. */
const LOOKAHEAD = /[^\s"'=<>]+\s*=\s*("[^"<\n]*"?|'[^'<\n]*'?|[^\s"'<>]*)/g;
const BAD_SCHEME = /(?:data|blob|javascript|filesystem):/i;
/**
 * A166: delete raw HTML image tags whose src (or any srcset candidate) is not a path from pasted
 * text, before Markdown parsing, so no html node or text holding a data:/blob:/javascript: image
 * reaches the document. Attributes are read by the HTML parser of an inert document (case, quotes,
 * whitespace, entities); a path/URL src keeps the tag as written.
 * @param {string} text @param {Document} ownerDocument @returns {string}
 */
export function stripRawImages(text, ownerDocument) {
  if (!/<im(?:g|age)\b/i.test(text)) return text;
  const inert = ownerDocument.implementation.createHTMLDocument('');
  const dec = inert.createElement('textarea');
  const clean = (t) => { dec.innerHTML = t.replace(/</g, '&lt;'); return dec.value.replace(/[\u0000-\u0020\u007f-\u009f]/g, ''); };
  const bad = (t) => BAD_SCHEME.test(clean(t));
  const checked = text.replace(IMG_TAG, (tag) => {
    inert.body.innerHTML = tag;
    const el = inert.body.querySelector('img');
    if (!el) return '';
    const srcs = [el.getAttribute('src') ?? '', ...(el.getAttribute('srcset') ?? '').split(',').map((c) => c.trim().split(/\s+/)[0]).filter(Boolean)];
    return srcs.every(isPathSrc) ? tag : '';
  });
  // Unterminated tags: walk the attribute tokens (across lines) and delete the tag head plus each
  // name=value token whose value holds a bad scheme; bare words are kept. The walk ends at `<`/`>`,
  // at a bare word with sentence punctuation at its end, and at a blank line unless a name=value follows.
  let out = '', pos = 0;
  IMG_HEAD.lastIndex = 0;
  for (let m; (m = IMG_HEAD.exec(checked));) {
    const head = m.index + m[0].length;
    let i = head;
    /** @type {Array<[number, number]>} */
    const cuts = [];
    for (;;) {
      ATTR.lastIndex = i;
      const t = ATTR.exec(checked);
      if (!t || t[0].length === 0) break;
      const lead = /^[\s/]*/.exec(t[0])[0], tok = t[0].slice(lead.length);
      const eq = tok.indexOf('='), quoted = /^["']/.test(tok);
      const hasValue = quoted || eq >= 0;
      if (/\n[^\S\n]*\n/.test(lead) && !hasValue) break;
      if (!hasValue && /[.,;:!?)]$/.test(tok)) break;
      const value = quoted ? tok : eq >= 0 ? tok.slice(eq + 1) : '';
      if (value && bad(value)) cuts.push([i + lead.length, i + t[0].length]);
      i += t[0].length;
    }
    if (checked[i] !== '>') {
      // stopped at prose or a blank line: still look over the rest of that line for bad name=value tokens
      const rest = /[^\n<>]*/.exec(checked.slice(i))[0];
      for (const v of rest.matchAll(LOOKAHEAD)) if (bad(v[1])) cuts.push([i + v.index, i + v.index + v[0].length]);
      i += rest.length;
    }
    IMG_HEAD.lastIndex = Math.max(i, head);
    if (checked[i] === '>' || !cuts.length) continue;
    let first = true;
    for (const [from, to] of [[m.index, head], ...cuts]) {
      // whitespace between two deleted parts of one tag (it may hold the line break) goes with the tag
      const gap = checked.slice(pos, from);
      if (first || /\S/.test(gap)) out += gap;
      first = false; pos = to;
      if (/^[ \t]*\n/.test(checked.slice(pos))) out = out.replace(/[ \t]+$/, '');
    }
  }
  return out + checked.slice(pos);
}

/**
 * A166: in parsed HTML, remove non-path <img> elements and the p/li/blockquote/list ancestors they
 * leave empty (no text, no other element than <br>).
 * @param {HTMLElement} body
 */
function dropNonPathImgs(body) {
  for (const img of Array.from(body.querySelectorAll('img'))) {
    if (isPathSrc(img.getAttribute('src') ?? '')) continue;
    let el = /** @type {Element | null} */ (img.parentElement);
    img.remove();
    while (el && el !== body && /^(P|LI|BLOCKQUOTE|UL|OL|DIV|SPAN)$/.test(el.tagName)
      && !(el.textContent ?? '').trim() && !el.querySelector(':not(br)')) {
      const up = el.parentElement; el.remove(); el = up;
    }
  }
}

/** @param {any} f */
const isImageFile = (f) => !!f && (/^image\//.test(f.type ?? '') || /\.(png|jpe?g|gif|svg|webp|bmp|tiff?)$/i.test(f.name ?? ''));

/**
 * BH-05: image Files from a paste or drop → image nodes for those with a path; null when no image File.
 * @param {ArrayLike<any> | undefined | null} files @param {string | null} [docDir]
 * @returns {import('prosemirror-model').Node[] | null}
 */
function imageFileNodes(files, docDir = null) {
  const imgs = Array.from(files ?? []).filter(isImageFile);
  if (!imgs.length) return null;
  return imgs.filter((f) => typeof f.path === 'string' && isPathSrc(f.path))
    .map((f) => schema.nodes.image.create({ src: relativeImagePath(f.path, docDir), alt: f.name || null }));
}

/** Block-level syntax at a line start, or unambiguous inline syntax. */
const LOOKS_MD = [
  /^#{1,6}[ \t]+\S/m, // ATX heading
  /^[ \t]{0,3}[-*+][ \t]+\S/m, // bullet item
  /^[ \t]{0,3}\d{1,9}[.)][ \t]+\S/m, // ordered item
  /^[ \t]{0,3}(```|~~~)/m, // code fence
  /^[ \t]{0,3}>[ \t]?\S/m, // blockquote
  /\*\*\S(?:[^*]*\S)?\*\*|__\S(?:[^_]*\S)?__/, // strong
  /(?:^|[\s(])\*\S(?:[^*\n]*\S)?\*(?=$|[\s).,;:!?])/m, // em with *
  /(?:^|[\s(])_\S(?:[^_\n]*\S)?_(?=$|[\s).,;:!?])/m, // em with _
  /\[[^\]\n]+\]\([^)\s]+(?:\s+"[^"]*")?\)/, // link
  /`[^`\n]+`/, // inline code
];
/** @param {string} text */
export const looksLikeMarkdown = (text) => LOOKS_MD.some((re) => re.test(text));

const heading = [1, 2, 3, 4, 5, 6].map((level) => ({ tag: `h${level}`, node: 'heading', attrs: { level } }));
const ignore = ['script', 'style', 'head', 'title', 'meta', 'link', 'template', 'noscript', 'iframe', 'object', 'svg']
  .map((tag) => ({ tag, ignore: true }));
/** @param {string | null} docDir @returns {any[]} */
const rulesFor = (docDir) => [
  ...ignore,
  { tag: 'img[src]', node: 'image', getAttrs: (/** @type {HTMLElement} */ d) => {
    const src = d.getAttribute('src') ?? '';
    return isPathSrc(src) ? { src: relativeImagePath(src, docDir), alt: d.getAttribute('alt') || null, title: d.getAttribute('title') || null } : false;
  } },
  { tag: 'img', ignore: true },
  ...heading,
  { tag: 'p', node: 'paragraph' },
  { tag: 'blockquote', node: 'blockquote' },
  { tag: 'ul', node: 'bullet_list' },
  { tag: 'ol', node: 'ordered_list', getAttrs: (/** @type {HTMLElement} */ d) => ({ start: Math.max(0, Number(d.getAttribute('start')) || 1) }) },
  { tag: 'li', node: 'list_item' },
  { tag: 'pre', node: 'code_block', preserveWhitespace: 'full' },
  { tag: 'hr', node: 'thematic_break' },
  { tag: 'table', node: 'table' },
  { tag: 'tr', node: 'table_row' },
  { tag: 'th', node: 'table_cell' },
  { tag: 'td', node: 'table_cell' },
  { tag: 'br', node: 'hard_break' },
  { tag: 'a[href]', mark: 'link', getAttrs: (/** @type {HTMLElement} */ d) => ({ href: d.getAttribute('href') }) },
  { tag: 'strong', mark: 'strong' },
  { tag: 'b', mark: 'strong' },
  { tag: 'em', mark: 'em' },
  { tag: 'i', mark: 'em' },
  { tag: 'code', mark: 'code' },
];
const htmlParser = new DOMParser(schema, rulesFor(null));
/** @param {string | null} docDir */
const parserFor = (docDir) => (docDir ? new DOMParser(schema, rulesFor(docDir)) : htmlParser);

/** @param {import('prosemirror-model').Fragment} content */
const openSlice = (content) => {
  const first = content.firstChild, last = content.lastChild;
  return new Slice(content, first?.type === schema.nodes.paragraph ? 1 : 0, last?.type === schema.nodes.paragraph ? 1 : 0);
};

/** @param {string} text */
function plainSlice(text) {
  const paras = text.replace(/\r\n?/g, '\n').split(/\n{2,}/).filter((p) => p.length);
  const nodes = paras.map((p) => {
    const parts = p.split('\n');
    /** @type {import('prosemirror-model').Node[]} */
    const inl = [];
    parts.forEach((s, i) => { if (i) inl.push(schema.nodes.hard_break.create()); if (s) inl.push(schema.text(s)); });
    return schema.nodes.paragraph.create(null, inl);
  });
  return openSlice(Fragment.from(nodes));
}

/**
 * @param {string} html
 * @param {Document} ownerDocument @param {string | null} [docDir]
 */
function htmlSlice(html, ownerDocument, docDir = null) {
  // Parse in an inert document: an element of the live document, even detached, still loads
  // resources and fires handlers such as <img onerror>.
  const inert = ownerDocument.implementation.createHTMLDocument('');
  inert.body.innerHTML = html;
  dropNonPathImgs(inert.body);
  return openSlice(trimCode(parserFor(docDir).parse(inert.body).content));
}

/**
 * <pre> text usually ends with the line's newline; Markdown fences carry it implicitly.
 * @param {import('prosemirror-model').Fragment} frag @returns {import('prosemirror-model').Fragment}
 */
function trimCode(frag) {
  /** @type {import('prosemirror-model').Node[]} */
  const out = [];
  frag.forEach((n) => {
    if (n.type === schema.nodes.code_block) {
      const t = n.textContent.replace(/\n$/, '');
      out.push(n.type.create(n.attrs, t ? schema.text(t) : null));
    } else out.push(n.isLeaf || n.isTextblock ? n : n.copy(trimCode(n.content)));
  });
  return Fragment.from(out);
}

/**
 * BH-01 (A187): a pasted fragment → one line of inline content for a table cell. Textblocks
 * (paragraph, heading) give their inline content with marks; a code block gives its text with a code
 * mark; blocks are joined by one space, and a hard break becomes one space (the cell serializer
 * writes breaks as spaces anyway). Containers (lists, quotes, tables, rows, cells, footnote
 * definitions) contribute their leaves in order, so list markers drop and a pasted table gives its
 * cell texts joined by spaces. Leaf blocks with no text (thematic break, front matter) are dropped;
 * any other node the cell cannot hold is flattened to its text. Images arrive already filtered
 * (BH-05) and stay inline.
 * @param {import('prosemirror-model').Fragment} frag @returns {import('prosemirror-model').Fragment}
 */
function cellInline(frag) {
  const cell = schema.nodes.table_cell, code = schema.marks.code;
  /** @type {import('prosemirror-model').Node[][]} */
  const runs = [];
  /** @param {import('prosemirror-model').Node} n */
  const walk = (n) => {
    if (n.isInline) { runs.push([n]); return; }
    if (n.type === schema.nodes.code_block) {
      const t = n.textContent.replace(/\s*\n\s*/g, ' ').trim();
      if (t) runs.push([code ? schema.text(t, [code.create()]) : schema.text(t)]);
      return;
    }
    if (n.isTextblock) {
      /** @type {import('prosemirror-model').Node[]} */
      const inl = [];
      n.forEach((c) => {
        if (c.type === schema.nodes.hard_break) inl.push(schema.text(' ', c.marks));
        else if (cell.contentMatch.matchType(c.type)) inl.push(c);
        else if (c.textContent) inl.push(schema.text(c.textContent, c.marks));
      });
      if (inl.length) runs.push(inl);
      return;
    }
    if (n.isLeaf) { if (n.textContent) runs.push([schema.text(n.textContent)]); return; }
    n.forEach(walk);
  };
  frag.forEach(walk);
  /** @type {import('prosemirror-model').Node[]} */
  const out = [];
  runs.forEach((r, i) => {
    if (i && out.length) out.push(schema.text(' '));
    out.push(...r);
  });
  return Fragment.fromArray(out);
}

/**
 * @param {{ isRich: () => boolean, docDir?: string | null }} opts docDir: absolute POSIX folder of the
 *   document; absolute image paths are rewritten relative to it (relativeImagePath). Omitted: unchanged.
 * @returns {Plugin}
 */
export function pastePlugin({ isRich, docDir = null }) {
  return new Plugin({
    props: {
      // BH-03 (A179): without it copy/cut threw (docmodel's schema has no toDOM); see render.js.
      clipboardSerializer: clipboardSerializer(schema),
      handlePaste(view, event) {
        if (!isRich()) return false;
        const data = event.clipboardData;
        if (!data) return false;
        // BH-01 (A187): a selection across cells or out of a table: refuse rather than reshape it.
        const { $from, $to } = view.state.selection;
        const inCell = $from.parent.type === schema.nodes.table_cell && $from.sameParent($to);
        if (!inCell && ($from.parent.type === schema.nodes.table_cell || $to.parent.type === schema.nodes.table_cell)) {
          event.preventDefault?.(); return true;
        }
        const html = data.getData('text/html');
        const typed = data.getData('text/plain');
        const text = typed && stripRawImages(typed, view.dom.ownerDocument);
        // Only non-path raw images: consume the paste so the browser cannot insert the raw text.
        if (typed && !text.trim() && !(html && html.trim())) { event.preventDefault?.(); return true; }
        if (!(html && html.trim()) && !text) {
          const imgs = imageFileNodes(data.files, docDir);
          if (imgs) return insertImages(view, imgs, event, null);
        }
        /** @type {Slice | null} */
        let slice = null;
        if (html && html.trim()) slice = htmlSlice(html, view.dom.ownerDocument, docDir);
        else if (text && looksLikeMarkdown(text)) {
          try {
            const md = parseMarkdown(text).content;
            const parsed = text === typed ? md : pruneBlank(md);
            slice = openSlice(stripNonPathImages(parsed, docDir));
            // Only non-path images: consume the paste; never fall through to default text insertion.
            if (parsed.size && !slice.size) { event.preventDefault?.(); return true; }
          } catch { slice = null; }
        }
        if (!slice && text) slice = plainSlice(text);
        if (!slice || !slice.size) return false;
        event.preventDefault?.();
        if (inCell) {
          slice = new Slice(cellInline(slice.content), 0, 0);
          if (!slice.size) return true;
        }
        view.dispatch(view.state.tr.replaceSelection(slice).scrollIntoView().setMeta('paste', true).setMeta('uiEvent', 'paste'));
        return true;
      },
      handleDrop(view, event) {
        if (!isRich()) return false;
        const imgs = imageFileNodes(/** @type {DragEvent} */ (event).dataTransfer?.files, docDir);
        if (!imgs) return false;
        /** @type {{ pos: number } | null} */
        let at = null;
        try { at = view.posAtCoords({ left: event.clientX, top: event.clientY }); } catch { at = null; } // no layout (headless): use the selection
        return insertImages(view, imgs, event, at ? at.pos : null);
      },
    },
  });
}

/**
 * Insert image nodes at pos (or the selection); always consumes the event so the browser never
 * embeds the bytes. No nodes → document unchanged.
 * @param {import('prosemirror-view').EditorView} view @param {import('prosemirror-model').Node[]} imgs
 * @param {Event} event @param {number | null} pos
 */
function insertImages(view, imgs, event, pos) {
  event.preventDefault?.();
  if (!imgs.length) return true;
  const slice = new Slice(Fragment.from(imgs), 0, 0);
  let tr = view.state.tr;
  if (pos != null) tr = tr.replaceRange(pos, pos, slice); else tr = tr.replaceSelection(slice);
  view.dispatch(tr.scrollIntoView().setMeta('uiEvent', event.type === 'drop' ? 'drop' : 'paste'));
  return true;
}
