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
import { Plugin } from '@milkdown/prose/state';
import { DOMParser, Slice, Fragment } from '@milkdown/prose/model';
import { schema, parseMarkdown } from 'docmodel';

/** A src that references a file by path or URL, not inline bytes. @param {string} src */
export const isPathSrc = (src) => {
  // URL parsing drops tab/newline/CR anywhere and leading C0 controls and spaces: test what it would see.
  const s = String(src).replace(/[\t\n\r]/g, '').replace(/^[\u0000-\u0020]+/, '');
  return !!s && !/^(data|blob|javascript|filesystem):/i.test(s);
};

/** Remove image nodes whose src is not a path, recursively; other content stays. @param {import('prosemirror-model').Fragment} frag @returns {import('prosemirror-model').Fragment} */
const stripNonPathImages = (frag) => {
  /** @type {import('prosemirror-model').Node[]} */
  const out = [];
  frag.forEach((n) => {
    if (n.type.name === 'image') { if (isPathSrc(String(n.attrs.src ?? ''))) out.push(n); return; }
    out.push(n.isLeaf ? n : n.copy(stripNonPathImages(n.content)));
  });
  return Fragment.fromArray(out);
};

/** @param {any} f */
const isImageFile = (f) => !!f && (/^image\//.test(f.type ?? '') || /\.(png|jpe?g|gif|svg|webp|bmp|tiff?)$/i.test(f.name ?? ''));

/**
 * BH-05: image Files from a paste or drop → image nodes for those with a path; null when no image File.
 * @param {ArrayLike<any> | undefined | null} files
 * @returns {import('prosemirror-model').Node[] | null}
 */
function imageFileNodes(files) {
  const imgs = Array.from(files ?? []).filter(isImageFile);
  if (!imgs.length) return null;
  return imgs.filter((f) => typeof f.path === 'string' && isPathSrc(f.path))
    .map((f) => schema.nodes.image.create({ src: f.path, alt: f.name || null }));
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
/** @type {any[]} */
const rules = [
  ...ignore,
  { tag: 'img[src]', node: 'image', getAttrs: (/** @type {HTMLElement} */ d) => {
    const src = d.getAttribute('src') ?? '';
    return isPathSrc(src) ? { src, alt: d.getAttribute('alt') || null, title: d.getAttribute('title') || null } : false;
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
const htmlParser = new DOMParser(schema, rules);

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
 * @param {Document} ownerDocument
 */
function htmlSlice(html, ownerDocument) {
  // Parse in an inert document: an element of the live document, even detached, still loads
  // resources and fires handlers such as <img onerror>.
  const inert = ownerDocument.implementation.createHTMLDocument('');
  inert.body.innerHTML = html;
  return openSlice(trimCode(htmlParser.parse(inert.body).content));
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
 * @param {{ isRich: () => boolean }} opts
 * @returns {Plugin}
 */
export function pastePlugin({ isRich }) {
  return new Plugin({
    props: {
      handlePaste(view, event) {
        if (!isRich()) return false;
        const data = event.clipboardData;
        if (!data) return false;
        const html = data.getData('text/html');
        const text = data.getData('text/plain');
        if (!(html && html.trim()) && !text) {
          const imgs = imageFileNodes(data.files);
          if (imgs) return insertImages(view, imgs, event, null);
        }
        /** @type {Slice | null} */
        let slice = null;
        if (html && html.trim()) slice = htmlSlice(html, view.dom.ownerDocument);
        else if (text && looksLikeMarkdown(text)) {
          try {
            const parsed = parseMarkdown(text).content;
            slice = openSlice(stripNonPathImages(parsed));
            // Only non-path images: consume the paste; never fall through to default text insertion.
            if (parsed.size && !slice.size) { event.preventDefault?.(); return true; }
          } catch { slice = null; }
        }
        if (!slice && text) slice = plainSlice(text);
        if (!slice || !slice.size) return false;
        event.preventDefault?.();
        view.dispatch(view.state.tr.replaceSelection(slice).scrollIntoView().setMeta('paste', true).setMeta('uiEvent', 'paste'));
        return true;
      },
      handleDrop(view, event) {
        if (!isRich()) return false;
        const imgs = imageFileNodes(/** @type {DragEvent} */ (event).dataTransfer?.files);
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
