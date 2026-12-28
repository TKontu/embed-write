// @ts-check
// ED-01: DOM rendering for docmodel's schema, which carries no toDOM (docmodel src is out of
// scope). Supplied to Milkdown as node/mark views; structure only, no CSS (non-goal).

import { DOMSerializer } from '@milkdown/prose/model';

const HTML_BR = /^<br(?:[ \t]*\/)?>$/i;

/** @type {Record<string, (attrs: Record<string, any>) => { tag: string, attrs?: Record<string, string>, leaf?: boolean }>} */
const NODES = {
  paragraph: () => ({ tag: 'p' }),
  heading: (a) => ({ tag: `h${Math.min(Math.max(Number(a.level) || 1, 1), 6)}` }),
  blockquote: () => ({ tag: 'blockquote' }),
  bullet_list: () => ({ tag: 'ul' }),
  ordered_list: (a) => ({ tag: 'ol', attrs: a.start === 1 ? {} : { start: String(a.start) } }),
  list_item: (a) => ({ tag: 'li', attrs: a.checked == null ? {} : { 'data-checked': String(a.checked) } }),
  code_block: (a) => ({ tag: 'pre', attrs: a.lang ? { 'data-lang': String(a.lang) } : {} }),
  thematic_break: () => ({ tag: 'hr', leaf: true }),
  html_block: () => ({ tag: 'div', attrs: { 'data-type': 'html_block' }, leaf: true }),
  table: () => ({ tag: 'table' }),
  table_row: () => ({ tag: 'tr' }),
  table_cell: (a) => ({ tag: 'td', attrs: a.align ? { 'data-align': String(a.align) } : {} }),
  front_matter: () => ({ tag: 'div', attrs: { 'data-type': 'front_matter' }, leaf: true }),
  footnote_definition: (a) => ({ tag: 'div', attrs: { 'data-type': 'footnote_definition', 'data-label': String(a.label) } }),
  image: (a) => ({ tag: 'img', leaf: true, attrs: { src: String(a.src), ...(a.alt != null ? { alt: String(a.alt) } : {}) } }),
  html_inline: (a) => (HTML_BR.test(String(a.value ?? ''))
    ? { tag: 'br', attrs: { 'data-type': 'html_inline' }, leaf: true }
    : { tag: 'span', attrs: { 'data-type': 'html_inline' }, leaf: true }),
  hard_break: () => ({ tag: 'br', leaf: true }),
};

/** @type {Record<string, (attrs: Record<string, any>) => { tag: string, attrs?: Record<string, string> }>} */
const MARKS = {
  link: (a) => ({ tag: 'a', attrs: { href: String(a.href) } }),
  em: () => ({ tag: 'em' }),
  strong: () => ({ tag: 'strong' }),
  strike: () => ({ tag: 'del' }),
  code: () => ({ tag: 'code' }),
  footnote_reference: (a) => ({ tag: 'sup', attrs: { 'data-label': String(a.label) } }),
};

/** @param {Document} doc @param {{ tag: string, attrs?: Record<string, string> }} d */
function el(doc, d) {
  const e = doc.createElement(d.tag);
  for (const [k, v] of Object.entries(d.attrs || {})) e.setAttribute(k, v);
  return e;
}

/**
 * Milkdown nodeViewCtx / markViewCtx entries for every rendered schema type.
 * @param {Document} doc
 */
export function views(doc) {
  const nodeViews = Object.entries(NODES).map(([name, f]) => [name, (/** @type {any} */ node) => {
    const d = f(node.attrs);
    const dom = el(doc, d);
    if (d.leaf) {
      if (d.tag !== 'br' && node.attrs.value) dom.textContent = String(node.attrs.value);
      return { dom };
    }
    if (name === 'code_block') {
      const code = doc.createElement('code');
      dom.appendChild(code);
      return { dom, contentDOM: code };
    }
    return { dom, contentDOM: dom };
  }]);
  const markViews = Object.entries(MARKS).map(([name, f]) => [name, (/** @type {any} */ mark) => {
    const dom = el(doc, f(mark.attrs));
    return { dom, contentDOM: dom };
  }]);
  return { nodeViews, markViews, nodeNames: Object.keys(NODES), markNames: Object.keys(MARKS) };
}

const NAME_BLOCK = /^<!-- (tbl|sec):[A-Za-z0-9_-]+ -->$/;

/**
 * BH-03 (A179): DOM serializer for copy and cut. docmodel's schema has no toDOM, so without this
 * ProseMirror's copy/cut handler threw on every selection and the clipboard got nothing (a cut
 * deleted nothing). Same structure as the views above, read back by paste.js's HTML rules. An image
 * keeps its title (the figure caption). A tbl/sec name block is written empty: a name must never
 * reach the clipboard, so a copy can never duplicate it (a cut gets its name back from
 * nameCleanupPlugin's memory in xref.js); other html blocks keep their text.
 * Production caller: pastePlugin (props.clipboardSerializer).
 * @param {import('prosemirror-model').Schema} schema
 * @returns {import('prosemirror-model').DOMSerializer}
 */
export function clipboardSerializer(schema) {
  /** @type {Record<string, (node: any) => any>} */
  const nodes = {};
  for (const [name, f] of Object.entries(NODES)) {
    if (!schema.nodes[name]) continue;
    nodes[name] = (node) => {
      const d = f(node.attrs);
      const attrs = { ...(d.attrs || {}) };
      if (name === 'image' && node.attrs.title) attrs.title = String(node.attrs.title);
      if (d.leaf) {
        const v = node.attrs.value ? String(node.attrs.value) : '';
        return d.tag !== 'br' && v && !NAME_BLOCK.test(v) ? [d.tag, attrs, v] : [d.tag, attrs];
      }
      return name === 'code_block' ? [d.tag, attrs, ['code', 0]] : [d.tag, attrs, 0];
    };
  }
  /** @type {Record<string, (mark: any) => any>} */
  const marks = {};
  for (const [name, f] of Object.entries(MARKS)) {
    if (!schema.marks[name]) continue;
    marks[name] = (mark) => { const d = f(mark.attrs); return [d.tag, d.attrs || {}, 0]; };
  }
  return new DOMSerializer(nodes, marks);
}
