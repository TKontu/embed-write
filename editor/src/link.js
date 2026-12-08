// @ts-check
// BH-04 (link half): find, edit and remove a link over its whole extent, no Markdown typed.
// Production caller: formatKeymap's Mod-k (format.js), itself wired in createEditor. No dialog UI
// exists yet; onLinkRequest is the host's hook (unwired by design until a link dialog row).
import { closeHistory } from '@milkdown/prose/history';

/**
 * The contiguous extent of the link at the selection. An empty cursor counts when the character
 * before or after it carries a link, so both edges of a link count; when two different links meet
 * at the cursor, the one before it (left) wins. A non-empty selection counts when its start lies
 * inside a link (the character after `from`). Contiguity is mark equality (same href, title and
 * other attrs), so adjacent links with different hrefs are separate extents.
 * @param {import('prosemirror-state').EditorState} state
 * @returns {{ from: number, to: number, href: string, title: string | null } | null}
 */
export function linkAt(state) {
  const type = state.schema.marks.link;
  const { $from, empty } = state.selection;
  const parent = $from.parent;
  if (!parent.inlineContent) return null;
  const start = $from.start();
  // Children of the textblock with their offsets.
  /** @type {{ node: import('prosemirror-model').Node, pos: number }[]} */
  const kids = [];
  parent.forEach((node, offset) => kids.push({ node, pos: start + offset }));
  const at = $from.pos;
  /** @param {(k: { node: import('prosemirror-model').Node, pos: number }) => boolean} pred */
  const idx = (pred) => kids.findIndex(pred);
  let i = -1;
  if (empty) {
    i = idx((k) => k.pos < at && at <= k.pos + k.node.nodeSize && !!type.isInSet(k.node.marks));
    if (i < 0) i = idx((k) => k.pos <= at && at < k.pos + k.node.nodeSize && !!type.isInSet(k.node.marks));
  } else {
    i = idx((k) => k.pos <= at && at < k.pos + k.node.nodeSize && !!type.isInSet(k.node.marks));
  }
  if (i < 0) return null;
  const mark = /** @type {import('prosemirror-model').Mark} */ (type.isInSet(kids[i].node.marks));
  let a = i; let b = i;
  while (a > 0 && mark.isInSet(kids[a - 1].node.marks)) a--;
  while (b < kids.length - 1 && mark.isInSet(kids[b + 1].node.marks)) b++;
  return { from: kids[a].pos, to: kids[b].pos + kids[b].node.nodeSize, href: mark.attrs.href, title: mark.attrs.title };
}

/**
 * Set the href (and the title when given) of the link at the selection across its full extent,
 * keeping text, other marks and other link attrs; one undo step. False when not in a link.
 * @param {string} href @param {string | null} [title]
 * @returns {import('prosemirror-state').Command}
 */
export const setLink = (href, title) => (state, dispatch) => {
  const l = linkAt(state);
  if (!l) return false;
  if (dispatch) {
    const type = state.schema.marks.link;
    let old = null;
    state.doc.nodesBetween(l.from, l.to, (n) => { old = old ?? type.isInSet(n.marks); });
    const attrs = { ...(old ? /** @type {any} */ (old).attrs : {}), href, ...(title === undefined ? {} : { title }) };
    dispatch(closeHistory(state.tr.removeMark(l.from, l.to, type).addMark(l.from, l.to, type.create(attrs))));
  }
  return true;
};

/**
 * Remove the link at the selection across its full extent, keeping text and other marks; one undo
 * step. False when not in a link.
 * @type {import('prosemirror-state').Command}
 */
export const removeLink = (state, dispatch) => {
  const l = linkAt(state);
  if (!l) return false;
  dispatch?.(closeHistory(state.tr.removeMark(l.from, l.to, state.schema.marks.link)));
  return true;
};
