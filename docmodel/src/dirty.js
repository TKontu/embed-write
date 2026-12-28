// @ts-check
/** HS-02. Unwired by design; HS-03/HS-04 and ED-01 consume these helpers. */

/**
 * Changed ranges from step maps, in final-document coordinates. Touching ranges
 * are merged; deletions remain zero-width ranges. Mark-only steps have no map.
 * @param {import('prosemirror-transform').Transform} tr
 * @returns {{from: number, to: number}[]}
 */
export function dirtyRanges(tr) {
  const ranges = [];
  tr.mapping.maps.forEach((map, i) => {
    const rest = tr.mapping.slice(i + 1);
    map.forEach((_a, _b, from, to) => {
      const start = rest.map(from, -1);
      const end = rest.map(to, 1);
      ranges.push({ from: Math.min(start, end), to: Math.max(start, end) });
    });
  });
  ranges.sort((a, b) => a.from - b.from || a.to - b.to);
  const merged = [];
  for (const range of ranges) {
    const last = merged[merged.length - 1];
    if (last && range.from <= last.to) last.to = Math.max(last.to, range.to);
    else merged.push({ ...range });
  }
  return merged;
}

/**
 * Final node ids whose nodes differ from the initial document, plus ancestors.
 * Equality includes attrs and marks: mark-only edits dirty the containing block,
 * even though HS-01 hashes ignore marks (callers may compare hashes afterward).
 * Null-id nodes are represented by their nearest id-bearing ancestor.
 *
 * Structural pruning trims unchanged leading and trailing persistent child
 * subtrees by object identity (`===`) at the root and recursively down single
 * differing containers with matching markup, avoiding O(document nodes)
 * `tr.before.descendants` scans on localized edits. IDs are expected to be
 * unique, as provided by NI-01 assignIds.
 * @param {import('prosemirror-transform').Transform} tr
 * @returns {Set<string>}
 */
export function dirtySet(tr) {
  const result = new Set();
  if (!tr.steps.length || tr.before === tr.doc) return result;

  const hasIdAttrStep = tr.steps.some((s) => /** @type {any} */ (s).attr === 'id');
  /** @type {Map<string, import('prosemirror-model').Node>} */
  const changedBefore = new Map();

  /**
   * @param {import('prosemirror-model').Node} node
   * @param {Map<string, import('prosemirror-model').Node>} map
   */
  const indexSubtree = (node, map) => {
    if (node.attrs.id != null) map.set(node.attrs.id, node);
    node.descendants((desc) => {
      if (desc.attrs.id != null) map.set(desc.attrs.id, desc);
    });
  };

  /**
   * @param {import('prosemirror-model').Node} node
   * @param {Map<string, import('prosemirror-model').Node>} before
   * @param {string[]} ancestors
   */
  const walk = (node, before, ancestors) => {
    const id = node.attrs.id;
    if (id != null) {
      if (before.get(id)?.eq(node)) return;
      result.add(id);
      for (const ancestor of ancestors) result.add(ancestor);
      ancestors = [...ancestors, id];
    }
    node.forEach((child) => walk(child, before, ancestors));
  };

  /**
   * Diff two corresponding container nodes with matching markup (`sameMarkup`).
   * @param {import('prosemirror-model').Node} bNode
   * @param {import('prosemirror-model').Node} aNode
   * @param {string[]} ancestors
   */
  const diffContainer = (bNode, aNode, ancestors) => {
    if (bNode === aNode) return;
    const bCount = bNode.childCount;
    const aCount = aNode.childCount;
    let start = 0;
    while (start < bCount && start < aCount && bNode.child(start) === aNode.child(start)) {
      start++;
    }
    let bEnd = bCount;
    let aEnd = aCount;
    while (bEnd > start && aEnd > start && bNode.child(bEnd - 1) === aNode.child(aEnd - 1)) {
      bEnd--;
      aEnd--;
    }
    if (start === bEnd && start === aEnd) return;

    const nodeId = aNode.attrs.id;
    const nextAncestors = nodeId != null ? [...ancestors, nodeId] : ancestors;

    if (bEnd - start === 1 && aEnd - start === 1) {
      const bChild = bNode.child(start);
      const aChild = aNode.child(start);
      if (!bChild.isLeaf && !aChild.isLeaf && bChild.sameMarkup(aChild)) {
        diffContainer(bChild, aChild, nextAncestors);
        return;
      }
    }

    if (bEnd - start === aEnd - start) {
      let allEqual = true;
      for (let i = 0; i < bEnd - start; i++) {
        if (!bNode.child(start + i).eq(aNode.child(start + i))) {
          allEqual = false;
          break;
        }
      }
      if (allEqual) return;
    }

    if (nodeId != null) result.add(nodeId);
    for (const ancestor of ancestors) result.add(ancestor);

    /** @type {Map<string, import('prosemirror-model').Node>} */
    const before = new Map();
    for (let i = start; i < bEnd; i++) indexSubtree(bNode.child(i), before);
    if (hasIdAttrStep) {
      for (const [id, node] of before) changedBefore.set(id, node);
    }
    for (let i = start; i < aEnd; i++) walk(aNode.child(i), before, nextAncestors);
  };

  diffContainer(tr.before, tr.doc, []);

  // When an id-repair transaction (e.g. idPlugin after split/paste) rewrites a
  // duplicate id, the surviving copy in an untouched prefix/suffix may differ
  // from the repaired before-node that previously shared its id.
  if (hasIdAttrStep && changedBefore.size > 0) {
    /**
     * @param {import('prosemirror-model').Node} node
     * @param {string[]} ancestors
     */
    const checkRewrittenDuplicates = (node, ancestors) => {
      const id = node.attrs.id;
      let next = ancestors;
      if (id != null) {
        const prev = changedBefore.get(id);
        if (prev && !prev.eq(node)) {
          result.add(id);
          for (const ancestor of ancestors) result.add(ancestor);
        }
        next = [...ancestors, id];
      }
      node.forEach((child) => checkRewrittenDuplicates(child, next));
    };
    checkRewrittenDuplicates(tr.doc, []);
  }

  return result;
}
