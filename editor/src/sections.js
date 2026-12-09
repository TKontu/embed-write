// @ts-check
// BH-03: section numbers computed from heading levels in document order, never stored.
// Scheme: only headings that are direct children of the document count (headings inside quotes,
// lists or footnotes do not). The shallowest level present is the top: a heading of level L
// increments its counter and resets every deeper one; its number is the counters from the top
// level to L joined by '.', e.g. # 1, ## 1.1, ### 1.1.1, # 2, ## 2.1. A skipped level shows 0
// (# then ### reads 1.0.1).
// Production caller: xref.js sectionRefs/insertSectionRef (unwired by design until a
// cross-reference UI row).

/** @typedef {import('prosemirror-model').Node} PMNode */

/**
 * @param {PMNode} doc
 * @returns {{ number: string, pos: number, level: number, text: string }[]}
 */
export function sectionNumbers(doc) {
  /** @type {{ pos: number, level: number, text: string }[]} */
  const hs = [];
  doc.forEach((n, pos) => {
    if (n.type.name === 'heading') hs.push({ pos, level: n.attrs.level, text: n.textContent });
  });
  const top = Math.min(...hs.map((h) => h.level));
  /** @type {number[]} */
  const c = [];
  return hs.map((h) => {
    const i = h.level - top;
    c.length = i + 1;
    for (let k = 0; k < i; k++) c[k] ??= 0;
    c[i] = (c[i] ?? 0) + 1;
    return { number: c.join('.'), ...h };
  });
}
