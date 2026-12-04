// @ts-check
// DM-09: edits beside and inside footnote references. A reference is the run of text that carries one
// `footnote_reference` mark, and the serializer writes its label, not that text. So text an edit puts
// into the run would be dropped on save, and two runs that an edit joins would become one reference.
//
// Rule, applied after every edit: an edit never adds to a reference and never divides one.
// - What is inserted inside a label goes directly behind the reference.
// - Inserted text that took over the mark of a reference next to it is plain. Only a paste or drop
//   inserts a further copy of that reference, and then only as a whole label.
// - Two references that come to stand side by side with equal marks get different values of `again`.
// A label the author deletes a part of is still the reference, as before.
import { Plugin } from 'prosemirror-state';
import { Mapping, StepMap } from 'prosemirror-transform';

/** @typedef {import('prosemirror-model').Node} PMNode */
/** @typedef {import('prosemirror-model').Mark} PMMark */
/** @typedef {import('prosemirror-state').Transaction} Transaction */

/** @param {PMNode | null | undefined} node @returns {PMMark | undefined} */
const refOf = (node) => (node?.isText ? node.marks.find((m) => m.type.name === 'footnote_reference') : undefined);

/** The end of the run with `mark` from `pos`, and the node behind it. @param {PMNode} doc @param {number} pos @param {PMMark} mark */
function runEnd(doc, pos, mark) {
  const $pos = doc.resolve(pos), { parent } = $pos;
  let i = $pos.index(), end = pos, next = $pos.nodeAfter;
  while (next && mark.isInSet(next.marks)) { end += next.nodeSize; next = parent.maybeChild(++i); }
  return { end, next };
}

/** True when `from`..`to` lies strictly inside one reference. @param {PMNode} doc @param {number} from @param {number} to @param {PMMark} mark */
function inside(doc, from, to, mark) {
  const before = doc.resolve(from).nodeBefore;
  return before != null && mark.isInSet(before.marks) && runEnd(doc, from, mark).end > to;
}

/**
 * Gives the reference behind `pos` another `again` than the references on both sides of it. Three
 * values are enough, so no reference further on changes. @param {Transaction} tr @param {number} pos
 */
function separate(tr, pos) {
  const $pos = tr.doc.resolve(pos), mark = refOf($pos.nodeBefore);
  if (!mark || !$pos.nodeAfter || !mark.isInSet($pos.nodeAfter.marks)) return;
  const { end, next } = runEnd(tr.doc, pos, mark);
  const other = [true, false, 'edit'].map((again) => mark.type.create({ ...mark.attrs, again }))
    .find((m) => !m.eq(mark) && !(next && m.isInSet(next.marks)));
  if (other) tr.addMark(pos, end, other);
}

/**
 * Removes `mark` from the text in `from`..`to`; with `copies`, only where it is not a whole label.
 * @param {Transaction} tr @param {number} from @param {number} to @param {PMMark} mark @param {boolean} copies
 */
function unmark(tr, from, to, mark, copies) {
  if (!copies) { tr.removeMark(from, to, mark); return; }
  /** @type {{ from: number, to: number, text: string }[]} */
  const runs = [];
  tr.doc.nodesBetween(from, to, (node, pos) => {
    if (!node.isText || !mark.isInSet(node.marks)) return;
    const a = Math.max(from, pos), b = Math.min(to, pos + node.nodeSize);
    const text = (node.text ?? '').slice(a - pos, b - pos), last = runs[runs.length - 1];
    if (last?.to === a) { last.to = b; last.text += text; } else runs.push({ from: a, to: b, text });
  });
  for (const r of runs) if (r.text !== mark.attrs.label) tr.removeMark(r.from, r.to, mark);
}

/** Changed ranges in the document after `maps`, sorted and merged. @param {readonly StepMap[]} maps */
function changedRanges(maps) {
  /** @type {{ from: number, to: number }[]} */
  const all = [];
  maps.forEach((map, i) => {
    map.forEach((_a, _b, start, end) => {
      let from = start, to = end;
      for (let j = i + 1; j < maps.length; j++) { from = maps[j].map(from, -1); to = maps[j].map(to, 1); }
      all.push({ from, to });
    });
  });
  all.sort((a, b) => a.from - b.from || a.to - b.to);
  /** @type {typeof all} */
  const out = [];
  for (const r of all) {
    const last = out[out.length - 1];
    if (last && r.from <= last.to) last.to = Math.max(last.to, r.to); else out.push(r);
  }
  return out;
}

/**
 * Keeps the rule above. The repair joins the edit's history event, so one undo takes back both; an
 * undo or redo itself restores a document that already holds the rule, and is left alone.
 * Cost: the changed ranges and the references they touch. Production caller: editor createEditor.
 * @returns {Plugin}
 */
export function referencePlugin() {
  return new Plugin({
    appendTransaction(transactions, oldState, newState) {
      // prosemirror-history's plugin key; docmodel does not depend on that package.
      if (transactions.some((t) => t.getMeta('history$'))) return null;
      const maps = transactions.flatMap((t) => t.mapping.maps).filter((m) => m !== StepMap.empty);
      if (!maps.length) return null;
      const copies = transactions.some((t) => ['paste', 'drop'].includes(t.getMeta('uiEvent')));
      const tr = newState.tr;
      /** @type {Mapping | undefined} */
      let back;
      // From the right, so that the positions of the ranges still to do stay valid.
      for (const { from, to } of changedRanges(maps).reverse()) {
        const left = refOf(tr.doc.resolve(from).nodeBefore), right = refOf(tr.doc.resolve(to).nodeAfter);
        if (!left && !right) continue;
        let start = from, end = to;
        if (from < to) {
          for (const m of new Set([left, right])) if (m) unmark(tr, from, to, m, copies);
          if (left && right && left.eq(right)) {
            back ??= new Mapping(maps.slice()).invert();
            if (inside(oldState.doc, back.map(from, -1), back.map(to, 1), left)) {
              const tail = runEnd(tr.doc, to, left).end;
              const rest = tr.doc.slice(to, tail).content;
              tr.delete(to, tail).insert(from, rest);
              start += rest.size;
              end += rest.size;
            }
          }
          separate(tr, end);
        }
        separate(tr, start);
      }
      if (!tr.docChanged) return null;
      // Marks the next character takes, as the edit left them (a step clears them).
      const stored = newState.storedMarks;
      return stored ? tr.setStoredMarks(stored.filter((m) => m.type.name !== 'footnote_reference')) : tr;
    },
  });
}
