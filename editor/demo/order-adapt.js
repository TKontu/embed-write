#!/usr/bin/env node
// @ts-check
// DE-20 (3): the adapter from a DE-12 characterisation sidecar to experiments/demo_order.py's input.
// Agreed zones only (probe guesses left out); a section is the report's heading-bounded section; a
// paragraph's number is its index among the document's top-level paragraphs as docmodel parses the
// report (the demo's numbering, which is why this is JS). Prints counts only, never text.
//   node editor/demo/order-adapt.js REPORT.md REPORT.characterisation.json REPORT.zones.json
// then: python -m experiments.demo_order REPORT.zones.json REPORT.order.json
// Production caller: its own command line (the demo build step). Streams one report; reparses the
// prefix before each agreed paragraph (quadratic in one report's length, fine at report scale).
import { readFile, realpath, writeFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { parseMarkdown } from 'docmodel';

export const NOT_TOP_LEVEL = 'not a top-level paragraph';

/**
 * @param {string} markdown  the report's text (the file the sidecar's report_sha256 names)
 * @param {any} side  the DE-12 characterisation sidecar
 * @returns {{ input: { kind: string, report_sha256: string, sections: Array<Array<{ paragraph: number, zone: string }>> },
 *   counts: { agreed: number, placed: number, not_placeable: Record<string, number>, sections: number } }}
 */
export function adaptCharacterisation(markdown, side) {
  const doc = parseMarkdown(markdown);
  /** @type {string[]} */
  const kinds = [];
  doc.forEach((n) => { kinds.push(n.type.name); });
  /** @type {Map<number, Array<{ paragraph: number, zone: string }>>} */
  const sections = new Map();
  /** @type {Record<string, number>} */
  const notPlaceable = {};
  const agreed = side.paragraphs.filter((/** @type {any} */ p) => p.source === 'agreed').sort((/** @type {any} */ a, /** @type {any} */ b) => a.start - b.start);
  let placed = 0;
  for (const p of agreed) {
    const pre = parseMarkdown(markdown.slice(0, p.start));
    let paras = 0, heads = 0;
    pre.forEach((n) => { if (n.type.name === 'paragraph') paras += 1; if (n.type.name === 'heading') heads += 1; });
    // The block that starts at p.start is the pre-parse's next block; it must be a top-level paragraph.
    if (kinds[pre.childCount] !== 'paragraph') { notPlaceable[NOT_TOP_LEVEL] = (notPlaceable[NOT_TOP_LEVEL] ?? 0) + 1; continue; }
    if (!sections.has(heads)) sections.set(heads, []);
    /** @type {any} */ (sections.get(heads)).push({ paragraph: paras, zone: p.zone });
    placed += 1;
  }
  return {
    input: { kind: String(side.report).split('/')[0], report_sha256: side.report_sha256, sections: [...sections.values()] },
    counts: { agreed: agreed.length, placed, not_placeable: notPlaceable, sections: sections.size },
  };
}

async function main() {
  const [md, ch, out] = process.argv.slice(2);
  if (!md || !ch || !out) { console.error('usage: node editor/demo/order-adapt.js REPORT.md REPORT.characterisation.json OUT.zones.json'); return 2; }
  const { input, counts } = adaptCharacterisation(await readFile(md, 'utf8'), JSON.parse(await readFile(ch, 'utf8')));
  await writeFile(out, JSON.stringify(input) + '\n');
  console.log(JSON.stringify(counts));
  return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(await realpath(process.argv[1])).href) {
  process.exitCode = await main();
}
