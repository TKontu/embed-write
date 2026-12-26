// @ts-check
// OV-03: open-issues list. Missing genre moves, unlabeled passages, and (opt-in via opts)
// unsupported claims and off-register passages from live analysis signals.
// No colours are set here (invariant I3). Production caller: editor/demo/app.js; AP-01 wires the
// app. O(blocks + moves + supportFlags + registerFlags).
import { isBlockMove } from './block-moves.js';

const FORBIDDEN_I8_RE = /quality|score|coherence|correct/i;
const FORBIDDEN_D197_RE = /filler|fluff|cuttable|trim|keep|delete|remove|rewrite/i;

/**
 * @typedef {{ kind: 'missing-move' | 'unlabeled' | 'unsupported-claim' | 'off-register', moveId?: string, block?: number, text: string }} Issue
 * @typedef {{ supportFlags?: Array<{ block: number, candidates?: unknown[] }>, registerFlags?: Array<{ block: number, feature?: string }> }} OpenIssuesOptions
 */

/**
 * Missing moves in genre order, then one entry per run of unlabeled blocks in document order,
 * then (when opt-in opts are provided) unsupported claims and off-register passages in ascending
 * block order. Only paragraph-level moves with known ids count. Entries of other overlays or
 * levels, entries without a known move id and entries outside [0, blockCount) are ignored.
 * @param {Array<{ block: number, move: string }>} moves
 * @param {number} blockCount
 * @param {any} genre parsed genre file
 * @param {OpenIssuesOptions | null} [opts]
 * @returns {Issue[]}
 */
export function openIssues(moves, blockCount, genre, opts = {}) {
  const genreMoves = /** @type {any[]} */ (genre?.moves ?? []);
  const known = new Set(genreMoves.map((m) => m.id));
  const present = new Set();
  const labeled = new Array(Math.max(0, blockCount)).fill(false);
  for (const e of moves) {
    if (!isBlockMove(e) || !known.has(e.move)) continue;
    if (e.block < 0 || e.block >= blockCount) continue;
    present.add(e.move);
    labeled[e.block] = true;
  }
  /** @type {Issue[]} */
  const out = [];
  for (const m of genreMoves) {
    if (!present.has(m.id)) out.push({ kind: 'missing-move', moveId: m.id, text: `Missing move: ${m.name ?? m.id}` });
  }
  for (let i = 0; i < labeled.length; i += 1) {
    if (!labeled[i] && (i === 0 || labeled[i - 1])) out.push({ kind: 'unlabeled', block: i, text: 'Unlabeled passage' });
  }
  if (opts && typeof opts === 'object') {
    if (Array.isArray(opts.supportFlags) && opts.supportFlags.length > 0) {
      /** @type {Set<number>} */
      const unsupportedBlocks = new Set();
      for (const e of opts.supportFlags) {
        if (!e || typeof e !== 'object') continue;
        if (!Number.isInteger(e.block) || e.block < 0 || e.block >= blockCount) continue;
        if (Array.isArray(e.candidates) && e.candidates.length > 0) continue;
        unsupportedBlocks.add(e.block);
      }
      for (const block of [...unsupportedBlocks].sort((a, b) => a - b)) {
        out.push({ kind: 'unsupported-claim', block, text: 'Unsupported claim' });
      }
    }
    if (Array.isArray(opts.registerFlags) && opts.registerFlags.length > 0) {
      /** @type {Map<number, string>} */
      const offRegisterByBlock = new Map();
      for (const e of opts.registerFlags) {
        if (!e || typeof e !== 'object') continue;
        if (!Number.isInteger(e.block) || e.block < 0 || e.block >= blockCount) continue;
        if (typeof e.feature !== 'string') continue;
        const feature = e.feature.trim();
        if (!feature || FORBIDDEN_I8_RE.test(feature) || FORBIDDEN_D197_RE.test(feature)) continue;
        if (!offRegisterByBlock.has(e.block)) offRegisterByBlock.set(e.block, feature);
      }
      for (const block of [...offRegisterByBlock.keys()].sort((a, b) => a - b)) {
        out.push({ kind: 'off-register', block, text: `Off-register passage: ${offRegisterByBlock.get(block)}` });
      }
    }
  }
  return out;
}

/**
 * Render issues as a list; items with a block are buttons calling onNavigate(block).
 * @param {Document} doc
 * @param {Issue[]} issues
 * @param {(block: number) => void} onNavigate
 * @returns {HTMLUListElement}
 */
export function renderIssues(doc, issues, onNavigate) {
  const ul = doc.createElement('ul');
  ul.className = 'issues';
  ul.setAttribute('aria-label', 'Open issues');
  if (!issues.length) {
    const li = doc.createElement('li');
    li.className = 'issues-empty';
    li.textContent = 'No open issues';
    ul.append(li);
    return ul;
  }
  for (const issue of issues) {
    const li = doc.createElement('li');
    li.dataset.kind = issue.kind;
    const block = issue.block;
    if (block !== undefined) {
      const btn = doc.createElement('button');
      btn.type = 'button';
      btn.textContent = issue.text;
      btn.dataset.block = String(block);
      btn.addEventListener('click', () => onNavigate(block));
      li.append(btn);
    } else {
      li.textContent = issue.text;
    }
    ul.append(li);
  }
  return ul;
}
