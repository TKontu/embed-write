// RE-02: deterministic ~100,000-word (~4,000 blocks/signals) viewport-scoped decoration benchmark.
// Synthetic LLM-built text and signals, generated deterministically in memory. Dev benchmark, unwired by design.
// Usage: node bench/viewport-decorations.js [blocks] [rebuilds]   (default 4000 blocks, 60 rebuilds)
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { performance } from 'node:perf_hooks';
import { setupDom } from '../test/dom.js';

setupDom();
const { EditorState } = await import('@milkdown/prose/state');
const { schema } = await import('docmodel');
const {
  signalDecorationsPlugin,
  signalOverlayKey,
  setSignals,
  setSignalViewport,
  DEFAULT_VIEWPORT_MARGIN,
  normalizeViewport,
  OVERLAYS,
  GRANULARITIES,
} = await import('../src/index.js');

const VOCAB = (
  'the of model text block signal draft section evidence claim method result corpus reader ' +
  'argument structure paragraph sentence review revision analysis measure overlay editor writing ' +
  'context support topic register move expert sample genre'
).split(' ');

/** Build a deterministic LLM-built synthetic ProseMirror doc (~25 words/block => ~100,000 words at 4,000 blocks). */
export function buildSyntheticDoc(blockCount = 4000, wordsPerBlock = 25) {
  let seed = 413;
  const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
  const paragraphs = [];
  let wordCount = 0;
  for (let i = 0; i < blockCount; i += 1) {
    const words = Array.from({ length: wordsPerBlock }, () => VOCAB[Math.floor(rnd() * VOCAB.length)]);
    words[0] = words[0][0].toUpperCase() + words[0].slice(1);
    paragraphs.push(schema.node('paragraph', { id: `blk-${String(i).padStart(5, '0')}` }, [schema.text(`${words.join(' ')}.`)]));
    wordCount += words.length;
  }
  return { doc: schema.node('doc', null, paragraphs), words: wordCount };
}

/** Generate ~`blocks.length` deterministic synthetic signals across overlays and levels. */
export function buildSyntheticSignals(blocks) {
  return blocks.map((b, i) => {
    const isDefault = i % 10 < 7;
    const overlay = isDefault ? 'moves' : OVERLAYS[i % OVERLAYS.length];
    const level = isDefault ? 'paragraph' : GRANULARITIES[i % GRANULARITIES.length];
    return {
      node_id: b.id,
      kind: `m${i % 5}`,
      confidence: ((i * 3) % 10) / 10,
      layer: i % 2 === 0 ? 'provisional' : 'confirmed',
      overlay,
      level,
    };
  });
}

const round2 = (v) => Math.round(v * 100) / 100;
const percentile = (sorted, p) => sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * p) - 1)];
const median = (sorted) => {
  const m = sorted.length >> 1;
  return sorted.length % 2 ? sorted[m] : (sorted[m - 1] + sorted[m]) / 2;
};

export function runViewportBenchmark({ blocks: blockCount = 4000, rebuilds = 60 } = {}) {
  const { doc, words } = buildSyntheticDoc(blockCount, 25);
  const blocks = [];
  doc.descendants((node, pos) => {
    if (typeof node.attrs.id === 'string') {
      blocks.push({ id: node.attrs.id, pos, end: pos + node.nodeSize });
    }
  });
  const signals = buildSyntheticSignals(blocks);
  const totalNodes = blocks.length;

  let state = EditorState.create({
    doc,
    plugins: [signalDecorationsPlugin(() => [], {
      initialOverlay: 'moves',
      initialGranularity: 'paragraph',
      initialViewport: { from: blocks[0].pos, to: blocks[Math.min(44, totalNodes - 1)].end },
    })],
  });
  const applyCmd = (cmd) => {
    let next = state;
    const ok = cmd(state, (tr) => { next = state.apply(tr); });
    if (!ok) throw new Error('signalOverlayKey command returned false');
    state = next;
  };
  applyCmd(setSignals(signals));

  // Warm up V8 across 20 scroll windows.
  for (let i = 0; i < 20; i += 1) {
    const start = Math.floor((i / 20) * Math.max(1, totalNodes - 60));
    const span = 35 + (i % 25);
    applyCmd(setSignalViewport({ from: blocks[start].pos, to: blocks[Math.min(start + span, totalNodes - 1)].end }));
  }

  // Build >= 50 scroll windows across top, middle, and end regions (~30-60 visible blocks + DEFAULT_VIEWPORT_MARGIN).
  const perRegion = Math.max(1, Math.floor(rebuilds / 3));
  const regions = [
    { name: 'top', minIdx: 0, maxIdx: Math.max(0, Math.floor(totalNodes * 0.15) - 60) },
    { name: 'middle', minIdx: Math.floor(totalNodes * 0.42), maxIdx: Math.max(Math.floor(totalNodes * 0.42), Math.floor(totalNodes * 0.58) - 60) },
    { name: 'end', minIdx: Math.max(0, Math.floor(totalNodes * 0.85) - 60), maxIdx: Math.max(0, totalNodes - 60) },
  ];

  const allTimes = [];
  const allVisible = [];
  const allDecos = [];
  /** @type {Record<string, { median_ms: number, p95_ms: number, max_ms: number, samples: number }>} */
  const regionStats = {};

  for (const reg of regions) {
    const regTimes = [];
    for (let k = 0; k < perRegion; k += 1) {
      const frac = perRegion === 1 ? 0 : k / (perRegion - 1);
      const start = Math.floor(reg.minIdx + frac * Math.max(0, reg.maxIdx - reg.minIdx));
      const span = 30 + ((k * 7) % 31); // 30..60 visible blocks
      const endIdx = Math.min(totalNodes - 1, start + span - 1);
      const vp = { from: blocks[start].pos, to: blocks[endIdx].end };

      const t0 = performance.now();
      applyCmd(setSignalViewport(vp));
      const elapsed = performance.now() - t0;

      const decosBuilt = signalOverlayKey.getState(state).decorations.find().length;
      const win = normalizeViewport(doc, vp);
      let visibleCount = 0;
      doc.nodesBetween(win.from, win.to, (node) => {
        if (typeof node.attrs.id === 'string') visibleCount += 1;
        if (node.isTextblock) return false;
        return undefined;
      });

      regTimes.push(elapsed);
      allTimes.push(elapsed);
      allVisible.push(visibleCount);
      allDecos.push(decosBuilt);
    }
    const sortedReg = [...regTimes].sort((a, b) => a - b);
    regionStats[reg.name] = {
      samples: regTimes.length,
      median_ms: round2(median(sortedReg)),
      p95_ms: round2(percentile(sortedReg, 0.95)),
      max_ms: round2(sortedReg[sortedReg.length - 1]),
    };
  }

  const sortedTimes = [...allTimes].sort((a, b) => a - b);
  const sortedVisible = [...allVisible].sort((a, b) => a - b);
  const sortedDecos = [...allDecos].sort((a, b) => a - b);
  const p95Ms = round2(percentile(sortedTimes, 0.95));

  return {
    item: 'RE-02',
    environment: `node ${process.version} (jsdom)`,
    document: 'LLM-built synthetic, generated deterministically in memory',
    words,
    total_nodes: totalNodes,
    total_signals: signals.length,
    margin_positions: DEFAULT_VIEWPORT_MARGIN,
    rebuilds: allTimes.length,
    visible_nodes: Math.round(median(sortedVisible)),
    decorations_built: Math.round(median(sortedDecos)),
    median_ms: round2(median(sortedTimes)),
    p95_ms: p95Ms,
    max_ms: round2(sortedTimes[sortedTimes.length - 1]),
    budget_ms: 16,
    pass: p95Ms < 16,
    regions: regionStats,
  };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const blocks = Number(process.argv[2] ?? 4000);
  const rebuilds = Number(process.argv[3] ?? 60);
  const result = runViewportBenchmark({ blocks, rebuilds });
  const json = JSON.stringify(result, null, 2) + '\n';
  process.stdout.write(json);
  const outPath = resolve(dirname(fileURLToPath(import.meta.url)), '../../experiments/results/RE-02-viewport-decorations.json');
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, json);
  if (!result.pass) process.exitCode = 1;
}
