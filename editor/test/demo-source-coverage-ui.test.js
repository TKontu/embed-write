// D-211 M2b: Source-coverage UI, RD-03 "Mark intentional" suppression, and POST /api/analysis/export-context tests.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';
import { startServer } from '../demo/server.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const DEMO_DIR = resolve(REPO_DIR, 'examples', 'demo');

const BANNED_I8_D197_RE = /\b(?:quality_score|overall_score|combined_score|aggregate_score|composite_score|total_score|overall_quality|document_score|writing_score|you should|you must|fix this|delete this|remove this|filler|fluff|cuttable)\b/i;

/** Start a tiny loopback mock analysis server implementing /v1/export-context and /v1/batch. */
async function startMockAnalysisServer(handler) {
  const srv = createServer((req, res) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const body = Buffer.concat(chunks).toString('utf8');
      handler(req, res, body);
    });
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', () => r(undefined)));
  const addr = srv.address();
  const port = typeof addr === 'object' && addr ? addr.port : 0;
  return {
    url: `http://127.0.0.1:${port}`,
    close: () => new Promise((r) => srv.close(() => r(undefined))),
  };
}

test('GET /api/analysis/status omits sources_attached by default and includes it when sourcesAttached is true', async () => {
  const withoutSources = await startServer({ dir: DEMO_DIR, analysisUrl: null });
  try {
    const res = await fetch(`${withoutSources.url}api/analysis/status`);
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.deepEqual(body, { enabled: false, url: null });
    assert.equal('sources_attached' in body, false);
  } finally {
    await withoutSources.close();
  }

  const withSources = await startServer({
    dir: DEMO_DIR,
    analysisUrl: 'http://127.0.0.1:8123',
    sourcesAttached: true,
  });
  try {
    const res = await fetch(`${withSources.url}api/analysis/status`);
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.deepEqual(body, {
      enabled: true,
      url: 'http://127.0.0.1:8123',
      sources_attached: true,
    });
  } finally {
    await withSources.close();
  }
});

test('POST /api/analysis/export-context returns 503 when unconfigured, 400 on bad input, and 200 on valid signals', async () => {
  const unconfigured = await startServer({ dir: DEMO_DIR, analysisUrl: null });
  try {
    const res = await fetch(`${unconfigured.url}api/analysis/export-context`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ signals: [] }),
    });
    assert.equal(res.status, 503);
  } finally {
    await unconfigured.close();
  }

  /** @type {any[]} */
  const receivedBodies = [];
  const mockUpstream = await startMockAnalysisServer((req, res, body) => {
    if (req.method === 'POST' && req.url === '/v1/export-context') {
      receivedBodies.push(JSON.parse(body));
      const envelope = {
        schema: 'stw.signal/v2',
        epistemic_notice: 'Objective, non-directive observations for writer awareness only.',
        grounding_and_consistency: receivedBodies[receivedBodies.length - 1].signals,
        structural_awareness_only: [],
      };
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify(envelope));
      return;
    }
    res.writeHead(404, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ error: 'not found' }));
  });

  const configured = await startServer({ dir: DEMO_DIR, analysisUrl: mockUpstream.url });
  try {
    // 400 on malformed JSON
    const badJson = await fetch(`${configured.url}api/analysis/export-context`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: '{not-json',
    });
    assert.equal(badJson.status, 400);

    // 400 on non-list signals
    const nonList = await fetch(`${configured.url}api/analysis/export-context`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ signals: 'not-a-list' }),
    });
    assert.equal(nonList.status, 400);

    // 400 on non-object signal entry
    const badElem = await fetch(`${configured.url}api/analysis/export-context`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ signals: [42] }),
    });
    assert.equal(badElem.status, 400);

    // 200 on valid signals payload
    const validRes = await fetch(`${configured.url}api/analysis/export-context`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        signals: [
          {
            schema: 'stw.signal/v2',
            node_id: 'sec1::p0',
            level: 'document',
            kind: 'source_coverage',
            subkind: 'unaddressed_source_item',
          },
        ],
      }),
    });
    assert.equal(validRes.status, 200);
    const envelope = await validRes.json();
    assert.equal(envelope.schema, 'stw.signal/v2');
    assert.equal(envelope.grounding_and_consistency.length, 1);
    assert.equal(receivedBodies.length, 1);
  } finally {
    await configured.close();
    await mockUpstream.close();
  }
});

test('jsdom UI renders source coverage partitions, SP-04 numeric mismatches, Mark intentional suppression, and Export LLM context (I3, I8/D-197, zero XSS)', async () => {
  const script = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const demoDir = join(process.cwd(), 'demo');
const dataDir = join(process.cwd(), '..', 'examples', 'demo');
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');

setupDom();
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;

const suppressionsPosted = [];
const exportContextPosted = [];
const xssFact = '<img src=x onerror="window.__scXss=1">Baseline pressure measured 18.5 kPa.';

const json = (obj, status = 200) => new Response(JSON.stringify(obj), {
  status,
  headers: { 'content-type': 'application/json' },
});

globalThis.fetch = async (url, init = {}) => {
  const u = typeof url === 'string' ? url : String(url);
  if (u === '/api/analysis/status') {
    return json({
      enabled: true,
      url: 'http://127.0.0.1:8123',
      active_flags: ['source_coverage'],
      sources_attached: true,
    });
  }
  if (u.startsWith('/api/suppressions')) {
    if ((init.method || 'GET').toUpperCase() === 'POST') {
      const parsed = JSON.parse(String(init.body || '{}'));
      suppressionsPosted.push(parsed);
      return json({ ok: true, ...parsed, count: suppressionsPosted.length }, 201);
    }
    return json({ document: 'synthetic-sample-1.md', pairs: [] });
  }
  if (u === '/api/analysis/export-context') {
    const parsed = JSON.parse(String(init.body || '{}'));
    exportContextPosted.push(parsed);
    return json({
      schema: 'stw.signal/v2',
      epistemic_notice: 'Objective, non-directive observations for writer awareness only.',
      grounding_and_consistency: parsed.signals || [],
      structural_awareness_only: [],
    });
  }
  if (u === '/api/analysis/batch') {
    const req = JSON.parse(String(init.body || '{}'));
    const firstId = (Array.isArray(req) ? req[0]?.node_id : req?.items?.[0]?.node_id) || 'p-0';
    return json({
      results: [
        {
          id: firstId,
          result: {
            node_id: firstId,
            signals: [
              {
                schema: 'stw.signal/v2',
                node_id: firstId,
                level: 'document',
                kind: 'source_coverage',
                subkind: 'addressed_source_item',
                label: 'Source coverage',
                confidence: 0.96,
                method_ref: 'd192-source-coverage-nli',
                layer: 'confirmed',
                computed_at: '2026-12-28T00:00:00Z',
                provenance: { basis: 'LLM-built provisional', expert_count: 0 },
                value: {
                  observation: 'addressed_source_item',
                  section_id: 'sec1',
                  section_heading: 'Overview',
                  section_type: 'introduction',
                  span: null,
                  writer_note: '',
                  fact_id: 'fact_addressed',
                  fact_text: 'Thermal soak lasted four hours at ambient pressure.',
                  source_id: 'spec-a.md',
                  heading: 'methods',
                  best_similarity: 0.94,
                  best_match_unit_id: firstId,
                  evidence: {
                    fact_id: 'fact_addressed',
                    fact_text: 'Thermal soak lasted four hours at ambient pressure.',
                    source_id: 'spec-a.md',
                    heading: 'methods',
                    best_similarity: 0.94,
                    best_match_unit_id: firstId,
                  },
                },
              },
              {
                schema: 'stw.signal/v2',
                node_id: firstId,
                level: 'document',
                kind: 'source_coverage',
                subkind: 'partial_source_coverage',
                label: 'Source coverage',
                confidence: 0.84,
                method_ref: 'd192-source-coverage-nli',
                layer: 'confirmed',
                computed_at: '2026-12-28T00:00:00Z',
                provenance: { basis: 'LLM-built provisional', expert_count: 0 },
                value: {
                  observation: 'partial_source_coverage',
                  section_id: 'sec1',
                  section_heading: 'Overview',
                  section_type: 'introduction',
                  span: null,
                  writer_note: '',
                  fact_id: 'fact_partial_num',
                  fact_text: xssFact,
                  source_id: 'spec-b.md',
                  heading: 'results',
                  best_similarity: 0.88,
                  best_match_unit_id: firstId,
                  evidence: {
                    fact_id: 'fact_partial_num',
                    fact_text: xssFact,
                    source_id: 'spec-b.md',
                    heading: 'results',
                    best_similarity: 0.88,
                    best_match_unit_id: firstId,
                    numeric_mismatches: [
                      {
                        source_value: '18.5',
                        source_unit: 'kPa',
                        draft_value: '31.2',
                        draft_unit: 'kPa',
                        reason: 'numeric value or unit differs between draft and source fact',
                      },
                    ],
                  },
                },
              },
              {
                schema: 'stw.signal/v2',
                node_id: firstId,
                level: 'document',
                kind: 'source_coverage',
                subkind: 'unaddressed_source_item',
                label: 'Source coverage',
                confidence: 0.91,
                method_ref: 'd192-source-coverage-nli',
                layer: 'confirmed',
                computed_at: '2026-12-28T00:00:00Z',
                provenance: { basis: 'LLM-built provisional', expert_count: 0 },
                value: {
                  observation: 'unaddressed_source_item',
                  section_id: 'sec1',
                  section_heading: 'Overview',
                  section_type: 'introduction',
                  span: null,
                  writer_note: '',
                  fact_id: 'fact_omitted',
                  fact_text: 'Sapphire viewports sustained twelve megapascals.',
                  source_id: 'spec-c.md',
                  heading: 'mechanical',
                  best_similarity: 0.21,
                  best_match_unit_id: null,
                  evidence: {
                    fact_id: 'fact_omitted',
                    fact_text: 'Sapphire viewports sustained twelve megapascals.',
                    source_id: 'spec-c.md',
                    heading: 'mechanical',
                    best_similarity: 0.21,
                    best_match_unit_id: null,
                  },
                },
              },
            ],
          },
        },
      ],
    });
  }
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('./demo/app.js?case=d211-m2b-sc-ui');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
await new Promise((r) => setTimeout(r, 120));

// 1. Source coverage panel exists, is visible, and partitions addressed/partial/unaddressed
const panel = document.getElementById('source-coverage-panel');
assert.ok(panel, '#source-coverage-panel must exist');
assert.equal(panel.hidden, false, '#source-coverage-panel must be visible');
assert.equal(panel.querySelectorAll('img, script').length, 0, 'Zero XSS elements');
assert.equal(panel.querySelectorAll('[style]').length, 0, 'I3: zero inline styles');

const panelText = panel.textContent || '';
assert.ok(panelText.includes(xssFact), 'XSS payload must render as inert textContent');
assert.ok(panelText.includes('18.5') && panelText.includes('31.2'), 'SP-04 numeric mismatch must be rendered');
assert.ok(panel.querySelector('[data-coverage-group="addressed_source_item"]'), 'addressed group rendered');
assert.ok(panel.querySelector('[data-coverage-group="partial_source_coverage"]'), 'partial group rendered');
assert.ok(panel.querySelector('[data-coverage-group="unaddressed_source_item"]'), 'unaddressed group rendered');
assert.equal(${BANNED_I8_D197_RE}.test(panelText), false, 'I8/D-197: zero banned words in source coverage panel');

// 2. "Mark intentional" button exists on partial & unaddressed (not on addressed), persists via POST /api/suppressions
const markBtns = [...panel.querySelectorAll('.source-coverage-suppress-btn')];
assert.equal(markBtns.length, 2, 'Mark intentional buttons on partial and unaddressed items only');
markBtns[0].click();
await new Promise((r) => setTimeout(r, 50));
assert.equal(suppressionsPosted.length, 1, 'POST /api/suppressions must be called');
assert.ok(suppressionsPosted[0].first.startsWith('source_coverage:'), 'suppression key prefixed with source_coverage:');
assert.equal(panel.querySelectorAll('.source-coverage-suppress-btn').length, 1, 'suppressed item removed from active list');

// 3. "Export LLM context" button is visible, calls POST /api/analysis/export-context, renders stw.signal/v2 JSON
const exportBtn = document.getElementById('export-context-btn');
assert.ok(exportBtn, '#export-context-btn must exist');
assert.equal(exportBtn.hidden, false, '#export-context-btn must be visible when live analysis is connected');
exportBtn.click();
await new Promise((r) => setTimeout(r, 50));
assert.equal(exportContextPosted.length, 1, 'POST /api/analysis/export-context must be called');
assert.ok(Array.isArray(exportContextPosted[0].signals) && exportContextPosted[0].signals.length >= 1, 'signals sent to export-context');
const exportPanel = document.getElementById('export-context-panel');
assert.ok(exportPanel, '#export-context-panel must exist');
assert.equal(exportPanel.hidden, false, '#export-context-panel must display exported JSON');
assert.equal(exportPanel.querySelectorAll('[style]').length, 0, 'I3: zero inline styles in export panel');
const exportedText = exportPanel.textContent || '';
assert.ok(exportedText.includes('stw.signal/v2'), 'exported envelope schema rendered');
assert.equal(${BANNED_I8_D197_RE}.test(exportedText), false, 'I8/D-197: zero banned words in export panel');
`;
  const result = await new Promise((done) => {
    const proc = spawn(process.execPath, ['--input-type=module', '-e', script], {
      cwd: resolve(REPO_DIR, 'editor'),
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stderr = '';
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.on('exit', (code) => done({ code, stderr }));
  });
  assert.equal(result.code, 0, `jsdom source-coverage UI test failed:\n${result.stderr}`);
});

test('jsdom UI keeps source coverage panel hidden by default when sources_attached is false (I6)', async () => {
  const script = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const demoDir = join(process.cwd(), 'demo');
const dataDir = join(process.cwd(), '..', 'examples', 'demo');
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');

setupDom();
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;

const json = (obj, status = 200) => new Response(JSON.stringify(obj), {
  status,
  headers: { 'content-type': 'application/json' },
});

globalThis.fetch = async (url) => {
  const u = typeof url === 'string' ? url : String(url);
  if (u === '/api/analysis/status') return json({ enabled: true, url: 'http://127.0.0.1:8123' });
  if (u === '/api/analysis/batch') return json({ results: [] });
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('./demo/app.js?case=d211-m2b-i6-off');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
await new Promise((r) => setTimeout(r, 80));

const panel = document.getElementById('source-coverage-panel');
assert.ok(panel, '#source-coverage-panel must exist');
assert.equal(panel.hidden, true, '#source-coverage-panel must stay hidden when sources_attached is false and no signals exist');
`;
  const result = await new Promise((done) => {
    const proc = spawn(process.execPath, ['--input-type=module', '-e', script], {
      cwd: resolve(REPO_DIR, 'editor'),
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stderr = '';
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.on('exit', (code) => done({ code, stderr }));
  });
  assert.equal(result.code, 0, `jsdom I6 default-OFF test failed:\n${result.stderr}`);
});
