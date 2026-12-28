// AP-09: no path saves over a document with text that does not round-trip. (1) the demo server
// checks a direct PUT /api/sample/<name> itself through openMarkdown, in sample and report mode;
// (2) the page re-checks source text before Rich view and before Save. Synthetic text only.
import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startServer } from '../demo/server.js';

const GOOD = '# Synthetic title\n\nA made-up paragraph.\n';
const EDITED = '# Synthetic title\n\nAnother made-up paragraph.\n';
const BAD = 'A <span>inline</span> word.\n'; // unsupported construct: openMarkdown refuses it
const tmp = mkdtempSync(join(tmpdir(), 'demo-save-guard-'));
after(() => rmSync(tmp, { recursive: true, force: true }));

const put = (url, body) => fetch(url, { method: 'PUT', headers: { 'content-type': 'text/markdown' }, body });

for (const mode of ['sample', 'report']) {
  test(`${mode} mode: a PUT that does not round-trip is refused, bytes kept; a good one saves`, async () => {
    const dir = mkdtempSync(join(tmp, `${mode}-`));
    const f = join(dir, 's.md');
    writeFileSync(f, GOOD);
    const run = await startServer(mode === 'sample' ? { dir, port: 0 } : { report: f, port: 0 });
    try {
      const url = new URL('api/sample/s.md', run.url);
      const bad = await put(url, BAD);
      assert.equal(bad.status, 409);
      assert.match(await bad.text(), /round-trip|read-only|not supported|unsupported/i);
      assert.equal(readFileSync(f, 'utf8'), GOOD);
      const ok = await put(url, EDITED);
      assert.equal(ok.status, 200);
      assert.equal(readFileSync(f, 'utf8'), EDITED);
    } finally { await run.close(); }
  });

  test(`${mode} mode: a file that itself opens read-only is not overwritten`, async () => {
    const dir = mkdtempSync(join(tmp, `${mode}-ro-`));
    const f = join(dir, 's.md');
    writeFileSync(f, BAD);
    const run = await startServer(mode === 'sample' ? { dir, port: 0 } : { report: f, port: 0 });
    try {
      const res = await put(new URL('api/sample/s.md', run.url), GOOD);
      assert.equal(res.status, 409);
      assert.equal(readFileSync(f, 'utf8'), BAD);
    } finally { await run.close(); }
  });
}
