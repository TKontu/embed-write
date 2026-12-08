// AP-11: the demo server never overwrites a file that changed on disk after the page read it.
// GET /api/sample/<name> gives a strong ETag (sha-256 of the bytes); PUT with If-Match writes only
// when the file on disk still has that version, else 409 and the other writer's bytes stay.
// Real server over loopback, both modes; synthetic text on temp copies only.
import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { startServer } from '../demo/server.js';

const GOOD = '# Synthetic title\n\nA made-up paragraph.\n';
const FIRST = '# Synthetic title\n\nA first made-up edit.\n';
const SECOND = '# Synthetic title\n\nA second made-up edit.\n';
const OTHER = '# Synthetic title\n\nAnother writer changed this.\n';
const MINE = '# Synthetic title\n\nThe page typed this.\n';
const tmp = mkdtempSync(join(tmpdir(), 'demo-external-change-'));
after(() => rmSync(tmp, { recursive: true, force: true }));
const tag = (s) => `"${createHash('sha256').update(Buffer.from(s, 'utf8')).digest('hex')}"`;
const put = (url, body, version) => fetch(url, { method: 'PUT',
  headers: { 'content-type': 'text/markdown', ...(version ? { 'if-match': version } : {}) }, body });

for (const mode of ['sample', 'report']) {
  test(`${mode} mode: GET versions the bytes; PUT with it writes and returns the next; two saves in a row succeed`, async () => {
    const dir = mkdtempSync(join(tmp, `${mode}-`));
    const f = join(dir, 's.md');
    writeFileSync(f, GOOD);
    const run = await startServer(mode === 'sample' ? { dir, port: 0 } : { report: f, port: 0 });
    try {
      const url = new URL('api/sample/s.md', run.url);
      const got = await fetch(url);
      assert.equal(await got.text(), GOOD);
      const v0 = got.headers.get('etag');
      assert.equal(v0, tag(GOOD));
      const r1 = await put(url, FIRST, v0);
      assert.equal(r1.status, 200);
      const b1 = await r1.json();
      assert.equal(b1.version, tag(FIRST));
      assert.equal(r1.headers.get('etag'), tag(FIRST));
      const r2 = await put(url, SECOND, b1.version);
      assert.equal(r2.status, 200);
      assert.equal((await r2.json()).version, tag(SECOND));
      assert.equal(readFileSync(f, 'utf8'), SECOND);
    } finally { await run.close(); }
  });

  test(`${mode} mode: after another writer changes the file, a PUT with the old version is 409 and writes nothing`, async () => {
    const dir = mkdtempSync(join(tmp, `${mode}-`));
    const f = join(dir, 's.md');
    writeFileSync(f, GOOD);
    const run = await startServer(mode === 'sample' ? { dir, port: 0 } : { report: f, port: 0 });
    try {
      const url = new URL('api/sample/s.md', run.url);
      const v0 = (await fetch(url)).headers.get('etag');
      writeFileSync(f, OTHER);
      const before = readFileSync(f);
      const r = await put(url, MINE, v0);
      assert.equal(r.status, 409);
      assert.match((await r.json()).error, /changed on disk/i);
      assert.ok(readFileSync(f).equals(before), 'the other writer\'s bytes stay, byte for byte');
      // AP-09 still answers as before, and a PUT without If-Match behaves as today (residual).
      const noTag = await put(url, MINE);
      assert.equal(noTag.status, 200);
      assert.equal(readFileSync(f, 'utf8'), MINE);
    } finally { await run.close(); }
  });
}

// AP-12: the page's two ways on after a 409, as the server sees them (GET for the present version,
// then PUT with that ETag; or GET to reload). Byte for byte, both modes.
for (const mode of ['sample', 'report']) {
  test(`${mode} mode: after another writer, overwrite (GET then PUT with its ETag) leaves the typed bytes; reload reads the other writer's`, async () => {
    const dir = mkdtempSync(join(tmp, `${mode}-ap12-`));
    const f = join(dir, 's.md');
    writeFileSync(f, GOOD);
    const run = await startServer(mode === 'sample' ? { dir, port: 0 } : { report: f, port: 0 });
    try {
      const url = new URL('api/sample/s.md', run.url);
      const v0 = (await fetch(url)).headers.get('etag');
      writeFileSync(f, OTHER);
      assert.equal((await put(url, MINE, v0)).status, 409);
      const reread = await fetch(url);
      assert.ok(Buffer.from(await reread.arrayBuffer()).equals(Buffer.from(OTHER, 'utf8')), 'reload reads the other writer\'s bytes');
      const present = reread.headers.get('etag');
      writeFileSync(f, SECOND); // changed again: the old version is refused once more
      assert.equal((await put(url, MINE, present)).status, 409);
      const now = (await fetch(url)).headers.get('etag');
      const r = await put(url, MINE, now);
      assert.equal(r.status, 200);
      assert.ok(readFileSync(f).equals(Buffer.from(MINE, 'utf8')), 'the typed bytes are on disk');
    } finally { await run.close(); }
  });
}
