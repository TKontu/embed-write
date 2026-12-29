// D-215 (under I9, D-200, D-212): opt-in --ui-host / --allow-lan-host for reviewserver LAN previews.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { request as httpRequest } from 'node:http';
import { spawn } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';
import { refusalReason, startServer } from '../demo/server.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const DEMO_DIR = resolve(REPO_DIR, 'examples', 'demo');
const SERVER_JS = resolve(REPO_DIR, 'editor', 'demo', 'server.js');
const LAN_HOST = 'embed-write-v1.review.lan.tuomovendelin.fi';
const LAN_HOST_2 = 'embed-write-alt.review.lan.tuomovendelin.fi';

/**
 * Send a raw HTTP request with explicit Host and optional Origin headers.
 * @param {{ port: number, method?: string, path?: string, hostHeader?: string, origin?: string, body?: string, headers?: Record<string, string> }} opts
 * @returns {Promise<{ status: number, headers: Record<string, string | string[] | undefined>, body: string }>}
 */
function rawHttp({ port, method = 'GET', path = '/api/samples', hostHeader, origin, body, headers = {} }) {
  return new Promise((resolveReq, rejectReq) => {
    /** @type {Record<string, string>} */
    const reqHeaders = { ...headers };
    if (hostHeader !== undefined) reqHeaders.host = hostHeader;
    if (origin !== undefined) reqHeaders.origin = origin;
    if (body !== undefined && reqHeaders['content-length'] === undefined) {
      reqHeaders['content-length'] = String(Buffer.byteLength(body, 'utf8'));
    }
    const req = httpRequest(
      { hostname: '127.0.0.1', port, method, path, headers: reqHeaders },
      (res) => {
        /** @type {Buffer[]} */
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          resolveReq({
            status: res.statusCode ?? 0,
            headers: res.headers,
            body: Buffer.concat(chunks).toString('utf8'),
          });
        });
      },
    );
    req.on('error', rejectReq);
    if (body !== undefined) req.write(body);
    req.end();
  });
}

/**
 * Run `node editor/demo/server.js ...args` expecting quick exit (e.g. CLI usage error).
 * @param {string[]} args
 * @returns {Promise<{ code: number | null, stdout: string, stderr: string }>}
 */
function runServerCli(args) {
  return new Promise((resolveCli, rejectCli) => {
    const child = spawn(process.execPath, [SERVER_JS, ...args], {
      cwd: REPO_DIR,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (d) => { stdout += d.toString('utf8'); });
    child.stderr.on('data', (d) => { stderr += d.toString('utf8'); });
    const timer = setTimeout(() => {
      child.kill('SIGKILL');
      rejectCli(new Error(`CLI did not exit in time: args=${JSON.stringify(args)}`));
    }, 10_000);
    child.on('error', (err) => { clearTimeout(timer); rejectCli(err); });
    child.on('close', (code) => {
      clearTimeout(timer);
      resolveCli({ code, stdout, stderr });
    });
  });
}

test('default loopback-only refusalReason behavior is unchanged (I9)', () => {
  assert.equal(refusalReason({ method: 'GET', headers: { host: '127.0.0.1:4173' } }, 4173), null);
  assert.equal(refusalReason({ method: 'GET', headers: { host: 'localhost:4173' } }, 4173), null);
  assert.equal(refusalReason({ method: 'GET', headers: { host: '[::1]:4173' } }, 4173), null);
  assert.equal(refusalReason({ method: 'GET', headers: { host: LAN_HOST } }, 4173), 'forbidden host');
  assert.equal(refusalReason({ method: 'GET', headers: { host: `${LAN_HOST}:4173` } }, 4173), 'forbidden host');
  assert.equal(
    refusalReason({ method: 'PUT', headers: { host: '127.0.0.1:4173', origin: `https://${LAN_HOST}` } }, 4173),
    'forbidden origin',
  );
  assert.equal(
    refusalReason({ method: 'PUT', headers: { host: '127.0.0.1:4173', origin: 'http://127.0.0.1:4173' } }, 4173),
    null,
  );
});

test('refusalReason with explicit allowLanHosts accepts exact Host/Origin and rejects others', () => {
  const allowed = [LAN_HOST];
  // Exact Host with and without :port
  assert.equal(refusalReason({ method: 'GET', headers: { host: LAN_HOST } }, 4173, allowed), null);
  assert.equal(refusalReason({ method: 'GET', headers: { host: LAN_HOST.toUpperCase() } }, 4173, allowed), null);
  assert.equal(refusalReason({ method: 'GET', headers: { host: `${LAN_HOST}:4173` } }, 4173, allowed), null);
  assert.equal(refusalReason({ method: 'GET', headers: { host: `${LAN_HOST}:443` } }, 4173, allowed), null);
  // Loopback still allowed
  assert.equal(refusalReason({ method: 'GET', headers: { host: '127.0.0.1:4173' } }, 4173, allowed), null);
  // State-changing Origin with https/http and optional :port
  for (const origin of [
    `https://${LAN_HOST}`,
    `http://${LAN_HOST}`,
    `https://${LAN_HOST}:443`,
    `http://${LAN_HOST}:4173`,
    `HTTPS://${LAN_HOST.toUpperCase()}`,
  ]) {
    assert.equal(
      refusalReason({ method: 'PUT', headers: { host: LAN_HOST, origin } }, 4173, allowed),
      null,
      `should allow origin=${origin}`,
    );
    assert.equal(
      refusalReason({ method: 'POST', headers: { host: LAN_HOST, origin } }, 4173, allowed),
      null,
      `should allow POST origin=${origin}`,
    );
  }
  // Arbitrary hosts, subdomains, suffix matches, and bad origins rejected
  for (const badHost of [
    'evil.example.com',
    `sub.${LAN_HOST}`,
    `${LAN_HOST}.evil.com`,
    `${LAN_HOST}:notaport`,
    `${LAN_HOST}:99999`,
    `${LAN_HOST}:0`,
  ]) {
    assert.equal(
      refusalReason({ method: 'GET', headers: { host: badHost } }, 4173, allowed),
      'forbidden host',
      `should reject host=${badHost}`,
    );
  }
  for (const badOrigin of [
    'https://evil.example.com',
    `https://sub.${LAN_HOST}`,
    `https://${LAN_HOST}.evil.com`,
    `https://${LAN_HOST}/extra`,
    `ftp://${LAN_HOST}`,
  ]) {
    assert.equal(
      refusalReason({ method: 'PUT', headers: { host: LAN_HOST, origin: badOrigin } }, 4173, allowed),
      'forbidden origin',
      `should reject origin=${badOrigin}`,
    );
  }
});

test('startServer refuses --ui-host 0.0.0.0 and arbitrary non-loopback host without allowLanHosts', async () => {
  await assert.rejects(
    startServer({ dir: DEMO_DIR, port: 0, uiHost: '0.0.0.0' }),
    (err) => err instanceof Error && err.code === 'INVALID_UI_HOST' && /allow-lan-host|D-215|I9/i.test(err.message),
  );
  await assert.rejects(
    startServer({ dir: DEMO_DIR, port: 0, host: '0.0.0.0' }),
    (err) => err instanceof Error && err.code === 'INVALID_UI_HOST',
  );
  await assert.rejects(
    startServer({ dir: DEMO_DIR, port: 0, uiHost: '192.168.0.94', allowLanHosts: [LAN_HOST] }),
    (err) => err instanceof Error && err.code === 'INVALID_UI_HOST',
  );
});

test('CLI exits with code 2 when --ui-host 0.0.0.0 is passed without --allow-lan-host', async () => {
  const res = await runServerCli(['--dir', DEMO_DIR, '--port', '0', '--ui-host', '0.0.0.0']);
  assert.equal(res.code, 2, `expected exit 2, got ${res.code}; stderr=${res.stderr}`);
  assert.match(res.stderr, /allow-lan-host|I9|D-215/i);
});

test('invalid --allow-lan-host values are refused by startServer and CLI', async () => {
  const invalidHosts = [
    '',
    '   ',
    `https://${LAN_HOST}`,
    `http://${LAN_HOST}`,
    '*.review.lan.tuomovendelin.fi',
    `${LAN_HOST}/path`,
    `${LAN_HOST}:4173`,
    `host with space`,
    ` ${LAN_HOST}`,
  ];
  for (const bad of invalidHosts) {
    await assert.rejects(
      startServer({ dir: DEMO_DIR, port: 0, uiHost: '0.0.0.0', allowLanHosts: [bad] }),
      (err) => err instanceof Error && err.code === 'INVALID_LAN_HOST',
      `startServer should reject allowLanHost=${JSON.stringify(bad)}`,
    );
  }
  const cliBad = await runServerCli([
    '--dir', DEMO_DIR, '--port', '0', '--ui-host', '0.0.0.0', '--allow-lan-host', `https://${LAN_HOST}`,
  ]);
  assert.equal(cliBad.code, 2, `expected exit 2, got ${cliBad.code}; stderr=${cliBad.stderr}`);
  assert.match(cliBad.stderr, /allow-lan-host|bare hostname|scheme/i);
});

test('default startServer rejects non-loopback Host and Origin with 403', async () => {
  const run = await startServer({ dir: DEMO_DIR, port: 0 });
  try {
    const ok = await rawHttp({ port: run.port, hostHeader: `127.0.0.1:${run.port}` });
    assert.equal(ok.status, 200);

    const badHost = await rawHttp({ port: run.port, hostHeader: LAN_HOST });
    assert.equal(badHost.status, 403);

    const badOrigin = await rawHttp({
      port: run.port,
      method: 'PUT',
      path: '/api/settings',
      hostHeader: `127.0.0.1:${run.port}`,
      origin: `https://${LAN_HOST}`,
      body: '{}',
      headers: { 'content-type': 'application/json' },
    });
    assert.equal(badOrigin.status, 403);
  } finally {
    await run.close();
  }
});

test('startServer with uiHost 0.0.0.0 and allowLanHosts accepts exact Host/Origin on GET/PUT/POST and rejects others', async () => {
  const tmp = await mkdtemp(join(tmpdir(), 'demo-lan-host-'));
  const docPath = join(tmp, 'sample.md');
  const settingsPath = join(tmp, 'settings.json');
  await writeFile(docPath, '# Synthetic Doc\n\nInitial paragraph.\n', 'utf8');

  const run = await startServer({
    dir: tmp,
    port: 0,
    uiHost: '0.0.0.0',
    allowLanHosts: [LAN_HOST, LAN_HOST_2],
    settingsFile: settingsPath,
  });
  try {
    assert.equal(run.host, '0.0.0.0');
    assert.deepEqual(run.allowLanHosts, [LAN_HOST, LAN_HOST_2]);

    // Loopback health/API still works
    const loopbackGet = await rawHttp({ port: run.port, hostHeader: `127.0.0.1:${run.port}` });
    assert.equal(loopbackGet.status, 200);

    // Both configured LAN hosts accepted (bare and with :port)
    for (const h of [LAN_HOST, `${LAN_HOST}:${run.port}`, LAN_HOST_2, `${LAN_HOST_2}:443`]) {
      const res = await rawHttp({ port: run.port, hostHeader: h });
      assert.equal(res.status, 200, `GET with Host ${h} should succeed`);
    }

    // State-changing PUT with https:// and http:// Origin succeeds
    const getSample = await rawHttp({ port: run.port, path: '/api/sample/sample.md', hostHeader: LAN_HOST });
    assert.equal(getSample.status, 200);
    const etag = /** @type {string} */ (getSample.headers.etag);
    const putHttps = await rawHttp({
      port: run.port,
      method: 'PUT',
      path: '/api/sample/sample.md',
      hostHeader: LAN_HOST,
      origin: `https://${LAN_HOST}`,
      body: '# Synthetic Doc\n\nUpdated via HTTPS proxy.\n',
      headers: { 'content-type': 'text/markdown; charset=utf-8', 'if-match': etag },
    });
    assert.equal(putHttps.status, 200, `PUT with https Origin should succeed: ${putHttps.body}`);

    const etag2 = /** @type {string} */ (putHttps.headers.etag);
    const putHttpPort = await rawHttp({
      port: run.port,
      method: 'PUT',
      path: '/api/sample/sample.md',
      hostHeader: `${LAN_HOST_2}:${run.port}`,
      origin: `http://${LAN_HOST_2}:${run.port}`,
      body: '# Synthetic Doc\n\nUpdated via second LAN host.\n',
      headers: { 'content-type': 'text/markdown; charset=utf-8', 'if-match': etag2 },
    });
    assert.equal(putHttpPort.status, 200, `PUT with second LAN host should succeed: ${putHttpPort.body}`);

    // POST with allowed Origin passes host/origin guard (not 403)
    const postRes = await rawHttp({
      port: run.port,
      method: 'POST',
      path: '/api/analysis/batch',
      hostHeader: LAN_HOST,
      origin: `https://${LAN_HOST}`,
      body: '[]',
      headers: { 'content-type': 'application/json' },
    });
    assert.notEqual(postRes.status, 403, 'POST with allowed LAN Host/Origin must not be rejected with 403');

    // Arbitrary host and subdomain host/origin rejected with 403
    const evilGet = await rawHttp({ port: run.port, hostHeader: 'evil.example.com' });
    assert.equal(evilGet.status, 403);

    const subGet = await rawHttp({ port: run.port, hostHeader: `sub.${LAN_HOST}` });
    assert.equal(subGet.status, 403);

    const evilOriginPut = await rawHttp({
      port: run.port,
      method: 'PUT',
      path: '/api/sample/sample.md',
      hostHeader: LAN_HOST,
      origin: 'https://evil.example.com',
      body: 'nope',
      headers: { 'content-type': 'text/markdown; charset=utf-8' },
    });
    assert.equal(evilOriginPut.status, 403);

    const subOriginPut = await rawHttp({
      port: run.port,
      method: 'PUT',
      path: '/api/sample/sample.md',
      hostHeader: LAN_HOST,
      origin: `https://sub.${LAN_HOST}`,
      body: 'nope',
      headers: { 'content-type': 'text/markdown; charset=utf-8' },
    });
    assert.equal(subOriginPut.status, 403);
  } finally {
    await run.close();
    await rm(tmp, { recursive: true, force: true });
  }
});
