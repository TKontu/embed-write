// IN-06: the --record option of the inspector bench: a missing or malformed name ends it before a browser is looked for.
// CHROME_BIN names no file, so no case here can start a browser.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const bench = fileURLToPath(new URL('../bench/inspector-browser.js', import.meta.url));
const run = (...args) => {
  const { status, stderr } = spawnSync(process.execPath, [bench, ...args], { encoding: 'utf8', env: { ...process.env, CHROME_BIN: '/nonexistent/chrome' } });
  return { status, stderr };
};

for (const [what, args] of [['no name', ['--record']], ['another option in its place', ['--record', '--trial']], ['an empty name', ['--record', '']],
  ['a path', ['--record', '../x']], ['an ending', ['--record', 'x.json']], ['a bad name in a trial', ['--trial', '--record', 'a_b']]]) {
  test(`--record with ${what} is an error before a browser is looked for`, () => {
    const { status, stderr } = run(...args);
    assert.equal(status, 1);
    assert.match(stderr, /--record needs a name of letters, digits and -/);
  });
}

test('a good name, and no --record, go on to look for the browser', () => {
  for (const args of [['--trial', '--record', 'IN-06-inspector-fit-browser'], ['--trial']]) {
    const { status, stderr } = run(...args);
    assert.equal(status, 1);
    assert.match(stderr, /no Chromium found/);
  }
});
