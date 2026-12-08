// AP-10: the pretest check that refuses a stale node_modules/docmodel copy.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { compareCopy, syncCopy } from "../scripts/check-docmodel-copy.js";

const SCRIPT = join(dirname(fileURLToPath(import.meta.url)), "..", "scripts", "check-docmodel-copy.js");

function tree(root, files) {
  for (const [rel, body] of Object.entries(files)) {
    mkdirSync(dirname(join(root, rel)), { recursive: true });
    writeFileSync(join(root, rel), body);
  }
}
function pair(srcFiles, copyFiles) {
  const base = mkdtempSync(join(tmpdir(), "ap10-"));
  const src = join(base, "src-pkg");
  const copy = join(base, "copy-pkg");
  tree(src, srcFiles);
  if (copyFiles) tree(copy, copyFiles);
  return { base, src, copy };
}
const BASE = { "package.json": "{}", "src/index.js": "a", "src/sub/b.js": "b" };

test("equal trees report nothing", () => {
  const { base, src, copy } = pair(BASE, BASE);
  assert.deepEqual(compareCopy(src, copy), { installed: true, differing: [] });
  rmSync(base, { recursive: true });
});

test("a changed file, a source-only file and a copy-only file are each named", () => {
  const { base, src, copy } = pair(
    { ...BASE, "src/new.js": "n" },
    { ...BASE, "src/index.js": "A", "src/old.js": "o" },
  );
  const r = compareCopy(src, copy);
  assert.equal(r.installed, true);
  assert.deepEqual(r.differing, [
    { path: "src/index.js", why: "changed" },
    { path: "src/new.js", why: "missing from copy" },
    { path: "src/old.js", why: "only in copy" },
  ]);
  rmSync(base, { recursive: true });
});

test("files outside src/ and package.json are ignored", () => {
  const { base, src, copy } = pair({ ...BASE, "test/x.js": "1" }, { ...BASE, "test/x.js": "2" });
  assert.deepEqual(compareCopy(src, copy).differing, []);
  rmSync(base, { recursive: true });
});

test("a missing copy is reported as not installed", () => {
  const { base, src, copy } = pair(BASE, null);
  assert.deepEqual(compareCopy(src, copy), { installed: false, differing: [] });
  rmSync(base, { recursive: true });
});

test("the command line exits non-zero with names, count and repair command; zero when equal", () => {
  const files = { ...BASE };
  for (let i = 0; i < 7; i++) files[`src/f${i}.js`] = "x";
  const { base, src, copy } = pair(files, BASE);
  const bad = spawnSync(process.execPath, [SCRIPT, src, copy], { encoding: "utf8" });
  assert.equal(bad.status, 1);
  assert.match(bad.stderr, /stale/);
  assert.match(bad.stderr, /7 file/);
  assert.match(bad.stderr, /src\/f0\.js/);
  assert.doesNotMatch(bad.stderr, /src\/f5\.js/); // at most five named
  assert.match(bad.stderr, /npm run docmodel:sync/);
  syncCopy(src, copy);
  const ok = spawnSync(process.execPath, [SCRIPT, src, copy], { encoding: "utf8" });
  assert.equal(ok.status, 0, ok.stderr);
  rmSync(base, { recursive: true });
});

test("the command line reports a missing copy with npm ci", () => {
  const { base, src, copy } = pair(BASE, null);
  const r = spawnSync(process.execPath, [SCRIPT, src, copy], { encoding: "utf8" });
  assert.equal(r.status, 1);
  assert.match(r.stderr, /not installed/);
  assert.match(r.stderr, /npm ci/);
  assert.doesNotMatch(r.stderr, /stale/);
  rmSync(base, { recursive: true });
});

test("sync makes the trees equal and touches nothing outside src/ and package.json of the copy", () => {
  const { base, src, copy } = pair(
    { ...BASE, "src/new.js": "n" },
    { ...BASE, "src/index.js": "A", "src/old.js": "o", "node_modules/dep/i.js": "keep", "README.md": "r" },
  );
  writeFileSync(join(base, "sibling.txt"), "s");
  syncCopy(src, copy);
  assert.deepEqual(compareCopy(src, copy).differing, []);
  assert.equal(readFileSync(join(copy, "node_modules/dep/i.js"), "utf8"), "keep");
  assert.equal(readFileSync(join(copy, "README.md"), "utf8"), "r");
  assert.equal(readFileSync(join(base, "sibling.txt"), "utf8"), "s");
  assert.equal(readFileSync(join(src, "src/index.js"), "utf8"), "a");
  assert.equal(existsSync(join(src, "src/old.js")), false);
  rmSync(base, { recursive: true });
});
