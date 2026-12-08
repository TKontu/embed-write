// AP-10: refuse to test against a stale node_modules/docmodel copy.
// install-links=true (.npmrc) makes that directory a copy of ../docmodel, taken at the last
// install; when docmodel/ changes afterwards, fixture tests fail for that reason alone.
// Default: fail fast (a test run that rewrites node_modules hides the cause and races when two
// runs share a checkout). Repair on request: `npm run docmodel:sync` (this script with --sync).
import { readdirSync, readFileSync, existsSync, mkdirSync, copyFileSync, rmSync, statSync } from "node:fs";
import { join, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const COMPARED = ["package.json", "src"];
const MAX_NAMED = 5;

function listFiles(root) {
  const out = [];
  for (const top of COMPARED) {
    const p = join(root, top);
    if (!existsSync(p)) continue;
    if (statSync(p).isFile()) { out.push(top); continue; }
    const walk = (rel) => {
      for (const e of readdirSync(join(root, rel), { withFileTypes: true })) {
        const r = `${rel}/${e.name}`;
        if (e.isDirectory()) walk(r);
        else out.push(r);
      }
    };
    walk(top);
  }
  return out.sort();
}

// Pure comparison of source vs copy. Callers: this script's entry, test/docmodel-copy.test.js.
export function compareCopy(sourceDir, copyDir) {
  if (!existsSync(copyDir)) return { installed: false, differing: [] };
  const src = listFiles(sourceDir);
  const cp = new Set(listFiles(copyDir));
  const differing = [];
  for (const rel of src) {
    if (!cp.has(rel)) differing.push({ path: rel, why: "missing from copy" });
    else if (!readFileSync(join(sourceDir, rel)).equals(readFileSync(join(copyDir, rel))))
      differing.push({ path: rel, why: "changed" });
    cp.delete(rel);
  }
  for (const rel of cp) differing.push({ path: rel, why: "only in copy" });
  differing.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  return { installed: true, differing };
}

// Opt-in repair: make the copy's package.json and src/ equal the source's; nothing else is
// touched. Callers: this script's --sync entry (npm run docmodel:sync), the test.
export function syncCopy(sourceDir, copyDir) {
  for (const { path, why } of compareCopy(sourceDir, copyDir).differing) {
    const dst = join(copyDir, path);
    if (why === "only in copy") rmSync(dst);
    else { mkdirSync(dirname(dst), { recursive: true }); copyFileSync(join(sourceDir, path), dst); }
  }
}

function main(argv) {
  const here = dirname(fileURLToPath(import.meta.url));
  const args = argv.filter((a) => a !== "--sync");
  const sourceDir = resolve(args[0] ?? join(here, "..", "..", "docmodel"));
  const copyDir = resolve(args[1] ?? join(here, "..", "node_modules", "docmodel"));
  const r = compareCopy(sourceDir, copyDir);
  if (!r.installed) {
    process.stderr.write(`docmodel is not installed in editor/node_modules (${copyDir}).\nRepair: npm ci\n`);
    return 1;
  }
  if (argv.includes("--sync")) {
    syncCopy(sourceDir, copyDir);
    console.log(`docmodel copy refreshed from source (${r.differing.length} file(s)).`);
    return 0;
  }
  if (r.differing.length === 0) return 0;
  const n = r.differing.length;
  const named = r.differing.slice(0, MAX_NAMED).map((d) => `  ${d.path} (${d.why})`).join("\n");
  process.stderr.write(
    `editor/node_modules/docmodel is stale: ${n} file(s) differ from ../docmodel:\n${named}\n` +
      (n > MAX_NAMED ? `  ... and ${n - MAX_NAMED} more\n` : "") +
      "Repair: npm run docmodel:sync\n",
  );
  return 1;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  process.exitCode = main(process.argv.slice(2));
}
