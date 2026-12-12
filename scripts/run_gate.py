#!/usr/bin/env python3
"""LP-13: run the configured gate one test file per child process, several at a time.

Runs the same tests as ``python -m unittest discover -s tests`` (top-level start
directory ``tests``, default pattern ``test*.py``): each file in its own child
interpreter (``sys.executable``, cwd the root, its own fresh ``TMPDIR``), which loads
it with ``unittest.defaultTestLoader.discover('tests', pattern=<basename>)`` and writes
a JSON result to a file the parent names. A child that crashes, times out or leaves no
parseable result is a failure, never silently zero. Each child's math threads are capped at
``--child-threads`` (default 1), whatever the caller's environment holds: D-081 sets those
variables to the lease's N, and N children with N threads each would take N times the lease.

The configured gate since D-073: ``.agent/config.toml`` ``[verification]`` and the
``test`` key of ``CLAUDE.md`` name it; the full run goes under ``gq run -c cpu:8``
(D-069). Standard library only.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
START_DIR = "tests"
PATTERN = "test*.py"
TAIL_LINES = 200

# Inline child driver: argv = [start_dir, basename, result_path].
CHILD = r"""
import json, sys, unittest
start, pattern, out = sys.argv[1:4]
suite = unittest.defaultTestLoader.discover(start, pattern=pattern)
r = unittest.TextTestRunner(stream=sys.stderr, verbosity=1).run(suite)
with open(out + ".part", "w") as f:
    json.dump({"run": r.testsRun, "skipped": len(r.skipped),
               "failures": len(r.failures) + len(r.unexpectedSuccesses),
               "errors": len(r.errors), "expected_failures": len(r.expectedFailures)}, f)
import os; os.replace(out + ".part", out)
"""


def discover_files(root: Path, only: str | None) -> list[str]:
    """Test files as `unittest discover -s tests` would load them, relative to root.

    Discover recurses only into packages (directories with __init__.py) whose
    names are valid identifiers; mirror that.
    """
    found: list[str] = []

    def walk(d: Path) -> None:
        for p in sorted(d.iterdir()):
            if p.is_file() and fnmatch.fnmatch(p.name, PATTERN) and p.name[:-3].isidentifier():
                found.append(p.relative_to(root).as_posix())
            elif p.is_dir() and (p / "__init__.py").is_file() and p.name.isidentifier():
                walk(p)

    walk(root / START_DIR)
    if only:
        found = [f for f in found if fnmatch.fnmatch(Path(f).name, only) or fnmatch.fnmatch(f, only)]
    return found


def run_file(root: Path, rel: str, timeout: float, child_threads: int = 1) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="run_gate_"))
    child_tmp = tmp / "tmp"
    child_tmp.mkdir()
    result_path = tmp / "result.json"
    log_path = tmp / "output.log"
    env = dict(os.environ, TMPDIR=str(child_tmp), TEMP=str(child_tmp), TMP=str(child_tmp),
               **dict.fromkeys(THREAD_VARS, str(child_threads)))
    rel_path = Path(rel)
    # Files in subpackages: discover from the start dir, pattern = basename, as discover does.
    start = START_DIR if rel_path.parent == Path(START_DIR) else str(rel_path.parent)
    rec = {"file": rel, "run": 0, "skipped": 0, "failures": 0, "errors": 0,
           "expected_failures": 0, "seconds": 0.0, "problem": None, "tail": ""}
    t0 = time.monotonic()
    try:
        with open(log_path, "wb") as log:
            proc = subprocess.Popen(
                [sys.executable, "-c", CHILD, start, rel_path.name, str(result_path)],
                cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass  # the child ended at the edge; still a timeout
                proc.wait()
                code = None
                rec["problem"] = f"timed out after {timeout:g} s"
        rec["seconds"] = time.monotonic() - t0
        if rec["problem"] is None:
            try:
                data = json.loads(result_path.read_text())
                for k in ("run", "skipped", "failures", "errors", "expected_failures"):
                    rec[k] = int(data[k])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                rec["problem"] = f"no parseable result (exit {code}): {type(exc).__name__}"
            else:
                if code != 0 and not (rec["failures"] or rec["errors"]):
                    rec["problem"] = f"exit {code} with a passing result"
        if rec["problem"] or rec["failures"] or rec["errors"]:
            with open(log_path, errors="replace") as f:
                rec["tail"] = "".join(deque(f, maxlen=TAIL_LINES))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=2700.0, help="per-file seconds")
    ap.add_argument("--child-threads", type=int, default=1, metavar="K",
                    help="math threads of each child process (default 1)")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent),
                    help="repository root holding the tests/ start directory")
    ap.add_argument("--only", help="glob on file name or path to restrict files")
    ap.add_argument("--list", action="store_true", help="print the files and exit")
    args = ap.parse_args(argv)
    if args.child_threads < 1:
        ap.error("--child-threads must be at least 1")
    root = Path(args.root).resolve()
    if not (root / START_DIR).is_dir():
        print(f"run_gate: no {START_DIR}/ directory under {root}", file=sys.stderr)
        return 2
    files = discover_files(root, args.only)
    if args.list:
        print("\n".join(files))
        return 0
    if not files:
        where = f"matching --only {args.only!r}" if args.only else f"in {root / START_DIR}"
        print(f"run_gate: no test files selected {where}; nothing ran", file=sys.stderr)
        return 1
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(lambda f: run_file(root, f, args.timeout, args.child_threads), files))
    wall = time.monotonic() - t0
    bad = []
    for r in results:
        if r["problem"] or r["failures"] or r["errors"]:
            bad.append(r)
            why = r["problem"] or f"failures={r['failures']} errors={r['errors']}"
            print(f"===== {r['file']}: {why} (last {TAIL_LINES} lines) =====")
            print(r["tail"].rstrip())
    tot = {k: sum(r[k] for r in results) for k in ("run", "skipped", "failures", "errors")}
    head = f"Ran {tot['run']} tests in {wall:.1f} s, skipped={tot['skipped']}"
    if bad:
        names = ", ".join(r["file"] for r in bad)
        print(f"{head}: FAILED (failures={tot['failures']}, errors={tot['errors']}, files=[{names}])")
    else:
        print(f"{head}: OK")
    print("Slowest files:")
    for r in sorted(results, key=lambda r: -r["seconds"])[:10]:
        print(f"  {r['seconds']:8.1f} s  {r['file']}")
    print(f"Child math threads: {args.child_threads}")
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"Files: {len(results)}; peak child RSS: {rss / 1024:.0f} MiB")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
