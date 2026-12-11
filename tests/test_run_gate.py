"""LP-13: scripts/run_gate.py runs the gate one test file per child process.

Each case builds a small invented test tree in a temporary directory and runs the
runner through its own command-line entry point with --root pointing at that tree.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

RUNNER = Path(__file__).resolve().parent.parent / "scripts" / "run_gate.py"

PASS2 = """
import unittest
class T(unittest.TestCase):
    def test_a(self): pass
    def test_b(self): pass
"""
SKIP1 = """
import unittest
class T(unittest.TestCase):
    def test_a(self): pass
    @unittest.skip("x")
    def test_s(self): pass
"""


def run_gate(root, *args, env=None):
    full_env = dict(os.environ)
    full_env.update(env or {})
    proc = subprocess.run(
        [sys.executable, str(RUNNER), "--root", str(root), *args],
        capture_output=True, text=True, timeout=120, env=full_env,
    )
    return proc


def final_line(proc):
    for line in reversed(proc.stdout.splitlines()):
        if re.match(r"^Ran \d+ tests in [0-9.]+ s, skipped=\d+: ", line):
            return line
    raise AssertionError("no final line in:\n" + proc.stdout + proc.stderr)


class RunGateTest(unittest.TestCase):
    def tree(self, files):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tests = Path(tmp.name) / "tests"
        tests.mkdir()
        for name, body in files.items():
            (tests / name).write_text(textwrap.dedent(body))
        return Path(tmp.name)

    def test_totals_are_sum_over_files_and_skips_counted(self):
        root = self.tree({"test_a.py": PASS2, "test_b.py": SKIP1,
                          "test_empty.py": "x = 1\n", "helper.py": PASS2})
        proc = run_gate(root, "--jobs", "2")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        line = final_line(proc)
        self.assertRegex(line, r"^Ran 4 tests in [0-9.]+ s, skipped=1: OK$")

    def test_jobs_1_and_4_same_totals(self):
        files = {f"test_{i}.py": (PASS2 if i % 2 else SKIP1) for i in range(6)}
        root = self.tree(files)
        lines = []
        for jobs in ("1", "4"):
            proc = run_gate(root, "--jobs", jobs)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            lines.append(final_line(proc).split(" in ")[0] + final_line(proc).split(" s,")[1])
        self.assertEqual(lines[0], lines[1])
        self.assertIn("Ran 12 tests", lines[0])

    def assert_fails_naming(self, body, name, *args):
        root = self.tree({"test_ok.py": PASS2, name: body})
        proc = run_gate(root, *args)
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        line = final_line(proc)
        self.assertIn("FAILED", line)
        self.assertIn(name, line)
        return proc, line

    def test_failing_test(self):
        _, line = self.assert_fails_naming(
            "import unittest\nclass T(unittest.TestCase):\n    def test_f(self): self.fail('boom')\n",
            "test_fail.py")
        self.assertIn("failures=1", line)
        self.assertIn("Ran 3 tests", line)

    def test_erroring_test(self):
        _, line = self.assert_fails_naming(
            "import unittest\nclass T(unittest.TestCase):\n    def test_e(self): raise RuntimeError('x')\n",
            "test_err.py")
        self.assertIn("errors=1", line)

    def test_import_failure(self):
        proc, _ = self.assert_fails_naming("import no_such_module_lp13\n", "test_imp.py")
        self.assertIn("no_such_module_lp13", proc.stdout)

    def test_child_exits_without_result(self):
        self.assert_fails_naming(
            "import os, unittest\nclass T(unittest.TestCase):\n    def test_x(self): os._exit(0)\n",
            "test_exit.py")

    def test_child_killed(self):
        self.assert_fails_naming(
            "import os, signal, unittest\nclass T(unittest.TestCase):\n"
            "    def test_k(self): os.kill(os.getpid(), signal.SIGKILL)\n",
            "test_kill.py")

    def test_timeout(self):
        proc, _ = self.assert_fails_naming(
            "import time, unittest\nclass T(unittest.TestCase):\n    def test_s(self): time.sleep(60)\n",
            "test_slow.py", "--timeout", "2")
        self.assertIn("timed out", proc.stdout)

    def test_children_do_not_share_tmpdir(self):
        out = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(out, ignore_errors=True))
        body = ("import os, tempfile, unittest\nclass T(unittest.TestCase):\n"
                "    def test_t(self):\n"
                "        p = os.path.join(os.environ['LP13_OUT'], os.path.basename(__file__))\n"
                "        open(p, 'w').write(tempfile.gettempdir())\n")
        root = self.tree({f"test_t{i}.py": body for i in range(4)})
        proc = run_gate(root, "--jobs", "4", env={"LP13_OUT": out})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        dirs = [Path(out, f).read_text() for f in sorted(os.listdir(out))]
        self.assertEqual(len(dirs), 4)
        self.assertEqual(len(set(dirs)), 4)
        self.assertNotIn(tempfile.gettempdir(), dirs)

    def test_list_and_only(self):
        root = self.tree({"test_a.py": PASS2, "test_b.py": PASS2, "other.py": ""})
        proc = run_gate(root, "--list")
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout.split(), ["tests/test_a.py", "tests/test_b.py"])
        proc = run_gate(root, "--only", "test_b*")
        self.assertRegex(final_line(proc), r"^Ran 2 tests")


if __name__ == "__main__":
    unittest.main()
