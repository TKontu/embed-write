"""LP-13: scripts/run_gate.py runs the gate one test file per child process.

Each case builds a small invented test tree in a temporary directory and runs the
runner through its own command-line entry point with --root pointing at that tree.
"""
import contextlib
import importlib.util
import io
import json
import os
import signal
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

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


    # R1: nothing selected is not a pass.
    def test_empty_tests_dir_fails_clearly(self):
        root = self.tree({})
        proc = run_gate(root)
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("no test files", (proc.stdout + proc.stderr).lower())
        self.assertNotIn(": OK", proc.stdout)

    def test_only_matching_nothing_fails_clearly(self):
        root = self.tree({"test_a.py": PASS2})
        proc = run_gate(root, "--only", "test_nomatch*")
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("no test files", (proc.stdout + proc.stderr).lower())
        self.assertNotIn(": OK", proc.stdout)

    def test_list_with_nothing_selected_unchanged(self):
        root = self.tree({"test_a.py": PASS2})
        proc = run_gate(root, "--list", "--only", "test_nomatch*")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "")

    # R2: a root without tests/ is a one-line error, no traceback.
    def test_root_without_tests_dir(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        proc = run_gate(tmp.name)
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("Traceback", proc.stdout + proc.stderr)
        err = proc.stderr.strip()
        self.assertEqual(len(err.splitlines()), 1, err)
        self.assertIn("tests", err)

    # R3: the child ending at the timeout edge (killpg finds no group) is still a timeout.
    def test_timeout_killpg_process_lookup_error(self):
        spec = importlib.util.spec_from_file_location("run_gate_lp14", RUNNER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        root = self.tree({"test_ok.py": PASS2, "test_slow.py":
                          "import time, unittest\nclass T(unittest.TestCase):\n"
                          "    def test_s(self): time.sleep(60)\n"})
        real = os.killpg

        def edge(pgid, sig):
            real(pgid, signal.SIGKILL)
            raise ProcessLookupError(3, "No such process")

        out = io.StringIO()
        with mock.patch.object(mod.os, "killpg", side_effect=edge), \
                contextlib.redirect_stdout(out):
            code = mod.main(["--root", str(root), "--timeout", "2", "--jobs", "2"])
        text = out.getvalue()
        self.assertEqual(code, 1, text)
        self.assertIn("test_slow.py: timed out", text)
        self.assertRegex(text, r"(?m)^Ran 2 tests in [0-9.]+ s, skipped=0: FAILED .*test_slow\.py")
        self.assertIn("Slowest files:", text)

    # R4: a non-zero exit after a passing result is a failure naming the file.
    def test_nonzero_exit_after_passing_result(self):
        proc, _ = self.assert_fails_naming(
            "import atexit, os, unittest\natexit.register(lambda: os._exit(3))\n"
            "class T(unittest.TestCase):\n    def test_p(self): pass\n",
            "test_atexit.py")
        self.assertIn("exit 3 with a passing result", proc.stdout)

    # LP-15: the children's math threads are the runner's choice, never the caller's.
    THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")

    def child_threads(self, caller, *args):
        root = self.tree({"test_env.py": (
            "import os, unittest\nclass T(unittest.TestCase):\n    def test_e(self):\n"
            f"        self.fail('SEEN ' + ' '.join(str(os.environ.get(v)) for v in {self.THREAD_VARS}))\n")})
        env = {k: v for k, v in os.environ.items() if k not in self.THREAD_VARS}
        if caller is not None:
            env.update(dict.fromkeys(self.THREAD_VARS, caller))
        proc = subprocess.run([sys.executable, str(RUNNER), "--root", str(root), *args],
                              capture_output=True, text=True, timeout=120, env=env)
        seen = re.search(r"AssertionError: SEEN (.*)", proc.stdout)
        self.assertIsNotNone(seen, proc.stdout + proc.stderr)
        return seen.group(1).split(), proc.stdout

    def test_child_threads_default_1_whatever_the_caller_holds(self):
        for caller in (None, "8"):
            with self.subTest(caller=caller):
                seen, out = self.child_threads(caller)
                self.assertEqual(seen, ["1", "1", "1"])
                self.assertRegex(out, r"(?ms)^Slowest files:.*^Child math threads: 1$")

    def test_child_threads_option(self):
        for caller in (None, "8"):
            with self.subTest(caller=caller):
                seen, out = self.child_threads(caller, "--child-threads", "3")
                self.assertEqual(seen, ["3", "3", "3"])
                self.assertRegex(out, r"(?ms)^Slowest files:.*^Child math threads: 3$")

    def test_child_threads_below_1_refused(self):
        proc = run_gate(self.tree({"test_a.py": PASS2}), "--child-threads", "0")
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertIn("--child-threads", proc.stderr)
        self.assertNotIn("unrecognized", proc.stderr)

    def test_default_time_limit_2700(self):
        spec = importlib.util.spec_from_file_location("run_gate_lp15", RUNNER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        limits = []

        def record(root, rel, timeout, *rest):
            limits.append(timeout)
            return {"file": rel, "run": 1, "skipped": 0, "failures": 0, "errors": 0,
                    "expected_failures": 0, "seconds": 0.0, "problem": None, "tail": ""}

        root = self.tree({"test_a.py": PASS2})
        with mock.patch.object(mod, "run_file", record), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(mod.main(["--root", str(root)]), 0)
        self.assertEqual(limits, [2700.0])


if __name__ == "__main__":
    unittest.main()
