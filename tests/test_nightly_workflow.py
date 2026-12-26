"""LP-16: the nightly job installs the pinned packages, on a Python the pins support, before the tests.

The workflow is read as steps, not as text: comments are dropped, so a commented-out step or a
command named in a comment satisfies nothing. The reader knows only the YAML this file uses (block
mappings and lists, plain or quoted scalars, ``run: |`` blocks) and raises on anything else; a YAML
package is not among the pins.
"""
import re
import unittest
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "nightly.yml"
MIN_PYTHON = (3, 12)  # numpy==2.5.5 in requirements.txt needs 3.12 or later
INSTALL = "python3 -m pip install -r requirements.txt"
UNIT_TESTS = "python3 -m unittest discover -s tests"
COMMANDS = [
    "npm ci && npm test",
    INSTALL,
    "npm ci && npm test",
    UNIT_TESTS,
    "python3 scripts/lint_no_aggregate.py",
    "python3 scripts/check_flags.py",
    "python3 scripts/check_results.py",
    "python3 -m analysis.signal_gates",
    "python3 -m experiments.nightly",
]
KEY = re.compile(r"([A-Za-z_][\w-]*):(?:\s+(.*))?$")


def _scalar(text):
    text = text.strip()
    if text[:1] in "\"'":
        end = text.find(text[0], 1)
        rest = text[end + 1:].strip()
        if end < 0 or (rest and not rest.startswith("#")):
            raise ValueError(f"cannot read scalar: {text!r}")
        return text[1:end]
    return re.split(r"\s+#", text, maxsplit=1)[0].strip()


def _parse(lines, i, indent):
    """The node whose lines start at ``indent``: (value, index of the first line after it)."""
    is_list = lines[i][1].startswith("- ")
    node = [] if is_list else {}
    while i < len(lines) and lines[i][0] == indent:
        text = lines[i][1]
        if text.startswith("- ") != is_list:
            raise ValueError(f"list and mapping mixed: {text!r}")
        if is_list:
            item = text[2:].lstrip()
            if not KEY.match(item):
                node.append(_scalar(item))
                i += 1
                continue
            inner = indent + len(text) - len(item)
            lines[i] = (inner, item)
            value, i = _parse(lines, i, inner)
            node.append(value)
            continue
        match = KEY.match(text)
        if not match or match[1] in node:
            raise ValueError(f"cannot read line: {text!r}")
        key, rest = match[1], (match[2] or "").strip()
        i += 1
        if rest in ("|", "|-"):
            block = []
            while i < len(lines) and lines[i][0] > indent:
                block.append(lines[i][1])
                i += 1
            node[key] = "\n".join(block)
        elif rest and not rest.startswith("#"):
            node[key] = _scalar(rest)
        elif i < len(lines) and lines[i][0] > indent:
            node[key], i = _parse(lines, i, lines[i][0])
        else:
            node[key] = None
    if i < len(lines) and lines[i][0] > indent:
        raise ValueError(f"unexpected indent: {lines[i][1]!r}")
    return node, i


def read_workflow(text):
    lines = [(len(raw) - len(raw.lstrip()), raw.strip()) for raw in text.splitlines()
             if raw.strip() and not raw.lstrip().startswith("#")]
    node, end = _parse(lines, 0, 0)
    if end != len(lines):
        raise ValueError(f"unread line: {lines[end][1]!r}")
    return node


def index_of_run(steps, command):
    """Index of the one step that runs exactly ``command``; -1 if none does."""
    found = [i for i, step in enumerate(steps) if step.get("run") == command]
    return found[0] if len(found) == 1 else -1


class NightlyWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.job = read_workflow(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["nightly"]
        self.steps = self.job["steps"]

    def test_pins_are_installed_before_the_unit_tests(self):
        install, tests = index_of_run(self.steps, INSTALL), index_of_run(self.steps, UNIT_TESTS)
        self.assertGreaterEqual(tests, 0, "no unit-test step")
        self.assertGreaterEqual(install, 0, "no step installs requirements.txt")
        self.assertLess(install, tests)

    def test_pins_are_installed_before_the_editor_tests(self):
        install = index_of_run(self.steps, INSTALL)
        editor = [
            i for i, step in enumerate(self.steps)
            if step.get("working-directory") == "editor"
            and step.get("run") == "npm ci && npm test"
        ]
        self.assertGreaterEqual(install, 0, "no step installs requirements.txt")
        self.assertEqual(len(editor), 1, "expected exactly one editor tests step")
        self.assertLess(install, editor[0])

    def test_python_is_one_the_pins_support_and_set_before_the_install(self):
        setups = [i for i, s in enumerate(self.steps)
                  if s.get("uses", "").startswith("actions/setup-python@")]
        self.assertEqual(len(setups), 1)
        version = self.steps[setups[0]]["with"]["python-version"]
        self.assertRegex(version, r"^\d+\.\d+$")
        self.assertGreaterEqual(tuple(map(int, version.split("."))), MIN_PYTHON)
        self.assertLess(setups[0], index_of_run(self.steps, INSTALL))

    def test_every_command_stands_in_order_and_none_may_fail_silently(self):
        self.assertEqual([s["run"] for s in self.steps if "run" in s], COMMANDS)
        for node in [self.job, *self.steps]:
            self.assertNotIn("continue-on-error", node)
            self.assertNotIn("if", node)


class ReaderTest(unittest.TestCase):
    def test_a_comment_is_not_a_step(self):
        text = ("jobs:\n  nightly:\n    steps:\n"
                f"      # - run: {INSTALL}\n"
                f"      - name: tests  # {INSTALL}\n        run: {UNIT_TESTS}\n")
        steps = read_workflow(text)["jobs"]["nightly"]["steps"]
        self.assertEqual(steps, [{"name": "tests", "run": UNIT_TESTS}])
        self.assertEqual(index_of_run(steps, INSTALL), -1)

    def test_a_softened_command_is_not_the_command(self):
        steps = read_workflow(f"steps:\n  - run: {INSTALL} || true\n")["steps"]
        self.assertEqual(index_of_run(steps, INSTALL), -1)

    def test_what_the_reader_does_not_know_is_an_error(self):
        for text in ("steps:\n  - run: a\n  run: b\n", "a: b\n    c: d\n", "a: 1\na: 2\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_workflow(text)


if __name__ == "__main__":
    unittest.main()
