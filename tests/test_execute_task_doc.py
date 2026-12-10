"""Pins the executor's wait-by-PID rule in .agent/commands/execute-task.md (LP-12)."""

import pathlib
import unittest

DOC = pathlib.Path(__file__).resolve().parents[1] / ".agent" / "commands" / "execute-task.md"


class ExecuteTaskWaitRuleTest(unittest.TestCase):
    def setUp(self):
        self.text = DOC.read_text(encoding="utf-8")

    def test_wait_by_pid_rule_present(self):
        anchor = "Update only records explicitly assigned to you."
        self.assertIn(anchor, self.text)
        after = self.text.split(anchor, 1)[1]
        para = after.strip().split("\n\n", 1)[0]
        for needle in ("$!", "wait PID", "kill -0 PID", "pgrep -f", "pkill -f", "exit status", "log"):
            self.assertIn(needle, para)
        self.assertLessEqual(len(para.splitlines()), 5)
        self.assertNotIn("—", para)


if __name__ == "__main__":
    unittest.main()
