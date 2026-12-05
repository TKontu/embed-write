"""AD-07: draft status stays "draft" until an explicit expert ReviewAction (I5). Synthetic text."""

import dataclasses
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from service.draft_assembly import assemble_draft
from service.draft_status import DRAFT, REVIEWED, ReviewAction, mark_reviewed

REPO = Path(__file__).resolve().parent.parent
ALLOWED = Path("service") / "draft_status.py"
_EXCLUDE = {"tests", ".venv", ".git", "node_modules", "__pycache__"}
_PATTERNS = (
    re.compile(r"""status\s*=\s*["']reviewed["']"""),
    re.compile(r"""status\s*=\s*(?:[\w.]+\.)?REVIEWED\b"""),
)


def find_reviewed_assignments(root: Path) -> list[str]:
    """Return relative paths of *.py files under top-level package dirs assigning status reviewed."""
    # Git errors propagate: an unavailable inventory must not silently disable I5.
    inventory = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        check=True, capture_output=True,
    ).stdout
    hits = []
    for name in sorted(set(inventory.split(b"\0")) - {b""}):
        rel = Path(os.fsdecode(name))
        if len(rel.parts) < 2 or rel.parts[0].startswith("."):
            continue
        if rel.suffix != ".py" or any(part in _EXCLUDE for part in rel.parts):
            continue
        path = root / rel
        if not path.exists():  # Tracked files can be deleted in the working tree.
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if any(p.search(text) for p in _PATTERNS):
            hits.append(str(rel))
    return hits


def _draft():
    return assemble_draft([("Findings", [("claim", "Synthetic block text.")])])


class DraftStatusTest(unittest.TestCase):
    def test_assembled_draft_is_draft(self):
        self.assertEqual(_draft().status, DRAFT)
        self.assertEqual(DRAFT, "draft")
        self.assertEqual(REVIEWED, "reviewed")

    def test_mark_reviewed_with_confirmed_action(self):
        draft = _draft()
        out = mark_reviewed(draft, ReviewAction(user_id="expert-1", confirmed=True))
        self.assertEqual(out.status, REVIEWED)
        self.assertEqual(draft.status, DRAFT)
        self.assertEqual(out.markdown, draft.markdown)
        self.assertEqual(out.blocks, draft.blocks)

    def test_review_action_is_frozen(self):
        action = ReviewAction(user_id="u", confirmed=True)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            action.confirmed = False

    def test_invalid_actions_raise(self):
        draft = _draft()
        for bad in (None, "u", {"user_id": "u", "confirmed": True}):
            with self.assertRaises(TypeError):
                mark_reviewed(draft, bad)
        for action in (
            ReviewAction(user_id="u", confirmed=False),
            ReviewAction(user_id="", confirmed=True),
            ReviewAction(user_id="   ", confirmed=True),
            ReviewAction(user_id="u", confirmed=1),
        ):
            with self.assertRaises(ValueError):
                mark_reviewed(draft, action)
        self.assertEqual(draft.status, DRAFT)

    def test_remarking_reviewed_raises(self):
        out = mark_reviewed(_draft(), ReviewAction(user_id="u", confirmed=True))
        with self.assertRaises(ValueError):
            mark_reviewed(out, ReviewAction(user_id="u", confirmed=True))


class StaticGuardTest(unittest.TestCase):
    def test_only_draft_status_assigns_reviewed(self):
        self.assertEqual(find_reviewed_assignments(REPO), [str(ALLOWED)])

    def test_scanner_skips_ignored_but_guards_tracked_and_untracked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / ".gitignore").write_text("private-output/\n")
            for name in ("private-output/copy.py", "service/tracked.py", "service/new.py"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('status="reviewed"\n')
            subprocess.run(["git", "-C", str(root), "add", "service/tracked.py"], check=True)
            self.assertEqual(
                find_reviewed_assignments(root),
                ["service/new.py", "service/tracked.py"],
            )

    def test_scanner_fails_outside_git_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(subprocess.CalledProcessError):
                find_reviewed_assignments(Path(tmp))

    def test_scanner_detects_planted_assignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            for d in ("service", "editlog", "tests", ".venv"):
                (root / d).mkdir()
            (root / "service" / "ok.py").write_text('status = "draft"\n')
            (root / "editlog" / "bad.py").write_text('x = f(status="reviewed")\n')
            (root / "service" / "bad2.py").write_text("d = replace(d, status=draft_status.REVIEWED)\n")
            (root / "tests" / "t.py").write_text('status="reviewed"\n')
            (root / ".venv" / "v.py").write_text('status="reviewed"\n')
            self.assertEqual(
                find_reviewed_assignments(root),
                [str(Path("editlog/bad.py")), str(Path("service/bad2.py"))],
            )


if __name__ == "__main__":
    unittest.main()
