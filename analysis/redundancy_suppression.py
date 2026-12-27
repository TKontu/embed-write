"""RD-03 per-document redundancy suppression: the expert marks or unmarks a pair as intentional.

Append-only JSON Lines (UTF-8, one object per line):
- Mark (backward-compatible 3-key record):
  {"document": str, "first": str, "second": str}
  (or with explicit "action": "mark").
- Unmark:
  {"document": str, "first": str, "second": str, "action": "unmark"}.

A mark or unmark applies to one document only and matches the pair regardless of order;
duplicate marks and unmarks are idempotent on replay.

Scale: reading is streamed line by line; memory O(marks for one document).
Residual: single writer only; no file locking.
"""

import json
import os
import stat
from typing import Iterable

from analysis.redundancy import RedundantPair

_FIELDS = ('document', 'first', 'second')
_VALID_ACTIONS = ('mark', 'unmark')


def _validate(document, first, second):
    for name, value in zip(_FIELDS, (document, first, second)):
        if not isinstance(value, str) or not value:
            raise ValueError(f'{name} must be a non-empty str')
    if first == second:
        raise ValueError('first and second must differ')


def _refuse_symlink_or_non_regular(path):
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise OSError(f'refusing symlink or non-regular file: {path}')


class SuppressionStore:
    def __init__(self, path):
        self.path = path

    def _append_record(self, record):
        _refuse_symlink_or_non_regular(self.path)
        line = json.dumps(record, ensure_ascii=False) + '\n'
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, 'O_NOFOLLOW', 0)
        fd = os.open(self.path, flags, 0o600)
        try:
            os.fchmod(fd, 0o600)
        except Exception:
            os.close(fd)
            raise
        with os.fdopen(fd, 'a', encoding='utf-8') as fh:
            fh.write(line)
            fh.flush()

    def mark(self, document, first, second):
        """Validate, then append one full line and flush. Nothing is written on ValueError."""
        _validate(document, first, second)
        self._append_record({'document': document, 'first': first, 'second': second})

    def unmark(self, document, first, second):
        """Validate, then append one unmark line and flush. Nothing is written on ValueError."""
        _validate(document, first, second)
        self._append_record({
            'document': document,
            'first': first,
            'second': second,
            'action': 'unmark',
        })

    def suppressed(self, document):
        """Return the document's marked pairs as a frozenset of unordered frozenset pairs."""
        _validate(document, 'a', 'b')
        _refuse_symlink_or_non_regular(self.path)
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
        try:
            fd = os.open(self.path, flags)
        except FileNotFoundError:
            return frozenset()
        pairs = set()
        with os.fdopen(fd, 'r', encoding='utf-8') as fh:
            for lineno, line in enumerate(fh, start=1):
                try:
                    if not line.endswith('\n'):
                        raise ValueError('truncated (no newline)')
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError('not a JSON object')
                    _validate(*(record.get(k) for k in _FIELDS))
                    if 'action' in record:
                        action = record['action']
                        if not isinstance(action, str) or action not in _VALID_ACTIONS:
                            raise ValueError("action must be 'mark' or 'unmark'")
                    else:
                        action = 'mark'
                except ValueError as exc:
                    raise ValueError(
                        f'{self.path}: line {lineno}: malformed record: {exc}') from None
                if record['document'] == document:
                    pair = frozenset((record['first'], record['second']))
                    if action == 'unmark':
                        pairs.discard(pair)
                    else:
                        pairs.add(pair)
        return frozenset(pairs)


def filter_suppressed(pairs: Iterable[RedundantPair],
                      suppressed: frozenset) -> tuple[RedundantPair, ...]:
    """Drop pairs whose unordered {first, second} was marked; preserve input order."""
    return tuple(p for p in pairs if frozenset((p.first, p.second)) not in suppressed)
