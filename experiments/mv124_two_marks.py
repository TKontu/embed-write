"""MV-124: ``hedged`` and ``quantified`` read once by both local readers on the sections that the final scheme page may
show (packet R313/A605, item 3). The page shows only labels that both gave, and no stored reading of round 1's sentences
holds these two marks.

Caller: its own command line, run by the lane of MV-124, and ``service.scheme_inputs.final_freeze`` for the answers::

    python -m experiments.mv124_two_marks read --reader gemma --out OUT --model "$GQ_MODEL"

OUT holds ``candidates.jsonl``, the public rows that ``scheme_inputs --final candidates`` froze, and its record with their
hash. The wording is the present one. The prompt, parser, attempts, fallback, journal, model and lease checks are those of
MV-127 (``d132_definition_round``), run in a private copy whose stages and marks are ours; the module itself is not
changed, and it cannot be called as it is because it knows its own stages only. One reading, no second one, no repair.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from experiments import d132_definition_round as d132
from experiments import moves_reader_budget as budget

MARKS, STAGE = ('hedged', 'quantified'), 'two'
CANDIDATES, RECORD = 'candidates.jsonl', 'candidates.json'
CARD = dict(gemma='c2', qwen='c0')  # D-142: a reader is claimed on a named card and stays on it
SEED = 124016  # which of the two marks is asked first on a chunk, half of the chunks each way


def marks() -> dict[str, dict]:
    """The two marks, word for word as in v3."""
    return {m['name']: m for m in d132.seven_marks() if m['name'] in MARKS}


def build_jobs(stage: str, rows: list[dict], best: str | None = None) -> list[dict]:
    """Both marks on every chunk of round 1 that lies in one of the rows; ``units`` of a row: [unit, start, end] each."""
    units = [(k, *unit) for k, row in enumerate(rows) for unit in row['units']]
    turns = np.random.default_rng(SEED).permutation(np.arange(len(units)) % 2)
    return [dict(job_key=f'first:{unit}:{task}', stage='first', unit=unit, task=task, row=k, chunk=[a, b])
            for (k, unit, a, b), turn in zip(units, turns) for task in (MARKS[::-1] if turn else MARKS)]


def _reader():
    """MV-127's module as a private copy that knows our one stage. The module other rows import is not touched."""
    m = budget._private_module(d132)
    m.STAGE_FILE, m.MARK_TASKS, m.mark_texts, m.build_jobs = {STAGE: CANDIDATES}, MARKS, marks, build_jobs
    return m


def frozen_rows(out) -> list[dict]:
    """The candidate rows, refused if they are missing or differ from their record."""
    path, record = Path(out) / CANDIDATES, Path(out) / RECORD
    if not (path.is_file() and record.is_file()):
        raise SystemExit('refused: the candidate sections are not frozen here')
    if d132._sha(path.read_bytes()) != d132._load(record)['candidates_sha256']:
        raise SystemExit('refused: the candidate rows differ from their record')
    return d132.load_rows(path)


def read(out, reader: str, model: str, *, client=None, pause: float = 2.0) -> dict:
    """Every open request of one reader. Resumable, on its own card only."""
    frozen_rows(out)
    if model != f'{CARD.get(reader)}.{d132.READERS.get(reader)}':
        raise SystemExit(f'refused: {model!r} is not {reader} on its card; pass "$GQ_MODEL" of the lease')
    return _reader().read_stage(Path(out), STAGE, reader, model, {}, client=client, pause=pause)


def answers(out, rows: list[dict]) -> dict[str, dict[str, dict]]:
    """{mark: {reader: {(row, place in its section): 1, 0 or -1 for no answer}}}; a reading not finished is refused."""
    m, got = _reader(), {name: {who: {} for who in d132.READERS} for name in MARKS}
    for who in d132.READERS:
        for job, rec in m._read_jobs(Path(out), STAGE, who, rows):
            for i, label in zip(range(*job['chunk']), rec['labels'], strict=True):
                got[job['task']][who][job['row'], i] = {'yes': 1, 'no': 0}.get(label, -1)
    return got


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    s = p.add_subparsers(dest='cmd', required=True).add_parser('read')
    s.add_argument('--reader', required=True, choices=tuple(d132.READERS))
    s.add_argument('--out', required=True)
    s.add_argument('--model', required=True)
    a = p.parse_args(argv)
    print(json.dumps(read(a.out, a.reader, a.model)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
