"""Run a frozen module with the card rule of 2026-12-14: only what may stand on card c0 can stop a run on c0.

    python -m experiments.card_rule {move_reports,open_codebook} <the module's own arguments>

MV-37's and MV-41's modules wait while a model "that names no card" is loaded, and count as a card only ``c`` and a
number. ``a2.mineru``, another project's model on another card, so stopped MV-37's first pass while c0 stood free
(D-103). The rule's home, ``zone_reader_local.card_of``, and both modules are pinned by freezes that are still in use
(MV-40's pins ``move_reports.py``, and MV-41 reads MV-40 only under it), so the files stay as they are and this command
puts the wider reading of a name in their place for one process. Nothing else changes: the lease, the wait for a leased
model on c0, for a model whose name gives no card and for the module's own model while it is neither ready nor gone,
the prompts, the journal and every check of a freeze. It prints one line that says so, before the module's own output.

Callers: the run lanes of MV-37 and MV-41, by command line.
"""
import re
import sys

from experiments import move_reports
from experiments import moves_targets as mt
from experiments import open_codebook

MODULES = dict(move_reports=move_reports, open_codebook=open_codebook)


def card_of(model):
    """The card an alias names (``c0.x`` -> ``c0``, ``a2.x`` -> ``a2``), or None where it names none. Only ``a`` and ``c``: in
    ``qwen3.8-27b`` the number is a version and no card."""
    m = re.match(r'([ac]\d+)\.', model) if isinstance(model, str) else None
    return m and m[1]


def readers(name):
    """The client modules whose ``card_of`` the frozen module asks before each request."""
    return [mt.LOCAL] if name == 'move_reports' else list(open_codebook._own.CLIENTS.values())


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in MODULES:
        raise SystemExit(f'usage: python -m experiments.card_rule {{{",".join(MODULES)}}} <its arguments>')
    for client in readers(argv[0]):
        client.card_of = card_of
    print(f'card rule of D-103: {argv[0]} waits only for what may stand on c0', file=sys.stderr)
    return MODULES[argv[0]].main(argv[1:])


if __name__ == '__main__':
    raise SystemExit(main())
