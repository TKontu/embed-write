"""DE-19: the demo's per-paragraph order sidecar ``<report>.order.json`` from stored zones; no new calls.

Caller: its own command line (the demo build step; ``editor/demo/order.js`` reads its output)::

    python -m experiments.demo_order REPORT.zones.json REPORT.order.json

Input (stored zones only; no provider call, no reader, no new label)::

    {"kind": "engineering", "report_sha256": "<sha256 of the report file; required, written out>", "sections": [[{"paragraph": 0, "zone": "frame"}, ...], ...]}

``paragraph`` is the index of the paragraph among the report's top-level paragraphs (the demo's numbering).
The rule is ZP-05's rank-backward step, reused unchanged: a paragraph is flagged when the step into it, from the
paragraph before it in its section, goes back in the forward order frame -> grounding -> method -> findings ->
reasoning -> verdict (``zone_flag.rank_backward`` on the section up to it; ``other`` is never ranked or bridged;
a section's first paragraph has no step in). ``against`` lists the zones earlier in the section that rank above
it (each checked with the same function), in forward order. Streams one report; zones are LLM-built.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
import sys

from experiments import zone_flag as zf
from experiments import zone_sequences as zs


def build(data: dict) -> dict:
    sha = data.get('report_sha256')
    if not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha):
        raise ValueError('report_sha256 (the sha256 of the report file) is required')  # DE-20 (2)
    out = []
    for sec in data['sections']:
        z = []
        for p in sec:
            if p['zone'] not in zs.ZONES:
                raise ValueError(f"unknown zone {p['zone']!r}")
            if not isinstance(p['paragraph'], int) or p['paragraph'] < 0:
                raise ValueError(f"bad paragraph {p['paragraph']!r}")
            z.append(zs.ZONES.index(p['zone']))
        for i, p in enumerate(sec):
            flagged = zf.rank_backward(z[:i + 1], i) > 0
            against = sorted({x for x in z[:i] if zf.rank_backward([x, z[i]], 1)}) if flagged else []
            out.append({'paragraph': p['paragraph'], 'zone': p['zone'], 'flagged': flagged,
                        'against': [zs.ZONES[x] for x in against]})
    return {'schema': 1, 'kind': data['kind'], 'report_sha256': sha, 'rule': 'ZP-05 rank-backward step (zone_flag.rank_backward)',
            'paragraphs': sorted(out, key=lambda p: p['paragraph'])}


def main(argv=None):
    src, dst = (argv if argv is not None else sys.argv[1:])
    data = json.loads(Path(src).read_text(encoding='utf-8'))
    Path(dst).write_text(json.dumps(build(data), indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
