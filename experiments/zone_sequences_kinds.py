"""SQ-02: zone order within one kind of document (D-048, pending; no provider call, no network).

Caller: its own command line; unwired by design (the planner reads its result; no row wires it)::

    OMP_NUM_THREADS=2 python -m experiments.zone_sequences_kinds --sequences SEQ --out OUT

``SEQ`` is MV-16's private hand-off ``sequences.jsonl`` (its sha256 is checked); ``OUT`` must not exist. Criteria
are frozen in row SQ-02 of ``docs/todo-09-corpus.md``. A kind is the hand-off's ``area``; the kinds read and their
counts are re-derived and the run stops on a difference. Models, metric and gains are SQ-01's, through the
functions of ``experiments.zone_sequences``, fitted per held-out document on the other documents of the same kind.
Every generator is created afresh from the seed for each kind and reader; each simulated data set of the power
step draws from ``[SEED, kind, reader, index]`` so no figure depends on processing order. Power is computed and
stored before the reading is formed. Zones are LLM-built; every figure is machine-computed; no expert judgment.
Standard library and numpy only; 40 lines, read whole.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from experiments import zone_sequences as zs

LEVEL = 98.33  # the row's figure: percentiles 0.835 and 99.165
CI_KEY = zs.ci_key(LEVEL)
SIMS, SIM_DRAWS, SIM_PERMS = 200, 500, 100
MIN_DOCS, MIN_SECTIONS = 5, 7
EXPECTED = {'engineering': (16, 8, 136), 'social-science': (11, 7, 59), 'computing': (7, 5, 41)}
EXPECTED_OTHER = (6, 5)
LABEL = 'on WEAK LLM-built zones (Kz 0.515), one draw, 3 of 7 kinds read'
LIMIT = ('percentile intervals over 5 to 8 documents are narrower than their nominal level, so a "regular" '
         'reading is easier to reach than 98.33 % says')


def kind_sections(sections, kind):
    return [s for s in sections if s.get('area') == kind]


def kind_counts(sections) -> dict:
    out = {}
    for k in sorted({s.get('area') for s in sections}, key=str):
        ks = kind_sections(sections, k)
        out[k] = {'sections': len(ks), 'documents': len({s['doc_key'] for s in ks}),
                  'zoned_paragraphs': {r: sum(len(s[r]['zones']) for s in ks) for r in zs.READERS}}
    return out


def kinds_read(counts) -> list:
    return sorted(k for k, c in counts.items() if c['documents'] >= MIN_DOCS and c['sections'] >= MIN_SECTIONS)


def check_counts(counts):
    read = kinds_read(counts)
    if read != sorted(EXPECTED):
        raise SystemExit('refusing: the kinds read differ from the frozen ones')
    for k, (sec, docs, par) in EXPECTED.items():
        c = counts[k]
        if (c['sections'], c['documents']) != (sec, docs) or set(c['zoned_paragraphs'].values()) != {par}:
            raise SystemExit(f'refusing: counts of a read kind differ from the frozen ones')
    rest = [c for k, c in counts.items() if k not in EXPECTED]
    if (sum(c['sections'] for c in rest), sum(c['documents'] for c in rest)) != EXPECTED_OTHER:
        raise SystemExit('refusing: counts of the kinds not read differ from the frozen ones')


def _seed(*parts):
    """A fixed integer seed from the base seed and labels (sha256, so no dependence on hash randomisation)."""
    return int(hashlib.sha256(json.dumps([zs.SEED, *parts]).encode()).hexdigest()[:16], 16)


def simulate(kind_secs, reader, model, rng):
    """Same documents and section lengths; zones drawn from the first-order model with its start state."""
    out = []
    for s in kind_secs:
        prev, z = 0, []
        for _ in range(len(s[reader]['zones'])):
            i = int(rng.choice(len(zs.ZONES), p=model[prev]))
            z.append(zs.ZONES[i])
            prev = i + 1
        out.append({'doc_key': s['doc_key'], reader: {'zones': z}})
    return out


def _killed(fig, key=CI_KEY) -> list:
    return [g for g in ('gain_a', 'gain_b') if zs.includes_zero(fig[g][key])]


def power(kind_secs, reader, sims=SIMS, draws=SIM_DRAWS, perms=SIM_PERMS) -> float:
    """Share of simulated data sets with no kill for this one reader at the deciding level."""
    model = zs.fit_transition([s[reader]['zones'] for s in kind_secs])
    kind = kind_secs[0].get('area')
    ok = 0
    for i in range(sims):
        rng = np.random.default_rng(_seed(kind, reader, i, 'zones'))
        sim = simulate(kind_secs, reader, model, rng)
        sd = _seed(kind, reader, i, 'procedure')
        fig = zs.figures(zs._doc_sums(sim, reader, reader, perms=perms, seed=sd), draws=draws, seed=sd,
                         levels=(LEVEL,))
        ok += not _killed(fig)
    return ok / sims


def reading(kind, per_reader, pw) -> dict:
    killed = {r: _killed(per_reader[r]) for r in per_reader}
    below = {r: [g for g in ('gain_a', 'gain_b') if per_reader[r][g][CI_KEY][1] < 0] for r in per_reader}
    kill, amb = any(killed.values()), any(below.values())
    if kill:
        label = (f'no zone order shown within {kind}' if all(v >= 0.5 for v in pw.values())
                 else f'cannot tell at this size within {kind}')
    else:
        label = (f'ambiguous within {kind}: an interval lies wholly under 0 (returns to the planner)' if amb
                 else f'zone order is regular within {kind}')
    return {'kill': kill, 'ambiguous_below_zero': amb and not kill, 'label': label, 'qualifier': LABEL,
            'limit': LIMIT, 'deciding_level': LEVEL, 'intervals_including_zero': killed,
            'intervals_below_zero': below, 'power': pw}


def beside(sections, kind, reader) -> dict:
    """Kind's own transition model minus SQ-01's (other 24 documents of every kind), same held-out paragraphs."""
    ks = kind_sections(sections, kind)
    own = other = 0.0
    n = 0
    for d in sorted({s['doc_key'] for s in ks}):
        held = [s for s in ks if s['doc_key'] == d]
        m_own = zs.fit_transition([s[reader]['zones'] for s in ks if s['doc_key'] != d])
        m_all = zs.fit_transition([s[reader]['zones'] for s in sections if s['doc_key'] != d])
        for s in held:
            z = s[reader]['zones']
            own += float(zs.score_transition(m_own, z).sum())
            other += float(zs.score_transition(m_all, z).sum())
            n += len(z)
    return {'paragraphs': n, 'own_kind_log2_per_paragraph': own / n, 'all_kinds_log2_per_paragraph': other / n,
            'own_minus_all': (own - other) / n}


def analyse_kind(sections, kind, sims=SIMS, sim_draws=SIM_DRAWS, sim_perms=SIM_PERMS) -> dict:
    ks = kind_sections(sections, kind)
    out = {'readers': {}, 'after_first': {}, 'power': {}, 'beside_own_minus_all_kinds': {}}
    for r in zs.READERS:  # power first: computed and stored before any reading is formed
        out['power'][r] = power(ks, r, sims, sim_draws, sim_perms)
    for r in zs.READERS:
        docs = zs._doc_sums(ks, r, r)
        out['readers'][r] = zs.figures(docs, levels=(LEVEL, 95.0))
        out['after_first'][r] = zs.figures(docs, after_first=True, levels=(LEVEL, 95.0))
        out['beside_own_minus_all_kinds'][r] = beside(sections, kind, r)
    out['reading'] = reading(kind, out['readers'], out['power'])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--sequences', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--expected-sha256', default=zs.EXPECTED_SHA256)
    args = ap.parse_args(argv)
    started = time.time()
    if args.out.exists():
        raise SystemExit('refusing: output folder exists')
    digest = zs.sha256(args.sequences)
    if digest != args.expected_sha256:
        raise SystemExit('refusing: sequences sha256 differs from the frozen value')
    lines = [json.loads(x) for x in args.sequences.read_text(encoding='utf-8').splitlines() if x.strip()]
    sections = [x for x in lines if 'header' not in x]
    counts = kind_counts(sections)
    check_counts(counts)
    zs._check(sections)
    kinds = {k: analyse_kind(sections, k) for k in sorted(EXPECTED)}
    rest = [c for k, c in counts.items() if k not in EXPECTED]
    results = {'row': 'SQ-02', 'counts': {
                   'read': {k: counts[k] for k in sorted(EXPECTED)},
                   'not_read': {'kinds': len(rest), 'sections': sum(c['sections'] for c in rest),
                                'documents': sum(c['documents'] for c in rest)}},
               'kinds': kinds, 'readings': {k: v['reading']['label'] for k, v in kinds.items()},
               'inputs_sha256': {'sequences.jsonl': digest},
               'seeds': {'base': zs.SEED, 'fresh_per_kind_and_reader': True,
                         'simulation': 'sha256 of [base, kind, reader, index, zones|procedure]'},
               'settings': {'permutations': zs.PERMS, 'resamples': zs.DRAWS, 'levels': [LEVEL, 95.0],
                            'deciding_level': LEVEL, 'power_sims': SIMS, 'power_resamples': SIM_DRAWS,
                            'power_permutations': SIM_PERMS, 'smoothing': zs.ALPHA, 'floors':
                            {'documents': MIN_DOCS, 'sections': MIN_SECTIONS}},
               'code_sha256': {'zone_sequences_kinds.py': zs.sha256(__file__),
                               'zone_sequences.py': zs.sha256(zs.__file__)},
               'seconds': round(time.time() - started, 2)}
    args.out.mkdir(parents=True)
    path = args.out / 'results.json'
    path.write_text(json.dumps(results, indent=1) + '\n', encoding='utf-8')
    (args.out / 'results.json.sha256').write_text(f'{zs.sha256(path)}  results.json\n', encoding='utf-8')
    print(json.dumps({'readings': results['readings'], 'results_sha256': zs.sha256(path)}))


if __name__ == '__main__':
    main()
