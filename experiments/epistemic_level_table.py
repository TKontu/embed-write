"""The level table of EP-06: how many marked sentences each candidate level of "the direction agrees" removes, per detector
and marker family (stream audit 3, finding 3; D-029). LLM-built numbers; no expert judgment; nothing here is decided.

Caller, its own command line (experiment code, no flag; unwired by design, row EP-06)::

    python -m experiments.epistemic_level_table freeze --root ROOT --out OUT   (writes OUT/freeze.json; refuses if one is there)
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m experiments.epistemic_level_table run --root ROOT --out OUT

The candidate levels ``CANDIDATES`` are fixed by the planner and written into the freeze before any share is computed:
no level (marker alone), and a score at or above the 25th percentile, the median or the 75th percentile of the marker-free
reference sentences of the same document (reference as in EP-33: marker-free, without a past auxiliary or a negation). A
marked sentence in a document without a reference sentence has no level and counts as removed under every level, as on
the page. The median row must equal the page's figures (``EXPECTED_MEDIAN``), else the run refuses.

Groups, reference, scores and families come from the functions of ``epistemic_page_results`` and ``epistemic_run_v3``
(imported, unchanged); the run checks that its groups, reference and point T1 figures are those of ep32, as the page does.
Memory: unit texts are streamed; vectors are memory-mapped and projected in blocks (``epistemic_dims.BLOCK`` rows).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_dims as dims
from experiments import epistemic_distinct as distinct
from experiments import epistemic_page_results as pr
from experiments import epistemic_run_v3 as rv
from experiments import epistemic_stats as es

HERE = Path(__file__).resolve().parent
RUN = 'level-table-r313'
CANDIDATES = [
    {'id': 'none', 'percentile': None, 'rule': 'no level: the marker alone'},
    {'id': 'p25', 'percentile': 25, 'rule': "score at or above the 25th percentile of the document's reference sentences"},
    {'id': 'median', 'percentile': 50, 'rule': "score at or above the median of the document's reference sentences (EP-33)"},
    {'id': 'p75', 'percentile': 75, 'rule': "score at or above the 75th percentile of the document's reference sentences"},
]
EXPECTED_MEDIAN = {'general_particular': {'marked': 1443, 'removed': 302},
                   'attribution_frame': {'marked': 3296, 'removed': 524}}


def levels(score, reference, doc, q) -> tuple[np.ndarray, np.ndarray]:
    """(agrees, level) per sentence for percentile ``q`` of the document's reference scores; ``q`` None: every sentence agrees."""
    level = np.full(len(score), np.nan)
    if q is None:
        return np.ones(len(score), bool), level
    for d in np.unique(doc):
        at = doc == d
        ref = score[at & reference]
        if len(ref):
            level[at] = np.percentile(ref, q)
    with np.errstate(invalid='ignore'):
        return np.asarray(score >= level) & ~np.isnan(level), level


def table(score, reference, doc, group, fam, names) -> dict:
    """{candidate id: per family and in all, marked, removed and share (``pr.family_table``), no-level count, kept after}."""
    out = {}
    for c in CANDIDATES:
        agree, level = levels(score, reference, doc, c['percentile'])
        t = pr.family_table(fam, names, group, agree)
        t['no_level'] = int((group & np.isnan(level)).sum()) if c['percentile'] is not None else 0
        t['kept_after'] = int((group & agree).sum())
        out[c['id']] = t
    return out


def check_median(tables: dict, expected=EXPECTED_MEDIAN) -> None:
    wrong = [f'{d}: median removes {tables[d]["median"]["all"]["removed"]} of {tables[d]["median"]["all"]["marked"]}, '
             f'page {e["removed"]} of {e["marked"]}' for d, e in expected.items()
             if (tables[d]['median']['all']['marked'], tables[d]['median']['all']['removed']) != (e['marked'], e['removed'])]
    if wrong:
        raise SystemExit(f'blocked: {"; ".join(wrong)}')


def _state(inputs: dict) -> dict:
    code = {str(p.relative_to(HERE.parent)): ec.sha256(p) for p in
            (Path(__file__).resolve(), HERE / 'epistemic_page_results.py', HERE / 'epistemic_run_v3.py',
             HERE / 'epistemic_dims.py', HERE / 'epistemic_markers.py', HERE / 'epistemic_distinct.py')}
    return {'inputs': {k: ec.sha256(p) for k, p in inputs.items()}, 'code': code, 'candidates': CANDIDATES,
            'expected_median': EXPECTED_MEDIAN, 'lexicon': dims.LEXICON}


def freeze(out, inputs) -> dict:
    target = Path(out) / 'freeze.json'
    if target.exists():
        raise SystemExit('refused: freeze.json is there already; one freeze')
    record = _state(inputs) | {'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_freeze(out, inputs) -> dict:
    target = Path(out) / 'freeze.json'
    if not target.exists():
        raise SystemExit('refused: no freeze.json; run freeze first')
    record, now = json.loads(target.read_text(encoding='utf-8')), json.loads(json.dumps(_state(inputs)))
    wrong = [f'{k} differs from freeze.json' for k, v in now.items() if record.get(k) != v]
    if wrong:
        raise SystemExit(f'refused: {"; ".join(wrong)}')
    return record


def run(root, out) -> dict:
    inputs = pr.inputs_of(root)
    record = check_freeze(out, inputs)
    target = Path(out) / 'table.json'
    if target.exists():
        raise SystemExit('refused: table.json is there already; one run per freeze')
    began = time.perf_counter()
    e, c = Path(root) / 'epistemic-dims', Path(root) / 'epistemic-corpus-v3'
    units = c / 'units'
    r32 = json.loads(inputs['ep32 run.json'].read_text())
    f30 = json.loads(inputs['ep30 freeze.json'].read_text())

    # As epistemic_page_results.write builds them, from the same imported functions.
    nums = dims.load_numbers(units, (dims.LEXICON,))
    keep = nums['keep']
    axes = dims.axes_of(nums, dims.LEXICON)
    marks = {d: {k: axes[d][k] for k in ('high', 'low', 'marked', 'free')} for d in dims.JUDGED}
    marks[pr.ep.GENERAL]['free'] = ~axes[pr.ep.GENERAL]['marked']
    past = nums['wide'][dims.LEXICON][keep, dims.DIMS.index(pr.ep.GENERAL)]
    features = {'past auxiliary': past, 'negation': distinct.negation(units, keep)}
    doc, words = nums['doc'][keep], nums['words'][keep]
    reference = distinct.variant_inputs('frozen', {'scores': {}, 'marks': marks, 'features': features, 'doc': doc,
                                                   'words': words})['reference']
    vm, dm = f30['vector_marks'][dims.UNIT]['model_sha256'], f30['pair_vectors_model']
    sc = rv.scores(e / 'v3-vectors', dims.UNIT, rv.directions(e / 'ep17', {'length': True}, list(pr.SHOWN)), vm, dm)
    sc = {d: s[keep] for d, s in sc.items()}
    one = es.document_draws(r32['documents'], 1, 0)
    faults = []
    if int(reference.sum()) != r32['reference']:
        faults.append(f'reference {int(reference.sum())} differs from ep32 ({r32["reference"]})')
    for d in pr.SHOWN:
        if int(marks[d]['high'].sum()) != r32['t1'][d]['raw']['n']:
            faults.append(f'{d}: marked group differs from ep32')
        if abs(es.within_auc(sc[d], marks[d]['high'], reference, doc, one)[0] - r32['t1'][d]['raw']['auc']) > pr.SAME:
            faults.append(f'{d}: point T1 differs from ep32')
    if faults:
        raise SystemExit(f'refused: {"; ".join(faults)}')

    families = {d: pr._high_families(d) for d in pr.SHOWN}
    fam_all = pr._family_pass(units, keep, [f for d in pr.SHOWN for f in families[d]])
    tables, at = {}, 0
    for d in pr.SHOWN:
        fam = fam_all[:, at:at + len(families[d])]
        at += len(families[d])
        group = marks[d]['high']
        tables[d] = table(sc[d], reference, doc, group, fam, families[d])
        page_agree, _ = pr.agrees(sc[d], reference, doc)
        if int((group & ~page_agree).sum()) != tables[d]['median']['all']['removed']:
            raise SystemExit(f'blocked: {d}: the median candidate differs from epistemic_page_results.agrees')
        for t in tables[d].values():
            t['coverage_after'] = round(t['kept_after'] / int(keep.sum()), 4)
    check_median(tables)
    result = {'run': RUN, 'freeze_sha256': ec.sha256(Path(out) / 'freeze.json'), 'frozen_at': record['frozen_at'],
              'kept': int(keep.sum()), 'reference': int(reference.sum()), 'candidates': CANDIDATES, 'tables': tables,
              'seconds': round(time.perf_counter() - began),
              'peak_rss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
              'peak_vectors_held': dims.BLOCK}
    target.write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('freeze', 'run'))
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == 'freeze':
        rec = freeze(args.out, pr.inputs_of(args.root))
        print(json.dumps(rec, indent=1))
        print('freeze_sha256', ec.sha256(Path(args.out) / 'freeze.json'))
    else:
        print(json.dumps(run(args.root, args.out), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
