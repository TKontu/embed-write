"""Counts for the probe gate design note (EP-50, R313/A83): read-only, no provider call, no vectors.

Caller: its own command line; unwired by design (row EP-50). One-shot (D-035 item 5).

    OMP_NUM_THREADS=2 nice -n 15 python -m experiments.probe_gate_counts --root /work/embed-write/output \
        --out /work/embed-write/output/epistemic-dims/probe-gate-design-r313

Reads: the version-3 frame (streamed through EP-45's ``_numbers``), the ep17 length-bounded pair texts, EP-45's and
EP-48's private sample, labels and results files. Writes ``counts.json`` (counts and figures only, no text) to ``--out``.
"""
from __future__ import annotations

import argparse
import json
import math
import resource
from pathlib import Path

import numpy as np

EP45 = 'epistemic-dims/probe-r313'
EP48 = 'epistemic-dims/probe-confirm-r313'
Z = 1.959964


def auc_half_width(auc: float, pos: int, neg: int) -> float:
    """95 % half-width of an AUC by Hanley and McNeil (1982), independent sentences (a lower bound under clustering)."""
    if pos <= 0 or neg <= 0:
        return float('nan')
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    var = (auc * (1 - auc) + (pos - 1) * (q1 - auc * auc) + (neg - 1) * (q2 - auc * auc)) / (pos * neg)
    return Z * math.sqrt(max(var, 0.0))


def expected_positives(rate: float, n: int) -> float:
    return rate * n


def per_document(counts) -> dict:
    c = np.asarray([x for x in counts if x > 0])
    if not len(c):
        return {'documents': 0}
    return {'documents': int(len(c)), 'min': int(c.min()), 'median': float(np.median(c)), 'max': int(c.max())}


def _labels(path):
    got = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        r = json.loads(line) if line.strip() else {}
        if r.get('event') == 'reply':
            for item, lab in zip(r['items'], r['labels']):
                got[(item, r['provider'])] = lab
    return got


def _items(path):
    out = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            out.append({k: r[k] for k in ('item', 'dimension', 'pos', 'doc') if k in r} | {'hit': r.get('hit', False)})
    return out


def label_table(items, got) -> dict:
    a = [got.get((it['item'], 'minimax')) for it in items]
    b = [got.get((it['item'], 'deepseek')) for it in items]
    agreed = [x for x, y in zip(a, b) if x in ('yes', 'no') and x == y]
    both = sum(x is not None and y is not None for x, y in zip(a, b))
    return {'n': len(items), 'both_answered': both, 'agreed_pos': agreed.count('yes'), 'agreed_neg': agreed.count('no'),
            'disagree_or_unsure': both - len(agreed),
            'minimax_yes': a.count('yes'), 'minimax_no': a.count('no'), 'deepseek_yes': b.count('yes'),
            'deepseek_no': b.count('no')}


def main(argv=None) -> int:
    from experiments import epistemic_probe_vs_direction as pv
    from experiments import epistemic_corpus as ec
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = pv._numbers(root)
    doc = n['doc']
    ndoc = int(doc.max()) + 1
    pairs = {d: pv.pair_texts(d) for d in pv.DIMENSIONS}
    in_pair = {d: np.zeros(len(n['kept_rows']), bool) for d in pv.DIMENSIONS}
    keep_pos = {int(r): q for q, r in enumerate(n['kept_rows'])}
    for i, u in enumerate(ec.read_jsonl(n['units_file'])):
        q = keep_pos.get(i)
        if q is not None:
            t = ' '.join(u['text'].split())
            for d in pv.DIMENSIONS:
                if t in pairs[d]:
                    in_pair[d][q] = True
    s45 = _items(root / EP45 / 'sample.jsonl')
    s48 = _items(root / EP48 / 'sample.jsonl')
    g45, g48 = _labels(root / EP45 / 'labels.jsonl'), _labels(root / EP48 / 'labels.jsonl')
    r48 = json.loads((root / EP48 / 'results.json').read_text())
    res = {'kept': int(len(n['kept_rows'])), 'documents': ndoc, 'dimensions': {}}
    for d in pv.DIMENSIONS:
        hit = np.asarray(n['hit'][d], bool)
        used = np.zeros(len(hit), bool)
        e45 = [it for it in s45 if it['dimension'] == d]
        e48 = [it for it in s48 if it['dimension'] == d]
        used[[it['pos'] for it in e45]] = True
        used[[it['pos'] for it in e48]] = True
        row = {}
        for name, mask in (('hit', hit), ('no_hit', ~hit)):
            fresh = mask & ~used & ~in_pair[d]
            row[name] = {'frame': int(mask.sum()), 'frame_documents': int(len(np.unique(doc[mask]))),
                         'ep45_drawn': int(sum(1 for it in e45 if it['hit'] == (name == 'hit'))),
                         'ep48_drawn': int(sum(1 for it in e48 if name == 'no_hit')),
                         'pair_sentences': int((mask & in_pair[d]).sum()),
                         'fresh': int(fresh.sum()),
                         'fresh_per_document': per_document(np.bincount(doc[fresh], minlength=ndoc))}
            row[name]['ep45_labels'] = label_table([it for it in e45 if it['hit'] == (name == 'hit')], g45)
        row['no_hit']['ep48_labels'] = label_table(e48, g48)
        row['ep48_hit_flag_in_sample'] = any(it['hit'] for it in e48)
        dd = r48['dimensions'][d]
        row['ep48_readings'] = {k: {'positives': v['positives'], 'negatives': v['negatives'], 'auc_probe': v['auc_probe'],
                                    'ci_probe': v.get('ci_probe'), 'gain': v['gain'], 'ci_gain': v.get('ci_gain'),
                                    'min_removed': min(v['removed'].values()) if v.get('removed') else None,
                                    'verdict': v['verdict'], 'reason': v['reason']}
                                for k, v in dd.items() if isinstance(v, dict) and 'verdict' in v}
        row['ep48_train'] = {k: {'labels': v['labels'], 'positives': v['positives']}
                             for k, v in dd.items() if k.startswith('train_')}
        res['dimensions'][d] = row
    res['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (out / 'counts.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
