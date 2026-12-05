"""The variant table of audit 6 on the stored run ep21, read only (EP-26; D-023, D-027, D-028). LLM-built numbers.

Caller, its own command line (experiment code, no flag; nothing here is used by product code)::

    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 python -m experiments.epistemic_ep21_variants run PATHS --to OUT
    python -m experiments.epistemic_ep21_variants figures OLD NEW

    PATHS: the paths of run ep21 as for ``experiments.epistemic_dims`` (--out is the ep21 folder, only read).

``run`` first checks the ep21 freeze (``epistemic_dims.check_freeze``; it refuses when any frozen input changed), then
recomputes the margins of the new rule of ep21 (definition ``two_rules``) under five variants, for the headline set and
for all writers, with the same 1000 document resamples (seed 313) as the run:

- ``frozen``: each marked group against the marker-free sentences of its own dimension (the run's own table);
- ``one_reference``: every group against one reference, the sentences free of the markers of all four judged dimensions;
- ``direction_reference``: every group against the marker-free sentences of the direction's dimension;
- ``removed``: the frozen references, scores after least squares on the log word count and one constant per document;
- ``length_matched``: the frozen references, only pairs of one document and one length class (factor 1.1).

The frozen variant must equal the stored ``coverage_margins`` of ``metrics.json``; ``run`` refuses otherwise. Beside it,
on the obligation and hedged directions inside the feature reference (as the common one, but past auxiliaries kept): past auxiliary, negation, contrast connectives and
long sentences (30 words or more) against the rest; and the share of the commonest wording of the family
``definite_occasions`` and of its three largest documents (the wording itself is not written). ``figures`` lists the
figures of OLD that NEW no longer holds, counted, so that a record can be shown to keep every figure it had.

Memory: unit texts are streamed; vectors are memory-mapped and projected in blocks of 8192 (``epistemic_dims.project``);
held are numbers per sentence (40,859 rows) and six scores per set. Output only under ``--to``; no corpus text in it.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import resource
import sys

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_directions as ed
from experiments import epistemic_dims as dims
from experiments import epistemic_markers as em
from experiments import epistemic_pairs as ep
from experiments import epistemic_stats as es

VARIANTS = ('frozen', 'one_reference', 'direction_reference', 'removed', 'length_matched')
SETS = {'ep21': {'length': True}, 'ep21_all_writers': {'length': True, 'writers': 'all'}}
LONG = 30  # the upper bound of the writers' instruction
FAMILY = 'definite_occasions'
NEGATION = re.compile(r"\b(?:[Nn]ot|[Nn]o|[Nn]ever|[Nn]or|[Nn]one|[Cc]annot)\b|n't\b")
CONTRAST = re.compile(r'\b(?:[Bb]ut|[Hh]owever|[Aa]lthough|[Tt]hough|[Yy]et)\b')
FIGURE = re.compile(r'-?\d[\d,]*(?:\.\d+)?')


def common_free(axes, rivals) -> np.ndarray:
    """Units free of the markers of every rival."""
    return np.logical_and.reduce([axes[d]['free'] for d in rivals])


def variant_table(axes, scores, doc, draws, rivals, variant, words, least: int = dims.LEAST) -> dict[str, dict]:
    """``epistemic_dims.group_table`` over the rivals, with the reference, the scores or the strata of ``variant``."""
    if variant not in VARIANTS:
        raise ValueError(f'unknown variant {variant}')
    common = common_free(axes, rivals)
    if variant == 'removed':
        scores = {d: es.residual(s, np.log(np.maximum(words, 1))[:, None], doc) for d, s in scores.items()}
    stratum = dims.length_class(words) if variant == 'length_matched' else None
    out = {}
    for d in rivals:
        out[d] = {}
        for o in rivals:
            for pole in ('high', 'low'):
                group = axes[o][pole]
                if (n := int(group.sum())) < least:
                    continue
                ref = {'one_reference': common, 'direction_reference': axes[d]['free']}.get(variant, axes[o]['free'])
                value, boot = es.within_auc(scores[d], group, ref, doc, draws, stratum)
                out[d][o, pole] = {'auc': value, 'boot': boot, 'n': n}
    return out


def feature_reference(axes, rivals, general) -> np.ndarray:
    """Units without a marker of any rival and without a word of a wide family, but for general's wide family (the past
    auxiliaries), so that tense can be compared inside it."""
    return np.logical_and.reduce([~axes[d]['marked'] if d == general else axes[d]['free'] for d in rivals])


def feature_figures(score, features, reference, doc, draws) -> dict[str, dict]:
    """{feature: AUC inside documents of the reference units with it against those without it}."""
    out = {}
    for name, has in features.items():
        value, boot = es.within_auc(score, reference & has, reference & ~has, doc, draws)
        out[name] = {'auc': value, 'ci': es.interval(boot), 'n': int((reference & has).sum())}
    return out


def text_features(text: str) -> dict[str, bool]:
    return {'negation': bool(NEGATION.search(text)), 'contrast': bool(CONTRAST.search(text))}


def wording_concentration(hits) -> dict:
    """``hits``: (wording, document) per counted hit. Shares only; the wording is not returned."""
    if not hits:
        return {'hits': 0, 'top_share': 0.0, 'three_documents_share': 0.0, 'documents': 0}
    words, docs = (collections.Counter(x) for x in zip(*hits))
    return {'hits': len(hits), 'top_share': max(words.values()) / len(hits),
            'three_documents_share': sum(sorted(docs.values())[-3:]) / len(hits), 'documents': len(docs)}


def figures_missing(old: str, new: str) -> list[str]:
    """Figures of ``old`` that ``new`` holds fewer times than ``old``."""
    gone = collections.Counter(FIGURE.findall(old)) - collections.Counter(FIGURE.findall(new))
    return sorted(gone.elements())


# --- the run ----------------------------------------------------------------------------------------

def stream_text(units, keep) -> tuple[dict[str, np.ndarray], list[tuple[str, int]]]:
    """Text features of the kept sentences and (wording, document) of each hit of ``FAMILY``; one streamed pass."""
    feats, hits, seen = collections.defaultdict(list), [], set()
    for i, u in enumerate(ec.read_jsonl(Path(units) / f'units-{dims.UNIT}.jsonl')):
        if not keep[i]:
            continue
        text = ' '.join(u['text'].split())
        key = hashlib.sha256(text.encode()).digest()[:16]
        assert key not in seen
        seen.add(key)
        for k, v in text_features(u['text']).items():
            feats[k].append(v)
        hits += [(em.wording(text[m['start']:m['end']]), u['doc']) for m in em.matches(text, dims.LEXICON) if m['family'] == FAMILY]
    return {k: np.array(v) for k, v in feats.items()}, hits


def _margins(m) -> dict:
    return {d: None if v is None else {k: {'value': round(x['value'], 4), 'ci': [round(c, 4) for c in x['ci']], 'other': x['other']}
                                       for k, x in v.items()} for d, v in m.items()}


def run(paths, to) -> dict:
    record = dims.check_freeze(paths)
    metrics = json.loads((Path(paths['out']) / 'metrics.json').read_text())
    nums = dims.load_numbers(paths['units'], (dims.LEXICON,))
    keep = nums['keep']
    doc, words = nums['doc'][keep], nums['words'][keep]
    draws = es.document_draws(record['units']['documents'], dims.DRAWS, dims.BOOT_SEED)
    axes, pv = dims.axes_of(nums, dims.LEXICON), dims.PairVectors(*paths['pair_vectors'])
    common = common_free(axes, dims.JUDGED)
    out = {'freeze_sha256': ec.sha256(Path(paths['out']) / 'freeze.json'), 'draws': dims.DRAWS, 'seed': dims.BOOT_SEED,
           'common_reference': int(common.sum()),
           'references': {d: int(axes[d]['free'].sum()) for d in dims.JUDGED}, 'sets': {}}
    scores = {}
    for s, which in SETS.items():
        rows = dims.pair_rows('ep17', **which)
        unit = np.stack([ed.direction(pv.diffs(rows[d])) for d in dims.DIMS])
        scores[s] = dict(zip(dims.DIMS, dims.project(paths['vectors'], dims.UNIT, unit, keep).astype(float).T))
        out['sets'][s] = {v: _margins(dims.coverage_margins(variant_table(axes, scores[s], doc, draws, dims.JUDGED, v, words), dims.JUDGED))
                          for v in VARIANTS}
        stored = _margins(metrics['sets'][s]['coverage_margins']['judged'])
        if out['sets'][s]['frozen'] != stored:
            raise SystemExit(f'refused: the frozen variant of {s} differs from the stored margins of ep21')
        print(s, 'variants done', flush=True)
    feats, hits = stream_text(paths['units'], keep)
    past = nums['wide'][dims.LEXICON][keep, dims.DIMS.index(ep.GENERAL)]
    features = {'past auxiliary': past, **feats, f'{LONG} words or more': words >= LONG}
    plain = feature_reference(axes, dims.JUDGED, ep.GENERAL)
    out['feature_reference'], out['features'] = int(plain.sum()), {}
    for d in (ep.PRESCRIPTIVE, ep.HEDGED):
        got = feature_figures(scores['ep21'][d], features, plain, doc, draws)
        for name, group in (('high-marked', axes[d]['high']), ('high-marked without a past auxiliary', axes[d]['high'] & ~past)):
            value, boot = es.within_auc(scores['ep21'][d], group, plain, doc, draws)
            got[name] = {'auc': value, 'ci': es.interval(boot), 'n': int(group.sum())}
        out['features'][d] = got
    out['wording'] = {FAMILY: wording_concentration(hits)}
    out['peak_rss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    Path(to).mkdir(parents=True, exist_ok=True)
    (Path(to) / 'variants.json').write_text(json.dumps(out, indent=1, allow_nan=False), encoding='utf-8')
    return out


def table(out) -> str:
    """The variant table as Markdown: margin (interval), column then row, per judged dimension."""
    names = {ep.FRAME: 'Frame', ep.GENERAL: 'General', ep.PRESCRIPTIVE: 'Obligation', ep.HEDGED: 'Hedged'}
    head = ' | '.join(f'{names[d]} {k}' for d in dims.JUDGED for k in ('col', 'row'))
    lines = []
    for s, per in out['sets'].items():
        lines += ['', f'Set {s}', '', f'| Variant | {head} |', '|---' * (1 + 2 * len(dims.JUDGED)) + '|']
        for v, m in per.items():
            cells = [f"{x['value']:.3f} ({x['ci'][0]:.3f} to {x['ci'][1]:.3f})" for d in dims.JUDGED
                     for x in (m[d]['margin'], m[d]['row_margin'])]
            lines.append(f"| {v} | {' | '.join(cells)} |")
    for d, got in out['features'].items():
        lines += ['', f'{names[d]} direction, inside the feature reference ({out["feature_reference"]})', '']
        lines += [f"- {k}: {v['auc']:.3f} ({v['ci'][0]:.3f} to {v['ci'][1]:.3f}), {v['n']}" for k, v in got.items()]
    w = out['wording'][FAMILY]
    lines += ['', f"{FAMILY}: {w['hits']} hits, commonest wording {w['top_share']:.2f}, three largest documents "
              f"{w['three_documents_share']:.2f} of {w['documents']}", f"peak {out['peak_rss_mb']} MB"]
    return '\n'.join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('run', 'figures'))
    ap.add_argument('texts', nargs='*', type=Path, help='figures: OLD NEW')
    for name in dims.PATHS:
        ap.add_argument(f'--{name.replace("_", "-")}', type=Path, **({'nargs': '+'} if name in ('pair_vectors', 'raw') else {}))
    ap.add_argument('--to', type=Path, help='run: private output folder')
    args = ap.parse_args(argv)
    if args.cmd == 'figures':
        if len(args.texts) != 2:
            ap.error('figures needs OLD NEW')
        gone = figures_missing(*(p.read_text(encoding='utf-8') for p in args.texts))
        print(f'{len(gone)} figures of OLD missing from NEW' + (f': {gone}' if gone else ''))
        return 1 if gone else 0
    if args.to is None or any(getattr(args, n) is None for n in dims.PATHS):
        ap.error(f'run needs --to and {", ".join(dims.PATHS)}')
    print(table(run({n: getattr(args, n) for n in dims.PATHS}, args.to)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
