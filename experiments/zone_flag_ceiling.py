"""ZP-15: the instrument's ceiling on ZP-14's stored judgments (row ZP-15 of docs/todo-09-corpus.md, frozen
criteria; D-060). No call, no new label; reads only ZP-14's private output.

Caller, its own command line (unwired by design otherwise)::

    python -m experiments.zone_flag_ceiling read --root ROOT

``ROOT`` is the private output folder; ZP-14's files are read from ``ROOT/moves/zp14-r313`` and the output goes to
``ROOT/moves/zp15-r313`` (private). ``read`` refuses a second run (its ``results.json`` exists).

``results.json``, ``freeze.json`` and ``judge_plan.json`` must have the sha256s quoted in
``docs/discovery/zone-flag-real-r313.md``; the ``judge/first.jsonl`` log's sha256 is recorded. Each judge's stored
reply is re-parsed with ``zone_flag_real.parse_answer`` unchanged; the would-move rule is ``zone_flag_real.would_move``;
ZP-14's figures are recomputed with ``zone_flag_real.figures`` (its bootstrap) and must equal ZP-14's ``results.json``
to 1e-9, else the run stops.

Figures: c = moved - unmoved, d = flagged - control, r = d / c, with a 95 % percentile interval from resampling
documents jointly over the sorted union of documents in either pair set (2,000 draws, ``default_rng(20261221)``,
fresh per figure); a draw in which either set has no pair, or c <= 0, is left out of r's interval and counted. c's own
interval is taken over every draw in which the positive-control set has a pair (c <= 0 draws included, since leaving
them out would raise c's lower end); c's interval over the kept draws only is given beside.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from experiments import moves_zones as mz
from experiments import zone_flag_real as zfr

ROW = 'ZP-15'
SRC = Path('moves') / 'zp14-r313'
OUT = Path('moves') / 'zp15-r313'
SEED, MDE_SEED, DRAWS = 20261221, 20261222, 2000
CEILING_LO, LEFT_OUT_SHARE, THIRD = 0.10, 0.10, 1 / 3
READINGS = ('ceiling too low to read', 'ZP-14 rules out a flag worth a third of the ceiling',
            'ZP-14 cannot rule that out')
# quoted in docs/discovery/zone-flag-real-r313.md
HASHES = {'results.json': '50a659dc93246fe5f43a958aa92358bc93a87344ab66fb47e068a1e9b00a9cd9',
          'freeze.json': '17c01ff36951d76a3d765e80673ead46f12c6d3078d8f0a4cefc872ed01a9d85',
          'judge_plan.json': 'f2f6f0694301364aa2cb07ab8b5e5ef6b53911854fc645a4dc596f0e4b819ae3'}
LOG = 'judge/first.jsonl'
MDE_GRID = [round(0.01 * i, 2) for i in range(51)]
MDE_SIMS = 200
LIMITS_TEXT = [
    'post hoc: every bar was set with ZP-14\'s figures in view',
    'the ceiling is the judges\' sensitivity to machine moves, which may differ from their sensitivity to a real '
    'misplacement',
    'stand-in judges, LLM-built, no expert',
    'few documents (24), so percentile intervals are narrower than nominal',
]


def either(a, b) -> bool:
    return a in zfr.MOVE or b in zfr.MOVE


def pairs_of(items, answers, kinds, rule=zfr.would_move) -> tuple[list, list]:
    """(flag pairs, positive-control pairs) as [(doc, first member's outcome, second's)], pairs as ZP-14 builds them."""
    by = {}
    for n, it in enumerate(items):
        if it['kind'] in kinds:
            by.setdefault(it['pair'], {})[it['role']] = n
    flag, inst = [], []
    for _pair, roles in sorted(by.items()):
        a, b, into = ((roles['flagged'], roles['control'], flag) if 'flagged' in roles
                      else (roles['moved'], roles['unmoved'], inst))
        into.append((items[a]['doc'], int(rule(*answers.get(a, (None, None)))),
                     int(rule(*answers.get(b, (None, None))))))
    return flag, inst


def _q(vals):
    if not vals:
        return None, None
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def _weighted(W, of, v):
    w = W[:, of]
    den = w.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return den, (w * v).sum(axis=1) / den


def joint(flag, inst, draws=DRAWS, seed=SEED) -> dict:
    """c, d, r and their intervals from one joint resample of documents (see the module text)."""
    docs = sorted({p[0] for p in flag} | {p[0] for p in inst})
    pos = {d: i for i, d in enumerate(docs)}
    out = {'flag_pairs': len(flag), 'positive_pairs': len(inst), 'documents': len(docs), 'draws': draws}
    if not flag or not inst:
        return dict(out, c=None, d=None, r=None, c_lo=None, c_hi=None, d_lo=None, d_hi=None, r_lo=None, r_hi=None,
                    left_out=draws, kept=0)
    fv = np.array([x - y for _, x, y in flag], float)
    iv = np.array([x - y for _, x, y in inst], float)
    c, d = float(iv.mean()), float(fv.mean())
    idx = np.random.default_rng(seed).integers(0, len(docs), size=(draws, len(docs)))
    W = np.stack([np.bincount(row, minlength=len(docs)) for row in idx]).astype(float)
    fden, db = _weighted(W, np.array([pos[p[0]] for p in flag]), fv)
    iden, cb = _weighted(W, np.array([pos[p[0]] for p in inst]), iv)
    has_c = iden > 0
    keep = (fden > 0) & has_c & (np.where(has_c, cb, 0) > 0)
    c_lo, c_hi = _q(list(cb[has_c]))
    ck_lo, ck_hi = _q(list(cb[keep]))
    d_lo, d_hi = _q(list(db[keep]))
    r_lo, r_hi = _q(list(db[keep] / cb[keep]))
    return dict(out, c=c, d=d, r=d / c if c else None, c_lo=c_lo, c_hi=c_hi, c_kept_lo=ck_lo, c_kept_hi=ck_hi,
                d_lo=d_lo, d_hi=d_hi, r_lo=r_lo, r_hi=r_hi, left_out=int((~keep).sum()), kept=int(keep.sum()))


def reading_rule(j) -> str:
    """The row's readings, in order (values compared at 9 decimals, as ZP-14's rule)."""
    c_lo, r_hi = zfr._r(j.get('c_lo')), zfr._r(j.get('r_hi'))
    if c_lo is None or r_hi is None or c_lo < CEILING_LO or j['left_out'] > LEFT_OUT_SHARE * j['draws']:
        return READINGS[0]
    if r_hi < zfr._r(THIRD):
        return READINGS[1]
    return READINGS[2]


def answers_from_log(path, items) -> dict:
    """{item number: (MiniMax answer, DeepSeek answer)}: the stored reply of the attempt each outcome closed on,
    re-parsed with ``zone_flag_real.parse_answer``; a job with no such reply is (None)."""
    replies, closed = {}, {}
    for r in mz._log(path):
        if r.get('event') == 'reply':
            replies[(r['key'], int(r.get('attempt') or 0))] = r.get('reply')
        elif r.get('event') == 'outcome':
            closed[r['key']] = int(r.get('attempts') or 0)
    out = {}
    for n in range(len(items)):
        got = []
        for p in zfr.MODELS:
            key = f'zj:{p}:{n:05d}'
            got.append(zfr.parse_answer(replies[(key, closed[key])])
                       if key in closed and (key, closed[key]) in replies else None)
        out[n] = tuple(got)
    return out


def _mismatch(want, got, path='') -> list:
    """Paths where ``got`` (recomputed) differs from ``want`` (stored) by more than 1e-9, over ``got``'s keys."""
    bad = []
    if isinstance(got, dict):
        if not isinstance(want, dict):
            return [path]
        for k in got:
            bad += _mismatch(want.get(k), got[k], f'{path}.{k}') if k in want else [f'{path}.{k}']
    elif isinstance(got, (int, float)) and not isinstance(got, bool):
        if not isinstance(want, (int, float)) or abs(float(want) - float(got)) > 1e-9:
            bad.append(path)
    elif want != got:
        bad.append(path)
    return bad


def recompute_check(items, answers, stored):
    pooled = zfr.figures(items, answers)
    got = {'reading': zfr.reading_rule(pooled['instrument'], pooled['flag']), 'pooled': pooled, 'per_kind': {}}
    for k in zfr.KINDS:
        v = zfr.figures(items, answers, (k,))
        got['per_kind'][k] = dict(v, reading=zfr.reading_rule(v['instrument'], v['flag']))
    bad = _mismatch(stored, got)
    if bad:
        raise SystemExit(f'stopped: recomputed ZP-14 figures differ from results.json at {bad[:5]}')


def shares(items, answers) -> dict:
    """Per judge and role: share answering earlier or later, `cannot tell`, unparsed or missing."""
    out = {}
    for j, p in enumerate(zfr.MODELS):
        out[p] = {}
        for role in zfr.ROLES:
            xs = [answers[n][j] for n, it in enumerate(items) if it['role'] == role]
            m = len(xs) or 1
            out[p][role] = {'items': len(xs), 'move': sum(x in zfr.MOVE for x in xs) / m,
                            'cannot_tell': sum(x == 'cannot tell' for x in xs) / m,
                            'unparsed_or_missing': sum(x is None for x in xs) / m}
    return out


def mde(flag, draws=DRAWS, sims=MDE_SIMS, grid=MDE_GRID, seed=MDE_SEED) -> dict:
    """The smallest d the flag pairs could have shown with an interval wholly over 0.

    Each simulation starts from no effect at the observed base and pairing: every flagged outcome is set to its
    control's observed outcome. Then each flagged outcome that is 0 becomes 1 with probability delta / (1 - base), so
    the expected d is delta. The interval is ZP-14's: documents resampled with their pairs, ``default_rng(20261219)``,
    the same 2,000 draws for every simulation. ``default_rng(20261222)`` is started once and used across the grid in
    order. The smallest delta at which at least half the simulations give a lower end over 0 is the figure; the delta
    at 80 % is given beside."""
    docs = sorted({p[0] for p in flag})
    pos = {d: i for i, d in enumerate(docs)}
    of = np.array([pos[p[0]] for p in flag])
    y = np.array([p[2] for p in flag], float)
    base = float(y.mean())
    idx = np.random.default_rng(zfr.SEEDS['bootstrap']).integers(0, len(docs), size=(draws, len(docs)))
    W = np.stack([np.bincount(row, minlength=len(docs)) for row in idx]).astype(float)[:, of]
    den = W.sum(axis=1)
    rng = np.random.default_rng(seed)
    rows, half, eighty = [], None, None
    for delta in grid:
        p = min(1.0, delta / (1 - base)) if base < 1 else 0.0
        over, ds = 0, []
        for _ in range(sims):
            x = np.where((y == 0) & (rng.random(len(y)) < p), 1.0, y)
            lo = float(np.quantile((W @ (x - y)) / den, 0.025))
            over += lo > 0
            ds.append(float((x - y).mean()))
        share = over / sims
        rows.append({'delta': delta, 'share_lo_over_0': share, 'mean_d': float(np.mean(ds))})
        if half is None and share >= 0.5:
            half = delta
        if eighty is None and share >= 0.8:
            eighty = delta
    return {'pairs': len(flag), 'documents': len(docs), 'base': base, 'sims': sims, 'mde_half': half,
            'mde_eighty': eighty, 'grid': rows,
            'method': 'flagged outcomes set to their controls (d = 0 at the observed base and pairing), zeros flipped '
                      'to 1 with probability delta/(1-base); ZP-14\'s document resample (seed 20261219, 2,000 draws) '
                      'per simulation; 200 simulations per delta on a 0.01 grid, default_rng(20261222) started once; '
                      'the figure is the smallest delta with a lower end over 0 in at least half the simulations'}


def read(src, out, expected=HASHES) -> dict:
    src, out = Path(src), Path(out)
    if (out / 'results.json').exists():
        raise SystemExit('refused: results.json exists; once only')
    for name, want in expected.items():
        if zfr.sha256(src / name) != want:
            raise SystemExit(f'stopped: {name} does not have the quoted sha256')
    stored = mz._load(src, 'results.json')
    items = mz._load(src, 'judge_plan.json')['items']
    answers = answers_from_log(src / LOG, items)
    recompute_check(items, answers, stored)

    def block(kinds):
        flag, inst = pairs_of(items, answers, kinds)
        j = joint(flag, inst)
        return dict(j, reading=reading_rule(j))
    per = {k: dict(block((k,)), indicative=True) for k in zfr.KINDS}
    pooled = block(zfr.KINDS)
    flag, _ = pairs_of(items, answers, zfr.KINDS)
    ef, ei = pairs_of(items, answers, zfr.KINDS, rule=either)
    res = {'row': ROW, 'reading': pooled['reading'], 'pooled': pooled, 'per_kind': per,
           'beside': {'note': 'deciding nothing',
                      'each_judge': shares(items, answers),
                      'either_judge': joint(ef, ei),
                      'mde': mde(flag)},
           'inputs_sha256': dict({n: zfr.sha256(src / n) for n in expected},
                                 **{LOG: zfr.sha256(src / LOG)}),
           'recomputed_zp14_equal': True, 'limits': LIMITS_TEXT,
           'built_by': 'LLM-built judgments (ZP-14); no expert judgment; no call made here'}
    mz._write(out, 'results.json', res)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='python -m experiments.zone_flag_ceiling')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('read').add_argument('--root', required=True)
    a = ap.parse_args(argv)
    out = Path(a.root) / OUT
    got = read(Path(a.root) / SRC, out)
    print(json.dumps({'reading': got['reading'], 'results_sha256': zfr.sha256(out / 'results.json')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
