"""ZP-03: option A, first test, no new calls: zone order within a kind and the ceiling of role for placement (D-054).

Caller: its own command line; unwired by design (its readings go to the operator's choice ``D-052-item-4-choice`` as
evidence; no row wires this module)::

    OMP_NUM_THREADS=2 python -m experiments.zone_role count --root ROOT --membership M --out OUT
    OMP_NUM_THREADS=2 python -m experiments.zone_role power --out OUT
    OMP_NUM_THREADS=2 python -m experiments.zone_role read  --root ROOT --membership M --out OUT

``ROOT`` is the private output folder; ``M`` is PL-06's membership (``moves/paragraphs-r313/membership.jsonl``, its
sha256 checked); ``OUT`` is private (``moves/zp03-r313``). Each command refuses before the one above has written its
file and refuses a second run (a command that stops before writing its file has not run).

Criteria are frozen in row ZP-03 of ``docs/todo-09-corpus.md`` (D-054); nothing here relaxes them. Reused unchanged:
``experiments.zone_probe`` and ``experiments.zone_context`` (ZP-01's 1,622 agreed labels, rebuilt from its stored
replies, the files hash-checked as record ``zone_context`` pins them), ``experiments.zone_sequences`` (models, metric,
gains, intervals), ``experiments.zone_sequences_kinds`` (``simulate``, ``_seed``), ``experiments.placement_matched``
(the matched draw), ``experiments.placement_profile`` (keys, folds, the held-out fit, ``compare``, the PL-06
re-derivation) and what they reuse (``placement_far``, ``placement_wide``, ``planted_misplacement``,
``placement_recovery``). Points the row leaves silent, fixed by the planner before any figure (assignment R313/A149):
the permuted-zones figure uses one ``default_rng(20261215)``, documents in frame order, each document's labelled
paragraphs in paragraph-number order, one permutation per document; in part O's text-neighbour figure "a paragraph
without an agreed label lies between" means any membership paragraph of the section. Fixed here, deciding nothing:
a document with no labelled paragraph draws no permutation; the merged-runs figure keeps sections that merge to one
step; the per-half figures split the kind's held-out document sums by the document's ZP-01 half (no refit).

Memory: one document at a time; held across documents only scalar scores, zone indices and document indices (and the
1,622 x d paragraph means the probe of the beside figure is fitted on). Zones are LLM-built (two readers agreed);
every figure is machine-computed; no expert judgment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from experiments import zone_sequences as zs
from experiments import zone_sequences_kinds as zsk

ROW = 'ZP-03'
EXPECT_LABELS = 1622
MIN_DOCS, MIN_SECTIONS = 5, 7  # SQ-02's floors
PERMS, DRAWS, SEED = 200, 2000, 20261207
SIMS, SIM_DRAWS, SIM_PERMS = 200, 500, 100
POWER_BAR = 0.8
READER = 'agreed'
PLANTS, SKIPPED = 6007, 1
FLOOR_PLANTS, FLOOR_DOCS = 500, 20
DIFF_BAR = 0.01
PERM_SEED = 20261215
MEMBERSHIP_SHA256 = 'fdcb9589d866f8999c18833d92870105edd3bb43e4a2e942cd04651720990702'
PROGRESS_SECONDS = 60
P_READINGS = {
    'none': 'at the ceiling, matched plants cross zones often enough that a perfect reader of zones would add to W '
            '(room only)',
    'b': 'at the ceiling, matched plants cross zones often enough that a perfect reader of zones would add to W, '
         'weakly (room only)',
    'a': 'even at the ceiling, role adds nothing to W on matched plants',
    'floor': 'cannot tell at this size'}
P_LABEL = ('machine-planted calibration; real misplacements not measured; LLM-built zones, agreed by two readers, '
           'given to sentences by their paragraph; a ceiling, not a method')
P_NOTE = 'A reading other than (a) shows room, not that any reader of sentences reaches it.'
LIMITS = [
    'the labels are LLM-built, agreed by two readers, with Kz 0.5836 on the 2,441 paragraphs both answered, and only '
    'the agreed paragraphs are used, which favours the clear cases and breaks the sequences',
    'ZP-01 drew whole sections under a per-document cap, outside the sections MV-10 and MV-16 spent, from paragraphs '
    "of 3 or more frame sentences that pass D-047's filter, so neither part reads whole documents",
    'percentile intervals over few documents are narrower than nominal, and with many kinds read and 500 resamples '
    "the power step's interval ends are nearly the extreme resamples",
    "the power is that of the kind's own fitted order, so a kill with a power of 0.8 or more is rare by construction "
    'and a kill will mostly read "cannot tell at this size"',
    'a regular reading in part O may be persistence only (neighbouring paragraphs of a section sharing a zone, each '
    'reader having zoned them in one call), and the merged-runs figure beside shows what is left',
    "part P's plants are machine-made copies and its Z is an oracle of where the sentence came from wherever the "
    'zones differ',
    "part P's difference is, to the fit's precision, the share of kept plants whose two zones differ times what W "
    'misses among them, and any labelling of paragraphs that differs between home and host gives it, so no reading '
    'but (a) is specific to role, and the permuted figure beside shows how much of it any partition gives',
    'one draw', 'no expert judgment anywhere']


# --- small helpers ------------------------------------------------------------------------------------------------

def sha256(path) -> str:
    return zs.sha256(path)


def _progress(msg):
    print(f'[zone_role {time.strftime("%H:%M:%S")}] {msg}', file=sys.stderr, flush=True)


def _ticker(gen, what, every=PROGRESS_SECONDS):
    last, n = time.time(), 0
    for x in gen:
        n += 1
        if time.time() - last >= every:
            _progress(f'{what}: {n} documents')
            last = time.time()
        yield x
    _progress(f'{what}: {n} documents, done')


def _json(o):
    if isinstance(o, dict):
        return {str(k): _json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return _json(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _write(out: Path, name: str, obj) -> Path:
    path = out / name
    tmp = out / (name + '.tmp')
    tmp.write_text(json.dumps(_json(obj), indent=1) + '\n', encoding='utf-8')
    tmp.replace(path)
    return path


def check_label_count(n: int):
    if n != EXPECT_LABELS:
        raise SystemExit(f'stopped: {n} agreed labels, not {EXPECT_LABELS}')


# --- part O: sequences ----------------------------------------------------------------------------------------------

def deciding_level(k: int) -> float:
    """100 x (1 - 0.05/k) per cent, unrounded."""
    return 100.0 * (1.0 - 0.05 / k)


def build_sections(drawn, secs, agreed, area_of, halves):
    """Per drawn section its agreed paragraphs in text order; sections with fewer than 2 left out and counted.
    ``pos`` is each paragraph's index among the section's membership paragraphs (``secs[key]['paragraphs']``)."""
    lab = {x: z for x, z in agreed}
    out, dropped = [], 0
    for key, pars in drawn:
        order = secs[key]['paragraphs']
        mine = sorted((order.index(p), p) for p in pars if (key, p) in lab)
        if len(mine) < 2:
            dropped += 1
            continue
        d = key[0]
        out.append({'doc_key': d, 'area': area_of[d], 'section': key[1], 'half': halves.get(d),
                    'pos': [i for i, _ in mine], 'pars': [p for _, p in mine],
                    'agreed': {'zones': [lab[(key, p)] for _, p in mine]}})
    return out, dropped


def kind_sections(sections, kind):
    return [s for s in sections if s['area'] == kind]


def text_neighbour_pairs(sec) -> tuple:
    """(neighbouring pairs that are also neighbours in the text, neighbouring pairs)."""
    pos = sec['pos']
    return sum(b - a == 1 for a, b in zip(pos, pos[1:])), len(pos) - 1


def kind_counts(sections) -> dict:
    out = {}
    for k in sorted({s['area'] for s in sections}, key=str):
        ks = kind_sections(sections, k)
        tn = [text_neighbour_pairs(s) for s in ks]
        pairs = sum(b for _, b in tn)
        out[k] = {'documents': len({s['doc_key'] for s in ks}), 'sections': len(ks),
                  'paragraphs': sum(len(s['agreed']['zones']) for s in ks), 'neighbouring_pairs': pairs,
                  'text_neighbour_pairs': sum(a for a, _ in tn),
                  'text_neighbour_share': (sum(a for a, _ in tn) / pairs) if pairs else None}
    return out


def kinds_read(counts) -> list:
    return sorted(k for k, c in counts.items() if c['documents'] >= MIN_DOCS and c['sections'] >= MIN_SECTIONS)


def cut_pieces(sections) -> list:
    """Each sequence cut wherever a membership paragraph of the section lies between two members; pieces of fewer
    than 2 dropped."""
    out = []
    for s in sections:
        cur = [0]
        groups = []
        for j in range(1, len(s['pos'])):
            if s['pos'][j] - s['pos'][j - 1] == 1:
                cur.append(j)
            else:
                groups.append(cur)
                cur = [j]
        groups.append(cur)
        for g in groups:
            if len(g) >= 2:
                out.append({**s, 'pos': [s['pos'][j] for j in g], 'pars': [s['pars'][j] for j in g],
                            'agreed': {'zones': [s['agreed']['zones'][j] for j in g]}})
    return out


def merge_runs(sections) -> list:
    out = []
    for s in sections:
        z = s['agreed']['zones']
        m = [z[0]] + [b for a, b in zip(z, z[1:]) if b != a]
        out.append({**s, 'agreed': {'zones': m}})
    return out


def same_zone_share(sections) -> dict:
    pairs = [(a, b) for s in sections for a, b in zip(s['agreed']['zones'], s['agreed']['zones'][1:])]
    return {'pairs': len(pairs), 'same': sum(a == b for a, b in pairs),
            'share': (sum(a == b for a, b in pairs) / len(pairs)) if pairs else None}


def _killed(fig, level) -> list:
    key = zs.ci_key(level)
    return [g for g in ('gain_a', 'gain_b') if zs.includes_zero(fig[g][key])]


def kind_power(ks, kind, level, sims=SIMS, draws=SIM_DRAWS, perms=SIM_PERMS, tick=None) -> float:
    """``zone_sequences_kinds.power``'s steps with the deciding level as an argument, one label source."""
    model = zs.fit_transition([s[READER]['zones'] for s in ks])
    ok = 0
    for i in range(sims):
        rng = np.random.default_rng(zsk._seed(kind, READER, i, 'zones'))
        sim = zsk.simulate(ks, READER, model, rng)
        sd = zsk._seed(kind, READER, i, 'procedure')
        fig = zs.figures(zs._doc_sums(sim, READER, READER, perms=perms, seed=sd), draws=draws, seed=sd,
                         levels=(level,))
        ok += not _killed(fig, level)
        if tick is not None:
            tick(i + 1)
    return ok / sims


def kind_figures(ks, level, draws=DRAWS) -> dict:
    """SQ-01's gains through ``zone_sequences``, fitted per held-out document on the kind's other documents."""
    docs = zs._doc_sums(ks, READER, READER, perms=PERMS, seed=SEED)
    levels = (level, 95.0) if level != 95.0 else (95.0,)
    return {'docs': docs, 'figures': zs.figures(docs, draws=draws, levels=levels),
            'after_first': zs.figures(docs, after_first=True, draws=draws, levels=levels)}


def kind_reading(kind, fig, pw, level) -> dict:
    key = zs.ci_key(level)
    killed = _killed(fig, level)
    below = [g for g in ('gain_a', 'gain_b') if fig[g][key][1] < 0]
    if killed:
        label = (f'no zone order shown within {kind}' if pw >= POWER_BAR
                 else f'cannot tell at this size within {kind}')
    elif below:
        label = f'ambiguous within {kind}: an interval lies wholly under 0 (returns to the planner)'
    else:
        label = f'zone order is regular within {kind}'
    return {'label': label, 'kill': bool(killed), 'intervals_including_zero': killed, 'intervals_below_zero': below,
            'power': pw, 'deciding_level': level}


def part_o_reading(readings: dict) -> str:
    if not readings:
        return 'cannot tell at this size: no kind is large enough'
    n = sum(r['label'].startswith('zone order is regular') for r in readings.values())
    return f'order shown in {n} of {len(readings)} kinds read'


def _safe_figures(docs, draws, levels, after_first=False):
    return zs.figures(docs, after_first=after_first, draws=draws, levels=levels) if docs else None


def part_o_beside(sections, read, level, kind_docs, draws=DRAWS) -> dict:
    levels = (level, 95.0) if level != 95.0 else (95.0,)
    out = {'deciding': 'nothing', 'cut_at_text_gaps': {}, 'merged_runs': {}, 'same_zone_share': {}, 'per_half': {}}
    for k in read:
        ks = kind_sections(sections, k)
        pieces = cut_pieces(ks)
        out['cut_at_text_gaps'][k] = {
            'pieces': len(pieces), 'documents': len({s['doc_key'] for s in pieces}),
            'figures': _safe_figures(zs._doc_sums(pieces, READER, READER, perms=PERMS, seed=SEED)
                                     if len({s['doc_key'] for s in pieces}) >= 2 else [], draws, levels)}
        out['merged_runs'][k] = _safe_figures(zs._doc_sums(merge_runs(ks), READER, READER, perms=PERMS, seed=SEED),
                                              draws, levels)
        out['same_zone_share'][k] = same_zone_share(ks)
        half_of = {s['doc_key']: s['half'] for s in ks}
        out['per_half'][k] = {str(h): _safe_figures([d for d in kind_docs[k] if half_of[d['doc_key']] == h],
                                                    draws, levels) for h in (0, 1)}
    out['same_zone_share']['all_kinds'] = same_zone_share(sections)
    pooled = zs._doc_sums(sections, READER, READER, perms=PERMS, seed=SEED)
    out['all_kinds_pooled'] = {'figures': zs.figures(pooled, draws=draws),
                               'after_first': zs.figures(pooled, after_first=True, draws=draws)}
    half_of = {s['doc_key']: s['half'] for s in sections}
    out['all_kinds_pooled']['per_half'] = {str(h): _safe_figures([d for d in pooled if half_of[d['doc_key']] == h],
                                                                 draws, (95.0,)) for h in (0, 1)}
    return out


# --- part P: labels, Z, reading -------------------------------------------------------------------------------------

def label_map(agreed) -> dict:
    """{(document id, membership paragraph number): zone index}; never keyed by section key."""
    out = {}
    for ((d, _sk), par), z in agreed:
        if (d, par) in out:
            raise SystemExit(f'stopped: two agreed labels for one document paragraph')
        out[(d, par)] = zs.ZONES.index(z)
    return out


def population_labels(doc_ids, keys_per_doc, lab) -> dict:
    """{(document index, population paragraph index): zone index} for the labelled population paragraphs;
    ``keys_per_doc[k][q]`` = (section key, paragraph number) as ``placement_recovery._paragraphs`` gives them."""
    return {(k, q): lab[(d, key[1])] for k, d in enumerate(doc_ids) for q, key in enumerate(keys_per_doc[k])
            if (d, key[1]) in lab}


def check_paragraph_numbers(pop_v1: dict, v2: dict):
    """Every population sentence has the same paragraph number in PL-06's file and in ZP-01's (v2)."""
    bad = sum(1 for sid, p in pop_v1.items() if v2.get(sid) != p)
    if bad:
        raise SystemExit(f'stopped: {bad} population sentences with another paragraph number in the v2 membership')


def keep_and_z(nat_keys, plant_keys, plab) -> dict:
    """Kept rows and Z (NaN where not kept): a plant needs labels on its home (k, h) and receiving (k, q) paragraphs,
    a native on its own (k, q); Z = 1 if the two zones differ, 0 for every native."""
    nk = np.array([(k, q) in plab for k, q, _ in nat_keys], bool)
    pk = np.array([(k, h) in plab and (k, q) in plab for k, q, h, _ in plant_keys], bool)
    zp = np.full(len(plant_keys), np.nan)
    for j, (k, q, h, _) in enumerate(plant_keys):
        if pk[j]:
            zp[j] = float(plab[(k, h)] != plab[(k, q)])
    zn = np.where(nk, 0.0, np.nan)
    return {'nat_keep': nk, 'plant_keep': pk, 'z_plant': zp, 'z_nat': zn,
            'left_out': {'plants': int((~pk).sum()), 'natives': int((~nk).sum())}}


def below_floor(plants: int, docs: int) -> bool:
    return plants < FLOOR_PLANTS or docs < FLOOR_DOCS


def p_reading(point: float, lo: float, floor: bool = False) -> dict:
    killed = (['a'] if lo <= 0 else []) + (['b'] if point < DIFF_BAR else [])
    key = 'floor' if floor else 'a' if 'a' in killed else 'b' if killed else 'none'
    return {'reading': P_READINGS[key], 'killed': killed, 'floor': floor, 'label': P_LABEL, 'note': P_NOTE}


def ceiling(wp, zp, dp, wn, zn, dn, doc_ids, draws=DRAWS, elig=None) -> dict:
    """AUC(W), AUC(W+score) held out by document (PL-13's fit and folds), the score alone and the paired difference,
    on the rows whose score is not NaN (``placement_profile.compare``)."""
    from experiments import placement_candidates as pc
    from experiments import placement_profile as pp
    from experiments import planted_misplacement as pm
    fold = pp.doc_folds(doc_ids)
    idx = pm.resample_index(len(doc_ids), draws, pc.RESAMPLE_SEED)
    return pp.compare(wp, zp, dp, wn, zn, dn, fold, idx, elig=elig)[0]


def permuted_labels(doc_ids, lab: dict, seed=PERM_SEED) -> dict:
    """One generator; documents in the given (frame) order; each document's labelled paragraphs in paragraph-number
    order; one permutation per document with a labelled paragraph."""
    rng = np.random.default_rng(seed)
    out = {}
    for d in doc_ids:
        pars = sorted(p for dd, p in lab if dd == d)
        if not pars:
            continue
        perm = rng.permutation(len(pars))
        zones = [lab[(d, p)] for p in pars]
        for j, p in enumerate(pars):
            out[(d, p)] = zones[perm[j]]
    return out


def probe_models(B, y, half, k, fit=None) -> dict:
    """Arm B's probe per test half h, fitted on the agreed paragraph means of the other half only, standardised as
    ``zone_probe.fit_predict`` standardises (training mean, deviation + 1e-6)."""
    if fit is None:
        from experiments import placement_recovery as pr
        fit = lambda X, yy, classes: pr._fit_softmax(X, np.asarray(yy, int), classes=classes)  # noqa: E731
    B, y, half = np.asarray(B, float), np.asarray(y, int), np.asarray(half)
    out = {}
    for h in (0, 1):
        tr = half != h
        mu, sd = B[tr].mean(0), B[tr].std(0) + 1e-6
        W, b = fit((B[tr] - mu) / sd, y[tr], classes=k)
        out[h] = {'mu': mu, 'sd': sd, 'W': W, 'b': b, 'trained_on_half': 1 - h, 'trained_rows': int(tr.sum())}
    return out


def probe_score(model, x, zone: int) -> float:
    """1 minus the probe's softmax probability of ``zone``."""
    z = ((np.asarray(x, float) - model['mu']) / model['sd']) @ model['W'] + model['b']
    z = z - z.max()
    p = np.exp(z)
    p /= p.sum()
    return float(1.0 - p[zone])


def check_rederived(got: dict):
    from experiments import placement_profile as pp
    pp.check_rederived(got)


def check_plant_count(plants: int, skipped: int):
    if (plants, skipped) != (PLANTS, SKIPPED):
        raise SystemExit(f'stopped: matched plants {plants} with {skipped} skipped, not {PLANTS} with {SKIPPED}')


def _auc(p, dp, n, dn, draws, n_docs):
    from experiments import placement_candidates as pc
    from experiments import placement_wide as pw
    from experiments import planted_misplacement as pm
    idx = pm.resample_index(n_docs, draws, pc.RESAMPLE_SEED)
    return pw._auc(p, dp, n, dn, idx)[0]


def part_p(P: dict, S: dict, draws=DRAWS) -> dict:
    doc_ids, nat, plants, plab = P['doc_ids'], P['nat_keys'], P['plant_keys'], P['plab']
    wp, wn = np.asarray(S['W_p'], float), np.asarray(S['W_n'], float)
    dp, dn = np.asarray(S['dp'], int), np.asarray(S['dn'], int)
    if len(wp) != len(plants) or len(wn) != len(nat):
        raise SystemExit('stopped: key order differs from the evaluation')
    kz = keep_and_z(nat, plants, plab)
    pk, nk = kz['plant_keep'], kz['nat_keep']
    recv = len(set(dp[pk].tolist()))
    floor = below_floor(int(pk.sum()), recv)
    main = ceiling(wp, kz['z_plant'], dp, wn, kz['z_nat'], dn, doc_ids, draws,
                   elig=(np.asarray(S['elig_p'], bool), np.asarray(S['elig_n'], bool)))
    read = p_reading(main['diff']['point'], main['diff']['ci95'][0], floor)
    z1 = pk & (kz['z_plant'] == 1)
    z0 = pk & (kz['z_plant'] == 0)
    n_docs = len(doc_ids)
    beside = {'deciding': 'nothing',
              'share_kept_plants_zones_differ': float(z1.sum() / pk.sum()) if pk.sum() else None,
              'W_among_differing': _auc(wp[z1], dp[z1], wn[nk], dn[nk], draws, n_docs) if z1.any() else None,
              'W_among_same': _auc(wp[z0], dp[z0], wn[nk], dn[nk], draws, n_docs) if z0.any() else None,
              'Z_alone': main['E'],
              'W_kept': main['base'], 'W_full': _auc(wp, dp, wn, dn, draws, n_docs),
              'eligible_host': main.pop('eligible')}
    lab_perm = permuted_labels(doc_ids, P['labels_by_doc_par'])
    par_no = S['par_no']
    plab_perm = {kq: lab_perm[(doc_ids[kq[0]], par_no[kq])] for kq in plab}
    kp = keep_and_z(nat, plants, plab_perm)
    perm = ceiling(wp, kp['z_plant'], dp, wn, kp['z_nat'], dn, doc_ids, draws)
    beside['permuted_zones'] = {'seed': PERM_SEED,
                                'share_differing': float(np.nansum(kp['z_plant']) / pk.sum()) if pk.sum() else None,
                                'W_plus_Z_minus_W': perm['diff'], 'W_plus_Z': perm['combo']}
    for kind in ('far', 'near'):
        o = S['other'][kind]
        ko = keep_and_z(nat, o['keys'], plab)
        odp = np.asarray(o['dp'], int)
        f = ceiling(np.asarray(o['W_p'], float), ko['z_plant'], odp, np.asarray(o['W_n'], float), ko['z_nat'], dn,
                    doc_ids, draws)
        beside[f'{kind}_plants'] = {'plants_kept': int(ko['plant_keep'].sum()), 'plants_total': len(o['keys']),
                                    'natives_kept': int(ko['nat_keep'].sum()),
                                    'share_zones_differ': float(np.nanmean(ko['z_plant'])) if ko['plant_keep'].any()
                                    else None, 'W': f['base'], 'W_plus_Z': f['combo'], 'diff': f['diff']}
    pr_p = np.where(pk, np.asarray(S['probe_p'], float), np.nan)
    pr_n = np.where(nk, np.asarray(S['probe_n'], float), np.nan)
    probe = ceiling(wp, pr_p, dp, wn, pr_n, dn, doc_ids, draws)
    beside['without_ceiling_probe'] = {'W': probe['base'], 'W_plus_probe': probe['combo'], 'probe_alone': probe['E'],
                                       'diff': probe['diff']}
    from experiments import placement_profile as pp
    fold = pp.doc_folds(doc_ids)
    items = {'is_plant': np.r_[np.ones(int(pk.sum()), bool), np.zeros(int(nk.sum()), bool)],
             'W': np.r_[wp[pk], wn[nk]], 'Z': np.r_[kz['z_plant'][pk], kz['z_nat'][nk]],
             'Z_permuted': np.r_[kp['z_plant'][pk], kp['z_nat'][nk]],
             'probe': np.r_[pr_p[pk], pr_n[nk]], 'doc': np.r_[dp[pk], dn[nk]],
             'fold': fold[np.r_[dp[pk], dn[nk]]], 'eligible': np.r_[np.asarray(S['elig_p'], bool)[pk],
                                                                   np.asarray(S['elig_n'], bool)[nk]]}
    counts = {'plants_kept': int(pk.sum()), 'natives_kept': int(nk.sum()), 'receiving_documents': recv,
              'left_out': kz['left_out'], 'plants_total': len(plants), 'natives_total': len(nat)}
    return {'reading': read, 'counts': counts,
            'kill': {'W': main['base'], 'W_plus_Z': main['combo'], 'diff_W_plus_Z_minus_W': main['diff'],
                     'diff_bar': DIFF_BAR, 'floor': {'plants': FLOOR_PLANTS, 'receiving_documents': FLOOR_DOCS}},
            'beside': beside, 'rederived': S['rederived']}, items


def p_counts(P: dict) -> dict:
    kz = keep_and_z(P['nat_keys'], P['plant_keys'], P['plab'])
    pk, nk = kz['plant_keep'], kz['nat_keep']
    per_doc = {}
    for j, (k, *_r) in enumerate(P['plant_keys']):
        if pk[j]:
            per_doc[k] = per_doc.get(k, 0) + 1
    return {'plants_matched': P['plants_total'], 'hosts_skipped': P['skipped'], 'plants_kept': int(pk.sum()),
            'natives_kept': int(nk.sum()), 'natives_total': len(P['nat_keys']),
            'receiving_documents': len(per_doc), 'plants_per_document': {str(k): v for k, v in sorted(per_doc.items())},
            'left_out': kz['left_out'], 'labelled_population_paragraphs': len(P['plab'])}


# --- real data (the run) ------------------------------------------------------------------------------------------

def _real_data(root, membership, out):
    """ZP-01's agreed labels (record ``zone_context``'s pins, ``zone_probe``'s functions) and PL-06's population,
    matched draw and keys; ``scores`` is the read's heavy part (lazy)."""
    from experiments import moves_zones as mz
    from experiments import placement_far as pf
    from experiments import placement_matched as pmx
    from experiments import placement_profile as pp
    from experiments import placement_recovery as pl
    from experiments import planted_misplacement as pm
    from experiments import zone_context as zc
    from experiments import zone_probe as zp
    from experiments.membership import read_membership
    from experiments.moves_inventory import _paths
    root = Path(root)
    record, _ = zc.load_record()
    paths = zc.check_inputs(record, root)
    zout = paths['zp01 freeze.json'].parent
    f, _rec, zpaths, zsrc, secs, drawn, wins = zp._setup(root, zout)
    if tuple(zsrc['zones']) + (zp.OTHER,) != zs.ZONES:
        raise SystemExit('stopped: the zone list differs from zone_sequences.ZONES')
    got = zp.collect_labels(zout, wins)
    order = zp.draw_order(drawn)
    _both, agreed = zc.agreed_of(got, order)
    check_label_count(len(agreed))
    area_of = mz.areas_of(zpaths['frame.jsonl'])
    sections, dropped = build_sections(drawn, secs, agreed, area_of, f['halves'])
    _progress(f'labels {len(agreed)}; sections in sequences {len(sections)}, left out {dropped}')
    if sha256(membership) != MEMBERSHIP_SHA256:
        raise SystemExit('stopped: membership sha256 is not PL-06\'s')
    p = _paths(root)
    member = pl._membership(membership)
    idf, gotp, structure, doc_ids = pf._structure_pass(p, member)
    if gotp != pm.EXPECT or len(doc_ids) != 65:
        raise SystemExit(f'stopped: population differs from PL-01: {gotp}')
    keys_per_doc, pop_par = [], {}
    want = set(doc_ids)
    for d, rows in pl._documents(p['frame']):
        if d in want:
            keys, groups = pl._paragraphs(rows, member)
            keys_per_doc.append(keys)
            for key, g in zip(keys, groups):
                for _, r in g:
                    pop_par[r['sentence_id']] = key[1]
    v2 = {r['sentence_id']: r['paragraph'] for r in read_membership(zpaths['membership']) if r['sentence_id'] in pop_par}
    check_paragraph_numbers(pop_par, v2)
    del v2, pop_par
    lab = label_map(agreed)
    plab = population_labels(doc_ids, keys_per_doc, lab)
    par_no = {(k, q): key[1] for k, keys in enumerate(keys_per_doc) for q, key in enumerate(keys)}
    X = np.load(p['vectors'], mmap_mode='r')
    draws = pf.draw_all(structure, 1)
    far, _ = pf.draw_far(structure)
    m = pmx.draw_matched(_ticker(pf._records(p, member, X, doc_ids, None), 'matched draw'), far)
    plants_total = sum(it is not None for row in m['draws'] for it in row)
    nat, matched_keys, near_keys = pp._keys(m['draws'], draws['near'][0], structure)
    far_keys = pp._keys(draws['far'], draws['near'][0], structure)[1]
    P = {'doc_ids': doc_ids, 'nat_keys': nat, 'plant_keys': matched_keys, 'plab': plab, 'skipped': m['skipped'],
         'plants_total': plants_total, 'labels_by_doc_par': lab}

    def scores():
        from experiments import placement_candidates as pc
        from experiments import placement_wide as pw
        pp.read_pl06(Path(out).parent / 'pl06-r313' / 'results.json')
        # the probe of the beside figure: arm B's paragraph means of the agreed paragraphs
        ids = {x: zp.paragraph_ids(secs[x[0]])[x[1]] for x, _ in agreed}
        cv = mz.centred_vectors(zpaths['vectors'], zpaths['frame.jsonl'], {i for v in ids.values() for i in v})
        B = np.array([np.mean([cv[i] for i in ids[x]], axis=0) for x, _ in agreed])
        del cv
        y = [zs.ZONES.index(z) for _, z in agreed]
        models = probe_models(B, y, [f['halves'][x[0][0]] for x, _ in agreed], len(zs.ZONES))
        del B
        probe_n, probe_p = {}, {}
        kept_plants = {}
        for key in matched_keys:
            k, q, h, s = key
            if (k, q) in plab and (k, h) in plab:
                kept_plants.setdefault(k, []).append(key)

        def tap(gen):
            for k, rec in enumerate(gen):
                half = f['halves'][doc_ids[k]] if doc_ids[k] in f['halves'] else None
                for q in pm.hosts(len(rec['centred'])):
                    if (k, q) not in plab:
                        continue
                    for i, x in enumerate(rec['centred'][q]):
                        probe_n[(k, q, i)] = probe_score(models[half], x, plab[(k, q)])
                for (kk, q, h, s) in kept_plants.get(k, []):
                    probe_p[(kk, q, h, s)] = probe_score(models[half], rec['centred'][h][s], plab[(kk, q)])
                yield rec
        eligible = pm._eligible
        um = pw.evaluate(tap(_ticker(pw._records(p, member, X, doc_ids, eligible), 'matched evaluation')),
                         {'far': m['draws']}, {}, idf, kinds=('far',))
        u5 = pw.evaluate(_ticker(pw._records(p, member, X, doc_ids, eligible), 'far and near evaluation'),
                         {'near': [draws['near'][0]], 'far': draws['far']}, {}, idf, kinds=('near', 'far'))
        idx = pm.resample_index(len(doc_ids), pc.DRAWS, pc.RESAMPLE_SEED)
        src = um['far']
        dp, dn = np.array(src['dp'], int), np.array(um['dn'], int)
        Wp, Wn = np.array(src['centred']['W']), np.array(um['nat']['centred']['W'])
        w_auc, _ = pw._auc(Wp, dp, Wn, dn, idx)
        red = {'W': w_auc['auc'], 'plants': len(dp), 'skipped': um['far_skipped'],
               'hits': int(np.sum(src['centred']['hit']))}
        check_rederived(red)
        if len(nat) != len(dn) or len(matched_keys) != len(dp) or len(near_keys) != len(u5['near']['dp']) \
                or len(far_keys) != len(u5['far']['dp']) or list(u5['dn']) != list(um['dn']):
            raise SystemExit('stopped: key order differs from the evaluation')
        return {'W_p': Wp, 'W_n': Wn, 'dp': dp, 'dn': dn,
                'elig_p': np.array(src['elig'], bool), 'elig_n': np.array(um['elig_n'], bool),
                'rederived': {**red, 'W_auc': w_auc},
                'probe_p': np.array([probe_p.get(kk, np.nan) for kk in matched_keys]),
                'probe_n': np.array([probe_n.get(kk, np.nan) for kk in nat]), 'par_no': par_no,
                'other': {kind: {'keys': keys, 'W_p': np.array(u5[kind]['centred']['W']),
                                 'dp': np.array(u5[kind]['dp'], int), 'W_n': np.array(u5['nat']['centred']['W'])}
                          for kind, keys in (('far', far_keys), ('near', near_keys))}}
    return {'sections': sections, 'dropped_sections': dropped, 'labels': len(agreed), 'P': P, 'scores': scores,
            'inputs_sha256': {'membership.jsonl': sha256(membership),
                              **{k: v['sha256'] for k, v in record['inputs'].items() if isinstance(v, dict)}}}


# --- commands -------------------------------------------------------------------------------------------------------

def _code() -> dict:
    from experiments import placement_profile as pp
    from experiments import placement_matched as pmx
    return {Path(m.__file__).name: sha256(m.__file__) for m in (sys.modules[__name__], zs, zsk, pp, pmx)}


def _sequences_payload(sections) -> dict:
    docs = sorted({s['doc_key'] for s in sections})
    kinds = sorted({s['area'] for s in sections}, key=str)
    return {'documents': docs, 'kinds': kinds, 'zones': list(zs.ZONES),
            'sections': [{'doc': docs.index(s['doc_key']), 'kind': kinds.index(s['area']), 'half': s['half'],
                          'pos': s['pos'], 'zones': [zs.ZONES.index(z) for z in s['agreed']['zones']]}
                         for s in sections]}


def _sections_from(payload) -> list:
    return [{'doc_key': payload['documents'][s['doc']], 'area': payload['kinds'][s['kind']], 'half': s['half'],
             'section': str(j), 'pos': s['pos'], 'pars': s['pos'],
             'agreed': {'zones': [zs.ZONES[i] for i in s['zones']]}} for j, s in enumerate(payload['sections'])]


def count_cmd(out, root=None, membership=None, data=None) -> dict:
    out = Path(out)
    if (out / 'count.json').exists():
        raise SystemExit('refused: count has run; once only')
    t0 = time.time()
    data = data or _real_data(root, membership, out)
    check_label_count(data['labels'])
    P = data['P']
    check_plant_count(P['plants_total'], P['skipped'])
    counts = kind_counts(data['sections'])
    read = kinds_read(counts)
    res = {'row': ROW, 'command': 'count', 'labels': data['labels'],
           'part_o': {'sections_in_sequences': len(data['sections']),
                      'sections_left_out_fewer_than_2': data['dropped_sections'],
                      'per_kind': counts, 'kinds_read': read, 'k': len(read),
                      'deciding_level': deciding_level(len(read)) if read else None,
                      'floors': {'documents': MIN_DOCS, 'sections': MIN_SECTIONS}},
           'part_p': p_counts(P), 'inputs_sha256': data.get('inputs_sha256'), 'code_sha256': _code(),
           'seconds': round(time.time() - t0, 1)}
    out.mkdir(parents=True, exist_ok=True)
    seq = _write(out, 'part_o_sequences.json', _sequences_payload(data['sections']))
    res['part_o_sequences_sha256'] = sha256(seq)
    _write(out, 'count.json', res)
    return res


def power_cmd(out, sims=SIMS, sim_draws=SIM_DRAWS, sim_perms=SIM_PERMS) -> dict:
    out = Path(out)
    if not (out / 'count.json').exists():
        raise SystemExit('refused: count has not written count.json')
    if (out / 'power.json').exists():
        raise SystemExit('refused: power has run; once only')
    t0 = time.time()
    c = json.loads((out / 'count.json').read_text(encoding='utf-8'))
    if sha256(out / 'part_o_sequences.json') != c['part_o_sequences_sha256']:
        raise SystemExit('stopped: part_o_sequences.json differs from count\'s')
    sections = _sections_from(json.loads((out / 'part_o_sequences.json').read_text(encoding='utf-8')))
    read = c['part_o']['kinds_read']
    level = c['part_o']['deciding_level']
    res = {'row': ROW, 'command': 'power', 'kinds_read': read, 'deciding_level': level, 'power': {},
           'seconds_per_kind': {}, 'settings': {'sims': sims, 'resamples': sim_draws, 'permutations': sim_perms,
                                                'smoothing': zs.ALPHA, 'bar': POWER_BAR}}
    for kind in read:
        ks = kind_sections(sections, kind)
        t1, last = time.time(), [time.time()]

        def tick(i, kind=kind, t1=t1, last=last):
            if i == 1:
                _progress(f'power {kind}: one set {time.time() - t1:.1f} s; estimate {sims * (time.time() - t1):.0f} s')
            if time.time() - last[0] >= PROGRESS_SECONDS:
                _progress(f'power {kind}: {i} of {sims} sets')
                last[0] = time.time()
        res['power'][kind] = kind_power(ks, kind, level, sims, sim_draws, sim_perms, tick=tick)
        res['seconds_per_kind'][kind] = round(time.time() - t1, 1)
    res['count_sha256'] = sha256(out / 'count.json')
    res['code_sha256'] = _code()
    res['seconds'] = round(time.time() - t0, 1)
    _write(out, 'power.json', res)
    return res


def read_cmd(out, root=None, membership=None, data=None, draws=DRAWS) -> dict:
    out = Path(out)
    if not (out / 'power.json').exists():
        raise SystemExit('refused: power has not written power.json')
    if (out / 'results.json').exists():
        raise SystemExit('refused: read has run; once only')
    t0 = time.time()
    c = json.loads((out / 'count.json').read_text(encoding='utf-8'))
    pw_ = json.loads((out / 'power.json').read_text(encoding='utf-8'))
    if pw_['count_sha256'] != sha256(out / 'count.json'):
        raise SystemExit('stopped: count.json differs from the one power read')
    data = data or _real_data(root, membership, out)
    check_label_count(data['labels'])
    if _json(_sequences_payload(data['sections'])) != json.loads(
            (out / 'part_o_sequences.json').read_text(encoding='utf-8')):
        raise SystemExit('stopped: the rebuilt sequences differ from count\'s')
    if _json(p_counts(data['P'])) != c['part_p']:
        raise SystemExit('stopped: the rebuilt part P counts differ from count\'s')
    sections = data['sections']
    read = c['part_o']['kinds_read']
    level = c['part_o']['deciding_level']
    kinds, kind_docs = {}, {}
    for kind in read:
        kf = kind_figures(kind_sections(sections, kind), level, draws)
        kind_docs[kind] = kf['docs']
        kinds[kind] = {'figures': kf['figures'], 'after_first': kf['after_first'],
                       'reading': kind_reading(kind, kf['figures'], pw_['power'][kind], level)}
    part_o = {'reading': part_o_reading({k: v['reading'] for k, v in kinds.items()}),
              'kinds': kinds, 'kinds_read': read, 'deciding_level': level,
              'beside': part_o_beside(sections, read, level, kind_docs, draws)}
    _progress('part O done; part P')
    pres, items = part_p(data['P'], data['scores'](), draws)
    np.savez(out / 'part_p_items.npz', **items)
    results = {'row': ROW, 'decision': 'D-054', 'command': 'read',
               'built_by': 'LLM-built zones agreed by two readers; machine-computed figures; no expert judgment',
               'readings': {'order': part_o['reading'],
                            'order_per_kind': {k: v['reading']['label'] for k, v in kinds.items()},
                            'placement': pres['reading']['reading']},
               'part_o': part_o, 'part_p': pres, 'limits': LIMITS,
               'count_sha256': sha256(out / 'count.json'), 'power_sha256': sha256(out / 'power.json'),
               'part_o_sequences_sha256': sha256(out / 'part_o_sequences.json'),
               'part_p_items_sha256': sha256(out / 'part_p_items.npz'),
               'inputs_sha256': data.get('inputs_sha256'), 'code_sha256': _code(),
               'settings': {'permutations': PERMS, 'resamples': draws, 'seed': SEED, 'perm_seed': PERM_SEED,
                            'resample_seed_p': 20261209, 'fold_seed_p': 20261213, 'diff_bar': DIFF_BAR},
               'seconds': round(time.time() - t0, 1)}
    path = _write(out, 'results.json', results)
    (out / 'results.json.sha256').write_text(f'{sha256(path)}  results.json\n', encoding='utf-8')
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('count', 'read'):
        s = sub.add_parser(name)
        s.add_argument('--root', required=True)
        s.add_argument('--membership', required=True)
        s.add_argument('--out', required=True)
    s = sub.add_parser('power')
    s.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'count':
        res = count_cmd(a.out, a.root, a.membership)
    elif a.cmd == 'power':
        res = power_cmd(a.out)
    else:
        res = read_cmd(a.out, a.root, a.membership)
        res = {'readings': res['readings'], 'results_sha256': sha256(Path(a.out) / 'results.json')}
    print(json.dumps(_json(res), indent=1))


if __name__ == '__main__':
    main()
