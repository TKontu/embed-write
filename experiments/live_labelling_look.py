"""Exploratory look for docs/discovery/live-labelling-evaluation-r313.md (R313, part 243). Not a frozen row.

Caller: its own command line, unwired by design; nothing imports it and no row reads its output::

    gq run -c cpu:4 -e 4m -n "..." -- env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        python -m experiments.live_labelling_look

No request to any model. It reads MV-20's, MV-27's and MV-28's stored labels and journals and the stored vectors
through ``move_probe``'s own loaders (which check the digests), refits MV-31's arms B and C with its folds to get their
probabilities, and prints aggregates only: no text, title or document id. It opens nothing of MV-32. Every figure it
prints counts as seen (D-034) and is listed in the evaluation. Post hoc throughout; labels are those of language
models. Memory as ``move_probe.read`` (about 300 MB); the vectors of the 4,153 sentences stay in memory.
"""
import collections, datetime, json
import numpy as np
from experiments import move_probe as mp, moves_targets as mt, moves_zones as mz, moves_inventory as mi
from experiments import public_roles_fit as fit
from experiments.move_windows import MOVES
C = collections.Counter
freezes = mp.load_freezes()
rows, sizes, paths = mp.population(freezes)
X = mp.vectors_of(rows, paths)
mp.label_rows(rows, mp.stored_labels(freezes, sizes))
labels, kept, counts = mp.choose(rows)
print('counts', {k: counts[k] for k in ('sentences', 'agreed', 'labelled', 'documents')})
place = np.array([r['place'] for r in rows])
fold = mp.folds([r['doc'] for r in rows], labels)
of = np.array([fold[r['doc']] for r in rows]); y = np.array([-1 if x is None else kept.index(x) for x in labels])
P = {}
for arm, A in dict(B=X, C=np.hstack([place, X])).items():
    pr = np.zeros((len(rows), len(kept)))
    for k in range(mp.FOLDS):
        tr, te = (of != k) & (y >= 0), of == k
        a, b = mp.standardised(A[tr], A[te]); W, bias, info = fit.minimise(a, y[tr], len(kept))
        z = b @ W + bias; z -= z.max(1, keepdims=True); e = np.exp(z); pr[te] = e / e.sum(1, keepdims=True)
    P[arm] = pr
    g = pr.argmax(1); lab = y >= 0
    print(arm, 'kappa', round(mi.kappa([kept[i] for i in g[lab]], [kept[i] for i in y[lab]]), 4), 'acc', round((g[lab] == y[lab]).mean(), 4))
M = np.array([kept.index(r['M']) if r['M'] in kept else -1 for r in rows]); D = np.array([kept.index(r['D']) if r['D'] in kept else -1 for r in rows])
docs = np.array([r['doc'] for r in rows])
def auc(score, pos):
    s = np.asarray(score, float); pos = np.asarray(pos, bool); o = s.argsort(); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # ties
        m = s == v
        if m.sum() > 1: r[m] = r[m].mean()
    n1, n0 = pos.sum(), (~pos).sum(); return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
for arm in 'BC':
    pr = P[arm]; g = pr.argmax(1); conf = pr.max(1); lab = y >= 0
    print(f'--- arm {arm}: mean confidence on agreed {conf[lab].mean():.3f}, accuracy {(g[lab]==y[lab]).mean():.3f}')
    # reliability
    bins = [0, .3, .4, .5, .6, .7, .8, .9, 1.01]
    for lo, hi in zip(bins, bins[1:]):
        m = lab & (conf >= lo) & (conf < hi)
        if m.sum(): print(f'  conf [{lo:.1f},{hi:.1f}) n={m.sum():5d} share={m.sum()/lab.sum():.3f} acc={(g[m]==y[m]).mean():.3f}')
    order = np.argsort(-conf[lab]); gl, yl = g[lab][order], y[lab][order]
    print('  coverage -> accuracy, kappa on covered (agreed sentences, n=%d)' % lab.sum())
    for cov in (.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.):
        n = int(round(cov * len(gl))); print(f'   cov {cov:.2f} n={n:5d} acc={(gl[:n]==yl[:n]).mean():.3f} kappa={mi.kappa(gl[:n].tolist(), yl[:n].tolist()):.3f} thr={conf[lab][order][n-1]:.3f}')
    cum = np.cumsum(gl == yl) / np.arange(1, len(gl) + 1)
    for bar in (.95, .9, .85, .8, .7):
        ok = np.where((cum >= bar) & (np.arange(1, len(gl) + 1) >= 50))[0]; print(f'   largest coverage with accuracy >= {bar}: {((ok.max()+1)/len(gl)) if len(ok) else 0:.3f}')
    both = (M >= 0) & (D >= 0); settled = both & (M == D)
    print(f'  all sentences with a kept move from both readers n={both.sum()}: AUC of confidence for readers-agree vs differ = {auc(conf[both], settled[both]):.3f}')
    o2 = np.argsort(-conf[both]); gm = (g[both] == M[both])[o2]; gd = (g[both] == D[both])[o2]; md = (M[both] == D[both])[o2]
    for cov in (.1, .2, .3, .5, 1.):
        n = int(round(cov * both.sum())); print(f'   cov {cov:.2f} n={n}: probe=M {gm[:n].mean():.3f} probe=D {gd[:n].mean():.3f} M=D {md[:n].mean():.3f}')
    # document-bootstrap interval of selective accuracy at 20% and 30%
    rng = np.random.default_rng(7); ids = sorted(set(docs[lab])); dl = docs[lab][order]
    for cov in (.2, .3):
        n = int(round(cov * len(gl))); hit = (gl[:n] == yl[:n]); dd = dl[:n]; per = {d: (hit[dd == d].sum(), (dd == d).sum()) for d in ids}
        s = []
        for _ in range(2000):
            pick = rng.integers(0, len(ids), len(ids)); a = sum(per[ids[i]][0] for i in pick); b = sum(per[ids[i]][1] for i in pick); s.append(a / b if b else np.nan)
        print(f'   cov {cov}: accuracy 95% doc-bootstrap interval {np.nanpercentile(s,[2.5,97.5]).round(3).tolist()}; documents contributing {sum(1 for d in ids if per[d][1])}')
    # per-move precision in the top 30%
    n = int(round(.3 * len(gl))); print('   top-30% predicted-move counts / precision:', {kept[k]: (int((gl[:n]==k).sum()), round(float((yl[:n][gl[:n]==k]==k).mean()),3) if (gl[:n]==k).sum() else None) for k in range(len(kept))})

# ---- MV-20 with L
f20 = freezes['MV-20']; outcomes = {}; times = collections.defaultdict(dict)
for l in open(mt.OUT / 'requests.jsonl'):
    e = json.loads(l)
    if e['event'] == 'outcome': outcomes[e['arm'], e['job']] = e['labels']
    times[e['arm'], e['job']].setdefault(e['event'], []).append(e['at'])
by = collections.defaultdict(list)
for i, r in enumerate(rows):
    if r['source'] == 'MV-20': by[r['section']].append(i)
job = 0; L = {}; chunk_of = {}; jobinfo = []
for key in map(tuple, f20['main']):
    idx = sorted(by[key], key=lambda i: rows[i]['at']); n = len(idx)
    for ci, (a, b) in enumerate(mz.chunks(n, 5)):
        got = outcomes.get(('L', job)); 
        jobinfo.append((job, key, ci, b - a, n))
        if got is None: got = [None] * (b - a)
        assert len(got) == b - a
        for i, lab in zip(idx[a:b], got): L[i] = lab; chunk_of[i] = ci
        job += 1
print('L jobs replayed', job, 'declared', f20['jobs'].get('L'))
i20 = sorted(L); Lk = np.array([kept.index(L[i]) if L[i] in kept else -1 for i in i20]); i20 = np.array(i20)
m, d, yy = M[i20], D[i20], y[i20]
print('MV-20 n', len(i20), 'L==M', (Lk == m).mean().round(3), 'L==D', (Lk == d).mean().round(3), 'M==D', (m == d).mean().round(3))
print('kappa LM', round(mi.kappa(Lk.tolist(), m.tolist()), 3), 'LD', round(mi.kappa(Lk.tolist(), d.tolist()), 3), 'MD', round(mi.kappa(m.tolist(), d.tolist()), 3))
ag = yy >= 0
print('agreed(M,D) n', ag.sum(), 'L == agreed', (Lk[ag] == yy[ag]).mean().round(3), 'kappa', round(mi.kappa(Lk[ag].tolist(), yy[ag].tolist()), 3))
allthree = (Lk == m) & (m == d) & (m >= 0); print('all three same', allthree.mean().round(3), ' L agrees with at least one', ((Lk == m) | (Lk == d)).mean().round(3))
# per move: when L says X, share agreed(M,D)==X among agreed; and among all, share where at least one cloud reader says X
print('per L label: n, share both cloud readers gave it, share at least one gave it')
for k, name in enumerate(kept):
    s = Lk == k; print(f'  {name:10s} n={s.sum():4d} both={((m==k)&(d==k))[s].mean():.3f} one+={((m==k)|(d==k))[s].mean():.3f}')
# positions
pl = place[i20]; first_p, last_p = pl[:, 2] == 1, pl[:, 3] == 1
cat = np.where(first_p & last_p, 'single', np.where(first_p, 'first', np.where(last_p, 'last', 'inner')))
print('L vs agreed(M,D) by place in paragraph (agreed sentences):')
for c in ('single', 'first', 'inner', 'last'):
    s = ag & (cat == c); print(f'  {c:7s} n={s.sum():4d} L==agreed {(Lk[s]==yy[s]).mean():.3f}   | all sentences n={(cat==c).sum()} L==D {(Lk==d)[cat==c].mean():.3f} M==D {(m==d)[cat==c].mean():.3f}')
# boundaries: neighbour in section (reading order) with agreed label differing
sec = [rows[i]['section'] for i in i20]; at = [rows[i]['at'] for i in i20]
pos = {(s, a): j for j, (s, a) in enumerate(zip(sec, at))}
def nb(j, dlt): return pos.get((sec[j], at[j] + dlt))
kind = []
for j in range(len(i20)):
    if not ag[j]: kind.append('unsettled'); continue
    ns = [nb(j, -1), nb(j, 1)]; st = []
    for n_ in ns:
        if n_ is None: st.append('edge')
        elif not ag[n_]: st.append('uns')
        else: st.append('same' if yy[n_] == yy[j] else 'diff')
    kind.append('boundary' if 'diff' in st else 'next-to-unsettled' if 'uns' in st else 'inside-run')
kind = np.array(kind)
print('L vs agreed(M,D) by neighbourhood of the agreed labels:')
for c in ('inside-run', 'boundary', 'next-to-unsettled'):
    s = kind == c; print(f'  {c:18s} n={s.sum():4d} L==agreed {(Lk[s]==yy[s]).mean():.3f}  probeB==agreed {(P["B"][i20].argmax(1)[s]==yy[s]).mean():.3f}')
# unsettled next to boundary? share of M!=D sentences by whether neighbours (D labels) differ from each other
print('share of sentences where M and D differ:', (m != d).mean().round(3))
# adjacency of labels
for name, v in (('L', Lk), ('M', m), ('D', d)):
    same = tot = iso = 0
    for j in range(len(i20)):
        n1 = nb(j, 1); p1 = nb(j, -1)
        if n1 is not None: tot += 1; same += v[j] == v[n1]
        if n1 is not None and p1 is not None and v[p1] == v[n1] != v[j]: iso += 1
    print(f'  {name}: neighbouring pairs {tot}, same label {same/tot:.3f}; one-sentence runs between two of one other move {iso}')
# copy-previous predictor on agreed labels
prev = [(yy[j], yy[nb(j, -1)]) for j in range(len(i20)) if ag[j] and nb(j, -1) is not None and ag[nb(j, -1)]]
print('copy-previous on agreed labels: n', len(prev), 'acc', np.mean([a == b for a, b in prev]).round(3), 'kappa', round(mi.kappa([a for a, b in prev], [b for a, b in prev]), 3))
# smoothing
def smooth(v, within_par):
    out = v.copy(); flips = 0
    for j in range(len(v)):
        p1, n1 = nb(j, -1), nb(j, 1)
        if p1 is None or n1 is None: continue
        if within_par and (first_p[j] or last_p[j]): continue
        if v[p1] == v[n1] != v[j] and v[p1] >= 0: out[j] = v[p1]; flips += 1
    return out, flips
for wp in (True, False):
    print('smoothing one-sentence runs,', 'inside a paragraph only' if wp else 'anywhere in the section')
    for name, v, others in (('L', Lk, (('M', m), ('D', d))), ('M', m, (('D', d), ('L', Lk))), ('D', d, (('M', m), ('L', Lk)))):
        sv, fl = smooth(v, wp); ch = sv != v
        txt = f'  {name}: flipped {fl}'
        for on, o in others:
            txt += f' | vs {on}: kappa {mi.kappa(v.tolist(), o.tolist()):.3f} -> {mi.kappa(sv.tolist(), o.tolist()):.3f}, flips to agree {int(((sv==o)&(v!=o))[ch].sum())}, away {int(((sv!=o)&(v==o))[ch].sum())}'
        print(txt)
    sv, fl = smooth(Lk, wp); ch = (sv != Lk) & ag
    print(f'  L vs agreed(M,D): {(Lk[ag]==yy[ag]).mean():.3f} -> {(sv[ag]==yy[ag]).mean():.3f}; flips on agreed sentences {ch.sum()}, to right {int(((sv==yy)&ch).sum())}, from right {int(((Lk==yy)&ch).sum())}')
# probe as a flag on L
gB = P['B'][i20].argmax(1); cB = P['B'][i20].max(1); same = gB == Lk
print('probe B agrees with L on', same.mean().round(3))
print('  L==D when probe agrees', (Lk == d)[same].mean().round(3), 'when not', (Lk == d)[~same].mean().round(3), '| L==M', (Lk == m)[same].mean().round(3), (Lk == m)[~same].mean().round(3))
print('  on agreed sentences: L==agreed when probe agrees', (Lk == yy)[ag & same].mean().round(3), 'n', (ag & same).sum(), 'when not', (Lk == yy)[ag & ~same].mean().round(3), 'n', (ag & ~same).sum())
pL = P['B'][i20][np.arange(len(i20)), np.clip(Lk, 0, None)]
print('  AUC of probe probability of L\'s label for L==D:', round(auc(pL, Lk == d), 3), ' for L==M:', round(auc(pL, Lk == m), 3), ' for L in {M,D}:', round(auc(pL, (Lk == m) | (Lk == d)), 3))
o = np.argsort(pL)
for fr in (.1, .2, .3, .5):
    n = int(fr * len(o)); lo, hi = o[:n], o[n:]
    print(f'   flag the {fr:.0%} of L labels the probe likes least: L==D among flagged {(Lk==d)[lo].mean():.3f}, among the rest {(Lk==d)[hi].mean():.3f}; catches {((Lk!=d)[lo].sum()/(Lk!=d).sum()):.3f} of L!=D')
# cascade: probe label where confident, else L
print('cascade on MV-20 (probe label kept where its confidence is in the top share, else L):')
oc = np.argsort(-cB)
for cov in (0, .1, .2, .3, .5, 1.):
    n = int(round(cov * len(oc))); cas = Lk.copy(); cas[oc[:n]] = gB[oc[:n]]
    print(f'   probe share {cov:.1f}: kappa with M {mi.kappa(cas.tolist(), m.tolist()):.3f}, with D {mi.kappa(cas.tolist(), d.tolist()):.3f}; ==agreed {(cas[ag]==yy[ag]).mean():.3f}; probe==L on its share {(gB[oc[:n]]==Lk[oc[:n]]).mean() if n else float("nan"):.3f}')
# timing
def ts(s): return datetime.datetime.strptime(s, '%Y-%m-%dT%H:%M:%S%z')
for arm in ('L', 'C', 'M', 'D'):
    du = []; per = []
    for (a, j), ev in times.items():
        if a != arm or 'outcome' not in ev: continue
        t0 = ts(ev['sent'][0]); t1 = ts(ev['outcome'][-1]); du.append((t1 - t0).total_seconds())
    du = np.array(du); allt = [ts(x) for (a, j), ev in times.items() if a == arm for v in ev.values() for x in v]
    print(f'timing {arm}: jobs {len(du)} mean {du.mean():.2f}s median {np.median(du)} p90 {np.percentile(du,90)} max {du.max()} counts {dict(sorted(C(du.tolist()).items()))} wall {(max(allt)-min(allt)).total_seconds()}s')
du = {j: (ts(times['L', j]['outcome'][-1]) - ts(times['L', j]['sent'][0])).total_seconds() for j, *_ in jobinfo if 'outcome' in times['L', j]}
bci = collections.defaultdict(list)
for j, key, ci, w, n in jobinfo:
    if j in du: bci[min(ci, 4)].append(du[j])
print('L seconds by chunk index in section (4 = 4 and later):', {k: (len(v), round(float(np.mean(v)), 2)) for k, v in sorted(bci.items())})
secn = np.array([n for j, key, ci, w, n in jobinfo if ci == 0]); print('MV-20 sections: sentences per section quantiles', np.percentile(secn, [0, 25, 50, 75, 100]).tolist(), 'sections with <=12', (secn <= 12).sum(), '<=15', (secn <= 15).sum(), '<=20', (secn <= 20).sum())
big = [du[j] for j, key, ci, w, n in jobinfo if j in du and n >= 30]; small = [du[j] for j, key, ci, w, n in jobinfo if j in du and n <= 15]
print('L mean seconds per request: sections of >=30 sentences', round(float(np.mean(big)), 2), len(big), '; <=15', round(float(np.mean(small)), 2), len(small))
# design effect
rng = np.random.default_rng(11)
def deff(hit, dd):
    hit = np.asarray(hit, float); ids = sorted(set(dd)); a = np.array([hit[dd == i].sum() for i in ids]); b = np.array([(dd == i).sum() for i in ids])
    pick = rng.integers(0, len(ids), (4000, len(ids))); s = a[pick].sum(1) / b[pick].sum(1); p = hit.mean()
    return p, s.std(), np.sqrt(p * (1 - p) / len(hit)), (s.std() ** 2) / (p * (1 - p) / len(hit))
dd = docs[i20]
for name, hit in (('L==D', Lk == d), ('L==M', Lk == m), ('M==D', m == d)):
    p, sb, sn, de = deff(hit, dd); print(f'design effect {name}: p={p:.3f} doc-bootstrap se {sb:.4f} binomial se {sn:.4f} deff {de:.2f} (mean cluster {len(hit)/len(set(dd)):.1f})')
p, sb, sn, de = deff((Lk == yy)[ag], dd[ag]); print(f'design effect L==agreed on agreed: p={p:.3f} se {sb:.4f} vs {sn:.4f} deff {de:.2f}')
print('shares of L labels on MV-20:', {kept[k]: round(float((Lk == k).mean()), 3) for k in range(len(kept))})
# ---- counts for the draft rows and interval widths
import math
fr = freezes
for src in ('MV-20', 'MV-27'):
    rs = [r for r in rows if r['source'] == src]; secs = collections.Counter(r['section'] for r in rs)
    pars = sum(r['place'][2] == 1 for r in rs); per = collections.Counter()
    cur = None
    words = sum(math.exp(r['place'][6]) for r in rs)
    print(src, 'sections', len(secs), 'sentences', len(rs), 'paragraphs with a frame sentence', int(pars), 'one-sentence paragraphs', int(sum(r['place'][2] == 1 and r['place'][3] == 1 for r in rs)), 'words in frame sentences', round(words), 'chunks of 5:', sum(math.ceil(n / 5) for n in secs.values()))
    if src == 'MV-27':
        seen = set(); first = []
        for row in fr['MV-27']['sections']:
            k = tuple(row['section'])
            if k[0] not in seen: seen.add(k[0]); first.append(k)
        f = [r for r in rs if r['section'] in set(first)]
        print('  first section per document:', len(first), 'sentences', len(f), 'paragraphs', int(sum(r['place'][2] == 1 for r in f)))
    if src == 'MV-20':
        order = [tuple(k) for k in fr['MV-20']['main']]; n = [secs[k] for k in order]
        short = [x for x in n if x <= 20]; print('  sections of at most 20 sentences:', len(short), 'their sentences', sum(short), 'sizes in drawn order', short)
def wilson(k, n, z=1.96):
    p = k / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); d = 1 + z * z / n
    return round((c - h) / d, 3), round((c + h) / d, 3)
for n in (6, 10, 11, 15, 16, 26, 27, 39, 44, 60, 63, 75, 87, 100, 150, 300):
    print(n, {p: wilson(round(p * n), n) for p in (.6, .7, .8, .9)}, 'deff1.4 at .7/.8:', wilson(round(.7 * n / 1.4), round(n / 1.4)), wilson(round(.8 * n / 1.4), round(n / 1.4)))
for a, b in ((75, 75), (87, 63), (44, 31)):
    print('difference of two shares', a, b, 'se at .85/.65', round(math.sqrt(.85 * .15 / a + .65 * .35 / b), 3), 'smallest gap with lower end above 0 ~', round(1.96 * math.sqrt(.8 * .2 / a + .7 * .3 / b), 3))
