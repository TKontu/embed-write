"""Ceiling, label split and marks in reach for the support anchor (EP-19, EP-20, D-027). Figures are LLM-built.

Two ceilings are shown. The main one is a probe on the full masked vectors whose ridge penalty is chosen by inner
folds of whole documents inside each training part; readings follow it. The older one, on 30 components, stays for
comparison. Only the label "citations and notes" is read for help; the rest is description.

Anchor audit 1 found that the support test of ``epistemic_anchor`` could hardly have shown help for any
score. This module adds the missing yardstick: a probe trained on the authors' marks themselves, whole
documents held out. Where the probe fails the "helps" rule, a "no" for a dimension says nothing about the
dimension. It then splits the label (outside source, pointer to the document's own parts) and asks whether a
mark in reach of a sentence, not in it, goes with the scores. Callers, in this order::

    python -m experiments.epistemic_support freeze --out OUT --anchor DIR --pairs DIR --converted DIR
    python -m experiments.epistemic_support run    --out OUT

``--anchor`` is the output of a finished ``epistemic_anchor`` run; its ``freeze.json`` names the other inputs
and the version of the marker lexicon (an anchor freeze without one is refused).
``--pairs`` must hold the same pairs as that run. ``--converted`` is the folder of cleaned documents that the
frame was made from. ``run`` refuses when anything differs from ``freeze.json``.

Unwired by design until the anchor is run again on the directions of EP-17 (rows EP-16, EP-17). Experiment code, no
flag. Output is private.

Memory: texts are streamed, one document at a time; only the texts of the samples are held. Stored vectors
are memory-mapped and checked in blocks. The vectors of one sample are held at once (``held`` in the result).
The main ceiling holds working copies beside them: the training part (0.9 of the sample), the inner training part
(0.72), its standardised form (0.72) and a weighted form of that (0.72). So at most about five times ``held`` rows,
counting the two sides of matched pairs before they are joined.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import groupby
import json
from pathlib import Path
import time

import numpy as np

from experiments import epistemic_anchor as ea
from experiments import epistemic_corpus as ec
from experiments import epistemic_directions as ed
from experiments import epistemic_frame as ef
from experiments import epistemic_stats as es
from experiments.annotation_sample import _sections, document_sentences

CODE = ('experiments/epistemic_support.py', 'experiments/epistemic_frame.py', 'experiments/epistemic_units.py',
        'experiments/annotation_sample.py', 'service/segment.py')
MAIN, OLD, COMPONENTS = 'full vectors', 30, (10, 30, 100)
PENALTIES, INNER, INNER_SEED = (100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0), 5, ea.SEED + 3
READ_FOR_HELP = 'citations and notes'
KNOWN_SHARE, NEAR = 0.90, 2
GROUP_PAIRS, GROUP_DOCUMENTS, GROUP_WIDTH, GROUP_MARKED = 100, 10, 0.20, 50
SIZE_CALIPER = 0.20
OUTSIDE = ('footnote_punct', 'footnote_word', 'citation_number', 'citation_year')
TOGETHER = 'headline together'
CANNOT_TELL = 'cannot be told from this label'
CAUTION = ('**An unmarked sentence is not proof of an unsupported claim. These figures say how well a score goes '
           'with the authors\' marks. This is not critic performance.**')

KNOWN = (
    'Known before the freeze, so nothing about the labels or the ceilings is blind: every figure of the runs anchor-r313 '
    'and support-r313, and anchor audits 1 and 2. Audit 2 gives, for citations and notes, full vectors and a penalty '
    'chosen by inner document folds, a gain of +0.032 (0.002 to 0.062) and +0.027 (0.002 to 0.061) within documents, '
    'failing the rule by under 0.001 on the interval over random directions; with a fixed penalty of 3,000 or 10,000 it '
    'passes. The grid, the inner folds, the choice rule and the seed of the main ceiling were written with those '
    'figures known and before this module had made any figure with them. The sentences and marks of a later run on the '
    'same frame are the same, so only figures of new directions can be new there.')
EXPECTED = {
    'ceiling': 'For citations and notes a gain near +0.03 of the main ceiling, as in audit 2. Whether it passes the rule is '
        'open: the audit\'s own recipe fell on the edge. The 30 components fail narrowly, as in support-r313.',
    'split': 'No dimension is expected to help on citations and notes. The other labels are description.',
    'reach': 'The old ceiling found nothing and 23 probes of audit 2 failed, so a stop at the ceiling is expected.'}
DEFINITIONS = {
    'caution': CAUTION.strip('*'),
    'taken_over': 'Sentences, marks, label, masking, matched pairs, natural sample, baseline, folds, penalty, document '
        'bootstrap, the "helps" rule and the version of the marker lexicon are those of the anchor run, by its code and its '
        'freeze.',
    'same_as_anchor': 'Inputs, rules, settings and definitions must equal the freeze of the anchor run. Other code files '
        'may have changed since; they are listed, and the largest difference between the figures of the whole '
        'label here and in the anchor run (matched AUC, baseline, headline and gains) is reported.',
    'probe_main': f'The main ceiling ("{MAIN}"): ridge logistic regression on all columns of the masked vectors, '
        f'standardised on the training part, {ea.FOLDS} folds of whole documents. The penalty is chosen inside each '
        f'training part from {", ".join(f"{p:,.0f}" for p in PENALTIES)}: {INNER} inner folds of whole documents (seed '
        f'{INNER_SEED}), standardised again on each inner training part; the penalty with the lowest mean log loss over all '
        'inner held-out sentences is taken, at a tie the larger one. Then the probe is fitted with it on the whole '
        f'training part. Baseline columns keep the penalty {ea.RIDGE} they have in the baseline alone, so a very strong '
        'penalty leads back to the baseline. The held-out documents take no part in any choice.',
    'probe_old': f'Beside it, for comparison with support-r313: the same regression with penalty {ea.RIDGE} on the first '
        f'{OLD} principal components ({COMPONENTS[0]} and {COMPONENTS[-1]} too). Penalty {ea.RIDGE} on {OLD} components is '
        'in effect no regularisation, so a fail of this probe can be its own and not the label\'s. It decides nothing.',
    'ceiling_matched': 'Matched AUC of the held-out probe, trained on the matched sentences of the other documents. '
        'No baseline is in it: the pairs are alike in length and place.',
    'ceiling_gain': 'On the natural sample: baseline and vectors (or components) in one probe, against the baseline alone, the '
        'baseline with random directions (as many as headline dimensions) and the baseline with the marker scores '
        'of the headline dimensions.',
    'ceiling_passes': 'The main ceiling meets the "helps" rule of the anchor run: pooled gain over the '
        f'baseline at least {ea.GAIN}; intervals of the pooled gains over baseline, random and markers above 0; '
        'interval of the gain over the baseline within documents above 0.',
    'not_a_bound': 'A ceiling is what one linear probe learns from this many marks. No ceiling here is an upper bound: more '
        'data, another penalty or another model may reach more.',
    'read_for_help': f'Only the label "{READ_FOR_HELP}" is read for help. The whole label, the pointers and the marks in '
        'reach (two sentences or paragraph) are shown as description: they are no longer tests of help, whatever '
        'their ceilings do (anchor audit 2).',
    'dimensions': 'By the same rule: the headline dimensions together (as in the anchor run), and every dimension '
        'alone against as many random directions and its own marker score. A dimension without a marker score in the '
        'lexicon version has no gain over markers; its rule leaves that condition out and its reading says so.',
    'reading': f'For {READ_FOR_HELP}. helps: the rule is met. does not help: it is not met and the main ceiling passes. '
        f'{CANNOT_TELL}: it is not met and the main ceiling does not pass either.',
    'split': f'{READ_FOR_HELP} (called outside in support-r313): at least one citation or note (' + ', '.join(OUTSIDE)
        + '). pointer: only pointers to the '
        'document\'s own tables, figures, annexes or sections. Pairs go with their supported sentence. In the natural '
        'sample the marked sentences of the other group are left out. What a note says was never read; it can hold a '
        'remark and no source.',
    'too_small': f'A group gets a matched figure from {GROUP_PAIRS} pairs in {GROUP_DOCUMENTS} documents on, if fair coins '
        f'on its pairs give an interval narrower than {GROUP_WIDTH}; and a prediction from {GROUP_MARKED} marked '
        f'sentences in {GROUP_DOCUMENTS} documents on. The whole label keeps the limit of the anchor run ({ea.WIDTH}).',
    'paragraphs': 'Paragraphs are blocks between blank lines of the cleaned document. The frame code (split_merged) '
        'also ends a block where it finds a sentence end that the splitter may miss. In a document where it finds '
        'nothing more to cut, a block edge at which it would have cut is therefore not known to be a paragraph edge. '
        'A sentence has a known paragraph when no edge of its block is of that kind. Paragraphs are used when at '
        f'least {KNOWN_SHARE:.0%} of the frame sentences have a known one.',
    'neighbours': f'Otherwise: the sentences at most {NEAR} places before or after it in the cleaned document, under '
        'the same heading. Places count sentences that the frame dropped; their marks are not looked at.',
    'in_reach': 'Only sentences with no mark of their own (plain). In reach: another sentence of its paragraph (or '
        'neighbourhood) is supported. None: there is at least one other sentence, and all are plain. In neither '
        'group: a lone sentence, and one beside an excluded sentence but no supported one.',
    'size': 'Number of sentences of the paragraph (or neighbourhood) that are in the frame, with the sentence itself. '
        'A larger one has more chances to hold a mark.',
    'reach_matching': f'As in the anchor run (at most {ea.PER_DOCUMENT} per document, log words within {ea.LENGTH_CALIPER}, '
        f'place within {ea.POSITION_CALIPER}), and log size within {SIZE_CALIPER}, which is equal size up to five.',
    'reach_prediction': f'Natural sample as in the anchor run, with in reach in the place of supported: documents with at '
        f'least {ea.USES_MARKS} such sentences, at most {ea.NATURAL} of each. The baseline also has log size.',
    'reach_order': f'Counts first. Stop when fair coins on the pairs give an interval of {ea.WIDTH} or more. Then the '
        'main ceiling. When it does not pass: stop, without any dimension figure.'}


# --- the ceiling ------------------------------------------------------------------------------------

def probe(X, y, doc, k, base=None) -> np.ndarray:
    """Held-out probe on ``k`` components (and ``base``); all of it is fitted on the training documents."""
    out = np.empty(len(y))
    for train, test in ea.folds(doc):
        part = X[train].astype(float)
        mean = part.mean(axis=0)
        part -= mean
        basis = np.linalg.eigh(part.T @ part)[1][:, ::-1][:, :k]
        columns = (X - mean) @ basis
        if base is not None:
            columns = np.column_stack([base, columns])
        centre, sd = columns[train].mean(axis=0), columns[train].std(axis=0)
        Z = np.column_stack([np.ones(len(X)), (columns - centre) / np.where(sd > 0, sd, 1)])
        out[test] = Z[test] @ ea.fit_logistic(Z[train], y[train].astype(float))
    return out


def _fit(X, y, base, penalty):
    """Scores for new (vectors, baseline) by one ridge fit on (X, base), standardised on it."""
    def columns(V, b):
        return np.column_stack([np.ones(len(V)), *([] if b is None else [b]), V])
    Z = columns(X, base)
    mean, sd = Z.mean(axis=0), Z.std(axis=0)
    mean[0], sd[sd == 0] = 0, 1
    Z -= mean
    Z /= sd
    ridge = np.full(Z.shape[1] - 1, penalty)
    ridge[:len(ridge) - X.shape[1]] = ea.RIDGE
    beta = ea.fit_logistic(Z, y.astype(float), ridge)
    return lambda V, b: (columns(V, b) - mean) / sd @ beta


def choose_penalty(X, y, doc, base=None) -> float:
    """The penalty with the lowest held-out log loss over inner folds of whole documents; ties: the larger."""
    loss = np.zeros(len(PENALTIES))
    for train, test in ea.folds(doc, INNER, INNER_SEED):
        mine, theirs = (None, None) if base is None else (base[train], base[test])
        for i, penalty in enumerate(PENALTIES):
            score = _fit(X[train], y[train], mine, penalty)(X[test], theirs)
            loss[i] += np.logaddexp(0, np.where(y[test], -score, score)).sum()
    return max(p for p, v in zip(PENALTIES, loss) if v == loss.min())


def full_probe(X, y, doc, base=None) -> tuple[np.ndarray, list[float]]:
    """The main ceiling: held-out scores of the probe on full vectors, and the penalty chosen per fold."""
    out, chosen = np.empty(len(y)), []
    for train, test in ea.folds(doc):
        mine, theirs = (None, None) if base is None else (base[train], base[test])
        part = X[train]
        chosen.append(choose_penalty(part, y[train], doc[train], mine))
        out[test] = _fit(part, y[train], mine, chosen[-1])(X[test], theirs)
    return out, chosen


def ceilings(X, y, doc, base=None) -> dict:
    """name -> (held-out scores, penalties chosen): the old probes, then the main one."""
    return {str(k): (probe(X, y, doc, k, base), None) for k in COMPONENTS} | {MAIN: full_probe(X, y, doc, base)}


def matched_ceiling(marked, plain, doc) -> dict:
    """Matched AUC of every held-out probe; row i of both sides is one pair."""
    X, y = np.concatenate([marked, plain]), np.repeat([True, False], len(marked))
    out = {}
    for name, (got, chosen) in ceilings(X, y, np.tile(doc, 2)).items():
        f = ea.support_figures(got[:len(marked)], got[len(marked):], doc, {}, np.array([0.5]))
        out[name] = f['all'] | {n: f[n] for n in ('documents_of_5', 'documents_above_half')} | (
            {'penalties': chosen} if chosen else {})
    return out


def others(y, doc, base, noise, markers) -> dict:
    """AUC of what a score has to beat: baseline, baseline with random directions, baseline with markers."""
    doc, draws = ea._resample(doc)

    def model(*extra):
        return ea.auc_draws(ea.out_of_fold(np.column_stack([base, *extra]), y, doc), y, doc, draws)
    each = [model(noise[:, s]) for s in range(noise.shape[1])]
    return {'baseline': model(), 'random': {k: np.mean([m[k] for m in each], axis=0) for k in each[0]},
            'markers': model(markers)}


def judge(y, doc, best, rivals) -> dict:
    """Gains of one held-out score over its rivals, and the "helps" rule of the anchor run."""
    doc, draws = ea._resample(doc)
    best, gain = ea.auc_draws(best, y, doc, draws), {}
    for name, other in rivals.items():
        gain[name] = {'value': float(best['auc'] - other['auc']),
                      'ci': es.interval(best['auc_draws'] - other['auc_draws']),
                      'within': float(best['within'] - other['within']),
                      'within_ci': es.interval(best['within_draws'] - other['within_draws'])}

    def short(m):
        return {'auc': float(m['auc']), 'ci': es.interval(m['auc_draws']), 'within': float(m['within']),
                'within_ci': es.interval(m['within_draws'])}
    return {'model': short(best), 'baseline': short(rivals['baseline']), 'gain': gain,
            'helps': bool(gain['baseline']['value'] >= ea.GAIN and all(g['ci'][0] > 0 for g in gain.values())
                          and gain['baseline']['within_ci'][0] > 0)}


def predict(y, doc, base, X, noise, markers) -> dict:
    """Every ceiling on a natural sample."""
    rivals = others(y, doc, base, noise, markers)
    return {name: judge(y, doc, got, rivals) | ({'penalties': chosen} if chosen else {})
            for name, (got, chosen) in ceilings(X, y, doc, base).items()}


def reading(helps: bool, ceiling: bool) -> str:
    return 'helps' if helps else 'does not help' if ceiling else CANNOT_TELL


def row_reading(group: str, helps: bool, ceiling: bool) -> str:
    """The reading for the label that is read for help; for the others only whether the rule is met."""
    if group == READ_FOR_HELP:
        return reading(helps, ceiling)
    return f'rule {"met" if helps else "not met"} (description)'


# --- label split and marks in reach -----------------------------------------------------------------

def mark_groups(families) -> dict[str, np.ndarray]:
    """Masks over the bit sets of mark families: a citation or note, or only the document's own parts."""
    bits = sum(1 << ea.FAMILIES.index(f) for f in OUTSIDE)
    outside = np.asarray(families) & bits > 0
    return {READ_FOR_HELP: outside, 'pointer': ~outside & (np.asarray(families) > 0)}


def _cut_here(left: str, right: str) -> bool:
    """The frame code would end a block between the two texts if they stood in one."""
    left, at = left[-300:].strip(), 0
    for part in ef.split_merged(f'{left} {right[:300].strip()}'):
        at += len(''.join(part.split()))
        if at == len(''.join(left.split())):
            return True
    return False


def places(doc_id: str, markdown: str) -> dict[str, dict]:
    """sentence id -> paragraph, section, ordinal, and whether the paragraph is known."""
    blocks = list(_sections(markdown, {}))
    cut = not any(len(ef.split_merged(text)) > 1 for *_, text in blocks)
    unsure = [False] * (len(blocks) + 1)  # edge before block i
    for i in range(1, len(blocks)):
        unsure[i] = cut and blocks[i][2] == blocks[i - 1][2] and _cut_here(blocks[i - 1][3], blocks[i][3])
    out, p, rest = {}, -1, ''
    for s in document_sentences(doc_id, markdown, {}):
        while not rest:
            p += 1
            rest = blocks[p][3].strip()
        if not rest.startswith(s['text']):
            raise SystemExit('refused: a sentence does not stand in its paragraph')
        rest = rest[len(s['text']):].strip()
        out[s['sentence_id']] = {'paragraph': p, 'section': s['section_index'], 'ordinal': s['ordinal'],
                                 'known': not (unsure[p] or unsure[p + 1])}
    return out


def in_reach(rows, region, ordinal, near) -> tuple[np.ndarray, np.ndarray]:
    """(1 a mark in reach, 0 none, -1 neither group; size). ``near`` None: the whole region."""
    n, label, doc = len(region), rows['label'], rows['doc']
    group, size = np.full(n, -1), np.ones(n, int)
    for _, members in groupby(range(n), key=lambda i: (doc[i], region[i])):
        members = np.array(list(members))
        for i in members:
            here = members[members != i]
            if near is not None:
                here = here[np.abs(ordinal[here] - ordinal[i]) <= near]
            size[i] += len(here)
            if label[i] == ea.PLAIN and len(here):
                found = label[here]
                group[i] = 1 if (found == ea.SUPPORTED).any() else 0 if (found == ea.PLAIN).all() else -1
    return group, size


def reach_rows(paths, converted, rows) -> tuple[dict, float, int | None]:
    """``rows`` with in reach as the label and ``size``; share of known paragraphs; neighbours used."""
    got = {k: [] for k in ('paragraph', 'section', 'ordinal', 'known')}
    for doc_id, units in groupby(ec.read_jsonl(paths['units']), key=lambda u: u['doc_id']):
        where = places(doc_id, (Path(converted) / doc_id).read_text(encoding='utf-8'))
        for u in units:
            for k, v in where[u['members'][0]].items():
                got[k].append(v)
    got = {k: np.array(v) for k, v in got.items()}
    share = float(got['known'].mean())
    near = None if share >= KNOWN_SHARE else NEAR
    group, size = in_reach(rows, got['paragraph' if near is None else 'section'], got['ordinal'], near)
    label = np.array([ea.PLAIN, ea.SUPPORTED, ea.EXCLUDED])[group]
    return rows | {'label': label, 'size': size}, share, near


def match_reach(rows) -> tuple[np.ndarray, int]:
    """``epistemic_anchor.match`` with a limit on size: (pairs (in reach, none), left without a partner)."""
    rng, pairs, unmatched = np.random.default_rng(ea.SEED), [], 0
    logs, sizes = np.log(rows['words']), np.log(rows['size'])
    for d in np.unique(rows['doc']):
        here = (rows['doc'] == d) & rows['keep']
        free = list(np.flatnonzero(here & (rows['label'] == ea.PLAIN)))
        for s in rng.permutation(np.flatnonzero(here & (rows['label'] == ea.SUPPORTED)))[:ea.PER_DOCUMENT]:
            c = np.array(free, int)
            length, place = np.abs(logs[c] - logs[s]), np.abs(rows['pos'][c] - rows['pos'][s])
            ok = ((length <= ea.LENGTH_CALIPER) & (place <= ea.POSITION_CALIPER)
                  & (np.abs(sizes[c] - sizes[s]) <= SIZE_CALIPER))
            if not ok.any():
                unmatched += 1
                continue
            cost = np.where(ok, length / ea.LENGTH_CALIPER + place / ea.POSITION_CALIPER, np.inf)
            pairs.append((int(s), int(free.pop(int(cost.argmin())))))
    return np.array(pairs, int).reshape(-1, 2), unmatched


# --- samples ----------------------------------------------------------------------------------------

def counts_of(rows, pairs, natural) -> dict:
    marked = natural[rows['label'][natural] == ea.SUPPORTED]
    return {'pairs': len(pairs), 'pair_documents': len(np.unique(rows['doc'][pairs[:, 0]])),
            'coin_width': ea.coin_width(rows['doc'][pairs[:, 0]]), 'natural': len(natural),
            'natural_marked': len(marked), 'natural_documents': len(np.unique(rows['doc'][natural])),
            'marked_documents': len(np.unique(rows['doc'][marked]))}


def samples(paths, converted, dropped) -> tuple[dict, dict]:
    """(rows, pairs and natural sample per part; the counts of it). No score is made."""
    rows = ea.load(paths, dropped)
    pairs, natural = ea.match(rows)[0], ea.natural_sample(rows)
    groups = mark_groups(rows['families'])
    plain = rows['label'][natural] == ea.PLAIN
    parts = {'all': (rows, pairs, natural)} | {
        g: (rows, pairs[at[pairs[:, 0]]], natural[plain | at[natural]]) for g, at in groups.items()}
    report = {'groups': {}}
    for g, part in parts.items():
        c = counts_of(*part)
        width = ea.WIDTH if g == 'all' else GROUP_WIDTH
        report['groups'][g] = c | {
            'sentences': int((rows['keep'] & (rows['label'] == ea.SUPPORTED) & (groups[g] if g in groups else True)).sum()),
            'matched_shown': bool(c['pairs'] >= GROUP_PAIRS and c['pair_documents'] >= GROUP_DOCUMENTS
                                  and c['coin_width'] < width),
            'prediction_shown': bool(c['natural_marked'] >= GROUP_MARKED and c['marked_documents'] >= GROUP_DOCUMENTS)}
    near_rows, share, near = reach_rows(paths, converted, rows)
    near_pairs, unmatched = match_reach(near_rows)
    parts['reach'] = (near_rows, near_pairs, ea.natural_sample(near_rows))
    k, own = rows['keep'], rows['label']
    area = rows['area'][rows['doc']]
    report['reach'] = counts_of(*parts['reach']) | {
        'paragraphs_known': share, 'near': near, 'unmatched': unmatched, 'by_area': {
            a: {'plain': int((k & (own == ea.PLAIN) & (area == i)).sum()),
                'in reach': int((k & (near_rows['label'] == ea.SUPPORTED) & (area == i)).sum()),
                'none': int((k & (near_rows['label'] == ea.PLAIN) & (area == i)).sum()),
                'pairs': int((area[near_pairs[:, 0]] == i).sum()),
                'natural': int((area[parts['reach'][2]] == i).sum())} for i, a in enumerate(rows['areas'])}}
    report['sample_sha256'] = hashlib.sha256(json.dumps(
        [[p.tolist(), n.tolist()] for _, p, n in parts.values()]).encode()).hexdigest()
    return parts, report


# --- vectors of masked texts ------------------------------------------------------------------------

def _digest(text):
    return hashlib.sha256(text.encode()).digest()


def anchor_texts(paths, rows, anchor, model_sha) -> list[str]:
    """The masked texts of the anchor run in the order of its vectors; refuses vectors of other texts."""
    chosen = ea.sample_rows(rows)
    texts = ea.masked_texts(paths, rows, chosen)
    texts = [texts[int(i)] for i in chosen]
    mark = json.loads((Path(anchor) / 'masked-vectors.json').read_text(encoding='utf-8'))
    store = np.load(Path(anchor) / 'masked-vectors.npy', mmap_mode='r')
    if (mark['texts_sha256'] != hashlib.sha256(json.dumps(texts).encode()).hexdigest()
            or mark['model_sha256'] != model_sha or not mark['done'] == mark['count'] == len(store) == len(texts)):
        raise SystemExit('refused: the masked vectors are incomplete, or of other texts or another model')
    return texts


def check_masked(texts, anchor, embedder, sample: int = 64) -> float:
    """Lowest cosine of evenly spaced masked vectors with what the model gives now; refuses bad ones."""
    store = np.load(Path(anchor) / 'masked-vectors.npy', mmap_mode='r')
    for i in range(0, len(store), ea.BLOCK):
        if not (np.abs(np.linalg.norm(np.asarray(store[i:i + ea.BLOCK]), axis=1) - 1) < 1e-3).all():
            raise SystemExit('refused: a masked vector is not finite or not of unit length')
    at = np.unique(np.linspace(0, len(store) - 1, sample).astype(int))
    lowest = float((ec.vectors(embedder, [texts[i] for i in at]) * store[at]).sum(axis=1).min())
    if lowest < 0.999:
        raise SystemExit(f'refused: masked vectors do not match the model (lowest cosine {lowest:.4f})')
    return lowest


class Vectors:
    """Vectors of masked texts: those of the anchor run, and new ones in ``reach-vectors.npy`` (resumes)."""

    def __init__(self, known, wanted, anchor, out, embedder, model_sha):
        self.at = {}
        for i, t in enumerate(known):
            self.at.setdefault(_digest(t), i)
        new = sorted({t for t in wanted if _digest(t) not in self.at})
        self.counts = {'texts': len(set(wanted) | set(known)), 'reused': len(set(known)), 'embedded': len(new)}
        self.at |= {_digest(t): len(known) + i for i, t in enumerate(new)}
        self.files = [Path(anchor) / 'masked-vectors.npy']
        self.first = len(known)
        if new:
            self.files.append(self._embed(new, Path(out), embedder, model_sha))
        self.held = 0

    @staticmethod
    def _embed(new, out, embedder, model_sha):
        path, mark = out / 'reach-vectors.npy', out / 'reach-vectors.json'
        key = {'texts_sha256': hashlib.sha256(json.dumps(new).encode()).hexdigest(), 'model_sha256': model_sha,
               'count': len(new)}
        state = json.loads(mark.read_text()) if mark.exists() and path.exists() else {}
        if {k: state.get(k) for k in key} != key:
            state = key | {'done': 0}
            np.lib.format.open_memmap(path, 'w+', np.float32, (len(new), embedder.dims)).flush()
        store = np.lib.format.open_memmap(path, 'r+')
        while state['done'] < len(new):
            part = new[state['done']:state['done'] + ea.CHUNK]
            store[state['done']:state['done'] + len(part)] = ec.vectors(embedder, part)
            store.flush()
            state['done'] += len(part)
            mark.write_text(json.dumps(state))
            print('masked', state['done'], 'of', len(new), flush=True)
        return path

    def index(self, texts) -> np.ndarray:
        return np.array([self.at[_digest(t)] for t in texts])

    def take(self, index) -> np.ndarray:
        self.held = max(self.held, len(index))
        out = None
        for j, path in enumerate(self.files):
            store = np.load(path, mmap_mode='r')
            if out is None:
                out = np.empty((len(index), store.shape[1]), np.float32)
            at = (index >= self.first) == bool(j)
            out[at] = store[index[at] - self.first * j]
        return out

    def project(self, matrix) -> np.ndarray:
        return np.concatenate([ea.project(p, matrix) for p in self.files])


# --- freeze and run ---------------------------------------------------------------------------------

def _tree(folder) -> str:
    """One hash over the names and contents of all Markdown files of a folder."""
    h = hashlib.sha256()
    for p in sorted(Path(folder).rglob('*.md')):
        h.update(f'{p.relative_to(folder)}\0{ec.sha256(p)}\n'.encode())
    return h.hexdigest()


def _state(paths) -> dict:
    anchor = Path(paths['anchor'])
    frozen = json.loads((anchor / 'freeze.json').read_text(encoding='utf-8'))
    lexicon = ea.frozen_lexicon(frozen)
    inner = frozen['paths'] | {'pairs': paths['pairs']}
    names = [p.stem for p in sorted(Path(paths['pairs']).glob('*.jsonl'))]
    if lexicon != ea.lexicon_record(lexicon['version'], names, frozen['headline']):
        raise SystemExit('refused: the lexicon differs from the freeze of the anchor run')
    now = json.loads(json.dumps(ea._state(inner)))
    if changed := [k for k, v in now.items() if k != 'files' and frozen[k] != v]:
        raise SystemExit(f'refused: {", ".join(changed)} differ from the freeze of the anchor run')
    settings = {k: v for k, v in globals().items() if k.isupper() and k not in ('DEFINITIONS', 'EXPECTED', 'KNOWN', 'CODE')}
    return {'files': now['files'] | {f: ec.sha256(ea.ROOT / f) for f in CODE}, 'anchor_settings': now['settings'],
            'settings': json.loads(json.dumps(settings)), 'definitions': DEFINITIONS, 'expected': EXPECTED, 'known': KNOWN,
            'files_changed_since_anchor': sorted(f for f, h in now['files'].items() if frozen['files'].get(f) != h),
            'inputs': now['inputs'] | {'converted': _tree(paths['converted'])} | {
                'anchor/' + f: ec.sha256(anchor / f) for f in ('freeze.json', 'results.json', 'masked-vectors.npy', 'masked-vectors.json')},
            'lexicon': lexicon, 'headline': frozen['headline'], 'other_note': frozen['other_note'],
            'dropped': frozen['read']['dropped']}


def _inner(paths) -> dict:
    frozen = json.loads((Path(paths['anchor']) / 'freeze.json').read_text(encoding='utf-8'))
    return frozen['paths'] | {'pairs': paths['pairs']}


def freeze(anchor, pairs, converted, out, embedder) -> dict:
    """Write ``freeze.json`` (and a line in ``freezes.jsonl``). No score is made."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: str(Path(v).resolve()) for k, v in (('anchor', anchor), ('pairs', pairs), ('converted', converted))}
    state, inner = _state(paths), _inner(paths)
    model = state['inputs']['model_dir']
    parts, report = samples(inner, converted, state['dropped'])
    texts = anchor_texts(inner, parts['all'][0], anchor, model)
    record = state | {
        'paths': paths, 'lowest_cosine_of_64': {
            'sentences': ea.check_vectors(inner, state['inputs'], embedder), 'masked': check_masked(texts, anchor, embedder)},
        'samples': report, 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (out / 'freeze.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
    with (out / 'freezes.jsonl').open('a', encoding='utf-8') as fh:
        fh.write(json.dumps({'frozen_at': record['frozen_at'], 'sha256': ec.sha256(out / 'freeze.json')}) + '\n')
    return record


class _Run:
    """What every part needs: directions, random directions, vectors and their scores, texts."""

    def __init__(self, frozen, inner, texts, store):
        table = ea.directions(inner)
        self.heads = frozen['headline']
        self.names = self.heads + [n for n in table if n not in self.heads]
        self.status = {n: 'headline' if n in self.heads else frozen['other_note'] for n in self.names}
        self.texts, self.store, self.lexicon = texts, store, frozen['lexicon']['version']
        dims = len(table[self.names[0]])
        self.scores = store.project(np.stack([table[n] for n in self.names]))
        self.floor = store.project(ed.random_directions(dims, ea.FLOOR_DRAWS, ea.SEED))
        self.noise = store.project(ed.random_directions(dims, ea.RANDOM_SEEDS * len(self.heads), ea.SEED + 2))

    def at(self, rows):
        return self.store.index([self.texts[int(r)] for r in rows])

    def matched(self, part, dimensions: bool) -> dict:
        rows, pairs, _ = part
        a, b = (self.at(side) for side in pairs.T)
        doc = rows['doc'][pairs[:, 0]]
        out = {'ceiling': matched_ceiling(self.store.take(a), self.store.take(b), doc)}
        self.store.held = max(self.store.held, 2 * len(a))
        return out | (self.matched_dimensions(part) if dimensions else {})

    def matched_dimensions(self, part) -> dict:
        rows, pairs, _ = part
        a, b = (self.at(side) for side in pairs.T)
        doc, at_random = rows['doc'][pairs[:, 0]], (self.floor[a] > self.floor[b]).mean(axis=0)
        out = {}
        for j, n in enumerate(self.names):
            f = ea.support_figures(self.scores[a, j], self.scores[b, j], doc, {}, at_random)
            out[n] = f['all'] | {'status': self.status[n]} | {
                k: f[k] for k in ('documents_of_5', 'documents_above_half', 'random_share')}
        return {'dimensions': out}

    def prediction(self, part, always: bool, group: str) -> dict:
        """The ceilings; then the dimensions, always or only when the main ceiling passes."""
        rows, _, natural = part
        at, y, doc, pos = self.at(natural), rows['label'][natural] == ea.SUPPORTED, rows['doc'][natural], rows['pos'][natural]
        area = rows['area'][doc][:, None] == np.unique(rows['area'][doc])[None, :]
        size = [np.log(rows['size'][natural])] if 'size' in rows else []
        base = np.column_stack([np.log(rows['words'][natural]), pos, pos ** 2, *size, area])
        marked = [n for n in self.names if n in ea.em.dimensions(self.lexicon)]
        markers = ea.marker_scores((self.texts[int(r)] for r in natural), marked, self.lexicon)

        def marker(names):
            return markers[:, [marked.index(n) for n in names if n in marked]]
        noise = self.noise[at].reshape(len(at), ea.RANDOM_SEEDS, len(self.heads))
        ceiling = predict(y, doc, base, self.store.take(at), noise, marker(self.heads))
        passes = ceiling[MAIN]['helps']
        out = {'sentences': len(y), 'marked': int(y.sum()), 'documents': len(np.unique(doc)), 'ceiling': ceiling,
               'ceiling_passes': passes}
        if not (always or passes):
            return out
        out['dimensions'] = {}
        for name, members in ((TOGETHER, self.heads), *((n, [n]) for n in self.names)):
            score = self.scores[at][:, [self.names.index(n) for n in members]]
            got = judge(y, doc, ea.out_of_fold(np.column_stack([base, score]), y, doc),
                        others(y, doc, base, noise[:, :, :len(members)], marker(members)))
            says = row_reading(group, got['helps'], passes)
            if not set(members) <= set(marked):  # only a dimension that is not a headline one: lexicon_record
                got['gain']['markers'] = None
                says += ' (no marker score to compare with)'
            out['dimensions'][name] = got | {'reading': says}
        return out


def difference_from_anchor(anchor, whole) -> float:
    """Largest absolute difference between the same figures of this run and of the anchor run."""
    old = json.loads((Path(anchor) / 'results.json').read_text(encoding='utf-8'))
    new, together = whole['matched']['dimensions'], whole['prediction']['dimensions'][TOGETHER]
    pairs = [(d['auc'], new[n]['auc']) for n, d in old['support']['dimensions'].items() for d in (d['all'],)]
    for name, mine in (('headline', together['model']), ('baseline', together['baseline'])):
        pairs += [(old['prediction']['models'][name][k], mine[k]) for k in ('auc', 'within')]
    pairs += [(g[k], together['gain'][n][k]) for n, g in old['prediction']['gain'].items() for k in ('value', 'within')]
    return float(max(abs(a - b) for a, b in pairs))


def run(out, embedder) -> dict:
    out = Path(out)
    frozen = json.loads((out / 'freeze.json').read_text(encoding='utf-8'))
    paths = frozen['paths']
    changed = [k for k, v in json.loads(json.dumps(_state(paths))).items() if frozen[k] != v]
    if changed:
        raise SystemExit(f'refused: {", ".join(changed)} differ from freeze.json')
    inner = _inner(paths)
    parts, report = samples(inner, paths['converted'], frozen['dropped'])
    if json.loads(json.dumps(report)) != frozen['samples']:
        raise SystemExit('refused: the samples differ from freeze.json')
    model = frozen['inputs']['model_dir']
    known = anchor_texts(inner, parts['all'][0], paths['anchor'], model)
    use_reach = report['reach']['coin_width'] < ea.WIDTH
    chosen = np.unique(np.concatenate([np.concatenate([p.ravel(), n]) for name, (_, p, n) in parts.items()
                                       if name != 'reach' or use_reach]))
    texts = ea.masked_texts(inner, parts['all'][0], chosen)
    store = Vectors(known, list(texts.values()), paths['anchor'], out, embedder, model)
    r = _Run(frozen, inner, texts, store)
    result = {'freeze_sha256': ec.sha256(out / 'freeze.json'), 'caution': CAUTION, 'lexicon': frozen['lexicon'],
              'samples': report, 'groups': {}}
    for g, c in report['groups'].items():
        result['groups'][g] = {
            'matched': r.matched(parts[g], True) if c['matched_shown'] else None,
            'prediction': r.prediction(parts[g], True, g) if c['prediction_shown'] else None}
    whole = result['groups']['all']
    result['difference_from_anchor'] = (difference_from_anchor(paths['anchor'], whole)
                                        if whole['matched'] and whole['prediction'] else None)
    if use_reach:
        prediction = r.prediction(parts['reach'], False, 'reach')
        result['reach'] = {'stopped': not prediction['ceiling_passes'], 'prediction': prediction,
                           'matched': r.matched(parts['reach'], prediction['ceiling_passes'])}
        if result['reach']['stopped']:
            result['reach']['reason'] = 'the main ceiling does not pass the rule'
    else:
        result['reach'] = {'stopped': True, 'reason': 'fair coins on the pairs already give too wide an interval'}
    result['vectors'] = store.counts | {'held': store.held, 'floor_of_stored_check': frozen['lowest_cosine_of_64']}
    result = ea._plain(json.loads(json.dumps(result)))
    (out / 'results.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    (out / 'tables.md').write_text(tables(result), encoding='utf-8')
    return result


# --- tables -----------------------------------------------------------------------------------------

def _ceiling(name) -> str:
    return f'ceiling, {name}' if name == MAIN else f'ceiling, {name} components'


def _matched_rows(g, m) -> list:
    def row(name, status, v):
        return [g, name, status, ea._ci(v['auc'], v['ci']), v['pairs'], v['documents'],
                f'{v["documents_above_half"]} of {v["documents_of_5"]}', v.get('random_share', '')]
    return [row(_ceiling(k), 'main' if k == MAIN else 'beside it', v) for k, v in m['ceiling'].items()
            ] + [row(n, v['status'], v) for n, v in m.get('dimensions', {}).items()]


def _gain_rows(g, p) -> list:
    def row(name, v, last):
        gain = v['gain']
        return [g, name, ea._ci(v['model']['auc'], v['model']['ci']), *(
            ea._ci(gain[o]['value'], gain[o]['ci']) if gain[o] else 'no marker score'
            for o in ('baseline', 'random', 'markers')),
            ea._ci(gain['baseline']['within'], gain['baseline']['within_ci']), last]
    first = next(iter(p['ceiling'].values()))['baseline']
    return [[g, 'baseline alone', ea._ci(first['auc'], first['ci']), '', '', '', '', '']] + [
        row(_ceiling(k), v, ('passes' if v['helps'] else 'fails') + ('' if k == MAIN else ' (beside it)'))
        for k, v in p['ceiling'].items()] + [row(n, v, v['reading']) for n, v in p.get('dimensions', {}).items()]


_MATCHED = ['Label', 'Score', 'Status', 'AUC (95 %)', 'Pairs', 'Documents', 'Documents above 0.5 (5 or more pairs)',
            'Random directions as far']
_GAIN = ['Label', 'Score', 'AUC (95 %)', 'Gain over baseline', 'over random', 'over markers',
         'Gain over baseline within documents', 'Rule or reading']


def _penalties(result) -> str:
    """The penalty that the inner folds chose, per outer fold of every main ceiling."""
    parts = result['groups'] | ({'in reach': result['reach']} if 'prediction' in result['reach'] else {})
    return ea._table(['Label', 'Figure', 'Penalty per fold'], [
        [g, kind, ', '.join(f'{p:,.0f}' for p in v[kind]['ceiling'][MAIN]['penalties'])]
        for g, v in parts.items() for kind in ('matched', 'prediction') if v[kind]])


def tables(result) -> str:
    """Numbers-only Markdown of one run; the caution stands over every table with a figure."""
    groups, reach = result['samples']['groups'], result['samples']['reach']
    columns = ['sentences', 'pairs', 'pair_documents', 'coin_width', 'matched_shown', 'natural', 'natural_marked',
               'natural_documents', 'marked_documents', 'prediction_shown']
    out = [ea.lexicon_line(result['lexicon']), f'Read for help: {READ_FOR_HELP}. All other labels are description.\n',
           '### Counts per label group\n', ea._table(
        ['Count', *groups], [[c.replace('_', ' '), *(str(g[c]) if isinstance(g[c], bool) else g[c] for g in groups.values())]
                             for c in columns])]
    out += ['### Label groups: matched AUC, marks removed from the text\n', CAUTION + '\n', ea._table(
        _MATCHED, [r for g, v in result['groups'].items() if v['matched'] for r in _matched_rows(g, v['matched'])])]
    out += ['### Label groups: prediction, whole documents held out (AUC)\n', CAUTION + '\n', ea._table(
        _GAIN, [r for g, v in result['groups'].items() if v['prediction'] for r in _gain_rows(g, v['prediction'])])]
    areas = reach['by_area']
    names = list(next(iter(areas.values())))
    out += ['### Marks in reach: counts\n', ea._table(
        ['Count', *areas, 'Total'], [[c, *(a[c] for a in areas.values()), sum(a[c] for a in areas.values())] for c in names]),
        ea._table(['Count', 'Value'], [[k.replace('_', ' '), str(v) if v is None else v]
                                       for k, v in reach.items() if k != 'by_area'])]
    r = result['reach']
    if 'prediction' in r:
        out += ['### Marks in reach: prediction, whole documents held out (AUC)\n', CAUTION + '\n',
                ea._table(_GAIN, _gain_rows('in reach', r['prediction'])),
                '### Marks in reach: matched AUC\n', CAUTION + '\n',
                ea._table(_MATCHED, _matched_rows('in reach', r['matched']))]
    out += ['### Penalty of the main ceiling, chosen by the inner folds\n', _penalties(result)]
    if r['stopped']:
        out += [f'Stopped: {r["reason"]}. No dimension figure was made.\n']
    return '\n'.join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=('freeze', 'run'))
    for name in ('out', 'anchor', 'pairs', 'converted'):
        ap.add_argument('--' + name, type=Path, required=name == 'out')
    args = ap.parse_args(argv)
    if args.cmd == 'freeze':
        if not (args.anchor and args.pairs and args.converted):
            ap.error('freeze needs --anchor, --pairs and --converted')
        frozen = json.loads((args.anchor / 'freeze.json').read_text(encoding='utf-8'))
        record = freeze(args.anchor, args.pairs, args.converted, args.out,
                        ec.bge_m3(frozen['paths']['model_dir'], ea.THREADS))
        print(json.dumps({k: record[k] for k in ('frozen_at', 'lowest_cosine_of_64', 'samples')}, indent=1))
        return 0
    frozen = json.loads((args.out / 'freeze.json').read_text(encoding='utf-8'))
    anchor = json.loads((Path(frozen['paths']['anchor']) / 'freeze.json').read_text(encoding='utf-8'))
    result = run(args.out, ec.bge_m3(anchor['paths']['model_dir'], ea.THREADS))
    print(json.dumps({'reach_stopped': result['reach']['stopped']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
