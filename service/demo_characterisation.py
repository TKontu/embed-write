"""DE-12: the zone and epistemic-score sidecar of the thin demo's placement report (row DE-12, docs/todo-06-editor.md).

Beside ``service.demo_placement`` (whose report copy and sidecar it reads, never rewrites). Command::

    python -m service.demo_characterisation build [--out OUT] [--zp01 ZP01_OUT]

Caller: its own command line, then ``node editor/demo/build-static.js ... --characterisation OUT/report.characterisation.json``
(editor/demo/README.md). OUT is private (under ``output/``, gitignored): the sidecar holds offsets, zone names,
scores and counts only, no text; it is never committed or quoted.

(1) Zone per paragraph (membership paragraphs of the report's document, as ZP-01 indexes them):
  * ``agreed``: the paragraph has a ZP-01 agreed label (both readers answered and gave the same zone), matched by
    the membership's (doc, section, paragraph) id;
  * ``probe``: else ZP-01's best embedding arm D (centred sentence means joined with the mean EP-52 profile), built
    and fitted by ``experiments.zone_probe``'s own code (``paragraph_ids``, ``moves_zones.centred_vectors``,
    ``fit_predict``) on every ZP-01 agreed label outside the report's document; training rows as ``read_stage``
    builds them (a profile without any score is zeros there). A paragraph to predict needs at least one scored
    sentence (else no band, counted);
  * none: neither; counted.
(2) Epistemic scores per frame sentence of the report: ``experiments.moves_zones.ep52_scores`` (the EP-52 held-out
probe, its own procedure; no new label, no provider call). The decision threshold per dimension is the one stored
in EP-52's record or results; none is stored there, so each dimension uses the 0.5 fallback and the sidecar names
it. The scores are the probe's linear scores (log-odds), as stored by ``probe_gate_run.heldout_scores``.
Each anchor is a frame sentence located by ``locate`` (DE-14: verbatim, or after normalising whitespace and inline
marks, a repeat placed by the frame's order; UTF-16 offsets) whose slice the page can place (``page_safe``; DE-15: once, or as the k-th of n stored as ``occ``/``of``); any
other sentence is counted by cause and not drawn. The held-out kappas of arm D and the pass bar are read from ZP-01's results and
record, never typed here.

Nothing in experiments/ is changed; no model is loaded for text (the vectors are the stored ones); no network.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import re
from pathlib import Path

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import moves_zones as mz
from experiments import zone_probe as zp
from service import demo_placement as dp
from service import review_placement as rp
from service.review_calibration import Refusal

ROW = 'DE-12'
DATA = rp.DATA
OUT = dp.OUT
ZP01 = DATA / 'moves/zp01-r313'
NAME = 'report.characterisation.json'
FALLBACK = 0.5
PALETTE = 'Okabe-Ito (Okabe and Ito 2008, colour-blind safe)'
ZONE_LABEL = 'LLM-read zone, weak'
SCORE_LABEL = 'LLM-built scores, no person has judged them'
DIM_NAMES = {'general_particular': 'general against particular', 'attribution_frame': 'attribution',
             'prescriptive_descriptive': 'prescriptive', 'hedged_asserted': 'hedged'}


MARKS = frozenset('*_`\\')


def _norm(text):
    """(text with inline marks ``* _ ` \\`` dropped and whitespace runs as one space, index in ``text`` of each kept char)."""
    out, at = [], []
    for k, ch in enumerate(text):
        if ch in MARKS:
            continue
        if ch.isspace():
            if out and out[-1] == ' ':
                continue
            ch = ' '
        out.append(ch)
        at.append(k)
    return ''.join(out), at


def _all(hay, needle):
    k, got = hay.find(needle), []
    while k >= 0:
        got.append(k)
        k = hay.find(needle, k + 1)
    return got


def locate(markdown, texts):
    """DE-14: (spans, causes) of frame sentences ``texts``, in the frame's own order, in the Markdown (code points).

    A text is found verbatim, else after normalising whitespace and inline marks on both sides; a normalised match
    maps back to the exact characters of the Markdown (its first and last kept character, so edge marks stay out).
    One occurrence locates it (cause ``exact``, ``whitespace`` or ``markup``). A text found more than once is placed
    by order: only an occurrence after the nearest earlier located sentence and before the nearest later one counts;
    if exactly one remains it is located (``repeat_by_order``), repeated until nothing changes; else it stays
    unlocated (``repeat_ambiguous``), never guessed. Not found: ``absent``; no text: ``empty``."""
    norm, at = None, None
    spans, causes, cands = [None] * len(texts), [None] * len(texts), {}
    for i, t in enumerate(texts):
        if not t:
            causes[i] = 'empty'
            continue
        occ = [(k, k + len(t)) for k in _all(markdown, t)]
        how = 'exact'
        if not occ:
            if norm is None:
                norm, at = _norm(markdown)
            nt = _norm(t)[0].strip()
            occ = [(at[k], at[k + len(nt) - 1] + 1) for k in _all(norm, nt)] if nt else []
            how = 'markup' if any(ch in MARKS for a, b in occ for ch in markdown[a:b] + t) else 'whitespace'
        if not occ:
            causes[i] = 'absent'
        elif len(occ) == 1:
            spans[i], causes[i] = occ[0], how
        else:
            cands[i] = occ
    changed = True
    while changed and cands:
        changed = False
        for i in sorted(cands):
            lo = next((spans[j][1] for j in range(i - 1, -1, -1) if spans[j]), 0)
            hi = next((spans[j][0] for j in range(i + 1, len(texts)) if spans[j]), len(markdown))
            fit = [c for c in cands[i] if c[0] >= lo and c[1] <= hi]
            if len(fit) == 1:
                spans[i], causes[i] = fit[0], 'repeat_by_order'
                del cands[i]
                changed = True
    for i in cands:
        causes[i] = 'repeat_ambiguous'
    return spans, causes


PUNCT = frozenset('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')
BLANK = re.compile(r'\n[ \t]*\n\s*')


def _shown(text):
    """DE-15: (text as the page compares it, index in ``text`` of each kept char): a backslash escape shows the
    escaped punctuation (CommonMark), other inline marks dropped, a blank-line
    run (a paragraph break) as one line break, as the page joins blocks."""
    out, at, k = [], [], 0
    for m in list(BLANK.finditer(text)) + [None]:
        stop = m.start() if m else len(text)
        j = k
        while j < stop:
            if text[j] == '\\' and j + 1 < stop and text[j + 1] in PUNCT:
                j += 1
                out.append(text[j])
                at.append(j)
            elif text[j] not in MARKS:
                out.append(text[j])
                at.append(j)
            j += 1
        if m:
            out.append('\n')
            at.append(m.start())
            k = m.end()
    return ''.join(out), at


def de14_safe(markdown, span, text):
    """DE-14's rule: the slice occurs once in the Markdown, holds no more inline marks than the frame text and
    crosses no blank line. A paragraph keeps a sentence passing it as its band anchor, so old bands stay put."""
    cut = markdown[span[0]:span[1]]
    return (markdown.count(cut) == 1 and sum(ch in MARKS for ch in cut) == sum(ch in MARKS for ch in text)
            and not BLANK.search(cut))


def page_safe(markdown, span, text):
    """DE-15: the extra fields the page (editor/src/characterisation.js ``resolveCharacterisation``) needs to place a
    span, or None when it cannot. DE-14's rule (slice once in the Markdown, no more inline marks than the frame text,
    no blank line crossed) keeps a span as it was: ``{}``. Else the page matches the slice with inline marks removed
    and a crossed blank line as one line break, against the shown text; here the shown text is approximated the
    same way from the Markdown. A slice crossing more than one blank line is not placed. The span is the k-th of n
    occurrences: ``{}`` when n is 1, else ``{'occ': k, 'of': n}`` (the page takes it only when it counts n too)."""
    if de14_safe(markdown, span, text):
        return {}
    cut = markdown[span[0]:span[1]]
    if len(BLANK.findall(cut)) > 1:
        return None
    want = _shown(cut)[0]
    hay, at = _shown(markdown)
    starts = [at[k] for k in _all(hay, want)] if want else []
    if span[0] not in starts:
        return None
    return {} if len(starts) == 1 else {'occ': starts.index(span[0]) + 1, 'of': len(starts)}


def arm_d_kappas(results) -> list:
    """The stored held-out kappas of arm D, per direction (train half, test paragraphs), from ZP-01's results."""
    return [{'train_half': d['train_half'], 'test_paragraphs': d['test_paragraphs'],
             'kappa': d['arms']['D']['kappa'], 'best': d['best']} for d in results['probe']['directions']]


def thresholds(dims) -> dict:
    """EP-52 stores no per-dimension decision threshold (probe_epistemic.json, probe-gate-run results): 0.5 each."""
    return {d: {'value': FALLBACK, 'source': 'fallback 0.5: none stored in EP-52 record or results'} for d in dims}


def features(sids, cv, scores):
    """Arm D's row of one paragraph, as zone_probe.read_stage builds it: (B, P, scored sentences)."""
    b = np.mean([cv[i] for i in sids], axis=0)
    prof = [scores[i] for i in sids if i in scores]
    p = np.mean(prof, axis=0) if prof else np.zeros(mz.EP_DIMENSIONS)
    return np.hstack([b, p]), len(prof)


def characterise(doc, markdown, secs, agreed, zones, cv, scores, frame_text, dims):
    """(paragraphs, sentences, counts) of one report. ``agreed``: {(section key, paragraph): zone} of ZP-01;
    ``cv``/``scores``: centred vectors and EP-52 scores by sentence id; ``frame_text``: {sentence id: text}."""
    idx = {z: i for i, z in enumerate(zones)}
    train = [(x, z) for x, z in agreed.items() if x[0][0] != doc]
    pids = {}

    def ids_of(x):
        if x[0] not in pids:
            pids[x[0]] = zp.paragraph_ids(secs[x[0]])
        return pids[x[0]][x[1]]
    Xtr = np.array([features(ids_of(x), cv, scores)[0] for x, _ in train])
    ytr = np.array([idx[z] for _, z in train], int)
    mine = [(k, p) for k in sorted(secs) if k[0] == doc for p in secs[k]['paragraphs']]
    c = Counter()
    paras, todo = [], []
    order = list(frame_text)
    spans, causes = locate(markdown, [frame_text[i] for i in order])
    loc = {}
    for sid, sp, why in zip(order, spans, causes):
        extra = None if sp is None else page_safe(markdown, sp, frame_text[sid])
        if sp is not None and extra is None:
            sp, why = None, f'{why}_page_unmatchable'
        loc[sid] = (None if sp is None else [dp.utf16(markdown, sp[0]), dp.utf16(markdown, sp[1]), extra,
                                             de14_safe(markdown, sp, frame_text[sid])], why)
    for x in mine:
        sids = ids_of(x)
        got = [loc[i][0] for i in sids if loc.get(i, (None,))[0]]
        anchor = next((a for a in got if a[3]), got[0] if got else None)
        if anchor is None:
            c['paragraphs_not_located'] += 1
            c['paragraphs_not_located_' + '+'.join(sorted({loc.get(i, (None, 'no_frame_row'))[1] for i in sids}))] += 1
            continue
        if x in agreed:
            paras.append({'start': anchor[0], 'end': anchor[1], **anchor[2], 'zone': agreed[x], 'source': 'agreed'})
            continue
        row, n = features(sids, cv, scores)
        if n == 0:
            c['paragraphs_without_profile'] += 1
            continue
        todo.append((len(paras), row))
        paras.append({'start': anchor[0], 'end': anchor[1], **anchor[2], 'zone': None, 'source': 'probe'})
    if todo:
        pred = zp.fit_predict(Xtr, ytr, np.array([r for _, r in todo]), len(zones))
        for (j, _), k in zip(todo, pred):
            paras[j]['zone'] = zones[int(k)]
    paras.sort(key=lambda p: p['start'])
    c.update(f"band_{p['source']}" for p in paras)
    c['paragraphs'] = len(mine)
    c['training_labels'] = len(train)
    c['report_agreed_labels'] = sum(1 for x in agreed if x[0][0] == doc)
    th = thresholds(dims)
    sents = []
    for sid, text in frame_text.items():
        if sid not in scores:
            c['sentences_without_store_row'] += 1
            continue
        a, why = loc[sid]
        if a is None:
            c['sentences_not_located'] += 1
            c[f'not_located_{why}'] += 1
            continue
        c[f'located_{why}'] += 1
        s = [round(float(v), 6) for v in scores[sid]]
        sents.append({'start': a[0], 'end': a[1], **a[2], 'scores': s})
        for d, v in zip(dims, s):
            c[f'highlighted_{d}'] += v >= th[d]['value']
    sents.sort(key=lambda s: s['start'])
    c['sentences'] = len(frame_text)
    c['sentences_drawn'] = len(sents)
    return paras, sents, {k: int(v) for k, v in sorted(c.items())}


def build(out=OUT, zp01=ZP01, root=DATA) -> dict:
    out, zp01 = Path(out), Path(zp01)
    side = json.loads((out / dp.SIDECAR_NAME).read_text(encoding='utf-8'))
    report = out / dp.REPORT_NAME
    if ec.sha256(report) != side['report_sha256']:
        raise Refusal('the report copy differs from the placement sidecar')
    if (out / NAME).exists():
        raise Refusal(f'refused: {NAME} exists in the output directory; the build is made once')
    markdown = report.read_text(encoding='utf-8')
    doc = side['report']
    try:
        f, record, paths, zsrc, secs, drawn, wins = zp._setup(root, zp01)
    except SystemExit as exc:
        raise Refusal(str(exc)) from exc
    results = json.loads((zp01 / 'results.json').read_text(encoding='utf-8'))
    got = zp.collect_labels(zp01, wins)
    a, b = got['minimax'], got['deepseek']
    agreed = {x: a[x] for x in zp.draw_order(drawn) if a.get(x) is not None and a[x] == b.get(x)}
    if len(agreed) != results['agreed_labels']:
        raise Refusal(f"agreed labels {len(agreed)} differ from ZP-01's results {results['agreed_labels']}")
    zones = zsrc['zones'] + [zp.OTHER]
    _, frame_rows = rp._doc_rows(paths['frame.jsonl'], doc)
    frame_text = {r['sentence_id']: r['text'] for r in frame_rows}
    train_ids = set()
    for x in agreed:
        if x[0][0] != doc:
            train_ids |= set(zp.paragraph_ids(secs[x[0]])[x[1]])
    mine_ids = {i for k in secs if k[0] == doc for i in secs[k]['sentences']}
    cv = mz.centred_vectors(paths['vectors'], paths['frame.jsonl'], train_ids | mine_ids)
    try:
        scores, ep_counts = mz.ep52_scores(record, root, sorted(train_ids | mine_ids | set(frame_text)))
    except SystemExit as exc:
        raise Refusal(str(exc)) from exc
    dims = ep_counts['dimensions']
    paras, sents, counts = characterise(doc, markdown, secs, agreed, zones, cv, scores, frame_text, dims)
    th = thresholds(dims)
    car = {'schema': 1, 'row': ROW, 'report': doc, 'report_sha256': side['report_sha256'],
           'offsets': 'UTF-16 code units of the Markdown', 'palette': PALETTE,
           'wording': {'zone_label': ZONE_LABEL, 'score_label': SCORE_LABEL},
           'zones': zones,
           'zone_probe': {'arm': 'D', 'kappas': arm_d_kappas(results),
                          'pass_kappa': record['rules']['bars']['pass_kappa'],
                          'reading': results['reading'], 'passed': False},
           'dimensions': [{'key': d, 'name': DIM_NAMES[d], 'threshold': th[d]['value'],
                           'threshold_source': th[d]['source']} for d in dims],
           'score_scale': 'linear probe score (log-odds), probe_gate_run.heldout_scores',
           'fallback_threshold_dimensions': [d for d in dims if th[d]['source'].startswith('fallback')],
           'ep52_counts': {k: ep_counts[k] for k in ('drawn', 'scored', 'without_store_row')},
           'inputs_sha256': {'placement': ec.sha256(out / dp.SIDECAR_NAME), 'zp01_results': ec.sha256(zp01 / 'results.json'),
                             'zp01_freeze': ec.sha256(zp01 / 'freeze.json')},
           'code': rp.code_commit(), 'code_sha256': ec.sha256(Path(__file__)),
           'counts': counts, 'paragraphs': paras, 'sentences': sents}
    if any(p['zone'] not in zones for p in paras) or car['zone_probe']['passed'] is not False:
        raise Refusal('sidecar: zone or probe state')
    (out / NAME).write_text(json.dumps(car, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return car


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='python -m service.demo_characterisation', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='write the zone and score sidecar beside the placement sidecar')
    b.add_argument('--out', type=Path, default=OUT)
    b.add_argument('--zp01', type=Path, default=ZP01)
    args = ap.parse_args(argv)
    try:
        car = build(args.out, args.zp01)
    except Refusal as exc:
        print(f'refused: {exc}')
        return 2
    print(json.dumps({'counts': car['counts'], 'kappas_arm_d': car['zone_probe']['kappas'],
                      'fallback_threshold_dimensions': car['fallback_threshold_dimensions'],
                      'sidecar_sha256': ec.sha256(Path(args.out) / NAME)}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
