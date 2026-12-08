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
Each anchor is a frame sentence's text found exactly once in the report's Markdown (UTF-16 offsets); a sentence not
found once is counted and not drawn. The held-out kappas of arm D and the pass bar are read from ZP-01's results and
record, never typed here.

Nothing in experiments/ is changed; no model is loaded for text (the vectors are the stored ones); no network.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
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


def _anchor(markdown, text):
    """UTF-16 [start, end] of ``text`` when found exactly once in the Markdown, else None."""
    if not text or markdown.count(text) != 1:
        return None
    a = markdown.index(text)
    return [dp.utf16(markdown, a), dp.utf16(markdown, a + len(text))]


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
    for x in mine:
        sids = ids_of(x)
        anchor = next((a for a in (_anchor(markdown, frame_text.get(i)) for i in sids) if a), None)
        if anchor is None:
            c['paragraphs_not_located'] += 1
            continue
        if x in agreed:
            paras.append({'start': anchor[0], 'end': anchor[1], 'zone': agreed[x], 'source': 'agreed'})
            continue
        row, n = features(sids, cv, scores)
        if n == 0:
            c['paragraphs_without_profile'] += 1
            continue
        todo.append((len(paras), row))
        paras.append({'start': anchor[0], 'end': anchor[1], 'zone': None, 'source': 'probe'})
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
        a = _anchor(markdown, text)
        if a is None:
            c['sentences_not_located'] += 1
            continue
        s = [round(float(v), 6) for v in scores[sid]]
        sents.append({'start': a[0], 'end': a[1], 'scores': s})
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
