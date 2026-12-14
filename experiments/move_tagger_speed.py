"""MV-55: how long does MV-36's encoder take to give a section's moves, on a 3090, on an A2000 and on the CPU alone?

The rule is frozen in row MV-55 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design until a
run lane starts it::

    python -m experiments.move_tagger_speed {freeze, time MACHINE, read}

``freeze`` and ``read`` run in the gate's Python, ``time`` in MV-36's training environment under a lease for that
machine. Every stage after ``freeze`` refuses until the row's record stands on ``origin/main``. Time only: no label, no
prediction and no line about a model's training is opened, and what the model answers is looked at only for being a
number. No request to any language model; no corpus text or document id leaves the private output folder.

It calls MV-36's own functions; no file an earlier freeze pins is changed. Memory: the text of MV-36's 204 sections and
one model at a time.

Points the row leaves open, settled here before any timing:

- A time runs from the section's sentences as text to the probabilities on the CPU: tokenising, the pass, the copy back.
- The weights are MV-36's stored file, known by its digest as it lay there at the freeze; the line beside it, which
  holds the model's agreement with its training labels, is not opened.
- Each precision is timed in a fresh process; a cold start is counted there from before the training library is imported
  to the answer for the longest section. The other cold starts are further fresh processes at MV-36's own precision. The
  weight file has been read just before for its digest, so the disk is not in it. MV-36's loader reads the published
  weights first and then ours, which a product would not do.
- Within a round every section is passed once, in an order drawn anew, so that a busy minute falls on all lengths. The
  first round of every series is thrown away.
- A batch pads to its longest section; a report's sections are put in batches by length.
- A report's time is that of the faster of the two ways, one section at a time or batches, by 95th percentile.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiments import move_tagger as tagger
from experiments import preregistration

ms, mt, mz = tagger.ms, tagger.mt, tagger.mz

GATE = 'move_tagger_speed'
OUT = mt.OUT.with_name('mv55-r313')
MV36, MV36_FREEZE = tagger.OUT, 'e3d5c46573140ddce271a14b75e46b528dfc595a1cfbd008ff311cd9d030a0b1'
WEIGHTS = f"final-0-{tagger.SETTINGS['final_seeds'][0]}.safetensors"
QUARTERS = ('shortest quarter', 'second quarter', 'third quarter', 'longest quarter')
AUTOCAST, FULL, HALF = 'bfloat16 autocast', '32-bit', 'bfloat16 weights'
CAPS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
_card = lambda name: dict(card=name, threads=4, precisions=[AUTOCAST, FULL, HALF], section_repeats=30, report_repeats=10)
_cpu = lambda n: dict(card=None, threads=n, precisions=[FULL], section_repeats=10, report_repeats=5)
MACHINES = {'gpu.3090': _card('RTX 3090'), 'gpu.a2000': _card('RTX A2000'),
            'cpu-1': _cpu(1), 'cpu-4': _cpu(4), 'cpu-8': _cpu(8)}  # the first precision is MV-36's own there
SETTINGS = dict(draw_seed=55000, report_seed=55001, order_seed=55002, sections_per_quarter=6, report_sentences=625,
                batch=8, rounds_thrown_away=1, cold_starts=5, machines=MACHINES)
SECTION_BAR, REPORT_BAR = .3, 10.
QUALIFIER = 'on a shared box, one encoder size, nine classes; no word on whether a move is right'
READINGS = {
    1: ('not decided: a pass gave an answer that is no number', 'the planner decides'),
    2: ('the CPU alone gives the moves in time',
        "the planner proposes for section 5.5 that a move may be given on every edit without a card; MV-46's freeze "
        'needs no smaller encoder for speed'),
    3: ('a small card gives the moves in time, the CPU alone does not',
        'the planner proposes for section 5.5 a move on every edit where there is a card, and in the background '
        "without one; MV-46's freeze keeps the base size unless a larger one is timed on the A2000 too"),
    4: ('only the large card gives the moves in time',
        "the planner proposes for section 5.5 that the encoder works in the background; MV-46's freeze adds a smaller "
        'encoder as an arm'),
    5: ('no machine here gives the moves in time',
        "the encoder stays out of the fast layer of section 5.5; before MV-46's freeze a row times a smaller encoder "
        'or another runtime'),
}


# --- plan -----------------------------------------------------------------------------------------------------------

def draw(tokens, sentences):
    """{bin: section numbers} by length in tokens, the longest section a bin of its own, and a report's sections."""
    order = sorted(range(len(tokens)), key=lambda i: (tokens[i], i))
    rng = np.random.default_rng(SETTINGS['draw_seed'])
    bins = {name: sorted(map(int, rng.choice(part, SETTINGS['sections_per_quarter'], replace=False)))
            for name, part in zip(QUARTERS, np.array_split(order[:-1], len(QUARTERS)), strict=True)}
    report, total = [], 0
    for i in np.random.default_rng(SETTINGS['report_seed']).permutation(len(tokens)):
        if total >= SETTINGS['report_sentences']:
            break
        report.append(int(i))
        total += sentences[i]
    return bins | {'longest section': [order[-1]]}, report


def _texts(keys):
    """Per section its paragraphs' frame sentences, read as MV-36 reads them, without any label file."""
    record = mz.load_record(gate=mz.GATE_2)
    paths = mz.check_inputs(record, mt.ROOT, ['membership', 'frame.jsonl', 'converted_sources'])
    chosen = set(keys)
    sections = mz.sections_of(r for r in mz.read_membership(paths['membership'])
                              if (r['doc_id'], r['section_key']) in chosen)
    views = mz.section_views(mt.ROOT, record, sections, keys)
    return [[p['frame'] for p in views[key]['paragraphs'] if p['frame']] for key in keys]


def _build():
    """(the freeze's content, the texts of MV-36's sections in its order)."""
    path = MV36/'freeze.json'
    if not path.is_file() or mz.ec.sha256(path) != MV36_FREEZE:
        raise SystemExit("refused: MV-36's freeze is absent or another")
    before = json.loads(path.read_bytes())
    for name, digest in tagger.FILES.items():
        if not (tagger.MODEL_DIR/name).is_file() or mz.ec.sha256(tagger.MODEL_DIR/name) != digest:
            raise SystemExit(f"refused: the model's {name} is absent or another")
    if not (MV36/WEIGHTS).is_file():
        raise SystemExit("refused: MV-36's model is absent")
    texts = _texts([tuple(s['section']) for s in before['sections']])
    tokenizer = tagger.load_tokenizer(tagger.MODEL_DIR)
    units = [tagger.inputs(tokenizer, x) for x in texts]
    if tagger._digest([[i, u['ids'], u['marks']] for i, made in enumerate(units) for u in made]) \
            != before['token_ids_sha256'] or any(len(made) != 1 for made in units):
        raise SystemExit("refused: the sections are not MV-36's")
    tokens, sentences = [len(u['ids']) for u, in units], [len(u['marks']) for u, in units]
    bins, report = draw(tokens, sentences)
    of = lambda some: dict(sections=len(some), sentences=sum(sentences[i] for i in some),
                           tokens=sum(tokens[i] for i in some), shortest=min(tokens[i] for i in some),
                           longest=max(tokens[i] for i in some))
    return dict(
        row='MV-55', module_sha256=mz.ec.sha256(__file__),
        reused_sha256={Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in (tagger, *tagger.REUSED)},
        mv36_sha256={'freeze.json': MV36_FREEZE, WEIGHTS: mz.ec.sha256(MV36/WEIGHTS)},
        token_ids_sha256=before['token_ids_sha256'], model=before['model'], environment=tagger.environment(),
        settings=SETTINGS, bars=dict(section_seconds=SECTION_BAR, report_seconds=REPORT_BAR),
        counts=dict(sections=len(texts), bins={name: of(some) for name, some in bins.items()}, report=of(report)),
        drawn=dict(bins=bins, report=report)), texts


def public(snapshot):
    """The freeze without the sections' numbers: what the tracked record repeats."""
    return {k: v for k, v in snapshot.items() if k != 'drawn'}


def freeze():
    if (OUT/'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists')
    snapshot, _ = _build()
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    mt._publish(OUT/'freeze.json', snapshot)
    return snapshot


def _confirmed(record_root):
    path = OUT/'freeze.json'
    try:
        record = preregistration.require_confirmed(GATE, root=record_root)
    except preregistration.PreregistrationError as e:
        raise SystemExit(f'refused: {e}') from None
    if not ms.on_main(Path(record_root)/f'{GATE}.json'):
        raise SystemExit('refused: the confirmed record is not merged to main')
    if not path.is_file() or mz.ec.sha256(path) != record.get('freeze_sha256'):
        raise SystemExit('refused: freeze differs from confirmed record')
    if record.get('module_sha256') != mz.ec.sha256(__file__):
        raise SystemExit('refused: module differs from confirmed record')
    snapshot, texts = _build()
    if json.loads(json.dumps(snapshot)) != json.loads(path.read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from freeze')
    return snapshot, texts, record['freeze_sha256']


# --- timing ---------------------------------------------------------------------------------------------------------

def repeated(calls, repeats):
    """{name: its seconds}: rounds over all calls, each in a new order; the first rounds are thrown away."""
    out = {name: [] for name in calls}
    for number in range(SETTINGS['rounds_thrown_away'] + repeats):
        for i in np.random.default_rng([SETTINGS['order_seed'], number]).permutation(len(calls)):
            name = list(calls)[i]
            seconds = calls[name]()
            if number >= SETTINGS['rounds_thrown_away']:
                out[name].append(seconds)
    return out


def batched(net, units, precision, device):
    """Per unit its (sentences, 9) probabilities, all units in one padded pass."""
    import torch
    net.eval()
    ids = torch.full((len(units), max(len(u['ids']) for u in units)), net.encoder.config.pad_token_id)
    mask = torch.zeros_like(ids)
    for i, u in enumerate(units):
        ids[i, :len(u['ids'])], mask[i, :len(u['ids'])] = torch.tensor(u['ids']), 1
    row = torch.tensor([i for i, u in enumerate(units) for _ in u['marks']], device=device)
    at = torch.tensor([m for u in units for m in u['marks']], device=device)
    cast = torch.autocast(torch.device(device).type, dtype=torch.bfloat16) if precision == AUTOCAST \
        else contextlib.nullcontext()
    with torch.inference_mode():
        with cast:
            states = net.encoder(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
        p = torch.softmax(net.head(states[row, at].float()), 1).cpu().numpy().astype(np.float64)
    return np.split(p, np.cumsum([len(u['marks']) for u in units])[:-1])


def _engine(machine):
    """MV-36's engine on the machine the arm names; refuses another card."""
    if Path(sys.prefix).resolve() != tagger.PYTHON.parent.parent.resolve():
        raise SystemExit(f'refused: this stage runs with {tagger.PYTHON}')
    import torch
    torch.set_num_threads(MACHINES[machine]['threads'])
    card = MACHINES[machine]['card']
    if card is None:
        return tagger.Engine(tagger.published_encoder, 'cpu')
    if not torch.cuda.is_available() or card not in torch.cuda.get_device_name():
        raise SystemExit(f'refused: this lease gives no {card}')
    engine = tagger.Engine(tagger.published_encoder, 'cuda')
    if engine.precision != AUTOCAST:
        raise SystemExit('refused: the card gives no bfloat16')
    return engine


def measure(machine, precision, sections, report, longest, warm):
    """One fresh process: a cold start and, if ``warm``, every series. ``sections``: {number: texts}."""
    began = time.perf_counter()
    engine = _engine(machine)
    ready = time.perf_counter()
    tokenizer, net = tagger.load_tokenizer(tagger.MODEL_DIR), engine.load(MV36/WEIGHTS)
    if precision == HALF:
        import torch
        net.encoder.to(torch.bfloat16)
    numbers = []

    def single(units):
        return engine.probabilities(net, units, precision=precision)

    def in_batches(units):
        units, step = sorted(units, key=lambda u: len(u['ids'])), SETTINGS['batch']
        return [p for i in range(0, len(units), step)
                for p in batched(net, units[i:i + step], precision, engine.device)]

    def timed(way, numbers_of):
        def once():
            start = time.perf_counter()
            answer = way([u for i in numbers_of for u in tagger.inputs(tokenizer, sections[i])])
            seconds = time.perf_counter() - start  # the answer is on the CPU, so the card has finished
            numbers.append(all(np.isfinite(p).all() for p in answer))
            return seconds
        return once
    loaded = time.perf_counter()
    first = timed(single, [longest])()
    out = dict(cold=dict(library=ready - began, load=loaded - ready, first_section=first,
                         total=time.perf_counter() - began), card=engine.card)
    if warm:
        asked = MACHINES[machine]
        out['sections'] = repeated({i: timed(single, [i]) for i in sections if i in warm},
                                   asked['section_repeats'])
        out['report'] = repeated({'one at a time': timed(single, report), 'batches': timed(in_batches, report)},
                                 asked['report_repeats'])
        out['peak_memory_bytes'] = engine.memory()
    return out | dict(all_numbers=all(numbers))


def _fresh(*asked):
    """``measure`` in a new interpreter, which has not imported the training library."""
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as pool:
        return pool.submit(measure, *asked).result()


def _around():
    """What else the box was doing: private, since it names other projects' jobs."""
    try:
        status = subprocess.run(['/work/gpuqueue/bin/gq', 'status'], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        status = None
    return dict(at=time.time(), load_average=os.getloadavg(), gq_status=status)


def _time(snapshot, texts, digest, machine):
    asked, folder = MACHINES[machine], OUT/machine
    if any(os.environ.get(k) != str(asked['threads']) for k in CAPS):
        raise SystemExit(f"refused: {machine} runs with {', '.join(CAPS)} at {asked['threads']}")
    folder.mkdir(mode=0o700, exist_ok=True)
    with tagger.mv18._exclusive(folder):
        if tagger._stored(folder, 'times', digest) is None:
            bins, report = snapshot['drawn']['bins'], snapshot['drawn']['report']
            drawn, longest = [i for some in bins.values() for i in some], bins['longest section'][0]
            sections, before = {i: texts[i] for i in {*drawn, *report}}, _around()
            arms = {p: _fresh(machine, p, sections, report, longest, drawn) for p in asked['precisions']}
            own = asked['precisions'][0]
            cold = [arms[own]['cold']] + [_fresh(machine, own, sections, report, longest, [])['cold']
                                          for _ in range(SETTINGS['cold_starts'] - 1)]
            mt._publish(folder/'times.json', tagger._plain(dict(
                freeze_sha256=digest, machine=machine, arms=arms, cold_starts=cold, before=before, after=_around(),
                thread_caps={k: os.environ.get(k) for k in CAPS}, lease=os.environ.get('GQ_LEASE'))))
    return dict(complete=machine)


# --- figures --------------------------------------------------------------------------------------------------------

def spread(seconds):
    return dict(median=float(np.median(seconds)), p95=float(np.percentile(seconds, 95, method='linear')),
                times=len(seconds))


def figures(arm, bins):
    """Per length bin and for a whole report, the median and the 95th percentile."""
    return dict(sections={name: spread([x for i in some for x in arm['sections'][str(i)]])
                          for name, some in bins.items()},
                report={way: spread(x) for way, x in arm['report'].items()}, all_numbers=arm['all_numbers'])


def decide(own):
    """The row's readings in its order. ``own``: {machine: figures at MV-36's own precision there}."""
    of = {name: dict(section=max(x['p95'] for x in f['sections'].values()),
                     report=min(x['p95'] for x in f['report'].values())) for name, f in own.items()}
    meets = lambda name: of[name]['section'] <= SECTION_BAR and of[name]['report'] <= REPORT_BAR
    if not all(f['all_numbers'] for f in own.values()):
        number = 1
    else:
        number = next((n for n, name in ((2, 'cpu-8'), (3, 'gpu.a2000'), (4, 'gpu.3090')) if meets(name)), 5)
    text, leads_to = READINGS[number]
    return dict(number=number, text=text, qualifier=QUALIFIER, leads_to=leads_to, judged_on=of,
                order='unaudited; the D-023 audit comes before this reading is reported')


def _read(snapshot, digest):
    if (OUT/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    stored = {name: tagger._stored(OUT/name, 'times', digest) for name in MACHINES}
    if absent := [name for name, x in stored.items() if x is None]:
        raise SystemExit(f"refused: no times of {', '.join(absent)}")
    bins = snapshot['drawn']['bins']
    figs = {name: {p: figures(arm, bins) for p, arm in x['arms'].items()} for name, x in stored.items()}
    cold = {name: {k: spread([c[k] for c in x['cold_starts']]) for k in x['cold_starts'][0]}
            for name, x in stored.items()}
    granted = lambda x: x['gq_status'] and sum(' granted ' in line for line in x['gq_status'].splitlines())
    result = dict(
        row='MV-55', freeze_sha256=digest,
        reading=decide({name: figs[name][m['precisions'][0]] for name, m in MACHINES.items()}),
        figures=figs, cold_starts=cold, counts=snapshot['counts'],
        around={name: {when: dict(load_average=x[when]['load_average'], leases_granted=granted(x[when]))
                       for when in ('before', 'after')} | dict(lease=x['lease'], thread_caps=x['thread_caps'])
                for name, x in stored.items()},
        peak_memory_bytes={name: {p: a['peak_memory_bytes'] for p, a in x['arms'].items()}
                           for name, x in stored.items()},
        cards={name: x['arms'][MACHINES[name]['precisions'][0]]['card'] for name, x in stored.items()})
    mt._publish(OUT/'results.json', tagger._plain(result))
    return result | dict(results_sha256=mz.ec.sha256(OUT/'results.json'))


# --- commands -------------------------------------------------------------------------------------------------------

def run(stage, machine=None, record_root=preregistration.DEFAULT_ROOT):
    snapshot, texts, digest = _confirmed(record_root)
    if not os.environ.get('GQ_LEASE', '').strip():
        raise SystemExit('refused: this stage requires a gq lease')
    if stage == 'time':
        return _time(snapshot, texts, digest, machine)
    with tagger.mv18._exclusive(OUT):
        return _read(snapshot, digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description="MV-55: how long MV-36's encoder takes per section")
    parser.add_argument('stage', choices=['freeze', 'time', 'read'])
    parser.add_argument('machine', nargs='?', choices=list(MACHINES))
    asked = parser.parse_args(argv)
    if (asked.stage == 'time') != bool(asked.machine):
        parser.error('a machine goes with time, and only with it')
    result = public(freeze()) | dict(freeze_sha256=mz.ec.sha256(OUT/'freeze.json')) if asked.stage == 'freeze' \
        else run(asked.stage, asked.machine)
    print(json.dumps(tagger._plain(result), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
