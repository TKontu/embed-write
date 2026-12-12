"""SQ-06: is the opening of a section in the text or in the reader's eye (D-082)?

Two readers label fresh sections in two displays: as MV-20 showed them, and with the heading gone and the last
paragraphs of the section before (the lead) run in ahead. The rule is frozen in row SQ-06 of
``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design until step 2 runs it::

    python -m experiments.move_openings {freeze,smoke,cloud,local,read}

Only ``freeze`` runs before the record is reviewed and merged. Labels are those of language models.

MV-20's sender, journal, record check and publisher run here from a private instance of ``moves_targets`` with this
row's arms, caps and gate (as MV-19 did with MV-18), so the pinned module and its callers stay as they are.

Memory: the frame is streamed and one document's text is held while its sections are judged; the drawn sections' text
and prompts are then held together, as in MV-20.

Points the row leaves open, settled here before any label:

- A section before this one that holds no frame sentence has no lead, so the section falls at (e).
- The smoke section is the first development section of MV-16, in its stored order, that has a lead ((d) and (e)).
- "The target sentences of a display" are all it lists, so the lead's count in *hidden*. The kappa of reading (3) is
  over the sentences after the first of all sections, also one left out of E, that the reader answered twice.
- With no section left E is not a number: neither shown nor ruled out.
- The start condition is read once, before the journal holds a request. A page or an answer that cannot be read
  refuses; a page without an answer counts as met.
- Beside: a false opening needs an answered first lead sentence, and has its own sections; kappa between the readers
  is over the sections' own sentences in both displays, so that the two figures rest on the same ones.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments import annotation_sample
from experiments import epistemic_frame as ef
from experiments import membership
from experiments import move_ends as me
from experiments import move_order as mo
from experiments import moves_inventory as mi
from experiments import moves_reader_budget as budget
from experiments import moves_reader_local as mv18
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration
from experiments import trial_provider as tp
from service import review_moves
from service.review_calibration import Refusal

GATE = 'move_openings'
ROOT, OUT, ALIAS = mt.ROOT, mt.OUT.with_name('sq06-r313'), mt.ALIAS
READERS, DISPLAYS = 'LD', ('seen', 'hidden')
CHUNK = {'L': mz.LIMITS['minimax'][0], 'D': mz.LIMITS['deepseek'][0]}
SEED, DRAWS, PER_DOCUMENT, STORED = 20261218, 2000, 3, 40
LEAD = (5, 12)
EXPECTED = dict(falling=dict(a=40, b=0, c=112, d=3, e=307, f=26), sections=430, documents=31)
DRAWN = dict(sections=65, one=13, two=2, three=16)
CAPS, SMOKE_CAPS = {'cloud': 600, 'local': 1000}, {'cloud': 6, 'local': 6}
STAGES = {'smoke': ('smoke_L_seen', 'smoke_L_hidden', 'smoke_D_seen', 'smoke_D_hidden'),
          'cloud': ('D_seen', 'D_hidden'), 'local': ('L_seen', 'L_hidden')}
PAGE, NO, NO_LIMIT = review_moves.PAGE, review_moves.OPTIONS[2], 2
UNANSWERED_BAR, KAPPA_BAR = .10, .55
QUALIFIER = ("on labels of two language models, 65 sections of 31 documents, no expert or operator judgment; the "
             "text's own change of subject and its paragraph break at the start stay in view")
READINGS = ('the readers do not answer steadily',
            'the opening pattern does not come back on fresh sections',
            'the hidden display changes the labels everywhere',
            'the opening still stands out when the heading and the visible start are hidden',
            'no opening pattern of 0.40 bits or more when the heading and the visible start are hidden; a weaker one '
            'is not excluded',
            'cannot tell at this size')
NOTHING = 'nothing is built on the pattern, and no further opening row is drawn on this corpus'
CONSEQUENCES = (NOTHING, NOTHING, NOTHING,
                'the readers do not need the heading and the visible start; step 2 may describe openings on this '
                "corpus, as labels of language models, and the planner may draft one row that names them, after "
                "MV-22's answers; it does not show that the labels are right, and a change of subject at the start "
                'is a cue of the text that stays',
                'the pattern is not used; step 2 stays at description', NOTHING)

engine = budget._private_module(mt)
engine.GATE, engine.STAGES, engine.CAPS, engine.SMOKE_CAPS = GATE, STAGES, CAPS, SMOKE_CAPS
engine.PROVIDER = {f'D_{display}': 'deepseek' for display in DISPLAYS}  # any other arm goes to the local reader


# --- population and draw ------------------------------------------------------------------------------------------

def begins(paragraph):
    """Condition (c): the paragraph holds a frame sentence and begins with it."""
    return bool(paragraph['frame']) and mz.norm(paragraph['text']).startswith(mz.norm(paragraph['frame'][0]))


def lead_of(paragraphs):
    """The shortest run of a section's last paragraphs that can lead, as its numbers of paragraphs and sentences."""
    sentences = 0
    for n in range(1, len(paragraphs)):  # never as far as the first paragraph
        sentences += len(paragraphs[-n]['frame'])
        if sentences > LEAD[1]:
            break
        if sentences >= LEAD[0] and begins(paragraphs[-n]):
            return dict(paragraphs=n, sentences=sentences)
    return None


def _source(paras, index):
    """The section's source paragraphs' positions in the document, and whether they stand together."""
    at = [i for i, p in enumerate(paras) if p['index'] == index]
    return at, at == list(range(at[0], at[-1] + 1))


def lead_before(index, paras, keys):
    """The neighbour and its lead for the section at ``index``; None without one, at (d) or (e)."""
    start = _source(paras, index)[0][0]
    if start == 0:
        return None
    before = paras[start - 1]['index']
    at, together = _source(paras, before)
    lead = lead_of([paras[i] for i in at]) if together and before in keys else None
    return lead and dict(neighbour=keys[before], **lead)


def place(key, index, paras, keys, main, spent):
    """The letter of the first condition the section fails, or its neighbour and lead."""
    at, together = _source(paras, index)
    if key in main:
        return 'a'
    if not together:
        return 'b'
    if not begins(paras[at[0]]):
        return 'c'
    if at[0] == 0:
        return 'd'
    found = lead_before(index, paras, keys)
    if not found:
        return 'e'
    return 'f' if found['neighbour'] in main or found['neighbour'] in spent else found


def _documents(root, record, frame, sections, wanted):
    """Per wanted document its source paragraphs, each with its section index and frame sentences in order."""
    converted = Path(mz.entry_path(record['inputs']['converted_sources'], root))
    by_doc = defaultdict(list)
    for key in sections:
        if key[0] in wanted:
            by_doc[key[0]].append(key)
    for doc, rows in ef._documents(frame):
        if doc not in wanted:
            continue
        text = {r['sentence_id']: r['text'] for r in rows}
        markdown = (converted/doc).read_text(encoding='utf-8')
        paras = [dict(index=index, text=body, frame=[])
                 for _, _, index, body in annotation_sample._sections(markdown, {})]
        for key in by_doc.pop(doc):
            s = sections[key]
            sids = iter(s['sentences'])
            for p in s['paragraphs']:
                paras[p]['frame'] = [text[next(sids)] for _ in range(s['frame_size'][p])]
        yield doc, paras, {sections[k]['index']: k for k in sections if k[0] == doc}
    if by_doc:
        raise SystemExit('refused: a document is not in the frame')


def population(root, record, frame, sections, pool, main, spent, practice):
    """Every pool section's first failed condition or lead, and the practice sections' leads."""
    fell, found, leads = {}, {}, {}
    by_doc = defaultdict(list)
    for key in pool:
        by_doc[key[0]].append(key)
    for doc, paras, keys in _documents(root, record, frame, sections, {k[0] for k in [*pool, *practice]}):
        for key in by_doc[doc]:
            got = place(key, sections[key]['index'], paras, keys, main, spent)
            (fell if isinstance(got, str) else found)[key] = got
        for key in practice:
            if key[0] == doc:
                leads[key] = lead_before(sections[key]['index'], paras, keys)
    return dict(fell=fell, found=found, leads=leads)


def draw(found):
    rng, drawn = np.random.default_rng(SEED), []
    for doc in sorted({k[0] for k in found}):
        keys, taken = sorted(k for k in found if k[0] == doc), []
        for i in rng.permutation(len(keys)):
            key = keys[i]
            if len(taken) < PER_DOCUMENT and not any(
                    found[key]['neighbour'] == other or found[other]['neighbour'] == key for other in taken):
                taken.append(key)
        drawn += taken
    return drawn


def _same(what, got, expected):
    if got != expected:
        raise SystemExit(f'refused: {what} counts {got} differ from {expected}')


# --- plan ---------------------------------------------------------------------------------------------------------

def fixed_scores():
    """SQ-05's score of each move at the opening, per reader, from MV-20's stored sections, none held out."""
    labels, scores = mo.stored()['labels'], {}
    for reader in READERS:
        fitted = me.analyze(labels[reader])
        if fitted['sections'] != STORED:
            raise SystemExit(f'refused: the scores of {reader} do not rest on {STORED} sections')
        # The common denominator (40 + 4.5) of the two probabilities cancels.
        scores[reader] = {m: float(np.log2((c['count'] + .5) / (c['sum_shares'] + .5)))
                          for m, c in fitted['ends']['opening']['moves'].items()}
    return scores


def hidden_view(neighbour, own, lead):
    return dict(heading=None, paragraphs=neighbour['paragraphs'][-lead['paragraphs']:] + own['paragraphs'])


def _module_hash():
    return mz.ec.sha256(__file__)


def _build(root):
    source = root/'moves/zones2-r313'
    record, f, sections, paths = mz._stage_setup(root, source, None, mz.GATE_2)
    first = json.loads(paths['mv10_freeze'].read_bytes())
    eligible, mv20 = mt._draw(sections, (first, f))
    spent = {tuple(k) for old in (first, f) for part in ('development', 'main', 'reread') for k in old[part]}
    # mt._draw returns its counts, not its pool: the same conditions again, held to the same counts.
    pool = [k for k, s in sorted(sections.items())
            if k not in spent and 10 <= len(s['sentences']) <= 40 and len(s['paragraphs']) >= 3]
    _same('eligible', dict(sections=len(pool), documents=len({k[0] for k in pool}),
                           sentences=sum(len(sections[k]['sentences']) for k in pool)), eligible)
    practice = [tuple(k) for k in f['development']]
    got = population(root, record, paths['frame.jsonl'], sections, pool, set(mv20), spent, practice)
    found, fell = got['found'], Counter(got['fell'].values())
    _same('population', dict(falling={c: fell[c] for c in 'abcdef'}, sections=len(found),
                             documents=len({k[0] for k in found})), EXPECTED)
    drawn = draw(found)
    each = Counter(Counter(k[0] for k in drawn).values())
    _same('draw', dict(sections=len(drawn), one=each[1], two=each[2], three=each[3]), DRAWN)
    smoke = next((k for k in practice if got['leads'][k]), None)
    if smoke is None:
        raise SystemExit('refused: no development section has a lead')
    leads = {k: found[k] for k in drawn} | {smoke: got['leads'][smoke]}

    inventory = json.loads(paths['inventory'].read_bytes())
    names, rendered = [m['name'] for m in inventory['moves']], mi.render_inventory(inventory)
    if (*names, mi.OTHER) != mo.MOVES:
        raise SystemExit('refused: the inventory differs')
    views = mz.section_views(root, record, sections, sorted({*leads, *(v['neighbour'] for v in leads.values())}))
    displays = {'seen': {k: views[k] for k in leads},
                'hidden': {k: hidden_view(views[v['neighbour']], views[k], v) for k, v in leads.items()}}
    rows = []
    for key in (*drawn, smoke):
        own, lead = len(sections[key]['sentences']), leads[key]['sentences']
        if [len(mt._frame(displays[d][key])) for d in DISPLAYS] != [own, lead + own]:
            raise SystemExit('refused: a display lists another number of sentences')
        rows.append(dict(section=list(key), neighbour=list(leads[key]['neighbour']), sentences=own,
                         lead_paragraphs=leads[key]['paragraphs'], lead_sentences=lead,
                         mv09=bool(sections[key]['touched'])))
    *rows, smoke_row = rows
    jobs = {}
    for arms in STAGES.values():
        for arm in arms:
            reader, display = arm.removeprefix('smoke_').split('_')
            jobs[arm] = []
            for key in [smoke] if arm.startswith('smoke_') else drawn:
                view = displays[display][key]
                chunks = mz.chunks(len(mt._frame(view)), CHUNK[reader])
                for chunk in chunks[:1] if arm.startswith('smoke_') else chunks:
                    jobs[arm].append(mt.Job(key, chunk, mt._prompt(view, chunk, rendered, reader)))

    modules = (mt, me, mo, mz, mi, mv18, budget, mt.LOCAL, tp, annotation_sample, ef, membership, review_moves)
    inputs = {k: mz.record_input(record, k, root)[1] for k in paths}
    inputs |= {'mv16_freeze': mz.ec.sha256(source/'freeze.json'),
               **{f'mv20_{name}': digest for name, digest in mo.SHA256.items()}}
    own = sum(r['sentences'] for r in rows)
    snapshot = dict(
        row='SQ-06', module_sha256=_module_hash(),
        reused_sha256={Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in modules}, inputs_sha256=inputs,
        mv16_record_sha256=f['record_sha256'],
        counts=dict(eligible=len(pool), falling={c: fell[c] for c in 'abcdef'}, sections=len(found),
                    documents=len({k[0] for k in found})),
        drawn=dict(DRAWN), draw=rows, smoke=smoke_row,
        sentences=dict(seen=own, hidden=own + sum(r['lead_sentences'] for r in rows)),
        jobs={a: len(js) for a, js in jobs.items()}, prompts_sha256={a: mt._digest(js) for a, js in jobs.items()},
        scores=fixed_scores(),
        cloud={'deepseek': dict(model=tp.PROVIDERS['deepseek'][2], temperature=0, max_tokens=tp.MAX_TOKENS,
                                timeout=120, reasoning=tp._REASONING_OFF['deepseek']) | mz.SETTINGS_2['deepseek']},
        local=dict(base=engine.BASE, alias=ALIAS, timeout=mt.LOCAL.TIMEOUT, max_tokens=mt.LOCAL.MAX_TOKENS,
                   temperature=0, presence_penalty=mt.LOCAL.PRESENCE_PENALTY),
        chunks=dict(CHUNK), attempts=mz.ATTEMPTS, caps=dict(CAPS), smoke_caps=dict(SMOKE_CAPS), draws=DRAWS,
        seeds=dict(draw=SEED, interval=SEED), bars=dict(unanswered=UNANSWERED_BAR, kappa=KAPPA_BAR),
        start_condition=dict(page=PAGE, answer=NO, refuses_at=NO_LIMIT))
    return mt.Plan(snapshot, jobs, rows, names, record)


engine._build, engine._module_hash = _build, _module_hash


def freeze(root=ROOT, out=OUT):
    return engine.freeze(root, out)


# --- sending ------------------------------------------------------------------------------------------------------

def _confirmed(root, out, record_root):
    try:
        record = preregistration.require_confirmed(GATE, root=record_root)
    except preregistration.PreregistrationError as e:
        raise SystemExit(f'refused: {e}') from None
    if 'D-082' not in str(record.get('opt_in', '')):
        raise SystemExit('refused: the opt_in does not cite D-082')
    # MV-20's check asks for D-078 as well: D-082 extends its item 4, so the opt_in names both.
    return engine._confirmed(root, out, record_root)


def start_condition(root):
    """How many of MV-22's stored answers say "No, mostly not"; refuses at two, or if the page cannot be read."""
    review = root/'review-server'
    try:
        if PAGE not in json.loads((review/'pages.json').read_text(encoding='utf-8')):
            raise Refusal('page not listed')
        answers = review_moves.summary(root/'moves/mv22-r313', review/'answers.json')['answers']
    except (Refusal, OSError, ValueError, KeyError) as e:
        raise SystemExit(f"refused: MV-22's answers cannot be read ({type(e).__name__})") from None
    count = sum(a['choice'] == NO for a in answers)
    if count >= NO_LIMIT:
        raise SystemExit(f'refused: {count} of MV-22\'s answers are "{NO}"')
    return count


def run(stage, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, env_file=None, *, sleep=time.sleep):
    plan, digest = _confirmed(root, out, record_root)
    lease = os.environ.get('GQ_LEASE', '').strip()
    if stage in ('local', 'smoke') and not lease:
        raise SystemExit('refused: local reader requires a gq lease')
    with mv18._exclusive(out):
        events = engine._events(out, digest)
        if stage == 'read':
            return _read(plan, out, digest, events)
        if not any(e['event'] == 'sent' for e in events):
            start_condition(root)
        return engine._send(stage, plan, out, digest, events, lease, env_file, sleep)


# --- reading ------------------------------------------------------------------------------------------------------

def gain(labels, scores):
    """Score of the first label less the mean over all labelled ones; None when the first is unanswered."""
    if labels[0] is None:
        return None
    return float(scores[labels[0]] - np.mean([scores[m] for m in labels if m is not None]))


def figure(gains, docs):
    """E and its interval over resampled documents with their sections."""
    order = sorted(set(docs))
    counts = dict(sections=len(gains), documents=len(order))
    if not gains:
        return dict(E=None, interval=[None, None], shown=False, ruled_out=False, **counts)
    at = [order.index(d) for d in docs]
    sums, sizes = np.bincount(at, weights=gains), np.bincount(at)
    idx = np.random.default_rng(SEED).integers(0, len(order), size=(DRAWS, len(order)))
    low, high = np.percentile(sums[idx].sum(axis=1) / sizes[idx].sum(axis=1), [2.5, 97.5]).tolist()
    e = float(np.mean(gains))
    return dict(E=e, interval=[low, high], **me.bars(e, low, high), **counts)


def _kappa(a, b):
    both = [(x, y) for x, y in zip(a, b, strict=True) if None not in (x, y)]
    k = mi.kappa([x for x, _ in both], [y for _, y in both])
    return k if mt._finite(k) else None


def decide(unanswered, figures, kappas):
    """The number of the first reading whose condition holds."""
    every = lambda display, bar: all(figures[r][display][bar] for r in READERS)
    if any(unanswered[r][d] > UNANSWERED_BAR for r in READERS for d in DISPLAYS):
        return 1
    if not every('seen', 'shown'):
        return 2
    if not all(mt._finite(kappas[r]) and kappas[r] >= KAPPA_BAR for r in READERS):
        return 3
    return 4 if every('hidden', 'shown') else 5 if every('hidden', 'ruled_out') else 6


def summarize(rows, labels, scores):
    """Reading and figures. ``labels[reader][display]`` holds one list per row, the lead's labels first in hidden."""
    flat = lambda lists: [m for s in lists for m in s]
    own = {r: dict(seen=labels[r]['seen'], hidden=[s[row['lead']:] for s, row in zip(labels[r]['hidden'], rows)])
           for r in READERS}
    unanswered = {r: {d: sum(m is None for m in flat(labels[r][d])) / len(flat(labels[r][d])) for d in DISPLAYS}
                  for r in READERS}
    kappas = {r: _kappa(*(flat(s[1:] for s in own[r][d]) for d in DISPLAYS)) for r in READERS}
    figures, left_out = {}, {}
    beside = {k: {} for k in ('difference', 'false_opening', 'hidden_by_chunk_start', 'opening_moves', 'without_mv09')}
    for r in READERS:
        gains = {d: [gain(s, scores[r]) for s in own[r][d]] for d in DISPLAYS}
        kept = [i for i in range(len(rows)) if None not in (gains['seen'][i], gains['hidden'][i])]
        left_out[r] = len(rows) - len(kept)
        of = lambda values, where: figure([values[i] for i in where], [rows[i]['doc'] for i in where])
        figures[r] = {d: of(gains[d], kept) for d in DISPLAYS}
        difference = {i: gains['seen'][i] - gains['hidden'][i] for i in kept}
        beside['difference'][r] = {k: v for k, v in of(difference, kept).items() if k not in ('shown', 'ruled_out')}
        false = [gain(s[:row['lead']], scores[r]) for s, row in zip(labels[r]['hidden'], rows)]
        beside['false_opening'][r] = of(false, [i for i, g in enumerate(false) if g is not None])
        first = [i for i in kept if rows[i]['lead'] % CHUNK[r] == 0]
        beside['hidden_by_chunk_start'][r] = dict(first=of(gains['hidden'], first),
                                                  later=of(gains['hidden'], [i for i in kept if i not in first]))
        votes = {d: Counter(s[0] for s in own[r][d]) for d in DISPLAYS}
        beside['opening_moves'][r] = {d: {m: votes[d][m] for m in mo.MOVES} | {'unanswered': votes[d][None]}
                                      for d in DISPLAYS}
        unread = [i for i in kept if not rows[i]['mv09']]
        beside['without_mv09'][r] = {d: of(gains[d], unread) for d in DISPLAYS}
    beside['between_readers'] = {d: _kappa(*(flat(own[r][d]) for r in READERS)) for d in DISPLAYS}
    number = decide(unanswered, figures, kappas)
    return dict(number=number, reading=READINGS[number-1], qualifier=QUALIFIER, consequence=CONSEQUENCES[number-1],
                unanswered_share=unanswered, left_out=left_out, figures=figures, kappa_between_displays=kappas,
                beside=beside)


def _read(plan, out, digest, events):
    if (out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    outcomes = {(e['arm'], e['job']): e['labels'] for e in events if e['event'] == 'outcome'}
    at = {tuple(r['section']): i for i, r in enumerate(plan.rows)}
    labels = {r: {d: [[] for _ in plan.rows] for d in DISPLAYS} for r in READERS}
    for arm, jobs in plan.jobs.items():
        for i, job in enumerate(jobs):
            if (arm, i) not in outcomes:
                raise SystemExit('refused: a job has no outcome')
            got = outcomes[arm, i]
            if arm.startswith('smoke_'):
                if None in got:
                    raise SystemExit('refused: smoke fault requires review')
                continue
            reader, display = arm.split('_')
            section = labels[reader][display][at[job.section]]
            if job.chunk != (len(section), len(section) + len(got)):
                raise SystemExit('refused: labels are not in reading order')
            section += got
    rows = [dict(doc=r['section'][0], lead=r['lead_sentences'], mv09=r['mv09']) for r in plan.rows]
    scores, counts = plan.snapshot['scores'], {}
    for arm in plan.jobs:
        log = [e for e in events if e['arm'] == arm]
        counts[arm] = dict(requests=sum(e['event'] == 'sent' for e in log),
                           attempts=sum(e['event'] in ('attempt', 'outcome') for e in log),
                           failed_jobs=sum(e['event'] == 'outcome' and None in e['labels'] for e in log),
                           length_cuts=sum(bool(e.get('cut')) for e in log))
    result = dict(row='SQ-06', freeze_sha256=digest, **summarize(rows, labels, scores), scores=scores, counts=counts,
                  lease_ids=sorted({e['lease_id'] for e in events if e.get('lease_id')}), numpy=np.__version__,
                  thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                                              'MKL_NUM_THREADS')})
    engine._publish(out/'results.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('freeze', *STAGES, 'read'):
        sub = stages.add_parser(name)
        if name in ('smoke', 'local'):
            sub.add_argument('--env-file', type=Path)
    args = parser.parse_args()
    if args.stage == 'freeze':
        snapshot = freeze()
        result = {k: snapshot[k] for k in ('counts', 'drawn', 'sentences', 'jobs', 'caps')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        result = run(args.stage, env_file=getattr(args, 'env_file', None))
        if result.get('stop', '').startswith('waiting:'):
            raise SystemExit(result['stop'])
        if args.stage == 'read':
            result = {k: result[k] for k in ('number', 'reading', 'qualifier', 'consequence')}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
