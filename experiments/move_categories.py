"""MV-23: do the sentences the readers disagree on do something the eight moves have no name for (D-084)?

The rule is frozen in row MV-23 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design until
step 2 runs it::

    python -m experiments.move_categories {freeze,clusters,name,group,label,read}

``freeze`` and ``clusters`` make no request and run before the record is reviewed. The other stages refuse until the
confirmed record stands on ``origin/main`` as it stands here. Labels are those of language models.

MV-20's sender, journal and publisher run here from a private instance of ``moves_targets`` with this row's arms and
cap (as SQ-06 did), and its parser is set per arm, so the pinned modules and their callers stay as they are.

Memory: the vectors are memory-mapped and one document is held at a time; the 40 sections' text and prompts are held.

Points the row leaves open, settled here before any request:

- A question of the decision procedure is the definition with its verbs in base form ("Does it mark how sure ...?").
  ``group`` is asked for definitions that already complete that question.
- A ``group`` reply is read strictly: at most four lines of three fields, or "none". Only harmless dressing is dropped:
  quotes or backticks round a name, code fences, and one heading before the functions (a line without "|", or a
  table's head). A definition written as a question loses its "Does it" and its "?". A name of the inventory, a name
  given twice, a "?" left in a definition or any other line makes the reply unreadable, and it is asked again as a job
  of any arm is.
- A function of ``group`` that has a candidate's name is proposed as "<name> (from group)", entered candidate or not.
- ``nmi`` per k is the median over the 20 seeds, as in MV-09.
- The one-against-the-rest kappa rests on the sentences both readers answered in the arm. Resamples in which it is
  not a number are left out of the interval and counted, as in MV-20.
- The share that orders the proposals is of all unsettled sentences of half B, answered or not.
- The attempts of a job are its replies. A request lost in transport counts toward the cap and not toward the three,
  and three losses in a row stop the pass to be resumed, as in MV-20.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import time

import numpy as np

from experiments import epistemic_stats as es
from experiments import move_order as mo
from experiments import moves_inventory as mi
from experiments import moves_reader_budget as budget
from experiments import moves_reader_local as mv18
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import placement_recovery
from experiments import preregistration
from experiments import trial_provider as tp

GATE = 'move_categories'
ROOT, OUT = mt.ROOT, mt.OUT.with_name('mv23-r313')
READERS = {'M': 'minimax', 'D': 'deepseek'}
SEED_HALVES, SEED_PHRASES, SEED_INTERVAL, DRAWS = 23001, 23003, 23004, 2000
K_GRID, KM_SEEDS = (4, 6, 8), tuple(range(20))
EXPECTED = dict(A=dict(documents=20, sentences=473, unsettled=198, settled=275),
                B=dict(documents=20, sentences=453, unsettled=188, settled=265))
CAPS, FIRST_REQUESTS = {'cloud': 600}, 450
NEW_ARMS = ('data', 'candidates')
ARMS = ('name_M', 'name_D', 'group', *(f'{arm}_{r}' for arm in NEW_ARMS for r in READERS))
MAX_FUNCTIONS, MAX_PROPOSED, SAME = 4, 3, .5
UNANSWERED_BAR, SHARE_BAR, KAPPA_BAR, LOWER_BAR, RATIO_BAR, DOCUMENT_BAR = .10, .05, .40, .20, 2, 5
QUALIFIER = 'on labels of two language models, 20 sections of 20 documents, no expert or operator judgment'
READINGS = ('the readers do not answer steadily', 'categories are missing: ',
            'no tried category enters: a missing category is not shown; the gaps may be overlaps between existing '
            'moves or reader noise')
CONSEQUENCES = ('the planner decides',
                'one row that reads the eight and the entered categories on fresh sections beside the eight alone, '
                'before the inventory changes',
                'a row on the two most confused pairs, merging or redrawing the line, also on fresh sections')

# Definitions are the row's, word for word. ``question`` is the same text in base form; ``not`` is fixed by the record.
CANDIDATES = [
    {'name': 'hedge',
     'definition': 'marks how sure the writer is of a claim (may, seems, probably) without naming an exception',
     'question': 'mark how sure the writer is of a claim (may, seems, probably) without naming an exception',
     'not': 'A condition, exception or counterpoint that limits what was said (that is qualify).'},
    {'name': 'cite',
     'definition': "says that a statement or finding is someone else's and whose",
     'question': "say that a statement or finding is someone else's and whose",
     'not': 'An entry in a list of references (that is apparatus), or a finding of the writers themselves (report).'},
    {'name': 'define',
     'definition': 'says what a term or symbol means in this text',
     'question': 'say what a term or symbol means in this text',
     'not': 'Saying what a thing is like or how it is made up, when no term is given its meaning (that is describe).'},
    {'name': 'compare',
     'definition': 'sets two or more things side by side to show a likeness or difference',
     'question': 'set two or more things side by side to show a likeness or difference',
     'not': 'An objection or exception to something just said (that is qualify).'},
    {'name': 'motivate',
     'definition': 'says what is missing, unsolved or needed, and so why the work is done',
     'question': 'say what is missing, unsolved or needed, and so why the work is done',
     'not': 'Saying what the text or the coming part will do (that is orient), or the cause of something in the '
            'subject itself (explain).'},
    {'name': 'method',
     'definition': 'says what the writers did or how a thing is to be done, step by step',
     'question': 'say what the writers did or how a thing is to be done, step by step',
     'not': 'What came out of it (that is report), or what something is or how it is made up (describe).'},
    {'name': 'signpost',
     'definition': 'points to another part of the text or marks the passage from one part to the next',
     'question': 'point to another part of the text or mark the passage from one part to the next',
     'not': 'Saying what the text or the coming part is about (that is orient), or pointing to a source outside the '
            'text (cite).'},
    {'name': 'illustrate',
     'definition': 'gives one concrete case of something general',
     'question': 'give one concrete case of something general',
     'not': 'Evidence that a point is true (that is support), or a single event with no general point beside it '
            '(report).'},
    {'name': 'evaluate',
     'definition': 'says how good, bad, strong or weak something is',
     'question': 'say how good, bad, strong or weak something is',
     'not': 'A result given without a judgment of it (that is report), or a recommendation of what should be done '
            '(conclude).'},
]

PROMPT_NAME = mz.SECTION_CONTEXT + '''

For each sentence listed under "Sentences to label", say in at most eight words what the sentence does for the reader \
of the section, not what it is about.

Reply with one line per sentence, in the form "<number>: <phrase>", and nothing else.

{items}'''

PROMPT_GROUP = '''Readers of sections of documents of many kinds said in a few words what single sentences do for the \
reader of the section. Their phrases are listed below in shuffled order.

There is already an inventory of moves. A move is the role a sentence plays for the reader at that point of the text.

{inventory}

Which functions do the phrases name that none of the moves above names? Return at most four, or none if the moves \
above cover the phrases. A function is a role in the text, not a topic.

Reply with one line per function, in the form "<name> | <definition> | <what it is not>", and nothing else. The name \
is one or two lower-case words and is not a move name above. The definition is one sentence that completes the question \
"Does it ...?", so it begins with a verb in its base form. What it is not is one short sentence that names the nearest \
move and the difference. If there is no such function, reply with the single word "none".

{clusters}Phrases:
{phrases}'''

CLUSTERS = '''The number in square brackets after a phrase is the cluster its sentence fell into when the sentences \
were grouped by their vectors. Such clusters carry topic as well as function.

'''

engine = budget._private_module(mt)
engine.mz = budget._private_module(mz)  # its parser is set per arm below; everything else in it is the pinned code
engine.GATE, engine.CAPS, engine.SMOKE_CAPS = GATE, CAPS, {}
engine.STAGES = {'smoke': ()} | {arm: (arm,) for arm in ARMS}  # the row has no smoke, so no pass waits for one
engine.PROVIDER = {arm: READERS[arm[-1]] for arm in ARMS if arm != 'group'} | {'group': READERS['D']}


# --- sentences, displays and prompts ------------------------------------------------------------------------------

def halves(docs):
    docs = sorted(docs)
    order = np.random.default_rng(SEED_HALVES).permutation(len(docs))
    cut = len(docs) // 2
    return {half: sorted(docs[i] for i in part) for half, part in (('A', order[:cut]), ('B', order[cut:]))}


def unsettled(old):
    """Not the same one of the eight moves from all three readers; an ``other`` or no answer included."""
    votes = set(old.values())
    return len(votes) != 1 or bool(votes & {None, mi.OTHER})


def items(view, positions):
    """MV-20's display with the sentences at ``positions`` as its targets."""
    heading = ' '.join(str(view.get('heading') or '(none)').split())
    context = '\n\n'.join([f'Heading: {heading}', *(mz.norm(p['text']) for p in view['paragraphs'])])
    texts = mt._frame(view)
    lines = [f'{i}. SENTENCE: {texts[p]}' for i, p in enumerate(positions, 1)]
    return context + '\n\nSentences to label:\n' + '\n'.join(lines) + '\n'


def name_prompt(view, positions):
    return PROMPT_NAME.replace('{items}', items(view, positions))


def extended(inventory, new):
    """The inventory's text with ``new`` listed before "other" and asked for first, in the order given."""
    sentence = lambda s: s[0].upper() + s[1:].rstrip('.') + '.'
    moves = [dict(name=c['name'], definition=sentence(c['definition']), **{'not': sentence(c['not'])}) for c in new]
    asked = [f'Does it {c.get("question", c["definition"])}? Then {c["name"]}.' for c in new]
    return mi.render_inventory(dict(inventory, moves=[*inventory['moves'], *moves],
                                    procedure=[*asked, *inventory['procedure']]))


def group_prompt(inventory, phrases, steady):
    """``phrases``: (text, cluster number) in reading order, reader M first; shown shuffled."""
    order = np.random.default_rng(SEED_PHRASES).permutation(len(phrases))
    lines = [f'{n}. {phrases[i][0]}' + (f' [{phrases[i][1]}]' if steady else '') for n, i in enumerate(order, 1)]
    return (PROMPT_GROUP.replace('{inventory}', mi.render_inventory(inventory))
            .replace('{clusters}', CLUSTERS if steady else '').replace('{phrases}', '\n'.join(lines)))


def _completes(text):
    """The text that completes "Does it ...?", when it was written as that question; '' if nothing is left."""
    text = re.sub(r'^does it\b\s*', '', text.rstrip('?. \t'), flags=re.I)
    return text[:1].lower() + text[1:]


def _fields(line):
    return [f.strip() for f in re.sub(r'^(?:\d+[.)]|[-*])\s+', '', line).replace('**', '').split('|')]


def _rule(fields):
    return len(fields) == 3 and all(re.fullmatch(r':?-{3,}:?', f) for f in fields)


def _header(fields):
    return [mi._norm(f) for f in fields] in (['name', 'definition', 'not'], ['name', 'definition', 'what it is not'])


def _without_heading(lines):
    """The lines after one heading: a line without "|" that is no list item and not "none", or a table's head."""
    if '|' not in lines[0]:
        return lines if re.match(r'(?:\d+[.)]|[-*])\s', lines[0]) or mi._norm(lines[0]) == 'none' else lines[1:]
    if _header(_fields(lines[0])):
        lines = lines[1:]
    return lines[1:] if lines and _rule(_fields(lines[0])) else lines


def parse_functions(reply, names):
    """The functions of a ``group`` reply, [] for "none", or None when it cannot be read."""
    lines = [line.strip() for line in (reply or '').splitlines()]
    lines = [line for line in lines if line and not re.fullmatch(r'```\w*', line)]
    if len(lines) == 1 and mi._norm(lines[0]) == 'none':
        return []
    taken, found = {mi._norm(n) for n in (*names, mi.OTHER)}, []
    for line in _without_heading(lines) if lines else []:
        fields = _fields(line)
        if len(fields) != 3 or not all(fields) or _header(fields):
            return None
        name = re.sub(r'^(?:`(.*)`|"(.*)"|\'(.*)\'|\u201c(.*)\u201d|\u2018(.*)\u2019)$',
                      lambda m: next(g for g in m.groups() if g is not None), fields[0]).lower()
        definition, other = _completes(fields[1]), fields[2]
        other = _completes(other) if re.match(r'does it\b', other, re.I) else other[0].lower() + other[1:].rstrip('.')
        if not re.fullmatch(r'[a-z]+(?:[ -][a-z]+)?', name) or not definition or '?' in definition or not other \
                or mi._norm(name) in taken:
            return None
        taken.add(mi._norm(name))
        found.append({'name': name, 'definition': definition, 'not': other})
    return found if 0 < len(found) <= MAX_FUNCTIONS else None


# --- plan ---------------------------------------------------------------------------------------------------------

def _module_hash():
    return mz.ec.sha256(__file__)


def _label_jobs(views, keys, arm, inventory_text):
    return {f'{arm}_{r}': [mt.Job(k, chunk, mt._prompt(views[k], chunk, inventory_text, r)) for k in keys
                           for chunk in mz.chunks(len(mt._frame(views[k])), mz.LIMITS[p][0])]
            for r, p in READERS.items()}


def _build(root):
    stored = mo.stored()['labels']
    keys = [tuple(k) for k in json.loads((mo.SOURCE/'freeze.json').read_bytes())['main']]
    record, f, sections, paths = mz._stage_setup(root, root/'moves/zones2-r313', None, mz.GATE_2)
    inventory = json.loads(paths['inventory'].read_bytes())
    names = [m['name'] for m in inventory['moves']]
    if (*names, mi.OTHER) != mo.MOVES:
        raise SystemExit('refused: the inventory differs')
    views = mz.section_views(root, record, sections, keys)
    split = halves([k[0] for k in keys])
    half_of = {d: half for half, docs in split.items() for d in docs}
    rows = []
    for i, key in enumerate(keys):
        sids = sections[key]['sentences']
        if {len(sids), len(mt._frame(views[key]))} != {len(stored['L'][i])}:
            raise SystemExit('refused: a section has another number of labels than sentences')
        for pos, sid in enumerate(sids):
            old = {r: stored[r][i][pos] for r in mo.READERS}
            rows.append(dict(section=key, doc=key[0], half=half_of[key[0]], pos=pos, sid=sid, old=old,
                             unsettled=unsettled(old)))
    counts = {}
    for half, docs in split.items():
        mine = [r for r in rows if r['half'] == half]
        open_ = sum(r['unsettled'] for r in mine)
        counts[half] = dict(documents=len(docs), sentences=len(mine), unsettled=open_, settled=len(mine) - open_)
    if counts != EXPECTED:
        raise SystemExit(f'refused: counts {counts} differ from {EXPECTED}')

    targets = defaultdict(list)
    for r in rows:
        if r['half'] == 'A' and r['unsettled']:
            targets[r['section']].append(r['pos'])
    jobs = {f'name_{r}': [mt.Job(k, chunk, name_prompt(views[k], at[slice(*chunk)])) for k, at in targets.items()
                          for chunk in mz.chunks(len(at), mz.LIMITS[p][0])] for r, p in READERS.items()}
    checked = [k for k in keys if half_of[k[0]] == 'B']
    jobs |= _label_jobs(views, checked, 'candidates', extended(inventory, CANDIDATES))
    # ``group`` is one job and the data arm asks about the same chunks as the candidates arm.
    planned = {a: 1 if a == 'group' else len(jobs[a.replace('data', 'candidates')]) for a in ARMS}
    first = sum(planned.values())
    if first > FIRST_REQUESTS:
        raise SystemExit(f'refused: {first} first requests pass {FIRST_REQUESTS}')

    modules = (mt, mo, mz, mi, mv18, budget, mt.LOCAL, tp, es, placement_recovery)
    inputs = {k: mz.record_input(record, k, root)[1] for k in paths}
    inputs |= {f'mv20_{name}': digest for name, digest in mo.SHA256.items()}
    text = lambda s: hashlib.sha256(s.encode('utf-8')).hexdigest()
    settings = {p: dict(model=tp.PROVIDERS[p][2], temperature=0, max_tokens=tp.MAX_TOKENS, timeout=120,
                        reasoning=tp._REASONING_OFF[p]) | mz.SETTINGS_2[p] for p in READERS.values()}
    snapshot = dict(
        row='MV-23', module_sha256=_module_hash(),
        reused_sha256={Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in modules}, inputs_sha256=inputs,
        mv16_record_sha256=f['record_sha256'], counts=counts, halves=split, jobs=planned, first_requests=first,
        first_requests_stop=FIRST_REQUESTS, caps=dict(CAPS), attempts=mz.ATTEMPTS,
        chunks={r: mz.LIMITS[p][0] for r, p in READERS.items()}, cloud=settings,
        prompts_sha256={a: mt._digest(js) for a, js in jobs.items()},
        templates_sha256=dict(name=text(PROMPT_NAME), group=text(PROMPT_GROUP), group_clusters=text(CLUSTERS),
                              move=text(mz.PROMPT_MOVE), inventory=text(mi.render_inventory(inventory)),
                              candidates=text(extended(inventory, CANDIDATES))),
        k_grid=list(K_GRID), draws=DRAWS,
        seeds=dict(halves=SEED_HALVES, phrases=SEED_PHRASES, interval=SEED_INTERVAL, kmeans=list(KM_SEEDS)),
        bars=dict(unanswered=UNANSWERED_BAR, share=SHARE_BAR, kappa=KAPPA_BAR, lower=LOWER_BAR, ratio=RATIO_BAR,
                  documents=DOCUMENT_BAR, same=SAME, functions=MAX_FUNCTIONS, proposed=MAX_PROPOSED))
    plan = mt.Plan(snapshot, jobs, rows, names, record)
    plan.views, plan.checked, plan.inventory, plan.paths = views, checked, inventory, paths
    return plan


engine._build, engine._module_hash = _build, _module_hash


def freeze(root=ROOT, out=OUT):
    return engine.freeze(root, out)


def _frozen_plan(root, out):
    path = out/'freeze.json'
    if not path.is_file():
        raise SystemExit('refused: no freeze')
    plan = _build(root)
    if plan.snapshot != json.loads(path.read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from freeze')
    return plan


# --- clusters -----------------------------------------------------------------------------------------------------

def _open_rows(plan):
    return [r for r in plan.rows if r['half'] == 'A' and r['unsettled']]


def _thread_caps():
    return {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}


def clusters(root=ROOT, out=OUT):
    """Describes half A's unsettled sentences; a steady cluster is no category by itself."""
    if (out/'clusters.json').exists():
        raise SystemExit('refused: clusters.json exists')
    plan, started = _frozen_plan(root, out), time.monotonic()
    rows = _open_rows(plan)
    vectors = mz.centred_vectors(plan.paths['vectors'], plan.paths['frame.jsonl'], {r['sid'] for r in rows})
    X = np.array([vectors[r['sid']] for r in rows])
    length = np.linalg.norm(X, axis=1, keepdims=True)
    X = np.divide(X, length, out=np.zeros_like(X), where=length > 0).astype(np.float32)
    groups = dict(nmi_document=[r['doc'] for r in rows], nmi_moves=[f"{r['old']['L']}|{r['old']['D']}" for r in rows])
    found, first = {}, {}
    for k in K_GRID:
        runs = [mi.kmeans(X, k, seed) for seed in KM_SEEDS]
        pairs = [mi.ari(a, b) for i, a in enumerate(runs) for b in runs[i + 1:]]
        found[k] = dict(median_ari=float(np.median(pairs)), min_ari=float(np.min(pairs)), max_ari=float(np.max(pairs)),
                        **{g: float(np.median([mi.nmi(run, of) for run in runs])) for g, of in groups.items()},
                        sizes=np.bincount(runs[0], minlength=k).tolist())
        first[k] = runs[0].tolist()
    for row in found.values():
        row['steady'] = row['median_ari'] >= mi.ARI_MIN and row['nmi_document'] <= mi.NMI_DOC_MAX
    unsteady, best = mi.cluster_reading(found)
    result = dict(row='MV-23', freeze_sha256=mz.ec.sha256(out/'freeze.json'), sentences=len(rows),
                  documents=len({r['doc'] for r in rows}), bounds=dict(ari_min=mi.ARI_MIN, nmi_document=mi.NMI_DOC_MAX),
                  rows={str(k): v for k, v in found.items()}, steady=not unsteady, best_k=best, labels=first[best],
                  thread_caps=_thread_caps(), numpy=np.__version__, seconds=time.monotonic() - started,
                  peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    engine._publish(out/'clusters.json', result)
    return result


# --- sending ------------------------------------------------------------------------------------------------------

def on_main(path):
    """Whether the file stands byte for byte on ``origin/main``, as last fetched: the record's merge (D-034)."""
    path = Path(path)
    got = subprocess.run(['git', 'show', f'origin/main:./{path.name}'], cwd=path.parent, capture_output=True)
    return got.returncode == 0 and got.stdout == path.read_bytes()


def _confirmed(root, out, record_root):
    try:
        record = preregistration.require_confirmed(GATE, root=record_root)
    except preregistration.PreregistrationError as e:
        raise SystemExit(f'refused: {e}') from None
    if 'D-084' not in str(record.get('opt_in', '')):
        raise SystemExit('refused: the opt_in does not cite D-084')
    if not on_main(Path(record_root)/f'{GATE}.json'):
        raise SystemExit('refused: the confirmed record is not merged to main')
    for name in ('freeze', 'clusters'):
        path = out/f'{name}.json'
        if not path.is_file() or mz.ec.sha256(path) != record.get(f'{name}_sha256'):
            raise SystemExit(f'refused: {name} differs from confirmed record')
    if record.get('module_sha256') != _module_hash():
        raise SystemExit('refused: module differs from confirmed record')
    return _frozen_plan(root, out), record['freeze_sha256']


def _outcomes(events):
    return {(e['arm'], e['job']): e['labels'] for e in events if e['event'] == 'outcome'}


def _joined(plan, events, arm):
    """The arm's answers in job order; None as a whole when a job has no outcome."""
    got = _outcomes(events)
    if any((arm, i) not in got for i in range(len(plan.jobs[arm]))):
        return None
    return [x for i in range(len(plan.jobs[arm])) for x in got[arm, i]]


def _pass(plan, arms, parse, names, out, digest, sleep):
    for arm in arms:
        engine.mz.parse_labels = parse
        plan.names = names
        got = engine._send(arm, plan, out, digest, engine._events(out, digest), None, None, sleep)
        if not got['complete']:
            break
    return got


def _group(plan, out, digest, sleep):
    events = engine._events(out, digest)
    phrases = {r: _joined(plan, events, f'name_{r}') for r in READERS}
    if None in phrases.values():
        raise SystemExit('refused: a name job has no outcome')
    described = json.loads((out/'clusters.json').read_bytes())
    shown = [(' '.join(text.split()), number) for r in READERS
             for text, number in zip(phrases[r], described['labels'], strict=True) if text is not None]
    names = [m['name'] for m in plan.inventory['moves']]
    prompt = group_prompt(plan.inventory, shown, described['steady'])
    plan.jobs['group'] = [mt.Job(('group',), (0, 1), prompt)]
    got = _pass(plan, ['group'], lambda text, n, names: [None if parse_functions(text, names) is None else text],
                names, out, digest, sleep)
    if not got['complete']:
        return got
    reply = _outcomes(engine._events(out, digest))['group', 0][0]
    if reply is None:
        raise SystemExit('stopped: no readable group reply in three attempts; planner decision')
    if not (out/'group.json').exists():
        engine._publish(out/'group.json', dict(
            row='MV-23', freeze_sha256=digest, prompt_sha256=mt._digest(plan.jobs['group']), phrases=len(shown),
            reply_sha256=hashlib.sha256(reply.encode('utf-8')).hexdigest(), functions=parse_functions(reply, names),
            at=mz._now()))
    return got


def _with_data(plan, out, events):
    """Adds the data arm from the hashed ``group`` reply and returns its functions; no arm when there are none."""
    path = out/'group.json'
    if not path.is_file():
        raise SystemExit('refused: no group reply is hashed')
    stored, reply = json.loads(path.read_bytes()), (_outcomes(events).get(('group', 0)) or [None])[0]
    functions = parse_functions(reply, [m['name'] for m in plan.inventory['moves']])
    if reply is None or stored['reply_sha256'] != hashlib.sha256(reply.encode('utf-8')).hexdigest() \
            or stored['functions'] != functions:
        raise SystemExit('refused: the group reply differs from its hash')
    if functions:
        plan.jobs |= _label_jobs(plan.views, plan.checked, 'data', extended(plan.inventory, functions))
    return functions


def _label(plan, out, digest, sleep):
    functions = _with_data(plan, out, engine._events(out, digest))
    eight = [m['name'] for m in plan.inventory['moves']]
    for arm, new in (('data', functions), ('candidates', CANDIDATES)):
        if new:
            got = _pass(plan, [f'{arm}_{r}' for r in READERS], mz.parse_labels, [*eight, *(c['name'] for c in new)],
                        out, digest, sleep)
            if not got['complete']:
                break
    return got


def run(stage, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, *, sleep=time.sleep):
    plan, digest = _confirmed(root, out, record_root)
    with mv18._exclusive(out):
        if stage == 'name':
            return _pass(plan, ['name_M', 'name_D'], lambda text, n, names: mi.parse_phrases(text, n), [], out, digest,
                         sleep)
        if stage == 'read':
            return _read(plan, out, digest)
        return dict(group=_group, label=_label)[stage](plan, out, digest, sleep)


# --- reading ------------------------------------------------------------------------------------------------------

def _share(rows, arm, reader, name):
    votes = [r[arm][reader] for r in rows if r[arm][reader] is not None]
    return votes.count(name) / len(votes) if votes else None


def bars(f):
    """Each condition of "a category enters"; a figure that is not a number meets none."""
    of = lambda key: [f[key][r] for r in READERS]
    low, high = of('share_unsettled'), of('share_settled')
    return dict(share=all(mt._finite(s) and s >= SHARE_BAR for s in low),
                kappa=mt._finite(f['kappa']) and f['kappa'] >= KAPPA_BAR,
                lower=mt._finite(f['interval'][0]) and f['interval'][0] > LOWER_BAR,
                ratio=all(mt._finite(u) and mt._finite(s) and u >= RATIO_BAR * s for u, s in zip(low, high)),
                documents=f['documents'] >= DOCUMENT_BAR)


def figure(rows, arm, name, key='unsettled'):
    """One category on half B; ``both`` holds the row numbers of the sentences both readers give it."""
    open_, closed = [r for r in rows if r[key]], [r for r in rows if not r[key]]
    answered = [r for r in rows if None not in r[arm].values()]
    docs = {d: i for i, d in enumerate(sorted({r['doc'] for r in rows}))}
    at = np.array([docs[r['doc']] for r in answered], dtype=int)
    a, b = ([r[arm][reader] == name for r in answered] for reader in READERS)
    samples = np.array([mi.kappa(a, b, np.bincount(draw, minlength=len(docs))[at])
                        for draw in es.document_draws(len(docs), DRAWS, SEED_INTERVAL)])
    point = mi.kappa(a, b)
    both = {i for i, r in enumerate(rows) if all(r[arm][reader] == name for reader in READERS)}
    got = dict(name=name, arm=arm, share_unsettled={r: _share(open_, arm, r, name) for r in READERS},
               share_settled={r: _share(closed, arm, r, name) for r in READERS},
               answered_by_both=len(answered), kappa=point if mt._finite(point) else None, **mt._interval(samples),
               documents=len({rows[i]['doc'] for i in both}), given_by_both=len(both),
               both_unsettled=sum(rows[i][key] for i in both) / len(open_) if open_ else None)
    got['bars'] = bars(got)
    return got | dict(enters=all(got['bars'].values()), both=both)


def _jaccard(a, b):
    union = a['both'] | b['both']
    return len(a['both'] & b['both']) / len(union) if union else 0.


def propose(entered):
    """At most three, a function counted under the candidate given to the same sentences."""
    candidates = [dict(f, also=[]) for f in entered if f['arm'] == 'candidates']
    alone = []
    for f in (f for f in entered if f['arm'] == 'data'):
        same = max(candidates, key=lambda c: _jaccard(f, c), default=None)
        if same is not None and _jaccard(f, same) >= SAME:
            same['also'].append(f['name'])
        else:
            alone.append(dict(f, also=[]))
    for f in alone:
        if f['name'] in {c['name'] for c in CANDIDATES}:
            f['name'] += ' (from group)'  # a candidate's word under another definition
    return sorted([*candidates, *alone], key=lambda f: -f['both_unsettled'])[:MAX_PROPOSED]


def decide(unanswered, proposed):
    if any(share > UNANSWERED_BAR for arm in unanswered.values() for share in arm.values()):
        return 1, READINGS[0]
    if proposed:
        return 2, READINGS[1] + ', '.join(f['name'] for f in proposed)
    return 3, READINGS[2]


def _pair_kappa(rows, arm):
    """The arm's overall kappa(M, D) and MV-20's on the same sentences."""
    both = [r for r in rows if None not in (*r[arm].values(), r['old']['M'], r['old']['D'])]
    of = lambda key: mi.kappa([r[key]['M'] for r in both], [r[key]['D'] for r in both])
    return dict(n=len(both), **{k: v if mt._finite(v) else None for k, v in (('kappa', of(arm)), ('mv20', of('old')))})


def _votes(labels):
    return dict(Counter('unanswered' if x is None else x for x in labels).most_common())


def _read(plan, out, digest):
    if (out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    events = engine._events(out, digest)
    functions = _with_data(plan, out, events)
    tried = {arm: [c['name'] for c in new] for arm, new in (('data', functions), ('candidates', CANDIDATES)) if new}
    rows = [dict(r, differ=r['old']['L'] != r['old']['D'], **{arm: {} for arm in tried})
            for r in plan.rows if r['half'] == 'B']
    for arm in tried:
        for reader in READERS:
            labels = _joined(plan, events, f'{arm}_{reader}')
            if labels is None:
                raise SystemExit('refused: a job has no outcome')
            for row, label in zip(rows, labels, strict=True):
                row[arm][reader] = label
    unanswered = {arm: {r: sum(row[arm][r] is None for row in rows) / len(rows) for r in READERS} for arm in tried}
    figures = {arm: {n: figure(rows, arm, n) for n in names} for arm, names in tried.items()}
    entered = [f for arm in figures.values() for f in arm.values() if f['enters']]
    proposed = propose(entered)
    number, reading = decide(unanswered, proposed)
    plain = lambda f: {k: v for k, v in f.items() if k != 'both'}
    beside = dict(
        kappa_MD={arm: _pair_kappa(rows, arm) for arm in tried},
        taken_from={f['name'] if f['arm'] == 'candidates' else f"{f['name']} (from group)":
                    {r: _votes(rows[i]['old'][r] for i in sorted(f['both'])) for r in mo.READERS} for f in entered},
        unsettled_as_L_and_D_differ=dict(
            unsettled=sum(r['differ'] for r in rows), settled=sum(not r['differ'] for r in rows),
            figures={arm: {n: plain(figure(rows, arm, n, 'differ')) for n in names} for arm, names in tried.items()}),
        found_unprompted={c: same for c, f in figures['candidates'].items() if (same := [
            n for n, g in figures.get('data', {}).items() if n == c or _jaccard(f, g) >= SAME])},
        labels={arm: {r: _votes(row[arm][r] for row in rows) for r in READERS} for arm in tried})
    counts = {}
    for arm in plan.snapshot['jobs']:
        log = [e for e in events if e['arm'] == arm]
        counts[arm] = dict(requests=sum(e['event'] == 'sent' for e in log),
                           attempts=sum(e['event'] in ('attempt', 'outcome') for e in log),
                           failed_jobs=sum(e['event'] == 'outcome' and None in e['labels'] for e in log),
                           length_cuts=sum(bool(e.get('cut')) for e in log))
    result = dict(row='MV-23', freeze_sha256=digest, number=number, reading=reading, qualifier=QUALIFIER,
                  consequence=CONSEQUENCES[number - 1], arms=list(tried), functions=functions,
                  unanswered_share=unanswered, entered=[f['name'] for f in entered],
                  proposed=[plain(f) for f in proposed] if number == 2 else [],
                  figures={arm: {n: plain(f) for n, f in fs.items()} for arm, fs in figures.items()}, beside=beside,
                  counts=counts, thread_caps=_thread_caps(), numpy=np.__version__)
    engine._publish(out/'results.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('stage', choices=('freeze', 'clusters', 'name', 'group', 'label', 'read'))
    stage = parser.parse_args().stage
    if stage == 'freeze':
        result = {k: v for k, v in freeze().items() if k in ('counts', 'jobs', 'first_requests', 'caps')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    elif stage == 'clusters':
        result = {k: v for k, v in clusters().items() if k != 'labels'} | {
            'clusters_sha256': mz.ec.sha256(OUT/'clusters.json')}
    else:
        result = run(stage)
        if result.get('stop', '').startswith('waiting:'):
            raise SystemExit(result['stop'])
        if stage == 'read':
            result = {k: result[k] for k in ('number', 'reading', 'qualifier', 'consequence')}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
