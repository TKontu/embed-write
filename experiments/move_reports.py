"""MV-37: does the local reader hold over whole reports, and do its labels survive a reload of the model (D-085)?

The rule is frozen in row MV-37 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design until
step 2 runs it::

    python -m experiments.move_reports freeze
    python -m experiments.move_reports smoke {local,cloud}
    python -m experiments.move_reports local {1,3}      (1: passes 1 and 2 at once; 3: pass 3, its own lease)
    python -m experiments.move_reports cloud
    python -m experiments.move_reports read

``freeze`` makes no request and runs before the record is reviewed. The other stages refuse until the confirmed record
stands on ``origin/main`` as it stands here. Labels are those of language models. L is the local reader, through
MV-20's local client at MV-20's address; M and D are D-019's trial models, through the clients MV-27 used.

Memory: section texts are read one document at a time and the 16 documents' text (about 121,000 words) is held. A
prompt repeats its whole section, so it is built when it is sent or hashed and never kept. The journals are appended
and flushed per request.

Points the row leaves open, settled here before any request. The planner's:

- Two journals, ``requests-local.jsonl`` and ``requests-cloud.jsonl``, each with its own lock, so the two passes may
  overlap. ``read`` takes both locks.
- The load number stands in the local journal only. The listing is read through the local client's ``loaded``, whose
  state ``unreadable`` is the row's unreadable listing.
- Whether another lease names L, or a model on card c0, is read from ``gq status``; unreadable output counts as
  leased, so it waits.
- HTTP 400 and 413 stop the stage as a refusal for length. Every other transport error stops the start at once as
  waiting, for the cloud readers too, to be resumed.

The executor's:

- ``gq status`` is read before every local request, not only before a start and before a request that opens a load: the
  row says that no local request is sent while it shows another lease that names L. A queued lease counts too.
  "Waits" means that the command ends with ``waiting:`` and the lane starts it again. The lane's own lease must stand
  there as granted and name L, else the stage is refused.
- The card rule is D-089's: the request may load L over any model on card c0 that no lease names, whatever its state.
  It waits for a model whose name gives no card, which may stand on c2, and for L itself while it is neither ready
  nor gone.
- A load is numbered in the line of the request that opens it. The smoke's load is the first; a number 0 would be a
  load that stood before this journal's first request. A reload that happens between two starts and stands ready at
  the next one is not seen: the pairs it divides keep one number, so they stay out of S.
- A pass counts as begun with its first ``sent`` line. Pass 2 waits for every outcome of pass 1, pass 3 for those of
  both.
- Each smoke is one request whatever comes of it. Without a full answer, or without a reply, it is not sent again and
  that journal's passes do not start: the planner decides, through a new reviewed freeze. "The longest prompt" is
  the one with the most words. L's context size is the lane's to record; the module does not ask for it.
- A refusal for length is journaled, and no later start of that journal sends anything.
- The three attempts of a job are its replies. A request lost in transport counts toward the cap and not toward the
  three. A job whose three replies gave no full answer has an outcome: its sentences are unanswered. While a job has
  none (a stop, a reached cap), ``read`` refuses.
- A figure rests on the sentences it needs: the three kappas and G on those L (pass 1), M and D answered, S on those
  of passes 1 and 3 in different loads, the share of passes 1 and 2 on those in one load. Every interval, also of a
  set that some documents hold no sentence of, uses the one matrix over all 16 documents.
- Where fewer than 0.90 of a set were answered by all three, A's reading names each reader that left sentences
  unanswered there, with its share.
- Beside: the 9 sections of 10 to 40 sentences with fewer than 3 paragraphs are in no set apart but are counted.
  Places are bands of 20 sentences; lengths are 1 to 9, 10 to 40, 41 to 80 and over 80 mapped sentences. The flag
  "passes 1 and 3 differ" is taken on S's sentences; a sentence a flag's readers did not answer is neither flagged nor
  counted. "L's move" is pass 1's. Documents are numbered by raw ``doc_id``.
- Seconds are the client's own clock, of every reply. A request sent while L was not ready holds the loading of the
  model, so those stand apart and are in no mean or sum.
- The module does not see whether the planner has posted the volume that goes to the cloud; step 2's packet says so.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from experiments import move_line as ml
from experiments import move_windows as mw
from experiments import moves_inventory as mi
from experiments import moves_reader_budget as budget
from experiments import moves_reader_local as mv18
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration
from experiments import trial_provider as tp

GATE = 'move_reports'
ROOT, OUT = mt.ROOT, mt.OUT.with_name('mv37-r313')
GQ = '/work/gpuqueue/bin/gq'
MV32_SHA256 = 'c7d761ca1c4710edf477a035f1d40d96655331a6525485efa820c0b0951079c6'  # its results, as its note gives it
# What the row states; a freeze of anything else would not be the row's.
SIZE, DRAWN = (100, 400), 16
POPULATION = dict(mapped=65, pool=32,
                  all=dict(sections=181, sentences=4014, documents=16),
                  usual=dict(sections=79, sentences=1835, documents=13),
                  outside=dict(sections=102, sentences=2179, documents=16),
                  long=dict(sections=24, sentences=1766, documents=13),
                  short=dict(sections=69, sentences=303, documents=12),
                  few=dict(sections=9, sentences=110, documents=5))
PASSES, CLOUD = ('L1', 'L2', 'L3'), {'M': 'minimax', 'D': 'deepseek'}
JOBS = dict(L1=879, L2=879, L3=879, M=879, D=488)
STAGES = {'smoke local': ('smoke_L',), 'smoke cloud': ('smoke_M', 'smoke_D'), 'local 1': ('L1', 'L2'),
          'local 3': ('L3',), 'cloud': ('M', 'D')}
SMOKES = {'local': ('smoke_L',), 'cloud': ('smoke_M', 'smoke_D')}
CAPS = {'local': 3300, 'cloud': 1750}
SEEDS, DRAWS = dict(draw=37001, interval=37002), 2000
UNANSWERED_BAR, KAPPA_BAR, GAP_BAR, ANSWERED_BAR, SAME_BAR = .10, .40, -.15, .90, .90
BAND, LENGTHS = 20, ((1, 9), (10, 40), (41, 80), (81, None))
KINDS = ('usual', 'long', 'short', 'few')
LABELS = (*mw.MOVES, mi.OTHER)
QUALIFIER = 'on labels of three language models, 16 whole documents, no expert or operator judgment'
HOLDS_TOO = ('24 long sections hold four fifths of the outside sentences and the 69 short ones are too few to read '
             'apart')
READINGS_A = ('the local reader does not answer steadily on whole reports',
              'the local reader holds over whole reports, also outside the sections read so far',
              'the local reader does not hold over whole reports',
              'the local reader does not hold outside the sections read so far',
              'cannot tell at this size')
LEADS_TO_A = ('the planner decides',
              "one `[A→H]` row for a page that shows one whole report with L's notes and marks the sentences on which "
              'its passes or a cloud reader differ, the report chosen by a rule that uses no label, never one that '
              "holds a section of MV-33's page (13 of the 16 hold none), and the page asked for only after MV-33's "
              "marks are in; and the more-labels row of MV-36's reading may draw from whole documents",
              "the planner proposes, in a new decision that needs the loop manager's concurrence (as D-086), to "
              "withdraw D-085's item (1); until it is given, nothing more is built on L and D-085 stands as written",
              'notes are shown in usual sections only, and one row tries a long section read in windows',
              'the planner decides')
READINGS_B = dict(a='a second read after a reload gives the same notes',
                  b='a second read after a reload changes more than one note in ten',
                  c='cannot tell at this size')
LEADS_TO_B = dict(a='nothing more is asked about restarts',
                  b='a label is stored once and not asked again while its text stands, and the planner writes that '
                    'into the cache rule MV-35 leads to',
                  c='the planner decides')


@dataclass
class Plan:
    snapshot: dict
    jobs: dict  # arm: jobs without their prompts
    prompt: object  # (arm, job number) -> the prompt, built anew
    rows: list
    names: list


# --- population ---------------------------------------------------------------------------------------------------

def documents(sections):
    """(the pool sorted by raw document id, the drawn documents in drawn order)."""
    sizes = Counter()
    for (doc, _), s in sections.items():
        sizes[doc] += len(s['sentences'])
    pool = sorted(doc for doc, n in sizes.items() if SIZE[0] <= n <= SIZE[1])
    if len(pool) < DRAWN:
        raise SystemExit(f'refused: pool counts {len(pool)}, fewer than the {DRAWN} to draw')
    return pool, [pool[i] for i in np.random.default_rng(SEEDS['draw']).choice(len(pool), DRAWN, replace=False)]


def in_order(sections, docs):
    """Every section of the documents, each document's in reading order."""
    return [key for doc in docs for key in sorted((k for k in sections if k[0] == doc),
                                                  key=lambda k: sections[k]['index'])]


def kind_of(s):
    n = len(s['sentences'])
    return 'short' if n < 10 else 'long' if n > 40 else 'usual' if len(s['paragraphs']) >= 3 else 'few'


def counts(sections, keys):
    def of(chosen):
        return dict(sections=len(chosen), sentences=sum(len(sections[k]['sentences']) for k in chosen),
                    documents=len({k[0] for k in chosen}))
    kinds = {kind: [k for k in keys if kind_of(sections[k]) == kind] for kind in KINDS}
    return dict(all=of(keys), outside=of([k for k in keys if k not in set(kinds['usual'])])) | {
        kind: of(chosen) for kind, chosen in kinds.items()}


# --- plan ---------------------------------------------------------------------------------------------------------

def _module_hash():
    return mz.ec.sha256(__file__)


def _provider(arm):
    """The provider whose chunks the arm has: L reads in MiniMax's, as in MV-20."""
    return CLOUD.get(arm.removeprefix('smoke_'), 'minimax')


def _build(root):
    path = root/'moves/mv32-r313/results.json'
    if mz.ec.sha256(path) != MV32_SHA256:
        raise SystemExit('refused: MV-32 results.json differs from its record')
    if json.loads(path.read_bytes())['number'] != 2:
        raise SystemExit('refused: MV-32 did not read that the local reader holds')
    source = root/'moves/zones2-r313'
    record, f, sections, paths = mz._stage_setup(root, source, None, mz.GATE_2)
    pool, docs = documents(sections)
    keys = in_order(sections, docs)
    ml.ms._same('population', dict(mapped=len({k[0] for k in sections}), pool=len(pool)) | counts(sections, keys),
                POPULATION)
    views, sizes = mz.section_views(root, record, sections, keys), {k: len(sections[k]['sentences']) for k in keys}
    if any(sum(len(p['frame']) for p in views[k]['paragraphs']) != sizes[k] for k in keys):
        raise SystemExit('refused: a section has another number of sentences than its paragraphs')
    inventory = json.loads(paths['inventory'].read_bytes())
    if tuple(m['name'] for m in inventory['moves']) != mw.MOVES:
        raise SystemExit('refused: the inventory differs')
    rendered = mi.render_inventory(inventory)

    jobs = {arm: [mt.Job(key, chunk, None) for key in keys
                  for chunk in mz.chunks(sizes[key], mz.LIMITS[_provider(arm)][0])] for arm in JOBS}
    ml.ms._same('first request', {arm: len(js) for arm, js in jobs.items()}, JOBS)

    def prompt(arm, i):
        job = jobs[arm][i]
        return mt._prompt(views[job.section], job.chunk, rendered, arm.removeprefix('smoke_')[0])

    words, digests = {}, {}
    for arm, smoke in (('L1', 'smoke_L'), ('M', 'smoke_M'), ('D', 'smoke_D')):
        words[arm] = [len(prompt(arm, i).split()) for i in range(len(jobs[arm]))]
        jobs[smoke] = [jobs[arm][int(np.argmax(words[arm]))]]
    for arm, js in jobs.items():
        digests[arm] = mt._digest(mt.Job(None, None, prompt(arm, i)) for i in range(len(js)))

    rows = [dict(section=key, doc=key[0], kind=kind_of(sections[key]), pos=k, size=sizes[key])
            for key in keys for k in range(sizes[key])]
    modules = (ml, ml.ms, mw, mt, ml.mo, ml.mp, mz, mi, mv18, budget, mt.LOCAL, tp, ml.membership,
               ml.annotation_sample, ml.epistemic_frame, ml.placement_recovery)
    reader = dict(L1='L', M='M', D='D')
    local = mt.LOCAL
    snapshot = dict(
        row='MV-37', module_sha256=_module_hash(),
        reused_sha256={Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in modules},
        inputs_sha256={k: mz.record_input(record, k, root)[1] for k in paths} | dict(
            mv16_freeze=mz.ec.sha256(source/'freeze.json'), mv32_results=MV32_SHA256),
        mv16_record_sha256=f['record_sha256'], population=POPULATION,
        sections=[dict(section=list(k), sentences=sizes[k], kind=kind_of(sections[k])) for k in keys],
        words=dict(text=sum(len(p['text'].split()) for k in keys for p in views[k]['paragraphs']),
                   as_sent={reader[arm]: sum(w) for arm, w in words.items()},
                   longest={reader[arm]: max(w) for arm, w in words.items()}),
        jobs={arm: len(js) for arm, js in jobs.items()}, prompts_sha256=digests,
        first_requests=dict(local=sum(JOBS[p] for p in PASSES), cloud=sum(JOBS[r] for r in CLOUD)),
        local=dict(base=mt.BASE, alias=mt.ALIAS, timeout=local.TIMEOUT, max_tokens=local.MAX_TOKENS, temperature=0,
                   presence_penalty=local.PRESENCE_PENALTY),
        cloud={p: dict(model=tp.PROVIDERS[p][2], temperature=0, max_tokens=tp.MAX_TOKENS, timeout=120,
                       reasoning=tp._REASONING_OFF[p]) | mz.SETTINGS_2[p] for p in CLOUD.values()},
        chunks={r: mz.LIMITS[_provider(r)][0] for r in 'LMD'}, attempts=mz.ATTEMPTS, caps=dict(CAPS),
        draws=DRAWS, seeds=dict(SEEDS), bars=dict(unanswered=UNANSWERED_BAR, kappa=KAPPA_BAR, gap=GAP_BAR,
                                                  answered=ANSWERED_BAR, same=SAME_BAR))
    return Plan(snapshot, jobs, prompt, rows, list(mw.MOVES))


def freeze(root=ROOT, out=OUT):
    if (out/'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists')
    plan = _build(root)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mt._publish(out/'freeze.json', plan.snapshot)
    return plan.snapshot


def _confirmed(root, out, record_root):
    try:
        record = preregistration.require_confirmed(GATE, root=record_root)
    except preregistration.PreregistrationError as e:
        raise SystemExit(f'refused: {e}') from None
    opt_in = str(record.get('opt_in', ''))
    if record.get('alias') != mt.ALIAS or 'D-085' not in opt_in or 'D-019' not in opt_in:
        raise SystemExit('refused: alias, or D-085 or D-019 in the opt_in, differs')
    if not ml.ms.on_main(Path(record_root)/f'{GATE}.json'):
        raise SystemExit('refused: the confirmed record is not merged to main')
    path = out/'freeze.json'
    if not path.is_file() or mz.ec.sha256(path) != record.get('freeze_sha256'):
        raise SystemExit('refused: freeze differs from confirmed record')
    if record.get('module_sha256') != _module_hash():
        raise SystemExit('refused: module differs from confirmed record')
    plan = _build(root)
    if plan.snapshot != json.loads(path.read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from freeze')
    return plan, record['freeze_sha256']


# --- journals, leases and the card --------------------------------------------------------------------------------

def _locked(out, bucket):
    """The lock of one journal."""
    folder = out/f'lock-{bucket}'
    folder.mkdir(exist_ok=True)
    return mv18._exclusive(folder)


def _events(out, bucket, digest):
    path, events = out/f'requests-{bucket}.jsonl', []
    for line in path.read_text(encoding='utf-8').splitlines(keepends=True) if path.exists() else ():
        if not line.endswith('\n'):
            raise SystemExit('refused: incomplete request journal')
        events.append(json.loads(line))
        if events[-1]['freeze_sha256'] != digest:
            raise SystemExit('refused: journal belongs to another freeze')
    return events


def _gq_status():
    try:
        got = subprocess.run([GQ, 'status'], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return got.stdout if got.returncode == 0 else None


def leases(text):
    """{lease id: (state, the models it names)} from the text of ``gq status``; None where it cannot be read."""
    head = re.search(r'^Leases(?: \((\d+) active\):|: none active)$', text or '', re.M)
    if not head:
        return None
    got = {number: (state, set(re.findall(r'(?<!\S)llm=(\S+)', rest))) for number, state, rest in
           re.findall(r'^  (\w+)  (granted|queued) +(.*)$', text[head.end():], re.M)}
    return got if len(got) == int(head[1] or 0) else None


class _Lost(Exception):
    """A request without a reply; ``length`` where the reader refused it for its length."""
    def __init__(self, why, status=None):
        super().__init__(why)
        self.length = status in (400, 413)


class _Local:
    """L: the lease, the card, the number of the load, and MV-20's client."""
    def __init__(self, events, lease, env_file):
        self.lease, self.load, self.listing = lease, max((e['load'] for e in events), default=0), None
        self.begun = {e['arm'] for e in events if e['event'] == 'sent'}
        self.client = mt.LOCAL.Client(mt.BASE, env_file)
        if self.client.ep['gateway'] and not self.client.key:
            raise SystemExit('refused: no gateway credential')

    def fields(self):
        return dict(lease_id=self.lease, load=self.load, listing=self.listing)

    def ready(self, arm):
        """Stop unless the next request of the arm may be sent; number the load it opens, if it opens one."""
        held = leases(_gq_status())
        if held is None:
            raise SystemExit('waiting: gq status is unreadable')
        state, models = held.pop(self.lease, (None, ()))
        if state != 'granted' or mt.ALIAS not in models:
            raise SystemExit(f'refused: {self.lease} is not a granted gq lease on llm={mt.ALIAS}')
        named = set().union(*(models for _, models in held.values()))
        if mt.ALIAS in named:
            raise SystemExit('waiting: another lease names the local reader')
        listing, seen = mt.LOCAL.loaded(self.client, mt.ALIAS)
        if listing == 'unreadable':
            raise SystemExit('waiting: the listing is unreadable')
        card = [x['model'] for x in seen['running']['running'] if mt.LOCAL.card_of(x['model']) in (None, mt.LOCAL.CARD)]
        if mt.ALIAS not in seen['models']['ids'] or listing != 'loaded' and mt.ALIAS in card:
            raise SystemExit('waiting: the local reader is not served, or neither ready nor gone')
        if any(mt.LOCAL.card_of(model) is None or model in named for model in card if model != mt.ALIAS):
            raise SystemExit('waiting: card c0 holds a leased model or one that names no card')
        if arm in ('L1', 'L3') and arm not in self.begun and listing == 'loaded':
            raise SystemExit(f'refused: pass {arm[1]} must open a new load, and the local reader is loaded')
        self.begun.add(arm)
        self.listing = listing
        self.load += listing != 'loaded'

    def ask(self, arm, prompt):
        try:
            return self.client.chat(mt.ALIAS, prompt)
        except mt.LOCAL.EndpointDown as e:
            code = re.fullmatch(r'http (\d+)', str(e))
            raise _Lost(str(e), int(code[1]) if code else None) from None


class _Cloud:
    """M and D: MV-27's transport and settings."""
    def __init__(self):
        self.models = {}

    def fields(self):
        return {}

    def ready(self, arm):
        provider = _provider(arm)
        if provider not in self.models:
            try:
                self.models[provider] = tp.cloud_model(provider, **mz.SETTINGS_2[provider])
            except tp.TrialProviderError as e:  # a credential that is missing or malformed; its text names no value
                raise SystemExit(f'refused: credential: {e}') from None

    def ask(self, arm, prompt):
        model, t0, cut = self.models[_provider(arm)], time.monotonic(), False
        try:
            text = model(prompt, temperature=0)
        except tp.TrialProviderError as e:
            if not e.retryable:
                raise SystemExit('refused: credential') from None
            meta = model.last_failure_meta or {}
            # MV-20's rule: a 200 body without choices is a provider error and no reply.
            if meta.get('kind') not in ('not_json', 'invalid_content', 'empty', 'length'):
                status = meta.get('http_status')
                why = [f'http {status}'] if status else [str(meta[k]) for k in ('kind', 'provider_code') if k in meta]
                raise _Lost(', '.join(why) or 'unknown', status) from None
            text, cut = '', meta['kind'] == 'length'
        return dict(text=text, cut=cut, seconds=time.monotonic() - t0)


# --- sending ------------------------------------------------------------------------------------------------------

def _send(stage, plan, out, bucket, digest, events, reader):
    outcomes = {(e['arm'], e['job']): e['labels'] for e in events if e['event'] == 'outcome'}
    sent = Counter((e['arm'], e['job']) for e in events if e['event'] == 'sent')
    replies = Counter((e['arm'], e['job']) for e in events if e['event'] == 'attempt')
    smoke, used = stage.startswith('smoke'), sent.total()
    if any(e['event'] == 'refused' for e in events):
        raise SystemExit('stopped: a request was refused for length (a smoke or a pass); the planner decides')
    failed = [arm for arm in SMOKES[bucket] if None in outcomes.get((arm, 0), [None])]
    if smoke and any(sent[arm, 0] for arm in failed):
        raise SystemExit('stopped: a smoke gave no full answer; a new reviewed freeze or the planner decides')
    if not smoke and failed:
        raise SystemExit('refused: successful smoke required')
    with (out/f'requests-{bucket}.jsonl').open('a', encoding='utf-8') as log:
        def write(event, arm, i, attempt, **fields):
            log.write(json.dumps(dict(event=event, arm=arm, job=i, attempt=attempt, freeze_sha256=digest,
                                      at=mz._now(), **reader.fields(), **fields), allow_nan=False) + '\n')
            log.flush()
            os.fsync(log.fileno())

        for arm in STAGES[stage]:
            for before in PASSES[:PASSES.index(arm)] if arm in PASSES else ():
                if any((before, i) not in outcomes for i in range(len(plan.jobs[before]))):
                    raise SystemExit(f'refused: a job of pass {before[1]} has no outcome, so pass {arm[1]} is not sent')
            for i, job in enumerate(plan.jobs[arm]):
                for attempt in range(replies[arm, i] + 1, mz.ATTEMPTS + 1):
                    if (arm, i) in outcomes:
                        break
                    if used >= CAPS[bucket]:
                        return dict(complete=False, stop=f'{bucket} cap; planner decision', requests=used)
                    prompt = plan.prompt(arm, i)
                    reader.ready(arm)
                    write('sent', arm, i, attempt)  # reserves capacity even if the process dies before the reply
                    used += 1
                    try:
                        reply = reader.ask(arm, prompt)
                    except _Lost as e:
                        write('refused' if e.length else 'lost', arm, i, attempt, why=str(e))
                        if e.length:
                            raise SystemExit(f'stopped: refused for length ({e}); the planner decides') from None
                        raise SystemExit(f"{'stopped: the smoke was lost' if smoke else 'waiting'}: {e}") from None
                    n = job.chunk[1] - job.chunk[0]
                    labels = [None] * n if reply['cut'] else ml.engine.mz.parse_labels(reply['text'] or '', n,
                                                                                       plan.names)
                    full, about = None not in labels, dict(cut=reply['cut'], seconds=reply['seconds'])
                    if full or smoke or attempt == mz.ATTEMPTS:
                        outcomes[arm, i] = labels if full else [None] * n
                        write('outcome', arm, i, attempt, labels=outcomes[arm, i], **about)
                        if smoke and not full:
                            raise SystemExit('stopped: smoke fault requires review')
                    else:
                        write('attempt', arm, i, attempt, **about)
    return dict(complete=True, stage=stage, requests=used)


def run(stage, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, env_file=None):
    plan, digest = _confirmed(root, out, record_root)
    bucket = 'cloud' if stage in ('smoke cloud', 'cloud') else 'local'
    lease = os.environ.get('GQ_LEASE', '').strip()
    if stage != 'read' and bucket == 'local' and not lease:
        raise SystemExit('refused: the local reader requires a gq lease')
    with _locked(out, bucket), _locked(out, 'cloud') if stage == 'read' else nullcontext():
        events = _events(out, bucket, digest)
        if stage == 'read':
            return _read(plan, out, digest, events + _events(out, 'cloud', digest))
        reader = _Cloud() if bucket == 'cloud' else _Local(events, lease, env_file)
        return _send(stage, plan, out, bucket, digest, events, reader)


# --- figures ------------------------------------------------------------------------------------------------------

def _number(x):
    return float(x) if mt._finite(x) else None


class Sentences:
    """The rows as columns, and the one matrix of resampled documents that every interval uses."""
    def __init__(self, rows):
        self.docs = sorted({r['doc'] for r in rows})
        number = {doc: i for i, doc in enumerate(self.docs)}
        column = lambda of, kind=object: np.array([of(r) for r in rows], dtype=kind)
        self.doc, self.kind = column(lambda r: number[r['doc']], int), column(lambda r: r['kind'])
        self.pos, self.size = column(lambda r: r['pos'], int), column(lambda r: r['size'], int)
        self.said = {x: column(lambda r: r[x]) for x in (*PASSES, *CLOUD)}
        self.load = {p: column(lambda r: r['loads'][p], int) for p in PASSES}
        self.every = np.ones(len(rows), dtype=bool)
        self.outside = self.kind != 'usual'
        n = len(self.docs)
        self.matrix = np.random.default_rng(SEEDS['interval']).integers(0, n, size=(DRAWS, n))

    def answered(self, *readers):
        return np.logical_and.reduce([self.said[r] != None for r in readers])  # noqa: E711, elementwise

    def same(self, a, b):
        return self.said[a] == self.said[b]

    def basis(self, mask):
        return dict(sentences=int(mask.sum()), documents=len(set(self.doc[mask])))

    def kappa(self, a, b, mask):
        a, b = self.said[a][mask], self.said[b][mask]
        return lambda w: mi.kappa(a, b, w[mask])

    def share(self, event, mask):
        def of(w):
            total = w[mask].sum()
            return float(w[mask & event].sum() / total) if total else float('nan')
        return of

    def three(self, mask):
        """The three kappas and G on the mask's sentences that L in pass 1, M and D answered."""
        mask = mask & self.answered('L1', 'M', 'D')
        kappas = {f'kappa({a}, {b})': self.kappa(a.replace('L', 'L1'), b, mask) for a, b in ('LM', 'LD', 'MD')}

        def of(w):
            k = {name: f(w) for name, f in kappas.items()}
            return k | dict(G=(k['kappa(L, M)'] + k['kappa(L, D)']) / 2 - k['kappa(M, D)'])
        return of

    def sampled(self, of):
        """Each named figure of ``of(weights)`` with its interval, whole documents resampled."""
        point = of(np.ones(len(self.doc)))
        samples = {name: np.full(DRAWS, np.nan) for name in point}
        for i, one in enumerate(self.matrix):
            for name, value in of(np.bincount(one, minlength=len(self.docs))[self.doc].astype(float)).items():
                samples[name][i] = value
        return {name: dict(figure=_number(value), **mt._interval(samples[name])) for name, value in point.items()}

    def agreement(self, mask):
        answered = mask & self.answered('L1', 'M', 'D')
        return dict(self.basis(answered), answered_by_all_three=_mean(answered, mask),
                    **self.sampled(self.three(mask)))


def _mean(event, mask):
    return float(event[mask].mean()) if mask.any() else None


def decide_a(unanswered, sets):
    """The number of the first reading of part A whose condition holds; a figure that is not a number meets no bar
    and misses none. ``unanswered``: L's shares in pass 1; ``sets``: the figures of all and of the outside sentences."""
    bars = {'kappa(L, M)': KAPPA_BAR, 'kappa(L, D)': KAPPA_BAR, 'G': GAP_BAR}

    def passes(name, rule, which, some):
        got = sets[name]
        def held(figure, bar):
            end = got[figure]['interval'][which]
            return mt._finite(got[figure]['figure']) and mt._finite(end) and rule(end, bar)
        return got['answered_by_all_three'] >= ANSWERED_BAR and some(held(*x) for x in bars.items())
    met = lambda name: passes(name, lambda low, bar: low > bar, 0, all)
    missed = lambda name: passes(name, lambda high, bar: high < bar, 1, any)
    if any(unanswered[name] > UNANSWERED_BAR for name in ('all', 'outside')):
        return 1
    if met('all') and met('outside'):
        return 2
    return 3 if missed('all') else 4 if missed('outside') else 5


def decide_b(entering, same):
    """The letter of part B's reading; ``entering``: the share of all sentences that S rests on."""
    low, high = same['interval']
    if entering < ANSWERED_BAR or not all(map(mt._finite, (same['figure'], low, high))):
        return 'c'
    return 'a' if low > SAME_BAR else 'b' if high < SAME_BAR else 'c'


def part_a(t):
    sets = {}
    for name, mask in (('all', t.every), ('outside', t.outside)):
        sets[name] = t.agreement(mask) | dict(unanswered={r: _mean(~t.answered(arm), mask)
                                                          for r, arm in (('L', 'L1'), ('M', 'M'), ('D', 'D'))})
    number = decide_a({name: s['unanswered']['L'] for name, s in sets.items()}, sets)
    few = ['; on the ' + ('outside sentences' if name == 'outside' else 'whole') +
           f" only {s['answered_by_all_three']:.3f} were answered by all three, unanswered: " +
           ', '.join(f'{r} {share:.3f}' for r, share in s['unanswered'].items() if share)
           for name, s in sets.items() if s['answered_by_all_three'] < ANSWERED_BAR]
    return dict(number=number, reading=READINGS_A[number - 1] + ''.join(few),
                qualifier=QUALIFIER + (f'; {HOLDS_TOO}' if number == 2 else ''), leads_to=LEADS_TO_A[number - 1],
                sets=sets)


def _reloaded(t):
    """The sentences S rests on: answered in passes 1 and 3, in two loads."""
    return t.answered('L1', 'L3') & (t.load['L1'] != t.load['L3'])


def part_b(t):
    third, second = _reloaded(t), t.answered('L1', 'L2') & (t.load['L1'] == t.load['L2'])
    s, once = t.share(t.same('L1', 'L3'), third), t.share(t.same('L1', 'L2'), second)
    kappa = t.kappa('L1', 'L3', third)
    got = t.sampled(lambda w: dict(s=s(w), once=once(w), less=s(w) - once(w), kappa=kappa(w)))
    entering = float(third.mean())
    letter = decide_b(entering, got['s'])
    return {'letter': letter, 'reading': READINGS_B[letter], 'qualifier': f'{QUALIFIER}; one reload',
            'leads_to': LEADS_TO_B[letter], 'S': t.basis(third) | {'of all sentences': entering} | got['s'],
            'the same move in passes 1 and 2': t.basis(second) | got['once'], 'S minus that share': got['less'],
            'kappa of pass 1 with pass 3': t.basis(third) | got['kappa']}


def trust(t, mask):
    """Each flag's share of the sentences, and how often L is with the cloud readers where it is up and where not."""
    moved, unlike = ~t.same('L1', 'L3'), ~t.same('L1', 'D')
    twice, scored = mask & _reloaded(t), mask & t.answered('L1', 'D')

    def flag(up, base, judged, right, name):
        cell = lambda chosen: {'sentences': int(chosen.sum()), name: _mean(right, chosen)}
        return {'sentences': int(base.sum()), 'share': _mean(up, base), 'flagged': cell(base & judged & up),
                'not flagged': cell(base & judged & ~up)}
    with_m = t.same('L1', 'M')
    return {'passes 1 and 3 differ': flag(moved, twice, t.answered('M', 'D') & t.same('M', 'D'), with_m,
                                          "L gives M's and D's move"),
            'D differs from L': flag(unlike, scored, t.answered('M'), with_m, "L gives M's move"),
            'either': dict(sentences=int((twice & scored).sum()), share=_mean(moved | unlike, twice & scored))}


def _length(low, high):
    return f'{low} to {high} sentences' if high else f'over {low - 1} sentences'


def beside(t):
    sets = {kind: t.kind == kind for kind in KINDS}
    three = t.every & t.answered('L1', 'M', 'D')
    outside, usual = t.three(t.outside), t.three(~t.outside)
    per_move = {}
    for move in LABELS:
        is_move = {r: t.said[arm][three] == move for r, arm in (('L', 'L1'), ('M', 'M'), ('D', 'D'))}
        per_move[move] = {f'kappa({a}, {b})': _number(mi.kappa(is_move[a], is_move[b]))
                          for a, b in ('LM', 'LD', 'MD')} | {
            f'share {r}': float(x.mean()) if len(x) else None for r, x in is_move.items()}
    lengths = {_length(low, high): (t.size >= low) & (t.size <= (high or np.inf)) for low, high in LENGTHS}
    ones = np.ones(len(t.doc))
    return {'sets apart': {kind: t.agreement(sets[kind]) for kind in ('usual', 'long', 'short')},
            'G outside minus G usual': t.sampled(lambda w: dict(gap=outside(w)['G'] - usual(w)['G']))['gap'],
            'by place in the section': {
                f'{BAND * b + 1} to {BAND * (b + 1)}': t.agreement(t.pos // BAND == b)
                for b in range(int(t.pos.max()) // BAND + 1)},
            'where the notes can be trusted': {
                'pooled': trust(t, t.every),
                'per document': [dict(document=i + 1) | trust(t, t.doc == i) for i in range(len(t.docs))]},
            'per move': per_move,
            'unanswered': {name: {r: _mean(~t.answered(r), mask) for r in t.said}
                           for name, mask in (dict(all=t.every, outside=t.outside) | sets | lengths).items()},
            'G without document': [dict(document=i + 1, sentences=int((three & (t.doc != i)).sum()),
                                        G=_number(t.three(t.doc != i)(ones)['G'])) for i in range(len(t.docs))]}


def summarize(rows):
    """``rows``: one per sentence with its document, kind, place and section size, the labels of the three passes, of M
    and of D, and the loads its three passes ran in."""
    t = Sentences(rows)
    return dict(order='the D-023 audit comes before these readings are reported', A=part_a(t), B=part_b(t),
                beside=beside(t))


def seconds(events, jobs, sizes):
    """Per arm the seconds of its replies by length of section and by document, loads of the model apart."""
    docs, out = {doc: i for i, doc in enumerate(sorted({key[0] for key in sizes}), 1)}, {}
    for arm, js in jobs.items():
        got = [(js[e['job']].section, e['seconds'], e.get('listing', 'loaded') != 'loaded')
               for e in events if e['arm'] == arm and 'seconds' in e]
        plain = [(key, s) for key, s, opened in got if not opened]

        def of(low, high):
            chosen = [s for key, s in plain if low <= sizes[key] <= (high or np.inf)]
            return dict(requests=len(chosen), mean=float(np.mean(chosen)) if chosen else None,
                        median=float(np.median(chosen)) if chosen else None)
        whole = {i: [s for key, s in plain if docs[key[0]] == i] for i in docs.values()}
        out[arm] = {'that loaded the model': [s for _, s, opened in got if opened],
                    'by length': {_length(*x): of(*x) for x in LENGTHS},
                    'per document': [dict(document=i, requests=len(x), seconds=float(sum(x)))
                                     for i, x in whole.items()]}
    return out


def _read(plan, out, digest, events):
    if (out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    outcomes = {(e['arm'], e['job']): e for e in events if e['event'] == 'outcome'}
    rows = {(r['section'], r['pos']): dict(r, loads={}) for r in plan.rows}
    counted, loads = {}, {}
    for arm, jobs in plan.jobs.items():
        for i, job in enumerate(jobs):
            if (arm, i) not in outcomes:
                raise SystemExit('refused: a job has no outcome')
            if arm in JOBS:
                for pos, label in zip(range(*job.chunk), outcomes[arm, i]['labels'], strict=True):
                    rows[job.section, pos][arm] = label
                    if arm in PASSES:
                        rows[job.section, pos]['loads'][arm] = outcomes[arm, i]['load']
        log = [e for e in events if e['arm'] == arm]
        counted[arm] = dict(requests=sum(e['event'] == 'sent' for e in log),
                            replies=sum(e['event'] in ('attempt', 'outcome') for e in log),
                            failed_jobs=sum(e['event'] == 'outcome' and None in e['labels'] for e in log),
                            length_cuts=sum(bool(e.get('cut')) for e in log),
                            lost=sum(e['event'] == 'lost' for e in log))
        if arm in (*PASSES, 'smoke_L'):
            loads[arm] = sorted({e['load'] for e in log})
    rows = list(rows.values())
    result = dict(row='MV-37', freeze_sha256=digest, **summarize(rows), counts=counted, loads=loads,
                  seconds=seconds(events, {arm: plan.jobs[arm] for arm in JOBS},
                                  {r['section']: r['size'] for r in rows}),
                  lease_ids=sorted({e['lease_id'] for e in events if 'lease_id' in e}),
                  lease_id=os.environ.get('GQ_LEASE'), numpy=np.__version__,
                  thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                                              'MKL_NUM_THREADS')})
    mt._publish(out/'results.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest='stage', required=True)
    for name, parts in (('freeze', ()), ('smoke', ('local', 'cloud')), ('local', ('1', '3')), ('cloud', ()),
                        ('read', ())):
        sub = stages.add_parser(name)
        if parts:
            sub.add_argument('part', choices=parts, help='1: passes 1 and 2 at once; 3: pass 3'
                             if name == 'local' else 'whose smoke')
            sub.add_argument('--env-file', type=Path, help="the local gateway's key")
    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        snapshot = freeze()
        result = {k: snapshot[k] for k in ('population', 'words', 'first_requests', 'jobs', 'caps')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        stage = ' '.join(filter(None, (args.stage, getattr(args, 'part', None))))
        result = run(stage, env_file=getattr(args, 'env_file', None))
        if stage == 'read':
            result = {k: result[k] for k in ('order', 'A', 'B')}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
