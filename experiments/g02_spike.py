"""EP-47: unhardened G-02 spike (D-035 item 2). Arm B against arm C on 10 training-half sections.

LLM-built throughout, never gate evidence, nothing shown to the operator. Arm C keeps the draft that a single LLM
critic (deepseek-v4-flash, EP-43 prompt version 2, temperature 0, never summed or combined with another critic)
scores best; a blind reader outside the generator's family (MiniMax-M3, D-031) compares B and C. Kill rules are the
planner's (delegated D-031) and sit in the freeze. Callers, in order::

    python -m experiments.g02_spike probe  --out OUT     (synthetic reader-failure diagnosis, 40 calls)
    python -m experiments.g02_spike smoke  --out OUT     (premise 3: one synthetic call per trial model)
    python -m experiments.g02_spike freeze --out OUT --corpus V3DIR
    python -m experiments.g02_spike run    --out OUT     (one run after the freeze)

Reuses g02_notes (notes prompt), g02_generate (prompts, exemplar rule, lexical retriever, arm C choice),
epistemic_critic2 (frozen prompt, parse, label), blind_pair (blind order and resolution) and trial_provider.
One-shot code (D-035 item 5): no hardening. Unwired by design: called by its own command line; row EP-47.
OUT must be private (gitignored). Memory: the frame is streamed; held are the drawn sections and the exemplar
pool's fields (training-half sections of at least 40 words).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import resource
import threading
import time
from datetime import datetime, timezone

from experiments import blind_pair as bp
from experiments import epistemic_critic2 as ec2
from experiments import g02_generate as gg
from experiments import g02_notes as gn
from experiments import trial_provider as tp
from experiments.splits import split_documents
from service.segment import segment_sentences

SEED, N_SECTIONS, MIN_WORDS, MAX_WORDS, MIN_UNITS = 7308, 10, 120, 600, 8
POOL_MIN_WORDS = 40  # the g02_pool default
SPLIT_SEED, TEST_FRACTION = 0, 0.5  # the G-02 run sheet's split (docs/expert-run-sheet.md)
N_CANDIDATES, K_EXEMPLARS, NEAR = 4, 3, 3
CAP, WORKERS, ATTEMPTS = 2500, 4, 3
READER_BUDGET = 4096
SECTION_TYPE = ''  # no section types: the modules' own default ("unknown") is used
CRITIC_PROMPT_SHA = '5a48839b2fd9ccfd67e3848c705281dbea66c406bae8ffc8b80eb88683371714'
ROLES = {'generator': 'deepseek', 'note_writer': 'deepseek', 'critic': 'deepseek', 'reader': 'minimax'}

READER_PROMPT = '''You compare two texts written from the same NOTES. Judge one thing only: which text better gives the grounds for its claims, that is, backs what it states with the observations, figures, sources or reasoning from the notes, rather than asserting it bare. Do not judge style or length for their own sake.

NOTES:
{notes}

TEXT 1:
{left}

TEXT 2:
{right}

Reply with 1 or 2 only.'''

KILL_1 = ('KILL if the candidate chosen on the first read is also chosen on the re-read in fewer than 7 of the 10 '
          'sections, or if the mean absolute score difference between a candidate\'s two reads is at least the mean '
          'spread (highest minus lowest first-read score) among a section\'s candidates.')
KILL_2 = ('The reader sees the notes and drafts B and C blind, in both orders, and names the one that better gives '
          'the grounds for its claims; preference = C choices / decided reads over the 20 reads; a chosen candidate '
          'equal to B word for word counts as a tie. KILL if the preference is 0.55 or less.')
SCORE = ('Split the draft into sentences (service.segment); for each, ask the critic with the frozen EP-43 prompt '
         'version 2 in its draft neighbourhood (up to 3 sentences before and after, numbered from 0, marked); score = '
         'share of claims labelled grounds_not_given among sentences labelled grounds_given or grounds_not_given; '
         'not-a-claim and unanswered sentences leave the share; a draft with no claim scores 0. Lower is better; '
         'ties go to the earlier candidate. Claims per draft are reported beside and decide nothing.')


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- pure parts (tested) ----------------------------------------------------------------------------

def score(labels) -> tuple:
    """(share of claims labelled grounds_not_given, number of claims)."""
    claims = [x for x in labels if x in ('grounds_given', 'grounds_not_given')]
    if not claims:
        return 0.0, 0
    return sum(x == 'grounds_not_given' for x in claims) / len(claims), len(claims)


def choose(scores) -> int:
    """Lowest score; ties to the earlier candidate."""
    return min(range(len(scores)), key=lambda i: (scores[i], i))


def kill_stability(first, second) -> dict:
    """Kill 1 over per-section lists of candidate scores (first read, re-read)."""
    same = sum(choose(a) == choose(b) for a, b in zip(first, second))
    diffs = [abs(x - y) for a, b in zip(first, second) for x, y in zip(a, b)]
    spreads = [max(a) - min(a) for a in first]
    mad, spread = sum(diffs) / len(diffs), sum(spreads) / len(spreads)
    return {'sections': len(first), 'same_choice': same, 'mean_abs_diff': mad, 'mean_spread': spread,
            'kill': same < 7 or round(mad, 12) >= round(spread, 12)}


def kill_preference(winners) -> dict:
    """Kill 2 over reader winners ('C', 'B', 'tie' or None for no answer)."""
    c, b = winners.count('C'), winners.count('B')
    decided = c + b
    pref = c / decided if decided else None
    return {'reads': len(winners), 'c': c, 'b': b, 'ties': winners.count('tie'),
            'unanswered': winners.count(None), 'decided': decided, 'preference': pref,
            'kill': pref is None or pref <= 0.55}


def sections_of(rows):
    """Consecutive rows (doc, heading, text) with the same document and heading form one section."""
    cur, index = None, {}
    for doc, heading, text in rows:
        if cur is None or (doc, heading) != (cur['doc'], cur['heading']):
            if cur is not None:
                yield cur
            index[doc] = index.get(doc, -1) + 1
            cur = {'doc': doc, 'heading': heading, 'index': index[doc], 'units': 0, 'words': 0, 'texts': []}
        cur['units'] += 1
        cur['words'] += len(text.split())
        cur['texts'].append(text)
    if cur is not None:
        yield cur


def draw(sections, heldout, *, seed=SEED, n=N_SECTIONS) -> list:
    """Seeded draw: training half only, at most one per document, MIN_WORDS..MAX_WORDS words, MIN_UNITS units."""
    ok = sorted((s for s in sections if s['doc'] not in heldout and s['units'] >= MIN_UNITS
                 and MIN_WORDS <= s['words'] <= MAX_WORDS), key=lambda s: (s['doc'], s['index']))
    random.Random(seed).shuffle(ok)
    chosen, used = [], set()
    for s in ok:
        if s['doc'] not in used and len(chosen) < n:
            used.add(s['doc'])
            chosen.append(s)
    return chosen


def neighbourhood(units, i, near=NEAR):
    lo = max(0, i - near)
    return units[lo:i + near + 1], i - lo


_ONE_TWO = re.compile(r'\b([12])\b')


def parse_reader(reply):
    found = _ONE_TWO.findall(reply or '')
    return found[-1] if found else None


# --- calls ------------------------------------------------------------------------------------------

class Calls:
    """Every attempt counts towards CAP; append-only log of counts, classes and seconds (no text)."""

    def __init__(self, log, prior=0):
        self.log, self.lock = Path(log), threading.Lock()
        self.n = prior + sum(1 for r in read_jsonl(self.log) if r.get('event') == 'sent')

    def write(self, rec):
        with self.lock, self.log.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(rec) + '\n')

    def wrap(self, model, role):
        calls = self

        def call(prompt, temperature=None):
            for attempt in range(1, ATTEMPTS + 1):
                with calls.lock:
                    if calls.n >= CAP:
                        raise RuntimeError('call cap reached')
                    calls.n += 1
                calls.write({'event': 'sent', 'role': role, 'attempt': attempt, 'at': time.time()})
                t = time.time()
                try:
                    reply = model(prompt) if temperature is None else model(prompt, temperature=temperature)
                except tp.TrialProviderError as exc:
                    calls.write({'event': 'error', 'role': role, 'attempt': attempt, 'error': str(exc),
                                 'seconds': round(time.time() - t, 2)})
                    if not exc.retryable:
                        break
                    time.sleep(2 * attempt)
                    continue
                calls.write({'event': 'reply', 'role': role, 'attempt': attempt, 'seconds': round(time.time() - t, 2),
                             'meta': getattr(model, 'last_reply_meta', None)})
                return reply
            raise tp.TrialProviderError(f'{role}: no answer after {ATTEMPTS} attempts')

        call.model_id, call.provider = model.model_id, model.provider
        return call


def read_jsonl(path):
    try:
        with open(path, encoding='utf-8') as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
    except FileNotFoundError:
        return


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')


def peak_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


# --- probe and smoke --------------------------------------------------------------------------------

def probe(out) -> dict:
    from experiments import g02_spike_probe
    g02_spike_probe.main(['--out', str(Path(out) / 'probe')])
    return {'calls': sum(1 for _ in read_jsonl(Path(out) / 'probe' / 'probe.jsonl'))}


def smoke(out) -> dict:
    out = Path(out)
    calls = Calls(out / 'smoke.jsonl', prior=probe_calls(out))
    got = {}
    for p in ('deepseek', 'minimax'):
        m = calls.wrap(tp.cloud_model(p), f'smoke-{p}')
        try:
            got[p] = bool(m('Reply with the word yes if this sentence is grammatical: The pump was installed in March.'))
        except tp.TrialProviderError as exc:
            got[p] = str(exc)
    return got


def probe_calls(out) -> int:
    return sum(1 for _ in read_jsonl(Path(out) / 'probe' / 'probe.jsonl'))


# --- freeze -----------------------------------------------------------------------------------------

def corpus_rows(v3):
    """Stream (doc, heading, text) from the version-3 sentence units joined to the frame's heading."""
    v3 = Path(v3)
    with open(v3 / 'frame.jsonl', encoding='utf-8') as fr, open(v3 / 'units' / 'units-sentence.jsonl',
                                                                encoding='utf-8') as fu:
        for lf, lu in zip(fr, fu):
            f, u = json.loads(lf), json.loads(lu)
            if u['members'] != [f['sentence_id']]:
                raise SystemExit('refused: units and frame are out of step')
            yield u['doc_id'], (f.get('context') or {}).get('heading'), u['text']


def freeze(out, v3) -> dict:
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists; one freeze only')
    if ec2._sha(ec2.PROMPT) != CRITIC_PROMPT_SHA:
        raise SystemExit('refused: critic prompt is not EP-43 version 2')
    v3 = Path(v3)
    ids = sorted(q.relative_to(v3 / 'converted').as_posix() for q in (v3 / 'converted').rglob('*.md'))
    split = split_documents(ids, TEST_FRACTION, SPLIT_SEED)
    heldout = set(split.test_ids)
    pool, cands, docs = [], [], set()
    for s in sections_of(corpus_rows(v3)):
        docs.add(s['doc'])
        if s['doc'] in heldout:
            continue
        text = ' '.join(s.pop('texts'))
        if s['words'] >= POOL_MIN_WORDS:
            pool.append({'section_id': f"{s['doc']}#{s['index']}", 'report_id': s['doc'],
                         'section_type': SECTION_TYPE, 'text': text})
        cands.append(s | {'text': text})
    unknown = docs - set(ids)
    if unknown:
        raise SystemExit(f'refused: {len(unknown)} frame documents outside converted/')
    chosen = draw(cands, heldout)
    sections = [{'section_id': f"{s['doc']}#{s['index']}", 'report_id': s['doc'], 'section_type': SECTION_TYPE,
                 'text': s['text'], 'units': s['units'], 'words': s['words']} for s in chosen]
    write_jsonl(out / 'sections.jsonl', sections)
    write_jsonl(out / 'pool.jsonl', pool)
    code = Path(__file__)
    frozen = {
        'time': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'row': 'EP-47', 'llm_built': True, 'gate_evidence': False,
        'roles': {k: tp.PROVIDERS[v][2] for k, v in ROLES.items()},
        'roles_note': 'no local OpenAI-compatible endpoint answered on this host, so deepseek-v4-flash generates; '
                      'generator, note writer and critic are the same model (a limit); the reader is outside '
                      'that family (D-031). A single LLM critic, never summed or combined with another.',
        'critic': {'prompt_version': ec2.PROMPT_VERSION, 'prompt_sha256': CRITIC_PROMPT_SHA, 'temperature': 0},
        'generation': {'notes_prompt_version': gn.PROMPT_VERSION, 'generate_prompt_version': gg.PROMPT_VERSION,
                       'arm_b': 'one draft, temperature 0', 'arm_c': f'{N_CANDIDATES} candidates of arm B\'s prompt '
                       f'(candidate marker), temperature {gg.DEFAULT_C_TEMPERATURE}, the critic\'s choice kept',
                       'exemplars': f'{K_EXEMPLARS} by g02_generate.lexical_retriever from training-half sections of '
                       f'at least {POOL_MIN_WORDS} words, never the target\'s document', 'section_type': 'not used'},
        'sections': {'seed': SEED, 'n': N_SECTIONS, 'words': [MIN_WORDS, MAX_WORDS], 'min_units': MIN_UNITS,
                     'definition': 'consecutive version-3 sentence units with the same document and heading',
                     'split': f'split_documents(converted ids, {TEST_FRACTION}, {SPLIT_SEED}) as in the G-02 run sheet; '
                              'heldout.json holds citation counts, not a list',
                     'documents': len(ids), 'heldout_documents': len(heldout), 'candidates_training':
                     sum(1 for s in cands if s['units'] >= MIN_UNITS and MIN_WORDS <= s['words'] <= MAX_WORDS),
                     'drawn': len(sections), 'sha256': file_sha(out / 'sections.jsonl')},
        'pool': {'sections': len(pool), 'sha256': file_sha(out / 'pool.jsonl')},
        'score': SCORE, 'reread': 'every candidate scored a second time in fresh calls, same prompt',
        'kill_1': KILL_1, 'kill_2': KILL_2, 'reading': 'PASS only if neither kill fires; otherwise KILLED, naming which',
        'reader': {'prompt_sha256': sha(READER_PROMPT), 'prompt': READER_PROMPT, 'reply_budget': READER_BUDGET,
                   'order': 'blind_pair.make_pair positions, both orders per section'},
        'cap': CAP, 'workers': WORKERS, 'attempts': ATTEMPTS,
        'calls_before': {'probe': probe_calls(out), 'smoke': sum(1 for r in read_jsonl(out / 'smoke.jsonl')
                                                                  if r.get('event') == 'sent')},
        'code_sha256': file_sha(code), 'inputs': {'frame': file_sha(v3 / 'frame.jsonl'),
                                                  'units-sentence': file_sha(v3 / 'units' / 'units-sentence.jsonl')},
        'peak_mb': peak_mb(),
    }
    (out / 'freeze.json').write_text(json.dumps(frozen, indent=1), encoding='utf-8')
    return {'freeze_sha256': file_sha(out / 'freeze.json'), 'time': frozen['time'], 'sections': len(sections),
            'pool': len(pool), 'peak_mb': frozen['peak_mb']}


# --- run --------------------------------------------------------------------------------------------

def critic_labels(model, text, tag, out_log, lock):
    """Labels of every sentence of a draft (None where no answer or unparsed), and raw replies."""
    units = list(segment_sentences(text))
    labels, raw = [], []
    for i in range(len(units)):
        nb, at = neighbourhood(units, i)
        try:
            reply = model(ec2.render(nb, at), temperature=0)
            parsed = ec2.parse(reply, len(nb), at)
        except tp.TrialProviderError:
            reply, parsed = None, None
        labels.append(parsed['label'] if parsed else None)
        raw.append(reply)
    with lock, open(out_log, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps({**tag, 'labels': labels, 'replies': raw}, ensure_ascii=False) + '\n')
    return labels, raw


class _Order:
    def __init__(self, v):
        self.v = v

    def randrange(self, n):
        return self.v


def run(out) -> dict:
    out = Path(out)
    frozen = json.loads((out / 'freeze.json').read_text())
    if file_sha(out / 'sections.jsonl') != frozen['sections']['sha256'] or file_sha(Path(__file__)) != frozen['code_sha256']:
        raise SystemExit('refused: sections or code differ from the freeze')
    if (out / 'results.json').exists():
        raise SystemExit('refused: one run after the freeze')
    sections = list(read_jsonl(out / 'sections.jsonl'))
    pool = list(read_jsonl(out / 'pool.jsonl'))
    prior = frozen['calls_before']['probe'] + frozen['calls_before']['smoke']
    calls = Calls(out / 'calls.jsonl', prior=prior)
    gen = calls.wrap(tp.cloud_model('deepseek'), 'generator')
    notes_model = calls.wrap(tp.cloud_model('deepseek'), 'notes')
    critic = calls.wrap(tp.cloud_model('deepseek'), 'critic')
    reader = calls.wrap(tp.cloud_model('minimax', max_tokens=READER_BUDGET), 'reader')
    t0 = time.time()
    # 1. notes
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(lambda s: list(gn.iter_notes([s], notes_model, out_path=out / f"notes-{sections.index(s)}.jsonl")),
                    sections))
    notes = [next(read_jsonl(out / f'notes-{i}.jsonl')) for i in range(len(sections))]
    # 2. drafts: B once, C four candidates
    drafts = []
    for i, n in enumerate(notes):
        rec = {'section_id': n['section_id'], 'report_id': n['report_id'], 'section_type': SECTION_TYPE,
               'notes': n['notes']}
        ex_ = gg.legal_exemplars(rec, gg.lexical_retriever(rec, pool, k=K_EXEMPLARS))
        assert all(e['report_id'] != rec['report_id'] for e in ex_)
        drafts.append({'i': i, 'rec': rec, 'exemplars': [e['section_id'] for e in ex_],
                       'b_prompt': gg.build_prompt(rec, 'B', ex_),
                       'c_prompts': [gg.build_prompt(rec, 'C', ex_, candidate=(k, N_CANDIDATES))
                                     for k in range(N_CANDIDATES)]})
    jobs = [(d['i'], 'B', d['b_prompt'], None) for d in drafts] + [
        (d['i'], k, p, gg.DEFAULT_C_TEMPERATURE) for d in drafts for k, p in enumerate(d['c_prompts'])]
    with ThreadPoolExecutor(WORKERS) as ex:
        texts = dict(zip([(i, k) for i, k, _, _ in jobs],
                         ex.map(lambda j: gen(j[2], temperature=j[3]), jobs)))
    write_jsonl(out / 'drafts.jsonl', [{'i': i, 'which': k, 'text': t} for (i, k), t in texts.items()])
    # 3. critic: every candidate, two reads
    lock = threading.Lock()
    cjobs = [(i, k, r) for r in (1, 2) for i in range(len(sections)) for k in range(N_CANDIDATES)]
    with ThreadPoolExecutor(WORKERS) as ex:
        got = dict(zip(cjobs, ex.map(lambda j: critic_labels(
            critic, texts[(j[0], j[1])], {'i': j[0], 'candidate': j[1], 'read': j[2]}, out / 'critic.jsonl', lock),
            cjobs)))
    first = [[score(got[(i, k, 1)][0])[0] for k in range(N_CANDIDATES)] for i in range(len(sections))]
    second = [[score(got[(i, k, 2)][0])[0] for k in range(N_CANDIDATES)] for i in range(len(sections))]
    claims = [[score(got[(i, k, 1)][0])[1] for k in range(N_CANDIDATES)] for i in range(len(sections))]
    # the module's arm C rule (max of score, earlier on tie) on the negated share = lowest share, earlier on tie
    chosen = [gg._choose(lambda c, _ctx, s=s: -s[int(c)], [str(k) for k in range(N_CANDIDATES)], '')[0]
              for s in first]
    assert chosen == [choose(s) for s in first]
    k1 = kill_stability(first, second)
    replies_same = sum(a == b for i in range(len(sections)) for k in range(N_CANDIDATES)
                       for a, b in zip(got[(i, k, 1)][1], got[(i, k, 2)][1]) if a is not None)
    replies_n = sum(1 for i in range(len(sections)) for k in range(N_CANDIDATES)
                    for a, b in zip(got[(i, k, 1)][1], got[(i, k, 2)][1]) if a is not None and b is not None)
    labels_same = sum(a == b for i in range(len(sections)) for k in range(N_CANDIDATES)
                      for a, b in zip(got[(i, k, 1)][0], got[(i, k, 2)][0]))
    sentences = sum(len(got[(i, k, 1)][0]) for i in range(len(sections)) for k in range(N_CANDIDATES))
    unanswered = sum(x is None for v in got.values() for x in v[0])
    # 4. reader: B against C, blind, both orders
    rjobs = []
    for i in range(len(sections)):
        b, c = texts[(i, 'B')], texts[(i, chosen[i])]
        for order in (0, 1):
            rjobs.append((i, order, bp.make_pair(f'{i}-{order}', b, 'B', c, 'C', _Order(order)), b == c))

    def read(job):
        i, order, pres, same = job
        if same:
            return 'tie'
        try:
            got_ = parse_reader(reader(READER_PROMPT.format(notes=notes[i]['notes'], left=pres.left,
                                                            right=pres.right)))
        except tp.TrialProviderError:
            return None
        if got_ is None:
            return None
        path = out / 'reads.jsonl'
        with lock:
            bp.record_choice(path, pres, 'left' if got_ == '1' else 'right', extra={'section': i, 'order': order})
        return pres._left_arm if got_ == '1' else pres._right_arm

    with ThreadPoolExecutor(WORKERS) as ex:
        winners = list(ex.map(read, rjobs))
    k2 = kill_preference(winners)
    by_order = {o: [w for (i, oo, *_), w in zip(rjobs, winners) if oo == o] for o in (0, 1)}
    position = {'left_wins': sum(1 for (i, o, p, s), w in zip(rjobs, winners) if w and w != 'tie' and w == p._left_arm),
                'right_wins': sum(1 for (i, o, p, s), w in zip(rjobs, winners) if w and w != 'tie' and w == p._right_arm)}
    log = list(read_jsonl(out / 'calls.jsonl'))
    per_role = {}
    for r in log:
        d = per_role.setdefault(r['role'], {'sent': 0, 'error': 0, 'reply': 0, 'errors': {}})
        d[r['event']] += 1
        if r['event'] == 'error':
            d['errors'][r['error']] = d['errors'].get(r['error'], 0) + 1
    result = {
        'time_end': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'minutes': round((time.time() - t0) / 60, 1),
        'freeze_sha256': file_sha(out / 'freeze.json'),
        'sections': len(sections), 'section_words': [s['words'] for s in sections],
        'section_units': [s['units'] for s in sections],
        'candidate_scores_first': first, 'candidate_scores_reread': second, 'claims_first': claims,
        'chosen': chosen, 'chosen_claims': [claims[i][c] for i, c in enumerate(chosen)],
        'mean_claims_chosen': sum(claims[i][c] for i, c in enumerate(chosen)) / len(chosen),
        'mean_claims_all': sum(map(sum, claims)) / (len(claims) * N_CANDIDATES),
        'kill_1': k1, 'kill_2': k2,
        'reader_by_order': {str(o): {w: v.count(w) for w in ('C', 'B', 'tie', None) if v.count(w)} for o, v in by_order.items()},
        'reader_position': position,
        'critic': {'sentences_per_read': sentences, 'labels_same_on_reread': labels_same,
                   'replies_identical_on_reread': replies_same, 'replies_both_answered': replies_n,
                   'unanswered_sentence_reads': unanswered},
        'c_equals_b': sum(1 for j in rjobs if j[3]) // 2,
        'reading': 'PASS' if not (k1['kill'] or k2['kill']) else 'KILLED (' + ', '.join(
            n for n, k in (('kill 1', k1), ('kill 2', k2)) if k['kill']) + ')',
        'calls': {'run': sum(1 for r in log if r['event'] == 'sent'), 'before': prior,
                  'total': prior + sum(1 for r in log if r['event'] == 'sent'), 'cap': CAP, 'per_role': per_role},
        'peak_mb': peak_mb(),
    }
    (out / 'results.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='python -m experiments.g02_spike')
    ap.add_argument('command', choices=('probe', 'smoke', 'freeze', 'run'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--corpus', help='version-3 corpus directory (freeze)')
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.command == 'probe':
        r = probe(a.out)
    elif a.command == 'smoke':
        r = smoke(a.out)
    elif a.command == 'freeze':
        r = freeze(a.out, a.corpus)
    else:
        r = run(a.out)
        r = {k: r[k] for k in ('reading', 'kill_1', 'kill_2', 'calls', 'critic', 'chosen', 'peak_mb', 'minutes')}
    print(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
