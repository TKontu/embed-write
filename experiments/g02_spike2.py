"""EP-49: G-02 spike 2 (D-036 item 2). Instrument controls (arm H against arm B), then arm R (B revised once).

LLM-built throughout, never gate evidence, nothing shown to the operator. Arm H is the authors' own section, arm B
one draft as in EP-47, arm R is B revised once by the generator from the sentences a single LLM critic
(deepseek-v4-flash, EP-43 prompt version 2, temperature 0, never summed or combined with another critic) read
"grounds not given" and the notes. Control 1: the blind reader (MiniMax-M3, EP-47's prompt) H against B. Control 2:
the critic's share in H and B. Kills and the reading are the row's (EP-49). Callers, in order::

    python -m experiments.g02_spike2 smoke  --out OUT     (premise 4: one synthetic call per trial model)
    python -m experiments.g02_spike2 freeze --out OUT --corpus V3DIR --ep47 EP47_OUT
    python -m experiments.g02_spike2 run    --out OUT     (one run after the freeze)

Reuses g02_spike (section rule, draw, critic score, critic reads, call counting, reader prompt and parse),
g02_notes, g02_generate, blind_pair and trial_provider without editing them. The blind read lives only inside
g02_spike.run, so its few lines are copied here. One-shot code (D-035 item 5): no hardening. Unwired by design:
called by its own command line; row EP-49. OUT must be private. Memory: the frame is streamed; held are the drawn
sections and the exemplar pool's fields. Draw (D-037): no section EP-47 used; EP-47's documents are allowed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import threading
import time
from datetime import datetime, timezone

from experiments import blind_pair as bp
from experiments import epistemic_critic2 as ec2
from experiments import g02_generate as gg
from experiments import g02_notes as gn
from experiments import g02_spike as gs
from experiments import trial_provider as tp
from experiments.splits import split_documents
from service.segment import segment_sentences

SEED, N_SECTIONS = 7309, 20
USABLE_MIN, KILL1_DROP, KILL2_MAX = 26, 0.15, 22
BOOT_N = 2000
ROLES = {'generator': 'deepseek', 'note_writer': 'deepseek', 'reviser': 'deepseek', 'critic': 'deepseek',
         'reader': 'minimax'}

REVISE_PROMPT = '''You revise a draft section of a report. The draft was written from the NOTES below. A reader marked some of its sentences as making a claim without giving its grounds (the observations, figures, sources or reasoning that back it).

For each MARKED SENTENCE, do one of these: give its grounds from the notes; or, if the notes do not hold them, withdraw the claim or soften it. Add no fact, figure or source that is not in the notes. Keep everything else in the draft as it is.

NOTES:
{notes}

DRAFT:
{draft}

MARKED SENTENCES:
{marked}

Reply with the revised section text only.'''

CONTROL_1 = f'40 blind reads H against B (20 sections, both orders); the reader is USABLE if H is chosen in at least {USABLE_MIN}.'
CONTROL_2 = ('mean share "grounds not given" in H and in B (B\'s first read, the one that gives R its flags), the '
             f'difference H minus B with a section-bootstrap 95 % interval ({BOOT_N} resamples, seed {SEED}); '
             'reported, decides nothing.')
KILL_1 = ('mean share(R) is not at least 0.15 lower than mean share(B), both on fresh critic reads made after R '
          'exists.')
KILL_2 = (f'read only if the reader is USABLE: R chosen over B in {KILL2_MAX} or fewer of 40 blind reads (both '
          'orders); an unanswered read after 3 attempts, or R equal to B word for word, counts against R.')
READING = ('in this order: KILLED by kill 1 (also saying whether kill 2 fired, where the reader is usable); otherwise '
           'NO READING if the reader is not usable; otherwise KILLED by kill 2; otherwise PASS. Reads R against B are '
           'reported in every case, marked "not read" under NO READING.')


# --- pure parts (tested) ----------------------------------------------------------------------------

def draw2(sections, heldout, exclude, *, seed=SEED, n=N_SECTIONS):
    """EP-47's draw over the training half, with EP-47's sections (ids doc#index) left out; its documents
    stay eligible through their other sections (D-037)."""
    rest = [s for s in sections if f"{s['doc']}#{s['index']}" not in exclude]
    return gs.draw(rest, set(heldout), seed=seed, n=n)


def usable(winners) -> dict:
    h = winners.count('H')
    return {'reads': len(winners), 'h': h, 'b': winners.count('B'), 'unanswered': winners.count(None),
            'usable': h >= USABLE_MIN}


def kill_1(share_b, share_r) -> dict:
    mb, mr = sum(share_b) / len(share_b), sum(share_r) / len(share_r)
    return {'mean_b': mb, 'mean_r': mr, 'drop': mb - mr, 'kill': not round(mb - mr, 12) >= KILL1_DROP}


def kill_2(winners) -> dict:
    r = winners.count('R')
    return {'reads': len(winners), 'r': r, 'b': winners.count('B'), 'ties': winners.count('tie'),
            'unanswered': winners.count(None), 'kill': r <= KILL2_MAX}


def reading(k1, use, k2) -> str:
    if k1['kill']:
        if use['usable']:
            return 'KILLED by kill 1 (kill 2 ' + ('also fired)' if k2['kill'] else 'did not fire)')
        return 'KILLED by kill 1 (reader not usable, kill 2 not read)'
    if not use['usable']:
        return 'NO READING'
    return 'KILLED by kill 2' if k2['kill'] else 'PASS'


_NUM = re.compile(r'\d+(?:[.,]\d+)*')


def new_numerals(r_text, notes, b_text) -> int:
    known = set(_NUM.findall(notes or '')) | set(_NUM.findall(b_text or ''))
    return sum(1 for x in _NUM.findall(r_text or '') if x not in known)


def bootstrap_diff(h, b, *, n=BOOT_N, seed=SEED):
    rng, k, diffs = random.Random(seed), len(h), []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        diffs.append(sum(h[i] - b[i] for i in idx) / k)
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


# --- smoke and freeze -------------------------------------------------------------------------------

def smoke(out) -> dict:
    return gs.smoke(out)


def freeze(out, v3, ep47) -> dict:
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists; one freeze only')
    if ec2._sha(ec2.PROMPT) != gs.CRITIC_PROMPT_SHA:
        raise SystemExit('refused: critic prompt is not EP-43 version 2')
    exclude = {r['section_id'] for r in gs.read_jsonl(Path(ep47) / 'sections.jsonl')}
    ep47_docs = {r['report_id'] for r in gs.read_jsonl(Path(ep47) / 'sections.jsonl')}
    v3 = Path(v3)
    ids = sorted(q.relative_to(v3 / 'converted').as_posix() for q in (v3 / 'converted').rglob('*.md'))
    heldout = set(split_documents(ids, gs.TEST_FRACTION, gs.SPLIT_SEED).test_ids)
    pool, cands = [], []
    for s in gs.sections_of(gs.corpus_rows(v3)):
        if s['doc'] in heldout:
            continue
        texts = s.pop('texts')
        text = ' '.join(texts)
        if s['words'] >= gs.POOL_MIN_WORDS:
            pool.append({'section_id': f"{s['doc']}#{s['index']}", 'report_id': s['doc'],
                         'section_type': gs.SECTION_TYPE, 'text': text})
        ok = s['units'] >= gs.MIN_UNITS and gs.MIN_WORDS <= s['words'] <= gs.MAX_WORDS
        cands.append(s | ({'text': text, 'sentences': texts} if ok else {}))
    eligible = {s['doc'] for s in cands if s['units'] >= gs.MIN_UNITS and gs.MIN_WORDS <= s['words'] <= gs.MAX_WORDS
                and f"{s['doc']}#{s['index']}" not in exclude}
    if len(eligible) < N_SECTIONS:
        raise SystemExit(f'blocked: only {len(eligible)} eligible documents (premise 3)')
    chosen = draw2(cands, heldout, exclude)
    sections = [{'section_id': f"{s['doc']}#{s['index']}", 'report_id': s['doc'], 'section_type': gs.SECTION_TYPE,
                 'text': s['text'], 'h_text': ' '.join(s['sentences']), 'units': s['units'], 'words': s['words']}
                for s in chosen]
    assert not {s['section_id'] for s in sections} & exclude and not {s['report_id'] for s in sections} & heldout
    gs.write_jsonl(out / 'sections.jsonl', sections)
    gs.write_jsonl(out / 'pool.jsonl', pool)
    frozen = {
        'time': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'row': 'EP-49', 'llm_built': True, 'gate_evidence': False,
        'roles': {k: tp.PROVIDERS[v][2] for k, v in ROLES.items()},
        'roles_note': 'no local OpenAI-compatible endpoint answered on this host (none started), so deepseek-v4-flash '
                      'generates, writes notes and revises; the reviser and the critic are the same model (a limit '
                      'of kill 1). A single LLM critic, never summed or combined with another. The reader is '
                      'MiniMax-M3, outside that family.',
        'critic': {'prompt_version': ec2.PROMPT_VERSION, 'prompt_sha256': gs.CRITIC_PROMPT_SHA, 'temperature': 0},
        'generation': {'notes_prompt_version': gn.PROMPT_VERSION, 'generate_prompt_version': gg.PROMPT_VERSION,
                       'arm_b': 'one draft of g02_generate arm-B prompt, temperature 0, as in EP-47',
                       'arm_h': 'the section\'s own version-3 sentence units joined by single spaces, no heading, no '
                                'marker of origin, given to the critic and the reader exactly as a draft',
                       'arm_r': 'one revision call per section at temperature 0 with REVISE_PROMPT: the notes, draft B '
                                'and B\'s sentences read grounds_not_given on B\'s first read (one per line); no H, '
                                'no exemplars, no critic prompt. A section with no flagged sentence keeps R = B '
                                'without a call (counted).',
                       'exemplars': f'{gs.K_EXEMPLARS} by g02_generate.lexical_retriever from training-half sections '
                                    f'of at least {gs.POOL_MIN_WORDS} words, never the target\'s document'},
        'revise_prompt': REVISE_PROMPT, 'revise_prompt_sha256': gs.sha(REVISE_PROMPT),
        'sections': {'seed': SEED, 'n': N_SECTIONS, 'words': [gs.MIN_WORDS, gs.MAX_WORDS], 'min_units': gs.MIN_UNITS,
                     'definition': 'consecutive version-3 sentence units with the same document and heading',
                     'split': f'split_documents(converted ids, {gs.TEST_FRACTION}, {gs.SPLIT_SEED})',
                     'excluded_ep47_sections': len(exclude),
                     'ep47_documents_recurring': len({s['report_id'] for s in sections} & ep47_docs),
                     'exclusion': 'no section EP-47 used; its documents allowed (D-037)', 'documents': len(ids), 'heldout_documents': len(heldout),
                     'eligible_documents': len(eligible), 'drawn': len(sections),
                     'sha256': gs.file_sha(out / 'sections.jsonl')},
        'pool': {'sections': len(pool), 'sha256': gs.file_sha(out / 'pool.jsonl')},
        'score': gs.SCORE, 'score_reads': 'H once; B first read (flags for R, control 2); then after all R exist, '
                                          'B and R each read again in fresh calls (kill 1)',
        'control_1': CONTROL_1, 'control_2': CONTROL_2, 'kill_1': KILL_1, 'kill_2': KILL_2, 'reading': READING,
        'beside': 'claims per draft for H, B (fresh) and R; numerals in R absent from both the notes and B; how many '
                  'of the 80 reads chose the first-shown text. Decide nothing.',
        'reader': {'prompt_sha256': gs.sha(gs.READER_PROMPT), 'prompt': gs.READER_PROMPT,
                   'reply_budget': gs.READER_BUDGET, 'order': 'blind_pair.make_pair positions, both orders per section'},
        'cap': gs.CAP, 'workers': gs.WORKERS, 'attempts': gs.ATTEMPTS,
        'calls_before': {'smoke': sum(1 for r in gs.read_jsonl(out / 'smoke.jsonl') if r.get('event') == 'sent')},
        'code_sha256': gs.file_sha(Path(__file__)), 'g02_spike_sha256': gs.file_sha(gs.__file__),
        'inputs': {'frame': gs.file_sha(v3 / 'frame.jsonl'),
                   'units-sentence': gs.file_sha(v3 / 'units' / 'units-sentence.jsonl'),
                   'ep47_sections': gs.file_sha(Path(ep47) / 'sections.jsonl')},
        'peak_mb': gs.peak_mb(),
    }
    (out / 'freeze.json').write_text(json.dumps(frozen, indent=1), encoding='utf-8')
    return {'freeze_sha256': gs.file_sha(out / 'freeze.json'), 'time': frozen['time'], 'sections': len(sections),
            'eligible': len(eligible), 'pool': len(pool), 'peak_mb': frozen['peak_mb']}


# --- run --------------------------------------------------------------------------------------------

def run(out) -> dict:
    out = Path(out)
    frozen = json.loads((out / 'freeze.json').read_text())
    if (gs.file_sha(out / 'sections.jsonl') != frozen['sections']['sha256']
            or gs.file_sha(Path(__file__)) != frozen['code_sha256'] or gs.file_sha(gs.__file__) != frozen['g02_spike_sha256']):
        raise SystemExit('refused: sections or code differ from the freeze')
    if (out / 'results.json').exists() or (out / 'calls.jsonl').exists():
        raise SystemExit('refused: one run after the freeze')
    sections = list(gs.read_jsonl(out / 'sections.jsonl'))
    pool = list(gs.read_jsonl(out / 'pool.jsonl'))
    n = len(sections)
    prior = frozen['calls_before']['smoke']
    calls = gs.Calls(out / 'calls.jsonl', prior=prior)
    gen = calls.wrap(tp.cloud_model('deepseek'), 'generator')
    notes_model = calls.wrap(tp.cloud_model('deepseek'), 'notes')
    reviser = calls.wrap(tp.cloud_model('deepseek'), 'reviser')
    critic = calls.wrap(tp.cloud_model('deepseek'), 'critic')
    reader = calls.wrap(tp.cloud_model('minimax', max_tokens=gs.READER_BUDGET), 'reader')
    lock = threading.Lock()
    t0 = time.time()
    # 1. notes
    with ThreadPoolExecutor(gs.WORKERS) as ex:
        list(ex.map(lambda i: list(gn.iter_notes([sections[i]], notes_model, out_path=out / f'notes-{i}.jsonl')),
                    range(n)))
    notes = [next(gs.read_jsonl(out / f'notes-{i}.jsonl')) for i in range(n)]
    # 2. arm B
    prompts = []
    for nt in notes:
        rec = {'section_id': nt['section_id'], 'report_id': nt['report_id'], 'section_type': gs.SECTION_TYPE,
               'notes': nt['notes']}
        ex_ = gg.legal_exemplars(rec, gg.lexical_retriever(rec, pool, k=gs.K_EXEMPLARS))
        assert all(e['report_id'] != rec['report_id'] for e in ex_)
        prompts.append(gg.build_prompt(rec, 'B', ex_))
    with ThreadPoolExecutor(gs.WORKERS) as ex:
        b_text = list(ex.map(lambda p: gen(p, temperature=0), prompts))
    h_text = [s['h_text'] for s in sections]
    # 3. critic: H once, B first read
    jobs = [('H', i) for i in range(n)] + [('B1', i) for i in range(n)]
    src = {'H': h_text, 'B1': b_text}
    with ThreadPoolExecutor(gs.WORKERS) as ex:
        got = dict(zip(jobs, ex.map(lambda j: gs.critic_labels(
            critic, src[j[0]][j[1]], {'i': j[1], 'arm': j[0]}, out / 'critic.jsonl', lock)[0], jobs)))
    # 4. arm R
    flagged = []
    for i in range(n):
        units = list(segment_sentences(b_text[i]))
        flagged.append([u for u, lab in zip(units, got[('B1', i)]) if lab == 'grounds_not_given'])

    def revise(i):
        if not flagged[i]:
            return b_text[i]
        return reviser(REVISE_PROMPT.format(notes=notes[i]['notes'], draft=b_text[i],
                                            marked='\n'.join(flagged[i])), temperature=0).strip()

    with ThreadPoolExecutor(gs.WORKERS) as ex:
        r_text = list(ex.map(revise, range(n)))
    gs.write_jsonl(out / 'drafts.jsonl', [{'i': i, 'B': b_text[i], 'R': r_text[i], 'flagged': len(flagged[i])}
                                          for i in range(n)])
    # 5. fresh critic reads of B and R
    jobs2 = [('B2', i) for i in range(n)] + [('R', i) for i in range(n)]
    src.update({'B2': b_text, 'R': r_text})
    with ThreadPoolExecutor(gs.WORKERS) as ex:
        got.update(zip(jobs2, ex.map(lambda j: gs.critic_labels(
            critic, src[j[0]][j[1]], {'i': j[1], 'arm': j[0]}, out / 'critic.jsonl', lock)[0], jobs2)))
    sc = {a: [gs.score(got[(a, i)]) for i in range(n)] for a in ('H', 'B1', 'B2', 'R')}
    share = {a: [x[0] for x in v] for a, v in sc.items()}
    claims = {a: [x[1] for x in v] for a, v in sc.items()}
    unanswered = {a: sum(x is None for i in range(n) for x in got[(a, i)]) for a in sc}
    sentences = {a: sum(len(got[(a, i)]) for i in range(n)) for a in sc}
    # 6. blind reads: H vs B and R vs B, both orders (copied from g02_spike.run's read)
    rjobs = []
    for i in range(n):
        for other, arm in ((h_text[i], 'H'), (r_text[i], 'R')):
            for order in (0, 1):
                rjobs.append((i, arm, order, bp.make_pair(f'{arm}-{i}-{order}', b_text[i], 'B', other, arm,
                                                         gs._Order(order)), b_text[i] == other))

    def read(job):
        i, arm, order, pres, same = job
        if same:
            return 'tie'
        try:
            g = gs.parse_reader(reader(gs.READER_PROMPT.format(notes=notes[i]['notes'], left=pres.left,
                                                               right=pres.right)))
        except tp.TrialProviderError:
            return None
        if g is None:
            return None
        with lock:
            bp.record_choice(out / 'reads.jsonl', pres, 'left' if g == '1' else 'right',
                             extra={'section': i, 'pair': arm, 'order': order})
        return pres._left_arm if g == '1' else pres._right_arm

    with ThreadPoolExecutor(gs.WORKERS) as ex:
        winners = list(ex.map(read, rjobs))
    hb = [w for j, w in zip(rjobs, winners) if j[1] == 'H']
    rb = [w for j, w in zip(rjobs, winners) if j[1] == 'R']
    use, k1, k2 = usable(hb), kill_1(share['B2'], share['R']), kill_2(rb)
    first_shown = sum(1 for j, w in zip(rjobs, winners) if w not in (None, 'tie') and w == j[3]._left_arm)
    decided = sum(1 for w in winners if w not in (None, 'tie'))
    mh, mb = sum(share['H']) / n, sum(share['B1']) / n
    lo, hi = bootstrap_diff(share['H'], share['B1'])
    log = list(gs.read_jsonl(out / 'calls.jsonl'))
    per_role = {}
    for r in log:
        d = per_role.setdefault(r['role'], {'sent': 0, 'error': 0, 'reply': 0, 'errors': {}})
        d[r['event']] += 1
        if r['event'] == 'error':
            d['errors'][r['error']] = d['errors'].get(r['error'], 0) + 1
    result = {
        'time_end': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'minutes': round((time.time() - t0) / 60, 1), 'freeze_sha256': gs.file_sha(out / 'freeze.json'),
        'sections': n, 'section_words': [s['words'] for s in sections], 'section_units': [s['units'] for s in sections],
        'reading': reading(k1, use, k2),
        'control_1': use, 'kill_1': k1,
        'kill_2': k2 | {'status': 'read' if use['usable'] else 'not read'},
        'control_2': {'mean_h': mh, 'mean_b': mb, 'diff_h_minus_b': mh - mb, 'ci95': [lo, hi]},
        'shares': share, 'claims': claims,
        'mean_claims': {a: sum(v) / n for a, v in claims.items()},
        'critic': {'sentences': sentences, 'unanswered': unanswered},
        'flagged_per_section': [len(f) for f in flagged], 'r_equals_b': sum(b == r for b, r in zip(b_text, r_text)),
        'new_numerals_in_r': sum(new_numerals(r_text[i], notes[i]['notes'], b_text[i]) for i in range(n)),
        'new_numerals_per_section': [new_numerals(r_text[i], notes[i]['notes'], b_text[i]) for i in range(n)],
        'first_shown_chosen': first_shown, 'decided_reads': decided, 'reads': len(winners),
        'reads_by_order': {f'{a}-{o}': {str(w): [ww for j, ww in zip(rjobs, winners) if j[1] == a and j[2] == o].count(w)
                                       for w in (a, 'B', 'tie', None)} for a in ('H', 'R') for o in (0, 1)},
        'calls': {'run': sum(1 for r in log if r['event'] == 'sent'), 'before': prior,
                  'total': prior + sum(1 for r in log if r['event'] == 'sent'), 'cap': gs.CAP, 'per_role': per_role},
        'peak_mb': gs.peak_mb(),
    }
    (out / 'results.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='python -m experiments.g02_spike2')
    ap.add_argument('command', choices=('smoke', 'freeze', 'run'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--corpus', help='version-3 corpus directory (freeze)')
    ap.add_argument('--ep47', help="EP-47's private output folder (freeze)")
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.command == 'smoke':
        r = smoke(a.out)
    elif a.command == 'freeze':
        r = freeze(a.out, a.corpus, a.ep47)
    else:
        r = run(a.out)
        r = {k: r[k] for k in ('reading', 'control_1', 'control_2', 'kill_1', 'kill_2', 'mean_claims', 'calls',
                               'new_numerals_in_r', 'first_shown_chosen', 'peak_mb', 'minutes')}
    print(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
