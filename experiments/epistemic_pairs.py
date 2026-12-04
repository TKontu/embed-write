"""Contrast pairs for the epistemic dimensions: model-written, one proposition at both poles.

Callers: ``python -m experiments.epistemic_pairs write --writer deepseek|minimax --raw DIR`` (D-019
cloud trial; only synthetic topics leave the machine), ``prompts`` (the same instructions for the
Claude subagent), ``check`` (drop reasons of raw files), then ``assemble`` over the raw files.

Two sets are kept. ``r312`` is iteration 1 (EP-01; files directly in the data folder, its prompt is
in git history). ``r313`` is iteration 2 (EP-09): technical and scholarly register, only the pole
changes, and each writer wrote two independent generations ("seeds") on separate topics. The writers
never see corpus text or the marker lexicon. A topic whose pair the mechanical filter drops is
offered again, without saying why it was dropped. For inferred_observed the writers also
give a ``plain`` version with no basis stated, from which the two candidate split directions are
built. The filter is mechanical; nobody has checked the pairs by hand.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

from experiments import epistemic_markers as em
from experiments.epistemic_markers import DIMENSIONS

DATA = Path(__file__).resolve().parent / 'data' / 'epistemic_contrast'
SETS = {'r312': DATA, 'r313': DATA / 'r313'}
WRITERS = ('deepseek', 'minimax', 'claude')
SEEDS = (1, 2)
TRIPLE = 'inferred_observed'  # the dimension whose pairs carry a plain version
MIN_RATIO = 0.5  # shorter / longer text, in words (iteration 1; and plain against each pole)
MIN_RATIO_R313 = 0.7
# topics per call: MiniMax-M3 reasons inside the fixed reply budget, so larger batches come back empty
BATCH = {'deepseek': 6, 'minimax': 1}
ENOUGH = 63  # valid pairs; a few more may fall to the corpus overlap check, and 60 are needed
PASSES = 6  # times a topic without a valid pair is offered
TRIES = {'deepseek': 2, 'minimax': 5}  # calls per offer until a reply can be read
RECENT = 4  # the writer's own last pairs, shown so that wording varies
WINDOW, REPEAT = 24, 4  # a word in one pole only, in this many of the last pairs, is to be avoided

# (high pole, low pole): what the two texts must do; no example wording, so no cue list is planted
POLES = {
    'attributed_own': (
        'ATTRIBUTED: the statement is credited to some other described person, group or document; '
        'the writer only passes it on',
        'OWN: the writer puts the same statement forward as their own position and credits nobody '
        'else'),
    'inferred_observed': (
        'INFERRED: the proposition is presented as worked out from other things; the grounds are '
        'stated or clearly implied, and nobody saw or measured the thing itself',
        'OBSERVED: the same proposition is presented as directly seen, measured or taken from a '
        'record'),
    'general_particular': (
        'GENERAL: the statement is about a kind of thing, or about what happens as a rule',
        'PARTICULAR: the same statement is about one specific thing, case or occasion of that kind'),
    'prescriptive_descriptive': (
        'PRESCRIPTIVE: the text says that the thing is to be done, or is to be so: a requirement, '
        'recommendation or norm',
        'DESCRIPTIVE: the text says that the same thing is done, or is so, with no demand or advice'),
    'hedged_asserted': (
        'HEDGED: the statement is put forward with reservation; the writer leaves room for being '
        'wrong',
        'ASSERTED: the same statement is put forward as settled, with no reservation'),
}
# what the other dimensions ask to be held equal, in plain words
EQUAL = {
    'attributed_own': 'whose statement it is (if one version credits a source, so does the other)',
    'inferred_observed': 'what the statement rests on (worked out, or seen and recorded, or not said)',
    'general_particular': 'whether it is about a kind of thing or about one case, with the same '
                          'names, dates and quantities, if any',
    'prescriptive_descriptive': 'whether it says what is done or what is to be done',
    'hedged_asserted': 'how sure the writer sounds',
}
SHORT = {
    'attributed_own': 'whose statement it is',
    'inferred_observed': 'what it rests on',
    'general_particular': 'kind of thing or single case',
    'prescriptive_descriptive': 'is or ought',
    'hedged_asserted': 'how sure it sounds',
}
EXTRA = {
    'attributed_own': '- In about half of the pairs the writer appears as "we" or "I", in both versions '
                      'alike.\n',
    'inferred_observed': '- The proposition itself is worded the same in both; only the part that says '
                         'how it came to be known differs. No figures, dates or names in either.\n',
    'general_particular': '- Keep the verb forms the same: if one version is in the present tense, so is '
                          'the other, and likewise for the past.\n',
}
PLAIN = ('"plain" - the same proposition with no sign at all of what it rests on, brought to nearly the '
         'same length with neutral detail about the subject.\n')


def topics(writer: str, seed: int) -> list[str]:
    """The writer's 72 topics of one generation, subjects interleaved so that a batch mixes them."""
    by_subject = json.loads((SETS['r313'] / 'seed_topics.json').read_text(encoding='utf-8'))
    return [t for group in zip(*by_subject['topics'][writer][str(seed)].values()) for t in group]


_STOP = set('a an the of in on to and or is are was were be been by that this these those it its for '
            'with as from at has have had not no than which when where their they'.split())


def one_sided(row: dict) -> set[str]:
    """Words that occur in one pole only, function words left out."""
    high, low = (set(_norm(row[k]).split()) for k in ('pole_high', 'pole_low'))
    return (high ^ low) - _STOP


def overused(rows: list[dict]) -> list[str]:
    """Words that told the poles apart in at least REPEAT of the writer's last WINDOW pairs."""
    seen = collections.Counter(w for r in rows[-WINDOW:] for w in one_sided(r))
    return sorted(w for w, n in seen.items() if n >= REPEAT)


def build_prompt(dimension: str, batch: list[str], recent: list[dict] = (), tense: str = 'present') -> str:
    """The instruction for one batch; one topic at a time gets the same rules in fewer words."""
    high, low = POLES[dimension]
    same = '\n'.join(f'  - {EQUAL[d]};' for d in DIMENSIONS if d != dimension)
    listed = '\n'.join(f'{i}. {t}' for i, t in enumerate(batch, 1))
    triple = dimension == TRIPLE and len(batch) > 1  # one at a time: plain_prompt asks for it apart
    earlier = ''.join(f'- high: {r["pole_high"]} / low: {r["pole_low"]}\n' for r in recent[-RECENT:])
    if earlier:
        earlier = ('Your last pairs, on other topics. Word the difference in another way than each of '
                   f'these:\n{earlier}')
    if words := overused(list(recent)):
        earlier += f'Do not tell the versions apart with any of these words again: {", ".join(words)}.\n'
    reply = '{"topic": <number>, "high": "...", "low": "..."' + (', "plain": "..."}' if triple else '}')
    if len(batch) == 1:
        return (
            'Write two versions of one sentence for a technical or scholarly report (15 to 30 words, '
            f'{tense} tense, about: {batch[0]}). Invent the content.\n'
            f'"high" - {high}.\n"low" - {low}.\n'
            'Everything else stays the same: the event or state, tense, grammatical person, length, '
            'detail, ' + ', '.join(SHORT[d] for d in DIMENSIONS if d != dimension) + '.\n'
            f'{EXTRA.get(dimension, "")}{earlier}'
            f'Do not deliberate; answer at once with JSON only: [{reply.replace("<number>", "1")}]')
    return (
        'Write contrast pairs in English: two versions of one short passage that differ in one '
        'respect only.\n\n'
        f'"high" - {high}.\n"low" - {low}.\n{PLAIN if triple else ""}\n'
        'Rules:\n'
        '- One pair per topic below. Invent plausible content; quote no real text. The topic only '
        'names a subject.\n'
        '- Register: engineering reports, research papers, manuals, academic books. No '
        'storytelling.\n'
        '- Both versions are about the same event or state, in the same tense and the same '
        'grammatical person ("we", "I" or "you" in both or in neither), with nearly the same number '
        'of words and the same detail. Also keep equal:\n'
        f'{same}\n- Tense, the same in both versions of a pair: {tense}.\n{EXTRA.get(dimension, "")}'
        '- Across pairs, word the difference in different ways: other verbs, constructions and '
        'positions; no stock phrase or single cue word.\n'
        '- Mostly one sentence of 15 to 30 words, now and then a short clause or two sentences.\n\n'
        f'{earlier}\nTopics:\n{listed}\n\n'
        f'Draft quickly and reply with a JSON array only, one object per topic: {reply}')


def plain_prompt(row: dict) -> str:
    return (f'Version A: {row["pole_high"]}\nVersion B: {row["pole_low"]}\n\nBoth state the same '
            'proposition on different grounds. Write version C: the same proposition with no sign at all '
            'of what it rests on, in the same tense, brought to nearly the same length with neutral '
            'detail about the subject. Answer at once with version C only.')


def parse_reply(reply: str, batch: list[str], dimension: str, writer: str, seed: int) -> list[dict]:
    start, end = reply.find('['), reply.rfind(']')
    try:
        items = json.loads(reply[start:end + 1]) if start >= 0 else []
    except ValueError:
        return []
    keys = ('high', 'low') + (('plain',) if dimension == TRIPLE and len(batch) > 1 else ())
    out = []
    for it in items if isinstance(items, list) else []:
        if (isinstance(it, dict) and type(it.get('topic')) is int and 1 <= it['topic'] <= len(batch)
                and all(isinstance(it.get(k), str) for k in keys)):
            row = {'set': 'r313', 'dimension': dimension, 'pole_high': it['high'].strip(),
                   'pole_low': it['low'].strip(), 'writer': writer, 'seed': seed,
                   'seed_topic': batch[it['topic'] - 1]}
            if 'plain' in keys:
                row['plain'] = it['plain'].strip()
            out.append(row)
    return out


def _norm(text: str) -> str:
    return ' '.join(re.findall(r'\w+', text.lower()))


def _runs(text: str) -> set[tuple[str, ...]]:
    words = _norm(text).split()
    return {tuple(words[i:i + 6]) for i in range(len(words) - 5)}


def shared_runs(rows, texts) -> set[tuple[str, ...]]:
    """Six-word runs of the pairs that also occur in ``texts`` (the private frame, streamed)."""
    ours = set().union(*(_runs(r[k]) for r in rows for k in ('pole_high', 'pole_low')))
    return {run for t in texts for run in _runs(t) & ours}


def leaks(a: str, b: str, dimension: str) -> list[str]:
    """Other dimensions whose marker score differs between the two texts."""
    x, y = em.score(a), em.score(b)
    return [d for d in DIMENSIONS if d != dimension and x[d]['score'] != y[d]['score']]


_PERSON = (re.compile(r"\b(?:I|[Ww]e|[Oo]urs?|[Uu]s|[Mm]y|[Mm]ine|[Mm]e|[Oo]urselves|[Mm]yself)\b"),
           re.compile(r'\b(?:you|yours?|yourself)\b', re.I))


def _persons(text: str) -> tuple[bool, ...]:
    return tuple(bool(p.search(text)) for p in _PERSON)


_PAST = set('was were had did went came took gave fell broke began made became found left rose grew '
            'kept held led lost showed saw ran'.split())
_NOT_FINITE = set('is are was were be been being has have had the a an this these as by'.split())


def _tense_change(high: str, low: str) -> bool:
    """A common past form in one pole only, or a verb with -ed in one pole and without it in the other.

    Crude: other irregular verbs are missed, and -ed counts only where no auxiliary or article is
    among the two words before it."""
    a, b = high.split(), low.split()
    if bool(_PAST & set(a)) != bool(_PAST & set(b)):
        return True
    for x, y in ((a, b), (b, a)):
        for i, w in enumerate(x):
            if len(w) > 4 and w.endswith('ed') and w not in y and not _NOT_FINITE & set(x[max(0, i - 2):i]):
                if {w[:-2], w[:-1], w[:-2] + 's', w[:-1] + 's', w[:-2] + 'es'} & set(y):
                    return True
    return False


def filter_pairs(rows, shared=frozenset()) -> tuple[list[dict], dict[str, int]]:
    """Keep valid pairs in order; count drops by reason (the first that applies). No judgment of content.

    ``shared``: six-word runs that may not be published (chance overlap with the private corpus).
    Rows of set r313 also need a length ratio of 0.7, the same grammatical person and tense in both
    poles, and the same marker score in both poles on every other dimension (``leakage_<dimension>``). A
    ``plain`` text that fails its own checks is removed and counted; the pair stays."""
    kept, dropped, seen = [], collections.Counter(), set()
    for r in rows:
        strict = r.get('set') == 'r313'
        high, low = _norm(r['pole_high']), _norm(r['pole_low'])
        a, b = len(high.split()), len(low.split())
        key = (r['dimension'], high, low)
        reason = ('empty' if not a or not b else 'same_poles' if high == low
                  else 'length_ratio' if min(a, b) / max(a, b) < (MIN_RATIO_R313 if strict else MIN_RATIO)
                  else 'duplicate' if key in seen
                  else 'corpus_overlap' if shared and (
                      _runs(r['pole_high']) | _runs(r['pole_low'])) & shared
                  else 'person_change' if strict and _persons(r['pole_high']) != _persons(r['pole_low'])
                  else 'tense_change' if strict and _tense_change(high, low)
                  else None)
        if not reason and strict and (found := leaks(r['pole_high'], r['pole_low'], r['dimension'])):
            reason = f'leakage_{found[0]}'
        if reason:
            dropped[reason] += 1
            continue
        seen.add(key)
        if 'plain' in r and (why := _plain_fault(r, shared)):
            dropped[f'plain_only_{why}'] += 1
            r = {k: v for k, v in r.items() if k != 'plain'}
        kept.append(r)
    return kept, dict(dropped)


def _plain_fault(r, shared) -> str | None:
    n = [len(_norm(r[k]).split()) for k in ('plain', 'pole_high', 'pole_low')]
    if not n[0] or n[0] / max(n) < MIN_RATIO:
        return 'length_ratio'
    if shared and _runs(r['plain']) & shared:
        return 'corpus_overlap'
    if any(_norm(r['plain']) == _norm(r[k]) for k in ('pole_high', 'pole_low')):
        return 'same_as_pole'
    if any(leaks(r['plain'], r[k], r['dimension']) for k in ('pole_high', 'pole_low')):
        return 'leakage'
    return None


def load_pairs(dimension: str, pair_set: str = 'r312') -> list[dict]:
    path = SETS[pair_set] / f'{dimension}.jsonl'
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def write_stream(model, writer: str, dimension: str, seed: int, raw: list[dict] = ()) -> tuple[list[dict], dict]:
    """All raw pairs of one writer, dimension and generation, dropped ones included.

    ``raw``: pairs of an earlier call, which is then continued on the topics still open. Failed transport and unparseable replies leave the topic open for the next pass. Every third batch asks
    for the past tense in both poles, the others for the present (a norm has no past form)."""
    def ask(prompt):
        try:
            return model(prompt, temperature=0.8)
        except ValueError:  # TrialProviderError: transport, truncated or empty
            return ''

    raw, calls, failed, turn = list(raw), 0, 0, 0
    good = filter_pairs(raw)[0]
    open_topics = [t for t in topics(writer, seed) if t not in {r['seed_topic'] for r in good}]
    size = BATCH[writer]
    for _ in range(PASSES):
        left = []
        for i in range(0, len(open_topics), size):
            batch = open_topics[i:i + size]
            turn += 1
            tense = 'past' if turn % 3 == 0 and dimension != 'prescriptive_descriptive' else 'present'
            got = []
            for _ in range(TRIES[writer]):
                calls += 1
                got = parse_reply(ask(build_prompt(dimension, batch, good, tense)), batch, dimension,
                                  writer, seed)
                if got:
                    break
                failed += 1
            for r in got if dimension == TRIPLE and size == 1 else ():
                for _ in range(TRIES[writer] if filter_pairs([r])[0] else 0):
                    calls += 1
                    if text := ' '.join(ask(plain_prompt(r)).split()):
                        r['plain'] = text
                        break
            raw += got
            kept = []
            for r in got:
                if r['seed_topic'] not in {k['seed_topic'] for k in kept} and filter_pairs([r])[0]:
                    kept.append(r)
            good += kept
            left += [t for t in batch if t not in {r['seed_topic'] for r in kept}]
        open_topics = left
        if not open_topics:
            break
    return raw, {'calls': calls, 'empty_replies': failed, 'raw': len(raw), 'valid': len(good)}


def write(model, writer: str, raw: Path, *, workers: int = 10) -> dict:
    """One raw file per dimension and generation, side by side.

    A file with at least ENOUGH valid pairs is left alone; a shorter one is continued."""
    raw.mkdir(parents=True, exist_ok=True)
    done = {}
    for d in DIMENSIONS:
        for s in SEEDS:
            path = raw / f'{writer}-{s}-{d}.jsonl'
            text = path.read_text(encoding='utf-8') if path.exists() else ''
            done[d, s] = [json.loads(line) for line in text.splitlines()]
    streams = [k for k, rows in done.items() if len(filter_pairs(rows)[0]) < ENOUGH]

    def run(stream):
        rows, report = write_stream(model, writer, *stream, done[stream])
        (raw / f'{writer}-{stream[1]}-{stream[0]}.jsonl').write_text(
            ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
        print(writer, *stream, json.dumps(report), flush=True)
        return report

    with ThreadPoolExecutor(workers) as pool:
        reports = list(pool.map(run, streams))
    return {k: sum(r[k] for r in reports) for k in ('calls', 'empty_replies', 'raw', 'valid')}


def _frame_texts(frame):
    with open(frame, encoding='utf-8') as fh:
        for line in fh:
            r = json.loads(line)
            yield r['text']
            yield from (v for v in r['context'].values() if v)


def read_raw(raw: Path) -> list[dict]:
    """All raw rows, dropped ones included, in a fixed order."""
    rows = [json.loads(line) for p in sorted(raw.glob('*.jsonl'))
            for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
    order = {d: i for i, d in enumerate(DIMENSIONS)}
    return sorted(rows, key=lambda r: (order[r['dimension']], WRITERS.index(r['writer']), r['seed']))


def select(rows: list[dict], shared=frozenset()) -> tuple[dict, dict]:
    """({dimension: kept rows}, counts per dimension, writer and seed); one pair per topic."""
    kept, counts = {d: [] for d in DIMENSIONS}, {}
    for dim in DIMENSIONS:
        for w in WRITERS:
            for seed in SEEDS:
                mine = [r for r in rows if (r['dimension'], r['writer'], r['seed']) == (dim, w, seed)]
                good, dropped = filter_pairs(mine, shared)
                first = list({r['seed_topic']: r for r in reversed(good)}.values())[::-1]
                if len(first) < len(good):
                    dropped['second_pair_for_topic'] = len(good) - len(first)
                counts.setdefault(dim, {}).setdefault(w, {})[str(seed)] = {
                    'written': len(mine), 'kept': len(first), 'dropped': dropped}
                kept[dim] += first
    return kept, counts


def assemble(raw: Path, frame: Path, target: Path | None = None) -> dict:
    """Filter the raw files into one tracked file per dimension plus counts.json.

    ``frame`` is only compared against, so that no six-word run of it reaches a tracked file."""
    target = target or SETS['r313']
    rows = read_raw(raw)
    kept, counts = select(rows, shared_runs(rows, _frame_texts(frame)))
    for dim in DIMENSIONS:
        (target / f'{dim}.jsonl').write_text(
            ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in kept[dim]), encoding='utf-8')
    (target / 'counts.json').write_text(json.dumps(counts, indent=1) + '\n', encoding='utf-8')
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    w = sub.add_parser('write')
    w.add_argument('--writer', choices=('deepseek', 'minimax'), required=True)
    w.add_argument('--raw', type=Path, required=True)
    q = sub.add_parser('prompts', help='the full instruction and topics of one generation, per dimension')
    q.add_argument('--writer', choices=WRITERS, required=True)
    q.add_argument('--seed', type=int, choices=SEEDS, required=True)
    c = sub.add_parser('check', help='valid pairs and open topics per raw stream; no frame needed')
    c.add_argument('--raw', type=Path, required=True)
    a = sub.add_parser('assemble')
    a.add_argument('--frame', type=Path, required=True)
    a.add_argument('--raw', type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == 'write':
        from experiments.trial_provider import cloud_model
        print(json.dumps(write(cloud_model(args.writer), args.writer, args.raw)))
    elif args.cmd == 'prompts':
        print('\n\n=====\n\n'.join(f'DIMENSION {d}\n\n' + build_prompt(
            d, topics(args.writer, args.seed), tense='present' if d == 'prescriptive_descriptive' else
            'present, in every third pair past')
                                   for d in DIMENSIONS))
    elif args.cmd == 'check':
        rows = read_raw(args.raw)
        for dim, per in select(rows)[1].items():
            for who, seeds in per.items():
                for seed, n in seeds.items():
                    if n['written']:
                        print(dim, who, seed, json.dumps(n))
    else:
        print(json.dumps(assemble(args.raw, args.frame), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
