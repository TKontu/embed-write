"""EP-01 pilot contrast pairs: model-written, same content at both poles of one dimension.

Caller: ``python -m experiments.epistemic_pairs write --writer deepseek|minimax --raw FILE`` (D-019
cloud trial; only synthetic topics leave the machine), then ``assemble`` over the three raw files.
The writers never see corpus text or the marker lexicon. Each writer has its own seed topics.
The filter is mechanical; nobody has checked the pairs by hand.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

from experiments.epistemic_markers import DIMENSIONS

DATA = Path(__file__).resolve().parent / 'data' / 'epistemic_contrast'
WRITERS = ('deepseek', 'minimax', 'claude')
MIN_RATIO = 0.5  # shorter / longer pole, in words
# topics per call: MiniMax-M3 reasons inside the fixed reply budget, so larger batches come back empty
BATCH = {'deepseek': 6, 'minimax': 1}
RECENT = 6  # with one topic per call, the writer's own last pairs are shown so that wording varies

# (high pole, low pole): what the two texts must do; no example wording, so no cue list is planted
POLES = {
    'attributed_own': (
        'ATTRIBUTED: the content is presented as what some other named or described person, group or '
        'document holds; the writer only passes it on',
        'OWN: the writer puts the same content forward as their own, in their own voice'),
    'inferred_observed': (
        'INFERRED: the content is presented as something worked out from other things, not directly '
        'witnessed',
        'OBSERVED: the same content is presented as something directly witnessed, measured or '
        'recorded'),
    'general_particular': (
        'GENERAL: the content is about a kind of thing, or about what happens as a rule',
        'PARTICULAR: the same content is about one specific case, thing or occasion'),
    'prescriptive_descriptive': (
        'PRESCRIPTIVE: the content says what is to be done or how things ought to be',
        'DESCRIPTIVE: the same content says how things are or what is done, with no demand or advice'),
    'hedged_asserted': (
        'HEDGED: the content is put forward with reservation; the writer leaves room for being wrong',
        'ASSERTED: the same content is put forward flatly or with full confidence'),
}


def topics(writer: str) -> list[str]:
    """The writer's 72 topics, subjects interleaved so that a batch mixes subjects."""
    by_subject = json.loads((DATA / 'seed_topics.json').read_text(encoding='utf-8'))['topics'][writer]
    return [t for group in zip(*by_subject.values()) for t in group]


def build_prompt(dimension: str, batch: list[str], recent: list[dict] = ()) -> str:
    high, low = POLES[dimension]
    listed = '\n'.join(f'{i}. {t}' for i, t in enumerate(batch, 1))
    earlier = ''.join(f'- high: {r["pole_high"]} / low: {r["pole_low"]}\n' for r in recent)
    if earlier:
        earlier = ('Your last pairs, on other topics. Word the difference in another way than each of '
                   f'these:\n{earlier}\n')
    return (
        'Write contrast pairs in English. Each pair is two versions of the same short passage that '
        'differ in one respect only.\n\n'
        f'"high" version - {high}.\n"low" version - {low}.\n\n'
        'Rules:\n'
        '- One pair for each topic below. Invent plausible content; do not quote any real text.\n'
        '- Keep everything else equal: same facts, same subject matter, same register, and close to '
        'the same number of words.\n'
        '- Vary how the difference is worded. Across the pairs use different verbs, constructions '
        'and positions in the sentence; never let one cue word or one template carry several '
        'pairs. Where you can, carry the difference by grammar or phrasing rather than a stock '
        'phrase.\n'
        '- Vary length: some versions are a short clause, most one sentence, a few two sentences.\n'
        '- Write like published prose of the kind that fits the topic.\n\n'
        f'{earlier}Topics:\n{listed}\n\n'
        'Reply with a JSON array only, one object per topic: '
        '{"topic": <number>, "high": "...", "low": "..."}')


def parse_reply(reply: str, batch: list[str], dimension: str, writer: str) -> list[dict]:
    start, end = reply.find('['), reply.rfind(']')
    try:
        items = json.loads(reply[start:end + 1]) if start >= 0 else []
    except ValueError:
        return []
    out = []
    for it in items if isinstance(items, list) else []:
        if (isinstance(it, dict) and type(it.get('topic')) is int and 1 <= it['topic'] <= len(batch)
                and isinstance(it.get('high'), str) and isinstance(it.get('low'), str)):
            out.append({'dimension': dimension, 'pole_high': it['high'].strip(),
                        'pole_low': it['low'].strip(), 'writer': writer,
                        'seed_topic': batch[it['topic'] - 1]})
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


def filter_pairs(rows, shared=frozenset()) -> tuple[list[dict], dict[str, int]]:
    """Keep valid pairs in order; count drops by reason. No judgment of content.

    ``shared``: six-word runs that may not be published (chance overlap with the private corpus)."""
    kept, dropped, seen = [], collections.Counter(), set()
    for r in rows:
        high, low = _norm(r['pole_high']), _norm(r['pole_low'])
        a, b = len(high.split()), len(low.split())
        key = (r['dimension'], high, low)
        reason = ('empty' if not a or not b else 'same_poles' if high == low
                  else 'length_ratio' if min(a, b) / max(a, b) < MIN_RATIO
                  else 'duplicate' if key in seen
                  else 'corpus_overlap' if shared and (
                      _runs(r['pole_high']) | _runs(r['pole_low'])) & shared else None)
        if reason:
            dropped[reason] += 1
        else:
            seen.add(key)
            kept.append(r)
    return kept, dict(dropped)


def load_pairs(dimension: str) -> list[dict]:
    path = DATA / f'{dimension}.jsonl'
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def write(model, writer: str, raw: Path, *, tries: int = 6) -> dict:
    """Ask for every (dimension, batch); the dimensions run side by side, batches in order.

    Failed transport and unparseable replies are retried; a batch that never parses is counted."""
    seeds, size = topics(writer), BATCH[writer]
    batches = [seeds[i:i + size] for i in range(0, len(seeds), size)]

    def run(dim):
        rows, calls, failed = [], 0, 0
        for batch in batches:
            got = []
            for _ in range(tries):
                calls += 1
                prompt = build_prompt(dim, batch, rows[-RECENT:] if size == 1 else ())
                try:
                    got = parse_reply(model(prompt, temperature=0.8), batch, dim, writer)
                except ValueError:  # TrialProviderError: transport, truncated or empty
                    continue
                if got:
                    break
            rows += got
            failed += not got
        return rows, calls, failed

    with ThreadPoolExecutor(len(DIMENSIONS)) as pool:
        results = list(pool.map(run, DIMENSIONS))
    with raw.open('w', encoding='utf-8') as fh:
        for rows, _, _ in results:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    return {'batches': len(batches) * len(DIMENSIONS), 'calls': sum(c for _, c, _ in results),
            'failed_batches': sum(f for _, _, f in results), 'pairs': sum(len(r) for r, _, _ in results)}


def _frame_texts(frame):
    with open(frame, encoding='utf-8') as fh:
        for line in fh:
            r = json.loads(line)
            yield r['text']
            yield from (v for v in r['context'].values() if v)


def assemble(raw_files: list[Path], frame: Path) -> dict:
    """Filter the raw files into one tracked file per dimension plus counts.json.

    ``frame`` is only compared against, so that no six-word run of it reaches a tracked file."""
    rows = [json.loads(line) for p in raw_files
            for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
    shared = shared_runs(rows, _frame_texts(frame))
    counts = {}
    for dim in DIMENSIONS:
        with (DATA / f'{dim}.jsonl').open('w', encoding='utf-8') as fh:
            for w in WRITERS:
                mine = [r for r in rows if r['dimension'] == dim and r['writer'] == w]
                kept, dropped = filter_pairs(mine, shared)
                counts.setdefault(dim, {})[w] = {'written': len(mine), 'kept': len(kept),
                                                 'dropped': dropped}
                for r in kept:
                    fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    (DATA / 'counts.json').write_text(json.dumps(counts, indent=1) + '\n', encoding='utf-8')
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    w = sub.add_parser('write')
    w.add_argument('--writer', choices=('deepseek', 'minimax'), required=True)
    w.add_argument('--raw', type=Path, required=True)
    a = sub.add_parser('assemble')
    a.add_argument('--frame', type=Path, required=True)
    a.add_argument('raw', type=Path, nargs='+')
    args = ap.parse_args(argv)
    if args.cmd == 'write':
        from experiments.trial_provider import cloud_model
        print(json.dumps(write(cloud_model(args.writer), args.writer, args.raw)))
    else:
        print(json.dumps(assemble(args.raw, args.frame), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
