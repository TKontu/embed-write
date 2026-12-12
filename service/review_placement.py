"""OP-01 zones and placement page (D-043 item 5, D-046 item 3, D-047): one report, its zones and placement items.

Machine-built page; LLM-built zone labels (MV-16's two readers); placement machine-computed from the version-3
sentence vectors (PL-01 reading (b), centred arm). No sentence moves, no provider call, no network. The operator's
marks are the result; this module never marks or judges an item. Commands, in order::

    python -m service.review_placement freeze  --out OUT
    python -m service.review_placement build   --out OUT --root ROOT [--page ID]
    python -m service.review_placement summary --out OUT --answers ROOT/answers.json [--page ID]

Caller: its own command line (the planner runs ``build`` into the served root after the D-023 audit and the loop
manager's check). OUT and ROOT must be private (outside git or gitignored). The key (which placement item is a
suggestion, which a blind control, and its strength) stays in OUT and is never in the page.

The report is chosen by rule before any text is read (D-047 rule 3, ``rank_eligible``): among the documents with two
sections in MV-16's ``sequences.jsonl``, the most eligible zoned paragraphs (``eligible_flags``, D-047 rule 1, computed
by code); ties to the smallest ``doc_key``. Its document id comes from ``sequences-keys.private.json``. A candidate whose
zoned paragraphs cannot be recovered is passed over (recorded). The page is bounded by a word budget (``WORD_BUDGET``):
8 eligible zoned paragraphs, 5 suggestions and 2 blind controls, every shown paragraph 150 words or fewer.
The page is the paper itself (D-079): the whole report in reading order, the items highlighted in place, one margin
bubble per item. Only the JSON in the shared doc-review template changes (D-080).
Each build writes its key to ``OUT/key-<page>-<page_sha256[:12]>.json``; ``summary`` picks the key matching the answers.

Memory: the frame is streamed; only the one report's sentences, vectors (memory-mapped) and paragraphs are held.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments.annotation_sample import _sections
from experiments.membership import norm, read_membership
from service.review_calibration import Refusal, _page_name, _root
from service.review_pages import _register

TEMPLATE = Path('/work/reviewserver/templates/doc-review/index.html')
PAGE = 'placement-r313'
SEED = 20261207
SUGGESTIONS, CONTROLS = 5, 2  # D-047 rule 5
MIN_SIZE = 3  # PL-01 population: source paragraphs of 3 or more frame sentences
# D-047 thresholds (rules 1 to 6), fixed by the planner before the second build.
MIN_WORDS = 40            # rule 1: an eligible paragraph has 40 or more words
MAX_DIGIT_SHARE = 0.15    # rule 1: at most 15 % of its tokens contain a digit
SENTENCE_MIN_WORDS = 8    # rule 2: a shown sentence has 8 or more words
ZONES_SHOWN = 8           # rule 4: the first 8 eligible zoned paragraphs of 150 words or fewer
MAX_PARA_WORDS = 150      # rules 4 and 5: every shown paragraph 150 words or fewer, never truncated
WORD_BUDGET = 2800        # rule 6: displayed words of the whole page
THRESHOLDS = {'min_words': MIN_WORDS, 'max_digit_share': MAX_DIGIT_SHARE, 'sentence_min_words': SENTENCE_MIN_WORDS,
              'zones_shown': ZONES_SHOWN, 'max_paragraph_words': MAX_PARA_WORDS, 'suggestions': SUGGESTIONS,
              'controls': CONTROLS, 'word_budget': WORD_BUDGET, 'min_size': MIN_SIZE,
              'paragraph': 'starts uppercase or opening quote; ends . ! ? then closing quotes/brackets then footnote '
                           'digits; no http:// https:// www. (accessed; no list marker (number or single letter then . '
                           'or )); the nearest preceding non-footnote paragraph of the section also ends so',
              'sentence': 'span found in the displayed home paragraph; uppercase or quote start; sentence end; no URL'}
REPO = Path(__file__).resolve().parents[1]
DATA = Path('/work/embed-write/output')
INPUTS = {
    'sequences': (DATA / 'moves/zones2-r313/sequences.jsonl',
                  '989ec77b20b49d2b287faaa111001108acb48697ee36281abca0b756436b4834'),
    'keys': (DATA / 'moves/zones2-r313/sequences-keys.private.json', None),
    'membership': (DATA / 'moves/paragraphs-r313/membership.jsonl',
                   'fdcb9589d866f8999c18833d92870105edd3bb43e4a2e942cd04651720990702'),
    # MV-16's own membership (MV-12 section keys): maps a drawn section to its paragraphs, as the harness did.
    'membership_zones': (DATA / 'moves/paragraphs-r313-v2/membership.jsonl',
                         'defcdbd94530f4bf121ae66277e4d2784cab92701143e16f51260c9de13b4b01'),
    'frame': (DATA / 'epistemic-corpus-v3/frame.jsonl',
              'cf6037973a91f4adf1f5ab1fbc6da49c93dc721cd9971fa1d5c9a60a84c9a9ab'),
    'vectors': (DATA / 'epistemic-dims/v3-vectors/vectors-sentence.npy',
                '5e94f8d64bc3fb467b8b12b57a4bb7155a084742fa8bc039b6d331ea6226794d'),
    'zone_file': (REPO / 'docs/discovery/moves-zones-zone-file-r313.json',
                  'f708df21d87621d6a170e7b16d2568a5474a491b4c525fe62b7f3141e7e565cf'),
}
CONVERTED = Path('/work/embed-write-worktrees/r261-a1-out/converted')  # MV-16 record: converted_sources
READERS = {'A': 'minimax', 'B': 'deepseek'}
READER_NOTE = ('Reader A is MiniMax and reader B is DeepSeek: the two LLM readers of the MV-16 run, each reading the '
               'whole section once with the frozen zone list. Neither is an expert.')

ZONE_QUESTION = 'What is this paragraph for?'
PLACE_QUESTION = 'Would this sentence fit better in the other paragraph?'
PLACE_CHOICES = [{'value': 'yes', 'label': 'yes'}, {'value': 'no', 'label': 'no, it is fine where it is'},
                 {'value': 'unsure', 'label': 'unsure'}]
FREE_QUESTION = 'What would make this useful to you?'
# The method section "How this page was made" (R313/A111; reworded for the paper layout, D-079).
INTRO = [
    'The report was chosen by a fixed rule from counts, before anyone read it. The rule and its thresholds were set '
    'after an earlier page, built on another report, had been read and had failed its check. The rule picks the '
    "candidate with the most whole paragraphs: {eligible} of this report's {zoned_total} zoned paragraphs pass the "
    'filter and none of the other {other_candidates} candidates has more, so this report is cleaner than a typical '
    'one. A mechanical filter for footnotes, lists and broken fragments left {left_paragraphs} of its {zoned_total} '
    'zoned paragraphs out of the zone questions and {left_sentences} of {population_sentences} sentences out of the '
    'placement questions.',
    'Zones: the highlighted paragraphs are from two sections of the report, each with the zone (the role of the '
    'paragraph) that two LLM readers gave it. Say what you think each paragraph is for.',
    'The whole report is shown in reading order, as converted, rough fragments included. Only the highlighted questions '
    'need an answer, and "about 15 minutes" is for those, not for reading the whole report.{gap_kinds}',
    'The zone labels are LLM-built and no expert has judged them. The two readers agree only moderately: zone '
    'agreement Kz 0.515, 95 % interval [0.403, 0.621], over 267 paragraphs (MV-16 run, LLM-built, verdict WEAK).',
    'No regular order of zones was shown: "no zone order shown", on WEAK LLM-built zones (Kz 0.515), 40 sections, '
    'one draw (SQ-01, machine-computed). This page claims nothing about the order of zones.',
    'Placement: each highlighted sentence stands in its own paragraph, and its bubble gives the distance and opening words of another paragraph of '
    'the same section. Say whether the sentence would fit better there.{repeats}',
    'These items are machine-computed from sentence embeddings, not by an LLM or an expert. How good that measure '
    'is: within a section it puts a sentence back in its own paragraph 55.9 % of the time (95 % interval [52.8, '
    '58.2]), against a mean chance of 21.3 % (PL-01, reading (b), centred arm, 25,050 sentences, machine-computed). '
    'So many items will be wrong. For most items the machine scored the other paragraph above the sentence\'s own '
    'paragraph: they are the {shown_suggestions} strongest, with a whole sentence and both paragraphs of '
    '{max_words} words or fewer, of {found_suggestions} such suggestions among {scored_sentences} scored sentences '
    'of this report. Some items are checks the machine did not pick out; nothing marks which.',
]
TOP = [
    '{count} questions · about 15 minutes for the highlights only.',
    'Two LLM readers supplied the zones. The placement items are machine suggestions. Many will be wrong.',
    'The report text is rough as converted.',
]
TITLE = 'Zones and placement'
MADE_SUMMARY = 'How this page was made'
# Why a paragraph of the two sections has no question (select_zoned), only for the kinds this page holds.
GAP_KINDS = {'filter': 'failed the filter', 'nolabel': 'have no zone label from the readers',
             'long': 'are over 150 words', 'after': 'come after the {n} that are asked about'}
NUMBERS = {2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven'}
FIRST_FREEZE = DATA / 'op01-r313/out/freeze.json'  # the first build's freeze: its report may not be shown again


# --- eligibility (D-047 rules 1 and 2) -------------------------------------------------------------------------

_QUOTES = '"\'“‘«„'
_END = re.compile(r'[.!?]["\'”’»)\]]*\d*$')
_LIST = re.compile(r'^(?:\d+|[A-Za-z])[.)]')
_FOOTNOTE = re.compile(r'^\d+(?: |[A-Za-z])')
_URL = re.compile(r'https?://|www\.', re.I)


def _clean(text) -> str:
    return ' '.join(norm(text).split())


def _opens(t) -> bool:
    return bool(t) and (t[0].isupper() or t[0] in _QUOTES)


def _eligible_text(t, min_words=MIN_WORDS) -> bool:
    toks = t.split()
    return (len(toks) >= min_words and _opens(t) and bool(_END.search(t)) and not _URL.search(t)
            and '(accessed' not in t.lower() and not _LIST.match(t)
            and sum(any(c.isdigit() for c in w) for w in toks) <= MAX_DIGIT_SHARE * len(toks))


def eligible_flags(paras) -> list[bool]:
    """Rule 1 per source paragraph ``(type, heading, section_index, text)``, with the guard: the nearest preceding
    paragraph of the same section that does not start as a numbered footnote also ends in sentence punctuation."""
    last, flags = {}, []
    for _type, _head, index, text in paras:
        t = _clean(text)
        flags.append(_eligible_text(t) and last.get(index, True))
        if not _FOOTNOTE.match(t):
            last[index] = bool(_END.search(t))
    return flags


def eligible_sentence(sentence, span) -> bool:
    """Rule 2: found in the displayed home paragraph, whole, 8 or more words, no URL."""
    t = _clean(sentence)
    return (span is not None and _opens(t) and bool(_END.search(t)) and len(t.split()) >= SENTENCE_MIN_WORDS
            and not _URL.search(t))


def words(text) -> int:
    return len(text.split())


# --- choice of the report -----------------------------------------------------------------------------------------

def choose_report(lines) -> list[dict]:
    """Documents with exactly two sections, by zoned paragraphs descending, then ``doc_key`` ascending."""
    by = defaultdict(list)
    for r in lines:
        if 'doc_key' in r:
            by[r['doc_key']].append(len(r['paragraph_sizes']))
    got = [{'doc_key': d, 'sections': len(v), 'zoned': sum(v)} for d, v in by.items() if len(v) == 2]
    return sorted(got, key=lambda g: (-g['zoned'], g['doc_key']))


def rank_eligible(cands) -> list[dict]:
    """D-047 rule 3: most eligible zoned paragraphs over the two sections; ties to the smallest ``doc_key``."""
    return sorted(cands, key=lambda g: (-g['eligible'], g['doc_key']))


# --- placement scoring (PL-01 reading (b), centred arm) -----------------------------------------------------------

def _cos(v, C):
    n = np.linalg.norm(C, axis=-1)
    nv = np.linalg.norm(v)
    return (C @ v) / np.where(n * nv == 0, 1, n * nv)


def score_report(paras, sections) -> list[dict]:
    """Per sentence: home score (leave-one-out centroid) and the score of every other paragraph of its section."""
    means = [np.asarray(p, dtype=np.float64).mean(axis=0) for p in paras]
    out = []
    for h, P in enumerate(paras):
        P = np.asarray(P, dtype=np.float64)
        cands = [j for j, s in enumerate(sections) if s == sections[h] and j != h]
        loo = (P.sum(axis=0, keepdims=True) - P) / (len(P) - 1)
        rivals = np.stack([means[j] for j in cands]) if cands else None
        for i, v in enumerate(P):
            home = float(_cos(v, loo[i][None, :])[0])
            others = dict(zip(cands, map(float, _cos(v, rivals)))) if cands else {}
            out.append({'h': h, 'i': i, 'home': home, 'others': others})
    return out


def _best(s):
    return max(s['others'], key=lambda j: (s['others'][j], -j))


def find_suggestions(scored) -> list[dict]:
    """Sentences whose best-scoring paragraph is not home; strength = best other minus home, strongest first."""
    out = []
    for s in scored:
        if s['others'] and max(s['others'].values()) > s['home']:
            x = _best(s)
            out.append({**s, 'x': x, 'strength': s['others'][x] - s['home']})
    return sorted(out, key=lambda s: (-s['strength'], s['h'], s['i']))


def pick_controls(scored, n, seed, ok=None) -> list[dict]:
    """Seeded sentences whose home scores strictly best; X is the best other paragraph (second best overall).
    ``ok``: the D-047 shown-item condition, applied to the pool before the seeded draw."""
    pool = [{**s, 'x': _best(s), 'strength': s['others'][_best(s)] - s['home']}
            for s in scored if s['others'] and s['home'] > max(s['others'].values())]
    pool = [c for c in pool if ok is None or ok(c)]
    take = sorted(np.random.default_rng([seed, 1]).permutation(len(pool))[:n])
    return [pool[k] for k in take]


def showable(report, e) -> bool:
    """D-047 rule 5: an eligible sentence (rule 2) whose home paragraph and paragraph X are 150 words or fewer."""
    home, other = report['paragraphs'][e['h']], report['paragraphs'][e['x']]
    return (words(home['text']) <= MAX_PARA_WORDS and words(other['text']) <= MAX_PARA_WORDS
            and eligible_sentence(home['sentences'][e['i']], home['spans'][e['i']]))


def choose_items(report, n_sug=SUGGESTIONS, n_ctrl=CONTROLS, seed=SEED):
    scored = score_report(report['vectors'], report['sections'])
    ok = lambda e: showable(report, e)
    return [s for s in find_suggestions(scored) if ok(s)][:n_sug], pick_controls(scored, n_ctrl, seed, ok), seed


def population(groups, flags):
    """D-047 rule 5: keep the population paragraphs that pass rule 1; the count of sentences left out."""
    kept = sorted((g for g in groups if flags[g[1]]), key=lambda g: g[1])
    return kept, sum(len(v) for g, v in groups.items() if not flags[g[1]])


def arrange(sugg, ctrl, seed=SEED) -> list:
    both = [('suggestion', s) for s in sugg] + [('control', c) for c in ctrl]
    return [both[k] for k in np.random.default_rng([seed, 2]).permutation(len(both))]


# --- page ---------------------------------------------------------------------------------------------------------

def zone_choices(a, b) -> list[dict]:
    first = [{'value': 'AB', 'label': a}] if a == b else [{'value': 'A', 'label': a}, {'value': 'B', 'label': b}]
    return first + [{'value': 'neither', 'label': 'neither of these'}, {'value': 'unsure', 'label': 'unsure'}]


def select_zoned(zones, n=ZONES_SHOWN, max_words=MAX_PARA_WORDS) -> list[dict]:
    """D-047 rule 4: the first n eligible zoned paragraphs of max_words or fewer, in reading order over the
    sections; everything between two shown paragraphs, and after a section's last shown one, collapses to one gap
    line with its count and the kinds it holds (repair A108-3)."""
    taken, out = 0, []
    for sec in zones:
        blocks, pending, kinds, started = [], 0, set(), False

        def gap():
            noun = 'paragraph' if pending == 1 else 'paragraphs'
            blocks.append({'kind': 'gap', 'text': f'{pending} {noun} not shown', 'n': pending, 'kinds': sorted(kinds)})

        for b in sec['blocks']:
            if b['kind'] == 'zoned' and b['eligible'] and b['words'] <= max_words and taken < n:
                if started and pending:
                    gap()
                blocks.append(b)
                taken, started, pending, kinds = taken + 1, True, 0, set()
            elif started:
                pending += 1
                kinds.add('nolabel' if b['kind'] != 'zoned' else 'filter' if not b['eligible']
                          else 'long' if b['words'] > max_words else 'after')
        if started and pending:
            gap()
        out.append({'heading': sec.get('heading') or '', 'blocks': blocks})
    return out


def _gap_sentence(sections, n=ZONES_SHOWN) -> str:
    kinds = {k for s in sections for b in s['blocks'] if b.get('kinds') for k in b['kinds']}
    named = [GAP_KINDS[k].format(n=n) for k in GAP_KINDS if k in kinds]
    if not named:
        return ''
    listed = named[0] if len(named) == 1 else ', '.join(named[:-1]) + ' or ' + named[-1]
    return f' Between and after the highlighted paragraphs, the ones without a zone question {listed}.'


def _repeat_sentence(homes) -> str:
    many = sorted(c for c in (homes.count(h) for h in set(homes)) if c > 1)
    if not many:
        return ''
    if len(many) == 1:
        return f' One paragraph holds {many[0]} of these sentences.'
    counts = ', '.join(map(str, many[:-1])) + f' and {many[-1]}'
    return f' {NUMBERS.get(len(many), str(len(many)))} paragraphs each hold more than one of these sentences ({counts}).'


def intro_lines(report, sections, frozen, homes, counts=None) -> list[str]:
    """The method paragraphs; every number from the freeze and the build (repair A108-3)."""
    all_z = [b for s in report['zones'] for b in s['blocks'] if b['kind'] == 'zoned']
    eligible = sum(b['eligible'] for b in all_z)
    left = report.get('left_out_sentences', 0)
    counts = counts or {'shown': 0, 'found': 0, 'scored': 0}
    return [INTRO[0].format(eligible=eligible, zoned_total=len(all_z),
                            other_candidates=max(len(frozen.get('candidates') or []) - 1, 0),
                            left_paragraphs=len(all_z) - eligible, left_sentences=left,
                            population_sentences=report.get('population_sentences', left)),
            INTRO[1], INTRO[2].format(gap_kinds=_gap_sentence(sections)), INTRO[3], INTRO[4],
            INTRO[5].format(repeats=_repeat_sentence(list(homes))),
            INTRO[6].format(shown_suggestions=counts['shown'], found_suggestions=counts['found'],
                            scored_sentences=counts['scored'], max_words=MAX_PARA_WORDS)]


def displayed_words(data, repeats=False) -> int:
    """Rule 6 (made exact, repair A108-2): words of the intro, the definitions, the zoned paragraphs and the
    placement items; the method paragraphs (`made`) count as the intro did. The rest of the paper is context and is
    not counted (D-079). A text shown twice is counted once: an item's sentence found in its displayed home paragraph
    is counted in the paragraph only. ``repeats=True`` gives the count with repeats, for the record."""
    n = sum(words(x) for x in data['intro']) + sum(words(x) for x in data.get('made', []))
    n += sum(words(d['name']) + words(d['definition']) for d in data['definitions'])
    n += sum(words(b['text']) for s in data['sections'] for b in s['blocks'] if b['id'])
    for i in data['placement']:
        n += words(i['home']['text']) + words(i['other']['text'])
        if repeats or i['sentence'] not in i['home']['text']:
            n += words(i['sentence'])
    return n


def check_budget(data) -> tuple[int, int]:
    """Refuse a page over ``WORD_BUDGET`` on the budget count; return (budget count, count with repeats)."""
    shown = displayed_words(data)
    if shown > WORD_BUDGET:
        raise Refusal(f'refused: the page has {shown} displayed words (budget count; '
                      f'{displayed_words(data, repeats=True)} with repeats), over the budget of {WORD_BUDGET}')
    return shown, displayed_words(data, repeats=True)


def zone_definitions() -> list[dict]:
    z = json.loads(INPUTS['zone_file'][0].read_text(encoding='utf-8'))
    return [{'name': x['name'], 'definition': x['definition']} for x in z['zones']] + [
        {'name': 'other', 'definition': z['other']}]


def page_sections(report):
    sections, zkey, k = [], {}, 0
    for sec in select_zoned(report['zones']):
        blocks = []
        for b in sec['blocks']:
            if b['kind'] == 'gap':
                blocks.append({'id': None, 'text': b['text'], 'kinds': b['kinds']})
                continue
            k += 1
            zid = f'z{k:02d}'
            agreed = b['a'] == b['b']
            zkey[zid] = {'agreed': agreed}
            blocks.append({'kind': 'zoned', 'id': zid, 'index': b['index'], 'text': b['text'], 'a': b['a'], 'b': b['b'],
                           'agreed': agreed, 'choices': zone_choices(b['a'], b['b'])})
        sections.append({'heading': sec.get('heading') or '', 'blocks': blocks})
    return sections, zkey


def _paper_blocks(source):
    looks = {'equation': 'code', 'code': 'code', 'table': 'code', 'caption': 'caption', 'image': 'caption'}
    blocks = []
    for pos, b in enumerate(source):
        if 'heading' in b:
            kind = 'h2' if b['heading'] <= 2 else 'h3'
            ident = f'heading-{pos}'
        else:
            kind = looks.get(b['look'], 'p')
            ident = f"para-{b['index']}"
        blocks.append({'id': ident, 'type': kind, 'text': b['text']})
    return blocks


def _utf16(text):
    return len(text.encode('utf-16-le')) // 2


def _opening(text):
    # Quote an exact prefix, including any original whitespace between its first words.
    return re.match(r'\s*\S+(?:\s+\S+){0,5}', text).group()


def _annotations(sections, placement, definitions):
    annotations, comparisons, choices = [], [], {}
    meanings = {d['name']: d['definition'] for d in definitions}
    for section in sections:
        for b in section['blocks']:
            if not b['id']:
                continue
            body = (f"Both readers: {b['a']}" if b['agreed'] else
                    f"Readers differ: reader A {b['a']}, reader B {b['b']}")
            choices[b['id']] = {c['label']: c['value'] for c in b['choices']}
            annotations.append({'id': b['id'], 'side': 'right', 'kind': 'question', 'block': f"para-{b['index']}",
                                'title': ZONE_QUESTION, 'body': body, 'options': list(choices[b['id']]),
                                'fields': {n: meanings[n] for n in (b['a'], b['b']) if n in meanings}})
    for item in placement:
        home, other = item['home'], item['other']
        distance = other['index'] - home['index']
        noun = 'paragraph' if abs(distance) == 1 else 'paragraphs'
        direction = 'up' if distance < 0 else 'down'
        first = _opening(other['text'])
        start, end = home['span']
        ident = item['id']
        choices[ident] = {c['label']: c['value'] for c in PLACE_CHOICES}
        annotations.append({'id': ident, 'side': 'right', 'kind': 'question', 'block': f"para-{home['index']}",
                            'start': _utf16(home['text'][:start]), 'end': _utf16(home['text'][:end]),
                            'title': PLACE_QUESTION, 'options': list(choices[ident]),
                            'body': f'The other paragraph is {abs(distance)} {noun} {direction}. It begins “{first}…”.'})
        comparisons.append({'id': 'other-' + ident, 'side': 'left', 'kind': 'source', 'block': f"para-{other['index']}",
                            'quote': first, 'title': 'Comparison paragraph',
                            'body': f'Compare with the sentence beginning “{_opening(item["sentence"])}…”.'})
    free = {'id': 'useful', 'side': 'right', 'kind': 'question', 'block': 'feedback',
            'title': FREE_QUESTION, 'options': []}
    return annotations + comparisons + [free], choices


def check_anchors(paper, sections, placement) -> None:
    """Refuse unless every item's index names one paragraph of the paper that holds exactly the item's text."""
    text = {}
    for b in paper:
        if 'index' in b:
            if b['index'] in text:
                raise Refusal('refused: a source paragraph index stands twice in the paper')
            text[b['index']] = b['text']
    ok = all(text.get(b['index']) == b['text'] for s in sections for b in s['blocks'] if b['id'])
    for i in placement:
        home, other = i['home'], i['other']
        ok = (ok and text.get(home['index']) == home['text'] and text.get(other['index']) == other['text']
              and home['index'] != other['index'] and home['span'] is not None
              and home['text'][slice(*home['span'])] == i['sentence'])
    if not ok:
        raise Refusal('refused: an item does not stand at its source paragraph')


def page_data(report, arranged, frozen=None) -> dict:
    """``view`` is everything the page shows and all it carries; the rest feeds the word budget and the key."""
    sections, zkey = page_sections(report)
    items = []
    for n, (_kind, e) in enumerate(arranged):
        home, other = report['paragraphs'][e['h']], report['paragraphs'][e['x']]
        items.append({'id': f'p{n + 1:02d}', 'sentence': home['sentences'][e['i']],
                      'home': {'index': home['index'], 'text': home['text'], 'span': home['spans'][e['i']]},
                      'other': {'index': other['index'], 'text': other['text']}})
    check_anchors(report['source'], sections, items)
    scored = score_report(report['vectors'], report['sections']) if report['vectors'] else []
    counts = {'shown': sum(kind == 'suggestion' for kind, _e in arranged), 'found': len(find_suggestions(scored)),
              'scored': sum(bool(s['others']) for s in scored)}
    made = intro_lines(report, sections, frozen or {}, [e['h'] for _k, e in arranged], counts)
    defs = zone_definitions()
    lines = [t.format(count=len(zkey) + len(items)) for t in TOP]
    annotations, choices = _annotations(sections, items, defs)
    blocks = _paper_blocks(report['source'])
    blocks.append({'id': 'method', 'type': 'h2', 'text': MADE_SUMMARY})
    blocks.extend({'id': f'method-{i}', 'type': 'p', 'text': text} for i, text in enumerate(made))
    blocks.append({'id': 'readers', 'type': 'p', 'text': READER_NOTE})
    blocks.append({'id': 'zones', 'type': 'h3', 'text': 'What the zones mean'})
    blocks.extend({'id': f'def-{i}', 'type': 'p', 'text': d['name'] + ' — ' + d['definition']}
                  for i, d in enumerate(defs))
    blocks.append({'id': 'feedback', 'type': 'p', 'text': FREE_QUESTION})
    view = {'schema': 'doc-review/1', 'title': TITLE, 'subtitle': lines[0],
            'meta': {'Items': lines[1], 'Text': lines[2]}, 'blocks': blocks, 'annotations': annotations}
    return {'view': view, 'intro': lines, 'made': made, 'definitions': defs, 'sections': sections,
            'placement': items, '_zkey': zkey, 'choices': choices}


_DATA_SCRIPT = re.compile(rb'(<script type="application/json" id="review-data">)(.*?)(</script>)', re.S)


def render_doc_review(page, view, template):
    """Fill the shared template from a document with blocks and annotations. Caller: build."""
    matches = list(_DATA_SCRIPT.finditer(template))
    if len(matches) != 1:
        raise Refusal('template must contain exactly one review-data block')
    template_sha = hashlib.sha256(template).hexdigest()
    identity = json.dumps([page, template_sha, view], ensure_ascii=False).encode()
    page_sha = hashlib.sha256(identity).hexdigest()
    data = dict(view, id=f'{page}:{page_sha}', page_sha256=page_sha)
    blob = json.dumps(data, ensure_ascii=False).replace('<', '\\u003c').encode()
    start, end = matches[0].span(2)
    html = template[:start] + blob + template[end:]
    if _DATA_SCRIPT.sub(rb'\1\3', html) != _DATA_SCRIPT.sub(rb'\1\3', template):
        raise Refusal('rendered HTML differs outside review-data')
    return html.decode('utf-8'), page_sha, template_sha


# --- inputs (real data) -------------------------------------------------------------------------------------------

def _check_inputs() -> dict:
    got = {}
    for name, (path, want) in INPUTS.items():
        if not path.exists():
            raise Refusal(f'input {name} missing: {path}')
        sha = ec.sha256(path)
        if want and sha != want:
            raise Refusal(f'input {name} differs from its pinned sha256')
        got[name] = sha
    return got


def _doc_rows(frame, doc_id):
    """(first frame row index, rows of the document) streamed; the frame is grouped by document."""
    rows, first = [], None
    for i, r in enumerate(ec.read_jsonl(frame)):
        if r['doc_id'] == doc_id:
            first = i if first is None else first
            rows.append(r)
        elif rows:
            break
    return first, rows


def _source_markdown(doc_id):
    return (CONVERTED / doc_id).read_text(encoding='utf-8')


def _source_paragraphs(doc_id):
    return list(_sections(_source_markdown(doc_id), {}))


# A closed $...$ span: the opening $ has a non-space on its right, the closing $ a non-space on its left and no
# digit after it (the Pandoc rule); an unterminated $ never opens a span, so dollar amounts stay as written.
_TEX = re.compile(r'\$(?=\S)([^$]*?\S)\$(?!\d)')
_PRIME = re.compile(r'\^\s*\{\s*\\prime\s*\}|\^\s*\\prime|\\prime')


# Repair A108-3: inside a closed math span no symbol is deleted.
GREEK = dict(zip('alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau '
                 'upsilon phi chi psi omega'.split(), 'αβγδεζηθικλμνξοπρστυφχψω'))
GREEK.update({'varepsilon': 'ε', 'vartheta': 'θ', 'varphi': 'φ', 'varrho': 'ρ', 'varsigma': 'ς'})
GREEK.update(zip('Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega'.split(), 'ΓΔΘΛΞΠΣΥΦΨΩ'))
SIGNS = {'times': '×', 'cdot': '·', 'pm': '±', 'mp': '∓', 'leq': '≤', 'le': '≤', 'geq': '≥', 'ge': '≥', 'neq': '≠',
         'ne': '≠', 'approx': '≈', 'sim': '∼', 'simeq': '≃', 'equiv': '≡', 'propto': '∝', 'infty': '∞',
         'partial': '∂', 'nabla': '∇', 'sum': '∑', 'prod': '∏', 'int': '∫', 'rightarrow': '→', 'to': '→',
         'leftarrow': '←', 'in': '∈', 'll': '≪', 'gg': '≫', 'circ': '°', 'degree': '°', '%': '%', 'ldots': '…',
         'cdots': '…', 'dots': '…'}
FORMAT_ARG = {'mathrm', 'mathbf', 'mathit', 'mathcal', 'mathbb', 'mathsf', 'boldsymbol', 'text', 'textrm', 'textit',
              'textbf', 'operatorname'}
FORMAT_DROP = {'rm', 'bf', 'it', 'left', 'right', 'big', 'Big', 'bigg', 'Bigg', 'displaystyle', 'limits', 'nolimits',
               'quad', 'qquad', ',', ';', ':', '!', ' ', '\\'}
_TOK = re.compile(r'\\([A-Za-z]+|.)|([{}^_])|(\s+|~)|([^\\{}^_\s~]+)')


def _tokens(body):
    out = []
    for m in _TOK.finditer(body):
        if m.group(1) is not None:
            out.append(('cmd', m.group(1)))
        elif m.group(2):
            out.append((m.group(2), m.group(2)))
        elif m.group(3):
            out.append(('sp', ' '))
        else:
            out.append(('txt', m.group(4)))
    return out


class _Math:
    """Recursive reading of a TeX token list into pieces ``[text, glue, attach]``: glue joins two alphanumeric
    neighbours (OCR spaces every glyph); attach joins a piece to its left neighbour (sub- and superscripts)."""

    def __init__(self, toks):
        self.t, self.k = toks, 0

    def peek(self):
        while self.k < len(self.t) and self.t[self.k][0] == 'sp':
            self.k += 1
        return self.t[self.k] if self.k < len(self.t) else None

    def group(self):
        """One argument: a braced group or the next single token, as a list of pieces."""
        tok = self.peek()
        if tok is None:
            return []
        if tok[0] == '{':
            self.k += 1
            return self.run(stop='}')
        return self.atom()

    def atom(self):
        kind, v = self.t[self.k]
        self.k += 1
        if kind == 'txt':
            return [[v, True, v.startswith("'")]]
        if kind == '{':
            return self.run(stop='}')
        if kind == '}':
            return []
        if kind in '^_':
            arg = self.group()
            text = _join(arg, sep='')
            if kind == '_':
                return [[text, True, True]] if text else []
            if text == '°':
                return [['°', False, True]]
            return [['^' + _wrap(arg, sep=''), False, True]] if text else []
        if v in GREEK:
            return [[GREEK[v], True, False]]
        if v == 'sqrt':
            arg = self.group()
            return [['√' + _wrap(arg), False, False]]
        if v in SIGNS:
            return [[SIGNS[v], False, False]]
        if v == 'frac':
            a, b = self.group(), self.group()
            return [[_wrap(a) + '/' + _wrap(b), False, False]]
        if v in FORMAT_ARG:
            text = _join(self.group(), sep='')
            word = v not in ('text', 'textrm', 'textit', 'textbf', 'operatorname')
            return [[text, word, False]] if text else []
        if v in FORMAT_DROP:
            if v in ('left', 'right') and self.peek() == ('txt', '.'):
                self.k += 1
            return []
        return [[v, False, False]]  # any other command: its name, never deleted

    def run(self, stop=None):
        out = []
        while self.k < len(self.t):
            if self.t[self.k][0] == 'sp':
                self.k += 1
                continue
            if stop and self.t[self.k][0] == stop:
                self.k += 1
                break
            out.extend(self.atom())
        return out


def _join(pieces, sep=' ') -> str:
    out = []
    for text, glue, attach in pieces:
        if out and (attach or sep == '' or glue and out[-1][1] and text[:1].isalnum() and out[-1][0][-1:].isalnum()):
            out[-1] = [out[-1][0] + text, glue and out[-1][1]]
        else:
            out.append([text, glue])
    return sep.join(t for t, _g in out)


_ONE = re.compile(r"^[^\W_]+(?:[.'][^\W_]*)*$")


def _wrap(pieces, sep=' ') -> str:
    """One token (a single alphanumeric piece, a decimal or a primed symbol) as it is; anything longer in brackets."""
    text = _join(pieces, sep)
    return text if len(pieces) == 1 and _ONE.match(text) else f'({text})'


def _plain(m) -> str:
    body = m.group(1)
    if not any(c in body for c in '\\{}^_\''):
        return m.group(0)
    return _join(_Math(_tokens(_PRIME.sub("'", body))).run())


def show(text) -> str:
    """Display text: whitespace collapsed; a closed $...$ span holding TeX (backslash, brace, ^, _ or a prime) as
    plain text, a TeX prime kept as an apostrophe; anything else, dollar amounts included, left as written."""
    return ' '.join(_TEX.sub(_plain, norm(text)).split())


_ROW = re.compile(r'\\\\(?![A-Za-z])')
_ARRAY = re.compile(r'\\begin\s*\{\s*array\s*\}\s*\{[^{}]*\}|\\(?:begin|end)\s*\{[^{}]*\}')
_SPACE = re.compile(r'~|\\ |\\q?quad(?![A-Za-z])|(?<!\\)&')
_ALIAS = {'gets': 'leftarrow', 'textnormal': 'text'}  # here only: other rows' frozen texts read SIGNS through show
_GAP = '\ue000'  # a written space, kept through the math reading (OCR spaces every glyph, so plain ones mean nothing)


def _equation(body) -> str:
    """A display formula through ``show``'s math reading, one line per row; only layout commands are left out."""
    body, rows = re.sub(r'\\(gets|textnormal)(?![A-Za-z])', lambda m: '\\' + _ALIAS[m[1]], body), []
    for row in _ROW.split(_ARRAY.sub(' ', body)):
        text = _join(_Math(_tokens(_PRIME.sub("'", _SPACE.sub(_GAP, row)))).run())
        rows.append(' '.join(text.replace(_GAP, ' ').split()))
    return '\n'.join(r for r in rows if r)


def _paper_block(index, raw) -> dict:
    """One source paragraph as the paper shows it: plain text, or one of the quiet looks."""
    text, lines = show(raw), raw.strip().split('\n')
    if len(text) > 4 and text.startswith('$$') and text.endswith('$$'):
        return {'index': index, 'look': 'equation', 'text': _equation(raw.strip()[2:-2]) or text}
    if text == '[image]':
        return {'index': index, 'look': 'image', 'text': '[image] (not shown: the converted text has no image)'}
    if len(lines) > 1 and all(x.lstrip().startswith('|') for x in lines):
        return {'index': index, 'look': 'table', 'text': '\n'.join(show(x) for x in lines)}
    look = ('caption' if re.match(r'(?:Figure|Table):? ', text) else 'note' if _FOOTNOTE.match(text) else 'text')
    return {'index': index, 'look': look, 'text': text}


def source_blocks(markdown, paras) -> list[dict]:
    """The whole report in reading order: every heading, sections without a paragraph included, and every source
    paragraph with its index. Refuses when a line of the source is in neither: nothing is dropped silently."""
    heads = {}
    for _ in _sections(markdown, {}, outline=heads):
        pass
    held = {x.strip() for p in paras for x in p[3].split('\n')}
    lost = [x for x in markdown.splitlines() if x.strip() and x.strip() not in held
            and not re.match(r'\s*(?:#{1,6}(?:\s|$)|=+\s*$|-+\s*$)', x)
            and x.strip() not in {h for _level, h in heads.values()}]
    if lost:
        raise Refusal(f'refused: {len(lost)} lines of the source are in no paragraph or heading; the page would drop them')
    out, todo = [], sorted(heads)
    for n, (_type, _head, section, raw) in enumerate(paras):
        while todo and todo[0] <= section:
            level, text = heads[todo.pop(0)]
            out.append({'heading': level, 'text': show(text)})
        out.append(_paper_block(n, raw))
    return out + [{'heading': heads[k][0], 'text': show(heads[k][1])} for k in todo]


def _span(text, sentence):
    k = text.find(show(sentence))
    return [k, k + len(show(sentence))] if k >= 0 else None


def zones_part(doc_id, section_keys, lines, paras) -> list[dict]:
    """Zoned paragraphs of the report's sections in reading order with greyed non-frame paragraphs between them.
    Refuses when a section's paragraphs cannot be recovered (sizes or counts differ from the hand-off)."""
    member = defaultdict(lambda: {'paragraphs': [], 'size': {}, 'index': None})
    for r in read_membership(INPUTS['membership_zones'][0]):
        if r['doc_id'] == doc_id and r['section_key'] in section_keys.values():
            m = member[r['section_key']]
            m['index'] = r.get('source_section_index')
            if r['paragraph'] not in m['size']:
                m['paragraphs'].append(r['paragraph'])
                m['size'][r['paragraph']] = int(r['paragraph_size_frame'])
    flags = eligible_flags(paras)
    out = []
    for hashed, line in sorted(lines.items(), key=lambda kv: member[section_keys[kv[0]]]['index'] or 0):
        m = member[section_keys[hashed]]
        if [m['size'][p] for p in m['paragraphs']] != line['paragraph_sizes'] or m['paragraphs'] != sorted(m['paragraphs']):
            raise Refusal('a section\'s paragraphs differ from the hand-off')
        za, zb = line[READERS['A']]['zones'], line[READERS['B']]['zones']
        if len(za) != len(m['paragraphs']) or len(zb) != len(m['paragraphs']):
            raise Refusal('zones and paragraphs differ in number')
        lo, hi = m['paragraphs'][0], m['paragraphs'][-1]
        heading, blocks, zi = None, [], {p: k for k, p in enumerate(m['paragraphs'])}
        for pi, (_, head, index, text) in enumerate(paras):
            if index != m['index']:
                continue
            heading = head if heading is None else heading
            if pi in zi:
                k = zi[pi]
                blocks.append({'kind': 'zoned', 'index': pi, 'text': show(text), 'a': za[k], 'b': zb[k], 'eligible': flags[pi],
                               'words': words(show(text))})
            elif lo < pi < hi:
                blocks.append({'kind': 'gap', 'index': pi, 'text': show(text)})
        if sum(b['kind'] == 'zoned' for b in blocks) != len(m['paragraphs']):
            raise Refusal('zoned paragraphs not found in the source')
        out.append({'heading': show(heading or ''), 'blocks': blocks})
    return out


def load_report(frozen) -> dict:
    """The one report: zones part, population paragraphs with text, centred vectors and sections."""
    _check_inputs()
    doc_id = frozen['report']['doc_id']
    keys = json.loads(INPUTS['keys'][0].read_text(encoding='utf-8'))
    lines = {r['section_key']: r for r in ec.read_jsonl(INPUTS['sequences'][0])
             if r.get('doc_key') == frozen['report']['doc_key']}
    section_keys = {h: keys[h][1] for h in lines}
    paras = _source_paragraphs(doc_id)
    flags = eligible_flags(paras)
    first, rows = _doc_rows(INPUTS['frame'][0], doc_id)
    zones = zones_part(doc_id, section_keys, lines, paras)
    pop = {}
    for r in read_membership(INPUTS['membership'][0]):
        if r['doc_id'] == doc_id and r['paragraph_size_frame'] >= MIN_SIZE:
            pop[r['sentence_id']] = (r['section_key'], r['paragraph'])
    X = np.load(INPUTS['vectors'][0], mmap_mode='r')
    dX = np.asarray(X[first:first + len(rows)], dtype=np.float64)
    mean = dX.mean(axis=0)
    groups = defaultdict(list)
    for k, r in enumerate(rows):
        if r['sentence_id'] in pop:
            groups[pop[r['sentence_id']]].append(k)
    gkeys, left = population(groups, flags)
    population_sentences = sum(len(v) for v in groups.values())
    out_paras, vecs = [], []
    for g in gkeys:
        text = show(paras[g[1]][3])
        sents = [rows[k]['text'] for k in groups[g]]
        out_paras.append({'index': g[1], 'text': text, 'sentences': [show(s) for s in sents],
                          'spans': [_span(text, s) for s in sents]})
        vecs.append(dX[groups[g]] - mean)
    source = source_blocks(_source_markdown(doc_id), paras)
    return {'zones': zones, 'source': source, 'paragraphs': out_paras, 'vectors': vecs, 'sections': [g[0] for g in gkeys],
            'left_out_sentences': left, 'population_sentences': population_sentences}


def _converted():
    if not CONVERTED.is_dir():
        raise Refusal(f'converted sources missing: {CONVERTED}')


def code_commit() -> dict:
    """The commit of this module's checkout and whether it has uncommitted changes."""
    here = str(Path(__file__).resolve().parent)
    try:
        head = subprocess.run(['git', '-C', here, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
        st = subprocess.run(['git', '-C', here, 'status', '--porcelain'], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'dirty': True}
    return {'commit': head.stdout.strip(), 'dirty': bool(st.stdout.strip())}


# --- commands -----------------------------------------------------------------------------------------------------

def write_freeze(out, record) -> Path:
    out = Path(out)
    _root(out, 'output directory')
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'freeze.json'
    if path.exists():
        raise Refusal('refused: freeze.json exists; the freeze is made once')
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return path


def freeze(out, skip=0) -> dict:
    """Choose the report by rule (counts only, before any text is read by anyone), write freeze.json.
    ``skip``: D-047 rule 7's one fallback, the next document by the same rule (recorded)."""
    shas = _check_inputs()
    _converted()
    order = choose_report(ec.read_jsonl(INPUTS['sequences'][0]))
    keys = json.loads(INPUTS['keys'][0].read_text(encoding='utf-8'))
    by_doc = defaultdict(list)
    for h, (doc_id, _sk) in keys.items():
        by_doc[hashlib.sha256(doc_id.encode('utf-8')).hexdigest()].append(doc_id)
    passed, showable_ = [], []
    for cand in order:
        ids = set(by_doc.get(cand['doc_key'], ()))
        if len(ids) != 1:
            passed.append({**cand, 'reason': 'no document id in the key map'})
            continue
        doc_id = ids.pop()
        lines = {r['section_key']: r for r in ec.read_jsonl(INPUTS['sequences'][0])
                 if r.get('doc_key') == cand['doc_key']}
        try:
            zones = zones_part(doc_id, {h: keys[h][1] for h in lines}, lines, _source_paragraphs(doc_id))
        except (Refusal, OSError, KeyError) as exc:
            passed.append({**cand, 'reason': type(exc).__name__ + ': ' + str(exc)})
            continue
        za = [z for r in lines.values() for z in r[READERS['A']]['zones']]
        zb = [z for r in lines.values() for z in r[READERS['B']]['zones']]
        showable_.append({**cand, 'doc_id': doc_id, 'agreed': sum(a == b for a, b in zip(za, zb)),
                          'differing': sum(a != b for a, b in zip(za, zb)),
                          'eligible': sum(b['kind'] == 'zoned' and b['eligible'] for z in zones for b in z['blocks'])})
    ranked = rank_eligible(showable_)
    if len(ranked) <= skip:
        raise Refusal('no candidate report can be shown')
    chosen = {**ranked[skip], 'rank': skip}
    skipped = [{k: c[k] for k in ('doc_key', 'zoned', 'eligible')} for c in ranked[:skip]]
    record = {'row': 'OP-01', 'decision': 'D-046 item 3', 'page': PAGE,
              'rule': 'D-047 rule 3: two-section documents of sequences.jsonl; most eligible zoned paragraphs; ties to '
                      'the smallest doc_key',
              'decision_d047': 'D-047 rules 1 to 7', 'thresholds': THRESHOLDS,
              'candidates': [{k: c[k] for k in ('doc_key', 'sections', 'zoned', 'eligible')} for c in ranked],
              'passed_over': passed, 'skipped_by_fallback': skipped, 'report': chosen, 'readers': READERS,
              'seed': SEED, 'suggestions': SUGGESTIONS, 'controls': CONTROLS, 'min_size': MIN_SIZE,
              'arm': 'centred (document mean of all frame sentences removed)',
              'reading': 'PL-01 (b): home leave-one-out centroid against every other population paragraph of the section',
              'wording': {'intro': INTRO, 'top': TOP, 'reader_note': READER_NOTE, 'zone_question': ZONE_QUESTION,
                          'zone_choices': "reader A's zone, reader B's zone (one when agreed), neither of these, unsure",
                          'place_question': PLACE_QUESTION, 'place_choices': PLACE_CHOICES,
                          'free_question': FREE_QUESTION},
              'inputs_sha256': shas, 'code_sha256': ec.sha256(Path(__file__)), 'code': code_commit(),
              'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    write_freeze(out, record)
    return record


def build_checks(out, root, page) -> tuple[Path, dict]:
    """Every refusal before a build reads its inputs; returns (freeze path, code commit). Callers: build here and in
    review_moves."""
    _page_name(page)
    _root(root, 'review root')
    _root(out, 'output directory')
    path = out / 'freeze.json'
    if not path.exists():
        raise Refusal('refused: no freeze.json; freeze before the build')
    if (root / 'pages' / f'{page}.html').exists():
        raise Refusal(f'refused: page {page} exists; use a new page name or a fresh root')
    answers = root / 'answers.json'
    if answers.exists():
        saved = json.loads(answers.read_text(encoding='utf-8'))
        if isinstance(saved, dict) and page in saved:
            raise Refusal(f'saved answers already exist for page {page}')
    code = code_commit()
    if code['dirty']:
        raise Refusal('refused: the checkout of this module has uncommitted changes; build at a clean commit')
    return path, code


def build(out, root, page=PAGE, report=None) -> dict:
    """Build and register one private page; the key goes to OUT/key-<page>-<page_sha256[:12]>.json first."""
    out, root = Path(out), Path(root).resolve()
    path, code = build_checks(out, root, page)
    frozen = json.loads(path.read_text(encoding='utf-8'))
    chosen = (frozen.get('report') or {}).get('doc_key')
    if chosen is not None:  # the top screen says the report is another than the first build's (repair A108-3)
        if not FIRST_FREEZE.exists():
            raise Refusal(f'refused: the first build\'s freeze is missing: {FIRST_FREEZE}')
        if json.loads(FIRST_FREEZE.read_text(encoding='utf-8'))['report']['doc_key'] == chosen:
            raise Refusal('refused: the frozen report is the one the first build used')
    if report is None:
        _converted()
        report = load_report(frozen)
    sugg, ctrl, seed = choose_items(report, frozen.get('suggestions', SUGGESTIONS),
                                    frozen.get('controls', CONTROLS), frozen.get('seed', SEED))
    arranged = arrange(sugg, ctrl, seed)
    data = page_data(report, arranged, frozen)
    html, page_sha, template_sha = render_doc_review(page, data['view'], TEMPLATE.read_bytes())
    shown_words, with_repeats = check_budget(data)
    scored = score_report(report['vectors'], report['sections'])
    key = {'page': page, 'page_sha256': page_sha, 'freeze_sha256': ec.sha256(path), 'code': code,
           'items': {f'p{n + 1:02d}': {'kind': kind, 'strength': e['strength'], 'h': e['h'], 'i': e['i'], 'x': e['x']}
                     for n, (kind, e) in enumerate(arranged)},
           'zones': data['_zkey'], 'template_sha256': template_sha, 'choices': data['choices']}
    (out / f'key-{page}-{page_sha[:12]}.json').write_text(json.dumps(key, indent=1, ensure_ascii=False),
                                                                    encoding='utf-8')
    try:
        _register(root, {page: (TITLE, html)})
    except ValueError:
        raise Refusal('review root: invalid registry or page exceeds 4 MiB') from None
    zoned = data['_zkey']
    return {'sections': len(report['zones']), 'zoned': len(zoned), 'agreed': sum(v['agreed'] for v in zoned.values()),
            'differing': sum(not v['agreed'] for v in zoned.values()),
            'paper_paragraphs': sum('index' in b for b in report['source']),
            'paper_headings': sum('heading' in b for b in report['source']),
            'paper_words': sum(words(b['text']) for b in report['source'] if 'index' in b),
            'population_paragraphs': len(report['paragraphs']), 'population_sentences': len(scored),
            'scored_with_rivals': sum(bool(s['others']) for s in scored),
            'suggestions_found': len(find_suggestions(scored)), 'suggestions_shown': len(sugg),
            'controls_shown': len(ctrl), 'items': len(arranged),
            'spans_missing': sum(i['home']['span'] is None for i in data['placement']),
            'zoned_eligible': sum(b['kind'] == 'zoned' and b['eligible'] for s in report['zones'] for b in s['blocks']),
            'zoned_all': sum(b['kind'] == 'zoned' for s in report['zones'] for b in s['blocks']),
            'left_out_sentences': report.get('left_out_sentences', 0),
            'population_sentences_before_filter': report.get('population_sentences'),
            'repeated_home_paragraphs': sum(c > 1 for c in (lambda hs: [hs.count(h) for h in set(hs)])(
                [e['h'] for _k, e in arranged])),
            'displayed_words': shown_words, 'displayed_words_with_repeats': with_repeats, 'marks': len(zoned) + len(arranged), 'code_commit': code['commit'],
            'page_bytes': len(html.encode()), 'page_sha256': page_sha}


def saved_answer(out, answers, page) -> tuple[dict, dict, bool]:
    """(key of the build the answer was saved for, the page's saved answer or {}, whether it is the template's).
    Callers: summary here and in review_moves."""
    _page_name(page)
    keys = [json.loads(k.read_text(encoding='utf-8')) for k in sorted(Path(out).glob(f'key-{page}-*.json'))]
    saved = json.loads(Path(answers).read_text(encoding='utf-8')) if Path(answers).exists() else {}
    answer = (saved.get(page) if isinstance(saved, dict) else None) or {}
    if not isinstance(answer, dict):
        raise Refusal('answers: not in the expected shape')
    template_answer = 'doc_id' in answer or answer.get('schema') == 'doc-review-answers/1'
    if answer:
        sha = answer.get('page_sha256')
        if template_answer:
            doc = re.fullmatch(re.escape(page) + r':([0-9a-f]{64})', str(answer.get('doc_id', '')))
            if not doc or sha is not None and doc[1] != sha:
                raise Refusal('answers: saved for a different build of the page')
            sha = doc[1]
        match = [k for k in keys if k['page_sha256'] == sha]
        if not match:
            raise Refusal('answers: saved for a different build of the page')
    elif len(keys) == 1:
        match = keys
    else:
        raise Refusal('answers: none saved, and the key to use is not single')
    return match[0], answer, template_answer


def template_entries(answer, choices) -> dict:
    """``{item: (chosen value or None, note as saved)}`` of a template answer; refuses an item or option not in
    ``choices`` (``{item: {label: value}}``). Callers: summary here and in review_moves."""
    if answer.get('schema') != 'doc-review-answers/1' or not isinstance(answer.get('answers'), dict):
        raise Refusal('answers: not in the expected shape')
    out = {}
    for ident, entry in answer['answers'].items():
        if ident not in choices:
            raise Refusal('answers: unknown item')
        if not isinstance(entry, dict):
            raise Refusal('answers: malformed item')
        label = entry.get('choice')
        if label is not None and (not isinstance(label, str) or label not in choices[ident]):
            raise Refusal('answers: unknown option')
        out[ident] = (None if label is None else choices[ident][label], entry.get('note'))
    return out


def summary(out, answers, page=PAGE) -> dict:
    """Counts of marks by kind: zones by agreed/differing, placement by suggestion/control."""
    key, answer, template_answer = saved_answer(out, answers, page)
    marks, notes = answer.get('marks') or {}, answer.get('notes') or {}
    if not isinstance(marks, dict) or not isinstance(notes, dict):
        raise Refusal('answers: not in the expected shape')
    if template_answer:
        entries = template_entries(answer, {**key.get('choices', {}), 'useful': {}})
        marks = {i: value for i, (value, _note) in entries.items() if value is not None}
        notes = {'useful': entries['useful'][1]} if 'useful' in entries else {}
    zc = ('AB', 'A', 'B', 'neither', 'unsure', 'unanswered')
    pc = ('yes', 'no', 'unsure', 'unanswered')
    zones = {k: dict.fromkeys(zc, 0) for k in ('agreed', 'differing')}
    place = {k: dict.fromkeys(pc, 0) for k in ('suggestion', 'control')}
    for i, v in key['zones'].items():
        m = marks.get(i, 'unanswered')
        if m not in zc or (m == 'AB') != v['agreed'] and m in ('AB', 'A', 'B'):
            raise Refusal('answers: unknown zone choice')
        zones['agreed' if v['agreed'] else 'differing'][m] += 1
    for i, v in key['items'].items():
        m = marks.get(i, 'unanswered')
        if m not in pc:
            raise Refusal('answers: unknown placement choice')
        place[v['kind']][m] += 1
    if any(i not in key['zones'] and i not in key['items'] for i in marks):
        raise Refusal('answers: unknown item')
    return {'zones': zones, 'placement': place,
            'free_text_written': bool(isinstance(notes.get('useful'), str) and notes['useful'].strip())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--out', required=True)
    f.add_argument('--skip', type=int, default=0, help='D-047 rule 7 fallback: pass over this many ranked candidates')
    b = sub.add_parser('build')
    b.add_argument('--out', required=True)
    b.add_argument('--root', required=True)
    b.add_argument('--page', default=PAGE)
    s = sub.add_parser('summary')
    s.add_argument('--out', required=True)
    s.add_argument('--answers', required=True)
    s.add_argument('--page', default=PAGE)
    a = p.parse_args(argv)
    try:
        if a.cmd == 'freeze':
            got = freeze(a.out, a.skip)
            r = got['report']
            print(json.dumps({'frozen_at': got['frozen_at'], 'rank': r['rank'], 'sections': r['sections'],
                              'zoned': r['zoned'], 'eligible': r['eligible'], 'code': got['code'], 'agreed': r['agreed'], 'differing': r['differing'],
                              'candidates': len(got['candidates']), 'passed_over': len(got['passed_over'])}))
        elif a.cmd == 'build':
            print(json.dumps(build(a.out, a.root, a.page)))
        else:
            print(json.dumps(summary(a.out, a.answers, a.page)))
    except Refusal as exc:
        p.exit(2, f'placement refused: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
