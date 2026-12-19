"""A draft of what MV-43's page builder reads, made from MV-42's stored result (D-107 item 2, D-092 step 6).

Made ahead of both rows' ends and tried on invented data only; it freezes nothing. One command, run by the planner once
MV-42 is read and audited (unwired until then)::

    python -m service.scheme_inputs --out OUT --sections N --examples N --longest-words N --seed N

OUT must be private (outside git or gitignored). Two files are written there, once, and only counts are printed:

- ``draft.json``, in the form of ``service.review_scheme``. The planner reviews it and stores it as ``freeze.json``.
- ``beside.json``, for the planner alone: what stands beside each candidate and decides nothing, the candidates that
  MV-42 dropped, with the reason, and those for which the sections drawn hold no example.

On the page go the roles left under role readings (2) and (3) and the marks of mark reading (3). Readings (1) and (4) of
the roles write no draft: the row sends those to the planner first. A revised candidate has its revised wording, which
``results.json`` does not hold; a merged role stands once, under its partner's name with both definitions and tests.

An example is a sentence that both readers gave the candidate in the wording that stands (for a merged role, either of
its two): a revised one, or one merged with a revised one, has examples from set 2 only. Sections are taken whole, at
most N and no more than the examples need, one by one: the one that shows most candidates still without an example, then
the one that gives most examples still wanted, then one of a document already taken, then by a seeded order. Never one
of a document of MV-33's sections, one over the longest, or one in which a sentence is not found in its paragraph. The
text of both sets is held in memory, as in MV-42 (at most 2,502 sentences).

MV-124 (D-121) makes the same input from public text, for the scheme MV-122 trains; ``PUBLIC_RULE`` is its rule::

    python -m service.scheme_inputs --public [--count-only] --out OUT --sections N --examples N --longest-words N \\
        --seed N

It reads the public pool of OOD-01 (``PUBLIC``, D-116) and nothing else, each file resolved, inside the pool and with
its pinned hash (I9), and the scheme's wording from two pinned tracked files. It writes ``freeze.json`` once, in the
builder's form with the record of the freeze under ``frozen``, and prints counts only; ``--count-only`` writes nothing.
``AMENDMENT_2`` (the planner's, after the first build's audit) adds to the rule: a section with a gap where the
conversion dropped something is passed over, only a whole sentence is an example, and each section names its source.
``AMENDMENT_3`` (the planner's, before the second build's audit) adds: an example starts with an uppercase letter or an
opening quote, and does not stand directly after a sentence cut at an abbreviation.

The short page (D-130: at most 15 minutes for reading and answering) is made from the same pool::

    python -m service.scheme_inputs --public --short [--count-only] --out OUT --seed N

``SHORT_RULE`` says how its sections are chosen: an exact search over every set of whole arXiv sections of different
documents, bounded by the words of a step (``SHORT_STEPS``); the next step is taken only if the page would take longer
than the builder allows. ``PLAIN`` holds the one plain sentence that stands for each label on that page.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from experiments import candidate_test as ct
from experiments import d112_v3_scheme
from service import review_placement as rp, review_scheme
from service.review_calibration import Refusal, _root
from service.review_moves import section_words, sentence_spans

DRAFT, BESIDE = 'draft.json', 'beside.json'
QUESTIONS = {'role': 'Is “{name}” one thing that a sentence can do for the reader, is it worth having, and does the '
                     'name say it?',
             'mark': 'Is “{name}” one thing that can be true of a sentence, is it worth marking, and does the name '
                     'say it?'}


def _hidden(work) -> list:
    """The documents of MV-33's sections, as its freeze lists them."""
    return sorted({key[0] for key, _, _ in work.src.person})


def _joined(rows) -> dict:
    """Name, definition and test of a candidate; of a merged role both wordings side by side, the partner's first."""
    first, *others = rows
    stop = lambda text: text if text[-1] in '.?!' else text + '.'
    return dict(name=first['name'],
                definition=' '.join([first['definition'] if not others else stop(first['definition']),
                                     *(f"Joined with {x['name']}: {x['definition']}" for x in others)]),
                test=' '.join([first['test'], *(f"Or, for {x['name']}: {x['test']}" for x in others)]))


def _given(work, sets, kind, numbers, revised) -> list:
    """(section, place in it) of every sentence that both readers gave the candidate in the wording that stands."""
    out = []
    for n, its in sets.items():
        if n == 1 and revised:
            continue
        said = its.marks.get(numbers[0]) if kind == 'mark' else its.roles if set(numbers) <= set(its.asked) else None
        yes = ('yes',) if kind == 'mark' else numbers
        if said:
            out += [row for row, *pair in zip(ct.rows_of(work.src.sets[n]), *(said[r] for r in ct.READERS), strict=True)
                    if all(x in yes for x in pair)]
    return out


def choose(given, documents, sections, examples, seed, groups=None) -> tuple[list, dict]:
    """The sections taken, and {name: its examples}. ``given``: {name: its sentences in the sections that may be
    shown}; ``documents``: section -> document. ``groups`` (section -> its group; the public freeze gives it): the
    first section of each group is taken before any other, in the groups' sorted order, so every group is drawn."""
    first = sorted(set(groups.values())) if groups else []
    if len(first) > sections:
        raise Refusal(f'refused: {sections} sections cannot draw from each group of {len(first)}')
    rng = np.random.default_rng(seed)
    keys = sorted({key for places in given.values() for key, _ in places})
    rest, taken = [keys[k] for k in rng.permutation(len(keys))], []
    have = Counter((name, key) for name, places in given.items() for key, _ in places)
    shown = Counter()

    def worth(key):
        wanted = [(name, min(examples - shown[name], have[name, key])) for name in given]
        return (sum(n > 0 and not shown[name] for name, n in wanted), sum(n for _, n in wanted),
                documents[key] in {documents[k] for k in taken})
    while rest and len(taken) < sections:
        among = [key for key in rest if groups[key] == first[0]] if first else rest
        best = max(among, key=worth) if among else None
        if first and (best is None or not worth(best)[1]):
            raise Refusal(f'refused: no section of the group {first[0]} gives an example')
        first = first[1:]
        if not worth(best)[1]:
            break
        for name in given:
            shown[name] = min(examples, shown[name] + have[name, best])
        rest.remove(best)
        taken.append(best)
    picked = {}
    for name, places in given.items():
        its = sorted(x for x in places if x[0] in taken)
        picked[name] = {its[k] for k in rng.permutation(len(its))[:examples]}
    return sorted(taken), picked


def _section(view, key, carried) -> dict:
    """A whole section in the page builder's form; ``carried``: place in the section -> the role and marks there."""
    paragraphs, at = [], 0
    for p in view['paragraphs']:
        paragraphs.append(dict(text=p['text'], sentences=[
            dict(text=text, **carried.get(at + k, {})) for k, text in enumerate(p['frame'])]))
        at += len(p['frame'])
    return dict(document=key[0], heading=view['heading'] or '(no heading)', paragraphs=paragraphs)


def _fmt(value, *, pct=False) -> str:
    if not isinstance(value, (int, float)):
        return 'n/a'
    return f'{value:.1%}' if pct else f'{value:.3f}'


def _beside(rows, merge, person) -> dict:
    """What is named beside a candidate and decides nothing. ``rows``: its rows in the result, the first its own."""
    first = rows[0]
    figures = merge['figures'] if merge else first['figures'][f"set {first['decided_on_set']}"]
    return dict(near_the_line=figures['near_the_line'],
                decided_on_set_2=(merge['set'] if merge else first['decided_on_set']) == 2,
                only_d_in_mv41=[x['name'] for x in rows if x.get('only_d_in_mv41')],
                person=person.get(first['number'], ct.UNCHECKED) if first['kind'] == 'role' else ct.UNCHECKED,
                kappa=figures['kappa'], mean_share=figures['mean_share'])


def _candidate_fields(rows, merge, beside) -> dict:
    first = rows[0]
    outcome = 'merged' if merge else first['outcome']
    fields = {'MV-42': f'{outcome}; κ = {_fmt(beside["kappa"])}, share = {_fmt(beside["mean_share"], pct=True)}',
              'Decided on': 'set 2' if beside['decided_on_set_2'] else 'set 1'}
    if beside['near_the_line']:
        fields['Near the line'] = ', '.join(beside['near_the_line'])
    if not merge and first['decided_on_set'] == 1 and 'set 2' in first['figures']:
        s2 = first['figures']['set 2']
        fields['Set-2 check'] = f'κ = {_fmt(s2["kappa"])}, share = {_fmt(s2["mean_share"], pct=True)}'
    if beside['only_d_in_mv41']:
        fields['Only D in MV-41'] = ', '.join(beside['only_d_in_mv41'])
    if first['kind'] == 'role':
        fields['Person check'] = beside['person']
    return fields


def _dropped_fields(row, beside, failed_merges) -> dict:
    fields = {'Decided on': 'set 2' if beside['decided_on_set_2'] else 'set 1',
              'Figures': f'κ = {_fmt(beside["kappa"])}, share = {_fmt(beside["mean_share"], pct=True)}'}
    if beside['near_the_line']:
        fields['Near the line'] = ', '.join(beside['near_the_line'])
    if row['kind'] == 'role' and row['number'] in failed_merges:
        notes = []
        for m in failed_merges[row['number']]:
            others = [name for num, name in zip(m['roles'], m['names']) if num != row['number']]
            notes.append(f'with {", ".join(others)}: κ = {_fmt(m["figures"]["kappa"])}, '
                         f'share = {_fmt(m["figures"]["mean_share"], pct=True)} (failed)')
        fields['Merge tested'] = '; '.join(notes)
    if beside['only_d_in_mv41']:
        fields['Only D in MV-41'] = ', '.join(beside['only_d_in_mv41'])
    return fields


def _draft(work, result, sections, examples, longest_words, seed) -> tuple[dict, dict]:
    if result['roles']['number'] not in (2, 3):
        raise Refusal(f"refused: role reading ({result['roles']['number']}) goes to the planner first; no draft")
    one, two, stands, got = work.settled()
    rows = {(x['kind'], x['number']): x for x in result['candidates']}
    settled = {(kind, n): x['outcome'] for kind in ct.LIMITS for n, x in got[f'{kind}s'].items()}
    if {key: x['outcome'] for key, x in rows.items()} != settled or result['roles']['number'] != got['reading']:
        raise Refusal('refused: results.json is not what the stored labels come to')
    new = {(x['kind'], x['number']): x['new'] for x in work.revisions()['stand']} if stands else {}
    wording = lambda key: work.row(key) | new.get(key, {})
    merges = {m['into']: dict(m, set=got['role_set']) for m in result['roles']['merges'] if m['passes']}
    failed_merges = {}
    for m in result['roles']['merges']:
        if not m['passes']:
            for num in m['roles']:
                failed_merges.setdefault(num, []).append(m)
    person = {x['number']: x['state'] for x in (work.held('person.json') or {}).get('roles', [])}

    page = [('role', [i, *(k for k in merges.get(i, dict(roles=[]))['roles'] if k != i)]) for i in got['left']]
    page += [('mark', [j]) for j, x in got['marks'].items() if x['number'] == 3]
    hidden, views = _hidden(work), work.src.views
    fits = {key for key, _ in {row for its in work.src.sets.values() for row in ct.rows_of(its)}
            if key[0] not in hidden and section_words(views[key]) <= longest_words
            and all(sentence_spans(p) is not None for p in views[key]['paragraphs'])}
    if not fits:
        raise Refusal('refused: no section may be shown')
    sets = {1: one} | ({2: two} if two else {})
    given = {(kind, *its): _given(work, sets, kind, its, any((kind, n) in stands for n in its)) for kind, its in page}
    taken, picked = choose({c: [x for x in its if x[0] in fits] for c, its in given.items()},
                           {key: key[0] for key in fits}, sections, examples, seed)

    carried = {key: {} for key in taken}
    candidates, listed, without = [], [], []
    for c, places in given.items():
        kind, *numbers = c
        its = dict(kind=kind) | _joined([wording((kind, n)) for n in numbers])
        c_rows = [rows[kind, n] for n in numbers]
        merge = merges.get(numbers[0]) if kind == 'role' else None
        beside = _beside(c_rows, merge, person)
        if len(numbers) > 1:
            beside['joined_from'] = [rows[kind, n]['name'] for n in numbers]
        beside |= dict(examples=len(picked[c]), both_readers_gave=len(places))
        if not picked[c]:
            without.append(its | beside)
            continue
        candidates.append(its | dict(question=QUESTIONS[kind].format(name=its['name']),
                                     fields=_candidate_fields(c_rows, merge, beside)))
        listed.append(dict(kind=kind, name=its['name']) | beside)
        for key, i in picked[c]:
            at = carried[key].setdefault(i, {})
            if kind == 'role':
                at['role'] = its['name']
            else:
                at.setdefault('marks', []).append(its['name'])
    dropped, dropped_draft = [], []
    for key, x in rows.items():
        if x['outcome'] != ct.OUTCOMES[3]:
            continue
        b = _beside([x], None, person)
        entry = dict(kind=key[0], **_joined([wording(key)]), reason=x['reason'])
        dropped.append(entry | b)
        dropped_draft.append(entry | dict(fields=_dropped_fields(x, b, failed_merges)))
    draft = dict(candidates=candidates, not_shown=hidden,
                 sections=[_section(views[key], key, carried[key]) for key in taken])
    if dropped_draft:
        draft['dropped'] = dropped_draft
    return draft, dict(candidates=listed, dropped=dropped, without_example=without)


def draft(out, sections, examples, longest_words, seed, *, root=None, source=None, record_root=None) -> dict:
    """Write both files to OUT and return counts. The last three are MV-42's own places unless a test gives others."""
    out, source = Path(out), source or ct.OUT
    _root(out.resolve(), 'output directory')
    if any((out/name).exists() for name in (DRAFT, BESIDE)):
        raise Refusal('refused: a draft exists there; give a new folder')
    if min(sections, examples) < 1:
        raise Refusal('refused: at least one section and one example')
    if not (source/'results.json').is_file():
        raise Refusal('refused: MV-42 has no results.json yet')
    if not (ct.MV33/'freeze.json').is_file():
        raise Refusal("refused: the list of MV-33's sections is missing, so nothing can be kept away")
    plan, digest = ct._confirmed(root or ct.ROOT, source, record_root or ct.preregistration.DEFAULT_ROOT)
    work = ct._Work(source, plan, digest)
    arguments = dict(sections=sections, examples=examples, longest_words=longest_words, seed=seed)
    data, beside = _draft(work, work.held('results.json'), **arguments)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    ct.mt._publish(out/BESIDE, dict(row='MV-43, a draft', arguments=arguments,
                                    results_sha256=ct.mz.ec.sha256(source/'results.json')) | beside)
    ct.mt._publish(out/DRAFT, data)
    kinds, its = Counter(c['kind'] for c in data['candidates']), beside['candidates']
    return dict(candidates=len(its), roles=kinds['role'], marks=kinds['mark'], dropped=len(beside['dropped']),
                without_example=len(beside['without_example']),
                too_few_examples=sum(x['examples'] < examples for x in its), examples=sum(x['examples'] for x in its),
                sections=len(data['sections']), documents=len({s['document'] for s in data['sections']}),
                words=sum(section_words(s) for s in data['sections']))


# --- MV-124 (D-121): the same input from public text, for the scheme MV-122 trains --------------------------------

REPO = Path(__file__).resolve().parents[1]
PUBLIC = Path('/work/embed-write/output/public-ood-eval')  # D-116's pool; the only data the public freeze reads
PUBLIC_SHA = {  # as OOD-01's freeze.json and its tracked record give them
    'manifest.json': '8ba3d8df5679f3a59114bfca875e1e2a3c04f0bc579879ce0fadec8d2378ca61',
    'sections.jsonl': '9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc',
    'labels_A.jsonl': '9f03d5483097bb3dae5e7b006d9ea3cd493c84a9838067b0a9597d9710dc26cf',
    'labels_B.jsonl': '51f767ae8c46716be663e762181a10f901d5ff82fd2355bcc909b3d8a1634430',
    'mv84_predictions.npz': 'f45b51d4e080273565a622da879e2a3749e47047bb699dc964001804c0257927',
    'table_compat.jsonl': '8b317300a988faae3ff899abfc65a5682c52afbc800bedbd636728339b40a0f9'}
V3_FILE, ADVISORY_FILE = 'experiments/d112_v3_scheme.py', 'docs/discovery/d117-carbon-rubric-advisory-r313.md'
WORDING = {V3_FILE: 'e6c4453f85734c30d4fe565d7faaeb774a790ca68511bb2e66315c5910119019',
           ADVISORY_FILE: '8997bee68be97d4b6716c57b4299194d7117bb8aca86a7dd25373b89df08ad32'}
OLD_NAME, NEW_NAME, DROPPED_NAME, OUTSIDE = 'boosted', 'epistemic_certainty', 'scope_or_limitation', 'other'
FREEZE = 'freeze.json'
PUBLIC_RULE = (
    'Written before any text was looked at. SCHEME: the 8 roles and the 7 passing marks with name and definition as '
    f'build_v3_scheme() of {V3_FILE} gives them; {NEW_NAME}, the renamed {OLD_NAME} head, with the Operational '
    f'Definition and the One-Line Binary Test of section 1(b) of {ADVISORY_FILE}, its markdown marks taken out; '
    f'{DROPPED_NAME} as dropped. Both files have pinned hashes. TEST OF A CANDIDATE: the scheme\'s own boundary rule '
    'against its nearest neighbour, word for word. For a role the neighbour is the other role that one teacher gave '
    'most often where the other teacher gave this one, among the roles its boundary rules name (a tie: the rule '
    'listed first; no such sentence: the rule listed first). For a mark it is the first of its boundary rules against '
    f'one of the 7 passing marks, else the first against {OLD_NAME}, in which that name is replaced by {NEW_NAME}. '
    'EXAMPLE: a sentence of table_compat.jsonl that both teachers labelled, to which labels_A.jsonl, labels_B.jsonl '
    'and the stored MV-84 prediction give the same role (the prediction: the class with the highest mean probability '
    'over the stored checkpoints) or the same passing mark (both teachers yes; the prediction: mean probability of '
    f'yes at least 0.50, the threshold of OOD-01\'s verdicts). "{OUTSIDE}" is no role of the scheme. {NEW_NAME} has '
    f'no example: the stored labels under {OLD_NAME} follow the older wording, so it is shown by definition only, '
    'and its note holds only if it is the kept mark with the lowest kappa between the two teachers, else the freeze '
    f'refuses. {DROPPED_NAME} has no example. SECTIONS: whole sections of sections.jsonl that hold a labelled '
    'sentence, are not over the longest and in which every sentence is found in its paragraph. The first section '
    'taken is of the arXiv group and the second of the Gutenberg group; then, one by one, at most N and no more than '
    'the examples need: the section that shows most candidates still without an example, then the one that gives most '
    'examples still wanted, then one of a document already taken, then by a seeded order. Of the sentences of a '
    'candidate in the sections taken, a seeded draw keeps at most the examples asked for; too few are counted and '
    'never filled. A candidate left with none is shown by definition only, and counted. Sections stand in the order '
    'of sections.jsonl.')
AMENDMENT_2 = (
    'Planner Amendment 2 (supervised round 257), added to the rule above before the repair looked at any text. '
    'SECTION: a section is passed over if any of its sentences, as the page would show it, has whitespace before one '
    'of , . ; : ) or has ( before whitespace or before ). EXAMPLE, besides the rule above: the sentence, as the page '
    'would show it, has at least 8 words, does not start with a lowercase letter or with (, ends in . or ? or !, and '
    'does not end in one of the abbreviations Fig. Eq. Sec. Ref. Tab. e.g. i.e. cf. vs. al. (read on its last word: '
    'no letter stands directly before the abbreviation; upper and lower case alike). A sentence that is no example '
    'stays in the text of its section. SOURCE: each section carries, in the left margin beside its heading, the '
    'title, the address and the licence of its document as manifest.json gives them (abs_url where the entry has '
    'one, else url; the manifest names no authors) and the words "excerpt, converted; formulas dropped". PARAMETERS: '
    'by the amended rule of the record, unchanged, over the sections and examples that pass.')
AMENDMENT_3 = (
    'Planner Amendment 3 (supervised round 257), added to the two rules above before the third session counted or '
    'built anything. EXAMPLE, besides the rules above: the sentence, as the page would show it, starts with an '
    'uppercase letter or an opening quotation mark (D-047 item 1, "shown placement sentences must be whole"; the '
    'opening quotes are those of D-047\'s code in service/review_placement.py); and the sentence before it in the '
    'same section, if there is one, does not end in one of the abbreviations of Amendment 2, read as there (the '
    'sentence directly before it in the section\'s reading order, labelled or not, also where it ends the paragraph '
    'before; the first sentence of a section has none), so the second half of a cut sentence is no example. A '
    'sentence that is no example stays in the text of its section. Nothing else changes: the section rule, the '
    'rest of the example rule, the source of each section, the parameter rule.')
_GAP = re.compile(r'\s[,.;:)]|\((?:\s|\))')
_CUT = re.compile(r'(?<![^\W\d_])(?:fig|eq|sec|ref|tab|e\.g|i\.e|cf|vs|al)\.$', re.IGNORECASE)
SOURCE_NOTE = 'excerpt, converted; formulas dropped'
# Audit M3: what labels stand behind this mark in training, in the figures of MV-122's merged record
# (docs/discovery/d119-mv122-production-checkpoint-results-r313.md) and of its D-023 audit (PR #1645, finding M1).
CERTAINTY_NOTE = ('The trained tagger learned this mark under its older name, boosted, from labels made by two '
                  'language models: of its 6,037 training sentences 1,201 were read under a newer definition, and '
                  'only 5 of the 53 sentences that both models marked lie among those. No example is shown, because '
                  'no sentence on file was read under the wording shown here; of the eight marks kept this is the '
                  'one on which the two models agreed least.')
HOW_TO_ANSWER = ('click or tap a highlighted sentence, read the label and its definition in the margin beside it, '
                 'and choose one answer: {answers}; a note is optional')
NO_EXAMPLE_NOTE = ('No example is shown: in the sections drawn no sentence got this label from both models and the '
                   'tagger')
DROPPED_REASON = ('the two models kept disagreeing on this mark, in five runs and after two rewordings; the role '
                  'state_limitation_or_caveat stays in the scheme')
DROPPED_BY = 'the last revision of the scheme'
CAVEAT = 'LLM-built; no person has confirmed any label'
GROUPS = {'arxiv': 'arXiv:', 'gutenberg': 'Project Gutenberg '}


SHORT_STEPS, SHORT_EXAMPLES = ((1000, 1200), (0, 1000), (0, 800), (0, 600)), 2
SHORT_RULE = (
    'The short page (D-130; packet R313/A586), added to the rule and to Amendments 2 and 3 above and written before '
    'any count, grid or freeze of it. SECTIONS: whole sections of the arXiv group that the rule and Amendment 2 let '
    'through and that hold at least one sentence that may be an example by the rule and Amendments 2 and 3; a set '
    'takes at most one section of a document. Words are those of the sections\' paragraphs as the page shows them. '
    'STEPS: first the sets of 1,000 to 1,200 words in all; if there is none, the freeze refuses. CHOICE: the set that '
    'shows the most labels with at least one example; then the most labels with at least two; then the fewest words; '
    'then the seeded order (seed 124015): the sections, sorted by document and section, are permuted once by the '
    'seed, and of two equal sets the one wins that holds the earliest section in which they differ. SEARCH: '
    'exhaustive. Every set within the words is covered, document by document; of the sets that agree in their words '
    'and in which labels they show once and twice, only the one that wins the seeded order is carried on, which loses '
    'no better set, because what is added later counts the same for all of them. No greedy order is used. EXAMPLES: '
    'of the sentences of a label in the set the seeded draw keeps at most 2, as in the rule; a label without one is '
    'shown by its definition only; epistemic_certainty always is. TIME: the builder\'s estimate (every word that '
    'stands on the page without the click that opens the full wording, at 200 a minute, and 15 seconds for each of '
    'the 17 questions) may not be above 13 minutes. If it is, the next set is chosen by the same rule among the sets '
    'of at most 1,000 words, then 800, then 600, with no lower bound, and each step tried is recorded; above 13 '
    'minutes at 600 words the freeze refuses. Nothing is chosen or dropped by hand. Sections stand in the order of '
    'sections.jsonl.')
SHORT_QUESTION = 'Keep this label as it is?'
PLAIN = {  # one plain sentence for each label, beside the full wording it sums up (``public_wording``)
    'propose_or_recommend': 'Recommends an action, policy, design choice, setting, change in operation or direction '
                            'for future work.',
    'state_limitation_or_caveat': 'States a limit, caveat, weakness, failure or missing data of an analysis, system, '
                                  'method or claim, even if it mentions a cause or background.',
    'compare_or_contrast': 'Explicitly compares, contrasts or challenges two or more methods, groups, conditions, '
                           'baselines, views, or earlier claims or findings.',
    'define_or_classify': 'Formally defines a technical term, concept, variable or metric, or sorts items into named '
                          'classes, without claiming what causes what.',
    'describe_method_or_procedure': 'Describes how this study, or a cited one, collected data, sampled, filtered, '
                                    'modelled, set up instruments, applied criteria or ran tests; never general '
                                    'background.',
    'report_finding_or_observation': 'Reports what this study, or cited empirical work, measured, observed, '
                                     'inspected, recorded or estimated, including baseline facts and current '
                                     'measurements of its subject.',
    'explain_mechanism_or_cause': 'Explicitly explains why or how something happens by stating the cause or mechanism; '
                                  'never a bare finding, a definition or a limitation of the study.',
    'provide_background_or_context': 'Gives earlier literature, historical or regulatory setting, scene-setting '
                                     'outside this study, or document signposting; never the study\'s own findings '
                                     'or methods, mechanisms, or limitations.',
    'hedged': 'Softens a claim with an explicit word of uncertainty or possibility, such as “may”, “likely” or '
              '“suggests”.',
    'epistemic_certainty': 'Adds an explicit word of certainty, such as “undoubtedly” or “conclusively”, that '
                           'commits the author to a claim\'s truth more strongly than a plain statement.',
    'cites_source': 'Credits a claim, method, dataset or finding to an outside source: a citation, reference number, '
                    'named author or organisation, or named earlier study.',
    'quantified': 'States a real quantity, such as a measurement, count, percentage, statistic or parameter, but not '
                  'bare years, citation numbers or section, table and figure numbers.',
    'evaluative': 'Judges the value, quality, desirability, adequacy or importance of a method, result, problem or '
                  'thing, with words such as “effective”, “poor” or “critical”.',
    'comparative_or_contrastive': 'Explicitly compares or contrasts at least two named things, conditions, periods, '
                                  'groups or baselines, with words such as “higher than” or “whereas”.',
    'causal_or_explanatory': 'Explicitly states a cause and its effect, a mechanism, or a reason and its '
                             'consequence, with words such as “because” or “leads to”.',
    'signposting_or_metadiscourse': 'Refers explicitly to the document itself: its structure, sections, tables, '
                                    'figures, equations or line of argument, as in “we next examine”.',
    'scope_or_limitation': 'Sets an explicit limit or caveat on where a claim, model or analysis holds or what it '
                           'covers, as in “only applies to”.'}
# Audit finding m5 of the third build: "a newer definition" could be read as the wording shown. Figures as above.
SHORT_CERTAINTY_NOTE = (
    'The trained tagger did not learn this mark from the wording above. It learned it under an older name, boosted, '
    'from labels made by two language models with two earlier definitions: 4,836 of its 6,037 training sentences were '
    'read under the first and 1,201 under the second, and neither is the wording shown here. Only 5 of the 53 '
    'sentences that both models marked lie among the 1,201. No example is shown, because no sentence on file was '
    'read under the wording shown here; of the eight marks kept this is the one on which the two models agreed least')
SHORT_NO_EXAMPLE_NOTE = ('No example is shown: in this short text no whole sentence got this label from both models '
                         'and the tagger')
SHORT_DROPPED_REASON = 'two language models kept disagreeing on it'


def has_gap(text) -> bool:
    """Whether a sentence, as the page would show it, has whitespace before one of , . ; : ) or has ( before
    whitespace or before ): the trace of something the conversion dropped (Amendment 2, section rule). Caller:
    ``clean_section``."""
    return bool(_GAP.search(rp.show(text)))


def clean_section(section) -> bool:
    """Whether no sentence of the section has such a gap, the unlabelled ones included. Caller: the public freeze
    (``_public_sections``)."""
    return not any(has_gap(sentence) for p in section['paragraphs'] for sentence in p['frame'])


def whole_sentence(text) -> bool:
    """Whether a sentence, as the page would show it, may be an example (Amendment 2, example rule): at least 8
    words (D-047 rule 2), no lowercase letter or ( at its start, a . ? or ! at its end, and not cut at one of the
    ten abbreviations. Caller: ``public_freeze``."""
    shown = rp.show(text)
    return (rp.words(shown) >= rp.SENTENCE_MIN_WORDS and not (shown[0].islower() or shown[0] == '(')
            and shown[-1] in '.?!' and not _CUT.search(shown))


def cut_at_abbreviation(text) -> bool:
    """Whether a sentence, as the page would show it, ends in one of the ten abbreviations of Amendment 2, read on
    its last word: the mark of a sentence that the pool's splitter cut in two. Caller: ``may_be_example``."""
    return bool(_CUT.search(rp.show(text)))


def starts_whole(text) -> bool:
    """Whether a sentence, as the page would show it, starts with an uppercase letter or an opening quotation mark,
    by D-047's own code (Amendment 3, first half). Caller: ``may_be_example``."""
    return rp._opens(rp.show(text))


def may_be_example(frame, i) -> bool:
    """Whether sentence ``i`` of a section may be an example by Amendments 2 and 3; ``frame``: the section's
    sentences in reading order, across its paragraphs. It is whole, starts whole, and the sentence directly before
    it in the section, if there is one, is not cut at an abbreviation. Caller: ``public_freeze``."""
    return (whole_sentence(frame[i]) and starts_whole(frame[i])
            and not (i > 0 and cut_at_abbreviation(frame[i - 1])))


def _pool_file(root, name) -> Path:
    """The named file of the pool, resolved; refused if it is missing, lies outside the pool or is not the pinned
    one (I9)."""
    path = (root/name).resolve()
    if not path.is_relative_to(root):
        raise Refusal(f'refused: {name} resolves to a place outside the public pool')
    if not path.is_file():
        raise Refusal(f'refused: the public pool has no {name}')
    if hashlib.sha256(path.read_bytes()).hexdigest() != PUBLIC_SHA[name]:
        raise Refusal(f'refused: {name} is not the pinned file')
    return path


def _lines(path):
    """The rows of a JSON-lines file, one at a time."""
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _advisory(text, label) -> str:
    """The quoted line under a label of the locked rubric, its markdown marks taken out."""
    found = re.findall(rf'^- \*\*{re.escape(label)}:\*\*\n\s*> (.+)$', text, re.M)
    if len(found) != 1:
        raise Refusal(f'refused: the advisory holds {len(found)} lines for {label}, not one')
    return ' '.join(found[0].replace('`', '').replace('**', '').split())


def public_wording() -> dict:
    """{'roles', 'marks', 'dropped'}: kind, name, definition and boundary rules [(against, rule)] of the scheme that
    MV-122 trains, from the two pinned tracked files; the reworded mark also with its test, old name and source.
    Caller: ``public_freeze``."""
    for name, want in WORDING.items():
        if hashlib.sha256((REPO/name).read_bytes()).hexdigest() != want:
            raise Refusal(f'refused: {name} is not the pinned file')
    scheme = d112_v3_scheme.build_v3_scheme()
    entry = lambda kind, x: dict(kind=kind, name=x['name'], definition=x['definition'],
                                 boundaries=[(b['against'], b['rule']) for b in x['contrastive_boundaries']])
    marks = {x['name']: entry('mark', x) for x in scheme['marks']}
    if len(scheme['roles']) != 8 or len(marks) != 9 or not {OLD_NAME, DROPPED_NAME} <= set(marks):
        raise Refusal('refused: the scheme file does not hold 8 roles and the 9 marks expected')
    text = (REPO/ADVISORY_FILE).read_text(encoding='utf-8')
    locked = re.search(r'^#### Locked `epistemic_certainty` Rubric Specification.*?(?=^#### )', text, re.M | re.S)
    if not locked:
        raise Refusal('refused: the advisory has no locked rubric for the reworded mark')
    marks[OLD_NAME] |= dict(name=NEW_NAME, legacy_alias=OLD_NAME,
                            definition=_advisory(locked[0], 'Operational Definition'),
                            test=_advisory(locked[0], 'One-Line Binary Test'),
                            source=dict(file=ADVISORY_FILE, sha256=WORDING[ADVISORY_FILE], section='1(b)',
                                        legacy_alias=OLD_NAME))
    return dict(roles=[entry('role', x) for x in scheme['roles']],
                marks=[x for name, x in marks.items() if name != DROPPED_NAME], dropped=[marks[DROPPED_NAME]])


def nearest_role(role, confused) -> tuple[str, str]:
    """(neighbour, the role's rule against it). ``confused``: {other role: sentences where one teacher gave it and
    the other gave this role}. Caller: ``public_freeze``."""
    rules = [(against, rule) for against, rule in role['boundaries'] if against != OUTSIDE]
    if not rules:
        raise Refusal(f"refused: {role['name']} has no boundary rule against a role of the scheme")
    return max(rules, key=lambda pair: confused.get(pair[0], 0))  # the first of the highest


def nearest_mark(mark, passing) -> tuple[str, str]:
    """(neighbour, the mark's rule against it): its first rule against a passing mark, else its first against the
    reworded one, under the name that stands. Caller: ``public_freeze``."""
    for names in (passing, (OLD_NAME,)):
        for against, rule in mark['boundaries']:
            if against in names:
                return (against, rule) if against != OLD_NAME else (
                    NEW_NAME, re.sub(rf'(?<!\w){OLD_NAME}(?!\w)', NEW_NAME, rule))
    raise Refusal(f"refused: {mark['name']} has no boundary rule against a mark that stays")


def _kappa(a, b) -> float:
    """Cohen's kappa of two yes/no readings."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float(((a == b).mean() - chance) / (1 - chance)) if chance < 1 else 1.0


def _public_labels(files, roles, marks) -> dict:
    """From the pool's labels: ``given`` {candidate: [(section, place)]} of the sentences that are examples,
    ``confused`` {role: {other role: sentences the teachers split between the two}}, ``kappa`` {mark of the nine:
    kappa of the teachers}, ``sections`` that hold a labelled sentence, and counts of the sentences."""
    table = list(_lines(files['table_compat.jsonl']))
    with np.load(files['mv84_predictions.npz'], allow_pickle=False) as held:
        classes = (*roles, OUTSIDE)
        said = {'role': held['shared__role'].mean(axis=(0, 1)).argmax(axis=-1),
                **{m: held[f'shared__{m}'].mean(axis=(0, 1))[:, 1] >= 0.5 for m in marks}}
        if held['shared__role'].shape[-1] != len(classes) or any(len(x) != len(table) for x in said.values()):
            raise Refusal('refused: the stored prediction is not of the table\'s sentences and classes')
    teachers = {}
    for reader in 'AB':
        its = teachers[reader] = {}
        for row in _lines(files[f'labels_{reader}.jsonl']):
            if row.get('status') == 'ok':
                for x in row['sentences']:
                    its[row['doc'], row['section'], int(x['index'])] = (x['role'], x['marks'])
    given = {('role', r): [] for r in roles} | {('mark', m): [] for m in marks}
    confused, yes, whole = {r: Counter() for r in roles}, {m: ([], []) for m in marks}, 0
    for i, row in enumerate(table):
        key, place = (row['doc'], row['section']), int(row['index'])
        for reader in 'AB':
            role, its = teachers[reader].get((*key, place), (None, {}))
            if role != row['role'][reader] or any(its.get(m) != row['marks'][m][reader] for m in marks):
                raise Refusal('refused: table_compat.jsonl is not what the two label files give')
        if not row['teacher_complete']:
            continue
        whole += 1
        a, b = row['role']['A'], row['role']['B']
        if a == b and a in roles and classes[said['role'][i]] == a:
            given['role', a].append((key, place))
        elif a != b:
            for one, other in ((a, b), (b, a)):
                if one in confused and other in roles:
                    confused[one][other] += 1
        for m in marks:
            pair = [row['marks'][m][reader] == 'yes' for reader in 'AB']
            for mine, got in zip(yes[m], pair):
                mine.append(got)
            if all(pair) and said[m][i]:
                given['mark', m].append((key, place))
    return dict(given=given, confused=confused, kappa={m: _kappa(*pair) for m, pair in yes.items()},
                sections={(row['doc'], row['section']) for row in table},
                population=dict(sentences=len(table), both_teachers=whole))


def _public_sections(path, labelled, longest_words) -> tuple[dict, int, Counter]:
    """{section: its row} of the labelled sections that may be shown, in the file's order, read as a stream; how
    many labelled sections the file holds; and, by group, those passed over only for a gap in a sentence."""
    views, seen, gaps = {}, 0, Counter()
    for row in _lines(path):
        key = (row['doc'], row['section'])
        if key not in labelled:
            continue
        seen += 1
        if section_words(row) <= longest_words and all(sentence_spans(p) is not None for p in row['paragraphs']):
            if clean_section(row):
                views[key] = row
            else:
                gaps[row['source']] += 1
    return views, seen, gaps


def _public_place(out, source) -> tuple[Path, Path]:
    """(the private folder, with no freeze in it yet; the pool, resolved)."""
    out, root = Path(out), Path(source or PUBLIC).resolve()
    _root(out.resolve(), 'output directory')
    if (out/FREEZE).exists():
        raise Refusal('refused: a freeze exists there; give a new folder')
    return out, root


def _public_pool(root, longest_words) -> dict:
    """What a freeze needs of the pool: the wording, the labels, the sections that may be shown (``views``) and the
    sentences that may be examples in them (``fits``), with the counts on the way. Callers: the two public freezes."""
    files = {name: _pool_file(root, name) for name in PUBLIC_SHA}
    wording = public_wording()
    roles = [x['name'] for x in wording['roles']]
    nine = [x.get('legacy_alias', x['name']) for x in wording['marks']] + [x['name'] for x in wording['dropped']]
    passing = [x['name'] for x in wording['marks'] if 'legacy_alias' not in x]
    held = _public_labels(files, roles, nine)
    given, confused, population = held['given'], held['confused'], held['population']
    kept = {x['name']: held['kappa'][x.get('legacy_alias', x['name'])] for x in wording['marks']}
    if min(kept, key=kept.get) != NEW_NAME or sorted(kept.values())[0] == sorted(kept.values())[1]:
        raise Refusal(f'refused: {NEW_NAME} is not the kept mark on which the teachers agreed least; its note would '
                      'be false')
    page = [('role', r) for r in roles] + [('mark', m) for m in passing]
    views, seen, gaps = _public_sections(files['sections.jsonl'], held['sections'], longest_words)
    if not views:
        raise Refusal('refused: no section may be shown')
    order = {key: n for n, key in enumerate(views)}
    frames = {key: [sentence for p in view['paragraphs'] for sentence in p['frame']] for key, view in views.items()}
    agreed = {c: [x for x in given[c] if x[0] in views] for c in page}
    whole = {c: [(key, i) for key, i in its if whole_sentence(frames[key][i])] for c, its in agreed.items()}
    fits = {c: [(key, i) for key, i in its if may_be_example(frames[key], i)] for c, its in whole.items()}
    took = Counter()  # what Amendment 3 took from the whole sentences; a sentence counts once for each label
    for key, i in (x for its in whole.values() for x in its):
        start, after = not starts_whole(frames[key][i]), i > 0 and cut_at_abbreviation(frames[key][i - 1])
        took.update(start=start, after_a_cut=after, both=start and after)
    return dict(files=files, wording=wording, passing=passing, given=given, confused=confused, population=population,
                kept=kept, page=page, views=views, seen=seen, gaps=gaps, agreed=agreed, whole=whole, fits=fits,
                took=took)


def _public_shown(pool, taken, picked) -> tuple[dict, list, list, list, dict]:
    """Of the sections taken and the examples picked: ({section: {place: its labels}}, the candidates and the dropped
    one in the builder's form, the counts for the record, the manifest's documents). Callers: the two freezes."""
    wording, given, confused, passing, population = (pool[k] for k in ('wording', 'given', 'confused', 'passing',
                                                                       'population'))
    agreed, whole, fits, files = (pool[k] for k in ('agreed', 'whole', 'fits', 'files'))
    carried = {key: {} for key in taken}
    for (kind, name), places in picked.items():
        for key, i in places:
            at = carried[key].setdefault(i, {})
            if kind == 'role':
                at['role'] = name
            else:
                at.setdefault('marks', []).append(name)
    candidates, counts = [], []
    for x in wording['roles'] + wording['marks']:
        c = (x['kind'], x['name'])
        near, rule = nearest_role(x, confused[x['name']]) if x['kind'] == 'role' else nearest_mark(x, passing)
        its = dict(kind=x['kind'], name=x['name'], definition=x['definition'], test=x.get('test', rule),
                   question=QUESTIONS[x['kind']].format(name=x['name']), fields={'Nearest neighbour': near})
        shown = len(picked.get(c, ()))
        if given.get(c):
            its['fields']['Same label from all three'] = (f"{len(given[c]):,} of {population['both_teachers']:,} "
                                                          'sentences')
        if not shown:
            its |= dict(note=CERTAINTY_NOTE if x['name'] == NEW_NAME else NO_EXAMPLE_NOTE, definition_only=True)
        candidates.append(its)
        counts.append(dict(kind=x['kind'], name=x['name'], nearest=near, agreed_on_file=len(given.get(c, ())),
                           agreed_in_sections_that_fit=len(agreed.get(c, ())),
                           whole_in_sections_that_fit=len(whole.get(c, ())),
                           in_sections_that_fit=len(fits.get(c, ())),
                           in_sections_taken=sum(key in carried for key, _ in fits.get(c, ())), shown=shown))
    dropped = []
    for x in wording['dropped']:
        near, rule = nearest_mark(x, passing)
        dropped.append(dict(kind=x['kind'], name=x['name'], definition=x['definition'], test=rule,
                            reason=DROPPED_REASON, fields={'Nearest neighbour': near}))
    documents = {d['doc_id']: d for d in json.loads(files['manifest.json'].read_bytes())['documents']}
    return carried, candidates, counts, dropped, documents


def _public_sections_shown(pool, taken, carried, documents) -> list:
    """The sections taken, whole, each with its source. Callers: the two freezes."""
    return [_section(pool['views'][key], key, carried[key]) | dict(source=dict(
        title=documents[key[0]]['title'], url=documents[key[0]].get('abs_url') or documents[key[0]]['url'],
        licence=documents[key[0]]['license'], note=SOURCE_NOTE)) for key in taken]


def _public_record(pool, taken, carried, counts, parameters, examples) -> dict:
    """What the record of a freeze holds whichever page it is for: rules, parameters, hashes and counts, and no
    text. Callers: the two freezes."""
    views, files, wording, given = (pool[k] for k in ('views', 'files', 'wording', 'given'))
    fit_by_group = Counter(view['source'] for view in views.values())
    # sorted: a set of names has another order in every process, and the freeze must give the same bytes
    documents_by_group = Counter(group for _, group in sorted({(key[0], view['source'])
                                                               for key, view in views.items()}))
    return dict(
        row='MV-124', rule=PUBLIC_RULE, amendment_2=AMENDMENT_2, amendment_3=AMENDMENT_3, parameters=parameters,
        inputs={name: PUBLIC_SHA[name] for name in files},
        wording=dict(files=dict(WORDING), **{NEW_NAME: next(x['source'] for x in wording['marks'] if 'source' in x)}),
        population=pool['population'] | dict(
            labelled_sections=pool['seen'], sections_that_fit=len(views),
            sections_that_fit_by_group=dict(fit_by_group), documents_that_fit_by_group=dict(documents_by_group),
            passed_over_for_a_gap=pool['gaps'].total(), passed_over_for_a_gap_by_group=dict(pool['gaps'])),
        teacher_kappa={name: round(value, 4) for name, value in pool['kept'].items()},
        candidates=counts, no_example_by_amendment_3={name: int(pool['took'][name]) for name in
                                                      ('start', 'after_a_cut', 'both')},
        definition_only_by_rule=[NEW_NAME],
        without_example=[c['name'] for c in counts if not c['shown'] and c['name'] != NEW_NAME],
        old_labels_not_shown={NEW_NAME: len(given['mark', OLD_NAME]), DROPPED_NAME: len(given['mark', DROPPED_NAME])},
        too_few_examples=[c['name'] for c in counts if 0 < c['shown'] < examples],
        sections=[dict(group=views[key]['source'], words=section_words(views[key]),
                       sentences=sum(len(p['frame']) for p in views[key]['paragraphs']),
                       examples=sum(len(v.get('marks', ())) + ('role' in v) for v in carried[key].values()))
                  for key in taken],
        documents=len({key[0] for key in taken}))


def public_freeze(out, sections, examples, longest_words, seed, *, source=None, count_only=False) -> dict:
    """Write OUT/freeze.json for ``review_scheme.build`` from the public pool, once, and return counts; with
    ``count_only`` nothing is written. ``source`` is the pool unless a test gives an invented one. Caller: this
    module's command line with ``--public``, run by the lane of MV-124; the page it leads to stays unwired by
    design until MV-124's release (dashboard item MV-43-release)."""
    out, root = _public_place(out, source)
    if min(sections, examples) < 1:
        raise Refusal('refused: at least one section and one example')
    arguments = dict(sections=sections, examples=examples, longest_words=longest_words, seed=seed)
    pool = _public_pool(root, longest_words)
    views, fits, page = pool['views'], pool['fits'], pool['page']
    order = {key: n for n, key in enumerate(views)}
    taken, picked = choose(fits, {key: key[0] for key in views}, sections, examples, seed,
                           groups={key: views[key]['source'] for key in views})
    taken.sort(key=order.get)

    carried, candidates, counts, dropped, documents = _public_shown(pool, taken, picked)
    shown_documents = list(dict.fromkeys(key[0] for key in taken))
    licences = '; '.join(f"{GROUPS[d['source']]}{d['source_id']}, {d['license']}"
                         for d in map(documents.__getitem__, shown_documents))
    by_group = Counter(views[key]['source'] for key in taken)
    fit_by_group = Counter(view['source'] for view in views.values())
    documents_by_group = Counter(group for _, group in {(key[0], view['source']) for key, view in views.items()})
    kinds = Counter(c['kind'] for c in candidates)
    only = sum('definition_only' in c for c in candidates)
    *answers, last = review_scheme.HINTS
    data = dict(
        candidates=candidates, not_shown=[], public_text=True, dropped_by=DROPPED_BY, dropped=dropped,
        meta={'Labels': CAVEAT,
              'How to answer': HOW_TO_ANSWER.format(answers=f"{', '.join(answers)} or {last}"),
              'Scheme': f"{len(candidates)} labels: {kinds['role']} roles (what a sentence does for the reader) and "
                        f"{kinds['mark']} marks (what can be true of a sentence); {len(candidates) - only} are shown "
                        f"on example sentences, {only} by {'its' if only == 1 else 'their'} definition only; "
                        f"{len(dropped)} dropped candidate{'s' * (len(dropped) != 1)} at the end",
              'Highlights': 'a highlighted sentence got the same label from two language models and from the trained '
                            'tagger',
              'Reading time': '30 to 45 minutes',
              'Text': f'public documents, each section whole. {licences}'},
        sections=_public_sections_shown(pool, taken, carried, documents))
    without = [c['name'] for c in counts if not c['shown'] and c['name'] != NEW_NAME]
    data['frozen'] = _public_record(pool, taken, carried, counts, arguments, examples)
    view, _ = review_scheme.page_data(data)  # the builder's own checks, before anything is written
    data['frozen']['words'] = sum(rp.words(b['text']) for b in view['blocks'])
    if not count_only:
        rp.write_freeze(out, data)
    return dict(candidates=len(candidates), roles=kinds['role'], marks=kinds['mark'], dropped=len(dropped),
                definition_only=only, without_example=len(without),
                too_few_examples=len(data['frozen']['too_few_examples']), examples=sum(c['shown'] for c in counts),
                sections=len(taken), documents=len(shown_documents), arxiv_sections=by_group['arxiv'],
                gutenberg_sections=by_group['gutenberg'], words=data['frozen']['words'],
                sections_that_fit_arxiv=fit_by_group['arxiv'], sections_that_fit_gutenberg=fit_by_group['gutenberg'],
                documents_that_fit_arxiv=documents_by_group['arxiv'],
                documents_that_fit_gutenberg=documents_by_group['gutenberg'],
                passed_over_for_a_gap=pool['gaps'].total(), fewest_eligible_examples=min(len(fits[c]) for c in page))


def best_set(rows, least, most) -> list | None:
    """The places in ``rows`` of the set that ``SHORT_RULE`` chooses, or None. ``rows``, in the seeded order:
    (document, words, {label: its sentences that may be examples}). The search is exhaustive over the sets with at
    most one section of a document and ``least`` to ``most`` words: document by document, every reachable (words,
    labels shown once, labels shown twice) keeps the set that wins the seeded order, which is the larger number when
    the first section is the highest bit. The states are at most the sets; the pool has some dozens of sections.
    Caller: ``short_freeze``."""
    bits = {name: 1 << k for k, name in enumerate(sorted({name for _, _, have in rows for name in have}))}
    by_document = {}
    for k, (document, words, have) in enumerate(rows):
        by_document.setdefault(document, []).append((
            words, sum(bits[x] for x, n in have.items() if n), sum(bits[x] for x, n in have.items() if n > 1),
            1 << (len(rows) - 1 - k)))
    states = {(0, 0, 0): 0}
    for its in by_document.values():
        after = dict(states)
        for (words, once, twice), held in states.items():
            for more, one, two, place in its:
                if words + more <= most:
                    key = (words + more, once | one, twice | two | (once & one))
                    if after.get(key, -1) < held | place:
                        after[key] = held | place
        states = after
    ends = [(once.bit_count(), twice.bit_count(), -words, held)
            for (words, once, twice), held in states.items() if held and words >= least]
    if not ends:
        return None
    held = max(ends)[-1]
    return [k for k in range(len(rows)) if held >> (len(rows) - 1 - k) & 1]


def _short_input(pool, taken, picked) -> tuple[dict, dict, list]:
    """(the builder's input in its short form, {section: {place: its labels}}, counts). Caller: ``short_freeze``."""
    carried, candidates, counts, dropped, documents = _public_shown(pool, taken, picked)
    for c in candidates:
        c.update(plain=PLAIN[c['name']], question=SHORT_QUESTION)
        if 'note' in c:
            c['note'] = SHORT_CERTAINTY_NOTE if c['name'] == NEW_NAME else SHORT_NO_EXAMPLE_NOTE
    for d in dropped:
        d.update(plain=PLAIN[d['name']], note=f"Dropped because {d['reason']}", reason=SHORT_DROPPED_REASON)
    return dict(
        candidates=candidates, not_shown=[], public_text=True, short=True, dropped_by=DROPPED_BY, dropped=dropped,
        meta={'Labels': CAVEAT,
              'Definitions': 'each is a one-sentence summary; the model was trained on the full wording, which opens '
                             'with a click on “Full wording” (one label differs, as its full wording says)',
              'Kinds': 'a role is what a sentence does, a mark is something true of it',
              'Examples': 'two language models and the trained tagger gave the sentence this label; “Again” marks '
                          'a second one and asks nothing'},
        sections=_public_sections_shown(pool, taken, carried, documents)), carried, counts


def short_freeze(out, seed, *, source=None, count_only=False, steps=None) -> dict:
    """Write OUT/freeze.json for the short page (``SHORT_RULE``), once, and return counts; with ``count_only``
    nothing is written. ``source`` and ``steps`` are the pool and ``SHORT_STEPS`` unless a test gives others. Caller:
    this module's command line with ``--public --short``; the page is shown only after its audit (D-130)."""
    out, root = _public_place(out, source)
    steps = steps or SHORT_STEPS
    pool = _public_pool(root, max(most for _, most in steps))
    fits = {c: [x for x in its if pool['views'][x[0]]['source'] == 'arxiv'] for c, its in pool['fits'].items()}
    have = {}
    for c, its in fits.items():
        for key, _ in its:
            have.setdefault(key, Counter())[c] += 1
    keys, order, tried = sorted(have), {key: n for n, key in enumerate(pool['views'])}, []
    parameters = dict(seed=seed, examples=SHORT_EXAMPLES, steps=[list(step) for step in steps])
    for least, most in steps:
        rng = np.random.default_rng(seed)
        seeded = [keys[k] for k in rng.permutation(len(keys))]
        got = best_set([(key[0], section_words(pool['views'][key]), have[key]) for key in seeded], least, most)
        if got is None:
            raise Refusal(f'refused: no set of sections has {least:,} to {most:,} words')
        taken = sorted((seeded[k] for k in got), key=order.get)
        picked = {}
        for c, places in fits.items():
            its = sorted(x for x in places if x[0] in taken)
            picked[c] = {its[k] for k in rng.permutation(len(its))[:SHORT_EXAMPLES]}
        data, carried, counts = _short_input(pool, taken, picked)
        data['frozen'] = _public_record(pool, taken, carried, counts, parameters, SHORT_EXAMPLES)
        took = review_scheme.estimate(data)  # with the builder's own checks, before anything is written
        tried.append(dict(least=least, most=most, sections=len(taken),
                          text_words=sum(section_words(pool['views'][key]) for key in taken),
                          labels_shown=sum(c['shown'] > 0 for c in counts),
                          labels_shown_twice=sum(c['shown'] > 1 for c in counts), seconds=took['seconds'],
                          minutes=took['minutes']))
        if took['seconds'] <= review_scheme.SHORT_LIMIT:
            break
    else:
        raise Refusal(f"refused: {took['minutes']} minutes at the last step, above "
                      f'{review_scheme.SHORT_LIMIT / 60:g} minutes')
    data['frozen'] |= dict(short_rule=SHORT_RULE, sections_to_choose_from=len(keys),
                           documents_to_choose_from=len({k[0] for k in keys}), steps_tried=tried, estimate=took)
    if not count_only:
        rp.write_freeze(out, data)
    return dict(sections_to_choose_from=len(keys), documents_to_choose_from=len({k[0] for k in keys}),
                steps_tried=tried, sections=len(taken), text_words=tried[-1]['text_words'],
                examples=sum(c['shown'] for c in counts), questions=took['questions'], estimate=took)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out', required=True, help='a private folder for the two files')
    for name, text in (('--sections', 'the most sections'), ('--examples', 'examples a candidate'),
                       ('--longest-words', 'the longest section')):
        p.add_argument(name, type=int, help=text + '; asked for, but not with --short')
    p.add_argument('--seed', type=int, required=True, help='of the draw')
    p.add_argument('--public', action='store_true', help="MV-124: from the public pool of OOD-01; writes freeze.json")
    p.add_argument('--short', action='store_true', help='with --public: the short page, by SHORT_RULE')
    p.add_argument('--count-only', action='store_true', help='with --public: print the counts and write nothing')
    a = vars(p.parse_args(argv))
    public, count_only, short = a.pop('public'), a.pop('count_only'), a.pop('short')
    if (count_only or short) and not public:
        p.error('--count-only and --short go with --public')
    given = [a[name] is not None for name in ('sections', 'examples', 'longest_words')]
    if any(given) if short else not all(given):
        p.error('--sections, --examples and --longest-words are all asked for, and none with --short')
    try:
        got = (short_freeze(a['out'], a['seed'], count_only=count_only) if short else
               public_freeze(**a, count_only=count_only) if public else draft(**a))
    except Refusal as exc:
        p.exit(2, f'scheme draft refused: {exc}\n')
    print(json.dumps(got))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
