"""Freeze, then score every sentence two ways and compare (D-026, D-027; EP-01, EP-09, EP-15, EP-18, EP-17, EP-21).

LLM-built numbers. Callers, in this order, after ``epistemic_frame`` (frame), ``epistemic_corpus`` (units and
vectors) and ``epistemic_pairs`` (contrast pairs)::

    python -m experiments.epistemic_dims read-markers --out OUT --units UNITS --seed N [--families F ...]
    python -m experiments.epistemic_dims embed-pairs  --out OUT --model-dir M   (only for new pairs; not used by run ep21)
    python -m experiments.epistemic_dims headline-pairs --out OUT
    python -m experiments.epistemic_dims freeze       PATHS
    python -m experiments.epistemic_dims draw         PATHS   (blind-items.jsonl and, reshuffled, blind-items-second.jsonl)
    python -m experiments.epistemic_dims run          PATHS   (refuses without blind-labels.jsonl and blind-labels-second.jsonl)

    PATHS: --out OUT --units UNITS --vectors VECTORS --frame FRAME --bounds BOUNDS --published EP17
           --pair-vectors EP17 --raw RAW --model-dir M

Everything but ``--out`` is read only. ``embed-pairs`` embeds the ep17 pairs; it and ``headline-pairs`` write ``headline-pairs/``, the pairs that the
judged headline directions use (for ``experiments.epistemic_anchor``). ``freeze`` hashes the code, the frame builder, its bounds file,
frame, units, vectors, pair vectors, pairs, the pair reads and the model, and for frame version 3 (EP-29) the frame version, splitter,
Markdown reader and word list; ``draw`` and ``run`` refuse when any of them changed, when the frame version differs (a freeze without
one is of version 2), or when the model is not the one recorded beside the vectors. Version-3 vectors come from
``experiments.epistemic_vectors_v3``. Results stay in the private ``--out``; their shape is in
``experiments.epistemic_results``. Experiment code, no flag. Earlier runs are reproduced from their own commits
(ep15: 4f219b8, ep11: efaf449, ep17: 996dacd).

The sets of ``NAMES`` are compared on the same sentences, so that pairs, writers, pair length and markers can be told apart. ``ep17`` is the
headline set of run ep17, computed again and held against the published figures; ``ep21`` is the headline set of this run. Four dimensions
are judged (``JUDGED``); the other two are computed and reported, and are no rivals of the four. Every set has two answers: the old rule,
with margins from rank correlations, and the rule of EP-21, with margins from the coverage-free table (``answers``).

Memory: unit texts are streamed; vectors are read from the memory-mapped file in blocks of 8192, the most held
at once; per unit only numbers are held (at most 40,859 sentences with one 32-bit score per direction) and
the sentence ids. Pair vectors (about seven thousand) and the texts and vectors of the deletion check (at
most 400 per pole) are held.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import re
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_directions as ed
from experiments import epistemic_examples as ex
from experiments import epistemic_markers as em
from experiments import epistemic_pairs as ep
from experiments import epistemic_results as er
from experiments import epistemic_stats as es

HERE = Path(__file__).resolve().parent
RUN, LEXICON, UNIT = 'ep21', 6, 'sentence'
DIMS = em.AXES
KINDS = ('sentence', 'window2', 'window3')  # the clause split failed its read (R313/A14): under 80 of 100 right
BLOCK, DRAWS, NULLS, BOOT_SEED, MIXED_Z = 8192, 1000, 200, 313, 0.5
WRITER_FLOOR, SCORE_CEILING, LEAK_CEILING = 0.5, 0.5, 0.5
UNIT_MARGIN, BLIND_SEED, CHECKED = 0.02, 2118, 64
COMPONENTS, LEAST, DELETIONS, THREADS = 20, 30, 200, 4
LEAST_GROUP, SECOND_SEED = 300, 2117  # smallest group that counts in the coverage-free table; order of the second pass
JUDGED = CANDIDATES = (ep.FRAME, ep.GENERAL, ep.PRESCRIPTIVE, ep.HEDGED)  # judged, and compared over unit types
LENGTH_STEP = 1.1  # a length class: word counts within a factor of 1.1
APART = {ep.FRAME: ['minimax'], ep.INFERRED: ['minimax']}  # writers left out of the ep11 headline directions
NAMES = {  # set: (lexicon, which of the ep17 pairs, as in ``pair_rows``)
    'ep17': (5, {}), 'ep17_all_writers': (5, {'writers': 'all'}), 'ep21_any_length': (LEXICON, {}), RUN: (LEXICON, {'length': True}),
    'ep21_all_writers': (LEXICON, {'length': True, 'writers': 'all'}), 'ep21_all_writers_any_length': (LEXICON, {'writers': 'all'}),
    'ep21_perfect': (LEXICON, {'length': True, 'low': 'perfect'}), 'ep21_necessity': (LEXICON, {'length': True, 'low': 'necessity'})}
# sentences without a marker of lexicon 4 that carry one of these, on the prescriptive score (audit 4)
_HAVE = r"(?: not| \w+ly)? have\b"
CUES = {'must': rf'\b[Mm]ust\b(?!{_HAVE})', 'should or shall': rf'\b[Ss](?:hould|hall)\b(?!{_HAVE})',
        'have to or need to': r'\b(?:[Hh]ave|[Hh]as|[Hh]ad|[Nn]eeds?|[Nn]eeded) to\b',
        'should have or must have': rf'\b(?:[Ss]hould|[Mm]ust){_HAVE}'}
CUES = {k: re.compile(v) for k, v in CUES.items()}
DETERMINER = re.compile(r'\b(?:[Tt]he|[Tt]his|[Tt]hat)\b')
CODE = ('corpus', 'dims', 'directions', 'examples', 'markers', 'pairs', 'results', 'stats', 'units')
FIRST_PERSON = re.compile(r'\b(?:I|[Ww]e|[Oo]urs?|[Uu]s|[Mm]y|[Mm]ine|[Mm]e)\b')
BUILDER = HERE / 'epistemic_frame.py'
BUILDERS = {2: BUILDER, 3: HERE / 'epistemic_frame_v3.py'}  # frame version -> builder; ``rules`` of its stats.json
# Splitter and Markdown reader of frame version 3, beside the builder in its stats.json (EP-22 part 2). A version-2
# freeze has neither, nor a frame version or word list: absent fields mean version 2.
FRAME_CODE = {'service/segment.py': HERE.parent / 'service' / 'segment.py',
              'experiments/annotation_sample.py': HERE / 'annotation_sample.py'}
FILES = (em.LEXICON, *(HERE / f'epistemic_{n}.py' for n in CODE),
         *(ep.SETS['r313'] / f'{d}.jsonl' for d in (ep.PRESCRIPTIVE, ep.HEDGED)),
         *(ep.SETS['ep15'] / f'{d}.jsonl' for d in ep.SEEDS), ep.SETS['ep15'] / 'seed_topics.json',
         *(ep.SETS['ep17'] / f'{d}.jsonl' for d in DIMS), ep.SETS['ep17'] / 'reads.json')
PATHS = ('out', 'units', 'vectors', 'frame', 'bounds', 'published', 'pair_vectors', 'raw', 'model_dir')

DEFINITIONS = {
    'units': 'Version-2 sentences, and windows of two and three neighbours. Exact duplicates (same text after '
        'joining white space) are removed per unit type from all statistics and examples; the first stays.',
    'sets': 'All sets use the tracked ep17 pairs and their stored vectors. ep17: the headline set of run ep17 (writers that passed the '
        'read of a dimension, pairs of any length, lexicon 5), computed again. ep17_all_writers: the same with every writer. ep21_any_length: '
        'as ep17, lexicon 6. ep21, the headline set: as ep21_any_length, only pairs with 15 to 30 words in both poles. '
        'ep21_all_writers and ep21_all_writers_any_length: the same two with every writer. ep21_perfect and ep21_necessity: as '
        'ep21, but the prescriptive pairs only those whose low pole has a modal with have and a participle, or only the others.',
    'judged': 'Judged: attribution_frame, general_particular, prescriptive_descriptive, hedged_asserted. stance_other_own and '
        'inferred_observed are computed and reported, get no shape of their own, and are no rivals in the deciding margins, score '
        'correlations and leakage. A sentence with the high marker of stance still is not marker-free for frame, because it is a frame as well.',
    'two_rules': 'Both are reported for every set, each with the four judged dimensions as rivals (old_judged, new_judged) and beside it with all six '
        '(old_six, new_six). Old rule: the six conditions of ``distinct``, unchanged. New rule: the same six conditions, but the '
        'column and the row margin come from the coverage-free table instead of Spearman over all sentences. Distance: the AUC inside documents of a '
        'marked group against the marker-free sentences of its dimension, on one direction, minus 0.5; for the own groups of the '
        'dimension, on its own direction, turned so that the right side is positive; for every other combination its absolute value. Own: the '
        'largest distance of an own group of 300 or more sentences. New column margin: own minus the largest distance, on the same direction, of a '
        'group of 300 or more of another rival. New row margin: own minus the largest distance of an own group of 300 or more on the '
        'direction of another rival. Both largest values are taken again in each of the same 1000 document resamples. Bound: the whole 95 % '
        'interval above 0. Without an own group and another group of 300 the margins do not hold. Score correlation (0.5), leakage '
        '(0.5), writers (0.5), generations (median 0.5, lowest above 0) and the pole rule are those of the old rule. The new rule was '
        'written when the ep17 figures were known, so it is not blind to them.',
    'length': 'A pole is inside when it has 15 to 30 words between white space (a word holds a letter or a digit), the instruction the '
        'writers had. A pair with a pole outside is counted and left out of ep21; the tracked files are unchanged.',
    'length_matched': 'The pole AUC over pairs of sentences of the same document and the same length class only, pooled; a length class is the '
        'floor of log(words) / log(1.1), so word counts within a factor of 1.1. Same 1000 resamples. matched: share of the marked sentences that have a '
        'marker-free partner. Beside it the median word counts of both groups. Not in either rule.',
    'half_directions': 'ep21_perfect and ep21_necessity give the two half directions of the prescriptive pairs. Cosine and Spearman of their scores, '
        'and each half as a full set of its own.',
    'poles': 'Per dimension and pole: measured (marker families, and the pole rule of ``shape`` holds), not measured (families, but the rule does not '
        'hold), or declared absent (no marker family: the plain side of frame, prescriptive and hedged).',
    'particular_control': 'The particular groups of lexicon 6 on the general direction, inside documents. Groups: all low-marked; those without a past '
        'auxiliary; sentences with a past auxiliary and no marker. References: marker-free sentences; those of them with the, this or that, because '
        'the low version of the pairs and the new marker family share these words. Above 0.5 is the particular side.',
    'cancelled_hits': 'Per family of lexicon 6 over the sentences without duplicates: counted hits, matches that its unless pattern cancels '
        '(before overlaps are settled), and sentences with such a match.',
    'status': 'A dimension whose pairs did not pass the read (fewer than two writers passed) is not measurable: it is no candidate for '
        'distinct and gets no shape. None of the six is in this state by the tracked reads.',
    'marker_score': 'M = (H - L) / (H + L + 1) over counted matches of the high and low pole families. A stretch of '
        'text counts once; of overlapping matches the longer counts, at equal length the family that comes first. A '
        'window has the added matches of its member sentences, each matched alone. High evidence H / (H + 1), low '
        'evidence L / (L + 1).',
    'groups': 'High-marked: M above 0. Low-marked: M below 0. Marker-free: no match of either pole; for '
        'attribution_frame also no match of the high pole of stance_other_own; from lexicon 5 on for prescriptive_descriptive also no '
        'must, should, shall, ought, have to or need to in any use, and for hedged_asserted no may, might or could; in lexicon 6 for '
        'general_particular also no past auxiliary, which marked the particular pole before. Units whose '
        'poles balance are in no group.',
    'direction_score': 'D = projection of the unit vector on the normalised mean of (high - low) over all pairs of '
        'the dimension in the set. As a z value: minus the mean, divided by the standard deviation.',
    'pole_auc': 'Share of (first, second) unit pairs in which the first has the higher D, ties half. high_vs_free, '
        'free_vs_low, high_vs_low; above 0.5 is the right side in all three. Interval: 95 % percentile bootstrap, '
        '1000 resamples of whole documents. within_document: only pairs of units of one document, pooled, with '
        'its own interval from the same resamples. Lowest area and document: at least 30 units in both groups.',
    'removed': 'The same AUC, over all units and inside documents, of what is left of D after least squares on the log '
        'of the word count and one constant per document. Also the correlations of the scores after that step.',
    'agreement': 'Spearman of M and D over all sentences, and over marked ones, with the same bootstrap. Null: 200 '
        'directions with the poles of a random half of the pairs swapped. Floor: 200 random unit vectors.',
    'margins': 'Own agreement minus the largest absolute cross agreement. Column: the D of the dimension with the M '
        'of every other. Row: the M of the dimension with the D of every other. Each interval comes from the same '
        '1000 document resamples, with the largest taken again in each.',
    'fails_itself': 'A direction fails itself when the whole interval of its column or its row margin is not above 0 '
        'with all six compared, or when it is no candidate. without_failing: margins, score correlation and leakage '
        'again, with every failing dimension other than the one judged left out of the comparison.',
    'coverage_free': 'Per direction the within-document AUC of the marked groups of every dimension against the '
        'marker-free sentences of that dimension. It does not depend on how many sentences are marked. Groups of 30 or more '
        'are shown; only groups of 300 or more count, own ones too (audit 4: a group of 51 sentences decided two results). own minus '
        'other: the largest distance from 0.5 of its own groups on the right side, minus the largest absolute distance of a '
        'group of another dimension, taken again in each resample. reads: own (whole interval above 0), another (whole interval '
        'below 0), unclear, or too few (no own group, or no other group, of 300). The same with groups of 30, the ep11 rule, is '
        'given beside it. This table over all six is beside the shape; the margins of the new rule are in two_rules.',
    'score_correlation': 'The largest absolute Spearman of the D of the dimension with the D of another; the '
        'interval takes the largest again in each resample.',
    'pair_leakage': 'How far the contrast of another dimension moves this score: the absolute mean projection of the '
        'other dimension\'s pair differences on this direction, divided by the mean projection of its own pairs. The '
        'largest over the others.',
    'stability': 'Spearman of the D scores of the same sentences under directions from disjoint pairs. Writers: '
        'each two writers, generations pooled. Single generations: each two of all single generations of all writers.',
    'distinct': 'The old rule. All six must hold. (1) The whole interval of the column margin is '
        'above 0. (2) The same for the row margin. (3) The whole interval of the largest score correlation is below '
        '0.5. (4) The largest pair leakage is below 0.5. (5) The lowest between-writer correlation is at least 0.5; '
        'with one writer left this cannot be tested and is named as untested. (6) Of the correlations between two '
        'single generations the median is at least 0.5 and the lowest above 0. Unchanged from run ep11, but for the rivals (two_rules). The 0.5 '
        'values are working rules, not proposed G-01 thresholds.',
    'shape': 'A pole is measured when the whole intervals of its AUC against marker-free units are above 0.5 both '
        'over all units and inside documents. A pole without marker families is not measurable. not_distinct: not '
        'distinct, or no pole measured; two_sided, one_sided_high, one_sided_low: distinct with these poles. Beside '
        'it, not deciding: the shape by the same rule without failing directions.',
    'left_out': 'The answers of the headline set again, each time with all directions built without one writer or '
        'without one generation number, and the old rule with the column or the row margin left out.',
    'unit_comparison': 'As in run ep17. Sentence, window of two, window of three. Only sentences covered by every type, without duplicates, and only '
        'units made of such sentences (repeated until both hold). Two measures, each a mean over frame, general, prescriptive and '
        'hedged of the headline set, as far as measurable: pole_auc (high-marked against marker-free, inside documents) and '
        'stability (lowest between-writer Spearman). Control: each window gets the mean of the scores of its member sentences, '
        'under the groups of the windows; no window vector is in it, so it falls by dilution alone. The effect of a window is '
        'its figure minus the figure of its control; the effect of the sentence is 0. One type is better than another '
        'when the 95 % interval of the difference of the effects is wholly above 0.02 on one measure and not wholly below 0 on '
        'the other. A type is favoured when it is better than every other. Beside it, not deciding: the ep11 rule, which compares '
        'the figures without the control. No difference is an allowed outcome; 0.02 is the working value of ep11.',
    'coherence': 'Reported only. Over units with two or more member sentences: the share of member pairs on opposite '
        'sides (one z above 0.5, the other below -0.5, z of the sentence scores), beside the share for random pairs '
        'of sentences of one document; and the mean distance, in those z units, of the unit score from the mean of '
        'its members. A sentence has one member and no coherence.',
    'blind_reading': 'Per judged dimension 15 sentences of the top tenth of D, 15 of the bottom tenth, 15 between the ranks '
        '45 % and 55 %, and 15 more of the top fiftieth, drawn by seed and mixed; debris is left out, '
        'non-sentences are not. Labelled by an LLM evaluator, not an expert, before any score of this run was opened: '
        'high, low, neither, non_sentence. The same evaluator labels all items a second time in another order, with other numbers '
        'and without the first labels: a second pass, not a second reader. The first pass gives the counts; the second is given '
        'beside it with the share of equal labels and kappa. The program draws the groups again and joins them with the labels.',
    'blind_question': 'What does this sentence do, read alone? attribution_frame: high = passes a statement on as '
        'somebody else\'s; low = the writer states it, no source. general_particular: high = about a kind or '
        'what happens as a rule; low = about one case or occasion. prescriptive_descriptive: high = says what should '
        'be done; low = says how things are or were. hedged_asserted: high = with reservation; low = put as settled. '
        'neither = not clearly one of the two. The low side of frame, prescriptive and hedged is the plain sentence, '
        'so a low label there is lenient.',
    'first_person': 'Share of sentences with I, we, our, us, my, mine or me as a word, in the top tenth, the bottom '
        'tenth and all.',
    'deletion': 'Per dimension and pole with markers: 200 seeded sentences of the marked group that are not debris; '
        'the counted matches of that pole are cut out and the rest embedded again. Control: the same number of words, '
        'drawn by seed from the words outside the matches. Gap closed: mean change of D towards the marker-free '
        'mean, divided by the distance of these sentences from it.',
    'entanglement': 'Share of the variance of D explained by the first 20 principal components of the sentence '
        'vectors; Spearman of M with what is left of D after those components, the log of the word count and one '
        'constant per document; Spearman of D with the word count.',
    'deciles': 'For the top and the bottom tenth of D: median words, share without a marker of the dimension, share '
        'held by the three largest documents.',
    'topics': 'Per dimension, writer and generation of the ep17 pairs: topics asked for, topics with a kept pair, topics whose pairs were '
        'all dropped, topics without a readable pair.',
    'modal_table': 'Sentences without a match of either prescriptive pole in lexicon 4 that carry a modal of obligation (the groups of run ep17): must; should '
        'or shall; have, has, had, need, needs or needed to; should have or must have. Each group against the sentences '
        'without such a match and without any of these words, inside documents, on the prescriptive direction of each set. The '
        'groups and the reference are the same for all sets. Beside them the high-marked sentences of lexicon 4, '
        'and for the hedged direction the sentences with may, might or could.',
    'frame_control': 'The ep17 frame pairs are the framed statement against the same statement with a neutral phrase of equal '
        'length; the bare statement is the third text. Control set: neutral phrase against bare statement. Given: its mean '
        'projection on the frame direction divided by that of the frame pairs, its share of pairs that project higher, and the '
        'figures of the direction built from framed against bare statements, the form of the earlier pairs.',
    'pair_reads': ep.READ_RULE,
    'examples': 'both_high = largest minimum of the percentile ranks of M and D; both_low = smallest maximum; '
        'disagree = largest absolute difference; free_high and free_low = seeded random marker-free sentences from '
        'the top and the bottom tenth of D. Five each, at most one per document and two per area. Left out: debris '
        '(fewer than 6 words, more than 30 % of visible characters not letters, more than 20 % single letters, or '
        'a replacement character) and non-sentences (no closing mark, no capital first, a bibliography entry, or no '
        'cue of a finite verb). No group is left out because it looks weak.',
}

CARDS = {
    'attribution_frame': ('Attribution frame', 'attributed', 'no frame',
        'Whether the text passes a statement on as somebody else\'s. Only this side is measured: a text without a '
        'frame has no mark of its own.',
        'neutral reporting verbs, source phrases, citations, quotations after a verb of saying or of twelve words or more'),
    'stance_other_own': ("Another's stance vs the writer's own", "another's stance", "the writer's own stance",
        'Whether a position is held by somebody else or by the writer, with both named in the third person in the pairs.',
        'third person with argue, claim, believe that and similar; against I or we with such a verb, "in my view"'),
    'inferred_observed': ('Inferred vs observed or recorded', 'inferred', 'observed',
        'How the claim is known: worked out from other things, or directly seen, measured or recorded.',
        '"it follows that", "must have", data suggest or indicate that; against "was observed", "was measured", "noticed that"'),
    'general_particular': ('General vs particular', 'general', 'particular',
        'Whether the text is about a kind of thing or what happens as a rule, or about one case.',
        'bare plural and indefinite subjects and habitual adverbs in the present, when and if clauses; against '
        'dates, single occasions and one definite event (the accident, this meeting)'),
    'prescriptive_descriptive': ('Obligation wording', 'prescriptive', 'descriptive',
        'Whether the text says what should be done, or how things are.',
        'should/shall/must with a verb of doing, recommend that, imperatives; the descriptive side has no markers'),
    'hedged_asserted': ('Hedged vs asserted', 'hedged', 'asserted',
        'Whether the claim is put forward with reservation, or as settled.',
        'adverbs of likelihood, seem and appear, some uses of may, might and could; the asserted side has no markers'),
}
CAVEATS = (
    'No human labels were used; pairs, marker lists and code are LLM-built.',
    'Markers and directions can react to the same surface words, so agreement is not proof that '
    'either measures the intended dimension.',
    'The pairs, held-out ones included, are model-written, not real prose.',
    'Topic has not been removed from the directions.',
    'English only, and one embedding model.',
    'The documents differ much in length; long ones weigh more in figures over all units.',
    'A pole marked as not measured has examples all the same; they show what the score does there.',
)


# --- freeze -----------------------------------------------------------------------------------------

def frozen_files() -> dict[str, str]:
    """Hashes of the files this run uses, by name; other experiment modules do not block it."""
    return {str(p.relative_to(HERE.parent)): ec.sha256(p) for p in FILES}


def model_files(model_dir) -> dict[str, str]:
    return {p.name: ec.sha256(p) for p in sorted(Path(model_dir).iterdir()) if p.is_file()}


def _new(folder, paths) -> bool:
    """Pair vectors made in this run have no freeze of their own; their own file names the model and their hash."""
    return Path(folder).resolve() == Path(paths['out']).resolve()


def frame_version(record: dict) -> int:
    """The frame version of a freeze record; a record without one is of version 2."""
    return record.get('frame_version', 2)


def _frame(paths) -> tuple[int, dict]:
    """(frame version, stats.json) of the frame beside ``paths['frame']``."""
    stats = json.loads((Path(paths['frame']).parent / 'stats.json').read_text())
    version = {'v2': 2, 'v3': 3}.get(stats.get('rules'))
    if version is None:
        raise SystemExit(f'refused: unknown frame rules {stats.get("rules")!r}')
    return version, stats


def _state(paths) -> dict:
    units, vectors, pairs = Path(paths['units']), Path(paths['vectors']), [Path(p) for p in paths['pair_vectors']]
    version, stats = _frame(paths)
    return _version_state(version, paths) | {
            'files': frozen_files(), 'definitions': definitions(version), 'frame_builder_sha256': ec.sha256(BUILDER if version == 2 else BUILDERS[version]),
            'bounds_sha256': ec.sha256(paths['bounds']), 'frame_sha256': ec.sha256(paths['frame']),
            'frame_stats': {k: v for k, v in stats.items() if k in ('rules', 'code_sha256', 'frame_sha256', 'kept')},
            'units': json.loads((units / 'units.json').read_text()),
            'unit_files': {k: ec.sha256(units / f'units-{k}.jsonl') for k in KINDS},
            'vectors': {k: ec.sha256(vectors / f'vectors-{k}.npy') for k in KINDS},
            'vector_marks': {k: json.loads((vectors / f'vectors-{k}.json').read_text()) for k in KINDS},
            'pair_vectors': {f'{p.name} {n}': ec.sha256(p / n) for p in pairs
                             for n in ('pair-vectors.npy', 'pair-vectors.json', *(() if _new(p, paths) else ('freeze.json',)))},
            'headline_pairs': {p.name: ec.sha256(p) for p in sorted((Path(paths['out']) / 'headline-pairs').glob('*.jsonl'))},
            'published_sha256': ec.sha256(Path(paths['published']) / 'metrics.json'),
            'raw_pairs': {p.name: ec.sha256(p) for d in paths['raw'] for p in sorted(Path(d).glob('*.jsonl'))},
            'model_sha256': model_files(paths['model_dir'])}


def definitions(version: int) -> dict:
    """``DEFINITIONS`` with ``units`` naming the frame version used; version 2 keeps the text of the old freezes."""
    if version == 2:
        return DEFINITIONS
    return DEFINITIONS | {'units': DEFINITIONS['units'].replace('Version-2 sentences', f'Version-{version} sentences', 1)}


def _version_state(version, paths) -> dict:
    """Fields of frame version 3 and later: the version, the splitter and reader, the word list beside the frame."""
    if version == 2:
        return {}
    return {'frame_version': version, 'frame_code': {name: ec.sha256(path) for name, path in FRAME_CODE.items()},
            'word_list_sha256': ec.sha256(Path(paths['frame']).parent / 'words.txt')}


def _faults(state, paths) -> list[str]:
    """What does not belong together among the inputs; every record is compared with the file it describes."""
    if 'frame_version' in state:
        _, stats = _frame(paths)
        built = stats.get('files_sha256', {})
        out = [f'{name} differs from the frame build' for name, sha in state['frame_code'].items() if built.get(name) != sha]
        out += ['the word list differs from the frame build'] * (stats.get('inputs_sha256', {}).get('words') != state['word_list_sha256'])
    else:
        out = []
    out += [f'the {what} differs from its record' for what, a, b in (
        ('frame builder', state['frame_builder_sha256'], state['frame_stats']['code_sha256']),
        ('frame', state['frame_sha256'], state['frame_stats']['frame_sha256']),
        ('frame of the units', state['frame_sha256'], state['units']['frame_sha256'])) if a != b]
    for k in KINDS:
        mark = state['vector_marks'][k]
        out += [f'{k} {what}' for what, a, b in (
            ('units differ from units.json', state['unit_files'][k], state['units']['units_sha256'][k]),
            ('vectors belong to other units', mark['units_sha256'], state['unit_files'][k]),
            ('vectors are not complete', mark['done'], state['units']['units'][k]),
            ('vectors differ from their mark', mark['vectors_sha256'], state['vectors'][k]),
            ('vectors come from another model', mark['model_sha256'], state['model_sha256'])) if a != b]
    for p in map(Path, paths['pair_vectors']):
        mark = json.loads((p / 'pair-vectors.json').read_text())
        if mark.get('model_sha256') and (mark['model_sha256'], mark['vectors_sha256']) != (
                state['model_sha256'], state['pair_vectors'][f'{p.name} pair-vectors.npy']):
            out.append(f'the pair vectors of {p.name} differ from their record, or come from another model')
        if _new(p, paths):
            continue
        old = json.loads((p / 'freeze.json').read_text())
        recorded = {n.removeprefix(f'{p.name} '): v for n, v in old['pair_vectors'].items()}
        if any(recorded[n] != state['pair_vectors'][f'{p.name} {n}']
               for n in ('pair-vectors.npy', 'pair-vectors.json')) or old['model_sha256'] != state['model_sha256']:
            out.append(f'the pair vectors of {p.name} differ from its freeze, or come from another model')
    if state['headline_pairs'] != {f'{d}.jsonl': _key(_lines(r)) for d, r in headline_rows().items()}:
        out.append('headline-pairs differs from the pairs that the judged directions use')
    return out


def freeze(paths) -> dict:
    state = _state(paths)
    found = _faults(state, paths) + [f'one wording makes up more than the cap of {f}' for f in em.over_cap(wordings(paths['units']))]
    if found:
        raise SystemExit(f'refused: {"; ".join(found)}')
    record = state | {'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (Path(paths['out']) / 'freeze.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_freeze(paths) -> dict:
    record, state = json.loads((Path(paths['out']) / 'freeze.json').read_text(encoding='utf-8')), _state(paths)
    if frame_version(record) != frame_version(state):
        raise SystemExit(f'refused: frame version {frame_version(record)} in freeze.json, {frame_version(state)} here')
    keys = [*state, *(k for k in record if k not in state and k != 'frozen_at')]  # a field only one of them has differs too
    wrong = [f'{k} differs from freeze.json' for k in keys if record.get(k) != state.get(k)] + _faults(state, paths)
    if wrong:
        raise SystemExit(f'refused: {"; ".join(wrong)}')
    return record


# --- pairs ------------------------------------------------------------------------------------------

POLES = ('pole_high', 'pole_low')


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _lines(rows) -> str:
    return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)


def left_out_writers(pair_set: str) -> dict[str, list[str]]:
    """{dimension: writers whose pairs the headline directions do not use}; a dimension that is not measurable keeps all."""
    if pair_set != 'ep17':
        return APART
    reads = ep.pair_reads()
    return {d: w for d, w in reads['left_out'].items() if d not in reads['not_measurable']}


def noncandidates(pair_set: str) -> tuple[str, ...]:
    return (ep.STANCE,) if pair_set != 'ep17' else tuple(ep.pair_reads()['not_measurable'])


def pair_rows(pair_set: str, writers: str = 'headline', length: bool = False, low: str | None = None) -> dict[str, list[dict]]:
    """{dimension: the pairs its direction is built from}.

    ``writers``: headline (those that passed the read) or all; ``length``: only pairs inside the bounds; ``low``: only the
    prescriptive pairs with this kind of low pole."""
    gone = left_out_writers(pair_set) if writers == 'headline' else {}
    return {d: [r for r in ep.load_pairs(d, pair_set) if r['writer'] not in gone.get(d, ()) and (not length or ep.within_length(r))
                and (low is None or d != ep.PRESCRIPTIVE or ep.low_kind(r) == low)] for d in DIMS}


def headline_rows() -> dict[str, list[dict]]:
    """The pairs behind the judged headline directions."""
    return {d: r for d, r in pair_rows('ep17', length=True).items() if d in JUDGED and d not in noncandidates('ep17')}


def store_pairs(out, rows, embedder, model_sha256=None) -> dict:
    """Embed every pair text once, the bare statements of the frame pairs included."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    texts = {_key(r[f]): r[f] for r in rows for f in (*POLES, 'plain') if f in r}
    keys = sorted(texts)
    np.save(out / 'pair-vectors.npy', ec.vectors(embedder, [texts[k] for k in keys]))
    (out / 'pair-vectors.json').write_text(json.dumps({
        'model': embedder.model_id, 'keys': keys, 'model_sha256': model_sha256,
        'vectors_sha256': ec.sha256(out / 'pair-vectors.npy')}), encoding='utf-8')
    return {'texts': len(keys)}


def write_headline_pairs(out) -> dict[str, int]:
    """The pairs behind the judged headline directions, one file per dimension, for ``epistemic_anchor --pairs``."""
    folder = Path(out) / 'headline-pairs'
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob('*.jsonl'):
        old.unlink()
    rows = headline_rows()
    for d, r in rows.items():
        (folder / f'{d}.jsonl').write_text(_lines(r), encoding='utf-8')
    return {d: len(r) for d, r in rows.items()}


def check_vectors(paths, embedder, count: int = CHECKED) -> dict[str, float]:
    """Lowest cosine of evenly spaced stored vectors with a fresh embedding of the same text, per unit type."""
    out = {}
    for kind in KINDS:
        store = np.load(Path(paths['vectors']) / f'vectors-{kind}.npy', mmap_mode='r')
        at = sorted(set(np.linspace(0, len(store) - 1, count).astype(int).tolist()))
        wanted = set(at)
        texts = [u['text'] for i, u in enumerate(ec.read_jsonl(Path(paths['units']) / f'units-{kind}.jsonl')) if i in wanted]
        out[kind] = float((ec.vectors(embedder, texts) * store[at]).sum(axis=1).min())
        if out[kind] < 0.9999:
            raise SystemExit(f'refused: a stored {kind} vector does not match its text')
    return out


class PairVectors:
    """Vectors of the pair texts of several run folders."""

    def __init__(self, *folders):
        self.metas = [json.loads((Path(f) / 'pair-vectors.json').read_text()) for f in folders]
        self._data = np.concatenate([np.load(Path(f) / 'pair-vectors.npy') for f in folders])
        self._row = {k: i for i, k in enumerate(k for m in self.metas for k in m['keys'])}

    def diffs(self, rows, poles=POLES) -> np.ndarray:
        a, b = ([self._row[_key(r[f])] for r in rows] for f in poles)
        return self._data[a].astype(float) - self._data[b].astype(float)


def direction_table(diffs, rows) -> dict[str, np.ndarray]:
    """Named directions of one dimension: all pairs, halves, writers, and writer with generation."""
    writer, seed = (np.array([r[k] for r in rows]) for k in ('writer', 'seed'))
    table = {'full': ed.direction(diffs)}
    for s in range(ed.SEEDS):
        a, b = ed.split_halves(len(diffs), s)
        table[f'half:{s}:a'], table[f'half:{s}:b'] = ed.direction(diffs[a]), ed.direction(diffs[b])
    for w in np.unique(writer):
        table[f'writer:{w}'] = ed.direction(diffs[writer == w])
        for s in np.unique(seed[writer == w]):
            table[f'seed:{w}:{s}'] = ed.direction(diffs[(writer == w) & (seed == s)])
    return table


def _compared(table) -> dict[str, list[tuple[str, str]]]:
    """Pairs of direction names that share no contrast pair."""
    writers, single = ([k for k in table if k.startswith(p)] for p in ('writer:', 'seed:'))
    two = list(combinations(single, 2))
    same = [(a, b) for a, b in two if a.split(':')[1] == b.split(':')[1]]
    return {'split_half': [(f'half:{s}:a', f'half:{s}:b') for s in range(ed.SEEDS) if f'half:{s}:a' in table],
            'between_writers': list(combinations(writers, 2)), 'between_seeds': same,
            'single_generations': two, 'single_generations_of_two_writers': [p for p in two if p not in same]}


def _low_mid(values) -> dict:
    return {'min': float(np.min(values)), 'median': float(np.median(values))} if len(values) else {
        'min': float('nan'), 'median': float('nan')}


def leakage_ratio(diffs: dict) -> dict[str, dict[str, float]]:
    """{dimension: {other: how far the other contrast moves this score, as a share of its own contrast}}."""
    means = {d: v.mean(axis=0) for d, v in diffs.items()}
    return {d: {o: float(abs(m @ ed.direction(diffs[d])) / (means[d] @ ed.direction(diffs[d])))
                for o, m in means.items() if o != d} for d in diffs}


def pair_report(dim, rows, diffs, version) -> dict:
    """Figures on the pairs of one dimension; nothing here touches the corpus."""
    writer = np.array([r['writer'] for r in rows])
    table, zero = direction_table(diffs, rows), np.zeros_like(diffs)
    held = ed.held_out(diffs, zero, writer)
    m = [[em.score(r[f], version)[dim]['score'] for r in rows] for f in POLES]
    words = {f: [len(r[f].split()) for r in rows] for f in POLES}
    return {'pairs': len(rows), 'mean_words': {f[5:]: float(np.mean(w)) for f, w in words.items()},
            'high_longer': float(np.mean(np.array(words['pole_high']) > words['pole_low'])),
            'cosines': {k: _low_mid([table[a] @ table[b] for a, b in v]) for k, v in _compared(table).items()},
            'held_out_direction': held | {'mean': float(np.mean(list(held.values()))),
                                          'null_mean': ed.held_out_null(diffs, zero, writer)},
            'markers_on_pairs': ed.marker_pairs(*m),
            'low_without_name_or_number': {w: float(np.mean([not ep.name_or_number(r['pole_low']) for r in rows
                                                             if r['writer'] == w])) for w in np.unique(writer)}}


# --- units ------------------------------------------------------------------------------------------

def load_numbers(units, versions=(LEXICON,)) -> dict:
    """Streamed numbers per sentence. ``keep``: first occurrence of its text; ``area``: number per document;
    ``row``: {sentence id: row}; ``counts``: matches per dimension, [0] high and [1] low pole; ``wide``: a word of its wide
    family; ``cues``: the modals of ``CUES``; ``definite``: the, this or that."""
    meta = json.loads((Path(units) / 'units.json').read_text())
    n = meta['units'][UNIT]
    counts = {v: np.zeros((2, n, len(em.dimensions(v))), np.float32) for v in versions}
    wide = {v: np.zeros((n, len(em.dimensions(v))), bool) for v in versions}
    cues = np.zeros((n, len(CUES)), bool)
    doc, words, pos = np.zeros(n, int), np.zeros(n, int), np.zeros(n)
    keep, usable, sentence, first, definite = (np.zeros(n, bool) for _ in range(5))
    seen, areas, area, row = set(), {}, np.zeros(meta['documents'], int), {}
    for i, u in enumerate(ec.read_jsonl(Path(units) / f'units-{UNIT}.jsonl')):
        text = u['text']
        for v in versions:
            for j, pair in enumerate(em.tally(text, v).values()):
                counts[v][:, i, j] = pair
            for d, found in em.wide(text, v).items():
                wide[v][i, DIMS.index(d)] = found
        cues[i] = [bool(p.search(text)) for p in CUES.values()]
        key = hashlib.sha256(' '.join(text.split()).encode()).digest()[:16]
        keep[i] = key not in seen
        seen.add(key)
        row[u['members'][0]] = i
        doc[i], pos[i], words[i], usable[i] = u['doc'], u['pos'], len(text.split()), not ex.is_debris(text)
        sentence[i], first[i], definite[i] = not ex.is_non_sentence(text), bool(FIRST_PERSON.search(text)), bool(DETERMINER.search(text))
        area[u['doc']] = areas.setdefault(u['area'], len(areas))
    return {'counts': counts, 'wide': wide, 'cues': cues, 'doc': doc, 'pos': pos, 'words': words, 'keep': keep, 'usable': usable,
            'sentence': sentence, 'first_person': first, 'definite': definite, 'area': area, 'row': row, 'members': np.arange(n)[:, None]}


def load_windows(units, kind, nums) -> dict:
    """Numbers per window from those of its member sentences, so that no marker is matched across a boundary."""
    members, keep, seen = [], [], set()
    for u in ec.read_jsonl(Path(units) / f'units-{kind}.jsonl'):
        members.append([nums['row'][m] for m in u['members']])
        key = hashlib.sha256(' '.join(u['text'].split()).encode()).digest()[:16]
        keep.append(key not in seen)
        seen.add(key)
    members = np.array(members)
    return {'counts': {v: c[:, members].sum(axis=2) for v, c in nums['counts'].items()}, 'members': members,
            'wide': {v: w[members].any(axis=1) for v, w in nums['wide'].items()},
            'doc': nums['doc'][members[:, 0]], 'words': nums['words'][members].sum(axis=1),
            'pos': nums['pos'][members].mean(axis=1), 'keep': np.array(keep), 'area': nums['area']}


def project(vectors, kind, matrix, keep=None) -> np.ndarray:
    """Scores of the kept units (rows) on the directions (rows of ``matrix``), block by block."""
    store = np.load(Path(vectors) / f'vectors-{kind}.npy', mmap_mode='r')
    keep = np.ones(len(store), bool) if keep is None else keep
    matrix = np.asarray(matrix, np.float32).T
    out, at = np.empty((int(keep.sum()), matrix.shape[1]), np.float32), 0
    for i in range(0, len(store), BLOCK):
        got = np.asarray(store[i:i + BLOCK])[keep[i:i + BLOCK]] @ matrix
        out[at:at + len(got)] = got
        at += len(got)
    return out


def components(vectors, kind, keep, count: int = COMPONENTS) -> np.ndarray:
    """Scores of the kept units on the first principal components of their vectors."""
    store = np.load(Path(vectors) / f'vectors-{kind}.npy', mmap_mode='r')
    total, square, n = np.zeros(store.shape[1]), np.zeros((store.shape[1],) * 2), int(keep.sum())
    for i in range(0, len(store), BLOCK):
        part = np.asarray(store[i:i + BLOCK])[keep[i:i + BLOCK]].astype(float)
        total += part.sum(axis=0)
        square += part.T @ part
    mean = total / n
    _, axes = np.linalg.eigh(square / n - np.outer(mean, mean))
    top = axes[:, ::-1][:, :count]
    return project(vectors, kind, top.T, keep).astype(float) - mean @ top


def wordings(units, version: int = LEXICON) -> dict[str, list[str]]:
    """{capped family: its marked stretches over the sentences without exact duplicates}."""
    names = em.wording_cap(version)['families']
    seen, out = set(), {f: [] for f in names}
    for u in ec.read_jsonl(Path(units) / f'units-{UNIT}.jsonl'):
        text = ' '.join(u['text'].split())
        key = hashlib.sha256(text.encode()).digest()[:16]
        if key not in seen:
            seen.add(key)
            for m in em.matches(text, version):
                if m['family'] in out:
                    out[m['family']].append(text[m['start']:m['end']])
    return out


def family_account(units, version: int = LEXICON) -> dict:
    """See the definition ``cancelled_hits``; one pass over the sentences, only counts are held."""
    out = {f['id']: {'hits': 0, 'cancelled': 0, 'sentences_with_cancelled': 0} for f in em.families(version)}
    seen, touched = set(), 0
    for u in ec.read_jsonl(Path(units) / f'units-{UNIT}.jsonl'):
        text = ' '.join(u['text'].split())
        key = hashlib.sha256(text.encode()).digest()[:16]
        if key in seen:
            continue
        seen.add(key)
        for m in em.matches(text, version):
            out[m['family']]['hits'] += 1
        gone = em.cancelled(text, version)
        touched += bool(gone)
        for f, n in gone.items():
            out[f]['cancelled'] += n
            out[f]['sentences_with_cancelled'] += 1
    return {'sentences': len(seen), 'sentences_with_cancelled': touched, 'families': out}


# --- reading the markers ----------------------------------------------------------------------------

def marker_sample(units, seed: int, count: int = 30, names=None) -> tuple[dict, dict]:
    """Seeded reservoir samples for the reads before the freeze: ({family: hits}, {dimension: units}).

    Hits: one entry per counted match of a family, over all sentences without exact duplicates. Units:
    sentences with no marker of the dimension that are not conversion debris. Only samples are held."""
    hits = {f['id']: [] for f in em.families(LEXICON) if not names or f['id'] in names}
    free, seen, total = {d: [] for d in DIMS}, set(), dict.fromkeys((*hits, *DIMS), 0)
    rng = {k: np.random.default_rng([seed, i]) for i, k in enumerate((*hits, *DIMS))}

    def offer(pool, key, entry):
        total[key] += 1
        if len(pool) < count:
            pool.append(entry)
        elif (j := int(rng[key].integers(total[key]))) < count:
            pool[j] = entry

    for i, u in enumerate(ec.read_jsonl(Path(units) / 'units-sentence.jsonl')):
        text = ' '.join(u['text'].split())
        key = hashlib.sha256(text.encode()).digest()[:16]
        if key in seen:
            continue
        seen.add(key)
        found = em.matches(text, LEXICON)
        for m in found:
            if m['family'] in hits:
                offer(hits[m['family']], m['family'], {'unit': i, 'text': text, **{k: m[k] for k in ('start', 'end')}})
        if not ex.is_debris(text):
            for d in set(DIMS) - {m['dimension'] for m in found}:
                offer(free[d], d, {'unit': i, 'text': text})
    return ({k: {'total': total[k], 'sample': v} for k, v in hits.items()},
            {} if names else {k: {'total': total[k], 'sample': v} for k, v in free.items()})


# --- analysis ---------------------------------------------------------------------------------------

def axes_of(nums, version) -> dict[str, dict]:
    """Marker side of each dimension on the kept units: score and groups."""
    names = em.dimensions(version)
    h, low = (c[nums['keep']].astype(float) for c in nums['counts'][version])
    s = em.graded(h, low)['score']
    axes = {d: {'m': s[:, i], 'high': s[:, i] > 0, 'low': s[:, i] < 0, 'free': (h[:, i] == 0) & (low[:, i] == 0)}
            for i, d in enumerate(names)}
    axes[ep.FRAME]['free'] &= h[:, names.index(ep.STANCE)] == 0  # another's stance is a frame as well
    for i, d in enumerate(names):
        axes[d]['marked'] = ~axes[d]['free']  # a word of the wide family marks nothing
        axes[d]['free'] = axes[d]['free'] & ~nums['wide'][version][nums['keep'], i]
    return axes


def _decile(d, axis, words, doc, top: bool) -> dict:
    cut = np.quantile(d, 0.9 if top else 0.1)
    at = d >= cut if top else d <= cut
    return {'median_words': float(np.median(words[at])), 'marker_free': float(axis['free'][at].mean()),
            'three_largest_documents': float(np.sort(np.bincount(doc[at]))[-3:].sum() / at.sum())}


def analyse_axis(axis, scores, shuffled, floor, nums, draws) -> dict:
    """All figures of one dimension that need no other dimension.

    ``scores``: {direction name: D per kept sentence}; ``shuffled``, ``floor``: D per sentence and null draw."""
    keep, area = nums['keep'], nums['area']
    doc, m, d = nums['doc'][keep], axis['m'], scores['full'].astype(float)
    marked = axis['marked']
    only = es.spearman(m[marked], d[marked]) if marked.any() else float('nan')
    boot_only = (es.bootstrap_spearman(m[marked], d[marked], doc[marked], draws) if marked.any()
                 else np.full(len(draws), np.nan))
    per_doc = es.per_document(m, d, doc)
    unit_area = area[doc]
    per_area = [es.spearman(m[unit_area == a], d[unit_area == a]) for a in np.unique(unit_area)
                if (unit_area == a).sum() >= LEAST]
    null, rand = (es.signed_summary(es.spearman_columns(m[:, None], x)[0]) for x in (shuffled, floor))
    return {
        'n': len(m), 'marker_coverage': float(marked.mean()), 'marked_high': int(axis['high'].sum()),
        'marked_low': int(axis['low'].sum()), 'marker_free': int(axis['free'].sum()),
        'agreement': {
            'spearman': es.spearman(m, d), 'null': null['mean_abs'],
            'docs_positive_share': float((per_doc > 0).sum() / len(area)), 'marked_only': only,
            'marked_only_ci': es.interval(boot_only), 'within_document': float(np.nanmedian(per_doc)),
            'lowest_area': float(np.nanmin(per_area)) if per_area else float('nan'),
            'null_signed': null, 'random_floor': rand},
        'deciles': {'top': _decile(d, axis, nums['words'][keep], doc, True),
                    'bottom': _decile(d, axis, nums['words'][keep], doc, False)}}


def without_length(d, nums) -> np.ndarray:
    """What is left of a score after the log of the word count and one constant per document."""
    keep = nums['keep']
    return es.residual(d, np.log(np.maximum(nums['words'][keep], 1))[:, None], nums['doc'][keep])


def pole_report(axis, d, nums, draws) -> dict:
    groups = {'high_vs_free': ('high', 'free'), 'free_vs_low': ('free', 'low'), 'high_vs_low': ('high', 'low')}
    doc, rest, out = nums['doc'][nums['keep']], without_length(d, nums), {}
    for k, (a, b) in groups.items():
        got, left = (es.auc_report(x, axis[a], axis[b], doc, nums['area'], draws, LEAST)[0] for x in (d, rest))
        out[k] = got | {'removed': {f: left[f] for f in ('auc', 'ci', 'within_document', 'within_document_ci')}}
    return out


def length_class(words) -> np.ndarray:
    return np.floor(np.log(np.maximum(words, 1)) / np.log(LENGTH_STEP)).astype(int)


def length_matched(axis, d, nums, draws) -> dict:
    """See the definition of the same name."""
    doc, words, out = nums['doc'][nums['keep']], nums['words'][nums['keep']], {}
    cell = length_class(words)
    for k, (a, b) in {'high_vs_free': ('high', 'free'), 'free_vs_low': ('free', 'low')}.items():
        marked, pos, neg = axis['high' if k == 'high_vs_free' else 'low'], axis[a], axis[b]
        if not marked.any():
            out[k] = None
            continue
        value, boot = es.within_auc(d, pos, neg, doc, draws, cell)
        place = doc.astype(np.int64) * 1000 + cell
        out[k] = {'auc': value, 'ci': es.interval(boot), 'n': int(marked.sum()),
                  'matched': float(np.isin(place[marked], place[axis['free']]).mean()),
                  'median_words_marked': float(np.median(words[marked])), 'median_words_free': float(np.median(words[axis['free']]))}
    return out


def group_table(axes, full, doc, draws) -> dict[str, dict]:
    """{direction: {(dimension, pole): AUC inside documents against the marker-free of that dimension, with draws and size}}."""
    out = {}
    for d in full:
        out[d] = {}
        for o, axis in axes.items():
            for pole in ('high', 'low'):
                if (n := int(axis[pole].sum())) >= LEAST:
                    value, boot = es.within_auc(full[d], axis[pole], axis['free'], doc, draws)
                    out[d][o, pole] = {'auc': value, 'boot': boot, 'n': n}
    return out


def coverage_margins(table, rivals, least: int = LEAST_GROUP) -> dict[str, dict | None]:
    """{dimension: the column and the row margin of the definition ``two_rules``}; None without groups of ``least``."""
    out = {}
    for d in rivals:
        mine = [(g, 1 if g[1] == 'high' else -1) for g, v in table[d].items() if g[0] == d and v['n'] >= least]
        column = [(g[0], table[d][g]) for g, v in table[d].items() if g[0] != d and g[0] in rivals and v['n'] >= least]
        row = [(o, table[o][g]) for o in rivals if o != d for g, _ in mine]
        if not mine or not column:
            out[d] = None
            continue
        own = max(sign * (table[d][g]['auc'] - .5) for g, sign in mine)
        own_boot = np.max([sign * (table[d][g]['boot'] - .5) for g, sign in mine], axis=0)
        out[d] = {}
        for name, others in (('margin', column), ('row_margin', row)):
            other, worst = max(others, key=lambda x: abs(x[1]['auc'] - .5))
            most = np.max([np.abs(v['boot'] - .5) for _, v in others], axis=0)
            out[d][name] = {'own': float(own), 'largest_other': float(worst['auc'] - .5), 'other': other,
                            'value': float(own - abs(worst['auc'] - .5)), 'ci': es.interval(own_boot - most)}
    return out


def coverage_free(axes, full, doc, draws, own=None, least: int = LEAST_GROUP) -> dict[str, dict]:
    """{direction: groups of every dimension inside documents, and whether its own or another's stand further out}.

    ``own``: the directions wanted, default all of ``full``; ``least``: the smallest group that counts in the comparison."""
    out = {}
    for d in own or full:
        groups, mine, others = {}, [], []
        for o, axis in axes.items():
            for pole, sign in (('high', 1), ('low', -1)):
                if axis[pole].sum() < LEAST:
                    continue
                value, boot = es.within_auc(full[d], axis[pole], axis['free'], doc, draws)
                groups[f'{o} {pole}'] = {'auc': value, 'ci': es.interval(boot), 'n': int(axis[pole].sum())}
                if axis[pole].sum() < least:
                    continue
                (mine if o == d else others).append((
                    sign * (value - .5) if o == d else abs(value - .5),
                    sign * (boot - .5) if o == d else np.abs(boot - .5), f'{o} {pole}'))
        entry = {'groups': groups, 'reads': 'too few', 'own_minus_other': None, 'least': least}
        if mine and others:
            best, other = max(mine, key=lambda g: g[0]), max(others, key=lambda g: g[0])
            gap = np.max([g[1] for g in mine], axis=0) - np.max([g[1] for g in others], axis=0)
            lo, hi = es.interval(gap)
            entry |= {'reads': 'own' if lo > 0 else 'another' if hi < 0 else 'unclear', 'own': best[2], 'other': other[2],
                      'own_minus_other': {'value': best[0] - other[0], 'ci': (lo, hi)}}
        out[d] = entry
    return out


def stability_report(scores) -> dict:
    """``scores``: {direction name: D per sentence} of one dimension."""
    out = {}
    for k, pairs in _compared(scores).items():
        got = {f'{a}~{b}': es.spearman(scores[a], scores[b]) for a, b in pairs}
        out[k] = _low_mid(list(got.values())) | (got if k != 'split_half' else {})
    return out


def cross_report(axes, full, diffs, doc, draws, noncandidates=(ep.STANCE,), judged=JUDGED) -> tuple[dict, dict]:
    """({dimension: both margins, score correlation, pair leakage, and all four without failing directions},
    the matrices behind them). See the definitions ``margins`` and ``fails_itself``. A judged dimension also has ``judged_only``: the
    four with only the other judged ones as rivals."""
    names, k = list(axes), len(axes)
    columns = np.column_stack([*(axes[d]['m'] for d in names), *(full[d] for d in names)])
    point = es.spearman_columns(columns, columns)
    boot = es.bootstrap_cross(columns, doc, draws)
    ratio = leakage_ratio(diffs)

    def against(i, others):
        own, own_boot, entry = point[i, k + i], boot[:, i, k + i], {}

        def largest(line, lines):
            values = line[others]
            at = int(np.argmax(np.abs(np.nan_to_num(values))))
            return {'largest_other': float(values[at]), 'other': names[others[at]]}, np.abs(lines[:, others]).max(axis=1)

        for name, line, lines in (('margin', point[:k, k + i], boot[:, :k, k + i]),
                                  ('row_margin', point[i, k:], boot[:, i, k:])):
            found, most = largest(line, lines)
            entry[name] = {'own': float(own), **found, 'value': float(own - abs(found['largest_other'])),
                           'ci': es.interval(own_boot - most)}
        found, most = largest(point[k + i, k:], boot[:, k + i, k:])
        entry['score_correlation'] = found | {'ci': es.interval(most)}
        worst = max((names[j] for j in others), key=lambda o: ratio[names[i]][o])
        entry['pair_leakage'] = {'largest': ratio[names[i]][worst], 'other': worst}
        return entry

    out = {d: against(i, [j for j in range(k) if j != i]) for i, d in enumerate(names)}
    failing = [d for d in names if d in noncandidates
               or not (out[d]['margin']['ci'][0] > 0 and out[d]['row_margin']['ci'][0] > 0)]
    for i, d in enumerate(names):
        rest = [j for j, o in enumerate(names) if j != i and o not in failing]
        rivals = [j for j, o in enumerate(names) if j != i and o in judged and d in judged]
        out[d] |= {'agreement': {'spearman': float(point[i, k + i]), 'ci': es.interval(boot[:, i, k + i])},
                   'fails_itself': d in failing, 'without_failing': against(i, rest) if rest else None,
                   'judged_only': against(i, rivals) if rivals else None}
    return out, {'ids': names, 'failing': failing, 'marker_by_direction': point[:k, k:].tolist(),
                 'score_correlation': point[k:, k:].tolist(), 'marker_by_marker': point[:k, :k].tolist(),
                 'pair_leakage_ratio': ratio, 'pair_leakage_share': ed.leakage_matrix(diffs)}


CONDITIONS = ('column', 'row', 'score', 'leakage', 'writers', 'generations')


def conditions(r) -> dict[str, tuple[bool, str]]:
    """The six conditions of ``distinct``: whether each holds, and its figures."""
    single, writers = r['stability']['single_generations'], r['stability']['between_writers']['min']
    col, row, score, leak = r['margin'], r['row_margin'], r['score_correlation'], r['pair_leakage']
    return {
        'column': (col['ci'][0] > 0, f"column margin {col['value']:.3f}, lower bound {col['ci'][0]:.3f}"),
        'row': (row['ci'][0] > 0, f"row margin {row['value']:.3f}, lower bound {row['ci'][0]:.3f}"),
        'score': (score['ci'][1] < SCORE_CEILING, f"largest score correlation {score['largest_other']:.3f} with "
                  f"{score['other']}, upper bound {score['ci'][1]:.3f}"),
        'leakage': (leak['largest'] < LEAK_CEILING, f"largest pair leakage {leak['largest']:.3f} from {leak['other']}"),
        'writers': (writers >= WRITER_FLOOR, f'lowest between-writer correlation {writers:.3f}') if np.isfinite(writers)
                   else (True, 'one writer only, agreement between writers untested'),
        'generations': (single['median'] >= WRITER_FLOOR and single['min'] > 0,
                        f"between single generations lowest {single['min']:.3f}, median {single['median']:.3f}")}


def pole_measured(pole) -> bool:
    return pole['ci'][0] > 0.5 and pole['within_document_ci'][0] > 0.5


def shape_of(report, skip=(), candidate=True) -> dict:
    """The frozen ``shape`` rule with the conditions that failed; ``skip``: conditions left out."""
    high, low = (pole_measured(report['poles'][k]) for k in ('high_vs_free', 'free_vs_low'))
    got = conditions(report)
    failed = [k for k, (holds, _) in got.items() if not holds and k not in skip]
    shape = ('not_distinct' if failed or not candidate or not (high or low) else 'two_sided' if high and low
             else 'one_sided_high' if high else 'one_sided_low')
    words = [f'{k} pole {"" if v else "not "}measured' for k, v in (('high', high), ('low', low))]
    words += [f'{text} ({"holds" if holds else "fails"})' for k, (holds, text) in got.items() if k not in skip]
    if not candidate:
        words.insert(0, 'no candidate')
    return {'shape': shape, 'reason': '; '.join(words), 'failed': failed, 'high': high, 'low': low}


def shapes_of(reports, skip=(), gone=()) -> dict[str, dict]:
    """``gone``: dimensions that are no candidates."""
    return {d: shape_of(r, skip, d not in gone) for d, r in reports.items()}


UNTESTED = {'value': float('nan'), 'ci': (float('nan'), float('nan')), 'own': float('nan'), 'largest_other': float('nan'), 'other': 'none'}


def answers(reports, table, gone=(), judged=JUDGED) -> dict[str, dict]:
    """The shapes by both rules, with the judged dimensions and with all as rivals; see the definition ``two_rules``."""
    def new(base, rivals):
        found = coverage_margins(table, rivals)
        return {d: r | (found[d] or {'margin': UNTESTED, 'row_margin': UNTESTED}) for d, r in base.items()}
    four = {d: reports[d] | reports[d]['judged_only'] for d in judged}
    return {'old_judged': shapes_of(four, gone=gone), 'new_judged': shapes_of(new(four, judged), gone=gone),
            'old_six': shapes_of(reports, gone=gone), 'new_six': shapes_of(new(reports, tuple(reports)), gone=gone)}


def pole_states(poles) -> dict[str, dict]:
    """{dimension: {pole: its marker families and state}}; see the definition ``poles``. ``poles``: {dimension: pole report}."""
    out = {}
    for d, p in poles.items():
        out[d] = {}
        for pole, k in (('high', 'high_vs_free'), ('low', 'free_vs_low')):
            names = [f['id'] for f in em.families(LEXICON) if (f['dimension'], f['pole']) == (d, pole)]
            out[d][pole] = {'families': names, 'state': 'declared absent' if not names else 'measured' if pole_measured(p[k]) else 'not measured'}
    return out


def judge(vectors, nums, axes, rows, diffs, draws, gone=(), halves=True) -> tuple[dict, dict, dict, dict]:
    """({dimension: what the rule needs}, matrices, {dimension: D per direction}, {dimension: directions})."""
    names = list(axes)
    tables = {d: direction_table(diffs[d], rows[d]) for d in names}
    if not halves:
        tables = {d: {k: v for k, v in t.items() if not k.startswith('half')} for d, t in tables.items()}
    scores = {}
    for d in names:
        got = project(vectors, UNIT, np.stack(list(tables[d].values())), nums['keep'])
        scores[d] = {k: got[:, i] for i, k in enumerate(tables[d])}
    full = {d: scores[d]['full'].astype(float) for d in names}
    reports, matrices = cross_report(axes, full, diffs, nums['doc'][nums['keep']], draws, gone)
    for d in names:
        reports[d] |= {'poles': pole_report(axes[d], full[d], nums, draws), 'length_matched': length_matched(axes[d], full[d], nums, draws),
                       'stability': stability_report(scores[d])}
    return reports, matrices, scores, tables


def left_out(vectors, nums, axes, rows, diffs, draws, gone=()) -> dict[str, dict]:
    """Shapes of the headline set without one writer and without one generation number."""
    out = {}
    cases = [(f, v) for f in ('writer', 'seed') for v in sorted({r[f] for mine in rows.values() for r in mine}, key=str)]
    for field, value in cases:
        mask = {d: np.array([r[field] != value for r in rows[d]]) for d in axes}
        part = {d: [r for r, k in zip(rows[d], mask[d]) if k] for d in axes}
        got, _, scores, _ = judge(vectors, nums, axes, part, {d: diffs[d][mask[d]] for d in axes}, draws, gone, halves=False)
        table = group_table(axes, {d: scores[d]['full'].astype(float) for d in axes}, nums['doc'][nums['keep']], draws)
        shapes = answers(got, table, gone)
        out[f'without {"generation" if field == "seed" else "writer"} {value}'] = {
            d: {rule: per[d] for rule, per in shapes.items() if d in per}
               | {'pole_auc': [got[d]['poles'][p]['auc'] for p in ('high_vs_free', 'free_vs_low')]} for d in axes}
    return out


# --- deletion check ---------------------------------------------------------------------------------

def cut(text: str, spans) -> str:
    for start, end in sorted(spans, reverse=True):
        text = text[:start] + ' ' + text[end:]
    return ' '.join(text.split())


def deleted_and_control(text: str, dimension: str, high: bool, rng) -> tuple[str, str]:
    """The text without the counted matches of one pole, and without as many random other words."""
    spans = [(m['start'], m['end']) for m in em.matches(text, LEXICON)
             if m['dimension'] == dimension and m['high'] == high]
    words = [m.span() for m in re.finditer(r'\S+', text)]
    hit = [w for w in words if any(w[0] < e and s < w[1] for s, e in spans)]
    rest = [w for w in words if w not in hit]
    take = rng.permutation(len(rest))[:min(len(hit), len(rest))]
    return cut(text, spans), cut(text, [rest[i] for i in take])


def deletion_check(paths, nums, axes, directions: dict, embedder, count: int = DELETIONS) -> dict:
    """Per set, dimension and pole: share of the marker gap that goes with the markers, and with random words.

    ``directions``: {set: {dimension: unit vector}}. Texts of at most ``count`` sentences per pole are held."""
    kept = np.flatnonzero(nums['keep'])
    picks = {}
    for j, d in enumerate(axes):
        for p in ('high', 'low'):
            pool = np.flatnonzero(axes[d][p] & nums['usable'][kept])
            if len(pool):
                picks[d, p] = np.sort(np.random.default_rng([BOOT_SEED, j, p == 'high']).permutation(pool)[:count])
    wanted = {int(kept[i]) for rows in picks.values() for i in rows}
    texts = {i: u['text'] for i, u in enumerate(ec.read_jsonl(Path(paths['units']) / f'units-{UNIT}.jsonl')) if i in wanted}
    full = {s: project(paths['vectors'], UNIT, np.stack([per[d] for d in axes]), nums['keep']).astype(float)
            for s, per in directions.items()}
    out = {s: {d: {} for d in axes} for s in directions}
    for (d, p), rows in picks.items():
        j, rng = list(axes).index(d), np.random.default_rng([BOOT_SEED, 99, list(axes).index(d)])
        both = [deleted_and_control(texts[int(kept[i])], d, p == 'high', rng) for i in rows]
        got = ec.vectors(embedder, [x for pair in both for x in pair])
        for s, per in directions.items():
            new = (got @ per[d]).reshape(-1, 2)
            old, free = full[s][rows, j].mean(), full[s][axes[d]['free'], j].mean()
            out[s][d][p] = {'sentences': len(rows), 'gap': float(old - free),
                            'closed_by_deletion': float((old - new[:, 0].mean()) / (old - free)),
                            'closed_by_random_words': float((old - new[:, 1].mean()) / (old - free))}
        print('deletion', d, p, flush=True)
    return out


def entanglement(vectors, kind, nums, axes, full) -> dict:
    keep = nums['keep']
    pcs, doc = components(vectors, kind, keep), nums['doc'][keep]
    covariates = np.column_stack([pcs, np.log(np.maximum(nums['words'][keep], 1))])
    A = np.column_stack([np.ones(len(pcs)), pcs])
    out = {}
    for name, d in full.items():
        rest = d - A @ np.linalg.lstsq(A, d, rcond=None)[0]
        left = es.residual(d, covariates, doc)
        out[name] = {'explained_by_components': float(1 - rest.var() / d.var()),
                     'agreement_left': es.spearman(axes[name]['m'], left),
                     'correlation_with_length': es.spearman(nums['words'][keep], d)}
    return out


# --- several unit types -------------------------------------------------------------------------------

def common_units(nums: dict) -> dict[str, np.ndarray]:
    """{type: units to compare}: all types then cover exactly the same sentences.

    A sentence stays when a kept unit of every type holds it, a unit when all its sentences stay; repeated,
    because a window that falls can leave a sentence uncovered."""
    masks = {k: n['keep'].copy() for k, n in nums.items()}
    size = len(nums[UNIT]['keep'])
    while True:
        cover = np.ones(size, bool)
        for k, n in nums.items():
            held = np.zeros(size, bool)
            held[n['members'][masks[k]].ravel()] = True
            cover &= held
        new = {k: masks[k] & cover[n['members']].all(axis=1) for k, n in nums.items()}
        if all((new[k] == masks[k]).all() for k in nums):
            return masks
        masks = new


def coherence(members, unit_z, sentence_z) -> tuple[np.ndarray, np.ndarray]:
    """(share of member pairs on opposite sides, distance of the unit from its members' mean) per unit with
    two or more members; units with one member are ignored. ``members``: rows of sentences."""
    if members.shape[1] < 2:
        return np.empty(0), np.empty(0)
    z = sentence_z[members]
    mixed = [(np.maximum(z[:, i], z[:, j]) > MIXED_Z) & (np.minimum(z[:, i], z[:, j]) < -MIXED_Z)
             for i, j in combinations(range(members.shape[1]), 2)]
    return np.mean(mixed, axis=0), np.abs(unit_z - z.mean(axis=1))


def _random_pairs(doc, rows, seed) -> np.ndarray:
    """One random partner from the same document per sentence of ``rows``."""
    rng, out = np.random.default_rng(seed), []
    for d in np.unique(doc[rows]):
        mine = rows[doc[rows] == d]
        if len(mine) > 1:
            out.append(np.column_stack([mine, np.roll(rng.permutation(mine), 1)]))
    pairs = np.concatenate(out)
    return pairs[pairs[:, 0] != pairs[:, 1]]


def member_means(members, sentence_scores) -> np.ndarray:
    """The unit control: per unit the mean of the scores of its member sentences; no vector of the unit is in it."""
    return sentence_scores[members].mean(axis=1)


def effects(boot, control) -> dict:
    """{measure: {type: draws of the figure minus those of its control}}; the sentence is its own control, so 0."""
    return {m: {t: v - control[m][t] for t, v in per.items()} for m, per in boot.items()}


def compare_units(boot, margin: float = UNIT_MARGIN) -> dict:
    """``boot``: {measure: {type: draws}}. The frozen rule ``unit_comparison``: favoured type or None."""
    types = list(next(iter(boot.values())))
    table, better = [], {t: [] for t in types}
    for a, b in combinations(types, 2):
        ci = {m: es.interval(per[a] - per[b]) for m, per in boot.items()}
        table += [{'measure': m, 'a': a, 'b': b, 'difference_ci': list(v)} for m, v in ci.items()]
        for x, y, lows, highs in ((a, b, [v[0] for v in ci.values()], [v[1] for v in ci.values()]),
                                  (b, a, [-v[1] for v in ci.values()], [-v[0] for v in ci.values()])):
            if max(lows) > margin and min(highs) >= 0:
                better[x].append(y)
    best = [t for t in types if len(better[t]) == len(types) - 1]
    return {'favoured': best[0] if best else None, 'better_than': better, 'differences': table}


def unit_comparison(paths, sentence, rows, diffs, draws, gone=()) -> dict:
    """Sentence and windows on the sentences all of them cover; see the definition of the same name.

    ``gone``: dimensions that are not measurable and take no part."""
    nums = {k: sentence if k == UNIT else load_windows(paths['units'], k, sentence) for k in KINDS}
    masks, dims = common_units(nums), [d for d in CANDIDATES if d not in gone]
    boot, control = ({'pole_auc': {}, 'stability': {}} for _ in range(2))
    tables = {d: {k: v for k, v in direction_table(diffs[d], rows[d]).items()
                  if k == 'full' or k.startswith('writer:')} for d in dims}
    own = {d: project(paths['vectors'], UNIT, np.stack(list(tables[d].values()))).astype(float) for d in dims}
    at_sentence, out = {}, {}
    for kind in KINDS:
        part = nums[kind] | {'keep': masks[kind]}
        axes, doc, per = axes_of(part, LEXICON), part['doc'][masks[kind]], {}
        members = part['members'][masks[kind]]
        for d in dims:
            got = project(paths['vectors'], kind, np.stack(list(tables[d].values())), masks[kind]).astype(float)
            score, axis = dict(zip(tables[d], got.T)), axes[d]
            mean = dict(zip(tables[d], member_means(members, own[d]).T))
            pairs = _compared(score)['between_writers']
            marked = axis['marked']

            def figures(x):
                auc, auc_boot = es.within_auc(x['full'], axis['high'], axis['free'], doc, draws)
                steady = np.min([es.bootstrap_spearman(x[a], x[b], doc, draws) for a, b in pairs], axis=0)
                return (auc, min(es.spearman(x[a], x[b]) for a, b in pairs)), (auc_boot, steady)

            (auc, steady), here = figures(score)
            (auc_control, steady_control), there = ((auc, steady), here) if kind == UNIT else figures(mean)
            z = (score['full'] - score['full'].mean()) / score['full'].std()
            if kind == UNIT:
                at_sentence[d] = np.full(len(masks[UNIT]), np.nan)
                at_sentence[d][masks[UNIT]] = z
            mixed, gap = coherence(members, z, at_sentence[d])
            per[d] = {'units': len(doc), 'marked_high': int(axis['high'].sum()), 'marker_free': int(axis['free'].sum()),
                      'pole_auc': auc, 'pole_auc_ci': es.interval(here[0]), 'stability': steady,
                      'control_pole_auc': auc_control, 'control_stability': steady_control,
                      'agreement': es.spearman(axis['m'], score['full']),
                      'marked_agreement': es.spearman(axis['m'][marked], score['full'][marked]),
                      'mixed_pairs': float(mixed.mean()) if len(mixed) else float('nan'),
                      'mixed_pairs_random': float('nan'),
                      'gap': float(gap.mean()) if len(gap) else float('nan')}
            if kind == UNIT:
                random = _random_pairs(sentence['doc'], np.flatnonzero(masks[UNIT]), BOOT_SEED)
                per[d]['mixed_pairs_random'] = float(coherence(random, np.zeros(len(random)), at_sentence[d])[0].mean())
            per[d]['boot'] = here, there
        for i, measure in enumerate(boot):
            for j, store in enumerate((boot, control)):
                store[measure][kind] = np.mean([per[d]['boot'][j][i] for d in dims], axis=0)
        for d in dims:
            del per[d]['boot']
        out[kind] = per
        print('units', kind, flush=True)
    mean = {k: {m: float(np.mean([per[d][m] for d in dims])) for m in next(iter(per.values()))} for k, per in out.items()}
    covered, effect = int(masks[UNIT].sum()), effects(boot, control)
    return {'sentences_compared': covered, 'sentences_not_compared': int(len(masks[UNIT]) - covered),
            'units_compared': {k: int(v.sum()) for k, v in masks.items()},
            'units_all': {k: len(v) for k, v in masks.items()}, 'dimensions': out, 'mean': mean,
            'measures': {m: {k: {'value': mean[k][m], 'ci': es.interval(boot[m][k]), 'control': mean[k][f'control_{m}'],
                                 'control_ci': es.interval(control[m][k]), 'effect': mean[k][m] - mean[k][f'control_{m}'],
                                 'effect_ci': es.interval(effect[m][k])} for k in KINDS} for m in boot},
            **compare_units(effect), 'rule_of_ep11': compare_units(boot)}


# --- blind reading ------------------------------------------------------------------------------------

def headline(paths, nums) -> tuple[dict, dict, dict, dict, PairVectors]:
    """(axes, full scores, rows, pair differences, pair vectors) of the headline set."""
    pv, rows = PairVectors(*paths['pair_vectors']), pair_rows('ep17', length=True)
    diffs = {d: pv.diffs(r) for d, r in rows.items()}
    got = project(paths['vectors'], UNIT, np.stack([ed.direction(diffs[d]) for d in DIMS]), nums['keep']).astype(float)
    return axes_of(nums, LEXICON), dict(zip(DIMS, got.T)), rows, diffs, pv


def blind_groups(nums, axes, full) -> dict[str, list[tuple[int, str]]]:
    """The seeded draw per dimension; rows count over the kept sentences."""
    return {d: ex.draw_blind(full[d], axes[d]['free'], nums['usable'][nums['keep']], BLIND_SEED + i)
            for i, d in enumerate(DIMS) if d in JUDGED}


def draw(paths) -> int:
    """Write the mixed sentences for the reader: no group, no score, no document."""
    check_freeze(paths)
    nums = load_numbers(paths['units'])
    axes, full, *_ = headline(paths, nums)
    groups, kept, second = blind_groups(nums, axes, full), np.flatnonzero(nums['keep']), []
    texts = _texts(paths['units'], {int(kept[i]) for g in groups.values() for i, _ in g})
    items = [{'dimension': d, 'item': n, 'text': ' '.join(texts[int(kept[i])].split())}
             for d, g in groups.items() for n, (i, _) in enumerate(g)]
    for d, g in groups.items():  # the same items in another order with other numbers
        mine = [x for x in items if x['dimension'] == d]
        second += [{**mine[i], 'item': n} for n, i in enumerate(second_order(d, len(g)))]
    for name, rows in (('blind-items', items), ('blind-items-second', second)):
        (Path(paths['out']) / f'{name}.jsonl').write_text(_lines(rows), encoding='utf-8')
    return len(items)


def second_order(dimension: str, count: int) -> list[int]:
    """Item of the first pass at each place of the second."""
    return np.random.default_rng([SECOND_SEED, DIMS.index(dimension)]).permutation(count).tolist()


def second_labels(out, groups) -> dict[str, list[str]]:
    """The labels of the second pass, in the item order of the first."""
    got, back = read_labels(out, groups, 'blind-labels-second.jsonl'), {}
    for d, labels in got.items():
        back[d] = [''] * len(labels)
        for label, i in zip(labels, second_order(d, len(labels))):
            back[d][i] = label
    return back


def read_labels(out, groups, name: str = 'blind-labels.jsonl') -> dict[str, list[str]]:
    """The complete labels of one pass in its item order, or a refusal."""
    path = Path(out) / name
    rows = list(ec.read_jsonl(path)) if path.exists() else []
    got = {(r['dimension'], r['item']): r['label'] for r in rows}
    want = {(d, n) for d, g in groups.items() for n in range(len(g))}
    if set(got) != want or len(rows) != len(want) or not set(got.values()) <= set(ex.LABELS):
        raise SystemExit(f'refused: {name} is not complete; label the blind items before the run')
    return {d: [got[d, n] for n in range(len(g))] for d, g in groups.items()}


def _texts(units, wanted) -> dict[int, str]:
    return {i: u['text'] for i, u in enumerate(ec.read_jsonl(Path(units) / f'units-{UNIT}.jsonl')) if i in wanted}


# --- output -----------------------------------------------------------------------------------------

def clean(node):
    """Plain JSON values: rounded floats, null for an undefined figure or interval."""
    if isinstance(node, dict):
        return {str(k): clean(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        items = [clean(v) for v in node]
        return None if items and all(v is None for v in items) else items
    if isinstance(node, (float, np.floating)):
        return round(float(node), 4) if np.isfinite(node) else None
    return int(node) if isinstance(node, np.integer) else node


def example_rows(paths, nums, axes, full) -> dict[str, tuple[dict, list[dict]]]:
    """Per dimension: the groups and their records; a second pass over the files fetches the texts."""
    keep = np.flatnonzero(nums['keep'])
    doc, shown = nums['doc'][keep], (nums['usable'] & nums['sentence'])[keep]
    picks = {d: ex.pick(axes[d]['m'], full[d], axes[d]['free'], shown, doc, nums['area'][doc], BOOT_SEED + j)
             for j, d in enumerate(DIMS)}
    wanted = {int(keep[i]) for p in picks.values() for g in p.values() for i in g['rows']}
    units = {i: u for i, u in enumerate(ec.read_jsonl(Path(paths['units']) / f'units-{UNIT}.jsonl')) if i in wanted}
    ids = {u['members'][0] for u in units.values()}
    context = {r['sentence_id']: r['context'] for r in ec.read_jsonl(paths['frame']) if r['sentence_id'] in ids}
    result = {}
    for dim, groups in picks.items():
        z, rows = (full[dim] - full[dim].mean()) / full[dim].std(), []
        for group, g in groups.items():
            for i in g['rows']:
                u = units[int(keep[i])]
                got, near = em.score(u['text'], LEXICON)[dim], context[u['members'][0]]
                rows.append({'kind': group, 'unit': UNIT, 'text': u['text'], 'context_before': near['previous'] or '',
                             'context_after': near['next'] or '', 'marker_score': got['score'],
                             'high_score': got['high'], 'low_score': got['low'],
                             'direction_score': z[i], 'marker_hits': got['hits'], 'area': u['area']})
        result[dim] = ({k: {'shown': len(g['rows']), 'candidates': g['candidates']}
                        for k, g in groups.items()}, rows)
    return result


def _page_unit(r) -> dict:
    """The part of one report that goes into the results file."""
    a, s = r['agreement'], r['stability']
    signed = {k: {'mean': a[k]['mean'], 'ci': [a[k]['low'], a[k]['high']], 'draws': a[k]['draws']}
              for k in ('null_signed', 'random_floor')}
    return {**{k: r[k] for k in ('n', 'marker_coverage', 'marked_high', 'marked_low', 'marker_free')},
            'agreement': a | signed,
            'stability': {'split_half_min': s['split_half']['min'],
                          **{f'{k}_{v}': s[k][v] for k in ('between_writers', 'between_seeds')
                             for v in ('min', 'median')}},
            'poles': {k: {f: v for f, v in p.items() if f not in ('areas_counted', 'within_document_ci', 'removed')} for k, p in r['poles'].items()},
            'margin': r['margin']}


REASONS = er.REASONS | {
    'r2': 'not computed in this run', 'r2_shuffled': 'not computed in this run',
    'coherence': 'a sentence has one member'}


def build_results(m, examples, embedder_id) -> dict:
    """The version 2 results file of the headline set from the metrics and the example records."""
    units, both, gone = m['sets'][RUN]['dimensions'], m['sets'][RUN]['answers'], m['not_measurable']
    old, shapes = both['old_six'], both['new_judged']
    dims = []
    for dim in DIMS:
        name, high, low, definition, markers = CARDS[dim]
        p, (groups, rows) = m['pairs'][RUN][dim], examples[dim]
        judged = dim in shapes
        measured = {'high': old[dim]['high'] and judged, 'low': old[dim]['low'] and judged, None: None}
        if judged:
            shape, why = shapes[dim]['shape'], (f"Rule of EP-21 (margins from the coverage-free table): {shapes[dim]['reason']}. Old rule, same rivals: "
                                                f"{both['old_judged'][dim]['shape']}. Old rule, all six: {old[dim]['shape']}.")
        else:
            shape, why = 'not_distinct', f"Not judged in this run. Old rule, all six: {old[dim]['reason']}"
        dims.append({
            'id': dim, 'name': name, 'pole_high': high, 'pole_low': low, 'definition': definition,
            'markers': markers, 'shape': shape,
            'shape_reason': ('Not measurable: the pairs did not pass their read. ' if dim in gone else '') + why,
            'units': {UNIT: _page_unit(units[dim])},
            'heldout_pairs': {'direction': p['held_out_direction']['mean'],
                              'markers': p['markers_on_pairs']['wins'],
                              'marker_ties': p['markers_on_pairs']['ties']},
            'example_groups': {k: {'pole': ex.KINDS[k], 'pole_measured': measured[ex.KINDS[k]], **g}
                               for k, g in groups.items()},
            'examples': rows})
    cross, counts, units_of = m['sets'][RUN]['matrices'], m['deduplication'], m['unit_comparison']
    compared = [{'unit': k, 'marked_agreement': v['marked_agreement'], 'pole_auc': v['pole_auc'], 'agreement': v['agreement'],
                 'stability': v['stability'], 'coherence': None if k == UNIT else 1 - v['mixed_pairs']}
                for k, v in units_of['mean'].items()]
    note = (f"Means over {len(units_of['dimensions'][UNIT])} dimensions on the {units_of['sentences_compared']} sentences that all unit types cover. "
            'pole_auc (inside documents) and stability (lowest agreement between two writers) decide, each less the figure of the '
            'control, the mean of the scores of the member sentences; coherence is the '
            'share of neighbouring member sentences that do not stand on opposite sides.')
    results = clean({
        'version': 2, 'run': RUN,
        'basis': {'documents': m['documents'], 'embedder': embedder_id, 'built_by': 'LLM-built; no human labels',
                  'units': {UNIT: counts['kept']}, 'duplicates_removed': {UNIT: counts['removed']},
                  'pairs': {'writers': min(len(m['pairs'][RUN][d]['held_out_direction']) - 2 for d in DIMS), 'seeds': min(map(len, ep.SEEDS_17.values())),
                            'per_dimension': min(m['pairs'][RUN][d]['pairs'] for d in DIMS)}},
        'dimensions': dims, 'provisional_splits': [],
        'unit_comparison': {'favoured': units_of['favoured'], 'note': note, 'rows': compared},
        'dimension_overlap': {'ids': list(DIMS), 'cosine': m['pairs']['cosine'],
                              'score_correlation': cross['score_correlation']},
        'cross_agreement': {'ids': list(DIMS), 'spearman': cross['marker_by_direction']},
        'position': {'r2': None, 'r2_shuffled': None}, 'caveats': list(CAVEATS)})
    er.explain(results, REASONS)
    er.check(results)
    return results


def apart(paths, nums, axes, full, pv, draws) -> dict[str, list[dict]]:
    """The directions built from the pairs that the headline leaves out, one writer each."""
    doc, out = nums['doc'][nums['keep']], {}
    for d, writers in left_out_writers('ep17').items():
        for writer in writers:
            diffs = pv.diffs([r for r in ep.load_pairs(d, 'ep17') if r['writer'] == writer and ep.within_length(r)])
            score = project(paths['vectors'], UNIT, ed.direction(diffs)[None], nums['keep'])[:, 0].astype(float)
            out.setdefault(d, []).append({
                'writer': writer, 'pairs': len(diffs), 'correlation_with_headline': es.spearman(score, full[d]),
                'agreement': es.spearman(axes[d]['m'], score), 'poles': pole_report(axes[d], score, nums, draws),
                'coverage_free': coverage_free(axes, {d: score}, doc, draws)[d]})
    return out


def modal_table(nums, scores, draws) -> dict:
    """See the definition of the same name. ``scores``: {set: {dimension: D per kept sentence}}."""
    keep = nums['keep']
    doc, cues, at = nums['doc'][keep], nums['cues'][keep], {d: i for i, d in enumerate(DIMS)}
    h, low = (c[keep] for c in nums['counts'][4])
    free = (h == 0) & (low == 0)
    modal = nums['wide'][LEXICON][keep]
    groups = {ep.PRESCRIPTIVE: {k: free[:, at[ep.PRESCRIPTIVE]] & cues[:, i] for i, k in enumerate(CUES)},
              ep.HEDGED: {'may, might or could': free[:, at[ep.HEDGED]] & modal[:, at[ep.HEDGED]]}}
    out = {}
    for d, per in groups.items():
        rest = free[:, at[d]] & ~modal[:, at[d]]
        per = per | {'marked high in lexicon 4': h[:, at[d]] > low[:, at[d]]}
        out[d] = {'reference': int(rest.sum()), 'groups': {}}
        for name, group in per.items():
            got = {s: es.within_auc(full[d], group, rest, doc, draws) for s, full in scores.items()}
            out[d]['groups'][name] = {'n': int(group.sum()), **{s: {'auc': v, 'ci': es.interval(b)} for s, (v, b) in got.items()}}
    return out


def particular_control(nums, axis, score, draws) -> dict:
    """See the definition of the same name. ``axis``, ``score``: marker side and D of general_particular."""
    keep, at = nums['keep'], DIMS.index(ep.GENERAL)
    doc, past, definite = nums['doc'][keep], nums['wide'][LEXICON][keep, at], nums['definite'][keep]
    groups = {'all low-marked': axis['low'], 'low-marked without a past auxiliary': axis['low'] & ~past, 'past auxiliary, no marker': past & ~axis['marked']}
    out = {}
    for name, group in groups.items():
        out[name] = {'n': int(group.sum())}
        for ref, rest in (('marker-free', axis['free']), ('marker-free with the, this or that', axis['free'] & definite)):
            value, boot = es.within_auc(-score, group, rest, doc, draws)
            out[name][ref] = {'auc': value, 'ci': es.interval(boot), 'n': int(rest.sum())}
    return out


def half_directions(full, tables) -> dict:
    """See the definition of the same name. ``full``: {set: {dimension: D}}; ``tables``: {set: {dimension: unit vector}}."""
    a, b = (f'ep21_{k}' for k in ('perfect', 'necessity'))
    d = ep.PRESCRIPTIVE
    return {'cosine': float(tables[a][d] @ tables[b][d]), 'score_correlation': es.spearman(full[a][d], full[b][d]),
            'with_headline': {s: es.spearman(full[s][d], full[RUN][d]) for s in (a, b)},
            'with_other_scores': {s: {o: es.spearman(full[s][d], full[RUN][o]) for o in DIMS if o != d} for s in (a, b)}}


def frame_control(paths, nums, axes, full, rows, pv, draws) -> dict:
    """See the definition of the same name."""
    mine = rows[ep.FRAME]
    framed, phrase, bare = (pv.diffs(mine, p) for p in (POLES, ('pole_low', 'plain'), ('pole_high', 'plain')))
    way = ed.direction(framed)
    old = project(paths['vectors'], UNIT, ed.direction(bare)[None], nums['keep'])[:, 0].astype(float)
    words = np.log(np.maximum(nums['words'][nums['keep']], 1))
    return {'pairs': len(mine), 'phrase_by_frame': float((phrase @ way).mean() / (framed @ way).mean()),
            'phrase_higher_than_bare': float((phrase @ way > 0).mean()), 'framed_higher_than_phrase': float((framed @ way > 0).mean()),
            'cosine_with_bare_direction': float(way @ ed.direction(bare)),
            'bare_direction': {'correlation_with_headline': es.spearman(old, full[ep.FRAME]), 'correlation_with_length': es.spearman(words, old),
                               'poles': pole_report(axes[ep.FRAME], old, nums, draws)},
            'headline_correlation_with_length': es.spearman(words, full[ep.FRAME])}


def same_labels(first, second) -> dict:
    """Agreement of two passes: share of equal labels, kappa, and the counts."""
    n, same = len(first), sum(a == b for a, b in zip(first, second))
    chance = sum(first.count(k) * second.count(k) for k in ex.LABELS) / n ** 2
    return {'items': n, 'same': same, 'share': same / n, 'kappa': (same / n - chance) / (1 - chance) if chance < 1 else float('nan')}


def against_published(reports, published) -> dict:
    """Largest difference between the figures computed again for a published set and the published ones, and its marker counts."""
    if not published:
        return {}
    gaps = [abs(reports[d][m]['value'] - published['dimensions'][d][m]['value']) for d in reports for m in ('margin', 'row_margin')]
    for d in reports:
        for k, p in reports[d]['poles'].items():
            old = published['dimensions'][d]['poles'][k]
            gaps += [abs(p[f] - old[f]) for f in ('auc', 'within_document') if old[f] is not None]
    counts = [(reports[d][k], published['dimensions'][d][k]) for d in reports for k in ('marked_high', 'marked_low', 'marker_free')]
    return {'figures': len(gaps), 'largest_difference': float(max(gaps)), 'marker_counts': len(counts),
            'marker_counts_equal': sum(a == b for a, b in counts)}


def run(paths, embedder, *, draws: int = DRAWS, nulls: int = NULLS, deletions: int = DELETIONS) -> tuple[dict, dict]:
    """One frozen run; writes ``metrics.json`` (numbers) and ``results.json`` (operator page)."""
    began, out, vectors = time.perf_counter(), Path(paths['out']), paths['vectors']
    record = check_freeze(paths)
    nums = load_numbers(paths['units'], (4, 5, LEXICON))
    keep, sample = nums['keep'], es.document_draws(record['units']['documents'], draws, BOOT_SEED)
    axes, full, rows, diffs, pv = headline(paths, nums)
    groups = blind_groups(nums, axes, full)
    labels, again = read_labels(out, groups), second_labels(out, groups)  # before any figure
    stored = check_vectors(paths, embedder)
    floor = project(vectors, UNIT, ed.random_directions(pv.diffs(rows[DIMS[0]][:1]).shape[1], nulls, BOOT_SEED), keep)
    published = json.loads((Path(paths['published']) / 'metrics.json').read_text())
    unit = np.stack([ed.direction(diffs[d]) for d in DIMS])
    shown, doc, gone = (nums['usable'] & nums['sentence'])[keep], nums['doc'][keep], noncandidates('ep17')
    metrics = {
        'documents': record['units']['documents'], 'stored_vectors_lowest_cosine': stored, 'not_measurable': list(gone),
        'writers_left_out': left_out_writers('ep17'), 'pair_reads': ep.pair_reads(),
        'wordings': {f: em.wording_share(v) for f, v in wordings(paths['units']).items()},
        'deduplication': {'units': len(keep), 'kept': int(keep.sum()), 'removed': len(keep) - int(keep.sum())},
        'example_filter': {'debris': int((~nums['usable'])[keep].sum()), 'left': int(shown.sum()),
                           'non_sentences_beside_debris': int((nums['usable'] & ~nums['sentence'])[keep].sum())},
        'pairs': {RUN: {d: pair_report(d, rows[d], diffs[d], LEXICON) for d in rows}, 'cosine': (unit @ unit.T).tolist()},
        'topics': ep.topic_account(paths['raw'], ('ep17',)),
        'pair_length': {d: ep.length_account(ep.load_pairs(d, 'ep17')) for d in DIMS},
        'pair_kinds': {d: {k: sum(ep.low_kind(r) == k for r in rows[d]) for k in ('perfect', 'necessity')} for d in (ep.PRESCRIPTIVE,)},
        'marker_families': family_account(paths['units']), 'sets': {}}
    by_set, ways = {}, {}
    for s, (version, which) in NAMES.items():
        axes_s, rows_s, out_s = axes_of(nums, version), pair_rows('ep17', **which), noncandidates('ep17')
        diffs_s = {d: pv.diffs(r) for d, r in rows_s.items()}
        reports, matrices, scores, tables = judge(vectors, nums, axes_s, rows_s, diffs_s, sample, out_s)
        scores = by_set[s] = {d: v['full'].astype(float) for d, v in scores.items()}
        ways[s], table = {d: t['full'] for d, t in tables.items()}, group_table(axes_s, scores, doc, sample)
        for d in axes_s:
            got = project(vectors, UNIT, ed.shuffled_directions(diffs_s[d], nulls), keep)
            more = analyse_axis(axes_s[d], {'full': scores[d]}, got, floor, nums, sample)
            reports[d] = more | reports[d] | {'agreement': more['agreement'] | reports[d]['agreement']}
        left = np.column_stack([without_length(v, nums) for v in scores.values()])
        metrics['sets'][s] = {
            'dimensions': reports, 'matrices': matrices | {'score_correlation_removed': es.spearman_columns(left, left).tolist()},
            'pairs': {d: len(r) for d, r in rows_s.items()}, 'answers': answers(reports, table, out_s),
            'coverage_margins': {'judged': coverage_margins(table, JUDGED), 'six': coverage_margins(table, DIMS)},
            'poles': pole_states({d: r['poles'] for d, r in reports.items()}) if version == LEXICON else None,
            'shapes_without_failing': shapes_of({d: r | (r['without_failing'] or {}) for d, r in reports.items()}, gone=out_s),
            'without_column_margin': shapes_of(reports, ('column',), out_s), 'without_row_margin': shapes_of(reports, ('row',), out_s),
            'coverage_free': coverage_free(axes_s, scores, doc, sample),
            'coverage_free_30': coverage_free(axes_s, scores, doc, sample, least=LEAST),
            'entanglement': entanglement(vectors, UNIT, nums, axes_s, scores)}
        print(s, 'analysed', round(time.perf_counter() - began), flush=True)
    metrics['ep17_again'] = against_published(metrics['sets']['ep17']['dimensions'], published['sets'].get('ep17'))
    metrics['modal_table'] = modal_table(nums, by_set, sample)
    metrics['frame_control'] = frame_control(paths, nums, axes, full, rows, pv, sample)
    metrics['direction_correlation_with_ep17'] = {s: {d: es.spearman(by_set['ep17'][d], v[d]) for d in DIMS} for s, v in by_set.items()}
    metrics['half_directions'] = half_directions(by_set, ways)
    metrics['particular_control'] = particular_control(nums, axes[ep.GENERAL], full[ep.GENERAL], sample)
    metrics['apart'] = apart(paths, nums, axes, full, pv, sample)
    metrics['left_out'] = left_out(vectors, nums, axes, rows, diffs, sample, gone)
    print('left out', round(time.perf_counter() - began), flush=True)
    metrics['unit_comparison'] = unit_comparison(paths, nums, rows, diffs, sample, gone)
    metrics['deletion'] = deletion_check(paths, nums, axes, {RUN: ways[RUN]}, embedder, deletions)
    for name, given in (('blind', labels), ('blind_second', again)):
        metrics[name] = {d: ex.tally_blind(g, given[d], axes[d]['free']) for d, g in groups.items()}
    metrics['blind_agreement'] = {d: same_labels(labels[d], again[d]) for d in groups} | {
        'all': same_labels(sum(labels.values(), []), sum(again.values(), []))}
    kept = np.flatnonzero(keep)
    (out / 'blind-key.jsonl').write_text(_lines(
        {'dimension': d, 'item': n, 'row': int(kept[i]), 'group': g}
        for d, drawn in groups.items() for n, (i, g) in enumerate(drawn)), encoding='utf-8')
    person, d = nums['first_person'][keep], full[ep.STANCE]
    metrics['first_person'] = {'all': float(person.mean()), 'top_tenth': float(person[d >= np.quantile(d, .9)].mean()),
                               'bottom_tenth': float(person[d <= np.quantile(d, .1)].mean())}
    examples = example_rows(paths, nums, axes, full)
    metrics |= {'example_groups': {d: g for d, (g, _) in examples.items()}, 'draws': draws, 'null_draws': nulls,
                'labels_sha256': [ec.sha256(out / f'blind-labels{x}.jsonl') for x in ('', '-second')],
                'run_seconds': time.perf_counter() - began,
                'freeze_sha256': ec.sha256(out / 'freeze.json')}
    results, metrics = build_results(metrics, examples, pv.metas[-1]['model']), clean(metrics)
    for name, data in (('metrics.json', metrics), ('results.json', results)):
        (out / name).write_text(json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False),
                                encoding='utf-8')
    return metrics, results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('read-markers', 'embed-pairs', 'headline-pairs', 'freeze', 'draw', 'run'))
    for name in PATHS:
        several = name in ('pair_vectors', 'raw')
        ap.add_argument(f'--{name.replace("_", "-")}', type=Path, required=name == 'out', **({'nargs': '+'} if several else {}))
    ap.add_argument('--seed', type=int, help='read-markers: the seed of the samples')
    ap.add_argument('--families', nargs='+', help='read-markers: only these families, and no marker-free units')
    args = ap.parse_args(argv)
    need = {'read-markers': ('units', 'seed'), 'embed-pairs': ('model_dir',), 'headline-pairs': ()}.get(args.cmd, PATHS)
    if any(getattr(args, n) is None for n in need):
        ap.error(f'{args.cmd} needs {", ".join(need)}')
    paths = {n: getattr(args, n) for n in PATHS}
    if args.cmd == 'read-markers':
        hits, free = marker_sample(args.units, args.seed, names=args.families)
        folder = args.out / 'reads'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'sample-{args.seed}.json').write_text(json.dumps({'hits': hits, 'free': free}), encoding='utf-8')
        print(json.dumps({k: v['total'] for k, v in (hits | free).items()}, indent=1))
    elif args.cmd == 'embed-pairs':
        rows = [r for d in DIMS for r in ep.load_pairs(d, 'ep17')]
        got = store_pairs(args.out, rows, ec.bge_m3(args.model_dir, THREADS), model_files(args.model_dir))
        print(json.dumps(got | {'headline': write_headline_pairs(args.out)}, indent=1))
    elif args.cmd == 'headline-pairs':
        print(json.dumps(write_headline_pairs(args.out), indent=1))
    elif args.cmd == 'freeze':
        print(json.dumps(freeze(paths)['files'], indent=1))
    elif args.cmd == 'draw':
        print(draw(paths), 'sentences to label in blind-items.jsonl')
    else:
        metrics, _ = run(paths, ec.bge_m3(args.model_dir, THREADS))
        print(json.dumps({s: {rule: {d: v['shape'] for d, v in per.items()} for rule, per in got['answers'].items()} for s, got in metrics['sets'].items()}
                         | {'seconds': metrics['run_seconds']}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
