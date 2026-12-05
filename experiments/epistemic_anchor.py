"""Outside anchor for epistemic direction scores (EP-16, D-026). Figures are LLM-built unless stated.

Tests direction scores against two facts that no model produced: where a sentence stands in its
document, and whether the author attached a mark of support to it (a citation, a note, or a pointer to
a table, figure, annex or section). The rivals of a score and the three readings (helps, no gain, not decided) stand
here too; ``epistemic_support`` uses them. Callers, in this order::

    python -m experiments.epistemic_anchor read-sample --out OUT INPUTS
    python -m experiments.epistemic_anchor freeze      --out OUT INPUTS --verdicts FILE
    python -m experiments.epistemic_anchor run         --out OUT

INPUTS: ``--frame --units --vectors --pairs --pair-vectors --pair-index --model-dir``; for ``freeze`` also
``--lexicon VERSION`` (required: the marker lexicon of the baseline, the one the directions are compared with),
and optionally ``--headline``, ``--expect`` and ``--other-note``. ``read-sample`` writes 100 seeded marked sentences; a
reader answers them in FILE (JSON lines ``{"key": ..., "ok": true|false}``). ``freeze`` drops the mark
families under the floor, draws the samples, hashes inputs, model and code, and records the definitions.
``run`` takes everything from ``freeze.json`` and refuses when any of it differs. A directory of other
pairs needs other arguments only: one direction per ``<dimension>.jsonl`` in ``--pairs``. A freeze without
a lexicon version (made before EP-20, scored with version 2) is refused; repeat such a run from its own commit.

Unwired by design until EP-16 runs it on the pairs of EP-17. Experiment code, no flag. Output is private.

Memory: unit texts are streamed; only the texts of the two samples are held. Vectors are read from
memory-mapped files in blocks of ``BLOCK`` (the most vectors of the corpus held at once); the pair
vectors (about ten thousand) are held while the directions are made.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import re
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_directions as ed
from experiments import epistemic_markers as em
from experiments import epistemic_stats as es

ROOT = Path(__file__).resolve().parents[1]
CODE = ('experiments/epistemic_anchor.py', 'experiments/epistemic_corpus.py',
        'experiments/epistemic_directions.py', 'experiments/epistemic_markers.py',
        'experiments/epistemic_stats.py', 'experiments/data/epistemic_lexicons.json',
        'service/candidates.py', 'service/embedder.py', 'service/normalize.py', 'service/vectors.py')
INPUTS = ('frame', 'units', 'vectors', 'pairs', 'pair_vectors', 'pair_index', 'model_dir')

SEED, BLOCK, CHUNK, DRAWS, THREADS = 16, 8192, 256, 1000, 3
FLOOR_DRAWS, LEAST = 200, 30  # random directions; smallest document (position) and group of pairs shown
READ, PRECISION, LEAST_READ = 100, 0.80, 10
LENGTH_CALIPER, POSITION_CALIPER, PER_DOCUMENT, WIDTH = 0.20, 0.10, 60, 0.10
NATURAL, USES_MARKS, FOLDS, RANDOM_SEEDS, GAIN, RIDGE = 200, 10, 10, 20, 0.02, 1.0
NO_GAIN = 0.02  # "no gain" only when the gain intervals end below it (the proposal of anchor audit 3)
LEAST_WORDS = 4
SUPPORTED, PLAIN, EXCLUDED = 1, 0, -1

RIVALS = ('baseline', 'random', 'markers', 'cues')
READINGS = ('helps', 'no gain', 'not decided')
# Surface cues of the masked text: matches of each pattern per word. No model, and no word of a dimension.
CUES = {
    'letters': r'[^\W\d_]',  # mean word length
    'long words': r'\b[^\W\d_]{8,}\b',
    'short words': r'\b[^\W\d_]{1,3}\b',
    'numbers': r'\d+(?:[.,]\d+)*',
    'years': r'\b(?:1[6-9]|20)\d\d\b',
    'capitalised words': r'(?<!^)\b[A-Z][a-z]',  # not the first word
    'acronyms': r'\b[A-Z]{2,}',
    'commas': r',',
    'colons and semicolons': r'[:;]',
    'brackets': r'[()\[\]]',
    'quotation marks': r'[“”"„«»]',
    'hyphens and dashes': r'[-–—]',
    'other symbols': r'[%/&$€£=+<>*#°§]',
    'full stops inside': r'\.(?!\Z)',
    # what masking may leave behind
    'no end mark': r'(?<![.!?:;)\]”"’])\Z',
    'odd punctuation': r'\s[.,;:]|[.,;:]{2,}|\(\s*\)|\[\s*\]',
}

HEADLINE = ('hedged_asserted', 'prescriptive_descriptive')
OTHER_NOTE = 'not yet distinct (audit 2)'
NO_EXPECTATION = {'direction': 'none', 'reason': 'No expectation was stated for this dimension.'}
EXPECTED = {
    'prescriptive_descriptive': {'direction': 'later', 'reason':
        'Reports and papers first describe the matter and the method, then the findings, and put '
        'recommendations, implications and duties near the end. Against it: summaries with '
        'recommendations at the start, and standards or handbooks that prescribe throughout.'},
    'hedged_asserted': {'direction': 'none', 'reason':
        'Writers hedge both where they introduce a problem and where they discuss results, and least in '
        'the method and the record of events between. That is a U, not a slope, so no sign is expected.'},
}
DEFINITIONS = {
    'caution': 'An unmarked sentence is not proof of an unsupported claim: it may state common knowledge, '
        'the writer\'s own finding, or rest on a mark in a neighbouring sentence. The support figures say '
        'how well a score goes with the author\'s marks. They are not critic performance.',
    'sentences': 'The version-2 sentence units. Of exact duplicates (same text after joining white space) '
        'only the first in file order is used.',
    'score': 'Projection of the unit vector on the normalised mean of (high - low) over all pairs of the '
        'dimension. Positive is the high pole. Position uses the stored vectors; support uses new '
        'vectors of the masked texts.',
    'position': f'Place in the document: the frame\'s pos (0 is the first kept body sentence). Per document '
        f'with at least {LEAST} sentences: Spearman of score with pos. Figure: the mean over documents, '
        f'each counted once. Interval: 95 % percentile bootstrap of documents, {DRAWS} draws. Null: in '
        f'every document the scores are shifted circularly by a random offset, {DRAWS} draws, so '
        'neighbours stay together; p is the two-sided share of draws at least as far from 0. '
        'Random floor: share of random directions at least as far from 0.',
    'without_length': 'The same after least squares of the score on log word count inside each document, '
        'with its own slope.',
    'position_reading': 'A trend is found when, before and after removing length, the interval excludes 0, '
        'the shift p is below 0.05 and the sign is the same. Then: as expected, opposite to the '
        'expectation, or (nothing expected) trend, none was expected. Otherwise: no trend found.',
    'marks': 'Six families by rule: footnote_punct (number after closing punctuation), footnote_word (number '
        'glued to a word, or a lone superscript), citation_number ([3, 5]), citation_year ((Name, 1999)), '
        'pointer_paren ((see Table 2)), pointer_phrase (", as shown in Table 2"). Only marks that '
        'can be taken out and leave a whole sentence count.',
    'label': f'Supported: at least one mark, and nothing that looks like a mark is left after masking. '
        f'Plain: no mark and nothing that looks like one. Excluded from both: a mark that is part of the '
        f'sentence ("Table 3 shows", "Name (1999) says"), a mark of a dropped family, or fewer than '
        f'{LEAST_WORDS} words after masking.',
    'read': f'{READ} seeded marked sentences, the families in turn, read by an LLM evaluator (not expert). '
        'ok: the mark is a real citation, note or pointer that the author attached to this sentence, it is '
        f'gone from the masked text, and the rest is intact. A family is dropped when its share of ok '
        f'is below {PRECISION}, or when fewer than {LEAST_READ} (but some) could be read.',
    'masking': 'The marks are removed and spacing and punctuation are tidied. Plain sentences go through the '
        'same function, and the masked texts of both are embedded again.',
    'matching': f'Per document at most {PER_DOCUMENT} seeded supported sentences, in seeded order. Each '
        f'takes the closest free plain sentence of the same document with a log word count (masked) '
        f'within {LENGTH_CALIPER} and a pos within {POSITION_CALIPER}; distance is the sum of both, each '
        'divided by its limit. No sentence is used twice. Without one it is unmatched.',
    'support': 'Matched AUC: share of matched pairs in which the supported sentence scores higher, ties half. '
        f'0.5 is no relation. Interval: document bootstrap. Areas and families with at least {LEAST} pairs.',
    'stop': f'The support part and the prediction stop with counts only when the interval is not narrower than '
        f'{WIDTH} AUC: first for fair coins on the matched pairs (mean of 20), before anything is '
        'embedded; then for any headline dimension.',
    'natural_sample': f'For the prediction: documents with at least {USES_MARKS} supported sentences; of each, '
        f'at most {NATURAL} seeded sentences, supported or plain as they come, not matched.',
    'prediction': f'Ridge logistic regression (penalty {RIDGE}, standardised on the training part), {FOLDS} '
        'folds of whole documents. baseline: log word count, pos, pos squared, area. headline: baseline '
        'and the headline scores. random: baseline and as many random directions, mean of '
        f'{RANDOM_SEEDS} seeds. markers: baseline and the marker scores M of the headline dimensions on the '
        'masked text, by the lexicon version in this freeze. cues: baseline and the surface cues. AUC pooled over all held-out sentences; within: '
        'only pairs of one document. '
        'Intervals: document bootstrap of the held-out predictions, the same draws for every model.',
    'helps': f'The headline dimensions help when the pooled gain over the baseline is at least {GAIN}, the '
        'intervals of the pooled gains over baseline, random, markers and cues are all above 0, and the '
        'interval of the gain over the baseline within documents is above 0. (The condition on the cues is new since '
        'anchor audit 3.) This module applies the rule to the whole '
        'label (citations, notes and pointers together). That is a description and no longer a test of help (anchor '
        'audits 1 and 2): epistemic_support reads citations and notes beside a ceiling.',
    'cues': 'Surface cues of the masked text, the patterns in "cues" of this freeze: the number of matches per word. They '
        'join the baseline in the same regression, fitted on the training documents. Over baseline, random and '
        'markers the gain is the AUC with the scores less the AUC of the rival. Over the cues it is what the scores '
        'add to them: baseline, cues and scores, less baseline and cues. So a score that only repeats a cue '
        'gains nothing, and one that knows something else need not beat all cues alone.',
    'three_readings': f'helps: the rule "helps" is met. no gain: it is not met, and the interval of the gain over the '
        f'baseline ends below {NO_GAIN}, pooled and within documents. not decided: everything else.',
    'lexicon': 'The version of the marker lexicon is an argument of freeze and stands in the freeze with a hash of '
        'its families; run uses that version. Every headline dimension must have a marker score in it. Other '
        'dimensions without one are listed.',
}


# --- the author's marks -----------------------------------------------------------------------------

_D = r'[\d⁰¹²³⁴-⁹]{1,3}'
_YEAR = r'(?:1[6-9]|20)\d\d[a-z]?'
_NAME = r"[A-Z][\w’'.&-]*"
_PART = (rf'{_NAME}(?:,?\s+(?:et\s+al\.?|and|&|de|van|von|der|of|the|for|{_NAME}))*,?\s+{_YEAR}'
         rf'(?:,\s*{_YEAR}|[,:]\s*(?:p[pg]?g?s?\.?\s*)?\d[\d–-]*)*')
_ID = r'(?:\d+\w*(?:[.–-]\w+)*|[A-Z](?:[.–-]?\d+)*\b|[IVXL]+\b)'
_POINT = (r'(?:(?:\b(?i:tables?|figures?|figs?\.?|annex(?:es)?|appendi(?:x|ces)|sections?|chapters?|exhibits?)'
          rf'|§+)\s*{_ID})')
_LIST = rf'{_POINT}(?:\s*(?:,\s*and|,|;|and|&|to|or)\s*(?:{_POINT}|{_ID}))*'
_VERB = (r'(?:shown|seen|discussed|described|noted|indicated|illustrated|explained|outlined|detailed|presented|'
         r'mentioned|stated|summari[sz]ed|depicted|listed|given|reported|set\s+out|defined|demonstrated)')
_DATE = re.compile(r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|'
                   r'Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b|'
                   r'\b(?:Spring|Summer|Autumn|Fall|Winter|Phase|Since|From|Until|During|Version|Rev)\b')
_ABBREVIATIONS = set('nos fig figs vol vols pp sec secs art arts ch chs para paras eq eqs ref refs approx app ed '
                     'eds rev cal supp stat'.split())
_LINKS = set('in see of by from and to with or as ref refs reference references on at for than cf e.g also '
             'equation equations eq step item'.split())

_PATTERNS = {
    'pointer_paren': re.compile(
        rf'\s*[(\[](?:(?i:see(?:\s+also)?|also\s+see|refer\s+to|cf\.?|e\.g\.,?)\s+|(?i:[a-z ]{{0,30}}\bin)\s+)?'
        rf'{_LIST}(?:[\s,;:][^()\[\]]{{0,60}})?[)\]]'),
    'citation_year': re.compile(
        rf'\s*[(\[](?:(?i:see(?:\s+also)?|e\.g\.,?|cf\.?)\s+)?{_PART}(?:[;,]\s*(?:and\s+)?{_PART})*[)\]]'),
    'citation_number': re.compile(r'\s*\[\s*[1-9]\d{0,2}(?:\s*[,;–-]\s*[1-9]\d{0,2})*\s*\]'),
    'pointer_phrase': re.compile(
        rf'(?P<lead>^|,?\s+)(?:(?i:as)\s+(?:\w+\s+)?{_VERB}(?:\s+(?:above|below|further|earlier|previously))?\s+'
        rf'(?:in|by|on))\s+{_LIST}(?![.–-]?\w)(?:\s+(?:above|below|of\s+this\s+report))?(?P<tail>,|(?=\s*(?:[.;:)]|$)))'),
    'footnote_punct': re.compile(
        rf'(?P<pre>(?:(?P<word>[A-Za-z]*[a-z]{{2}})|\b[A-Z]{{2,}}s?|\b(?:19|20)\d\d|[)\]%”"])[.,;:!?][”"’)]?|[”")][.,;:!?]?)'
        rf'(?:{_D}(?:[,–-]{_D})*(?=\s|$|[A-Z][a-z])|(?<=[.!?”"])\s{_D}$)'),
    'footnote_word': re.compile(
        rf'(?P<pre>\b[A-Za-z]?[a-z]{{3,}}){_D}(?=[\s,;:.]|$)|'
        r'(?P<tex>\s*\$\s*\^\s*\{\s*(?:\d\s*){1,3}\}\s*\$(?!\s*[A-Z]))'),
}
FAMILIES = ('footnote_punct', 'footnote_word', 'citation_number', 'citation_year', 'pointer_paren',
            'pointer_phrase')
_RESIDUE = re.compile(
    rf'{_POINT}|\[\s*[1-9]\d{{0,2}}\b|[(\[]{_YEAR}[)\],;:]|\bet\s+al\b|\b[Ii]bid\b|\bop\.\s*cit|\bsupra\b|'
    r'(?i:\bfoot-?notes?\b|\bnotes?\s+\d|\bref(?:s|erences?)?\.?\s+\d)|https?:|\bwww\.|\bpp?\.\s*\d|'
    r'[A-Za-z)”".,;][⁰¹²³⁴-⁹]|[a-z)”"][.!?][”"]?\s?\d{1,3}$|[a-z]{2}[.,;:][”"]?\d{1,3}(?=\s|$)|'
    r'^\d{1,3}[A-Z“"]|^[†‡§*]|\([Ss]ee\b|[a-z)”"]:\s?\d{1,3}$|'
    r'(?i:\b(?:table|figure|chart|diagram)s?\s+(?:above|below)\b|\bfollowing\s+(?:table|figure)s?\b)')
_NAME_YEAR = re.compile(rf'{_NAME},?\s+{_YEAR}(?=[),;\]])')


def _keep_mark(family, m) -> bool:
    """True when a match is not a removable mark after all."""
    before = m.string[:m.start()]
    if family == 'citation_year':
        return bool(_DATE.search(m[0]))
    if family == 'citation_number':
        word = before.split()[-1] if before.split() else ''
        glued = not m[0][0].isspace()
        return (not word or word[0].isupper() or word.lower().strip('.,(') in _LINKS
                or (glued and not re.search(r'[a-z]{3}[.,;”")]*$', word)))
    if family == 'footnote_punct':
        return (m['word'] or '').lower() in _ABBREVIATIONS
    if family == 'footnote_word' and m['pre']:
        return m['pre'].lower() in ('log', 'class')
    if family == 'footnote_word':
        return not re.search(r'[a-z]{4}[.,;:]?[”"]?$', before)
    return False


def mask(text: str) -> tuple[str, tuple[str, ...]]:
    """Text without its removable marks, and the families found; text without marks is only tidied."""
    text, found = ' '.join(text.split()), set()
    for family, pattern in _PATTERNS.items():
        def cut(m):
            if _keep_mark(family, m):
                return m[0]
            found.add(family)
            if family == 'pointer_phrase':
                return ',' if m['tail'] and m['lead'].strip() != ',' and m['lead'] else ''
            return (m.groupdict().get('pre') or '') + ' ' * (family == 'footnote_punct')
        text = pattern.sub(cut, text)
    text = re.sub(r'\s+([.,;:!?)\]])', r'\1', ' '.join(text.split()))
    text = re.sub(r',+(?=[.,;:])', '', text).lstrip(',;: ')
    if 'pointer_phrase' in found:
        text = text[:1].upper() + text[1:]
    return text, tuple(f for f in FAMILIES if f in found)


def label(text: str, dropped=()) -> tuple[str, str, tuple[str, ...]]:
    """('supported' | 'plain' | 'excluded', masked text, mark families)."""
    masked, found = mask(text)
    names = [m for m in _NAME_YEAR.finditer(masked) if not _DATE.search(m[0])]
    if (_RESIDUE.search(masked) or names or len(masked.split()) < LEAST_WORDS or set(found) & set(dropped)):
        return 'excluded', masked, found
    return ('supported' if found else 'plain'), masked, found


# --- inputs -----------------------------------------------------------------------------------------

def load(paths, dropped=()) -> dict:
    """Numbers per sentence, streamed; ``area`` is a number per document, ``areas`` the names."""
    cols = {k: [] for k in ('doc', 'pos', 'words', 'raw_words', 'keep', 'label', 'families')}
    seen, areas, area = set(), {}, []
    codes = {'supported': SUPPORTED, 'plain': PLAIN, 'excluded': EXCLUDED}
    for u, r in zip_longest(ec.read_jsonl(paths['units']), ec.read_jsonl(paths['frame'])):
        if not u or not r or u['members'] != [r['sentence_id']] or (u['text'], u['pos']) != (r['text'], r['pos']):
            raise SystemExit('refused: the units are not the sentences of the frame in its order')
        name, masked, found = label(u['text'], dropped)
        key = hashlib.sha256(' '.join(u['text'].split()).encode()).digest()[:16]
        if u['doc'] == len(area):
            area.append(areas.setdefault(u['area'], len(areas)))
        for k, v in (('doc', u['doc']), ('pos', u['pos']), ('words', max(1, len(masked.split()))),
                     ('raw_words', max(1, len(u['text'].split()))), ('keep', key not in seen),
                     ('label', codes[name]), ('families', sum(1 << FAMILIES.index(f) for f in found))):
            cols[k].append(v)
        seen.add(key)
    return {k: np.array(v) for k, v in cols.items()} | {'area': np.array(area), 'areas': list(areas)}


def directions(paths) -> dict[str, np.ndarray]:
    """One direction per ``<dimension>.jsonl`` (``pole_high``, ``pole_low``) in the pairs directory."""
    index = {k: i for i, k in enumerate(json.loads(Path(paths['pair_index']).read_text())['keys'])}
    data, out = np.load(paths['pair_vectors']), {}
    for path in sorted(Path(paths['pairs']).glob('*.jsonl')):
        rows = list(ec.read_jsonl(path))
        try:
            high, low = ([index[hashlib.sha256(r[f].encode()).hexdigest()] for r in rows]
                         for f in ('pole_high', 'pole_low'))
        except KeyError:
            raise SystemExit(f'refused: a pair of {path.stem} has no vector') from None
        out[path.stem] = ed.direction(data[high].astype(float) - data[low])
    return out


def project(path, matrix) -> np.ndarray:
    """Scores of every stored vector (rows) on the directions (rows of ``matrix``), block by block."""
    store, matrix = np.load(path, mmap_mode='r'), np.asarray(matrix, np.float32).T
    return np.concatenate([np.asarray(store[i:i + BLOCK]) @ matrix for i in range(0, len(store), BLOCK)])


def check_vectors(paths, hashes, embedder, sample: int = 64) -> float:
    """Refuse vectors that are incomplete, of other units, or not what the model gives now."""
    mark = json.loads(Path(paths['vectors']).with_suffix('.json').read_text())
    store = np.load(paths['vectors'], mmap_mode='r')
    n = sum(1 for _ in ec.read_jsonl(paths['units']))
    if (mark['units_sha256'] != hashes['units'] or mark['vectors_sha256'] != hashes['vectors']
            or mark['model_sha256'] != hashes['model_dir'] or not mark['done'] == len(store) == n):
        raise SystemExit('refused: the vectors are incomplete, or of other units or another model')
    for i in range(0, n, BLOCK):
        norm = np.linalg.norm(np.asarray(store[i:i + BLOCK]), axis=1)
        if not (np.abs(norm - 1) < 1e-3).all():
            raise SystemExit('refused: a stored vector is not finite or not of unit length')
    at = np.unique(np.linspace(0, n - 1, sample).astype(int))
    wanted = set(at.tolist())
    texts = [u['text'] for i, u in enumerate(ec.read_jsonl(paths['units'])) if i in wanted]
    lowest = float((ec.vectors(embedder, texts) * store[at]).sum(axis=1).min())
    if lowest < 0.999:
        raise SystemExit(f'refused: stored vectors do not match the model (lowest cosine {lowest:.4f})')
    return lowest


# --- position anchor --------------------------------------------------------------------------------

def without_length(x, words, doc) -> np.ndarray:
    """What is left of the score after its own straight line on log word count in every document."""
    out, logs = np.array(x, float), np.log(words)
    for d in np.unique(doc):
        at = doc == d
        a, b = logs[at] - logs[at].mean(), out[at] - out[at].mean()
        out[at] = b - a * (a @ b / (a @ a) if a @ a else 0)
    return out


def position_figures(x, pos, doc, docs, draws: int = DRAWS) -> dict:
    """Mean over documents of Spearman(score, position), document bootstrap and circular-shift null."""
    rng, rho, null = np.random.default_rng(SEED), [], np.zeros(draws)
    for d in docs:
        at = doc == d
        if at.sum() < LEAST:
            continue
        a, b = (es.ranks(v[at]) - (at.sum() + 1) / 2 for v in (x, pos))
        norm = np.sqrt((a @ a) * (b @ b))
        if not norm:
            continue
        shifted = np.fft.irfft(np.fft.rfft(b) * np.conj(np.fft.rfft(a)), len(a)) / norm
        rho.append(a @ b / norm)
        null += shifted[rng.integers(0, len(a), draws)]
    if not rho:
        return {'documents': 0}
    rho, null = np.array(rho), null / len(rho)
    boot = rho[rng.integers(0, len(rho), (draws, len(rho)))].mean(axis=1)
    mean = float(rho.mean())
    return {'mean': mean, 'ci': es.interval(boot), 'null': es.interval(null),
            'p_shift': float((1 + (np.abs(null) >= abs(mean)).sum()) / (1 + draws)),
            'documents': len(rho), 'documents_positive': int((rho > 0).sum())}


def position_reading(expected, raw, left) -> str:
    def found(r):
        return bool(r['documents']) and r['ci'][0] * r['ci'][1] > 0 and r['p_shift'] < 0.05
    if not (found(raw) and found(left) and raw['mean'] * left['mean'] > 0):
        return 'no trend found'
    if expected == 'none':
        return 'trend, none was expected'
    return 'as expected' if (raw['mean'] > 0) == (expected == 'later') else 'opposite to the expectation'


def position_anchor(scores, floor, rows, names, status, expect) -> dict:
    k = rows['keep']
    doc, pos, words = rows['doc'][k], rows['pos'][k], rows['raw_words'][k]
    every = np.arange(len(rows['area']))
    groups = {'all': every} | {a: every[rows['area'] == i] for i, a in enumerate(rows['areas'])}
    at_random = np.zeros(floor.shape[1])
    big = [d for d in every if (doc == d).sum() >= LEAST]
    for d in big:
        at_random += es.spearman_columns(pos[doc == d][:, None], floor[k][doc == d])[0] / len(big)
    out = {}
    for j, name in enumerate(names):
        x = scores[k, j].astype(float)
        left = without_length(x, words, doc)
        got = {g: {'raw': position_figures(x, pos, doc, docs), 'without_length': position_figures(left, pos, doc, docs)}
               for g, docs in groups.items()}
        z = (x - x.mean()) / x.std()
        fifth = np.minimum((pos * 5).astype(int), 4)
        want = expect.get(name, NO_EXPECTATION) if status[name] == 'headline' else NO_EXPECTATION
        out[name] = got | {
            'status': status[name], 'expected': want['direction'],
            'random_share': float((np.abs(at_random) >= abs(got['all']['raw']['mean'])).mean()),
            'reading': position_reading(want['direction'], got['all']['raw'], got['all']['without_length']),
            'mean_z_by_fifth': [float(np.mean([z[(doc == d) & (fifth == f)].mean() for d in big
                                               if ((doc == d) & (fifth == f)).any()])) for f in range(5)]}
    return out


# --- samples ----------------------------------------------------------------------------------------

def read_rows(rows) -> list[tuple[int, str]]:
    """``READ`` seeded (row, family) of marked sentences; the families take turns."""
    rng, queues = np.random.default_rng(SEED), []
    for i, f in enumerate(FAMILIES):
        at = np.flatnonzero((rows['label'] == SUPPORTED) & rows['keep'] & (rows['families'] >> i & 1 == 1))
        queues.append([(int(r), f) for r in rng.permutation(at)])
    out, used = [], set()
    while len(out) < READ and any(queues):
        for q in queues:
            while q and q[0][0] in used:
                q.pop(0)
            if q and len(out) < READ:
                out.append(q.pop(0))
                used.add(out[-1][0])
    return out


def read_sample(paths, out) -> int:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = dict(read_rows(load(paths)))
    with (out / 'read-sample.jsonl').open('w', encoding='utf-8') as fh:
        for i, u in enumerate(ec.read_jsonl(paths['units'])):
            if i in chosen:
                fh.write(json.dumps({'key': f'{i}:{chosen[i]}', 'family': chosen[i], 'text': u['text'],
                                     'masked': mask(u['text'])[0]}, ensure_ascii=False) + '\n')
    return len(chosen)


def read_result(rows, verdicts) -> dict:
    """Precision per family; refuses verdicts that are not exactly on the seeded sample."""
    got = {v['key']: v['ok'] for v in ec.read_jsonl(verdicts)}
    sample = read_rows(rows)
    if set(got) != {f'{r}:{f}' for r, f in sample} or not all(isinstance(v, bool) for v in got.values()):
        raise SystemExit('refused: the verdicts do not answer exactly the seeded sample')
    out = {}
    for f in FAMILIES:
        ok = [got[f'{r}:{g}'] for r, g in sample if g == f]
        out[f] = {'read': len(ok), 'ok': sum(ok)}
    return {'families': out, 'dropped': [f for f, v in out.items() if v['read'] and (
        v['read'] < LEAST_READ or v['ok'] / v['read'] < PRECISION)]}


def match(rows) -> tuple[np.ndarray, int]:
    """(pairs of rows (supported, plain) of one document, supported sentences left without a partner)."""
    rng, pairs, unmatched = np.random.default_rng(SEED), [], 0
    logs = np.log(rows['words'])
    for d in np.unique(rows['doc']):
        here = (rows['doc'] == d) & rows['keep']
        free = list(np.flatnonzero(here & (rows['label'] == PLAIN)))
        for s in rng.permutation(np.flatnonzero(here & (rows['label'] == SUPPORTED)))[:PER_DOCUMENT]:
            c = np.array(free, int)
            length, place = np.abs(logs[c] - logs[s]), np.abs(rows['pos'][c] - rows['pos'][s])
            cost = np.where((length <= LENGTH_CALIPER) & (place <= POSITION_CALIPER),
                            length / LENGTH_CALIPER + place / POSITION_CALIPER, np.inf)
            if not len(c) or not np.isfinite(cost.min()):
                unmatched += 1
                continue
            pairs.append((int(s), int(free.pop(int(cost.argmin())))))
    return np.array(pairs, int).reshape(-1, 2), unmatched


def natural_sample(rows) -> np.ndarray:
    """Seeded sentences at their natural rate, from documents whose author uses marks."""
    rng, out = np.random.default_rng(SEED + 1), []
    for d in np.unique(rows['doc']):
        here = (rows['doc'] == d) & rows['keep']
        if (here & (rows['label'] == SUPPORTED)).sum() >= USES_MARKS:
            out += rng.permutation(np.flatnonzero(here & (rows['label'] != EXCLUDED)))[:NATURAL].tolist()
    return np.array(sorted(out), int)


def sample_rows(rows) -> np.ndarray:
    return np.unique(np.concatenate([match(rows)[0].ravel(), natural_sample(rows)]))


def masked_texts(paths, rows, chosen) -> dict[int, str]:
    wanted = set(chosen.tolist())
    return {i: mask(u['text'])[0] for i, u in enumerate(ec.read_jsonl(paths['units'])) if i in wanted}


def _resample(doc, draws=DRAWS):
    """Documents renumbered without gaps, and the bootstrap draws over them."""
    doc = np.unique(doc, return_inverse=True)[1]
    return doc, es.document_draws(int(doc.max()) + 1, draws, SEED)


def coin_width(pair_doc) -> float:
    """Width of the document interval of the matched AUC when every pair is a fair coin."""
    if not len(pair_doc):
        return 1.0
    doc, draws = _resample(pair_doc)
    rng = np.random.default_rng(SEED)
    return float(np.mean([np.ptp(es.interval(es.bootstrap_mean(rng.integers(0, 2, len(doc)).astype(float), doc, draws)))
                          for _ in range(20)]))


def sample_report(rows) -> dict:
    """Counts of labels, marks and both samples; made before any score is."""
    k, unit_area = rows['keep'], rows['area'][rows['doc']]
    pairs, unmatched = match(rows)
    natural = natural_sample(rows)
    by_area = {}
    for i, a in enumerate(rows['areas']):
        at = k & (unit_area == i)
        by_area[a] = {'documents': int((rows['area'] == i).sum()), 'sentences': int(at.sum()),
                      'supported': int((at & (rows['label'] == SUPPORTED)).sum()),
                      'plain': int((at & (rows['label'] == PLAIN)).sum()),
                      'excluded': int((at & (rows['label'] == EXCLUDED)).sum()),
                      'pairs': int((unit_area[pairs[:, 0]] == i).sum()),
                      'natural': int((unit_area[natural] == i).sum())} | {
            f: int((at & (rows['label'] == SUPPORTED) & (rows['families'] >> j & 1 == 1)).sum())
            for j, f in enumerate(FAMILIES)}
    return {'by_area': by_area, 'duplicates': int((~k).sum()), 'pairs': len(pairs), 'unmatched': unmatched,
            'pair_documents': len(np.unique(rows['doc'][pairs[:, 0]])), 'natural': len(natural),
            'natural_supported': int((rows['label'][natural] == SUPPORTED).sum()),
            'natural_documents': len(np.unique(rows['doc'][natural])),
            'coin_width': coin_width(rows['doc'][pairs[:, 0]]),
            'sample_sha256': hashlib.sha256(json.dumps([pairs.tolist(), natural.tolist()]).encode()).hexdigest()}


# --- marker lexicon ---------------------------------------------------------------------------------

def lexicon_record(version: int, names, headline) -> dict:
    """What the freeze says about the marker lexicon; refuses a headline dimension without a marker score."""
    try:
        families = em.families(version)
    except ValueError:
        raise SystemExit(f'refused: there is no lexicon version {version}') from None
    known = em.dimensions(version)
    if missing := [n for n in headline if n not in known]:
        raise SystemExit(f'refused: headline dimension {", ".join(missing)} has no marker score in lexicon '
                         f'version {version}')
    return {'version': version, 'sha256': hashlib.sha256(json.dumps(families, sort_keys=True).encode()).hexdigest(),
            'without_marker_score': [n for n in names if n not in known]}


def frozen_lexicon(frozen) -> dict:
    """The lexicon of a freeze; a freeze from before EP-20 is refused and not read as version 2."""
    if 'lexicon' not in frozen:
        raise SystemExit('refused: freeze.json names no lexicon version. It was made before the version was a setting '
                         '(markers were scored with version 2). Make a new freeze with --lexicon, or repeat that run '
                         'from its own commit')
    return frozen['lexicon']


def marker_scores(texts, names, version: int) -> np.ndarray:
    """Marker score M per text (rows) and dimension (columns) by one lexicon version."""
    texts = list(texts)
    scored = [em.score(t, version) for t in texts]
    return np.array([[s[n]['score'] for n in names] for s in scored], float).reshape(len(texts), len(names))


def cue_scores(texts) -> np.ndarray:
    """Surface cues ``CUES`` per masked text (rows): matches per word."""
    patterns = [re.compile(p) for p in CUES.values()]
    return np.array([[sum(1 for _ in p.finditer(t)) / max(1, len(t.split())) for p in patterns] for t in texts],
                    float).reshape(-1, len(patterns))


# --- support anchor and prediction ------------------------------------------------------------------

def embed_masked(paths, out, rows, embedder, model_sha) -> tuple[np.ndarray, dict[int, str]]:
    """Vectors of the masked sample texts in ``masked-vectors.npy``; resumes after the last chunk."""
    chosen = sample_rows(rows)
    texts = masked_texts(paths, rows, chosen)
    path, mark = Path(out) / 'masked-vectors.npy', Path(out) / 'masked-vectors.json'
    key = {'texts_sha256': hashlib.sha256(json.dumps([texts[i] for i in chosen]).encode()).hexdigest(),
           'model_sha256': model_sha, 'count': len(chosen)}
    state = json.loads(mark.read_text()) if mark.exists() and path.exists() else {}
    if {k: state.get(k) for k in key} != key:
        state = key | {'done': 0}
        np.lib.format.open_memmap(path, 'w+', np.float32, (len(chosen), embedder.dims)).flush()
    store = np.lib.format.open_memmap(path, 'r+')
    while state['done'] < len(chosen):
        part = [texts[i] for i in chosen[state['done']:state['done'] + CHUNK]]
        store[state['done']:state['done'] + len(part)] = ec.vectors(embedder, part)
        store.flush()
        state['done'] += len(part)
        mark.write_text(json.dumps(state))
        print('masked', state['done'], 'of', len(chosen), flush=True)
    return chosen, texts


def support_figures(a, b, doc, groups, at_random) -> dict:
    """Matched AUC of one score: ``a`` supported, ``b`` its plain partner, ``doc`` per pair."""
    wins = (a > b) + 0.5 * (a == b)

    def one(at):
        d, draws = _resample(doc[at])
        return {'auc': float(wins[at].mean()), 'ci': es.interval(es.bootstrap_mean(wins[at], d, draws)),
                'pairs': int(at.sum()), 'documents': int(d.max()) + 1}
    whole = one(np.ones(len(a), bool))
    each = np.array([wins[doc == d].mean() for d in np.unique(doc) if (doc == d).sum() >= 5])
    return {'all': whole, 'documents_of_5': len(each), 'documents_above_half': int((each > 0.5).sum()),
            'random_share': float((np.abs(at_random - 0.5) >= abs(whole['auc'] - 0.5)).mean()),
            'groups': {g: one(at) for g, at in groups.items() if at.sum() >= LEAST}}


def auc_draws(x, y, doc, draws) -> dict:
    """AUC of ``x`` for ``y`` (ties half), pooled and within documents, with its bootstrap draws."""
    n = draws.shape[1]
    wins = np.zeros((n, n))
    for b in np.unique(doc[~y]):
        ref = np.sort(x[~y & (doc == b)])
        above = (np.searchsorted(ref, x[y], 'left') + np.searchsorted(ref, x[y], 'right')) / 2
        wins[:, b] = np.bincount(doc[y], weights=above, minlength=n)
    p, q = (np.bincount(doc[g], minlength=n).astype(float) for g in (y, ~y))
    c = np.stack([np.bincount(d, minlength=n) for d in draws]).astype(float)
    own = np.diag(wins)
    with np.errstate(invalid='ignore', divide='ignore'):
        return {'auc': float(wins.sum() / (p.sum() * q.sum())), 'within': float(own.sum() / (p @ q)),
                'auc_draws': ((c @ wins) * c).sum(axis=1) / ((c @ p) * (c @ q)),
                'within_draws': (c @ own) / (c @ (p * q))}


def folds(doc, count: int = FOLDS, seed: int = SEED):
    """(training, test) masks; a document is never in both."""
    docs = np.random.default_rng(seed).permutation(np.unique(doc))
    for f in range(count):
        test = np.isin(doc, docs[f::count])
        if test.any():
            yield ~test, test


def fit_logistic(X, y, ridge=RIDGE) -> np.ndarray:
    """Ridge logistic regression by Newton steps; column 0 is the constant and is not penalised.

    ``ridge``: one penalty, or one per column after the constant."""
    beta, penalty = np.zeros(X.shape[1]), np.empty(X.shape[1])
    penalty[0], penalty[1:] = 1e-9, ridge
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        hessian = (X * (p * (1 - p))[:, None]).T @ X + np.diag(penalty)
        step = np.linalg.solve(hessian, X.T @ (y - p) - penalty * beta)
        beta += step
        if np.abs(step).max() < 1e-8:
            return beta
    raise SystemExit('refused: a logistic regression did not converge')


def out_of_fold(X, y, doc, seed: int = SEED) -> np.ndarray:
    out = np.empty(len(y))
    for train, test in folds(doc, FOLDS, seed):
        mean, sd = X[train].mean(axis=0), X[train].std(axis=0)
        Z = np.column_stack([np.ones(len(X)), (X - mean) / np.where(sd > 0, sd, 1)])
        out[test] = Z[test] @ fit_logistic(Z[train], y[train].astype(float))
    return out


def gain_over(best, other) -> dict:
    return {'value': float(best['auc'] - other['auc']), 'ci': es.interval(best['auc_draws'] - other['auc_draws']),
            'within': float(best['within'] - other['within']),
            'within_ci': es.interval(best['within_draws'] - other['within_draws'])}


def gains(best, with_cues, rivals) -> dict:
    """Gain per rival; over the cues it is what the score adds to them (``with_cues``: cues and score)."""
    return {n: gain_over(with_cues if n == 'cues' else best, rivals[n]) for n in RIVALS}


def rule_met(gain, rivals=RIVALS) -> bool:
    """The rule "helps"."""
    return bool(gain['baseline']['value'] >= GAIN and all(gain[n]['ci'][0] > 0 for n in rivals)
                and gain['baseline']['within_ci'][0] > 0)


def reading(gain) -> str:
    """helps, no gain or not decided (``three_readings`` in the definitions)."""
    if rule_met(gain):
        return 'helps'
    over = gain['baseline']
    return 'no gain' if max(over['ci'][1], over['within_ci'][1]) < NO_GAIN else 'not decided'


def helps(y, doc, base, heads, randoms, markers, cues) -> dict:
    """Gain of the headline scores over the baseline, random directions, marker scores and surface cues."""
    doc, draws = _resample(doc)

    def model(*extra):
        return auc_draws(out_of_fold(np.column_stack([base, *extra]), y, doc), y, doc, draws)
    each = [model(r) for r in randoms]
    models = {'baseline': model(), 'headline': model(heads),
              'random': {k: np.mean([m[k] for m in each], axis=0) for k in each[0]}, 'markers': model(markers),
              'cues': model(cues), 'cues and headline': model(cues, heads)}
    best = models['headline']
    gain = gains(best, models['cues and headline'], models)
    return {'sentences': len(y), 'supported': int(y.sum()), 'documents': draws.shape[1],
            'models': {n: {'auc': float(m['auc']), 'ci': es.interval(m['auc_draws']), 'within': float(m['within']),
                           'within_ci': es.interval(m['within_draws'])} for n, m in models.items()},
            'gain': gain, 'random_seeds_beaten': int(sum(best['auc'] > m['auc'] for m in each)),
            'random_seeds': len(each), 'helps': rule_met(gain)}


def support_and_prediction(paths, out, rows, names, status, matrix, floor_matrix, embedder, model_sha, counts,
                           version):
    """The support anchor, then the prediction; counts only when the intervals cannot be narrow enough."""
    stop = {'stopped': True, 'coin_width': counts['coin_width'], 'pairs': counts['pairs']}
    if counts['coin_width'] >= WIDTH:
        return stop | {'reason': 'fair coins on the matched pairs already give too wide an interval'}, None
    chosen, texts = embed_masked(paths, out, rows, embedder, model_sha)
    at = {int(r): i for i, r in enumerate(chosen)}
    got = project(Path(out) / 'masked-vectors.npy', np.concatenate([matrix, floor_matrix]))
    pairs = match(rows)[0]
    a, b = (np.array([at[int(r)] for r in side]) for side in pairs.T)
    doc = rows['doc'][pairs[:, 0]]
    groups = {x: rows['area'][doc] == i for i, x in enumerate(rows['areas'])} | {
        f: rows['families'][pairs[:, 0]] >> i & 1 == 1 for i, f in enumerate(FAMILIES)}
    at_random = (got[a, len(names):] > got[b, len(names):]).mean(axis=0)
    figures = {n: {'status': status[n]} | support_figures(got[a, j], got[b, j], doc, groups, at_random)
               for j, n in enumerate(names)}
    heads = [j for j, n in enumerate(names) if status[n] == 'headline']
    widths = {names[j]: float(np.ptp(figures[names[j]]['all']['ci'])) for j in heads}
    if max(widths.values()) >= WIDTH:
        return stop | {'reason': 'a headline interval is too wide', 'widths': widths}, None
    support = {'stopped': False, 'dimensions': figures, 'widths': widths}

    natural = natural_sample(rows)
    here = np.array([at[int(r)] for r in natural])
    doc, pos = rows['doc'][natural], rows['pos'][natural]
    area = rows['area'][doc][:, None] == np.unique(rows['area'][doc])[None, :]
    base = np.column_stack([np.log(rows['words'][natural]), pos, pos ** 2, area])
    marked = [names[j] for j in heads]  # all of them have a marker score: lexicon_record
    markers = marker_scores((texts[int(r)] for r in natural), marked, version)
    cues = cue_scores(texts[int(r)] for r in natural)
    store = np.load(Path(out) / 'masked-vectors.npy', mmap_mode='r')
    draws = ed.random_directions(store.shape[1], RANDOM_SEEDS * len(heads), SEED + 2)
    noise = project(Path(out) / 'masked-vectors.npy', draws)[here].reshape(len(here), RANDOM_SEEDS, len(heads))
    prediction = helps(rows['label'][natural] == SUPPORTED, doc, base, got[here][:, heads],
                       [noise[:, s] for s in range(RANDOM_SEEDS)], markers, cues)
    return support, prediction | {'headline': [names[j] for j in heads], 'markers_of': marked}


# --- freeze and run ---------------------------------------------------------------------------------

def _hash(path):
    path = Path(path)
    if path.is_dir():
        return {p.name: ec.sha256(p) for p in sorted(path.iterdir()) if p.is_file()}
    return ec.sha256(path)


def _state(paths) -> dict:
    settings = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))}
    return {'files': {f: ec.sha256(ROOT / f) for f in CODE}, 'settings': settings, 'definitions': DEFINITIONS,
            'cues': dict(CUES), 'rules': {f: p.pattern for f, p in _PATTERNS.items()} | {'residue': _RESIDUE.pattern},
            'inputs': {k: _hash(paths[k]) for k in (*INPUTS, 'verdicts')}}


def freeze(paths, out, embedder, lexicon: int, headline=HEADLINE, expect=None, other_note=OTHER_NOTE) -> dict:
    """Write ``freeze.json``: hashes, definitions, expectations, the read and the samples. No score is made."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: str(Path(paths[k]).resolve()) for k in (*INPUTS, 'verdicts')}
    names = list(directions(paths))
    if not set(headline) <= set(names):
        raise SystemExit('refused: a headline dimension has no pairs')
    markers = lexicon_record(lexicon, names, headline)
    state = _state(paths)
    expect = expect or EXPECTED
    read = read_result(load(paths), paths['verdicts'])
    record = state | {
        'paths': paths, 'lowest_cosine_of_64': check_vectors(paths, state['inputs'], embedder),
        'lexicon': markers, 'headline': list(headline), 'other_note': other_note,
        'expected': {h: expect.get(h, NO_EXPECTATION) for h in headline}, 'read': read,
        'samples': sample_report(load(paths, read['dropped'])), 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (out / 'freeze.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
    return record


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return None if isinstance(x, float) and x != x else x


def run(out, embedder) -> dict:
    out = Path(out)
    frozen = json.loads((out / 'freeze.json').read_text(encoding='utf-8'))
    paths, lexicon = frozen['paths'], frozen_lexicon(frozen)
    changed = [k for k, v in json.loads(json.dumps(_state(paths))).items() if frozen.get(k) != v]
    if changed:
        raise SystemExit(f'refused: {", ".join(changed)} differ from freeze.json')
    rows = load(paths, frozen['read']['dropped'])
    counts = sample_report(rows)
    if counts != frozen['samples']:
        raise SystemExit('refused: the samples differ from freeze.json')
    table = directions(paths)
    if lexicon != lexicon_record(lexicon['version'], list(table), frozen['headline']):
        raise SystemExit('refused: the lexicon differs from freeze.json')
    names = frozen['headline'] + [n for n in table if n not in frozen['headline']]
    status = {n: 'headline' if n in frozen['headline'] else frozen['other_note'] for n in names}
    matrix = np.stack([table[n] for n in names])
    floor = ed.random_directions(matrix.shape[1], FLOOR_DRAWS, SEED)
    got = project(paths['vectors'], np.concatenate([matrix, floor]))
    result = {'freeze_sha256': ec.sha256(out / 'freeze.json'), 'caution': DEFINITIONS['caution'],
              'lexicon': lexicon, 'samples': counts, 'read': frozen['read'],
              'position': position_anchor(got[:, :len(names)], got[:, len(names):], rows, names, status,
                                          frozen['expected'])}
    result['support'], result['prediction'] = support_and_prediction(
        paths, out, rows, names, status, matrix, floor, embedder, frozen['inputs']['model_dir'], counts,
        lexicon['version'])
    result = _plain(result)
    (out / 'results.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    (out / 'tables.md').write_text(tables(result), encoding='utf-8')
    return result


# --- tables -----------------------------------------------------------------------------------------

def _f(x) -> str:
    return 'n/a' if x is None else f'{x:.3f}' if isinstance(x, float) else f'{x:,}' if isinstance(x, int) else str(x)


def _ci(v, ci) -> str:
    return f'{_f(v)} ({_f(ci[0])} to {_f(ci[1])})'


def _table(head, body) -> str:
    return '\n'.join('| ' + ' | '.join(map(_f, r)) + ' |' for r in (head, ['---'] * len(head), *body)) + '\n'


def lexicon_line(lexicon) -> str:
    without = lexicon['without_marker_score']
    return (f'Lexicon version {lexicon["version"]} for every marker score. '
            + (f'No marker score in this version: {", ".join(without)}.' if without else 'Every dimension has one.') + '\n')


def tables(result) -> str:
    """Numbers-only Markdown of one run."""
    areas = result['samples']['by_area']
    out = [lexicon_line(result['lexicon']), '### Mark precision (LLM evaluator, not expert)\n', _table(
        ['Family', 'Read', 'Ok', 'Dropped'],
        [[f, v['read'], v['ok'], 'yes' if f in result['read']['dropped'] else 'no']
         for f, v in result['read']['families'].items()])]
    columns = list(next(iter(areas.values())))
    out += ['### Marks and samples per area\n', _table(
        ['Count', *areas, 'Total'],
        [[c.replace('_', ' '), *(a[c] for a in areas.values()), sum(a[c] for a in areas.values())] for c in columns])]
    body, by_area, fifths = [], [], []
    for n, p in result['position'].items():
        for kind in ('raw', 'without_length'):
            r = p['all'][kind]
            body.append([n, p['status'], kind.replace('_', ' '), _ci(r['mean'], r['ci']),
                         f'{_f(r["null"][0])} to {_f(r["null"][1])}', r['p_shift'],
                         f'{r["documents_positive"]} of {r["documents"]}',
                         p['random_share'] if kind == 'raw' else '', p['expected'], p['reading']])
            by_area.append([n, kind.replace('_', ' '), *(
                f'{_ci(p[a][kind]["mean"], p[a][kind]["ci"])}, p {_f(p[a][kind]["p_shift"])}, '
                f'{p[a][kind]["documents_positive"]} of {p[a][kind]["documents"]}'
                if p[a][kind]['documents'] else 'n/a' for a in areas)])
        fifths.append([n, *p['mean_z_by_fifth']])
    out += ['### Position: mean over documents of Spearman(score, place)\n', _table(
        ['Dimension', 'Status', 'Score', 'Mean (95 %)', 'Shift null', 'p', 'Documents above 0',
         'Random directions as far', 'Expected', 'Reading'], body),
        '### Position per area: mean (95 %), shift p, documents above 0\n',
        _table(['Dimension', 'Score', *areas], by_area),
        '### Mean z score per fifth of the document (descriptive)\n',
        _table(['Dimension', 'First', 'Second', 'Third', 'Fourth', 'Last'], fifths)]
    s, p = result['support'], result['prediction']
    if s['stopped']:
        return '\n'.join(out + [f'### Support: stopped\n\n{s["reason"]}; pairs {s["pairs"]}, coin width '
                                f'{_f(s["coin_width"])}\n'])
    dims = s['dimensions']
    out += [f'{result["caution"]}\n', '### Support: matched AUC, marks removed from the text\n', _table(
        ['Dimension', 'Status', 'AUC (95 %)', 'Pairs', 'Documents', 'Documents above 0.5 (5 or more pairs)',
         'Random directions as far'],
        [[n, d['status'], _ci(d['all']['auc'], d['all']['ci']), d['all']['pairs'], d['all']['documents'],
          f'{d["documents_above_half"]} of {d["documents_of_5"]}', d['random_share']] for n, d in dims.items()]),
        '### Support per area and mark family\n', _table(
        ['Group', 'Pairs', 'Documents', *dims],
        [[g, v['pairs'], v['documents'], *(_ci(d['groups'][g]['auc'], d['groups'][g]['ci']) for d in dims.values())]
         for g, v in next(iter(dims.values()))['groups'].items()])]
    out += ['### Prediction of the author\'s mark, whole documents held out\n',
            f'{p["sentences"]:,} sentences, {p["supported"]:,} supported, {p["documents"]} documents. The frozen rule '
            f'is {"met" if p["helps"] else "not met"} on the whole label (a description, not a test of help). '
            f'Random seeds beaten: {p["random_seeds_beaten"]} of '
            f'{p["random_seeds"]}.\n',
            _table(['Model', 'AUC (95 %)', 'Within documents (95 %)'],
                   [[n, _ci(m['auc'], m['ci']), _ci(m['within'], m['within_ci'])] for n, m in p['models'].items()]),
            _table(['Gain of headline over', 'AUC (95 %)', 'Within documents (95 %)'],
                   [[n + ' (added to them)' * (n == 'cues'), _ci(g['value'], g['ci']), _ci(g['within'], g['within_ci'])] for n, g in p['gain'].items()])]
    return '\n'.join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=('read-sample', 'freeze', 'run'))
    ap.add_argument('--out', type=Path, required=True)
    for name in (*INPUTS, 'verdicts', 'expect'):
        ap.add_argument('--' + name.replace('_', '-'), type=Path)
    ap.add_argument('--lexicon', type=int, help='freeze: version of the marker lexicon (required)')
    ap.add_argument('--headline', nargs='+', default=list(HEADLINE))
    ap.add_argument('--other-note', default=OTHER_NOTE, help='printed beside the dimensions not in --headline')
    args = ap.parse_args(argv)
    if args.cmd == 'run':
        frozen = json.loads((args.out / 'freeze.json').read_text(encoding='utf-8'))
        result = run(args.out, ec.bge_m3(frozen['paths']['model_dir'], THREADS))
        print(json.dumps({'helps': (result['prediction'] or {}).get('helps'), 'stopped': result['support']['stopped']}))
        return 0
    needed = INPUTS + (('verdicts', 'lexicon') if args.cmd == 'freeze' else ())
    if missing := [n for n in needed if getattr(args, n) is None]:
        ap.error('missing: ' + ', '.join('--' + n.replace('_', '-') for n in missing))
    paths = {n: getattr(args, n) for n in needed if n != 'lexicon'}
    if args.cmd == 'read-sample':
        print(read_sample(paths, args.out))
        return 0
    expect = json.loads(args.expect.read_text(encoding='utf-8')) if args.expect else None
    record = freeze(paths, args.out, ec.bge_m3(args.model_dir, THREADS), args.lexicon, args.headline, expect,
                    args.other_note)
    print(json.dumps({k: record[k] for k in ('frozen_at', 'lexicon', 'lowest_cosine_of_64', 'read', 'samples')}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
