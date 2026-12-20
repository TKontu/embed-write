"""MV-136 (D-162): one candidate mark, ``states_a_limitation``: do two readers agree on it, and does it say more than the role?

Caller: its own command line (unwired in product code by design; MV-135 reads the label files if the mark is added)::

    python -m experiments.d162_limitation_mark fetch --allow-network                      (Step 1, once, public text only)
    python -m experiments.d162_limitation_mark sample | freeze | verify-freeze            (Step 1, no request)
    python -m experiments.d162_limitation_mark ready [--label]                            (Step 2 and 3, first)
    python -m experiments.d162_limitation_mark read --reader gemma|qwen --model "$GQ_MODEL"            (Step 2)
    python -m experiments.d162_limitation_mark score                                                   (Step 2)
    python -m experiments.d162_limitation_mark repair --reader gemma|qwen --model "$GQ_MODEL"          (only if it is named)
    python -m experiments.d162_limitation_mark label --reader gemma|qwen --model "$GQ_MODEL" [--repair]  (Step 3)
    python -m experiments.d162_limitation_mark label-table                                             (Step 3)

The wording is ``flags_limitation`` of D-114 with three exclusions of the D-117 advisory; ``EDITS`` lists every difference.
The prompts, the reader, its journal and repeats are MV-127's and MV-128's; the licence check, cleaning, sections and
stretches are OOD-01's: all imported and not changed. ``decide`` is the one rule of D-162. ``read`` refuses until the
record and the decision that freezes the scheme stand on ``origin/main``, ``label`` until a decision there adds the mark.
LLM-built and provisional: no expert or operator judged a sentence. ``test_half`` is refused by document id.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import NamedTuple
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from experiments import closed_labelling as cl
from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as d114
from experiments import d116_public_ood_eval as ood
from experiments import d132_definition_round as d132
from experiments import d135_own_conclusion as d135
from experiments import moves_reader_budget as budget
from service.network_guard import NetworkGuardError, NetworkPolicy, check_url

REPO = d132.REPO


class At(NamedTuple):
    """Every place this row reads or writes."""
    output: Path
    out: Path
    public: Path
    record: Path
    decisions: Path


PRODUCTION = At(output=d132.MAIN_OUTPUT, out=d132.MOVES / 'mv136-r313', public=d132.MAIN_OUTPUT / 'public-mv136',
                record=REPO / 'experiments' / 'preregistration' / 'd162_limitation_mark.json',
                decisions=REPO / 'docs' / 'decisions.md')
MARK = 'states_a_limitation'
SCHEME_LINE = 'Scheme-Frozen: wording-M+states_own_conclusion'  # a whole line of the decision that freezes the scheme
MARK_LINE = f'Mark-Added: {MARK}'  # a whole line of the later decision that adds the mark
MODELS = {who: f'{d135.CARD[who]}.{name}' for who, name in d132.READERS.items()}  # D-142: a reader stays on its card
PER_STRATUM, PER_DOC = 5, ood.TARGET_SENTS_PER_DOC
SEED = dict(choice=136001, stretches=136002, bootstrap=136003)
# Mean seconds a request, the longer of the stored rounds: MV-127 for the role, MV-128 for a mark.
SECONDS = dict(gemma=dict(role=0.75, mark=0.35), qwen=dict(role=3.03, mark=1.47))


def _refuse(text: str) -> SystemExit:
    return SystemExit(f'refused: {text}')


# --- the wording --------------------------------------------------------------------------------------------------

EXCLUSIONS = (  # field 2 of the advisory's Track 1 mark prompt, word for word; its fourth is not one the operator named
    'Critiques of external prior literature/baselines used solely to motivate the paper ("Existing heuristics suffer from '
    'high variance").',
    'Solved/prevented problems ("Gradient clipping prevents divergence").',
    'Neutral domain error/loss/noise variables or failure-rate measurements ("We minimize L2 error", "Outage rates fell 12%").')


def source_mark() -> dict:
    return next(m for m in d114.build_atomic_scheme()['marks'] if m['name'] == 'flags_limitation')


def _edited() -> tuple[dict, tuple[dict, ...]]:
    """The mark, and every difference from D-114 in its order: place, old value, new value (None: taken out), reason."""
    mark, edits = source_mark(), []

    def edit(place, change, why):
        at = mark
        for key in place[:-1]:
            at = at[key]
        old = at[place[-1]]
        new = change(old)
        if new == old:
            raise _refuse(f'the text of D-114 at {place} is not the one this row was written for')
        if new is None:
            del at[place[-1]]
        else:
            at[place[-1]] = new
        edits.append(dict(at=list(place), old=old, new=new, why=why))
    edit(['name'], lambda x: MARK, 'The name D-162 gives the mark.')
    for field in ('parent_mv67', 'singular_example'):
        edit([field], lambda x: None, 'Not a field of the present marks and in no prompt.')
    edit(['no'], lambda x: x.replace(' -> scope_bounded)', ')'),
         'The scheme has no mark scope_bounded; the case stays a plain no.')
    edit(['no'], lambda x: f'{x} HARD EXCLUSIONS (force "no"): ' + ' '.join(EXCLUSIONS),
         'The three hard exclusions of the D-117 advisory, word for word (D-162).')
    edit(['contrastive_boundaries', 1, 'rule'], lambda x: x.replace('flags_limitation', MARK), 'The new name, twice.')
    edit(['contrastive_boundaries', 0], lambda x: None,
         'The whole rule sets the mark against scope_bounded, which the scheme does not have; its no cases stand in the no text.')
    edit(['near_misses', 0, 'why_not'], lambda x: x.replace(' (scope_bounded=yes)', ''),
         'The scheme has no mark scope_bounded; the near miss stays a plain no.')
    return mark, tuple(edits)


EDITS = _edited()[1]


def mark_text() -> dict:
    return _edited()[0]


def arms() -> dict[str, dict]:
    return {'M': d132.build_arms()['M']}


# Invented sentences; none stands in a prompt. They decide nothing.
CHECK = tuple(dict(yes=yes, kind=kind, text=text) for yes, kind, texts in (
    (True, 'plain yes', (
        'Half of the tide readings from the north pier were lost when the recorder flooded.',
        'Our count of foxes misses every animal that was active only in the small hours.',
        'A weakness of this survey is that no one checked the work of the translators.',
        'The glue model fails once the joint gets wet.',
        'We could not tell the effect of the new feed from that of the warmer barn.',
        'The scale drifted by several grams during the week, and we have no way to correct for it.',
        'Because the diarist wrote only on feast days, the record is biased towards good weather.',
        'The sorting program still crashes on letters that were written by two hands.')),
    (False, 'outside prior work', (
        'Earlier maps of the valley are full of errors, which is why a new survey was needed.',
        'Existing ferry timetables ignore the tides, and this motivates our own.',
        'Older dictionaries of the dialect rest on a handful of speakers, a gap this book sets out to fill.')),
    (False, 'problem already solved', (
        'A second lock keeps the gate from swinging open in a storm.',
        'The leak was cured by fitting a wider gasket before the trials began.',
        'Stirring the dye every hour stops it from settling at the bottom.')),
    (False, 'neutral error, loss or noise term', (
        'The loss is the sum of the squared errors of all four sensors.',
        'The noise level in the hall was measured at six places.',
        'The share of failed deliveries dropped from nine to four in a hundred.')),
    (False, 'scope, step or praise without a defect', (
        'The prices in this table leave out the cost of delivery.',
        'We took out duplicate cards before counting the loans.',
        'The new bells ring clear and true in every season.')),
) for text in texts)


def check_rows() -> list[dict]:
    return [{'doc': f'check-{k:02d}', 'section': 'sentence', 'area': 'synthetic', 'use': 'main', 'heading': None,
             'paragraphs': [{'text': x['text'], 'frame': [x['text']]}], 'stretch': [0, 1], 'source': 'synthetic'}
            for k, x in enumerate(CHECK)]


def check_share(answers) -> dict:
    """Share right for one reader; no answer is wrong."""
    wrong = Counter(x['kind'] for x, a in zip(CHECK, answers, strict=True) if int(a) != int(x['yes']))
    good = len(CHECK) - sum(wrong.values())
    return dict(right=good, of=len(CHECK), share=good / len(CHECK), wrong_by_kind=dict(sorted(wrong.items())))


def wording_hashes() -> dict[str, str]:
    """Digests of both prompts on MV-127's invented section and of the check; refused unless the role prompt is MV-127's."""
    now = {'arm M': d132._sha(d132.role_prompt('M', d135.VIEW, (0, 2), arms()).encode()),
           f'mark {MARK}': d132._sha(v3.build_mark_prompt(d135.VIEW, (0, 2), mark_text()).encode()),
           'rule check': d132._sha(d132._json_bytes(CHECK))}
    if d132._load(d132.DEFAULT_RECORD)['wording_sha256']['arm M'] != now['arm M']:
        raise _refuse('the wording of the role prompt is not arm M of MV-127')
    return now


# --- the one rule (D-162) -----------------------------------------------------------------------------------------

BARS = dict(answered='0.95', twice='0.95', same='0.90', kappa='0.60', share='0.35', sentences='0.01', documents=10)
LABELS = ('mark', 'role')
READINGS = tuple(f'{label}-{who}' for label in LABELS for who in d132.READERS)
CONDITIONS = ('kappa', 'share', 'sentences', 'documents')


def _ratio(a: int, b: int) -> Fraction | None:
    return Fraction(a, b) if b else None


def _whole(x) -> bool:
    return type(x) is int and x >= 0


def _answered(x) -> bool:
    return x is not None and x != 'unsure'


def reading_counts(first: list, again: list) -> dict[str, int]:
    """One reader, one label. ``again``: (place in ``first``, second answer). Unsure is no answer."""
    twice = [(first[i], x) for i, x in again if _answered(first[i]) and _answered(x)]
    return dict(sentences=len(first), answered=sum(map(_answered, first)), repeated=len(again), twice=len(twice),
                same=sum(a == b for a, b in twice))


def _exact(c: dict) -> dict[str, Fraction | None]:
    return dict(answered=_ratio(c['answered'], c['sentences']), twice=_ratio(c['twice'], c['repeated']),
                same=_ratio(c['same'], c['twice']))


def shares(c: dict) -> dict:
    """The counts with their shares. The repeat share is shown only where enough sentences have two answers (D-143)."""
    x = _exact(c)
    if not x['twice'] or x['twice'] < Fraction(BARS['twice']):
        x['same'] = None
    return dict(**c, **{f'{k}_share': None if v is None else float(v) for k, v in x.items()})


def validity(readings: dict[str, dict], repaired=()) -> dict:
    """Which readings are invalid, and whether the one repair is still there. A reading is one reader on one label. D-162
    item 4 gives each of the three causes a repair; it is asked for once, for all invalid readings together."""
    low = {}
    for name, c in readings.items():
        if not all(map(_whole, c.values())) or not (c['same'] <= c['twice'] <= c['repeated'] and c['answered'] <= c['sentences']):
            raise _refuse(f'impossible counts of {name}: {c}')
        x = _exact(c)
        causes = [k for k in ('answered', 'twice', 'same') if x[k] is None or x[k] < Fraction(BARS[k])]
        if causes:
            low[name] = [f'{k} of {name} is below {BARS[k]}' for k in causes]
    status = 'measured' if not low else 'not_measured' if repaired else 'repair'
    return dict(status=status, failed=[x for its in low.values() for x in its], repair=list(low) if status == 'repair' else [])


def kappa_of(t: dict) -> Fraction | None:
    """Cohen's kappa of the two-by-two table, exact. None if it is not defined."""
    a, b, c, d = t['both_yes'], t['only_gemma'], t['only_qwen'], t['both_no']
    n = a + b + c + d
    chance = (a + b) * (a + c) + (c + d) * (b + d)
    return Fraction((a + d) * n - chance, n * n - chance) if n * n != chance else None


def decide(readings: dict[str, dict], repaired=(), figures: dict | None = None) -> dict:
    """D-162, pure, from whole numbers and without rounding. ``figures`` counts over the sample: the two-by-two table of the
    mark, ``beside`` (both say yes, both gave a role, neither role is the limitation role), the ``documents`` those stand in,
    and all ``sentences``. It is looked at only if all four readings are valid. What is missing or undefined does not hold."""
    if set(readings) != set(READINGS) or not set(repaired) <= set(READINGS):
        raise _refuse('impossible list of readings')
    valid = validity({k: readings[k] for k in READINGS}, repaired)
    if valid['status'] != 'measured':
        return dict(valid, outcome=None if valid['repair'] else 'not_added')
    holds = dict.fromkeys(CONDITIONS, False)
    if figures is not None:
        f = {k: figures[k] for k in ('both_yes', 'only_gemma', 'only_qwen', 'both_no', 'beside', 'documents', 'sentences')}
        mark = [readings[f'mark-{who}'] for who in d132.READERS]
        if not all(map(_whole, f.values())) or not (
                f['documents'] <= f['beside'] <= f['both_yes'] and bool(f['documents']) == bool(f['beside'])
                and f['both_yes'] + f['only_gemma'] + f['only_qwen'] + f['both_no'] <= min(c['answered'] for c in mark)
                and {f['sentences']} == {c['sentences'] for c in readings.values()}):
            raise _refuse(f'impossible figures: {f}')
        got = dict(kappa=kappa_of(f), share=_ratio(f['beside'], f['both_yes']), sentences=_ratio(f['beside'], f['sentences']),
                   documents=f['documents'])
        holds = {k: got[k] is not None and got[k] >= Fraction(BARS[k]) for k in CONDITIONS}
    failed = [k for k in CONDITIONS if not holds[k]]
    return dict(valid, outcome='not_added' if failed else 'added', failed=failed)


# --- Step 1: the public text --------------------------------------------------------------------------------------

HOSTS = ('arxiv.org', 'export.arxiv.org', 'gutenberg.org', 'www.gutenberg.org')  # the last is where gutenberg.org leads
USER_AGENT = 'Mozilla/5.0 (compatible; text-fetch/1.0)'
PAUSE = 3.0
WINDOW = '202610010000 TO 202610312359'  # a closed month before the papers of OOD-01 and MV-127
A_CATEGORY = 100
BOOKS = {  # none of the thirty books of OOD-01 and MV-127; each file's own header title must fit
    'gutenberg_essays_humanities': (
        (25447, 'Bertrand Russell - Mysticism and Logic and Other Essays'), (10732, 'Arthur Schopenhauer - Studies in Pessimism'),
        (10741, 'Arthur Schopenhauer - The Wisdom of Life'), (5117, 'William James - The Meaning of Truth'),
        (4583, 'David Hume - Dialogues Concerning Natural Religion'), (5500, 'Francis Bacon - The Advancement of Learning'),
        (59, 'Rene Descartes - A Discourse on Method'), (6312, 'Ralph Waldo Emerson - Representative Men'),
        (16769, 'G. K. Chesterton - Orthodoxy'), (470, 'G. K. Chesterton - Heretics'),
        (26842, 'George Santayana - The Sense of Beauty'), (26163, 'Henri Bergson - Creative Evolution'),
        (2398, 'Walter Pater - The Renaissance Studies in Art and Poetry'), (11984, 'William James - A Pluralistic Universe'),
        (40089, 'John Dewey - Reconstruction in Philosophy'), (11068, 'William Hazlitt - The Spirit of the Age')),
    'gutenberg_social_treatises': (
        (27083, 'John Stuart Mill - The Subjection of Women'), (5669, 'John Stuart Mill - Considerations on Representative Government'),
        (944, 'Charles Darwin - The Voyage of the Beagle'), (14558, 'Alfred Russel Wallace - Darwinism'),
        (4341, 'Peter Kropotkin - Mutual Aid'), (4359, 'Walter Bagehot - Lombard Street'),
        (4351, 'Walter Bagehot - The English Constitution'), (2931, 'Thomas Henry Huxley - Evidence as to Man\'s Place in Nature'),
        (14000, 'John Tyndall - Six Lectures on Light'), (15487, 'Jane Addams - Democracy and Social Ethics'),
        (6335, 'Charles Lyell - The Antiquity of Man'), (17306, 'Friedrich Engels - The Condition of the Working-Class in England'),
        (16287, 'William James - Talks to Teachers on Psychology'), (41386, 'John Dewey - Human Nature and Conduct'),
        (38535, 'Norman Angell - The Great Illusion'), (24253, 'William Graham Sumner - Folkways'))}
# Every file on this machine with public text that a row of this project has read, and the private slices that were labelled.
ID_POOLS = ('public-ood-eval/manifest.json', 'public-mv127/manifest.json', 'public-ood-rd04/pairs_manifest.json')
TEXT_POOLS = ('public-ood-eval/sections.jsonl', 'public-mv127/sections.jsonl', 'public-ood-topup/topup_dataset.jsonl')
ABSTRACTS = {**{f'public/csabstruct/{n}.jsonl': 'sentences' for n in ('train', 'dev', 'test')},
             'public/scifact/corpus.jsonl': 'abstract'}
SLICES = tuple(f'moves/{m}/sections.jsonl' for m in d132.CLOSED_SLICES)


def may_fetch(url: str) -> bool:
    """The house guard, and exactly the four hosts over https: the guard alone lets this machine's own addresses through."""
    try:
        check_url(url, NetworkPolicy.allow_remote(HOSTS))
        parts = urllib.parse.urlsplit(url)
        return parts.scheme == 'https' and parts.hostname in HOSTS and parts.port in (None, 443)
    except (NetworkGuardError, ValueError):
        return False


class Follow(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to a host of the list, and after the same pause."""

    def __init__(self, sleep):
        self.sleep = sleep

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not may_fetch(newurl):
            raise urllib.error.URLError('redirect to another host refused')
        self.sleep(PAUSE)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Web:
    """Pages of the four hosts. Each reply is stored, so a stopped fetch goes on and the choice can be run again offline. A
    page that is not there is an answer (None); anything else than a page stops the fetch."""

    def __init__(self, folder: Path, opener=None, sleep=time.sleep):
        self.folder, self.sleep = Path(folder) / 'replies', sleep
        self.opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), Follow(sleep))

    def _store(self, name: str, data: bytes) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / 'part').write_bytes(data)
        os.replace(self.folder / 'part', self.folder / name)

    def get(self, url: str) -> bytes | None:
        if not may_fetch(url):
            raise _refuse(f'the host of {url} is not one this fetch may use')
        name, host = d132._sha(url.encode()), urllib.parse.urlsplit(url).hostname
        if (self.folder / f'{name}.missing').is_file():
            return None
        if (self.folder / f'{name}.page').is_file():
            return (self.folder / f'{name}.page').read_bytes()
        self.sleep(PAUSE)
        try:
            with self.opener.open(urllib.request.Request(url, headers={'User-Agent': USER_AGENT}), timeout=60) as reply:
                data = reply.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                self._store(f'{name}.missing', b'')
                return None
            raise SystemExit(f'stopped: {host} answered {exc.code}; nothing more is asked') from None
        except (http.client.HTTPException, OSError) as exc:
            raise SystemExit(f'stopped: {host} gave no answer ({exc}); the same command goes on') from None
        self._store(f'{name}.page', data)
        return data


def sentence_hash(sentence: str) -> str:
    return d132._sha(d132.text_key(sentence).encode())


def _source_key(doc_id: str) -> str:
    """The paper or the book behind a document id, whatever stratum it stood in."""
    return doc_id.split('__', 1)[1]


def known(at: At) -> tuple[set[str], set[str]]:
    """(papers and books, hashes of sentences) of which something was read before in any row."""
    ids, texts = set(), set()
    for name in ID_POOLS:
        obj = d132._load(at.output / name)
        ids |= {_source_key(d) for d in (obj['all_docs'] if 'all_docs' in obj else [x['doc_id'] for x in obj['documents']])}
    for name in TEXT_POOLS:
        for r in d132.load_rows(at.output / name):
            ids.add(_source_key(r['doc']))
            texts.update(d132._frames(r))
    for name, field in ABSTRACTS.items():
        texts.update(s for r in d132.load_rows(at.output / name) for s in r[field])
    for name in SLICES:
        texts |= d132._texts(d132.load_rows(at.output / name))
    return ids, {sentence_hash(s) for s in texts if d132.text_key(s)}


def _papers(get, stratum: str) -> list[dict]:
    """Every paper the query names, by id. OOD-01's query and parser, for one closed month. A category may be empty (arXiv
    files q-fin.EC under econ.GN), but a reply with fewer papers than it states stops the fetch."""
    m, found, page = budget._private_module(ood), {}, {}

    def ask(url, *, policy, timeout):
        page['now'] = get(url) or b'<none/>'
        return page['now']
    m._fetch_url_bytes = ask
    for category in ood.DOMAIN_STRATA[stratum]['categories']:
        its = m._query_arxiv_candidates(f'{category} AND submittedDate:[{WINDOW}]', policy=None, max_results=A_CATEGORY)
        stated = re.search(rb'totalResults[^>]*>(\d+)<', page['now'])
        if stated is None or len(its) != min(int(stated.group(1)), A_CATEGORY):
            raise _refuse(f'{stratum}: the reply for {category} does not hold the papers it states')
        for c in its:
            found.setdefault(c['base_id'], dict(key=c['base_id'], id=c['arxiv_id'], title=c['title'], category=category))
    return [found[k] for k in sorted(found)]


def _paper(get, c: dict):
    page = get(f"https://arxiv.org/abs/{c['id']}")
    if page is None:
        return 'page_missing', None
    licence = ood.verify_arxiv_license(page.decode('utf-8', 'replace'))
    if licence is None:
        return 'no_open_licence', None
    url = f"https://arxiv.org/html/{c['id']}"
    raw = get(url)
    if raw is None:
        return 'page_missing', None
    return None, dict(url=url, raw=raw, licence=licence, parse=lambda doc: ood.parse_arxiv_html(raw.decode('utf-8', 'replace'), doc))


def _book(get, c: dict):
    for url in (f"https://www.gutenberg.org/cache/epub/{c['id']}/pg{c['id']}.txt",
                f"https://www.gutenberg.org/files/{c['id']}/{c['id']}-0.txt"):
        raw = get(url)
        if raw is not None:
            break
    else:
        return 'page_missing', None
    if not d132.title_fits(raw, c['title']):
        return 'another_book', None
    if b'copyrighted project gutenberg' in raw[:20000].lower():
        return 'no_open_licence', None
    try:
        body = ood.strip_gutenberg_boilerplate(raw.decode('utf-8', 'replace'))
    except ValueError:
        return 'no_start_or_end_line', None
    return None, dict(url=url, raw=raw, parse=lambda doc: ood.segment_gutenberg_text(body, doc), licence=dict(
        license='Public Domain (Project Gutenberg)', license_url='https://www.gutenberg.org/policy/license.html'))


def choose(get, ids: set[str], hashes: set[str]) -> tuple[list[dict], list[dict], dict]:
    """The rule: in each stratum all candidates in the order of their ids, shuffled by seed, and the first five that pass. A
    section with a sentence read before, or with too long a prompt, is left out whole; a document must then still have
    OOD-01's three sections and hundred sentences. ``get`` takes a URL and gives its bytes, or None."""
    documents, sections, left_out, out_secs, taken = [], [], {}, Counter(), set()
    for k, (stratum, meta) in enumerate(ood.DOMAIN_STRATA.items()):
        paper, count, got = meta['source'] == 'arxiv', Counter(), 0
        pool = _papers(get, stratum) if paper else [dict(key=f'pg{i}', id=i, title=t) for i, t in sorted(BOOKS[stratum])]
        for i in np.random.default_rng([SEED['choice'], k]).permutation(len(pool)):
            if got == PER_STRATUM:
                break
            c = pool[int(i)]
            if c['key'] in ids | taken:
                count['read_before' if c['key'] in ids else 'taken_in_another_stratum'] += 1
                continue
            why, page = (_paper if paper else _book)(get, c)
            if why:
                count[why] += 1
                continue
            doc, kept, bad = f"{stratum}__{c['key']}", [], Counter()
            for s in page['parse'](doc):
                if any(sentence_hash(x) in hashes for x in d132._frames(s)):
                    bad['sentence_read_before'] += 1
                elif d132.prompt_bytes(s) > d132.MAX_PROMPT_BYTES:
                    bad['too_long_a_prompt'] += 1
                else:
                    kept.append({**s, 'domain': stratum, 'super_domain': meta['super_domain'], 'source': meta['source']})
            n = sum(len(d132._frames(s)) for s in kept)
            if len(kept) < ood.MIN_BODY_SECTIONS_PER_DOC or n < ood.MIN_CLEAN_SENTS_PER_DOC:
                count['too_little_text'] += 1
                continue
            got += 1
            taken.add(c['key'])
            out_secs += bad
            sections += kept
            documents.append(dict(
                doc_id=doc, domain=stratum, super_domain=meta['super_domain'], source=meta['source'], source_id=str(c['id']),
                title=c['title'], url=page['url'], **page['licence'], raw_sha256=d132._sha(page['raw']), n_sections=len(kept),
                n_sentences=n))
        left_out[stratum] = count
        if got < PER_STRATUM:
            raise _refuse(f'{stratum} has {got} documents that pass, not {PER_STRATUM} ({dict(count)})')
    return documents, sections, dict(left_out=left_out, sections_left_out=out_secs)


def fetch(at: At = PRODUCTION, *, allow_network: bool = False, web=None) -> dict:
    """The one command that uses the network. Once; a stopped one goes on with the same command."""
    if not allow_network:
        raise _refuse('fetch needs --allow-network (I9: offline by default)')
    if (at.public / 'manifest.json').exists():
        raise _refuse('the public text is fetched once; manifest.json exists')
    documents, sections, report = choose((web or Web(at.public)).get, *known(at))
    data = d132.row_bytes(sections)
    manifest = dict(row='MV-136', decision='D-162', basis='Public text under open licences; LLM-built use, no expert judgment.',
                    fetched_utc=d114._utc_now(), n_documents=len(documents), **report,
                    license_counts=dict(Counter(d['license'] for d in documents)), sections_sha256=d132._sha(data),
                    documents=documents)
    d132.put(at.public / 'sections.jsonl', data)
    d132.put(at.public / 'manifest.json', d132._json_bytes(manifest))
    return {k: manifest[k] for k in ('n_documents', 'left_out', 'sections_left_out', 'license_counts', 'sections_sha256')}


def _draw(at: At) -> tuple[list[dict], dict]:
    """The sample, and what the record says of the public text. Refused if a paper, a book or a sentence was read before."""
    manifest, path = d132._load(at.public / 'manifest.json'), at.public / 'sections.jsonl'
    if d132._sha(path.read_bytes()) != manifest['sections_sha256']:
        raise _refuse('the public sections differ from their manifest')
    sections, (ids, hashes) = d132.load_rows(path), known(at)
    docs = {s['doc'] for s in sections}
    overlap = dict(documents=len({_source_key(d) for d in docs} & ids),
                   sentences=len({sentence_hash(x) for s in sections for x in d132._frames(s)} & hashes))
    if any(overlap.values()):
        raise _refuse(f'some of the text was read before: {overlap}')
    if docs != {d['doc_id'] for d in manifest['documents']} or Counter(d['domain'] for d in manifest['documents']) != {
            s: PER_STRATUM for s in ood.DOMAIN_STRATA}:
        raise _refuse('the documents are not those of the manifest, five a stratum')
    by = {(s['doc'], s['section']): s for s in sections}
    rows = [d132._row(by[x['doc'], x['section']], (x['start'], x['end']), x['source'])
            for x in ood.select_eval_stretches(sections, target_per_doc=PER_DOC, seed=SEED['stretches'])]
    per = Counter()
    for r in rows:
        per[r['doc']] += r['stretch'][1] - r['stretch'][0]
    if set(per) != docs or set(per.values()) != {PER_DOC}:
        raise _refuse(f'a document does not give {PER_DOC} sentences')
    return rows, dict(overlap=overlap, compared_with=dict(papers_and_books=len(ids), sentence_hashes=len(hashes)), public_text={
        k: manifest[k] for k in ('n_documents', 'license_counts', 'left_out', 'sections_left_out')} | dict(
            sections=len(sections), sentences=sum(len(d132._frames(s)) for s in sections)))


def sample(at: At = PRODUCTION) -> dict:
    """OOD-01's stretches of 84 sentences a document, by seed, into one private file."""
    rows, said = _draw(at)
    return dict(sha256=d132.put(at.out / 'sample.jsonl', d132.row_bytes(rows)), population=_population(rows), **said)


# --- the jobs -----------------------------------------------------------------------------------------------------

STAGES = ('check', 'mark', 'role')  # Step 2, in this order
PARTS = dict(discovery='sentence', public='index')  # Step 3: part -> the name of the sentence's place in its stored table
FILE = dict(check='check.jsonl', mark='sample.jsonl', role='sample.jsonl', discovery='discovery.jsonl', public='public.jsonl')


def build_jobs(stage: str, rows: list[dict]) -> list[dict]:
    """One job a request, the same list for both readers; a repair reading asks the whole list of its stage again. The check:
    one sentence a request. Otherwise MV-127's chunks of ten in the order of the rows, then its seeded tenth once more."""
    stage = stage.removesuffix('-repair')
    if stage == 'check':
        return [dict(job_key=f'first:{k}:{MARK}', stage='first', unit=k, task=MARK, row=k, chunk=[0, 1]) for k in range(len(rows))]
    task = 'M' if stage == 'role' else MARK
    return [dict(j, task=task, job_key=f"{j['stage']}:{j['unit']}:{task}") for j in d132.build_jobs('round1', rows) if j['task'] == 'M']


def _tables(at: At) -> dict[str, list[dict]]:
    return {'discovery': d132.load_rows(at.output / 'moves/mv84-r313/table_compat.jsonl'),
            'public': d132.load_rows(at.output / 'public-ood-eval/table_compat.jsonl')}


def part_rows(table: list[dict], sections: list[dict], place: str) -> list[dict]:
    """One row of MV-127's form for each unbroken stretch of stored sentences, in the order of the table (as MV-134)."""
    by, runs, seen = {(s['doc'], s['section']): s for s in sections}, [], set()
    for r in table:
        key, i = (r['doc'], r['section']), r[place]
        if key not in by:
            raise _refuse('a stored sentence names a section that is not there')
        if not 0 <= i < len(d132._frames(by[key])):
            raise _refuse('a stored sentence lies outside its section')
        if (key, i) in seen:
            raise _refuse('a stored sentence stands twice in its table')
        seen.add((key, i))
        if runs and runs[-1][0] == key and runs[-1][2] == i:
            runs[-1][2] = i + 1
        else:
            runs.append([key, i, i + 1])
    return [d132._row(by[key], (a, b), by[key].get('source', 'private')) for key, a, b in runs]


# --- Step 2 and 3: the refusals and the readers -------------------------------------------------------------------

def _main_bytes(path: Path) -> bytes | None:
    """The file as it stands on ``origin/main``, as last fetched."""
    got = subprocess.run(['git', 'show', f'origin/main:./{Path(path).name}'], cwd=Path(path).parent, capture_output=True)
    return got.stdout if got.returncode == 0 else None


def gate(at: At = PRODUCTION) -> dict[str, bool]:
    record, text = _main_bytes(at.record), _main_bytes(at.decisions)
    lines = text.decode('utf-8').split('\n') if text is not None else []
    return dict(record_on_main=record is not None and record == Path(at.record).read_bytes(),
                scheme_frozen=SCHEME_LINE in lines, mark_added=MARK_LINE in lines)


def _open(at: At, label: bool = False) -> None:
    """What must hold on ``origin/main`` before a request, and for Step 3 in the stored score too."""
    now = gate(at)
    if not now['record_on_main']:
        raise _refuse('the run record does not stand on origin/main as it stands here (fetch first, if it was just merged)')
    if not now['scheme_frozen']:
        raise _refuse(f'no decision on origin/main holds the line "{SCHEME_LINE}"')
    if label and not now['mark_added']:
        raise _refuse(f'no decision on origin/main holds the line "{MARK_LINE}"')
    if label and not _was_added(at):
        raise _refuse('no score of Step 2 says that the mark is added')
    verify_freeze(at)


def _was_added(at: At) -> bool:
    path = at.out / 'results.json'
    return path.is_file() and d132._load(path)['decision']['outcome'] == 'added'


def _check_models(at: At, reader: str, model: str | None = None) -> None:
    """D-142: a reader is claimed on its named card and stays on it."""
    if model is not None and model != MODELS[reader]:
        raise _refuse(f'{model!r} is not {MODELS[reader]} (D-142)')
    for p in sorted((at.out / 'run').glob(f'*-{reader}.jsonl')):
        jobs, heads = d132.load_journal(p)
        if {r['model'] for r in (*jobs.values(), *heads)} - {MODELS[reader]}:
            raise _refuse(f'{p.name} names another model than {MODELS[reader]} (D-142)')


def _reader():
    """A private copy of MV-127's module that reads our stages with its own journal, attempts, parts and checks."""
    m = budget._private_module(d132)
    m.STAGE_FILE = {f'{s}{end}': name for s, name in FILE.items() for end in ('', '-repair')}
    m.MARK_TASKS, m.mark_texts = (MARK,), lambda: {MARK: mark_text()}
    m.build_jobs = lambda stage, rows, best=None: build_jobs(stage, rows)
    return m


def _ask(at: At, stages, reader: str, model: str, client, pause: float) -> list[dict]:
    m = _reader()
    return [m.read_stage(at.out, s, reader, model, arms(), client=client, pause=pause) for s in stages]


def _named(at: At, file: str) -> list[str]:
    path = at.out / file
    return d132._load(path)['repair'] if path.is_file() else []


def _repair_stages(at: At, reader: str, file: str) -> list[str]:
    """The stages a score named for this reader, for its one repair reading."""
    its = [f'{stage}-repair' for stage, who in (x.split('-') for x in _named(at, file)) if who == reader]
    if not its:
        raise _refuse(f'no score names {reader} for a repair')
    if all(len(d132.load_journal(d132._journal_path(at.out, s, reader))[0])
           == len(build_jobs(s, d132.load_rows(at.out / FILE[s.removesuffix('-repair')]))) for s in its):
        raise _refuse(f'{reader} has had its one repair')
    return its


def read(at: At, reader: str, model: str, *, client=None, pause: float = 2.0) -> list[dict]:
    """Every open request of one reader for Step 2. The same command resumes a reading that was stopped."""
    _open(at)
    _check_models(at, reader, model)
    return _ask(at, STAGES, reader, model, client, pause)


def repair(at: At, reader: str, model: str, *, client=None, pause: float = 2.0) -> list[dict]:
    """The one repair reading of Step 2: every request of the labels the score named for this reader, into new files."""
    _open(at)
    _check_models(at, reader, model)
    return _ask(at, _repair_stages(at, reader, 'needs-repair.json'), reader, model, client, pause)


def label(at: At, reader: str, model: str, *, repair: bool = False, client=None, pause: float = 2.0) -> list[dict]:
    """Step 3: the mark on the stored sentences of MV-84 and OOD-01, or the one repair reading of a part."""
    _open(at, label=True)
    _check_models(at, reader, model)
    stages = _repair_stages(at, reader, 'label-needs-repair.json') if repair else list(PARTS)
    return _ask(at, stages, reader, model, client, pause)


# --- Step 2: the score --------------------------------------------------------------------------------------------

def load_answers(m, at: At, stage: str, reader: str, rows: list[dict]) -> tuple[list, list]:
    """(first answers in the order of the sentences, second answers with their place). Refused unless the journal is whole
    and fits the job list. A role that did not parse is None; ``other`` is a role."""
    first, again, start, role = [], [], {}, stage.startswith('role')
    for job, rec in m._read_jobs(at.out, stage, reader, rows):
        if any(rec.get(k) != x for k, x in job.items()) or len(rec['labels']) != job['chunk'][1] - job['chunk'][0]:
            raise _refuse(f'a record of {stage}-{reader}.jsonl does not fit the job list')
        said = [None if x is None else d132.NAMES[x] if role else x for x in rec['labels']]
        if job['stage'] == 'first':
            start[job['unit']] = len(first)
            first += said
        else:
            again += [(start[job['unit']] + i, x) for i, x in enumerate(said)]
    return first, again


def _answers(m, at: At, stages, rows: dict[str, list[dict]], repaired) -> dict[str, tuple[list, list]]:
    """Of a repaired reading only the new answers count."""
    return {f'{s}-{who}': load_answers(m, at, f'{s}-repair' if f'{s}-{who}' in repaired else s, who, rows[s])
            for s in stages for who in MODELS}


def yes_shares(said: dict[str, list]) -> dict:
    """The share of yes of each reader among its own answers."""
    its = {who: [x for x in a if _answered(x)] for who, a in said.items()}
    return {who: dict(answered=len(x), yes=x.count('yes'), share=x.count('yes') / len(x) if x else None) for who, x in its.items()}


def table_of(said: dict[str, list]) -> dict[str, int]:
    """The two-by-two table of the mark over the sentences both readers answered with yes or no."""
    n = Counter(zip(*(said[who] for who in MODELS), strict=True))
    return dict(both_yes=n['yes', 'yes'], only_gemma=n['yes', 'no'], only_qwen=n['no', 'yes'], both_no=n['no', 'no'])


def figures(docs: list[str], sources: list[str], marks: dict[str, list], roles: dict[str, list], scope: str, draws: int) -> dict:
    """Every figure of one scope. Counts and shares, no text and no document."""
    keep = [k for k, s in enumerate(sources) if scope in ('all', s)]
    mark, role = ({who: [x[who][k] for k in keep] for who in MODELS} for x in (marks, roles))
    table, (g, q), (rg, rq) = table_of(mark), mark.values(), role.values()
    yes = [k for k in range(len(keep)) if g[k] == q[k] == 'yes']
    no_role = [k for k in yes if rg[k] is None or rq[k] is None]
    beside = [k for k in yes if k not in set(no_role) and d132.LIMIT not in (rg[k], rq[k])]
    agreed = [rg[k] if rg[k] == rq[k] else None for k in yes]
    code = {'yes': 1, 'no': 0}
    pair = d132.Sample(docs, sources, {'x': tuple(np.array([code.get(x, -1) for x in marks[who]], dtype=int) for who in MODELS)})
    per_doc = pair.confusion('x', np.array([scope in ('all', s) for s in sources]))
    boot = d132.kappas((pair.weights(draws, SEED['bootstrap']) @ per_doc.reshape(len(per_doc), 81)).reshape(-1, 9, 9))[0]
    fine, kappa = boot[np.isfinite(boot)], kappa_of(table)
    return dict(
        sentences=len(keep), answered_by_both=sum(table.values()), **table, kappa=None if kappa is None else float(kappa),
        ci95=[float(x) for x in np.percentile(fine, [2.5, 97.5])] if len(fine) else None, draws_without_kappa=len(boot) - len(fine),
        beside=len(beside), documents=len({docs[keep[k]] for k in beside}),
        beside_share=len(beside) / len(yes) if yes else None, beside_of_all=len(beside) / len(keep) if keep else None,
        yes=yes_shares(mark), agreed_yes_by_role={r: agreed.count(r) for r in d132.NAMES},
        agreed_yes_without_agreed_role=agreed.count(None), agreed_yes_a_reader_gave_no_role=len(no_role),
        agreed_yes_with_another_agreed_role=sum(a not in (None, d132.LIMIT) for a in agreed) / len(yes) if yes else None)


def _in_words(f: dict) -> str:
    if f['ci95'] is None:
        return 'The whole-document interval of the kappa cannot be computed.'
    low = f['ci95'][0]
    return (f'The lower end of the whole-document interval of the kappa is {low:.4f}, '
            + ('under 0.50: on other documents the two readers may agree clearly less than the bar asks. This decides nothing.'
               if low < 0.5 else 'which is 0.50 or more.'))


def score(at: At = PRODUCTION, *, draws: int = d132.DRAWS) -> dict:
    """The validity first. If a repair is due, or the reading stays invalid, only the shares of the readings are stored and
    nothing about agreement. Otherwise the figures and the one rule, once."""
    verify_freeze(at)
    for who in MODELS:
        _check_models(at, who)
    m, repaired = _reader(), _named(at, 'needs-repair.json')
    rows = {s: d132.load_rows(at.out / FILE[s]) for s in STAGES}
    checked = _answers(m, at, ('check',), rows, ())
    said = _answers(m, at, LABELS, rows, repaired)
    counts = {k: reading_counts(*x) for k, x in said.items()}
    decision = decide(counts, repaired)
    result = dict(row='MV-136', basis='Two local language models; no expert or operator judgment.', models=MODELS,
                  repaired=repaired, readings={k: shares(c) for k, c in counts.items()})
    if decision['repair']:
        result |= dict(repair=decision['repair'], decision=decision)
        d132.put(at.out / 'needs-repair.json', d132._json_bytes(result))
        return json.loads(json.dumps(result))
    if decision['status'] == 'measured':
        where = [r for r in rows['mark'] for _ in range(*r['stretch'])]
        docs, sources = [r['doc'] for r in where], [r['source'] for r in where]
        marks, roles = ({who: said[f'{la}-{who}'][0] for who in MODELS} for la in LABELS)
        shown = {scope: figures(docs, sources, marks, roles, scope, draws) for scope in ('all', 'arxiv', 'gutenberg')}
        decision = decide(counts, repaired, shown['all'])
        result |= dict(figures=shown, said=_in_words(shown['all']), rule_check={
            who: check_share([{'yes': 1, 'no': 0}.get(x, -1) for x in checked[f'check-{who}'][0]]) for who in MODELS})
    result['decision'] = decision
    d132.put(at.out / 'results.json', d132._json_bytes(result))
    return json.loads(json.dumps(result))


# --- Step 3: the labels -------------------------------------------------------------------------------------------

def label_cell(a, b) -> dict:
    """A (Gemma), B (Qwen) and the training target by MV-84's rule: the label, 0.5, or None (unsure or missing)."""
    return dict(A=a, B=b, soft=cl.soft_mark(a, b))


def label_rows(table: list[dict], part: str, cells: list[dict], sources: list[str]) -> list[dict]:
    """Keyed by document, section and sentence, as MV-134's tables. Public rows can train nothing, marked as MV-134 does."""
    never = dict(use='main', counts=False, top_up=[], fold=None, training='never') if part == 'public' else {}
    return [dict(doc=r['doc'], section=r['section'], sentence=r[PARTS[part]], source=s, **never, marks={MARK: c})
            for r, c, s in zip(table, cells, sources, strict=True)]


def label_table(at: At = PRODUCTION) -> dict:
    """One label file for each part whose two readings are valid, by the bars of Step 2. If a repair is due nothing else is
    written; a part that stays invalid has no file, so MV-135 has no such column there."""
    _open(at, label=True)
    for who in MODELS:
        _check_models(at, who)
    m, repaired = _reader(), _named(at, 'label-needs-repair.json')
    rows, tables = {p: d132.load_rows(at.out / FILE[p]) for p in PARTS}, _tables(at)
    said, parts = _answers(m, at, PARTS, rows, repaired), {}
    for p in PARTS:
        counts = {f'{p}-{who}': reading_counts(*said[f'{p}-{who}']) for who in MODELS}
        parts[p] = dict(validity(counts, [x for x in repaired if x in counts]), readings={k: shares(c) for k, c in counts.items()})
    result = dict(row='MV-136', basis='Two local language models; no expert or operator judgment.', models=MODELS,
                  repair=[x for p in parts.values() for x in p['repair']], parts=parts)
    if result['repair']:
        d132.put(at.out / 'label-needs-repair.json', d132._json_bytes(result))
        return json.loads(json.dumps(result))
    for p, about in parts.items():
        if about['status'] != 'measured':
            continue
        mark = {who: said[f'{p}-{who}'][0] for who in MODELS}
        cells = [label_cell(a, b) for a, b in zip(*mark.values(), strict=True)]
        n, kappa = Counter('none' if c['soft'] is None else 'split' if c['soft'] == 0.5 else 'agreed' for c in cells), kappa_of(table_of(mark))
        sources = [r['source'] for r in rows[p] for _ in range(*r['stretch'])]
        about |= dict(targets={k: n[k] for k in ('agreed', 'split', 'none')}, yes=yes_shares(mark),
                      kappa=None if kappa is None else float(kappa), file=f'label-{p}.jsonl',
                      sha256=d132.put(at.out / f'label-{p}.jsonl', d132.row_bytes(label_rows(tables[p], p, cells, sources))))
    d132.put(at.out / 'label-results.json', d132._json_bytes(result))
    return json.loads(json.dumps(result))


# --- Step 1: the freeze -------------------------------------------------------------------------------------------

_CODE = ('card_rule', 'candidate_test', 'closed_labelling', 'd162_limitation_mark', 'epistemic_frame',
         'epistemic_probe_vs_direction', 'membership', 'moves_inventory', 'zone_reader_local')
INPUTS = ('public-mv136/manifest.json', 'public-mv136/sections.jsonl', *ID_POOLS, *TEXT_POOLS, *ABSTRACTS, *SLICES,
          'moves/mv84-r313/table_compat.jsonl', 'moves/mv84-r313/sections_compat.jsonl', 'public-ood-eval/table_compat.jsonl')


def code_hashes() -> dict[str, str]:
    """Everything MV-127 and MV-128 pin, this file, the other files whose functions run here, and the record we compare with."""
    files = [REPO / f'experiments/{n}.py' for n in _CODE] + [d132.DEFAULT_RECORD]
    return {**d135.code_hashes(), **{str(p.relative_to(REPO)): d132._sha(p.read_bytes()) for p in files}}


def _wording_bytes() -> bytes:
    return d132._json_bytes({'arm M': arms()['M'], f'mark {MARK}': mark_text(), 'differences from D-114': EDITS})


def _population(rows: list[dict]) -> dict:
    return dict(documents=len({r['doc'] for r in rows}), sections=len({(r['doc'], r['section']) for r in rows}), stretches=len(rows),
                sentences=sum(r['stretch'][1] - r['stretch'][0] for r in rows), by_source=d132._count(rows))


def _private_files(at: At) -> tuple[dict[str, bytes], dict, dict]:
    """(the files, what the record says of the public text, the isolation). Ids are checked before a section is opened."""
    drawn, said = _draw(at)
    tables = _tables(at)
    isolation = d132.check_isolation(at.output / 'moves', {r['doc'] for its in (drawn, *tables.values()) for r in its})
    secs = {'discovery': d132.load_rows(at.output / 'moves/mv84-r313/sections_compat.jsonl'),
            'public': d132.load_rows(at.output / 'public-ood-eval/sections.jsonl')}
    return {'sample.jsonl': d132.row_bytes(drawn), 'check.jsonl': d132.row_bytes(check_rows()),
            **{FILE[p]: d132.row_bytes(part_rows(tables[p], secs[p], place)) for p, place in PARTS.items()},
            'wording.json': _wording_bytes()}, said, isolation


def _frozen(at: At, files: dict[str, bytes], said: dict) -> dict:
    """What ``verify-freeze`` computes again from the code, the public text and the stored tables."""
    rows = {s: [json.loads(x) for x in files[name].decode('utf-8').splitlines()] for s, name in FILE.items()}
    jobs = {s: build_jobs(s, its) for s, its in rows.items()}
    again = {s: [j['chunk'][1] - j['chunk'][0] for j in its if j['stage'] == 'again'] for s, its in jobs.items()}
    return {
        'bars': BARS, 'seeds': {**SEED, 'repeat (MV-127)': d132.SEED['again']}, 'bootstrap_draws': d132.DRAWS,
        'readers': MODELS, 'scheme_line': SCHEME_LINE, 'mark_line': MARK_LINE, 'stages': [*STAGES, *PARTS],
        'decoding': dict(temperature=0, max_tokens=d132.MAX_TOKENS, attempts=d132.ATTEMPTS, chunk=d132.CHUNK),
        'choice': dict(month=WINDOW, a_category=A_CATEGORY, documents_a_stratum=PER_STRATUM, sentences_a_document=PER_DOC,
                       books={k: [i for i, _ in x] for k, x in BOOKS.items()}, hosts=list(HOSTS), user_agent=USER_AGENT,
                       seconds_between_requests=PAUSE),
        **said, 'population': {s: _population(rows[s]) for s in ('mark', *PARTS)} | {'check': len(CHECK)},
        'jobs_a_reader': {s: dict(first=len(its) - len(again[s]), again=len(again[s]), sentences_read_twice=sum(again[s]))
                          for s, its in jobs.items()},
        'jobs_sha256': {s: d132._sha(d132._json_bytes(its)) for s, its in jobs.items()},
        'sha256': {name: d132._sha(data) for name, data in files.items()},
        'inputs_sha256': {n: d132._sha(_input(at, n).read_bytes()) for n in INPUTS},
        'wording_sha256': wording_hashes(), 'code_sha256': code_hashes()}


def _input(at: At, name: str) -> Path:
    return at.public / Path(name).name if name.startswith('public-mv136/') else at.output / name


def _prompt_bytes(stage: str, rows: list[dict]) -> list[int]:
    texts, mark = arms(), mark_text()
    return [len((d132.role_prompt('M', rows[j['row']], tuple(j['chunk']), texts) if j['task'] == 'M' else
                 v3.build_mark_prompt(rows[j['row']], tuple(j['chunk']), mark)).encode('utf-8'))
            for j in build_jobs(stage, rows) if j['stage'] == 'first']


def freeze(at: At = PRODUCTION) -> dict:
    """Write the private files once and the tracked record. No request, no label, no text in the record."""
    if (at.out / 'run').exists():
        raise _refuse('a run exists; the freeze comes before it')
    files, said, isolation = _private_files(at)
    for name, data in files.items():
        d132.put(at.out / name, data)
    frozen = json.loads(json.dumps(_frozen(at, files, said)))
    frozen['population']['sample'] = frozen['population'].pop('mark')
    sizes = {s: _prompt_bytes(s, d132.load_rows(at.out / name)) for s, name in FILE.items()}
    jobs = {s: x['first'] + x['again'] for s, x in frozen['jobs_a_reader'].items()}
    minutes = {what: {who: round(sum(jobs[s] * sec['role' if s == 'role' else 'mark'] for s in stages) / 60) for who, sec in SECONDS.items()}
               for what, stages in (('read', STAGES), ('label', PARTS))}
    obj = {
        'status': 'frozen', 'row': 'MV-136', 'decision': 'D-162', 'gate': 'd162_limitation_mark', 'provisional': True,
        'not_a_gate_pass': True, 'basis': 'LLM-built wording, check sentences and rules; no expert or operator judgment.',
        'requests_sent': 0, 'gpu_used': False, 'cloud_spend_usd': 0.0, 'step2_run': False,
        'step2_precondition': 'An independent D-034 audit of this freeze is recorded as passed, this record stands on origin/main, '
                              'and a decision on origin/main holds the scheme line. The code checks the last two.',
        'step3_precondition': 'The score says added, and a later decision on origin/main holds the mark line. The code checks both.',
        'outcomes': {'added': 'All four readings are valid and all four conditions hold.',
                     'not_added': 'Any condition fails or is undefined, or a reading is still invalid after the one repair, which is '
                                  'called not measured.'},
        'attempts': 'One wording, one reading, one score. One repair for each invalid reading, all at once.',
        'counted_on': {
            'answered, twice, same': 'Each reader and label apart: all sentences; the sentences read twice that have both answers; '
                                     'the same answer among those. Unsure is no answer. A role that is not one of the nine names is none.',
            'kappa': 'The sentences of the sample that both readers answered with yes or no, exact.',
            'share': 'Of the sentences on which both readers say yes: those on which both gave a role and neither gave '
                     f'{d132.LIMIT}. A sentence without a role from a reader stays below the line and is not counted above it, '
                     'because nobody can say that this reader did not see the limitation role.',
            'sentences': 'Those same sentences of all sentences of the sample, answered or not.',
            'documents': 'The documents in which at least one of them stands.'},
        'reported_beside': 'They decide nothing: the share of yes of each reader; the whole-document interval of the kappa, in words '
                           'if its lower end is under 0.50; arXiv and books apart; the agreed yes over the agreed roles; the share of '
                           'agreed yes with another agreed role; the rule check.',
        'label_rule': 'Both readers the same: the label. They differ: 0.5. Unsure or missing: no target. A is Gemma and B is Qwen.',
        'label_ends': 'A part is measured by the same three bars with one repair; a part that stays invalid gets no label file.',
        'isolation': isolation, 'largest_prompt_bytes': {s: max(x) for s, x in sizes.items()},
        'mean_prompt_bytes': {s: round(sum(x) / len(x)) for s, x in sizes.items()}, 'seconds_a_request': SECONDS,
        'estimated_minutes': minutes, 'step_commands': step_commands(minutes), **frozen}
    data = d132._json_bytes(obj)
    at.record.parent.mkdir(parents=True, exist_ok=True)
    at.record.write_bytes(data)
    return dict(record_sha256=d132._sha(data), **{k: obj[k] for k in (
        'sha256', 'population', 'jobs_a_reader', 'overlap', 'compared_with', 'public_text', 'largest_prompt_bytes',
        'mean_prompt_bytes', 'estimated_minutes', 'isolation')})


def verify_freeze(at: At = PRODUCTION) -> dict:
    """Hashes first, then the draw, the overlap, the jobs, the rules and the isolation again; refuse on any difference."""
    held = d132._load(at.record)
    if set(held['inputs_sha256']) != set(INPUTS):
        raise _refuse('the list of pinned inputs differs from the record')
    for path, want in [*((at.out / n, x) for n, x in held['sha256'].items()),
                       *((_input(at, n), x) for n, x in held['inputs_sha256'].items())]:
        if not path.is_file() or d132._sha(path.read_bytes()) != want:
            raise _refuse(f'{path.name} is missing or differs from the record')
    files, said, isolation = _private_files(at)
    now = json.loads(json.dumps(_frozen(at, files, said)))
    now['population']['sample'] = now['population'].pop('mark')
    changed = [k for k in now if now[k] != held.get(k)]
    if changed:
        raise _refuse(f'{changed} differ from the record')
    return dict(ok=True, record_sha256=d132._sha(at.record.read_bytes()), files=len(held['sha256']), inputs=len(INPUTS),
                code_files=len(now['code_sha256']), overlap=now['overlap'], isolation=isolation)


# --- the commands -------------------------------------------------------------------------------------------------

# The unload command of AGENTS.md (D-089), word for word.
_UNLOAD = r"""/work/gpuqueue/bin/gq run -c llm=<model id> -e 1m -n "<row/lane> unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ <model id>"""


def step_commands(minutes: dict | None = None) -> dict[str, str]:
    """Every command of Steps 2 and 3 in its order. The two readers hold one lease each, on two cards, and run side by side."""
    minutes = minutes or {what: dict.fromkeys(MODELS, 60) for what in ('read', 'label')}
    gq, run = '/work/gpuqueue/bin/gq run', '/work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark'

    def env(n):
        return f'PYTHONPATH=. OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} MKL_NUM_THREADS={n}'

    def ask(what, who, kind, more=''):  # the stored seconds, 30 % more, and ten minutes for the load
        return (f'{gq} -c llm={MODELS[who]} -e {int(minutes[kind][who] * 1.3) + 10}m -n "embed-write MV-136 {what}{more} {who}" -- '
                f'bash -c \'{env(1)} {run} {what} --reader {who}{more} --model "$GQ_MODEL"\'')

    def cpu(what, t):
        return f'{gq} -c cpu:1 -e {t}m -n "embed-write MV-136 {what}" -- env {env(1)} {run} {what}'
    ready = f'git fetch -q origin main && PYTHONPATH=. {run} ready'
    return {'ready': ready, 'verify': cpu('verify-freeze', 3), **{f'read_{who}': ask('read', who, 'read') for who in MODELS},
            'score': cpu('score', 4), **{f'repair_{who}': ask('repair', who, 'read') for who in MODELS},
            'score_after_repair': cpu('score', 4), 'ready_label': f'{ready} --label',
            **{f'label_{who}': ask('label', who, 'label') for who in MODELS}, 'label_table': cpu('label-table', 4),
            **{f'label_repair_{who}': ask('label', who, 'label', ' --repair') for who in MODELS},
            'label_table_after_repair': cpu('label-table', 4),
            **{f'unload_{who}': _UNLOAD.replace('<row/lane>', f'embed-write MV-136 {who}').replace('<model id>', model)
               for who, model in MODELS.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('fetch', 'sample', 'freeze', 'verify-freeze', 'ready', 'read', 'repair', 'score', 'label', 'label-table'):
        p = sub.add_parser(name)
        for field, default in PRODUCTION._asdict().items():
            p.add_argument(f'--{field}', type=Path, default=default)
        if name == 'fetch':
            p.add_argument('--allow-network', action='store_true')
        if name == 'ready':
            p.add_argument('--label', action='store_true')
        if name in ('read', 'repair', 'label'):
            p.add_argument('--reader', choices=list(MODELS), required=True)
            p.add_argument('--model', required=True)
        if name == 'label':
            p.add_argument('--repair', action='store_true')
    a = ap.parse_args(argv)
    at, good = At(*(getattr(a, f) for f in At._fields)), True
    if a.command == 'fetch':
        got = fetch(at, allow_network=a.allow_network)
    elif a.command == 'ready':
        got = gate(at) | dict(score_says_added=_was_added(at))
        good = all(x for k, x in got.items() if a.label or k in ('record_on_main', 'scheme_frozen'))
    elif a.command == 'label':
        got = label(at, a.reader, a.model, repair=a.repair)
    elif a.command in ('read', 'repair'):
        got = {'read': read, 'repair': repair}[a.command](at, a.reader, a.model)
    else:
        got = {'sample': sample, 'freeze': freeze, 'verify-freeze': verify_freeze, 'score': score, 'label-table': label_table}[
            a.command](at)
    print(json.dumps(got, indent=2, ensure_ascii=False))
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())
