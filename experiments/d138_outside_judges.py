"""MV-132 (D-138, D-139, D-145, D-146): outside judges read public sentences of MV-127's round 1, blind, beside MV-127.

Caller: its own command line (unwired in product code by design, D-138 item 2)::

    python -m experiments.d138_outside_judges freeze | verify-freeze            (Step 1, no request)
    python -m experiments.d138_outside_judges admission --allow-cloud           (Step 2a, after audit and merge)
    python -m experiments.d138_outside_judges score-admission [--close]
    python -m experiments.d138_outside_judges use-one --allow-cloud             (Step 2b, once the admission is closed)
    python -m experiments.d138_outside_judges use-two --allow-cloud             (Step 2b, once MV-127's round 1 has its score)
    python -m experiments.d138_outside_judges score-uses [--close]              (once MV-127's wording is final; refused before)
    python -m experiments.d138_outside_judges local --reader gemma --model "$GQ_MODEL"    (beside, local and free)
    python -m experiments.d138_outside_judges score-local

It decides nothing about the wording: ``mv127_end`` reads what MV-127's own rule chose, and nothing here goes back.
Private text never leaves (I9). A row of round 1 is used only if ``Public.prove`` finds it in the public folder, and the
prompt is built from the folder's copy. ``Gate.check`` looks at every finished prompt again just before it is sent: it
must be a frozen instruction, one whole public section and one sentence of it. LLM-built and provisional.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings

import numpy as np

from experiments import annotation_sample
from experiments import closed_labelling as cl
from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as d114
from experiments import d117_ood02_deepseek_tiebreaker as tb
from experiments import d119_ood05_public_topup_self_consistency as ood05
from experiments import d132_definition_round as d132
from experiments import moves_zones as mz
from experiments import trial_provider as tp
from service.network_guard import NetworkPolicy, check_url

REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Paths:
    out: Path = d132.MOVES / 'mv132-r313'
    mv127: Path = d132.DEFAULT_OUT
    public: Path = d132.DEFAULT_PUBLIC
    ood01: Path = d132.OOD01
    record: Path = REPO / 'experiments' / 'preregistration' / 'd138_outside_judges.json'
    d132_record: Path = d132.DEFAULT_RECORD
    d132_amendment: Path = d132.DEFAULT_AMENDMENT_RECORD
    ood05_ledger: Path = ood05.DEFAULT_OUT / 'spend_ledger.jsonl'
    env_file: Path = Path('/work/embed-write/.env')
    moves: Path = d132.MOVES


PATHS = Paths()
# The cards of MV-127's reads (D-142), so that no reading differs from MV-127's by its card. A plain name in the claim
# gives a plain `$GQ_MODEL`, which `d132.check_model` refuses.
LOCAL_CLAIMS = {'gemma': 'c2.gemma-26b', 'qwen': 'c0.qwen3.8-27b-hq'}

# --- the judges, from the providers' own pages ----------------------------------------------------------------------

LOOKED_UP = '2026-12-19'
# usd: for a million tokens, without any discount that ends. DeepSeek: the peak price (off-peak is half).
JUDGES = {
    'deepseek': dict(
        model='deepseek-v4-pro', host='api.deepseek.com', url='https://api.deepseek.com/chat/completions',
        key='DEEPSEEK_API_KEY', budget='max_tokens', body={'thinking': {'type': 'disabled'}, 'temperature': 0},
        usd=dict(input=1.32, hit=0.044, output=3.96),
        sources=['https://api-docs.deepseek.com/quick_start/pricing',
                 'https://api-docs.deepseek.com/api/create-chat-completion',
                 'https://api-docs.deepseek.com/guides/thinking_mode',
                 'https://api-docs.deepseek.com/quick_start/rate_limit'],
        says='Served by DeepSeek-V4-Pro-0813; no retirement date found. Thinking is on by default and goes off with this field; '
             'temperature 0 to 2 has an effect only with thinking off, and no page makes an exception for this model. '
             'system_fingerprint is documented. Limit: 500 requests at the same time. It also labelled the public top-up (OOD-05).',
        open=['the model name that the reply gives']),
    'minimax': dict(
        model='MiniMax-M3', host='api.minimax.io', url='https://api.minimax.io/v1/chat/completions',
        key='MINIMAX_API_KEY', budget='max_completion_tokens', body={'thinking': {'type': 'disabled'}},
        usd=dict(input=0.30, hit=0.06, output=1.20),
        sources=['https://platform.minimax.io/docs/guides/pricing-paygo',
                 'https://platform.minimax.io/docs/api-reference/text-openai-api',
                 'https://platform.minimax.io/docs/guides/text-models-matrix.md'],
        says='Listed as a legacy model, no retirement date found. Thinking is on by default on this endpoint and goes off '
             'with this field. Temperature is fixed at 1 and top_p at 0.95, so neither is sent. The price is after a '
             'discount that the page calls permanent. Limit: 200 requests and 10,000,000 tokens a minute.',
        open=['whether a reply holds no thinking with the field set', 'whether system_fingerprint is given']),
    'kimi': dict(
        model='kimi-k2.6', host='api.moonshot.ai', url='https://api.moonshot.ai/v1/chat/completions',
        key='KIMI_API_KEY', budget='max_completion_tokens', body={'thinking': {'type': 'disabled'}, 'temperature': 0.6},
        usd=dict(input=0.95, hit=0.16, output=4.00),
        sources=['https://platform.kimi.ai/docs/pricing/chat', 'https://platform.kimi.ai/docs/openapi.json',
                 'https://platform.kimi.ai/docs/api/models-overview.md', 'https://platform.kimi.ai/docs/pricing/limits',
                 'https://platform.kimi.ai/docs/api/errors.md'],
        says='Deprecated: the provider plans to retire it by the end of December 2026, and it is closed to accounts '
             'registered from November 2026. Temperature is fixed at 0.6 with thinking off; any other value is an error. '
             'Limits go by the total ever recharged: from 1 USD, 1 request at a time, 3 a minute and 1,500,000 tokens a day; '
             'from 10 USD, 15 at a time, 100 a minute and no daily limit. Http 429 also says that the balance is used up '
             '(exceeded_current_quota_error).',
        open=['whether this account may still use the model', 'the account tier and its balance',
              'the exact day of retirement', 'whether system_fingerprint is given']),
}

READS, MAX_TOKENS, ATTEMPTS, TIMEOUT = 3, 128, 3, 120.0
BARS = dict(trial_parsed_least=15, trial_calls=16, rule_share_least=0.85, repeat_share_least=0.88)
TRIAL, REPEAT, ONE, PAIRS = 16, 60, 200, 40  # sentences; use two reads PAIRS disputed and as many agreed ones
MIN_ONE, MIN_PAIRS = 40, 10  # below this a use gives no figure: one sentence for each of the 40 documents
MIN_ROLES = 95  # per cent: D-143's share, taken for each rater of a figure of use one (D-145)
DEAD_IN_A_ROW = 5
WAIT_MOST, WAIT_STEP = 900.0, 10.0  # seconds between two tries after http 429: 10, 20, ... 60, or what the provider asks for
DRAWS = d132.DRAWS
SEED = dict(ood01=132001, order=132002, pairs=132003, bootstrap=132004)

ROW_USD, CAP_TIMES = 150.00, 3.0  # D-146: a stop against a loop or a retry storm, not a limit of the design
PRIOR_USD = 6.26361  # 3.41 before OOD-05 and 2.85361 in OOD-05's ledger; checked by the freeze, counted apart from this row
EST_TOKENS_PER_BYTE, EST_REPLY_TOKENS = 0.25, 20
ESTIMATE_BASIS = ('MV-78 measured 0.211 (Qwen) and 0.222 (Gemma) tokens a byte on 691 of these prompts; DeepSeek documents '
                  'about 0.3 for an English character. 0.25 is taken for all three. The trial measures the real figure.')

EXPECTED = {'arxiv': [165, 1800, 30], 'gutenberg': [53, 600, 10], 'private': [24, 229, 3]}  # rows, sentences, documents
SOURCES = ('arxiv', 'gutenberg')
GUARD_FILES = ('round-1.jsonl', 'round-2.jsonl')  # no instruction may hold words of their private documents (I9, D-145, D-146)
WORDINGS = ('P', 'M', 'C')  # use one reads all three; an amended one (C2) is read afterwards

LIMITS = (
    'A majority of models is not the truth, and they may share errors.',
    'DeepSeek labelled the public top-up (OOD-05), so it is not independent of a model trained on that.',
    'Nothing is said about private text.',
    'Repeating measures steadiness, not correctness.',
    'No expert judgment is replaced.')
LEFT_BY_D145 = (
    'Lasting http 5xx uses up a judge\'s money: every reply that fails so keeps its full reservation, up to about 0.02 USD. Rule: '
    'admission is not run again and again against a provider that answers so.',
    'Two failed trial calls fail a judge for good, also in an outage (waiting on http 429 is no failed call). Rule: a trial that '
    'failed by http errors is reported as an outage, and the planner decides.',
    'Scoring reads the ledger without the lock and could cut a line that is being written. Rule: no score command runs beside '
    'admission, use-one or use-two.')
BINDS = dict(
    step_2a=(
        'Merge the audited head only, and run from a base where verify-freeze is ok.',
        'Look at the Kimi account first. On its lowest tier (1,500,000 tokens a day) Kimi\'s part, about 18,400,000 tokens, takes '
        'about 12 days, and the model is to be retired by the end of December 2026. From 10 USD recharged in total there is no '
        'daily limit; its part costs about 18 USD.',
        'Report the measured tokens a byte. Above 0.60, the rate a request is reserved at, a judge reaches the runaway stop at '
        'once and without any fault of its own: report that, do not call it an unfit judge.',
        'The three rules under limits_left_by_d145.',
        'Other paid rows count their own money; this ledger does not see them.'),
    step_2b=(
        'Nobody opens a journal of use one or use two before MV-127\'s wording is final, round 2 included, and no one who '
        'writes or audits a wording ever does: the journals hold each label.',
        'The planner states D-143\'s count for round 1 of MV-127 before the first use-two; a later ruling on round 1 is refused.',
        'If C2 is chosen, run use-one again: it compares C2 with every section of the three private documents before it sends '
        'anything, and then reads C2.',
        'If a judge is gone for good, name it with --lost first; that is taken only if its last run ended in a stop.'),
    local=(
        'Only after MV-127\'s round 1 has ended, a repair included, and after lane A591\'s jobs.',
        'Use the named cards as frozen, resume on the same card, and check that the lease gives the claimed name.',
        'Report the number of sentences beside every share; below 95 % there is no share.'))
BASIS = ('Outside language models on public and synthetic text; LLM-built and provisional. It decides nothing about the '
         'wording: MV-127 has its own rule.')


class Refused(ValueError):
    """Text that is not proven public, or a prompt that is not what was frozen. Nothing was sent."""


class Stopped(RuntimeError):
    """The provider or this machine gives no reply. The same command resumes."""


OutOfMoney = tb.BudgetCapExceeded
RUNAWAY = 'runaway stop'


# --- what is public --------------------------------------------------------------------------------------------------

def _text_of(section: dict) -> tuple:
    return section.get('heading'), [(p['text'], p['frame']) for p in section['paragraphs']]


class Public:
    """One fetched folder whose manifest, licences, sections and raw files have been checked against their hashes."""

    def __init__(self, folder: Path):
        tb.verify_public_provenance(folder)
        manifest = json.loads((Path(folder) / 'manifest.json').read_text(encoding='utf-8'))
        self.source = {d['doc_id']: d['source'] for d in manifest['documents'] if d['license'] in tb.APPROVED_LICENSES}
        rows = d132.load_rows(Path(folder) / 'sections.jsonl')
        self.sections = {(r['doc'], r['section']): r for r in rows if self.source.get(r['doc']) in SOURCES}
        if len(self.sections) != len(rows):
            raise Refused('a section is there twice or belongs to no licensed document')

    def prove(self, row: dict) -> dict:
        """The folder's own copy of this row's section, or a refusal. The source field alone proves nothing."""
        if row.get('source') not in SOURCES:
            raise Refused('the source is not on the list')
        if self.source.get(row.get('doc')) != row['source']:
            raise Refused('the document is not in the manifest under this source')
        section = self.sections.get((row['doc'], row.get('section')))
        if section is None or _text_of(section) != _text_of(row):
            raise Refused('the text is not that of the public section')
        return section


def public_rows(rows: list[dict], public: Public) -> tuple[list[tuple[dict, list[int]]], int]:
    """(public section, stretch) of every proven row, and how many private rows were left out. A row that says it is
    public and is not stops everything."""
    kept, private = [], 0
    for row in rows:
        if row.get('source') == 'private':
            private += 1
        else:
            kept.append((public.prove(row), row['stretch']))
    return kept, private


# --- prompts and answers ---------------------------------------------------------------------------------------------

TWO_CHANGES = (
    ('Assign each numbered sentence exactly one move from the inventory below: the role the sentence plays for the reader at '
     'that point of the text. Follow the decision procedure when more than one move seems to fit.',
     'Assign the numbered sentence a move from the inventory below: the role the sentence plays for the reader at that point '
     'of the text. Follow the decision procedure when more than one move seems to fit. Two further answers are allowed. If '
     'the sentence does two of these jobs at the same time and neither is clearly its main one, answer "two functions" and '
     'name both, also where the procedure would pick one of them. If the section does not let you tell which move fits, '
     'answer "unclear".'),
    ('Reply with one line per sentence, in the form "<number>: <move name>", using only the move names above, and nothing '
     'else.',
     'Reply with one line in one of these three forms, using only the move names above, and nothing else:\n'
     '1: <move name>\n1: two functions: <move name> + <move name>\n1: unclear'))
TELLS = re.compile(r'\b(?:gemma|qwen|deepseek|minimax|kimi|moonshot|panel|judges?|annotators?|label+ers?|wordings?|'
                   r'arm [pmc]2?|(?:other|another|second|local) (?:model|reader)s?)\b', re.I)
UNCLEAR, TWO_OPEN = 'unclear', 'two functions, pair open'
_TARGET = '\n\nSentences to label:\n1. SENTENCE: '


def judge_prompt(wording: str, view: dict, i: int, arms: dict, two: bool = False) -> str:
    """The local readers' role prompt with one target sentence; for use two with the two further answers."""
    prompt = d132.role_prompt(wording, view, (i, i + 1), arms)
    for old, new in TWO_CHANGES if two else ():
        if prompt.count(old) != 1:
            raise Refused('the role prompt is not the one this change was written for')
        prompt = prompt.replace(old, new)
    return prompt


def head_of(wording: str, arms: dict, two: bool = False) -> str:
    """Everything a prompt holds before the section."""
    prompt = judge_prompt(wording, {'heading': 'zz', 'paragraphs': [{'text': 'x', 'frame': ['x']}]}, 0, arms, two)
    return prompt[:prompt.rindex('Heading: zz')]


def parse_role(reply: str) -> int | None:
    return v3.parse_roles(reply, 1, d132.ROLES)[0]


def parse_two(reply: str):
    """A code, ``[code, code]`` for two functions, ``UNCLEAR``, or None."""
    form = cl._own.form
    codes = {form(name): k for k, name in enumerate(d132.NAMES)}
    answer = cl._own._answers(reply or '', 1)[0] or ''
    both = re.fullmatch(r'two functions?\s*[:\-]?\s*(.+?)\s*(?:\+|,|&|\band\b)\s*(.+)', answer, re.I)
    if both:
        pair = sorted({codes.get(form(x), -1) for x in both.groups()})
        return pair if len(pair) == 2 and pair[0] > 0 else None
    return UNCLEAR if form(answer) == UNCLEAR else codes.get(form(answer))


def vote(reads: list) -> tuple:
    """(label, split). Two equal reads are the label; three different ones are unclear; else there is no answer. Two reads
    that both say two functions but name other pairs are that, with the pair open."""
    given = [json.dumps(x) for x in reads if x is not None]
    counts = Counter(given).most_common()
    split = '-'.join(str(n) for _, n in counts)
    if counts and counts[0][1] >= 2:
        return json.loads(counts[0][0]), split
    if sum(isinstance(x, list) for x in reads) >= 2:
        return TWO_OPEN, split
    return (UNCLEAR if len(given) == READS else None), split


def _same(a, b) -> bool:
    return isinstance(a, int) and a == b


def equal_share(a: list, b: list) -> float | None:
    """Share of equal roles. Unclear and unanswered never count as equal and stay in the count."""
    return sum(map(_same, a, b)) / len(a) if a else None


# --- the last look before sending ------------------------------------------------------------------------------------

class Gate:
    """Knows every instruction and every public section with its sentences; refuses every other prompt."""

    def __init__(self, heads, publics, synthetic, private_rows):
        self.heads, self.views, self.shown = tuple(heads), {}, defaultdict(set)
        private = {g for r in private_rows for g in d114._word_ngrams(' '.join(d132._frames(r)))}
        for head in self.heads:
            if TELLS.search(head):
                raise Refused('an instruction names a reader, a judge or a wording')
            if private & set(d114._word_ngrams(head)):
                raise Refused('an instruction holds six words in a row of a private document')
        for section in itertools.chain(*(p.sections.values() for p in publics), synthetic):
            key = section['doc'], section['section']
            if key in self.views:
                raise Refused('two public sections share one name')
            self.views[key] = section
            heading = ' '.join(str(section.get('heading') or '(none)').split())
            context = '\n\n'.join([f'Heading: {heading}', *(mz.norm(p['text']) for p in section['paragraphs'])])
            self.shown[context].update(d132._frames(section))

    def check(self, prompt: str) -> None:
        head = next((h for h in self.heads if prompt.startswith(h)), None)
        if head is None:
            raise Refused('the instruction is not a frozen one')
        context, _, target = prompt[len(head):].rpartition(_TARGET)
        if not target.endswith('\n') or target[:-1] not in self.shown.get(context, ()):
            raise Refused('the prompt is not one public section and one sentence of it')


def private_rows(paths: Paths) -> dict[str, list[dict]]:
    """The private rows of both rounds of MV-127, from the files as it froze them. A missing or other file stops the run."""
    held, out = d132._load(paths.d132_record)['sha256'], {}
    for name in GUARD_FILES:
        path = paths.mv127 / name
        if not path.is_file() or d132._sha(path.read_bytes()) != held[name]:
            raise SystemExit(f'refused: {name} is missing or not as MV-127 froze it')
        out[name] = [r for r in d132.load_rows(path) if r.get('source') not in SOURCES]
    return out


def _private_inputs(paths: Paths) -> tuple[Path, Path]:
    """(stored sentences, folder of converted documents), opened as MV-127's freeze opened them: by the same functions, whose
    code MV-127's record pins, and which refuse any file that differs from its recorded hash."""
    files = mz._stage_setup(paths.moves.parent, paths.moves / 'zones2-r313', None, mz.GATE_2)[3]
    return Path(files['frame.jsonl']), Path(files['converted_sources'])


def private_sections(paths: Paths, rows: list[dict]) -> list[dict]:
    """Every section of the documents these rows come from, with its heading, and each document's stored sentences (D-146)."""
    frame, folder = _private_inputs(paths)
    by = {doc: [] for doc in sorted({r['doc'] for r in rows})}
    for x in mz.ec.read_jsonl(frame):
        if x['doc_id'] in by:
            by[x['doc_id']].append(x['text'])
    out = []
    for doc, sentences in by.items():
        if not sentences or not (folder / doc).is_file():
            raise SystemExit('refused: a private document is not among the pinned ones')
        sections = defaultdict(list)
        for _, heading, index, text in annotation_sample._sections((folder / doc).read_text(encoding='utf-8'), {}):
            sections[index] += [text] if sections[index] else [heading or '', text]
        out += [{'doc': doc, 'paragraphs': [{'frame': its}]} for its in (*sections.values(), sentences)]
    grams = {g for s in out for g in d114._word_ngrams(' '.join(d132._frames(s)))}
    if any(not grams >= set(d114._word_ngrams(' '.join(d132._frames(r)))) for r in rows):
        raise SystemExit("refused: the pinned documents do not hold MV-127's private rows")
    return out


def build_gate(paths: Paths, arms: dict) -> Gate:
    rows = list(itertools.chain(*private_rows(paths).values()))
    return Gate([head_of(w, arms, two) for w in arms for two in (False, True)],
                [Public(paths.public), Public(paths.ood01)], d132.rule_rows(), rows + private_sections(paths, rows))


# --- the money -------------------------------------------------------------------------------------------------------

def _cut_tail(path: Path) -> None:
    """A last line without its end was cut by a kill; nothing may be appended to it. In the ledger it is either a
    reservation whose request was never sent or a settlement, and then the full reservation stays."""
    data = path.read_bytes() if path.is_file() else b'\n'
    if data and not data.endswith(b'\n'):
        _say_cut(path)
        os.truncate(path, data.rfind(b'\n') + 1)


def _say_cut(path: Path) -> None:
    warnings.warn(f'{path.name}: the last line was cut by a kill and is dropped', stacklevel=2)


class Ledger(ood05.SpendLedger):
    """OOD-05's write-ahead ledger for all judges together, with the phase and the judge of every request. ``caps``: USD
    for a (phase, judge)."""

    def __init__(self, path: Path, caps: dict):
        path = Path(path)
        _cut_tail(path)
        super().__init__(path)
        self.caps, self.lock, self.extra = caps, threading.RLock(), {}
        self.tag = {r['id']: (r['phase'], r['judge']) for r in (d132.load_rows(path) if path.is_file() else [])}
        self.total = defaultdict(float)  # (phase, judge) -> USD, kept beside ``amounts``
        for rid, usd in self.amounts.items():
            self.total[self.tag[rid]] += usd

    @property
    def spent(self) -> float:
        return sum(self.total.values())

    def spent_in(self, phase: str, judge: str | None = None) -> float:
        return sum(usd for (p, j), usd in self.total.items() if p == phase and judge in (None, j))

    def _write(self, event: str, rid: int, usd: float) -> None:
        d114._append_jsonl(self.path, {'event': event, 'id': rid, 'usd': usd, **self.extra})
        self.tag[rid] = self.extra['phase'], self.extra['judge']
        self.total[self.tag[rid]] += usd - self.amounts.get(rid, 0.0)
        self.amounts[rid] = usd

    def reserve(self, usd: float, phase: str, judge: str) -> int:
        with self.lock:
            for name, spent, cap in (
                    (f'{phase} {judge}', self.spent_in(phase, judge), self.caps.get((phase, judge), math.inf)),
                    ('row', self.spent, ROW_USD)):
                if spent + usd > cap:
                    raise OutOfMoney(name, spent + usd, cap)
            self.extra, rid = dict(phase=phase, judge=judge), max(self.amounts, default=0) + 1
            self._write('reserve', rid, usd)  # not through OOD-05's own method, which holds that row's caps (D-146)
            self.requests += 1
            return rid

    def settle(self, rid: int, usd: float, **counts) -> None:
        with self.lock:
            self.extra = dict(zip(('phase', 'judge'), self.tag[rid])) | counts
            super().settle(rid, usd)


def worst_usd(judge: str, prompt_bytes: int) -> float:
    usd = JUDGES[judge]['usd']
    return ((math.ceil(prompt_bytes * tb.FALLBACK_TOKENS_PER_BYTE) + 64) * usd['input'] + MAX_TOKENS * usd['output']) / 1e6


def estimated_usd(judge: str, prompt_bytes: float, requests: int) -> float:
    """Without any cache discount."""
    usd = JUDGES[judge]['usd']
    return (prompt_bytes * EST_TOKENS_PER_BYTE * usd['input'] + requests * EST_REPLY_TOKENS * usd['output']) / 1e6


def money(paths: Paths) -> dict:
    """What the ledger says: dollars as settled, and token counts for each judge."""
    path = paths.out / 'ledger.jsonl'
    ledger, tokens = Ledger(path, {}), {j: Counter() for j in JUDGES}
    for r in d132.load_rows(path) if path.is_file() else []:
        its = tokens[r['judge']]
        its['requests'] += r['event'] == 'reserve'
        its['http_429'] += r.get('http') == 429
        for k in ('prompt_tokens', 'cached_tokens', 'completion_tokens'):
            its[k] += r.get(k) or 0
    for j, its in tokens.items():
        its['usd'] = round(sum(usd for rid, usd in ledger.amounts.items() if ledger.tag[rid][1] == j), 6)
    return dict(money=dict(spent_usd=round(ledger.spent, 6), row_stop_usd=ROW_USD, before_this_row_usd=PRIOR_USD,
                           by_phase={p: round(ledger.spent_in(p), 6) for p in ('admission', 'one', 'two')}),
                tokens={j: dict(x) for j, x in tokens.items()})


# --- the one place that sends ----------------------------------------------------------------------------------------

_LOCAL_ONLY = False


@contextlib.contextmanager
def local_only():
    """While the local reading runs, no cloud client can be made or used in this process."""
    global _LOCAL_ONLY
    _LOCAL_ONLY = True
    try:
        yield
    finally:
        _LOCAL_ONLY = False


def load_keys(paths: Paths) -> dict[str, str]:
    return {j: tb._load_api_key(x['key'], paths.env_file) for j, x in JUDGES.items()}


def _offline(exc: Exception) -> bool:
    reason = getattr(exc, 'reason', exc)
    return isinstance(reason, (socket.gaierror, ConnectionRefusedError)) or getattr(reason, 'errno', None) in (101, 113)


class Cloud:
    """Sends one checked prompt to one judge, through the ledger. No redirects, no proxy, no other host."""

    def __init__(self, gate: Gate, ledger: Ledger, paths: Paths, *, allow_cloud: bool):
        if _LOCAL_ONLY:
            raise Refused('the local reading may not reach a cloud judge')
        if allow_cloud is not True:
            raise SystemExit('refused: this sends public text to cloud judges; pass --allow-cloud')
        self.gate, self.ledger, self.keys = gate, ledger, load_keys(paths)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), tp._NoRedirect())
        self.dead = Counter()

    def _silent(self, judge: str, why: str) -> None:
        self.dead[judge] += 1
        if self.dead[judge] >= DEAD_IN_A_ROW:
            raise Stopped(f'provider: {why}')

    @staticmethod
    def _wait(judge: str, wait: int, exc: urllib.error.HTTPError) -> None:
        """A limit is waited out, however long, and ends nobody (D-146). An empty balance does not pass by waiting: a stop."""
        try:
            kind = json.loads(exc.read())['error']['type']
        except Exception:  # no body, or another form: a limit
            kind = None
        if kind == 'exceeded_current_quota_error':
            raise Stopped('provider: no balance left (http 429)') from None
        asked = (exc.headers or {}).get('Retry-After') or ''
        if wait % 60 == 0:  # about an hour on one request
            print(f'{judge}: still waiting on http 429 ({wait} tries)', file=sys.stderr, flush=True)
        time.sleep(min(WAIT_MOST, max(WAIT_STEP * min(wait, 6), float(asked) if asked.isdecimal() else 0.0)))

    def ask(self, judge: str, phase: str, prompt: str) -> dict:
        """One request. ``text`` is None if the reply is cut, empty, holds thinking, or did not come."""
        if _LOCAL_ONLY:
            raise Refused('the local reading may not reach a cloud judge')
        self.gate.check(prompt)
        x, key, size = JUDGES[judge], self.keys[judge], len(prompt.encode('utf-8'))
        check_url(x['url'], NetworkPolicy.allow_remote([x['host']]))
        body = json.dumps({'model': x['model'], x['budget']: MAX_TOKENS, **x['body'],
                           'messages': [{'role': 'user', 'content': prompt}]}).encode('utf-8')
        out = dict(text=None, error=None, final=False, prompt_bytes=size, finish_reason=None, fingerprint=None, model=None)
        for wait in itertools.count(1):  # ends with a reply, an error or a stop; http 429 is only waited on
            request = urllib.request.Request(x['url'], data=body, headers={
                'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
            rid = self.ledger.reserve(worst_usd(judge, size), phase, judge)
            try:
                with self.opener.open(request, timeout=TIMEOUT) as resp:
                    raw = resp.read()
                break
            except urllib.error.HTTPError as exc:
                code = exc.code
                if 400 <= code < 500:  # refused, not read: nothing is billed
                    self.ledger.settle(rid, 0.0, http=code)
                if code == 429:
                    self._wait(judge, wait, exc)
                    continue
                if code in (401, 402, 403, 404):
                    raise Stopped(f'provider: http {code}') from None
                self._silent(judge, f'http {code}')
                return out | dict(error=f'http {code}', final=code < 500)
            except Exception as exc:  # never shown: it may hold the request
                if _offline(exc):
                    self.ledger.settle(rid, 0.0)
                    raise Stopped('provider: not reached') from None
                kind = tp._transport_kind(exc)
                self._silent(judge, kind)
                return out | dict(error=kind)
        self.dead[judge] = 0
        return out | self._read(judge, rid, raw, key)

    def _read(self, judge: str, rid: int, raw: bytes, key: str) -> dict:
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        data = data if isinstance(data, dict) else {}
        usage = data.get('usage') if isinstance(data.get('usage'), dict) else {}

        def detail(group, name):
            return tp._count((usage.get(group) or {}).get(name)) if isinstance(usage.get(group), dict) else None
        asked, said = tp._count(usage.get('prompt_tokens')), tp._count(usage.get('completion_tokens'))
        cached = (tp._count(usage.get('prompt_cache_hit_tokens')) or detail('prompt_tokens_details', 'cached_tokens')
                  or tp._count(usage.get('cached_tokens')) or 0)
        if asked is not None and said is not None:  # else the reservation stays in full
            usd, cached = JUDGES[judge]['usd'], min(cached, asked)
            self.ledger.settle(rid, ((asked - cached) * usd['input'] + cached * usd['hit'] + said * usd['output']) / 1e6,
                               prompt_tokens=asked, cached_tokens=cached, completion_tokens=said)
        choices = data.get('choices')
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        message = choice.get('message') if isinstance(choice.get('message'), dict) else {}
        text, finish = message.get('content'), tp.normalise_finish_reason(choice.get('finish_reason'))
        thought = bool(message.get('reasoning_content')) or bool(detail('completion_tokens_details', 'reasoning_tokens'))
        error = None
        if not isinstance(text, str) or not text.strip():
            error = 'empty'
        elif finish != 'stop':
            error = 'cut'
        elif thought or tp._THINK.search(text):
            error = 'thinking'
        return dict(text=None if error else text.replace(key, '[REDACTED]'), error=error, finish_reason=finish,
                    fingerprint=tp._safe_token(data.get('system_fingerprint'), key), model=tp._safe_token(data.get('model'), key))


# --- which sentences -------------------------------------------------------------------------------------------------

def _even_order(places: list[list], seed: int) -> list[list]:
    """A seeded order that takes one sentence of every document in turn, so that any start of it is even."""
    rng, by = np.random.default_rng(seed), defaultdict(list)
    for p in places:
        by[p[0]].append(p)
    docs = [sorted(by)[int(i)] for i in rng.permutation(len(by))]
    queues = [[by[d][int(i)] for i in rng.permutation(len(by[d]))] for d in docs]
    return [q[k] for k in range(max(map(len, queues))) for q in queues if k < len(q)]


def make_plan(paths: Paths) -> dict:
    """Places only: [document, section, sentence]. Trial and repeat check: sentences OOD-01 has read before."""
    public, ood = Public(paths.public), Public(paths.ood01)
    kept, _ = public_rows(d132.load_rows(paths.mv127 / 'round-1.jsonl'), public)
    stretches = json.loads((paths.ood01 / 'eval_plan.json').read_text(encoding='utf-8'))['stretches']
    read = [[s['doc'], s['section'], i] for s in stretches for i in range(s['start'], s['end'])]
    if any((d, s) not in ood.sections for d, s, _ in read):
        raise Refused('a stretch of OOD-01 is not in its public folder')
    drawn = _even_order(read, SEED['ood01'])
    return dict(repeat=drawn[:REPEAT], trial=drawn[REPEAT:REPEAT + TRIAL],
                order=_even_order([[s['doc'], s['section'], i] for s, (a, b) in kept for i in range(a, b)], SEED['order']))


def pick_two(order: list[list], gemma: dict, qwen: dict, pairs: int) -> list[list[dict]]:
    """Use two's sentences from the two local readers' answers: the first disputed ones in the frozen order, each with the
    next agreed one of the same document, or of any document if that has none left. A seed mixes the order in a pair."""
    disputed, agreed = [], []
    for place in order:
        a, b = gemma.get(tuple(place), -1), qwen.get(tuple(place), -1)
        if a >= 0 and b >= 0:
            (agreed if a == b else disputed).append(dict(place=place, group='agreed' if a == b else 'disputed', gemma=a, qwen=b))
    rng, out = np.random.default_rng(SEED['pairs']), []
    for x in disputed[:pairs]:
        mate = next((y for y in agreed if y['place'][0] == x['place'][0]), agreed[0] if agreed else None)
        if mate is None:
            break
        agreed.remove(mate)
        out.append([mate, x] if rng.random() < 0.5 else [x, mate])
    return out


def _jobs(stage: str, places: list, wording: str, reads, two: bool = False) -> list[dict]:
    return [dict(job_key=f'{stage}:{wording}:{"|".join(map(str, p))}:{r}', stage=stage, wording=wording, place=p, read=r, two=two)
            for p in places for r in reads]


STAGES = ('trial', 'rule', 'repeat')


def admission_jobs(plan: dict) -> dict[str, list[dict]]:
    """Wording C throughout (D-139 item 4). The repeat check reads all sentences three times, then all again."""
    rule = [[r['doc'], r['section'], 0] for r in d132.rule_rows()]
    return {'trial': _jobs('trial', plan['trial'], 'C', [0]), 'rule': _jobs('rule', rule, 'C', range(READS)),
            'repeat': _jobs('repeat', plan['repeat'], 'C', range(READS))
            + _jobs('repeat', plan['repeat'], 'C', range(READS, 2 * READS))}


# --- the reading -----------------------------------------------------------------------------------------------------

def _journal(paths: Paths, phase: str, judge: str) -> Path:
    return paths.out / 'run' / f'{phase}-{judge}.jsonl'


def _done(paths: Paths, phase: str, judge: str) -> dict[str, dict]:
    return d132.load_journal(_journal(paths, phase, judge))[0]


def _stops(paths: Paths) -> list[dict]:
    """Without a cut last line. It is not cut off here: scoring holds no lock, and the line may be just being written."""
    path = paths.out / 'run' / 'stops.jsonl'
    data = path.read_bytes() if path.is_file() else b''
    if data and not data.endswith(b'\n'):
        _say_cut(path)
    return [json.loads(x) for x in data[:data.rfind(b'\n') + 1].split(b'\n') if x.strip()]


def _last_stop(paths: Paths, phase: str, judge: str) -> str | None:
    """Why this judge's last run of the phase stopped. Every run writes first that it started."""
    its = [s['why'] for s in _stops(paths) if (s['phase'], s['judge']) == (phase, judge)]
    return its[-1] if its and its[-1] != 'started' else None


def _lost(paths: Paths) -> list[str]:
    return [s['judge'] for s in _stops(paths) if s['why'] == 'lost']


def _stopped(paths: Paths, judge: str) -> bool:
    """Whether this judge's last run of use one or of use two ended in a stop: its provider's, or the runaway stop."""
    return any(_last_stop(paths, phase, judge) for phase in ('one', 'two'))


class Reading:
    """One phase of requests with a journal for each judge. A request is stored once it is final; no text is stored."""

    def __init__(self, paths: Paths, phase: str, judges: list[str], cloud: Cloud, arms: dict):
        self.paths, self.phase, self.judges, self.cloud, self.arms = paths, phase, judges, cloud, arms
        for j in judges:
            _cut_tail(_journal(paths, phase, j))
        _cut_tail(paths.out / 'run' / 'stops.jsonl')
        self.done = {j: _done(paths, phase, j) for j in judges}
        self.lock = threading.Lock()

    def stop(self, judge: str, why: str) -> None:
        with self.lock:
            d114._append_jsonl(self.paths.out / 'run' / 'stops.jsonl', dict(
                phase=self.phase, judge=judge, why=why, lease_id=d114._active_lease_id(), at=d114._utc_now()))

    def ask(self, judge: str, jobs: list[dict]) -> bool:
        """Every open job for one judge. False if its provider or the runaway stop ended it; the same command resumes."""
        built, prompt = None, ''
        for job in jobs:
            if job['job_key'] in self.done[judge]:
                continue
            doc, section, i = job['place']
            if built != (job['wording'], job['place'], job['two']):  # the reads of one sentence send the same prompt
                built = job['wording'], job['place'], job['two']
                prompt = judge_prompt(job['wording'], self.cloud.gate.views[doc, section], i, self.arms, job['two'])
            parse, label = parse_two if job['two'] else parse_role, None
            try:
                for attempt in range(1, 2 if job['stage'] == 'trial' else ATTEMPTS + 1):
                    got = self.cloud.ask(judge, self.phase, prompt)
                    label = parse(got.pop('text') or '')
                    if label is not None or got['final']:
                        break
            except (Stopped, OutOfMoney) as exc:
                self.stop(judge, str(exc) if isinstance(exc, Stopped) else RUNAWAY)
                return False
            record = dict({k: v for k, v in job.items() if k != 'place'}, event='job', label=label, attempts=attempt, **got,
                          prompt_sha256=d132._sha(prompt.encode('utf-8')), at=d114._utc_now())
            d114._append_jsonl(_journal(self.paths, self.phase, judge), record)
            self.done[judge][job['job_key']] = record
        return True

    def each(self, one) -> dict:
        """``one(judge)`` for every judge on its own: a slow, limited or stopped one does not hold up the others. What comes
        back is all that a reading shows: requests, errors, tokens, USD (D-146)."""
        for j in self.judges:
            self.stop(j, 'started')
        with ThreadPoolExecutor(len(self.judges)) as pool:
            list(pool.map(one, self.judges))
        return dict(phase=self.phase, stopped={j: w for j in self.judges if (w := _last_stop(self.paths, self.phase, j))},
                    errors={j: dict(Counter(r['error'] for r in self.done[j].values() if r['error'])) for j in self.judges},
                    **money(self.paths))


def ask_three(reading: Reading, jobs: dict[str, list[dict]]) -> dict:
    """Admission: each judge goes through its checks in order and is asked nothing more once it has failed one."""
    def one(judge):
        for stage in STAGES:
            if not reading.ask(judge, jobs[stage]) or not _passed(figures(reading.done[judge], jobs))[stage]:
                return
    return reading.each(one)


@contextlib.contextmanager
def _alone(paths: Paths):
    paths.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (paths.out / 'cloud.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit('refused: another run holds the lock') from None
        yield


def admission(paths: Paths, *, allow_cloud: bool) -> dict:
    """Step 2a: trial, rule check and repeat check. Resumable until ``score-admission`` has closed it."""
    if allow_cloud is not True:
        raise SystemExit('refused: this sends public text to cloud judges; pass --allow-cloud')
    verify_freeze(paths)
    if (paths.out / 'admission.json').exists():
        raise SystemExit('refused: the admission is closed')
    plan, caps = d132._load(paths.out / 'plan.json'), d132._load(paths.record)['budget']['admission']
    arms = d132.build_arms()
    with _alone(paths):
        ledger = Ledger(paths.out / 'ledger.jsonl', {('admission', j): caps[j]['cap_usd'] for j in JUDGES})
        cloud = Cloud(build_gate(paths, arms), ledger, paths, allow_cloud=allow_cloud)
        return ask_three(Reading(paths, 'admission', list(JUDGES), cloud, arms), admission_jobs(plan))


# --- admission: figures and the end ----------------------------------------------------------------------------------

def figures(done: dict[str, dict], jobs: dict[str, list[dict]]) -> dict:
    """The three checks from one judge's journal. A check with an open request has no figure."""
    out = dict.fromkeys(('trial_parsed', 'trial_calls', 'rule_right', 'rule_share', 'nine_cases', 'repeat_share',
                         'single_read_share'))

    def labels(stage):
        its = [done.get(j['job_key']) for j in jobs[stage]]
        return None if None in its else [r['label'] for r in its]
    trial, rule, repeat = map(labels, STAGES)
    if trial is not None:
        out |= dict(trial_parsed=sum(x is not None for x in trial), trial_calls=len(trial))
    if rule is not None:
        voted = [vote(rule[k:k + READS])[0] for k in range(0, len(rule), READS)]
        right = [d132.NAMES.index(x['role']) for x in d132.RULE_CHECK]
        got = d132.rule_check('C', [x if isinstance(x, int) else -1 for x in voted], right)
        out |= dict(rule_right=got['right'], rule_share=got['share'], nine_cases=got['nine_cases'])
    if repeat is not None:
        half = len(repeat) // 2
        a, b = ([s[k:k + READS] for k in range(0, half, READS)] for s in (repeat[:half], repeat[half:]))
        out |= dict(repeat_share=equal_share([vote(x)[0] for x in a], [vote(x)[0] for x in b]),
                    single_read_share=equal_share([p for x in a for p in x for _ in range(READS)],
                                                  [q for y in b for _ in range(READS) for q in y]))
    return out


def _least(x, bar) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= bar


def _passed(f: dict) -> dict[str, bool]:
    return dict(trial=_least(f.get('trial_parsed'), BARS['trial_parsed_least']) and f.get('trial_calls') == BARS['trial_calls'],
                rule=_least(f.get('rule_share'), BARS['rule_share_least']),
                repeat=_least(f.get('repeat_share'), BARS['repeat_share_least']))


ENDS = ('no usable panel', 'one judge, reported alone', 'a panel of two', 'a panel of three')
CHECK_NAMES = dict(trial='trial', rule='rule check', repeat='repeat check')


def outcome(facts: dict[str, dict], lost=()) -> dict:
    """The one end of the row, pure. A judge counts only if all three checks have a figure and hold, and if it was not
    lost. A figure that is missing or no number fails it. A judge whose run was stopped or given up is lost, not failed."""
    failed = {j: [CHECK_NAMES[c] for c, ok in _passed(facts.get(j) or {}).items() if not ok] for j in JUDGES}
    judges = [j for j in JUDGES if not failed[j] and j not in lost]
    return dict(end=ENDS[len(judges)], judges=judges, failed={j: f for j, f in failed.items() if f and j not in lost},
                lost=sorted(lost))


def score_admission(paths: Paths, *, close: bool = False) -> dict:
    """Close the admission. An open one is refused, unless ``--close`` gives it up: then a judge without
    its figures is lost, and the reason stands under ``stops``."""
    jobs = admission_jobs(d132._load(paths.out / 'plan.json'))
    facts, stops = {}, {}
    for j in JUDGES:
        facts[j] = f = figures(_done(paths, 'admission', j), jobs)
        ended = next((s for s in STAGES if not _passed(f)[s]), None)
        has_figure = ended is None or f[{'trial': 'trial_calls', 'rule': 'rule_share', 'repeat': 'repeat_share'}[ended]] is not None
        if not has_figure:
            stops[j] = why = _last_stop(paths, 'admission', j) or 'not finished'
            if not close:
                raise SystemExit(f'refused: {j} is not finished ({why}); run admission again, or give it up with --close')
    result = dict(row='MV-132', basis=BASIS, **outcome(facts, stops), figures=facts, stops=stops, replies=_replies(paths, 'admission'),
                  **money(paths))
    d132.put(paths.out / 'admission.json', d132._json_bytes(result))
    return result


def _replies(paths: Paths, phase: str) -> dict:
    """What the providers returned beside the answer: names, fingerprints, tokens a byte, errors."""
    out = {}
    for j in JUDGES:
        its = list(_done(paths, phase, j).values())
        if its:
            out[j] = dict(reads=len(its), prompt_bytes=sum(r['prompt_bytes'] * r['attempts'] for r in its),
                          models=dict(Counter(str(r['model']) for r in its)),
                          fingerprints=len({r['fingerprint'] for r in its} - {None}),
                          errors_of_last_attempt=dict(Counter(r['error'] for r in its if r['error'])),
                          asked_more_than_once=sum(r['attempts'] > 1 for r in its))
    return out


# --- what MV-127 chose -----------------------------------------------------------------------------------------------

def _decision(mv127: Path, number: int) -> dict:
    for name in (f'results-round-{number}', f'invalid-round-{number}-after-repair', f'invalid-round-{number}'):
        if (Path(mv127) / f'{name}.json').is_file():
            got = d132._load(Path(mv127) / f'{name}.json')['decision']
            if not got['status'].startswith('repair'):
                return got
            break
    raise SystemExit(f'refused: round {number} of MV-127 has not ended')


# What the planner may rule about MV-127 that none of its files says: D-143 item 2 for "not measured" (too few sentences
# answered in both readings), D-141 item 3 for "not approved". The wording that stays is fixed by D-140 item 4.
RULINGS = ('round-1-not-measured', 'round-2-not-measured', 'round-2-not-approved')


def mv127_end(mv127: Path, ruling: str | None = None) -> dict:
    """Which wording MV-127's own rule has chosen, read from its files, and the wording its readers used on round 1's
    sentences: an amended one (C2) was read on round 2 only, so its base stands in. Nothing of this row goes in."""
    one = _decision(mv127, 1)
    if ruling == 'round-1-not-measured':
        return dict(chosen='M', read_on_round_1='M', status=ruling)
    if ruling and one['status'] != 'round_2':
        raise SystemExit(f'refused: {ruling}, but round 1 of MV-127 asked for no round 2')
    if one['status'] != 'round_2':
        return dict(chosen=one['frozen'], read_on_round_1=one['frozen'], status=one['status'])
    if ruling == 'round-2-not-approved' and (any((Path(mv127) / 'run').glob('round2-*')) or any(
            (Path(mv127) / f'{x}-round-2.json').is_file() for x in ('results', 'invalid'))):
        raise SystemExit('refused: round 2 of MV-127 is being read or was, so it was approved')
    if ruling:
        if ruling == 'round-2-not-measured':
            _decision(mv127, 2)  # refuses a round that has not ended
        return dict(chosen=one['best'], read_on_round_1=one['best'], status=ruling)
    two = _decision(mv127, 2)
    return dict(chosen=two['frozen'], read_on_round_1=one['best'] if two['frozen'] == 'C2' else two['frozen'],
                status=two['status'])


def round_1_end(mv127: Path, ruling: str | None = None) -> dict:
    """The wording of use two, from the final score of MV-127's round 1: the frozen one or, if round 2 is asked for, the
    best of round 1 (D-146). Only D-143's ruling on round 1 can replace what the file says."""
    one = _decision(mv127, 1)
    if ruling == 'round-1-not-measured':
        return dict(wording='M', status=ruling)
    return dict(wording=one['best'] if one['status'] == 'round_2' else one['frozen'], status=one['status'])


def local_answers(paths: Paths, rows: list[dict]) -> dict[str, dict[str, dict]]:
    """wording -> local reader -> (document, section, sentence) -> code, from MV-127's finished first pass of round 1."""
    sample, _, _, place = d132._sample_of(paths.mv127, ('round1',), rows)
    keys = [(rows[r]['doc'], rows[r]['section'], i) for r, i in place]
    return {arm: {who: dict(zip(keys, map(int, column))) for who, column in zip(d132.READERS, pair)}
            for arm, pair in sample.roles.items()}


# --- Step 2b: the two uses -------------------------------------------------------------------------------------------

def _known(wording, names=WORDINGS) -> str:
    if wording not in names:
        raise SystemExit(f'refused: MV-127 names {wording!r}')
    return wording


def _wordings(paths: Paths) -> tuple[str, ...]:
    """What use one reads now: P, M and C, and C2 as well once MV-127 has ended with it."""
    try:
        chosen = mv127_end(paths.mv127)['chosen']
    except SystemExit:  # it has not ended
        return WORDINGS
    return (*WORDINGS, 'C2') if chosen == 'C2' else WORDINGS


def _one_blocks(paths: Paths, wordings) -> list[list[dict]]:
    """Use one, sentence by sentence: the reads of one sentence under every wording belong together."""
    return [[j for w in wordings for j in _jobs('one', [p], w, range(READS))]
            for p in d132._load(paths.out / 'plan.json')['order'][:ONE]]


def _two(paths: Paths, ruling: str | None = None) -> dict:
    """Use two's wording and pairs, fixed by its first run; built again each time, so that a change of MV-127 is refused."""
    held = paths.out / 'use-two.json'
    if held.is_file():
        status = d132._load(held)['status']
        if ruling not in (None, status):
            raise SystemExit(f'refused: use two has begun ({status}); the ruling {ruling} came later')
        ruling = status if status in RULINGS else None
    end = round_1_end(paths.mv127, ruling)
    base = local_answers(paths, d132.load_rows(paths.mv127 / 'round-1.jsonl'))[_known(end['wording'])]
    return end | dict(pairs=pick_two(d132._load(paths.out / 'plan.json')['order'], base['gemma'], base['qwen'], PAIRS))


def _two_blocks(two: dict) -> list[list[dict]]:
    return [_jobs('two', [x['place'] for x in pair], two['wording'], range(READS), True) for pair in two['pairs']]


def _admitted(paths: Paths) -> list[str]:
    if not (paths.out / 'admission.json').is_file():
        raise SystemExit('refused: the admission is not closed')
    return d132._load(paths.out / 'admission.json')['judges']


def _left(paths: Paths, allow_cloud: bool, lost: str | None) -> list[str]:
    """The judges that a use asks, after ``--lost`` has given one up."""
    if allow_cloud is not True:
        raise SystemExit('refused: this sends public text to cloud judges; pass --allow-cloud')
    verify_freeze(paths)
    admitted = _admitted(paths)
    if (paths.out / 'results.json').exists():
        raise SystemExit('refused: the row is scored')
    if lost is not None:
        with _alone(paths):
            if lost not in admitted or not _stopped(paths, lost):
                raise SystemExit(f'refused: the last run of {lost} did not end in a stop')
            _cut_tail(paths.out / 'run' / 'stops.jsonl')
            d114._append_jsonl(paths.out / 'run' / 'stops.jsonl', dict(phase='uses', judge=lost, why='lost', at=d114._utc_now()))
    judges = [j for j in admitted if j not in _lost(paths)]
    if not judges:
        raise SystemExit('ended: no judge is left; score-uses writes the result')
    return judges


def _read_use(paths: Paths, phase: str, blocks: list[list[dict]], arms: dict, judges: list[str], budgets: tuple) -> dict:
    """Every judge goes through the whole use on its own. No label, count of labels or agreement is shown or stored beside
    the journals: nobody reads them before MV-127's wording is final (D-146)."""
    held, jobs = d132._load(paths.record)['budget'], list(itertools.chain(*blocks))
    caps = {(phase, j): sum(held[b][j]['cap_usd'] for b in budgets) for j in judges}
    cloud = Cloud(build_gate(paths, arms), Ledger(paths.out / 'ledger.jsonl', caps), paths, allow_cloud=True)
    reading = Reading(paths, phase, judges, cloud, arms)
    return reading.each(lambda judge: reading.ask(judge, jobs))


def use_one(paths: Paths, *, allow_cloud: bool, lost: str | None = None) -> dict:
    """Step 2b: the first sentences of the frozen order under P, M and C. It needs only a closed admission. Run again after
    MV-127 has ended with C2, it reads C2 on the same sentences."""
    judges, wordings = _left(paths, allow_cloud, lost), _wordings(paths)
    arms = d132._arms_for(paths.mv127, 2 if 'C2' in wordings else 1, paths.d132_amendment)[0]
    with _alone(paths):
        return _read_use(paths, 'one', _one_blocks(paths, wordings), arms, judges,
                         ('use_one', 'use_one_c2') if 'C2' in wordings else ('use_one',))


def use_two(paths: Paths, *, allow_cloud: bool, lost: str | None = None, ruling: str | None = None) -> dict:
    """Step 2b: the pairs that MV-127's local readers give, once its round 1 has its final score."""
    judges, two = _left(paths, allow_cloud, lost), _two(paths, ruling)
    with _alone(paths):
        d132.put(paths.out / 'use-two.json', d132._json_bytes(two))
        return _read_use(paths, 'two', _two_blocks(two), d132.build_arms(), judges, ('use_two',))


# --- Step 2b: the figures --------------------------------------------------------------------------------------------

def agreement(docs, sources, raters: dict, pairs: list[tuple], arms: tuple[str, ...]) -> dict:
    """Mean Cohen's kappa of some pairs of raters under one wording, or under P and another with their difference, on the
    sentences that all of them gave a role, with whole-document intervals on the same draws. ``raters``: name -> wording ->
    codes, or None where it never read that wording. As D-145 rules, there is no figure unless every rater has a role under
    each wording of this figure for ``MIN_ROLES`` % of the sentences read, and ``MIN_ONE`` sentences have one from all."""
    names = list(dict.fromkeys(itertools.chain(*pairs)))
    never = [x for x in names if any(raters[x][a] is None for a in arms)]
    if never:
        return dict(measured=False, why=f'not measured: {", ".join(never)} never read this wording on these sentences')
    has = {x: np.logical_and.reduce([raters[x][a] >= 0 for a in arms]) for x in names}
    keep = np.logical_and.reduce(list(has.values()))
    out = dict(measured=True, sentences=int(keep.sum()), without_a_role=int((~keep).sum()),
               answered={x: int(h.sum()) for x, h in has.items()})
    few = [x for x in names if 100 * out['answered'][x] < MIN_ROLES * len(docs)]
    if few or out['sentences'] < MIN_ONE:
        return out | dict(measured=False, why='not measured: ' + (
            f'a role for less than {MIN_ROLES} % of the sentences read from {", ".join(few)}' if few else
            f'fewer than {MIN_ONE} sentences have a role from every rater'))
    weights, point, boot = None, {}, {}
    for a in arms:
        samples = [d132.Sample(docs, sources, {a: (raters[x][a], raters[y][a])}) for x, y in pairs]
        weights = samples[0].weights(DRAWS, SEED['bootstrap']) if weights is None else weights
        tables = [s.confusion(a, keep) for s in samples]
        point[a] = float(np.mean([d132.kappas(t.sum(0))[0] for t in tables]))
        boot[a] = np.mean([d132.kappas((weights @ t.reshape(-1, 81)).reshape(-1, 9, 9))[0] for t in tables], axis=0)
    out['kappa'] = {a: dict(point=d132._num(point[a]), ci95=d132._ci(boot[a])) for a in arms}
    if len(arms) == 2:
        old, new = arms
        ci = d132._ci(boot[new] - boot[old])
        out |= dict(difference=d132._num(point[new] - point[old]), difference_ci95=ci, reads=(
            'cannot be computed' if ci is None else f'higher than under {old}' if ci[0] > 0 else
            f'lower than under {old}' if ci[1] < 0 else 'cannot tell'))
    return out


def _finished(blocks: list[list[dict]], done: dict[str, dict]) -> int:
    """How many blocks from the start every judge has finished."""
    return next((k for k, b in enumerate(blocks) if any(j['job_key'] not in d for d in done.values() for j in b)), len(blocks))


def _votes(block: list[dict], done: dict) -> list[tuple]:
    reads = [done[j['job_key']]['label'] for j in block]
    return [vote(reads[k:k + READS]) for k in range(0, len(reads), READS)]


def score_one(docs_source: dict, blocks: list, done: dict, wordings: tuple, chosen: str, local: dict) -> dict:
    """The agreement figures of each wording alone, and of each other wording against P."""
    n = _finished(blocks, done)
    if n < MIN_ONE:
        return dict(measured=False, why=f'fewer than {MIN_ONE} sentences were read by every judge', sentences=n)
    places = [tuple(b[0]['place']) for b in blocks[:n]]
    docs, sources = [p[0] for p in places], [docs_source[p[0]] for p in places]
    raters, splits = {}, {}
    for j in done:
        voted = [_votes(b, done[j]) for b in blocks[:n]]
        raters[j] = {w: np.array([x[k][0] if isinstance(x[k][0], int) else -1 for x in voted]) for k, w in enumerate(wordings)}
        splits[j] = {w: dict(Counter(x[k][1] or 'no answer' for x in voted)) for k, w in enumerate(wordings)}
    for who in d132.READERS:
        raters[who] = {w: np.array([local[w][who][p] for p in places]) if w in local else None for w in wordings}

    def figures(its):
        return dict(alone={w: agreement(docs, sources, raters, its, (w,)) for w in wordings},
                    against_P={w: agreement(docs, sources, raters, its, ('P', w)) for w in wordings if w != 'P'})
    among = list(itertools.combinations(done, 2))
    beside = [(j, who) for j in done for who in d132.READERS]
    pairs = {'+'.join(x): figures([x]) for x in [*among, *beside, tuple(d132.READERS)]}
    return dict(measured=any(f['measured'] for x in [*among, *beside] for f in pairs['+'.join(x)]['alone'].values()),
                sentences=n, below_200=n < 200, documents=len(set(docs)), wordings=list(wordings), mv127_chose=chosen,
                judges_with_each_other=figures(among) if among else None, judges_with_local_readers=figures(beside),
                pairs=pairs, splits=splits)


def _kind(label, split: str, gemma: int, qwen: int) -> str:
    if label is None:
        return 'unanswered'
    if label == UNCLEAR:
        return 'three different answers' if split == '1-1-1' else 'unclear'
    if label == TWO_OPEN:
        return 'two functions, pair open'
    if isinstance(label, list):
        return 'two functions, the two local roles' if set(label) == {gemma, qwen} else 'two functions, others'
    if gemma == qwen:
        return 'the role both local readers gave' if label == gemma else 'another role'
    return "Gemma's role" if label == gemma else "Qwen's role" if label == qwen else 'another role'


def score_two(docs_source: dict, blocks: list, done: dict, pairs: list) -> dict:
    n = _finished(blocks, done)
    if n < MIN_PAIRS:
        return dict(measured=False, why=f'fewer than {MIN_PAIRS} pairs were read by every judge', pairs=n)
    its = [x for pair in pairs[:n] for x in pair]
    kinds = {j: [_kind(*v, x['gemma'], x['qwen']) for pair, b in zip(pairs, blocks[:n])
                 for x, v in zip(pair, _votes(b, done[j]))] for j in done}
    docs, group = [x['place'][0] for x in its], np.array([x['group'] for x in its])
    zeros = np.zeros(len(its), int)
    sample = d132.Sample(docs, [docs_source[d] for d in docs], {'x': (zeros, zeros)})
    weights = sample.weights(DRAWS, SEED['bootstrap'])

    def share(hit, g):
        top, all_ = (np.bincount(sample.doc, weights=(x & (group == g)).astype(float), minlength=len(sample.doc_names))
                     for x in (hit, np.ones(len(its), bool)))
        with np.errstate(divide='ignore', invalid='ignore'):
            return top.sum() / all_.sum(), (weights @ top) / (weights @ all_)

    def table(kind):
        two = np.array([k.startswith('two functions') for k in kind])
        (a, boot_a), (b, boot_b) = share(two, 'disputed'), share(two, 'agreed')
        return dict({g: dict(Counter(k for k, h in zip(kind, group) if h == g).most_common()) for g in ('disputed', 'agreed')},
                    two_functions=dict(disputed=d132._num(a), agreed=d132._num(b), difference=d132._num(a - b),
                                       ci95=d132._ci(boot_a - boot_b)))
    out = dict(measured=True, pairs=n, judges={j: table(k) for j, k in kinds.items()})
    if len(done) > 1:
        most = [next((k for k, c in Counter(x).items() if c * 2 > len(done)), 'judges differ') for x in zip(*kinds.values())]
        out['most_judges'] = table(most)
    return out


def score_uses(paths: Paths, *, close: bool = False, ruling: str | None = None) -> dict:
    """The row's result, refused until MV-127's wording is final (D-146). An open use is refused, unless ``--close`` gives it
    up: then a judge that stopped is lost, and so is one that has not finished while another has. With no judge left the
    result says so, with the money spent."""
    verify_freeze(paths)
    begun = (paths.out / 'use-two.json').is_file()
    if begun and d132._load(paths.out / 'use-two.json')['status'] == 'round-1-not-measured':
        ruling = ruling or 'round-1-not-measured'
    end = mv127_end(paths.mv127, ruling)  # before anything of the two uses is looked at
    chosen, admitted = _known(end['chosen'], (*WORDINGS, 'C2')), _admitted(paths)
    if not admitted:
        raise SystemExit('refused: there is nothing to score')
    if begun:
        two = _two(paths, ruling if ruling == 'round-1-not-measured' else None)
    wordings = (*WORDINGS, 'C2') if chosen == 'C2' else WORDINGS
    blocks = dict(one=_one_blocks(paths, wordings), two=_two_blocks(two) if begun else [])
    done = {p: {j: _done(paths, p, j) for j in admitted} for p in blocks}

    def unread(judge):
        return [p for p in blocks if _finished(blocks[p], {judge: done[p][judge]}) < len(blocks[p]) or p == 'two' and not begun]
    lost = _lost(paths)
    if close:
        lost += [j for j in admitted if j not in lost and _stopped(paths, j)]
        rest = [j for j in admitted if j not in lost]
        if any(not unread(j) for j in rest):
            lost += [j for j in rest if unread(j)]
    judges = [j for j in admitted if j not in lost]
    still = {j: its for j in judges if (its := unread(j))}
    if still and not close:
        raise SystemExit('refused: not finished: ' + '; '.join(f'use {" and ".join(v)} of {j}' for j, v in still.items())
                         + '. Run the same command again, or give it up with --close')
    done = {p: {j: done[p][j] for j in judges} for p in blocks}
    no = dict(measured=False, why='no judge is left' if not judges else 'use two was never begun')
    got = dict(one=no, two=no)
    if judges:
        source, local = Public(paths.public).source, local_answers(paths, d132.load_rows(paths.mv127 / 'round-1.jsonl'))
        if 'C2' in wordings and _finished(blocks['one'], done['one']) < len(blocks['one']):  # given up: C2 cuts nothing off
            wordings, blocks['one'] = WORDINGS, _one_blocks(paths, WORDINGS)
        got['one'] = score_one(source, blocks['one'], done['one'], wordings, chosen, local)
        if begun:
            got['two'] = score_two(source, blocks['two'], done['two'], two['pairs']) | dict(wording=two['wording'])
        for p in got:
            got[p] |= dict(stopped_by='given up' if any(p in v for v in still.values()) else None)
    held = d132._load(paths.out / 'admission.json')
    result = dict(row='MV-132', basis=BASIS, **outcome(held['figures'], {*held['lost'], *lost}), figures=held['figures'],
                  mv127=end, use_one=got['one'], use_two=got['two'], replies={p: _replies(paths, p) for p in ('one', 'two')},
                  **money(paths), limits=list(LIMITS))
    sha = d132.put(paths.out / 'results.json', d132._json_bytes(result))
    return dict(file='results.json', sha256=sha, end=result['end'], judges=result['judges'],
                use_one={k: v for k, v in got['one'].items() if k not in ('pairs', 'splits')}, use_two=got['two'])


# --- beside: the local readers with moved limits ---------------------------------------------------------------------

def windows(start: int, end: int, n: int) -> list[tuple[int, int]]:
    """The requests that read sentences ``start`` to ``end`` of a section of ``n`` with every limit moved by five. None if
    the limits would be the same, as in a section of one short request."""
    step, size = d132.CHUNK // 2, d132.CHUNK
    out = [(max(0, start - step), min(n, start + step))]
    if start + step < end:
        out.append((start + step, min(n, start + step + size)))
    return [] if (start, end) in out else out


def local_jobs(rows: list[dict]) -> list[dict]:
    """The seeded tenth of round 1's chunks that MV-127 itself reads twice, so that moved limits and the same limits again
    are compared on the same sentences."""
    tenth = [j for j in d132.build_jobs('round1', rows) if (j['stage'], j['task']) == ('again', 'P')]
    return [dict(job_key=f"moved:{j['unit']}:{k}", unit=j['unit'], row=j['row'], chunk=j['chunk'], window=list(w))
            for j in tenth for k, w in enumerate(windows(*j['chunk'], len(d132._frames(rows[j['row']]))))]


def local_read(paths: Paths, reader: str, model: str) -> dict:
    """Private rows may be read here: the client is the local gateway's, and no cloud client can exist meanwhile."""
    d132.check_model(reader, model)
    _decision(paths.mv127, 1)  # MV-127's round 1 requests have ended, a repair included
    lease = d114._active_lease_id()
    if not lease:
        raise SystemExit('refused: an active gq lease is needed')
    rows, arms = d132.load_rows(paths.mv127 / 'round-1.jsonl'), d132.build_arms()
    journal = paths.out / 'run' / f'local-{reader}.jsonl'
    begun = d132.load_journal(journal)[1]
    if begun and begun[-1]['model'] != model:
        raise SystemExit(f"refused: this reading was begun on {begun[-1]['model']} and stays on that card")
    with local_only():
        client = d114.LocalClient()
        client.probe_model(model)
        _cut_tail(journal)
        done = d132.load_journal(journal)[0]
        d114._append_jsonl(journal, dict(event='header', reader=reader, model=model, lease_id=lease, started_at=d114._utc_now()))
        for job in local_jobs(rows):
            if job['job_key'] in done:
                continue
            log = dict(requests=0, seconds=0.0, error=None, finish_reason=None, cut=False)

            def request(chunk):
                return d132._request(client, reader, model, d132.role_prompt('P', rows[job['row']], chunk, arms),
                                     lambda t, k: v3.parse_roles(t, k, d132.ROLES), chunk[1] - chunk[0], 2.0, log)
            labels, status = d132._ask(request, tuple(job['window']))
            done[job['job_key']] = record = {**job, 'event': 'job', 'status': status, 'labels': labels, **log, 'model': model}
            d114._append_jsonl(journal, record)
    return dict(reader=reader, model=model, lease_id=lease, requests=len(local_jobs(rows)),
                status=dict(Counter(r['status'] for r in done.values())))


def local_shares(its: list[tuple]) -> dict:
    """Of (source, equal with moved limits, equal with the same limits), None where an answer is missing. As D-143 rules for
    MV-127: no share unless at least 95 % of the sentences have every answer."""
    full = [x for x in its if x[1] is not None]
    enough = bool(full) and 100 * len(full) >= 95 * len(its)
    return dict(asked=len(its), sentences=len(full), limits_moved=sum(x[1] for x in full) / len(full) if enough else None,
                same_limits=sum(x[2] for x in full) / len(full) if enough else None)


def score_local(paths: Paths) -> dict:
    """Share of equal roles, first reading against moved limits and against the same limits, on the same sentences."""
    rows = d132.load_rows(paths.mv127 / 'round-1.jsonl')
    jobs, readers = local_jobs(rows), {}
    for who in d132.READERS:
        done = d132.load_journal(paths.out / 'run' / f'local-{who}.jsonl')[0]
        if any(j['job_key'] not in done for j in jobs):
            raise SystemExit(f'refused: the local reading of {who} is not finished')
        first, again = d132.load_answers(paths.mv127, ('round1',), who, rows)
        its = []
        for j in jobs:
            start, end = j['chunk']
            for i, moved in zip(range(*j['window']), done[j['job_key']]['labels']):
                if start <= i < end:
                    a, b = first[j['unit']]['P'][i - start], again[j['unit']]['P'][i - start]
                    full = a >= 0 and b >= 0 and moved is not None
                    its.append((rows[j['row']]['source'], a == moved if full else None, a == b if full else None))
        readers[who] = local_shares(its) | dict(
            by_source={s: local_shares([x for x in its if x[0] == s]) for s in sorted({x[0] for x in its})})
    result = dict(row='MV-132', basis='Two local models, the present wording; reported beside, it changes nothing in MV-127.',
                  readers=readers)
    d132.put(paths.out / 'local.json', d132._json_bytes(result))
    return result


# --- Step 1: the freeze ----------------------------------------------------------------------------------------------

def repeat_power() -> dict:
    """How often a judge with a given true share of equal votes passes the repeat check, if sentences are independent."""
    needed = math.ceil(BARS['repeat_share_least'] * REPEAT - 1e-9)
    return dict(sentences=REPEAT, needed=needed, passes_if_true_share_is={
        f'{p:.2f}': round(sum(math.comb(REPEAT, k) * p ** k * (1 - p) ** (REPEAT - k) for k in range(needed, REPEAT + 1)), 3)
        for p in (0.75, 0.80, 0.84, 0.88, 0.92, 0.95)})


def _budget(plan: dict, gate: Gate, arms: dict) -> dict:
    """What every phase costs each judge, with no cache discount, and its stop. Use two's wording and an amended one are
    taken as M, the longest."""
    def priced(jobs):
        n = sum(len(judge_prompt(j['wording'], gate.views[j['place'][0], j['place'][1]], j['place'][2], arms, j['two'])
                    .encode('utf-8')) for j in jobs)
        return {j: dict(requests=len(jobs), prompt_bytes=n, estimate_usd=round(e := estimated_usd(j, n, len(jobs)), 4),
                        cap_usd=round(CAP_TIMES * e, 4)) for j in JUDGES}
    first = plan['order'][:ONE]
    out = dict(admission=priced([j for its in admission_jobs(plan).values() for j in its]),
               use_one=priced([j for w in WORDINGS for j in _jobs('one', first, w, range(READS))]),
               use_two=priced(_jobs('two', plan['order'][:2 * PAIRS], 'M', range(READS), True)))
    total = {j: round(sum(x[j]['estimate_usd'] for x in out.values()), 2) for j in JUDGES}
    return out | dict(
        use_one_c2=priced(_jobs('one', first, 'M', range(READS))), row_estimate_usd=round(sum(total.values()), 2),
        estimate_usd_by_judge=total, row_stop_usd=ROW_USD, stop_times_the_estimate=CAP_TIMES, spent_before_usd=PRIOR_USD,
        tokens_per_byte=EST_TOKENS_PER_BYTE, reply_tokens=EST_REPLY_TOKENS, basis=ESTIMATE_BASIS,
        rule='Every admitted judge reads all sentences and pairs; none is cut for money. cap_usd is a stop against a loop or a '
             'retry storm, for each judge and phase, and row_stop_usd for the row. A run that hits one says "runaway stop" and '
             'ends as a stopped run, not as a judge that failed. use_one_c2 is spent, and added to the stop of use one, only if '
             'MV-127 ends with C2; it is not in row_estimate_usd. The ledger settles at the reported tokens, cached ones at the '
             'cache price.')


_CODE = ('d138_outside_judges', 'd117_ood02_deepseek_tiebreaker', 'd119_ood05_public_topup_self_consistency', 'trial_provider')


def _build(paths: Paths) -> tuple[bytes, bytes]:
    """(plan, record), both a pure function of the frozen inputs and this code."""
    d132.verify_freeze(paths.mv127, paths.d132_record, paths.public)
    raw = (paths.mv127 / 'round-1.jsonl').read_bytes()
    if d132._sha(raw) != d132._load(paths.d132_record)['sha256']['round-1.jsonl']:
        raise SystemExit("refused: round 1 is not MV-127's sample")
    rows = d132.load_rows(paths.mv127 / 'round-1.jsonl')
    kept, private = public_rows(rows, Public(paths.public))
    counts = {s: [x['sections'], x['sentences'], x['documents']] for s, x in d132._count(rows).items()}
    if counts != EXPECTED or sum(x[0] for x in counts.values()) != len(rows):
        raise SystemExit(f'refused: round 1 holds {counts}')
    last = {r['id']: r['usd'] for r in d132.load_rows(paths.ood05_ledger)}
    if abs(ood05.PRIOR_PROJECT_SPEND_USD + sum(last.values()) - PRIOR_USD) > 5e-5:
        raise SystemExit("refused: OOD-05's ledger does not add up to the spent money")
    arms = d132.build_arms()
    plan, gate = make_plan(paths), build_gate(paths, arms)
    whole = private_sections(paths, list(itertools.chain(*private_rows(paths).values())))
    for jobs in admission_jobs(plan).values():
        for j in jobs:
            gate.check(judge_prompt(j['wording'], gate.views[j['place'][0], j['place'][1]], j['place'][2], arms))
    for w, two in itertools.product(arms, (False, True)):  # every public sentence passes the gate, nothing is sent
        for doc, section, i in plan['order']:
            gate.check(judge_prompt(w, gate.views[doc, section], i, arms, two))
    plan_bytes = d132._json_bytes(plan)
    files = [REPO / 'experiments' / f'{n}.py' for n in _CODE]
    record = {
        'status': 'frozen', 'row': 'MV-132', 'decision': 'D-138, D-139, D-145, D-146', 'gate': 'd138_outside_judges', 'provisional': True,
        'not_a_gate_pass': True, 'basis': BASIS, 'limits': list(LIMITS), 'requests_sent': 0, 'gpu_used': False,
        'cloud_spend_usd': 0.0, 'step2_run': False,
        'judges': {j: {k: v for k, v in x.items() if k != 'key'} for j, x in JUDGES.items()}, 'looked_up': LOOKED_UP,
        'reads': READS, 'max_reply_tokens': MAX_TOKENS, 'attempts_a_read': dict(trial=1, other=ATTEMPTS),
        'label': 'two equal reads of three; three different ones are unclear; fewer than two equal of two are no answer',
        'bars': BARS, 'admission_wording': 'C', 'repeat_check': repeat_power(),
        'rule_check': dict(sentences=len(d132.RULE_CHECK), needed=math.ceil(BARS['rule_share_least'] * len(d132.RULE_CHECK))),
        'ends': list(ENDS), 'seeds': SEED, 'bootstrap_draws': DRAWS,
        'uses': dict(one_sentences_most=ONE, one_sentences_least=MIN_ONE, one_wordings=[*WORDINGS, 'C2 if MV-127 ends with it'],
                     two_pairs_most=PAIRS, two_pairs_least=MIN_PAIRS,
                     one_roles_least_percent=MIN_ROLES, one_figure_needs=(
                         f'A figure is given only if every rater in it has a role, under each wording it compares, for at least '
                         f'{MIN_ROLES} % of the sentences that every judge has read (unclear is none), and at least {MIN_ONE} '
                         'sentences have one from all of its raters. Otherwise it is not measured: the counts and no figure.'),
                     unread=('No command prints or stores a count of labels, an agreement or another figure of use one or use two '
                             "before MV-127's wording is final, round 2 included; score-uses refuses until then. The commands "
                             'that read show requests, errors, tokens and USD.')),
        'private_text_guard': dict(
            words_in_a_row=6, private_rows={n: len(x) for n, x in private_rows(paths).items()},
            sha256={n: d132._sha((paths.mv127 / n).read_bytes()) for n in GUARD_FILES},
            documents=len({s['doc'] for s in whole}), sections=len(whole) - len({s['doc'] for s in whole}),
            pinned_by={'experiments/preregistration/moves_zones_2.json': d132._sha(mz.record_path(None, mz.GATE_2).read_bytes())}),
        'limits_left_by_d145': list(LEFT_BY_D145), 'binds': {k: list(v) for k, v in BINDS.items()},
        'sample': dict(round_1_sha256=d132._sha(raw), rows_sentences_documents=counts, public_rows=len(kept),
                       public_sentences=len(plan['order']), refused_private_rows=private, plan_sha256=d132._sha(plan_bytes),
                       ood01_sha256={n: d132._sha((paths.ood01 / n).read_bytes()) for n in (
                           'manifest.json', 'sections.jsonl', 'eval_plan.json')}),
        'local_beside': dict(chunks=len({j['unit'] for j in local_jobs(rows)}), requests_a_reader=len(local_jobs(rows)),
                             wording='P', limits_moved_by=d132.CHUNK // 2),
        'instruction_sha256': {f'{w}{" two" if two else ""}': d132._sha(head_of(w, arms, two).encode())
                               for w in arms for two in (False, True)},
        'budget': _budget(plan, gate, arms), 'step2_commands': step2_commands(),
        'mv127_record_sha256': d132._sha(paths.d132_record.read_bytes()),
        'code_sha256': d132.code_hashes() | {str(p.relative_to(REPO)): d132._sha(p.read_bytes()) for p in files}}
    return plan_bytes, d132._json_bytes(record)


def freeze(paths: Paths) -> dict:
    if (paths.out / 'run').exists():
        raise SystemExit('refused: a run exists; the freeze comes before it')
    plan, record = _build(paths)
    d132.put(paths.out / 'plan.json', plan)
    paths.record.parent.mkdir(parents=True, exist_ok=True)
    paths.record.write_bytes(record)
    held = json.loads(record)
    return dict(record_sha256=d132._sha(record), sample=held['sample'], repeat_check=held['repeat_check'], budget=held['budget'])


def verify_freeze(paths: Paths) -> dict:
    """Build everything again; refuse on any difference."""
    plan, record = _build(paths)
    for path, data in ((paths.out / 'plan.json', plan), (paths.record, record)):
        if not path.is_file() or path.read_bytes() != data:
            raise SystemExit(f'refused: {path.name} is missing or differs from this code and its inputs')
    return dict(ok=True, plan_sha256=d132._sha(plan), record_sha256=d132._sha(record))


# --- the commands ----------------------------------------------------------------------------------------------------

def step2_commands() -> list[dict]:
    """Every command of Step 2 in order, with the condition that must hold first and how to check it."""
    gq, run = '/work/gpuqueue/bin/gq run', '/work/embed-write/.venv/bin/python -m experiments.d138_outside_judges'
    real = Paths()

    def env(n):
        return f'PYTHONPATH=. OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} MKL_NUM_THREADS={n}'

    def cpu(minutes, args, n=1):
        return f'{gq} -c cpu:{n} -e {minutes}m -n "embed-write MV-132 {args.split()[0]}" -- env {env(n)} {run} {args}'
    merged = ('the D-034 audit of this freeze is posted and the pull request is merged',
              'gh pr view <the pull request of lane A593> --json state,comments')
    admitted = ('the admission is closed with at least one judge; MV-127 need not have ended',
                f'ls {real.out}/admission.json; the command refuses without it')
    scored = ("MV-127's round 1 has its final score (after a repair, if it needs one), and the planner has stated D-143's count of "
              'repeated answers for it; if the round is ruled not measured, add --ruling round-1-not-measured to the first command',
              f'ls {real.mv127}/results-round-1.json {real.mv127}/invalid-round-1*.json; the command refuses without them. Only one '
              'command holds the lock: end use-one first or stop it, and run it again afterwards')
    final = ("MV-127's wording is final, round 2 included, and both uses have ended. A judge that stopped for good is named first "
             'with --lost <judge> on use-one or use-two, or what is open is given up with --close. Where the planner rules on a '
             f"round (D-141 item 3, D-143 item 2), add --ruling with one of {', '.join(RULINGS)}",
             'the command refuses, and names the round or the judge that is open')
    ended = ("MV-127's round 1 requests have ended, a repair included",
             f'ls {real.mv127}/results-round-1.json {real.mv127}/invalid-round-1*.json; the command refuses without them')
    its = [('2a', *merged, cpu(240, 'admission --allow-cloud')),
           ('2a', 'admission has ended for every judge; if a provider will not answer again, add --close',
            'the command refuses and names the judge that is open', cpu(3, 'score-admission')),
           ('2b', *admitted, cpu(660, 'use-one --allow-cloud')),
           ('2b', *scored, cpu(120, 'use-two --allow-cloud')),
           ('2b', 'only if MV-127 has ended with C2: the same command reads C2 on the same sentences',
            f'ls {real.mv127}/results-round-2.json', cpu(240, 'use-one --allow-cloud')),
           ('2b', *final, cpu(5, 'score-uses', 2))]
    unload = d132.step2_commands()
    for who, model in LOCAL_CLAIMS.items():
        its.append(('beside', *ended, f'{gq} -c llm={model} -e 10m -n "embed-write MV-132 local {who}" -- bash -c '
                                      f'\'{env(1)} {run} local --reader {who} --model "$GQ_MODEL"\''))
        its.append(('beside', f'the local reading of {who} has ended, also after a failure (D-089)',
                    '/work/gpuqueue/bin/gq status', unload[f'unload_{who}'].replace(
                        'd132_definition_round', 'd138_outside_judges').replace('MV-127', 'MV-132')))
    its.append(('beside', 'both local readings have ended', 'the command refuses and names the reader that is open',
                cpu(2, 'score-local')))
    return [dict(step=s, condition=c, check=k, command=x) for s, c, k, x in its]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'admission', 'score-admission', 'use-one', 'use-two', 'score-uses', 'local',
                 'score-local', 'used-model'):
        p = sub.add_parser(name)
        if name in ('admission', 'use-one', 'use-two'):
            p.add_argument('--allow-cloud', action='store_true')
        if name in ('score-admission', 'score-uses'):
            p.add_argument('--close', action='store_true')
        if name in ('use-one', 'use-two'):
            p.add_argument('--lost', choices=list(JUDGES))
        if name in ('use-two', 'score-uses'):
            p.add_argument('--ruling', choices=RULINGS if name == 'score-uses' else RULINGS[:1])
        if name in ('local', 'used-model'):
            p.add_argument('--reader', choices=list(d132.READERS), required=True)
        if name == 'local':
            p.add_argument('--model', required=True)
    a, paths = ap.parse_args(argv), PATHS
    if a.command == 'used-model':
        begun = d132.load_journal(paths.out / 'run' / f'local-{a.reader}.jsonl')[1]
        print(begun[-1]['model'] if begun else LOCAL_CLAIMS[a.reader])  # no line yet: what the command claims
        return 0
    if a.command == 'freeze':
        got = freeze(paths)
    elif a.command == 'verify-freeze':
        got = verify_freeze(paths)
    elif a.command == 'admission':
        got = admission(paths, allow_cloud=a.allow_cloud)
    elif a.command == 'score-admission':
        verify_freeze(paths)
        got = score_admission(paths, close=a.close)
    elif a.command == 'use-one':
        got = use_one(paths, allow_cloud=a.allow_cloud, lost=a.lost)
    elif a.command == 'use-two':
        got = use_two(paths, allow_cloud=a.allow_cloud, lost=a.lost, ruling=a.ruling)
    elif a.command == 'score-uses':
        got = score_uses(paths, close=a.close, ruling=a.ruling)
    else:
        verify_freeze(paths)
        got = local_read(paths, a.reader, a.model) if a.command == 'local' else score_local(paths)
    print(json.dumps(got, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
