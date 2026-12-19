"""MV-133 (D-147): Claude as an outside judge beside MV-132. Sonnet 5.5 reads what MV-132's judges read; Haiku 5.5 goes
through the admission only.

Caller: its own command line (unwired in product code by design, D-138 item 2)::

    python -m experiments.d147_claude_judge freeze | verify-freeze              (Step 1, no request)
    python -m experiments.d147_claude_judge admission --allow-cloud             (Step 2, after audit and merge)
    python -m experiments.d147_claude_judge score-admission [--close sonnet] [--close haiku]
    python -m experiments.d147_claude_judge use-one --allow-cloud               (once the admission is closed)
    python -m experiments.d147_claude_judge use-two --allow-cloud               (once MV-127's round 1 has its score)
    python -m experiments.d147_claude_judge score-uses [--close] [--without-mv132]   (once MV-127's wording is final)

Guard, prompts, samples, votes, checks and figures are MV-132's own, imported from ``d138_outside_judges`` and not changed.
New here: the client for one provider, the ledger of the key, and what is shown and reported. After MV-132's first trial D-149
says what counts as thinking and how long a reply may be. Private text never leaves
(I9): MV-132's ``Gate`` looks at every finished prompt before money is reserved. LLM-built and provisional.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass, replace
import fcntl
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

from experiments import d114_atomic_scheme as d114
from experiments import d132_definition_round as d132
from experiments import d138_outside_judges as oj
from experiments import trial_provider as tp
from service.network_guard import NetworkPolicy, check_url

ROW = 'MV-133'


@dataclass(frozen=True)
class Paths(oj.Paths):
    out: Path = d132.MOVES / 'mv133-r313'
    record: Path = oj.REPO / 'experiments' / 'preregistration' / 'd147_claude_judge.json'
    ledger: Path = Path('/work/embed-write/output/claude-judge/ledger.jsonl')  # one for the key, whatever row spends
    mv132: oj.Paths = oj.Paths()


PATHS = Paths()

# --- the two models, from the provider's own pages --------------------------------------------------------------------

LOOKED_UP = '2026-12-19'
HOST, URL, VERSION = 'api.anthropic.com', 'https://api.anthropic.com/v1/messages', '2026-10-21'
KEY_NAME = 'CLAUDE_JUDGE_API_KEY'
ALLOWED = ('claude-sonnet-5-5', 'claude-haiku-5-5')  # D-147 limit 2; looked at again where the request is sent
# usd: for a million tokens; write and hit: the five-minute cache.
JUDGES = {
    'sonnet': dict(
        model='claude-sonnet-5-5', thinking={'type': 'between_tools'},
        usd=dict(input=2.00, write=2.50, hit=0.10, output=10.00),
        says='"disabled" returns a 400 on this model. "between_tools" is its documented way to turn thinking off, at effort high or '
             'below; with no tools in the request there is nothing between them. Effort is not sent: the default is high.',
        open=['whether a reply holds no thinking with the field set', 'the model name that the reply gives',
              'tokens a byte', 'whether an equal prompt is read from the cache']),
    'haiku': dict(
        model='claude-haiku-5-5', thinking={'type': 'disabled'},
        usd=dict(input=0.10, write=0.125, hit=0.01, output=0.50),
        says='"disabled" is accepted at effort high or below. Effort is not sent: the default is medium. The price is that of '
             'prompts up to 100,000 tokens; the freeze checks that every prompt is shorter.',
        open=['whether a reply holds no thinking with the field set', 'the model name that the reply gives',
              'tokens a byte', 'whether an equal prompt is read from the cache'])}
SETTINGS = (
    'Temperature: both models accept only the default, 1; any other value returns a 400, and with this API version the field '
    'itself does. So it is not sent, and both answer at the documented default, not near 0.',
    'At most 1024 tokens for a reply (D-149), where MV-132\'s first module has 128; the parser is the same, so a reply without a '
    'plain label is still no answer. Replies longer than 128 tokens are counted. No system prompt, no tools, one message.',
    'Thinking (D-149): a thinking block with text in it, also a redacted one, a thinking tag in the reply, or more than 4 thinking '
    'tokens. An empty block is none. The provider leaves the text out of such blocks by default, so the count decides; it is '
    'stored for every reply that has one.',
    'Cache: the request asks for the five-minute cache of the whole prompt. The text stays the same, and the provider documents '
    'that the cache has no effect on the answer. Equal reads follow each other, so two of three can be read from it.',
    'No fallback to another model after a refusal: only two ids are allowed. A refused read has no answer and is not sent again.',
    'Plain http like MV-132, not the provider\'s package: that package looks for a key in the environment by itself, and it '
    'repeats requests that the ledger would not see.')
SOURCES = tuple('https://platform.claude.com/docs/en/' + x for x in (
    'about-claude/pricing', 'models/overview', 'build-with-claude/thinking-troubleshooting', 'models/sonnet-5-5/migration-guide',
    'models/haiku-5-5/migration-guide', 'build-with-claude/prompt-caching', 'build-with-claude/refusals-and-fallback',
    'build-with-claude/handling-stop-reasons', 'build-with-claude/thinking-steering-and-cost', 'api/errors', 'api/rate-limits'))

REPLY_LIMIT, FIRST_LIMIT, THINKING_MOST = 1024, oj.MAX_TOKENS, 4  # tokens (D-149)
KEY_USD, CAP_TIMES, BLOCKED_USD = 100.00, 3.0, 70.00
KEY_STOP = 'the 100 USD of the key'
EST_TOKENS_PER_BYTE = 0.40
ESTIMATE_BASIS = ('The provider says that 1 million tokens are about 2.5 million characters on the present tokenizer: 0.40 tokens a '
                  'character, taken for a byte. MV-132 took 0.25 for its judges. The trial measures the real figure.')
LONGEST_BYTES = 99_000  # a token is at least a byte, so no prompt reaches Haiku's higher price
WAIT_ALL, BROKEN = 3600.0, 5  # seconds that one request waits on http 429 or 529; tries of one that breaks in another way
PHASES = dict(admission=('sonnet', 'haiku'), one=('sonnet',), two=('sonnet',))
TECHNICAL = 'trial failed, technical'
# Every way in which a reply is no answer: (whose fault it is, why). Http errors that are no stop count as ours.
ERRORS = {
    'cut': ('ours', 'the reply limit is ours'),
    'other stop': ('ours', 'nothing in the request asks for a stop sequence, a tool or a pause, and the freeze checks the length'),
    'unreadable': ('ours', 'no reply in the documented form came back'),
    'thinking': ('ours', 'the setting that turns thinking off did not work'),
    'http': ('ours', 'the provider calls the request bad'),
    'empty': ('the model', 'it ended its turn without a word; the provider documents that this happens'),
    'refusal': ('the model', 'it or its safety check declined; no setting of ours changes that'),
    'no plain label': ('the model', 'a whole reply came back and the parser finds no label; stored without an error')}
COUNTS = ('input_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens', 'output_tokens')

BASIS = ('Two Claude models on public and synthetic text; LLM-built and provisional. It decides nothing about the wording: MV-127 '
         'has its own rule.')
INDEPENDENCE = ('Claude Opus wrote the wording advice (D-133) and Claude lanes wrote the candidate wordings. So Sonnet is not '
                'independent on which wording is better.')
LIMITS = (
    INDEPENDENCE,
    'Sonnet stands beside MV-132\'s panel and does not count into it.',
    'A model that agrees with other models is not thereby right, and they may share errors.',
    'Nothing is said about private text.',
    'Repeating measures steadiness, not correctness. Both models answer at temperature 1.',
    'No expert judgment is replaced.')
ENDS = dict(failed='Sonnet failed the admission', lost='Sonnet was lost in the admission',
            whole='Sonnet is reported beside the others', part='Sonnet is reported on the part it has read',
            none='Sonnet was admitted, and neither use has a figure')
SEALED = ('Before MV-127\'s wording is final, round 2 included, no command prints or stores a label, a count of labels or an '
          'agreement outside the journals. score-admission says only which check was passed; its figures come with score-uses. '
          'score-uses refuses before it opens a journal. The reading commands show requests, errors, tokens and USD.')
BINDS = (
    'Merge the audited head only, and run every command from one worktree whose base passes verify-freeze.',
    'Nobody opens a file under run/ before MV-127\'s wording is final, and no one who writes or audits a wording ever does.',
    f'If score-admission ends with "{TECHNICAL}", nothing is closed and nothing is asked anew: the planner decides. One repair at '
    'most, by a module of its own, or that model is given up with --close.',
    'After the admission, report the replies longer than 128 tokens, the tokens a byte and the tokens read from the cache. If '
    'nothing was read from the cache, the two uses cost up to a '
    'quarter more than the estimate: tell the planner before use-one.',
    'No score command runs beside a reading command. End a run with SIGTERM; the same command resumes.',
    'Give a ruling of the planner on round 1 of MV-127 to use-two here as it was given to MV-132.',
    'Sonnet reads P, M and C. If MV-127 ends with C2, Sonnet has no figure for it; that would need a ruling and money.',
    'MV-132 has two modules (D-149). Its result is the one in its folder second/ once that module is frozen. score-uses waits for '
    'it. --without-mv132 only if the planner says so: the result is written once.',
    'Every later row that uses this key spends through KeyLedger and this one file.')


# --- the key and its ledger --------------------------------------------------------------------------------------------

def load_key(env_file: Path) -> str:
    """From the file only. MV-132's loader looks into the environment first, which D-147 does not allow."""
    for line in Path(env_file).read_text(encoding='utf-8').splitlines() if Path(env_file).is_file() else []:
        name, _, value = line.strip().removeprefix('export ').partition('=')
        if name.strip() == KEY_NAME:
            value = value.strip()
            value = value[1:-1] if len(value) > 1 and value[0] == value[-1] and value[0] in '"\'' else value
            if value and value.isascii() and value.isprintable() and ' ' not in value:
                return value
            break
    raise SystemExit(f'refused: {KEY_NAME} is missing or malformed in {env_file}')


class KeyLedger:
    """What the key has spent, by row, phase and model, in one file for all rows. Every request is reserved at its worst case
    before it is sent and settled at the reported tokens; a reservation without a settlement counts in full. A file lock and
    a fresh look at the file stand around each step, so that several threads, commands or rows may spend at once.
    ``caps``: USD for (phase, model) of this row; a phase without one cannot spend."""

    def __init__(self, path: Path, row: str, caps: dict):
        self.path, self.row, self.caps, self.seen = Path(path), row, caps, 0
        self.amounts, self.keys, self.spending, self.counts = {}, {}, defaultdict(float), defaultdict(Counter)
        with self._locked():
            pass

    @property
    def spent(self) -> float:
        return sum(self.spending.values())

    @contextlib.contextmanager
    def _locked(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.path.with_suffix('.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            oj._cut_tail(self.path)  # with the lock held, half a line is what a kill has left
            self._catch_up()
            yield

    def _catch_up(self) -> None:
        data, size = b'', self.path.stat().st_size if self.path.is_file() else 0
        if size < self.seen:
            raise SystemExit('refused: the ledger of the key is shorter than before')
        if size > self.seen:
            with self.path.open('rb') as f:
                f.seek(self.seen)
                data = f.read()
        for line in data.splitlines():
            try:
                r = json.loads(line)
                event, rid, usd, key = r['event'], r['id'], r['usd'], (r['row'], r['phase'], r['model'])
                known = rid in self.amounts
                good = (event == ('settle' if known else 'reserve') and self.keys.setdefault(rid, key) == key
                        and isinstance(usd, (int, float)) and 0 <= usd < math.inf)
            except (ValueError, KeyError, TypeError):
                good = False
            if not good:
                raise SystemExit('refused: the ledger of the key is damaged')
            self.spending[key] += usd - self.amounts.get(rid, 0.0)
            self.amounts[rid] = usd
            self.counts[key].update({k: r.get(k, 0) for k in COUNTS} | {
                'requests': not known, **{f'http_{x}': r.get('http') == x for x in (429, 529)},
                'longer_than_128': r.get('output_tokens', 0) > FIRST_LIMIT, 'with_thinking_tokens': r.get('thinking_tokens', 0) > 0})
        self.seen += len(data)

    def _write(self, event: str, rid: int, usd: float, key: tuple, **counts) -> None:
        d114._append_jsonl(self.path, dict(event=event, id=rid, usd=usd, **dict(zip(('row', 'phase', 'model'), key)), **counts))
        self._catch_up()

    def reserve(self, usd: float, phase: str, model: str) -> int:
        with self._locked():
            key, cap = (self.row, phase, model), self.caps[phase, model]
            if self.spent + usd > KEY_USD + 1e-9:
                raise oj.Stopped(KEY_STOP)
            if self.spending[key] + usd > cap:
                raise oj.OutOfMoney(f'{phase} {model}', self.spending[key] + usd, cap)
            rid = max(self.amounts, default=0) + 1
            self._write('reserve', rid, usd, key)
            return rid

    def settle(self, rid: int, usd: float, **counts) -> None:
        with self._locked():
            reserved = self.amounts[rid]
            self._write('settle', rid, usd, self.keys[rid], **counts)
            if usd > reserved:
                raise oj.OutOfMoney('billed above the reservation', usd, reserved)


def worst_usd(judge: str, prompt_bytes: int) -> float:
    """A token a byte, all of it written to the cache, and the longest reply. 256: what the provider adds around a message."""
    usd = JUDGES[judge]['usd']
    return ((prompt_bytes + 256) * usd['write'] + REPLY_LIMIT * usd['output']) / 1e6


def estimated_usd(judge: str, prompt_bytes: float, requests: int, price: str = 'input') -> float:
    usd = JUDGES[judge]['usd']
    return (prompt_bytes * EST_TOKENS_PER_BYTE * usd[price] + requests * oj.EST_REPLY_TOKENS * usd['output']) / 1e6


def money(paths: Paths) -> dict:
    """This row's spending as the ledger has it, and the total of the key."""
    ledger, tokens = KeyLedger(paths.ledger, ROW, {}), {}
    for j, x in JUDGES.items():
        its = [k for k in ledger.spending if k[0] == ROW and k[2] == x['model']]
        tokens[j] = dict(sum((ledger.counts[k] for k in its), Counter()), usd=round(sum(ledger.spending[k] for k in its), 6))
    by_phase = {p: round(sum(v for k, v in ledger.spending.items() if k[:2] == (ROW, p)), 6) for p in PHASES}
    return dict(money=dict(spent_usd=round(sum(by_phase.values()), 6), by_phase=by_phase, key_spent_usd=round(ledger.spent, 6),
                           key_stop_usd=KEY_USD), tokens=tokens)


# --- the one place that sends ----------------------------------------------------------------------------------------

def _reason(exc: urllib.error.HTTPError) -> str | None:
    """'spend limit' if the account's own limit is reached: waiting does not help there."""
    try:
        error = json.loads(exc.read())['error']
        if (error.get('details') or {}).get('error_code') == 'enforced_spend_limit_reached' or str(error.get('message')).startswith(
                'You have reached your specified'):
            return 'spend limit'
    except Exception:  # no body, or another form
        pass
    return None


def technical(error: str | None) -> bool:
    """Whether a reply is no answer for a reason that lies with us and says nothing about the model."""
    return error is not None and ERRORS['http' if error.startswith('http') else error][0] == 'ours'


class Claude:
    """Sends one checked prompt to one of the two models, through the ledger. No redirects, no proxy, no other host."""

    def __init__(self, gate: oj.Gate, ledger: KeyLedger, paths: Paths, *, allow_cloud: bool):
        if oj._LOCAL_ONLY:
            raise oj.Refused('the local reading may not reach a cloud judge')
        if allow_cloud is not True:
            raise SystemExit('refused: this sends public text to a cloud judge; pass --allow-cloud')
        self.gate, self.ledger, self._key = gate, ledger, load_key(paths.env_file)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), tp._NoRedirect())
        self.dead = Counter()

    def ask(self, judge: str, phase: str, prompt: str) -> dict:
        """One read. ``text`` is None if the reply is cut, empty, refused or holds thinking, or if the provider calls the
        request bad. A provider that does not answer is waited for and then a stop, never an answer."""
        self.gate.check(prompt)
        model, size = JUDGES[judge]['model'], len(prompt.encode('utf-8'))
        if model not in ALLOWED:
            raise oj.Refused(f'this key asks {" and ".join(ALLOWED)} only')
        check_url(URL, NetworkPolicy.allow_remote([HOST]))
        body = json.dumps(dict(model=model, max_tokens=REPLY_LIMIT, thinking=JUDGES[judge]['thinking'],
                               cache_control={'type': 'ephemeral'}, messages=[dict(role='user', content=prompt)])).encode('utf-8')
        out = dict(text=None, error=None, final=False, prompt_bytes=size, finish_reason=None, category=None, model=None,
                   thinking_tokens=None)
        waited, broken = 0.0, 0
        for tries in itertools.count(1):
            request = urllib.request.Request(URL, data=body, headers={
                'Content-Type': 'application/json', 'X-Api-Key': self._key, 'Anthropic-Version': VERSION,
                'User-Agent': 'judge-client/1'})
            rid = self.ledger.reserve(worst_usd(judge, size), phase, model)
            asked = ''
            try:
                with self.opener.open(request, timeout=oj.TIMEOUT) as resp:
                    raw = resp.read()
                break
            except urllib.error.HTTPError as exc:
                code, what, reason, asked = exc.code, f'http {exc.code}', _reason(exc), (exc.headers or {}).get('Retry-After') or ''
                if 400 <= code < 500 or code == 529:  # turned away, not read: nothing is billed
                    self.ledger.settle(rid, 0.0, http=code)
                if reason or code in (401, 402, 403, 404):
                    raise oj.Stopped(f'provider: {what}' + (f', {reason}' if reason else '')) from None
                if code < 500 and code != 429:
                    self.dead[judge] += 1
                    if self.dead[judge] >= oj.DEAD_IN_A_ROW:
                        raise oj.Stopped(f'provider: {what}') from None
                    return out | dict(error=what, final=True)
                broken += code not in (429, 529)
            except Exception as exc:  # never shown: it may hold the request
                if oj._offline(exc):
                    self.ledger.settle(rid, 0.0)
                    raise oj.Stopped('provider: not reached') from None
                what = tp._transport_kind(exc)
                broken += 1
            pause = max(oj.WAIT_STEP * min(tries, 6), float(asked) if asked.isdecimal() else 0.0)
            waited += pause
            if broken >= BROKEN or waited > WAIT_ALL:
                raise oj.Stopped(f'provider: {what}')
            time.sleep(pause)
        self.dead[judge] = 0
        return out | self._read(judge, rid, raw)

    def _read(self, judge: str, rid: int, raw: bytes) -> dict:
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        data = data if isinstance(data, dict) else {}
        usage = data.get('usage') if isinstance(data.get('usage'), dict) else {}
        detail = usage.get('output_tokens_details')
        thought = tp._count(detail.get('thinking_tokens')) if isinstance(detail, dict) else None
        counts = {k: tp._count(usage.get(k)) for k in COUNTS}
        if counts['input_tokens'] is not None and counts['output_tokens'] is not None:  # else the reservation stays in full
            counts = {k: n or 0 for k, n in counts.items()}
            usd = sum(n * JUDGES[judge]['usd'][p] for n, p in zip(counts.values(), ('input', 'write', 'hit', 'output'))) / 1e6
            self.ledger.settle(rid, usd, **counts, **({} if thought is None else dict(thinking_tokens=thought)))
        stop, why, blocks = data.get('stop_reason'), data.get('stop_details'), data.get('content')
        whole = isinstance(blocks, list)
        blocks = [b for b in blocks if isinstance(b, dict)] if whole else []
        text = ''.join(b['text'] for b in blocks if b.get('type') == 'text' and isinstance(b.get('text'), str))
        thinks = (thought or 0) > THINKING_MOST or tp._THINK.search(text) or any(
            b.get('thinking') or b.get('data') for b in blocks if b.get('type') in ('thinking', 'redacted_thinking'))
        error = ('refusal' if stop == 'refusal' else 'unreadable' if not whole else 'cut' if stop == 'max_tokens' else
                 'other stop' if stop != 'end_turn' else 'thinking' if thinks else 'empty' if not text.strip() else None)
        category = str(why.get('category')) if error == 'refusal' and isinstance(why, dict) else None
        return dict(text=None if error else text, error=error, final=error == 'refusal', thinking_tokens=thought,
                    finish_reason=tp._safe_token(stop, self._key), category=tp._safe_token(category, self._key),
                    model=tp._safe_token(data.get('model'), self._key))


# --- the reading -----------------------------------------------------------------------------------------------------

class Reading(oj.Reading):
    """MV-132's journals and resuming; only what a run shows comes from this row's ledger."""

    def each(self, one) -> dict:
        for j in self.judges:
            self.stop(j, 'started')
        with ThreadPoolExecutor(len(self.judges)) as pool:
            list(pool.map(one, self.judges))
        return dict(phase=self.phase, stopped={j: w for j in self.judges if (w := oj._last_stop(self.paths, self.phase, j))},
                    errors={j: dict(Counter(r['error'] for r in self.done[j].values() if r['error'])) for j in self.judges},
                    **money(self.paths))


def _allowed(allow_cloud: bool) -> None:
    if allow_cloud is not True:
        raise SystemExit('refused: this sends public text to a cloud judge; pass --allow-cloud')


def _reading(paths: Paths, phase: str, arms: dict) -> Reading:
    judges, held = list(PHASES[phase]), d132._load(paths.record)['budget']
    load_key(paths.env_file)  # refused here, before anything is written
    gate = oj.build_gate(paths, arms)
    ledger = KeyLedger(paths.ledger, ROW, {(phase, JUDGES[j]['model']): held[phase][j]['cap_usd'] for j in judges})
    if any(oj._done(paths, p, j) for p, its in PHASES.items() for j in its) and not any(k[0] == ROW for k in ledger.spending):
        raise SystemExit('refused: there are answers, but the ledger of the key holds nothing of this row')
    return Reading(paths, phase, judges, Claude(gate, ledger, paths, allow_cloud=True), arms)


def admission(paths: Paths, *, allow_cloud: bool) -> dict:
    """Trial, rule check and repeat check for both models, in wording C. Resumable until ``score-admission`` has closed it."""
    _allowed(allow_cloud)
    verify_freeze(paths)
    if (paths.out / 'admission.json').exists():
        raise SystemExit('refused: the admission is closed')
    with oj._alone(paths):
        shown = oj.ask_three(_reading(paths, 'admission', d132.build_arms()), oj.admission_jobs(d132._load(paths.out / 'plan.json')))
    ours = _technical(paths)
    return shown | (dict(end=TECHNICAL, technical=ours) if ours else {})


def _technical(paths: Paths) -> dict[str, dict]:
    """The models whose trial misses its bar only because of faults of ours, each with those faults by kind: had these calls
    been answered, it would have held."""
    trial, out = oj.admission_jobs(d132._load(paths.out / 'plan.json'))['trial'], {}
    for j in JUDGES:
        done = oj._done(paths, 'admission', j)
        its = [done[k['job_key']] for k in trial if k['job_key'] in done]
        ours = Counter(r['error'] for r in its if r['label'] is None and technical(r['error']))
        parsed = sum(r['label'] is not None for r in its)
        if not oj._passed(dict(trial_parsed=parsed, trial_calls=len(its)))['trial'] and oj._passed(
                dict(trial_parsed=parsed + ours.total(), trial_calls=len(its)))['trial']:
            out[j] = dict(ours)
    return out


def _facts(paths: Paths) -> dict[str, dict]:
    jobs = oj.admission_jobs(d132._load(paths.out / 'plan.json'))
    return {j: oj.figures(oj._done(paths, 'admission', j), jobs) for j in JUDGES}


def outcome(facts: dict[str, dict], lost=()) -> dict:
    """admitted, failed or lost for each model, pure: all three checks must have a figure and hold, as in MV-132."""
    failed = {j: [oj.CHECK_NAMES[c] for c, ok in oj._passed(facts.get(j) or {}).items() if not ok] for j in JUDGES}
    return dict(judges={j: 'lost' if j in lost else 'failed' if failed[j] else 'admitted' for j in JUDGES},
                failed={j: f for j, f in failed.items() if f and j not in lost})


def score_admission(paths: Paths, *, close=()) -> dict:
    """Close the admission. It says which checks were passed and gives no figure (D-147 item 4). A trial that failed for
    technical reasons only is a state of its own: nothing is written, the planner decides (D-149). An open model is refused.
    ``--close`` gives up a model of either kind by name."""
    verify_freeze(paths)
    close, facts, ours = close or (), _facts(paths), _technical(paths)
    if set(ours) - set(close):
        return dict(row=ROW, end=TECHNICAL, technical=ours, written=False, **money(paths),
                    next='the planner decides: one repair by a module of its own, or --close gives the model up')
    stops = dict.fromkeys(ours, TECHNICAL)
    for j, f in facts.items():
        ended = next((s for s in oj.STAGES if not oj._passed(f)[s]), None)
        if ended and f[{'trial': 'trial_calls', 'rule': 'rule_share', 'repeat': 'repeat_share'}[ended]] is None:
            stops[j] = why = oj._last_stop(paths, 'admission', j) or 'not finished'
            if j not in close:
                raise SystemExit(f'refused: {j} is not finished ({why}); run admission again, or give it up with --close {j}')
    result = dict(row=ROW, basis=BASIS, independence=INDEPENDENCE, **outcome(facts, stops), stops=stops, technical=ours,
                  replies=_replies(paths, 'admission'), **money(paths))
    d132.put(paths.out / 'admission.json', d132._json_bytes(result))
    return result


def _replies(paths: Paths, phase: str) -> dict:
    """What came back beside the answers: model names, errors, refusals."""
    out = {}
    for j in PHASES[phase]:
        its = list(oj._done(paths, phase, j).values())
        out[j] = dict(reads=len(its), prompt_bytes=sum(r['prompt_bytes'] * r['attempts'] for r in its),
                      models=dict(Counter(str(r['model']) for r in its)),
                      errors_of_last_attempt=dict(Counter(r['error'] for r in its if r['error'])),
                      refusals=dict(Counter(str(r['category']) for r in its if r['error'] == 'refusal')),
                      asked_more_than_once=sum(r['attempts'] > 1 for r in its))
    return out


def _ready(paths: Paths, allow_cloud: bool) -> None:
    _allowed(allow_cloud)
    verify_freeze(paths)
    if _admission(paths)['judges']['sonnet'] != 'admitted':
        raise SystemExit('ended: Sonnet was not admitted; score-uses writes the result')
    if (paths.out / 'results.json').exists():
        raise SystemExit('refused: the row is scored')


def _admission(paths: Paths) -> dict:
    if not (paths.out / 'admission.json').is_file():
        raise SystemExit('refused: the admission is not closed')
    return d132._load(paths.out / 'admission.json')


def _read_use(paths: Paths, phase: str, blocks: list[list[dict]]) -> dict:
    reading, jobs = _reading(paths, phase, d132.build_arms()), list(itertools.chain(*blocks))
    return reading.each(lambda judge: reading.ask(judge, jobs))


def use_one(paths: Paths, *, allow_cloud: bool) -> dict:
    """MV-132's 200 sentences under P, M and C."""
    _ready(paths, allow_cloud)
    with oj._alone(paths):
        return _read_use(paths, 'one', oj._one_blocks(paths, oj.WORDINGS))


def _theirs(paths: Paths, name: str, judge: str | None = None) -> oj.Paths:
    """Where MV-132 holds a file: its second module (D-149, ``d149_judges_second_trial``) writes in the folder ``second`` of the
    first. A result counts from there as soon as that module is frozen, since it gives the row's one score over both; the
    pairs and the answers of a judge are taken from where they are. The only place that knows this."""
    second = replace(paths.mv132, out=paths.mv132.out / 'second')
    sign = oj._journal(second, 'one', judge) if judge else second.out / (name if name == 'use-two.json' else 'plan.json')
    return second if sign.is_file() else paths.mv132


def _mv132s_two(paths: Paths, two: dict) -> bool | None:
    """Whether MV-132 reads the same pairs in the same wording; None if it has not begun."""
    held = _theirs(paths, 'use-two.json').out / 'use-two.json'
    return d132._load(held) == json.loads(d132._json_bytes(two)) if held.is_file() else None


def use_two(paths: Paths, *, allow_cloud: bool, ruling: str | None = None) -> dict:
    """MV-132's pairs, built by its own function from the local readers' answers."""
    _ready(paths, allow_cloud)
    two = oj._two(paths, ruling)
    if _mv132s_two(paths, two) is False:
        status = d132._load(_theirs(paths, 'use-two.json').out / 'use-two.json')['status']
        raise SystemExit(f'refused: MV-132 reads other pairs (its status: {status}); give the ruling that it was given')
    with oj._alone(paths):
        d132.put(paths.out / 'use-two.json', d132._json_bytes(two))
        return _read_use(paths, 'two', oj._two_blocks(two))


# --- the figures -----------------------------------------------------------------------------------------------------

def _mv132(paths: Paths, without: bool) -> tuple[dict, dict]:
    """(its end as it stands in its own file, its result). An admission that kept nobody is an end too."""
    for name in ('results.json', 'admission.json'):
        path = _theirs(paths, name).out / name
        if path.is_file() and (name == 'results.json' or not d132._load(path)['judges']):
            held = d132._load(path)
            return dict(end=held['end'], judges=held['judges'], results_sha256=d132._sha(path.read_bytes())), held
    if not without:
        raise SystemExit('refused: MV-132 has no result yet; wait for its score-uses, or leave it out with --without-mv132')
    return dict(end='not scored; left out', judges=[], results_sha256=None), {}


def _score_one(paths: Paths, blocks: list, judges: list[str], chosen: str, source: dict, local: dict) -> dict:
    """Sonnet with each local reader and, one by one, with each judge of MV-132: a judge that read less cuts only its own pair,
    and no mean holds Sonnet and the panel together."""
    mine = oj._done(paths, 'one', 'sonnet')

    def score(**other):
        return oj.score_one(source, blocks, dict(sonnet=mine, **other), oj.WORDINGS, chosen, local)
    got = score()
    if 'pairs' not in got:
        return got
    del got['judges_with_each_other']
    got['sonnet_with_local_readers'] = got.pop('judges_with_local_readers')
    for j in judges:
        its = score(**{j: oj._done(_theirs(paths, 'run', j), 'one', j)})
        got['pairs'][f'sonnet+{j}'] = its['pairs'][f'sonnet+{j}'] if 'pairs' in its else its
    return got


def score_uses(paths: Paths, *, close: bool = False, ruling: str | None = None, without_mv132: bool = False) -> dict:
    """The row's result, refused until MV-127's wording is final. A use that is open is refused, unless ``--close`` gives it up:
    then the sentences read so far count, which are an even, smaller sample."""
    verify_freeze(paths)
    held, begun = _admission(paths), (paths.out / 'use-two.json').is_file()
    if begun and d132._load(paths.out / 'use-two.json')['status'] == 'round-1-not-measured':
        ruling = ruling or 'round-1-not-measured'
    end = oj.mv127_end(paths.mv127, ruling)  # before anything of the uses is looked at
    chosen = oj._known(end['chosen'], (*oj.WORDINGS, 'C2'))
    state, facts = held['judges']['sonnet'], _facts(paths)
    beside, theirs = _mv132(paths, without_mv132 or state != 'admitted')  # without Sonnet nothing is set beside it
    no = dict(measured=False, why='Sonnet was not admitted')
    one, two, how = no, no, state
    if state == 'admitted':
        blocks = oj._one_blocks(paths, oj.WORDINGS)
        pairs = oj._two(paths, ruling if ruling == 'round-1-not-measured' else None) if begun else None
        two_blocks = oj._two_blocks(pairs) if begun else []
        read = {p: oj._finished(b, {'sonnet': oj._done(paths, p, 'sonnet')}) for p, b in (('one', blocks), ('two', two_blocks))}
        still = [p for p, b in (('one', blocks), ('two', two_blocks)) if read[p] < len(b) or p == 'two' and not begun]
        if still and not close:
            raise SystemExit(f'refused: not finished: use {" and ".join(still)}. Run the same command again, or give it up with --close')
        source = oj.Public(paths.public).source
        one = _score_one(paths, blocks, beside['judges'], chosen, source,
                         oj.local_answers(paths, d132.load_rows(paths.mv127 / 'round-1.jsonl')))
        two = dict(measured=False, why='use two was never begun')
        if begun:
            two = oj.score_two(source, two_blocks, {'sonnet': oj._done(paths, 'two', 'sonnet')}, pairs['pairs'])
            same = _mv132s_two(paths, pairs)
            two = {('sonnet' if k == 'judges' else k): v['sonnet'] if k == 'judges' else v for k, v in two.items()} | dict(
                wording=pairs['wording'], same_pairs_as_mv132=same,
                mv132_judges=(theirs.get('use_two') or {}).get('judges') if same else None)
        one, two = (x | dict(stopped_by='given up' if p in still else None) for p, x in (('one', one), ('two', two)))
        how = 'none' if not (one['measured'] or two['measured']) else 'part' if still else 'whole'
    shown = money(paths)
    result = dict(row=ROW, basis=BASIS, independence=INDEPENDENCE, end=ENDS[how], mv127=end, mv132=beside,
                  admission={j: dict(state=held['judges'][j], figures=facts[j]) for j in JUDGES}, use_one=one, use_two=two,
                  replies={p: _replies(paths, p)['sonnet'] for p in ('one', 'two')},
                  money={k: shown['money'][k] for k in ('spent_usd', 'by_phase')}, tokens=shown['tokens'], limits=list(LIMITS))
    sha = d132.put(paths.out / 'results.json', d132._json_bytes(result))
    return dict(file='results.json', sha256=sha, end=result['end'], mv132=beside, independence=INDEPENDENCE,
                use_one={k: v for k, v in one.items() if k not in ('pairs', 'splits')}, use_two=two, **shown)


# --- Step 1: the freeze ----------------------------------------------------------------------------------------------

def joint_sha(prompts) -> str:
    """One digest for finished prompts in their order."""
    joint = hashlib.sha256()
    for p in prompts:
        joint.update(hashlib.sha256(p.encode('utf-8')).digest())
    return joint.hexdigest()


def _budget(prompts: dict[str, list[str]]) -> dict:
    """What every phase costs each model, with no cache, and its stop; beside it the same with and without hits of the cache."""
    out, cached, missed, held, largest, at_limit = {}, 0.0, 0.0, 0.0, 0.0, 0.0
    for phase, its in prompts.items():
        sizes = [len(p.encode('utf-8')) for p in its]
        if max(sizes) > LONGEST_BYTES:
            raise SystemExit(f'refused: the longest prompt has {max(sizes)} bytes')
        hits = sum(n for k, n in enumerate(sizes) if k and its[k] == its[k - 1])
        out[phase] = {}
        for j in PHASES[phase]:
            e = round(estimated_usd(j, sum(sizes), len(its)), 4)
            out[phase][j] = dict(requests=len(its), prompt_bytes=sum(sizes), longest_prompt_bytes=max(sizes), estimate_usd=e,
                                 cap_usd=round(CAP_TIMES * e, 4))
            worst = [worst_usd(j, n) for n in sizes]
            held, largest = held + sum(worst), max(largest, *worst)
            at_limit += len(its) * (REPLY_LIMIT - oj.EST_REPLY_TOKENS) * JUDGES[j]['usd']['output'] / 1e6
            missed += estimated_usd(j, sum(sizes), len(its), 'write')
            cached += estimated_usd(j, sum(sizes) - hits, len(its), 'write') + estimated_usd(j, hits, 0, 'hit')
    total = round(sum(x['estimate_usd'] for its in out.values() for x in its.values()), 2)
    if total > BLOCKED_USD:
        raise SystemExit(f'refused: the estimate is {total} USD, above {BLOCKED_USD}')
    return out | dict(
        row_estimate_usd=total, if_the_cache_works_usd=round(cached, 2), if_the_cache_never_hits_usd=round(missed, 2),
        every_reply_at_the_limit_adds_usd=round(at_limit, 2), largest_reservation_usd=round(largest, 4),
        all_reservations_usd=round(held, 2), key_stop_usd=KEY_USD, stop_times_the_estimate=CAP_TIMES, tokens_per_byte=EST_TOKENS_PER_BYTE,
        reply_tokens=oj.EST_REPLY_TOKENS, basis=ESTIMATE_BASIS,
        rule='key_stop_usd holds for every row that uses the key, counted in one ledger before each request. cap_usd is a stop '
             'against a runaway for each model and phase of this row. A request is reserved at one token a byte at the price of '
             'writing the cache, which no bill can pass, and settled at the reported tokens. Each model has one request '
             'open at a time, so never more than its largest reservation is held above what was spent: all_reservations_usd is never held at once, and no model '
             'is stopped for money in an ordinary run.')


def _build(paths: Paths) -> tuple[bytes, bytes]:
    """(plan, record), both a pure function of MV-132's freeze and this code. MV-132's own check runs first: it pins MV-127,
    the guard's files, the samples and every module that this one imports."""
    theirs = oj.verify_freeze(paths.mv132)
    plan_bytes = (paths.mv132.out / 'plan.json').read_bytes()
    plan, arms = json.loads(plan_bytes), d132.build_arms()
    gate = oj.build_gate(paths, arms)

    def finished(jobs):
        its = [oj.judge_prompt(j['wording'], gate.views[j['place'][0], j['place'][1]], j['place'][2], arms, j['two']) for j in jobs]
        for p in its:
            gate.check(p)
        return its
    prompts = dict(admission=finished(itertools.chain(*oj.admission_jobs(plan).values())),
                   one=finished(j for p in plan['order'][:oj.ONE] for w in oj.WORDINGS for j in oj._jobs('one', [p], w, range(oj.READS))),
                   # MV-127's answers pick the places; as in MV-132's budget, the first ones in M, the longest, stand for them
                   two=finished(oj._jobs('two', plan['order'][:2 * oj.PAIRS], 'M', range(oj.READS), True)))
    record = {
        'status': 'frozen', 'row': ROW, 'decision': 'D-147, D-149 (D-138, D-139, D-145, D-146)', 'gate': 'd147_claude_judge',
        'provisional': True, 'not_a_gate_pass': True, 'basis': BASIS, 'independence': INDEPENDENCE, 'limits': list(LIMITS),
        'requests_sent': 0, 'gpu_used': False, 'cloud_spend_usd': 0.0, 'step2_run': False,
        'judges': JUDGES, 'allowed_models': list(ALLOWED), 'settings': list(SETTINGS), 'url': URL, 'api_version': VERSION,
        'looked_up': LOOKED_UP, 'sources': list(SOURCES), 'phases': {p: list(x) for p, x in PHASES.items()},
        'reads': oj.READS, 'max_reply_tokens': REPLY_LIMIT, 'thinking_tokens_most': THINKING_MOST,
        'errors': {k: dict(fault=a, why=b) for k, (a, b) in ERRORS.items()}, 'technical_end': TECHNICAL,
        'changed_after': 'The reply limit and what counts as thinking were set by D-149 after the first trial of two judges of MV-132 '
                         'had failed, and before any request to Claude.',
        'attempts_a_read': dict(trial=1, other=oj.ATTEMPTS),
        'waits': dict(on_429_and_529_seconds_most=WAIT_ALL, tries_of_another_failure=BROKEN,
                      then='a stop; nothing is stored as an answer, and the same command resumes'),
        'bars': oj.BARS, 'admission_wording': 'C', 'seeds': oj.SEED, 'ends': ENDS, 'sealed': SEALED,
        'uses': dict(one_wordings=list(oj.WORDINGS), one_sentences=oj.ONE, two_pairs_most=oj.PAIRS, one_sentences_least=oj.MIN_ONE,
                     two_pairs_least=oj.MIN_PAIRS, one_roles_least_percent=oj.MIN_ROLES),
        'mv132': dict(theirs_unchanged=True, plan_sha256=theirs['plan_sha256'], record_sha256=theirs['record_sha256']),
        'prompts_sha256': {p: joint_sha(x) for p, x in prompts.items()}, 'budget': _budget(prompts),
        'binds': list(BINDS), 'step2_commands': step2_commands(),
        'code_sha256': {f'experiments/{Path(__file__).name}': d132._sha(Path(__file__).read_bytes())}}
    return plan_bytes, d132._json_bytes(record)


def freeze(paths: Paths) -> dict:
    if (paths.out / 'run').exists():
        raise SystemExit('refused: a run exists; the freeze comes before it')
    plan, record = _build(paths)
    d132.put(paths.out / 'plan.json', plan)
    paths.record.parent.mkdir(parents=True, exist_ok=True)
    paths.record.write_bytes(record)
    held = json.loads(record)
    return dict(record_sha256=d132._sha(record), plan_sha256=d132._sha(plan), budget=held['budget'])


def verify_freeze(paths: Paths) -> dict:
    """Build everything again; refuse on any difference, here or in MV-132's freeze."""
    plan, record = _build(paths)
    for path, data in ((paths.out / 'plan.json', plan), (paths.record, record)):
        if not path.is_file() or path.read_bytes() != data:
            raise SystemExit(f'refused: {path.name} is missing or differs from this code and its inputs')
    return dict(ok=True, plan_sha256=d132._sha(plan), record_sha256=d132._sha(record))


# --- the commands ----------------------------------------------------------------------------------------------------

def step2_commands() -> list[dict]:
    """Every command of Step 2 in order, with the condition that must hold first and how to check it."""
    real = Paths()

    def cpu(minutes, args, n=1):
        return (f'/work/gpuqueue/bin/gq run -c cpu:{n} -e {minutes}m -n "embed-write MV-133 {args.split()[0]}" -- env PYTHONPATH=. '
                f'OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} MKL_NUM_THREADS={n} /work/embed-write/.venv/bin/python -m '
                f'experiments.d147_claude_judge {args}')
    return [dict(condition=c, check=k, command=x) for c, k, x in (
        ('the D-034 audit of this freeze is posted and the pull request is merged; MV-132 need not have run',
         'gh pr view <the pull request of lane A596> --json state,comments', cpu(90, 'admission --allow-cloud')),
        ('the admission has ended for both models; give up one that will not answer again with --close <model>',
         'the command refuses and names the model that is open; if it ends with "trial failed, technical", the planner decides',
         cpu(5, 'score-admission')),
        ('the admission is closed and Sonnet was admitted; MV-127 need not have ended',
         f'ls {real.out}/admission.json; the command refuses without it', cpu(180, 'use-one --allow-cloud')),
        ("MV-127's round 1 has its final score, and the planner has stated D-143's count for it; if the round is ruled not measured, "
         'add --ruling round-1-not-measured. use-one has ended or was stopped',
         f'ls {real.mv127}/results-round-1.json {real.mv127}/invalid-round-1*.json; the command refuses without them, and if MV-132 '
         'reads other pairs', cpu(45, 'use-two --allow-cloud')),
        ("MV-127's wording is final, round 2 included; both uses have ended, or what is open is given up with --close; MV-132 has its "
         f"result or kept no judge. Where the planner rules on a round, add --ruling with one of {', '.join(oj.RULINGS)}",
         f'ls {real.mv132.out}/second/results.json; the command refuses and names what is open', cpu(10, 'score-uses', 2)))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'admission', 'score-admission', 'use-one', 'use-two', 'score-uses'):
        p = sub.add_parser(name)
        if name in ('admission', 'use-one', 'use-two'):
            p.add_argument('--allow-cloud', action='store_true')
        if name == 'score-admission':
            p.add_argument('--close', action='append', choices=list(JUDGES))
        if name == 'score-uses':
            p.add_argument('--close', action='store_true')
            p.add_argument('--without-mv132', action='store_true')
        if name in ('use-two', 'score-uses'):
            p.add_argument('--ruling', choices=oj.RULINGS if name == 'score-uses' else oj.RULINGS[:1])
    a = vars(ap.parse_args(argv))
    run = {'freeze': freeze, 'verify-freeze': verify_freeze, 'admission': admission, 'score-admission': score_admission,
           'use-one': use_one, 'use-two': use_two, 'score-uses': score_uses}[a.pop('command')]
    print(json.dumps(run(PATHS, **a), indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
