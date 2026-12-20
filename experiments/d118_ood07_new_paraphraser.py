"""OOD-07 (D-118, D-161): does the repetition cut-off 5.5625 hold for paraphrases by a model family it never saw?
LLM-built and provisional; public text and local models only; not a G-04 pass.

Gemma paraphrases OOD-04's 240 planted sentences with OOD-04's prompt and checks. OOD-04's zero-shot NLI scores the pairs,
OOD-06's cut-off is applied unchanged, and the hits are compared with those of the stored Qwen paraphrases of the same
sentences. A second family, Granite, stands beside and decides nothing.

Step 1: ``freeze`` and ``verify-freeze``. Step 2, only once the run record stands on origin/main (D-034): ``generate``
(an ``llm=`` lease), ``score`` (a share of one RTX 3090), ``evaluate`` (CPU).

Connections: unwired by design; the only caller is this command line (row OOD-07). It decides only whether 5.5625 stays
the candidate for G-04's fast layer. Scale: 240 sentences, 828 stored pairs, a bootstrap matrix of 2,000 x 40.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, NamedTuple

import numpy as np

from experiments import d112_g07_zeroshot_nli_support_rescue as mv115
from experiments import d112_rd02_redundancy_vs_recap_discovery as mv117
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d118_ood04_redundancy_generalization as ood04
from experiments import d118_ood06_cutoff_transfer as ood06
from service import network_guard

ROW, GATE = 'OOD-07', 'd118_ood07_new_paraphraser'
REPO = Path(__file__).resolve().parent.parent

# Every repository file with a function that runs in some command (a test traces them). What the rule takes from other
# files is written out by value in ``rule_spec``.
CODE_FILES = (
    'experiments/d112_g07_zeroshot_nli_support_rescue.py',
    'experiments/d112_rd02_redundancy_vs_recap_discovery.py',
    'experiments/d112_two_layer_slow_verifier.py',
    'experiments/d116_public_ood_eval.py',
    'experiments/d118_ood04_redundancy_generalization.py',
    'experiments/d118_ood06_cutoff_transfer.py',
    'experiments/d118_ood07_new_paraphraser.py',
    'service/network_guard.py',
)


class Paths(NamedTuple):
    out: Path
    ood04: Path
    ood06: Path
    nli: Path
    record: Path


PRODUCTION = Paths(out=Path('/work/embed-write/output/public-ood/ood07-r313'), ood04=ood06.OOD04_DIR, ood06=ood06.OUT,
                   nli=Path(mv115.NLI_MODEL_DIR), record=REPO / f'experiments/preregistration/{GATE}.json')
PINS = {
    'ood04': {
        'fast_scores.npz': 'bea4585fcd40e1a0f7d4147f03992aa445b4e8a0e1a04bb6e04e9a123158a8ef',
        'generated_qwen38_27b.jsonl': '0bb9750ffb9c6ec9d591f72abb0615f92ae2ad48f2a7845fe8cafe86aa78c1fa',
        'generated_qwen4_35b.jsonl': 'aa1e5461fe02be01fe58b65c0f4b8745bce0852472bbe090240a62c9d7274796',
        'pairs_manifest.json': '4bb081cee2dc739a74bc507229ea9b0bd4971f6b04e25f6dd3923a8142f5ed51',
        'score_fast_summary.json': '6de5bd43199dbcf48362d96a09831679becf870aca19c437aa80e22c6e9a2f1c',
    },
    'ood06': {'results.json': '8044bebce0e3795b3cb85e6708c376f57a93729fda562c7f59629feef533d40d'},
    'nli': dict(mv115.DEFAULT_EXPECTED_SHA256['deberta_nli']),
}
OOD04_FREEZE = ood06.OOD04_FREEZE_SHA256
QWEN = ood06.GENERATOR_ARMS

# The paraphrasers: the claimed model id on its card (D-142). Only ``DECIDES`` enters the reading.
FAMILIES = {'gemma': 'c2.gemma-26b', 'granite': 'c2.granite-4.1-30b'}
DECIDES = 'gemma'
MAX_TOKENS = 2048  # MV-120's budget for these two models; none of their 918 rewrites was cut

# The row's reading rule (D-161).
CUTOFF = 5.5625
SENTENCES, MIN_ACCEPTED, RECALL_BAR, MARGIN = 240, 200, 0.80, 0.10
TOO_FEW, HOLDS = 'not decided: too few paraphrases', 'the cut-off holds'
DOES_NOT_HOLD, UNDECIDED = 'the cut-off does not hold', 'not decided'
DRAWS, SEED = ood06.BOOTSTRAP_DRAWS, ood06.BOOT_SEED

# For each direction of each stored Qwen pair when it is scored again: eight steps of bfloat16 at a logit of 4 to 8. Were
# every stored score off by that much in one direction, 2 of the 480 hits would change (0.4 points; the margin is 10).
TOLERANCE = 0.25
CARD, PRECISION = 'NVIDIA GeForce RTX 3090', 'bfloat16_autocast'  # what OOD-04's scores were made on
NUMPY = '2.5.5'  # evaluate only
QUANTILES = (0, 5, 25, 50, 75, 95, 100)
CHECKS = ('empty_paraphrase', 'identical_to_source', 'too_few_words', 'length_ratio_out_of_bounds')
JOURNAL = {family: f'paraphrases_{family}.jsonl' for family in FAMILIES}
STEP2_FILES = (*JOURNAL.values(), 'scores.json', 'results.json')


def rule_spec() -> dict[str, Any]:
    """Everything step 2 needs to know, by value."""
    return {
        'cutoff': CUTOFF,
        'hit': 'the lower of the two directions of (entailment logit - contradiction logit) is at or above the cut-off',
        'paraphrasers': dict(FAMILIES),
        'decides': DECIDES,
        'readings_in_order': [
            f'"{TOO_FEW}": fewer than {MIN_ACCEPTED} of the {SENTENCES} pass OOD-04\'s checks',
            f'"{HOLDS}": recall >= {RECALL_BAR} and the lower end of the interval of the difference > -{MARGIN}',
            f'"{DOES_NOT_HOLD}": recall < {RECALL_BAR} or the upper end of that interval < -{MARGIN}',
            f'"{UNDECIDED}": otherwise',
        ],
        'bars': {'min_accepted': MIN_ACCEPTED, 'of': SENTENCES, 'recall': RECALL_BAR, 'margin': MARGIN},
        'recall': 'hits among the accepted paraphrases of the family, unrounded',
        'difference': 'that recall minus the stored Qwen recall on the same sentences; each sentence has two stored '
                      'Qwen paraphrases and counts with the mean of their two hits',
        'bootstrap': {'draws': DRAWS, 'seed': SEED, 'unit': 'whole documents, with replacement',
                      'interval': '2.5th to 97.5th percentile (linear), over the draws that hold a sentence',
                      'shared': 'one set of draws for recall, stored recall and difference, the same for both families; '
                                'arXiv and books are each drawn among their own documents'},
        'prompt': {'system': mv117.GENERATE_SYSTEM_PROMPT, 'user': mv117.GENERATE_USER_TEMPLATE,
                   'schema': mv117.GENERATE_JSON_SCHEMA, 'smoke': mv117._synthetic_generate_smoke_items()},
        'request': {'temperature': slow.TEMPERATURE, 'max_tokens': MAX_TOKENS, 'timeout_s': mv117.HTTP_TIMEOUT,
                    'attempts': mv117.MAX_ATTEMPTS, 'order': "OOD-04's query order",
                    'seed': 'none is sent, as in OOD-04'},
        'attempts': 'a second and third attempt only after no reply or a reply without a usable JSON object, as in '
                    'OOD-04; a paraphrase that fails a check is final',
        'checks': list(CHECKS),
        'interrupted_run': 'one line for each sentence, written when it is settled and never asked again; a half-written '
                           'last line is dropped and its sentence asked; a sentence whose three attempts all got no '
                           'reply writes nothing and stops the run; the same command goes on from there',
        'scorer': {'model': mv117.NLI_MODEL_ID, 'entailment': mv117.NLI_ENTAIL_LABEL_IDX,
                   'contradiction': mv117.NLI_CONTRA_LABEL_IDX, 'batch': mv117.SCORE_BATCH_SIZE,
                   'max_length': mv117.MAX_LENGTH, 'card': CARD, 'precision': PRECISION,
                   'polarity_pairs': [list(mv117.POLARITY_ENTAILED_PAIR), list(mv117.POLARITY_CONTRADICTED_PAIR)]},
        'control': {'tolerance': TOLERANCE,
                    'pairs': 'all 828 stored pairs in their stored order, so in the batches of OOD-04; the refusal reads '
                             'both directions of the 480 Qwen pairs'},
        'word_overlap': 'shared words over all words of the two sentences, as sets, in lower case',
        'numbers': 'JSON, shortest form that gives back the same 64-bit number; nothing is rounded',
    }


# --- Files and refusals ---------------------------------------------------------------------------

def _refuse(words: str) -> SystemExit:
    return SystemExit(f'refused: {words}')


def code_hashes() -> dict[str, str]:
    return {rel: ood06._sha256_file(REPO / rel) for rel in CODE_FILES}


def _upstream(at: Paths) -> dict[str, dict[str, str]]:
    folders = {'ood04': at.ood04, 'ood06': at.ood06, 'nli': at.nli}
    got: dict[str, dict[str, str]] = {}
    for group, files in PINS.items():
        got[group] = {}
        for name, want in files.items():
            path = Path(folders[group]) / name
            if not path.is_file():
                raise _refuse(f'{path} is missing')
            got[group][name] = ood06._sha256_file(path)
            if got[group][name] != want:
                raise _refuse(f'{path} is not the pinned file')
    return got


class Stored(NamedTuple):
    sentences: list[dict[str, Any]]  # the 240, in OOD-04's query order
    docs: list[str]
    stratum: dict[str, str]
    keys: list[str]                  # the 828 scored pairs, in their stored order
    pairs: list[tuple[str, str]]
    fwd: np.ndarray
    bwd: np.ndarray
    qwen: dict[str, list[tuple[str, float]]]  # for each sentence, its two stored paraphrases with their scores
    negatives: dict[str, Any]        # OOD-06's cells for recap and topical pairs


def load_stored(at: Paths) -> Stored:
    """OOD-04's sentences, paraphrases and scores, and OOD-06's figures; anything but the premise refuses."""
    _, scores, docs, stratum = ood06._load_public_rows(Path(at.ood04), OOD04_FREEZE)
    manifest = ood06._load_json(Path(at.ood04) / 'pairs_manifest.json')
    items = {it['item_id']: it for it in manifest['items']}
    sentences = [items[i] for i in manifest['query_order'] if items[i]['true_class'] == 'planted_repetition']
    ids = {s['item_id'] for s in sentences}
    if len(sentences) != SENTENCES or len(ids) != SENTENCES:
        raise _refuse(f"OOD-04's manifest does not hold {SENTENCES} planted sentences")
    texts: dict[str, dict[str, str]] = {}
    for arm in QWEN:
        rows = mv117._load_latest_journal(Path(at.ood04) / f'generated_{arm}.jsonl')
        if set(rows) != ids or not all(r['status'] == 'ok' and r['valid'] is True for r in rows.values()):
            raise _refuse(f'{arm} does not hold one accepted paraphrase for each sentence')
        texts[arm] = {i: r['paraphrase'] for i, r in rows.items()}

    with np.load(Path(at.ood04) / 'fast_scores.npz', allow_pickle=False) as table:
        keys = [str(k) for k in table['pair_keys']]
        fwd, bwd = (np.asarray(table[f'deberta_nli_{side}'], dtype=np.float64) for side in ('fwd', 'bwd'))
    low = scores[ood06.PRIMARY_ARM]
    if not np.array_equal(np.minimum(fwd, bwd), low):
        raise _refuse("OOD-04's score is not the lower of its two directions")
    pairs, qwen = [], {i: [] for i in ids}
    for key, value in zip(keys, low):
        item, source = key.split('::')
        second = texts[source][item] if source in QWEN else items[item]['second_text']
        pairs.append((items[item]['first_text'], second))
        if source in QWEN:
            qwen[item].append((second, float(value)))
    if any(len(v) != 2 for v in qwen.values()):
        raise _refuse('a sentence does not have two scored Qwen paraphrases')

    reported = ood06._load_json(Path(at.ood06) / 'results.json')
    cells = reported['arms'][ood06.PRIMARY_ARM]
    hits = sum(score >= CUTOFF for v in qwen.values() for _, score in v)
    recall = cells['all']['recall_paraphrase']
    if reported['cutoffs'][ood06.PRIMARY_ARM]['cutoff'] != CUTOFF:
        raise _refuse(f'OOD-06 did not apply the cut-off {CUTOFF}')
    if (recall['n_correct'], recall['n_pairs']) != (hits, 2 * SENTENCES):
        raise _refuse("OOD-06's recall is not the one of the stored scores")
    negatives = {scope: {m: cells[scope][m] for m in ('recap_specificity', 'topical_overlap_specificity')}
                 for scope in ood06.SCOPES}
    return Stored(sentences, docs, stratum, keys, pairs, fwd, bwd, qwen, negatives)


# --- Step 1: freeze -------------------------------------------------------------------------------

def _frozen(at: Paths) -> dict[str, Any]:
    """The freeze as the files stand now. No time, machine or version in it, so that it comes out the same again."""
    upstream = _upstream(at)
    stored = load_stored(at)
    digest = hashlib.sha256()
    for s in stored.sentences:
        line = [s['item_id'], s['doc'], s['first_heading'], s['second_heading'], s['first_text']]
        digest.update((json.dumps(line) + '\n').encode())
    return {
        'status': 'frozen', 'row': ROW, 'gate': GATE, 'decisions': ['D-118', 'D-161'],
        'provisional': True, 'llm_built': True, 'not_a_gate_pass': True,
        'requests_sent': 0, 'pairs_scored': 0, 'gpu_runs': 0, 'cloud_spend_usd': 0.0, 'step2_run': False,
        'rule': rule_spec(),
        'stored': {
            'sentences': len(stored.sentences),
            'sentences_sha256': digest.hexdigest(),
            'documents': len({s['doc'] for s in stored.sentences}),
            'qwen_pairs': 2 * len(stored.qwen),
            'qwen_hits': sum(score >= CUTOFF for v in stored.qwen.values() for _, score in v),
        },
        'code_sha256': code_hashes(),
        'upstream_sha256': upstream,
    }


def _present(at: Paths) -> set[str]:
    return {p.name for p in Path(at.out).iterdir()} if Path(at.out).is_dir() else set()


def freeze(at: Paths = PRODUCTION) -> dict[str, Any]:
    if _present(at) & set(STEP2_FILES):
        raise _refuse('a step 2 output exists')
    frozen = _frozen(at)
    ood06._atomic_json(Path(at.out) / 'freeze.json', frozen)
    ood06._atomic_json(Path(at.record), {**frozen, 'freeze_sha256': ood06._sha256_file(Path(at.out) / 'freeze.json')})
    return frozen


def verify_freeze(at: Paths = PRODUCTION, allow_step2: bool = False) -> dict[str, Any]:
    """Refuse unless the freeze, its record, the code, the rule and every input are as they were."""
    path = Path(at.out) / 'freeze.json'
    if not path.is_file():
        raise _refuse(f'{path} is missing')
    digest, frozen = ood06._sha256_file(path), ood06._load_json(path)
    now = _frozen(at)
    if frozen != now:
        raise _refuse(f'{sorted(k for k in {*now, *frozen} if now.get(k) != frozen.get(k))} differ from the freeze')
    record = Path(at.record)
    if not record.is_file() or record.read_bytes() != _json_bytes({**now, 'freeze_sha256': digest}):
        raise _refuse('the run record does not match freeze.json')
    present = _present(at)
    if unknown := sorted(present - {'freeze.json', *STEP2_FILES}):
        raise _refuse(f'unknown files {unknown}')
    if present & set(STEP2_FILES) and not allow_step2:
        raise _refuse('a step 2 output exists')
    return {'ok': True, 'row': ROW, 'freeze_sha256': digest, 'record_sha256': ood06._sha256_file(record),
            'files': sorted(present)}


def _json_bytes(obj: Any) -> bytes:
    """The bytes ``ood06._atomic_json`` writes."""
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


# --- Step 2: guards -------------------------------------------------------------------------------

def merged_on_main(record: Path) -> bool:
    """Whether the record stands byte for byte on origin/main, as last fetched: its review and merge (D-034)."""
    record = Path(record)
    got = subprocess.run(['git', 'show', f'origin/main:./{record.name}'], cwd=record.parent, capture_output=True)
    return got.returncode == 0 and got.stdout == record.read_bytes()


def start(at: Paths, merged: Any = None) -> str:
    """The checks before any step 2 command; gives the sha256 of the freeze."""
    digest = verify_freeze(at, allow_step2=True)['freeze_sha256']
    if not (merged or merged_on_main)(at.record):
        raise _refuse('the run record is not on origin/main as it stands here (fetch first, if it was just merged)')
    return digest


def _lease() -> str:
    lease = slow._active_lease_id()
    if not lease:
        raise _refuse('needs a gq lease')
    return lease


# --- Step 2: generate -----------------------------------------------------------------------------

def judged(sentence: dict[str, Any], paraphrase: str | None) -> dict[str, Any]:
    """OOD-04's checks on one paraphrase; None stands for three attempts without a usable reply."""
    if paraphrase is None:
        return {'status': 'no_usable_reply', 'rejected_by': [], 'length_ratio': None}
    got = mv117.validate_paraphrase(sentence['first_text'], paraphrase)
    return {'status': 'accepted' if got['valid'] else 'rejected', 'rejected_by': got['reasons'],
            'length_ratio': got['length_ratio']}


def ask(client: Any, model: str, sentence: dict[str, Any]) -> dict[str, Any]:
    """One sentence with OOD-04's attempts. No reply at all in any of them stops the run and leaves no line."""
    user = mv117.GENERATE_USER_TEMPLATE.format(source_heading=sentence['first_heading'],
                                               target_heading=sentence['second_heading'],
                                               source_text=sentence['first_text'])
    paraphrase, replied, error, resp = None, False, None, None
    for attempt in range(1, mv117.MAX_ATTEMPTS + 1):
        resp, error, _ = client.chat_json(model, mv117.GENERATE_SYSTEM_PROMPT, user,
                                          json_schema=mv117.GENERATE_JSON_SCHEMA, max_tokens=MAX_TOKENS,
                                          timeout=mv117.HTTP_TIMEOUT)
        if resp is not None:
            replied = True
            paraphrase = mv117.validate_generate_schema(slow._extract_json_object(resp['text'])[0])
            if paraphrase is not None:
                break
        if attempt < mv117.MAX_ATTEMPTS:
            time.sleep(2 ** (attempt - 1))
    if not replied:
        raise SystemExit(f'stopped: no reply from the gateway in {mv117.MAX_ATTEMPTS} attempts ({error}); the same '
                         'command goes on from here')
    return {'item_id': sentence['item_id'], 'paraphrase': paraphrase, **judged(sentence, paraphrase),
            'attempts': attempt, 'finish_reason': resp and resp['finish_reason'], 'latency_s': resp and resp['latency_s']}


def read_journal(at: Paths, family: str, digest: str, stored: Stored) -> dict[str, dict[str, Any]]:
    """The settled sentences of a family, in the order asked; a half-written last line is not one of them."""
    path = Path(at.out) / JOURNAL[family]
    if not path.is_file():
        return {}
    known = {s['item_id']: s for s in stored.sentences}
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding='utf-8').split('\n')[:-1]:  # what follows the last line end is half a line
        try:
            row = json.loads(line)
            item, paraphrase = row['item_id'], row['paraphrase']
        except (ValueError, KeyError, TypeError):
            raise _refuse(f'{path.name} holds a line that is no answer') from None
        if item not in known or item in rows:
            raise _refuse(f'{path.name} holds an unknown or a repeated sentence')
        want = {'freeze_sha256': digest, 'model': FAMILIES[family], **judged(known[item], paraphrase)}
        if {**row, **want} != row:
            raise _refuse(f'{path.name} holds a line that is not of this freeze, model or check')
        rows[item] = row
    return rows


def counts(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    status = [r['status'] for r in rows.values()]
    return {'asked': len(rows), **{s: status.count(s) for s in ('accepted', 'rejected', 'no_usable_reply')},
            'rejected_by': {c: sum(c in r['rejected_by'] for r in rows.values()) for c in CHECKS}}


def generate(model: str, at: Paths = PRODUCTION, merged: Any = None) -> dict[str, Any]:
    """Ask one family for its paraphrases; the same command goes on after an interruption."""
    digest = start(at, merged)
    family = next((f for f, m in FAMILIES.items() if m == model), None)
    if family is None:
        raise _refuse(f'model {model!r} is none of {sorted(FAMILIES.values())}')
    lease = _lease()
    if os.environ.get('GQ_MODEL') != model:
        raise _refuse('GQ_MODEL of the lease is another model')
    url, key, _ = slow._resolve_gateway_config(None)
    stored = load_stored(at)
    path = Path(at.out) / JOURNAL[family]
    sent = 0
    with path.open('ab') as journal:
        try:
            fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise _refuse(f'another run writes {path.name}') from None
        done = read_journal(at, family, digest, stored)
        journal.truncate(path.read_bytes().rfind(b'\n') + 1)
        left = [s for s in stored.sentences if s['item_id'] not in done]
        if left:
            client = slow._LocalVerifierClient(url, key)
            for smoke in mv117._synthetic_generate_smoke_items():
                got = ask(client, model, smoke)
                sent += got['attempts']
                if got['paraphrase'] is None:
                    raise _refuse('no usable reply to a smoke question')
            for sentence in left:
                row = {**ask(client, model, sentence), 'freeze_sha256': digest, 'model': model, 'lease_id': lease}
                sent += row['attempts']
                journal.write((json.dumps(row, allow_nan=False) + '\n').encode())
                journal.flush()
    return {'ok': True, 'family': family, 'requests_sent': sent, **counts(read_journal(at, family, digest, stored))}


# --- Step 2: score --------------------------------------------------------------------------------

def _accepted(stored: Stored, rows: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The sentences with an accepted paraphrase, in the order of the 240."""
    return [s for s in stored.sentences if rows[s['item_id']]['status'] == 'accepted']


def _journal_sha(at: Paths, family: str) -> str:
    return ood06._sha256_file(Path(at.out) / JOURNAL[family])


def score(at: Paths = PRODUCTION, merged: Any = None) -> dict[str, Any]:
    """OOD-04's scorer on its stored pairs again, then on each finished family apart. Once."""
    digest, lease = start(at, merged), _lease()
    target = Path(at.out) / 'scores.json'
    if target.exists():
        raise _refuse('already scored')
    stored = load_stored(at)
    rows = {family: read_journal(at, family, digest, stored) for family in FAMILIES}
    if len(rows[DECIDES]) != SENTENCES:
        raise _refuse(f'{DECIDES} has answered {len(rows[DECIDES])} of {SENTENCES} sentences')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    device, name, use_amp, amp_dtype, precision = ood04._select_torch_device()
    card = sys.modules['torch'].cuda.get_device_name(device) if name == 'cuda' else name
    if (card, precision) != (CARD, PRECISION):
        raise _refuse(f'needs {CARD} with {PRECISION}, got {card} with {precision}')

    def both_directions(pairs: list[tuple[str, str]]) -> dict[str, Any]:
        if not pairs:
            return {'fwd': [], 'bwd': [], 'peak_vram_mb_of_one_pair': None}
        logits, _, speed = mv117._score_bidir_and_benchmark_model(
            Path(at.nli), 'deberta_nli', pairs, batch_size=mv117.SCORE_BATCH_SIZE, device=device, use_amp=use_amp,
            amp_dtype=amp_dtype, polarity_kind='deberta_nli')
        margin = logits[:, mv117.NLI_ENTAIL_LABEL_IDX] - logits[:, mv117.NLI_CONTRA_LABEL_IDX]
        return {'fwd': margin[0::2].tolist(), 'bwd': margin[1::2].tolist(),
                'peak_vram_mb_of_one_pair': speed['peak_vram_mb']}

    with network_guard.guard_sockets(network_guard.NetworkPolicy()):
        control = both_directions(stored.pairs)
        families = {}
        for family in FAMILIES:
            if len(rows[family]) == SENTENCES:
                chosen = _accepted(stored, rows[family])
                pairs = [(s['first_text'], rows[family][s['item_id']]['paraphrase']) for s in chosen]
                families[family] = {'items': [s['item_id'] for s in chosen], 'journal_sha256': _journal_sha(at, family),
                                    **both_directions(pairs)}
    ood06._atomic_json(target, {'row': ROW, 'freeze_sha256': digest, 'lease_id': lease, 'card': card,
                                'precision': precision, 'control': control, 'families': families})
    return {'ok': True, 'control_pairs': len(stored.pairs), 'scored': {f: len(v['items']) for f, v in families.items()},
            'left_out_as_unfinished': sorted(set(FAMILIES) - set(families))}


# --- Step 2: evaluate -----------------------------------------------------------------------------

def reading(accepted: int, recall: Any, low: Any, high: Any) -> str:
    """The row's four readings, in their order. ``low`` and ``high`` bound recall minus the stored Qwen recall."""
    if type(accepted) is not int or not 0 <= accepted <= SENTENCES:
        raise _refuse(f'{accepted!r} is no number of accepted paraphrases')
    if accepted < MIN_ACCEPTED:
        return TOO_FEW
    if not all(type(x) is float and math.isfinite(x) for x in (recall, low, high)):
        raise _refuse(f'a figure of the reading is no finite number: {(recall, low, high)}')
    if recall >= RECALL_BAR and low > -MARGIN:
        return HOLDS
    if recall < RECALL_BAR or high < -MARGIN:
        return DOES_NOT_HOLD
    return UNDECIDED


def word_overlap(a: str, b: str) -> float:
    """Shared words over all words of two sentences, as sets, in lower case."""
    one, two = (set(re.findall(r'\w+', text.lower())) for text in (a, b))
    return len(one & two) / len(one | two)


def figures(docs_of: list[str], new: list[bool], qwen: list[int], stored: Stored) -> dict[str, Any]:
    """Recall, the stored recall on the same sentences and their difference, with one set of draws for the three.

    ``qwen`` holds how many of a sentence's two stored paraphrases hit. Everything stays in whole numbers until the last
    division: the difference of a sentence is (2 x new - qwen) / 2.
    """
    out = {}
    for scope in ood06.SCOPES:
        inside = [d for d in stored.docs if scope in ('all', stored.stratum[d])]
        place = {d: i for i, d in enumerate(inside)}
        n, hits, old = (np.zeros(len(inside), dtype=np.int64) for _ in range(3))
        for doc, a, b in zip(docs_of, new, qwen):
            if doc in place:
                n[place[doc]] += 1
                hits[place[doc]] += a
                old[place[doc]] += b
        draws = ood06._doc_bootstrap_counts(len(inside), DRAWS, SEED)
        out[scope] = {}
        for name, over, under in (('recall', hits, n), ('qwen_recall', old, 2 * n), ('difference', 2 * hits - old, 2 * n)):
            cell = ood06._cell(over, under, draws, '')
            out[scope][name] = {'point': cell['point'], 'ci_lo': cell['ci_lo'], 'ci_hi': cell['ci_hi'],
                                'numerator': cell['n_correct'], 'denominator': cell['n_pairs'],
                                'n_valid_draws': cell['n_valid_draws']}
    return out


def _quantiles(values: list[float]) -> dict[str, float] | None:
    return {str(q): float(np.percentile(values, q)) for q in QUANTILES} if values else None


def _column(values: Any, n: int, what: str) -> np.ndarray:
    got = np.asarray(values, dtype=np.float64)
    if got.shape != (n,) or not np.all(np.isfinite(got)):
        raise _refuse(f'scores.json: {what} does not hold {n} finite numbers')
    return got


def _control(scores: dict[str, Any], stored: Stored) -> dict[str, Any]:
    gap = np.max([np.abs(_column(scores['control'][side], len(stored.keys), 'the control') - was)
                  for side, was in (('fwd', stored.fwd), ('bwd', stored.bwd))], axis=0)
    natural = np.array([k.endswith(f'::{ood06.NATURAL}') for k in stored.keys])
    largest = float(gap[~natural].max())
    if largest > TOLERANCE:
        raise _refuse(f'a stored Qwen pair scored again differs by {largest}, over the tolerance {TOLERANCE}')
    return {'tolerance': TOLERANCE, 'qwen_pairs': int((~natural).sum()), 'largest_gap_qwen': largest,
            'largest_gap_natural': float(gap[natural].max())}


def evaluate(at: Paths = PRODUCTION, merged: Any = None) -> dict[str, Any]:
    """Counts, figures, intervals and the reading. Once."""
    digest = start(at, merged)
    target, path = Path(at.out) / 'results.json', Path(at.out) / 'scores.json'
    if target.exists():
        raise _refuse('already evaluated')
    if np.__version__ != NUMPY:
        raise _refuse(f'evaluate needs numpy {NUMPY}, got {np.__version__}')
    stored, scores = load_stored(at), ood06._load_json(path)
    if scores['freeze_sha256'] != digest or DECIDES not in scores['families']:
        raise _refuse(f'scores.json is not of this freeze or lacks {DECIDES}')
    with network_guard.guard_sockets(network_guard.NetworkPolicy()):
        control = _control(scores, stored)
        families = {family: _family(at, family, digest, stored, scores) for family in FAMILIES}
    of = families[DECIDES]['figures']['all']
    results = {
        'row': ROW, 'gate': GATE, 'freeze_sha256': digest, 'provisional': True, 'llm_built': True,
        'not_a_gate_pass': True, 'cutoff': CUTOFF, 'control': control,
        'reading': reading(families[DECIDES]['counts']['accepted'], of['recall']['point'], of['difference']['ci_lo'],
                           of['difference']['ci_hi']),
        'families': families, 'stored_negatives_as_ood06_reported_them': stored.negatives,
    }
    ood06._atomic_json(target, results)
    return results


def _family(at: Paths, family: str, digest: str, stored: Stored, scores: dict[str, Any]) -> dict[str, Any]:
    rows = read_journal(at, family, digest, stored)
    decides = 'the reading' if family == DECIDES else 'nothing'
    scored = scores['families'].get(family)
    if scored is None:
        return {'decides': decides, 'scored': False, 'asked': len(rows)}
    if scored['journal_sha256'] != _journal_sha(at, family):
        raise _refuse(f'{JOURNAL[family]} has changed since it was scored')
    chosen = _accepted(stored, rows)
    if scored['items'] != [s['item_id'] for s in chosen]:
        raise _refuse(f'scores.json does not hold the accepted paraphrases of {family}')
    low = np.minimum(*(_column(scored[side], len(chosen), family) for side in ('fwd', 'bwd')))
    old = [stored.qwen[s['item_id']] for s in chosen]
    return {
        'decides': decides, 'scored': True, 'counts': counts(rows),
        'figures': figures([s['doc'] for s in chosen], [bool(x >= CUTOFF) for x in low],
                           [sum(x >= CUTOFF for _, x in two) for two in old], stored),
        'score': {'new': _quantiles(low.tolist()), 'qwen': _quantiles([x for two in old for _, x in two])},
        'word_overlap': {
            'new': _quantiles([word_overlap(s['first_text'], rows[s['item_id']]['paraphrase']) for s in chosen]),
            'qwen': _quantiles([word_overlap(s['first_text'], text) for s, two in zip(chosen, old) for text, _ in two])},
    }


# --- Command line ---------------------------------------------------------------------------------

def step2_commands() -> dict[str, str]:
    """The commands of step 2, in their order."""
    def run(claims: str, estimate: str, note: str, cap: int, python: str, words: str) -> str:
        return (f'/work/gpuqueue/bin/gq run {claims} -e {estimate} -n "embed-write OOD-07 step 2 {note}" -- '
                f'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS={cap} OMP_NUM_THREADS={cap} '
                f'MKL_NUM_THREADS={cap} {python} -m experiments.{GATE} {words}')

    def unload(model: str) -> str:  # AGENTS.md, "Card c0 and unloading"
        return (f'/work/gpuqueue/bin/gq run -c llm={model} -e 1m -n "embed-write OOD-07 unload" -- bash -c \'\n'
                '  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")\n'
                '  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }\n'
                '  . /work/gpuqueue/.env\n'
                '  printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" |\n'
                f'    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"\' _ {model}')

    def ask_family(family: str, estimate: str) -> str:
        inner = run(f'-c llm={FAMILIES[family]}', estimate, f'generate {family}', 1, python,
                    'generate --model "$GQ_MODEL"')
        head, _, tail = inner.partition(' -- ')
        return f"{head} -- bash -c '{tail}'"  # GQ_MODEL exists only inside the lease

    python = '/work/embed-write/.venv/bin/python'
    return {
        'verify-freeze': run('-c cpu:2', '2m', 'verify-freeze', 2, python, 'verify-freeze'),
        'generate gemma': ask_family('gemma', '20m'),
        'unload gemma': unload(FAMILIES['gemma']),
        'generate granite': ask_family('granite', '15m'),
        'unload granite': unload(FAMILIES['granite']),
        'score': run('-c gpu.3090:5GB -c cpu:2', '5m', 'score', 2, str(mv117.TRAIN_PYTHON), 'score'),
        'evaluate': run('-c cpu:2', '2m', 'evaluate', 2, python, 'evaluate'),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='OOD-07: the repetition cut-off on paraphrases by another family')
    sub = parser.add_subparsers(dest='cmd', required=True)
    for cmd in ('freeze', 'verify-freeze', 'generate', 'score', 'evaluate'):
        p = sub.add_parser(cmd)
        for name, path in PRODUCTION._asdict().items():
            p.add_argument(f'--{name}', type=Path, default=path)
        if cmd == 'generate':
            p.add_argument('--model', required=True)
        if cmd == 'verify-freeze':
            p.add_argument('--allow-step2-outputs', action='store_true')
    args = parser.parse_args(argv)
    at = Paths(**{name: getattr(args, name) for name in Paths._fields})
    if args.cmd == 'freeze':
        freeze(at)
        shown: Any = {'ok': True, 'freeze_sha256': ood06._sha256_file(at.out / 'freeze.json')}
    elif args.cmd == 'verify-freeze':
        shown = verify_freeze(at, allow_step2=args.allow_step2_outputs)
    elif args.cmd == 'generate':
        shown = generate(args.model, at)
    else:
        shown = {'score': score, 'evaluate': evaluate}[args.cmd](at)
    print(json.dumps(shown, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
