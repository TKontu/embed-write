"""OOD-07 (R313/A627): the repetition cut-off on paraphrases by another model family. Invented text, a fake gateway and a
fake scorer only. Sockets are blocked for the whole file, the gateway address and the key are dead."""
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import urllib.request

import numpy as np

from experiments import d112_rd02_redundancy_vs_recap_discovery as mv117
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d118_ood04_redundancy_generalization as ood04
from experiments import d118_ood06_cutoff_transfer as ood06
from experiments import d118_ood07_new_paraphraser as mod
from tests.test_public_checkers import repository_files

REPO = Path(__file__).resolve().parent.parent
GEMMA, GRANITE = 'c2.gemma-26b', 'c2.granite-4.1-30b'
HOLDS, FAILS = 'the cut-off holds', 'the cut-off does not hold'
OPEN, TOO_FEW = 'not decided', 'not decided: too few paraphrases'
CUT = 5.5625
DEAD = {'LLAMASWAP_URL': 'http://127.0.0.1:9', 'LLAMASWAP_API_KEY': 'dead', 'LOCAL_LLM_API_KEY': 'dead',
        'GQ_LEASE_ID': 'invented', 'GQ_MODEL': GEMMA}
REAL_OPENER = urllib.request.build_opener
REACHED = []  # every address a test tried to connect to


def _blocked(*args, **kw):
    REACHED.append(args[-1] if args else kw)
    raise PermissionError('sockets are blocked in this test file')


def setUpModule():
    for target, name in ((socket.socket, 'connect'), (socket.socket, 'connect_ex'), (socket, 'create_connection'),
                         (socket, 'getaddrinfo')):
        patcher = mock.patch.object(target, name, _blocked)
        patcher.start()
        unittest.addModuleCleanup(patcher.stop)
    for patcher in (mock.patch.dict(os.environ, DEAD), mock.patch.object(slow, 'DEFAULT_GQ_ENV', Path('/nonexistent')),
                    mock.patch.object(slow, 'DEFAULT_REPO_ENV', Path('/nonexistent')),
                    mock.patch.object(mod.time, 'sleep', lambda s: None)):
        patcher.start()
        unittest.addModuleCleanup(patcher.stop)


# --- an invented OOD-04 of the real size --------------------------------------------------------------------------

WORDS = ('lantern harbour copper willow orchard compass quartz velvet meadow anchor timber saddle ribbon candle marble '
         'thistle barrel kettle garden shutter').split()


def sentence(rng, n=14):
    return ' '.join(rng.choice(WORDS) for _ in range(n)).capitalize() + '.'


def sha(path):
    return ood06._sha256_file(path)


def jsonl(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))


def make_stored(root):
    """240 planted sentences in 40 documents with two stored paraphrases each, 108 recap and 240 topical pairs."""
    rng = random.Random(7)
    docs = [f'doc{d:02d}' for d in range(40)]
    stratum = {d: 'stem_arxiv' if i % 4 else 'gutenberg_prose' for i, d in enumerate(docs)}
    items, seq = [], 0
    stem = [d for d in docs if stratum[d] == 'stem_arxiv']
    recap = {d: 0 for d in docs}
    for i in range(96):
        recap[stem[i % 16]] += 1
    for d in [d for d in docs if stratum[d] == 'gutenberg_prose'][:2]:
        recap[d] = 6
    for d in docs:
        for letter, n in (('A', 6), ('B', recap[d]), ('C', 6)):
            for _ in range(n):
                seq += 1
                items.append({'item_id': f'ood04_{letter}_{seq:04d}', 'doc': d, 'super_domain': stratum[d],
                              'true_class': ood06.CLASS_OF_LETTER[letter], 'label': int(letter == 'A'),
                              'first_heading': f'Opening {seq}', 'second_heading': f'Closing {seq}',
                              'first_text': sentence(rng) + f' Number {seq}.',
                              'second_text': None if letter == 'A' else sentence(rng)})
    planted = [it for it in items if it['true_class'] == 'planted_repetition']
    order = [it['item_id'] for it in items]
    rng.shuffle(order)
    freeze = 'f' * 64
    folder = root / 'ood04'
    folder.mkdir()
    (folder / 'pairs_manifest.json').write_text(json.dumps({
        'freeze_sha256': freeze, 'all_docs': docs, 'super_domain_of_doc': stratum, 'query_order': order, 'items': items}))
    made = {}
    for arm, model in (('qwen4_35b', 'qwen4-35b-a3b-iq4'), ('qwen38_27b', 'qwen3.8-27b-hq')):
        made[arm] = {it['item_id']: f'{arm[:5]} says {sentence(rng, 12)}' for it in planted}
        jsonl(folder / f'generated_{arm}.jsonl', [
            {'item_id': i, 'model_arm': arm, 'status': 'ok', 'valid': True, 'paraphrase': p, 'model': model}
            for i, p in made[arm].items()])
    misses = set(rng.sample([(it['item_id'], a) for it in planted for a in made], 21))
    keys, ids, dids, fwd, bwd, pairs = [], [], [], [], [], []
    for it in items:
        arms = list(made) if it['true_class'] == 'planted_repetition' else ['natural']
        for arm in arms:
            keys.append(f"{it['item_id']}::{arm}")
            ids.append(it['item_id'])
            dids.append(it['doc'])
            hit = arm != 'natural' and (it['item_id'], arm) not in misses
            low = round(rng.uniform(6, 9), 6) if hit else round(rng.uniform(-8, 5), 6)
            if hit and CUT not in fwd + bwd:
                low = CUT  # one stored score stands on the cut-off and is a hit
            sides = [low, low + rng.choice((0, 0.5))]
            rng.shuffle(sides)
            fwd.append(sides[0])
            bwd.append(sides[1])
            pairs.append((it['first_text'], made[arm][it['item_id']] if arm in made else it['second_text']))
    columns = {a: np.zeros(len(keys)) for a in ood06.ARMS}
    columns['deberta_nli_bidir_min'] = np.minimum(fwd, bwd)
    np.savez(folder / 'fast_scores.npz', freeze_sha256=np.asarray(freeze), pair_keys=np.asarray(keys),
             pair_ids=np.asarray(ids), doc_ids=np.asarray(dids), deberta_nli_fwd=np.asarray(fwd),
             deberta_nli_bwd=np.asarray(bwd), **columns)
    (folder / 'score_fast_summary.json').write_text(json.dumps({
        'precision': 'bfloat16_autocast', 'device': 'cuda',
        'latency_benchmark': {'card': 'NVIDIA GeForce RTX 3090'}}))
    other = root / 'ood06'
    other.mkdir()
    cell = {m: {'point': 0.5, 'ci_lo': 0.25, 'ci_hi': 0.75, 'n_correct': 1, 'n_pairs': 2}
            for m in ood06.METRIC_OF_CLASS.values()}
    cells = {s: copy.deepcopy(cell) for s in ood06.SCOPES}
    cells['all']['recall_paraphrase'].update(n_correct=459, n_pairs=480, point=459 / 480)
    (other / 'results.json').write_text(json.dumps({
        'cutoffs': {'deberta_nli_bidir_min': {'cutoff': CUT}}, 'arms': {'deberta_nli_bidir_min': cells}}))
    nli = root / 'nli'
    nli.mkdir()
    for name in mod.PINS['nli']:
        (nli / name).write_bytes(b'invented ' + name.encode())
    return {'docs': docs, 'stratum': stratum, 'planted': planted, 'made': made, 'freeze': freeze, 'order': order,
            'scores': {p: (f, b) for p, f, b in zip(pairs, fwd, bwd)}, 'pairs': pairs, 'keys': keys}


# --- a fake gateway under OOD-04's own client, and a fake torch under its own scorer ------------------------------

class Reply(io.BytesIO):
    status = 200


class Gateway:
    """Stands where urllib's opener stands. ``answer(sentence number, attempt)`` gives the content, or raises."""

    def __init__(self, answer):
        self.answer, self.asked, self.payloads = answer, [], []

    def __call__(self, *handlers):
        return self

    def open(self, req, timeout=None):
        body = json.loads(req.data)
        self.payloads.append((req.full_url, body, timeout))
        user = body['messages'][1]['content']
        found = re.search(r'Number (\d+)\.\n', user)
        number = int(found[1]) if found else 'smoke'
        self.asked.append(number)
        content = self.answer(number, self.asked.count(number))
        data = json.dumps({'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}]}).encode()
        return Reply(data)


def paraphrase(number):
    return f'The invented rewording of sentence number {number} keeps its lantern and its harbour.'


def plain(number, attempt=1):
    return json.dumps({'paraphrase': paraphrase(number)})


class Array:
    def __init__(self, values):
        self.values = values

    def to(self, device):
        return self

    float = detach = cpu = lambda self: self

    def numpy(self):
        return np.asarray(self.values, dtype=np.float32)


class Scorer:
    """The parts of torch and transformers that OOD-04's scorer touches; logits come from ``table``."""

    def __init__(self, table, card='NVIDIA GeForce RTX 3090', bf16=True, cuda=True):
        self.table, self.batches, self.loaded = table, [], []
        nothing = lambda *a, **k: None
        torch = types.ModuleType('torch')
        torch.device = lambda name: types.SimpleNamespace(type=name)
        torch.no_grad = contextlib.nullcontext
        torch.autocast = lambda *a, **k: contextlib.nullcontext()
        torch.bfloat16, torch.float16, torch.float32 = 'bf16', 'f16', 'f32'
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: cuda, is_bf16_supported=lambda: bf16, get_device_name=lambda d: card,
            empty_cache=nothing, reset_peak_memory_stats=nothing, synchronize=nothing,
            max_memory_allocated=lambda d: 2 ** 20)
        transformers = types.ModuleType('transformers')
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=self.tokenizer)
        transformers.AutoModelForSequenceClassification = types.SimpleNamespace(from_pretrained=self.model)
        self.modules = {'torch': torch, 'transformers': transformers}

    def tokenizer(self, folder, local_files_only):
        assert local_files_only
        return lambda first, second, **kw: {'input_ids': Array(list(zip(first, second))), 'attention_mask': Array([])}

    def model(self, folder, local_files_only):
        assert local_files_only
        self.loaded.append(folder)

        def run(input_ids, attention_mask):
            self.batches.append(input_ids.values)
            return types.SimpleNamespace(logits=Array([self.logits(p) for p in input_ids.values]))
        run.to = lambda device: run
        run.eval = lambda: None
        run.config = types.SimpleNamespace(id2label={0: 'entailment', 1: 'neutral', 2: 'contradiction'})
        return run

    def logits(self, pair):
        if pair == mv117.POLARITY_ENTAILED_PAIR:
            return 5, 0, -5
        if pair == mv117.POLARITY_CONTRADICTED_PAIR:
            return -5, 0, 5
        return self.table[pair], -20, 0


_STORED = {}


class World(unittest.TestCase):
    """The invented OOD-04 and OOD-06 folders, the pins changed to them, and an empty output folder."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        if not _STORED:
            keep = Path(tempfile.mkdtemp())
            unittest.addModuleCleanup(shutil.rmtree, keep)
            _STORED.update(root=keep, data=make_stored(keep))
        for name in ('ood04', 'ood06', 'nli'):
            shutil.copytree(_STORED['root'] / name, self.root / name)
        self.data = _STORED['data']
        self.at = mod.Paths(out=self.root / 'out', ood04=self.root / 'ood04', ood06=self.root / 'ood06',
                            nli=self.root / 'nli', record=self.root / 'record.json')
        self.pin()
        self.patch(mod, 'OOD04_FREEZE', self.data['freeze'])
        self.number = {it['item_id']: int(it['item_id'][-4:]) for it in self.data['planted']}
        self.answers = {}
        self.gateway = Gateway(lambda n, k: self.answers.get(n, plain)(n, k))
        self.patch(slow.urllib.request, 'build_opener', self.gateway)
        self.new = {}  # (forward, backward) score of the paraphrase of a sentence number; 8.0 where none is set
        self.scorer = Scorer({})

    def patch(self, target, name, value):
        patcher = mock.patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def pin(self):
        folders = {'ood04': self.at.ood04, 'ood06': self.at.ood06, 'nli': self.at.nli}
        self.patch(mod, 'PINS', {g: {f: sha(folders[g] / f) for f in files} for g, files in mod.PINS.items()})

    def refuses(self, words, call, *args, **kw):
        with self.assertRaises(SystemExit) as caught:
            call(*args, **kw)
        self.assertIn(words, str(caught.exception))

    def generate(self, model=GEMMA, merged=lambda record: True):
        with mock.patch.dict(os.environ, {'GQ_MODEL': model}):
            return mod.generate(model, self.at, merged=merged)

    def table(self):
        table = {}
        for (a, b), (f, r) in self.data['scores'].items():
            table[a, b], table[b, a] = f, r
        for it in self.data['planted']:
            n = self.number[it['item_id']]
            for text in (paraphrase(n), paraphrase(n) + ' Again.'):
                table[it['first_text'], text], table[text, it['first_text']] = self.new.get(n, (8.0, 8.0))
        return table

    def score(self, **kw):
        self.scorer.table = self.table()
        with mock.patch.dict(sys.modules, self.scorer.modules):
            return mod.score(self.at, merged=lambda record: True, **kw)

    def evaluate(self):
        return mod.evaluate(self.at, merged=lambda record: True)

    def all_of_it(self):
        mod.freeze(self.at)
        self.generate()
        self.score()
        return self.evaluate()

    def journal(self, family='gemma'):
        return self.at.out / f'paraphrases_{family}.jsonl'

    def rows(self, family='gemma'):
        return [json.loads(x) for x in self.journal(family).read_text().splitlines()]


# --- the reading --------------------------------------------------------------------------------------------------

class ReadingTests(unittest.TestCase):
    def test_every_reading_at_and_around_its_bars_in_the_order_of_the_row(self):
        up, down = (lambda x: math.nextafter(x, 1)), (lambda x: math.nextafter(x, -1))
        for accepted, recall, low, high, want in (
                (199, 1.0, 0.0, 0.1, TOO_FEW), (0, None, None, None, TOO_FEW), (199, 0.1, -0.9, -0.8, TOO_FEW),
                (200, 0.80, up(-0.10), 0.0, HOLDS), (240, 1.0, 0.0, 0.1, HOLDS),
                (200, 0.80, -0.10, 0.0, OPEN), (200, 0.95, down(-0.10), -0.05, OPEN),
                (200, down(0.80), 0.0, 0.1, FAILS), (200, down(0.80), -0.3, 0.1, FAILS),
                (200, 0.80, -0.3, down(-0.10), FAILS), (200, 0.80, -0.3, -0.10, OPEN), (240, 0.0, -1.0, -0.9, FAILS)):
            with self.subTest(accepted=accepted, recall=recall, low=low, high=high):
                self.assertEqual(mod.reading(accepted, recall, low, high), want)

    def test_a_figure_that_is_no_number_refuses(self):
        for bad in (None, math.nan, math.inf, True, '0.9'):
            for k in range(3):
                figures = [0.9, -0.05, 0.05]
                figures[k] = bad
                with self.subTest(figures=figures), self.assertRaises(SystemExit):
                    mod.reading(240, *figures)
        for bad in (True, 241, -1, 200.0):
            with self.subTest(accepted=bad), self.assertRaises(SystemExit):
                mod.reading(bad, 0.9, -0.05, 0.05)

    def test_the_numbers_of_the_row(self):
        self.assertEqual((mod.CUTOFF, mod.MIN_ACCEPTED, mod.RECALL_BAR, mod.MARGIN), (5.5625, 200, 0.80, 0.10))
        self.assertEqual((mod.DRAWS, mod.SEED), (2000, ood06.BOOT_SEED))
        self.assertEqual(mod.FAMILIES, {'gemma': GEMMA, 'granite': GRANITE})
        self.assertEqual(mod.DECIDES, 'gemma')


# --- step 1 -------------------------------------------------------------------------------------------------------

class FreezeTests(World):
    def test_a_second_freeze_is_byte_identical_and_verifies(self):
        mod.freeze(self.at)
        first = (self.at.out / 'freeze.json').read_bytes(), self.at.record.read_bytes()
        mod.freeze(self.at)
        self.assertEqual(first, ((self.at.out / 'freeze.json').read_bytes(), self.at.record.read_bytes()))
        got = mod.verify_freeze(self.at)
        self.assertTrue(got['ok'])
        self.assertEqual(got['freeze_sha256'], sha(self.at.out / 'freeze.json'))
        self.assertEqual(json.loads(first[1]), {**json.loads(first[0]), 'freeze_sha256': got['freeze_sha256']})
        self.assertEqual(self.gateway.asked, [])
        self.assertEqual(sorted(p.name for p in self.at.out.iterdir()), ['freeze.json'])

    def test_what_the_freeze_says(self):
        frozen = mod.freeze(self.at)
        stored = frozen['stored']
        self.assertEqual((stored['sentences'], stored['documents'], stored['qwen_pairs'], stored['qwen_hits']),
                         (240, 40, 480, 459))
        self.assertEqual((frozen['requests_sent'], frozen['pairs_scored'], frozen['step2_run']), (0, 0, False))
        rule = frozen['rule']
        self.assertEqual(rule['prompt']['system'], mv117.GENERATE_SYSTEM_PROMPT)
        self.assertEqual(rule['prompt']['user'], mv117.GENERATE_USER_TEMPLATE)
        self.assertEqual(rule['cutoff'], CUT)
        text = self.at.record.read_text()
        for it in self.data['planted'][:20]:
            for private in (it['first_text'], it['item_id'], it['first_heading'], f'"{it["doc"]}"'):
                self.assertNotIn(private, text)

    def test_a_changed_byte_in_any_pinned_file_refuses(self):
        mod.freeze(self.at)
        folders = {'ood04': self.at.ood04, 'ood06': self.at.ood06, 'nli': self.at.nli}
        files = [folders[g] / f for g, names in mod.PINS.items() for f in names]
        self.assertEqual(len(files), 11)
        for path in [*files, self.at.out / 'freeze.json', self.at.record]:
            whole = path.read_bytes()
            for k in (0, len(whole) // 2, len(whole) - 1):
                with self.subTest(path=path.name, byte=k):
                    path.write_bytes(whole[:k] + bytes([whole[k] ^ 1]) + whole[k + 1:])
                    with self.assertRaises(SystemExit):
                        mod.verify_freeze(self.at)
            path.unlink()
            with self.subTest(path=path.name, missing=True), self.assertRaises(SystemExit):
                mod.verify_freeze(self.at)
            path.write_bytes(whole)
        self.assertTrue(mod.verify_freeze(self.at)['ok'])

    def test_a_changed_byte_in_any_code_file_refuses(self):
        tree = self.root / 'tree'
        for rel in mod.CODE_FILES:
            (tree / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, tree / rel)
        self.patch(mod, 'REPO', tree)
        mod.freeze(self.at)
        for rel in mod.CODE_FILES:
            path = tree / rel
            whole = path.read_bytes()
            path.write_bytes(whole + b'#')
            with self.subTest(rel=rel):
                self.refuses('code_sha256', mod.verify_freeze, self.at)
            path.write_bytes(whole)
        self.assertTrue(mod.verify_freeze(self.at)['ok'])

    def test_a_changed_rule_refuses(self):
        mod.freeze(self.at)
        for target, name, value in ((mod, 'TOLERANCE', 0.5), (mod, 'CUTOFF', 5.5), (mod, 'SEED', 1),
                                    (mod, 'MAX_TOKENS', 1), (mv117, 'GENERATE_SYSTEM_PROMPT', 'Other words.'),
                                    (mv117, 'MAX_ATTEMPTS', 4), (mv117, 'MAX_LENGTH', 128)):
            with self.subTest(name=name), mock.patch.object(target, name, value), self.assertRaises(SystemExit):
                mod.verify_freeze(self.at)

    def test_files_that_do_not_belong(self):
        mod.freeze(self.at)
        (self.at.out / 'notes.txt').write_text('x')
        self.refuses('notes.txt', mod.verify_freeze, self.at)
        (self.at.out / 'notes.txt').unlink()
        self.journal().write_text('')
        self.refuses('step 2', mod.verify_freeze, self.at)
        self.refuses('step 2', mod.freeze, self.at)
        self.assertTrue(mod.verify_freeze(self.at, allow_step2=True)['ok'])

    def test_a_stored_folder_that_is_not_the_premise_refuses(self):
        path = self.at.ood04 / 'generated_qwen4_35b.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        for change in (lambda r: r.pop(), lambda r: r[3].update(valid=False), lambda r: r[3].update(status='error')):
            changed = copy.deepcopy(rows)
            change(changed)
            jsonl(path, changed)
            self.pin()
            with self.subTest(), self.assertRaises(SystemExit):
                mod.freeze(self.at)
        jsonl(path, rows)
        manifest = self.at.ood04 / 'pairs_manifest.json'
        text = manifest.read_text()
        changed = json.loads(text)
        changed['query_order'].append(self.data['planted'][0]['item_id'])
        manifest.write_text(json.dumps(changed))
        self.pin()
        self.refuses('240 planted', mod.freeze, self.at)
        manifest.write_text(text)
        table = self.at.ood04 / 'fast_scores.npz'
        whole = table.read_bytes()
        columns = dict(np.load(table))
        missed = int(np.argmin(np.where(np.char.find(columns['pair_keys'], 'qwen') > 0,
                                        columns['deberta_nli_bidir_min'], 99)))
        for words, change in (('lower of its two', lambda c: c['deberta_nli_fwd'].__setitem__(missed, -9.0)),
                              ('two scored', lambda c: c.update({k: np.delete(v, missed) for k, v in c.items()
                                                                 if v.shape}))):
            changed = copy.deepcopy(columns)
            change(changed)
            np.savez(table, **changed)
            self.pin()
            self.refuses(words, mod.freeze, self.at)
        table.write_bytes(whole)
        results = self.at.ood06 / 'results.json'
        whole = json.loads(results.read_text())
        for change in (lambda r: r['cutoffs']['deberta_nli_bidir_min'].update(cutoff=5.5),
                       lambda r: r['arms']['deberta_nli_bidir_min']['all']['recall_paraphrase'].update(n_correct=458)):
            changed = copy.deepcopy(whole)
            change(changed)
            results.write_text(json.dumps(changed))
            self.pin()
            with self.subTest(), self.assertRaises(SystemExit):
                mod.freeze(self.at)


# --- generate -----------------------------------------------------------------------------------------------------

class GenerateTests(World):
    def setUp(self):
        super().setUp()
        mod.freeze(self.at)

    def test_every_sentence_is_asked_once_with_the_stored_prompt(self):
        got = self.generate()
        order = [self.number[i] for i in self.data['order'] if i in self.number]
        self.assertEqual(self.gateway.asked, ['smoke', 'smoke', *order])
        self.assertEqual((got['asked'], got['accepted'], got['requests_sent']), (240, 240, 242))
        by_number = {self.number[it['item_id']]: it for it in self.data['planted']}
        for number, (url, body, timeout) in list(zip(self.gateway.asked, self.gateway.payloads))[2:]:
            it = by_number[number]
            self.assertEqual(url, 'http://127.0.0.1:9/v1/chat/completions')
            self.assertEqual((body['model'], body['temperature'], body['max_tokens'], timeout), (GEMMA, 0.0, 2048, 600.0))
            self.assertEqual(body['messages'], [
                {'role': 'system', 'content': mv117.GENERATE_SYSTEM_PROMPT},
                {'role': 'user', 'content': mv117.GENERATE_USER_TEMPLATE.format(
                    source_heading=it['first_heading'], target_heading=it['second_heading'],
                    source_text=it['first_text'])}])
            self.assertEqual(body['response_format']['json_schema'], mv117.GENERATE_JSON_SCHEMA)
        self.assertEqual([r['item_id'] for r in self.rows()], [i for i in self.data['order'] if i in self.number])
        self.assertEqual({(r['status'], r['model'], r['lease_id']) for r in self.rows()}, {('accepted', GEMMA, 'invented')})

    def test_a_rejected_paraphrase_is_counted_with_its_check_and_never_asked_for_again(self):
        a, b, c, d = [self.number[it['item_id']] for it in self.data['planted'][:4]]
        text = {self.number[it['item_id']]: it['first_text'] for it in self.data['planted']}
        self.answers = {a: lambda n, k: json.dumps({'paraphrase': text[a].upper()}),
                        b: lambda n, k: json.dumps({'paraphrase': 'Two words'}),
                        c: lambda n, k: json.dumps({'paraphrase': 'word ' * 60}),
                        d: lambda n, k: 'no object here'}
        got = self.generate()
        self.assertEqual((got['asked'], got['accepted'], got['rejected'], got['no_usable_reply']), (240, 236, 3, 1))
        self.assertEqual(got['rejected_by'], {'empty_paraphrase': 0, 'identical_to_source': 1, 'too_few_words': 1,
                                              'length_ratio_out_of_bounds': 2})
        self.assertEqual([self.gateway.asked.count(n) for n in (a, b, c, d)], [1, 1, 1, 3])
        self.assertEqual(self.generate()['requests_sent'], 0)
        self.assertEqual([self.gateway.asked.count(n) for n in (a, b, c, d)], [1, 1, 1, 3])

    def test_a_usable_reply_at_the_second_attempt_counts(self):
        n = self.number[self.data['planted'][0]['item_id']]
        self.answers = {n: lambda n, k: plain(n) if k == 2 else '{}'}
        with mock.patch.object(mod.time, 'sleep') as slept:
            self.assertEqual(self.generate()['accepted'], 240)
        self.assertEqual(slept.mock_calls, [mock.call(1)])
        self.assertEqual([r['attempts'] for r in self.rows() if r['item_id'].endswith(f'{n:04d}')], [2])

    def test_a_gateway_that_does_not_answer_stops_the_run_and_the_same_command_goes_on(self):
        order = [self.number[i] for i in self.data['order'] if i in self.number]

        def gone(n, k):
            raise OSError('no route')
        self.answers = {order[50]: gone}
        with mock.patch.object(mod.time, 'sleep') as slept:
            self.refuses('no reply', self.generate)
        self.assertEqual(slept.mock_calls, [mock.call(1), mock.call(2)])
        self.assertEqual(len(self.rows()), 50)
        self.assertEqual(self.gateway.asked.count(order[50]), 3)
        before = self.journal().read_bytes()
        self.answers, self.gateway.asked = {}, []
        self.assertEqual(self.generate()['accepted'], 240)
        self.assertEqual(self.gateway.asked, ['smoke', 'smoke', *order[50:]])
        self.assertTrue(self.journal().read_bytes().startswith(before))

    def test_a_reply_that_came_once_makes_the_sentence_final_though_the_gateway_fails_after_it(self):
        n = self.number[self.data['planted'][0]['item_id']]

        def once(n, k):
            if k > 1:
                raise OSError('no route')
            return 'not an object'
        self.answers = {n: once}
        self.assertEqual(self.generate()['no_usable_reply'], 1)

    def test_a_half_written_last_line_is_asked_again(self):
        self.generate()
        whole = self.journal().read_bytes()
        lines = whole.splitlines(keepends=True)
        for cut in (b''.join(lines[:100]) + lines[100][:25], b''.join(lines[:100]) + lines[100][:-1]):
            self.journal().write_bytes(cut)
            self.gateway.asked = []
            self.assertEqual(self.generate()['accepted'], 240)
            self.assertEqual(len(self.gateway.asked), 2 + 140)
            self.assertEqual([r['item_id'] for r in self.rows()], [json.loads(x)['item_id'] for x in lines])

    def test_a_smoke_question_without_a_usable_reply_stops_before_any_sentence(self):
        self.answers = {'smoke': lambda n, k: 'nothing'}
        self.refuses('smoke', self.generate)
        self.assertEqual(set(self.gateway.asked), {'smoke'})
        self.assertFalse(self.journal().exists() and self.journal().read_bytes())

    def test_refusals_before_any_request(self):
        self.refuses('origin/main', self.generate, merged=lambda record: False)
        for model in ('c2.qwen3.8-27b-hq', 'gemma-26b', 'c0.gemma-26b', 'c2.gemma-26b-gguf', ''):
            self.refuses('model', self.generate, model)
        with mock.patch.dict(os.environ, {'GQ_MODEL': GRANITE}):
            self.refuses('GQ_MODEL', mod.generate, GEMMA, self.at, merged=lambda record: True)
        with mock.patch.dict(os.environ):
            del os.environ['GQ_LEASE_ID']
            os.environ.pop('GQ_LEASE', None)
            self.refuses('lease', self.generate)
        with open(self.at.ood04 / 'pairs_manifest.json', 'a') as f:
            f.write(' ')
        self.refuses('refused', self.generate)
        self.assertEqual(self.gateway.asked, [])

    def test_a_journal_that_was_changed_refuses(self):
        self.generate()
        rows = self.rows()

        def twice(r):
            r[5] = r[6]
        for change in (twice, lambda r: r[5].update(item_id='ood04_A_9999'), lambda r: r[5].update(freeze_sha256='0'),
                       lambda r: r[5].update(model=GRANITE), lambda r: r[5].update(status='rejected'),
                       lambda r: r[5].update(paraphrase='Two words'), lambda r: r[5].update(paraphrase=None)):
            changed = copy.deepcopy(rows)
            change(changed)
            jsonl(self.journal(), changed)
            with self.subTest():
                self.refuses('paraphrases_gemma.jsonl', self.generate)
                self.refuses('paraphrases_gemma.jsonl', self.score)
        lines = self.journal().read_text().split('\n')
        for line in ('{"item_id": ', '[]', '{}'):
            self.journal().write_text('\n'.join([*lines[:5], line, *lines[6:]]))
            with self.subTest(line=line):
                self.refuses('paraphrases_gemma.jsonl', self.generate)

    def test_two_runs_at_once_refuse(self):
        inner = []

        def again(n, k):
            if not inner:
                inner.append(1)
                self.refuses('another run', self.generate)
            return plain(n)
        self.answers = {self.number[self.data['planted'][0]['item_id']]: again}
        self.assertEqual(self.generate()['accepted'], 240)

    def test_a_broken_refusal_still_reaches_nobody(self):
        """The real client, the live gateway's address, every refusal switched off: each request dies at the socket."""
        live = f'http://{slow.ALLOWED_REMOTE_HOST}:{slow.ALLOWED_GATEWAY_PORT}'
        REACHED.clear()
        with mock.patch.dict(os.environ, {'LLAMASWAP_URL': live}), \
                mock.patch.object(slow.urllib.request, 'build_opener', REAL_OPENER), \
                mock.patch.object(mod, 'start', lambda *a, **k: sha(self.at.out / 'freeze.json')), \
                mock.patch.object(slow, 'check_url', lambda *a, **k: None):
            self.refuses('no reply', mod.generate, GEMMA, self.at)
        self.assertEqual(len(REACHED), 3)  # the three attempts of the first smoke question, all blocked
        self.assertEqual(self.gateway.asked, [])
        self.assertFalse(self.journal().exists() and self.journal().read_bytes())


# --- score --------------------------------------------------------------------------------------------------------

class ScoreTests(World):
    def setUp(self):
        super().setUp()
        mod.freeze(self.at)

    def test_the_stored_pairs_go_first_in_their_stored_batches(self):
        self.generate()
        self.score()
        sides = [p for a, b in self.data['pairs'] for p in ((a, b), (b, a))]
        want = [sides[i:i + 32] for i in range(0, len(sides), 32)]
        self.assertEqual(self.scorer.batches[1:1 + len(want)], want)
        got = json.loads((self.at.out / 'scores.json').read_text())
        self.assertEqual(len(got['control']['fwd']), 828)
        self.assertEqual(got['families']['gemma']['items'], [i for i in self.data['order'] if i in self.number])
        self.assertEqual(self.scorer.loaded, [str(self.at.nli)] * 2)

    def test_only_accepted_paraphrases_are_scored_and_the_lower_side_counts(self):
        a, b, c = [self.number[it['item_id']] for it in self.data['planted'][:3]]
        self.answers = {a: lambda n, k: json.dumps({'paraphrase': 'Two words'})}
        self.new = {b: (CUT, 9.0), c: (9.0, math.nextafter(CUT, 0))}
        self.generate()
        # the fake passes float32 on, as the real scorer does, so the score under the cut-off is a float32 step away
        self.new[c] = (9.0, float(np.nextafter(np.float32(CUT), np.float32(0))))
        self.score()
        got = json.loads((self.at.out / 'scores.json').read_text())['families']['gemma']
        self.assertEqual(len(got['items']), 239)
        self.assertNotIn(a, [self.number[i] for i in got['items']])
        result = self.evaluate()['families']['gemma']
        self.assertEqual(result['figures']['all']['recall']['numerator'], 238)
        self.assertEqual(result['figures']['all']['recall']['denominator'], 239)

    def test_refusals(self):
        self.refuses('240', self.score)
        self.generate()
        for scorer in (Scorer({}, card='NVIDIA RTX A2000 12GB'), Scorer({}, bf16=False), Scorer({}, cuda=False)):
            self.scorer = scorer
            self.refuses('needs', self.score)
            self.assertEqual(scorer.loaded, [])
        self.scorer = Scorer({})
        with mock.patch.dict(os.environ):
            del os.environ['GQ_LEASE_ID']
            os.environ.pop('GQ_LEASE', None)
            self.refuses('lease', self.score)
        self.refuses('origin/main', mod.score, self.at, merged=lambda record: False)
        self.score()
        self.refuses('already', self.score)

    def test_an_unfinished_journal_of_the_deciding_family_refuses_and_of_the_other_does_not(self):
        self.generate()
        self.generate(GRANITE)
        whole = self.journal().read_bytes()
        self.journal().write_bytes(b''.join(whole.splitlines(keepends=True)[:239]))
        self.refuses('239 of 240', self.score)
        self.journal().write_bytes(whole)
        whole = self.journal('granite').read_bytes().splitlines(keepends=True)
        self.journal('granite').write_bytes(b''.join(whole[:100]) + whole[100][:30])
        self.score()
        result = self.evaluate()
        self.assertEqual(result['families']['granite'], {'decides': 'nothing', 'scored': False, 'asked': 100})
        self.assertEqual(result['reading'], HOLDS)


# --- evaluate -----------------------------------------------------------------------------------------------------

def percentile(values, q):
    v = sorted(values)
    k = (len(v) - 1) * q / 100
    lo = math.floor(k)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (k - lo)


def reference(sentences, docs, stratum):
    """From the row: recall, the stored recall on the same sentences and their difference, by plain loops.

    ``sentences``: (document, new score, the two stored scores) of the accepted paraphrases."""
    out = {}
    for scope in ('all', 'stem_arxiv', 'gutenberg_prose'):
        inside = [d for d in docs if scope in ('all', stratum[d])]
        of = {d: [(new >= 5.5625, sum(s >= 5.5625 for s in old) / 2) for doc, new, old in sentences if doc == d]
              for d in inside}

        def three(chosen):
            rows = [r for d in chosen for r in of[d]]
            new, old = sum(a for a, _ in rows) / len(rows), sum(b for _, b in rows) / len(rows)
            return new, old, new - old
        draws = np.random.default_rng(606100).integers(0, len(inside), size=(2000, len(inside)))
        sampled = [three([inside[k] for k in row]) for row in draws]
        out[scope] = {name: (three(inside)[i], percentile([s[i] for s in sampled], 2.5),
                             percentile([s[i] for s in sampled], 97.5))
                      for i, name in enumerate(('recall', 'qwen_recall', 'difference'))}
    return out


def row_reading(accepted, figures):
    recall, (_, low, high) = figures['recall'][0], figures['difference']
    if accepted < 200:
        return TOO_FEW
    if recall >= 0.8 and low > -0.1:
        return HOLDS
    return FAILS if recall < 0.8 or high < -0.1 else OPEN


class EvaluateTests(World):
    def against_the_reference(self, misses, rejected, want):
        rng = random.Random(f'{misses} {rejected}')
        numbers = list(self.number.values())
        out = set(rng.sample(numbers, rejected))
        # misses gather in some documents, so that the interval is wide
        by_doc = sorted((n for n in numbers if n not in out), key=lambda n: (n // 60, rng.random()))
        self.new = {n: (float(rng.randint(-8, 5)), 8.0) for n in by_doc[:misses]}
        self.answers = {n: (lambda n, k: json.dumps({'paraphrase': 'Two words'})) for n in out}
        result = self.all_of_it()
        stored = {}
        for key, pair in zip(self.data['keys'], self.data['pairs']):
            stored.setdefault(key.split('::')[0], []).append(min(self.data['scores'][pair]))
        rows = [(it['doc'], min(self.new.get(self.number[it['item_id']], (8.0, 8.0))), stored[it['item_id']])
                for it in self.data['planted'] if self.number[it['item_id']] not in out]
        ref = reference(rows, self.data['docs'], self.data['stratum'])
        figures = result['families']['gemma']['figures']
        for scope, cells in ref.items():
            for name, (point, low, high) in cells.items():
                cell = figures[scope][name]
                for key, value in (('point', point), ('ci_lo', low), ('ci_hi', high)):
                    self.assertAlmostEqual(cell[key], value, delta=1e-12, msg=f'{scope} {name} {key}')
        self.assertEqual(result['reading'], row_reading(240 - rejected, ref['all']))
        self.assertEqual(result['reading'], want)
        return result

    def test_holds_against_the_reference(self):
        result = self.against_the_reference(12, 7, HOLDS)
        self.assertEqual(result['families']['gemma']['counts']['rejected'], 7)

    def test_does_not_hold_against_the_reference(self):
        self.against_the_reference(60, 0, FAILS)

    def test_not_decided_against_the_reference(self):
        self.against_the_reference(30, 0, OPEN)

    def test_too_few_against_the_reference(self):
        self.against_the_reference(0, 41, TOO_FEW)

    def test_the_reading_is_taken_over_all_documents_and_not_over_arxiv_alone(self):
        books = [self.number[it['item_id']] for it in self.data['planted']
                 if self.data['stratum'][it['doc']] == 'gutenberg_prose']
        self.assertEqual(len(books), 60)
        self.new = {n: (-1.0, 8.0) for n in books[:55]}
        result = self.all_of_it()
        figures = result['families']['gemma']['figures']
        self.assertEqual(figures['stem_arxiv']['recall']['point'], 1.0)
        self.assertEqual(figures['all']['recall']['numerator'], 185)
        self.assertEqual(result['reading'], FAILS)

    def test_two_hundred_accepted_are_enough(self):
        self.against_the_reference(0, 40, HOLDS)

    def test_the_same_draws_serve_both_families_and_every_scope_has_its_own_documents(self):
        seen = []
        real = ood06._doc_bootstrap_counts

        def counts(*args):
            seen.append(args)
            return real(*args)
        mod.freeze(self.at)
        self.generate()
        self.generate(GRANITE)
        self.score()
        with mock.patch.object(ood06, '_doc_bootstrap_counts', counts):
            result = self.evaluate()
        self.assertEqual(seen, [(40, 2000, 606100), (30, 2000, 606100), (10, 2000, 606100)] * 2)
        # the stored recall over all 480 is OOD-06's where nothing was rejected
        self.assertEqual(result['families']['gemma']['figures']['all']['qwen_recall']['numerator'], 459)

    def test_the_second_family_decides_nothing(self):
        mod.freeze(self.at)
        self.generate()
        self.generate(GRANITE)
        self.score()
        alone = self.evaluate()
        # Granite's paraphrases all miss: a new folder, the same Gemma
        shutil.rmtree(self.at.out)
        mod.freeze(self.at)
        self.generate()
        self.answers = {n: (lambda n, k: json.dumps({'paraphrase': paraphrase(n) + ' Again.'}))
                        for n in self.number.values()}
        self.generate(GRANITE)
        table = self.table()
        for it in self.data['planted']:
            text = paraphrase(self.number[it['item_id']]) + ' Again.'
            table[it['first_text'], text] = -5.0
        with mock.patch.object(self, 'table', lambda: table):
            self.score()
        result = self.evaluate()
        self.assertEqual(result['families']['granite']['figures']['all']['recall']['point'], 0)
        self.assertEqual(result['families']['granite']['decides'], 'nothing')
        self.assertNotIn('reading', result['families']['granite'])
        self.assertEqual(result['reading'], HOLDS)
        self.assertEqual(result['families']['gemma'], alone['families']['gemma'])

    def test_a_rescored_stored_pair_outside_the_tolerance_refuses(self):
        mod.freeze(self.at)
        self.generate()
        self.score()
        path = self.at.out / 'scores.json'
        whole = json.loads(path.read_text())
        place = {k: i for i, k in enumerate(self.data['keys'])}
        qwen = place[next(k for k in self.data['keys'] if k.endswith('qwen38_27b'))]
        natural = place[next(k for k in self.data['keys'] if k.endswith('natural'))]
        for side in ('fwd', 'bwd'):
            for move, passes in ((0.2499, True), (-0.2499, True), (0.2501, False), (-0.2501, False)):
                changed = copy.deepcopy(whole)
                changed['control'][side][qwen] += move
                path.write_text(json.dumps(changed))
                with self.subTest(side=side, move=move):
                    if passes:
                        self.assertAlmostEqual(self.evaluate()['control']['largest_gap_qwen'], 0.2499, delta=1e-5)
                        (self.at.out / 'results.json').unlink()
                    else:
                        self.refuses('tolerance', self.evaluate)
                        self.assertFalse((self.at.out / 'results.json').exists())
        changed = copy.deepcopy(whole)
        changed['control']['fwd'][natural] += 3
        path.write_text(json.dumps(changed))
        self.assertAlmostEqual(self.evaluate()['control']['largest_gap_natural'], 3, delta=1e-5)

    def test_a_scorer_that_turns_the_pair_round_refuses(self):
        mod.freeze(self.at)
        self.generate()
        table = {(b, a): v for (a, b), v in self.table().items()}
        with mock.patch.object(self, 'table', lambda: table):
            self.score()
        self.refuses('tolerance', self.evaluate)

    def test_scores_that_do_not_fit_refuse(self):
        mod.freeze(self.at)
        self.refuses('scores.json', self.evaluate)
        self.generate()
        self.score()
        path = self.at.out / 'scores.json'
        whole = json.loads(path.read_text())
        for change in (lambda s: s.update(freeze_sha256='0'), lambda s: s['control']['fwd'].pop(),
                       lambda s: s['control'].update(fwd=[math.nan] * 828),
                       lambda s: s['families']['gemma']['fwd'].pop(),
                       lambda s: s['families']['gemma']['items'].reverse(),
                       lambda s: s['families']['gemma']['bwd'].__setitem__(0, math.inf),
                       lambda s: s['families']['gemma'].update(journal_sha256='0'), lambda s: s['families'].pop('gemma')):
            changed = copy.deepcopy(whole)
            change(changed)
            path.write_text(json.dumps(changed))
            with self.subTest(), self.assertRaises(SystemExit):
                self.evaluate()
            self.assertFalse((self.at.out / 'results.json').exists())
        path.write_text(json.dumps(whole))
        with mock.patch.object(mod, 'NUMPY', '0.0'):
            self.refuses('numpy', self.evaluate)
        self.refuses('origin/main', mod.evaluate, self.at, merged=lambda record: False)
        first = self.evaluate()
        self.assertEqual(first, json.loads((self.at.out / 'results.json').read_text()))
        self.refuses('already', self.evaluate)

    def test_what_stands_beside(self):
        self.new = {self.number[self.data['planted'][0]['item_id']]: (1.0, 2.0)}
        result = self.all_of_it()
        gemma = result['families']['gemma']
        stored = json.loads((self.at.ood06 / 'results.json').read_text())['arms']['deberta_nli_bidir_min']
        self.assertEqual(result['stored_negatives_as_ood06_reported_them'], {
            s: {m: stored[s][m] for m in ('recap_specificity', 'topical_overlap_specificity')} for s in stored})
        self.assertEqual(gemma['score']['new']['0'], 1.0)
        self.assertEqual(gemma['score']['new']['50'], 8.0)
        low = [min(v) for k, v in zip(self.data['keys'], self.data['scores'].values()) if 'qwen' in k]
        for q in (0, 5, 25, 50, 75, 95, 100):
            self.assertAlmostEqual(gemma['score']['qwen'][str(q)], percentile(low, q), delta=1e-12)
        self.assertEqual(set(gemma['word_overlap']), {'new', 'qwen'})

    def test_the_figures_beside_are_of_the_accepted_sentences_of_their_own_family(self):
        """Word overlap with the source and the score of Qwen, against values computed here."""
        planted = self.data['planted']
        low = {}
        for key, pair in zip(self.data['keys'], self.data['pairs']):
            low.setdefault(key.split('::')[0], []).append(min(self.data['scores'][pair]))
        # each family loses other sentences, and those Gemma loses hold the highest stored scores
        ranked = sorted(planted, key=lambda it: -max(low[it['item_id']]))
        out = {'gemma': {it['item_id'] for it in ranked[:30]}, 'granite': {it['item_id'] for it in ranked[-12:]}}
        mod.freeze(self.at)
        for family, model in (('gemma', GEMMA), ('granite', GRANITE)):
            self.answers = {self.number[i]: (lambda n, k: json.dumps({'paraphrase': 'Two words'})) for i in out[family]}
            self.generate(model)
        self.score()
        families = self.evaluate()['families']

        def words(text):  # the invented texts hold no other mark than the full stop
            return set(text.lower().replace('.', ' ').split())

        def shared(a, b):
            return len(words(a) & words(b)) / len(words(a) | words(b))
        for family in ('gemma', 'granite'):
            kept = [it for it in planted if it['item_id'] not in out[family]]
            want = {('word_overlap', 'new'): [shared(it['first_text'], paraphrase(self.number[it['item_id']]))
                                              for it in kept],
                    ('word_overlap', 'qwen'): [shared(it['first_text'], made[it['item_id']])
                                               for it in kept for made in self.data['made'].values()],
                    ('score', 'qwen'): [x for it in kept for x in low[it['item_id']]]}
            self.assertEqual(families[family]['figures']['all']['recall']['denominator'], len(kept))
            for (figure, side), values in want.items():
                self.assertGreater(len(set(values)), 5)
                for q in (0, 5, 25, 50, 75, 95, 100):
                    with self.subTest(family=family, figure=figure, side=side, q=q):
                        self.assertAlmostEqual(families[family][figure][side][str(q)], percentile(values, q), delta=1e-12)

    def test_word_overlap(self):
        self.assertEqual(mod.word_overlap('The cat, the DOG.', 'the dog (and) a cat'), 3 / 5)
        self.assertEqual(mod.word_overlap('Rate 3.5', 'rate 3.5!'), 1.0)
        self.assertEqual(mod.word_overlap('one two', 'three'), 0.0)
        self.assertEqual(mod.word_overlap('Größe naïve', 'größe'), 0.5)

    def test_no_paraphrase_at_all_is_too_few(self):
        self.answers = {n: (lambda n, k: json.dumps({'paraphrase': 'Two words'})) for n in self.number.values()}
        result = self.all_of_it()
        self.assertEqual(result['reading'], TOO_FEW)
        self.assertIsNone(result['families']['gemma']['figures']['all']['recall']['point'])


# --- pins, commands, the real folder ------------------------------------------------------------------------------

class WholeTests(World):
    def test_every_repository_file_that_runs_is_pinned(self):
        used, functions = set(), set()
        watch, tool = sys.monitoring, 4

        def started(code, offset):
            used.add(code.co_filename)
            functions.add(code.co_qualname)
            return watch.DISABLE
        watch.use_tool_id(tool, 'files that run')
        watch.register_callback(tool, watch.events.PY_START, started)
        watch.restart_events()
        watch.set_events(tool, watch.events.PY_START)
        try:
            self.all_of_it()
        finally:
            watch.set_events(tool, 0)
            watch.free_tool_id(tool)
        ran = {f for f in repository_files(used) if not f.startswith('tests/')}
        self.assertLessEqual({'_LocalVerifierClient.chat_json', '_score_bidir_and_benchmark_model', 'validate_paraphrase',
                              '_select_torch_device', '_doc_bootstrap_counts', '_cell', 'check_nli_polarity_logits',
                              'check_url', 'guard_sockets'}, functions)
        self.assertEqual(ran - set(mod.CODE_FILES), set())
        for rel in mod.CODE_FILES:
            self.assertTrue((REPO / rel).is_file(), rel)

    def test_no_stage_but_generate_connects(self):
        mod.freeze(self.at)
        self.generate()
        REACHED.clear()

        def calls(*args, **kw):
            socket.create_connection(('192.0.2.1', 443), timeout=0.01)
        with mock.patch.object(mv117, '_score_bidir_and_benchmark_model', calls), self.assertRaises(PermissionError):
            self.score()
        self.assertEqual(REACHED, [])  # the module's own guard refused before the block of this file
        self.score()
        with mock.patch.object(ood06, '_doc_bootstrap_counts', calls), self.assertRaises(PermissionError):
            self.evaluate()
        self.assertEqual(REACHED, [])

    def test_the_command_line(self):
        where = [x for f in mod.Paths._fields for x in (f'--{f}', str(getattr(self.at, f)))]
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            self.assertEqual(mod.main(['freeze', *where]), 0)
            self.assertEqual(mod.main(['verify-freeze', *where]), 0)
        self.refuses('origin/main', mod.main, ['generate', '--model', GEMMA, *where])
        self.refuses('origin/main', mod.main, ['score', *where])
        self.refuses('origin/main', mod.main, ['evaluate', *where])
        self.generate()
        self.refuses('step 2', mod.main, ['verify-freeze', *where])
        with contextlib.redirect_stdout(shown):
            self.assertEqual(mod.main(['verify-freeze', '--allow-step2-outputs', *where]), 0)
            with mock.patch.object(mod, 'merged_on_main', lambda record: True), \
                    mock.patch.dict(sys.modules, self.scorer.modules):
                self.scorer.table = self.table()
                self.assertEqual(mod.main(['generate', '--model', GEMMA, *where]), 0)
                self.assertEqual(mod.main(['score', *where]), 0)
                self.assertEqual(mod.main(['evaluate', *where]), 0)
        self.assertIn(HOLDS, shown.getvalue())
        for it in self.data['planted'][:20]:
            self.assertNotIn(it['first_text'], shown.getvalue())
            self.assertNotIn(it['item_id'], shown.getvalue())

    def test_merged_means_the_same_bytes_on_origin_main(self):
        repo = self.root / 'repo'
        (repo / 'sub').mkdir(parents=True)
        record = repo / 'sub' / 'record.json'
        record.write_text('one')

        def git(*args):
            subprocess.run(['git', '-c', 'user.name=x', '-c', 'user.email=x@example.invalid', *args], cwd=repo,
                           check=True, capture_output=True)
        git('init', '-q')
        git('add', '.')
        git('commit', '-qm', 'x')
        self.assertFalse(mod.merged_on_main(record))
        git('update-ref', 'refs/remotes/origin/main', 'HEAD')
        self.assertTrue(mod.merged_on_main(record))
        record.write_text('two')
        self.assertFalse(mod.merged_on_main(record))

    def test_the_commands_of_step_2(self):
        commands = mod.step2_commands()
        self.assertEqual(list(commands), ['verify-freeze', 'generate gemma', 'unload gemma', 'generate granite',
                                          'unload granite', 'score', 'evaluate'])
        claim = re.compile(r'^[a-z0-9._-]+(?:#\d+)?(?:=[A-Za-z0-9._:/@+-]+)?(?::\d+(?:\.\d+)?(?:GB|gb|G)?)?$')
        claims = {}
        for name, command in commands.items():
            self.assertEqual(subprocess.run(['bash', '-n', '-c', command]).returncode, 0, name)
            words = shlex.split(command)
            claims[name] = [words[i + 1] for i, w in enumerate(words[:words.index('--')]) if w == '-c']
            for c in claims[name]:
                self.assertRegex(c, claim)
            self.assertIn('embed-write OOD-07', command)
            cap = next((c[4:] for c in claims[name] if c.startswith('cpu:')), '1')
            if not name.startswith('unload'):
                for var in ('OPENBLAS', 'OMP', 'MKL'):
                    self.assertIn(f'{var}_NUM_THREADS={cap} ', command)
        self.assertEqual(claims['generate gemma'], ['llm=c2.gemma-26b'])
        self.assertEqual(claims['generate granite'], ['llm=c2.granite-4.1-30b'])
        self.assertEqual(claims['score'], ['gpu.3090:5GB', 'cpu:2'])
        self.assertIn('--model "$GQ_MODEL"', commands['generate gemma'])
        text = (REPO / 'docs/discovery/ood07-new-paraphraser-r313.md').read_text()
        for command in commands.values():
            self.assertIn(command, text)

    def test_the_run_record_is_the_freeze_of_this_code(self):
        frozen = json.loads(mod.PRODUCTION.record.read_text())
        self.assertEqual(frozen['code_sha256'], mod.code_hashes())
        self.assertEqual(frozen['rule'], json.loads(json.dumps(mod.rule_spec())))
        self.assertEqual(mod.PRODUCTION.out, Path('/work/embed-write/output/public-ood/ood07-r313'))


if __name__ == '__main__':
    unittest.main()
