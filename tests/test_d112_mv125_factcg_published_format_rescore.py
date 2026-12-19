"""Tests for MV-125 Step 1: FactCG re-score of MV-115 and MV-121 in the published input format.

100 % synthetic and offline: no model weights, no tokenizer, no real data. ``torch`` and ``transformers``
are stubs, so the file runs under the plain CPU interpreter with 0 skipped.

The planner amendment before the D-034 audit (supervised round 257) is covered here: ``score`` refuses only
above the authors' 2048 tokens, prompts longer than 512 tokens are counted and reported, and batches are
formed under a fixed bound.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

MODULE = 'experiments.d112_mv125_factcg_published_format_rescore'
DRAWS = 20
TOPICS = ('TOPIC_A', 'TOPIC_B', 'TOPIC_C')
# The claim syntax of /work/gpuqueue/gpuqueue/core.py (CLAIM_RE), copied so the test also runs without that tool.
CLAIM_RE_PARTS = (
    r"^(?P<name>[a-z0-9._-]+)"
    r"(?:#(?P<dev>\d+))?"
    r"(?:=(?P<key>[A-Za-z0-9._:/@+-]+))?"
    r"(?::(?P<amt>\d+(?:\.\d+)?)(?P<unit>GB|gb|G)?)?$"
)
GQ_CORE = Path('/work/gpuqueue/gpuqueue/core.py')
# The freeze this lane delivered first (head 993958ae); the amendment supersedes it and names it.
SUPERSEDED_FREEZE_SHA256 = 'b4cf9748ab5a201569f65a6361926d8fa60d229cc24d60189aa672799b9bd4cd'
SUPERSEDED_HEAD = '993958ae28b278444fd9aad61d57c4a632bf16c0'
# SHA-256 of the canonical JSON of the sections of the superseded freeze that the amendment leaves as they were.
UNCHANGED_SECTION_SHA256 = {
    'published_format': '18abbe9a52ad34f4c1b6fdcb652fc5f19d041b2e6a710828532b7412b187d045',
    'control_check': '9a216eeb457f2ace09cf8beefbfd462583771f017a618ff6eeee55adb9be437c',
    'reuse': '16890dac92d854ecf43a7df34446e88b93dd9a6f1cc1bf51e91eebd49dfec9d2',
    'bootstrap_draws': '81a83544cf93c245178cbc1620030f1123f435af867c79d87135983c52ab39d9',
    'seeds': 'c177b990ad74166b92fec6eb71651ec04beb746c7c9be0772965bd8748ef55f0',
    'verdict_rules': 'be38db1e5d840ed80e2a6e5e50e7ad11c097200548e9676d82f3072443c323b5',
    'upstream_verdict_rules': 'd1a16728c62356f12bcb55237963de87a918bf9657f5e1ee45b1a7e6abefef27',
    'step2_preconditions': '7e6f684fae720afefe3a5f1f33bb9ca7285947dd2c55eae5fc84b0bfc229fc8d',
    'disclaimer': '2712baa71478e67884f9a04ca8b94141d99dcb0db1605e8cd9186f138b4eddbb',
    # evaluation_spec without the key the amendment adds (prompt_length_report)
    'evaluation_spec': 'f56bd121570647b9654130b502a6f1a83163d35af0bdb921b511fa0a9327f807',
    # scoring_spec without latency_spec and without the key the amendment adds (batching)
    'scoring_spec': '09cdcea38f041621e6676b9d852180654a49f06ebcd6992d361baf6fea8b00d5',
    # latency_spec without the key the amendment adds (batches)
    'latency_spec': 'f17c3f60c515aede9e6f5f961bfa35cf439bf4e0c19fdde69dff9ba5ec696e6e',
    'step2_commands': '8f14e57b692b5cd312b40f4e5dbc894aa033cf8cbe5894d9aeb720d92ff2e7ad',
    'step2_outputs': 'f5be857e7a0f5c557930bac424ef961c4e79b26832af9d714f48fb2d120d608c',
    'own_upstream_pins': '1fa02a00b53ac83c5fc270ca11210ed1d9c35c68ccaf6ad0a83362bba1f079f3',
}


def _mod():
    """Imported inside each test, so the tests-first commit reports one failure for each test."""
    return importlib.import_module(MODULE)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_sha(obj: object) -> str:
    text = json.dumps(json.loads(json.dumps(obj)), sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _extra_tokens(text: str) -> int:
    """Synthetic extra length for the stub tokenizer's count of a template prompt: none, 600 or 1,900 tokens."""
    first = hashlib.sha256(text.encode('utf-8')).digest()[0]
    if first < 16:
        return 1900
    if first < 64:
        return 600
    return 0


def _write_opaque(path: Path, tag: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'\x00\xffNOT_PARSEABLE_' + tag.encode('utf-8'))
    return _sha(path)


def _add_own_groups(root: Path, cfg115: dict, cfg121: dict, *, opaque_outputs: bool) -> tuple[Path, dict]:
    """Public-source copy, snapshot extras and (for the blind fixture) opaque stored outputs of both rows."""
    mod = _mod()
    pub = root / 'public-src'
    expected: dict[str, dict[str, str]] = {
        'factcg_public_source': {rel: _write_opaque(pub / rel, f'pub_{rel}') for rel in mod.PUBLIC_SOURCE_FILES},
        'factcg_snapshot_extra': {
            rel: _write_opaque(Path(cfg115['dirs']['factcg_dir']) / rel, f'snap_{rel}')
            for rel in mod.FACTCG_SNAPSHOT_EXTRA_FILES
        },
    }
    if opaque_outputs:
        expected['mv115_outputs'] = {
            rel: _write_opaque(Path(cfg115['out']) / rel, f'o115_{rel}') for rel in mod.MV115_OUTPUT_FILES
        }
        expected['mv121_outputs'] = {
            rel: _write_opaque(Path(cfg121['out']) / rel, f'o121_{rel}') for rel in mod.MV121_OUTPUT_FILES
        }
    else:
        expected['mv115_outputs'] = {rel: _sha(Path(cfg115['out']) / rel) for rel in mod.MV115_OUTPUT_FILES}
        expected['mv121_outputs'] = {rel: _sha(Path(cfg121['out']) / rel) for rel in mod.MV121_OUTPUT_FILES}
    return pub, expected


def _cfg115_from(fx: dict) -> dict:
    return {
        'out': fx['mv115_out'],
        'record_path': fx['record_path'],
        'expected_sha256': fx['expected_sha256'],
        'dirs': {
            k: fx[k] for k in (
                'mv84_dir', 'mv90_results_path', 'mv92_dir', 'mv94_dir', 'mv104_dir', 'mv110_dir', 'mv112_dir',
                'factcg_dir', 'nli_dir',
            )
        },
    }


def _cfg121_from(fx: dict, out: Path, record: Path, fx115: dict) -> dict:
    """MV-121 inputs with the HF snapshots of the MV-115 fixture (both rows name one FactCG snapshot)."""
    expected = dict(fx['expected_sha256'])
    expected['factcg'] = dict(fx115['expected_sha256']['factcg'])
    expected['deberta_nli'] = dict(fx115['expected_sha256']['deberta_nli'])
    return {
        'out': out,
        'record_path': record,
        'expected_sha256': expected,
        'dirs': {
            'mv84_dir': fx['mv84_dir'],
            'mv102_dir': fx['mv102_dir'],
            'mv103_dir': fx['mv103_dir'],
            'mv108_dir': fx['mv108_dir'],
            'mv111_dir': fx['mv111_dir'],
            'factcg_dir': fx115['factcg_dir'],
            'nli_dir': fx115['nli_dir'],
        },
    }


def _build_blind_fixture(root: Path) -> dict:
    """Every upstream file is opaque bytes: a parse attempt anywhere in Step 1 would fail by construction."""
    from tests.test_d112_g05_nli_relocation_placement_rescue import _write_dummy_upstream
    from tests.test_d112_g07_zeroshot_nli_support_rescue import _build_synthetic_mv115_fixture

    fx115 = _build_synthetic_mv115_fixture(root / 'u115', opaque_bytes_for_blindness=True)
    up121 = _write_dummy_upstream(root / 'u121')
    cfg115 = _cfg115_from(fx115)
    cfg121 = _cfg121_from(up121, root / 'u121' / 'mv121-r313', root / 'u121' / 'prereg121.json', fx115)
    pub, expected = _add_own_groups(root, cfg115, cfg121, opaque_outputs=True)
    return {
        'mv115_cfg': cfg115,
        'mv121_cfg': cfg121,
        'public_src_dir': pub,
        'expected_sha256': expected,
    }


# --- Deterministic stub scorer (stands in for the FactCG checkpoint) ----------------------------------------------

def _plain_real_logits(p: str, h: str) -> tuple[float, float]:
    if 'TOPIC_' in p and 'TOPIC_' in h:
        same = any(t in p and t in h for t in TOPICS)
        return (-1.5, 2.5) if same else (1.8, -1.6)
    return (0.0, 3.0 + ((len(p) * 7 + len(h) * 3) % 50) / 25.0)


def _plain_real_score(p: str, h: str) -> float:
    l0, l1 = _plain_real_logits(p, h)
    return float(np.float64(np.float32(l1)) - np.float64(np.float32(l0)))


def _template_real_logits(sensitivity: bool, a: str, b: str) -> tuple[float, float]:
    bump = 0.25 if sensitivity else 0.0
    if 'TOPIC_' in a and 'TOPIC_' in b:
        same = any(t in a and t in b for t in TOPICS)
        return (-2.5, 3.0 + bump) if same else (2.0, -2.0 + bump)
    wa, wb = set(a.lower().split()), set(b.lower().split())
    jac = len(wa & wb) / float(max(1, len(wa | wb)))
    return (0.0, 6.0 * jac - 1.5 + bump)


def _make_stubs(
    events: list, *, mode: str = 'good', extra_tokens=None,
) -> tuple[types.ModuleType, types.ModuleType]:
    """Stub torch and transformers. ``mode='broken_primary'`` makes the inference template fail the control.

    ``extra_tokens`` (a function of the prompt text) lengthens the count the stub tokenizer gives for a
    template prompt; the texts, and so the stub scores, stay as they are.
    """
    mod = _mod()
    control_by_pair: dict[tuple[str, str], str] = {}
    control_by_prompt: dict[str, tuple[str, str]] = {}
    for cls, pairs in mod.control_pairs().items():
        for p, h in pairs:
            control_by_pair[(p, h)] = cls
            for call in mod.TEMPLATE_CALLS:
                control_by_prompt[mod.build_prompt(p, h, call)] = (call, cls)

    class _Ctx:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _Items:
        def __init__(self, items):
            self.items = list(items)

        def to(self, dev):
            return self

    class _Logits:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

        def float(self):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class _Cuda:
        is_available = staticmethod(lambda: False)
        is_bf16_supported = staticmethod(lambda: False)
        empty_cache = staticmethod(lambda: None)
        reset_peak_memory_stats = staticmethod(lambda dev: None)
        synchronize = staticmethod(lambda dev: None)
        max_memory_allocated = staticmethod(lambda dev: 0)
        get_device_name = staticmethod(lambda dev: 'stub')

    stub_torch = types.ModuleType('torch')
    stub_torch.device = lambda s: types.SimpleNamespace(type=s.split(':')[0])
    stub_torch.cuda = _Cuda
    stub_torch.bfloat16 = 'bfloat16'
    stub_torch.float16 = 'float16'
    stub_torch.no_grad = _Ctx
    stub_torch.autocast = _Ctx

    class _Tokenizer:
        def __init__(self):
            self.eos_token = '[SEP]'
            self.pad_token = '[PAD]'

        @classmethod
        def from_pretrained(cls, path_str, *, local_files_only=False):
            assert local_files_only is True
            events.append(('load_tokenizer', path_str))
            return cls()

        def __call__(self, first, second=None, **kwargs):
            if kwargs.get('return_tensors') is None:
                if second is None:
                    extra = extra_tokens or (lambda _t: 0)
                    return {'input_ids': [[0] * (len(t.split()) + 2 + extra(t)) for t in first]}
                return {'input_ids': [[0] * (len(p.split()) + len(h.split()) + 3) for p, h in zip(first, second)]}
            form = 'pair' if second is not None else 'single'
            events.append(('tokenize', form, self.pad_token, dict(kwargs)))
            items = list(zip(first, second)) if second is not None else list(first)
            events.append(('batch', form, len(items)))
            return {
                'input_ids': _Items(items),
                'token_type_ids': _Items([0] * len(items)),
                'attention_mask': _Items([1] * len(items)),
            }

    class _Model:
        @classmethod
        def from_pretrained(cls, path_str, *, local_files_only=False):
            assert local_files_only is True
            events.append(('load_model', path_str))
            return cls()

        def to(self, dev):
            return self

        def eval(self):
            return self

        def __call__(self, **inputs):
            rows = []
            for item in inputs['input_ids'].items:
                if isinstance(item, tuple):
                    call = mod.PLAIN_CALL
                    events.append(('forward', call, sorted(inputs)))
                    cls = control_by_pair.get(item)
                    if cls is not None:
                        events.append(('control', call))
                        rows.append([0.0, 4.0])
                    else:
                        events.append(('real', call))
                        rows.append(list(_plain_real_logits(*item)))
                    continue
                a, rest = item.split(mod.PROMPT_AFTER_DOCUMENT, 1)
                b, tail = rest.split(mod.PROMPT_AFTER_CLAIM, 1)
                sens = tail.startswith(mod.PROMPT_SECOND_OPTION[mod.SENSITIVITY_CALL])
                call = mod.SENSITIVITY_CALL if sens else mod.PRIMARY_CALL
                events.append(('forward', call, sorted(inputs)))
                hit = control_by_prompt.get(item)
                if hit is not None:
                    events.append(('control', call))
                    if mode == 'broken_primary' and call == mod.PRIMARY_CALL:
                        rows.append([0.0, 3.0])
                    else:
                        rows.append({'entailed': [0.0, 5.0], 'unrelated': [5.0, 0.0], 'identical': [0.0, 6.0]}[hit[1]])
                else:
                    events.append(('real', call))
                    rows.append(list(_template_real_logits(sens, a, b)))
            return types.SimpleNamespace(logits=_Logits(rows))

    stub_tf = types.ModuleType('transformers')
    stub_tf.AutoTokenizer = _Tokenizer
    stub_tf.AutoModelForSequenceClassification = _Model
    return stub_torch, stub_tf


def _build_audited_fixture(root: Path) -> dict:
    """Synthetic 'audited' MV-115 and MV-121 runs (all 5 output files each), made by the rows' own code."""
    from experiments import d112_g05_nli_relocation_placement_rescue as mv121
    from experiments import d112_g07_zeroshot_nli_support_rescue as mv115
    from tests import test_d112_g05_nli_relocation_placement_rescue as t121
    from tests.test_d112_g07_zeroshot_nli_support_rescue import _build_synthetic_mv115_fixture

    fx115 = _build_synthetic_mv115_fixture(root / 'u115')
    cfg115 = _cfg115_from(fx115)
    common115 = dict(
        **cfg115['dirs'], record_path=cfg115['record_path'], expected_sha256=cfg115['expected_sha256'],
    )
    mv115.freeze(out=cfg115['out'], **common115)
    frz_sha = _sha(cfg115['out'] / 'freeze.json')
    q_ids: list[str] = []
    offsets = [0]
    eis: list[int] = []
    cols: dict[str, list[float]] = {k: [] for k in (
        'factcg_grounded_logit', 'factcg_grounded_prob', 'nli_entail_logit', 'nli_contra_logit',
        'nli_entail_prob', 'nli_entail_minus_contra',
    )}
    for q in fx115['man112']['queries']:
        q_ids.append(q['query_id'])
        pos = set(q['pos_eval_idxs'])
        for c in q['xenc_candidates']:
            is_pos = int(c['eval_idx']) in pos
            fl = _plain_real_score(str(c['text']), str(q['query_text']))
            ne, nc = (4.0, -2.5) if is_pos else (-1.5, 2.2)
            eis.append(int(c['eval_idx']))
            cols['factcg_grounded_logit'].append(fl)
            cols['factcg_grounded_prob'].append(1.0 / (1.0 + math.exp(-fl)))
            cols['nli_entail_logit'].append(ne)
            cols['nli_contra_logit'].append(nc)
            cols['nli_entail_prob'].append(math.exp(ne) / (math.exp(ne) + 1.0 + math.exp(nc)))
            cols['nli_entail_minus_contra'].append(ne - nc)
        offsets.append(len(eis))
    npz_path = cfg115['out'] / 'zeroshot_scores.npz'
    np.savez(
        npz_path,
        freeze_sha256=np.asarray(frz_sha),
        query_ids=np.asarray(q_ids, dtype=str),
        query_offsets=np.asarray(offsets, dtype=np.int64),
        candidate_eval_idxs=np.asarray(eis, dtype=np.int64),
        **{k: np.asarray(v, dtype=np.float64) for k, v in cols.items()},
    )
    lat115 = {
        'row': mv115.ROW, 'gate': mv115.GATE, 'freeze_sha256': frz_sha, 'n_warmup': 5, 'n_bench': 50,
        'factcg': {'median_ms': 85.0, 'p95_ms': 95.0, 'mean_ms': 86.2, 'pct_under_250ms': 100.0, 'peak_vram_mb': 1900.0},
        'deberta_nli': {'median_ms': 88.0, 'p95_ms': 99.0, 'mean_ms': 89.1, 'pct_under_250ms': 100.0, 'peak_vram_mb': 1920.0},
        'min_median_ms': 85.0,
    }
    (cfg115['out'] / 'latency_benchmark.json').write_text(json.dumps(lat115), encoding='utf-8')
    (cfg115['out'] / 'score_summary.json').write_text(json.dumps({
        'row': mv115.ROW, 'gate': mv115.GATE, 'freeze_sha256': frz_sha,
        'zeroshot_scores_sha256': _sha(npz_path), 'n_queries': len(q_ids), 'n_pairs': len(eis),
    }), encoding='utf-8')
    mv115.evaluate(out=cfg115['out'], **common115, bootstrap_draws=DRAWS)

    fx121 = t121._build_synthetic_fixture(root / 'u121', n_docs=10)
    cfg121 = _cfg121_from(fx121, root / 'u121' / 'mv121-r313', root / 'u121' / 'prereg121.json', fx115)
    common121 = dict(
        **cfg121['dirs'], record_path=cfg121['record_path'], expected_sha256=cfg121['expected_sha256'],
    )
    mv121.freeze(out=cfg121['out'], **common121)
    up_torch, up_tf = t121._make_stub_torch_and_transformers()
    with mock.patch.dict(sys.modules, {'torch': up_torch, 'transformers': up_tf}):
        mv121.score(out=cfg121['out'], **common121)
    mv121.evaluate(out=cfg121['out'], **common121, bootstrap_draws=DRAWS)

    pub, expected = _add_own_groups(root, cfg115, cfg121, opaque_outputs=False)
    return {
        'mv115_cfg': cfg115,
        'mv121_cfg': cfg121,
        'public_src_dir': pub,
        'expected_sha256': expected,
    }


def _good_control_scores() -> dict:
    mod = _mod()
    return {
        mod.PLAIN_CALL: {'entailed': [4.0] * 8, 'unrelated': [4.0] * 8, 'identical': [4.0] * 8},
        mod.PRIMARY_CALL: {'entailed': [5.0] * 8, 'unrelated': [-5.0] * 8, 'identical': [6.0] * 8},
        mod.SENSITIVITY_CALL: {'entailed': [4.5] * 8, 'unrelated': [-4.5] * 8, 'identical': [5.5] * 8},
    }


def _audited_reread() -> dict:
    mod = _mod()
    return {call: copy.deepcopy(mod.AUDITED_VERDICTS) for call in mod.TEMPLATE_CALLS}


class TestPromptBuilderAndControl(unittest.TestCase):
    def test_prompt_builder_is_pinned_by_hash_for_both_templates(self) -> None:
        mod = _mod()
        # The hashes of the private pins.json: the prompt built on the two placeholders.
        self.assertEqual(
            hashlib.sha256(mod.build_prompt('{text_a}', '{text_b}', 'inference_template').encode()).hexdigest(),
            'e153b26f5893ca0c2b4eaede9529fc653ff0b3d98fe4d87a8ab6eee2b7116489',
        )
        self.assertEqual(
            hashlib.sha256(mod.build_prompt('{text_a}', '{text_b}', 'training_template').encode()).hexdigest(),
            'fc8031fc3feb44d6e760dfc9b82f4673f727cd59ccbff872a51b33e105b8b4c3',
        )
        # A second pin on a synthetic pair.
        a, b = 'The cat sat on the mat.', 'A cat is on a mat.'
        inf = mod.build_prompt(a, b, mod.PRIMARY_CALL)
        trn = mod.build_prompt(a, b, mod.SENSITIVITY_CALL)
        self.assertEqual(
            hashlib.sha256(inf.encode()).hexdigest(),
            '232d72ce55d52fb74d48e886c2f1e5418d81339841308b173f25f58fea39a1ae',
        )
        self.assertEqual(
            hashlib.sha256(trn.encode()).hexdigest(),
            '106d69722a6c7e65c6af8f575136c90ea7ce8b08269f2c6863884b0ea78fd823',
        )
        self.assertEqual(mod.build_prompt(a, b), inf)  # the inference template is the default (primary arm)
        self.assertEqual(mod.template_sha256(mod.PRIMARY_CALL), mod.TEMPLATE_SHA256[mod.PRIMARY_CALL])
        self.assertEqual(mod.template_sha256(mod.SENSITIVITY_CALL), mod.TEMPLATE_SHA256[mod.SENSITIVITY_CALL])

    def test_templates_differ_by_one_character_and_place_document_first(self) -> None:
        mod = _mod()
        a, b = 'DOCUMENT {curly} text.', 'CLAIM "quoted" {text_a} text.'
        inf = mod.build_prompt(a, b, mod.PRIMARY_CALL)
        trn = mod.build_prompt(a, b, mod.SENSITIVITY_CALL)
        self.assertEqual(len(inf), len(trn) + 1)
        self.assertEqual(inf.replace('\n- No\n', '\n-No\n'), trn)
        self.assertTrue(inf.startswith(a + '\n\n'))
        self.assertIn(f'"{b}"?', inf)
        self.assertLess(inf.index(a), inf.index(b))
        self.assertTrue(inf.endswith('I think the answer is '))
        self.assertEqual(inf.count('\n'), 7)
        # Braces in the texts are plain text: the builder is concatenation, equal to str.format on the template.
        template = mod.build_prompt('{text_a}', '{text_b}', mod.PRIMARY_CALL)
        self.assertEqual(template.format(text_a=a, text_b=b), inf)

    def test_prompt_builder_refuses_unknown_template_and_non_strings(self) -> None:
        mod = _mod()
        for bad in ('plain_pair', 'other', None):
            with self.assertRaises(SystemExit):
                mod.build_prompt('a', 'b', bad)
        for bad_a, bad_b in ((None, 'b'), ('a', 3), (b'a', 'b')):
            with self.assertRaises(SystemExit):
                mod.build_prompt(bad_a, bad_b)

    def test_control_pairs_are_fixed_synthetic_and_classes_share_texts(self) -> None:
        mod = _mod()
        pairs = mod.control_pairs()
        self.assertEqual(sorted(pairs), ['entailed', 'identical', 'unrelated'])
        self.assertEqual({k: len(v) for k, v in pairs.items()}, {'entailed': 8, 'unrelated': 8, 'identical': 8})
        self.assertEqual(
            hashlib.sha256(json.dumps(pairs, sort_keys=True, ensure_ascii=True).encode()).hexdigest(),
            '5dedb1038eacfd970d876c6432f33e1e2770a8a2c80ae96d32c8b2725b7d14c9',
        )
        self.assertTrue(all(p == h for p, h in pairs['identical']))
        self.assertEqual([p for p, _ in pairs['entailed']], [p for p, _ in pairs['unrelated']])
        self.assertEqual(sorted(h for _, h in pairs['entailed']), sorted(h for _, h in pairs['unrelated']))
        self.assertFalse(set(pairs['entailed']) & set(pairs['unrelated']))
        self.assertEqual(len(set(mod.CONTROL_PREMISES)), 8)
        self.assertEqual(len(set(mod.CONTROL_HYPOTHESES)), 8)

    def test_control_rule_passes_and_fails_on_synthetic_scores(self) -> None:
        mod = _mod()
        good = {'entailed': [5.0] * 8, 'unrelated': [-5.0] * 8, 'identical': [6.0] * 8}
        res = mod.evaluate_control_call(good)
        self.assertEqual(res['verdict'], 'separates_entailed_from_unrelated')
        self.assertEqual(res['identical_reading'], 'identical_reads_grounded')
        self.assertAlmostEqual(res['separation_entailed_minus_unrelated'], 10.0, places=12)
        self.assertAlmostEqual(res['order_fraction_entailed_over_unrelated'], 1.0, places=12)

        # Exactly at the margin passes; just below it fails.
        at = {'entailed': [1.0] * 8, 'unrelated': [-1.0] * 8, 'identical': [1.0] * 8}
        self.assertEqual(mod.evaluate_control_call(at)['verdict'], 'separates_entailed_from_unrelated')
        self.assertEqual(mod.evaluate_control_call(at)['identical_reading'], 'identical_reads_grounded')
        below = {'entailed': [0.99] * 8, 'unrelated': [-1.0] * 8, 'identical': [0.99] * 8}
        self.assertEqual(mod.evaluate_control_call(below)['verdict'], 'does_not_separate')
        self.assertEqual(mod.evaluate_control_call(below)['identical_reading'], 'identical_reads_not_grounded')

        # Wide separation with the wrong signs fails (everything reads grounded, as a broken call would).
        all_pos = {'entailed': [9.0] * 8, 'unrelated': [4.0] * 8, 'identical': [9.0] * 8}
        self.assertEqual(mod.evaluate_control_call(all_pos)['verdict'], 'does_not_separate')
        all_neg = {'entailed': [-1.0] * 8, 'unrelated': [-6.0] * 8, 'identical': [-1.0] * 8}
        self.assertEqual(mod.evaluate_control_call(all_neg)['verdict'], 'does_not_separate')
        self.assertEqual(mod.evaluate_control_call(all_neg)['identical_reading'], 'identical_reads_not_grounded')

        # Medians pass but too many single pairs are in the wrong order.
        mixed = {
            'entailed': [5.0, 5.0, 5.0, 5.0, 5.0, -9.0, -9.0, -9.0],
            'unrelated': [-5.0] * 8,
            'identical': [6.0] * 8,
        }
        res_mixed = mod.evaluate_control_call(mixed)
        self.assertAlmostEqual(res_mixed['order_fraction_entailed_over_unrelated'], 5.0 / 8.0, places=12)
        self.assertEqual(res_mixed['verdict'], 'does_not_separate')

        # Identical pairs that do not read grounded do not stop the run; the reading says so.
        odd = {'entailed': [5.0] * 8, 'unrelated': [-5.0] * 8, 'identical': [-4.0] * 8}
        self.assertEqual(mod.evaluate_control_call(odd)['verdict'], 'separates_entailed_from_unrelated')
        self.assertEqual(mod.evaluate_control_call(odd)['identical_reading'], 'identical_reads_not_grounded')

    def test_control_rule_fails_closed_on_none_nan_inf_bool_and_wrong_counts(self) -> None:
        mod = _mod()
        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False, '5.0'):
            for cls in ('entailed', 'unrelated', 'identical'):
                scores = {'entailed': [5.0] * 8, 'unrelated': [-5.0] * 8, 'identical': [6.0] * 8}
                scores[cls] = list(scores[cls])
                scores[cls][3] = bad
                res = mod.evaluate_control_call(scores)
                self.assertIs(res['well_formed'], False)
                self.assertEqual(res['verdict'], 'does_not_separate', f'{cls}={bad!r}')
                self.assertEqual(res['identical_reading'], 'identical_reads_not_grounded')
        for malformed in (
            None, [], 'x', {},
            {'entailed': [5.0] * 7, 'unrelated': [-5.0] * 8, 'identical': [6.0] * 8},
            {'entailed': [5.0] * 8, 'unrelated': [-5.0] * 9, 'identical': [6.0] * 8},
            {'entailed': [5.0] * 8, 'unrelated': [-5.0] * 8},
            {'entailed': 5.0, 'unrelated': [-5.0] * 8, 'identical': [6.0] * 8},
        ):
            self.assertEqual(mod.evaluate_control_call(malformed)['verdict'], 'does_not_separate')

    def test_margin_rule_governs_the_primary_call_only(self) -> None:
        mod = _mod()
        scores = _good_control_scores()
        res = mod.evaluate_control(scores)
        self.assertIs(res['primary_passed'], True)
        self.assertIs(res['run_stops'], False)
        self.assertEqual(res['mv125_control_verdict'], 'control_passed_primary_call')
        self.assertEqual(res['calls'][mod.PLAIN_CALL]['verdict'], 'does_not_separate')  # reported, does not stop
        self.assertEqual(sorted(res['calls']), sorted(mod.CALLS))

        sens_fails = _good_control_scores()
        sens_fails[mod.SENSITIVITY_CALL]['unrelated'] = [4.0] * 8
        self.assertIs(mod.evaluate_control(sens_fails)['run_stops'], False)

        prim_fails = _good_control_scores()
        prim_fails[mod.PRIMARY_CALL]['unrelated'] = [4.0] * 8
        res_stop = mod.evaluate_control(prim_fails)
        self.assertIs(res_stop['run_stops'], True)
        self.assertEqual(res_stop['mv125_control_verdict'], 'control_stopped_run')
        for missing in (None, {}, {mod.PLAIN_CALL: scores[mod.PLAIN_CALL]}):
            self.assertIs(mod.evaluate_control(missing)['run_stops'], True)


class TestVerdictsParityAndChecks(unittest.TestCase):
    def test_summary_axis_holds_changes_or_control_stops(self) -> None:
        mod = _mod()
        hold = mod.evaluate_verdicts(_good_control_scores(), _audited_reread())
        self.assertEqual(hold['mv125_control_verdict'], 'control_passed_primary_call')
        self.assertEqual(hold['mv125_factcg_negatives_summary_verdict'], 'factcg_negatives_hold_in_published_format')
        self.assertEqual(hold['mv125_template_agreement_verdict'], 'templates_agree_on_every_axis')
        self.assertEqual(hold['mv125_negative_axes_changed'], [])
        table = hold['row_axes_reread']
        self.assertEqual(sorted(table), ['MV-115', 'MV-121'])
        self.assertEqual(sum(len(v) for v in table.values()), 8)
        for row, axes in table.items():
            for axis, cell in axes.items():
                self.assertEqual(cell['audited'], mod.AUDITED_VERDICTS[row][axis])
                self.assertIs(cell['primary_same_as_audited'], True)

        # Each of the 6 non-latency axes, changed under the primary call alone, flips the summary.
        n_checked = 0
        for row in mod.ROWS:
            for axis in mod.NEGATIVE_AXES[row]:
                other = [v for v in mod.AXIS_VALUES[row][axis] if v != mod.AUDITED_VERDICTS[row][axis]]
                for val in other:
                    reread = _audited_reread()
                    reread[mod.PRIMARY_CALL][row][axis] = val
                    v = mod.evaluate_verdicts(_good_control_scores(), reread)
                    self.assertEqual(
                        v['mv125_factcg_negatives_summary_verdict'], 'factcg_negatives_change_in_published_format',
                    )
                    self.assertEqual(v['mv125_negative_axes_changed'], [f'{row}.{axis}'])
                    self.assertEqual(v['mv125_template_agreement_verdict'], 'templates_differ_on_an_axis')
                    self.assertEqual(v['mv125_template_axes_differing'], [f'{row}.{axis}'])
                    self.assertIs(v['row_axes_reread'][row][axis]['primary_same_as_audited'], False)
                    n_checked += 1
        self.assertEqual(n_checked, 8)  # two 3-valued axes and four 2-valued axes
        self.assertEqual(sum(len(v) for v in mod.NEGATIVE_AXES.values()), 6)

        # A change under the training template alone leaves the summary and reports the disagreement.
        reread = _audited_reread()
        reread[mod.SENSITIVITY_CALL]['MV-121']['mv121_fast_nli_vs_stage1_verdict'] = 'fast_nli_beats_mv102_stage1'
        v = mod.evaluate_verdicts(_good_control_scores(), reread)
        self.assertEqual(v['mv125_factcg_negatives_summary_verdict'], 'factcg_negatives_hold_in_published_format')
        self.assertEqual(v['mv125_template_agreement_verdict'], 'templates_differ_on_an_axis')

        # A latency axis is not one of the negatives: it is reported and does not flip the summary.
        reread = _audited_reread()
        for call in mod.TEMPLATE_CALLS:
            reread[call]['MV-115']['nli_latency_viability_verdict'] = 'over_250ms_per_query'
        v = mod.evaluate_verdicts(_good_control_scores(), reread)
        self.assertEqual(v['mv125_factcg_negatives_summary_verdict'], 'factcg_negatives_hold_in_published_format')
        self.assertEqual(v['mv125_template_agreement_verdict'], 'templates_agree_on_every_axis')
        self.assertIs(v['row_axes_reread']['MV-115']['nli_latency_viability_verdict']['primary_same_as_audited'], False)

        # The control stops the run: no axis is re-read, whatever is passed in.
        stop_scores = _good_control_scores()
        stop_scores[mod.PRIMARY_CALL]['entailed'][0] = float('nan')
        for reread_arg in (None, _audited_reread(), 'garbage'):
            v = mod.evaluate_verdicts(stop_scores, reread_arg)
            self.assertEqual(v['mv125_control_verdict'], 'control_stopped_run')
            self.assertEqual(v['mv125_factcg_negatives_summary_verdict'], 'control_stopped_run')
            self.assertEqual(v['mv125_template_agreement_verdict'], 'not_evaluated_control_stopped_run')
            self.assertIsNone(v['row_axes_reread'])

    def test_verdicts_refuse_malformed_reread_instead_of_guessing(self) -> None:
        mod = _mod()
        good = _good_control_scores()
        for bad_val in (None, float('nan'), float('inf'), True, False, 0, 'not_a_verdict_name', ''):
            reread = _audited_reread()
            reread[mod.PRIMARY_CALL]['MV-115']['g07_2_nli_rescue_bar_verdict'] = bad_val
            with self.assertRaises(SystemExit, msg=repr(bad_val)):
                mod.evaluate_verdicts(good, reread)
        missing_axis = _audited_reread()
        del missing_axis[mod.SENSITIVITY_CALL]['MV-121']['mv121_target_para_hit_verdict']
        extra_axis = _audited_reread()
        extra_axis[mod.PRIMARY_CALL]['MV-121']['surplus_verdict'] = 'x'
        missing_row = _audited_reread()
        del missing_row[mod.PRIMARY_CALL]['MV-121']
        missing_call = {mod.PRIMARY_CALL: copy.deepcopy(mod.AUDITED_VERDICTS)}
        for bad in (None, {}, 'x', missing_axis, extra_axis, missing_row, missing_call):
            with self.assertRaises(SystemExit):
                mod.evaluate_verdicts(good, bad)

    def test_paired_difference_direction_all_branches_and_fail_closed(self) -> None:
        mod = _mod()
        self.assertEqual(mod.ci_direction({'figure': 0.1, 'ci_lo': 0.01, 'ci_hi': 0.2}), 'ci_above_zero')
        self.assertEqual(mod.ci_direction({'figure': -0.1, 'ci_lo': -0.2, 'ci_hi': -0.01}), 'ci_below_zero')
        self.assertEqual(mod.ci_direction({'figure': 0.0, 'ci_lo': -0.1, 'ci_hi': 0.1}), 'ci_includes_zero')
        self.assertEqual(mod.ci_direction({'figure': 0.0, 'ci_lo': 0.0, 'ci_hi': 0.0}), 'ci_includes_zero')
        self.assertEqual(mod.ci_direction({'figure': 0.0, 'ci_lo': 0.0, 'ci_hi': 0.3}), 'ci_includes_zero')
        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False, '0.1'):
            self.assertEqual(mod.ci_direction({'ci_lo': bad, 'ci_hi': 0.5}), 'not_evaluable')
            self.assertEqual(mod.ci_direction({'ci_lo': 0.1, 'ci_hi': bad}), 'not_evaluable')
        for bad_stat in (None, {}, [], 'x', {'ci_lo': 0.1}):
            self.assertEqual(mod.ci_direction(bad_stat), 'not_evaluable')

    def test_parity_lock_accepts_1e12_and_refuses_anything_else(self) -> None:
        mod = _mod()
        audited = {
            'verdicts': {'a': 'x'},
            'slices': {'all': {'arms': {'m': {'figure': 0.6863, 'ci_lo': 0.61, 'n_docs': 24, 'none': None}}}},
            'flags': [True, False],
            'series': [0.1, 0.2, 0.3],
        }
        same = copy.deepcopy(audited)
        res = mod.check_results_parity(same, audited)
        self.assertIs(res['ok'], True)
        self.assertEqual(res['max_abs_diff'], 0.0)
        self.assertEqual(res['numeric_leaves'], 6)
        self.assertEqual(res['other_leaves'], 4)
        self.assertEqual(res['atol'], 1e-12)

        near = copy.deepcopy(audited)
        near['slices']['all']['arms']['m']['figure'] += 5e-13
        self.assertLessEqual(mod.check_results_parity(near, audited)['max_abs_diff'], 1e-12)

        def _refused(mutate) -> None:
            bad = copy.deepcopy(audited)
            mutate(bad)
            with self.assertRaises(SystemExit):
                mod.check_results_parity(bad, audited)

        _refused(lambda d: d['slices']['all']['arms']['m'].__setitem__('figure', 0.6863 + 3e-12))
        _refused(lambda d: d['series'].__setitem__(1, 0.2000001))
        _refused(lambda d: d['verdicts'].__setitem__('a', 'y'))
        _refused(lambda d: d['verdicts'].__setitem__('b', 'x'))
        _refused(lambda d: d['slices']['all']['arms']['m'].pop('ci_lo'))
        _refused(lambda d: d['series'].append(0.4))
        _refused(lambda d: d['flags'].__setitem__(0, 1))
        _refused(lambda d: d['slices']['all']['arms']['m'].__setitem__('n_docs', True))
        _refused(lambda d: d['slices']['all']['arms']['m'].__setitem__('none', 0.0))
        _refused(lambda d: d['slices']['all']['arms']['m'].__setitem__('figure', None))
        _refused(lambda d: d['slices']['all']['arms']['m'].__setitem__('figure', float('nan')))
        _refused(lambda d: d['slices']['all']['arms']['m'].__setitem__('figure', float('inf')))
        _refused(lambda d: d.__setitem__('series', {'0': 0.1}))
        # Non-finite values count as equal only when both sides hold the same one.
        nan_a, nan_b = {'x': float('nan'), 'y': float('inf')}, {'x': float('nan'), 'y': float('inf')}
        self.assertIs(mod.check_results_parity(nan_a, nan_b)['ok'], True)
        with self.assertRaises(SystemExit):
            mod.check_results_parity({'y': float('inf')}, {'y': float('-inf')})

    def test_unit_checks_refuse_above_2048_tokens_count_above_512_and_keep_the_chunk_rule(self) -> None:
        mod = _mod()
        self.assertEqual(
            (mod.MAX_PROMPT_TOKENS, mod.REPORT_PROMPT_TOKENS, mod.MAX_PREMISE_WS_TOKENS), (2048, 512, 550),
        )
        premises = ['one two three', 'four five', 'six', 'seven eight']
        offsets = [0, 2, 2, 4]  # three units: two pairs, no pair, two pairs
        counts = {
            mod.PLAIN_CALL: [600, 20, 30, 513],
            mod.PRIMARY_CALL: [513, 40, 2048, 512],
            mod.SENSITIVITY_CALL: [512, 39, 2047, 511],
        }
        # 513 tokens and 2,048 tokens are not refused: the bound is the authors' own.
        res = mod.check_units(counts, premises, offsets)
        self.assertIs(res['ok'], True)
        self.assertEqual(res['max_prompt_tokens_allowed'], 2048)
        self.assertEqual(res['report_threshold_tokens'], 512)
        self.assertEqual(res['n_units'], 3)
        self.assertEqual(res['calls'][mod.PRIMARY_CALL], {
            'n_prompts': 4,
            'max_tokens': 2048,
            'n_over_2048': 0,
            'n_over_512': 2,
            'share_over_512': 0.5,
            'n_units_with_a_prompt_over_512': 2,
            'share_of_units_with_a_prompt_over_512': 2.0 / 3.0,
        })
        self.assertEqual(res['calls'][mod.SENSITIVITY_CALL], {
            'n_prompts': 4,
            'max_tokens': 2047,
            'n_over_2048': 0,
            'n_over_512': 1,
            'share_over_512': 0.25,
            'n_units_with_a_prompt_over_512': 1,
            'share_of_units_with_a_prompt_over_512': 1.0 / 3.0,
        })
        self.assertEqual(res['calls'][mod.PLAIN_CALL]['n_over_512'], 2)  # the audited call truncated these
        self.assertEqual(res['calls'][mod.PLAIN_CALL]['n_units_with_a_prompt_over_512'], 2)
        self.assertEqual(res['max_premise_whitespace_tokens'], 3)

        # 2,049 tokens in either template arm refuse the run.
        for call in mod.TEMPLATE_CALLS:
            over = copy.deepcopy(counts)
            over[call][1] = 2049
            with self.assertRaises(SystemExit) as ctx:
                mod.check_units(over, premises, offsets)
            self.assertIn('exceed 2048 tokens', str(ctx.exception))
        # The plain-pair call truncates at 512 by its own frozen call; its length never refuses.
        plain_long = copy.deepcopy(counts)
        plain_long[mod.PLAIN_CALL][1] = 5000
        self.assertEqual(mod.check_units(plain_long, premises, offsets)['calls'][mod.PLAIN_CALL]['n_over_2048'], 1)

        # The chunk rule stays: every premise has at most 550 whitespace-separated tokens.
        with self.assertRaises(SystemExit) as ctx:
            mod.check_units(counts, [' '.join(['w'] * 551), 'four five', 'six', 'seven eight'], offsets)
        self.assertIn('whitespace-separated tokens', str(ctx.exception))
        self.assertIs(
            mod.check_units(counts, [' '.join(['w'] * 550), 'four five', 'six', 'seven eight'], offsets)['ok'], True,
        )

        # Fail-closed inputs.
        for bad in (None, True, 3.0, 0, -1, float('nan'), float('inf'), '7'):
            broken = copy.deepcopy(counts)
            broken[mod.PRIMARY_CALL][0] = bad
            with self.assertRaises(SystemExit, msg=repr(bad)):
                mod.check_units(broken, premises, offsets)
        short = copy.deepcopy(counts)
        short[mod.SENSITIVITY_CALL] = [10]
        with self.assertRaises(SystemExit):
            mod.check_units(short, premises, offsets)
        with self.assertRaises(SystemExit):
            mod.check_units({mod.PRIMARY_CALL: [10, 10, 10, 10]}, premises, offsets)
        for bad_offsets in (None, [], [0], [1, 4], [0, 3], [0, 3, 2, 4], [0, True, 4], [0, 2.0, 4], [0, None, 4]):
            with self.assertRaises(SystemExit, msg=repr(bad_offsets)):
                mod.check_units(counts, premises, bad_offsets)

    def test_batches_are_formed_under_a_fixed_token_bound(self) -> None:
        mod = _mod()
        # The bound is the worst case of the frozen plain-pair call: 40 pairs of 512 tokens.
        self.assertEqual(mod.BATCH_QUADRATIC_CAP, 40 * 512 * 512)
        self.assertEqual(mod.BATCH_PADDED_TOKEN_CAP, 40 * 512)
        self.assertEqual(mod.form_batches([], 40), [])
        self.assertEqual(mod.form_batches([512] * 40, 40), [(0, 40)])  # as before the amendment
        self.assertEqual(mod.form_batches([100] * 70, 32), [(0, 32), (32, 64), (64, 70)])  # as before
        self.assertEqual(mod.form_batches([513] * 40, 40), [(0, 39), (39, 40)])
        self.assertEqual(mod.form_batches([1024] * 25, 40), [(0, 10), (10, 20), (20, 25)])
        self.assertEqual(mod.form_batches([2048] * 5, 40), [(0, 2), (2, 4), (4, 5)])  # 2 prompts of 2,048 tokens
        self.assertEqual(mod.form_batches([100, 2048, 100], 40), [(0, 2), (2, 3)])  # pair order is kept

        rng = np.random.default_rng(257)
        for max_prompts in (32, 40):
            for _ in range(40):
                counts = [int(c) for c in rng.integers(1, 2049, size=int(rng.integers(1, 130)))]
                batches = mod.form_batches(counts, max_prompts)
                self.assertEqual([b for s, e in batches for b in range(s, e)], list(range(len(counts))))
                for i, (s, e) in enumerate(batches):
                    n, longest = e - s, max(counts[s:e])
                    self.assertGreaterEqual(n, 1)
                    self.assertLessEqual(n, max_prompts)
                    self.assertLessEqual(n * longest * longest, mod.BATCH_QUADRATIC_CAP)
                    self.assertLessEqual(n * longest, mod.BATCH_PADDED_TOKEN_CAP)
                    if i + 1 < len(batches):  # greedy: the next prompt did not fit
                        grown = max(longest, counts[e])
                        self.assertTrue(n == max_prompts or (n + 1) * grown * grown > mod.BATCH_QUADRATIC_CAP)

        for bad in (None, True, 3.0, 0, -1, float('nan'), '7', 3239):  # 3,239 ** 2 alone is over the bound
            with self.assertRaises(SystemExit, msg=repr(bad)):
                mod.form_batches([10, bad, 10], 40)
        for bad_max in (None, True, 0, -1, 2.5):
            with self.assertRaises(SystemExit, msg=repr(bad_max)):
                mod.form_batches([10, 10], bad_max)

        plan = mod.plan_batches([100, 100, 2048, 2048, 2048, 50], [0, 2, 2, 6], 40)
        self.assertEqual(plan['units'], [[(0, 2)], [], [(2, 4), (4, 6)]])
        self.assertEqual(plan['summary'], {
            'max_prompts_per_batch': 40,
            'n_batches': 3,
            'n_batches_closed_by_token_bound': 1,
            'n_units_with_a_batch_closed_by_token_bound': 1,
            'max_prompts_in_a_batch': 2,
            'max_padded_tokens_in_a_batch': 4096,
            'max_prompts_times_longest_squared': 2 * 2048 * 2048,
        })
        fixed = mod.plan_batches([100] * 70, [0, 70], 32)['summary']  # fixed-size batches: nothing closed early
        self.assertEqual((fixed['n_batches'], fixed['n_batches_closed_by_token_bound']), (3, 0))
        with self.assertRaises(SystemExit):
            mod.plan_batches([100, 100], [0, 3], 40)

    def test_prompt_length_report_gives_counts_and_shares_and_fails_closed(self) -> None:
        mod = _mod()
        premises = ['one two three', 'four five', 'six', 'seven eight']
        offsets = [0, 2, 2, 4]
        counts = {
            mod.PLAIN_CALL: [600, 20, 30, 513],
            mod.PRIMARY_CALL: [513, 40, 2048, 512],
            mod.SENSITIVITY_CALL: [512, 39, 2047, 511],
        }
        short = {call: [20, 21, 22, 23] for call in mod.CALLS}
        checks = {
            'MV-115': mod.check_units(counts, premises, offsets),
            'MV-121': mod.check_units(short, premises, [0, 1, 2, 3, 4]),
        }
        checks = json.loads(json.dumps(checks))  # evaluate reads them from score_summary.json
        rep = mod.prompt_length_report(checks)
        self.assertEqual((rep['threshold_tokens'], rep['stop_bound_tokens']), (512, 2048))
        self.assertIs(rep['read_by_a_verdict_rule'], False)
        self.assertEqual(rep['rows']['MV-115']['unit'], 'query')
        self.assertEqual(rep['rows']['MV-121']['unit'], 'candidate')
        self.assertEqual(rep['rows']['MV-115']['calls'][mod.PRIMARY_CALL], {
            'n_prompts': 4,
            'max_tokens': 2048,
            'n_prompts_over_512': 2,
            'share_of_prompts_over_512': 0.5,
            'n_units': 3,
            'n_units_with_a_prompt_over_512': 2,
            'share_of_units_with_a_prompt_over_512': 2.0 / 3.0,
            'n_prompts_truncated_in_this_call': 0,
        })
        plain = rep['rows']['MV-115']['calls'][mod.PLAIN_CALL]
        self.assertEqual((plain['n_prompts_over_512'], plain['n_prompts_truncated_in_this_call']), (2, 2))
        for call in mod.CALLS:
            cell = rep['rows']['MV-121']['calls'][call]
            self.assertEqual(
                (cell['n_prompts_over_512'], cell['share_of_prompts_over_512'], cell['n_units']), (0, 0.0, 4),
            )
            self.assertEqual(
                (cell['n_units_with_a_prompt_over_512'], cell['share_of_units_with_a_prompt_over_512']), (0, 0.0),
            )

        def _refused(mutate) -> None:
            bad = copy.deepcopy(checks)
            mutate(bad)
            with self.assertRaises(SystemExit):
                mod.prompt_length_report(bad)

        for not_a_report in (None, {}, [], 'x', {'MV-115': checks['MV-115']}):
            with self.assertRaises(SystemExit, msg=repr(not_a_report)):
                mod.prompt_length_report(not_a_report)
        cell_of = lambda d: d['MV-115']['calls'][mod.PRIMARY_CALL]  # noqa: E731
        for key in ('n_prompts', 'max_tokens', 'n_over_2048', 'n_over_512', 'n_units_with_a_prompt_over_512'):
            for bad_val in (None, True, 1.0, float('nan'), float('inf'), -1, '1'):
                _refused(lambda d, key=key, bad_val=bad_val: cell_of(d).__setitem__(key, bad_val))
            _refused(lambda d, key=key: cell_of(d).pop(key))
        for bad_val in (None, True, float('nan'), float('inf'), 0.25, 2):
            _refused(lambda d, bad_val=bad_val: cell_of(d).__setitem__('share_over_512', bad_val))
            _refused(lambda d, bad_val=bad_val: cell_of(d).__setitem__(
                'share_of_units_with_a_prompt_over_512', bad_val))
        _refused(lambda d: cell_of(d).__setitem__('n_over_512', 5))  # more than there are prompts
        _refused(lambda d: cell_of(d).__setitem__('n_units_with_a_prompt_over_512', 3))  # more than prompts over
        _refused(lambda d: cell_of(d).__setitem__('n_units_with_a_prompt_over_512', 0))  # prompts over, no unit
        _refused(lambda d: cell_of(d).__setitem__('n_over_2048', 1))  # score must have refused this run
        _refused(lambda d: cell_of(d).__setitem__('max_tokens', 2049))
        _refused(lambda d: cell_of(d).__setitem__('max_tokens', 512))  # contradicts 2 prompts over 512
        _refused(lambda d: d['MV-115']['calls'].pop(mod.SENSITIVITY_CALL))
        _refused(lambda d: d['MV-115'].__setitem__('ok', False))
        _refused(lambda d: d['MV-115'].__setitem__('n_units', True))
        _refused(lambda d: d['MV-115'].__setitem__('max_prompt_tokens_allowed', 512))
        _refused(lambda d: d['MV-115'].__setitem__('report_threshold_tokens', 2048))
        _refused(lambda d: d['MV-121'].__setitem__('n_premises_over_550_whitespace_tokens', 1))

    def test_latency_summary_times_all_units_and_fails_closed(self) -> None:
        mod = _mod()
        res = mod.summarize_latency([10.0, 30.0, float('nan'), 300.0], [2, 6, 0, 30])
        self.assertEqual(res['n_bench'], 3)
        self.assertEqual(res['n_units_without_pairs'], 1)
        self.assertEqual(res['n_pairs'], 38)
        self.assertAlmostEqual(res['median_ms'], 30.0, places=12)
        self.assertAlmostEqual(res['mean_ms'], 340.0 / 3.0, places=12)
        self.assertAlmostEqual(res['pct_under_250ms'], 200.0 / 3.0, places=12)
        self.assertAlmostEqual(res['ms_per_pair_total'], 340.0 / 38.0, places=12)
        self.assertAlmostEqual(res['ms_per_pair_median_of_units'], 5.0, places=12)
        self.assertAlmostEqual(res['median_pairs_per_unit'], 6.0, places=12)
        for bad_ms in (float('nan'), float('inf'), 0.0, -1.0):
            with self.assertRaises(SystemExit):
                mod.summarize_latency([10.0, bad_ms], [2, 6])
        with self.assertRaises(SystemExit):
            mod.summarize_latency([float('nan')], [0])
        with self.assertRaises(SystemExit):
            mod.summarize_latency([10.0, 20.0], [2])

    def test_replay_guard_accepts_the_stored_scores_and_refuses_a_shuffled_pair_order(self) -> None:
        mod = _mod()
        rng = np.random.default_rng(125)
        stored = rng.normal(3.0, 1.5, size=400)
        close = stored + rng.normal(0.0, 0.01, size=400)
        diag = mod.replay_agreement(close, stored)
        self.assertLess(diag['median_abs_diff'], 0.05)
        self.assertGreater(diag['pearson'], 0.999)
        mod.check_replay_agreement(diag, 'synthetic', require_pearson=True)

        shuffled = rng.permutation(stored)
        with self.assertRaises(SystemExit):
            mod.check_replay_agreement(mod.replay_agreement(shuffled, stored), 'shuffled', require_pearson=True)
        offset = stored + 0.5
        with self.assertRaises(SystemExit):
            mod.check_replay_agreement(mod.replay_agreement(offset, stored), 'offset', require_pearson=False)
        # A constant feature has no correlation: accepted only where the correlation is not required.
        const = np.zeros(50)
        diag_const = mod.replay_agreement(const, const)
        self.assertIsNone(diag_const['pearson'])
        mod.check_replay_agreement(diag_const, 'constant margin', require_pearson=False)
        with self.assertRaises(SystemExit):
            mod.check_replay_agreement(diag_const, 'constant level', require_pearson=True)
        for bad_new in (stored[:-1], np.where(np.arange(400) == 3, np.nan, stored)):
            with self.assertRaises(SystemExit):
                mod.replay_agreement(bad_new, stored)

    def test_mv121_factcg_features_come_from_the_rows_own_aggregator(self) -> None:
        mod = _mod()
        from experiments import d112_g05_nli_relocation_placement_rescue as mv121
        item = {
            'item_id': 'C0', 'doc': 'd0', 'section': 's0', 'fold': 0,
            'paragraphs': [['Target sentence.', 'Peer sentence.'], ['Alt one.', 'Alt two.']],
            'target_para_idx': 0, 'target_sent_idx': 0,
        }
        spec = mv121.extract_candidate_zero_oracle_spec(item)
        pairs = mod.build_mv121_pairs([spec])
        self.assertEqual(pairs['offsets'], [0, 6])
        self.assertEqual(pairs['premises'][:2], ['Target sentence.', 'Peer sentence.'])
        self.assertEqual(pairs['hypotheses'][:2], ['Peer sentence.', 'Target sentence.'])
        d = np.asarray([2.0, 3.0, -1.0, -3.0, 4.0, 6.0], dtype=np.float64)
        feats = mod.mv121_factcg_features([spec], d)
        self.assertEqual(sorted(feats), sorted(mod.MV121_FACTCG_FEATURE_KEYS))
        self.assertEqual(len(feats), 6)
        self.assertAlmostEqual(float(feats['curr_factcg_max'][0]), 2.5, places=12)
        self.assertAlmostEqual(float(feats['alt_factcg_max'][0]), 5.0, places=12)
        self.assertAlmostEqual(float(feats['alt_factcg_mean'][0]), 1.5, places=12)
        self.assertAlmostEqual(float(feats['alt_minus_curr_factcg_max'][0]), 2.5, places=12)
        # Identical to MV-121's aggregator fed with 2-logit rows of the same log-odds, whatever the NLI rows are.
        nli = np.tile(np.asarray([[1.0, 0.0, -1.0]]), (6, 1))
        ref, _ = mv121.aggregate_relocation_features([spec], nli, np.column_stack([d * 0.0 + 7.0, d + 7.0]))
        for k in mod.MV121_FACTCG_FEATURE_KEYS:
            self.assertAlmostEqual(float(feats[k][0]), float(ref[k][0]), places=12)

        queries = [
            {'query_id': 'q0', 'query_text': 'Claim zero.', 'xenc_candidates': [
                {'eval_idx': 7, 'text': 'Cand a.'}, {'eval_idx': 3, 'text': 'Cand b.'},
            ]},
            {'query_id': 'q1', 'query_text': 'Claim one.', 'xenc_candidates': [{'eval_idx': 9, 'text': 'Cand c.'}]},
        ]
        p115 = mod.build_mv115_pairs(queries)
        self.assertEqual(p115['premises'], ['Cand a.', 'Cand b.', 'Cand c.'])
        self.assertEqual(p115['hypotheses'], ['Claim zero.', 'Claim zero.', 'Claim one.'])
        self.assertEqual(p115['offsets'], [0, 2, 3])
        self.assertEqual(p115['candidate_eval_idxs'], [7, 3, 9])

    def test_observer_restores_the_function_also_after_an_error(self) -> None:
        mod = _mod()
        holder = types.SimpleNamespace(fn=lambda x, *, k=1: x * k)
        original = holder.fn
        with mod._observe_calls(holder, 'fn') as calls:
            self.assertEqual(holder.fn(3, k=2), 6)
        self.assertIs(holder.fn, original)
        self.assertEqual(calls, [{'args': (3,), 'kwargs': {'k': 2}, 'result': 6}])
        with self.assertRaises(RuntimeError):
            with mod._observe_calls(holder, 'fn'):
                raise RuntimeError('boom')
        self.assertIs(holder.fn, original)


class TestFreezeBlindAndFailClosed(unittest.TestCase):
    def _freeze(self, fx: dict, out: Path, rec: Path | None) -> dict:
        return _mod().freeze(out=out, record_path=rec, **fx)

    def _verify(self, fx: dict, out: Path, rec: Path | None, **kw) -> dict:
        return _mod().verify_freeze(out=out, record_path=rec, **fx, **kw)

    def test_freeze_hashes_opaque_bytes_only_and_opens_no_upstream_file_for_parsing(self) -> None:
        mod = _mod()
        from experiments import move_tagger_multi as mtm
        with tempfile.TemporaryDirectory() as td:
            root = Path(os.path.realpath(td))
            fx = _build_blind_fixture(root)
            out, rec = root / 'mv125-out', root / 'prereg125.json'
            opened: list[tuple[str, str]] = []
            real_path_open = Path.open

            def _tracking_open(self, mode='r', *args, **kwargs):
                opened.append((str(self), mode))
                return real_path_open(self, mode, *args, **kwargs)

            forbidden = AssertionError('Step 1 must not parse or load anything')
            before = {name: name in sys.modules for name in ('torch', 'transformers')}
            with mock.patch.object(np, 'load', side_effect=forbidden), \
                    mock.patch.object(json, 'load', side_effect=forbidden), \
                    mock.patch.object(json, 'loads', side_effect=forbidden), \
                    mock.patch.object(mtm, '_load_json', side_effect=forbidden), \
                    mock.patch.object(mod, '_load_npz', side_effect=forbidden), \
                    mock.patch.object(mod, '_load_real_units', side_effect=forbidden), \
                    mock.patch.object(Path, 'open', _tracking_open):
                frz = self._freeze(fx, out, rec)
            self.assertEqual({name: name in sys.modules for name in before}, before)

            # Every pinned upstream file was opened, as raw bytes, and nothing was opened in another mode.
            upstream_roots = (str(root / 'u115'), str(root / 'u121'), str(root / 'public-src'))
            upstream_opens = [(p, m) for p, m in opened if p.startswith(upstream_roots)]
            n_pinned = sum(len(files) for group in frz['upstream_sha256'].values() for files in (
                group.values() if all(isinstance(v, dict) for v in group.values()) else [group]
            ))
            self.assertEqual(n_pinned, 36 + 23 + 5 + 5 + 11 + 3)
            self.assertEqual(len(upstream_opens), n_pinned)
            self.assertEqual({m for _, m in upstream_opens}, {'rb'})

            self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])
            for flag in ('step2_run', 'upstream_json_parsed', 'np_load_called', 'model_weights_loaded'):
                self.assertIs(frz[flag], False)
            self.assertEqual((frz['gpu_runs'], frz['requests_sent'], frz['cloud_spend_usd']), (0, 0, 0.0))
            self.assertEqual(sorted(frz['upstream_sha256']), sorted(mod.UPSTREAM_GROUPS))
            for group in mod.OWN_UPSTREAM_GROUPS:
                self.assertEqual(frz['upstream_sha256'][group], fx['expected_sha256'][group])
            self.assertEqual(frz['upstream_sha256']['mv115_inputs'], fx['mv115_cfg']['expected_sha256'])
            self.assertEqual(frz['upstream_sha256']['mv121_inputs'], fx['mv121_cfg']['expected_sha256'])

            ver = self._verify(fx, out, rec)
            self.assertIs(ver['ok'], True)
            self.assertEqual(ver['files'], ['freeze.json'])
            self.assertEqual(ver['freeze_sha256'], _sha(out / 'freeze.json'))
            self.assertEqual(ver['record_sha256'], _sha(rec))
            record = json.loads(rec.read_text(encoding='utf-8'))
            self.assertEqual(record['status'], 'frozen')
            self.assertEqual(record['freeze_sha256'], ver['freeze_sha256'])

    def test_freeze_record_states_the_format_units_control_and_reuse(self) -> None:
        mod = _mod()
        with tempfile.TemporaryDirectory() as td:
            root = Path(os.path.realpath(td))
            fx = _build_blind_fixture(root)
            frz = self._freeze(fx, root / 'out', None)
            fmt = frz['published_format']
            self.assertEqual(fmt['source']['commit'], '41f185413312ed9b3904ec03963fe899693498e0')
            self.assertEqual(fmt['source']['repository'], 'https://github.com/derenlei/FactCG')
            self.assertEqual(fmt['calls']['inference_template']['second_option_line'], '- No\n')
            self.assertEqual(fmt['calls']['training_template']['second_option_line'], '-No\n')
            self.assertEqual(
                fmt['calls']['inference_template']['template_sha256'],
                'e153b26f5893ca0c2b4eaede9529fc653ff0b3d98fe4d87a8ab6eee2b7116489',
            )
            self.assertEqual(fmt['tokenizer_call']['truncation'], 'only_first')
            self.assertEqual(fmt['tokenizer_call']['max_length'], 2048)
            self.assertEqual(fmt['tokenizer_call']['padding'], 'longest')
            self.assertEqual(fmt['label_index'], {**fmt['label_index'], 'grounded': 1, 'ungrounded': 0})
            self.assertEqual(fmt['score_definition'], 'logits[:, 1] - logits[:, 0]')
            self.assertIs(fmt['chunking']['done'], False)
            self.assertIsNone(fmt['new_dependency'])
            self.assertEqual(sorted(k for k in frz['units'] if k.startswith('MV-')), ['MV-115', 'MV-121'])
            self.assertEqual(frz['units']['MV-121']['directions'], 2)
            self.assertEqual(frz['control_check']['margin'], 2.0)
            self.assertEqual(frz['control_check']['governing_call'], 'inference_template')
            self.assertEqual(frz['control_check']['calls_shown'], ['plain_pair', 'inference_template', 'training_template'])
            self.assertEqual(frz['bootstrap_draws'], 2000)
            self.assertEqual(frz['seeds']['paired_boot_seed'], 125100)
            self.assertEqual(frz['reuse']['parity_lock']['atol'], 1e-12)
            self.assertIs(frz['reuse']['deberta_nli_features']['deberta_nli_model_loaded_in_step2'], False)
            self.assertEqual(frz['evaluation_spec']['audited_verdicts'], mod.AUDITED_VERDICTS)
            self.assertEqual(frz['scoring_spec']['precision_cuda'], 'bfloat16_autocast')
            self.assertIs(frz['scoring_spec']['local_files_only'], True)
            for axis in ('mv125_control_verdict', 'mv125_template_agreement_verdict', 'mv125_factcg_negatives_summary_verdict'):
                self.assertIn(axis, frz['verdict_rules'])
            self.assertIn('control_stopped_run', frz['verdict_rules']['mv125_factcg_negatives_summary_verdict'])
            # The record names the pinned code files: this module and what the two audited evaluators pin.
            self.assertEqual(frz['code_files_pinned'], sorted(frz['code_sha256']))
            # The planner amendment before the audit: the bound, the counts, the batches, the superseded freeze.
            self.assertTrue(frz['version'].endswith('-v2'))
            checks = frz['units']['unit_checks_in_score']
            self.assertEqual(checks['stop_bound_tokens'], 2048)
            self.assertEqual(checks['report_threshold_tokens'], 512)
            self.assertEqual(checks['premise_whitespace_tokens_allowed'], 550)
            batching = frz['scoring_spec']['batching']
            self.assertEqual(batching['max_prompts_per_batch'], {'MV-115': 40, 'MV-121': 32})
            self.assertEqual(batching['max_prompts_times_longest_squared'], 40 * 512 * 512)
            self.assertEqual(batching['max_padded_tokens_per_batch'], 40 * 512)
            self.assertEqual(batching['max_prompts_of_2048_tokens_in_a_batch'], 2)
            self.assertEqual(frz['scoring_spec']['batch_size'], {'MV-115': 40, 'MV-121': 32})
            self.assertIn('batches', frz['scoring_spec']['latency_spec'])
            self.assertIs(frz['evaluation_spec']['prompt_length_report']['read_by_a_verdict_rule'], False)
            amendment = frz['amendment']
            self.assertEqual(amendment['supersedes']['freeze_sha256'], SUPERSEDED_FREEZE_SHA256)
            self.assertEqual(amendment['supersedes']['head'], SUPERSEDED_HEAD)
            self.assertEqual(amendment['decided_with'], {
                'real_data_reads': 0, 'tokenizer_outputs_on_real_data': 0, 'model_weight_loads': 0, 'gpu_runs': 0,
            })
            self.assertEqual(len(amendment['changes']), 4)

    def test_amendment_leaves_the_rest_of_the_freeze_as_it_was(self) -> None:
        mod = _mod()
        spec = json.loads(json.dumps(mod._static_spec()))
        evaluation_spec = {k: v for k, v in spec['evaluation_spec'].items() if k != 'prompt_length_report'}
        scoring_spec = {k: v for k, v in spec['scoring_spec'].items() if k not in ('batching', 'latency_spec')}
        latency_spec = {k: v for k, v in spec['scoring_spec']['latency_spec'].items() if k != 'batches'}
        now = {
            **{k: spec[k] for k in (
                'published_format', 'control_check', 'reuse', 'bootstrap_draws', 'seeds', 'verdict_rules',
                'upstream_verdict_rules', 'step2_preconditions', 'disclaimer',
            )},
            'evaluation_spec': evaluation_spec,
            'scoring_spec': scoring_spec,
            'latency_spec': latency_spec,
            'step2_commands': mod._step2_commands(mod.OUT, mod.RECORD),
            'step2_outputs': list(mod.STEP2_ONLY_FILES),
            'own_upstream_pins': mod.DEFAULT_EXPECTED_SHA256,
        }
        self.assertEqual(sorted(now), sorted(UNCHANGED_SECTION_SHA256))
        for key, obj in now.items():
            self.assertEqual(_canonical_sha(obj), UNCHANGED_SECTION_SHA256[key], key)

    def test_verify_freeze_refuses_changed_code_upstream_extra_file_and_record(self) -> None:
        mod = _mod()
        with tempfile.TemporaryDirectory() as td:
            root = Path(os.path.realpath(td))
            fx = _build_blind_fixture(root)
            out, rec = root / 'mv125-out', root / 'prereg125.json'
            self._freeze(fx, out, rec)
            self.assertIs(self._verify(fx, out, rec)['ok'], True)

            # 1. A changed code file (any one of the pinned files).
            real_hashes = mod._code_hashes()
            for fname in (Path(mod.__file__).name, 'd112_g07_zeroshot_nli_support_rescue.py', 'move_tagger_multi.py'):
                tampered = dict(real_hashes)
                tampered[fname] = '0' * 64
                with mock.patch.object(mod, '_code_hashes', return_value=tampered):
                    with self.assertRaises(SystemExit) as ctx:
                        self._verify(fx, out, rec)
                self.assertIn('code has changed', str(ctx.exception))

            # 2. A changed upstream file in every group (inputs, stored outputs, public source, snapshot extras).
            targets = [
                Path(fx['mv115_cfg']['dirs']['mv112_dir']) / 'candidates_manifest.json',
                Path(fx['mv121_cfg']['dirs']['mv108_dir']) / 'funnel_manifest.json',
                Path(fx['mv115_cfg']['out']) / 'zeroshot_scores.npz',
                Path(fx['mv121_cfg']['out']) / 'results.json',
                Path(fx['public_src_dir']) / 'repo/factcg/utils.py',
                Path(fx['public_src_dir']) / 'pins.json',
                Path(fx['mv115_cfg']['dirs']['factcg_dir']) / 'special_tokens_map.json',
                Path(os.path.realpath(Path(fx['mv115_cfg']['dirs']['factcg_dir']) / 'model.safetensors')),
            ]
            for target in targets:
                original = target.read_bytes()
                target.write_bytes(original + b'X')
                with self.assertRaises(SystemExit, msg=str(target)):
                    self._verify(fx, out, rec)
                # Also refused when the caller passes no expected hashes: the freeze's own pins still hold.
                with self.assertRaises(SystemExit, msg=str(target)):
                    self._verify({**fx, 'expected_sha256': None}, out, rec)
                target.write_bytes(original)
            self.assertIs(self._verify(fx, out, rec)['ok'], True)

            # 3. An extra file in the out dir (Step 1 holds one file; unknown names are refused also in Step 2).
            (out / 'stray.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                self._verify(fx, out, rec)
            with self.assertRaises(SystemExit):
                self._verify(fx, out, rec, allow_step2_outputs=True)
            (out / 'stray.json').unlink()
            (out / 'score_summary.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                self._verify(fx, out, rec)
            self.assertIs(self._verify(fx, out, rec, allow_step2_outputs=True)['ok'], True)
            (out / 'score_summary.json').unlink()

            # 4. A changed record, and a changed freeze.
            rec_obj = json.loads(rec.read_text(encoding='utf-8'))
            for mutate in (
                lambda d: d['control_check'].__setitem__('margin', 1.0),
                lambda d: d.__setitem__('freeze_sha256', '0' * 64),
                lambda d: d.__setitem__('status', 'draft'),
                lambda d: d['step2_commands'].__setitem__('score', 'echo changed'),
                lambda d: d.__setitem__('surplus', 1),
            ):
                bad = copy.deepcopy(rec_obj)
                mutate(bad)
                rec.write_text(json.dumps(bad), encoding='utf-8')
                with self.assertRaises(SystemExit):
                    self._verify(fx, out, rec)
            rec.write_text(json.dumps(rec_obj, indent=2) + '\n', encoding='utf-8')
            self.assertIs(self._verify(fx, out, rec)['ok'], True)

            frz_path = out / 'freeze.json'
            frz_text = frz_path.read_text(encoding='utf-8')
            frz_obj = json.loads(frz_text)
            for mutate in (
                lambda d: d.__setitem__('gpu_runs', False),
                lambda d: d.__setitem__('requests_sent', 1),
                lambda d: d.__setitem__('model_weights_loaded', True),
                lambda d: d.__setitem__('bootstrap_draws', 200),
                lambda d: d['seeds'].__setitem__('paired_boot_seed', 1),
                lambda d: d['control_check'].__setitem__('margin', 0.5),
                lambda d: d['control_check']['premises'].__setitem__(0, 'Another premise.'),
                lambda d: d['published_format']['calls']['inference_template'].__setitem__('template_sha256', '0' * 64),
                lambda d: d['published_format']['tokenizer_call'].__setitem__('max_length', 512),
                lambda d: d['verdict_rules'].__setitem__('fail_closed', 'none'),
                lambda d: d['evaluation_spec']['audited_verdicts']['MV-115'].__setitem__(
                    'g07_2_nli_rescue_bar_verdict', 'rescues_g07_2_bar'),
                lambda d: d['upstream_sha256'].pop('factcg_public_source'),
                lambda d: d.__setitem__('row', 'MV-999'),
                lambda d: d['units']['MV-121'].__setitem__('directions', 1),
                lambda d: d['units']['unit_checks_in_score'].__setitem__('prompt_tokens', 'not checked'),
                lambda d: d['reuse']['parity_lock'].__setitem__('atol', 1e-6),
                lambda d: d['reuse']['replay_guard'].__setitem__('min_pearson', 0.5),
                lambda d: d['scoring_spec']['batch_size'].__setitem__('MV-121', 8),
                lambda d: d['units']['unit_checks_in_score'].__setitem__('stop_bound_tokens', 512),
                lambda d: d['units']['unit_checks_in_score'].__setitem__('report_threshold_tokens', 2048),
                lambda d: d['scoring_spec']['batching'].__setitem__('max_prompts_times_longest_squared', 10 ** 9),
                lambda d: d['scoring_spec']['batching']['max_prompts_per_batch'].__setitem__('MV-115', 400),
                lambda d: d['evaluation_spec']['prompt_length_report'].__setitem__('read_by_a_verdict_rule', True),
                lambda d: d['amendment']['supersedes'].__setitem__('freeze_sha256', '0' * 64),
                lambda d: d.pop('amendment'),
                lambda d: d.__setitem__('version', 'd112-mv125-factcg-published-format-rescore-v1'),
                lambda d: d['evaluation_spec'].__setitem__('comparisons', []),
                lambda d: d['step2_commands'].__setitem__('score', 'echo changed'),
                lambda d: d.__setitem__('step2_outputs', ['results.json']),
            ):
                bad = copy.deepcopy(frz_obj)
                mutate(bad)
                frz_path.write_text(json.dumps(bad), encoding='utf-8')
                # The record follows the changed freeze, so the change itself is what gets refused.
                rec.write_text(json.dumps({
                    'status': 'frozen',
                    'freeze_sha256': hashlib.sha256(frz_path.read_bytes()).hexdigest(),
                    **bad,
                }), encoding='utf-8')
                with self.assertRaises(SystemExit):
                    self._verify(fx, out, rec)
                with self.assertRaises(SystemExit):
                    self._verify(fx, out, None)
            frz_path.write_text(frz_text, encoding='utf-8')
            rec.write_text(json.dumps(rec_obj, indent=2) + '\n', encoding='utf-8')
            # A freeze made with a record is not accepted without it (the frozen commands name the record).
            with self.assertRaises(SystemExit):
                self._verify(fx, out, None)
            self.assertIs(self._verify(fx, out, rec)['ok'], True)

    def test_freeze_refuses_tracked_out_dir_existing_step2_output_and_wrong_expected_hash(self) -> None:
        mod = _mod()
        from experiments import move_tagger_multi as mtm
        with tempfile.TemporaryDirectory() as td:
            root = Path(os.path.realpath(td))
            fx = _build_blind_fixture(root)
            with self.assertRaises(SystemExit):
                self._freeze(fx, mtm.REPO / 'experiments' / 'mv125-should-not-exist', None)
            self.assertFalse((mtm.REPO / 'experiments' / 'mv125-should-not-exist').exists())
            for name in mod.STEP2_ONLY_FILES:
                out = root / f'out-{name}'
                out.mkdir()
                (out / name).write_text('{}', encoding='utf-8')
                with self.assertRaises(SystemExit):
                    self._freeze(fx, out, None)
            for group in mod.OWN_UPSTREAM_GROUPS:
                wrong = copy.deepcopy(fx['expected_sha256'])
                first = sorted(wrong[group])[0]
                wrong[group][first] = '0' * 64
                with self.assertRaises(SystemExit):
                    self._freeze({**fx, 'expected_sha256': wrong}, root / f'out-wrong-{group}', None)
            other_cfg = copy.deepcopy(fx['mv121_cfg'])
            other_cfg['dirs']['factcg_dir'] = root / 'another-snapshot'
            with self.assertRaises(SystemExit):
                self._freeze({**fx, 'mv121_cfg': other_cfg}, root / 'out-two-snapshots', None)

    def test_code_pins_are_this_module_plus_what_the_two_evaluators_pin(self) -> None:
        mod = _mod()
        from experiments import d112_g05_nli_relocation_placement_rescue as mv121
        from experiments import d112_g07_zeroshot_nli_support_rescue as mv115
        pins = mod._code_hashes()
        own = Path(mod.__file__).name
        self.assertEqual(set(pins), {own} | set(mv115._code_hashes()) | set(mv121._code_hashes()))
        self.assertEqual(pins[own], _sha(Path(mod.__file__)))
        for name, digest in {**mv115._code_hashes(), **mv121._code_hashes()}.items():
            self.assertEqual(pins[name], digest)
        # Every repository module this file imports directly is pinned.
        tree = ast.parse(Path(mod.__file__).read_text(encoding='utf-8'))
        direct = [
            alias.name for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'experiments'
            for alias in node.names
        ]
        self.assertGreaterEqual(len(direct), 9)
        for name in direct:
            self.assertIn(f'{name}.py', pins)
        self.assertFalse([
            node for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] in ('analysis', 'service')
        ])

    def test_step2_commands_pass_bash_n_and_give_one_valid_claim_for_each_c(self) -> None:
        mod = _mod()
        claim_re = re.compile(CLAIM_RE_PARTS)
        if GQ_CORE.is_file():  # the live definition, where the queue tool is installed
            live = GQ_CORE.read_text(encoding='utf-8')
            block = live[live.index('CLAIM_RE = re.compile('):]
            block = block[:block.index('\n)\n')]
            live_pattern = ''.join(ast.literal_eval(line.strip()) for line in block.splitlines()[1:])
            self.assertEqual(live_pattern, CLAIM_RE_PARTS)
        cmds = mod._step2_commands(mod.OUT, mod.RECORD)
        self.assertEqual(list(cmds), ['verify_freeze', 'score', 'evaluate'])
        expected_claims = {
            'verify_freeze': ['cpu:2'],
            'score': ['gpu.3090:1', 'cpu:4'],
            'evaluate': ['cpu:4'],
        }
        for key, cmd in cmds.items():
            proc = subprocess.run(['bash', '-n', '-c', cmd], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            toks = shlex.split(cmd)
            sep = toks.index('--')
            head, tail = toks[:sep], toks[sep + 1:]
            self.assertEqual(head[:2], ['/work/gpuqueue/bin/gq', 'run'])
            claims = [head[i + 1] for i, t in enumerate(head) if t == '-c']
            self.assertEqual(claims, expected_claims[key])
            for claim in claims:
                self.assertIsNotNone(claim_re.match(claim), claim)
                self.assertNotIn(' ', claim)
            self.assertTrue(head[head.index('-n') + 1].startswith('embed-write MV-125'))
            self.assertIn('-e', head)
            cpu = next(c for c in claims if c.startswith('cpu:')).split(':')[1]
            for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
                self.assertIn(f'{var}={cpu}', tail)
            self.assertIn(f'thread cap {cpu}', head[head.index('-n') + 1])
            self.assertEqual(tail[0], 'env')
            self.assertIn('PYTHONPATH=.', tail)
            self.assertEqual(tail[tail.index('-m') + 1], f'experiments.{mod.GATE}')
            self.assertEqual(tail[tail.index('-m') + 2], key.replace('_', '-'))
            self.assertEqual(tail[tail.index('--out') + 1], '/work/embed-write/output/moves/mv125-r313')
            self.assertEqual(
                tail[tail.index('--record') + 1], f'experiments/preregistration/{mod.GATE}.json',
            )
            python = tail[tail.index('-m') - 1]
            if key == 'score':
                self.assertEqual(python, '/work/embed-write-train/venv/bin/python')
                for var in ('HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1', 'RAYON_NUM_THREADS=4'):
                    self.assertIn(var, tail)
            else:
                self.assertEqual(python, '/work/embed-write/.venv/bin/python')
        self.assertIn('--no-record', mod._step2_commands(mod.OUT, None)['score'])


class TestStep2PipelineOnSyntheticData(unittest.TestCase):
    """score and evaluate end to end on synthetic 'audited' runs of both rows (stub model, CPU)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory()
        cls.root = Path(os.path.realpath(cls._td.name))
        cls._patch = None
        try:
            mod = _mod()
            cls.fx = _build_audited_fixture(cls.root / 'audited')
            # The synthetic 'audited' runs have their own verdicts; the freeze under test names those.
            cls.synthetic_audited = {
                row: json.loads((Path(cls.fx[key]['out']) / 'results.json').read_text(encoding='utf-8'))['verdicts']
                for row, key in (('MV-115', 'mv115_cfg'), ('MV-121', 'mv121_cfg'))
            }
            cls._patch = mock.patch.object(mod, 'AUDITED_VERDICTS', cls.synthetic_audited)
            cls._patch.start()
            cls.setup_error = None
        except Exception as exc:  # reported by every test of the class
            cls.fx = None
            cls.setup_error = exc

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._patch is not None:
            cls._patch.stop()
        cls._td.cleanup()

    def setUp(self) -> None:
        if self.setup_error is not None:
            raise self.setup_error

    def _frozen(self, name: str) -> tuple[Path, Path]:
        out, rec = self.root / name / 'out', self.root / name / 'prereg125.json'
        _mod().freeze(out=out, record_path=rec, **self.fx)
        return out, rec

    def _score(
        self, out: Path, rec: Path, events: list, *, mode: str = 'good', lease: str = 'lease-125',
        extra_tokens=None, units_sink: list | None = None,
    ) -> dict:
        mod = _mod()
        stub_torch, stub_tf = _make_stubs(events, mode=mode, extra_tokens=extra_tokens)
        orig_load = mod._load_real_units

        def _tracked(*args, **kwargs):
            events.append(('load_real',))
            units = orig_load(*args, **kwargs)
            if units_sink is not None:
                units_sink.append(units)
            return units

        with mock.patch.dict(sys.modules, {'torch': stub_torch, 'transformers': stub_tf}), \
                mock.patch.object(mod, '_load_real_units', side_effect=_tracked), \
                mock.patch.dict(os.environ, {'GQ_LEASE_ID': lease}, clear=False):
            return mod.score(out=out, record_path=rec, **self.fx)

    def test_end_to_end_control_first_then_rescore_parity_lock_and_all_axes(self) -> None:
        mod = _mod()
        from experiments import d112_g05_nli_relocation_placement_rescue as mv121
        from experiments import d112_g07_zeroshot_nli_support_rescue as mv115
        out, rec = self._frozen('e2e')
        events: list = []
        summary = self._score(out, rec, events)

        # The control check ran on all three calls before any real data was opened or scored.
        kinds = [e[0] for e in events]
        i_load = kinds.index('load_real')
        i_first_real = kinds.index('real')
        self.assertLess(i_load, i_first_real)
        control_calls = [e[1] for e in events[:i_load] if e[0] == 'control']
        self.assertEqual(len(control_calls), 3 * 24)
        self.assertEqual(sorted(set(control_calls)), sorted(mod.CALLS))
        self.assertNotIn('real', kinds[:i_load])
        self.assertEqual(kinds.count('load_real'), 1)
        self.assertEqual(kinds.count('load_model'), 1)  # FactCG only; DeBERTa-NLI is never loaded

        # The calls are the pinned ones.
        tok = [e for e in events if e[0] == 'tokenize']
        for _, form, pad_token, kwargs in tok:
            if form == 'single':
                self.assertEqual(
                    kwargs, {'max_length': 2048, 'truncation': 'only_first', 'padding': 'longest', 'return_tensors': 'pt'},
                )
                self.assertEqual(pad_token, '[SEP]')  # pad token set to the eos token, as the authors' code does
            else:
                self.assertEqual(kwargs, {'padding': True, 'truncation': True, 'max_length': 512, 'return_tensors': 'pt'})
                self.assertEqual(pad_token, '[PAD]')
        for _, call, input_keys in (e for e in events if e[0] == 'forward'):
            if call == mod.PLAIN_CALL:
                self.assertEqual(input_keys, ['attention_mask', 'input_ids'])
            else:
                self.assertEqual(input_keys, ['attention_mask', 'input_ids', 'token_type_ids'])

        self.assertIs(summary['stopped_by_control'], False)
        self.assertEqual(summary['lease_id'], 'lease-125')
        self.assertEqual(summary['mv125_control_verdict'], 'control_passed_primary_call')
        self.assertEqual(
            sorted(p.name for p in out.iterdir()),
            ['control_check.json', 'factcg_rescore.npz', 'freeze.json', 'latency_benchmark.json', 'score_summary.json'],
        )
        for row in mod.ROWS:
            self.assertIs(summary['unit_checks'][row]['ok'], True)
            for call in mod.TEMPLATE_CALLS:
                self.assertEqual(summary['unit_checks'][row]['calls'][call]['n_over_512'], 0)
        # The plain-pair replay reproduces the stored scores of the synthetic audited runs exactly.
        self.assertEqual(summary['plain_pair_replay']['MV-115']['factcg_grounded_logit']['max_abs_diff'], 0.0)
        for k in mod.MV121_FACTCG_FEATURE_KEYS:
            self.assertEqual(summary['plain_pair_replay']['MV-121'][k]['max_abs_diff'], 0.0)
        n_real = {call: sum(1 for e in events if e == ('real', call)) for call in mod.CALLS}
        n_pairs_total = summary['n_pairs']['MV-115'] + summary['n_pairs']['MV-121']
        warm = n_real[mod.PLAIN_CALL] - n_pairs_total
        self.assertGreater(warm, 0)  # warm-up passes are not timed and not kept
        self.assertEqual(n_real, {call: n_pairs_total + warm for call in mod.CALLS})

        lat = json.loads((out / 'latency_benchmark.json').read_text(encoding='utf-8'))
        self.assertEqual(lat['units'], {'MV-115': 'query', 'MV-121': 'candidate'})
        frozen = json.loads((out / 'freeze.json').read_text(encoding='utf-8'))
        self.assertEqual(lat['batching_rule'], frozen['scoring_spec']['batching'])  # how batches were formed
        for row in mod.ROWS:
            for call in mod.CALLS:
                block = lat['rows'][row][call]
                self.assertEqual(block['n_bench'], summary['n_units'][row])  # every unit timed, no sample
                self.assertEqual(block['n_pairs'], summary['n_pairs'][row])
                self.assertGreater(block['median_ms'], 0.0)
                self.assertGreater(block['ms_per_pair_total'], 0.0)
                # No prompt of the synthetic rows is long, so the batches are the fixed-size ones.
                self.assertEqual(block['batching']['max_prompts_per_batch'], mod.BATCH_SIZE[row])
                self.assertEqual(block['batching']['n_batches_closed_by_token_bound'], 0)
                self.assertLessEqual(block['batching']['max_prompts_in_a_batch'], mod.BATCH_SIZE[row])
                self.assertGreaterEqual(block['batching']['n_batches'], summary['n_units'][row])

        # score runs once for a freeze.
        with self.assertRaises(SystemExit):
            self._score(out, rec, [])

        res = mod.evaluate(out=out, record_path=rec, **self.fx, bootstrap_draws=DRAWS)
        self.assertIs(res['stopped_by_control'], False)
        self.assertTrue((out / 'results.json').is_file())
        stored = json.loads((out / 'results.json').read_text(encoding='utf-8'))
        self.assertEqual(stored['verdicts'], res['verdicts'])

        # The counts of prompts longer than 512 tokens are reported (here 0), beside the verdicts.
        report = res['prompt_length_report']
        self.assertEqual(stored['prompt_length_report'], json.loads(json.dumps(report)))
        self.assertIs(report['read_by_a_verdict_rule'], False)
        for row in mod.ROWS:
            for call in mod.CALLS:
                cell = report['rows'][row]['calls'][call]
                self.assertEqual(cell['n_prompts'], summary['n_pairs'][row])
                self.assertEqual(cell['n_units'], summary['n_units'][row])
                self.assertEqual((cell['n_prompts_over_512'], cell['share_of_prompts_over_512']), (0, 0.0))
                self.assertEqual(cell['n_units_with_a_prompt_over_512'], 0)

        # Parity lock: the audited_inputs replay reproduces both synthetic audited results.json files.
        for row in mod.ROWS:
            self.assertIs(res['parity_lock'][row]['ok'], True)
            self.assertLessEqual(res['parity_lock'][row]['max_abs_diff'], 1e-12)
            self.assertGreater(res['parity_lock'][row]['numeric_leaves'], 100)
            self.assertEqual(
                res['replays'][row][mod.AUDITED_KIND]['results_sha256'],
                _sha(Path(self.fx['mv115_cfg' if row == 'MV-115' else 'mv121_cfg']['out']) / 'results.json'),
            )

        # Only the FactCG arrays differ between the stored score files and the template work folders.
        for kind in mod.REPLAY_KINDS:
            w115 = out / 'replay' / 'mv115' / kind
            w121 = out / 'replay' / 'mv121' / kind
            src115, src121 = Path(self.fx['mv115_cfg']['out']), Path(self.fx['mv121_cfg']['out'])
            self.assertEqual(_sha(w115 / 'freeze.json'), _sha(src115 / 'freeze.json'))
            self.assertEqual(_sha(w121 / 'freeze.json'), _sha(src121 / 'freeze.json'))
            with np.load(w115 / 'zeroshot_scores.npz') as new, np.load(src115 / 'zeroshot_scores.npz') as old:
                self.assertEqual(sorted(new.files), sorted(old.files))
                changed = sorted(k for k in old.files if not np.array_equal(new[k], old[k]))
                self.assertEqual(changed, [] if kind == mod.AUDITED_KIND else sorted(mod.MV115_FACTCG_ARRAYS))
            with np.load(w121 / 'nli_relocation_scores.npz') as new, np.load(src121 / 'nli_relocation_scores.npz') as old:
                self.assertEqual(sorted(new.files), sorted(old.files))
                changed = sorted(k for k in old.files if not np.array_equal(new[k], old[k]))
                self.assertEqual(changed, [] if kind == mod.AUDITED_KIND else sorted(mod.MV121_FACTCG_FEATURE_KEYS))
            lat115 = json.loads((w115 / 'latency_benchmark.json').read_text(encoding='utf-8'))
            lat121 = json.loads((w121 / 'latency_benchmark.json').read_text(encoding='utf-8'))
            self.assertEqual(lat115['deberta_nli']['median_ms'], 88.0)  # the audited DeBERTa-NLI figure stays
            if kind == mod.AUDITED_KIND:
                self.assertEqual(lat115['factcg']['median_ms'], 85.0)
            else:
                self.assertEqual(lat115['factcg']['median_ms'], lat['rows']['MV-115'][kind]['median_ms'])
                self.assertEqual(lat121['models']['factcg']['median_ms'], lat['rows']['MV-121'][kind]['median_ms'])

        # Every axis of both rows is re-read beside its audited value, for both templates.
        v = res['verdicts']
        self.assertEqual(v['mv125_control_verdict'], 'control_passed_primary_call')
        self.assertIn(v['mv125_factcg_negatives_summary_verdict'], (
            'factcg_negatives_hold_in_published_format', 'factcg_negatives_change_in_published_format',
        ))
        self.assertIn(v['mv125_template_agreement_verdict'], ('templates_agree_on_every_axis', 'templates_differ_on_an_axis'))
        for row, upstream in (('MV-115', mv115), ('MV-121', mv121)):
            self.assertEqual(sorted(v['row_axes_reread'][row]), sorted(upstream.VERDICT_RULES))
            for axis, cell in v['row_axes_reread'][row].items():
                self.assertEqual(cell['audited'], mod.AUDITED_VERDICTS[row][axis])
                for call in mod.TEMPLATE_CALLS:
                    self.assertEqual(cell[call], res['replays'][row][call]['verdicts'][axis])
                    self.assertIn(cell[call], mod.AXIS_VALUES[row][axis])

        # Paired differences on the same rows, with intervals, for the three comparisons.
        comparisons = [f'{a}_minus_{b}' for a, b in mod.COMPARISONS]
        self.assertEqual(sorted(res['paired_differences']['MV-115']), sorted(comparisons))
        self.assertEqual(sorted(res['paired_differences']['MV-121']), sorted(comparisons))
        some_change = False
        for comp in comparisons:
            block115 = res['paired_differences']['MV-115'][comp]
            for sl in ('all_eligible', 'mv94_b2_74_slice'):
                self.assertEqual(sorted(block115[sl]['arms']), sorted(mv115.PRIMARY_ARMS))
                for arm in mv115.PRIMARY_ARMS:
                    self.assertEqual(sorted(block115[sl]['arms'][arm]), sorted(mv115.DELTA_METRIC_KEYS))
                    for mk, stat in block115[sl]['arms'][arm].items():
                        self.assertIn(stat['direction'], ('ci_above_zero', 'ci_below_zero', 'ci_includes_zero'))
                        self.assertLessEqual(stat['ci_lo'], stat['ci_hi'])
                        some_change = some_change or stat['n_rows_changed'] > 0
                for mk in mv115.DELTA_METRIC_KEYS:  # the DeBERTa-NLI arm cannot move
                    nli_stat = block115[sl]['arms']['deberta_nli_zeroshot_top40'][mk]
                    self.assertEqual((nli_stat['figure'], nli_stat['n_rows_changed']), (0.0, 0))
            block121 = res['paired_differences']['MV-121'][comp]
            self.assertEqual(sorted(block121), sorted(mv121.PRIMARY_ARMS))
            for arm in mv121.PRIMARY_ARMS:
                for key in ('delta_pr_auc', 'delta_recall_at_1ff'):
                    self.assertIn(block121[arm][key]['direction'], (
                        'ci_above_zero', 'ci_below_zero', 'ci_includes_zero', 'not_evaluable',
                    ))
                self.assertEqual(block121[arm]['n_items'], 60)
        self.assertTrue(some_change)
        self.assertGreater(
            res['paired_differences']['MV-121'][comparisons[0]]['two_layer_mv102_nli_fast_oof']['n_items_changed'], 0,
        )

        # Deterministic: a second evaluate gives the same record.
        res2 = mod.evaluate(out=out, record_path=rec, **self.fx, bootstrap_draws=DRAWS)
        self.assertEqual(json.loads(json.dumps(res)), json.loads(json.dumps(res2)))
        ver = mod.verify_freeze(out=out, record_path=rec, **self.fx, allow_step2_outputs=True)
        self.assertEqual(ver['files'], sorted(['freeze.json', *mod.STEP2_ONLY_FILES]))
        # The observers are gone: the upstream functions are the originals again.
        self.assertEqual(mv115._eval_slice.__name__, '_eval_slice')
        from experiments import d112_5x_g05_operational_rescue as rescue
        self.assertEqual(rescue.evaluate_oof_operational_metrics_safe.__name__, 'evaluate_oof_operational_metrics_safe')

    def test_evaluate_refuses_tampered_scores_and_a_broken_parity(self) -> None:
        mod = _mod()
        out, rec = self._frozen('tamper')
        self._score(out, rec, [])
        npz = out / 'factcg_rescore.npz'
        original = npz.read_bytes()
        with np.load(npz, allow_pickle=False) as d:
            payload = {k: np.array(d[k]) for k in d.files}

        # A score file that no longer matches score_summary.json.
        tampered = dict(payload)
        key = f'mv115__{mod.PRIMARY_CALL}__grounded_logit'
        tampered[key] = payload[key] + 1.0
        np.savez(npz, **tampered)
        with self.assertRaises(SystemExit) as ctx:
            mod.evaluate(out=out, record_path=rec, **self.fx, bootstrap_draws=DRAWS)
        self.assertIn('sha256 mismatch', str(ctx.exception))
        npz.write_bytes(original)

        # A control file whose verdict does not follow from its scores.
        control_path = out / 'control_check.json'
        control_text = control_path.read_text(encoding='utf-8')
        control = json.loads(control_text)
        control['scores'][mod.PRIMARY_CALL]['unrelated'] = [4.0] * 8
        control_path.write_text(json.dumps(control), encoding='utf-8')
        with self.assertRaises(SystemExit):
            mod.evaluate(out=out, record_path=rec, **self.fx, bootstrap_draws=DRAWS)
        control_path.write_text(control_text, encoding='utf-8')

        # Parity lock: other bootstrap draws than the audited run used give other intervals, so the run refuses.
        with self.assertRaises(SystemExit) as ctx:
            mod.evaluate(out=out, record_path=rec, **self.fx, bootstrap_draws=DRAWS + 5)
        self.assertIn('parity lock', str(ctx.exception))
        self.assertFalse((out / 'results.json').exists())

        # The audited verdicts a freeze names must be the stored ones.
        flipped = copy.deepcopy(self.synthetic_audited)
        axis = 'mv121_target_para_hit_verdict'
        flipped['MV-121'][axis] = next(v for v in mod.AXIS_VALUES['MV-121'][axis] if v != flipped['MV-121'][axis])
        with mock.patch.object(mod, 'AUDITED_VERDICTS', flipped):
            out2, rec2 = self._frozen('flipped')
            self._score(out2, rec2, [])
            with self.assertRaises(SystemExit) as ctx:
                mod.evaluate(out=out2, record_path=rec2, **self.fx, bootstrap_draws=DRAWS)
        self.assertIn('audited verdicts', str(ctx.exception))

    def test_control_failure_stops_the_run_before_any_real_data(self) -> None:
        mod = _mod()
        out, rec = self._frozen('stop')
        events: list = []
        summary = self._score(out, rec, events, mode='broken_primary')
        kinds = [e[0] for e in events]
        self.assertNotIn('load_real', kinds)
        self.assertNotIn('real', kinds)
        self.assertEqual(kinds.count('control'), 3 * 24)
        self.assertIs(summary['stopped_by_control'], True)
        self.assertIs(summary['real_data_opened'], False)
        self.assertEqual(summary['mv125_control_verdict'], 'control_stopped_run')
        self.assertEqual(
            sorted(p.name for p in out.iterdir()), ['control_check.json', 'freeze.json', 'score_summary.json'],
        )
        control = json.loads((out / 'control_check.json').read_text(encoding='utf-8'))
        self.assertIs(control['run_stops'], True)
        self.assertEqual(control['calls'][mod.PRIMARY_CALL]['verdict'], 'does_not_separate')
        self.assertEqual(control['calls'][mod.SENSITIVITY_CALL]['verdict'], 'separates_entailed_from_unrelated')
        self.assertEqual(sorted(control['scores']), sorted(mod.CALLS))  # all three calls shown side by side

        forbidden = AssertionError('a stopped run opens no real data')
        with mock.patch.object(mod, '_load_npz', side_effect=forbidden), \
                mock.patch.object(mod, 'replay_mv115', side_effect=forbidden), \
                mock.patch.object(mod, 'replay_mv121', side_effect=forbidden):
            res = mod.evaluate(out=out, record_path=rec, **self.fx, bootstrap_draws=DRAWS)
        self.assertIs(res['stopped_by_control'], True)
        self.assertEqual(res['verdicts']['mv125_factcg_negatives_summary_verdict'], 'control_stopped_run')
        self.assertEqual(res['verdicts']['mv125_template_agreement_verdict'], 'not_evaluated_control_stopped_run')
        self.assertIsNone(res['verdicts']['row_axes_reread'])
        self.assertIsNone(res['prompt_length_report'])  # no real data was opened, so nothing was counted
        self.assertFalse((out / 'replay').exists())
        self.assertFalse((out / 'factcg_rescore.npz').exists())

    def test_unit_check_refuses_before_any_real_pair_is_scored(self) -> None:
        mod = _mod()
        out, rec = self._frozen('units')
        original_build = mod.build_mv115_pairs
        # A hypothesis of 2,100 words gives prompts over the authors' 2,048 tokens. A premise of 551 words is
        # more than one chunk while its prompt stays under 2,048 tokens, so the chunk rule refuses it.
        for field, n_words, expected in (
            ('hypotheses', 2100, 'exceed 2048 tokens'),
            ('premises', 551, 'whitespace-separated tokens'),
        ):
            def _long(queries, field=field, n_words=n_words):
                pairs = original_build(queries)
                pairs[field] = [' '.join(['word'] * n_words)] + pairs[field][1:]
                return pairs

            events: list = []
            with mock.patch.object(mod, 'build_mv115_pairs', side_effect=_long):
                with self.assertRaises(SystemExit) as ctx:
                    self._score(out, rec, events)
            self.assertIn('refused', str(ctx.exception))
            self.assertIn(expected, str(ctx.exception))
            kinds = [e[0] for e in events]
            self.assertIn('load_real', kinds)
            self.assertNotIn('real', kinds)  # no forward pass on a real pair
            self.assertFalse((out / 'score_summary.json').exists())
            self.assertFalse((out / 'factcg_rescore.npz').exists())

    def test_prompts_of_513_to_2048_tokens_are_scored_counted_and_read_by_no_verdict(self) -> None:
        mod = _mod()
        # Run A: the synthetic rows as they are. Run B: the same texts, but the stub tokenizer counts 600 or
        # 1,900 tokens more for some template prompts (513 to 2,048 tokens in all). Nothing refuses.
        out_a, rec_a = self._frozen('len-a')
        events_a: list = []
        self._score(out_a, rec_a, events_a)
        res_a = mod.evaluate(out=out_a, record_path=rec_a, **self.fx, bootstrap_draws=DRAWS)
        out_b, rec_b = self._frozen('len-b')
        events_b: list = []
        sink: list = []
        summary_b = self._score(out_b, rec_b, events_b, extra_tokens=_extra_tokens, units_sink=sink)
        res_b = mod.evaluate(out=out_b, record_path=rec_b, **self.fx, bootstrap_draws=DRAWS)
        self.assertIs(summary_b['stopped_by_control'], False)
        units = sink[0]

        # The counts and shares, recomputed here from the pairs of the run.
        report = res_b['prompt_length_report']
        some_1900 = False
        for row in mod.ROWS:
            pairs = units[row]
            offs = pairs['offsets']
            n_units = len(offs) - 1
            for call in mod.TEMPLATE_CALLS:
                prompts = [mod.build_prompt(p, h, call) for p, h in zip(pairs['premises'], pairs['hypotheses'])]
                counts = [len(t.split()) + 2 + _extra_tokens(t) for t in prompts]
                self.assertLessEqual(max(counts), 2048)
                some_1900 = some_1900 or max(counts) > 1900
                over = [c > 512 for c in counts]
                touched = sum(1 for u in range(n_units) if any(over[offs[u]:offs[u + 1]]))
                self.assertGreater(sum(over), 0)
                self.assertLess(sum(over), len(over))
                cell = report['rows'][row]['calls'][call]
                self.assertEqual(cell['n_prompts'], len(counts))
                self.assertEqual(cell['max_tokens'], max(counts))
                self.assertEqual(cell['n_prompts_over_512'], sum(over))
                self.assertEqual(cell['share_of_prompts_over_512'], sum(over) / len(over))
                self.assertEqual(cell['n_units'], n_units)
                self.assertEqual(cell['n_units_with_a_prompt_over_512'], touched)
                self.assertEqual(cell['share_of_units_with_a_prompt_over_512'], touched / n_units)
                self.assertEqual(cell['n_prompts_truncated_in_this_call'], 0)
                self.assertEqual(summary_b['unit_checks'][row]['calls'][call]['n_over_2048'], 0)
            self.assertEqual(report['rows'][row]['calls'][mod.PLAIN_CALL]['n_prompts_over_512'], 0)
        self.assertTrue(some_1900)

        # The same scores: a batch split by the bound changes no score.
        with np.load(out_a / 'factcg_rescore.npz') as a, np.load(out_b / 'factcg_rescore.npz') as b:
            self.assertEqual(sorted(a.files), sorted(b.files))
            for key in a.files:
                if key == 'freeze_sha256' or key.endswith('__unit_ms'):
                    continue
                self.assertTrue(np.array_equal(a[key], b[key]), key)

        # No verdict rule reads the counts: every axis, replay and paired difference is the same in both runs.
        dump = lambda obj: json.loads(json.dumps(obj))  # noqa: E731
        self.assertEqual(dump(res_a['verdicts']), dump(res_b['verdicts']))
        self.assertEqual(dump(res_a['paired_differences']), dump(res_b['paired_differences']))
        for row in mod.ROWS:
            for kind in mod.REPLAY_KINDS:
                self.assertEqual(res_a['replays'][row][kind]['verdicts'], res_b['replays'][row][kind]['verdicts'])
        self.assertNotEqual(dump(res_a['prompt_length_report']), dump(report))

        # The batches: every one within the bound, some closed by it; the plain-pair call is batched as before.
        lat_a = json.loads((out_a / 'latency_benchmark.json').read_text(encoding='utf-8'))
        lat_b = json.loads((out_b / 'latency_benchmark.json').read_text(encoding='utf-8'))
        closed = 0
        for row in mod.ROWS:
            self.assertEqual(
                lat_a['rows'][row][mod.PLAIN_CALL]['batching'], lat_b['rows'][row][mod.PLAIN_CALL]['batching'],
            )
            for call in mod.TEMPLATE_CALLS:
                batching = lat_b['rows'][row][call]['batching']
                self.assertLessEqual(batching['max_prompts_times_longest_squared'], mod.BATCH_QUADRATIC_CAP)
                self.assertLessEqual(batching['max_padded_tokens_in_a_batch'], mod.BATCH_PADDED_TOKEN_CAP)
                self.assertLessEqual(batching['max_prompts_in_a_batch'], mod.BATCH_SIZE[row])
                self.assertGreaterEqual(batching['n_batches'], lat_a['rows'][row][call]['batching']['n_batches'])
                closed += batching['n_batches_closed_by_token_bound']
        self.assertGreater(closed, 0)
        n_single = lambda events: sum(1 for e in events if e[0] == 'batch' and e[1] == 'single')  # noqa: E731
        n_pair = lambda events: sum(1 for e in events if e[0] == 'batch' and e[1] == 'pair')  # noqa: E731
        self.assertGreater(n_single(events_b), n_single(events_a))
        self.assertEqual(n_pair(events_b), n_pair(events_a))
        # Every pair is still scored once in each call (warm-up passes aside).
        for call in mod.CALLS:
            self.assertEqual(
                sum(1 for e in events_a if e == ('real', call)), sum(1 for e in events_b if e == ('real', call)),
            )

    def test_evaluate_refuses_a_score_summary_whose_length_counts_do_not_hold(self) -> None:
        mod = _mod()
        out, rec = self._frozen('len-tamper')
        self._score(out, rec, [])
        path = out / 'score_summary.json'
        text = path.read_text(encoding='utf-8')
        for mutate in (
            lambda d: d['unit_checks']['MV-115']['calls'][mod.PRIMARY_CALL].__setitem__('n_over_512', None),
            lambda d: d['unit_checks']['MV-115']['calls'][mod.PRIMARY_CALL].__setitem__('n_over_2048', 1),
            lambda d: d['unit_checks']['MV-121']['calls'][mod.SENSITIVITY_CALL].__setitem__('share_over_512', 0.5),
            lambda d: d['unit_checks'].pop('MV-121'),
            lambda d: d.pop('unit_checks'),
        ):
            bad = json.loads(text)
            mutate(bad)
            path.write_text(json.dumps(bad), encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                mod.evaluate(out=out, record_path=rec, **self.fx, bootstrap_draws=DRAWS)
            self.assertIn('prompt length', str(ctx.exception))
            self.assertFalse((out / 'results.json').exists())
            self.assertFalse((out / 'replay').exists())  # refused before any replay
        path.write_text(text, encoding='utf-8')
        res = mod.evaluate(out=out, record_path=rec, **self.fx, bootstrap_draws=DRAWS)
        self.assertIs(res['prompt_length_report']['read_by_a_verdict_rule'], False)

    def test_score_refuses_when_a_frozen_limit_is_changed_in_code(self) -> None:
        mod = _mod()
        out, rec = self._frozen('limits')
        for attr, value in (
            ('MAX_PROMPT_TOKENS', 5), ('REPORT_PROMPT_TOKENS', 5), ('MAX_PREMISE_WS_TOKENS', 1),
            ('BATCH_QUADRATIC_CAP', 5), ('CONTROL_MARGIN', 0.1),
        ):
            events: list = []
            with mock.patch.object(mod, attr, value):
                with self.assertRaises(SystemExit) as ctx:
                    self._score(out, rec, events)
            self.assertIn('does not match this code', str(ctx.exception))
            self.assertEqual(events, [])  # refused by verify-freeze: nothing loaded, nothing opened

    def test_replay_guard_refuses_when_this_runs_pairs_are_not_the_audited_ones(self) -> None:
        mod = _mod()
        out, rec = self._frozen('guard')
        original_build = mod.build_mv115_pairs

        def _rotated(queries):
            pairs = original_build(queries)
            # Premises moved on by one pair: ids and offsets still match, the scores belong to other pairs.
            pairs['premises'] = pairs['premises'][1:] + pairs['premises'][:1]
            return pairs

        with mock.patch.object(mod, 'build_mv115_pairs', side_effect=_rotated):
            with self.assertRaises(SystemExit) as ctx:
                self._score(out, rec, [])
        self.assertIn('replay', str(ctx.exception))
        self.assertFalse((out / 'score_summary.json').exists())

    def test_cli_freeze_and_verify_freeze_print_ok_and_one_file(self) -> None:
        mod = _mod()
        out = self.root / 'cli' / 'out'
        rec = self.root / 'cli' / 'prereg125.json'
        import contextlib
        import io
        with contextlib.ExitStack() as stack:
            # The command line has no flags for the upstream folders, so the synthetic ones are passed through.
            real_freeze, real_verify = mod.freeze, mod.verify_freeze
            stack.enter_context(mock.patch.object(
                mod, 'freeze', side_effect=lambda **kw: real_freeze(**{**self.fx, **kw})))
            stack.enter_context(mock.patch.object(
                mod, 'verify_freeze', side_effect=lambda **kw: real_verify(**{**self.fx, **kw})))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(mod.main(['freeze', '--out', str(out), '--record', str(rec)]), 0)
                self.assertEqual(mod.main(['verify-freeze', '--out', str(out), '--record', str(rec)]), 0)
        lines = [json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertEqual(lines[0], {'ok': True, 'row': 'MV-125', 'step2_run': False, 'out': str(out)})
        self.assertIs(lines[1]['ok'], True)
        self.assertEqual(lines[1]['files'], ['freeze.json'])
        self.assertEqual(lines[1]['freeze_sha256'], _sha(out / 'freeze.json'))
        self.assertEqual(lines[1]['record_sha256'], _sha(rec))
        shutil.rmtree(out)


if __name__ == '__main__':
    unittest.main()
