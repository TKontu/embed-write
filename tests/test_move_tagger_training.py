"""MV-36's training loop on invented sections and a small randomly initialised encoder.

The gate's Python has no training library, so there this file is skipped; it is run in the training environment and
reported apart, never as a gate pass::

    /work/embed-write-train/venv/bin/python -m unittest tests.test_move_tagger_training
"""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_tagger as t
from experiments.moves_inventory import kappa

HERE = all(importlib.util.find_spec(x) for x in ('torch', 'transformers'))
if HERE:
    import torch
    from transformers import ModernBertConfig, ModernBertModel

GROUPS = 3


def small_encoder():
    torch.manual_seed(0)
    return ModernBertModel(ModernBertConfig(
        vocab_size=40, hidden_size=48, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
        max_position_embeddings=256, pad_token_id=2, bos_token_id=0, eos_token_id=1, cls_token_id=0, sep_token_id=1,
        global_attn_every_n_layers=3, local_attention=32, attn_implementation='sdpa'))


def units(number, label, seed, sentences=12):
    """Sections of three-word sentences. The first word is of one of three groups; ``label(groups, i, rng)`` gives the
    class of sentence i, so a label can follow the sentence before it."""
    rng, out = np.random.default_rng(seed), []
    for s in range(number):
        groups = rng.integers(0, GROUPS, sentences)
        ids, marks = [0], []
        for g in groups:
            ids += [3 + int(g), *rng.integers(10, 40, 2).tolist(), 1]
            marks.append(len(ids) - 1)
        soft = np.zeros((sentences, len(t.CLASSES)))
        soft[np.arange(sentences), [label(groups, i, rng) for i in range(sentences)]] = 1
        out.append(dict(section=s, ids=ids, marks=marks, span=(0, sentences), soft=soft, hard=soft.copy()))
    return out


def before(groups, i, _):
    return int(groups[i - 1]) if i else 0


def at_random(groups, i, rng):
    return int(rng.integers(GROUPS))


@unittest.skipUnless(HERE, 'no training library here; run in the training environment')
class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.engine = t.Engine(small_encoder, 'cpu')

    def held_out_kappa(self, label):
        model, info = self.engine.train(units(60, label, 1), 'soft', 3e-3, 36001, t.SETTINGS['epochs'])
        self.assertTrue(info['finite'])
        test = units(20, label, 2)
        got = t.classes(np.concatenate(self.engine.probabilities(model, test)))
        return kappa(got, t.classes(np.concatenate([u['soft'] for u in test])))

    def test_a_label_that_follows_the_sentence_before_is_learnt_and_one_at_random_is_not(self):
        self.assertGreater(self.held_out_kappa(before), .8)
        self.assertLess(abs(self.held_out_kappa(at_random)), .15)

    def test_loss_is_the_mean_cross_entropy_over_the_sentences_with_a_target(self):
        logits = torch.randn(4, 9, requires_grad=True)
        target = torch.zeros(4, 9)
        target[0, 2], target[1, 2], target[1, 8], target[3, 5] = 1, .5, .5, 1
        logp = torch.log_softmax(logits, 1)
        want = -(logp[0, 2] + (logp[1, 2] + logp[1, 8]) / 2 + logp[3, 5]) / 3
        got = t.loss_of(logits, target)
        self.assertAlmostEqual(float(got), float(want), 5)
        got.backward()
        self.assertEqual(logits.grad[2].abs().max(), 0)  # no target, no loss
        self.assertGreater(logits.grad[[0, 1, 3]].abs().min(), 0)
        none = t.loss_of(logits, torch.zeros(4, 9))
        none.backward()
        self.assertEqual(float(none), 0)

    def test_updates_rates_clipping_and_dropout_are_the_rows(self):
        seen, norms = [], []
        step, clip = torch.optim.AdamW.step, torch.nn.utils.clip_grad_norm_

        def spy(optimiser, *a, **k):
            group, = optimiser.param_groups
            seen.append((group['lr'], group['weight_decay'], group['betas'], group['eps']))
            return step(optimiser, *a, **k)

        def clipped(parameters, limit, *a, **k):
            norms.append(limit)
            return clip(parameters, limit, *a, **k)
        with mock.patch.object(torch.optim.AdamW, 'step', spy), \
                mock.patch.object(torch.nn.utils, 'clip_grad_norm_', clipped):
            model, info = self.engine.train(units(5, before, 1), 'soft', 1e-3, 36001, 2)
        # five sections are three updates an epoch, the last of one section; the schedule is that of twelve epochs
        np.testing.assert_allclose([x[0] for x in seen], [1e-3 * t.factor(i, 36) for i in range(6)])
        self.assertEqual({x[1:] for x in seen}, {(.01, (.9, .999), 1e-8)})
        self.assertEqual((norms, info['updates'], len(info['losses'])), ([1.] * 6, 6, 2))
        self.assertEqual([m.p for m in model.modules() if isinstance(m, torch.nn.Dropout) and m.p], [.1])
        self.assertTrue(all(p.dtype == torch.float32 and p.requires_grad for p in model.parameters()))
        self.assertEqual(sum(p.numel() for p in model.head.parameters()), 48 * 9 + 9)

    def test_gradients_of_two_sections_are_summed(self):
        pair, seen = units(2, before, 1), []
        real = torch.nn.utils.clip_grad_norm_

        def spy(parameters, *a, **k):
            parameters = list(parameters)
            seen.append([p.grad.clone() for p in parameters])
            return real(parameters, *a, **k)
        with mock.patch.dict(t.SETTINGS, dropout=0.), mock.patch.object(torch.nn.utils, 'clip_grad_norm_', spy):
            for of in (pair, pair[:1], pair[1:]):
                self.engine.train(of, 'soft', 1e-3, 36001, 1)
        for both, one, two in zip(*seen, strict=True):
            torch.testing.assert_close(both, one + two, atol=1e-5, rtol=1e-3)

    def test_stopping_after_an_epoch_gives_the_model_the_search_saw_then(self):
        data, test, seen = units(6, before, 1), units(2, before, 2), []
        self.engine.train(data, 'soft', 1e-3, 36000, 4, lambda m: seen.append(self.engine.probabilities(m, test)))
        model, _ = self.engine.train(data, 'soft', 1e-3, 36000, 2)
        self.assertEqual(len(seen), 4)
        np.testing.assert_array_equal(np.concatenate(seen[1]), np.concatenate(self.engine.probabilities(model, test)))

    def test_the_seed_decides_and_the_order_is_new_each_epoch(self):
        data, test = units(6, before, 1), units(2, before, 2)
        of = lambda seed: np.concatenate(self.engine.probabilities(
            self.engine.train(data, 'soft', 1e-3, seed, 1)[0], test))
        np.testing.assert_array_equal(of(36001), of(36001))
        self.assertGreater(np.abs(of(36001) - of(36002)).max(), 1e-4)

    def test_a_loss_that_is_not_a_number_stops_the_model_and_is_told(self):
        seen = []
        model, info = self.engine.train(units(4, before, 1), 'soft', float('inf'), 36001, 3, seen.append)
        self.assertFalse(info['finite'])
        self.assertLess(len(seen), 3)
        self.assertIsNone(t.classes(self.engine.probabilities(model, units(1, before, 2))[0])[0])

    def test_the_other_labels_train_the_other_arm(self):
        data = units(4, before, 1)
        for u in data:
            u['hard'] = np.zeros_like(u['soft'])
        _, info = self.engine.train(data, 'hard', 1e-3, 36001, 1)
        self.assertEqual(info['losses'], [0.])

    def test_a_stored_model_gives_the_same_probabilities(self):
        model, _ = self.engine.train(units(4, before, 1), 'soft', 1e-3, 36001, 1)
        test = units(2, before, 2)
        with tempfile.TemporaryDirectory() as tmp:
            self.engine.save(model, Path(tmp)/'m.safetensors')
            again = self.engine.load(Path(tmp)/'m.safetensors')
        np.testing.assert_array_equal(np.concatenate(self.engine.probabilities(model, test)),
                                      np.concatenate(self.engine.probabilities(again, test)))

    @unittest.skipUnless(t.MODEL_DIR.is_dir(), 'the published model is not on this machine')
    def test_the_clock_times_every_section_and_gives_the_threads_back(self):
        tokenizer = t.load_tokenizer(t.MODEL_DIR)
        engine = t.Engine(lambda: ModernBertModel(ModernBertConfig(
            vocab_size=50368, hidden_size=48, intermediate_size=96, num_hidden_layers=1, num_attention_heads=4,
            max_position_embeddings=256, attn_implementation='sdpa')), 'cpu')
        texts, before_it = [[['The kettle is warm.', 'A lid fits.'], ['Glaze it.']], [['It is dry.']]], []
        real = torch.set_num_threads
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/f'{seed}.safetensors' for seed in (1, 2, 3)]
            for seed, path in zip((1, 2, 3), paths):
                engine.save(engine._net(seed), path)
            threads = torch.get_num_threads()
            with mock.patch.object(torch, 'set_num_threads', lambda n: (before_it.append(n), real(n))):
                for some in (paths[:1], paths):
                    got = engine.clock(some, texts, tokenizer, 'cpu')
                    self.assertEqual(len(got), len(texts))
                    self.assertTrue(all(np.isfinite(x) and x > 0 for x in got))
        self.assertEqual(before_it, [t.CPU_THREADS, threads] * 2)
        self.assertEqual(torch.get_num_threads(), threads)

    def test_never_half_precision_on_the_cpu_or_a_card(self):
        self.assertEqual(self.engine.precision, '32-bit')
        with mock.patch.object(torch.cuda, 'is_bf16_supported', return_value=True):
            self.assertEqual(t.precision_of('cuda'), 'bfloat16 autocast')
        with mock.patch.object(torch.cuda, 'is_bf16_supported', return_value=False):
            self.assertEqual(t.precision_of('cuda'), '32-bit')


@unittest.skipUnless(HERE and t.MODEL_DIR.is_dir(), 'the published model is not on this machine or has no reader here')
class PublishedModelTests(unittest.TestCase):
    def test_input_building_with_the_models_own_tokenizer(self):
        config = json.loads((t.MODEL_DIR/'config.json').read_text())
        tokenizer = t.load_tokenizer(t.MODEL_DIR)
        start, sep = t.special_tokens(tokenizer)
        self.assertEqual((start, sep), (config['cls_token_id'], config['sep_token_id']))
        got, = t.inputs(tokenizer, [['The kettle is warm.', 'A lid [SEP] fits.'], ['Glaze it.']])
        self.assertEqual([i for i, x in enumerate(got['ids']) if x == sep], got['marks'])
        self.assertEqual((got['ids'][0], got['ids'].count(start), got['ids'][-1]), (start, 1, sep))
        a, b = got['marks'][:2]
        self.assertEqual(tokenizer.decode(got['ids'][a + 1:b]), 'A lid [SEP] fits.')

    def test_the_published_weights_fill_the_whole_encoder(self):
        encoder = t.published_encoder()
        self.assertEqual((encoder.config.hidden_size, encoder.config._attn_implementation), (768, 'sdpa'))
        self.assertEqual({p.dtype for p in encoder.parameters()}, {torch.float32})
        self.assertFalse([m for m in encoder.modules() if isinstance(m, torch.nn.Dropout) and m.p])

    def test_no_code_is_fetched_for_the_encoder(self):
        with mock.patch.dict(os.environ):
            os.environ.pop('USE_HUB_KERNELS', None)  # the library fetches compiled kernels unless told not to
            encoder = t.published_encoder()
            self.assertFalse(encoder.use_kernels)
            self.assertFalse(encoder.train().use_kernels)


if __name__ == '__main__':
    unittest.main()
