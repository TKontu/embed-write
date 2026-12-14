"""MV-54's two heads with a small random encoder on invented sections.

Skipped in the gate's Python, which has no training library; run in the training environment and reported apart,
never as a gate pass::

    /work/embed-write-train/venv/bin/python -m unittest tests.test_move_tagger_pair_training
"""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_tagger_pair as p
from experiments.moves_inventory import kappa
from tests.test_move_tagger_training import HERE, before, small_encoder, units

if HERE:
    import torch
    from transformers import ModernBertConfig, ModernBertModel


def pair(number, seed, second):
    """Sections whose move follows the sentence before and whose zone is ``second(ids, marks, rng)`` per section."""
    rng, out = np.random.default_rng(seed + 100), units(number, before, seed)
    for u in out:
        zone = np.zeros((len(u['marks']), len(p.ZONES)))
        zone[np.arange(len(zone)), second(u, rng)] = 1
        p.arms(u, zone)
    return out


def own_group(u, _):
    return [u['ids'][m - 3] - 3 for m in u['marks']]


def at_random(u, rng):
    return rng.integers(len(p.ZONES), size=len(u['marks']))


@unittest.skipUnless(HERE, 'no training library here; run in the training environment')
class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.engine = p.Engine(small_encoder, 'cpu')

    def test_the_moves_alone_are_mv36s_training(self):
        data = pair(6, 1, own_group)
        with mock.patch.dict(p.own.SETTINGS, dropout=0.):
            plain, info = p.own.Engine(small_encoder, 'cpu').train(data, 'soft', 1e-3, 54001, 3)
            mine, got = self.engine.fit(data, 'moves', 1e-3, 54001, 3)
        np.testing.assert_allclose(got['losses']['moves'], info['losses'], rtol=1e-5)
        for u, x in zip(data, self.engine.probabilities(mine, data)):
            np.testing.assert_allclose(x[:, p.HEADS['moves']], p.own.Engine(small_encoder, 'cpu').probabilities(
                plain, [u])[0], atol=1e-4)

    def test_the_shared_loss_is_the_sum_of_both_and_a_head_without_labels_learns_nothing(self):
        data = pair(4, 1, own_group)
        net, got = self.engine.fit(data, 'shared', 1e-3, 54001, 2)
        self.assertEqual({h: len(x) for h, x in got['losses'].items()}, dict(moves=2, zones=2))
        _, alone = self.engine.fit(data, 'zones', 1e-3, 54001, 2)
        self.assertEqual(set(alone['losses']), {'zones'})
        rows = self.engine.probabilities(net, data)[0]
        for at in p.HEADS.values():
            np.testing.assert_allclose(rows[:, at].sum(1), 1, atol=1e-5)
        logits = torch.randn(3, p.WIDTH, requires_grad=True)
        target, one = torch.tensor(data[0]['shared'][:3], dtype=torch.float32), p.own.loss_of
        seen = []
        with p.two_heads(seen):
            loss = p.own.loss_of(logits, target)
            p.own.loss_of(logits, torch.tensor(data[0]['moves'][:3], dtype=torch.float32)).backward()
        self.assertIs(p.own.loss_of, one)
        self.assertAlmostEqual(float(loss.detach()), sum(seen[0]), 5)
        self.assertEqual(seen[1][1], 0)
        self.assertEqual(float(logits.grad[:, p.HEADS['zones']].abs().max()), 0)

    def test_a_partly_labelled_sections_loss_is_the_mean_of_its_labelled_sentences(self):
        torch.manual_seed(1)
        logits, target, at = torch.randn(8, p.WIDTH), torch.zeros(8, p.WIDTH), p.HEADS['zones']
        target[:, 2] = 1
        target[:2, at.start + 1] = 1
        seen = []
        with p.two_heads(seen):
            p.own.loss_of(logits, target)
        self.assertAlmostEqual(seen[0][1], float(-torch.log_softmax(logits[:2, at], 1)[:, 1].mean()), 5)

    def test_weights_come_back_as_they_were_kept(self):
        data = pair(3, 1, own_group)
        net, _ = self.engine.fit(data, 'shared', 1e-3, 54001, 1)
        with tempfile.TemporaryDirectory() as tmp:
            self.engine.save(net, Path(tmp)/'x')
            again = self.engine.load(Path(tmp)/'x')
        for a, b in zip(self.engine.probabilities(net, data), self.engine.probabilities(again, data)):
            np.testing.assert_allclose(a, b, atol=1e-6)

    def held_out(self, arm, second):
        """Kappa of the moves, from an encoder whose states hold four numbers: room for one code of three groups."""
        def narrow():
            torch.manual_seed(0)
            return ModernBertModel(ModernBertConfig(
                vocab_size=40, hidden_size=4, intermediate_size=8, num_hidden_layers=2, num_attention_heads=2,
                max_position_embeddings=256, pad_token_id=2, bos_token_id=0, eos_token_id=1, cls_token_id=0,
                sep_token_id=1, global_attn_every_n_layers=3, local_attention=32, attn_implementation='sdpa'))
        engine, data, test = p.Engine(narrow, 'cpu'), pair(60, 1, second), pair(20, 2, second)
        net, _ = engine.fit(data, arm, 1e-2, 54002, p.own.SETTINGS['epochs'])
        given = np.concatenate(engine.probabilities(net, test))[:, p.HEADS['moves']].argmax(1)
        return kappa(given.tolist(), np.concatenate([u['soft'].argmax(1) for u in test]).tolist())

    def test_a_second_task_that_conflicts_disturbs_and_an_unrelated_one_does_not(self):
        # the move is the group of the sentence before; a zone that is the sentence's own group wants the same room,
        # random zones give the encoder nothing to hold
        alone = self.held_out('moves', own_group)
        conflict, harmless = (self.held_out('shared', x) for x in (own_group, at_random))
        print(f'moves alone {alone:.3f}, with a conflict {conflict:.3f}, with an unrelated task {harmless:.3f}')
        self.assertLess(conflict - alone, -p.BARS['moves'])
        self.assertGreater(harmless - alone, -p.BARS['moves'])


if __name__ == '__main__':
    unittest.main()
