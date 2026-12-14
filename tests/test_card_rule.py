"""The launcher of D-103: a model on another card stops neither frozen module; everything else still does."""
import contextlib
import io
import unittest
from unittest import mock

from experiments import card_rule as t
from experiments import moves_targets as mt
from tests.test_move_reports import GLIMMER, MINE, OTHER_C0
from tests import test_move_reports, test_open_codebook

ELSEWHERE = ('a2.mineru', 'ready')
LEASED = ('bbbbbbbb02', 'granted', 'llm=a2.mineru')


def launched(case, name):
    """``name``'s clients with the launcher's rule, for one test."""
    for client in t.readers(name):
        case.enterContext(mock.patch.object(client, 'card_of', client.card_of))
    with mock.patch.object(t.MODULES[name], 'main', return_value=0) as main, \
            contextlib.redirect_stderr(io.StringIO()) as err:
        case.assertEqual(t.main([name, 'local', '1']), 0)
    main.assert_called_once_with(['local', '1'])
    case.assertIn('D-103', err.getvalue())


class Names(unittest.TestCase):
    def test_a_name_gives_its_card_or_none(self):
        self.assertEqual([t.card_of(x) for x in ('c0.x', 'c2.x', 'a2.mineru', 'a10.big')], ['c0', 'c2', 'a2', 'a10'])
        for name in ('both-cards', 'Qwen3.8-27B-split', 'qwen3.8-27b-split', 'llama3.1-70b', 'phi3.5', 'a2', '.c2', 'A2.x', '', None, 3):
            self.assertIsNone(t.card_of(name), name)

    def test_another_module_or_none_is_refused(self):
        for argv in ([], ['open_labels', 'read']):
            with self.assertRaisesRegex(SystemExit, 'usage'):
                t.main(argv)


def _without_tests(cls):
    """A module's test fixture alone, without the tests it holds."""
    return type(cls.__name__ + 'Fixture', (cls,), {n: None for n in dir(cls) if n.startswith('test')})


def _holder(module, *names):
    """The fixture class of ``module`` that serves a fake gateway and has all ``names``."""
    return next(c for c in vars(module).values() if isinstance(c, type) and issubclass(c, unittest.TestCase)
                and all(hasattr(c, n) for n in names))


class Reports(_without_tests(_holder(test_move_reports, 'stage', 'prepare', 'journal'))):
    def test_mv37_runs_beside_a_model_on_another_card_and_waits_as_before_for_the_rest(self):
        self.prepare()
        self.card, self.leases = [ELSEWHERE], [MINE, LEASED]
        with self.assertRaisesRegex(SystemExit, '^waiting: card c0'):  # the module alone: what stopped the run
            self.stage('smoke local')
        launched(self, 'move_reports')
        for card, leases in (([('both-cards', 'ready')], []), ([('qwen3.8-27b-split', 'ready')], []),
                             ([(mt.ALIAS, 'starting')], []),
                             ([(OTHER_C0, 'ready')], [('bbbbbbbb02', 'queued', f'llm={OTHER_C0}')])):
            self.card, self.leases = card, [MINE, *leases]
            with self.subTest(card=card), self.assertRaisesRegex(SystemExit, '^waiting'):
                self.stage('smoke local')
        self.assertFalse(self.server.chats)
        self.card, self.leases = [ELSEWHERE], [MINE, LEASED]
        self.assertTrue(self.stage('smoke local')['complete'])


class Codebook(_without_tests(_holder(test_open_codebook, 'stage', 'freeze', 'journal', 'read_by'))):
    def test_mv41_runs_beside_a_model_on_another_card_and_waits_as_before_for_the_rest(self):
        self.freeze()
        mine = test_open_codebook.MINE
        self.card, self.leases = [ELSEWHERE], [mine, LEASED]
        with self.assertRaisesRegex(SystemExit, '^waiting: card c0'):
            self.stage('smoke', 'G1')
        launched(self, 'open_codebook')
        for card, leases in (([('both-cards', 'ready')], []), ([('qwen3.8-27b-split', 'ready')], []),
                             ([(test_open_codebook.G, 'starting')], []),
                             ([(GLIMMER, 'ready')], [('bbbbbbbb02', 'granted', f'llm={GLIMMER}')])):
            self.card, self.leases = card, [mine, *leases]
            with self.subTest(card=card), self.assertRaisesRegex(SystemExit, '^waiting'):
                self.stage('smoke', 'G1')
        self.assertFalse(self.server.chats)
        self.card, self.leases = [ELSEWHERE], [mine, LEASED]
        self.assertTrue(self.stage('smoke', 'G1')['is_in'])


if __name__ == '__main__':
    unittest.main()
