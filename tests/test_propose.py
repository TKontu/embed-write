"""Offline, synthetic acceptance checks for the GE-03 proposal flow (R63/A2).

No model, network or corpus: a fake client records calls and a deterministic
fake embedder maps text to fixed vectors.
"""

import importlib
import importlib.util
import unittest
from dataclasses import FrozenInstanceError

from generation.candidates import vary_sampling
from generation.context import GenerationContext, Passage
from generation.exemplars import Exemplar, render_prompt
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams, replay
from service.verify_panel import ARCHITECTURE_ANCHOR, AxisEntry, build_panel
from service.vectors import Level, LevelVector


def vector(*values):
    return LevelVector(Level.BLOCK, values)


def basis_vectors(count, dimensions=None):
    dimensions = dimensions or count
    return [vector(*[1 if d == i else 0 for d in range(dimensions)])
            for i in range(count)]


class FakeClient:
    """Records every completion; replies deterministically from the seed."""

    def __init__(self, model='fake-model', replies=None, fail_at=None):
        self.model = model
        self.calls = []
        self._replies = dict(replies or {})
        self._fail_at = fail_at

    def complete(self, prompt, sampling):
        if self._fail_at is not None and len(self.calls) == self._fail_at:
            raise RuntimeError('fake endpoint failed')
        self.calls.append((prompt, sampling))
        return self._replies.get(sampling.seed, f'text-{sampling.seed}')


class FakeEmbed:
    """Records its single input and returns the mapped vectors in order."""

    def __init__(self, vectors):
        self.calls = []
        self._vectors = dict(vectors)

    def __call__(self, texts):
        self.calls.append(tuple(texts))
        return [self._vectors[text] for text in texts]


class ProposeTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('generation.propose'),
                             'GE-03 proposal flow is missing')
        self.api = importlib.import_module('generation.propose')
        self.context = GenerationContext(
            Passage('selected', 'Original passage text.', 'claim'),
            's1', 'Results', 'Section body text.')
        self.exemplars = (
            Exemplar('own-1', 'current', 'results', 'claim', 'Own document example.'),
            Exemplar('ext-1', 'other', 'results', 'claim', 'External example one.'),
            Exemplar('ext-2', 'other', 'results', 'claim', 'External example two.'),
        )
        self.base = SamplingParams(10, 0.5, 0.9, 64)

    def propose(self, client, embed, *, n=4, cutoff=0.9, exemplars=None):
        return self.api.propose(
            self.context,
            self.exemplars if exemplars is None else exemplars,
            client=client, base_sampling=self.base, n=n, embed=embed,
            cutoff=cutoff, current_document_id='current',
            section_type='results', exemplar_limit=2)

    def orthogonal_embed(self, texts):
        texts = list(texts)
        return FakeEmbed(dict(zip(texts, basis_vectors(len(texts)))))

    def test_one_ordered_completion_per_varied_sampling(self):
        client, embed = FakeClient(), self.orthogonal_embed([f'text-{s}' for s in range(10, 14)])
        self.propose(client, embed)
        expected_prompt = render_prompt(
            self.context, self.exemplars, current_document_id='current',
            section_type='results', limit=2)[0]
        self.assertEqual(len(client.calls), 4)
        for (prompt, sampling), expected in zip(client.calls,
                                                vary_sampling(self.base, 4)):
            self.assertEqual(prompt, expected_prompt)
            self.assertEqual(sampling, expected)
        self.assertEqual([s.seed for _, s in client.calls], [10, 11, 12, 13])

    def test_record_holds_every_input_and_all_raw_candidates(self):
        client = FakeClient()
        embed = self.orthogonal_embed([f'text-{s}' for s in range(10, 14)])
        result = self.propose(client, embed)
        record = result.record
        self.assertEqual(record.prompt, client.calls[0][0])
        self.assertEqual(record.exemplar_ids, ('ext-1', 'ext-2'))
        self.assertEqual(record.model, 'fake-model')
        self.assertEqual(record.sampling, tuple(vary_sampling(self.base, 4)))
        self.assertEqual(record.candidates,
                         tuple(f'text-{s}' for s in range(10, 14)))
        self.assertTrue(replay(record, lambda p, e, m, s: client.complete(p, s)))

    def test_near_duplicates_and_exact_repeats_are_dropped_in_order(self):
        replies = {10: 'alpha', 11: 'near-alpha', 12: 'beta', 13: 'alpha'}
        client = FakeClient(replies=replies)
        embed = FakeEmbed({'alpha': vector(1, 0), 'near-alpha': vector(1, 0.01),
                           'beta': vector(0, 1)})
        result = self.propose(client, embed, cutoff=0.99)
        self.assertEqual(result.candidates, ('alpha', 'beta'))
        self.assertEqual(result.dropped_count, 2)
        self.assertEqual(len(result.record.candidates), 4)
        self.assertEqual(embed.calls, [('alpha', 'near-alpha', 'beta', 'alpha')])

    def test_one_panel_per_kept_candidate_against_the_context_passage(self):
        client = FakeClient()
        texts = [f'text-{s}' for s in range(10, 14)]
        embed = FakeEmbed(dict(zip(texts, basis_vectors(len(texts)))))
        result = self.propose(client, embed)
        self.assertEqual(len(result.panels), len(result.candidates))
        self.assertEqual(result.dropped_count, 0)
        for panel, candidate in zip(result.panels, result.candidates):
            self.assertEqual(panel.to_dict(),
                             build_panel(self.context.passage.text, candidate).to_dict())

    def test_current_document_exemplar_never_reaches_the_prompt(self):
        client, embed = FakeClient(), self.orthogonal_embed([f'text-{s}' for s in range(10, 14)])
        result = self.propose(client, embed)
        prompt = client.calls[0][0]
        self.assertNotIn('Own document example.', prompt)
        self.assertNotIn('own-1', prompt)
        self.assertEqual(result.record.exemplar_ids, ('ext-1', 'ext-2'))
        self.assertEqual(prompt, render_prompt(
            self.context, self.exemplars, current_document_id='current',
            section_type='results', limit=2)[0])

    def test_invalid_n_raises_before_any_call(self):
        client, embed = FakeClient(), FakeEmbed({})
        with self.assertRaises(ValueError):
            self.propose(client, embed, n=0)
        self.assertEqual(client.calls, [])
        self.assertEqual(embed.calls, [])

    def test_client_error_propagates_without_a_result(self):
        client = FakeClient(fail_at=2)
        embed = self.orthogonal_embed([f'text-{s}' for s in range(10, 14)])
        with self.assertRaises(RuntimeError):
            self.propose(client, embed)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(embed.calls, [])

    def test_embed_wrong_count_raises_after_one_call_with_all_raw_texts(self):
        client = FakeClient()
        raw = [f'text-{s}' for s in range(10, 14)]

        class ShortEmbed:
            def __init__(self):
                self.calls = []

            def __call__(self, texts):
                self.calls.append(tuple(texts))
                return [vector(1, 0)] * (len(texts) - 1)

        embed = ShortEmbed()
        with self.assertRaises(ValueError):
            self.propose(client, embed)
        self.assertEqual(embed.calls, [tuple(raw)])

    def test_result_is_frozen_and_inputs_are_untouched(self):
        client, embed = FakeClient(), self.orthogonal_embed([f'text-{s}' for s in range(10, 14)])
        result = self.propose(client, embed)
        with self.assertRaises(FrozenInstanceError):
            result.candidates = ()
        self.assertEqual(self.context.passage.text, 'Original passage text.')
        self.assertEqual(self.exemplars[1].text, 'External example one.')

    def test_llm_client_exposes_a_read_only_model(self):
        client = LLMClient('http://localhost/v1', 'local-model')
        self.assertEqual(client.model, 'local-model')
        with self.assertRaises(AttributeError):
            client.model = 'other'

    def test_axis_builders_forwarded_to_build_panel_for_each_kept_candidate(self):
        replies = {10: 'alpha', 11: 'alpha', 12: 'beta'}
        client = FakeClient(replies=replies)
        embed = FakeEmbed({'alpha': vector(1, 0), 'beta': vector(0, 1)})
        builder_calls = []

        def meaning_builder(original, candidate):
            builder_calls.append((original, candidate))
            return AxisEntry(
                axis='Meaning preserved',
                status='ok',
                value={'preserved': True, 'entailment': 0.91},
                confidence='0.9100',
                method_link=ARCHITECTURE_ANCHOR,
                implementation='service/meaning_check.py',
                note='synthetic test axis',
            )

        result = self.api.propose(
            self.context,
            self.exemplars,
            client=client,
            base_sampling=self.base,
            n=3,
            embed=embed,
            cutoff=0.95,
            current_document_id='current',
            section_type='results',
            exemplar_limit=2,
            axis_builders={'Meaning preserved': meaning_builder},
        )
        self.assertEqual(result.candidates, ('alpha', 'beta'))
        self.assertEqual(
            builder_calls,
            [
                (self.context.passage.text, 'alpha'),
                (self.context.passage.text, 'beta'),
            ],
        )
        for panel in result.panels:
            entry = panel.entry('Meaning preserved')
            self.assertEqual(entry.status, 'ok')
            self.assertEqual(entry.value, {'preserved': True, 'entailment': 0.91})

        # Invalid axis_builders rejected before calling client
        bad_client = FakeClient()
        for bad_builders in ('not-a-mapping', {123: meaning_builder}, {'Meaning preserved': 'not-callable'}):
            with self.subTest(bad_builders=bad_builders), self.assertRaises(TypeError):
                self.api.propose(
                    self.context,
                    self.exemplars,
                    client=bad_client,
                    base_sampling=self.base,
                    n=1,
                    embed=embed,
                    cutoff=0.95,
                    current_document_id='current',
                    section_type='results',
                    exemplar_limit=2,
                    axis_builders=bad_builders,
                )
        self.assertEqual(bad_client.calls, [])

    def test_signals_context_appended_deterministically_and_recorded_in_run_record(self):
        client_plain = FakeClient()
        client_a = FakeClient()
        client_b = FakeClient()
        texts = [f'text-{s}' for s in range(10, 12)]
        embed = self.orthogonal_embed(texts)

        res_plain = self.api.propose(
            self.context,
            self.exemplars,
            client=client_plain,
            base_sampling=self.base,
            n=2,
            embed=embed,
            cutoff=0.9,
            current_document_id='current',
            section_type='results',
            exemplar_limit=2,
            signals_context=None,
        )
        expected_base_prompt = render_prompt(
            self.context,
            self.exemplars,
            current_document_id='current',
            section_type='results',
            limit=2,
        )[0]
        self.assertEqual(res_plain.record.prompt, expected_base_prompt)

        sig_a = {
            'schema': 'stw.signal/v2',
            'epistemic_notice': 'Objective, non-directive observations for writer awareness only.',
            'grounding_and_consistency': [{'kind': 'source_coverage', 'label': 'Unaddressed source item'}],
            'structural_awareness_only': [],
        }
        sig_b = {
            'structural_awareness_only': [],
            'grounding_and_consistency': [{'label': 'Unaddressed source item', 'kind': 'source_coverage'}],
            'epistemic_notice': 'Objective, non-directive observations for writer awareness only.',
            'schema': 'stw.signal/v2',
        }
        res_a = self.api.propose(
            self.context,
            self.exemplars,
            client=client_a,
            base_sampling=self.base,
            n=2,
            embed=embed,
            cutoff=0.9,
            current_document_id='current',
            section_type='results',
            exemplar_limit=2,
            signals_context=sig_a,
        )
        res_b = self.api.propose(
            self.context,
            self.exemplars,
            client=client_b,
            base_sampling=self.base,
            n=2,
            embed=embed,
            cutoff=0.9,
            current_document_id='current',
            section_type='results',
            exemplar_limit=2,
            signals_context=sig_b,
        )
        self.assertTrue(res_a.record.prompt.startswith(expected_base_prompt))
        self.assertIn('stw.signal/v2', res_a.record.prompt)
        self.assertIn('Unaddressed source item', res_a.record.prompt)
        self.assertEqual(res_a.record.prompt, client_a.calls[0][0])
        self.assertEqual(res_a.record.prompt, res_b.record.prompt)
        self.assertEqual(res_a.record.run_id, res_b.record.run_id)
        self.assertNotEqual(res_a.record.run_id, res_plain.record.run_id)

        # Non-mapping signals_context rejected before calling client
        bad_client = FakeClient()
        with self.assertRaises(TypeError):
            self.api.propose(
                self.context,
                self.exemplars,
                client=bad_client,
                base_sampling=self.base,
                n=1,
                embed=embed,
                cutoff=0.9,
                current_document_id='current',
                section_type='results',
                exemplar_limit=2,
                signals_context=['not-a-mapping'],
            )
        self.assertEqual(bad_client.calls, [])

    def test_signals_context_framing_note_guards_exemplar_bleed_and_support_verbatim(self):
        client = FakeClient()
        texts = [f'text-{s}' for s in range(10, 12)]
        embed = self.orthogonal_embed(texts)
        res = self.api.propose(
            self.context,
            self.exemplars,
            client=client,
            base_sampling=self.base,
            n=2,
            embed=embed,
            cutoff=0.9,
            current_document_id='current',
            section_type='results',
            exemplar_limit=2,
            signals_context={'schema': 'stw.signal/v2', 'intended_move': 'claim'},
        )
        prompt = res.record.prompt
        lower = prompt.lower()
        self.assertIn('exemplars illustrate rhetorical move', lower)
        self.assertIn('never copy their topic, facts, or citations', lower)
        self.assertIn('numbers, units, and citation keys', lower)
        self.assertIn('verbatim', lower)
        self.assertIn('writer decides', lower)

    def test_on_token_delegates_to_stream_complete_with_candidate_index(self):
        class StreamingFakeClient:
            def __init__(self):
                self.model = 'stream-model'
                self.complete_calls = []
                self.stream_calls = []

            def complete(self, prompt, sampling):
                self.complete_calls.append((prompt, sampling))
                return f'complete-{sampling.seed}'

            def stream_complete(self, prompt, sampling, *, on_token=None):
                self.stream_calls.append((prompt, sampling))
                parts = ['part-', str(sampling.seed)]
                if on_token is not None:
                    for part in parts:
                        on_token(part)
                return ''.join(parts)

        stream_client = StreamingFakeClient()
        tokens = []
        embed = self.orthogonal_embed(['part-10', 'part-11'])
        result = self.api.propose(
            self.context,
            self.exemplars,
            client=stream_client,
            base_sampling=self.base,
            n=2,
            embed=embed,
            cutoff=0.9,
            current_document_id='current',
            section_type='results',
            exemplar_limit=2,
            on_token=lambda idx, tok: tokens.append((idx, tok)),
        )
        self.assertEqual(stream_client.complete_calls, [])
        self.assertEqual(len(stream_client.stream_calls), 2)
        self.assertEqual(tokens, [(0, 'part-'), (0, '10'), (1, 'part-'), (1, '11')])
        self.assertEqual(result.candidates, ('part-10', 'part-11'))

        # When on_token is None, client.complete is used even if stream_complete exists
        plain_stream_client = StreamingFakeClient()
        embed_plain = self.orthogonal_embed(['complete-10', 'complete-11'])
        self.api.propose(
            self.context,
            self.exemplars,
            client=plain_stream_client,
            base_sampling=self.base,
            n=2,
            embed=embed_plain,
            cutoff=0.9,
            current_document_id='current',
            section_type='results',
            exemplar_limit=2,
            on_token=None,
        )
        self.assertEqual(len(plain_stream_client.complete_calls), 2)
        self.assertEqual(plain_stream_client.stream_calls, [])

        # Non-callable on_token raises TypeError before calling client
        bad_client = StreamingFakeClient()
        with self.assertRaises(TypeError):
            self.api.propose(
                self.context,
                self.exemplars,
                client=bad_client,
                base_sampling=self.base,
                n=1,
                embed=embed,
                cutoff=0.9,
                current_document_id='current',
                section_type='results',
                exemplar_limit=2,
                on_token='not-callable',
            )
        self.assertEqual(bad_client.stream_calls, [])
        self.assertEqual(bad_client.complete_calls, [])

    def test_prompt_format_default_legacy_json_and_invalid_rejected(self):
        client = FakeClient()
        embed = self.orthogonal_embed([f'text-{s}' for s in range(10, 12)])
        res_default = self.api.propose(
            self.context,
            self.exemplars,
            client=client,
            base_sampling=self.base,
            n=2,
            embed=embed,
            cutoff=0.9,
            current_document_id='current',
            section_type='results',
            exemplar_limit=2,
        )
        expected_legacy = render_prompt(
            self.context,
            self.exemplars,
            current_document_id='current',
            section_type='results',
            limit=2,
        )[0]
        self.assertEqual(res_default.record.prompt, expected_legacy)

        bad_client = FakeClient()
        for bad_fmt in ('markdown', 'json', '', None, 123):
            with self.subTest(bad_fmt=bad_fmt), self.assertRaises(ValueError):
                self.api.propose(
                    self.context,
                    self.exemplars,
                    client=bad_client,
                    base_sampling=self.base,
                    n=1,
                    embed=embed,
                    cutoff=0.9,
                    current_document_id='current',
                    section_type='results',
                    exemplar_limit=2,
                    prompt_format=bad_fmt,
                )
        self.assertEqual(bad_client.calls, [])

    def test_prompt_format_structured_text_sections_ordering_and_reproducibility(self):
        ctx_with_neighbours = GenerationContext(
            Passage('p2', 'Our model reaches 94.2% accuracy [14].', 'claim'),
            's1',
            'Results',
            'FULL_SECTION_WALL_SHOULD_NOT_BE_DUMPED_IN_STRUCTURED_TEXT.',
            before=(Passage('p1', 'Earlier baseline reached 88.0% [10].', 'context'),),
            after=(Passage('p3', 'Future work will test larger datasets.', 'future'),),
        )
        client = FakeClient()
        embed = self.orthogonal_embed([f'text-{s}' for s in range(10, 12)])
        res = self.api.propose(
            ctx_with_neighbours,
            self.exemplars,
            client=client,
            base_sampling=self.base,
            n=2,
            embed=embed,
            cutoff=0.9,
            current_document_id='current',
            section_type='results',
            exemplar_limit=2,
            signals_context={'schema': 'stw.signal/v2', 'intended_move': 'claim'},
            prompt_format='structured_text',
        )
        prompt = res.record.prompt
        self.assertEqual(prompt, client.calls[0][0])
        self.assertEqual(res.record.exemplar_ids, ('ext-1', 'ext-2'))
        self.assertNotIn('Own document example.', prompt)
        self.assertNotIn('FULL_SECTION_WALL_SHOULD_NOT_BE_DUMPED_IN_STRUCTURED_TEXT.', prompt)
        self.assertIn('<style_exemplars>', prompt)
        self.assertIn('External example one.', prompt)
        self.assertIn('External example two.', prompt)
        self.assertIn('<surrounding_context>', prompt)
        self.assertIn('Earlier baseline reached 88.0% [10].', prompt)
        self.assertIn('Future work will test larger datasets.', prompt)
        self.assertIn('<evidence_context>', prompt)
        self.assertIn('stw.signal/v2', prompt)
        self.assertIn('<target_passage>\nOur model reaches 94.2% accuracy [14].\n</target_passage>', prompt)
        self.assertTrue(prompt.rstrip().endswith('Rewritten passage:'))
        # <target_passage> block must appear after exemplars, surrounding context, and evidence context
        self.assertLess(prompt.index('<style_exemplars>\n'), prompt.index('<surrounding_context>\n'))
        self.assertLess(prompt.index('<surrounding_context>\n'), prompt.index('<evidence_context>\n'))
        self.assertLess(prompt.index('<evidence_context>\n'), prompt.index('<target_passage>\n'))

        # Without exemplars or signals_context, optional tags are omitted
        client_min = FakeClient()
        res_min = self.api.propose(
            ctx_with_neighbours,
            self.exemplars,
            client=client_min,
            base_sampling=self.base,
            n=2,
            embed=embed,
            cutoff=0.9,
            current_document_id='current',
            section_type='results',
            exemplar_limit=0,
            signals_context=None,
            prompt_format='structured_text',
        )
        self.assertEqual(res_min.record.exemplar_ids, ())
        self.assertNotIn('<style_exemplars>', res_min.record.prompt)
        self.assertNotIn('<evidence_context>', res_min.record.prompt)
        self.assertIn('<target_passage>', res_min.record.prompt)


if __name__ == '__main__':
    unittest.main()
