"""Synthetic offline unit tests for RG-02 baseline-LLM rewrites."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import io
import json
from pathlib import Path
import tempfile
import unittest

from analysis.baseline_rewrites import (
    PROMPT_VERSION,
    STATUS_ERROR,
    STATUS_OK,
    STATUS_REJECTED,
    STATUSES,
    ContentCheck,
    RewriteRecord,
    SourceSentence,
    check_content_preserved,
    compare_rewrite_features,
    load_rewrites,
    parse_rewrite_response,
    render_rewrite_prompt,
    rewrite_sentences,
    save_rewrites,
    to_register_examples,
)
from analysis.numbers import ConsistencyReport
from analysis.register_classifier import (
    CORPUS_LABEL,
    LLM_LABEL,
    CorpusVsLLMClassifier,
    RegisterExample,
    split_by_document,
)
from analysis.register_features import FEATURES, FeatureReport
from generation.llm_client import LLMClient
from service.vectors import CrossLevelError


def _fake_transport(
    responses: list[str | Exception],
    captured: list[dict] | None = None,
):
    """Offline urllib-compatible transport returning scripted responses in order."""
    iterator = iter(responses)

    def transport(request):
        if captured is not None:
            captured.append(json.loads(request.data.decode("utf-8")))
        item = next(iterator)
        if isinstance(item, Exception):
            raise item
        body = json.dumps({"choices": [{"message": {"content": item}}]}).encode("utf-8")
        return io.BytesIO(body)

    return transport


def _make_client(
    responses: list[str | Exception],
    *,
    model: str = "local-baseline-llm",
    captured: list[dict] | None = None,
) -> LLMClient:
    return LLMClient(
        "http://127.0.0.1:9292/v1",
        model,
        transport=_fake_transport(responses, captured=captured),
    )


class DataTypeValidationTests(unittest.TestCase):
    def test_constants(self):
        self.assertIsInstance(PROMPT_VERSION, str)
        self.assertTrue(PROMPT_VERSION.strip())
        self.assertEqual(STATUSES, frozenset({STATUS_OK, STATUS_REJECTED, STATUS_ERROR}))

    def test_source_sentence_frozen_and_validated(self):
        sent = SourceSentence(
            node_id="s1",
            document_id="doc1",
            text="The sample grew by 12% over 3 years.",
            move="result",
            section_type="results",
        )
        with self.assertRaises(FrozenInstanceError):
            sent.text = "changed"  # type: ignore[misc]

        for field_name in ("node_id", "document_id", "text"):
            for bad in ("", "   ", None, 123):
                kwargs = {
                    "node_id": "s1",
                    "document_id": "doc1",
                    "text": "Valid sentence.",
                }
                kwargs[field_name] = bad
                with self.subTest(field=field_name, bad=bad), self.assertRaises(ValueError):
                    SourceSentence(**kwargs)  # type: ignore[arg-type]

        for opt_field in ("move", "section_type"):
            for bad in ("", "   ", 42):
                kwargs = {
                    "node_id": "s1",
                    "document_id": "doc1",
                    "text": "Valid sentence.",
                    opt_field: bad,
                }
                with self.subTest(field=opt_field, bad=bad), self.assertRaises(ValueError):
                    SourceSentence(**kwargs)  # type: ignore[arg-type]

    def test_content_check_validation_and_round_trip(self):
        check = check_content_preserved(
            "Revenue rose by 15% to 2.5 million EUR.",
            "Revenue increased by 15 percent to 2.5M EUR.",
        )
        self.assertIsInstance(check, ContentCheck)
        self.assertTrue(check.preserved)
        self.assertIsInstance(check.number_consistency, ConsistencyReport)
        self.assertEqual(check.reasons, ())

        with self.assertRaises(FrozenInstanceError):
            check.preserved = False  # type: ignore[misc]

        restored = ContentCheck.from_dict(check.to_dict())
        self.assertEqual(restored, check)

        with self.assertRaises(ValueError):
            ContentCheck(preserved="yes", number_consistency=None, reasons=())  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ContentCheck(preserved=False, number_consistency=None, reasons=())
        with self.assertRaises(ValueError):
            ContentCheck(preserved=False, number_consistency=None, reasons=("",))
        with self.assertRaises(ValueError):
            ContentCheck(preserved=True, number_consistency=None, reasons=("verbatim_copy",))
        with self.assertRaises(ValueError):
            ContentCheck.from_dict(
                {"preserved": True, "number_consistency": None, "reasons": ["verbatim_copy"]}
            )
        with self.assertRaises(TypeError):
            ContentCheck(preserved=True, number_consistency="bad", reasons=())  # type: ignore[arg-type]

    def test_rewrite_record_validation_and_round_trip(self):
        ok_check = check_content_preserved(
            "Output reached 50 kg in 2024.",
            "Production reached 50 kg in 2024.",
        )
        ok_rec = RewriteRecord(
            node_id="s1",
            document_id="doc1",
            source_text="Output reached 50 kg in 2024.",
            rewrite_text="Production reached 50 kg in 2024.",
            model="local-baseline-llm",
            prompt_version=PROMPT_VERSION,
            move="result",
            section_type="results",
            content_check=ok_check,
            status=STATUS_OK,
            error=None,
        )
        with self.assertRaises(FrozenInstanceError):
            ok_rec.status = STATUS_ERROR  # type: ignore[misc]

        self.assertEqual(RewriteRecord.from_dict(ok_rec.to_dict()), ok_rec)

        bad_check = check_content_preserved(
            "Output reached 50 kg in 2024.",
            "Production reached 99 kg in 2024.",
        )
        rej_rec = RewriteRecord(
            node_id="s2",
            document_id="doc1",
            source_text="Output reached 50 kg in 2024.",
            rewrite_text="Production reached 99 kg in 2024.",
            model="local-baseline-llm",
            prompt_version=PROMPT_VERSION,
            move=None,
            section_type=None,
            content_check=bad_check,
            status=STATUS_REJECTED,
            error=None,
        )
        self.assertEqual(RewriteRecord.from_dict(rej_rec.to_dict()), rej_rec)

        err_rec = RewriteRecord(
            node_id="s3",
            document_id="doc1",
            source_text="Output reached 50 kg in 2024.",
            rewrite_text=None,
            model="local-baseline-llm",
            prompt_version=PROMPT_VERSION,
            move=None,
            section_type=None,
            content_check=None,
            status=STATUS_ERROR,
            error="ValueError: malformed rewrite response",
        )
        self.assertEqual(RewriteRecord.from_dict(err_rec.to_dict()), err_rec)

        # Inconsistent status combinations must raise ValueError
        with self.assertRaises(ValueError):
            RewriteRecord(
                node_id="s1",
                document_id="doc1",
                source_text="Source.",
                rewrite_text="Rewrite.",
                model="m",
                prompt_version=PROMPT_VERSION,
                content_check=bad_check,
                status=STATUS_OK,
            )
        with self.assertRaises(ValueError):
            RewriteRecord(
                node_id="s1",
                document_id="doc1",
                source_text="Source.",
                rewrite_text="Rewrite.",
                model="m",
                prompt_version=PROMPT_VERSION,
                content_check=ok_check,
                status=STATUS_REJECTED,
            )
        with self.assertRaises(ValueError):
            RewriteRecord(
                node_id="s1",
                document_id="doc1",
                source_text="Source.",
                rewrite_text=None,
                model="m",
                prompt_version=PROMPT_VERSION,
                content_check=None,
                status=STATUS_ERROR,
                error=None,
            )
        with self.assertRaises(ValueError):
            RewriteRecord(
                node_id="s1",
                document_id="doc1",
                source_text="Source.",
                rewrite_text="Rewrite.",
                model="m",
                prompt_version=PROMPT_VERSION,
                content_check=ok_check,
                status="unknown",
            )


class PromptAndParserTests(unittest.TestCase):
    def test_render_rewrite_prompt(self):
        sent = SourceSentence("s1", "doc1", "Costs fell by 10% in 2023.")
        prompt = render_rewrite_prompt(sent)
        self.assertIn("Costs fell by 10% in 2023.", prompt)
        self.assertIn('"rewrite"', prompt)
        self.assertIn("JSON", prompt)

        with self.assertRaises(TypeError):
            render_rewrite_prompt("not a SourceSentence")  # type: ignore[arg-type]

    def test_parse_rewrite_response_clean_and_fenced(self):
        clean = '{"rewrite": "In 2023, expenses declined by 10%."}'
        self.assertEqual(
            parse_rewrite_response(clean),
            "In 2023, expenses declined by 10%.",
        )

        fenced_json = '```json\n{"rewrite": "  Trimmed rewrite text.  "}\n```'
        self.assertEqual(parse_rewrite_response(fenced_json), "Trimmed rewrite text.")

        fenced_plain = '```\n{"rewrite": "Plain fenced rewrite."}\n```'
        self.assertEqual(parse_rewrite_response(fenced_plain), "Plain fenced rewrite.")

    def test_parse_rewrite_response_rejects_malformed(self):
        for bad in (
            "",
            "   ",
            "not json",
            "[]",
            '{"other": "value"}',
            '{"rewrite": ""}',
            '{"rewrite": "   "}',
            '{"rewrite": 42}',
            '{"rewrite": null}',
            '{"rewrite": ["list"]}',
            123,
            None,
        ):
            with self.subTest(raw=bad), self.assertRaises(ValueError):
                parse_rewrite_response(bad)  # type: ignore[arg-type]


class ContentPreservationTests(unittest.TestCase):
    def test_accepts_unit_variant_and_matching_numbers(self):
        check = check_content_preserved(
            "The bridge spans 2 km and weighs 1.5 t.",
            "The bridge is 2000 m long with a mass of 1500 kg.",
        )
        self.assertTrue(check.preserved)
        self.assertEqual(check.reasons, ())
        self.assertIsNotNone(check.number_consistency)
        self.assertTrue(check.number_consistency.ok)

    def test_rejects_missing_or_mismatched_source_number(self):
        missing = check_content_preserved(
            "The study surveyed 450 participants over 6 days.",
            "The study surveyed participants over several days.",
        )
        self.assertFalse(missing.preserved)
        self.assertIn("missing_or_mismatched_source_numbers", missing.reasons)
        self.assertIsNotNone(missing.number_consistency)
        self.assertFalse(missing.number_consistency.ok)

        mismatched = check_content_preserved(
            "Temperature rose by 2.5% in 2022.",
            "Temperature rose by 4.5% in 2022.",
        )
        self.assertFalse(mismatched.preserved)
        self.assertIn("missing_or_mismatched_source_numbers", mismatched.reasons)

        wrong_unit = check_content_preserved(
            "The budget was 10 million EUR.",
            "The budget was 10 million USD.",
        )
        self.assertFalse(wrong_unit.preserved)
        self.assertIn("missing_or_mismatched_source_numbers", wrong_unit.reasons)

    def test_rejects_hallucinated_number_in_rewrite(self):
        hallucinated = check_content_preserved(
            "The committee approved the policy revision.",
            "The committee approved the policy revision by 80%.",
        )
        self.assertFalse(hallucinated.preserved)
        self.assertIn("hallucinated_rewrite_numbers", hallucinated.reasons)
        self.assertIsNotNone(hallucinated.number_consistency)
        self.assertFalse(hallucinated.number_consistency.ok)

    def test_rejects_empty_and_extreme_length_ratios(self):
        empty = check_content_preserved("A normal sentence with content.", "   ")
        self.assertFalse(empty.preserved)
        self.assertEqual(empty.reasons, ("empty_rewrite",))
        self.assertIsNone(empty.number_consistency)

        too_short = check_content_preserved(
            "The regional grid experienced a sustained peak load across four substations during winter.",
            "Peak load occurred.",
        )
        self.assertFalse(too_short.preserved)
        self.assertIn("length_too_short", too_short.reasons)

        too_long = check_content_preserved(
            "Costs fell slightly.",
            "In general, overall operational and administrative expenditure levels declined marginally across the observed reporting period due to multiple concurrent factors.",
        )
        self.assertFalse(too_long.preserved)
        self.assertIn("length_too_long", too_long.reasons)

    def test_require_distinct_flag(self):
        text = "The experiment completed in 45 min."
        default_check = check_content_preserved(text, text)
        self.assertTrue(default_check.preserved)

        strict_check = check_content_preserved(text, text, require_distinct=True)
        self.assertFalse(strict_check.preserved)
        self.assertIn("verbatim_copy", strict_check.reasons)

    def test_invalid_guard_parameters(self):
        with self.assertRaises(ValueError):
            check_content_preserved("", "Valid.")
        with self.assertRaises(ValueError):
            check_content_preserved("Valid.", 123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            check_content_preserved("Valid.", "Valid.", min_length_ratio=0.0)
        with self.assertRaises(ValueError):
            check_content_preserved("Valid.", "Valid.", min_length_ratio=2.0, max_length_ratio=1.0)
        with self.assertRaises(ValueError):
            check_content_preserved("Valid.", "Valid.", number_tolerance=-1.0)


class StreamingRunnerAndPersistenceTests(unittest.TestCase):
    def test_rewrite_sentences_streams_resumes_and_isolates_errors(self):
        sentences = [
            SourceSentence("s1", "doc1", "Output rose by 10% in 2023.", move="result"),
            SourceSentence("s2", "doc1", "Costs fell by 5% in 2023.", move="result"),
            SourceSentence("s3", "doc2", "The panel met for 2 h.", move="method"),
            SourceSentence("s4", "doc2", "Efficiency reached 95%.", move="result"),
        ]
        captured: list[dict] = []
        client = _make_client(
            [
                '{"rewrite": "In 2023, expenses decreased by 5 percent."}',
                RuntimeError("simulated transport timeout"),
                '{"rewrite": "Efficiency reached 50%."}',
            ],
            captured=captured,
        )
        seen_by_callback: list[str] = []

        records = list(
            rewrite_sentences(
                iter(sentences),
                client,
                model="local-baseline-llm",
                max_tokens=128,
                temperature=0.0,
                skip_node_ids={"s1"},
                on_record=lambda rec: seen_by_callback.append(rec.node_id),
            )
        )

        # s1 was skipped, so only 3 LLM calls were made
        self.assertEqual(len(captured), 3)
        self.assertEqual(captured[0]["max_tokens"], 128)
        self.assertEqual(captured[0]["temperature"], 0.0)
        self.assertEqual([r.node_id for r in records], ["s2", "s3", "s4"])
        self.assertEqual(seen_by_callback, ["s2", "s3", "s4"])

        # s2 succeeded
        self.assertEqual(records[0].status, STATUS_OK)
        self.assertIsNotNone(records[0].content_check)
        self.assertTrue(records[0].content_check.preserved)
        self.assertIsNone(records[0].error)

        # s3 isolated transport error without crashing stream
        self.assertEqual(records[1].status, STATUS_ERROR)
        self.assertIsNone(records[1].rewrite_text)
        self.assertIsNone(records[1].content_check)
        self.assertIn("RuntimeError", records[1].error or "")

        # s4 rejected by deterministic number consistency check
        self.assertEqual(records[2].status, STATUS_REJECTED)
        self.assertIsNotNone(records[2].content_check)
        self.assertFalse(records[2].content_check.preserved)
        self.assertIn(
            "missing_or_mismatched_source_numbers",
            records[2].content_check.reasons,
        )

    def test_rewrite_sentences_isolates_malformed_json_response(self):
        client = _make_client(["not valid json"])
        records = list(
            rewrite_sentences(
                [SourceSentence("s1", "doc1", "The test ran for 10 s.")],
                client,
                model="local-baseline-llm",
            )
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].status, STATUS_ERROR)
        self.assertIn("ValueError", records[0].error or "")

    def test_rewrite_sentences_eager_argument_validation(self):
        client = _make_client([])
        with self.assertRaises(TypeError):
            rewrite_sentences([], "not-a-client", model="local-baseline-llm")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            rewrite_sentences([], client, model="")
        with self.assertRaises(ValueError) as mismatch_ctx:
            rewrite_sentences([], client, model="other-model")
        self.assertIn("other-model", str(mismatch_ctx.exception))
        self.assertIn(client.model, str(mismatch_ctx.exception))
        with self.assertRaises(TypeError):
            rewrite_sentences([], client, model=client.model, skip_node_ids="n1")
        with self.assertRaises(TypeError):
            rewrite_sentences([], client, model=client.model, skip_node_ids=b"n1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            rewrite_sentences([], client, model=client.model, max_tokens=0)
        with self.assertRaises(ValueError):
            rewrite_sentences([], client, model=client.model, temperature=float("nan"))
        with self.assertRaises(TypeError):
            rewrite_sentences([], client, model=client.model, on_record="nope")  # type: ignore[arg-type]

    def test_save_and_load_rewrites_jsonl_round_trip_and_append(self):
        ok_check = check_content_preserved("Mass was 5 kg.", "The mass measured 5 kg.")
        bad_check = check_content_preserved("Mass was 5 kg.", "The mass measured 9 kg.")
        rec1 = RewriteRecord(
            node_id="s1",
            document_id="doc1",
            source_text="Mass was 5 kg.",
            rewrite_text="The mass measured 5 kg.",
            model="local-baseline-llm",
            prompt_version=PROMPT_VERSION,
            move="result",
            section_type="results",
            content_check=ok_check,
            status=STATUS_OK,
        )
        rec2 = RewriteRecord(
            node_id="s2",
            document_id="doc1",
            source_text="Mass was 5 kg.",
            rewrite_text="The mass measured 9 kg.",
            model="local-baseline-llm",
            prompt_version=PROMPT_VERSION,
            content_check=bad_check,
            status=STATUS_REJECTED,
        )
        rec3 = RewriteRecord(
            node_id="s3",
            document_id="doc2",
            source_text="Mass was 5 kg.",
            rewrite_text=None,
            model="local-baseline-llm",
            prompt_version=PROMPT_VERSION,
            content_check=None,
            status=STATUS_ERROR,
            error="OSError: connection refused",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nested" / "rewrites.jsonl"
            written1 = save_rewrites([rec1, rec2], path)
            self.assertEqual(written1, 2)
            written2 = save_rewrites([rec3], path, append=True)
            self.assertEqual(written2, 1)

            loaded = list(load_rewrites(path))
            self.assertEqual(loaded, [rec1, rec2, rec3])

    def test_load_rewrites_reports_corrupt_line_number(self):
        ok_check = check_content_preserved("Mass was 5 kg.", "The mass measured 5 kg.")
        rec1 = RewriteRecord(
            node_id="s1",
            document_id="doc1",
            source_text="Mass was 5 kg.",
            rewrite_text="The mass measured 5 kg.",
            model="local-baseline-llm",
            prompt_version=PROMPT_VERSION,
            content_check=ok_check,
            status=STATUS_OK,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "corrupt.jsonl"
            path.write_text(
                json.dumps(rec1.to_dict()) + "\n{bad json line\n",
                encoding="utf-8",
            )
            gen = load_rewrites(path)
            self.assertEqual(next(gen), rec1)
            with self.assertRaises(ValueError) as ctx:
                next(gen)
            self.assertIn("2", str(ctx.exception))

            bad_schema = Path(tmpdir) / "bad_schema.jsonl"
            bad_schema.write_text(
                json.dumps(rec1.to_dict()) + "\n\n" + json.dumps({"node_id": "s2"}) + "\n",
                encoding="utf-8",
            )
            gen2 = load_rewrites(bad_schema)
            self.assertEqual(next(gen2), rec1)
            with self.assertRaises(ValueError) as ctx2:
                next(gen2)
            self.assertIn("3", str(ctx2.exception))


class DownstreamBridgeTests(unittest.TestCase):
    def _sample_records(self) -> list[RewriteRecord]:
        pairs = [
            (
                "s1",
                "doc1",
                "The experiment was conducted over 5 days and results suggest stability.",
                "However, the team ran the experiment for 5 days, showing stability.",
            ),
            (
                "s2",
                "doc2",
                "Samples were measured at 20 m and may indicate lower variance.",
                "Furthermore, researchers measured samples at 20 m with lower variance.",
            ),
            (
                "s3",
                "doc3",
                "Data were collected across 10 km and appear consistent.",
                "Additionally, the study collected data across 10 km consistently.",
            ),
            (
                "s4",
                "doc4",
                "The method was applied to 30 kg and might reduce error.",
                "Therefore, the procedure processed 30 kg to reduce error.",
            ),
        ]
        records: list[RewriteRecord] = []
        for node_id, doc_id, src, rew in pairs:
            chk = check_content_preserved(src, rew)
            self.assertTrue(chk.preserved)
            records.append(
                RewriteRecord(
                    node_id=node_id,
                    document_id=doc_id,
                    source_text=src,
                    rewrite_text=rew,
                    model="local-baseline-llm",
                    prompt_version=PROMPT_VERSION,
                    content_check=chk,
                    status=STATUS_OK,
                )
            )
        # Include a rejected and an error record to verify bridges filter to "ok" only
        bad_chk = check_content_preserved("Value is 10 kg.", "Value is 99 kg.")
        records.append(
            RewriteRecord(
                node_id="s_rej",
                document_id="doc5",
                source_text="Value is 10 kg.",
                rewrite_text="Value is 99 kg.",
                model="local-baseline-llm",
                prompt_version=PROMPT_VERSION,
                content_check=bad_chk,
                status=STATUS_REJECTED,
            )
        )
        records.append(
            RewriteRecord(
                node_id="s_err",
                document_id="doc6",
                source_text="Value is 10 kg.",
                rewrite_text=None,
                model="local-baseline-llm",
                prompt_version=PROMPT_VERSION,
                content_check=None,
                status=STATUS_ERROR,
                error="RuntimeError: boom",
            )
        )
        return records

    def test_compare_rewrite_features_integrates_with_rg04(self):
        report = compare_rewrite_features(self._sample_records())
        self.assertIsInstance(report, FeatureReport)
        self.assertEqual(tuple(f.name for f in report.features), FEATURES)
        # Only the 4 "ok" records should be compared
        for comp in report.features:
            self.assertEqual(comp.a.n, 4)
            self.assertEqual(comp.b.n, 4)
        # Rewrites added connectives ("However", "Furthermore", "Additionally", "Therefore")
        conn = report.feature("connectives")
        self.assertGreater(conn.b.mean, conn.a.mean)
        # Corpus sentences had passive constructions; rewrites used active voice
        passive = report.feature("passive")
        self.assertGreater(passive.a.mean, passive.b.mean)

    def test_to_register_examples_integrates_with_rg03_and_enforces_i2(self):
        records = self._sample_records()

        def fake_embed(text: str) -> tuple[float, float]:
            # Simple deterministic synthetic embedding separating connectives vs hedges
            has_conn = any(
                w in text.lower()
                for w in ("however", "furthermore", "additionally", "therefore")
            )
            return (0.1, 0.9) if has_conn else (0.9, 0.1)

        examples = list(to_register_examples(records, fake_embed))
        # 4 "ok" records -> 8 paired RegisterExample objects
        self.assertEqual(len(examples), 8)
        self.assertTrue(all(isinstance(ex, RegisterExample) for ex in examples))
        self.assertEqual(sum(1 for ex in examples if ex.source == CORPUS_LABEL), 4)
        self.assertEqual(sum(1 for ex in examples if ex.source == LLM_LABEL), 4)
        # Unique node_ids and preserved document_ids
        self.assertEqual(len({ex.node_id for ex in examples}), 8)

        # Directly feeds into RG-03 split_by_document and CorpusVsLLMClassifier
        train, held_out = split_by_document(examples, held_out_fraction=0.25, seed=0)
        self.assertTrue(train)
        self.assertTrue(held_out)
        clf = CorpusVsLLMClassifier(model_kind="logreg", seed=0, epochs=50)
        clf.fit(train)
        metrics = clf.evaluate(held_out)
        self.assertEqual(metrics.accuracy, 1.0)

        # Invariant I2: non-sentence levels must raise CrossLevelError immediately
        for bad_level in ("block", "section"):
            with self.subTest(level=bad_level), self.assertRaises(CrossLevelError):
                to_register_examples(records, fake_embed, level=bad_level)

        with self.assertRaises(ValueError):
            to_register_examples(records, fake_embed, level="document")

        with self.assertRaises(TypeError):
            to_register_examples(records, "not-callable")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
