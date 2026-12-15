"""Tests for service.finetune_leakage (FT-03, gate G-10)."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts import lint_no_aggregate
from service.finetune_leakage import (
    G10_GATE,
    CandidateLeakageReport,
    GateNotPassedError,
    LeakageAuditReport,
    LeakageConfig,
    LeakageIndexLimitError,
    LeakageMatch,
    TrainingTextIndex,
    audit_candidates,
    build_training_index,
    build_training_index_from_jsonl,
    check_candidate_leakage,
)


def _write_gate(results_dir: Path, gate_id: str, verdict: str) -> Path:
    path = results_dir / f"{gate_id}.md"
    path.write_text(f"# {gate_id}\n\n## Verdict\n\n{verdict}\n", encoding="utf-8")
    return path


class TestFinetuneLeakage(unittest.TestCase):
    def test_clean_non_overlapping_candidate(self) -> None:
        index = build_training_index(
            [
                "Alpha beta gamma delta epsilon zeta eta theta iota kappa.",
                "Quarterly moisture readings declined steadily across northern stations.",
            ]
        )
        report = check_candidate_leakage(
            "Independent observations indicate stable thermal gradients throughout winter.",
            index,
        )
        self.assertIsInstance(report, CandidateLeakageReport)
        self.assertFalse(report.leaked)
        self.assertEqual(report.matched_ngram_count, 0)
        self.assertGreater(report.total_ngram_count, 0)
        self.assertEqual(report.longest_contiguous_words, 0)
        self.assertEqual(report.exact_sentence_matches, 0)
        self.assertEqual(report.matches, ())
        self.assertFalse(report.matches_truncated)

    def test_exact_six_word_verbatim_overlap(self) -> None:
        training = "The committee reviewed the six word verbatim phrase during autumn."
        index = build_training_index([training], ngram_words=6)
        candidate = "Introductory remark: the six word verbatim phrase during another session."
        report = check_candidate_leakage(candidate, index)

        self.assertTrue(report.leaked)
        self.assertEqual(report.matched_ngram_count, 1)
        self.assertEqual(report.longest_contiguous_words, 6)
        self.assertEqual(report.exact_sentence_matches, 0)
        self.assertEqual(len(report.matches), 1)

        match = report.matches[0]
        self.assertIsInstance(match, LeakageMatch)
        self.assertEqual(match.kind, "ngram")
        self.assertEqual(match.word_count, 6)
        self.assertEqual(match.token_end - match.token_start, 6)
        self.assertEqual(
            candidate[match.char_start : match.char_end],
            "the six word verbatim phrase during",
        )
        expected_digest = hashlib.sha256(
            b"n:the six word verbatim phrase during"
        ).hexdigest()[:16]
        self.assertEqual(match.digest, expected_digest)

    def test_contiguous_longer_than_six_words_and_abutting_non_contiguous(self) -> None:
        training_long = "One two three four five six seven eight nine ten."
        index_long = build_training_index([training_long], ngram_words=6)
        candidate_long = "Prefix zero two three four five six seven eight nine ten suffix."
        report_long = check_candidate_leakage(candidate_long, index_long)

        # Nine contiguous words ("two" .. "ten") produce 9 - 6 + 1 = 4 matched 6-grams.
        self.assertTrue(report_long.leaked)
        self.assertEqual(report_long.matched_ngram_count, 4)
        self.assertEqual(report_long.longest_contiguous_words, 9)

        # Two separate 6-word spans from different training records that abut in candidate
        # (windows 0 and 6 match, windows 1..5 do not) must NOT merge into 12 words.
        index_split = build_training_index(
            [
                "red orange yellow green blue indigo",
                "quartz feldspar mica basalt granite shale",
            ],
            ngram_words=6,
            min_sentence_words=10,
        )
        candidate_abut = (
            "red orange yellow green blue indigo "
            "quartz feldspar mica basalt granite shale"
        )
        report_abut = check_candidate_leakage(candidate_abut, index_split)
        self.assertTrue(report_abut.leaked)
        self.assertEqual(report_abut.matched_ngram_count, 2)
        self.assertEqual(report_abut.longest_contiguous_words, 6)

    def test_case_whitespace_and_punctuation_normalization(self) -> None:
        index = build_training_index(
            ["The   QUICK, brown; fox—jumps over the lazy dog!"],
            ngram_words=6,
        )
        candidate = "Earlier note.\n\tthe quick brown fox jumps over another fence."
        report = check_candidate_leakage(candidate, index)

        self.assertTrue(report.leaked)
        self.assertEqual(report.matched_ngram_count, 1)
        self.assertEqual(report.longest_contiguous_words, 6)
        match = report.matches[0]
        self.assertEqual(
            candidate[match.char_start : match.char_end],
            "the quick brown fox jumps over",
        )

    def test_short_text_edge_cases(self) -> None:
        index = build_training_index(
            ["Alpha beta gamma delta epsilon zeta eta."],
            ngram_words=6,
            min_sentence_words=4,
        )
        for text in ("", "   \n\t ", "..., !!! ???", "alpha beta gamma"):
            report = check_candidate_leakage(text, index)
            self.assertFalse(report.leaked, msg=f"unexpected leak for {text!r}")
            self.assertEqual(report.total_ngram_count, 0)
            self.assertEqual(report.matched_ngram_count, 0)
            self.assertEqual(report.exact_sentence_matches, 0)
            self.assertEqual(report.longest_contiguous_words, 0)

    def test_exact_sentence_match_detection(self) -> None:
        index = build_training_index(
            [
                "Short three words. Pressure remained 3.14 bar yesterday! Another closing remark.",
            ],
            ngram_words=6,
            min_sentence_words=4,
        )
        # 3-word sentence below min_sentence_words=4 is not flagged.
        short_sent = check_candidate_leakage("Short three words.", index)
        self.assertFalse(short_sent.leaked)
        self.assertEqual(short_sent.exact_sentence_matches, 0)

        # 5-word sentence (including decimal 3.14) matches exact sentence even though < 6-gram.
        exact_sent = check_candidate_leakage(
            "Opening context here.  PRESSURE remained, 3.14 bar yesterday? Final note.",
            index,
        )
        self.assertTrue(exact_sent.leaked)
        self.assertEqual(exact_sent.matched_ngram_count, 0)
        self.assertEqual(exact_sent.exact_sentence_matches, 1)
        self.assertEqual(exact_sent.longest_contiguous_words, 5)
        self.assertEqual(len(exact_sent.matches), 1)
        self.assertEqual(exact_sent.matches[0].kind, "sentence")
        self.assertEqual(exact_sent.matches[0].word_count, 5)

    def test_streaming_generator_and_jsonl_input(self) -> None:
        # Generator input (single-pass stream, not a list)
        def _stream():
            yield "First streamed record with six unique words here."
            yield "Second streamed record with different tokens altogether."

        idx_gen = build_training_index(_stream(), ngram_words=6)
        self.assertEqual(idx_gen.record_count, 2)
        self.assertTrue(
            check_candidate_leakage(
                "streamed record with six unique words", idx_gen
            ).leaked
        )

        # Streaming JSONL files with configurable text_fields
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "train1.jsonl"
            p2 = Path(tmp) / "train2.jsonl"
            p1.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "id": "d1",
                                "final_text": "Soil conductivity dropped sharply after heavy autumn rainfall.",
                                "ignored": "not indexed field content here today",
                            }
                        ),
                        "",
                        json.dumps({"id": "d2", "final_text": None, "body": "Backup field sentence with six distinct terms."}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            p2.write_text(
                json.dumps(
                    {"id": "d3", "final_text": "Canopy density recovered within two growing seasons."}
                )
                + "\n",
                encoding="utf-8",
            )

            idx_jsonl = build_training_index_from_jsonl(
                [p1, p2],
                text_fields=("final_text", "body"),
                ngram_words=6,
            )
            self.assertEqual(idx_jsonl.record_count, 3)
            self.assertTrue(
                check_candidate_leakage(
                    "conductivity dropped sharply after heavy autumn", idx_jsonl
                ).leaked
            )
            self.assertTrue(
                check_candidate_leakage(
                    "field sentence with six distinct terms", idx_jsonl
                ).leaked
            )
            self.assertFalse(
                check_candidate_leakage(
                    "not indexed field content here today", idx_jsonl
                ).leaked
            )

            # Malformed JSONL raises ValueError
            bad = Path(tmp) / "bad.jsonl"
            bad.write_text("{not valid json}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_training_index_from_jsonl(bad, text_fields=("final_text",))

            # Non-object JSONL line raises ValueError
            non_obj = Path(tmp) / "list.jsonl"
            non_obj.write_text('["just", "a", "list"]\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                build_training_index_from_jsonl(non_obj, text_fields=("final_text",))

    def test_max_ngrams_and_max_sentences_bound_enforcement(self) -> None:
        texts = [
            "w01 w02 w03 w04 w05 w06 w07 w08 w09 w10.",
            "z01 z02 z03 z04 z05 z06 z07 z08 z09 z10.",
        ]
        with self.assertRaises(LeakageIndexLimitError) as ctx:
            build_training_index(texts, ngram_words=6, max_ngrams=3, on_limit="raise")
        self.assertIsInstance(ctx.exception, ValueError)

        truncated = build_training_index(
            texts, ngram_words=6, max_ngrams=3, on_limit="truncate"
        )
        self.assertTrue(truncated.truncated)
        self.assertEqual(truncated.unique_ngram_count, 3)
        self.assertEqual(truncated.record_count, 2)

        with self.assertRaises(LeakageIndexLimitError):
            build_training_index(
                [
                    "Sentence one has four words. Sentence two has four words.",
                ],
                ngram_words=6,
                min_sentence_words=4,
                max_sentences=1,
                on_limit="raise",
            )

    def test_privacy_guarantee_zero_raw_training_text_in_serialized_reports(self) -> None:
        sentinels = (
            "SECRETPROJECTX",
            "CONFIDENTIALCLIENTY",
            "PRIVATECORPUSTOKENZ",
            "UNPUBLISHEDFINDINGQ",
            "RESTRICTEDMETRICW",
            "INTERNALMEMOK",
        )
        training_line = " ".join(sentinels) + "."
        index = build_training_index([training_line], ngram_words=6, min_sentence_words=4)

        # Index stores compact bytes digests only, never raw strings.
        for d in index.ngram_digests:
            self.assertIsInstance(d, bytes)
        for d in index.sentence_digests:
            self.assertIsInstance(d, bytes)

        report = check_candidate_leakage(training_line, index)
        self.assertTrue(report.leaked)

        audit = audit_candidates([training_line], index, require_gate=False)
        self.assertFalse(audit.passed)

        serialized = json.dumps(
            {
                "index": index.to_dict(),
                "candidate": report.to_dict(),
                "audit": audit.to_dict(),
            },
            sort_keys=True,
        ).lower()
        for word in sentinels:
            self.assertNotIn(word.lower(), serialized)

    def test_include_matches_flag_and_match_cap(self) -> None:
        text = "t1 t2 t3 t4 t5 t6 t7 t8 t9 t10 t11 t12"
        index = build_training_index([text], ngram_words=6, min_sentence_words=20)

        cfg_no_matches = LeakageConfig(
            ngram_words=6, min_sentence_words=20, include_matches=False
        )
        rep_no = check_candidate_leakage(text, index, config=cfg_no_matches)
        self.assertTrue(rep_no.leaked)
        self.assertEqual(rep_no.matched_ngram_count, 7)
        self.assertEqual(rep_no.matches, ())
        self.assertFalse(rep_no.matches_truncated)

        cfg_capped = LeakageConfig(
            ngram_words=6,
            min_sentence_words=20,
            include_matches=True,
            max_matches_per_candidate=2,
        )
        rep_cap = check_candidate_leakage(text, index, config=cfg_capped)
        self.assertTrue(rep_cap.leaked)
        self.assertEqual(rep_cap.matched_ngram_count, 7)
        self.assertEqual(len(rep_cap.matches), 2)
        self.assertTrue(rep_cap.matches_truncated)

    def test_i6_g10_gate_refusal_vs_opt_in_and_passed_gate(self) -> None:
        index = build_training_index(["Alpha beta gamma delta epsilon zeta."], ngram_words=6)
        candidates = [
            "Completely unrelated prose without overlap.",
            "Alpha beta gamma delta epsilon zeta.",
        ]

        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            # Missing G-10.md -> refused by default (require_gate=True)
            with self.assertRaises(GateNotPassedError):
                audit_candidates(candidates, index, results_dir=results_dir)

            # Failed G-10.md -> still refused
            _write_gate(results_dir, G10_GATE, "failed — leakage detected")
            with self.assertRaises(GateNotPassedError):
                audit_candidates(candidates, index, results_dir=results_dir)

            # Explicit opt-in require_gate=False runs for pre-gate G-10 evaluation
            opt_in = audit_candidates(
                candidates,
                index,
                results_dir=results_dir,
                require_gate=False,
            )
            self.assertIsInstance(opt_in, LeakageAuditReport)
            self.assertEqual(opt_in.gate_id, "G-10")
            self.assertFalse(opt_in.gate_checked)
            self.assertFalse(opt_in.gate_passed)
            self.assertEqual(opt_in.candidate_count, 2)
            self.assertEqual(opt_in.leaked_count, 1)
            self.assertEqual(opt_in.clean_count, 1)
            self.assertFalse(opt_in.passed)
            self.assertEqual(opt_in.max_contiguous_words, 6)

            # Passed G-10.md -> allowed with default require_gate=True
            _write_gate(results_dir, G10_GATE, "passed — zero verbatim leakage")
            passed_audit = audit_candidates(
                [candidates[0]],
                index,
                results_dir=results_dir,
            )
            self.assertTrue(passed_audit.gate_checked)
            self.assertTrue(passed_audit.gate_passed)
            self.assertTrue(passed_audit.passed)
            self.assertEqual(passed_audit.leaked_count, 0)
            self.assertEqual(passed_audit.clean_count, 1)

        with self.assertRaises(TypeError):
            audit_candidates(candidates, index, require_gate="no")  # type: ignore[arg-type]

    def test_determinism_and_immutability(self) -> None:
        training = [
            "Forest floor carbon increased across all monitored plots.",
            "Groundwater salinity remained within historical bounds throughout spring.",
        ]
        candidates = [
            "Groundwater salinity remained within historical bounds during autumn.",
            "Fresh summary describing unrelated coastal measurements.",
        ]
        idx1 = build_training_index(training, ngram_words=6)
        idx2 = build_training_index(training, ngram_words=6)
        r1 = audit_candidates(candidates, idx1, require_gate=False)
        r2 = audit_candidates(candidates, idx2, require_gate=False)

        self.assertEqual(
            json.dumps(r1.to_dict(), sort_keys=True),
            json.dumps(r2.to_dict(), sort_keys=True),
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r1.passed = True  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r1.reports[0].leaked = False  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            idx1.truncated = True  # type: ignore[misc]

    def test_input_validation_and_config_mismatch(self) -> None:
        with self.assertRaises(TypeError):
            build_training_index("bare string not allowed")  # type: ignore[arg-type]

        index = build_training_index(["one two three four five six"], ngram_words=6)
        with self.assertRaises(TypeError):
            audit_candidates("bare string", index, require_gate=False)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            check_candidate_leakage(
                "one two three four five six",
                index,
                config=LeakageConfig(ngram_words=5),
            )

        with self.assertRaises(ValueError):
            LeakageConfig(ngram_words=0)
        with self.assertRaises(ValueError):
            LeakageConfig(on_limit="ignore")  # type: ignore[arg-type]

    def test_invariants_i8_no_aggregate_and_i9_local_only(self) -> None:
        module_path = Path(__file__).resolve().parent.parent / "service" / "finetune_leakage.py"
        source = module_path.read_text(encoding="utf-8")
        self.assertEqual(lint_no_aggregate.findings(source, str(module_path)), [])

        forbidden_network = {"urllib", "http", "socket", "ftplib", "smtplib", "requests", "httpx"}
        tree = ast.parse(source, filename=str(module_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertNotIn(top, forbidden_network)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertNotIn(top, forbidden_network)


if __name__ == "__main__":
    unittest.main()
