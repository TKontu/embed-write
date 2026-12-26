"""Unit tests for service.live_grammar_pilot (R313/A780, VF-05/VF-03/VF-06/VF-07/GE-04)."""

from __future__ import annotations

import io
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from service import live_grammar_pilot as pilot
from service.verify_panel import AXIS_ORDER


def _make_fake_public_fixture(root: Path, num_docs: int = 12) -> tuple[Path, Path]:
    """Create a synthetic public OOD-01 fixture under <root>/output/."""
    out_root = root / "output"
    distill_dir = out_root / "distill-test"
    distill_dir.mkdir(parents=True, exist_ok=True)
    public_jsonl = out_root / "public.jsonl"

    # Sentences rich enough to support all 4 perturbation categories + numeric support tokens.
    templates = [
        "This model reports a significant accuracy gain of 12.5% across 40 benchmark trials in the main evaluation.",
        "It is a clear empirical result that an observer measures 250 ms latency under normal operating conditions.",
        "They are consistent with the earlier baseline that achieved 98.2% precision on 15 independent validation runs.",
        "This method has an explicit bound of 4.5 kg per unit when the system operates at 20 °C.",
    ]

    doc_rows = []
    pub_rows = []
    for idx in range(num_docs):
        doc_id = f"arxiv_cs__2612.{10000 + idx}"
        base = templates[idx % len(templates)]
        sent = base[:-1] + f" in run {idx + 1}."
        node_id = f"{doc_id}__sec-1__p0000__s0000"
        doc_rows.append({"node_id": node_id, "document_id": doc_id})
        pub_rows.append(
            {
                "doc": doc_id,
                "section": "sec-1",
                "area": "arxiv_cs",
                "use": "main",
                "source": "arxiv",
                "paragraphs": [{"text": sent}],
            }
        )

    (distill_dir / "documents.jsonl").write_text(
        "\n".join(json.dumps(r) for r in doc_rows) + "\n",
        encoding="utf-8",
    )
    public_jsonl.write_text(
        "\n".join(json.dumps(r) for r in pub_rows) + "\n",
        encoding="utf-8",
    )
    return distill_dir, public_jsonl


class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class TestGuardsAndSafety(unittest.TestCase):
    def test_validate_gateway_url_accepts_loopback_and_rfc1918(self) -> None:
        self.assertEqual(
            pilot.validate_gateway_url("http://127.0.0.1:9292/v1"),
            "http://127.0.0.1:9292/v1",
        )
        self.assertEqual(
            pilot.validate_gateway_url("http://localhost:9292/v1/"),
            "http://localhost:9292/v1",
        )
        self.assertEqual(
            pilot.validate_gateway_url("http://192.168.0.94:9292/v1"),
            "http://192.168.0.94:9292/v1",
        )
        self.assertEqual(
            pilot.validate_gateway_url("http://10.0.0.5:8000/v1"),
            "http://10.0.0.5:8000/v1",
        )

    def test_validate_gateway_url_rejects_remote_and_malformed(self) -> None:
        for bad in (
            "https://api.openai.com/v1",
            "http://8.8.8.8:9292/v1",
            "http://[::ffff:127.0.0.1]:9292/v1",
            "http://user:pass@127.0.0.1:9292/v1",
            "ftp://127.0.0.1:9292/v1",
            "http://127.0.0.1:9292/v1?x=1",
        ):
            with self.assertRaises(ValueError, msg=f"should reject {bad}"):
                pilot.validate_gateway_url(bad)

    def test_path_guards_reject_private_and_tracked_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            priv = root / "output" / "private_corpus" / "public.jsonl"
            priv.parent.mkdir(parents=True, exist_ok=True)
            priv.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pilot.validate_public_input_path(priv)

            test_half = root / "output" / "test_half.jsonl"
            test_half.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pilot.validate_public_input_path(test_half)

            # Tracked repo path outside output/ must be rejected for output dir.
            with self.assertRaises(ValueError):
                pilot.validate_safe_out_dir(pilot.REPO_ROOT / "service" / "bad_out")

            # Writing into read-only distill_dir must be rejected.
            distill_dir = root / "output" / "distill-ro"
            distill_dir.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(ValueError):
                pilot.validate_safe_out_dir(distill_dir, readonly_dirs=(distill_dir,))


class TestPerturbationSetConstruction(unittest.TestCase):
    def test_build_pilot_set_is_deterministic_and_stratified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            distill_dir, public_jsonl = _make_fake_public_fixture(Path(tmp), num_docs=12)
            items_a, meta_a = pilot.build_grammar_pilot_set(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                num_docs=8,
                seed=313780,
            )
            items_b, meta_b = pilot.build_grammar_pilot_set(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                num_docs=8,
                seed=313780,
            )
            self.assertEqual(items_a, items_b)
            self.assertEqual(meta_a, meta_b)
            self.assertEqual(len(items_a), 16)

            clean = [it for it in items_a if it.condition == pilot.COND_CLEAN]
            perturbed = [it for it in items_a if it.condition == pilot.COND_PERTURBED]
            self.assertEqual(len(clean), 8)
            self.assertEqual(len(perturbed), 8)
            self.assertEqual(len({it.document_id for it in clean}), 8)

            # All 4 defect categories represented evenly (2 each for num_docs=8).
            cats = [it.defect_category for it in perturbed]
            for cat in pilot.DEFECT_CATEGORIES:
                self.assertEqual(cats.count(cat), 2, msg=f"category {cat} count mismatch")

            for it in perturbed:
                self.assertNotEqual(it.input_text, it.reference_clean_text)
                self.assertIsNotNone(it.defect_span_start)
                self.assertIsNotNone(it.defect_span_end)
                assert it.defect_span_start is not None and it.defect_span_end is not None
                self.assertGreaterEqual(it.defect_span_start, 0)
                self.assertLessEqual(it.defect_span_start, it.defect_span_end)
                self.assertLessEqual(it.defect_span_end, len(it.input_text))

            for it in clean:
                self.assertEqual(it.input_text, it.reference_clean_text)
                self.assertEqual(it.defect_category, "none")
                self.assertIsNone(it.defect_span_start)
                self.assertIsNone(it.defect_span_end)


class TestLiveGrammarPilotEndToEnd(unittest.TestCase):
    def test_run_pilot_with_fake_transport_and_i6_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            distill_dir, public_jsonl = _make_fake_public_fixture(root, num_docs=8)
            out_dir = root / "output" / "vf05-test-run"

            # Build the expected items first so our fake transport can simulate a
            # realistic corrector: restores perturbed items perfectly, makes 1 FP on clean.
            items, _ = pilot.build_grammar_pilot_set(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                num_docs=8,
                seed=313780,
            )
            lookup = {it.input_text: it for it in items}
            first_clean_text = next(
                it.input_text for it in items if it.condition == pilot.COND_CLEAN
            )

            def fake_transport(req: object) -> _FakeHTTPResponse:
                body = json.loads(req.data.decode("utf-8"))  # type: ignore[attr-defined]
                prompt = body["messages"][0]["content"]
                # Extract the sentence after "Sentence:\n"
                sent = prompt.split("Sentence:\n", 1)[1].strip()
                item = lookup[sent]
                if item.condition == pilot.COND_PERTURBED:
                    corrected = item.reference_clean_text
                elif sent == first_clean_text:
                    # Simulate 1 harmless false-positive over-edit on a clean sentence.
                    corrected = sent.replace("benchmark", "standard")
                else:
                    corrected = sent
                payload = {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({"corrected": corrected}),
                            }
                        }
                    ]
                }
                return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

            summary = pilot.run_grammar_pilot(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                out_dir=out_dir,
                model="gemma-26b-gguf",
                gateway_url="http://127.0.0.1:9292/v1",
                num_docs=8,
                seed=313780,
                transport=fake_transport,
            )

            # Detection metrics: 8 TP, 1 FP, 7 TN, 0 FN
            det = summary["detection"]
            self.assertEqual(det["tp"], 8)
            self.assertEqual(det["fp"], 1)
            self.assertEqual(det["tn"], 7)
            self.assertEqual(det["fn"], 0)
            self.assertAlmostEqual(det["recall"], 1.0)
            self.assertAlmostEqual(det["precision"], 8 / 9, places=4)
            self.assertAlmostEqual(det["false_positive_rate"], 1 / 8)
            self.assertAlmostEqual(det["exact_restoration_rate"], 1.0)
            self.assertAlmostEqual(det["span_overlap_rate"], 1.0)

            # VF-03 support preservation should be 100% preserved
            vf03 = summary["vf03_support_preservation"]
            self.assertEqual(vf03["items_evaluated"], 16)
            self.assertEqual(vf03["items_with_support_tokens"], 16)
            self.assertAlmostEqual(vf03["preservation_rate_all"], 1.0)
            self.assertAlmostEqual(vf03["preservation_rate_with_support"], 1.0)

            # VF-06 length delta reported cleanly
            vf06 = summary["vf06_length_delta"]
            self.assertIn("clean_original", vf06)
            self.assertIn("perturbed_grammar", vf06)

            # VF-05 + VF-07 I6 default-OFF verification
            i6 = summary["vf07_panel_i6_verification"]
            self.assertEqual(i6["default_require_gate_status"], "not_available")
            self.assertEqual(i6["default_require_gate_model_calls"], 0)
            self.assertEqual(i6["explicit_bypass_status"], "ok")
            self.assertEqual(i6["explicit_bypass_confidence"], "model-correction")
            self.assertTrue(i6["explicit_bypass_i5_reporting_only"])
            self.assertEqual(tuple(i6["panel_axes"]), AXIS_ORDER)

            # Summary file written atomically with 0o600 and zero raw text
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            mode = stat.S_IMODE(os.stat(summary_path).st_mode)
            self.assertEqual(mode, 0o600)

            raw_summary = summary_path.read_text(encoding="utf-8")
            for it in items:
                self.assertNotIn(it.reference_clean_text, raw_summary)
                self.assertNotIn(it.input_text, raw_summary)

            # Epistemic basis explicitly provisional
            self.assertIn("expert_count=0", summary["basis"])
            self.assertIn("not a G-02 gate verdict", summary["basis"])

    def test_parse_error_is_counted_and_falls_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            distill_dir, public_jsonl = _make_fake_public_fixture(root, num_docs=4)
            out_dir = root / "output" / "vf05-parse-err"

            def bad_json_transport(req: object) -> _FakeHTTPResponse:
                payload = {
                    "choices": [{"message": {"content": "not valid json at all"}}]
                }
                return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

            summary = pilot.run_grammar_pilot(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                out_dir=out_dir,
                model="gemma-26b-gguf",
                gateway_url="http://127.0.0.1:9292/v1",
                num_docs=4,
                seed=313780,
                transport=bad_json_transport,
            )
            lat = summary["llm_runtime"]
            self.assertEqual(lat["calls"], 8)
            self.assertEqual(lat["parse_errors"], 8)
            self.assertEqual(lat["transport_errors"], 0)
            self.assertAlmostEqual(lat["error_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
