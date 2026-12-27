"""Unit tests for analysis.live_fluff_paraphrase_pilot (D-192 P1 abstractive paraphrase NLI pilot)."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from analysis import live_fluff_paraphrase_pilot as pilot
from analysis.fluff_pacing import (
    DEFAULT_FLUFF_FLAG,
    FLUFF_DISPLAY_NAME,
    FLUFF_METHOD_REF,
    SentenceInfo,
)
from analysis.signals import (
    BANNED_WORDS,
    lint_non_directive_label,
    registered_kinds,
)


def _make_synthetic_public_jsonl(
    root: Path,
    *,
    n_docs: int = 6,
    sents_per_section: int = 5,
    use: str = "main",
) -> tuple[Path, Path, list[str]]:
    """Create a temporary synthetic public-style JSONL + labels JSONL fixture."""
    pub_path = root / "public.jsonl"
    labels_path = root / "labels.jsonl"

    topics = [
        ("interferometric laser alignment", "titanium mirrors", "photodiode arrays"),
        ("superconducting niobium cavities", "cryostat coils", "microwave couplers"),
        ("catalytic membrane reactors", "ceramic monoliths", "syngas manifolds"),
        ("acoustic waveguide dispersion", "piezoelectric transducers", "baffle chambers"),
        ("photovoltaic perovskite lattices", "halide thinfilms", "solar simulators"),
        ("microfluidic droplet sorting", "elastomer channels", "syringe pumps"),
    ]
    pub_lines: list[str] = []
    label_lines: list[str] = []
    all_raw_texts: list[str] = []

    for d_idx in range(n_docs):
        doc_id = f"synth_doc_{d_idx:02d}"
        topic, hardware, sensor = topics[d_idx % len(topics)]
        sec_id = "sec-1"
        sents: list[str] = []
        for s_idx in range(sents_per_section):
            if s_idx == 0:
                text = (
                    f"Apparatus alpha{d_idx} recorded {topic} using {hardware} at "
                    f"{10 + d_idx}.{s_idx} kHz, while {sensor} tracked baseline stability."
                )
            elif s_idx == 1:
                text = (
                    f"Because thermal drift in {topic} perturbs {hardware}, "
                    f"the dedicated {sensor} maintained {20 + d_idx} K within tolerances."
                )
            elif s_idx == 2:
                text = (
                    f"Dedicated {sensor} sampled {topic} across {hardware} every "
                    f"{5 + d_idx} milliseconds; residuals stayed below {1 + s_idx} percent."
                )
            else:
                text = (
                    f"Campaign beta{d_idx} verified {topic} with {hardware} and "
                    f"{sensor} across run {s_idx + 1}."
                )
            sents.append(text)
            all_raw_texts.append(text)
            nid = f"{doc_id}__{sec_id}__p0000__s{s_idx:04d}"
            label_lines.append(
                json.dumps(
                    {
                        "node_id": nid,
                        "label": "report_finding_or_observation"
                        if s_idx % 2 == 0
                        else "provide_background_or_context",
                        "source": "llm_consensus",
                        "model_version": "test-bundle:0000",
                        "timestamp": 1700000000.0,
                    }
                )
            )

        pub_lines.append(
            json.dumps(
                {
                    "doc": doc_id,
                    "section": sec_id,
                    "area": "arxiv_physics",
                    "use": use,
                    "heading": "Results",
                    "paragraphs": [{"text": " ".join(sents), "frame": sents}],
                    "stretch": [0, sents_per_section],
                    "source": "arxiv",
                }
            )
        )

    pub_path.write_text("\n".join(pub_lines) + "\n", encoding="utf-8")
    labels_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    return pub_path, labels_path, all_raw_texts


class _FakeHTTPResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self._buf.close()


class _FakeBatchedNliScorer:
    """Deterministic offline batched NLI scorer keyed by target paraphrase texts."""

    def __init__(self, paraphrase_probs: dict[str, float]) -> None:
        self._paraphrase_probs = paraphrase_probs
        self.batch_calls: int = 0
        self.single_calls: int = 0
        self.pairs_scored: int = 0

    def _prob(self, premise: str, hypothesis: str) -> float:
        if hypothesis in self._paraphrase_probs:
            return self._paraphrase_probs[hypothesis]
        return 0.03

    def __call__(self, premise: str, hypothesis: str) -> float:
        self.single_calls += 1
        self.pairs_scored += 1
        return self._prob(premise, hypothesis)

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.batch_calls += 1
        self.pairs_scored += len(pairs)
        return [self._prob(p, h) for p, h in pairs]


class ModuleInvariantsTest(unittest.TestCase):
    def test_zero_top_level_ml_or_numpy_imports(self) -> None:
        """I9: analysis/live_fluff_paraphrase_pilot.py has zero top-level ML/numpy imports."""
        src_path = Path(pilot.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden = {"numpy", "torch", "transformers", "onnxruntime"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    self.assertNotIn(top, forbidden, f"Forbidden top-level import: {top}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                self.assertNotIn(top, forbidden, f"Forbidden top-level import: {top}")
        repo_root = Path(__file__).resolve().parent.parent
        code = (
            "import sys, analysis.live_fluff_paraphrase_pilot; "
            "bad = [m for m in ('torch', 'transformers', 'onnxruntime') if m in sys.modules]; "
            "assert not bad, f'I9 violation: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}")

    def test_i6_flag_remains_off_and_registry_unchanged(self) -> None:
        self.assertFalse(DEFAULT_FLUFF_FLAG.enabled)
        self.assertEqual(len(registered_kinds()), 6)
        self.assertEqual(lint_non_directive_label(FLUFF_DISPLAY_NAME), FLUFF_DISPLAY_NAME)
        self.assertEqual(lint_non_directive_label(FLUFF_METHOD_REF), FLUFF_METHOD_REF)

    def test_extract_entailment_label_index_fails_fast_when_missing(self) -> None:
        self.assertEqual(
            pilot.extract_entailment_label_index({0: "entailment", 1: "neutral", 2: "contradiction"}),
            0,
        )
        self.assertEqual(
            pilot.extract_entailment_label_index({"0": "CONTRADICTION", "2": "ENTAILMENT"}),
            2,
        )
        with self.assertRaises(ValueError):
            pilot.extract_entailment_label_index({0: "neutral", 1: "contradiction"})
        with self.assertRaises(ValueError):
            pilot.extract_entailment_label_index({})


class PathAndGatewayGuardTest(unittest.TestCase):
    def test_rejects_private_and_forbidden_input_paths(self) -> None:
        for bad in (
            "/work/embed-write/corpus/doc.jsonl",
            "/work/embed-write/output/test_half/public.jsonl",
            "/work/embed-write/output/private/labels.jsonl",
            "/work/embed-write/annotations/expert.jsonl",
            "/work/embed-write/.env",
            "/work/embed-write/edit_log/events.jsonl",
            "/work/embed-write/output/mv33/public.jsonl",
        ):
            with self.assertRaises(ValueError, msg=f"Should refuse {bad}"):
                pilot.validate_public_input_path(bad)

    def test_accepts_public_input_paths(self) -> None:
        p = pilot.validate_public_input_path(pilot.DEFAULT_PUBLIC_JSONL)
        self.assertEqual(p.name, "public.jsonl")
        lp = pilot.validate_public_input_path(pilot.DEFAULT_LABELS_JSONL)
        self.assertEqual(lp.name, "labels.jsonl")

    def test_rejects_tracked_repo_output_paths(self) -> None:
        repo_root = Path(pilot.__file__).resolve().parent.parent
        for bad in (
            repo_root / "analysis" / "summary.json",
            repo_root / "docs" / "summary.json",
            repo_root / "tests" / "summary.json",
        ):
            with self.assertRaises(ValueError, msg=f"Should refuse tracked path {bad}"):
                pilot.validate_output_path(bad)

    def test_accepts_output_dir_and_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = pilot.validate_output_path(Path(td) / "summary.json")
            self.assertEqual(out.name, "summary.json")
        out2 = pilot.validate_output_path(pilot.DEFAULT_OUTPUT_DIR / "summary.json")
        self.assertEqual(out2.name, "summary.json")

    def test_gateway_url_guard_allows_loopback_and_rfc1918_only(self) -> None:
        for ok in (
            "http://localhost:9292/v1",
            "http://127.0.0.1:9292/v1",
            "http://[::1]:9292/v1",
            "http://192.168.0.94:9292/v1",
            "http://10.0.0.5:9292/v1",
            "http://172.16.0.10:9292/v1",
        ):
            self.assertEqual(pilot.validate_gateway_url(ok), ok)

        for bad in (
            "https://api.openai.com/v1",
            "http://8.8.8.8:9292/v1",
            "http://172.32.0.1:9292/v1",
            "http://user:pass@127.0.0.1:9292/v1",
            "file:///etc/passwd",
            "http://[::ffff:8.8.8.8]:9292/v1",
            "http://192.168.0.94:9292/v1?key=secret",
        ):
            with self.assertRaises(ValueError, msg=f"Should refuse gateway {bad}"):
                pilot.validate_gateway_url(bad)

    def test_redirect_handler_refuses_redirects(self) -> None:
        handler = pilot._NoRedirectHandler()
        with self.assertRaises(ValueError):
            handler.redirect_request(None, None, 302, "Found", {}, "http://127.0.0.1/other")  # type: ignore[arg-type]

    def test_bounded_response_size_refuses_oversized_payload(self) -> None:
        oversized = b"x" * (pilot.MAX_RESPONSE_BYTES + 64)

        def _fake_transport(req: object) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(oversized)

        with self.assertRaises(ValueError):
            pilot.call_local_llm_paraphrase(
                "Prompt text",
                model="gemma-26b-gguf",
                gateway_url="http://127.0.0.1:9292/v1",
                transport=_fake_transport,
            )

    def test_loader_rejects_forbidden_use_record(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pub_path, labels_path, _ = _make_synthetic_public_jsonl(
                Path(td), n_docs=2, sents_per_section=3, use="test_half"
            )
            with self.assertRaises(ValueError):
                pilot.load_public_sections(pub_path, labels_path=labels_path)


class ParaphraseQualityTest(unittest.TestCase):
    def test_rejects_verbatim_and_high_jaccard_accepts_abstractive(self) -> None:
        src = "The laser interferometer measured mirror displacement at 12.5 kHz during thermal cycling."
        # Exact verbatim (case/whitespace variation) -> rejected
        ok, reason, jacc = pilot.check_paraphrase_lexical_distance(
            src,
            "  the laser interferometer measured mirror displacement at 12.5 kHz during thermal cycling. ",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "verbatim_copy")
        self.assertAlmostEqual(jacc, 1.0)

        # Near-verbatim (>= 0.85 Jaccard) -> rejected
        ok2, reason2, jacc2 = pilot.check_paraphrase_lexical_distance(
            src,
            "The laser interferometer measured mirror displacement at 12.5 kHz during thermal cycles.",
        )
        self.assertFalse(ok2)
        self.assertEqual(reason2, "high_jaccard")
        self.assertGreaterEqual(jacc2, 0.85)

        # Low-overlap abstractive paraphrase -> accepted
        ok3, reason3, jacc3 = pilot.check_paraphrase_lexical_distance(
            src,
            "Optical fringe tracking recorded surface motion twelve and a half thousand times per second as temperatures varied.",
        )
        self.assertTrue(ok3)
        self.assertEqual(reason3, "ok")
        self.assertLess(jacc3, 0.35)

    def test_jaccard_distribution_reports_median_p25_p75_max_and_low_overlap(self) -> None:
        dist = pilot.summarize_jaccard_distribution([0.10, 0.20, 0.30, 0.40, 0.60])
        self.assertEqual(dist["count"], 5)
        self.assertAlmostEqual(dist["median"], 0.30)
        self.assertAlmostEqual(dist["p25"], 0.20)
        self.assertAlmostEqual(dist["p75"], 0.40)
        self.assertAlmostEqual(dist["max"], 0.60)
        self.assertEqual(dist["low_overlap_count_lt_0_35"], 3)


class GenerateAndScoreOfflineTest(unittest.TestCase):
    def test_generate_retries_once_on_verbatim_and_rejects_persistent_copy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pub_path, labels_path, _ = _make_synthetic_public_jsonl(
                root, n_docs=4, sents_per_section=4
            )
            out_dir = root / "out"

            # Section 0: first call returns verbatim -> retry returns clean low-overlap paraphrase
            # Section 1: both calls return verbatim -> rejected
            # Section 2..3: first call returns clean low-overlap paraphrase
            responses = [
                # sec 0 attempt 1 (verbatim placeholder replaced dynamically below)
                "__VERBATIM__",
                "Optical instrumentation tracked oscillation stability continuously throughout the run.",
                # sec 1 attempt 1 & 2 (both verbatim -> rejected)
                "__VERBATIM__",
                "__VERBATIM__",
                # sec 2 attempt 1
                "Ceramic channels converted inlet gas streams under elevated thermal conditions.",
                # sec 3 attempt 1
                "Sound waves propagated along the baffled conduit while sensors logged attenuation.",
            ]
            call_idx = {"n": 0}

            def _fake_transport(req: object) -> _FakeHTTPResponse:
                body = json.loads(req.data.decode("utf-8"))  # type: ignore[attr-defined]
                prompt_text = body["messages"][0]["content"]
                # Extract source sentence after "Sentence:\n"
                src_sent = prompt_text.split("Sentence:\n", 1)[1].strip()
                reply = responses[call_idx["n"]]
                call_idx["n"] += 1
                if reply == "__VERBATIM__":
                    reply = src_sent
                payload = json.dumps(
                    {"choices": [{"message": {"content": reply}}]}
                ).encode("utf-8")
                return _FakeHTTPResponse(payload)

            meta = pilot.generate_paraphrase_candidates(
                public_jsonl=pub_path,
                labels_jsonl=labels_path,
                out_dir=out_dir,
                model="c0.gemma-26b-gguf",
                gateway_url="http://127.0.0.1:9292/v1",
                n_sections=4,
                max_sentences=4,
                seed=42,
                transport=_fake_transport,
            )

            self.assertEqual(meta["n_sections_requested"], 4)
            self.assertEqual(meta["n_accepted"], 3)
            self.assertEqual(meta["n_rejected"], 1)
            self.assertEqual(meta["n_retried"], 2)
            self.assertEqual(meta["model"], "c0.gemma-26b-gguf")

            cand_path = out_dir / "candidates.jsonl"
            meta_path = out_dir / "generate_meta.json"
            self.assertTrue(cand_path.is_file())
            self.assertTrue(meta_path.is_file())
            self.assertEqual(stat.S_IMODE(cand_path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(meta_path.stat().st_mode), 0o600)

    def test_score_exercises_detect_fluff_and_writes_counts_only_0o600_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pub_path, labels_path, raw_texts = _make_synthetic_public_jsonl(
                root, n_docs=6, sents_per_section=5
            )
            out_dir = root / "pilot_out"

            # 4 low-Jaccard (< 0.35) paraphrases + 2 moderate-Jaccard (0.40-0.65) paraphrases
            paraphrase_texts = [
                "Optical equipment monitored vibration steadiness across every trial.",
                "Chilled metallic resonators held operating warmth inside strict bounds.",
                "Porous vessels processed gaseous feedstocks continuously with minimal error.",
                "Pressure pulses moved through baffled passages as detectors logged decay.",
                "Solar perovskite thinfilms were verified across campaign runs with simulators.",
                "Elastomer microfluidic channels verified droplet sorting across campaign runs.",
            ]
            idx_counter = {"i": 0}

            def _fake_transport(req: object) -> _FakeHTTPResponse:
                text = paraphrase_texts[idx_counter["i"]]
                idx_counter["i"] += 1
                payload = json.dumps(
                    {"choices": [{"message": {"content": text}}]}
                ).encode("utf-8")
                return _FakeHTTPResponse(payload)

            pilot.generate_paraphrase_candidates(
                public_jsonl=pub_path,
                labels_jsonl=labels_path,
                out_dir=out_dir,
                model="c0.gemma-26b-gguf",
                gateway_url="http://127.0.0.1:9292/v1",
                n_sections=6,
                max_sentences=5,
                seed=192101,
                transport=_fake_transport,
            )

            # Give 5 high entailment probs and 1 lower prob on a low-Jaccard item
            prob_map = {
                paraphrase_texts[0]: 0.94,
                paraphrase_texts[1]: 0.91,
                paraphrase_texts[2]: 0.88,
                paraphrase_texts[3]: 0.72,  # below 0.85, above 0.70
                paraphrase_texts[4]: 0.96,
                paraphrase_texts[5]: 0.92,
            }
            fake_nli = _FakeBatchedNliScorer(prob_map)

            with mock.patch.dict(os.environ, {"GQ_LEASE_ID": "env-lease-999"}):
                summary = pilot.score_paraphrase_candidates(
                    out_dir=out_dir,
                    nli_scorer=fake_nli,
                    nli_meta={
                        "model_id": "fake-batched-nli",
                        "device": "cpu",
                        "precision": "fp32",
                        "load_s": 0.0,
                        "batch_size": 32,
                    },
                )

            # Batched NLI path exercised through detect_fluff
            self.assertGreater(fake_nli.batch_calls, 0)
            self.assertEqual(fake_nli.single_calls, 0)

            # Lease ID picked up from GQ_LEASE_ID when --lease-id omitted
            self.assertEqual(summary["gq_lease_id"], "env-lease-999")

            # Provenance & provisional labeling
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["api_spend_usd"], 0.0)
            self.assertFalse(summary["is_gate_verdict"])
            self.assertIn("LLM-built", summary["basis"])
            self.assertIn("provisional", summary["basis"].lower())

            # Overall AUROC & threshold sweep
            res = summary["paraphrase_vs_novel"]
            self.assertEqual(res["n_paraphrase"], 6)
            self.assertEqual(res["n_novel"], 6)
            self.assertEqual(res["auroc"], 1.0)
            self.assertEqual(res["default_threshold_metrics"]["tp"], 5)
            self.assertEqual(res["default_threshold_metrics"]["fp"], 0)
            self.assertEqual(res["default_threshold_metrics"]["fn"], 1)
            self.assertEqual(res["default_threshold_metrics"]["tn"], 6)
            sweep = res["threshold_sweep"]
            self.assertEqual(len(sweep), 10)
            self.assertAlmostEqual(sweep[0]["threshold"], 0.50)
            self.assertAlmostEqual(sweep[-1]["threshold"], 0.95)

            # Low-Jaccard (< 0.35) subgroup metrics
            low_j = res["low_jaccard_subgroup_lt_0_35"]
            self.assertGreaterEqual(low_j["n_paraphrase"], 4)
            self.assertEqual(low_j["auroc"], 1.0)
            self.assertIn("recall_at_default_threshold", low_j)

            # Lexical overlap stats
            lex = res["paraphrase_lexical_overlap"]
            self.assertEqual(lex["verbatim_count"], 0)
            self.assertIn("median", lex["token_jaccard_distribution"])
            self.assertIn("p25", lex["token_jaccard_distribution"])
            self.assertIn("p75", lex["token_jaccard_distribution"])
            self.assertIn("max", lex["token_jaccard_distribution"])
            self.assertGreaterEqual(
                lex["token_jaccard_distribution"]["low_overlap_count_lt_0_35"], 4
            )

            # Invariants I4, I6, I8, D-197, I9
            inv = summary["invariants"]
            self.assertTrue(inv["i4_diagnostic_signal_metadata_valid"])
            self.assertTrue(inv["i6_default_flag_off"])
            self.assertTrue(inv["d197_non_directive_labels_clean"])
            self.assertTrue(inv["i8_zero_aggregate_terms"])
            self.assertTrue(inv["i9_offline_public_only"])

            # Atomic counts-only summary.json with 0o600 permissions & zero raw text
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(summary_path.stat().st_mode), 0o600)
            raw_json = summary_path.read_text(encoding="utf-8")
            self.assertEqual(
                hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                summary["output_sha256"],
            )
            for sent in raw_texts + paraphrase_texts:
                self.assertNotIn(sent, raw_json)

            self._assert_no_i8_banned_words(json.loads(raw_json))

    def _assert_no_i8_banned_words(self, obj: object) -> None:
        if isinstance(obj, str):
            low = obj.lower()
            for word in BANNED_WORDS:
                self.assertNotIn(word, low, f"I8 banned word {word!r} in {obj!r}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                self._assert_no_i8_banned_words(k)
                self._assert_no_i8_banned_words(v)
        elif isinstance(obj, list):
            for item in obj:
                self._assert_no_i8_banned_words(item)


if __name__ == "__main__":
    unittest.main()
