"""Offline TDD unit tests for analysis.live_slow_review (R313/A772)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

from analysis import live_slow_review as mod
from analysis.signals import BANNED_WORDS, Signal, lint_non_directive_label

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "analysis" / "live_slow_review.py"

FORBIDDEN_TOP_LEVEL_IMPORTS = frozenset(
    {"torch", "transformers", "numpy", "onnxruntime", "lmdb", "requests", "httpx"}
)


def _fake_complete_fn(prompt: str) -> str:
    """Deterministic offline LLM stub returning valid D-161 JSON for all node_ids in prompt."""
    node_ids: list[str] = []
    for line in prompt.splitlines():
        line = line.strip()
        if line.startswith("- [") and "]" in line:
            nid = line[3 : line.index("]")]
            if nid and nid not in node_ids:
                node_ids.append(nid)
    items = []
    for idx, nid in enumerate(node_ids):
        role = mod.D161_ROLES[idx % len(mod.D161_ROLES)]
        items.append({"node_id": nid, "role": role, "confidence": 0.88})
    return json.dumps(items)


class TestLiveSlowReviewImportsAndConstants(unittest.TestCase):
    def test_zero_heavy_or_third_party_top_level_imports_i9(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
        imported: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & FORBIDDEN_TOP_LEVEL_IMPORTS, set())

    def test_d161_roles_exact_nine_canonical(self) -> None:
        self.assertIsInstance(mod.D161_ROLES, tuple)
        self.assertEqual(
            mod.D161_ROLES,
            (
                "provide_background_or_context",
                "define_or_classify",
                "describe_method_or_procedure",
                "report_finding_or_observation",
                "explain_mechanism_or_cause",
                "compare_or_contrast",
                "state_limitation_or_caveat",
                "propose_or_recommend",
                "other",
            ),
        )
        for role in mod.D161_ROLES:
            lint_non_directive_label(role)

    def test_default_gateway_url_and_synthetic_fixture(self) -> None:
        self.assertEqual(mod.DEFAULT_GATEWAY_URL, "http://192.168.0.94:9292/v1")
        self.assertEqual(len(mod.SYNTHETIC_SLOW_REVIEW_SECTIONS), 2)
        total_sents = sum(len(sec["sentences"]) for sec in mod.SYNTHETIC_SLOW_REVIEW_SECTIONS)
        self.assertEqual(total_sents, 8)
        for sec in mod.SYNTHETIC_SLOW_REVIEW_SECTIONS:
            for sent in sec["sentences"]:
                self.assertNotIn("test_half", sent["text"].lower())


class TestGatewayUrlAndOutputGuards(unittest.TestCase):
    def test_validate_gateway_url_allows_loopback_and_rfc1918(self) -> None:
        self.assertEqual(
            mod.validate_gateway_url("http://192.168.0.94:9292/v1/"),
            "http://192.168.0.94:9292/v1",
        )
        self.assertEqual(
            mod.validate_gateway_url("http://127.0.0.1:9292/v1"),
            "http://127.0.0.1:9292/v1",
        )
        self.assertEqual(
            mod.validate_gateway_url("http://localhost:8080/v1"),
            "http://localhost:8080/v1",
        )
        self.assertEqual(
            mod.validate_gateway_url("http://10.0.0.5:9292/v1"),
            "http://10.0.0.5:9292/v1",
        )
        self.assertEqual(
            mod.validate_gateway_url("http://172.16.1.2:9292/v1"),
            "http://172.16.1.2:9292/v1",
        )

    def test_validate_gateway_url_rejects_remote_credentials_and_bad_schemes(self) -> None:
        bad_urls = [
            "https://api.openai.com/v1",
            "http://8.8.8.8:9292/v1",
            "http://169.254.169.254/latest/meta-data",
            "http://user:pass@127.0.0.1:9292/v1",
            "ftp://127.0.0.1:9292/v1",
            "file:///etc/passwd",
            "",
        ]
        for url in bad_urls:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    mod.validate_gateway_url(url)

    def test_no_redirect_handler_refuses_redirects(self) -> None:
        handler = mod._NoRedirectHandler()
        req = urllib.request.Request("http://127.0.0.1:9292/v1/chat/completions")
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, "https://example.com")

    def test_validate_output_path_refuses_tracked_repo_paths_outside_output(self) -> None:
        with self.assertRaises(ValueError):
            mod.validate_output_path(REPO_ROOT / "analysis" / "summary.json", repo_root=REPO_ROOT)
        with self.assertRaises(ValueError):
            mod.validate_output_path(REPO_ROOT / "docs" / "summary.json", repo_root=REPO_ROOT)
        ok_output = mod.validate_output_path(
            REPO_ROOT / "output" / "ly02-test" / "summary.json", repo_root=REPO_ROOT
        )
        self.assertEqual(ok_output, (REPO_ROOT / "output" / "ly02-test" / "summary.json").resolve())
        with tempfile.TemporaryDirectory() as tmpdir:
            ok_tmp = mod.validate_output_path(Path(tmpdir) / "summary.json", repo_root=REPO_ROOT)
            self.assertTrue(str(ok_tmp).startswith(str(Path(tmpdir).resolve())))


class TestPromptAndParser(unittest.TestCase):
    def test_render_slow_review_prompt_deterministic_and_non_directive(self) -> None:
        sents = [
            {"node_id": "s1", "text": "Sensors were calibrated at twenty degrees."},
            {"node_id": "s2", "text": "Drift stayed below one millivolt."},
        ]
        p1 = mod.render_slow_review_prompt("sec1", "Sensors were calibrated. Drift stayed low.", sents)
        p2 = mod.render_slow_review_prompt("sec1", "Sensors were calibrated. Drift stayed low.", sents)
        self.assertEqual(p1, p2)
        for role in mod.D161_ROLES:
            self.assertIn(role, p1)
        self.assertIn("s1", p1)
        self.assertIn("s2", p1)
        lint_non_directive_label(p1)

    def test_render_slow_review_prompt_allows_ordinary_banned_terms_in_author_prose(self) -> None:
        sents = [
            {
                "node_id": "s1",
                "text": "The filter keeps the signal score stable and improves image quality.",
            },
            {
                "node_id": "s2",
                "text": "Phase coherence remains correct even when we cut and remove outliers.",
            },
            {
                "node_id": "s3",
                "text": "Future work should trim, delete, or rewrite the legacy preprocessing step.",
            },
        ]
        section_text = " ".join(s["text"] for s in sents)
        prompt = mod.render_slow_review_prompt("sec-score-quality", section_text, sents)
        for sent in sents:
            self.assertIn(sent["node_id"], prompt)
            self.assertIn(sent["text"], prompt)
        self.assertIn("sec-score-quality", prompt)
        for role in mod.D161_ROLES:
            self.assertIn(role, prompt)

    def test_static_prompt_template_and_roles_remain_strictly_linted(self) -> None:
        self.assertTrue(hasattr(mod, "_STATIC_PROMPT_TEMPLATE"))
        self.assertTrue(callable(getattr(mod, "_lint_static_prompt_template", None)))
        # Default static template + D161_ROLES must pass lint.
        cleaned = mod._lint_static_prompt_template()
        lint_non_directive_label(cleaned)

        # Any banned term in the static template must be rejected.
        for bad_term in ("quality", "score", "correct", "coherence", "keeps", "cut", "rewrite"):
            bad_template = mod._STATIC_PROMPT_TEMPLATE + f"\nRate {bad_term}.\n"
            with self.subTest(bad_template_term=bad_term):
                with self.assertRaises(ValueError):
                    mod._lint_static_prompt_template(template=bad_template)

        # Any banned term in the roles taxonomy must be rejected.
        for bad_role in ("quality_check", "score_text", "cut_sentence", "rewrite_clause"):
            with self.subTest(bad_role=bad_role):
                with self.assertRaises(ValueError):
                    mod._lint_static_prompt_template(roles=(*mod.D161_ROLES, bad_role))

    def test_parse_slow_review_response_valid_and_fenced(self) -> None:
        raw = json.dumps(
            [
                {"node_id": "s1", "role": "describe_method_or_procedure", "confidence": 0.91},
                {"node_id": "s2", "role": "report_finding_or_observation", "confidence": 0.84},
            ]
        )
        sigs = mod.parse_slow_review_response(
            raw,
            {"s1", "s2"},
            model_version="gemma-26b-gguf",
            computed_at="2026-12-26T00:00:00+00:00",
        )
        self.assertEqual(len(sigs), 2)
        for sig in sigs:
            self.assertIsInstance(sig, Signal)
            self.assertEqual(sig.level, "sentence")
            self.assertEqual(sig.kind, "move")
            self.assertEqual(sig.layer, "confirmed")
            self.assertEqual(sig.method_ref, "slow_llm:gemma-26b-gguf")
            self.assertEqual(sig.computed_at, "2026-12-26T00:00:00+00:00")

        fenced = f"```json\n{raw}\n```"
        sigs_fenced = mod.parse_slow_review_response(
            fenced,
            {"s1", "s2"},
            model_version="gemma-26b-gguf",
            computed_at="2026-12-26T00:00:00+00:00",
        )
        self.assertEqual(sigs_fenced, sigs)

    def test_parse_slow_review_response_rejects_invalid_without_echoing_raw(self) -> None:
        secret_sentinel = "PRIVATE_SENTINEL_DO_NOT_ECHO"
        cases = [
            f"not json {secret_sentinel}",
            json.dumps({"node_id": "s1", "role": "other", "confidence": 0.5}),
            json.dumps([]),
            json.dumps([{"node_id": "unknown", "role": "other", "confidence": 0.5}]),
            json.dumps([{"node_id": "s1", "role": "invalid_role", "confidence": 0.5}]),
            json.dumps([{"node_id": "s1", "role": "other", "confidence": True}]),
            json.dumps([{"node_id": "s1", "role": "other", "confidence": 1.5}]),
            json.dumps([{"node_id": "s1", "role": "other", "confidence": -0.1}]),
            json.dumps(
                [
                    {"node_id": "s1", "role": "other", "confidence": 0.5},
                    {"node_id": "s1", "role": "other", "confidence": 0.6},
                ]
            ),
            f'[{{"node_id": "s1", "role": "other", "confidence": NaN, "note": "{secret_sentinel}"}}]',
            f'[{{"node_id": "s1", "role": "other", "confidence": Infinity}}]',
        ]
        for raw in cases:
            with self.subTest(raw=raw[:40]):
                with self.assertRaises(ValueError) as ctx:
                    mod.parse_slow_review_response(
                        raw,
                        {"s1", "s2"},
                        model_version="gemma-26b-gguf",
                        computed_at="2026-12-26T00:00:00+00:00",
                    )
                self.assertNotIn(secret_sentinel, str(ctx.exception))


class TestLocalGatewayClient(unittest.TestCase):
    def test_call_local_llm_with_fake_transport_and_size_bound(self) -> None:
        captured: dict[str, object] = {}

        def fake_transport(req: urllib.request.Request, timeout_s: float) -> bytes:
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization")
            captured["timeout"] = timeout_s
            return json.dumps(
                {"choices": [{"message": {"content": '[{"node_id":"s1","role":"other","confidence":0.9}]'}}]}
            ).encode("utf-8")

        client = mod.LocalGatewayClient(
            base_url="http://127.0.0.1:9292/v1",
            model="c0.gemma-26b-gguf",
            api_key="test-key-never-echo",
            timeout_s=15.0,
            transport=fake_transport,
        )
        out = client("Classify s1")
        self.assertEqual(out, '[{"node_id":"s1","role":"other","confidence":0.9}]')
        self.assertEqual(captured["url"], "http://127.0.0.1:9292/v1/chat/completions")
        self.assertEqual(captured["auth"], "Bearer test-key-never-echo")
        self.assertEqual(captured["timeout"], 15.0)

        def oversized_transport(req: urllib.request.Request, timeout_s: float) -> bytes:
            return b"x" * 128

        with self.assertRaises(ValueError):
            mod.call_local_llm(
                "Classify s1",
                base_url="http://127.0.0.1:9292/v1",
                model="c0.gemma-26b-gguf",
                max_response_bytes=64,
                transport=oversized_transport,
            )


class TestLiveTwoLayerExercise(unittest.TestCase):
    def test_run_live_two_layer_exercise_end_to_end_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = mod.run_live_two_layer_exercise(
                complete_fn=_fake_complete_fn,
                model_version="fake-gemma-26b-gguf",
                out_dir=Path(tmpdir),
            )
            self.assertTrue(summary["default_move_flag_off"])
            self.assertLess(summary["fast_path_ms"], 100.0)
            self.assertGreaterEqual(summary["slow_review_ms"], 0.0)
            self.assertEqual(summary["initial_status"], "accepted")
            self.assertEqual(summary["cached_status"], "cached")
            self.assertEqual(summary["cached_extra_llm_calls"], 0)
            self.assertEqual(summary["stale_status"], "stale")
            self.assertGreaterEqual(summary["stale_discard_count"], 1)
            self.assertGreaterEqual(summary["triage_calls"], 1)
            self.assertEqual(summary["triage_busy"], 0)
            self.assertGreaterEqual(summary["disagreement_comparisons"], 1)
            self.assertGreaterEqual(summary["stored_candidates"], 1)
            self.assertTrue(summary["candidates_model_version_match"])
            self.assertTrue(summary["confirmed_replaced_provisional"])
            self.assertTrue(summary["i4_fields_valid"])
            self.assertTrue(summary["i8_d197_clean"])

            summary_path = Path(tmpdir) / "summary.json"
            candidates_path = Path(tmpdir) / "candidates.jsonl"
            self.assertTrue(summary_path.is_file())
            self.assertTrue(candidates_path.is_file())

            raw_summary = summary_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_summary)
            self.assertEqual(parsed["model_version"], "fake-gemma-26b-gguf")
            lowered = raw_summary.lower()
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, lowered)
            for sec in mod.SYNTHETIC_SLOW_REVIEW_SECTIONS:
                for sent in sec["sentences"]:
                    self.assertNotIn(sent["text"], raw_summary)

    def test_run_live_two_layer_exercise_refuses_tracked_repo_path(self) -> None:
        with self.assertRaises(ValueError):
            mod.run_live_two_layer_exercise(
                complete_fn=_fake_complete_fn,
                model_version="fake-gemma-26b-gguf",
                out_dir=REPO_ROOT / "docs" / "forbidden-out",
            )


class TestOodLintFixProbe(unittest.TestCase):
    def _build_synthetic_ood_fixture(self, root: Path) -> tuple[Path, Path, list[str]]:
        distill_dir = root / "output" / "distill-test"
        distill_dir.mkdir(parents=True, exist_ok=True)
        public_jsonl = root / "output" / "public-test" / "public.jsonl"
        public_jsonl.parent.mkdir(parents=True, exist_ok=True)

        # Create 10 synthetic public docs so held_out_fraction=1.0 or 0.5 selects multiple docs.
        doc_records: list[dict[str, str]] = []
        pub_rows: list[dict[str, object]] = []
        raw_prose_samples: list[str] = []

        for idx in range(6):
            doc_id = f"arxiv_cs__2612.9000{idx}"
            # Section 1: contains ordinary words from NON_DIRECTIVE_BANNED_TERMS
            s1_texts = [
                f"The filter keeps the signal score bounded in run {idx}.",
                f"Phase coherence stays correct across quality checks in run {idx}.",
                f"Outliers are cut and removed before the final calibration pass {idx}.",
            ]
            # Section 2: completely clean of banned words (should NOT be selected)
            s2_texts = [
                f"Sensors were equilibrated at twenty degrees Celsius in run {idx}.",
                f"Baseline drift remained below one millivolt across cycles in run {idx}.",
            ]
            raw_prose_samples.extend(s1_texts)
            raw_prose_samples.extend(s2_texts)

            pub_rows.append(
                {
                    "doc": doc_id,
                    "use": "main",
                    "source": "arxiv",
                    "section": "sec-1",
                    "paragraphs": [{"frame": s1_texts}],
                }
            )
            pub_rows.append(
                {
                    "doc": doc_id,
                    "use": "main",
                    "source": "arxiv",
                    "section": "sec-2",
                    "paragraphs": [{"frame": s2_texts}],
                }
            )
            for s_idx in range(len(s1_texts)):
                doc_records.append(
                    {"node_id": f"{doc_id}__sec-1__p0000__s{s_idx:04d}", "document_id": doc_id}
                )
            for s_idx in range(len(s2_texts)):
                doc_records.append(
                    {"node_id": f"{doc_id}__sec-2__p0000__s{s_idx:04d}", "document_id": doc_id}
                )

        (distill_dir / "documents.jsonl").write_text(
            "\n".join(json.dumps(r) for r in doc_records) + "\n", encoding="utf-8"
        )
        public_jsonl.write_text(
            "\n".join(json.dumps(r) for r in pub_rows) + "\n", encoding="utf-8"
        )
        return distill_dir, public_jsonl, raw_prose_samples

    def test_validate_public_input_path_guards_private_and_non_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for bad_name in ("private", "corpus", "test_half", "annotations", "mv33"):
                bad_dir = tmp / "output" / bad_name
                bad_dir.mkdir(parents=True, exist_ok=True)
                with self.subTest(bad_name=bad_name):
                    with self.assertRaises(ValueError):
                        mod.validate_public_input_path(bad_dir, expect_dir=True)

            non_output = tmp / "data" / "public.jsonl"
            non_output.parent.mkdir(parents=True, exist_ok=True)
            non_output.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                mod.validate_public_input_path(non_output, expect_dir=False)

    def test_select_previously_lint_rejected_rejects_test_half_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            distill_dir, public_jsonl, _ = self._build_synthetic_ood_fixture(tmp)
            # Inject a test_half row and ensure it is rejected.
            bad_row = {
                "doc": "arxiv_cs__2612.99999",
                "use": "test_half",
                "source": "arxiv",
                "section": "sec-1",
                "paragraphs": [{"frame": ["The filter keeps score high."]}],
            }
            with public_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(bad_row) + "\n")
            with self.assertRaises(ValueError):
                mod.select_previously_lint_rejected_ood_sections(
                    distill_dir,
                    public_jsonl=public_jsonl,
                    held_out_fraction=1.0,
                )

    def test_run_ood_lint_fix_probe_end_to_end_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            distill_dir, public_jsonl, raw_prose = self._build_synthetic_ood_fixture(tmp)
            out_dir = tmp / "output" / "probe-out"
            summary = mod.run_ood_lint_fix_probe(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                complete_fn=_fake_complete_fn,
                model_version="fake-gemma-26b-gguf",
                out_dir=out_dir,
                max_sections=4,
                held_out_fraction=1.0,
            )
            self.assertTrue(summary["i6_default_move_flag_off"])
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertTrue(summary["not_a_gate_verdict"])
            self.assertEqual(summary["selection"]["train_doc_overlap"], 0)
            self.assertEqual(summary["selection"]["selected_sections"], 4)
            self.assertEqual(summary["prompt_lint_fix"]["after_fix_prompt_lint_rejections"], 0)
            self.assertEqual(summary["prompt_lint_fix"]["accepted_sections"], 4)
            self.assertEqual(summary["prompt_lint_fix"]["acceptance_rate"], 1.0)
            self.assertEqual(summary["prompt_lint_fix"]["parse_error_count"], 0)
            self.assertTrue(summary["prompt_lint_fix"]["confirmed_replaced_provisional"])
            self.assertTrue(summary["prompt_lint_fix"]["i4_fields_valid"])
            self.assertEqual(summary["ly06_cache"]["cache_hits"], 4)
            self.assertEqual(summary["ly06_cache"]["extra_llm_calls"], 0)
            self.assertTrue(summary["ly05_staleness"]["in_flight_observed"])
            self.assertEqual(summary["ly05_staleness"]["stale_status"], "stale")
            self.assertGreaterEqual(summary["ly05_staleness"]["stale_discard_count"], 1)
            self.assertEqual(summary["ds01_candidate_store"]["stored_candidates"], 12)
            self.assertTrue(summary["ds01_candidate_store"]["model_version_match"])
            self.assertTrue(summary["i8_d197_clean"])

            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(summary_path.stat().st_mode & 0o777, 0o600)
            raw_summary = summary_path.read_text(encoding="utf-8")
            lowered = raw_summary.lower()
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, lowered)
            for prose in raw_prose:
                self.assertNotIn(prose, raw_summary)


if __name__ == "__main__":
    unittest.main()
