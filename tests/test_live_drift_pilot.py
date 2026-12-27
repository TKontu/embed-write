"""TDD unit tests for analysis.live_drift_pilot (DS-03 / DS-04 / LY-08 / LY-02)."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from analysis.live_drift_pilot import (
    DEFAULT_GATEWAY_URL,
    DEFAULT_HF_MODEL_DIR,
    LocalDriftGatewayClient,
    SectionFastPrediction,
    SectionScorerResult,
    build_arg_parser,
    call_local_llm,
    collect_slow_verdicts,
    load_slow_verdicts,
    render_drift_review_prompt,
    run_pilot,
    sample_held_out_sections,
    validate_gateway_url,
    validate_output_path,
    validate_public_input_path,
)
from analysis.signal_gates import default_flags
from analysis.signals import BANNED_WORDS
from analysis.training_set import _held_out


def _build_fixture(
    root: Path,
    *,
    include_expert_label: bool = False,
) -> tuple[Path, Path]:
    """Create a synthetic public-only output/ fixture with held-out sections."""
    output_dir = root / "output"
    distill_dir = output_dir / "distill-test"
    distill_dir.mkdir(parents=True, exist_ok=True)
    public_jsonl = output_dir / "public.jsonl"

    # Pick deterministic doc IDs that land in held_out under split_seed=0, held_out_fraction=0.5.
    held_docs: list[str] = []
    train_docs: list[str] = []
    idx = 0
    while len(held_docs) < 4 or len(train_docs) < 2:
        doc_id = f"arxiv_cs__2612.{idx:05d}"
        if _held_out(doc_id, 0, 0.5):
            if len(held_docs) < 4:
                held_docs.append(doc_id)
        else:
            if len(train_docs) < 2:
                train_docs.append(doc_id)
        idx += 1

    roles_cycle = (
        "provide_background_or_context",
        "describe_method_or_procedure",
        "report_finding_or_observation",
        "explain_mechanism_or_cause",
    )

    doc_rows: list[dict[str, str]] = []
    label_rows: list[dict[str, object]] = []
    vector_rows: list[dict[str, object]] = []
    public_rows: list[dict[str, object]] = []

    sent_counter = 0
    for doc_id in held_docs + train_docs:
        # 3 sections per doc: one 10-sentence section (tests <=8 cap), one 3-sentence section,
        # and one 1-sentence section (tests multi-sentence >=2 filter).
        section_specs = [
            ("sec-long", 10),
            ("sec-mid", 3),
            ("sec-single", 1),
        ]
        for sec_id, n_sents in section_specs:
            frame = [
                f"SYNTH_UNIQUE_TEXT_{doc_id}_{sec_id}_s{s_i}: Measured voltage remained stable."
                for s_i in range(n_sents)
            ]
            public_rows.append(
                {
                    "doc": doc_id,
                    "use": "main",
                    "source": "arxiv",
                    "area": "arxiv_cs",
                    "section": sec_id,
                    "paragraphs": [{"frame": frame}],
                }
            )
            for s_i in range(n_sents):
                node_id = f"{doc_id}__{sec_id}__p0000__s{s_i:04d}"
                doc_rows.append({"node_id": node_id, "document_id": doc_id})
                role = roles_cycle[sent_counter % len(roles_cycle)]
                src = "expert" if (include_expert_label and sent_counter == 0) else "llm_consensus"
                rec: dict[str, object] = {
                    "node_id": node_id,
                    "label": role,
                    "source": src,
                    "timestamp": 1798190430.0 + sent_counter,
                }
                if src != "expert":
                    rec["model_version"] = "mv135p-r313-bundle:test"
                label_rows.append(rec)
                # Encode role index into the first 4 entries of a 1024-dim vector
                vec = [0.0] * 1024
                vec[sent_counter % len(roles_cycle)] = 1.0
                vector_rows.append({"node_id": node_id, "vector": vec})
                sent_counter += 1

    with public_jsonl.open("w", encoding="utf-8") as fh:
        for row in public_rows:
            fh.write(json.dumps(row) + "\n")
    with (distill_dir / "documents.jsonl").open("w", encoding="utf-8") as fh:
        for row in doc_rows:
            fh.write(json.dumps(row) + "\n")
    with (distill_dir / "labels.jsonl").open("w", encoding="utf-8") as fh:
        for row in label_rows:
            fh.write(json.dumps(row) + "\n")
    with (distill_dir / "vectors.jsonl").open("w", encoding="utf-8") as fh:
        for row in vector_rows:
            fh.write(json.dumps(row) + "\n")

    return distill_dir, public_jsonl


class TestLiveDriftPilotGuards(unittest.TestCase):
    def test_no_forbidden_top_level_imports(self) -> None:
        mod_path = Path(__file__).resolve().parents[1] / "analysis" / "live_drift_pilot.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        forbidden = {
            "numpy",
            "onnxruntime",
            "torch",
            "transformers",
            "lmdb",
            "requests",
            "httpx",
            "openai",
        }
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertEqual(top_imports & forbidden, set())

    def test_gateway_url_guard_allows_local_and_rfc1918(self) -> None:
        for ok in (
            DEFAULT_GATEWAY_URL,
            "http://127.0.0.1:9292/v1",
            "http://localhost:9292/v1/",
            "http://[::1]:9292/v1",
            "http://10.0.0.5:9292/v1",
            "http://172.16.4.2:9292/v1",
            "http://192.168.0.94:9292/v1",
        ):
            self.assertTrue(validate_gateway_url(ok).startswith("http"))

    def test_gateway_url_guard_refuses_remote_or_invalid(self) -> None:
        for bad in (
            "",
            "https://api.openai.com/v1",
            "http://8.8.8.8:9292/v1",
            "ftp://localhost:9292/v1",
            "http://user:pass@127.0.0.1:9292/v1",
            "https://example.com/v1",
        ):
            with self.assertRaises(ValueError, msg=f"should refuse {bad!r}"):
                validate_gateway_url(bad)

    def test_public_input_path_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Refuses private tokens even under output/
            for token in ("corpus", "private", "test_half", "annotations", "edit_log"):
                bad = tmp_path / "output" / token / "data.jsonl"
                bad.parent.mkdir(parents=True, exist_ok=True)
                bad.write_text("{}", encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate_public_input_path(bad)
            # Refuses file outside output/
            outside = tmp_path / "other" / "public.jsonl"
            outside.parent.mkdir(parents=True, exist_ok=True)
            outside.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_public_input_path(outside)

            # Allows file under output/
            ok = tmp_path / "output" / "distill" / "public.jsonl"
            ok.parent.mkdir(parents=True, exist_ok=True)
            ok.write_text("{}", encoding="utf-8")
            self.assertEqual(validate_public_input_path(ok), ok.resolve())

    def test_output_path_guard_refuses_tracked_repo_paths(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        for bad in (
            repo_root / "docs" / "summary.json",
            repo_root / "analysis" / "summary.json",
            repo_root / "summary.json",
        ):
            with self.assertRaises(ValueError):
                validate_output_path(bad, repo_root=repo_root)

        ok_repo = repo_root / "output" / "ds04-test" / "summary.json"
        self.assertEqual(validate_output_path(ok_repo, repo_root=repo_root), ok_repo.resolve(strict=False))

    def test_local_gateway_client_transport_and_auth(self) -> None:
        captured: dict[str, object] = {}

        def _fake_transport(req, timeout_s: float) -> bytes:
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization")
            captured["timeout"] = timeout_s
            return json.dumps(
                {"choices": [{"message": {"content": "[]"}}]}
            ).encode("utf-8")

        client = LocalDriftGatewayClient(
            model="gemma-26b-gguf",
            base_url="http://127.0.0.1:9292/v1",
            api_key="super-secret-test-key",
            transport=_fake_transport,
        )
        out = client("hello prompt")
        self.assertEqual(out, "[]")
        self.assertEqual(captured["url"], "http://127.0.0.1:9292/v1/chat/completions")
        self.assertEqual(captured["auth"], "Bearer super-secret-test-key")

        # Oversized response is rejected
        with self.assertRaises(ValueError):
            call_local_llm(
                "hello",
                base_url="http://127.0.0.1:9292/v1",
                model="gemma-26b-gguf",
                max_response_bytes=16,
                transport=lambda _req, _t: b"x" * 32,
            )

    def test_prompt_allows_technical_document_vocabulary(self) -> None:
        prompt = render_drift_review_prompt(
            "doc1::sec-3",
            "Bias-corrected inference improves score estimation.",
            [
                {
                    "node_id": "doc1::sec-3::s0",
                    "text": "Bias-corrected inference improves score estimation.",
                }
            ],
        )
        self.assertIn("doc1::sec-3::s0", prompt)
        self.assertIn("Allowed roles:", prompt)


class TestLiveDriftPilotExecution(unittest.TestCase):
    def test_sample_held_out_sections_deterministic_and_capped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            distill_dir, public_jsonl = _build_fixture(Path(tmp))
            s1, r1 = sample_held_out_sections(
                distill_dir,
                public_jsonl,
                n_sections=6,
                max_sentences_per_section=8,
                held_out_fraction=0.5,
                split_seed=0,
                sample_seed=313,
            )
            s2, r2 = sample_held_out_sections(
                distill_dir,
                public_jsonl,
                n_sections=6,
                max_sentences_per_section=8,
                held_out_fraction=0.5,
                split_seed=0,
                sample_seed=313,
            )
            self.assertEqual(len(s1), 6)
            self.assertEqual(
                [(sec.document_id, sec.section_id) for sec in s1],
                [(sec.document_id, sec.section_id) for sec in s2],
            )
            self.assertEqual(len(r1), len(r2))
            for sec in s1:
                self.assertGreaterEqual(len(sec.sentences), 2)
                self.assertLessEqual(len(sec.sentences), 8)
                for sent in sec.sentences:
                    self.assertEqual(len(sent.vector), 1024)

    def test_expert_label_source_refused_per_d170(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            distill_dir, public_jsonl = _build_fixture(Path(tmp), include_expert_label=True)
            with self.assertRaises(ValueError):
                sample_held_out_sections(
                    distill_dir,
                    public_jsonl,
                    n_sections=6,
                    max_sentences_per_section=8,
                    held_out_fraction=0.5,
                    split_seed=0,
                    sample_seed=313,
                )

    def test_run_pilot_offline_end_to_end(self) -> None:
        roles = (
            "provide_background_or_context",
            "describe_method_or_procedure",
            "report_finding_or_observation",
            "explain_mechanism_or_cause",
        )

        def _true_role_from_vec(vec):
            idx = max(range(4), key=lambda i: vec[i])
            return roles[idx]

        # Before classifier: always predicts role 0 (higher disagreement, lower macro-F1).
        def _fake_before(vec):
            return roles[0], 0.65

        # After classifier: predicts the true encoded role (lower disagreement, higher macro-F1).
        def _fake_after(vec):
            return _true_role_from_vec(vec), 0.91

        # Slow-layer fake LLM: parses node_ids from prompt and returns true role for each.
        def _fake_slow_complete(prompt: str) -> str:
            items = []
            for line in prompt.splitlines():
                if line.startswith("- [") and "] " in line:
                    nid = line[3 : line.index("]")]
                    # Deterministic role based on sentence index suffix
                    s_idx = int(nid.rsplit("__s", 1)[1])
                    # Match fixture encoding when possible; use roles[s_idx % 4]
                    items.append(
                        {
                            "node_id": nid,
                            "role": roles[s_idx % 4],
                            "confidence": 0.88,
                        }
                    )
            return json.dumps(items)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl = _build_fixture(tmp_path)
            out_dir = tmp_path / "output" / "drift-pilot-out"

            summary = run_pilot(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                out_dir=out_dir,
                model_version="fake-gemma-26b",
                before_classifier=_fake_before,
                after_classifier=_fake_after,
                slow_complete_fn=_fake_slow_complete,
                n_sections=6,
                max_sentences_per_section=8,
                held_out_fraction=0.5,
                split_seed=0,
                sample_seed=313,
            )

            self.assertEqual(summary["sections_sampled"], 6)
            self.assertEqual(summary["sections_reviewed"], 6)
            self.assertEqual(summary["parse_error_count"], 0)
            self.assertGreater(summary["sentences_evaluated"], 0)
            self.assertEqual(summary["reference_provenance"], "llm_built")
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertTrue(summary["adopted"])
            self.assertGreater(summary["after_macro_f1"], summary["before_macro_f1"])
            self.assertTrue(summary["i4_fields_valid"])
            self.assertTrue(summary["i6_default_move_flag_off"])
            self.assertFalse(default_flags()["move"].enabled)
            self.assertTrue(summary["i8_d197_clean"])

            # DriftReport integration
            drift_move = summary["drift_report"]["kinds"]["move"]
            self.assertEqual(drift_move["before_rate"], summary["before_disagreement_rate"])
            self.assertEqual(drift_move["after_rate"], summary["after_disagreement_rate"])
            self.assertAlmostEqual(
                drift_move["delta"],
                summary["after_disagreement_rate"] - summary["before_disagreement_rate"],
                places=9,
            )

            # Atomic summary.json written with 0o600 and zero raw text or banned words
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            mode = stat.S_IMODE(os.stat(summary_path).st_mode)
            self.assertEqual(mode, 0o600)
            raw_json = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("SYNTH_UNIQUE_TEXT_", raw_json)
            self.assertNotIn("Measured voltage", raw_json)
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, raw_json.lower())

    def test_run_pilot_counts_parse_errors_and_continues(self) -> None:
        calls = {"n": 0}

        def _flaky_slow(prompt: str) -> str:
            calls["n"] += 1
            if calls["n"] <= 2:
                return "not valid json at all"
            items = []
            for line in prompt.splitlines():
                if line.startswith("- [") and "] " in line:
                    nid = line[3 : line.index("]")]
                    items.append(
                        {
                            "node_id": nid,
                            "role": "provide_background_or_context",
                            "confidence": 0.8,
                        }
                    )
            return json.dumps(items)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl = _build_fixture(tmp_path)
            out_dir = tmp_path / "output" / "drift-pilot-flaky"

            summary = run_pilot(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                out_dir=out_dir,
                model_version="fake-gemma-26b",
                before_classifier=lambda _v: ("provide_background_or_context", 0.7),
                after_classifier=lambda _v: ("provide_background_or_context", 0.9),
                slow_complete_fn=_flaky_slow,
                n_sections=4,
                max_sentences_per_section=8,
                held_out_fraction=0.5,
                split_seed=0,
                sample_seed=313,
                max_retries=1,
            )
            self.assertEqual(summary["sections_sampled"], 4)
            self.assertEqual(summary["sections_reviewed"], 3)
            self.assertEqual(summary["parse_error_count"], 2)
            self.assertGreater(summary["sentences_evaluated"], 0)


class TestLiveDriftPilotTwoPhaseAndModernBert(unittest.TestCase):
    def test_i9_fresh_import_isolation(self) -> None:
        code = (
            "import sys, analysis.live_drift_pilot; "
            "bad = [m for m in ('torch', 'transformers', 'numpy', 'onnxruntime') if m in sys.modules]; "
            "assert not bad, f'forbidden modules loaded at import time: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_two_phase_save_and_load_slow_verdicts_zero_llm_in_step_b(self) -> None:
        roles = (
            "provide_background_or_context",
            "describe_method_or_procedure",
            "report_finding_or_observation",
            "explain_mechanism_or_cause",
        )

        def _fake_slow_complete(prompt: str) -> str:
            items = []
            for line in prompt.splitlines():
                if line.startswith("- [") and "] " in line:
                    nid = line[3 : line.index("]")]
                    s_idx = int(nid.rsplit("__s", 1)[1])
                    items.append(
                        {
                            "node_id": nid,
                            "role": roles[s_idx % 4],
                            "confidence": 0.87,
                        }
                    )
            return json.dumps(items)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl = _build_fixture(tmp_path)
            out_dir = tmp_path / "output" / "two-phase"
            verdicts_path = out_dir / "slow_verdicts.json"

            # Step A: collect slow verdicts only
            step_a = collect_slow_verdicts(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                save_path=verdicts_path,
                model_version="fake-gemma-26b-gguf",
                slow_complete_fn=_fake_slow_complete,
                n_sections=6,
                max_sentences_per_section=8,
                held_out_fraction=0.5,
                split_seed=0,
                sample_seed=313,
            )
            self.assertEqual(step_a["sections_sampled"], 6)
            self.assertEqual(step_a["sections_reviewed"], 6)
            self.assertEqual(step_a["parse_error_count"], 0)
            self.assertEqual(step_a["expert_count"], 0)
            self.assertEqual(step_a["reference_provenance"], "llm_built")
            self.assertTrue(verdicts_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(verdicts_path).st_mode), 0o600)

            raw_verdicts = verdicts_path.read_text(encoding="utf-8")
            self.assertNotIn("SYNTH_UNIQUE_TEXT_", raw_verdicts)
            self.assertNotIn("Measured voltage", raw_verdicts)
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, raw_verdicts.lower())

            # Refuses saving verdicts to tracked repo path outside output/
            repo_root = Path(__file__).resolve().parents[1]
            with self.assertRaises(ValueError):
                validate_output_path(repo_root / "docs" / "slow_verdicts.json", repo_root=repo_root)

            # Step B: run_pilot loads saved slow verdicts with ZERO LLM calls
            def _must_not_call(_prompt: str) -> str:
                raise AssertionError("Step B must not invoke slow_complete_fn")

            def _true_role(vec):
                return roles[max(range(4), key=lambda i: vec[i])], 0.92

            summary = run_pilot(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                out_dir=out_dir,
                model_version="fake-gemma-26b-gguf",
                before_classifier=lambda _v: (roles[0], 0.65),
                after_classifier=_true_role,
                slow_complete_fn=_must_not_call,
                slow_verdicts_json=verdicts_path,
                n_sections=6,
                max_sentences_per_section=8,
                held_out_fraction=0.5,
                split_seed=0,
                sample_seed=313,
            )
            self.assertEqual(summary["sections_sampled"], 6)
            self.assertEqual(summary["sections_reviewed"], 6)
            self.assertEqual(summary["sentences_evaluated"], step_a["sentences_evaluated"])
            self.assertEqual(summary["reference_provenance"], "llm_built")
            self.assertEqual(summary["expert_count"], 0)
            self.assertTrue(summary["adopted"])
            self.assertTrue(summary["i8_d197_clean"])

    def test_load_slow_verdicts_refuses_expert_empty_model_and_node_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl = _build_fixture(tmp_path)
            sections, _ = sample_held_out_sections(
                distill_dir,
                public_jsonl,
                n_sections=4,
                max_sentences_per_section=8,
                held_out_fraction=0.5,
                split_seed=0,
                sample_seed=313,
            )
            sampled_ids = [s.node_id for sec in sections for s in sec.sentences]
            base_payload = {
                "schema": "ds04-slow-verdicts/1",
                "source": "slow_layer",
                "reference_provenance": "llm_built",
                "expert_count": 0,
                "model_version": "gemma-26b-gguf",
                "sections_sampled": len(sections),
                "sections_reviewed": len(sections),
                "parse_error_count": 0,
                "slow_latencies_ms": [12.5] * len(sections),
                "sampled_node_ids": sampled_ids,
                "verdicts": [
                    {
                        "node_id": nid,
                        "document_id": nid.split("__", 1)[0],
                        "section_id": "sec",
                        "role": "provide_background_or_context",
                        "confidence": 0.85,
                        "source": "slow_layer",
                        "method_ref": "slow_llm:gemma-26b-gguf",
                        "computed_at": "2026-12-27T00:00:00Z",
                    }
                    for nid in sampled_ids
                ],
            }

            # 1. Top-level source="expert" refused (D-170)
            p_expert_top = tmp_path / "output" / "expert_top.json"
            p_expert_top.parent.mkdir(parents=True, exist_ok=True)
            bad1 = dict(base_payload, source="expert")
            p_expert_top.write_text(json.dumps(bad1), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_slow_verdicts(p_expert_top, expected_node_ids=frozenset(sampled_ids))

            # 2. Per-verdict source="expert" refused (D-170)
            p_expert_row = tmp_path / "output" / "expert_row.json"
            bad2 = json.loads(json.dumps(base_payload))
            bad2["verdicts"][0]["source"] = "expert"
            p_expert_row.write_text(json.dumps(bad2), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_slow_verdicts(p_expert_row, expected_node_ids=frozenset(sampled_ids))

            # 3. Empty model_version refused
            p_empty_model = tmp_path / "output" / "empty_model.json"
            bad3 = dict(base_payload, model_version="   ")
            p_empty_model.write_text(json.dumps(bad3), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_slow_verdicts(p_empty_model, expected_node_ids=frozenset(sampled_ids))

            # 4. Node-ID mismatch refused
            p_mismatch = tmp_path / "output" / "mismatch.json"
            bad4 = json.loads(json.dumps(base_payload))
            bad4["verdicts"][0]["node_id"] = "wrong__node__id"
            bad4["sampled_node_ids"][0] = "wrong__node__id"
            p_mismatch.write_text(json.dumps(bad4), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_slow_verdicts(p_mismatch, expected_node_ids=frozenset(sampled_ids))

    def test_modernbert_hf_section_classifier_hook_offline(self) -> None:
        roles = (
            "provide_background_or_context",
            "describe_method_or_procedure",
            "report_finding_or_observation",
            "explain_mechanism_or_cause",
        )

        def _fake_slow_complete(prompt: str) -> str:
            items = []
            for line in prompt.splitlines():
                if line.startswith("- [") and "] " in line:
                    nid = line[3 : line.index("]")]
                    s_idx = int(nid.rsplit("__s", 1)[1])
                    items.append(
                        {
                            "node_id": nid,
                            "role": roles[s_idx % 4],
                            "confidence": 0.90,
                        }
                    )
            return json.dumps(items)

        # Fake ModernBERT section classifier: predicts exact encoded role for every sentence,
        # marks half accepted (conf 0.95 >= tau) and half abstained (conf 0.70 < tau).
        def _fake_modernbert_section(sec) -> SectionScorerResult:
            preds = {}
            for idx, sent in enumerate(sec.sentences):
                true_role = roles[max(range(4), key=lambda i: sent.vector[i])]
                accepted = (idx % 2 == 0)
                preds[sent.node_id] = SectionFastPrediction(
                    node_id=sent.node_id,
                    label=true_role,
                    confidence=0.95 if accepted else 0.70,
                    accepted=accepted,
                )
            return SectionScorerResult(
                predictions=preds,
                latency_ms=14.2,
                peak_vram_mb=1024.5,
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl = _build_fixture(tmp_path)
            out_dir = tmp_path / "output" / "modernbert-vs-onnx"

            summary = run_pilot(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                out_dir=out_dir,
                model_version="fake-gemma-26b-gguf",
                before_classifier=lambda _v: (roles[0], 0.65),
                after_section_classifier=_fake_modernbert_section,
                after_classifier_kind="modernbert-hf",
                after_classifier_meta={
                    "device": "cuda",
                    "precision": "bf16",
                    "model_version": "hf:strict_5pct:d191=1:fake",
                    "role_accept_tau": 0.90,
                },
                before_model_label="r313-mlp-candidate.onnx",
                after_model_label="hf-rhetorical-moves-v1",
                retrain_id="r313-onnx-mlp-to-modernbert-hf-drift-pilot",
                slow_complete_fn=_fake_slow_complete,
                n_sections=6,
                max_sentences_per_section=8,
                held_out_fraction=0.5,
                split_seed=0,
                sample_seed=313,
            )

            self.assertEqual(summary["reference_provenance"], "llm_built")
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertTrue(summary["adopted"])
            self.assertGreater(summary["after_macro_f1"], summary["before_macro_f1"])
            self.assertTrue(summary["i4_fields_valid"])
            self.assertTrue(summary["i6_default_move_flag_off"])
            self.assertFalse(default_flags()["move"].enabled)
            self.assertTrue(summary["i8_d197_clean"])

            drift_move = summary["drift_report"]["kinds"]["move"]
            self.assertEqual(drift_move["before_rate"], summary["before_disagreement_rate"])
            self.assertEqual(drift_move["after_rate"], summary["after_disagreement_rate"])
            self.assertAlmostEqual(
                drift_move["delta"],
                summary["after_disagreement_rate"] - summary["before_disagreement_rate"],
                places=9,
            )

            after_meta = summary["after_fast_layer"]
            self.assertEqual(after_meta["classifier_kind"], "modernbert-hf")
            self.assertEqual(after_meta["peak_vram_mb"], 1024.5)
            self.assertEqual(after_meta["section_latency_ms"]["calls"], 6)
            self.assertEqual(after_meta["full_coverage"]["evaluated_count"], summary["sentences_evaluated"])
            tau_stats = after_meta["tau_5pct_abstained"]
            self.assertGreater(tau_stats["accepted_count"], 0)
            self.assertGreater(tau_stats["abstained_count"], 0)
            self.assertEqual(
                tau_stats["accepted_count"] + tau_stats["abstained_count"],
                summary["sentences_evaluated"],
            )

            summary_path = out_dir / "summary.json"
            self.assertEqual(stat.S_IMODE(os.stat(summary_path).st_mode), 0o600)
            raw_json = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("SYNTH_UNIQUE_TEXT_", raw_json)
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, raw_json.lower())

    def test_cli_backward_compatible_and_two_phase_flags(self) -> None:
        parser = build_arg_parser()
        # Legacy default flags
        a1 = parser.parse_args(["--model", "gemma-26b-gguf"])
        self.assertEqual(a1.after_classifier, "onnx")
        self.assertEqual(a1.n_sections, 12)
        self.assertEqual(a1.max_sentences, 8)
        self.assertEqual(a1.hf_model_dir, DEFAULT_HF_MODEL_DIR)
        self.assertEqual(a1.device, "cuda")

        # Step A flags
        a2 = parser.parse_args(
            [
                "--model",
                "gemma-26b-gguf",
                "--n-sections",
                "20",
                "--max-sentences-per-section",
                "8",
                "--collect-slow-only",
                "--save-slow-verdicts",
                "/work/embed-write/output/ds04-drift-pilot-r313/modernbert-vs-onnx/slow_verdicts.json",
                "--out-dir",
                "/work/embed-write/output/ds04-drift-pilot-r313/modernbert-vs-onnx",
            ]
        )
        self.assertTrue(a2.collect_slow_only)
        self.assertEqual(a2.n_sections, 20)
        self.assertEqual(a2.max_sentences, 8)

        # Step B flags
        a3 = parser.parse_args(
            [
                "--n-sections",
                "20",
                "--max-sentences-per-section",
                "8",
                "--before-onnx",
                "/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx",
                "--after-classifier",
                "modernbert-hf",
                "--hf-model-dir",
                "/work/embed-write/output/hf-rhetorical-moves-v1",
                "--device",
                "cuda",
                "--slow-verdicts-json",
                "/work/embed-write/output/ds04-drift-pilot-r313/modernbert-vs-onnx/slow_verdicts.json",
                "--out-dir",
                "/work/embed-write/output/ds04-drift-pilot-r313/modernbert-vs-onnx",
            ]
        )
        self.assertEqual(a3.after_classifier, "modernbert-hf")
        self.assertEqual(a3.device, "cuda")
        self.assertIsNone(a3.model)


if __name__ == "__main__":
    unittest.main()
