"""Offline unit & premise tests for OOD-02 (D-117 Track 1 Blinded Cloud DeepSeek 3rd-Judge Tie-Breaker).

100% offline: zero real DeepSeek API calls, zero reads of private corpus under input/ or output/moves/,
loopback HTTP mock server only for adjudicate tests.
"""
from __future__ import annotations

import http.server
import hashlib
import json
import math
import os
import socketserver
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from experiments import d117_ood02_deepseek_tiebreaker as mod


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_ood_dir(root: Path, *, n_docs: int = 4, sents_per_doc: int = 20) -> Path:
    """Create a minimal synthetic public OOD-01 directory with valid manifest, sections, labels, table_compat, npz."""
    ood_dir = root / "public-ood-eval"
    raw_dir = ood_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    roles = list(mod.ROLE_CLASSES[:8])
    marks = list(mod.D112_V3_MARKS)
    domains = ["arxiv_cs", "arxiv_physics", "gutenberg_essays_humanities", "gutenberg_social_treatises"]
    supers = ["stem_arxiv", "stem_arxiv", "gutenberg_prose", "gutenberg_prose"]
    licenses = ["CC BY 4.0", "CC BY-SA 4.0", "Public Domain (Project Gutenberg)", "CC-BY-4.0"]

    sections_rows = []
    table_rows = []
    docs_meta = []

    for d_idx in range(n_docs):
        doc_id = f"pub_doc_{d_idx:02d}"
        domain = domains[d_idx % len(domains)]
        super_dom = supers[d_idx % len(supers)]
        raw_path = raw_dir / f"{doc_id}.txt"
        raw_text = f"Public synthetic document {d_idx} for offline testing.\n"
        raw_path.write_text(raw_text, encoding="utf-8")

        sents = []
        for s_idx in range(sents_per_doc):
            if s_idx % 5 == 0:
                text = f"The estimator must satisfy condition {s_idx} in document {d_idx}."
            elif s_idx % 5 == 1:
                text = f"Results clearly confirm the synthetic pattern {s_idx} in document {d_idx}."
            elif s_idx % 5 == 2:
                text = f"Theorem {s_idx} proves convergence on synthetic domain {d_idx}."
            elif s_idx % 5 == 3:
                text = f"Our approach is limited to synthetic regime {s_idx} in document {d_idx}."
            else:
                text = f"Measurement {s_idx} dropped by 15 percent in document {d_idx}."
            sents.append(text)

            # Construct diverse agreed + disagreed roles and marks
            r_a = roles[(d_idx + s_idx) % len(roles)]
            if s_idx % 3 == 0:
                r_b = roles[(d_idx + s_idx + 1) % len(roles)]
            else:
                r_b = r_a
            # Force some top-3 confusion pairs
            if s_idx == 1:
                r_a, r_b = "provide_background_or_context", "describe_method_or_procedure"
            elif s_idx == 2:
                r_a, r_b = "provide_background_or_context", "report_finding_or_observation"
            elif s_idx == 3:
                r_a, r_b = "explain_mechanism_or_cause", "report_finding_or_observation"
            elif s_idx == 4:
                r_a, r_b = "state_limitation_or_caveat", "state_limitation_or_caveat"

            marks_obj = {}
            agreed_marks = {}
            for m in marks:
                ma, mb = "no", "no"
                if m == "scope_or_limitation":
                    if s_idx == 3:
                        ma, mb = "yes", "no"  # Gemma-only
                    elif s_idx == 5:
                        ma, mb = "no", "yes"  # Qwen-only
                    elif s_idx == 6:
                        ma, mb = "yes", "yes"  # both_yes
                elif m == "boosted":
                    if s_idx == 0:
                        ma, mb = "yes", "no"  # Gemma-only
                    elif s_idx == 7:
                        ma, mb = "no", "yes"  # Qwen-only
                    elif s_idx == 1:
                        ma, mb = "yes", "yes"  # both_yes
                elif m == "evaluative":
                    if s_idx in (8, 9, 10):
                        ma, mb = "yes", "yes"
                marks_obj[m] = {"A": ma, "B": mb}
                agreed_marks[m] = ma if ma == mb else None

            table_rows.append({
                "doc": doc_id,
                "domain": domain,
                "super_domain": super_dom,
                "section": "sec-1",
                "index": s_idx,
                "role": {"A": r_a, "B": r_b},
                "agreed_role": r_a if r_a == r_b else None,
                "marks": marks_obj,
                "agreed_marks": agreed_marks,
                "teacher_complete": True,
            })

        sections_rows.append({
            "doc": doc_id,
            "section": "sec-1",
            "heading": f"Section 1 of {doc_id}",
            "paragraphs": [{"paragraph": 0, "text": " ".join(sents), "frame": sents}],
        })
        docs_meta.append({
            "doc_id": doc_id,
            "domain": domain,
            "super_domain": super_dom,
            "source": "arxiv" if super_dom == "stem_arxiv" else "gutenberg",
            "source_id": f"2612.0000{d_idx}v1" if super_dom == "stem_arxiv" else f"pg{1000 + d_idx}",
            "url": f"https://example.org/{doc_id}",
            "license": licenses[d_idx % len(licenses)],
            "raw_path": f"raw/{doc_id}.txt",
            "raw_sha256": _sha256_file(raw_path),
            "n_sections": 1,
            "n_sentences": sents_per_doc,
        })

    sections_path = ood_dir / "sections.jsonl"
    sections_path.write_text("\n".join(json.dumps(r) for r in sections_rows) + "\n", encoding="utf-8")

    table_path = ood_dir / "table_compat.jsonl"
    table_path.write_text("\n".join(json.dumps(r) for r in table_rows) + "\n", encoding="utf-8")

    # Minimal dummy labels_A.jsonl, labels_B.jsonl, results.json for raw-byte pinning
    (ood_dir / "labels_A.jsonl").write_text('{"status":"ok"}\n', encoding="utf-8")
    (ood_dir / "labels_B.jsonl").write_text('{"status":"ok"}\n', encoding="utf-8")
    (ood_dir / "results.json").write_text('{"row":"OOD-01"}\n', encoding="utf-8")

    # Synthetic mv84_predictions.npz aligned 1:1 with table_rows
    n_eval = len(table_rows)
    rng = np.random.default_rng(42)
    role_probs = rng.dirichlet(np.ones(len(mod.ROLE_CLASSES)), size=(5, 3, n_eval)).astype(np.float32)
    np.savez(ood_dir / "mv84_predictions.npz", **{"shared__role": role_probs})

    manifest = {
        "row": "OOD-01",
        "n_documents": n_docs,
        "sections_sha256": _sha256_file(sections_path),
        "documents": docs_meta,
    }
    (ood_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return ood_dir


class TestI9PublicProvenanceGuard(unittest.TestCase):
    """Required mechanical test #1: Invariant I9 & Public-Provenance Guard."""

    def test_i9_public_provenance_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ood_dir = _make_synthetic_ood_dir(root)

            # Valid public OOD dir passes
            info = mod.verify_public_provenance(ood_dir)
            self.assertEqual(info["n_documents"], 4)
            self.assertEqual(info["i9_violations"], 0)

            # Forbidden private roots fail closed (even via symlink or nested path)
            fake_input = root / "private_input"
            fake_moves = root / "private_moves"
            fake_input.mkdir()
            fake_moves.mkdir()
            with self.assertRaises(ValueError):
                mod.verify_public_provenance(
                    fake_input,
                    forbidden_roots=(fake_input, fake_moves),
                )
            symlink_to_private = root / "innocent_link"
            symlink_to_private.symlink_to(fake_moves)
            with self.assertRaises(ValueError):
                mod.verify_public_provenance(
                    symlink_to_private,
                    forbidden_roots=(fake_input, fake_moves),
                )

            # Unapproved license fails closed
            manifest_path = ood_dir / "manifest.json"
            orig_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            bad_lic = json.loads(json.dumps(orig_manifest))
            bad_lic["documents"][0]["license"] = "All Rights Reserved"
            manifest_path.write_text(json.dumps(bad_lic), encoding="utf-8")
            with self.assertRaises(ValueError):
                mod.verify_public_provenance(ood_dir)

            # Missing URL fails closed
            bad_url = json.loads(json.dumps(orig_manifest))
            bad_url["documents"][0]["url"] = ""
            manifest_path.write_text(json.dumps(bad_url), encoding="utf-8")
            with self.assertRaises(ValueError):
                mod.verify_public_provenance(ood_dir)

            # Tampered raw file SHA-256 fails closed
            manifest_path.write_text(json.dumps(orig_manifest), encoding="utf-8")
            (ood_dir / "raw" / "pub_doc_00.txt").write_text("tampered", encoding="utf-8")
            with self.assertRaises(ValueError):
                mod.verify_public_provenance(ood_dir)

    def test_zero_overlap_helper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ood1 = _make_synthetic_ood_dir(root / "a", n_docs=2, sents_per_doc=15)
            ood2 = _make_synthetic_ood_dir(root / "b", n_docs=2, sents_per_doc=15)
            # Identical doc_ids / urls / sha256 / 13-grams must fail
            with self.assertRaises(ValueError):
                mod.verify_zero_overlap_against_ood01(
                    ood2 / "manifest.json",
                    ood2 / "sections.jsonl",
                    ood1 / "manifest.json",
                    ood1 / "sections.jsonl",
                )


class TestStrictTeacherBlinding(unittest.TestCase):
    """Required mechanical test #2: Strict Teacher-Blinding & Anti-Leakage Check."""

    def test_strict_teacher_blinding(self):
        clean_payload = {
            "doc_domain": "stem_arxiv",
            "section_context": "[s0] Plain public sentence one. [s1] Plain public sentence two.",
            "targets": [
                {"sent_id": "s0", "text": "Plain public sentence one."},
                {"sent_id": "s1", "text": "Plain public sentence two."},
            ],
        }
        # Clean payload passes for both verbatim system prompts
        js_role = mod.assert_strict_blinding(mod.ROLE_SYSTEM_PROMPT, clean_payload)
        js_mark = mod.assert_strict_blinding(mod.MARK_SYSTEM_PROMPT, clean_payload)
        self.assertIn("Plain public sentence one.", js_role)
        self.assertIn("Plain public sentence two.", js_mark)

        # Teacher label key in target dict must fail closed
        leaked_key_payload = json.loads(json.dumps(clean_payload))
        leaked_key_payload["targets"][0]["role_A"] = "report_finding_or_observation"
        with self.assertRaises(ValueError):
            mod.assert_strict_blinding(mod.ROLE_SYSTEM_PROMPT, leaked_key_payload)

        # Forbidden tokens in prompt or payload must fail closed
        for bad_token in [
            "gemma",
            "Gemma-26b",
            "qwen",
            "Qwen3.8",
            "Reader_A",
            "reader_b",
            "labels_A",
            "labels_b",
            "teacher_a",
            "teacher_B",
            "c0.gemma-26b",
            "c2.qwen3.8-27b-hq",
        ]:
            bad_payload = json.loads(json.dumps(clean_payload))
            bad_payload["section_context"] = f"[s0] Model {bad_token} said hello."
            with self.assertRaises(ValueError, msg=f"Failed to reject {bad_token}"):
                mod.assert_strict_blinding(mod.ROLE_SYSTEM_PROMPT, bad_payload)

        # Deterministic batch shuffling interleaves agreed-control and disagreement targets
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ood_dir = _make_synthetic_ood_dir(root, n_docs=4, sents_per_doc=20)
            out_dir = root / "out"
            rec_path = root / "record.json"
            mod.freeze(ood_dir=ood_dir, out_dir=out_dir, record_path=rec_path)
            b1 = mod.build_batches(ood_dir=ood_dir, out_dir=out_dir, record_path=rec_path)
            b2 = mod.build_batches(ood_dir=ood_dir, out_dir=out_dir, record_path=rec_path)
            self.assertEqual(b1["batches_manifest_sha256"], b2["batches_manifest_sha256"])
            manifest = json.loads((out_dir / "batches_manifest.json").read_text(encoding="utf-8"))
            self.assertGreater(len(manifest["role_batches"]), 0)
            self.assertGreater(len(manifest["mark_batches"]), 0)
            # Check every batch obeys max targets <= 8 and strict blinding
            for batch in manifest["role_batches"]:
                self.assertLessEqual(len(batch["payload"]["targets"]), mod.MAX_TARGETS_PER_REQUEST)
                mod.assert_strict_blinding(mod.ROLE_SYSTEM_PROMPT, batch["payload"])
            for batch in manifest["mark_batches"]:
                self.assertLessEqual(len(batch["payload"]["targets"]), mod.MAX_TARGETS_PER_REQUEST)
                mod.assert_strict_blinding(mod.MARK_SYSTEM_PROMPT, batch["payload"])
            # Check interleaving: at least one role batch contains both disagreement and agreed_control
            has_mixed = any(
                len({m["stratum"] for m in b["meta"]}) >= 2
                for b in manifest["role_batches"]
            )
            self.assertTrue(has_mixed, "Role batches should interleave disagreements and agreed controls")


class TestRuleConsistencyParser(unittest.TestCase):
    """Required mechanical test #3: JSON Schema & Rule-Consistency Parser (F1)."""

    def test_rule_consistency_parser(self):
        # Valid role response -> ok
        valid_role = json.dumps({
            "decisions": [
                {
                    "sent_id": "s0",
                    "boundary_rule_applied": "own_present_method",
                    "primary_role": "describe_method_or_procedure",
                    "secondary_plausible_role": None,
                    "ambiguous_boundary": False,
                },
                {
                    "sent_id": "s1",
                    "boundary_rule_applied": "input_output_finding",
                    "primary_role": "report_finding_or_observation",
                    "secondary_plausible_role": "explain_mechanism_or_cause",
                    "ambiguous_boundary": True,
                },
            ]
        })
        res = mod.parse_role_response(valid_role, ["s0", "s1"])
        self.assertEqual(res["status"], "ok")
        self.assertEqual(len(res["decisions"]), 2)

        # Missing sent_id -> partial (NEVER silently ok!)
        partial_role = json.dumps({
            "decisions": [
                {
                    "sent_id": "s0",
                    "boundary_rule_applied": "own_present_method",
                    "primary_role": "describe_method_or_procedure",
                    "secondary_plausible_role": None,
                    "ambiguous_boundary": False,
                }
            ]
        })
        res_p = mod.parse_role_response(partial_role, ["s0", "s1"])
        self.assertEqual(res_p["status"], "partial")
        self.assertEqual(res_p["missing_sent_ids"], ["s1"])

        # Valid mark response -> ok
        valid_mark = json.dumps({
            "decisions": [
                {
                    "sent_id": "s0",
                    "epistemic_certainty": "yes",
                    "ec_rule": "explicit_epistemic_booster",
                    "flags_limitation": "no",
                    "scope_bounded": "no",
                    "lim_rule": "none",
                },
                {
                    "sent_id": "s1",
                    "epistemic_certainty": "no",
                    "ec_rule": "deontic_or_constraint_must",
                    "flags_limitation": "yes",
                    "scope_bounded": "no",
                    "lim_rule": "own_defect_or_breakdown",
                },
            ]
        })
        res_m = mod.parse_mark_response(valid_mark, ["s0", "s1"])
        self.assertEqual(res_m["status"], "ok")

        # Contradictory epistemic_certainty == "yes" with non-booster ec_rule -> rejected!
        bad_ec = json.dumps({
            "decisions": [
                {
                    "sent_id": "s0",
                    "epistemic_certainty": "yes",
                    "ec_rule": "evaluative_merit_or_importance",
                    "flags_limitation": "no",
                    "scope_bounded": "no",
                    "lim_rule": "none",
                }
            ]
        })
        res_bad_ec = mod.parse_mark_response(bad_ec, ["s0"])
        self.assertEqual(res_bad_ec["status"], "error")
        self.assertTrue(any("ec_rule" in e for e in res_bad_ec["errors"]))

        # Contradictory epistemic_certainty == "no" with explicit_epistemic_booster -> rejected!
        bad_ec2 = json.dumps({
            "decisions": [
                {
                    "sent_id": "s0",
                    "epistemic_certainty": "no",
                    "ec_rule": "explicit_epistemic_booster",
                    "flags_limitation": "no",
                    "scope_bounded": "no",
                    "lim_rule": "none",
                }
            ]
        })
        res_bad_ec2 = mod.parse_mark_response(bad_ec2, ["s0"])
        self.assertEqual(res_bad_ec2["status"], "error")

        # Contradictory flags_limitation/scope_bounded vs lim_rule -> rejected!
        bad_lim = json.dumps({
            "decisions": [
                {
                    "sent_id": "s0",
                    "epistemic_certainty": "no",
                    "ec_rule": "plain_declarative_or_routine_proof",
                    "flags_limitation": "yes",
                    "scope_bounded": "no",
                    "lim_rule": "none",
                }
            ]
        })
        res_bad_lim = mod.parse_mark_response(bad_lim, ["s0"])
        self.assertEqual(res_bad_lim["status"], "error")
        self.assertTrue(any("lim_rule" in e for e in res_bad_lim["errors"]))


class TestD094BudgetCircuitBreaker(unittest.TestCase):
    """Required mechanical test #4: D-094 Spend-Cap Circuit Breaker & Token Accounting."""

    def test_d094_budget_circuit_breaker(self):
        tracker = mod.BudgetTracker(
            model="deepseek-v4-pro",
            frozen_estimate_usd=0.01,
            run_cap_usd=0.015,
            prior_project_spend_usd=1.54,
            cumulative_ceiling_usd=48.00,
        )
        # Normal small request allowed
        wc = tracker.estimate_worst_case_request_usd("sys", '{"targets":[]}', max_output_tokens=100)
        tracker.check_before_request(wc)

        # Fallback 0.60 tokens/byte when usage is missing
        cost = tracker.record_attempt(usage=None, request_bytes=1000, response_bytes=500)
        self.assertEqual(tracker.requests_sent, 1)
        self.assertEqual(tracker.fallback_estimated_requests, 1)
        self.assertEqual(tracker.prompt_tokens, 600)
        self.assertEqual(tracker.completion_tokens, 300)
        self.assertGreater(cost, 0.0)

        # Exceeding run_cap_usd halts cleanly before sending
        with self.assertRaises(mod.BudgetCapExceeded) as ctx:
            tracker.check_before_request(0.02)
        self.assertEqual(ctx.exception.reason, "run_cap_usd")

        # Exceeding cumulative $48.00 ceiling halts cleanly even if run_cap_usd is larger
        tracker2 = mod.BudgetTracker(
            model="deepseek-v4-pro",
            frozen_estimate_usd=5.0,
            run_cap_usd=7.5,
            prior_project_spend_usd=47.50,
            cumulative_ceiling_usd=48.00,
        )
        with self.assertRaises(mod.BudgetCapExceeded) as ctx2:
            tracker2.check_before_request(0.60)
        self.assertEqual(ctx2.exception.reason, "cumulative_ceiling_usd")


class TestStep1BlindnessAndVerifyFreeze(unittest.TestCase):
    """Required mechanical test #5: Step-1 Blindness, Single-File Freeze, and verify-freeze Refusals."""

    def test_step1_blindness_and_verify_freeze_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ood_dir = _make_synthetic_ood_dir(root)
            out_dir = root / "public-ood-tiebreaker"
            rec_path = root / "prereg.json"

            # Put non-JSON garbage inside table_compat.jsonl and labels_A.jsonl:
            # freeze MUST ONLY hash raw bytes and NEVER parse them!
            (ood_dir / "table_compat.jsonl").write_text("NOT_JSON_NEVER_PARSE_IN_FREEZE\n", encoding="utf-8")
            (ood_dir / "labels_A.jsonl").write_text("NOT_JSON_NEVER_PARSE_IN_FREEZE\n", encoding="utf-8")

            res = mod.freeze(ood_dir=ood_dir, out_dir=out_dir, record_path=rec_path)
            self.assertTrue(res["ok"])
            self.assertEqual(res["requests_sent"], 0)
            self.assertEqual(res["actual_spend_usd"], 0.0)

            # Strictly 1 file in out_dir: freeze.json
            files_in_out = sorted(p.name for p in out_dir.iterdir())
            self.assertEqual(files_in_out, ["freeze.json"])

            # verify-freeze passes
            vf = mod.verify_freeze(ood_dir=ood_dir, out_dir=out_dir, record_path=rec_path)
            self.assertTrue(vf["ok"])

            # Tampering with any pinned OOD-01 file refuses fail-closed
            (ood_dir / "results.json").write_text('{"tampered": true}\n', encoding="utf-8")
            with self.assertRaises(SystemExit):
                mod.verify_freeze(ood_dir=ood_dir, out_dir=out_dir, record_path=rec_path)


class TestLoopbackAdjudicateAndEvaluate(unittest.TestCase):
    """Loopback HTTP server adjudicate (smoke, resume, partial accounting, no-key-leak) + evaluate & verdicts."""

    def test_loopback_adjudicate_smoke_resume_and_no_key_leak(self):
        secret_key = "sk-test-secret-do-not-leak-99999"
        calls = {"count": 0, "fail_once_done": False}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                calls["count"] += 1
                sys_msg = body["messages"][0]["content"]
                user_payload = json.loads(body["messages"][1]["content"])
                targets = user_payload["targets"]
                is_role = "primary_role" in sys_msg

                # Simulate 1 partial chunk on the first non-smoke role batch to verify retry + F1 accounting
                if is_role and not targets[0]["sent_id"].startswith("smoke_") and not calls["fail_once_done"]:
                    calls["fail_once_done"] = True
                    decisions = [{
                        "sent_id": targets[0]["sent_id"],
                        "boundary_rule_applied": "own_present_method",
                        "primary_role": "describe_method_or_procedure",
                        "secondary_plausible_role": None,
                        "ambiguous_boundary": False,
                    }]
                elif is_role:
                    decisions = []
                    for t in targets:
                        sid = t["sent_id"]
                        # Match smoke expectations if smoke
                        expected = mod.SYNTHETIC_ROLE_EXPECTED.get(sid)
                        role = expected if expected else "describe_method_or_procedure"
                        rule = "limitation_priority" if role == "state_limitation_or_caveat" else "own_present_method"
                        decisions.append({
                            "sent_id": sid,
                            "boundary_rule_applied": rule,
                            "primary_role": role,
                            "secondary_plausible_role": None,
                            "ambiguous_boundary": False,
                        })
                else:
                    decisions = []
                    for t in targets:
                        sid = t["sent_id"]
                        ec = mod.SYNTHETIC_MARK_EXPECTED.get(sid, "no")
                        ec_rule = "explicit_epistemic_booster" if ec == "yes" else "plain_declarative_or_routine_proof"
                        decisions.append({
                            "sent_id": sid,
                            "epistemic_certainty": ec,
                            "ec_rule": ec_rule,
                            "flags_limitation": "no",
                            "scope_bounded": "no",
                            "lim_rule": "none",
                        })

                resp = {
                    "choices": [{"message": {"content": json.dumps({"decisions": decisions})}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 80, "prompt_cache_hit_tokens": 50},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ood_dir = _make_synthetic_ood_dir(root, n_docs=4, sents_per_doc=12)
            out_dir = root / "out"
            rec_path = root / "prereg.json"
            mod.freeze(ood_dir=ood_dir, out_dir=out_dir, record_path=rec_path)
            mod.build_batches(ood_dir=ood_dir, out_dir=out_dir, record_path=rec_path)

            server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                api_url = f"http://127.0.0.1:{port}/v1/chat/completions"
                summary1 = mod.adjudicate(
                    ood_dir=ood_dir,
                    out_dir=out_dir,
                    record_path=rec_path,
                    api_url=api_url,
                    api_key=secret_key,
                )
                self.assertTrue(summary1["smoke_passed"])
                self.assertGreater(summary1["requests_sent"], 0)
                self.assertGreater(summary1["actual_spend_usd"], 0.0)
                first_call_count = calls["count"]

                # Resuming sends zero new batch requests (smoke already passed & all batches ok)
                summary2 = mod.adjudicate(
                    ood_dir=ood_dir,
                    out_dir=out_dir,
                    record_path=rec_path,
                    api_url=api_url,
                    api_key=secret_key,
                )
                self.assertEqual(calls["count"], first_call_count)
                self.assertEqual(summary2["requests_sent_this_invocation"], 0)

                # Verify secret key NEVER appears in any file written to out_dir
                for p in out_dir.rglob("*"):
                    if p.is_file():
                        self.assertNotIn(secret_key, p.read_text(encoding="utf-8", errors="ignore"))

                # End-to-end offline evaluate() runs cleanly on synthetic outputs
                ev = mod.evaluate(
                    ood_dir=ood_dir,
                    out_dir=out_dir,
                    record_path=rec_path,
                    boot_draws=50,
                )
                self.assertIn("verdicts", ev)
                self.assertEqual(
                    set(ev["verdicts"].keys()),
                    {
                        "run_integrity_verdict",
                        "scope_or_limitation_disposition_verdict",
                        "epistemic_certainty_calibration_verdict",
                        "role_tiebreaker_diagnosis_verdict",
                    },
                )
                self.assertIn("confusion_matrices", ev)
                self.assertIn("super_domain_breakdown", ev)
                self.assertIn("mv84_consensus_role_kappa", ev)
            finally:
                server.shutdown()
                server.server_close()

    def test_evaluate_verdicts_all_branches_and_nan_bool_safety(self):
        base = {
            "adjudication_coverage": 0.99,
            "relabel_role_exact": 0.92,
            "relabel_mark_exact": 0.97,
            "actual_spend_usd": 1.80,
            "run_cap_usd": 3.00,
            "i9_violations": 0,
            # scope_or_limitation
            "kappa_ipw_ds_or_gemma": 0.45,
            "kappa_ipw_ds_or_qwen": 0.48,
            "p_ds_or_yes_given_gemma_only": 0.30,
            "p_ds_or_no_given_gemma_only": 0.70,
            "relabel_kappa_ds_flags_limitation": 0.70,
            "p_ds_flags_lim_yes_given_role_lim_and_both_no": 0.20,
            "p_non_lim_role_given_ds_or_yes": 0.25,
            "p_non_lim_role_given_ds_flags_lim_yes": 0.25,
            # epistemic_certainty
            "relabel_kappa_ds_epistemic_certainty": 0.85,
            "p_ds_ec_no_given_gemma_only_boosted": 0.65,
            "p_ds_ec_no_given_hard_neg_128": 0.95,
            # role tie-breaker
            "control_role_kappa": 0.86,
            "control_roles_1_4_kappa": 0.88,
            "top3_qwen_win_rate": 0.72,
            "three_way_split_rate": 0.14,
        }

        # 1. Primary expected branch
        v = mod.evaluate_verdicts(base)
        self.assertEqual(v["run_integrity_verdict"], "valid_run")
        self.assertEqual(v["scope_or_limitation_disposition_verdict"], "drop_mark_keep_role_and_slow_layer")
        self.assertEqual(v["epistemic_certainty_calibration_verdict"], "ready_for_track2_topup")
        self.assertEqual(v["role_tiebreaker_diagnosis_verdict"], "confirms_gemma_bg_and_explain_overreach")

        # 2. Option (iii) keep_scope_or_limitation
        m_keep = dict(base, kappa_ipw_ds_or_gemma=0.68, p_ds_or_yes_given_gemma_only=0.60, p_non_lim_role_given_ds_or_yes=0.40)
        self.assertEqual(
            mod.evaluate_verdicts(m_keep)["scope_or_limitation_disposition_verdict"],
            "keep_scope_or_limitation",
        )

        # 3. Option (ii) replace_with_atomic_flags_limitation
        m_rep = dict(
            base,
            p_ds_or_no_given_gemma_only=0.55,
            relabel_kappa_ds_flags_limitation=0.88,
            p_ds_flags_lim_yes_given_role_lim_and_both_no=0.45,
            p_non_lim_role_given_ds_flags_lim_yes=0.40,
        )
        self.assertEqual(
            mod.evaluate_verdicts(m_rep)["scope_or_limitation_disposition_verdict"],
            "replace_with_atomic_flags_limitation",
        )

        # 4. epistemic_certainty needs_threshold_tightening
        m_ec_fail = dict(base, p_ds_ec_no_given_hard_neg_128=0.89)
        self.assertEqual(
            mod.evaluate_verdicts(m_ec_fail)["epistemic_certainty_calibration_verdict"],
            "needs_threshold_tightening",
        )

        # 5. role symmetric_or_three_way_ambiguity
        m_sym = dict(base, top3_qwen_win_rate=0.52)
        self.assertEqual(
            mod.evaluate_verdicts(m_sym)["role_tiebreaker_diagnosis_verdict"],
            "symmetric_or_three_way_ambiguity",
        )
        m_split = dict(base, three_way_split_rate=0.28)
        self.assertEqual(
            mod.evaluate_verdicts(m_split)["role_tiebreaker_diagnosis_verdict"],
            "symmetric_or_three_way_ambiguity",
        )

        # 6. role destabilizes_core_roles_abort
        m_abort = dict(base, control_role_kappa=0.75)
        self.assertEqual(
            mod.evaluate_verdicts(m_abort)["role_tiebreaker_diagnosis_verdict"],
            "destabilizes_core_roles_abort",
        )
        m_abort_14 = dict(base, control_roles_1_4_kappa=0.79)
        self.assertEqual(
            mod.evaluate_verdicts(m_abort_14)["role_tiebreaker_diagnosis_verdict"],
            "destabilizes_core_roles_abort",
        )

        # 7. invalid_run gates all 3 substantive verdicts
        m_inv = dict(base, adjudication_coverage=0.95)
        v_inv = mod.evaluate_verdicts(m_inv)
        self.assertEqual(v_inv["run_integrity_verdict"], "invalid_run")
        self.assertEqual(v_inv["scope_or_limitation_disposition_verdict"], "blocked_by_invalid_run")
        self.assertEqual(v_inv["epistemic_certainty_calibration_verdict"], "blocked_by_invalid_run")
        self.assertEqual(v_inv["role_tiebreaker_diagnosis_verdict"], "blocked_by_invalid_run")

        # 8. None / NaN / inf / bool fail-closed safety
        for bad_val in (None, float("nan"), float("inf"), float("-inf"), True, False):
            m_bad_int = dict(base, adjudication_coverage=bad_val)
            v_bad = mod.evaluate_verdicts(m_bad_int)
            self.assertEqual(v_bad["run_integrity_verdict"], "invalid_run", msg=f"bad_val={bad_val!r}")
            self.assertEqual(v_bad["role_tiebreaker_diagnosis_verdict"], "blocked_by_invalid_run")

            m_bad_ec = dict(base, relabel_kappa_ds_epistemic_certainty=bad_val)
            self.assertEqual(
                mod.evaluate_verdicts(m_bad_ec)["epistemic_certainty_calibration_verdict"],
                "needs_threshold_tightening",
                msg=f"bad_val={bad_val!r}",
            )

            m_bad_role = dict(base, control_role_kappa=bad_val)
            self.assertEqual(
                mod.evaluate_verdicts(m_bad_role)["role_tiebreaker_diagnosis_verdict"],
                "destabilizes_core_roles_abort",
                msg=f"bad_val={bad_val!r}",
            )


if __name__ == "__main__":
    unittest.main()
