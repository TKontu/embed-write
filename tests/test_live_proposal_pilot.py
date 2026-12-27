"""Offline TDD unit tests for GE-03 / VF-01..VF-10 live proposal pilot.

Strictly offline (mocked HTTP / stub client, zero GPU or network required).
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from analysis.entailment import (
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
    EntailmentResult,
)
from analysis.live_register_style_pilot import (
    MODERNBERT_MARK_NAMES,
    MODERNBERT_ROLE_NAMES,
)
from generation.context import Passage, Section, build_context
from generation.exemplars import Exemplar, render_prompt
from generation.live_proposal_pilot import (
    DEFAULT_CALIBRATION_CUTOFFS,
    HashedVectorEmbedder,
    LlamaSwapProposalClient,
    PilotCase,
    _kept_indices,
    build_synthetic_pilot_cases,
    load_public_ood_pilot_cases,
    main,
    parse_run_record_passage,
    run_dedup_cutoff_calibration,
    run_full_panel_replay,
    run_live_proposal_pilot,
    validate_proposal_gateway_url,
)
from generation.run_record import GenerationRunRecord, SamplingParams, from_json, to_json
from service.vectors import Level, LevelVector, cosine
from service.verify_panel import AXIS_ORDER


class _FakeHTTPResponse:
    def __init__(self, payload: bytes):
        self._buf = io.BytesIO(payload)

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class _StubProposalClient:
    """Deterministic offline client producing distinct or duplicate rewrites."""

    def __init__(self, model: str = "stub-local-model", *, duplicate_third: bool = False):
        self._model = model
        self._duplicate_third = duplicate_third
        self.calls: list[tuple[str, SamplingParams]] = []
        self.call_latencies_ms: list[float] = []

    @property
    def model(self) -> str:
        return self._model

    def complete(self, prompt: str, sampling: SamplingParams) -> str:
        self.calls.append((prompt, sampling))
        self.call_latencies_ms.append(1.25)
        idx = (len(self.calls) - 1) % 3
        if self._duplicate_third and idx == 2:
            # Exact repeat of candidate 0 to test remove_near_duplicates.
            idx = 0
        variants = (
            "Measured thermal drift remained below 0.14 mV across 4 repeated cycles (Table 1).",
            "Across 4 heating cycles, zero-load voltage drift stayed under 0.14 mV in Table 1.",
            "Thermal equilibration held baseline voltage offset below 0.14 mV over 4 cycles.",
        )
        return variants[idx]


class TestLoopbackUrlGuard(unittest.TestCase):
    def test_accepts_loopback_hosts(self) -> None:
        self.assertEqual(
            validate_proposal_gateway_url("http://127.0.0.1:9292/v1"),
            "http://127.0.0.1:9292/v1",
        )
        self.assertEqual(
            validate_proposal_gateway_url("http://localhost:9292/v1/"),
            "http://127.0.0.1:9292/v1",
        )
        self.assertEqual(
            validate_proposal_gateway_url("http://[::1]:9292/v1"),
            "http://[::1]:9292/v1",
        )

    def test_rejects_remote_and_non_loopback_by_default(self) -> None:
        for bad_url in (
            "https://api.openai.com/v1",
            "http://example.com:9292/v1",
            "http://8.8.8.8:9292/v1",
            "http://192.168.0.94:9292/v1",
            "http://[::ffff:127.0.0.1]:9292/v1",
            "ftp://127.0.0.1:9292/v1",
            "http://user:pass@127.0.0.1:9292/v1",
            "http://127.0.0.1:9292/v1?foo=bar",
        ):
            with self.subTest(url=bad_url):
                with self.assertRaises(ValueError):
                    LlamaSwapProposalClient(bad_url, "gemma-26b-gguf")

    def test_allow_lan_permits_rfc1918_but_still_refuses_remote(self) -> None:
        client = LlamaSwapProposalClient(
            "http://192.168.0.94:9292/v1",
            "gemma-26b-gguf",
            allow_lan=True,
        )
        self.assertEqual(client.model, "gemma-26b-gguf")
        for remote_url in (
            "https://api.openai.com/v1",
            "http://8.8.8.8:9292/v1",
            "http://[::ffff:127.0.0.1]:9292/v1",
        ):
            with self.subTest(url=remote_url):
                with self.assertRaises(ValueError):
                    LlamaSwapProposalClient(remote_url, "gemma-26b-gguf", allow_lan=True)

    def test_client_complete_with_mock_transport_strips_think_tags(self) -> None:
        captured: list[dict] = []

        def fake_transport(req):
            captured.append(json.loads(req.data.decode("utf-8")))
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": "<thought>internal plan</thought>Rewritten passage with 0.14 mV."
                            }
                        }
                    ]
                }
            ).encode("utf-8")
            return _FakeHTTPResponse(body)

        client = LlamaSwapProposalClient(
            "http://127.0.0.1:9292/v1",
            "gemma-26b-gguf",
            transport=fake_transport,
            api_key="",
        )
        sampling = SamplingParams(seed=42, temperature=0.3, top_p=0.9, max_tokens=128)
        out = client.complete("Rewrite this passage.", sampling)
        self.assertEqual(out, "Rewritten passage with 0.14 mV.")
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["model"], "gemma-26b-gguf")
        self.assertEqual(captured[0]["seed"], 42)
        self.assertFalse(captured[0]["stream"])
        self.assertEqual(len(client.call_latencies_ms), 1)


class TestHashedVectorEmbedder(unittest.TestCase):
    def test_deterministic_and_level_safe(self) -> None:
        embedder = HashedVectorEmbedder(dim=64, level=Level.BLOCK)
        vecs = embedder(
            [
                "Thermal drift remained below 0.14 mV across four heating cycles.",
                "Thermal drift remained below 0.14 mV across four heating cycles.",
                "Quantum entanglement enables secure key distribution over optical fiber.",
            ]
        )
        self.assertEqual(len(vecs), 3)
        self.assertTrue(all(isinstance(v, LevelVector) and v.level is Level.BLOCK for v in vecs))
        self.assertAlmostEqual(cosine(vecs[0], vecs[1]), 1.0, places=6)
        self.assertLess(cosine(vecs[0], vecs[2]), 0.85)


class TestPilotPipelineAndInvariants(unittest.TestCase):
    def test_same_document_exemplar_exclusion_zero_leaks(self) -> None:
        cases, exemplars = build_synthetic_pilot_cases()
        # Verify same-document exemplars ARE present in the candidate pool before filtering.
        case0 = cases[0]
        same_doc_in_pool = [
            ex for ex in exemplars
            if ex.document_id == case0.document_id
            and ex.section_type == case0.section_type
            and ex.move == case0.move
        ]
        self.assertGreater(len(same_doc_in_pool), 0)

        client = _StubProposalClient()
        result = run_live_proposal_pilot(
            cases=cases[:3],
            exemplars=exemplars,
            client=client,
            base_sampling=SamplingParams(seed=10, temperature=0.3, top_p=0.9, max_tokens=128),
            n=3,
            embed=HashedVectorEmbedder(dim=64, level=Level.BLOCK),
            cutoff=0.95,
            exemplar_limit=2,
        )
        summary = result["summary"]
        self.assertEqual(summary["same_document_exemplar_leaks"], 0)
        self.assertEqual(summary["requests_succeeded"], 3)
        self.assertEqual(summary["requests_failed"], 0)
        for req in summary["requests"]:
            self.assertEqual(req["same_document_leaks"], 0)
            self.assertGreater(len(req["exemplar_ids"]), 0)

    def test_varied_sampling_dedup_reproducibility_and_vf10_panels(self) -> None:
        cases, exemplars = build_synthetic_pilot_cases()
        client = _StubProposalClient(duplicate_third=True)
        result = run_live_proposal_pilot(
            cases=cases[:2],
            exemplars=exemplars,
            client=client,
            base_sampling=SamplingParams(seed=100, temperature=0.3, top_p=0.9, max_tokens=128),
            n=3,
            embed=HashedVectorEmbedder(dim=64, level=Level.BLOCK),
            cutoff=0.95,
            exemplar_limit=2,
        )
        summary = result["summary"]
        records = result["run_records"]
        self.assertEqual(len(records), 2)
        self.assertEqual(summary["total_raw_candidates"], 6)
        self.assertEqual(summary["total_dropped_near_duplicates"], 2)
        self.assertEqual(summary["total_kept_candidates"], 4)
        self.assertTrue(summary["reproducibility_verified"])
        self.assertTrue(summary["i8_zero_aggregate_verified"])
        self.assertTrue(summary["unwired_by_design"])
        self.assertTrue(summary["gates_default_off"])
        self.assertEqual(summary["expert_count"], 0)
        self.assertEqual(summary["cost_usd"], 0.0)

        # Verify varied sampling seeds & temperatures in recorded GenerationRunRecord.
        rec0 = from_json(records[0])
        self.assertEqual([s.seed for s in rec0.sampling], [100, 101, 102])
        self.assertEqual(len({round(s.temperature, 6) for s in rec0.sampling}), 3)

        # Verify every kept candidate has a full 6-axis VerificationPanel with gated axes not_available.
        for req in summary["requests"]:
            self.assertEqual(req["raw_candidate_count"], 3)
            self.assertEqual(req["dropped_count"], 1)
            self.assertEqual(req["kept_candidate_count"], 2)
            self.assertEqual(len(req["candidate_panels"]), 2)
            for panel in req["candidate_panels"]:
                axes = panel["axes"]
                self.assertEqual(tuple(a["axis"] for a in axes), AXIS_ORDER)
                by_axis = {a["axis"]: a for a in axes}
                self.assertEqual(by_axis["Support preserved"]["status"], "ok")
                self.assertEqual(by_axis["Length delta"]["status"], "ok")
                for gated_axis in (
                    "Move preserved",
                    "Meaning preserved",
                    "Register fit",
                    "Grammar",
                ):
                    self.assertEqual(by_axis[gated_axis]["status"], "not_available")

    def test_public_input_path_guard_refuses_private_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_dir = Path(td) / "corpus"
            bad_dir.mkdir()
            bad_file = bad_dir / "public.jsonl"
            bad_file.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_public_ood_pilot_cases(bad_file, bad_file, bad_file)

    def test_cli_dry_run_writes_valid_summary_and_records(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ge03-dry-run"
            rc = main(
                [
                    "--dry-run",
                    "--synthetic",
                    "--count",
                    "4",
                    "--n",
                    "3",
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            summary_path = out_dir / "summary.json"
            records_path = out_dir / "run_records.jsonl"
            self.assertTrue(summary_path.is_file())
            self.assertTrue(records_path.is_file())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["requests_succeeded"], 4)
            self.assertEqual(summary["same_document_exemplar_leaks"], 0)
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            lines = [ln for ln in records_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 4)
            for ln in lines:
                rec = from_json(ln)
                self.assertEqual(len(rec.candidates), 3)


def _build_replay_fixture(base_dir: Path) -> dict[str, Path]:
    """Create a self-contained temporary output/ tree for offline full-panel replay tests."""
    out_root = base_dir / "output"
    distill_dir = out_root / "distill-r313"
    moves_dir = out_root / "moves"
    hf_dir = out_root / "hf-rhetorical-moves-v1"
    run_dir = out_root / "ge03-live-proposal-r313"
    replay_out = run_dir / "full-panel"
    for d in (distill_dir, moves_dir, hf_dir, run_dir):
        d.mkdir(parents=True, exist_ok=True)
    (hf_dir / "config.json").write_text("{}\n", encoding="utf-8")

    moves = (
        "provide_background_or_context",
        "describe_method_or_procedure",
        "report_finding_or_observation",
    )

    doc_rows: list[str] = []
    label_rows: list[str] = []
    vec_rows: list[str] = []
    public_rows: list[str] = []

    # 6 disjoint train documents (min_support=5 requires >= 5 distinct docs per move)
    for d_idx in range(6):
        doc_id = f"pub_train_{d_idx:02d}"
        paras = []
        for p_idx, mv in enumerate(moves):
            sent = (
                f"In study {d_idx}, formal technical measurement of {mv} yielded "
                f"{10 + d_idx}.{p_idx} mV across 4 cycles (Table {p_idx + 1})."
            )
            node_id = f"{doc_id}__sec-1__p{p_idx:04d}__s0000"
            doc_rows.append(json.dumps({"node_id": node_id, "document_id": doc_id}))
            label_rows.append(
                json.dumps({"node_id": node_id, "label": mv, "source": "llm_consensus"})
            )
            # 8-dim unit vector tightly clustered per move for deterministic register fit
            vec = [0.0] * 8
            vec[p_idx] = 0.95
            vec[7] = 0.3122499
            vec_rows.append(json.dumps({"node_id": node_id, "vector": vec}))
            paras.append({"text": sent, "frame": [sent]})
        public_rows.append(
            json.dumps(
                {
                    "doc": doc_id,
                    "section": "sec-1",
                    "heading": "1 Introduction",
                    "use": "public_ood",
                    "source": "arxiv_cs",
                    "paragraphs": paras,
                }
            )
        )

    # 3 pilot documents (also present in distill_dir to verify strict exclusion / zero_doc_leakage)
    pilot_records: list[str] = []
    pilot_secret_markers: list[str] = []
    for i, mv in enumerate(moves):
        doc_id = f"pub_pilot_{i:02d}"
        sec_id = f"{doc_id}__sec-1"
        pid = f"{sec_id}__p0000"
        orig_text = (
            f"UNIQUE_ORIG_PROSE_{i}: Thermal drift in sensor {i} stayed below "
            f"0.14 mV across 4 cycles (Table 1)."
        )
        pilot_secret_markers.append(f"UNIQUE_ORIG_PROSE_{i}")
        node_id = f"{pid}__s0000"
        doc_rows.append(json.dumps({"node_id": node_id, "document_id": doc_id}))
        label_rows.append(
            json.dumps({"node_id": node_id, "label": mv, "source": "llm_consensus"})
        )
        vec = [0.0] * 8
        vec[6] = 1.0
        vec_rows.append(json.dumps({"node_id": node_id, "vector": vec}))
        public_rows.append(
            json.dumps(
                {
                    "doc": doc_id,
                    "section": "sec-1",
                    "heading": "1 Introduction",
                    "use": "public_ood",
                    "source": "arxiv_cs",
                    "paragraphs": [{"text": orig_text, "frame": [orig_text]}],
                }
            )
        )

        section = Section(
            id=sec_id,
            title="1 Introduction",
            text=orig_text,
            passages=(Passage(id=pid, text=orig_text, move=mv),),
        )
        ctx = build_context(section, pid, k=1, max_chars=4000)
        ex = Exemplar(
            id=f"pub_train_00__sec-1__p{i:04d}",
            document_id="pub_train_00",
            section_type="introduction",
            move=mv,
            text="Cross-doc exemplar text.",
        )
        prompt, ex_ids = render_prompt(
            ctx,
            (ex,),
            current_document_id=doc_id,
            section_type="introduction",
            limit=1,
        )
        # Candidate 0: weaker move/register fit, medium entailment (0.60)
        # Candidate 1: strong move + close register fit + high entailment (0.92) -> rerank should promote to rank 1
        # Candidate 2: near-duplicate of Candidate 1 under dense embedder (cos >= 0.96), low entailment if kept
        c0 = f"UNIQUE_CAND_{i}_0: Casual chatty note about sensor {i} drift."
        c1 = (
            f"UNIQUE_CAND_{i}_1: Formal technical measurement confirmed drift below "
            f"0.14 mV across 4 cycles (Table 1)."
        )
        c2 = (
            f"UNIQUE_CAND_{i}_2: Formal technical measurement verified drift under "
            f"0.14 mV over 4 cycles (Table 1)."
        )
        pilot_secret_markers.extend([f"UNIQUE_CAND_{i}_0", f"UNIQUE_CAND_{i}_1", f"UNIQUE_CAND_{i}_2"])
        sampling = tuple(
            SamplingParams(seed=42 + j, temperature=0.3 + 0.2 * j, top_p=0.9, max_tokens=128)
            for j in range(3)
        )
        rec = GenerationRunRecord.build(
            prompt=prompt,
            exemplar_ids=ex_ids,
            model="gemma-26b-gguf",
            sampling=sampling,
            candidates=(c0, c1, c2),
        )
        pilot_records.append(to_json(rec))

    (distill_dir / "documents.jsonl").write_text("\n".join(doc_rows) + "\n", encoding="utf-8")
    (distill_dir / "labels.jsonl").write_text("\n".join(label_rows) + "\n", encoding="utf-8")
    (distill_dir / "vectors.jsonl").write_text("\n".join(vec_rows) + "\n", encoding="utf-8")
    public_jsonl = moves_dir / "public.jsonl"
    public_jsonl.write_text("\n".join(public_rows) + "\n", encoding="utf-8")
    run_records_path = run_dir / "run_records.jsonl"
    run_records_path.write_text("\n".join(pilot_records) + "\n", encoding="utf-8")

    return {
        "distill_dir": distill_dir,
        "public_jsonl": public_jsonl,
        "hf_model_dir": hf_dir,
        "run_records": run_records_path,
        "out_dir": replay_out,
        "secret_markers": pilot_secret_markers,  # type: ignore[dict-item]
    }


class TestFullPanelReplayMode(unittest.TestCase):
    def test_i9_import_isolation_no_ml_or_numpy(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, generation.live_proposal_pilot; "
                    "bad = [m for m in ('torch', 'transformers', 'numpy', 'onnxruntime') if m in sys.modules]; "
                    "assert not bad, f'I9 violation: {bad}'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_replay_full_panel_end_to_end_with_mocks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_replay_fixture(Path(td))
            moves = (
                "provide_background_or_context",
                "describe_method_or_procedure",
                "report_finding_or_observation",
            )

            def mock_bge_embed(texts: list[str]) -> list[list[float]]:
                out: list[list[float]] = []
                for txt in texts:
                    v = [0.0] * 8
                    if "UNIQUE_CAND_" in txt:
                        idx = int(txt.split("UNIQUE_CAND_")[1].split("_")[0])
                        cand_idx = int(txt.split("UNIQUE_CAND_")[1].split("_")[1].split(":")[0])
                        if cand_idx == 0:
                            v[5] = 1.0  # off-register
                        elif cand_idx == 1:
                            v[idx] = 0.95
                            v[7] = 0.3122499  # close to train move centroid
                        else:
                            # Near-duplicate of cand 1 (cos > 0.99)
                            v[idx] = 0.949
                            v[7] = 0.315276
                    elif "UNIQUE_ORIG_PROSE_" in txt:
                        idx = int(txt.split("UNIQUE_ORIG_PROSE_")[1].split(":")[0])
                        v[idx] = 0.7
                        v[6] = 0.7141428
                    else:
                        v[0] = 1.0
                    out.append(v)
                return out

            def mock_modernbert_score(items: list[tuple[str, str]]) -> dict[str, dict]:
                res: dict[str, dict] = {}
                for key, txt in items:
                    role_probs = {r: 0.02 for r in MODERNBERT_ROLE_NAMES}
                    mark_probs = {m: 0.1 for m in MODERNBERT_MARK_NAMES}
                    if "UNIQUE_CAND_" in txt:
                        idx = int(txt.split("UNIQUE_CAND_")[1].split("_")[0])
                        cand_idx = int(txt.split("UNIQUE_CAND_")[1].split("_")[1].split(":")[0])
                        if cand_idx == 0:
                            role = "other"
                            conf = 0.55
                        else:
                            role = moves[idx]
                            conf = 0.91
                    else:
                        role = moves[0]
                        for mv in moves:
                            if mv in txt:
                                role = mv
                                break
                        conf = 0.88
                    role_probs[role] = conf
                    res[key] = {
                        "role_label": role,
                        "role_confidence": conf,
                        "role_accepted": True,
                        "role_probs": role_probs,
                        "mark_probs": mark_probs,
                    }
                return res

            def mock_nli(premise: str, hypothesis: str) -> EntailmentResult:
                combined = premise + " || " + hypothesis
                if any(f"UNIQUE_CAND_{i}_0:" in combined for i in range(3)):
                    # Medium entailment (0.60): passes 0.50, hidden at 0.70 and 0.85
                    return EntailmentResult(
                        label=LABEL_NEUTRAL,
                        entailment_prob=0.60,
                        neutral_prob=0.35,
                        contradiction_prob=0.05,
                    )
                if any(f"UNIQUE_CAND_{i}_1:" in combined for i in range(3)):
                    # High entailment (0.92): passes 0.50, 0.70, 0.85
                    return EntailmentResult(
                        label=LABEL_ENTAILS,
                        entailment_prob=0.92,
                        neutral_prob=0.06,
                        contradiction_prob=0.02,
                    )
                return EntailmentResult(
                    label=LABEL_CONTRADICTS,
                    entailment_prob=0.10,
                    neutral_prob=0.10,
                    contradiction_prob=0.80,
                )

            summary = run_full_panel_replay(
                run_records_path=fx["run_records"],
                distill_dir=fx["distill_dir"],
                public_jsonl=fx["public_jsonl"],
                hf_model_dir=fx["hf_model_dir"],
                out_dir=fx["out_dir"],
                device="cpu",
                register_alpha=0.25,
                min_support=5,
                gq_lease_id="test-lease-001",
                bge_embed_fn=mock_bge_embed,
                modernbert_score_fn=mock_modernbert_score,
                nli_fn=mock_nli,
            )

            out_json = fx["out_dir"] / "full_panel_replay_summary.json"
            self.assertTrue(out_json.is_file())
            mode = stat.S_IMODE(out_json.stat().st_mode)
            self.assertEqual(mode, 0o600)

            raw_json = out_json.read_text(encoding="utf-8")
            # Zero raw prose / sentence / candidate text in counts-only summary
            for marker in fx["secret_markers"]:
                self.assertNotIn(marker, raw_json)

            # Provenance & metadata
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertTrue(summary["local_files_only"])
            self.assertEqual(summary["gq_lease_id"], "test-lease-001")
            self.assertEqual(summary["records_replayed"], 3)
            self.assertEqual(summary["total_raw_candidates"], 9)

            # Step 1: Hashed vs dense dedup comparison at 0.95 & 0.90
            dedup = summary["dedup_comparison"]
            self.assertIn("0.95", dedup["cutoffs"])
            self.assertIn("0.90", dedup["cutoffs"])
            # Under mock dense embedder, cand 2 is a near-duplicate of cand 1 -> 3 dropped, 6 kept
            self.assertEqual(dedup["cutoffs"]["0.95"]["dense_bge_m3"]["dropped"], 3)
            self.assertEqual(dedup["cutoffs"]["0.95"]["dense_bge_m3"]["kept"], 6)

            # Register fit profile: strictly train-only, zero_doc_leakage
            reg_prof = summary["register_profile"]
            self.assertTrue(reg_prof["zero_doc_leakage"])
            self.assertEqual(reg_prof["train_documents"], 6)
            self.assertEqual(reg_prof["pilot_documents"], 3)
            self.assertEqual(reg_prof["alpha"], 0.25)

            # Invariants: I2, I4, I5, I6, I8/D-197, I9
            inv = summary["invariants"]
            self.assertTrue(inv["i2_cross_level_error_verified"])
            self.assertTrue(inv["i4_signal_contracts_preserved"])
            self.assertTrue(inv["i5_ordering_default_zero_edits"])
            self.assertTrue(inv["i6_gates_default_off_verified"])
            self.assertEqual(inv["i6_gated_model_calls"], 0)
            self.assertEqual(inv["i6_gated_active_axes"], 0)
            self.assertEqual(inv["i6_default_hidden_candidates"], 0)
            self.assertEqual(inv["i6_default_rerank_shifts"], 0)
            self.assertTrue(inv["i8_d197_no_aggregate_verified"])
            self.assertTrue(inv["i9_local_only_zero_top_level_ml"])

            # VF-08 filter sweep: 0.50 hides 0 (0.60 & 0.92 pass), 0.70 hides 3 (0.60 fails), 0.85 hides 3
            sweep = summary["vf08_filter_sweep"]
            self.assertEqual(sweep["default_off_hidden_count"], 0)
            self.assertFalse(sweep["default_off_gate_active"])
            self.assertEqual(sweep["provisional_thresholds"]["0.50"]["hidden_count"], 0)
            self.assertEqual(sweep["provisional_thresholds"]["0.70"]["hidden_count"], 3)
            self.assertEqual(sweep["provisional_thresholds"]["0.85"]["hidden_count"], 3)

            # VF-09 critic rerank: ordering_kind == "default", cand 1 promoted over cand 0 at threshold 0.50
            rerank = summary["vf09_rerank"]
            self.assertEqual(rerank["ordering_kind"], "default")
            self.assertEqual(rerank["default_off"]["top_1_shift_count"], 0)
            self.assertEqual(rerank["default_off"]["top_1_shift_rate"], 0.0)
            self.assertEqual(rerank["provisional"]["0.50"]["top_1_shift_count"], 3)
            self.assertAlmostEqual(rerank["provisional"]["0.50"]["top_1_shift_rate"], 1.0)

    def test_replay_full_panel_path_guards_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_replay_fixture(Path(td))
            # Refuse out_dir == run_records.parent (would risk clobbering existing run dir)
            with self.assertRaises(ValueError):
                run_full_panel_replay(
                    run_records_path=fx["run_records"],
                    distill_dir=fx["distill_dir"],
                    public_jsonl=fx["public_jsonl"],
                    hf_model_dir=fx["hf_model_dir"],
                    out_dir=fx["run_records"].parent,
                    device="cpu",
                )
            # Refuse private/corpus path
            bad_dir = Path(td) / "output" / "private_corpus"
            bad_dir.mkdir(parents=True)
            bad_file = bad_dir / "run_records.jsonl"
            bad_file.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_full_panel_replay(
                    run_records_path=bad_file,
                    distill_dir=fx["distill_dir"],
                    public_jsonl=fx["public_jsonl"],
                    hf_model_dir=fx["hf_model_dir"],
                    out_dir=fx["out_dir"],
                    device="cpu",
                )

    def test_parse_run_record_passage_extracts_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_replay_fixture(Path(td))
            line = fx["run_records"].read_text(encoding="utf-8").splitlines()[0]
            rec = from_json(line)
            parsed = parse_run_record_passage(rec)
            self.assertEqual(parsed["case_id"], "pub_pilot_00__sec-1__p0000")
            self.assertEqual(parsed["document_id"], "pub_pilot_00")
            self.assertEqual(parsed["section_type"], "introduction")
            self.assertEqual(parsed["move"], "provide_background_or_context")
            self.assertIn("UNIQUE_ORIG_PROSE_0", parsed["original_text"])


class TestPR1955NitsAndDedupCalibration(unittest.TestCase):
    def test_kept_indices_hoisted_handles_duplicates(self) -> None:
        raw = ["alpha", "beta", "alpha", "gamma"]
        self.assertEqual(_kept_indices(["alpha", "gamma"], raw), [0, 3])
        self.assertEqual(_kept_indices(["alpha", "alpha"], raw), [0, 2])
        self.assertEqual(_kept_indices([], raw), [])

    def test_replay_full_panel_empty_first_record_guard(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            fx = _build_replay_fixture(Path(td))
            moves = (
                "provide_background_or_context",
                "describe_method_or_procedure",
                "report_finding_or_observation",
            )

            def mock_bge(texts: list[str]) -> list[list[float]]:
                return [[1.0 if i == 0 else 0.0 for i in range(8)] for _ in texts]

            def mock_mb(items: list[tuple[str, str]]) -> dict[str, dict]:
                role_probs = {r: 0.02 for r in MODERNBERT_ROLE_NAMES}
                role_probs[moves[0]] = 0.90
                mark_probs = {m: 0.1 for m in MODERNBERT_MARK_NAMES}
                return {
                    k: {
                        "role_label": moves[0],
                        "role_confidence": 0.90,
                        "role_accepted": True,
                        "role_probs": role_probs,
                        "mark_probs": mark_probs,
                    }
                    for k, _ in items
                }

            def mock_nli(premise: str, hypothesis: str) -> EntailmentResult:
                return EntailmentResult(
                    label=LABEL_ENTAILS,
                    entailment_prob=0.90,
                    neutral_prob=0.07,
                    contradiction_prob=0.03,
                )

            def drop_first_record_dedup(cands, vecs, cutoff):
                if cands and "UNIQUE_CAND_0_" in cands[0]:
                    return []
                return list(cands[:1])

            with mock.patch(
                "generation.live_proposal_pilot.remove_near_duplicates",
                side_effect=drop_first_record_dedup,
            ):
                summary = run_full_panel_replay(
                    run_records_path=fx["run_records"],
                    distill_dir=fx["distill_dir"],
                    public_jsonl=fx["public_jsonl"],
                    hf_model_dir=fx["hf_model_dir"],
                    out_dir=fx["out_dir"],
                    device="cpu",
                    bge_embed_fn=mock_bge,
                    modernbert_score_fn=mock_mb,
                    nli_fn=mock_nli,
                )
            self.assertTrue(summary["invariants"]["i2_cross_level_error_verified"])
            self.assertEqual(summary["per_record"][0]["dense_kept_candidates"], 0)

            # If ALL records have zero kept candidates, raise a clear ValueError (not IndexError)
            with (
                mock.patch(
                    "generation.live_proposal_pilot.remove_near_duplicates",
                    return_value=[],
                ),
                self.assertRaises(ValueError),
            ):
                run_full_panel_replay(
                    run_records_path=fx["run_records"],
                    distill_dir=fx["distill_dir"],
                    public_jsonl=fx["public_jsonl"],
                    hf_model_dir=fx["hf_model_dir"],
                    out_dir=fx["out_dir"] / "all_empty",
                    device="cpu",
                    bge_embed_fn=mock_bge,
                    modernbert_score_fn=mock_mb,
                    nli_fn=mock_nli,
                )

    def test_replay_full_panel_records_observed_gate_active(self) -> None:
        from unittest import mock

        from service.proposal_filter import FilteredProposal

        with tempfile.TemporaryDirectory() as td:
            fx = _build_replay_fixture(Path(td))
            moves = (
                "provide_background_or_context",
                "describe_method_or_procedure",
                "report_finding_or_observation",
            )

            def mock_bge(texts: list[str]) -> list[list[float]]:
                return [[1.0 if i == 0 else 0.0 for i in range(8)] for _ in texts]

            def mock_mb(items: list[tuple[str, str]]) -> dict[str, dict]:
                role_probs = {r: 0.02 for r in MODERNBERT_ROLE_NAMES}
                role_probs[moves[0]] = 0.90
                mark_probs = {m: 0.1 for m in MODERNBERT_MARK_NAMES}
                return {
                    k: {
                        "role_label": moves[0],
                        "role_confidence": 0.90,
                        "role_accepted": True,
                        "role_probs": role_probs,
                        "mark_probs": mark_probs,
                    }
                    for k, _ in items
                }

            def mock_nli(premise: str, hypothesis: str) -> EntailmentResult:
                return EntailmentResult(
                    label=LABEL_ENTAILS,
                    entailment_prob=0.90,
                    neutral_prob=0.07,
                    contradiction_prob=0.03,
                )

            def fake_filter(cands, panels, *, threshold=0.5, results_dir=None):
                return FilteredProposal(
                    visible=(),
                    hidden=(),
                    hidden_count=0,
                    threshold=threshold,
                    gate_active=False,
                )

            with mock.patch("generation.live_proposal_pilot.filter_candidates", side_effect=fake_filter):
                summary = run_full_panel_replay(
                    run_records_path=fx["run_records"],
                    distill_dir=fx["distill_dir"],
                    public_jsonl=fx["public_jsonl"],
                    hf_model_dir=fx["hf_model_dir"],
                    out_dir=fx["out_dir"],
                    device="cpu",
                    bge_embed_fn=mock_bge,
                    modernbert_score_fn=mock_mb,
                    nli_fn=mock_nli,
                )
            for t_entry in summary["vf08_filter_sweep"]["provisional_thresholds"].values():
                self.assertFalse(t_entry["gate_active"])

    def test_dedup_cutoff_calibration_end_to_end_with_mocks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_replay_fixture(Path(td))
            cal_out = fx["run_records"].parent / "dedup-calibration"
            moves = (
                "provide_background_or_context",
                "describe_method_or_procedure",
                "report_finding_or_observation",
            )
            call_counts = {"bge": 0, "mb": 0, "nli": 0}

            # Design candidate embeddings so pairwise cosines span ~0.96..0.992:
            # cand 0: [1, 0, 0, ...]
            # cand 1: cos(0, 1) = 0.965 -> dropped at <=0.960, kept at >=0.970
            # cand 2: cos(0, 2) = 0.992, cos(1, 2) = 0.990 -> dropped at <=0.990, kept at 0.995
            import math

            def _unit_2d(cos_val: float, dim_a: int, dim_b: int) -> list[float]:
                v = [0.0] * 8
                v[dim_a] = cos_val
                v[dim_b] = math.sqrt(max(0.0, 1.0 - cos_val * cos_val))
                return v

            def mock_bge(texts: list[str]) -> list[list[float]]:
                call_counts["bge"] += 1
                out: list[list[float]] = []
                for txt in texts:
                    if "UNIQUE_CAND_" in txt:
                        idx = int(txt.split("UNIQUE_CAND_")[1].split("_")[0])
                        c_idx = int(txt.split("UNIQUE_CAND_")[1].split("_")[1].split(":")[0])
                        if c_idx == 0:
                            out.append(_unit_2d(1.0, idx, 7))
                        elif c_idx == 1:
                            out.append(_unit_2d(0.965, idx, 7))
                        else:
                            out.append(_unit_2d(0.992, idx, 7))
                    elif "UNIQUE_ORIG_PROSE_" in txt:
                        idx = int(txt.split("UNIQUE_ORIG_PROSE_")[1].split(":")[0])
                        out.append(_unit_2d(0.7, idx, 6))
                    else:
                        out.append(_unit_2d(1.0, 0, 7))
                return out

            def mock_mb(items: list[tuple[str, str]]) -> dict[str, dict]:
                call_counts["mb"] += 1
                res: dict[str, dict] = {}
                for key, txt in items:
                    role_probs = {r: 0.02 for r in MODERNBERT_ROLE_NAMES}
                    mark_probs = {m: 0.1 for m in MODERNBERT_MARK_NAMES}
                    if "UNIQUE_CAND_" in txt:
                        idx = int(txt.split("UNIQUE_CAND_")[1].split("_")[0])
                        c_idx = int(txt.split("UNIQUE_CAND_")[1].split("_")[1].split(":")[0])
                        if c_idx == 0:
                            # Weaker move (not preserved) so cand 1 is promoted by VF-09!
                            role = "other"
                            conf = 0.52
                        else:
                            role = moves[idx]
                            conf = 0.93
                    else:
                        role = moves[0]
                        for mv in moves:
                            if mv in txt:
                                role = mv
                                break
                        conf = 0.88
                    role_probs[role] = conf
                    res[key] = {
                        "role_label": role,
                        "role_confidence": conf,
                        "role_accepted": True,
                        "role_probs": role_probs,
                        "mark_probs": mark_probs,
                    }
                return res

            def mock_nli(premise: str, hypothesis: str) -> EntailmentResult:
                call_counts["nli"] += 1
                combined = premise + " || " + hypothesis
                if any(f"UNIQUE_CAND_{i}_0:" in combined for i in range(3)):
                    return EntailmentResult(
                        label=LABEL_ENTAILS,
                        entailment_prob=0.75,
                        neutral_prob=0.20,
                        contradiction_prob=0.05,
                    )
                return EntailmentResult(
                    label=LABEL_ENTAILS,
                    entailment_prob=0.95,
                    neutral_prob=0.03,
                    contradiction_prob=0.02,
                )

            summary = run_dedup_cutoff_calibration(
                run_records_path=fx["run_records"],
                distill_dir=fx["distill_dir"],
                public_jsonl=fx["public_jsonl"],
                hf_model_dir=fx["hf_model_dir"],
                out_dir=cal_out,
                device="cpu",
                register_alpha=0.25,
                min_support=5,
                gq_lease_id="test-a2000-lease",
                bge_embed_fn=mock_bge,
                modernbert_score_fn=mock_mb,
                nli_fn=mock_nli,
            )

            # Single-pass scoring: no redundant model calls across 8 cutoffs!
            self.assertEqual(call_counts["bge"], 1)
            self.assertEqual(call_counts["mb"], 1)
            # 9 raw candidates * 2 directions = 18 NLI calls total
            self.assertEqual(call_counts["nli"], 18)

            out_json = cal_out / "dedup_cutoff_calibration_summary.json"
            self.assertTrue(out_json.is_file())
            self.assertEqual(stat.S_IMODE(out_json.stat().st_mode), 0o600)
            raw_json = out_json.read_text(encoding="utf-8")
            for marker in fx["secret_markers"]:
                self.assertNotIn(marker, raw_json)

            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertTrue(summary["local_files_only"])
            self.assertEqual(summary["gq_lease_id"], "test-a2000-lease")
            self.assertEqual(summary["records_replayed"], 3)
            self.assertEqual(summary["total_raw_candidates"], 9)

            # Pairwise cosine distribution with quantiles
            dist = summary["dense_pairwise_cosine_distribution"]
            for field in ("count", "min", "p10", "p25", "median", "p75", "p90", "max"):
                self.assertIn(field, dist)
            self.assertEqual(dist["count"], 9)
            self.assertEqual(len(summary["per_record_pairwise_cosine"]), 3)
            for rec_cos in summary["per_record_pairwise_cosine"]:
                self.assertEqual(rec_cos["pair_count"], 3)
                self.assertLessEqual(rec_cos["min_cosine"], rec_cos["max_cosine"])

            # All 8 default cutoffs unambiguously keyed as f"{c:.3f}"
            by_cutoff = summary["cutoffs"]
            expected_keys = [f"{c:.3f}" for c in DEFAULT_CALIBRATION_CUTOFFS]
            self.assertEqual(list(by_cutoff.keys()), expected_keys)

            # At 0.950, all 3 records collapse to 1 candidate (cos >= 0.965) -> 0 shifts
            c095 = by_cutoff["0.950"]
            self.assertEqual(c095["retention"]["kept"], 3)
            self.assertEqual(c095["retention"]["multi_candidate_records"], 0)
            self.assertEqual(c095["vf09_rerank"]["provisional_0_70"]["top_1_shift_count"], 0)

            # At 0.970, cand 0 and cand 1 survive (cos(0,1)=0.965 < 0.970) -> 3 multi-cand, 3 VF-09 shifts!
            c097 = by_cutoff["0.970"]
            self.assertEqual(c097["retention"]["kept"], 6)
            self.assertEqual(c097["retention"]["multi_candidate_records"], 3)
            self.assertEqual(c097["vf09_rerank"]["provisional_0_70"]["ordering_kind"], "default")
            self.assertEqual(c097["vf09_rerank"]["provisional_0_70"]["top_1_shift_count"], 3)
            self.assertAlmostEqual(c097["vf09_rerank"]["provisional_0_70"]["top_1_shift_rate"], 1.0)
            self.assertAlmostEqual(
                c097["vf09_rerank"]["provisional_0_70"]["multi_candidate_top_1_shift_rate"], 1.0
            )
            self.assertTrue(c097["vf08_filter"]["provisional_0_70"]["gate_active"])
            self.assertFalse(c097["vf08_filter"]["default_off"]["gate_active"])
            self.assertEqual(c097["vf08_filter"]["default_off"]["hidden_count"], 0)
            self.assertEqual(c097["vf09_rerank"]["default_off"]["top_1_shift_count"], 0)

            # At 0.995, all 9 candidates survive
            c0995 = by_cutoff["0.995"]
            self.assertEqual(c0995["retention"]["kept"], 9)
            self.assertAlmostEqual(c0995["retention"]["retention_rate"], 1.0)

            # Invariants
            inv = summary["invariants"]
            self.assertTrue(inv["i2_cross_level_error_verified"])
            self.assertTrue(inv["i4_signal_contracts_preserved"])
            self.assertTrue(inv["i5_ordering_default_zero_edits"])
            self.assertTrue(inv["i6_gates_default_off_verified"])
            self.assertEqual(inv["i6_gated_model_calls"], 0)
            self.assertEqual(inv["i6_default_hidden_candidates"], 0)
            self.assertEqual(inv["i6_default_rerank_shifts"], 0)
            self.assertTrue(inv["i8_d197_no_aggregate_verified"])
            self.assertTrue(inv["i9_local_only_zero_top_level_ml"])

    def test_dedup_cutoff_calibration_path_guards_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_replay_fixture(Path(td))
            with self.assertRaises(ValueError):
                run_dedup_cutoff_calibration(
                    run_records_path=fx["run_records"],
                    distill_dir=fx["distill_dir"],
                    public_jsonl=fx["public_jsonl"],
                    hf_model_dir=fx["hf_model_dir"],
                    out_dir=fx["run_records"].parent,
                    device="cpu",
                )
            bad_dir = Path(td) / "output" / "private_corpus"
            bad_dir.mkdir(parents=True)
            bad_file = bad_dir / "run_records.jsonl"
            bad_file.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_dedup_cutoff_calibration(
                    run_records_path=bad_file,
                    distill_dir=fx["distill_dir"],
                    public_jsonl=fx["public_jsonl"],
                    hf_model_dir=fx["hf_model_dir"],
                    out_dir=fx["run_records"].parent / "cal",
                    device="cpu",
                )

    def test_cli_calibrate_dedup_cutoffs_dispatch(self) -> None:
        from unittest import mock

        fake_summary = {
            "output_artifact": {
                "path": "/tmp/out/dedup_cutoff_calibration_summary.json",
                "sha256": "abc123",
            },
            "records_replayed": 8,
            "total_raw_candidates": 24,
            "cutoffs": {f"{c:.3f}": {} for c in DEFAULT_CALIBRATION_CUTOFFS},
            "models": {"peak_vram_mb": 4012.5},
            "timings_s": {"total_wall_s": 55.2},
            "gq_lease_id": "lease-xyz",
        }
        buf = io.StringIO()
        with (
            mock.patch(
                "generation.live_proposal_pilot.run_dedup_cutoff_calibration",
                return_value=fake_summary,
            ) as mocked,
            mock.patch("sys.stdout", buf),
        ):
            rc = main(
                [
                    "--calibrate-dedup-cutoffs",
                    "--run-records",
                    "/tmp/output/run_records.jsonl",
                    "--out",
                    "/tmp/output/dedup-calibration",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertTrue(mocked.called)
        printed = json.loads(buf.getvalue())
        self.assertEqual(printed["records_replayed"], 8)
        self.assertEqual(printed["total_raw_candidates"], 24)
        self.assertEqual(printed["peak_vram_mb"], 4012.5)
        self.assertEqual(printed["gq_lease_id"], "lease-xyz")


if __name__ == "__main__":
    unittest.main()
