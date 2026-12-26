"""Offline TDD unit tests for GE-03 / VF-01..VF-10 live proposal pilot.

Strictly offline (mocked HTTP / stub client, zero GPU or network required).
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tempfile
import unittest

from generation.context import Passage, Section
from generation.exemplars import Exemplar
from generation.live_proposal_pilot import (
    HashedVectorEmbedder,
    LlamaSwapProposalClient,
    PilotCase,
    build_synthetic_pilot_cases,
    load_public_ood_pilot_cases,
    main,
    run_live_proposal_pilot,
    validate_proposal_gateway_url,
)
from generation.run_record import SamplingParams, from_json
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


if __name__ == "__main__":
    unittest.main()
