"""TDD unit tests for analysis.live_register_pilot (R313/A773, G-06 pilot)."""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from analysis.baseline_rewrites import (
    STATUS_ERROR,
    STATUS_OK,
    STATUS_REJECTED,
    load_rewrites,
    to_register_examples,
)
from analysis.live_register_pilot import (
    DEFAULT_DISTILL_DIR,
    main,
    resolve_local_gateway_url,
    run_embed,
    run_evaluate,
    run_rewrite,
    sample_public_sentences,
    validate_public_input_path,
    validate_safe_out_dir,
)
from analysis.register_profile import (
    StyleSample,
    assess_register_fit,
    build_genre_profile,
)
from analysis.signals import BANNED_WORDS
from generation.llm_client import LLMClient
from service.vectors import CrossLevelError


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def _make_fake_transport(responder):
    def _transport(request):
        body = json.loads(request.data.decode("utf-8"))
        prompt = body["messages"][0]["content"]
        content = responder(prompt, body)
        return _FakeHTTPResponse(
            {"choices": [{"message": {"content": content}}]}
        )

    return _transport


def _unit_vec(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


def _write_synthetic_dataset(
    base_dir: Path,
    *,
    n_docs: int = 10,
    sents_per_doc: int = 6,
    include_only_first_k_in_distill: int | None = None,
) -> tuple[Path, Path, dict[str, str]]:
    """Create synthetic output/public.jsonl and output/distill/{documents,labels,vectors}.jsonl."""
    out_root = base_dir / "output"
    public_path = out_root / "public.jsonl"
    distill_dir = out_root / "distill"
    out_root.mkdir(parents=True, exist_ok=True)
    distill_dir.mkdir(parents=True, exist_ok=True)

    moves = ["provide_background_or_context", "report_finding_or_result"]
    public_rows = []
    doc_rows = []
    label_rows = []
    vec_rows = []
    sent_texts: dict[str, str] = {}

    for d_idx in range(n_docs):
        doc_id = f"arxiv_cs__2612.{10000 + d_idx}"
        sec_id = "sec-1"
        frame = []
        for s_idx in range(sents_per_doc):
            token = f"SENTTOKEN_{d_idx:02d}_{s_idx:02d}"
            hedge_phrase = "likely reflects" if s_idx % 2 == 0 else "may perhaps indicate"
            text = (
                f"However, the {token} measurement was observed at {10 + s_idx} percent "
                f"and {hedge_phrase} baseline behavior."
            )
            frame.append(text)
            node_id = f"{doc_id}__{sec_id}__p0000__s{s_idx:04d}"
            sent_texts[node_id] = text

            if include_only_first_k_in_distill is None or s_idx < include_only_first_k_in_distill:
                move = moves[s_idx % len(moves)]
                doc_rows.append({"node_id": node_id, "document_id": doc_id})
                label_rows.append(
                    {
                        "node_id": node_id,
                        "label": move,
                        "source": "llm_consensus",
                        "model_version": "test-bundle:000000000000",
                        "timestamp": 1700000000.0 + d_idx * 10 + s_idx,
                    }
                )
                # Corpus vectors cluster near +e0 (move 0) or +e1 (move 1)
                if move == moves[0]:
                    raw = [1.0, 0.05 * (d_idx % 3), 0.02 * s_idx, 0.01, 0.0, 0.0, 0.0, 0.0]
                else:
                    raw = [0.05 * (d_idx % 3), 1.0, 0.02 * s_idx, 0.01, 0.0, 0.0, 0.0, 0.0]
                vec_rows.append({"node_id": node_id, "vector": _unit_vec(raw)})

        public_rows.append(
            {
                "doc": doc_id,
                "section": sec_id,
                "area": "cs",
                "use": "ood",
                "source": "arxiv",
                "heading": "Introduction",
                "paragraphs": [{"frame": frame}],
            }
        )

    public_path.write_text(
        "\n".join(json.dumps(r) for r in public_rows) + "\n", encoding="utf-8"
    )
    (distill_dir / "documents.jsonl").write_text(
        "\n".join(json.dumps(r) for r in doc_rows) + "\n", encoding="utf-8"
    )
    (distill_dir / "labels.jsonl").write_text(
        "\n".join(json.dumps(r) for r in label_rows) + "\n", encoding="utf-8"
    )
    (distill_dir / "vectors.jsonl").write_text(
        "\n".join(json.dumps(r) for r in vec_rows) + "\n", encoding="utf-8"
    )
    return public_path, distill_dir, sent_texts


class TestLiveRegisterPilot(unittest.TestCase):
    def test_zero_top_level_ml_or_numpy_imports(self) -> None:
        code = (
            "import sys; "
            "import analysis.live_register_pilot; "
            "loaded = [m for m in ('torch', 'transformers', 'numpy') if m in sys.modules]; "
            "print(','.join(loaded))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "")

    def test_path_guards_refuse_private_tracked_and_readonly_distill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Private token in input path
            priv_in = tmp_path / "output" / "private_corpus.jsonl"
            priv_in.parent.mkdir(parents=True, exist_ok=True)
            priv_in.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_public_input_path(priv_in)

            # test_half token in input path
            th_in = tmp_path / "output" / "test_half.jsonl"
            th_in.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_public_input_path(th_in)

            # Input outside output/
            outside_in = tmp_path / "public.jsonl"
            outside_in.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_public_input_path(outside_in)

            # Refuses private output dir
            with self.assertRaises(ValueError):
                validate_safe_out_dir(tmp_path / "output" / "corpus_out")

            # Refuses tracked repo path outside output/
            repo_root = Path(__file__).resolve().parents[1]
            with self.assertRaises(ValueError):
                validate_safe_out_dir(repo_root / "docs" / "bad_out")

            # Refuses writing into read-only distill dir (both default and custom)
            with self.assertRaises(ValueError):
                validate_safe_out_dir(DEFAULT_DISTILL_DIR)
            with self.assertRaises(ValueError):
                validate_safe_out_dir(DEFAULT_DISTILL_DIR / "nested")
            custom_distill = tmp_path / "output" / "distill-r313"
            with self.assertRaises(ValueError):
                validate_safe_out_dir(custom_distill, readonly_dirs=(custom_distill,))
            with self.assertRaises(ValueError):
                validate_safe_out_dir(
                    custom_distill / "sub", readonly_dirs=(custom_distill,)
                )

            # Refuses non-local gateway URL (invariant I9)
            self.assertEqual(
                resolve_local_gateway_url("http://127.0.0.1:9292/v1"),
                "http://127.0.0.1:9292/v1",
            )
            self.assertEqual(
                resolve_local_gateway_url("http://192.168.0.94:9292/v1"),
                "http://192.168.0.94:9292/v1",
            )
            with self.assertRaises(ValueError):
                resolve_local_gateway_url("https://api.openai.com/v1")

    def test_sample_public_sentences_deterministic_and_prefers_distill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            public_path, distill_dir, _ = _write_synthetic_dataset(
                Path(tmp),
                n_docs=5,
                sents_per_doc=6,
                include_only_first_k_in_distill=4,
            )
            sample1, stats1 = sample_public_sentences(
                public_path,
                distill_dir=distill_dir,
                per_doc=4,
                max_sentences=20,
                seed=0,
            )
            sample2, _ = sample_public_sentences(
                public_path,
                distill_dir=distill_dir,
                per_doc=4,
                max_sentences=20,
                seed=0,
            )
            self.assertEqual([s.node_id for s in sample1], [s.node_id for s in sample2])
            self.assertEqual(len(sample1), 20)
            self.assertEqual(stats1["sampled_documents"], 5)
            self.assertEqual(stats1["sampled_sentences"], 20)
            # All 20 must come from the 4 per doc that exist in distill
            for sent in sample1:
                self.assertIsNotNone(sent.move)
                self.assertIn(sent.node_id.split("__s")[-1], {"0000", "0001", "0002", "0003"})

    def test_run_rewrite_with_fake_transport_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            public_path, distill_dir, _ = _write_synthetic_dataset(
                tmp_path, n_docs=2, sents_per_doc=3
            )
            out_dir = tmp_path / "output" / "pilot-out"

            calls: list[str] = []

            def responder(prompt: str, _body: dict[str, object]) -> str:
                calls.append(prompt)
                if "SENTTOKEN_00_00" in prompt:
                    return json.dumps(
                        {
                            "rewrite": (
                                "The SENTTOKEN_00_00 measurement occurred at 10 percent "
                                "and shows baseline behavior."
                            )
                        }
                    )
                if "SENTTOKEN_00_01" in prompt:
                    # Alter number 11 -> 99 to trigger RG-02 rejection
                    return json.dumps(
                        {
                            "rewrite": (
                                "The SENTTOKEN_00_01 measurement occurred at 99 percent "
                                "and shows baseline behavior."
                            )
                        }
                    )
                if "SENTTOKEN_00_02" in prompt:
                    return "not valid json at all"
                # Default valid rewrite preserving number
                for s_idx in range(3):
                    tok = f"SENTTOKEN_01_{s_idx:02d}"
                    if tok in prompt:
                        return json.dumps(
                            {
                                "rewrite": (
                                    f"The {tok} value appeared at {10 + s_idx} percent "
                                    "with standard behavior."
                                )
                            }
                        )
                return json.dumps({"rewrite": "Fallback rewrite at 10 percent."})

            client = LLMClient(
                "http://127.0.0.1:9292/v1",
                model="fake-local-model",
                transport=_make_fake_transport(responder),
            )
            meta = run_rewrite(
                public_jsonl=public_path,
                distill_dir=distill_dir,
                out_dir=out_dir,
                model="fake-local-model",
                per_doc=3,
                max_sentences=6,
                seed=0,
                client=client,
            )
            self.assertEqual(len(calls), 6)
            self.assertEqual(meta["counts"]["ok"], 4)
            self.assertEqual(meta["counts"]["rejected"], 1)
            self.assertEqual(meta["counts"]["error"], 1)

            rewrites_path = out_dir / "rewrites.jsonl"
            self.assertTrue(rewrites_path.is_file())
            mode = stat.S_IMODE(os.stat(rewrites_path).st_mode)
            self.assertEqual(mode, 0o600)

            # Meta file must contain zero raw text
            meta_raw = (out_dir / "rewrite_meta.json").read_text(encoding="utf-8")
            self.assertNotIn("SENTTOKEN_", meta_raw)

            records = list(load_rewrites(rewrites_path))
            self.assertEqual(len(records), 6)
            statuses = {r.status for r in records}
            self.assertEqual(statuses, {STATUS_OK, STATUS_REJECTED, STATUS_ERROR})

            # Resume should skip all 6 existing node_ids and make 0 new LLM calls
            calls.clear()
            meta_resumed = run_rewrite(
                public_jsonl=public_path,
                distill_dir=distill_dir,
                out_dir=out_dir,
                model="fake-local-model",
                per_doc=3,
                max_sentences=6,
                seed=0,
                resume=True,
                client=client,
            )
            self.assertEqual(len(calls), 0)
            self.assertEqual(meta_resumed["counts"]["resumed_skipped"], 6)
            self.assertEqual(meta_resumed["counts"]["total_records"], 6)

    def test_run_embed_and_evaluate_end_to_end_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            public_path, distill_dir, sent_texts = _write_synthetic_dataset(
                tmp_path, n_docs=10, sents_per_doc=4
            )
            out_dir = tmp_path / "output" / "pilot-eval"

            def responder(prompt: str, _body: dict[str, object]) -> str:
                # Extract SENTTOKEN_dd_ss and number to produce a clean distinct rewrite
                for node_id, src in sent_texts.items():
                    if src in prompt:
                        parts = node_id.split("__s")
                        s_idx = int(parts[-1])
                        return json.dumps(
                            {
                                "rewrite": (
                                    f"This plain version notes {10 + s_idx} percent "
                                    "for the baseline observation."
                                )
                            }
                        )
                return json.dumps({"rewrite": "Plain sentence at 10 percent."})

            client = LLMClient(
                "http://127.0.0.1:9292/v1",
                model="fake-local-model",
                transport=_make_fake_transport(responder),
            )
            run_rewrite(
                public_jsonl=public_path,
                distill_dir=distill_dir,
                out_dir=out_dir,
                model="fake-local-model",
                per_doc=4,
                max_sentences=40,
                seed=0,
                client=client,
            )

            # Inject deterministic separated rewrite embeddings (cluster near +e4/+e5)
            def fake_embed_fn(texts: list[str]) -> list[list[float]]:
                vecs: list[list[float]] = []
                for idx, _ in enumerate(texts):
                    raw = [0.02, 0.02, 0.0, 0.0, 1.0, 0.1 * (idx % 4), 0.05, 0.01]
                    vecs.append(_unit_vec(raw))
                return vecs

            embed_meta = run_embed(out_dir=out_dir, embed_fn=fake_embed_fn)
            self.assertEqual(embed_meta["embedded_count"], 40)
            vec_path = out_dir / "rewrite_vectors.jsonl"
            self.assertEqual(stat.S_IMODE(os.stat(vec_path).st_mode), 0o600)

            summary = run_evaluate(
                out_dir=out_dir,
                distill_dir=distill_dir,
                genre="public_ood_01",
                held_out_fraction=0.2,
                seed=0,
                min_support=3,
            )

            summary_path = out_dir / "register_pilot_summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(summary_path).st_mode), 0o600)

            # Required metadata & gate invariants
            self.assertEqual(
                summary["basis"],
                "LLM-built / public-OOD provisional (no expert judgment, not a G-06 gate verdict)",
            )
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertIs(summary["g06_gate_passed"], False)
            self.assertIs(summary["register_fit_default_off"], True)
            self.assertIn("gq_leases", summary)
            self.assertIn("artifacts", summary)
            self.assertEqual(len(summary["artifacts"]["rewrites_jsonl"]["sha256"]), 64)
            self.assertEqual(len(summary["artifacts"]["rewrite_vectors_jsonl"]["sha256"]), 64)

            # RG-04 features present, no aggregate score
            rg04 = summary["rg04_features"]
            self.assertEqual(
                set(rg04["features"].keys()),
                {"words", "hedges", "passive", "numbers", "connectives"},
            )
            self.assertIsNotNone(rg04["features"]["hedges"]["cohens_d"])

            # RG-01/RG-05 held-out separation & I6 default-OFF
            rg01 = summary["rg01_rg05_profile"]
            self.assertTrue(rg01["zero_doc_leakage"])
            self.assertGreater(
                rg01["held_out_llm_distance"]["mean"],
                rg01["held_out_corpus_distance"]["mean"],
            )
            self.assertTrue(rg01["emit_register_signal_default_off_verified"])
            self.assertEqual(rg01["emit_register_signal_emitted_default"], 0)

            # RG-03 classifier held-out metrics & I6 default-OFF
            rg03 = summary["rg03_classifier"]
            self.assertTrue(rg03["zero_doc_leakage"])
            for kind in ("logreg", "mlp"):
                self.assertGreater(rg03[kind]["held_out"]["macro_f1"], 0.9)
                self.assertGreater(rg03[kind]["held_out"]["roc_auc"], 0.9)
                self.assertTrue(rg03[kind]["emit_classifier_signal_default_off_verified"])
                self.assertEqual(rg03[kind]["emit_classifier_signal_emitted_default"], 0)

            # Counts-only guarantee: ZERO raw sentence or rewrite text in summary JSON
            raw_summary = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("SENTTOKEN_", raw_summary)
            self.assertNotIn("This plain version notes", raw_summary)

            # I8 guarantee: zero banned words in any key
            def _check_keys(obj: object) -> None:
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        for banned in BANNED_WORDS:
                            self.assertNotIn(banned, str(k).lower())
                        _check_keys(v)
                elif isinstance(obj, list):
                    for item in obj:
                        _check_keys(item)

            _check_keys(summary)

            # I2 cross-level enforcement check
            records = list(load_rewrites(out_dir / "rewrites.jsonl"))
            with self.assertRaises(CrossLevelError):
                list(to_register_examples(records, lambda _t: [1.0, 0.0], level="block"))
            prof = build_genre_profile(
                [
                    StyleSample(
                        document_id="d1",
                        genre="g",
                        move="m",
                        level="sentence",
                        vector=(1.0, 0.0),
                    )
                ],
                genre="g",
                level="sentence",
            )
            with self.assertRaises(CrossLevelError):
                assess_register_fit(
                    prof, node_id="n1", level="block", move="m", vector=(1.0, 0.0)
                )

    def test_cli_evaluate_and_error_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Refusing invalid output path exits with 2
            rc = main(
                [
                    "evaluate",
                    "--out",
                    str(tmp_path / "output" / "private_bad"),
                    "--distill-dir",
                    str(tmp_path / "output" / "distill"),
                ]
            )
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
