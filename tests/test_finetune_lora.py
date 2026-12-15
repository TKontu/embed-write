"""Tests for service.finetune_lora (FT-02, LoRA training job with pinned config, gate G-10)."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import stat
import tempfile
import unittest
from pathlib import Path

from scripts import lint_no_aggregate
from service.finetune_dataset import CorpusExample, build_finetune_dataset
from service.finetune_leakage import LeakageConfig
from service.finetune_lora import (
    G10_GATE,
    AdapterArtifact,
    DatasetManifestSummary,
    DigestMismatchError,
    EpochMetric,
    GateNotPassedError,
    LoRAConfig,
    LoRAJobPlan,
    LoRARunManifest,
    LoraTrainerBackend,
    TrainerResult,
    TrainerUnavailableError,
    compute_config_sha256,
    hash_model_path,
    prepare_lora_job,
    run_lora_job,
)


def _write_gate(results_dir: Path, gate_id: str, verdict: str) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{gate_id}.md"
    path.write_text(f"# {gate_id}\n\n## Verdict\n\n{verdict}\n", encoding="utf-8")
    return path


def _build_fixture(
    root: Path,
    *,
    gate_verdict: str | None = "passed",
    model_as_dir: bool = False,
) -> dict[str, Path | str]:
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    if gate_verdict is not None:
        _write_gate(results_dir, G10_GATE, gate_verdict)

    dataset_dir = root / "dataset"
    examples = [
        CorpusExample(
            document_id="doc-alpha",
            genre="technical_report",
            section_type="methods",
            move="state_protocol",
            prompt="PRIVATE_TRAIN_PROMPT_SENTINEL_101: Describe the sampling interval.",
            completion="PRIVATE_TRAIN_COMPLETION_SENTINEL_202: Measurements were logged every six minutes across northern stations.",
        ),
        CorpusExample(
            document_id="doc-beta",
            genre="technical_report",
            section_type="results",
            move="report_finding",
            prompt="PRIVATE_TRAIN_PROMPT_SENTINEL_303: Summarize thermal stability.",
            completion="PRIVATE_TRAIN_COMPLETION_SENTINEL_404: Core readings remained steady throughout the winter window.",
        ),
        CorpusExample(
            document_id="doc-gamma",
            genre="technical_report",
            section_type="discussion",
            move="state_limit",
            prompt="PRIVATE_EVAL_PROMPT_SENTINEL_505: State the boundary condition.",
            completion="PRIVATE_EVAL_COMPLETION_SENTINEL_606: Sensor drift above fifty degrees was not observed.",
        ),
    ]
    build_finetune_dataset(
        corpus_examples=examples,
        out_dir=dataset_dir,
        eval_fraction=0.34,
        seed=7,
        results_dir=results_dir,
        require_gate=False,
    )

    if model_as_dir:
        model_path = root / "base-model-dir"
        (model_path / "sub").mkdir(parents=True, exist_ok=True)
        (model_path / "config.json").write_text('{"arch": "synthetic"}\n', encoding="utf-8")
        (model_path / "sub" / "weights.bin").write_bytes(b"\x00\x01\x02synthetic-weights-payload")
    else:
        model_path = root / "base-model.bin"
        model_path.write_bytes(b"synthetic-local-base-model-weights-v1")

    model_sha = hash_model_path(model_path)
    return {
        "results_dir": results_dir,
        "dataset_dir": dataset_dir,
        "manifest_path": dataset_dir / "manifest.json",
        "model_path": model_path,
        "model_sha256": model_sha,
        "output_dir": root / "job-output",
    }


def _make_config(fixture: dict[str, Path | str], **overrides: object) -> LoRAConfig:
    kwargs: dict[str, object] = {
        "base_model_id": "local/synthetic-7b",
        "base_model_path": fixture["model_path"],
        "base_model_sha256": fixture["model_sha256"],
        "dataset_manifest_path": fixture["manifest_path"],
        "rank": 16,
        "alpha": 32,
        "dropout": 0.05,
        "target_modules": ("q_proj", "v_proj"),
        "learning_rate": 2e-4,
        "num_epochs": 2,
        "batch_size": 4,
        "gradient_accumulation_steps": 2,
        "max_seq_len": 1024,
        "seed": 42,
        "bf16": True,
        "fp16": False,
        "require_gate": True,
        "results_dir": fixture["results_dir"],
        "run_leakage_check": True,
    }
    kwargs.update(overrides)
    return LoRAConfig(**kwargs)  # type: ignore[arg-type]


class _FakeTrainerBackend:
    """Deterministic synthetic backend satisfying LoraTrainerBackend."""

    def __init__(self) -> None:
        self.calls: list[LoRAJobPlan] = []

    def train(self, plan: LoRAJobPlan) -> TrainerResult:
        self.calls.append(plan)
        adapter_dir = plan.output_dir / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({"r": plan.config.rank, "alpha": plan.config.alpha}, sort_keys=True),
            encoding="utf-8",
        )
        (adapter_dir / "adapter_model.safetensors").write_bytes(
            f"synthetic-adapter-{plan.job_id}".encode("utf-8")
        )
        metrics = tuple(
            EpochMetric(
                epoch=ep,
                train_loss=round(1.0 / ep, 4),
                eval_loss=round(1.1 / ep, 4),
                steps=ep * 10,
            )
            for ep in range(1, plan.config.num_epochs + 1)
        )
        return TrainerResult(
            adapter_dir=adapter_dir,
            epoch_metrics=metrics,
            backend_name="synthetic-local-lora",
            backend_version="0.1.0",
        )


class TestFinetuneLoraGateAndConfig(unittest.TestCase):
    def test_gate_g10_refused_before_touching_disk_when_missing_or_not_passed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = _build_fixture(root, gate_verdict=None)
            config = _make_config(fixture, require_gate=True)
            out_dir = Path(fixture["output_dir"])
            backend = _FakeTrainerBackend()

            with self.assertRaises(GateNotPassedError):
                prepare_lora_job(config, out_dir)
            self.assertFalse(out_dir.exists())

            with self.assertRaises(GateNotPassedError):
                run_lora_job(config, out_dir, backend=backend, dry_run=False)
            self.assertFalse(out_dir.exists())
            self.assertEqual(backend.calls, [])

            # Non-passed verdict still refuses
            _write_gate(Path(fixture["results_dir"]), G10_GATE, "failed — leakage observed")
            with self.assertRaises(GateNotPassedError):
                run_lora_job(config, out_dir, dry_run=True)
            self.assertFalse(out_dir.exists())

    def test_gate_g10_allows_opt_in_false_and_passed_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = _build_fixture(root, gate_verdict=None)
            out_opt_in = root / "out-opt-in"
            cfg_opt_in = _make_config(fixture, require_gate=False)
            plan = prepare_lora_job(cfg_opt_in, out_opt_in)
            self.assertIsInstance(plan, LoRAJobPlan)
            self.assertFalse(plan.gate_checked)
            self.assertFalse(plan.gate_passed)
            self.assertFalse(out_opt_in.exists())

            _write_gate(Path(fixture["results_dir"]), G10_GATE, "passed — blind preference met")
            cfg_gated = _make_config(fixture, require_gate=True)
            plan_passed = prepare_lora_job(cfg_gated, root / "out-gated")
            self.assertTrue(plan_passed.gate_checked)
            self.assertTrue(plan_passed.gate_passed)

    def test_config_validation_rejects_invalid_hyperparameters_and_remote_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _build_fixture(Path(tmp))
            bad_cases: list[dict[str, object]] = [
                {"base_model_id": ""},
                {"base_model_id": "   "},
                {"base_model_path": "https://huggingface.co/org/model"},
                {"base_model_path": "hf://org/model"},
                {"base_model_path": "s3://bucket/model"},
                {"base_model_path": "file:///tmp/model"},
                {"base_model_path": "//remote-host/share/model"},
                {"dataset_manifest_path": "https://example.com/manifest.json"},
                {"results_dir": "http://127.0.0.1:9000/results"},
                {"base_model_sha256": ""},
                {"base_model_sha256": "not-a-sha256"},
                {"base_model_sha256": "a" * 63},
                {"rank": 0},
                {"rank": -4},
                {"rank": True},
                {"alpha": 0},
                {"alpha": -1.0},
                {"alpha": float("nan")},
                {"alpha": float("inf")},
                {"dropout": -0.01},
                {"dropout": 1.0},
                {"dropout": 1.5},
                {"dropout": float("nan")},
                {"dropout": True},
                {"target_modules": ()},
                {"target_modules": "q_proj"},
                {"target_modules": ("q_proj", "")},
                {"target_modules": ("q_proj", "q_proj")},
                {"learning_rate": 0.0},
                {"learning_rate": -1e-4},
                {"learning_rate": float("inf")},
                {"num_epochs": 0},
                {"num_epochs": -1},
                {"batch_size": 0},
                {"gradient_accumulation_steps": 0},
                {"max_seq_len": 0},
                {"seed": True},
                {"bf16": True, "fp16": True},
                {"bf16": "yes"},
                {"require_gate": 1},
                {"run_leakage_check": "true"},
            ]
            for overrides in bad_cases:
                with self.subTest(overrides=overrides):
                    with self.assertRaises((ValueError, TypeError)):
                        _make_config(fixture, **overrides)

            # Frozen dataclass rejects mutation
            cfg = _make_config(fixture)
            with self.assertRaises(dataclasses.FrozenInstanceError):
                cfg.rank = 32  # type: ignore[misc]


class TestFinetuneLoraVerificationAndDeterminism(unittest.TestCase):
    def test_streaming_sha256_verification_for_model_file_and_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Single file model
            fix_file = _build_fixture(root / "file_case", model_as_dir=False)
            cfg_file = _make_config(fix_file)
            plan_file = prepare_lora_job(cfg_file, fix_file["output_dir"])
            self.assertEqual(plan_file.base_model_sha256, fix_file["model_sha256"])

            # Directory model
            fix_dir = _build_fixture(root / "dir_case", model_as_dir=True)
            cfg_dir = _make_config(fix_dir)
            plan_dir = prepare_lora_job(cfg_dir, fix_dir["output_dir"])
            self.assertEqual(plan_dir.base_model_sha256, fix_dir["model_sha256"])

            # Wrong base_model_sha256 raises DigestMismatchError
            wrong_sha = "0" * 64 if fix_dir["model_sha256"] != "0" * 64 else "1" * 64
            with self.assertRaises(DigestMismatchError):
                prepare_lora_job(_make_config(fix_dir, base_model_sha256=wrong_sha), fix_dir["output_dir"])

            # Missing model path raises FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                prepare_lora_job(
                    _make_config(fix_file, base_model_path=root / "does-not-exist.bin"),
                    fix_file["output_dir"],
                )

            # Empty directory raises ValueError
            empty_dir = root / "empty-model-dir"
            empty_dir.mkdir()
            with self.assertRaises(ValueError):
                hash_model_path(empty_dir)

    def test_ft01_manifest_and_split_digest_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = _build_fixture(root)
            manifest_path = Path(fixture["manifest_path"])
            dataset_dir = Path(fixture["dataset_dir"])

            # Corrupt train.jsonl -> DigestMismatchError
            train_path = dataset_dir / "train.jsonl"
            original_train = train_path.read_bytes()
            train_path.write_bytes(original_train + b'{"tampered": true}\n')
            with self.assertRaises(DigestMismatchError):
                prepare_lora_job(_make_config(fixture), fixture["output_dir"])
            train_path.write_bytes(original_train)

            # Corrupt eval.jsonl -> DigestMismatchError
            eval_path = dataset_dir / "eval.jsonl"
            original_eval = eval_path.read_bytes()
            eval_path.write_bytes(original_eval + b'{"tampered": true}\n')
            with self.assertRaises(DigestMismatchError):
                prepare_lora_job(_make_config(fixture), fixture["output_dir"])
            eval_path.write_bytes(original_eval)

            # Overlapping train/eval documents in manifest -> ValueError
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            overlap_data = dict(manifest_data)
            overlap_data["eval_documents"] = list(manifest_data["train_documents"][:1])
            manifest_path.write_text(json.dumps(overlap_data), encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_lora_job(_make_config(fixture), fixture["output_dir"])

            # Corrupt JSON in manifest -> ValueError
            manifest_path.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_lora_job(_make_config(fixture), fixture["output_dir"])

    def test_deterministic_config_sha256_and_job_id_and_no_disk_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fix_a = _build_fixture(root / "a")
            fix_b = _build_fixture(root / "b")
            cfg_a = _make_config(fix_a)
            cfg_b = _make_config(fix_b)

            self.assertEqual(compute_config_sha256(cfg_a), compute_config_sha256(cfg_b))
            out_a = Path(fix_a["output_dir"])
            out_b = Path(fix_b["output_dir"])
            plan_a = prepare_lora_job(cfg_a, out_a)
            plan_b = prepare_lora_job(cfg_b, out_b)

            self.assertEqual(plan_a.config_sha256, plan_b.config_sha256)
            self.assertEqual(plan_a.job_id, plan_b.job_id)
            self.assertFalse(out_a.exists())
            self.assertFalse(out_b.exists())
            self.assertIsInstance(plan_a.dataset, DatasetManifestSummary)

            # Changing any hyperparameter changes config_sha256 and job_id
            cfg_diff = _make_config(fix_a, rank=8)
            plan_diff = prepare_lora_job(cfg_diff, out_a)
            self.assertNotEqual(plan_a.config_sha256, plan_diff.config_sha256)
            self.assertNotEqual(plan_a.job_id, plan_diff.job_id)


class TestFinetuneLoraExecutionAndLeakage(unittest.TestCase):
    def test_dry_run_persists_atomic_0600_config_and_manifest_without_calling_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _build_fixture(Path(tmp))
            cfg = _make_config(fixture)
            out_dir = Path(fixture["output_dir"])
            backend = _FakeTrainerBackend()

            manifest = run_lora_job(cfg, out_dir, backend=backend, dry_run=True)
            self.assertIsInstance(manifest, LoRARunManifest)
            self.assertEqual(manifest.status, "dry_run")
            self.assertTrue(manifest.dry_run)
            self.assertEqual(manifest.backend_name, "dry_run")
            self.assertEqual(manifest.epoch_metrics, ())
            self.assertEqual(manifest.adapter_artifacts, ())
            self.assertFalse(manifest.leakage_checked)
            self.assertIsNone(manifest.leakage_report)
            self.assertEqual(backend.calls, [])

            cfg_file = out_dir / "lora_config.json"
            man_file = out_dir / "run_manifest.json"
            self.assertTrue(cfg_file.is_file())
            self.assertTrue(man_file.is_file())
            self.assertEqual(stat.S_IMODE(cfg_file.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(man_file.stat().st_mode), 0o600)

            # No leftover temp files
            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["lora_config.json", "run_manifest.json"])

            saved_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            saved_man = json.loads(man_file.read_text(encoding="utf-8"))
            self.assertEqual(saved_cfg["config_sha256"], manifest.config_sha256)
            self.assertEqual(saved_man["job_id"], manifest.job_id)
            self.assertEqual(saved_man["status"], "dry_run")

    def test_backend_protocol_and_callable_record_metrics_and_adapter_digests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = _build_fixture(root)
            cfg = _make_config(fixture)
            out_dir = Path(fixture["output_dir"])
            backend = _FakeTrainerBackend()
            self.assertIsInstance(backend, LoraTrainerBackend)

            manifest = run_lora_job(cfg, out_dir, backend=backend, dry_run=False)
            self.assertEqual(len(backend.calls), 1)
            self.assertEqual(manifest.status, "completed")
            self.assertFalse(manifest.dry_run)
            self.assertEqual(manifest.backend_name, "synthetic-local-lora")
            self.assertEqual(manifest.backend_version, "0.1.0")
            self.assertEqual(len(manifest.epoch_metrics), 2)
            self.assertEqual(manifest.epoch_metrics[0].epoch, 1)
            self.assertEqual(manifest.epoch_metrics[1].epoch, 2)

            artifact_map = {a.relative_path: a for a in manifest.adapter_artifacts}
            self.assertEqual(sorted(artifact_map), ["adapter_config.json", "adapter_model.safetensors"])
            for rel, art in artifact_map.items():
                self.assertIsInstance(art, AdapterArtifact)
                raw = (out_dir / "adapter" / rel).read_bytes()
                self.assertEqual(art.sha256, hashlib.sha256(raw).hexdigest())
                self.assertEqual(art.size_bytes, len(raw))

            # Plain callable backend also works
            out_dir_2 = root / "job-output-callable"
            manifest_2 = run_lora_job(cfg, out_dir_2, backend=backend.train, dry_run=False)
            self.assertEqual(manifest_2.status, "completed")
            self.assertEqual(manifest_2.job_id, manifest.job_id)

    def test_post_training_ft03_leakage_hook_and_privacy_guarantee(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = _build_fixture(root)
            cfg = _make_config(fixture, run_leakage_check=True)
            out_dir = Path(fixture["output_dir"])
            backend = _FakeTrainerBackend()

            # Read an actual train record so we can construct a guaranteed verbatim overlap
            train_lines = (Path(fixture["dataset_dir"]) / "train.jsonl").read_text(encoding="utf-8").splitlines()
            first_train = json.loads(train_lines[0])
            leaking_candidate = f"CANDIDATE_SENTINEL_909: {first_train['completion']}"
            clean_candidate = "CANDIDATE_CLEAN_SENTINEL_808: Independent aquatic observations showed minimal variance."

            manifest = run_lora_job(
                cfg,
                out_dir,
                backend=backend,
                dry_run=False,
                leakage_candidates=[clean_candidate, leaking_candidate],
                leakage_config=LeakageConfig(ngram_words=6, min_sentence_words=4),
            )
            self.assertTrue(manifest.leakage_checked)
            self.assertIsNotNone(manifest.leakage_report)
            assert manifest.leakage_report is not None
            self.assertEqual(manifest.leakage_report["candidate_count"], 2)
            self.assertEqual(manifest.leakage_report["leaked_count"], 1)
            self.assertEqual(manifest.leakage_report["clean_count"], 1)
            self.assertFalse(manifest.leakage_report["passed"])

            # Privacy guarantee: zero raw training or candidate text in written JSON files
            written_text = (
                (out_dir / "lora_config.json").read_text(encoding="utf-8")
                + "\n"
                + (out_dir / "run_manifest.json").read_text(encoding="utf-8")
            )
            for sentinel in (
                "PRIVATE_TRAIN_PROMPT_SENTINEL_101",
                "PRIVATE_TRAIN_COMPLETION_SENTINEL_202",
                "PRIVATE_TRAIN_PROMPT_SENTINEL_303",
                "PRIVATE_TRAIN_COMPLETION_SENTINEL_404",
                "PRIVATE_EVAL_PROMPT_SENTINEL_505",
                "PRIVATE_EVAL_COMPLETION_SENTINEL_606",
                "CANDIDATE_SENTINEL_909",
                "CANDIDATE_CLEAN_SENTINEL_808",
                "northern stations",
            ):
                self.assertNotIn(sentinel, written_text)

            # run_leakage_check=False skips leakage check even when candidates supplied
            cfg_no_leak = _make_config(fixture, run_leakage_check=False)
            manifest_no_leak = run_lora_job(
                cfg_no_leak,
                root / "out-no-leak",
                dry_run=True,
                leakage_candidates=[leaking_candidate],
            )
            self.assertFalse(manifest_no_leak.leakage_checked)
            self.assertIsNone(manifest_no_leak.leakage_report)

    def test_default_backend_none_raises_trainer_unavailable_without_touching_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _build_fixture(Path(tmp))
            cfg = _make_config(fixture)
            out_dir = Path(fixture["output_dir"])

            with self.assertRaises(TrainerUnavailableError) as ctx:
                run_lora_job(cfg, out_dir, backend=None, dry_run=False)
            self.assertFalse(out_dir.exists())
            msg = str(ctx.exception).lower()
            self.assertTrue("peft" in msg or "transformers" in msg or "torch" in msg or "backend" in msg)

    def test_invariants_i8_no_aggregate_and_i9_stdlib_only_imports(self) -> None:
        module_path = Path(__file__).resolve().parent.parent / "service" / "finetune_lora.py"
        source = module_path.read_text(encoding="utf-8")

        # I8: zero findings from lint_no_aggregate
        self.assertEqual(lint_no_aggregate.findings(source, str(module_path)), [])

        # I9: zero network or third-party ML imports at module level
        forbidden = {
            "urllib",
            "http",
            "socket",
            "requests",
            "httpx",
            "aiohttp",
            "torch",
            "transformers",
            "peft",
            "accelerate",
            "bitsandbytes",
        }
        tree = ast.parse(source, filename=str(module_path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & forbidden, set())


if __name__ == "__main__":
    unittest.main()
