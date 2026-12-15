"""Tests for service.finetune_adapters (FT-04, adapter versioning & rollback, gate G-10)."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from scripts import lint_no_aggregate
from service.finetune_adapters import (
    DEFAULT_REGISTRY_FILENAME,
    G10_GATE,
    MODE_EXEMPLARS_CRITIC,
    MODE_LORA_ADAPTER,
    ActiveBackend,
    AdapterIntegrityError,
    AdapterRegistryError,
    AdapterRegistryState,
    AdapterVersion,
    GateNotPassedError,
    RegistryTransition,
    activate_adapter,
    load_registry,
    register_adapter,
    resolve_active_backend,
    rollback_to_exemplars_critic,
    rollback_to_version,
    verify_adapter_integrity,
)
from service.finetune_dataset import CorpusExample, build_finetune_dataset
from service.finetune_lora import (
    EpochMetric,
    LoRAConfig,
    LoRAJobPlan,
    TrainerResult,
    hash_model_path,
    run_lora_job,
)


_SENTINEL_CORPUS_TEXT = (
    "PRIVATE_CORPUS_SENTINEL_ALPHA_991: Measurements were logged every six minutes "
    "across northern stations during winter calibration."
)


def _write_gate(results_dir: Path, gate_id: str, verdict: str) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{gate_id}.md"
    path.write_text(f"# {gate_id}\n\n## Verdict\n\n{verdict}\n", encoding="utf-8")
    return path


class _SyntheticTrainerBackend:
    """Deterministic local trainer backend producing real FT-02 adapter artifacts."""

    def __init__(self, payload_tag: str = "v1") -> None:
        self.payload_tag = payload_tag

    def train(self, plan: LoRAJobPlan) -> TrainerResult:
        adapter_dir = plan.output_dir / "adapter"
        (adapter_dir / "nested").mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps(
                {"r": plan.config.rank, "alpha": plan.config.alpha, "tag": self.payload_tag},
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        (adapter_dir / "adapter_model.safetensors").write_bytes(
            f"synthetic-lora-weights-{self.payload_tag}-{plan.job_id}".encode("utf-8")
        )
        (adapter_dir / "nested" / "tokenizer_meta.json").write_text(
            json.dumps({"tag": self.payload_tag}, sort_keys=True),
            encoding="utf-8",
        )
        return TrainerResult(
            adapter_dir=adapter_dir,
            epoch_metrics=(
                EpochMetric(epoch=1, train_loss=0.82, eval_loss=0.89, steps=12),
                EpochMetric(epoch=2, train_loss=0.61, eval_loss=0.70, steps=24),
            ),
            backend_name="synthetic-local-lora",
            backend_version="0.1.0",
        )


def _build_ft02_run(
    root: Path,
    *,
    run_name: str = "run-1",
    payload_tag: str = "v1",
    seed: int = 42,
    dry_run: bool = False,
    leakage_candidates: list[str] | None = None,
) -> dict[str, Path]:
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = root / "dataset"
    if not (dataset_dir / "manifest.json").exists():
        examples = [
            CorpusExample(
                document_id="doc-alpha",
                genre="technical_report",
                section_type="methods",
                move="state_protocol",
                prompt="Describe the sampling interval.",
                completion=_SENTINEL_CORPUS_TEXT,
            ),
            CorpusExample(
                document_id="doc-beta",
                genre="technical_report",
                section_type="results",
                move="report_finding",
                prompt="Summarize thermal stability.",
                completion="PRIVATE_CORPUS_SENTINEL_BETA_992: Core readings remained steady.",
            ),
            CorpusExample(
                document_id="doc-gamma",
                genre="technical_report",
                section_type="discussion",
                move="state_limit",
                prompt="State the boundary condition.",
                completion="PRIVATE_CORPUS_SENTINEL_GAMMA_993: Sensor drift was not observed.",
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

    model_path = root / "base-model.bin"
    if not model_path.exists():
        model_path.write_bytes(b"synthetic-local-base-model-weights-v1")
    model_sha = hash_model_path(model_path)

    output_dir = root / run_name
    config = LoRAConfig(
        base_model_id="local/synthetic-7b",
        base_model_path=model_path,
        base_model_sha256=model_sha,
        dataset_manifest_path=dataset_dir / "manifest.json",
        rank=16,
        alpha=32,
        dropout=0.05,
        target_modules=("q_proj", "v_proj"),
        learning_rate=2e-4,
        num_epochs=2,
        batch_size=4,
        gradient_accumulation_steps=2,
        max_seq_len=1024,
        seed=seed,
        bf16=True,
        fp16=False,
        require_gate=False,
        results_dir=results_dir,
        run_leakage_check=True,
    )
    run_lora_job(
        config,
        output_dir,
        backend=None if dry_run else _SyntheticTrainerBackend(payload_tag=payload_tag),
        dry_run=dry_run,
        leakage_candidates=leakage_candidates,
    )
    return {
        "results_dir": results_dir,
        "output_dir": output_dir,
        "run_manifest_path": output_dir / "run_manifest.json",
        "adapter_dir": output_dir / "adapter",
        "registry_path": root / DEFAULT_REGISTRY_FILENAME,
    }


class TestAdapterRegistrationAndIntegrity(unittest.TestCase):
    def test_register_ft02_manifest_persists_0600_and_verifies_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _build_ft02_run(
                root,
                leakage_candidates=[
                    "Completely novel summary of experimental findings with zero overlap."
                ],
            )
            version = register_adapter(
                run["registry_path"],
                run["run_manifest_path"],
                version_id="adapter-v1",
                notes="first candidate",
            )
            self.assertIsInstance(version, AdapterVersion)
            self.assertTrue(dataclasses.is_dataclass(version))
            self.assertEqual(version.version_id, "adapter-v1")
            self.assertEqual(version.base_model_id, "local/synthetic-7b")
            self.assertEqual(version.adapter_path, run["adapter_dir"])
            self.assertEqual(version.run_manifest_path, run["run_manifest_path"])
            self.assertTrue(version.leakage_checked)
            self.assertTrue(version.leakage_clean)
            self.assertEqual(version.notes, "first candidate")
            self.assertEqual(
                set(version.artifact_sha256s.keys()),
                {
                    "adapter_config.json",
                    "adapter_model.safetensors",
                    "nested/tokenizer_meta.json",
                },
            )
            # Frozen dataclass + immutable artifact mapping
            with self.assertRaises(dataclasses.FrozenInstanceError):
                version.version_id = "mutated"  # type: ignore[misc]
            with self.assertRaises(TypeError):
                version.artifact_sha256s["x"] = "0" * 64  # type: ignore[index]

            self.assertTrue(verify_adapter_integrity(version))

            # Registry persisted with 0o600 permissions and default exemplars_critic mode
            mode_bits = stat.S_IMODE(run["registry_path"].stat().st_mode)
            self.assertEqual(mode_bits, 0o600)

            state = load_registry(run["registry_path"])
            self.assertIsInstance(state, AdapterRegistryState)
            self.assertEqual(state.mode, MODE_EXEMPLARS_CRITIC)
            self.assertIsNone(state.active_version_id)
            self.assertEqual(len(state.versions), 1)
            self.assertEqual(state.versions[0].version_id, "adapter-v1")
            self.assertEqual(len(state.history), 1)
            self.assertIsInstance(state.history[0], RegistryTransition)
            self.assertEqual(state.history[0].event, "register")
            self.assertEqual(state.history[0].version_id, "adapter-v1")
            self.assertEqual(state.history[0].mode, MODE_EXEMPLARS_CRITIC)

            # Privacy guarantee: zero raw corpus/training text in registry JSON
            raw_json = run["registry_path"].read_text(encoding="utf-8")
            self.assertNotIn("PRIVATE_CORPUS_SENTINEL_ALPHA_991", raw_json)
            self.assertNotIn("PRIVATE_CORPUS_SENTINEL_BETA_992", raw_json)
            self.assertNotIn("PRIVATE_CORPUS_SENTINEL_GAMMA_993", raw_json)

    def test_deterministic_version_id_and_duplicate_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _build_ft02_run(root)
            v_auto = register_adapter(run["registry_path"], run["run_manifest_path"])
            self.assertTrue(v_auto.version_id)

            # Re-registering the same manifest without a new version_id produces the same
            # deterministic ID and must be rejected as a duplicate.
            with self.assertRaises(AdapterRegistryError):
                register_adapter(run["registry_path"], run["run_manifest_path"])

            # Explicit duplicate version_id is also rejected.
            with self.assertRaises(AdapterRegistryError):
                register_adapter(
                    run["registry_path"],
                    run["run_manifest_path"],
                    version_id=v_auto.version_id,
                )

    def test_rejects_dry_run_manifest_and_missing_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dry = _build_ft02_run(root, run_name="dry-run", dry_run=True)
            with self.assertRaises(AdapterRegistryError):
                register_adapter(dry["registry_path"], dry["run_manifest_path"])
            self.assertFalse(dry["registry_path"].exists())

            # Manifest with empty adapter_artifacts list
            run = _build_ft02_run(root, run_name="empty-artifacts")
            payload = json.loads(run["run_manifest_path"].read_text(encoding="utf-8"))
            payload["adapter_artifacts"] = []
            run["run_manifest_path"].write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(AdapterRegistryError):
                register_adapter(run["registry_path"], run["run_manifest_path"])

    def test_rejects_remote_urls_and_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _build_ft02_run(root)

            for bad_url in (
                "https://example.com/run_manifest.json",
                "http://127.0.0.1:8080/manifest.json",
                "hf://org/adapter",
                "s3://bucket/adapter",
                "file:///tmp/manifest.json",
                "//remote-host/share/manifest.json",
            ):
                with self.subTest(bad_url=bad_url):
                    with self.assertRaises(AdapterRegistryError):
                        register_adapter(run["registry_path"], bad_url)
                    with self.assertRaises(AdapterRegistryError):
                        register_adapter(bad_url, run["run_manifest_path"])

            # Traversal in registry_path or run_manifest_path
            with self.assertRaises(AdapterRegistryError):
                register_adapter(root / ".." / "escape.json", run["run_manifest_path"])
            with self.assertRaises(AdapterRegistryError):
                register_adapter(run["registry_path"], root / ".." / "run_manifest.json")

            # Remote adapter_path in manifest
            manifest_data = json.loads(run["run_manifest_path"].read_text(encoding="utf-8"))
            manifest_data["adapter_path"] = "https://huggingface.co/org/lora-adapter"
            bad_manifest = root / "remote_adapter_manifest.json"
            bad_manifest.write_text(json.dumps(manifest_data), encoding="utf-8")
            with self.assertRaises(AdapterRegistryError):
                register_adapter(run["registry_path"], bad_manifest)

    def test_tampered_digest_missing_file_and_broken_symlink_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _build_ft02_run(root)
            version = register_adapter(
                run["registry_path"],
                run["run_manifest_path"],
                version_id="v-integrity",
            )
            self.assertTrue(verify_adapter_integrity(version))

            # 1. Tamper with adapter artifact bytes -> AdapterIntegrityError
            weights_file = run["adapter_dir"] / "adapter_model.safetensors"
            original_bytes = weights_file.read_bytes()
            weights_file.write_bytes(original_bytes + b"-tampered")
            with self.assertRaises(AdapterIntegrityError):
                verify_adapter_integrity(version)
            # Also rejected at registration time
            with self.assertRaises(AdapterIntegrityError):
                register_adapter(
                    root / "reg2.json",
                    run["run_manifest_path"],
                    version_id="v-tampered",
                )
            weights_file.write_bytes(original_bytes)
            self.assertTrue(verify_adapter_integrity(version))

            # 2. Broken symlink inside adapter directory -> AdapterIntegrityError
            broken_link = run["adapter_dir"] / "dangling.bin"
            os.symlink(root / "does-not-exist.bin", broken_link)
            with self.assertRaises(AdapterIntegrityError):
                verify_adapter_integrity(version)
            with self.assertRaises(AdapterIntegrityError):
                register_adapter(
                    root / "reg3.json",
                    run["run_manifest_path"],
                    version_id="v-broken-link",
                )
            broken_link.unlink()
            self.assertTrue(verify_adapter_integrity(version))

            # 3. Symlink escaping adapter_dir to a real file outside -> AdapterIntegrityError
            outside_file = root / "outside-secret.txt"
            outside_file.write_text("outside", encoding="utf-8")
            escape_link = run["adapter_dir"] / "escape.txt"
            os.symlink(outside_file, escape_link)
            with self.assertRaises(AdapterIntegrityError):
                verify_adapter_integrity(version)
            escape_link.unlink()
            self.assertTrue(verify_adapter_integrity(version))

            # 4. Missing pinned artifact -> AdapterIntegrityError
            weights_file.unlink()
            with self.assertRaises(AdapterIntegrityError):
                verify_adapter_integrity(version)

    def test_leakage_flags_and_registry_error_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Leakage unchecked -> leakage_clean is None
            run_unchecked = _build_ft02_run(
                root, run_name="run-unchecked", leakage_candidates=None
            )
            v_unchecked = register_adapter(
                run_unchecked["registry_path"],
                run_unchecked["run_manifest_path"],
                version_id="v-unchecked",
            )
            self.assertFalse(v_unchecked.leakage_checked)
            self.assertIsNone(v_unchecked.leakage_clean)

            # Leakage checked with verbatim overlap -> leakage_clean is False
            run_leaked = _build_ft02_run(
                root,
                run_name="run-leaked",
                seed=99,
                leakage_candidates=[_SENTINEL_CORPUS_TEXT],
            )
            v_leaked = register_adapter(
                run_leaked["registry_path"],
                run_leaked["run_manifest_path"],
                version_id="v-leaked",
            )
            self.assertTrue(v_leaked.leakage_checked)
            self.assertFalse(v_leaked.leakage_clean)

            # Corrupt registry JSON raises AdapterRegistryError
            corrupt_reg = root / "corrupt_registry.json"
            corrupt_reg.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(AdapterRegistryError):
                load_registry(corrupt_reg)

            # Unknown version_id on activate_adapter and rollback_to_version
            _write_gate(run_unchecked["results_dir"], G10_GATE, "passed")
            with self.assertRaises(AdapterRegistryError):
                activate_adapter(
                    run_unchecked["registry_path"],
                    "does-not-exist",
                    require_gate=True,
                    results_dir=run_unchecked["results_dir"],
                )
            with self.assertRaises(AdapterRegistryError):
                rollback_to_version(
                    run_unchecked["registry_path"],
                    "does-not-exist",
                    require_gate=True,
                    results_dir=run_unchecked["results_dir"],
                )

            # AdapterRegistryState invariants
            with self.assertRaises(AdapterRegistryError):
                AdapterRegistryState(
                    mode=MODE_EXEMPLARS_CRITIC,
                    active_version_id="v-unchecked",
                    versions=(v_unchecked,),
                )
            with self.assertRaises(AdapterRegistryError):
                AdapterRegistryState(
                    mode=MODE_LORA_ADAPTER,
                    active_version_id="unknown-id",
                    versions=(v_unchecked,),
                )


class TestGateEnforcementRollbackAndResolver(unittest.TestCase):
    def test_activate_adapter_enforces_g10_before_mutating_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _build_ft02_run(root)
            register_adapter(
                run["registry_path"], run["run_manifest_path"], version_id="v1"
            )
            before_bytes = run["registry_path"].read_bytes()

            # Missing G-10.md -> GateNotPassedError without mutating registry
            with self.assertRaises(GateNotPassedError):
                activate_adapter(
                    run["registry_path"],
                    "v1",
                    require_gate=True,
                    results_dir=run["results_dir"],
                )
            self.assertEqual(run["registry_path"].read_bytes(), before_bytes)

            # Non-passed G-10.md -> GateNotPassedError without mutating registry
            _write_gate(run["results_dir"], G10_GATE, "failed — leakage detected")
            with self.assertRaises(GateNotPassedError):
                activate_adapter(
                    run["registry_path"],
                    "v1",
                    require_gate=True,
                    results_dir=run["results_dir"],
                )
            self.assertEqual(run["registry_path"].read_bytes(), before_bytes)

            # require_gate=False allows opt-in activation for testing
            active_opt_in = activate_adapter(
                run["registry_path"],
                "v1",
                require_gate=False,
                results_dir=run["results_dir"],
                reason="offline test",
            )
            self.assertEqual(active_opt_in.mode, MODE_LORA_ADAPTER)
            self.assertIsNotNone(active_opt_in.version)
            self.assertEqual(active_opt_in.version.version_id, "v1")
            self.assertIsNone(active_opt_in.fallback_reason)

            # Passed G-10.md allows gated activation
            _write_gate(run["results_dir"], G10_GATE, "passed — blind review positive")
            active_gated = activate_adapter(
                run["registry_path"],
                "v1",
                require_gate=True,
                results_dir=run["results_dir"],
                reason="G-10 passed",
            )
            self.assertEqual(active_gated.mode, MODE_LORA_ADAPTER)
            self.assertEqual(active_gated.version.version_id, "v1")
            self.assertEqual(stat.S_IMODE(run["registry_path"].stat().st_mode), 0o600)

    def test_unconditional_rollback_to_exemplars_critic_never_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _build_ft02_run(root)
            _write_gate(run["results_dir"], G10_GATE, "passed")
            register_adapter(
                run["registry_path"], run["run_manifest_path"], version_id="v1"
            )
            activate_adapter(
                run["registry_path"],
                "v1",
                require_gate=True,
                results_dir=run["results_dir"],
            )

            # Revoke G-10 gate AND delete/corrupt all adapter files on disk
            (run["results_dir"] / f"{G10_GATE}.md").unlink()
            for p in list(run["adapter_dir"].rglob("*")):
                if p.is_file():
                    p.unlink()

            # Rollback to exemplars + critic MUST still succeed unconditionally!
            backend = rollback_to_exemplars_critic(
                run["registry_path"], reason="emergency rollback"
            )
            self.assertIsInstance(backend, ActiveBackend)
            self.assertEqual(backend.mode, MODE_EXEMPLARS_CRITIC)
            self.assertIsNone(backend.version)
            self.assertIsNone(backend.fallback_reason)

            state = load_registry(run["registry_path"])
            self.assertEqual(state.mode, MODE_EXEMPLARS_CRITIC)
            self.assertIsNone(state.active_version_id)
            self.assertEqual(state.history[-1].event, "rollback")
            self.assertEqual(state.history[-1].mode, MODE_EXEMPLARS_CRITIC)
            self.assertEqual(state.history[-1].reason, "emergency rollback")
            self.assertEqual(stat.S_IMODE(run["registry_path"].stat().st_mode), 0o600)

            # Even on a non-existent registry, rollback_to_exemplars_critic succeeds cleanly
            fresh_reg = root / "fresh_registry.json"
            fresh_backend = rollback_to_exemplars_critic(fresh_reg, reason="init default")
            self.assertEqual(fresh_backend.mode, MODE_EXEMPLARS_CRITIC)
            self.assertIsNone(fresh_backend.version)
            self.assertTrue(fresh_reg.is_file())

    def test_rollback_to_previous_version_enforces_gate_and_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run1 = _build_ft02_run(root, run_name="run-1", payload_tag="v1", seed=1)
            run2 = _build_ft02_run(root, run_name="run-2", payload_tag="v2", seed=2)
            reg = run1["registry_path"]
            results_dir = run1["results_dir"]
            _write_gate(results_dir, G10_GATE, "passed")

            register_adapter(reg, run1["run_manifest_path"], version_id="v1")
            register_adapter(reg, run2["run_manifest_path"], version_id="v2")
            activate_adapter(reg, "v2", require_gate=True, results_dir=results_dir)

            # Revoke gate -> rollback_to_version must refuse before mutating disk
            _write_gate(results_dir, G10_GATE, "failed")
            before_bytes = reg.read_bytes()
            with self.assertRaises(GateNotPassedError):
                rollback_to_version(reg, "v1", require_gate=True, results_dir=results_dir)
            self.assertEqual(reg.read_bytes(), before_bytes)

            # Restore gate, tamper v1 -> AdapterIntegrityError without mutating disk
            _write_gate(results_dir, G10_GATE, "passed")
            v1_weights = run1["adapter_dir"] / "adapter_model.safetensors"
            orig = v1_weights.read_bytes()
            v1_weights.write_bytes(b"corrupted")
            with self.assertRaises(AdapterIntegrityError):
                rollback_to_version(reg, "v1", require_gate=True, results_dir=results_dir)
            self.assertEqual(reg.read_bytes(), before_bytes)

            # Restore v1 -> rollback_to_version succeeds
            v1_weights.write_bytes(orig)
            rolled = rollback_to_version(
                reg,
                "v1",
                require_gate=True,
                results_dir=results_dir,
                reason="revert to v1",
            )
            self.assertEqual(rolled.mode, MODE_LORA_ADAPTER)
            self.assertEqual(rolled.version.version_id, "v1")
            state = load_registry(reg)
            self.assertEqual(state.active_version_id, "v1")
            self.assertEqual(state.history[-1].event, "rollback")
            self.assertEqual(state.history[-1].version_id, "v1")
            self.assertEqual(state.history[-1].reason, "revert to v1")

    def test_resolve_active_backend_safe_fallback_on_missing_gate_revoked_or_tampered(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _build_ft02_run(root)
            reg = run["registry_path"]
            results_dir = run["results_dir"]

            # Non-existent registry -> exemplars_critic without creating file
            default_backend = resolve_active_backend(
                reg, require_gate=True, results_dir=results_dir
            )
            self.assertEqual(default_backend.mode, MODE_EXEMPLARS_CRITIC)
            self.assertIsNone(default_backend.version)
            self.assertIsNone(default_backend.fallback_reason)
            self.assertFalse(reg.exists())

            # Register and activate with passed gate
            _write_gate(results_dir, G10_GATE, "passed")
            register_adapter(reg, run["run_manifest_path"], version_id="v1")
            activate_adapter(reg, "v1", require_gate=True, results_dir=results_dir)

            live = resolve_active_backend(reg, require_gate=True, results_dir=results_dir)
            self.assertEqual(live.mode, MODE_LORA_ADAPTER)
            self.assertEqual(live.version.version_id, "v1")
            self.assertIsNone(live.fallback_reason)

            # Gate revoked -> safe fallback to exemplars_critic with fallback_reason
            _write_gate(results_dir, G10_GATE, "failed")
            gate_fb = resolve_active_backend(reg, require_gate=True, results_dir=results_dir)
            self.assertEqual(gate_fb.mode, MODE_EXEMPLARS_CRITIC)
            self.assertIsNone(gate_fb.version)
            self.assertIsNotNone(gate_fb.fallback_reason)
            self.assertIn("G-10", gate_fb.fallback_reason)

            # Gate passed again, but adapter tampered on disk -> safe fallback
            _write_gate(results_dir, G10_GATE, "passed")
            (run["adapter_dir"] / "adapter_model.safetensors").write_bytes(b"corrupted-bytes")
            tamper_fb = resolve_active_backend(
                reg, require_gate=True, results_dir=results_dir
            )
            self.assertEqual(tamper_fb.mode, MODE_EXEMPLARS_CRITIC)
            self.assertIsNone(tamper_fb.version)
            self.assertIsNotNone(tamper_fb.fallback_reason)
            self.assertIn("integrity", tamper_fb.fallback_reason.lower())


class TestInvariantsI8AndI9(unittest.TestCase):
    def test_no_aggregate_score_and_stdlib_local_only(self) -> None:
        module_path = Path("service/finetune_adapters.py")
        source = module_path.read_text(encoding="utf-8")

        # I8: zero findings from scripts/lint_no_aggregate.py
        self.assertEqual(lint_no_aggregate.findings(source, str(module_path)), [])

        # I9: zero network/HTTP/third-party imports
        forbidden_roots = {
            "urllib",
            "http",
            "socket",
            "requests",
            "httpx",
            "aiohttp",
            "torch",
            "transformers",
            "peft",
            "huggingface_hub",
            "openai",
        }
        tree = ast.parse(source, filename=str(module_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    self.assertNotIn(root_mod, forbidden_roots)
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                self.assertNotIn(root_mod, forbidden_roots)


if __name__ == "__main__":
    unittest.main()
