"""Tests for service.workbench_launcher (R313/A868 Stage-1 Workbench Launcher)."""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import quote

import numpy as np

from analysis.classifier_head import LogisticRegression
from analysis.label_precedence import resolve_labels
from analysis.label_store import CandidateLabelStore
from analysis.onnx_export import export_onnx
from analysis.signals import BANNED_WORDS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _export_tiny_onnx(path: Path, dim: int = 16) -> Path:
    """Export a tiny deterministic ONNX move classifier for CPU loopback tests."""
    rng = np.random.default_rng(11)
    labels = [
        "provide_background_or_context",
        "report_finding_or_observation",
        "state_limitation_or_caveat",
    ]
    rows: list[tuple[str, str, str, str]] = []
    vectors: dict[str, list[float]] = {}
    idx_counter = 0
    for idx, label in enumerate(labels):
        center = np.zeros(dim, dtype=np.float64)
        center[idx] = 1.0
        for _ in range(6):
            nid = f"n{idx_counter}"
            idx_counter += 1
            vec = center + rng.normal(0.0, 0.05, size=dim)
            vec = vec / np.linalg.norm(vec)
            rows.append((nid, "doc0", label, "llm_consensus"))
            vectors[nid] = vec.tolist()
    model = LogisticRegression(epochs=40, learning_rate=0.5, l2=1e-3, seed=0)
    model.fit(rows, vectors)
    export_onnx(model, path)
    return path


def _http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        req_headers = dict(headers or {})
        if body is not None and "Content-Length" not in req_headers:
            req_headers["Content-Length"] = str(len(body))
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


class TestWorkbenchLauncherConfigAndCommands(unittest.TestCase):
    def test_import_isolation_i9(self) -> None:
        """Importing service.workbench_launcher must not load heavy ML libraries (I9)."""
        code = (
            "import sys, service.workbench_launcher; "
            "banned = [m for m in ('torch', 'transformers', 'numpy', 'onnxruntime') if m in sys.modules]; "
            "assert not banned, f'banned modules imported: {banned}'; "
            "print('I9_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("I9_OK", proc.stdout)

    def test_defaults_preserve_i6_flags_off(self) -> None:
        from service.workbench_launcher import config_from_args

        cfg = config_from_args([])
        self.assertEqual(cfg.host, "127.0.0.1")
        self.assertFalse(cfg.enable_provisional_moves)
        self.assertFalse(cfg.enable_contextual_density)
        self.assertFalse(cfg.enable_cross_section_consistency)
        self.assertFalse(cfg.consistency_claim_roles)
        self.assertFalse(cfg.enable_section_pacing)
        self.assertFalse(cfg.enable_source_coverage)
        self.assertFalse(cfg.enable_nli)
        self.assertFalse(cfg.enable_async_nli)
        self.assertFalse(cfg.enable_marks)

    def test_rejects_non_loopback_host(self) -> None:
        from service.workbench_launcher import config_from_args, validate_config

        for bad_host in ("0.0.0.0", "192.168.0.10", "example.com", ""):
            cfg = config_from_args(["--host", bad_host])
            with self.assertRaises(ValueError, msg=f"should reject host={bad_host!r}"):
                validate_config(cfg)

    def test_rejects_unknown_profile(self) -> None:
        from service.workbench_launcher import LauncherConfig, build_parser, validate_config

        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--profile", "tpu"])
        with self.assertRaises(ValueError):
            validate_config(LauncherConfig(profile="tpu"))

    def test_rejects_report_and_dir_simultaneously(self) -> None:
        from service.workbench_launcher import config_from_args, validate_config

        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "doc.md"
            report.write_text("# Doc\n\nParagraph.\n", encoding="utf-8")
            cfg = config_from_args(["--report", str(report), "--dir", tmp])
            with self.assertRaises(ValueError):
                validate_config(cfg)

    def test_rejects_missing_report_or_dir(self) -> None:
        from service.workbench_launcher import config_from_args, validate_config

        with tempfile.TemporaryDirectory() as tmp:
            missing_report = Path(tmp) / "does-not-exist.md"
            cfg_r = config_from_args(["--report", str(missing_report)])
            with self.assertRaises(ValueError):
                validate_config(cfg_r)

            missing_dir = Path(tmp) / "no-such-dir"
            cfg_d = config_from_args(["--dir", str(missing_dir)])
            with self.assertRaises(ValueError):
                validate_config(cfg_d)

    def test_rejects_tracked_repo_or_outside_state_dir(self) -> None:
        from service.workbench_launcher import config_from_args, validate_config

        # Tracked repo paths must be refused (fail-closed outside output/ or tempfile).
        for bad_state in (
            REPO_ROOT / "docs" / "state",
            REPO_ROOT / "examples" / "demo",
            REPO_ROOT / "service" / "state",
            Path("/etc/workbench-state"),
        ):
            cfg = config_from_args(["--state-dir", str(bad_state)])
            with self.assertRaises(ValueError, msg=f"should reject state_dir={bad_state}"):
                validate_config(cfg)

        # Paths under output/ or tempfile.gettempdir() must be accepted.
        ok_output = REPO_ROOT / "output" / "workbench-test-state"
        cfg_out = config_from_args(["--state-dir", str(ok_output)])
        validate_config(cfg_out)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_tmp = config_from_args(["--state-dir", str(Path(tmp) / "state")])
            validate_config(cfg_tmp)

    def test_command_builders_cpu_profile_and_report_mode(self) -> None:
        from service.workbench_launcher import (
            build_analysis_command,
            build_ui_command,
            config_from_args,
            validate_config,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            report = tmp_path / "draft.md"
            report.write_text("# Draft\n\nBody text.\n", encoding="utf-8")
            onnx_path = tmp_path / "model.onnx"
            state_dir = tmp_path / "state"

            cfg = validate_config(
                config_from_args(
                    [
                        "--profile",
                        "cpu",
                        "--report",
                        str(report),
                        "--state-dir",
                        str(state_dir),
                        "--onnx-model",
                        str(onnx_path),
                        "--python",
                        "/custom/python",
                        "--node",
                        "/custom/node",
                        "--analysis-port",
                        "8123",
                        "--ui-port",
                        "4173",
                    ]
                )
            )
            a_cmd = build_analysis_command(cfg)
            self.assertEqual(a_cmd[:4], ["/custom/python", "-m", "service.live_analysis_server", "serve"])
            self.assertIn("--fast-classifier", a_cmd)
            self.assertEqual(a_cmd[a_cmd.index("--fast-classifier") + 1], "onnx-mlp")
            self.assertEqual(a_cmd[a_cmd.index("--embedder") + 1], "hash-stub")
            self.assertEqual(a_cmd[a_cmd.index("--device") + 1], "cpu")
            self.assertEqual(a_cmd[a_cmd.index("--host") + 1], "127.0.0.1")
            self.assertEqual(a_cmd[a_cmd.index("--port") + 1], "8123")
            self.assertEqual(a_cmd[a_cmd.index("--onnx-model") + 1], str(onnx_path))
            for flag in (
                "--enable-provisional-moves",
                "--enable-contextual-density",
                "--enable-cross-section-consistency",
                "--enable-section-pacing",
                "--enable-source-coverage",
                "--enable-nli",
                "--enable-async-nli",
                "--enable-marks",
            ):
                self.assertNotIn(flag, a_cmd)

            u_cmd = build_ui_command(
                cfg,
                analysis_url="http://127.0.0.1:8123",
                state_dir=state_dir,
            )
            self.assertEqual(u_cmd[0], "/custom/node")
            self.assertTrue(u_cmd[1].endswith("editor/demo/server.js"))
            self.assertEqual(u_cmd[u_cmd.index("--analysis-url") + 1], "http://127.0.0.1:8123")
            self.assertEqual(u_cmd[u_cmd.index("--genres-dir") + 1], str((REPO_ROOT / "examples" / "genres").resolve()))
            self.assertEqual(u_cmd[u_cmd.index("--active-flags") + 1], "")
            self.assertEqual(u_cmd[u_cmd.index("--genre-store") + 1], str(state_dir / "genre-store.json"))
            self.assertEqual(u_cmd[u_cmd.index("--settings-file") + 1], str(state_dir / "settings.json"))
            self.assertEqual(u_cmd[u_cmd.index("--suppression-store") + 1], str(state_dir / "suppressions.jsonl"))
            self.assertEqual(u_cmd[u_cmd.index("--report") + 1], str(report.resolve()))
            self.assertNotIn("--dir", u_cmd)
            self.assertEqual(u_cmd[u_cmd.index("--port") + 1], "4173")

    def test_command_builders_gpu_profile_dir_mode_and_opt_in_flags(self) -> None:
        from service.workbench_launcher import (
            DEFAULT_HF_MODEL_DIR,
            build_analysis_command,
            build_ui_command,
            config_from_args,
            validate_config,
        )

        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            cfg = validate_config(
                config_from_args(
                    [
                        "--profile",
                        "gpu",
                        "--state-dir",
                        str(state_dir),
                        "--enable-provisional-moves",
                        "--enable-contextual-density",
                        "--enable-cross-section-consistency",
                        "--enable-marks",
                    ]
                )
            )
            a_cmd = build_analysis_command(cfg)
            self.assertEqual(a_cmd[a_cmd.index("--fast-classifier") + 1], "modernbert-hf")
            self.assertEqual(a_cmd[a_cmd.index("--embedder") + 1], "bge-m3")
            self.assertEqual(a_cmd[a_cmd.index("--device") + 1], "cuda")
            self.assertEqual(a_cmd[a_cmd.index("--hf-model-dir") + 1], str(DEFAULT_HF_MODEL_DIR))
            self.assertIn("--enable-provisional-moves", a_cmd)
            self.assertIn("--enable-contextual-density", a_cmd)
            self.assertIn("--enable-cross-section-consistency", a_cmd)
            self.assertIn("--enable-marks", a_cmd)
            self.assertNotIn("--enable-nli", a_cmd)

            u_cmd = build_ui_command(
                cfg,
                analysis_url="http://127.0.0.1:9001",
                state_dir=state_dir,
            )
            self.assertEqual(u_cmd[u_cmd.index("--dir") + 1], str((REPO_ROOT / "examples" / "demo").resolve()))
            self.assertNotIn("--report", u_cmd)

    def test_ui_command_wires_candidate_labels_recent_files_and_edit_log(self) -> None:
        from service.workbench_launcher import (
            build_analysis_command,
            build_ui_command,
            config_from_args,
            validate_config,
        )

        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            cfg = validate_config(
                config_from_args(
                    [
                        "--profile",
                        "cpu",
                        "--state-dir",
                        str(state_dir),
                    ]
                )
            )
            # Confirm default-OFF I6 flags remain intact
            a_cmd = build_analysis_command(cfg)
            for flag in (
                "--enable-provisional-moves",
                "--enable-contextual-density",
                "--enable-cross-section-consistency",
                "--consistency-claim-roles",
                "--enable-section-pacing",
                "--enable-source-coverage",
                "--enable-nli",
                "--enable-async-nli",
                "--enable-marks",
            ):
                self.assertNotIn(flag, a_cmd)

            u_cmd = build_ui_command(
                cfg,
                analysis_url="http://127.0.0.1:8123",
                state_dir=state_dir,
            )
            self.assertIn("--candidate-labels", u_cmd)
            self.assertEqual(
                u_cmd[u_cmd.index("--candidate-labels") + 1],
                str(state_dir / "candidate-labels.jsonl"),
            )
            self.assertIn("--recent-files", u_cmd)
            self.assertEqual(
                u_cmd[u_cmd.index("--recent-files") + 1],
                str(state_dir / "recent-files.json"),
            )
            self.assertIn("--edit-log", u_cmd)
            self.assertEqual(
                u_cmd[u_cmd.index("--edit-log") + 1],
                str(state_dir / "edit-log.jsonl"),
            )

    def test_slow_llm_defaults_off_and_validation_fail_closed(self) -> None:
        from service.workbench_launcher import (
            LauncherConfig,
            build_analysis_command,
            config_from_args,
            validate_config,
        )

        # Default OFF (I6)
        cfg = config_from_args([])
        self.assertIsNone(cfg.slow_llm_url)
        self.assertIsNone(cfg.slow_llm_model)
        self.assertIsNone(cfg.slow_triage_cutoff)
        default_cmd = build_analysis_command(cfg)
        for flag in (
            "--slow-llm-url",
            "--slow-llm-model",
            "--slow-triage-cutoff",
            "--candidate-labels",
        ):
            self.assertNotIn(flag, default_cmd)

        # Half-configured URL or model -> ValueError
        with self.assertRaises(ValueError):
            validate_config(LauncherConfig(slow_llm_url="http://127.0.0.1:9292/v1"))
        with self.assertRaises(ValueError):
            validate_config(LauncherConfig(slow_llm_model="gemma-26b"))

        # Public URL refused (I9)
        with self.assertRaises(ValueError):
            validate_config(
                LauncherConfig(
                    slow_llm_url="https://api.openai.com/v1",
                    slow_llm_model="gpt-4",
                )
            )

        # Invalid slow_triage_cutoff refused
        for bad_cutoff in (-0.1, 1.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError, msg=f"should reject cutoff={bad_cutoff!r}"):
                validate_config(
                    LauncherConfig(
                        slow_llm_url="http://127.0.0.1:9292/v1",
                        slow_llm_model="gemma-26b",
                        slow_triage_cutoff=bad_cutoff,  # type: ignore[arg-type]
                    )
                )

        # Valid loopback and RFC1918 LAN URLs accepted
        for ok_url in ("http://127.0.0.1:9292/v1", "http://192.168.0.94:9292/v1"):
            ok_cfg = validate_config(
                config_from_args(
                    [
                        "--slow-llm-url",
                        ok_url,
                        "--slow-llm-model",
                        "gemma-26b",
                        "--slow-triage-cutoff",
                        "0.73",
                    ]
                )
            )
            self.assertEqual(ok_cfg.slow_llm_url, ok_url)
            self.assertEqual(ok_cfg.slow_llm_model, "gemma-26b")
            self.assertEqual(ok_cfg.slow_triage_cutoff, 0.73)

    def test_build_analysis_command_forwards_slow_llm_and_separate_candidate_labels(self) -> None:
        from service.workbench_launcher import (
            build_analysis_command,
            build_ui_command,
            config_from_args,
            validate_config,
        )

        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            cfg = validate_config(
                config_from_args(
                    [
                        "--profile",
                        "cpu",
                        "--state-dir",
                        str(state_dir),
                        "--slow-llm-url",
                        "http://127.0.0.1:9292/v1",
                        "--slow-llm-model",
                        "gemma-26b",
                        "--slow-triage-cutoff",
                        "0.75",
                    ]
                )
            )
            # Without state_dir: backward compatible, no --candidate-labels
            cmd_no_state = build_analysis_command(cfg)
            self.assertEqual(cmd_no_state[cmd_no_state.index("--slow-llm-url") + 1], "http://127.0.0.1:9292/v1")
            self.assertEqual(cmd_no_state[cmd_no_state.index("--slow-llm-model") + 1], "gemma-26b")
            self.assertEqual(cmd_no_state[cmd_no_state.index("--slow-triage-cutoff") + 1], "0.75")
            self.assertNotIn("--candidate-labels", cmd_no_state)

            # With state_dir: forwards separate slow-candidate-labels.jsonl (DS-01 single-writer safety)
            cmd_with_state = build_analysis_command(cfg, state_dir=state_dir)
            self.assertEqual(
                cmd_with_state[cmd_with_state.index("--candidate-labels") + 1],
                str(state_dir / "slow-candidate-labels.jsonl"),
            )
            ui_cmd = build_ui_command(
                cfg,
                analysis_url="http://127.0.0.1:8123",
                state_dir=state_dir,
            )
            self.assertNotEqual(
                cmd_with_state[cmd_with_state.index("--candidate-labels") + 1],
                ui_cmd[ui_cmd.index("--candidate-labels") + 1],
            )

    def test_default_genres_dir_points_to_examples_genres_with_d161_academic(self) -> None:
        from service.genre import load_genre
        from service.workbench_launcher import DEFAULT_GENRES_DIR, config_from_args

        self.assertEqual(DEFAULT_GENRES_DIR, REPO_ROOT / "examples" / "genres")
        cfg = config_from_args([])
        self.assertEqual(cfg.genres_dir, REPO_ROOT / "examples" / "genres")
        d161_path = DEFAULT_GENRES_DIR / "d161-academic.json"
        self.assertTrue(d161_path.is_file())
        genre = load_genre(d161_path)
        self.assertEqual(genre["genre"], "d161-academic")

    def test_preset_stage1_live_enables_expected_flags_and_composes_with_extras(self) -> None:
        from service.workbench_launcher import (
            LauncherConfig,
            VALID_PRESETS,
            active_signal_flags,
            build_analysis_command,
            build_ui_command,
            config_from_args,
            format_ready_banner,
            validate_config,
        )

        self.assertEqual(VALID_PRESETS, ("stage1-live",))

        # Default (no --preset): I6 all OFF, active_flags empty, --active-flags ""
        default_cfg = validate_config(config_from_args([]))
        self.assertIsNone(default_cfg.preset)
        self.assertEqual(active_signal_flags(default_cfg), ())
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            default_ui = build_ui_command(
                default_cfg,
                analysis_url="http://127.0.0.1:8123",
                state_dir=state_dir,
            )
            self.assertEqual(default_ui[default_ui.index("--active-flags") + 1], "")

            # --preset stage1-live enables the exact Stage-1 live flags
            preset_cfg = validate_config(
                config_from_args(["--profile", "cpu", "--preset", "stage1-live", "--state-dir", str(state_dir)])
            )
            self.assertEqual(preset_cfg.preset, "stage1-live")
            self.assertTrue(preset_cfg.enable_provisional_moves)
            self.assertTrue(preset_cfg.enable_marks)
            self.assertTrue(preset_cfg.enable_contextual_density)
            self.assertTrue(preset_cfg.enable_section_pacing)
            self.assertTrue(preset_cfg.enable_cross_section_consistency)
            self.assertTrue(preset_cfg.consistency_claim_roles)
            self.assertFalse(preset_cfg.enable_source_coverage)
            self.assertFalse(preset_cfg.enable_nli)
            self.assertFalse(preset_cfg.enable_async_nli)

            expected_flags = (
                "provisional_moves",
                "marks",
                "contextual_density",
                "section_pacing",
                "cross_section_consistency",
            )
            self.assertEqual(active_signal_flags(preset_cfg), expected_flags)

            a_cmd = build_analysis_command(preset_cfg)
            for flag in (
                "--enable-provisional-moves",
                "--enable-marks",
                "--enable-contextual-density",
                "--enable-section-pacing",
                "--enable-cross-section-consistency",
                "--consistency-claim-roles",
            ):
                self.assertIn(flag, a_cmd)
            for flag in ("--enable-source-coverage", "--enable-nli", "--enable-async-nli"):
                self.assertNotIn(flag, a_cmd)

            u_cmd = build_ui_command(
                preset_cfg,
                analysis_url="http://127.0.0.1:8123",
                state_dir=state_dir,
            )
            self.assertEqual(u_cmd[u_cmd.index("--active-flags") + 1], ",".join(expected_flags))

            # Composes cleanly with extra --enable-* flags
            combo_cfg = validate_config(
                config_from_args(
                    [
                        "--profile",
                        "cpu",
                        "--preset",
                        "stage1-live",
                        "--enable-source-coverage",
                        "--enable-nli",
                        "--state-dir",
                        str(state_dir),
                    ]
                )
            )
            combo_a = build_analysis_command(combo_cfg)
            self.assertIn("--enable-source-coverage", combo_a)
            self.assertIn("--enable-nli", combo_a)
            self.assertIn("--enable-provisional-moves", combo_a)
            combo_flags = active_signal_flags(combo_cfg)
            self.assertIn("source_coverage", combo_flags)
            self.assertIn("nli", combo_flags)
            self.assertIn("provisional_moves", combo_flags)

            # Ready banner includes preset and active flags concisely
            banner = format_ready_banner(
                {
                    "profile": "cpu",
                    "preset": "stage1-live",
                    "active_flags": list(expected_flags),
                    "ui_url": "http://127.0.0.1:4173/",
                    "ui_pid": 1001,
                    "analysis_url": "http://127.0.0.1:8123",
                    "analysis_pid": 1002,
                    "mode": "dir",
                    "target": str(REPO_ROOT / "examples" / "demo"),
                    "state_dir": str(state_dir),
                }
            )
            self.assertIn("stage1-live", banner)
            self.assertIn("provisional_moves", banner)

        # Invalid preset fails closed with ValueError
        with self.assertRaises(ValueError):
            validate_config(LauncherConfig(preset="unknown-preset"))

    def test_sources_defaults_off_and_rejects_missing_path(self) -> None:
        from service.workbench_launcher import (
            LauncherConfig,
            active_signal_flags,
            build_analysis_command,
            build_ui_command,
            config_from_args,
            validate_config,
        )

        # Default OFF (I6 + epistemic guardrail)
        cfg = validate_config(config_from_args([]))
        self.assertIsNone(cfg.sources_path)
        self.assertNotIn("source_coverage", active_signal_flags(cfg))
        a_cmd = build_analysis_command(cfg)
        self.assertNotIn("--sources", a_cmd)
        self.assertNotIn("--enable-source-coverage", a_cmd)
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            u_cmd = build_ui_command(cfg, analysis_url="http://127.0.0.1:8123", state_dir=state_dir)
            self.assertNotIn("--sources-attached", u_cmd)

            # Missing --sources path fails closed with ValueError
            missing = Path(tmp) / "missing-sources.md"
            with self.assertRaises(ValueError):
                validate_config(config_from_args(["--sources", str(missing)]))
            with self.assertRaises(ValueError):
                validate_config(LauncherConfig(sources_path=missing))

    def test_sources_forwards_to_analysis_and_ui_and_enables_active_flag(self) -> None:
        from service.workbench_launcher import (
            active_signal_flags,
            build_analysis_command,
            build_ui_command,
            config_from_args,
            validate_config,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            state_dir = tmp_path / "state"
            src_file = tmp_path / "notes.md"
            src_file.write_text("# Source Notes\n\nBaseline pressure was 18.5 kPa.\n", encoding="utf-8")
            src_dir = tmp_path / "sources_dir"
            src_dir.mkdir()
            (src_dir / "fact.txt").write_text("Flow rate reached 4.2 L/min.\n", encoding="utf-8")

            for src_target in (src_file, src_dir):
                cfg = validate_config(
                    config_from_args(
                        [
                            "--profile",
                            "cpu",
                            "--preset",
                            "stage1-live",
                            "--sources",
                            str(src_target),
                            "--state-dir",
                            str(state_dir),
                        ]
                    )
                )
                self.assertEqual(cfg.sources_path, src_target)
                flags = active_signal_flags(cfg)
                self.assertIn("source_coverage", flags)
                self.assertIn("provisional_moves", flags)

                a_cmd = build_analysis_command(cfg)
                self.assertIn("--sources", a_cmd)
                self.assertEqual(a_cmd[a_cmd.index("--sources") + 1], str(src_target.resolve()))
                self.assertIn("--enable-source-coverage", a_cmd)

                u_cmd = build_ui_command(
                    cfg,
                    analysis_url="http://127.0.0.1:8123",
                    state_dir=state_dir,
                )
                self.assertIn("--sources-attached", u_cmd)
                self.assertIn("source_coverage", u_cmd[u_cmd.index("--active-flags") + 1].split(","))

    def test_lan_host_opt_in_defaults_and_validation_d215(self) -> None:
        from service.workbench_launcher import (
            LauncherConfig,
            build_analysis_command,
            build_ui_command,
            config_from_args,
            main,
            validate_config,
        )

        # Default loopback-only unchanged (I9)
        default_cfg = validate_config(config_from_args([]))
        self.assertEqual(default_cfg.host, "127.0.0.1")
        self.assertIsNone(default_cfg.ui_host)
        self.assertEqual(default_cfg.allow_lan_hosts, ())

        # --host 0.0.0.0 still refused even with --allow-lan-host
        with self.assertRaises(ValueError):
            validate_config(
                config_from_args(
                    [
                        "--host",
                        "0.0.0.0",
                        "--allow-lan-host",
                        "embed-write-v1.review.lan.tuomovendelin.fi",
                    ]
                )
            )

        # --ui-host 0.0.0.0 without --allow-lan-host refused (ValueError and CLI exit 2)
        with self.assertRaisesRegex(ValueError, r"I9|D-215"):
            validate_config(config_from_args(["--ui-host", "0.0.0.0"]))
        self.assertEqual(main(["--ui-host", "0.0.0.0"]), 2)

        # Arbitrary non-loopback --ui-host refused even with --allow-lan-host
        with self.assertRaisesRegex(ValueError, r"I9|D-215"):
            validate_config(
                config_from_args(
                    [
                        "--ui-host",
                        "192.168.0.94",
                        "--allow-lan-host",
                        "embed-write-v1.review.lan.tuomovendelin.fi",
                    ]
                )
            )

        # Invalid --allow-lan-host values refused
        for bad_host in (
            "",
            "   ",
            "https://embed-write-v1.review.lan.tuomovendelin.fi",
            "http://embed-write-v1.review.lan.tuomovendelin.fi",
            "*.review.lan.tuomovendelin.fi",
            "embed-write-v1.review.lan.tuomovendelin.fi/path",
            "embed-write-v1.review.lan.tuomovendelin.fi:4173",
            "bad host",
        ):
            with self.assertRaises(ValueError, msg=f"should reject allow_lan_host={bad_host!r}"):
                validate_config(
                    LauncherConfig(
                        ui_host="0.0.0.0",
                        allow_lan_hosts=(bad_host,),
                    )
                )

        # Valid --ui-host 0.0.0.0 with repeatable --allow-lan-host forwards to UI only, never analysis
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            cfg = validate_config(
                config_from_args(
                    [
                        "--profile",
                        "cpu",
                        "--state-dir",
                        str(state_dir),
                        "--ui-host",
                        "0.0.0.0",
                        "--allow-lan-host",
                        "Embed-Write-V1.review.lan.tuomovendelin.fi",
                        "--allow-lan-host",
                        "embed-write-alt.review.lan.tuomovendelin.fi",
                    ]
                )
            )
            a_cmd = build_analysis_command(cfg)
            self.assertEqual(a_cmd[a_cmd.index("--host") + 1], "127.0.0.1")
            self.assertNotIn("--ui-host", a_cmd)
            self.assertNotIn("--allow-lan-host", a_cmd)

            u_cmd = build_ui_command(
                cfg,
                analysis_url="http://127.0.0.1:8123",
                state_dir=state_dir,
            )
            self.assertEqual(u_cmd[u_cmd.index("--ui-host") + 1], "0.0.0.0")
            lan_args = [
                u_cmd[i + 1] for i, tok in enumerate(u_cmd[:-1]) if tok == "--allow-lan-host"
            ]
            self.assertEqual(
                lan_args,
                [
                    "embed-write-v1.review.lan.tuomovendelin.fi",
                    "embed-write-alt.review.lan.tuomovendelin.fi",
                ],
            )


class TestWorkbenchLauncherLoopbackIntegration(unittest.TestCase):
    def test_two_process_cpu_loopback_end_to_end(self) -> None:
        """Real two-process integration test: analysis server + Node demo server on ephemeral loopback ports."""
        if shutil.which("node") is None:
            self.fail("node binary is required for two-process loopback integration test")

        from service.workbench_launcher import LauncherConfig, WorkbenchLauncher

        with tempfile.TemporaryDirectory(prefix="wb-launcher-int-") as tmp:
            tmp_path = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_path / "tiny.onnx", dim=16)
            state_dir = tmp_path / "state"
            report_path = tmp_path / "synthetic-report.md"
            repeated = (
                "Thermal calibration measurements stayed within two millivolts "
                "across all four independent laboratory test cycles."
            )
            initial_md = (
                "# Synthetic Integration Report\n\n"
                f"{repeated}\n\n"
                "Control sensors recorded stable baseline readings during the second phase.\n\n"
                f"{repeated}\n"
            )
            report_path.write_text(initial_md, encoding="utf-8")

            cfg = LauncherConfig(
                profile="cpu",
                host="127.0.0.1",
                analysis_port=0,
                ui_port=0,
                report=report_path,
                genres_dir=REPO_ROOT / "examples" / "demo",
                state_dir=state_dir,
                python_bin=sys.executable,
                node_bin="node",
                onnx_model=onnx_path,
                startup_timeout=45.0,
            )

            launcher = WorkbenchLauncher(cfg, repo_root=REPO_ROOT)
            try:
                info = launcher.start()
                self.assertEqual(info["host"], "127.0.0.1")
                a_port = int(info["analysis_port"])
                u_port = int(info["ui_port"])
                self.assertGreater(a_port, 0)
                self.assertGreater(u_port, 0)
                self.assertTrue(state_dir.is_dir())

                # 1. GET /v1/debug on analysis server
                status, _, raw = _http_request("127.0.0.1", a_port, "GET", "/v1/debug")
                self.assertEqual(status, 200, msg=raw.decode("utf-8", errors="replace"))
                debug_payload = json.loads(raw.decode("utf-8"))
                self.assertIsInstance(debug_payload, dict)

                # 2. GET /api/analysis/status on UI server
                status, _, raw = _http_request("127.0.0.1", u_port, "GET", "/api/analysis/status")
                self.assertEqual(status, 200)
                a_status = json.loads(raw.decode("utf-8"))
                self.assertTrue(a_status["enabled"])
                self.assertEqual(a_status["url"], f"http://127.0.0.1:{a_port}")

                # 3. GET /api/genres, /api/settings, /api/suppressions
                sample_name = report_path.name
                for endpoint in (
                    "/api/genres",
                    "/api/settings",
                    f"/api/suppressions?doc={quote(sample_name)}",
                ):
                    status, _, raw = _http_request("127.0.0.1", u_port, "GET", endpoint)
                    self.assertEqual(status, 200, msg=f"{endpoint}: {raw.decode('utf-8', errors='replace')}")
                    payload = json.loads(raw.decode("utf-8"))
                    self.assertIsInstance(payload, dict)

                # 4. GET then PUT /api/sample/<name> edits & saves temp report atomically on disk
                sample_url = f"/api/sample/{quote(sample_name)}"
                status, headers, raw = _http_request("127.0.0.1", u_port, "GET", sample_url)
                self.assertEqual(status, 200)
                etag = headers.get("etag")
                self.assertTrue(etag)
                updated_md = initial_md.replace("second phase", "revised verification phase")
                put_headers = {"Content-Type": "text/markdown; charset=utf-8"}
                if etag:
                    put_headers["If-Match"] = etag
                status, _, raw = _http_request(
                    "127.0.0.1",
                    u_port,
                    "PUT",
                    sample_url,
                    body=updated_md.encode("utf-8"),
                    headers=put_headers,
                )
                self.assertEqual(status, 200, msg=raw.decode("utf-8", errors="replace"))
                self.assertEqual(report_path.read_text(encoding="utf-8"), updated_md)

                # 5. POST /api/analysis/batch returns 200, I4/I6/I8 clean, move absent by default
                from service.contract import node_hash

                mid_text = (
                    "Control sensors recorded stable baseline readings during the revised verification phase."
                )
                batch_items = [
                    {"node_id": "sec1::p0", "hash": node_hash(repeated), "text": repeated, "level": "sentence"},
                    {"node_id": "sec2::p1", "hash": node_hash(mid_text), "text": mid_text, "level": "sentence"},
                    {"node_id": "sec3::p2", "hash": node_hash(repeated), "text": repeated, "level": "sentence"},
                ]
                status, _, raw = _http_request(
                    "127.0.0.1",
                    u_port,
                    "POST",
                    "/api/analysis/batch",
                    body=json.dumps(batch_items).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(status, 200, msg=raw.decode("utf-8", errors="replace"))
                batch_payload = json.loads(raw.decode("utf-8"))
                raw_lower = raw.decode("utf-8").lower()
                for banned in BANNED_WORDS:
                    self.assertNotIn(f'"{banned}"', raw_lower)

                signals: list[dict] = []
                for entry in batch_payload.get("results", []):
                    result_obj = entry.get("result") if isinstance(entry.get("result"), dict) else entry
                    for sig in result_obj.get("signals", []):
                        signals.append(sig)
                        # I4 checks
                        conf = sig.get("confidence")
                        self.assertIsInstance(conf, (int, float))
                        self.assertGreaterEqual(float(conf), 0.0)
                        self.assertLessEqual(float(conf), 1.0)
                        self.assertTrue(isinstance(sig.get("method_ref"), str) and sig["method_ref"])
                        # I6 check: move must be absent by default
                        self.assertNotEqual(sig.get("kind"), "move")

                redundancy_signals = [s for s in signals if s.get("kind") == "redundancy"]
                self.assertGreaterEqual(len(redundancy_signals), 1, msg=f"expected redundancy signal, got {signals}")
            finally:
                launcher.stop()

            # 6. Zero orphaned child processes
            self.assertIsNotNone(launcher.analysis_proc)
            self.assertIsNotNone(launcher.ui_proc)
            assert launcher.analysis_proc is not None
            assert launcher.ui_proc is not None
            self.assertIsNotNone(launcher.analysis_proc.poll())
            self.assertIsNotNone(launcher.ui_proc.poll())

    def test_cpu_loopback_wires_candidate_labels_recent_files_and_edit_log(self) -> None:
        """Offline loopback --profile cpu E2E test for IN-05 -> DS-01 -> DS-02, AP-02, and IA-05 wiring."""
        if shutil.which("node") is None:
            self.fail("node binary is required for two-process loopback integration test")

        from service.workbench_launcher import LauncherConfig, WorkbenchLauncher

        sample_stem = "synthetic-in05-launcher-sample"
        sample_name = f"{sample_stem}.md"
        demo_corr_file = REPO_ROOT / "edit-log" / "demo-corrections" / f"{sample_stem}.corrections.json"

        with tempfile.TemporaryDirectory(prefix="wb-launcher-stores-") as tmp:
            tmp_path = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_path / "tiny.onnx", dim=16)
            docs_dir = tmp_path / "docs"
            docs_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO_ROOT / "examples" / "demo" / "genre.json", docs_dir / "genre.json")
            (docs_dir / sample_name).write_text(
                "# Synthetic IN-05 Sample\n\n"
                "Calibration readings stayed within tolerance across all synthetic trials.\n",
                encoding="utf-8",
            )
            state_dir = tmp_path / "state"

            cfg = LauncherConfig(
                profile="cpu",
                host="127.0.0.1",
                analysis_port=0,
                ui_port=0,
                dir=docs_dir,
                genres_dir=REPO_ROOT / "examples" / "demo",
                state_dir=state_dir,
                python_bin=sys.executable,
                node_bin="node",
                onnx_model=onnx_path,
                startup_timeout=45.0,
            )

            launcher = WorkbenchLauncher(cfg, repo_root=REPO_ROOT)
            try:
                info = launcher.start()
                u_port = int(info["ui_port"])

                # Ready metadata exposes the three state-store files under state_dir, with zero I8 aggregate keys
                self.assertEqual(info.get("candidate_labels_file"), str(state_dir / "candidate-labels.jsonl"))
                self.assertEqual(info.get("recent_files_file"), str(state_dir / "recent-files.json"))
                self.assertEqual(info.get("edit_log_file"), str(state_dir / "edit-log.jsonl"))
                info_json_lower = json.dumps(info).lower()
                for banned in BANNED_WORDS:
                    self.assertNotIn(f'"{banned}"', info_json_lower)

                # PUT /api/corrections/<sample> appends expert correction to DS-01 CandidateLabelStore
                correction_payload = [
                    {
                        "block": 0,
                        "label": "finding",
                        "previous": "context",
                        "source": "expert",
                        "timestamp": 1700000000123,
                    }
                ]
                status, _, raw = _http_request(
                    "127.0.0.1",
                    u_port,
                    "PUT",
                    f"/api/corrections/{quote(sample_name)}",
                    body=json.dumps(correction_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(status, 200, msg=raw.decode("utf-8", errors="replace"))
                corr_resp = json.loads(raw.decode("utf-8"))
                self.assertGreaterEqual(int(corr_resp.get("candidate_labels_appended", 0)), 1)

                candidate_labels_path = Path(info["candidate_labels_file"])
                self.assertTrue(candidate_labels_path.is_file())
                self.assertEqual(stat.S_IMODE(os.stat(candidate_labels_path).st_mode), 0o600)

                # Read back via DS-01 CandidateLabelStore and verify DS-02 precedence over slow_layer
                store = CandidateLabelStore(str(candidate_labels_path))
                stored = list(store.iter_candidates())
                expected_node_id = f"{sample_stem}#block-0"
                matching = [rec for rec in stored if rec.get("node_id") == expected_node_id]
                self.assertEqual(len(matching), 1)
                self.assertEqual(matching[0]["source"], "expert")
                self.assertEqual(matching[0]["label"], "finding")

                conflicting_slow = {
                    "node_id": expected_node_id,
                    "label": "context",
                    "source": "slow_layer",
                    "model_version": "slow-v1",
                    "timestamp": 1700000099999,
                }
                resolved = resolve_labels([conflicting_slow, *stored])
                self.assertIn(expected_node_id, resolved)
                self.assertEqual(resolved[expected_node_id]["source"], "expert")
                self.assertEqual(resolved[expected_node_id]["label"], "finding")

                # GET /api/recent-files and GET /api/edit-log are wired and active (HTTP 200, not 503)
                status, _, raw = _http_request("127.0.0.1", u_port, "GET", "/api/recent-files")
                self.assertEqual(status, 200, msg=raw.decode("utf-8", errors="replace"))
                self.assertIsInstance(json.loads(raw.decode("utf-8")), dict)

                status, _, raw = _http_request("127.0.0.1", u_port, "GET", "/api/edit-log")
                self.assertEqual(status, 200, msg=raw.decode("utf-8", errors="replace"))
                self.assertIsInstance(json.loads(raw.decode("utf-8")), dict)
            finally:
                launcher.stop()
                if demo_corr_file.exists():
                    demo_corr_file.unlink()

            # Confirm no orphaned child processes remain
            self.assertIsNotNone(launcher.analysis_proc)
            self.assertIsNotNone(launcher.ui_proc)
            assert launcher.analysis_proc is not None
            assert launcher.ui_proc is not None
            self.assertIsNotNone(launcher.analysis_proc.poll())
            self.assertIsNotNone(launcher.ui_proc.poll())

    def test_cpu_launcher_lan_host_opt_in_smoke_d215(self) -> None:
        """Real CPU launcher smoke test for --ui-host 0.0.0.0 --allow-lan-host <host> (D-215)."""
        if shutil.which("node") is None:
            self.fail("node binary is required for two-process launcher smoke test")

        from service.workbench_launcher import LauncherConfig, WorkbenchLauncher

        lan_host = "embed-write-v1.review.lan.tuomovendelin.fi"
        with tempfile.TemporaryDirectory(prefix="wb-launcher-lan-") as tmp:
            tmp_path = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_path / "tiny.onnx", dim=16)
            state_dir = tmp_path / "state"
            report_path = tmp_path / "synthetic-lan-smoke.md"
            report_path.write_text(
                "# Synthetic LAN Preview Report\n\n"
                "Calibration measurements remained stable across all test cycles.\n",
                encoding="utf-8",
            )

            cfg = LauncherConfig(
                profile="cpu",
                host="127.0.0.1",
                ui_host="0.0.0.0",
                allow_lan_hosts=(lan_host,),
                analysis_port=0,
                ui_port=0,
                report=report_path,
                genres_dir=REPO_ROOT / "examples" / "demo",
                state_dir=state_dir,
                python_bin=sys.executable,
                node_bin="node",
                onnx_model=onnx_path,
                startup_timeout=45.0,
            )

            launcher = WorkbenchLauncher(cfg, repo_root=REPO_ROOT)
            try:
                info = launcher.start()
                self.assertEqual(info["host"], "127.0.0.1")
                self.assertEqual(info["ui_host"], "0.0.0.0")
                self.assertEqual(info["allow_lan_hosts"], [lan_host])
                u_port = int(info["ui_port"])
                self.assertGreater(u_port, 0)

                # Loopback health works
                status, _, _ = _http_request("127.0.0.1", u_port, "GET", "/api/analysis/status")
                self.assertEqual(status, 200)

                # Configured LAN host returns HTTP 200
                status, _, raw = _http_request(
                    "127.0.0.1",
                    u_port,
                    "GET",
                    "/api/samples",
                    headers={"Host": lan_host},
                )
                self.assertEqual(status, 200, msg=raw.decode("utf-8", errors="replace"))

                # Arbitrary non-configured host returns HTTP 403
                status, _, raw = _http_request(
                    "127.0.0.1",
                    u_port,
                    "GET",
                    "/api/samples",
                    headers={"Host": "evil.example.com"},
                )
                self.assertEqual(status, 403, msg=raw.decode("utf-8", errors="replace"))
            finally:
                launcher.stop()

            self.assertIsNotNone(launcher.analysis_proc)
            self.assertIsNotNone(launcher.ui_proc)
            assert launcher.analysis_proc is not None
            assert launcher.ui_proc is not None
            self.assertIsNotNone(launcher.analysis_proc.poll())
            self.assertIsNotNone(launcher.ui_proc.poll())


if __name__ == "__main__":
    unittest.main()
