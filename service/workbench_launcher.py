"""Stage-1 Workbench one-command offline loopback launcher (AP-02 / D-210 Priority #1).

Starts and wires together:
1. ``service.live_analysis_server serve`` on loopback ``127.0.0.1:<analysis_port>``
   (``modernbert-hf`` + ``bge-m3`` on CUDA for ``--profile gpu``; ``onnx-mlp`` +
   ``hash-stub`` on CPU for ``--profile cpu``; strict I6 default-OFF gating for
   ``move`` and all D-192 opt-in detectors unless explicitly enabled).
2. ``editor/demo/server.js`` on loopback ``127.0.0.1:<ui_port>``, wired to
   ``--analysis-url``, ``--genres-dir``, ``--genre-store``, ``--settings-file``,
   ``--suppression-store``, ``--candidate-labels`` (IN-05 inspector corrections
   -> DS-01 ``CandidateLabelStore``), ``--recent-files`` (AP-02 recent-files
   store), ``--edit-log`` (IA-05 append-only edit-log store), and either
   ``--report <path>`` (DE-05 real Markdown mode) or ``--dir <path>`` (folder
   mode, default ``examples/demo``).

Production callers:
- CLI entrypoint ``python3 -m service.workbench_launcher``
- ``editor/bench/workbench-e2e-browser.js`` (Stage-1 live Chromium E2E harness)

Invariants upheld:
- I6: all unpassed/opt-in signal flags default to OFF.
- I9: strictly offline, loopback-only (refuses non-loopback ``--host``), pure Python
  stdlib with zero top-level ``torch``/``transformers``/``numpy``/``onnxruntime`` imports.
- Fail-closed state directory: refuses tracked repo paths outside ``output/`` or
  ``tempfile.gettempdir()``.
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import http.client
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urlparse

from analysis.live_slow_review import validate_gateway_url

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
DEFAULT_CPU_ONNX_MODEL = Path("/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx")
DEFAULT_PACING_ENVELOPE = Path("/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope_roles.json")
DEFAULT_GENRES_DIR = REPO_ROOT / "examples" / "genres"
DEFAULT_DEMO_DIR = REPO_ROOT / "examples" / "demo"
ALLOWED_LOOPBACK_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost")
VALID_PROFILES: tuple[str, ...] = ("gpu", "cpu")
VALID_PRESETS: tuple[str, ...] = ("stage1-live",)

_STAGE1_LIVE_FLAGS: dict[str, bool] = {
    "enable_provisional_moves": True,
    "enable_marks": True,
    "enable_contextual_density": True,
    "enable_section_pacing": True,
    "enable_cross_section_consistency": True,
    "consistency_claim_roles": True,
}

_DEMO_URL_RE = re.compile(r"Demo URL:\s*(http://[^\s]+)")
_BARE_HOSTNAME_RE = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$"
)


def validate_lan_host(raw_host: str) -> str:
    """Validate a single ``--allow-lan-host`` entry as a bare lowercase hostname (D-215)."""
    if not isinstance(raw_host, str) or not raw_host:
        raise ValueError("invalid --allow-lan-host: must be a non-empty bare hostname (D-215)")
    if any(ch.isspace() for ch in raw_host):
        raise ValueError(
            f"invalid --allow-lan-host {raw_host!r}: whitespace is not allowed in a bare hostname (D-215)"
        )
    if "://" in raw_host:
        raise ValueError(
            f"invalid --allow-lan-host {raw_host!r}: scheme is not allowed; pass a bare hostname (D-215)"
        )
    if "*" in raw_host:
        raise ValueError(
            f"invalid --allow-lan-host {raw_host!r}: wildcards are not allowed; pass an exact bare hostname (D-215)"
        )
    if "/" in raw_host:
        raise ValueError(
            f"invalid --allow-lan-host {raw_host!r}: path '/' is not allowed; pass a bare hostname (D-215)"
        )
    if ":" in raw_host:
        raise ValueError(
            f"invalid --allow-lan-host {raw_host!r}: port ':' is not allowed; pass a bare hostname (D-215)"
        )
    normalized = raw_host.lower()
    if len(normalized) > 253 or not _BARE_HOSTNAME_RE.match(normalized):
        raise ValueError(
            f"invalid --allow-lan-host {raw_host!r}: must be a valid bare hostname (D-215)"
        )
    return normalized


@dataclass(frozen=True)
class LauncherConfig:
    """Validated configuration for the Stage-1 Workbench launcher."""

    profile: str = "gpu"
    host: str = "127.0.0.1"
    ui_host: str | None = None
    allow_lan_hosts: tuple[str, ...] = ()
    analysis_port: int = 0
    ui_port: int = 0
    report: Path | None = None
    dir: Path | None = None
    genres_dir: Path = DEFAULT_GENRES_DIR
    state_dir: Path | None = None
    python_bin: str = sys.executable
    node_bin: str = "node"
    hf_model_dir: Path | None = None
    onnx_model: Path | None = None
    redundancy_threshold: float | None = None
    startup_timeout: float = 120.0
    json_output: bool = False
    preset: str | None = None
    # Strict I6 default-OFF opt-in flags:
    enable_provisional_moves: bool = False
    enable_contextual_density: bool = False
    enable_cross_section_consistency: bool = False
    consistency_claim_roles: bool = False
    enable_section_pacing: bool = False
    enable_source_coverage: bool = False
    sources_path: Path | None = None
    enable_nli: bool = False
    enable_async_nli: bool = False
    enable_marks: bool = False
    slow_llm_url: str | None = None
    slow_llm_model: str | None = None
    slow_triage_cutoff: float | None = None


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``python3 -m service.workbench_launcher``."""
    parser = argparse.ArgumentParser(
        prog="python3 -m service.workbench_launcher",
        description="Start the offline loopback Stage-1 Semantic Text Workbench (analysis + editor UI).",
    )
    parser.add_argument(
        "--profile",
        choices=VALID_PROFILES,
        default="gpu",
        help="Runtime profile: 'gpu' (ModernBERT-HF + BGE-M3 on CUDA) or 'cpu' (ONNX MLP + hash-stub on CPU).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host (127.0.0.1 or localhost only; non-loopback refused per I9).",
    )
    parser.add_argument(
        "--ui-host",
        default=None,
        help=(
            "Bind host for editor/demo/server.js (default: inherit loopback --host; "
            "0.0.0.0 allowed ONLY when --allow-lan-host is also set, per I9/D-215)."
        ),
    )
    parser.add_argument(
        "--allow-lan-host",
        dest="allow_lan_hosts",
        action="append",
        default=[],
        help=(
            "Opt-in exact LAN hostname allowed in UI Host/Origin headers behind a reverse proxy "
            "(repeatable; bare hostname only, no scheme/port/wildcard, per D-215)."
        ),
    )
    parser.add_argument(
        "--analysis-port",
        type=int,
        default=0,
        help="Loopback port for service.live_analysis_server (default: 0 = ephemeral).",
    )
    parser.add_argument(
        "--ui-port",
        type=int,
        default=0,
        help="Loopback port for editor/demo/server.js (default: 0 = ephemeral).",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Single Markdown report path (DE-05 real document mode; mutually exclusive with --dir).",
    )
    parser.add_argument(
        "--dir",
        default=None,
        help="Folder of Markdown documents (default: examples/demo; mutually exclusive with --report).",
    )
    parser.add_argument(
        "--genres-dir",
        default=str(DEFAULT_GENRES_DIR),
        help="Directory containing genre definitions (default: examples/genres).",
    )
    parser.add_argument(
        "--state-dir",
        default=None,
        help="Writable state directory under output/ or system tempdir (default: temporary directory).",
    )
    parser.add_argument(
        "--python",
        dest="python_bin",
        default=sys.executable,
        help="Python executable used to launch service.live_analysis_server.",
    )
    parser.add_argument(
        "--node",
        dest="node_bin",
        default="node",
        help="Node executable used to launch editor/demo/server.js.",
    )
    parser.add_argument(
        "--hf-model-dir",
        default=None,
        help=f"Local HuggingFace ModernBERT directory for --profile gpu (default: {DEFAULT_HF_MODEL_DIR}).",
    )
    parser.add_argument(
        "--onnx-model",
        default=None,
        help=f"Local PT-05 ONNX model path for --profile cpu (default: {DEFAULT_CPU_ONNX_MODEL}).",
    )
    parser.add_argument(
        "--redundancy-threshold",
        type=float,
        default=None,
        help="Optional override for RD-01 cosine redundancy threshold.",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=120.0,
        help="Seconds to wait for both servers to pass health checks (default: 120).",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        default=False,
        help="Print ready metadata as a single JSON object to stdout.",
    )
    parser.add_argument(
        "--preset",
        choices=VALID_PRESETS,
        default=None,
        help="Explicit opt-in signal preset (e.g. 'stage1-live'); omitted preserves all I6 flags OFF.",
    )
    # Strict I6 opt-in flags (all default OFF):
    parser.add_argument("--enable-provisional-moves", action="store_true", default=False)
    parser.add_argument("--enable-contextual-density", action="store_true", default=False)
    parser.add_argument("--enable-cross-section-consistency", action="store_true", default=False)
    parser.add_argument("--consistency-claim-roles", action="store_true", default=False)
    parser.add_argument("--enable-section-pacing", action="store_true", default=False)
    parser.add_argument("--enable-source-coverage", action="store_true", default=False)
    parser.add_argument(
        "--sources",
        default=None,
        help="Opt-in path to a source file (.json/.csv/.tsv/.md/.txt) or directory (enables source_coverage; default: off per I6).",
    )
    parser.add_argument("--enable-nli", action="store_true", default=False)
    parser.add_argument("--enable-async-nli", action="store_true", default=False)
    parser.add_argument("--enable-marks", action="store_true", default=False)
    parser.add_argument(
        "--slow-llm-url",
        default=None,
        help="Opt-in local/LAN OpenAI-compatible gateway URL for LY-02 slow-layer review (default: off per I6).",
    )
    parser.add_argument(
        "--slow-llm-model",
        default=None,
        help="Model identifier for --slow-llm-url (required when --slow-llm-url is set).",
    )
    parser.add_argument(
        "--slow-triage-cutoff",
        type=float,
        default=None,
        help="Optional LY-03 triage confidence cutoff in [0.0, 1.0].",
    )
    return parser


def config_from_args(argv: Sequence[str] | None = None) -> LauncherConfig:
    """Parse CLI arguments into an unvalidated ``LauncherConfig``."""
    ns = build_parser().parse_args(argv)
    preset_flags = _STAGE1_LIVE_FLAGS if ns.preset == "stage1-live" else {}
    return LauncherConfig(
        profile=ns.profile,
        host=ns.host,
        ui_host=ns.ui_host,
        allow_lan_hosts=tuple(ns.allow_lan_hosts or ()),
        analysis_port=ns.analysis_port,
        ui_port=ns.ui_port,
        report=Path(ns.report) if ns.report is not None else None,
        dir=Path(ns.dir) if ns.dir is not None else None,
        genres_dir=Path(ns.genres_dir),
        state_dir=Path(ns.state_dir) if ns.state_dir is not None else None,
        python_bin=ns.python_bin,
        node_bin=ns.node_bin,
        hf_model_dir=Path(ns.hf_model_dir) if ns.hf_model_dir is not None else None,
        onnx_model=Path(ns.onnx_model) if ns.onnx_model is not None else None,
        redundancy_threshold=ns.redundancy_threshold,
        startup_timeout=ns.startup_timeout,
        json_output=ns.json_output,
        preset=ns.preset,
        enable_provisional_moves=bool(ns.enable_provisional_moves or preset_flags.get("enable_provisional_moves", False)),
        enable_contextual_density=bool(ns.enable_contextual_density or preset_flags.get("enable_contextual_density", False)),
        enable_cross_section_consistency=bool(
            ns.enable_cross_section_consistency or preset_flags.get("enable_cross_section_consistency", False)
        ),
        consistency_claim_roles=bool(ns.consistency_claim_roles or preset_flags.get("consistency_claim_roles", False)),
        enable_section_pacing=bool(ns.enable_section_pacing or preset_flags.get("enable_section_pacing", False)),
        enable_source_coverage=ns.enable_source_coverage,
        sources_path=Path(ns.sources) if ns.sources is not None else None,
        enable_nli=ns.enable_nli,
        enable_async_nli=ns.enable_async_nli,
        enable_marks=bool(ns.enable_marks or preset_flags.get("enable_marks", False)),
        slow_llm_url=ns.slow_llm_url,
        slow_llm_model=ns.slow_llm_model,
        slow_triage_cutoff=ns.slow_triage_cutoff,
    )


def resolve_effective_flags(config: LauncherConfig) -> dict[str, bool]:
    """Return effective I6 opt-in flag booleans, combining ``config.preset`` with explicit flags."""
    preset_flags = _STAGE1_LIVE_FLAGS if config.preset == "stage1-live" else {}
    return {
        "enable_provisional_moves": bool(
            config.enable_provisional_moves or preset_flags.get("enable_provisional_moves", False)
        ),
        "enable_marks": bool(config.enable_marks or preset_flags.get("enable_marks", False)),
        "enable_contextual_density": bool(
            config.enable_contextual_density or preset_flags.get("enable_contextual_density", False)
        ),
        "enable_section_pacing": bool(
            config.enable_section_pacing or preset_flags.get("enable_section_pacing", False)
        ),
        "enable_cross_section_consistency": bool(
            config.enable_cross_section_consistency or preset_flags.get("enable_cross_section_consistency", False)
        ),
        "consistency_claim_roles": bool(
            config.consistency_claim_roles or preset_flags.get("consistency_claim_roles", False)
        ),
        "enable_source_coverage": bool(config.enable_source_coverage or config.sources_path is not None),
        "enable_nli": bool(config.enable_nli),
        "enable_async_nli": bool(config.enable_async_nli),
    }


def active_signal_flags(config: LauncherConfig) -> tuple[str, ...]:
    """Return canonical names of enabled signal overlays (empty tuple when all I6 flags are OFF)."""
    eff = resolve_effective_flags(config)
    ordered: tuple[tuple[str, str], ...] = (
        ("enable_provisional_moves", "provisional_moves"),
        ("enable_marks", "marks"),
        ("enable_contextual_density", "contextual_density"),
        ("enable_section_pacing", "section_pacing"),
        ("enable_cross_section_consistency", "cross_section_consistency"),
        ("enable_source_coverage", "source_coverage"),
        ("enable_nli", "nli"),
        ("enable_async_nli", "async_nli"),
    )
    return tuple(name for key, name in ordered if eff[key])


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def validate_config(config: LauncherConfig, *, repo_root: Path = REPO_ROOT) -> LauncherConfig:
    """Validate ``LauncherConfig`` against I9 loopback, path, profile, and state-dir safety rules."""
    if config.profile not in VALID_PROFILES:
        raise ValueError(f"unsupported profile {config.profile!r}; expected one of {VALID_PROFILES}")

    if config.preset is not None and config.preset not in VALID_PRESETS:
        raise ValueError(f"unsupported preset {config.preset!r}; expected None or one of {VALID_PRESETS}")

    host = (config.host or "").strip()
    if host not in ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"I9 violation: non-loopback host {config.host!r} refused; allowed: {ALLOWED_LOOPBACK_HOSTS}"
        )

    if isinstance(config.allow_lan_hosts, str):
        raise ValueError("allow_lan_hosts must be a sequence of bare hostnames, not a single str (D-215)")
    normalized_lan_hosts = tuple(validate_lan_host(entry) for entry in config.allow_lan_hosts)

    if config.ui_host is not None:
        if not isinstance(config.ui_host, str) or not config.ui_host.strip():
            raise ValueError(f"I9/D-215 violation: invalid --ui-host {config.ui_host!r}")
        ui_host = config.ui_host.strip()
        if ui_host not in ALLOWED_LOOPBACK_HOSTS:
            if ui_host == "0.0.0.0":
                if not normalized_lan_hosts:
                    raise ValueError(
                        "I9/D-215 violation: --ui-host 0.0.0.0 requires at least one valid --allow-lan-host"
                    )
            else:
                raise ValueError(
                    f"I9/D-215 violation: non-loopback --ui-host {config.ui_host!r} refused; "
                    f"allowed: {ALLOWED_LOOPBACK_HOSTS} or '0.0.0.0' with --allow-lan-host"
                )

    for port_name, port_val in (("analysis_port", config.analysis_port), ("ui_port", config.ui_port)):
        if isinstance(port_val, bool) or not isinstance(port_val, int) or not (0 <= port_val <= 65535):
            raise ValueError(f"{port_name} must be an int in [0, 65535], got {port_val!r}")

    if config.startup_timeout <= 0:
        raise ValueError(f"startup_timeout must be > 0, got {config.startup_timeout!r}")

    if config.report is not None and config.dir is not None:
        raise ValueError("--report and --dir are mutually exclusive")

    if config.report is not None:
        if not config.report.exists():
            raise ValueError(f"--report path does not exist: {config.report}")
        if not config.report.is_file():
            raise ValueError(f"--report path is not a file: {config.report}")

    if config.dir is not None:
        if not config.dir.exists():
            raise ValueError(f"--dir path does not exist: {config.dir}")
        if not config.dir.is_dir():
            raise ValueError(f"--dir path is not a directory: {config.dir}")

    if not config.genres_dir.exists() or not config.genres_dir.is_dir():
        raise ValueError(f"--genres-dir must be an existing directory: {config.genres_dir}")

    if config.sources_path is not None:
        if not config.sources_path.exists():
            raise ValueError(f"--sources path does not exist: {config.sources_path}")

    if config.state_dir is not None:
        output_root = (repo_root / "output").resolve()
        temp_root = Path(tempfile.gettempdir()).resolve()
        resolved_state = config.state_dir.resolve()
        if not (_is_within(resolved_state, output_root) or _is_within(resolved_state, temp_root)):
            raise ValueError(
                f"--state-dir must reside under {output_root} or {temp_root} (fail-closed); got {config.state_dir}"
            )

    if (config.slow_llm_url is None) != (config.slow_llm_model is None):
        raise ValueError("--slow-llm-url and --slow-llm-model must either both be set or both be None")
    if config.slow_llm_url is not None:
        validate_gateway_url(config.slow_llm_url)
        if not isinstance(config.slow_llm_model, str) or not config.slow_llm_model.strip():
            raise ValueError("--slow-llm-model must be a non-empty string")
    if config.slow_triage_cutoff is not None:
        if (
            isinstance(config.slow_triage_cutoff, bool)
            or not isinstance(config.slow_triage_cutoff, (int, float))
            or not math.isfinite(float(config.slow_triage_cutoff))
            or not (0.0 <= float(config.slow_triage_cutoff) <= 1.0)
        ):
            raise ValueError(
                f"--slow-triage-cutoff must be a finite number in [0.0, 1.0], got {config.slow_triage_cutoff!r}"
            )

    return config


def build_analysis_command(config: LauncherConfig, *, state_dir: Path | None = None) -> list[str]:
    """Build the exact argv list for ``service.live_analysis_server serve``."""
    cmd: list[str] = [
        config.python_bin,
        "-m",
        "service.live_analysis_server",
        "serve",
        "--host",
        config.host,
        "--port",
        str(config.analysis_port),
    ]
    if config.profile == "gpu":
        hf_dir = config.hf_model_dir if config.hf_model_dir is not None else DEFAULT_HF_MODEL_DIR
        cmd.extend(
            [
                "--fast-classifier",
                "modernbert-hf",
                "--embedder",
                "bge-m3",
                "--device",
                "cuda",
                "--hf-model-dir",
                str(hf_dir),
            ]
        )
    elif config.profile == "cpu":
        onnx_path = config.onnx_model if config.onnx_model is not None else DEFAULT_CPU_ONNX_MODEL
        cmd.extend(
            [
                "--fast-classifier",
                "onnx-mlp",
                "--embedder",
                "hash-stub",
                "--device",
                "cpu",
                "--onnx-model",
                str(onnx_path),
            ]
        )
    else:
        raise ValueError(f"unsupported profile {config.profile!r}")

    if config.redundancy_threshold is not None:
        cmd.extend(["--redundancy-threshold", str(config.redundancy_threshold)])

    # Forward I6 opt-in flags ONLY when explicitly enabled (or via opt-in --preset).
    eff = resolve_effective_flags(config)
    opt_in_flags: tuple[tuple[bool, str], ...] = (
        (eff["enable_provisional_moves"], "--enable-provisional-moves"),
        (eff["enable_contextual_density"], "--enable-contextual-density"),
        (eff["enable_cross_section_consistency"], "--enable-cross-section-consistency"),
        (eff["consistency_claim_roles"], "--consistency-claim-roles"),
        (eff["enable_section_pacing"], "--enable-section-pacing"),
        (eff["enable_source_coverage"], "--enable-source-coverage"),
        (eff["enable_nli"], "--enable-nli"),
        (eff["enable_async_nli"], "--enable-async-nli"),
        (eff["enable_marks"], "--enable-marks"),
    )
    for enabled, flag in opt_in_flags:
        if enabled:
            cmd.append(flag)

    if eff["enable_section_pacing"] and DEFAULT_PACING_ENVELOPE.is_file():
        cmd.extend(["--pacing-envelope-json", str(DEFAULT_PACING_ENVELOPE)])

    if config.sources_path is not None:
        cmd.extend(["--sources", str(config.sources_path.resolve())])

    if config.slow_llm_url is not None:
        assert config.slow_llm_model is not None
        cmd.extend(
            [
                "--slow-llm-url",
                config.slow_llm_url,
                "--slow-llm-model",
                config.slow_llm_model,
            ]
        )
        if config.slow_triage_cutoff is not None:
            cmd.extend(["--slow-triage-cutoff", str(config.slow_triage_cutoff)])
        if state_dir is not None:
            cmd.extend(["--candidate-labels", str(state_dir / "slow-candidate-labels.jsonl")])
    return cmd


def build_ui_command(
    config: LauncherConfig,
    *,
    analysis_url: str,
    state_dir: Path,
    genres_dir: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    """Build the exact argv list for ``node editor/demo/server.js``."""
    server_js = (repo_root / "editor" / "demo" / "server.js").resolve()
    effective_genres_dir = (genres_dir if genres_dir is not None else config.genres_dir).resolve()
    cmd: list[str] = [
        config.node_bin,
        str(server_js),
        "--analysis-url",
        analysis_url,
        "--active-flags",
        ",".join(active_signal_flags(config)),
        "--genres-dir",
        str(effective_genres_dir),
        "--genre-store",
        str(state_dir / "genre-store.json"),
        "--settings-file",
        str(state_dir / "settings.json"),
        "--suppression-store",
        str(state_dir / "suppressions.jsonl"),
        "--candidate-labels",
        str(state_dir / "candidate-labels.jsonl"),
        "--recent-files",
        str(state_dir / "recent-files.json"),
        "--edit-log",
        str(state_dir / "edit-log.jsonl"),
        "--port",
        str(config.ui_port),
    ]
    if config.report is not None:
        cmd.extend(["--report", str(config.report.resolve())])
    else:
        target_dir = config.dir if config.dir is not None else (repo_root / "examples" / "demo")
        cmd.extend(["--dir", str(target_dir.resolve())])
    if config.sources_path is not None:
        cmd.append("--sources-attached")
    if config.ui_host is not None:
        cmd.extend(["--ui-host", config.ui_host.strip()])
    for lan_host in config.allow_lan_hosts:
        cmd.extend(["--allow-lan-host", validate_lan_host(lan_host)])
    return cmd


def _is_genre_json_file(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return (
        isinstance(data, dict)
        and isinstance(data.get("genre"), str)
        and bool(data["genre"].strip())
        and isinstance(data.get("moves"), list)
        and len(data["moves"]) > 0
        and isinstance(data.get("legend"), dict)
    )


def _prepare_genres_dir(source_dir: Path, state_dir: Path) -> Path:
    """Return a clean genres directory containing only valid genre JSON files.

    ``editor/demo/server.js`` loads every immediate ``*.json`` file under ``--genres-dir``
    as a genre definition and refuses symlinks or sidecars. When ``source_dir`` mixes
    ``genre.json`` with non-genre JSON sidecars (such as ``examples/demo``), stage regular
    copies of the valid genre files under ``<state_dir>/genres``.
    """
    resolved = source_dir.resolve()
    json_files = sorted(
        p for p in resolved.iterdir() if not p.name.startswith(".") and p.name.endswith(".json") and p.is_file()
    )
    valid_genres = [p for p in json_files if _is_genre_json_file(p)]
    if valid_genres and len(valid_genres) == len(json_files) and not source_dir.is_symlink():
        return resolved
    staged = state_dir / "genres"
    staged.mkdir(parents=True, exist_ok=True)
    os.chmod(staged, 0o700)
    for src in valid_genres:
        dst = staged / src.name
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o600)
    return staged


def _http_get_json(host: str, port: int, path: str, *, timeout: float = 2.0) -> tuple[int, Any]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status == 200:
            try:
                return resp.status, json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return resp.status, None
        return resp.status, None
    finally:
        conn.close()


def _drain_stream(stream: Any, ring: deque[str], on_line: Any = None) -> None:
    try:
        for line in iter(stream.readline, ""):
            text = line.rstrip("\r\n")
            ring.append(text)
            if on_line is not None:
                on_line(text)
    except Exception:
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass


def _terminate_process_group(proc: subprocess.Popen[str] | None, *, grace_seconds: float = 5.0) -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + max(0.1, grace_seconds)
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


class WorkbenchLauncher:
    """Manages the paired local analysis server and editor UI server lifecycle."""

    def __init__(self, config: LauncherConfig, *, repo_root: Path = REPO_ROOT) -> None:
        self._repo_root = repo_root.resolve()
        self._config = validate_config(config, repo_root=self._repo_root)
        self._analysis_proc: subprocess.Popen[str] | None = None
        self._ui_proc: subprocess.Popen[str] | None = None
        self._state_dir: Path | None = None
        self._owns_state_dir = False
        self._ready_info: dict[str, Any] | None = None
        self._analysis_stderr: deque[str] = deque(maxlen=50)
        self._ui_stderr: deque[str] = deque(maxlen=50)

    @property
    def analysis_proc(self) -> subprocess.Popen[str] | None:
        return self._analysis_proc

    @property
    def ui_proc(self) -> subprocess.Popen[str] | None:
        return self._ui_proc

    @property
    def ready_info(self) -> dict[str, Any] | None:
        return self._ready_info

    def _prepare_state_dir(self) -> Path:
        if self._config.state_dir is not None:
            path = self._config.state_dir.resolve()
            path.mkdir(parents=True, exist_ok=True)
            os.chmod(path, 0o700)
            self._owns_state_dir = False
            self._state_dir = path
            return path
        path = Path(tempfile.mkdtemp(prefix="workbench-state-")).resolve()
        os.chmod(path, 0o700)
        self._owns_state_dir = True
        self._state_dir = path
        return path

    def start(self) -> dict[str, Any]:
        """Start both servers, poll health endpoints until HTTP 200, and return ready metadata."""
        state_dir = self._prepare_state_dir()
        deadline = time.monotonic() + self._config.startup_timeout
        host = self._config.host

        try:
            # 1. Start local Python analysis server
            a_cmd = build_analysis_command(self._config, state_dir=state_dir)
            a_env = dict(os.environ)
            a_env["PYTHONUNBUFFERED"] = "1"
            a_env["HF_HUB_OFFLINE"] = "1"
            a_env["TRANSFORMERS_OFFLINE"] = "1"
            a_proc = subprocess.Popen(
                a_cmd,
                cwd=str(self._repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                start_new_session=True,
                env=a_env,
            )
            self._analysis_proc = a_proc

            a_port_holder: dict[str, int | None] = {
                "port": self._config.analysis_port if self._config.analysis_port > 0 else None
            }
            a_stdout_ring: deque[str] = deque(maxlen=50)

            def _on_analysis_stdout(line: str) -> None:
                if a_port_holder["port"] is not None:
                    return
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    return
                if isinstance(obj, dict) and isinstance(obj.get("url"), str):
                    parsed = urlparse(obj["url"])
                    if parsed.port:
                        a_port_holder["port"] = int(parsed.port)

            threading.Thread(
                target=_drain_stream, args=(a_proc.stdout, a_stdout_ring, _on_analysis_stdout), daemon=True
            ).start()
            threading.Thread(
                target=_drain_stream, args=(a_proc.stderr, self._analysis_stderr), daemon=True
            ).start()

            analysis_port = self._wait_for_analysis_health(host, a_port_holder, a_proc, deadline)
            analysis_url = f"http://{host}:{analysis_port}"

            # 2. Start local Node editor demo server wired to analysis_url and state_dir
            effective_genres_dir = _prepare_genres_dir(self._config.genres_dir, state_dir)
            u_cmd = build_ui_command(
                self._config,
                analysis_url=analysis_url,
                state_dir=state_dir,
                genres_dir=effective_genres_dir,
                repo_root=self._repo_root,
            )
            u_proc = subprocess.Popen(
                u_cmd,
                cwd=str(self._repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            self._ui_proc = u_proc

            u_port_holder: dict[str, int | None] = {
                "port": self._config.ui_port if self._config.ui_port > 0 else None
            }
            u_stdout_ring: deque[str] = deque(maxlen=50)

            def _on_ui_stdout(line: str) -> None:
                if u_port_holder["port"] is not None:
                    return
                m = _DEMO_URL_RE.search(line)
                if m:
                    parsed = urlparse(m.group(1))
                    if parsed.port:
                        u_port_holder["port"] = int(parsed.port)

            threading.Thread(
                target=_drain_stream, args=(u_proc.stdout, u_stdout_ring, _on_ui_stdout), daemon=True
            ).start()
            threading.Thread(
                target=_drain_stream, args=(u_proc.stderr, self._ui_stderr), daemon=True
            ).start()

            ui_port = self._wait_for_ui_health(host, u_port_holder, u_proc, deadline)
            ui_url = f"http://{host}:{ui_port}/"

            mode = "report" if self._config.report is not None else "dir"
            target = (
                str(self._config.report.resolve())
                if self._config.report is not None
                else str((self._config.dir or (self._repo_root / "examples" / "demo")).resolve())
            )
            active_flags = active_signal_flags(self._config)
            effective_ui_host = (
                self._config.ui_host.strip() if self._config.ui_host is not None else host
            )
            normalized_lan_hosts = [validate_lan_host(h) for h in self._config.allow_lan_hosts]
            self._ready_info = {
                "status": "ready",
                "profile": self._config.profile,
                "preset": self._config.preset,
                "active_flags": list(active_flags),
                "host": host,
                "ui_host": effective_ui_host,
                "allow_lan_hosts": normalized_lan_hosts,
                "analysis_port": analysis_port,
                "ui_port": ui_port,
                "analysis_url": analysis_url,
                "ui_url": ui_url,
                "analysis_pid": a_proc.pid,
                "ui_pid": u_proc.pid,
                "state_dir": str(state_dir),
                "candidate_labels_file": str(state_dir / "candidate-labels.jsonl"),
                "recent_files_file": str(state_dir / "recent-files.json"),
                "edit_log_file": str(state_dir / "edit-log.jsonl"),
                "mode": mode,
                "target": target,
                "sources_attached": self._config.sources_path is not None,
                "slow_path_enabled": self._config.slow_llm_url is not None,
            }
            if self._config.sources_path is not None:
                self._ready_info["sources_path"] = str(self._config.sources_path.resolve())
            if self._config.slow_llm_url is not None:
                self._ready_info["slow_candidate_labels_path"] = str(
                    state_dir / "slow-candidate-labels.jsonl"
                )
            return dict(self._ready_info)
        except Exception:
            self.stop()
            raise

    def _wait_for_analysis_health(
        self,
        host: str,
        port_holder: dict[str, int | None],
        proc: subprocess.Popen[str],
        deadline: float,
    ) -> int:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err_tail = "\n".join(self._analysis_stderr)
                raise RuntimeError(
                    f"analysis server exited early (code={proc.returncode}):\n{err_tail}"
                )
            port = port_holder["port"]
            if port is not None:
                try:
                    status, _ = _http_get_json(host, port, "/v1/debug", timeout=2.0)
                    if status == 200:
                        return port
                except OSError:
                    pass
            time.sleep(0.1)
        err_tail = "\n".join(self._analysis_stderr)
        raise TimeoutError(f"timed out waiting for analysis server /v1/debug:\n{err_tail}")

    def _wait_for_ui_health(
        self,
        host: str,
        port_holder: dict[str, int | None],
        proc: subprocess.Popen[str],
        deadline: float,
    ) -> int:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err_tail = "\n".join(self._ui_stderr)
                raise RuntimeError(f"UI server exited early (code={proc.returncode}):\n{err_tail}")
            port = port_holder["port"]
            if port is not None:
                try:
                    status, payload = _http_get_json(host, port, "/api/analysis/status", timeout=2.0)
                    if status == 200 and isinstance(payload, dict) and payload.get("enabled") is True:
                        return port
                except OSError:
                    pass
            time.sleep(0.1)
        err_tail = "\n".join(self._ui_stderr)
        raise TimeoutError(f"timed out waiting for UI server /api/analysis/status:\n{err_tail}")

    def stop(self, grace_seconds: float = 5.0) -> None:
        """Stop both child process groups cleanly with zero orphaned processes."""
        _terminate_process_group(self._ui_proc, grace_seconds=grace_seconds)
        _terminate_process_group(self._analysis_proc, grace_seconds=grace_seconds)
        if self._owns_state_dir and self._state_dir is not None and self._state_dir.exists():
            shutil.rmtree(self._state_dir, ignore_errors=True)
            self._owns_state_dir = False

    def __enter__(self) -> WorkbenchLauncher:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.stop()


def format_ready_banner(info: dict[str, Any]) -> str:
    """Format a concise human-readable ready banner for terminal use."""
    preset = info.get("preset")
    preset_part = f", preset={preset}" if preset else ""
    active_flags = info.get("active_flags")
    if isinstance(active_flags, (list, tuple)):
        flags_line = f"  Active flags: {', '.join(active_flags) if active_flags else 'none (I6 default-OFF)'}\n"
    else:
        flags_line = ""
    return (
        f"Stage-1 Workbench ready ({info['profile']} profile{preset_part}, offline loopback)\n"
        f"  UI URL:       {info['ui_url']} (pid {info['ui_pid']})\n"
        f"  Analysis URL: {info['analysis_url']} (pid {info['analysis_pid']})\n"
        f"{flags_line}"
        f"  Mode:         {info['mode']} ({info['target']})\n"
        f"  State dir:    {info['state_dir']}\n"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python3 -m service.workbench_launcher``."""
    try:
        config = validate_config(config_from_args(argv))
    except ValueError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    stop_event = threading.Event()

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    prev_int = signal.signal(signal.SIGINT, _handle_signal)
    prev_term = signal.signal(signal.SIGTERM, _handle_signal)

    launcher = WorkbenchLauncher(config)
    try:
        info = launcher.start()
        if config.json_output:
            sys.stdout.write(json.dumps(info, sort_keys=True) + "\n")
        else:
            sys.stdout.write(format_ready_banner(info))
        sys.stdout.flush()

        while not stop_event.is_set():
            if launcher.analysis_proc is not None and launcher.analysis_proc.poll() is not None:
                sys.stderr.write(
                    f"analysis server exited unexpectedly (code={launcher.analysis_proc.returncode})\n"
                )
                return 1
            if launcher.ui_proc is not None and launcher.ui_proc.poll() is not None:
                sys.stderr.write(
                    f"UI server exited unexpectedly (code={launcher.ui_proc.returncode})\n"
                )
                return 1
            stop_event.wait(timeout=0.25)
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        launcher.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
