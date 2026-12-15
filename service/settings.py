"""Local persisted application settings store (AP-04).

Strictly enforces:
- Invariant I6: no gated signal default may be enabled while any of its gates
  in ``analysis/signal_gates.py`` / ``experiments/results/G-*.md`` is not ``passed``.
- Invariant I8: no combined quality score setting or weight (unknown keys fail closed).
- Invariant I9: offline by default (``remote_model_opt_in=False``, loopback-only
  endpoints validated via ``service/network_guard.py`` unless explicitly opted in).

Unwired by design until ``AP-01`` / app shell connects settings UI and runtime services.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit

from analysis import signal_gates as sg
from service.network_guard import NetworkGuardError, NetworkPolicy, check_url

SCHEMA_VERSION = 1

VALID_THEMES = ("light", "dark", "system")
VALID_PERFORMANCE_TIERS = ("fast", "balanced", "thorough")
VALID_GRANULARITIES = ("sentence", "paragraph", "section")

_HTTP_SCHEMES = frozenset({"http", "https"})
_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "models",
        "overlay_defaults",
        "theme",
        "performance_tier",
        "remote_model_opt_in",
        "remote_allowed_hosts",
    }
)
_MODEL_KEYS = frozenset(
    {
        "embedding_model",
        "fast_classifier",
        "slow_llm_model",
        "local_endpoint",
        "remote_endpoint",
    }
)
_OVERLAY_KEYS = frozenset({"enabled", "granularity", "signals"})

_DEFAULT_EMBEDDING_MODEL = "local-default"
_DEFAULT_SLOW_LLM_MODEL = "local-default"
_DEFAULT_LOCAL_ENDPOINT = "http://127.0.0.1:8000"


class SettingsError(ValueError):
    """Raised when settings fail schema, invariant, or storage validation."""


@dataclass(frozen=True)
class ModelSettings:
    """Model selection and endpoint configuration."""

    embedding_model: str
    fast_classifier: str | None
    slow_llm_model: str
    local_endpoint: str
    remote_endpoint: str | None


@dataclass(frozen=True)
class OverlayDefaults:
    """Default overlay display settings and per-signal enable flags."""

    enabled: bool
    granularity: str
    signals: Mapping[str, bool]

    def __post_init__(self) -> None:
        if not isinstance(self.signals, Mapping):
            raise SettingsError("overlay_defaults.signals must be a mapping")
        object.__setattr__(self, "signals", MappingProxyType(dict(self.signals)))


@dataclass(frozen=True)
class AppSettings:
    """Validated local application settings."""

    schema_version: int
    models: ModelSettings
    overlay_defaults: OverlayDefaults
    theme: str
    performance_tier: str
    remote_model_opt_in: bool
    remote_allowed_hosts: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return settings_to_dict(self)


def settings_to_dict(settings: AppSettings) -> dict[str, Any]:
    """Serialize ``AppSettings`` to a plain JSON-compatible dict with defensive copies."""
    if not isinstance(settings, AppSettings):
        raise SettingsError(f"settings must be an AppSettings instance, got {type(settings).__name__}")
    return {
        "schema_version": settings.schema_version,
        "models": {
            "embedding_model": settings.models.embedding_model,
            "fast_classifier": settings.models.fast_classifier,
            "slow_llm_model": settings.models.slow_llm_model,
            "local_endpoint": settings.models.local_endpoint,
            "remote_endpoint": settings.models.remote_endpoint,
        },
        "overlay_defaults": {
            "enabled": settings.overlay_defaults.enabled,
            "granularity": settings.overlay_defaults.granularity,
            "signals": dict(settings.overlay_defaults.signals),
        },
        "theme": settings.theme,
        "performance_tier": settings.performance_tier,
        "remote_model_opt_in": settings.remote_model_opt_in,
        "remote_allowed_hosts": list(settings.remote_allowed_hosts),
    }


def default_settings() -> AppSettings:
    """Return valid offline-first defaults with every gated signal off (I6, I9)."""
    signals = {kind: False for kind in sg.default_flags()}
    return AppSettings(
        schema_version=SCHEMA_VERSION,
        models=ModelSettings(
            embedding_model=_DEFAULT_EMBEDDING_MODEL,
            fast_classifier=None,
            slow_llm_model=_DEFAULT_SLOW_LLM_MODEL,
            local_endpoint=_DEFAULT_LOCAL_ENDPOINT,
            remote_endpoint=None,
        ),
        overlay_defaults=OverlayDefaults(
            enabled=True,
            granularity="sentence",
            signals=signals,
        ),
        theme="system",
        performance_tier="balanced",
        remote_model_opt_in=False,
        remote_allowed_hosts=(),
    )


def to_network_policy(settings: AppSettings) -> NetworkPolicy:
    """Derive the ``NetworkPolicy`` corresponding to ``settings`` (I9)."""
    if not isinstance(settings, AppSettings):
        raise SettingsError(f"settings must be an AppSettings instance, got {type(settings).__name__}")
    if not settings.remote_model_opt_in:
        return NetworkPolicy()
    try:
        return NetworkPolicy.allow_remote(settings.remote_allowed_hosts)
    except ValueError as exc:
        raise SettingsError(f"remote_allowed_hosts: {exc}") from exc


def _require_exact_keys(obj: Mapping[str, Any], expected: frozenset[str], scope: str) -> None:
    keys = set(obj.keys())
    unknown = sorted(keys - expected)
    if unknown:
        raise SettingsError(f"{scope}: unknown key(s): {', '.join(unknown)}")
    missing = sorted(expected - keys)
    if missing:
        raise SettingsError(f"{scope}: missing required key(s): {', '.join(missing)}")


def _require_non_empty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SettingsError(f"{field} must be a non-empty string")
    return value


def _require_optional_non_empty_str(value: Any, field: str) -> str | None:
    if value is None:
        return None
    return _require_non_empty_str(value, field)


def _require_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise SettingsError(f"{field} must be a boolean")
    return value


def _require_enum(value: Any, allowed: tuple[str, ...], field: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise SettingsError(f"{field} must be one of {allowed}, got {value!r}")
    return value


def _require_http_url(url: Any, policy: NetworkPolicy, field: str) -> str:
    url_str = _require_non_empty_str(url, field)
    stripped = url_str.strip()
    try:
        parts = urlsplit(stripped)
    except ValueError as exc:
        raise SettingsError(f"{field}: unparsable URL {url!r}") from exc
    if parts.scheme.lower() not in _HTTP_SCHEMES:
        raise SettingsError(f"{field}: scheme must be http or https, got {parts.scheme!r}")
    try:
        check_url(stripped, policy)
    except NetworkGuardError as exc:
        raise SettingsError(f"{field}: {exc}") from exc
    return stripped


def _normalize_host(host: Any) -> str:
    if not isinstance(host, str) or not host.strip():
        raise SettingsError("remote_allowed_hosts entries must be non-empty strings")
    raw = host.strip().lower()
    if any(ch.isspace() for ch in raw) or any(ch in raw for ch in ("/", "@", "?", "#")):
        raise SettingsError(f"remote_allowed_hosts: invalid host {host!r}")
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    raw = raw.rstrip(".")
    if not raw:
        raise SettingsError(f"remote_allowed_hosts: invalid host {host!r}")
    return raw


def _validate_remote_hosts(raw_hosts: Any) -> tuple[str, ...]:
    if not isinstance(raw_hosts, (list, tuple)):
        raise SettingsError("remote_allowed_hosts must be a list of host strings")
    seen: set[str] = set()
    normalized: list[str] = []
    for entry in raw_hosts:
        host = _normalize_host(entry)
        if host not in seen:
            seen.add(host)
            normalized.append(host)
    return tuple(normalized)


def _validate_signals(raw_signals: Any, *, results_dir: Path | None) -> dict[str, bool]:
    if not isinstance(raw_signals, Mapping):
        raise SettingsError("overlay_defaults.signals must be a mapping")
    base_flags = sg.default_flags()
    unknown = sorted(set(raw_signals.keys()) - set(base_flags.keys()))
    if unknown:
        raise SettingsError(
            f"overlay_defaults.signals: unknown signal kind(s): {', '.join(unknown)}"
        )

    merged: dict[str, bool] = {}
    for kind in base_flags:
        if kind in raw_signals:
            merged[kind] = _require_bool(raw_signals[kind], f"overlay_defaults.signals.{kind}")
        else:
            merged[kind] = False

    flag_map = {
        kind: sg.SignalFlag(kind, flag.gates, merged[kind])
        for kind, flag in base_flags.items()
    }
    all_gates = sorted({gate for flag in base_flags.values() for gate in flag.gates})
    effective_results_dir = sg.DEFAULT_RESULTS_DIR if results_dir is None else Path(results_dir)
    passed = sg.passed_gates(all_gates, effective_results_dir)
    violations = sg.check(flag_map, passed)
    if violations:
        raise SettingsError(
            "overlay_defaults.signals violates invariant I6: " + "; ".join(violations)
        )
    return merged


def validate_settings(raw: Mapping[str, Any], *, results_dir: Path | None = None) -> AppSettings:
    """Validate a raw settings mapping into an immutable ``AppSettings`` (I6, I8, I9)."""
    if not isinstance(raw, Mapping):
        raise SettingsError("settings must be a JSON object")

    _require_exact_keys(raw, _TOP_LEVEL_KEYS, "settings")

    schema_version = raw["schema_version"]
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise SettingsError(f"schema_version must be integer {SCHEMA_VERSION}, got {schema_version!r}")
    if schema_version != SCHEMA_VERSION:
        raise SettingsError(
            f"schema_version must be {SCHEMA_VERSION}, got {schema_version!r}"
        )

    theme = _require_enum(raw["theme"], VALID_THEMES, "theme")
    performance_tier = _require_enum(
        raw["performance_tier"], VALID_PERFORMANCE_TIERS, "performance_tier"
    )
    remote_opt_in = _require_bool(raw["remote_model_opt_in"], "remote_model_opt_in")
    remote_hosts = _validate_remote_hosts(raw["remote_allowed_hosts"])

    raw_models = raw["models"]
    if not isinstance(raw_models, Mapping):
        raise SettingsError("models must be a JSON object")
    _require_exact_keys(raw_models, _MODEL_KEYS, "models")

    embedding_model = _require_non_empty_str(
        raw_models["embedding_model"], "models.embedding_model"
    )
    fast_classifier = _require_optional_non_empty_str(
        raw_models["fast_classifier"], "models.fast_classifier"
    )
    slow_llm_model = _require_non_empty_str(
        raw_models["slow_llm_model"], "models.slow_llm_model"
    )
    local_endpoint = _require_http_url(
        raw_models["local_endpoint"], NetworkPolicy(), "models.local_endpoint"
    )

    raw_remote_endpoint = raw_models["remote_endpoint"]
    if not remote_opt_in:
        if raw_remote_endpoint is not None:
            raise SettingsError(
                "models.remote_endpoint must be null when remote_model_opt_in is false (invariant I9)"
            )
        if remote_hosts:
            raise SettingsError(
                "remote_allowed_hosts must be empty when remote_model_opt_in is false (invariant I9)"
            )
        remote_endpoint: str | None = None
    else:
        if not remote_hosts:
            raise SettingsError(
                "remote_allowed_hosts must be non-empty when remote_model_opt_in is true (invariant I9)"
            )
        try:
            remote_policy = NetworkPolicy.allow_remote(remote_hosts)
        except ValueError as exc:
            raise SettingsError(f"remote_allowed_hosts: {exc}") from exc
        if raw_remote_endpoint is None:
            raise SettingsError(
                "models.remote_endpoint must be set when remote_model_opt_in is true (invariant I9)"
            )
        remote_endpoint = _require_http_url(
            raw_remote_endpoint, remote_policy, "models.remote_endpoint"
        )

    raw_overlay = raw["overlay_defaults"]
    if not isinstance(raw_overlay, Mapping):
        raise SettingsError("overlay_defaults must be a JSON object")
    _require_exact_keys(raw_overlay, _OVERLAY_KEYS, "overlay_defaults")

    overlay_enabled = _require_bool(raw_overlay["enabled"], "overlay_defaults.enabled")
    granularity = _require_enum(
        raw_overlay["granularity"], VALID_GRANULARITIES, "overlay_defaults.granularity"
    )
    signals = _validate_signals(raw_overlay["signals"], results_dir=results_dir)

    return AppSettings(
        schema_version=schema_version,
        models=ModelSettings(
            embedding_model=embedding_model,
            fast_classifier=fast_classifier,
            slow_llm_model=slow_llm_model,
            local_endpoint=local_endpoint,
            remote_endpoint=remote_endpoint,
        ),
        overlay_defaults=OverlayDefaults(
            enabled=overlay_enabled,
            granularity=granularity,
            signals=signals,
        ),
        theme=theme,
        performance_tier=performance_tier,
        remote_model_opt_in=remote_opt_in,
        remote_allowed_hosts=remote_hosts,
    )


class SettingsStore:
    """Atomic local JSON persistence for ``AppSettings``."""

    def __init__(self, path: Path | str, *, results_dir: Path | None = None) -> None:
        self.path = Path(path)
        self.results_dir = None if results_dir is None else Path(results_dir)

    def load(self) -> AppSettings:
        """Load and validate settings from disk, or return defaults if absent."""
        if not self.path.exists():
            return default_settings()
        try:
            text = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise SettingsError(f"failed to read settings file {self.path}: {exc}") from exc
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SettingsError(f"corrupt JSON in settings file {self.path}: {exc}") from exc
        return validate_settings(raw, results_dir=self.results_dir)

    def save(self, settings: AppSettings) -> AppSettings:
        """Re-validate ``settings`` and persist atomically (temp + fsync + replace)."""
        validated = validate_settings(settings_to_dict(settings), results_dir=self.results_dir)
        payload = json.dumps(settings_to_dict(validated), indent=2, sort_keys=True) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(payload)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self.path)
            tmp_path = None
        except OSError as exc:
            raise SettingsError(f"failed to save settings file {self.path}: {exc}") from exc
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        return validated

    def update(self, patch: Mapping[str, Any]) -> AppSettings:
        """Load current settings, deep-merge ``patch``, validate, and save atomically."""
        if not isinstance(patch, Mapping):
            raise SettingsError("patch must be a mapping")

        current = settings_to_dict(self.load())
        merged: dict[str, Any] = dict(current)
        merged["models"] = dict(current["models"])
        merged["overlay_defaults"] = dict(current["overlay_defaults"])
        merged["overlay_defaults"]["signals"] = dict(current["overlay_defaults"]["signals"])

        for key, value in patch.items():
            if key == "models" and isinstance(value, Mapping):
                merged["models"].update(value)
            elif key == "overlay_defaults" and isinstance(value, Mapping):
                for sub_key, sub_val in value.items():
                    if sub_key == "signals" and isinstance(sub_val, Mapping):
                        merged["overlay_defaults"]["signals"].update(sub_val)
                    else:
                        merged["overlay_defaults"][sub_key] = sub_val
            else:
                merged[key] = value

        # Toggling remote_model_opt_in from True -> False clears remote fields cleanly
        # unless the caller also passed conflicting remote values (which fail validation).
        if current["remote_model_opt_in"] is True and patch.get("remote_model_opt_in") is False:
            if "remote_allowed_hosts" not in patch:
                merged["remote_allowed_hosts"] = []
            patch_models = patch.get("models")
            if not (isinstance(patch_models, Mapping) and "remote_endpoint" in patch_models):
                if isinstance(merged.get("models"), dict):
                    merged["models"]["remote_endpoint"] = None

        validated = validate_settings(merged, results_dir=self.results_dir)
        return self.save(validated)
