"""AP-04: local settings store with I6/I8/I9 enforcement."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from analysis import signal_gates as sg
from analysis import signals as sig_mod
from service.network_guard import NetworkGuardError, NetworkPolicy, check_url
from service.settings import (
    SCHEMA_VERSION,
    VALID_GRANULARITIES,
    VALID_PERFORMANCE_TIERS,
    VALID_THEMES,
    AppSettings,
    ModelSettings,
    OverlayDefaults,
    SettingsError,
    SettingsStore,
    default_settings,
    settings_to_dict,
    to_network_policy,
    validate_settings,
)

PASS_VERDICT_MD = "# {gate} — test\n\n## Verdict\npassed — operator\n"
FAIL_VERDICT_MD = "# {gate} — test\n\n## Verdict\nfailed — operator\n"


def _write_gate(results_dir: Path, gate: str, passed: bool = True) -> None:
    template = PASS_VERDICT_MD if passed else FAIL_VERDICT_MD
    (results_dir / f"{gate}.md").write_text(template.format(gate=gate), encoding="utf-8")


class DefaultsAndImmutabilityTest(unittest.TestCase):
    def test_default_settings_offline_first_and_all_i6_signals_false(self) -> None:
        s = default_settings()
        self.assertIsInstance(s, AppSettings)
        self.assertEqual(s.schema_version, SCHEMA_VERSION)
        self.assertEqual(s.schema_version, 1)
        self.assertFalse(s.remote_model_opt_in)
        self.assertEqual(s.remote_allowed_hosts, ())
        self.assertEqual(s.models.local_endpoint, "http://127.0.0.1:8000")
        self.assertIsNone(s.models.remote_endpoint)
        self.assertTrue(s.models.embedding_model.strip())
        self.assertTrue(s.models.slow_llm_model.strip())
        self.assertEqual(s.theme, "system")
        self.assertEqual(s.performance_tier, "balanced")
        self.assertTrue(s.overlay_defaults.enabled)
        self.assertEqual(s.overlay_defaults.granularity, "sentence")

        expected_kinds = set(sg.default_flags().keys())
        self.assertEqual(set(s.overlay_defaults.signals.keys()), expected_kinds)
        for kind, enabled in s.overlay_defaults.signals.items():
            self.assertIs(enabled, False, f"signal {kind!r} must default to False (I6)")

    def test_enums_match_spec(self) -> None:
        self.assertEqual(VALID_THEMES, ("light", "dark", "system"))
        self.assertEqual(VALID_PERFORMANCE_TIERS, ("fast", "balanced", "thorough"))
        self.assertEqual(VALID_GRANULARITIES, ("sentence", "paragraph", "section"))

    def test_dataclasses_and_signals_are_immutable(self) -> None:
        s = default_settings()
        with self.assertRaises(FrozenInstanceError):
            s.theme = "dark"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            s.models.local_endpoint = "http://localhost:9000"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            s.overlay_defaults.enabled = False  # type: ignore[misc]
        with self.assertRaises(TypeError):
            s.overlay_defaults.signals["move"] = True  # type: ignore[index]


class ValidationTest(unittest.TestCase):
    def _raw_defaults(self) -> dict:
        return settings_to_dict(default_settings())

    def test_valid_round_trip(self) -> None:
        raw = self._raw_defaults()
        validated = validate_settings(raw)
        self.assertEqual(validated, default_settings())

    def test_schema_version_rejects_wrong_or_bool(self) -> None:
        for bad in (0, 2, "1", True, False, None, 1.0):
            raw = self._raw_defaults()
            raw["schema_version"] = bad
            with self.subTest(schema_version=bad), self.assertRaises(SettingsError) as ctx:
                validate_settings(raw)
            self.assertIn("schema_version", str(ctx.exception))

    def test_rejects_unknown_top_level_and_i8_keys(self) -> None:
        for key in ("unknown_key", "quality_score", "quality_weights", "overall_score"):
            raw = self._raw_defaults()
            raw[key] = 0.5
            with self.subTest(key=key), self.assertRaises(SettingsError) as ctx:
                validate_settings(raw)
            self.assertIn(key, str(ctx.exception))

    def test_rejects_unknown_nested_keys(self) -> None:
        raw = self._raw_defaults()
        raw["models"]["extra_model"] = "foo"
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw)
        self.assertIn("extra_model", str(ctx.exception))

        raw2 = self._raw_defaults()
        raw2["overlay_defaults"]["quality_weight"] = 1.0
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw2)
        self.assertIn("quality_weight", str(ctx.exception))

    def test_rejects_invalid_enums(self) -> None:
        raw = self._raw_defaults()
        raw["theme"] = "neon"
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw)
        self.assertIn("theme", str(ctx.exception))

        raw = self._raw_defaults()
        raw["performance_tier"] = "turbo"
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw)
        self.assertIn("performance_tier", str(ctx.exception))

        raw = self._raw_defaults()
        raw["overlay_defaults"]["granularity"] = "word"
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw)
        self.assertIn("granularity", str(ctx.exception))

    def test_rejects_empty_whitespace_and_wrong_types(self) -> None:
        for field in ("embedding_model", "slow_llm_model"):
            for bad in ("", "   ", True, 123, None):
                raw = self._raw_defaults()
                raw["models"][field] = bad
                with self.subTest(field=field, bad=bad), self.assertRaises(SettingsError) as ctx:
                    validate_settings(raw)
                self.assertIn(field, str(ctx.exception))

        for bad in ("", "   ", True, 123):
            raw = self._raw_defaults()
            raw["models"]["fast_classifier"] = bad
            with self.subTest(fast_classifier=bad), self.assertRaises(SettingsError) as ctx:
                validate_settings(raw)
            self.assertIn("fast_classifier", str(ctx.exception))

        raw = self._raw_defaults()
        raw["overlay_defaults"]["enabled"] = 1
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw)
        self.assertIn("enabled", str(ctx.exception))

        raw = self._raw_defaults()
        raw["remote_model_opt_in"] = "false"
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw)
        self.assertIn("remote_model_opt_in", str(ctx.exception))

    def test_missing_signal_keys_default_to_false_and_unknown_signal_rejected(self) -> None:
        raw = self._raw_defaults()
        raw["overlay_defaults"]["signals"] = {}
        validated = validate_settings(raw)
        self.assertEqual(set(validated.overlay_defaults.signals), set(sg.default_flags()))
        self.assertTrue(all(v is False for v in validated.overlay_defaults.signals.values()))

        raw_unknown = self._raw_defaults()
        raw_unknown["overlay_defaults"]["signals"]["quality_index"] = False
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw_unknown)
        self.assertIn("quality_index", str(ctx.exception))

        raw_nonbool = self._raw_defaults()
        raw_nonbool["overlay_defaults"]["signals"]["move"] = 0
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw_nonbool)
        self.assertIn("move", str(ctx.exception))


class InvariantI9NetworkTest(unittest.TestCase):
    def _raw_defaults(self) -> dict:
        return settings_to_dict(default_settings())

    def test_local_endpoint_accepts_loopback(self) -> None:
        for url in (
            "http://127.0.0.1:8000",
            "http://localhost:11434/v1",
            "http://[::1]:8000",
            "https://127.0.0.1:8443",
        ):
            raw = self._raw_defaults()
            raw["models"]["local_endpoint"] = url
            s = validate_settings(raw)
            self.assertEqual(s.models.local_endpoint, url)

    def test_local_endpoint_refuses_non_loopback_and_ipv4_mapped_ipv6(self) -> None:
        bad_urls = (
            "https://api.example.com/v1",
            "http://10.0.0.5:8000",
            "http://8.8.8.8:8000",
            "http://[::ffff:127.0.0.1]:8000",
            "http://[::ffff:7f00:1]:8000",
            "file:///etc/passwd",
            "ws://127.0.0.1:8000",
            "",
            "not-a-url",
        )
        for url in bad_urls:
            raw = self._raw_defaults()
            raw["models"]["local_endpoint"] = url
            with self.subTest(url=url), self.assertRaises(SettingsError) as ctx:
                validate_settings(raw)
            self.assertIn("local_endpoint", str(ctx.exception))

    def test_opt_in_false_refuses_remote_endpoint_or_hosts(self) -> None:
        raw = self._raw_defaults()
        raw["models"]["remote_endpoint"] = "https://api.example.com/v1"
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw)
        self.assertIn("remote_endpoint", str(ctx.exception))

        raw2 = self._raw_defaults()
        raw2["remote_allowed_hosts"] = ["api.example.com"]
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw2)
        self.assertIn("remote_allowed_hosts", str(ctx.exception))

    def test_opt_in_true_requires_matching_hosts_and_valid_endpoint(self) -> None:
        # Missing hosts
        raw = self._raw_defaults()
        raw["remote_model_opt_in"] = True
        raw["models"]["remote_endpoint"] = "https://api.example.com/v1"
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw)
        self.assertIn("remote_allowed_hosts", str(ctx.exception))

        # Missing remote_endpoint
        raw = self._raw_defaults()
        raw["remote_model_opt_in"] = True
        raw["remote_allowed_hosts"] = ["api.example.com"]
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw)
        self.assertIn("remote_endpoint", str(ctx.exception))

        # Host mismatch
        raw = self._raw_defaults()
        raw["remote_model_opt_in"] = True
        raw["remote_allowed_hosts"] = ["api.example.com"]
        raw["models"]["remote_endpoint"] = "https://other.example.com/v1"
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw)
        self.assertIn("remote_endpoint", str(ctx.exception))

        # Non-http(s) scheme
        raw = self._raw_defaults()
        raw["remote_model_opt_in"] = True
        raw["remote_allowed_hosts"] = ["api.example.com"]
        raw["models"]["remote_endpoint"] = "wss://api.example.com/v1"
        with self.assertRaises(SettingsError) as ctx:
            validate_settings(raw)
        self.assertIn("remote_endpoint", str(ctx.exception))

        # Non-list remote_allowed_hosts or host with scheme/whitespace
        for bad_hosts in ("api.example.com", ["https://api.example.com"], ["bad host"], [""]):
            raw = self._raw_defaults()
            raw["remote_model_opt_in"] = True
            raw["remote_allowed_hosts"] = bad_hosts
            raw["models"]["remote_endpoint"] = "https://api.example.com/v1"
            with self.subTest(bad_hosts=bad_hosts), self.assertRaises(SettingsError) as ctx:
                validate_settings(raw)
            self.assertIn("remote_allowed_hosts", str(ctx.exception))

        # Valid opt-in
        raw = self._raw_defaults()
        raw["remote_model_opt_in"] = True
        raw["remote_allowed_hosts"] = ["API.Example.com"]
        raw["models"]["remote_endpoint"] = "https://api.example.com/v1"
        s = validate_settings(raw)
        self.assertTrue(s.remote_model_opt_in)
        self.assertEqual(s.remote_allowed_hosts, ("api.example.com",))
        self.assertEqual(s.models.remote_endpoint, "https://api.example.com/v1")

        policy = to_network_policy(s)
        self.assertEqual(policy, NetworkPolicy.allow_remote(("api.example.com",)))
        check_url("https://api.example.com/v1", policy)
        with self.assertRaises(NetworkGuardError):
            check_url("https://evil.example.com/v1", policy)

    def test_to_network_policy_default_is_loopback_only(self) -> None:
        policy = to_network_policy(default_settings())
        self.assertEqual(policy, NetworkPolicy())
        self.assertFalse(policy.remote_enabled)
        self.assertEqual(policy.allowed_hosts, frozenset())


class InvariantI6SignalGateTest(unittest.TestCase):
    def _raw_defaults(self) -> dict:
        return settings_to_dict(default_settings())

    def test_empty_results_dir_refuses_enabling_any_signal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            empty_dir = Path(td)
            for kind in sig_mod.registered_kinds():
                raw = self._raw_defaults()
                raw["overlay_defaults"]["signals"][kind.name] = True
                with self.subTest(kind=kind.name), self.assertRaises(SettingsError) as ctx:
                    validate_settings(raw, results_dir=empty_dir)
                msg = str(ctx.exception)
                self.assertIn(kind.name, msg)
                for gate in kind.gate:
                    self.assertIn(gate, msg)

    def test_real_results_dir_refuses_enabling_any_unpassed_signal(self) -> None:
        all_gates = {g for kind in sig_mod.registered_kinds() for g in kind.gate}
        passed = sg.passed_gates(all_gates, sg.DEFAULT_RESULTS_DIR)
        self.assertIn("G-04", passed)
        for kind in sig_mod.registered_kinds():
            raw = self._raw_defaults()
            raw["overlay_defaults"]["signals"][kind.name] = True
            missing = [g for g in kind.gate if g not in passed]
            with self.subTest(kind=kind.name):
                if missing:
                    with self.assertRaises(SettingsError) as ctx:
                        validate_settings(raw)
                    msg = str(ctx.exception)
                    self.assertIn(kind.name, msg)
                    for gate in missing:
                        self.assertIn(gate, msg)
                else:
                    validated = validate_settings(raw)
                    self.assertTrue(validated.overlay_defaults.signals[kind.name])

    def test_temp_results_dir_allows_enabling_when_all_gates_passed(self) -> None:
        # "move" requires ("G-01", "G-04")
        with tempfile.TemporaryDirectory() as td:
            results_dir = Path(td)
            _write_gate(results_dir, "G-01", passed=True)
            _write_gate(results_dir, "G-04", passed=False)

            raw = self._raw_defaults()
            raw["overlay_defaults"]["signals"]["move"] = True
            with self.assertRaises(SettingsError) as ctx:
                validate_settings(raw, results_dir=results_dir)
            self.assertIn("move", str(ctx.exception))
            self.assertIn("G-04", str(ctx.exception))

            # Now pass G-04 as well
            _write_gate(results_dir, "G-04", passed=True)
            validated = validate_settings(raw, results_dir=results_dir)
            self.assertTrue(validated.overlay_defaults.signals["move"])
            for other_kind, enabled in validated.overlay_defaults.signals.items():
                if other_kind != "move":
                    self.assertFalse(enabled)

            # Also verify SettingsStore.update respects temp results_dir
            store = SettingsStore(results_dir / "settings.json", results_dir=results_dir)
            updated = store.update({"overlay_defaults": {"signals": {"move": True}}})
            self.assertTrue(updated.overlay_defaults.signals["move"])


class SettingsStoreTest(unittest.TestCase):
    def test_missing_file_returns_defaults_without_creating_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "nested" / "settings.json"
            store = SettingsStore(path)
            loaded = store.load()
            self.assertEqual(loaded, default_settings())
            self.assertFalse(path.exists())
            self.assertFalse(path.parent.exists())

    def test_save_and_load_round_trip_atomic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.json"
            store = SettingsStore(path)
            raw = settings_to_dict(default_settings())
            raw["theme"] = "dark"
            raw["performance_tier"] = "thorough"
            raw["overlay_defaults"]["granularity"] = "paragraph"
            settings = validate_settings(raw)

            saved = store.save(settings)
            self.assertEqual(saved, settings)
            self.assertTrue(path.is_file())
            # No leftover temp files in directory
            self.assertEqual([p.name for p in Path(td).iterdir()], ["settings.json"])
            self.assertEqual(store.load(), settings)

    def test_corrupt_json_fails_closed_without_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.json"
            corrupt_bytes = b"{not valid json"
            path.write_bytes(corrupt_bytes)
            store = SettingsStore(path)
            with self.assertRaises(SettingsError):
                store.load()
            self.assertEqual(path.read_bytes(), corrupt_bytes)

    def test_invalid_or_gate_violating_file_fails_closed_without_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.json"
            raw = settings_to_dict(default_settings())
            raw["overlay_defaults"]["signals"]["move"] = True
            raw_bytes = json.dumps(raw).encode("utf-8")
            path.write_bytes(raw_bytes)
            store = SettingsStore(path)
            with self.assertRaises(SettingsError) as ctx:
                store.load()
            self.assertIn("move", str(ctx.exception))
            self.assertEqual(path.read_bytes(), raw_bytes)

    def test_save_revalidates_manually_constructed_invalid_settings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.json"
            store = SettingsStore(path)
            bad = AppSettings(
                schema_version=1,
                models=ModelSettings(
                    embedding_model="local-default",
                    fast_classifier=None,
                    slow_llm_model="local-default",
                    local_endpoint="https://evil.example.com",
                    remote_endpoint=None,
                ),
                overlay_defaults=OverlayDefaults(
                    enabled=True,
                    granularity="sentence",
                    signals={k: False for k in sg.default_flags()},
                ),
                theme="system",
                performance_tier="balanced",
                remote_model_opt_in=False,
                remote_allowed_hosts=(),
            )
            with self.assertRaises(SettingsError) as ctx:
                store.save(bad)
            self.assertIn("local_endpoint", str(ctx.exception))
            self.assertFalse(path.exists())

    def test_update_partial_and_toggle_remote_opt_in_off(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.json"
            store = SettingsStore(path)

            # Partial update from missing file
            s1 = store.update({"theme": "dark"})
            self.assertEqual(s1.theme, "dark")
            self.assertEqual(s1.performance_tier, "balanced")

            # Enable remote opt-in
            s2 = store.update(
                {
                    "remote_model_opt_in": True,
                    "remote_allowed_hosts": ["api.example.com"],
                    "models": {"remote_endpoint": "https://api.example.com/v1"},
                }
            )
            self.assertTrue(s2.remote_model_opt_in)
            self.assertEqual(s2.remote_allowed_hosts, ("api.example.com",))
            self.assertEqual(s2.models.remote_endpoint, "https://api.example.com/v1")

            # Toggling off with conflicting non-empty remote values fails closed
            before_bytes = path.read_bytes()
            with self.assertRaises(SettingsError):
                store.update(
                    {
                        "remote_model_opt_in": False,
                        "remote_allowed_hosts": ["api.example.com"],
                    }
                )
            self.assertEqual(path.read_bytes(), before_bytes)

            with self.assertRaises(SettingsError):
                store.update(
                    {
                        "remote_model_opt_in": False,
                        "models": {"remote_endpoint": "https://api.example.com/v1"},
                    }
                )
            self.assertEqual(path.read_bytes(), before_bytes)

            # Toggling off cleanly clears remote_endpoint and remote_allowed_hosts
            s3 = store.update({"remote_model_opt_in": False})
            self.assertFalse(s3.remote_model_opt_in)
            self.assertEqual(s3.remote_allowed_hosts, ())
            self.assertIsNone(s3.models.remote_endpoint)
            self.assertEqual(store.load(), s3)


if __name__ == "__main__":
    unittest.main()
