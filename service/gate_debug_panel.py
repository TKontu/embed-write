"""Read-only gate status debug panel (CE-03, invariants I5/I6/I8/I9).

Inspects ``experiments/results/G-*.md`` through ``analysis.signal_gates``,
combines gate verdicts with registered signal flags and optional continuous-
evaluation ``FlagRegistry`` state (``experiments.continuous``), and produces
deterministic, read-only, privacy-safe payloads and plain-text summaries for
the app shell's debug panel.

Invariants:
- I5: strictly read-only; never writes to disk or mutates any flag.
- I6: missing or non-passed verdicts are never shown as passed; any enabled
  flag whose gate has not passed is reported as a violation.
- I8: zero aggregate or combined quality numbers.
- I9: stdlib and local project modules only; zero network calls.

Connections: consumes ``analysis.signal_gates`` (SF-04), ``analysis.signals``,
and ``experiments.continuous`` (CE-01). Unwired in the live app UI by design
until the app shell (``docs/todo-06-editor.md``) mounts the debug panel.
Memory is O(gates + flags); reads only small ``G-*.md`` verdict files.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from analysis import signal_gates
from analysis.signal_gates import DEFAULT_RESULTS_DIR, SignalFlag, default_flags
from analysis.signals import SignalKind, registered_kinds
from experiments.continuous import FlagRegistry

ALL_GATES: tuple[str, ...] = tuple(f"G-{i:02d}" for i in range(1, 13))
MAX_VERDICT_LEN = 200
_GATE_RE = re.compile(r"^G-\d{2,}$")


class GateDebugPanelError(Exception):
    """Raised when a gate result file violates safety or encoding checks."""


@dataclass(frozen=True)
class GateStatusEntry:
    gate: str
    result_exists: bool
    passed: bool
    verdict: str | None
    bound_signals: tuple[str, ...]
    bound_flags: tuple[str, ...]


@dataclass(frozen=True)
class FlagStatusEntry:
    name: str
    gates: tuple[str, ...]
    enabled: bool
    source: str
    reason: str
    compliant: bool


@dataclass(frozen=True)
class GateDebugPanel:
    gates: tuple[GateStatusEntry, ...]
    flags: tuple[FlagStatusEntry, ...]
    violations: tuple[str, ...]
    passed_count: int
    total_gates: int
    results_dir_present: bool
    note: str

    def to_dict(self) -> dict[str, Any]:
        return panel_to_dict(self)

    def to_json(self) -> str:
        return panel_to_json(self)


def _validate_gate_id(gate: str) -> str:
    if not isinstance(gate, str) or not _GATE_RE.match(gate):
        raise ValueError(f"malformed gate id {gate!r}")
    return gate


def _gate_sort_key(gate: str) -> tuple[int, str]:
    return (int(gate.split("-", 1)[1]), gate)


def read_gate_verdict(path: Path, *, root: Path | None = None) -> str | None:
    """Return the first non-blank line under ``## Verdict`` (capped at 200 chars).

    Matches ``analysis.signal_gates.gate_passed`` section parsing. Refuses
    symlinks, root-escaping paths, and non-UTF-8 files without leaking raw file
    contents beyond the verdict line.
    """
    target = Path(path)
    if target.is_symlink():
        raise GateDebugPanelError(f"refusing symlink verdict file: {target.name}")
    if root is not None:
        resolved_root = Path(root).resolve()
        resolved_target = target.resolve()
        if not resolved_target.is_relative_to(resolved_root):
            raise GateDebugPanelError(
                f"verdict path escapes results directory: {target.name}"
            )
    if not target.is_file():
        return None
    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise GateDebugPanelError(
            f"non-UTF-8 verdict file: {target.name}"
        ) from None

    in_verdict = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            if in_verdict:
                return None
            in_verdict = stripped[3:].strip().lower() == "verdict"
            continue
        if in_verdict and stripped:
            return stripped[:MAX_VERDICT_LEN]
    return None


def build_gate_debug_panel(
    *,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    gates: Iterable[str] | None = None,
    signal_flags: dict[str, SignalFlag] | None = None,
    flag_registry: FlagRegistry | None = None,
    kinds: Iterable[SignalKind] | None = None,
) -> GateDebugPanel:
    """Build a read-only, deterministic gate debug panel snapshot (I5/I6/I8/I9)."""
    results_path = Path(results_dir)
    resolved_kinds = registered_kinds() if kinds is None else tuple(kinds)
    resolved_signal_flags = (
        default_flags(resolved_kinds) if signal_flags is None else dict(signal_flags)
    )
    reg_flags = flag_registry.to_dict() if flag_registry is not None else {}

    referenced_gates: set[str] = set()
    for kind in resolved_kinds:
        for gate_id in kind.gate:
            referenced_gates.add(_validate_gate_id(gate_id))
    for flag in resolved_signal_flags.values():
        for gate_id in flag.gates:
            referenced_gates.add(_validate_gate_id(gate_id))
    for entry in reg_flags.values():
        referenced_gates.add(_validate_gate_id(entry["gate"]))

    if gates is None:
        display_gate_set = set(ALL_GATES) | referenced_gates
    else:
        display_gate_set = {_validate_gate_id(g) for g in gates}

    display_gates = tuple(sorted(display_gate_set, key=_gate_sort_key))
    all_checked_gates = tuple(
        sorted(display_gate_set | referenced_gates, key=_gate_sort_key)
    )

    results_dir_present = results_path.is_dir()
    gate_info: dict[str, tuple[bool, bool, str | None]] = {}
    passed_set: set[str] = set()

    for gate_id in all_checked_gates:
        if not results_dir_present:
            gate_info[gate_id] = (False, False, None)
            continue
        gate_file = results_path / f"{gate_id}.md"
        verdict = read_gate_verdict(gate_file, root=results_path)
        exists = gate_file.is_file()
        is_passed = signal_gates.gate_passed(gate_file) if exists else False
        gate_info[gate_id] = (exists, is_passed, verdict)
        if is_passed:
            passed_set.add(gate_id)

    gate_entries = tuple(
        GateStatusEntry(
            gate=gate_id,
            result_exists=gate_info[gate_id][0],
            passed=gate_info[gate_id][1],
            verdict=gate_info[gate_id][2],
            bound_signals=tuple(
                sorted(k.name for k in resolved_kinds if gate_id in k.gate)
            ),
            bound_flags=tuple(
                sorted(
                    name for name, entry in reg_flags.items() if entry["gate"] == gate_id
                )
            ),
        )
        for gate_id in display_gates
    )

    flag_entries: list[FlagStatusEntry] = []
    for name in sorted(resolved_signal_flags):
        flag = resolved_signal_flags[name]
        flag_gates = tuple(flag.gates)
        compliant = (not flag.enabled) or all(g in passed_set for g in flag_gates)
        flag_entries.append(
            FlagStatusEntry(
                name=name,
                gates=flag_gates,
                enabled=bool(flag.enabled),
                source="signal_flags",
                reason="",
                compliant=compliant,
            )
        )

    violations = list(
        signal_gates.check(resolved_signal_flags, passed_set, resolved_kinds)
    )

    for name in sorted(reg_flags):
        entry = reg_flags[name]
        gate_id = entry["gate"]
        enabled = bool(entry["enabled"])
        reason = str(entry.get("reason", ""))
        compliant = (not enabled) or (gate_id in passed_set)
        flag_entries.append(
            FlagStatusEntry(
                name=name,
                gates=(gate_id,),
                enabled=enabled,
                source="flag_registry",
                reason=reason,
                compliant=compliant,
            )
        )
        if not compliant:
            violations.append(
                f"registry flag {name!r} enabled but gate {gate_id!r} has not passed"
            )

    passed_count = sum(1 for entry in gate_entries if entry.passed)
    total_gates = len(gate_entries)

    if not results_dir_present:
        note = (
            "Read-only debug panel (I5/I6): results directory not found; "
            "all gates treated as not passed; no flags modified."
        )
    elif violations:
        note = (
            f"Read-only debug panel (I5/I6): {len(violations)} I6 violation(s) "
            "detected; no flags modified."
        )
    else:
        note = (
            "Read-only debug panel (I5/I6): all flags compliant with gate verdicts; "
            "no flags modified."
        )

    return GateDebugPanel(
        gates=gate_entries,
        flags=tuple(flag_entries),
        violations=tuple(violations),
        passed_count=passed_count,
        total_gates=total_gates,
        results_dir_present=results_dir_present,
        note=note,
    )


def panel_to_dict(panel: GateDebugPanel) -> dict[str, Any]:
    """Convert ``GateDebugPanel`` to a deterministic JSON-serializable dict."""
    return {
        "gates": [
            {
                "gate": g.gate,
                "result_exists": g.result_exists,
                "passed": g.passed,
                "verdict": g.verdict,
                "bound_signals": list(g.bound_signals),
                "bound_flags": list(g.bound_flags),
            }
            for g in panel.gates
        ],
        "flags": [
            {
                "name": f.name,
                "gates": list(f.gates),
                "enabled": f.enabled,
                "source": f.source,
                "reason": f.reason,
                "compliant": f.compliant,
            }
            for f in panel.flags
        ],
        "violations": list(panel.violations),
        "passed_count": panel.passed_count,
        "total_gates": panel.total_gates,
        "results_dir_present": panel.results_dir_present,
        "note": panel.note,
    }


def panel_to_json(panel: GateDebugPanel) -> str:
    """Serialize ``GateDebugPanel`` to a canonical JSON string."""
    return json.dumps(panel_to_dict(panel), indent=2, sort_keys=True) + "\n"


def format_debug_panel(panel: GateDebugPanel) -> str:
    """Format a compact plain-text debug-panel summary (no aggregate scores, I8)."""
    lines = [
        f"Gate Debug Panel ({panel.passed_count}/{panel.total_gates} passed, "
        f"{len(panel.violations)} violation(s))",
        f"Note: {panel.note}",
        "",
        "Gates:",
    ]
    for g in panel.gates:
        if g.passed:
            status = "passed"
        elif g.result_exists:
            status = "not passed"
        else:
            status = "no result"
        verdict = g.verdict if g.verdict is not None else "-"
        sigs = ", ".join(g.bound_signals) if g.bound_signals else "-"
        flgs = ", ".join(g.bound_flags) if g.bound_flags else "-"
        lines.append(
            f"  {g.gate:<5} | {status:<10} | signals: {sigs} | flags: {flgs} | verdict: {verdict}"
        )

    if panel.flags:
        lines.append("")
        lines.append("Flags:")
        for f in panel.flags:
            state = "on" if f.enabled else "off"
            comp = "ok" if f.compliant else "VIOLATION"
            gates_str = ",".join(f.gates)
            reason_suffix = f" | reason: {f.reason}" if f.reason else ""
            lines.append(
                f"  {f.name} [{f.source}] ({gates_str}) = {state} ({comp}){reason_suffix}"
            )

    if panel.violations:
        lines.append("")
        lines.append("Violations:")
        for v in panel.violations:
            lines.append(f"  - {v}")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: exits 0 when clean, 1 on violations, 2 on bad input."""
    parser = argparse.ArgumentParser(
        prog="python3 -m service.gate_debug_panel",
        description="Read-only gate status debug panel (I5/I6/I8/I9).",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Path to experiments/results directory.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit canonical JSON instead of plain text.",
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2

    try:
        panel = build_gate_debug_panel(results_dir=args.results)
    except (GateDebugPanelError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        sys.stdout.write(panel_to_json(panel))
    else:
        sys.stdout.write(format_debug_panel(panel))
    return 1 if panel.violations else 0


if __name__ == "__main__":
    sys.exit(main())
