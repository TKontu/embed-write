"""Generate and verify EVIDENCE.md from gate results and feature flags (CE-04).

Consumes ``service.gate_debug_panel`` (CE-03), ``analysis.signal_gates`` (SF-04),
``analysis.signals``, and optional ``experiments.continuous.FlagRegistry`` (CE-01)
to produce a deterministic, read-only, privacy-safe ``EVIDENCE.md`` document and
check coverage and drift.

Invariants:
- I5: ``build_evidence_document`` and ``render_evidence_markdown`` are strictly
  read-only; they never write to disk or mutate any flag.
- I6: missing or non-passed gate verdicts are never treated as passed; an enabled
  feature whose gate has not passed, or whose gate lacks recorded numbers/basis
  or known limits, is reported as a violation ("A feature that cannot be
  described there does not ship").
- I8: zero aggregate or combined quality scores.
- I9: stdlib and local project modules only; zero network calls.

Connections: consumes ``service.gate_debug_panel`` (CE-03),
``analysis.signal_gates`` (SF-04), ``analysis.signals``, and
``experiments.continuous`` (CE-01). CLI/CI check tool unwired in live editor UI
by design; ``[H]`` review and confirmation of ``EVIDENCE.md`` stays owed to the
expert. Memory is O(gates + features); reads only small ``G-*.md`` files.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from analysis.signal_gates import DEFAULT_RESULTS_DIR, SignalFlag
from analysis.signals import SignalKind
from experiments.continuous import FlagRegistry
from service import gate_debug_panel as gdp

NONE_RECORDED = "none recorded"
MAX_SUMMARY_LEN = 300

_NUMBERS_HEADINGS: tuple[str, ...] = ("numbers", "results", "findings")
_LIMITS_HEADINGS: tuple[str, ...] = ("known limits", "limits", "cautions")
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_ABS_PATH_RE = re.compile(
    r"(?:^|(?<=[\s(\['\"`]))(?:~/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+|(?:/[A-Za-z0-9._-]+){2,}|[A-Za-z]:\\[^\s]+)"
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_LEADING_MD_RE = re.compile(r"^(?:#{1,6}\s+|[-*+]\s+|\d+\.\s+)+")


class EvidenceCheckError(Exception):
    """Raised when a gate result file or CLI path violates safety or encoding checks."""


@dataclass(frozen=True)
class GateEvidenceSummary:
    gate: str
    result_exists: bool
    passed: bool
    verdict: str | None
    numbers_summary: str
    known_limits: str


@dataclass(frozen=True)
class FeatureEvidenceEntry:
    feature: str
    source: str
    enabled: bool
    gates: tuple[str, ...]
    all_gates_passed: bool
    shipped: bool
    basis_and_numbers: str
    known_limits: str


@dataclass(frozen=True)
class EvidenceDocument:
    gates: tuple[GateEvidenceSummary, ...]
    features: tuple[FeatureEvidenceEntry, ...]
    shipped_count: int
    passed_gate_count: int
    total_gates: int
    violations: tuple[str, ...]
    status_note: str


def _sanitize_cell(text: str, *, max_len: int = MAX_SUMMARY_LEN) -> str:
    """Collapse whitespace, redact absolute paths, escape pipes, and cap length."""
    cleaned = _ABS_PATH_RE.sub("<path>", text)
    cleaned = cleaned.replace("|", "/")
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return ""
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _summarize_section(lines: list[str]) -> str:
    raw = _HTML_COMMENT_RE.sub("", "\n".join(lines))
    parts: list[str] = []
    for line in raw.splitlines():
        stripped = _LEADING_MD_RE.sub("", line.strip()).strip()
        if not stripped:
            continue
        parts.append(stripped)
        # Keep summary concise; we cap at MAX_SUMMARY_LEN anyway.
        if sum(len(p) + 2 for p in parts) > MAX_SUMMARY_LEN * 2:
            break
    if not parts:
        return NONE_RECORDED
    summary = _sanitize_cell("; ".join(parts), max_len=MAX_SUMMARY_LEN)
    return summary if summary else NONE_RECORDED


def _parse_markdown_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            heading = stripped[3:].strip().lower()
            current = heading
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)
    return sections


def _pick_section(sections: dict[str, list[str]], headings: tuple[str, ...]) -> str:
    for heading in headings:
        if heading in sections:
            summary = _summarize_section(sections[heading])
            if summary != NONE_RECORDED:
                return summary
    return NONE_RECORDED


def read_gate_sections(path: Path, *, root: Path | None = None) -> tuple[str, str]:
    """Safely extract bounded ``(numbers_summary, known_limits)`` from a gate file.

    Refuses symlinks, root-escaping paths, and non-UTF-8 files without leaking
    full filesystem paths or raw contents in errors.
    """
    target = Path(path)
    if target.is_symlink():
        raise EvidenceCheckError(f"refusing symlink gate result file: {target.name}")
    if root is not None:
        resolved_root = Path(root).resolve()
        resolved_target = target.resolve()
        if not resolved_target.is_relative_to(resolved_root):
            raise EvidenceCheckError(
                f"gate result path escapes results directory: {target.name}"
            )
    if not target.is_file():
        return (NONE_RECORDED, NONE_RECORDED)
    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise EvidenceCheckError(
            f"non-UTF-8 gate result file: {target.name}"
        ) from None

    sections = _parse_markdown_sections(text)
    numbers = _pick_section(sections, _NUMBERS_HEADINGS)
    limits = _pick_section(sections, _LIMITS_HEADINGS)
    return (numbers, limits)


def _combine_gate_field(
    gates: tuple[str, ...],
    gate_summaries: dict[str, tuple[str, str]],
    index: int,
) -> str:
    parts: list[str] = []
    for gate_id in gates:
        val = gate_summaries.get(gate_id, (NONE_RECORDED, NONE_RECORDED))[index]
        if val != NONE_RECORDED:
            parts.append(f"{gate_id}: {val}" if len(gates) > 1 else val)
    if not parts:
        return NONE_RECORDED
    return _sanitize_cell("; ".join(parts), max_len=MAX_SUMMARY_LEN)


def build_evidence_document(
    *,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    gates: Iterable[str] | None = None,
    signal_flags: dict[str, SignalFlag] | None = None,
    flag_registry: FlagRegistry | None = None,
    kinds: Iterable[SignalKind] | None = None,
) -> EvidenceDocument:
    """Build a deterministic, read-only ``EvidenceDocument`` (I5/I6/I8/I9)."""
    results_path = Path(results_dir)
    try:
        panel = gdp.build_gate_debug_panel(
            results_dir=results_path,
            gates=gates,
            signal_flags=signal_flags,
            flag_registry=flag_registry,
            kinds=kinds,
        )
    except gdp.GateDebugPanelError as exc:
        raise EvidenceCheckError(str(exc)) from None

    gate_ids_to_read: set[str] = {g.gate for g in panel.gates}
    for flag in panel.flags:
        gate_ids_to_read.update(flag.gates)

    gate_sections: dict[str, tuple[str, str]] = {}
    gate_passed_map: dict[str, bool] = {g.gate: g.passed for g in panel.gates}

    for gate_id in sorted(gate_ids_to_read):
        if not panel.results_dir_present:
            gate_sections[gate_id] = (NONE_RECORDED, NONE_RECORDED)
            continue
        gate_file = results_path / f"{gate_id}.md"
        gate_sections[gate_id] = read_gate_sections(gate_file, root=results_path)
        if gate_id not in gate_passed_map:
            gate_passed_map[gate_id] = False

    gate_entries = tuple(
        GateEvidenceSummary(
            gate=g.gate,
            result_exists=g.result_exists,
            passed=g.passed,
            verdict=_sanitize_cell(g.verdict, max_len=gdp.MAX_VERDICT_LEN)
            if g.verdict is not None
            else None,
            numbers_summary=gate_sections[g.gate][0],
            known_limits=gate_sections[g.gate][1],
        )
        for g in panel.gates
    )

    violations: list[str] = list(panel.violations)
    feature_entries: list[FeatureEvidenceEntry] = []

    for flag in panel.flags:
        all_passed = bool(flag.gates) and all(
            gate_passed_map.get(g, False) for g in flag.gates
        )
        shipped = bool(flag.enabled and all_passed)
        basis_and_numbers = _combine_gate_field(flag.gates, gate_sections, 0)
        known_limits = _combine_gate_field(flag.gates, gate_sections, 1)
        entry = FeatureEvidenceEntry(
            feature=flag.name,
            source=flag.source,
            enabled=flag.enabled,
            gates=flag.gates,
            all_gates_passed=all_passed,
            shipped=shipped,
            basis_and_numbers=basis_and_numbers,
            known_limits=known_limits,
        )
        feature_entries.append(entry)

        if entry.enabled:
            if entry.basis_and_numbers == NONE_RECORDED:
                violations.append(
                    f"enabled feature {entry.feature!r} ({entry.source}) has no recorded "
                    f"numbers/basis in gate result(s) {list(entry.gates)}"
                )
            if entry.known_limits == NONE_RECORDED:
                violations.append(
                    f"enabled feature {entry.feature!r} ({entry.source}) has no recorded "
                    f"known limits in gate result(s) {list(entry.gates)}"
                )

    shipped_count = sum(1 for f in feature_entries if f.shipped)
    status_note = (
        "[A→H] Generated from experiments/results/G-*.md; expert review and "
        "confirmation of EVIDENCE.md is required before any gated feature ships. "
        "Invariant I6 enforced (features default off until every bound gate reads "
        "passed); zero aggregate scores (I8)."
    )

    return EvidenceDocument(
        gates=gate_entries,
        features=tuple(feature_entries),
        shipped_count=shipped_count,
        passed_gate_count=panel.passed_count,
        total_gates=panel.total_gates,
        violations=tuple(violations),
        status_note=status_note,
    )


def render_evidence_markdown(doc: EvidenceDocument) -> str:
    """Render a deterministic, human-readable Markdown ``EVIDENCE.md`` (I8)."""
    lines: list[str] = [
        "# Evidence",
        "",
        "> **[A→H] Notice:** Generated mechanically from `experiments/results/G-*.md` "
        "by `python3 -m service.evidence_doc`. Expert review and confirmation of "
        "`EVIDENCE.md` is required before any gated feature ships. Each gate and "
        "feature is reported separately with zero aggregate or combined quality "
        "scores (invariant I8). A feature that cannot be described here with its "
        "gate, numbers/basis, and known limits does not ship (invariant I6).",
        "",
        f"- **Status:** {doc.shipped_count} shipped feature(s), "
        f"{doc.passed_gate_count}/{doc.total_gates} gate(s) passed, "
        f"{len(doc.violations)} violation(s).",
        f"- **Note:** {doc.status_note}",
        "",
        "## Shipped Features",
        "",
    ]

    shipped_features = [f for f in doc.features if f.shipped]
    if not shipped_features:
        if doc.passed_gate_count == 0:
            lines.append(
                "0 gated features are currently shipped because 0 gates read `passed`."
            )
        else:
            lines.append(
                f"0 gated features are currently shipped "
                f"({doc.passed_gate_count}/{doc.total_gates} gates read `passed`)."
            )
    else:
        for feat in shipped_features:
            gates_str = ", ".join(feat.gates) if feat.gates else "none"
            lines.extend(
                [
                    f"### `{feat.feature}` (`{feat.source}`)",
                    f"- **Gate(s):** {gates_str}",
                    f"- **Numbers / basis:** {feat.basis_and_numbers}",
                    f"- **Known limits:** {feat.known_limits}",
                    "",
                ]
            )
        if lines[-1] == "":
            lines.pop()

    lines.extend(
        [
            "",
            "## Feature Gate Matrix",
            "",
            "| Feature | Source | Gate(s) | Gate status | Enabled | Shipped | Known limits |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for feat in doc.features:
        gates_str = ", ".join(feat.gates) if feat.gates else "-"
        gate_status = "all passed" if feat.all_gates_passed else "not passed"
        enabled_str = "yes" if feat.enabled else "no"
        shipped_str = "yes" if feat.shipped else "no"
        lines.append(
            f"| `{feat.feature}` | `{feat.source}` | {gates_str} | "
            f"{gate_status} | {enabled_str} | {shipped_str} | {feat.known_limits} |"
        )

    lines.extend(
        [
            "",
            "## Gate Evidence Summary",
            "",
            "| Gate | Result file | Passed | Verdict | Numbers / basis | Known limits |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for gate in doc.gates:
        result_file = f"`experiments/results/{gate.gate}.md`" if gate.result_exists else "missing"
        passed_str = "yes" if gate.passed else "no"
        verdict_str = gate.verdict if gate.verdict is not None else "-"
        lines.append(
            f"| {gate.gate} | {result_file} | {passed_str} | {verdict_str} | "
            f"{gate.numbers_summary} | {gate.known_limits} |"
        )

    if doc.violations:
        lines.extend(["", "## Violations", ""])
        for v in doc.violations:
            lines.append(f"- {v}")

    return "\n".join(lines) + "\n"


def check_evidence_coverage(doc: EvidenceDocument, markdown: str) -> tuple[str, ...]:
    """Verify zero I6 violations, full enabled-feature coverage, and zero drift."""
    issues: list[str] = list(doc.violations)

    for feat in doc.features:
        if not feat.enabled:
            continue
        if feat.feature not in markdown:
            issues.append(
                f"enabled feature {feat.feature!r} ({feat.source}) is missing from EVIDENCE.md"
            )
        if not feat.gates:
            issues.append(
                f"enabled feature {feat.feature!r} ({feat.source}) has no bound gate"
            )
        else:
            for gate_id in feat.gates:
                if gate_id not in markdown:
                    issues.append(
                        f"enabled feature {feat.feature!r} gate {gate_id!r} is missing from EVIDENCE.md"
                    )
        if not feat.basis_and_numbers or feat.basis_and_numbers == NONE_RECORDED:
            issues.append(
                f"enabled feature {feat.feature!r} ({feat.source}) lacks recorded numbers/basis"
            )
        elif feat.basis_and_numbers not in markdown:
            issues.append(
                f"enabled feature {feat.feature!r} ({feat.source}) numbers/basis missing from EVIDENCE.md"
            )
        if not feat.known_limits or feat.known_limits == NONE_RECORDED:
            issues.append(
                f"enabled feature {feat.feature!r} ({feat.source}) lacks recorded known limits"
            )
        elif feat.known_limits not in markdown:
            issues.append(
                f"enabled feature {feat.feature!r} ({feat.source}) known limits missing from EVIDENCE.md"
            )

    expected = render_evidence_markdown(doc)
    if markdown != expected:
        issues.append(
            "EVIDENCE.md drift: file content does not match rendered output for current gate and flag state"
        )

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for item in issues:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return tuple(unique)


def _validate_local_path(raw: str) -> Path:
    if not raw or not raw.strip():
        raise EvidenceCheckError("path must be non-empty")
    if _URL_SCHEME_RE.match(raw.strip()):
        raise EvidenceCheckError("refusing remote URL path; local filesystem path required")
    return Path(raw)


def _write_atomic(path: Path, content: str) -> None:
    parent = path.parent if path.parent != Path("") else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(parent),
            prefix=".evidence_doc_",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: exits 0 clean, 1 on violations/drift, 2 on bad input."""
    parser = argparse.ArgumentParser(
        prog="python3 -m service.evidence_doc",
        description="Generate or verify EVIDENCE.md from gate results and flags (I5/I6/I8/I9).",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Path to experiments/results directory.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Write rendered EVIDENCE.md atomically to a local path.",
    )
    parser.add_argument(
        "--check",
        type=str,
        default=None,
        help="Check an existing EVIDENCE.md file for I6, coverage, and drift.",
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2

    if args.out is not None and args.check is not None:
        print("error: --out and --check cannot be used together", file=sys.stderr)
        return 2

    try:
        out_path = _validate_local_path(args.out) if args.out is not None else None
        check_path = _validate_local_path(args.check) if args.check is not None else None
        doc = build_evidence_document(results_dir=args.results)
    except (EvidenceCheckError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if check_path is not None:
        if check_path.is_symlink():
            print(f"error: refusing symlink check file: {check_path.name}", file=sys.stderr)
            return 2
        if not check_path.is_file():
            print(f"error: check file not found: {check_path.name}", file=sys.stderr)
            return 2
        try:
            existing = check_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            print(f"error: unreadable check file: {check_path.name}", file=sys.stderr)
            return 2
        violations = check_evidence_coverage(doc, existing)
        if violations:
            for v in violations:
                print(f"violation: {v}", file=sys.stderr)
            return 1
        return 0

    rendered = render_evidence_markdown(doc)
    if out_path is not None:
        try:
            _write_atomic(out_path, rendered)
        except OSError as exc:
            print(f"error: failed to write {out_path.name}: {exc}", file=sys.stderr)
            return 2
        if doc.violations:
            for v in doc.violations:
                print(f"violation: {v}", file=sys.stderr)
            return 1
        return 0

    sys.stdout.write(rendered)
    return 1 if doc.violations else 0


if __name__ == "__main__":
    sys.exit(main())
