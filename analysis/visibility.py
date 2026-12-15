"""LY-07 visibility policy read from G-04 per signal.

Architecture Section 6 (G-04) & Invariant I6:
- If ``experiments/results/G-04.md`` is missing or its ``## Verdict`` does not
  start with ``passed`` (checked via ``analysis.signal_gates.gate_passed``),
  every signal defaults to ``"hide_provisional"`` (slow-layer confirmed only).
- When G-04 has passed, per-signal disagreement rates map to:
  - ``rate <= 0.10`` (``SHOW_PROVISIONAL_MAX``): ``"show_provisional"``
  - ``0.10 < rate <= 0.30`` (``HIDE_PROVISIONAL_MIN``): ``"cautious"``
    (hidden by default unless the caller opts in with ``show_cautious=True``)
  - ``rate > 0.30``: ``"hide_provisional"``
- Unknown/unlisted signal kinds and malformed rates (NaN, inf, < 0, > 1, bool,
  non-numeric) fail safe to ``"hide_provisional"``.

Confirmed signals (``layer == "confirmed"``) are always visible under the G-04
visibility policy. Unwired in the editor by design until the app shell and G-04
pass; consumed by ``analysis.fast_path`` (LY-01).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Literal, Mapping

from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed
from analysis.signals import Signal

SHOW_PROVISIONAL_MAX: float = 0.10
HIDE_PROVISIONAL_MIN: float = 0.30

VisibilityMode = Literal["show_provisional", "cautious", "hide_provisional"]
VISIBILITY_MODES: tuple[VisibilityMode, ...] = (
    "show_provisional",
    "cautious",
    "hide_provisional",
)

_KV_LINE_RE = re.compile(
    r"^\s*(?:[-*+]\s+)?[`*_]*([A-Za-z][A-Za-z0-9_-]*)[`*_]*"
    r"(?:\s+disagreement)?\s*[:=]\s*([^\s,;]+)",
    re.IGNORECASE,
)


def _strip_md_wrapper(token: str) -> str:
    """Strip surrounding markdown emphasis/code markers without touching inner underscores."""
    t = token.strip()
    while len(t) >= 2 and (
        (t.startswith("**") and t.endswith("**"))
        or (t.startswith("__") and t.endswith("__"))
        or (t.startswith("`") and t.endswith("`"))
        or (t.startswith("*") and t.endswith("*"))
    ):
        if t.startswith("**") or t.startswith("__"):
            t = t[2:-2].strip()
        else:
            t = t[1:-1].strip()
    return t


def _parse_rate(raw: Any) -> float | None:
    """Parse a disagreement rate in [0.0, 1.0], or return None if malformed."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        token = _strip_md_wrapper(raw).strip()
        if not token:
            return None
        is_pct = token.endswith("%")
        if is_pct:
            token = token[:-1].strip()
        try:
            val = float(token)
        except ValueError:
            return None
        if is_pct:
            val /= 100.0
    else:
        return None
    if math.isnan(val) or math.isinf(val) or not (0.0 <= val <= 1.0):
        return None
    return val


def mode_for_rate(rate: Any) -> VisibilityMode:
    """Map a disagreement rate to its G-04 VisibilityMode; malformed fails safe."""
    parsed = _parse_rate(rate)
    if parsed is None:
        return "hide_provisional"
    if parsed <= SHOW_PROVISIONAL_MAX:
        return "show_provisional"
    if parsed <= HIDE_PROVISIONAL_MIN:
        return "cautious"
    return "hide_provisional"


def _extract_numbers_section(text: str) -> str:
    """Return the body of ``## Numbers`` if present, otherwise the whole text."""
    lines = text.splitlines()
    in_numbers = False
    collected: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            heading = stripped[3:].strip().lower()
            if in_numbers:
                break
            if heading == "numbers":
                in_numbers = True
            continue
        if in_numbers:
            collected.append(line)
    return "\n".join(collected) if collected else text


def _parse_g04_rates(text: str) -> dict[str, Any]:
    """Parse per-signal disagreement rates from G-04 markdown tables or lists."""
    section = _extract_numbers_section(text)
    rates: dict[str, Any] = {}
    table_signal_col: int | None = None
    table_rate_col: int | None = None

    for line in section.splitlines():
        stripped = line.strip()
        if not stripped:
            table_signal_col = None
            table_rate_col = None
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [_strip_md_wrapper(c) for c in stripped.strip("|").split("|")]
            if len(cells) < 2:
                continue
            # Separator row like | --- | --- |
            if all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c):
                continue
            lowered = [c.lower() for c in cells]
            if any(h in ("signal", "kind", "signal kind") for h in lowered) and any(
                "disagreement" in h or "rate" in h for h in lowered
            ):
                table_signal_col = next(
                    i for i, h in enumerate(lowered) if h in ("signal", "kind", "signal kind")
                )
                table_rate_col = next(
                    i for i, h in enumerate(lowered) if "disagreement" in h or "rate" in h
                )
                continue
            sig_idx = table_signal_col if table_signal_col is not None else 0
            rate_idx = table_rate_col if table_rate_col is not None else 1
            if sig_idx < len(cells) and rate_idx < len(cells):
                kind = cells[sig_idx].strip()
                raw_val = cells[rate_idx].strip()
                if kind and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", kind):
                    rates[kind] = raw_val
            continue

        table_signal_col = None
        table_rate_col = None
        match = _KV_LINE_RE.match(stripped)
        if match:
            kind, raw_val = match.group(1), match.group(2)
            if kind.lower() not in ("basis", "population", "metric", "reference", "built"):
                rates[kind] = raw_val

    return rates


@dataclass(frozen=True)
class VisibilityPolicy:
    """Per-signal provisional visibility policy derived from G-04."""

    gate_passed: bool
    modes: Mapping[str, VisibilityMode] = field(default_factory=dict)
    disagreement_rates: Mapping[str, float] = field(default_factory=dict)
    source: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "modes", MappingProxyType(dict(self.modes)))
        object.__setattr__(
            self,
            "disagreement_rates",
            MappingProxyType(dict(self.disagreement_rates)),
        )

    def mode_for(self, kind: str) -> VisibilityMode:
        """Return visibility mode for ``kind``; fails safe to ``hide_provisional``."""
        if not self.gate_passed or not isinstance(kind, str):
            return "hide_provisional"
        return self.modes.get(kind, "hide_provisional")

    @classmethod
    def from_rates(
        cls,
        rates: Mapping[str, Any],
        *,
        gate_passed: bool = True,
        source: Path | None = None,
    ) -> VisibilityPolicy:
        """Build a policy from a mapping of ``{signal_kind: disagreement_rate}``."""
        if not gate_passed:
            return cls(gate_passed=False, modes={}, disagreement_rates={}, source=source)
        modes: dict[str, VisibilityMode] = {}
        valid_rates: dict[str, float] = {}
        for kind, raw_rate in rates.items():
            if not isinstance(kind, str) or not kind.strip():
                continue
            parsed = _parse_rate(raw_rate)
            if parsed is None:
                modes[kind] = "hide_provisional"
            else:
                valid_rates[kind] = parsed
                modes[kind] = mode_for_rate(parsed)
        return cls(
            gate_passed=True,
            modes=modes,
            disagreement_rates=valid_rates,
            source=source,
        )


def load_visibility_policy(
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    *,
    rates: Mapping[str, Any] | None = None,
) -> VisibilityPolicy:
    """Load the LY-07 visibility policy from ``results_dir / 'G-04.md'``.

    Checks ``analysis.signal_gates.gate_passed(g04_path)`` first (I6): if G-04
    is missing or has not passed, every signal defaults to ``"hide_provisional"``.
    """
    g04_path = Path(results_dir) / "G-04.md"
    if not gate_passed(g04_path):
        return VisibilityPolicy(
            gate_passed=False,
            modes={},
            disagreement_rates={},
            source=g04_path,
        )
    if rates is not None:
        return VisibilityPolicy.from_rates(rates, gate_passed=True, source=g04_path)
    text = g04_path.read_text(encoding="utf-8")
    parsed_rates = _parse_g04_rates(text)
    return VisibilityPolicy.from_rates(parsed_rates, gate_passed=True, source=g04_path)


def is_visible(
    signal: Signal,
    policy: VisibilityPolicy,
    *,
    show_cautious: bool = False,
) -> bool:
    """Return True if ``signal`` should be shown under ``policy``.

    Confirmed signals are always visible. Provisional signals follow the G-04
    per-signal mode: ``show_provisional`` -> True, ``cautious`` -> ``show_cautious``
    (False by default), ``hide_provisional`` -> False.
    """
    if not isinstance(signal, Signal):
        raise TypeError(f"signal must be a Signal, got {type(signal).__name__}")
    if not isinstance(policy, VisibilityPolicy):
        raise TypeError(f"policy must be a VisibilityPolicy, got {type(policy).__name__}")
    if signal.layer == "confirmed":
        return True
    mode = policy.mode_for(signal.kind)
    if mode == "show_provisional":
        return True
    if mode == "cautious":
        return bool(show_cautious)
    return False


def filter_visible(
    signals: Iterable[Signal],
    policy: VisibilityPolicy,
    *,
    show_cautious: bool = False,
) -> tuple[Signal, ...]:
    """Filter ``signals`` to those visible under ``policy``, preserving order."""
    return tuple(s for s in signals if is_visible(s, policy, show_cautious=show_cautious))
