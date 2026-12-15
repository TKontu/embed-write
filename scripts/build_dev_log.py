#!/usr/bin/env python3
"""Build the static public development log for Semantic Text Workbench (LP-18, D-111, D-113).

Caller: command line (`python3 scripts/build_dev_log.py --out DIR`), unwired by design in
product code. Reads ONLY tracked public project documentation (`docs/todo.md`,
`docs/decisions.md`, `docs/discovery/*.md`, `experiments/results/*.md`) and emits a
self-contained static HTML page using `/work/reviewserver/templates/report/` (`report.css`
and `report.js` copied verbatim), following D-113's concise TL;DR academic layout with
strictly synthetic illustrative examples and collapsible Appendix provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any

DEFAULT_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE_DIR = pathlib.Path("/work/reviewserver/templates/report")
DEFAULT_MILESTONES_LIMIT = 20

_FORBIDDEN_REPO_PARTS = frozenset({"output", ".agent-runs", "corpus", "annotations", ".git"})

_PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private output path",
        re.compile(
            r"(?:^|[^A-Za-z0-9_/-])output/(?:moves|review-server|epistemic|audit|dev-log)[A-Za-z0-9_./-]*",
            re.IGNORECASE,
        ),
    ),
    (
        "absolute private output path",
        re.compile(r"/work/embed-write/output/", re.IGNORECASE),
    ),
    (
        "agent-runs path",
        re.compile(r"\.agent-runs/", re.IGNORECASE),
    ),
    (
        "dotenv file reference",
        re.compile(r"(?<![A-Za-z0-9_])\.env(?![A-Za-z0-9_])"),
    ),
    (
        "OpenAI/DeepSeek-style secret key",
        re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    ),
    (
        "GitHub classic token",
        re.compile(r"\bghp_[A-Za-z0-9]{10,}"),
    ),
    (
        "GitHub fine-grained token",
        re.compile(r"\bgithub_pat_[A-Za-z0-9_]{10,}"),
    ),
    (
        "Bearer token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._-]{8,}"),
    ),
    (
        "credential assignment",
        re.compile(r"\b[A-Z0-9_]*(?:API_KEY|SECRET_KEY|ACCESS_TOKEN|PRIVATE_KEY)\s*="),
    ),
    (
        "email address",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
)

_SANITIZE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/work/embed-write/output/[A-Za-z0-9_./-]+"),
    re.compile(r"(?<![A-Za-z0-9_/-])output/[A-Za-z0-9_./-]+"),
    re.compile(r"(?<![A-Za-z0-9_/-])\.agent-runs/[A-Za-z0-9_./-]+"),
    re.compile(r"(?<![A-Za-z0-9_/-])/tmp/[A-Za-z0-9_./-]+"),
)

# Ordered catalog of key audited readings and tools from tracked public docs.
_READING_CATALOG: tuple[dict[str, str], ...] = (
    {
        "item": "G-01",
        "path": "experiments/results/G-01.md",
        "kind": "gate",
        "scope": "Epistemic dimension detectors (general vs particular; attribution frame)",
    },
    {
        "item": "MV-32",
        "path": "docs/discovery/move-local-r313.md",
        "kind": "reading",
        "scope": "Local reader on unseen sections & reread steadiness",
    },
    {
        "item": "MV-35",
        "path": "docs/discovery/move-context-r313.md",
        "kind": "reading",
        "scope": "Context window needed by the local reader (section vs paragraph vs sentence)",
    },
    {
        "item": "MV-36",
        "path": "docs/discovery/move-tagger-r313.md",
        "kind": "reading",
        "scope": "Section-level ModernBERT-base encoder baseline (old move scheme)",
    },
    {
        "item": "MV-40",
        "path": "docs/discovery/open-labels-r313.md",
        "kind": "reading",
        "scope": "Open sentence-function labels (discovery sample, 3,007 sentences)",
    },
    {
        "item": "MV-41",
        "path": "docs/discovery/open-codebook-keyed-r313.md",
        "kind": "reading",
        "scope": "Open codebook consolidation (second attempt, keyed MERGE + step F)",
    },
    {
        "item": "MV-42",
        "path": "docs/discovery/candidate-test-r313.md",
        "kind": "reading",
        "scope": "Candidate roles & marks test across two cloud readers",
    },
    {
        "item": "MV-47",
        "path": "docs/discovery/move-tagger-wide-r313.md",
        "kind": "reading",
        "scope": "Wider hyperparameter search & stalled-start rule for encoder",
    },
    {
        "item": "MV-48",
        "path": "docs/discovery/ready-models-r313.md",
        "kind": "reading",
        "scope": "Ready public models evaluated against stored move labels",
    },
    {
        "item": "MV-49 & MV-50",
        "path": "docs/discovery/move-tagger-spread-r313.md",
        "kind": "reading",
        "scope": "Seed spread (MV-49) and labelled-document learning curve (MV-50)",
    },
    {
        "item": "MV-51",
        "path": "docs/discovery/move-short-r313.md",
        "kind": "reading",
        "scope": "Local reader reload steadiness on very short sections (1–4 sentences)",
    },
    {
        "item": "MV-52 & MV-53",
        "path": "docs/discovery/move-tagger-arms-r313.md",
        "kind": "reading",
        "scope": "ModernBERT-large (MV-52) and heading/paragraph input marks (MV-53)",
    },
    {
        "item": "MV-54",
        "path": "docs/discovery/move-tagger-pair-r313.md",
        "kind": "reading",
        "scope": "Shared encoder interference between moves and paragraph zones",
    },
    {
        "item": "MV-55",
        "path": "docs/discovery/move-tagger-speed-r313.md",
        "kind": "reading",
        "scope": "Encoder inference latency per section on RTX 3090, RTX A2000 & CPU",
    },
    {
        "item": "MV-56",
        "path": "docs/discovery/open-labels-more-r313.md",
        "kind": "reading",
        "scope": "Further open labels (2,006 sentences) & MV-41 codebook coverage",
    },
    {
        "item": "MV-57",
        "path": "docs/discovery/closed-labelling-tool-r313.md",
        "kind": "tool",
        "scope": "Closed-labelling CLI tool for MV-44 (with lease-checked local reader)",
    },
    {
        "item": "MV-58",
        "path": "docs/discovery/move-tagger-multi-tool-r313.md",
        "kind": "tool",
        "scope": "Multi-head encoder CLI tool for MV-46 (ModernBERT-base GPU smoke)",
    },
    {
        "item": "MV-59",
        "path": "docs/discovery/closed-labelling-gold-tool-r313.md",
        "kind": "tool",
        "scope": "Gate (5) doc-review gold-slice builder & D-100 touchpoint reader",
    },
    {
        "item": "MV-60",
        "path": "docs/discovery/move-tagger-serve-tool-r313.md",
        "kind": "tool",
        "scope": "Multi-head encoder live-inference bundle, signal adapter & 3090/A2000 K=1/K=3 benchmarks",
    },
    {
        "item": "MV-61",
        "path": "docs/discovery/provisional-closed-rehearsal-r313.md",
        "kind": "rehearsal",
        "scope": "D-110 provisional closed-labelling rehearsal (MV-42 passing 5 roles + 4 marks on c0)",
    },
    {
        "item": "MV-62",
        "path": "docs/discovery/provisional-multihead-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-110 provisional multi-head ModernBERT-base rehearsal v1 on MV-61's 1,507 sentences",
    },
    {
        "item": "MV-63",
        "path": "docs/discovery/d112-expanded-scheme-results-r313.md",
        "kind": "expanded_scheme",
        "scope": "D-112 strengthened expanded 10-role + 9-mark scheme on c0/c2",
    },
    {
        "item": "MV-64",
        "path": "docs/discovery/d112-v2-expanded-scheme-results-r313.md",
        "kind": "expanded_scheme",
        "scope": "D-112 v2 tightened 9-role + 9-mark scheme across 24 docs / 7 areas on c0/c2",
    },
    {
        "item": "MV-65",
        "path": "docs/discovery/provisional-multihead-rehearsal-v2-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-110 provisional multi-head ModernBERT-base rehearsal v2 Step 2 (epoch_share=0.50)",
    },
    {
        "item": "MV-66",
        "path": "docs/discovery/d112-v2-multihead-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 v2 multi-head ModernBERT-base rehearsal Step 2 (MV-64 10 active heads, epoch_share=0.50)",
    },
    {
        "item": "MV-67",
        "path": "docs/discovery/d112-v3-expanded-scheme-results-r313.md",
        "kind": "expanded_scheme",
        "scope": "D-112 v3 tightened 8-role + 9-mark scheme across 14 docs / 5 areas on c0/c2",
    },
    {
        "item": "MV-68",
        "path": "docs/discovery/d112-v2-balanced-loss-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 v2 balanced-loss multi-head ModernBERT-base rehearsal Step 2 (role=1.0, 9 marks=1/9)",
    },
    {
        "item": "IR-03",
        "path": "experiments/results/IR-03-late-chunking-invalidation.md",
        "kind": "benchmark",
        "scope": "Late-chunking single-sentence invalidation benchmark (RTX 3090 & CPU)",
    },
)


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_git_root(path: pathlib.Path) -> pathlib.Path | None:
    cur = path if path.is_dir() else path.parent
    for candidate in (cur, *cur.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def validate_repo_root(repo_root: pathlib.Path) -> pathlib.Path:
    """Validate that repo_root is a public tracked repository root, never private output."""
    resolved = repo_root.resolve()
    if any(part in _FORBIDDEN_REPO_PARTS for part in resolved.parts):
        raise SystemExit(f"Refusing private --repo path: {resolved}")
    todo_path = resolved / "docs" / "todo.md"
    decisions_path = resolved / "docs" / "decisions.md"
    if not todo_path.is_file() or not decisions_path.is_file():
        raise SystemExit(
            f"Refusing --repo {resolved}: missing tracked docs/todo.md or docs/decisions.md"
        )
    return resolved


def validate_output_dir(out_dir: pathlib.Path, repo_root: pathlib.Path) -> pathlib.Path:
    """Refuse any output directory that is tracked in git (must be outside git or gitignored)."""
    resolved = out_dir.resolve()
    git_root = _find_git_root(resolved)
    if git_root is None:
        return resolved

    git_root = git_root.resolve()
    if resolved == git_root:
        raise SystemExit(f"Refusing to write directly into git repository root: {resolved}")
    rel = resolved.relative_to(git_root)
    if ".git" in rel.parts:
        raise SystemExit(f"Refusing to write inside .git directory: {resolved}")

    ignore_check = subprocess.run(
        ["git", "-C", str(git_root), "check-ignore", "-q", str(rel)],
        capture_output=True,
        text=True,
        check=False,
    )
    if ignore_check.returncode != 0:
        raise SystemExit(
            f"Refusing to write into non-gitignored path inside git repo: {resolved} "
            "(use a gitignored output/ directory or a path outside git)"
        )

    tracked_check = subprocess.run(
        ["git", "-C", str(git_root), "ls-files", "--", str(rel)],
        capture_output=True,
        text=True,
        check=False,
    )
    if tracked_check.stdout.strip():
        raise SystemExit(f"Refusing to write into directory containing tracked git files: {resolved}")

    return resolved


def sanitize_text(text: str) -> str:
    """Redact accidental private local path mentions from public markdown prose."""
    cleaned = text
    for pattern in _SANITIZE_PATTERNS:
        cleaned = pattern.sub("[private artifact]", cleaned)
    return cleaned


def check_privacy(html_text: str) -> None:
    """Scan generated HTML and abort with SystemExit if any private path, secret, or email appears."""
    for label, pattern in _PRIVACY_PATTERNS:
        match = pattern.search(html_text)
        if match:
            snippet = match.group(0)[:60]
            raise SystemExit(f"Privacy guard refused output ({label}): {snippet!r}")


def _strip_md(text: str) -> str:
    """Convert inline markdown emphasis/code to plain text."""
    s = sanitize_text(text)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def _render_code_spans(inner: str) -> str:
    """Render inline `code` spans inside emphasis/strong text, escaping everything else."""
    parts: list[str] = []
    pos = 0
    for m in re.finditer(r"`([^`]+)`", inner):
        if m.start() > pos:
            parts.append(html.escape(inner[pos : m.start()]))
        parts.append(f"<code>{html.escape(m.group(1))}</code>")
        pos = m.end()
    if pos < len(inner):
        parts.append(html.escape(inner[pos:]))
    return "".join(parts)


def _md_inline_to_html(text: str) -> str:
    """Safely render minimal inline markdown (`code`, **bold**, *em*) into escaped HTML."""
    cleaned = sanitize_text(text)
    parts: list[str] = []
    token_re = re.compile(r"(`[^`]+`|\*\*(?:`[^`]+`|[^*])+\*\*|\*(?:`[^`]+`|[^*])+\*)")
    pos = 0
    for m in token_re.finditer(cleaned):
        if m.start() > pos:
            parts.append(html.escape(cleaned[pos : m.start()]))
        tok = m.group(0)
        if tok.startswith("`"):
            parts.append(f"<code>{html.escape(tok[1:-1])}</code>")
        elif tok.startswith("**"):
            parts.append(f"<strong>{_render_code_spans(tok[2:-2])}</strong>")
        else:
            parts.append(f"<em>{_render_code_spans(tok[1:-1])}</em>")
        pos = m.end()
    if pos < len(cleaned):
        parts.append(html.escape(cleaned[pos:]))
    return "".join(parts)


def _parse_md_table(section_lines: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in section_lines:
        stripped = line.strip()
        if not stripped.startswith("|"):
            if rows:
                break
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if all(re.fullmatch(r"[:\-\s]+", c) for c in cells):
            continue
        rows.append(cells)
    return rows


def _extract_section_lines(lines: list[str], heading: str) -> list[str]:
    in_section = False
    out: list[str] = []
    target = f"## {heading}"
    for line in lines:
        if line.startswith("## "):
            if in_section:
                break
            if line.strip().lower() == target.lower():
                in_section = True
            continue
        if in_section:
            out.append(line)
    return out


def parse_todo_md(todo_path: pathlib.Path, milestones_limit: int = DEFAULT_MILESTONES_LIMIT) -> dict[str, Any]:
    """Parse gate status, phase progress, task totals, spend, and recent R313 parts from docs/todo.md."""
    text = todo_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    # Subsystem totals
    sub_rows = _parse_md_table(_extract_section_lines(lines, "Subsystem documents"))
    total_tasks = 0
    done_tasks = 0
    subsystem_count = 0
    for row in sub_rows[1:]:
        if len(row) >= 7:
            label = _strip_md(row[0]).lower()
            if label == "total":
                total_tasks = int(re.sub(r"[^\d]", "", row[2]) or 0)
                done_tasks = int(re.sub(r"[^\d]", "", row[6]) or 0)
            else:
                subsystem_count += 1

    # Phase progress
    phase_rows = _parse_md_table(_extract_section_lines(lines, "Phase progress"))
    phases: list[dict[str, str]] = []
    for row in phase_rows[1:]:
        if len(row) >= 5:
            phases.append(
                {
                    "phase": _strip_md(row[0]),
                    "track_r": row[1],
                    "track_e": row[2],
                    "exit_criterion": row[3],
                    "status": _strip_md(row[4]),
                }
            )

    # Gate status
    gate_rows = _parse_md_table(_extract_section_lines(lines, "Gate status"))
    gates: list[dict[str, str]] = []
    for row in gate_rows[1:]:
        if len(row) >= 4:
            gates.append(
                {
                    "gate": _strip_md(row[0]),
                    "question": row[1],
                    "blocks": row[2],
                    "status": row[3],
                }
            )

    # DeepSeek line spend
    spend_usd = "0.00"
    cap_usd = "20"
    start_floor_usd = "18"
    spend_match = re.search(
        r"\*\*DeepSeek spend on this line \(D-094,\s*cap\s*(\d+)\s*USD[^:]*above\s*(\d+)\):\s*([0-9.]+)\s*USD",
        text,
    )
    if spend_match:
        cap_usd = spend_match.group(1)
        start_floor_usd = spend_match.group(2)
        spend_usd = spend_match.group(3)

    # Recent R313 parts
    part_re = re.compile(r"^- \*\*R313, part (\d+) \(([^)]+)\):\*\*\s*(.*)$")
    milestones: list[dict[str, Any]] = []
    for line in lines:
        m = part_re.match(line)
        if not m:
            continue
        part_num = int(m.group(1))
        meta_raw = m.group(2)
        body_raw = sanitize_text(m.group(3))
        date_m = re.search(r"(\d{4}-\d{2}-\d{2})", meta_raw)
        date_str = date_m.group(1) if date_m else ""
        prs = sorted(set(re.findall(r"#(\d+)", body_raw)), key=int)
        merges = list(dict.fromkeys(re.findall(r"merge\s+`?([0-9a-f]{7,12})`?", body_raw)))
        milestones.append(
            {
                "part": part_num,
                "date": date_str,
                "meta": _strip_md(meta_raw),
                "body": body_raw,
                "prs": prs,
                "merges": merges,
            }
        )
    milestones.sort(key=lambda item: item["part"], reverse=True)
    recent_milestones = milestones[:milestones_limit]

    # Current Critical Path standing paragraph (e.g. D-110/D-111/D-112, round 56)
    critical_path_lines = _extract_section_lines(lines, "Critical path")
    critical_path_standing = ""
    for line in critical_path_lines:
        stripped = line.strip()
        if stripped.startswith("**Standing since"):
            critical_path_standing = sanitize_text(stripped)
            break

    return {
        "total_tasks": total_tasks,
        "done_tasks": done_tasks,
        "subsystem_count": subsystem_count,
        "phases": phases,
        "gates": gates,
        "spend_usd": spend_usd,
        "cap_usd": cap_usd,
        "start_floor_usd": start_floor_usd,
        "milestones": recent_milestones,
        "latest_part": recent_milestones[0]["part"] if recent_milestones else 0,
        "latest_date": recent_milestones[0]["date"] if recent_milestones else "unknown",
        "critical_path_standing": critical_path_standing,
    }


def parse_decisions_md(decisions_path: pathlib.Path, min_id: int = 100) -> list[dict[str, str]]:
    """Parse recent decisions (D-100+) from docs/decisions.md."""
    text = decisions_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    heading_re = re.compile(r"^## (D-(\d+))\s+[—–-]\s+(.*)$")

    raw_blocks: list[tuple[int, str, str, list[str]]] = []
    cur_num = -1
    cur_id = ""
    cur_title = ""
    cur_lines: list[str] = []

    for line in lines:
        m = heading_re.match(line)
        if m:
            if cur_num >= min_id:
                raw_blocks.append((cur_num, cur_id, cur_title, cur_lines))
            cur_id = m.group(1)
            cur_num = int(m.group(2))
            cur_title = m.group(3).strip()
            cur_lines = []
        elif cur_num >= min_id:
            cur_lines.append(line)
    if cur_num >= min_id:
        raw_blocks.append((cur_num, cur_id, cur_title, cur_lines))

    decisions: list[dict[str, str]] = []
    for _num, dec_id, raw_title, body_lines in raw_blocks:
        date_m = re.search(r"\((\d{4}-\d{2}-\d{2})[^)]*\)\s*$", raw_title)
        date_str = date_m.group(1) if date_m else ""
        title_clean = raw_title[: date_m.start()].strip() if date_m else raw_title

        summary = ""
        preferred_prefixes = (
            "- **Ruling",
            "- **The ruling",
            "- **Decided",
            "- **The operator's words",
            "- **Consequences",
        )
        for prefix in preferred_prefixes:
            for idx, bl in enumerate(body_lines):
                if bl.startswith(prefix):
                    candidate = _strip_md(bl[2:])
                    if candidate.endswith(":"):
                        sub_items: list[str] = []
                        for sub in body_lines[idx + 1 :]:
                            if sub.startswith("- ") or sub.startswith("## "):
                                break
                            sub_s = sub.strip()
                            if sub_s:
                                sub_items.append(_strip_md(sub_s))
                            if len(" ".join(sub_items)) >= 280:
                                break
                        if sub_items:
                            candidate = f"{candidate} {' '.join(sub_items)}"
                    summary = candidate
                    break
            if summary:
                break
        if not summary:
            for bl in body_lines:
                if bl.startswith("- "):
                    summary = _strip_md(bl[2:])
                    break

        if len(summary) > 260:
            summary = summary[:257].rstrip(" ,;:") + "…"

        decisions.append(
            {
                "id": dec_id,
                "date": date_str,
                "title": _strip_md(title_clean),
                "summary": summary,
            }
        )
    return decisions


def _extract_first_match(text: str, patterns: tuple[str, ...]) -> str:
    for pat in patterns:
        m = re.search(pat, text, flags=re.MULTILINE)
        if m:
            return _strip_md(m.group(1))
    return ""


def _parse_single_reading(repo_root: pathlib.Path, entry: dict[str, str]) -> dict[str, str] | None:
    rel_path = entry["path"]
    full_path = repo_root / rel_path
    if not full_path.is_file():
        return None
    text = sanitize_text(full_path.read_text(encoding="utf-8"))
    kind = entry["kind"]

    if kind == "gate":
        attr_t1 = _extract_first_match(text, (r"T1 separation:\s*([0-9.]+\s*\([^)]+\),\s*n=\d+)",))
        gen_matches = re.findall(r"T1 separation:\s*([0-9.]+\s*\([^)]+\),\s*n=\d+)", text)
        gen_t1 = _strip_md(gen_matches[1]) if len(gen_matches) > 1 else ""
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"Two provisional detectors (T1 & T2 pass; T3 fail/pass; T4 not decided). "
                f"attribution_frame T1 AUC {attr_t1}; general_particular T1 AUC {gen_t1}."
            ),
            "population": "40,766 kept sentences (v3) for T1–T3; 4,036 sentences / 22 docs (v2) for T4",
            "basis": "LLM-built (two cloud LLM readers & synthetic contrast pairs; no expert judgment)",
            "source": rel_path,
        }

    if kind == "tool":
        note = _extract_first_match(
            text,
            (
                r"\*\*A tool[^*]+\.\*\*\s*([^\n]+)",
                r"^([^\n]+invented[^\n]+)$",
            ),
        )
        s_row = re.search(
            r"\|\s*\*\*`S`[^|]*\|\s*[^|]*\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|",
            text,
        )
        w_row = re.search(
            r"\|\s*\*\*`W`[^|]*\|\s*[^|]*\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|",
            text,
        )
        timing_note = ""
        if s_row and w_row:
            s_vals = [_strip_md(s_row.group(i)).split()[0] for i in range(1, 5)]
            w_vals = [_strip_md(w_row.group(i)).split()[0] for i in range(1, 5)]
            timing_note = (
                f" Timings (S max bin p95 / W report p95): "
                f"3090 K=1 {s_vals[0]}/{w_vals[0]} s, K=3 {s_vals[1]}/{w_vals[1]} s; "
                f"A2000 K=1 {s_vals[2]}/{w_vals[2]} s, K=3 {s_vals[3]}/{w_vals[3]} s."
            )
        basis = (
            "Mechanical timing & tool verification only (invented data, 0 corpus docs; no accuracy claim, no expert judgment)"
            if "hardware timing measurement" in text.lower()
            else "LLM-built / mechanical verification only; no corpus text, no expert judgment"
        )
        return {
            "item": entry["item"],
            "status_cls": "",
            "status_label": "Tool only",
            "reading": f"{entry['scope']}.{timing_note} {note}".strip(),
            "population": "Invented synthetic sections & labels only (0 corpus documents)",
            "basis": basis,
            "source": rel_path,
        }

    if kind == "rehearsal":
        first_line = text.splitlines()[0].lower() if text.splitlines() else ""
        if "multi-head" in first_line and "step 1 freeze" in first_line:
            epoch_share = _extract_first_match(
                text,
                (
                    r"`stall\[h\]\.epoch_share`[^|]*\|[^|]+\|\s*\*\*`([^`]+)`\*\*",
                    r"epoch_share:\s*([0-9.]+)",
                ),
            ) or "0.5"
            judge_ep = _extract_first_match(
                text,
                (
                    r"Stall judge epoch[^|]*\|[^|]+\|\s*\*\*Epoch `(\d+)`\*\*",
                    r"judge_ep\s*=\s*(\d+)",
                ),
            ) or "12"
            total_ep = _extract_first_match(
                text,
                (r"`epochs = (\d+)`", r"ceil\((\d+) \* epoch_share\)", r"of `(\d+)`"),
            ) or "24"
            fits_m = re.search(
                r"\*\*`(\d+)` base final fits\*\*[^,]+,\s*at most \*\*`(\d+)` fits\*\*",
                text,
            )
            fits_str = (
                f"{fits_m.group(1)} base / <= {fits_m.group(2)} max fits"
                if fits_m
                else "30 base / <= 50 max fits"
            )
            heads_m = re.search(
                r"all \*\*(\d+) heads\*\*|all `(\d+)` (?:active )?heads|all (\d+) active heads|Active heads \(`(\d+)`",
                text,
            )
            heads_cnt = next((g for g in heads_m.groups() if g), "") if heads_m else ""
            skip_empty = bool(re.search(r"skip_marks\s*=\s*\[\]", text))
            heads_part = ""
            if heads_cnt:
                heads_part = f"{heads_cnt} active heads"
                if skip_empty:
                    heads_part += ", skip_marks=[]"
                heads_part += "; "
            pop_m = re.search(
                r"`(\d+)` (?:non-MV-33 )?discovery documents[^\n]*?`(\d+)` sections,\s*`(\d+)` tokenized units[^\n]*?`(\d[\d,]*)` `main` counting sentences",
                text,
            )
            areas_m = re.search(r"spanning `(\d+)` corpus areas", text)
            if pop_m:
                areas_str = f", {areas_m.group(1)} corpus areas" if areas_m else ""
                pop_str = (
                    f"{pop_m.group(4)} main sentences ({pop_m.group(2)} sections, {pop_m.group(3)} tokenized units, "
                    f"{pop_m.group(1)} disjoint non-MV-33 docs{areas_str}, 5 folds); 0 fits run in Step 1; 0.00 USD cloud spend"
                )
            else:
                pop_str = "1,507 main sentences across 9 disjoint non-MV-33 docs (5 folds); 0 fits run in Step 1; 0.00 USD cloud spend"
            src_m = re.search(r"on (MV-\d+)'s", text)
            src_dataset = src_m.group(1) if src_m else ("MV-64" if "MV-64" in text else "MV-61")
            step2_note = "Step 2 running on both RTX 3090s"
            return {
                "item": entry["item"],
                "status_cls": "warn",
                "status_label": "Frozen",
                "reading": (
                    f"{entry['scope']}: {heads_part}stall.epoch_share={epoch_share} -> epoch {judge_ep} of {total_ep} "
                    f"({fits_str}; 0 fits in Step 1; {step2_note}; decides nothing for MV-43/MV-44/MV-46)."
                ),
                "population": pop_str,
                "basis": f"LLM-built (D-034 reviewed Step 1 freeze on {src_dataset} D-023-audited local-LLM labels; zero fits, no expert judgment)",
                "source": rel_path,
            }

        if "multi-head" in first_line and re.search(r"results\.json\['complete'\]\s*=\s*true", text, re.IGNORECASE):
            src_m = re.search(r"on (MV-\d+)'s", text)
            src_dataset = src_m.group(1) if src_m else ("MV-64" if "MV-64" in text else "MV-61")

            fits_v2_m = re.search(
                r"in \*\*`(\d+)` base fits\*\* \(`(\d+)` `shared`, `(\d+)` `only:role`\), \*\*`(\d+)` replacement fits\*\*, \*\*`(\d+)` stalled[^*]*\*\*, \*\*`(\d+)` non-finite",
                text,
            )
            fits_gen_m = re.search(
                r"fitting \*\*`(\d+)` models\*\* \(`(\d+)` `shared`, `(\d+)` `only:role`; `(\d+)` base seeds? \+ `(\d+)` replacement seeds?; `(\d+)` non-finite models; `(\d+)` short cells",
                text,
            )
            if fits_v2_m:
                total_fits = fits_v2_m.group(1)
                fits_summary = (
                    f"{fits_v2_m.group(1)}/{fits_v2_m.group(1)} base fits "
                    f"({fits_v2_m.group(2)} shared, {fits_v2_m.group(3)} only:role; "
                    f"{fits_v2_m.group(5)} stalled, {fits_v2_m.group(4)} replacements, "
                    f"{fits_v2_m.group(6)} non-finite; complete=true"
                )
            elif fits_gen_m:
                total_fits = fits_gen_m.group(1)
                rep_word = "replacement" if fits_gen_m.group(5) == "1" else "replacements"
                fits_summary = (
                    f"{fits_gen_m.group(1)} fits "
                    f"({fits_gen_m.group(2)} shared, {fits_gen_m.group(3)} only:role; "
                    f"{fits_gen_m.group(4)} base + {fits_gen_m.group(5)} {rep_word}, "
                    f"{fits_gen_m.group(6)} non-finite, {fits_gen_m.group(7)} short cells; complete=true"
                )
            else:
                total_fits = _extract_first_match(text, (r"\*\*`(\d+)` (?:base )?(?:fits|models)\*\*",)) or "30"
                fits_summary = f"{total_fits} fits (complete=true"

            gpu_time_red_m = re.search(
                r"Combined GPU training time[^\n]*?:\*\*\s*`([0-9.,]+\s*s)`[^\n]*?a `([0-9.]+%)` reduction vs\. MV-62",
                text,
            )
            gpu_time_plain_m = re.search(
                r"Combined GPU training time[^\n]*?:\*\*\s*`([0-9.,]+\s*s)`",
                text,
            )
            if gpu_time_red_m:
                time_str = f"; {gpu_time_red_m.group(1)}, -{gpu_time_red_m.group(2)} vs MV-62)"
            elif gpu_time_plain_m:
                time_str = f"; {gpu_time_plain_m.group(1)})"
            else:
                time_str = ")"

            parity_v2_m = re.search(
                r"\*\*`(\d+%)` \(`(\d+/\d+)` all[^\n]*?predicted-label parity\*\*[^\n]*?\*\*`([^`]+)`\*\* on `role`",
                text,
            )
            parity_gen_m = re.search(
                r"max_abs_diff\s*=\s*([^`,)]+)`,\s*`(\d+/\d+)` fold-0 held-out eval sentences[^\n]*?`(\d+%)` label match across all `(\d+)` heads",
                text,
            )
            if parity_v2_m:
                parity_str = (
                    f"{parity_v2_m.group(2)} ({parity_v2_m.group(1)}) fold-0 move_tagger_serve parity "
                    f"(bit-exact {parity_v2_m.group(3)} on role)"
                )
            elif parity_gen_m:
                parity_str = (
                    f"{parity_gen_m.group(2)} ({parity_gen_m.group(3)}) fold-0 move_tagger_serve parity "
                    f"(bit-exact {parity_gen_m.group(1)} across all {parity_gen_m.group(4)} heads)"
                )
            else:
                parity_str = "fold-0 move_tagger_serve parity verified"

            role_pair_m = re.search(
                r"`role` held-out kappa:\s*`shared`\s*=\s*\*\*`([0-9.]+)`\*\*[^\n]*?vs\.\s*`only:role`\s*=\s*\*\*`([0-9.]+)`\*\*[^\n]*?interference\s*\*\*`D\s*=\s*([+-]?[0-9.]+)`\*\*",
                text,
            )
            role_moved_m = re.search(
                r"`role` held-out kappa moved from[^\n]*?to \*\*`shared\s*=\s*([0-9.]+)`\*\*[^\n]*?\*\*`([+-][0-9.]+)`\*\* over (MV-\d+) `shared`\) vs\. \*\*`only:role\s*=\s*([0-9.]+)`\*\*[^\n]*?interference \*\*`D\s*=\s*([+-]?[0-9.]+)`\*\*",
                text,
            )
            mark_pass_m = re.search(
                r"met (?:the `0\.60` bar and CI bar|both `0\.60` bars) \(`([^`]+)`\s*=\s*\*\*`([0-9.]+)`\*\*",
                text,
            )
            tradeoff_m = re.search(
                r"two marks dropped \(`([^`]+)` `([0-9.]+)` `([+-][0-9.]+)`, `([^`]+)` `([0-9.]+)` `([+-][0-9.]+)`\)",
                text,
            )
            if role_pair_m:
                metrics_str = (
                    f"role shared {role_pair_m.group(1)} vs only:role {role_pair_m.group(2)}, "
                    f"D = {role_pair_m.group(3)}"
                )
                if mark_pass_m:
                    metrics_str += f", {mark_pass_m.group(1)} {mark_pass_m.group(2)}"
            elif role_moved_m:
                metrics_str = (
                    f"role shared {role_moved_m.group(1)} ({role_moved_m.group(2)} vs {role_moved_m.group(3)}) "
                    f"vs only:role {role_moved_m.group(4)}, D = {role_moved_m.group(5)}"
                )
                if mark_pass_m:
                    metrics_str += f", {mark_pass_m.group(1)} {mark_pass_m.group(2)}"
                if tradeoff_m:
                    metrics_str += (
                        f"; role-vs-mark trade-off on {tradeoff_m.group(1)} ({tradeoff_m.group(2)}, {tradeoff_m.group(3)}) "
                        f"and {tradeoff_m.group(4)} ({tradeoff_m.group(5)}, {tradeoff_m.group(6)})"
                    )
            else:
                mark4_k = _extract_first_match(text, (r"`mark-4` met the `0\.60` rehearsal bar \(`([0-9.]+)",))
                role_k = _extract_first_match(text, (r"while `role` \(`([0-9.]+)`\)",))
                d_val = _extract_first_match(text, (r"`role` interference `D = shared - only:role` \(`([+-]?[0-9.]+)",))
                metric_bits: list[str] = []
                if mark4_k:
                    metric_bits.append(f"opaque mark-4 {mark4_k}")
                if role_k:
                    metric_bits.append(f"role shared {role_k}")
                if d_val:
                    metric_bits.append(f"D = {d_val}")
                metrics_str = ", ".join(metric_bits) if metric_bits else "all active heads scored"

            pop_m = re.search(
                r"over `(\d[\d,]*)` (?:disjoint|non-MV-33) discovery sentences across `(\d+)` documents(?: and `(\d+)` corpus areas)?",
                text,
            )
            if pop_m:
                sents, docs, areas = pop_m.groups()
                area_bit = f", {areas} corpus areas" if areas else ""
                pop_str = (
                    f"{sents} main sentences ({src_dataset} {docs} disjoint non-MV-33 docs{area_bit}, "
                    f"5 folds, 2 arms, {total_fits} RTX 3090 fits); 0.00 USD cloud spend"
                )
            else:
                pop_str = f"{src_dataset} disjoint non-MV-33 docs (5 folds, 2 arms, {total_fits} RTX 3090 fits); 0.00 USD cloud spend"

            return {
                "item": entry["item"],
                "status_cls": "warn",
                "status_label": "Provisional",
                "reading": (
                    f"{entry['scope']}: {fits_summary}{time_str}; "
                    f"{parity_str}; {metrics_str} "
                    "(D-023 audited; decides nothing for MV-43/MV-44/MV-46)."
                ),
                "population": pop_str,
                "basis": f"LLM-built (D-023 audited provisional multi-head rehearsal on {src_dataset} local-LLM labels; no expert judgment)",
                "source": rel_path,
            }

        if "multi-head" in first_line:
            fits_m = re.search(
                r"fitting \*\*`(\d+)` models\*\* \(`(\d+)` `shared`, `(\d+)` `only:role`; `(\d+)` non-finite",
                text,
            )
            total_fits = fits_m.group(1) if fits_m else "47"
            shared_fits = fits_m.group(2) if fits_m else "25"
            only_role_fits = fits_m.group(3) if fits_m else "22"
            nonfinite = fits_m.group(4) if fits_m else "0"
            min_agr = _extract_first_match(text, (r"minimum training agreement `([0-9.]+)`",)) or "0.9906"
            short_cells = _extract_first_match(
                text,
                (r"\*\*`(\d+)` arm/fold/head cells finished with `< 3/3`",),
            ) or "19"
            conv_ratio = _extract_first_match(
                text,
                (r"\*\*`(\d+/\d+)` \(`100%`\) of those flagged instances had converged cleanly\*\*",),
            ) or "83/83"
            sents = _extract_first_match(text, (r"over `(\d[\d,]*)` disjoint discovery sentences",)) or "1,507"
            return {
                "item": entry["item"],
                "status_cls": "warn",
                "status_label": "Provisional",
                "reading": (
                    f"{entry['scope']}: {total_fits}/{total_fits} fits converged ({shared_fits} shared, "
                    f"{only_role_fits} only:role, {nonfinite} non-finite, min train agreement {min_agr}), "
                    f"but frozen epoch-3 stall rule flagged {short_cells} short cells (complete=false, heads=null, "
                    f"serve export refused); {conv_ratio} flagged instances converged by epoch 24 "
                    "(D-023 audited; decides nothing for MV-43/MV-44/MV-46)."
                ),
                "population": (
                    f"{sents} main sentences (MV-61 9 disjoint non-MV-33 docs, 5 folds, 2 arms, "
                    f"{total_fits} RTX 3090 fits); 0.00 USD cloud spend"
                ),
                "basis": "LLM-built (D-023 audited provisional multi-head rehearsal on MV-61 local-LLM labels; no expert judgment)",
                "source": rel_path,
            }

        outside_m = re.search(
            r"mean share `([0-9.]+)` \(`([0-9.]+%)`\), kappa `([0-9.]+)`",
            text,
        )
        g3_m = re.search(r"Gate 3 \(`kappa`,[^)]+\):\*\*\s*\*\*FAIL[^—]*—\s*`(\d+)` of `(\d+)`", text)
        g7_m = re.search(r"Gate 7 \(`examples`,[^)]+\):\*\*\s*\*\*FAIL[^—]*—\s*`(\d+)` of `(\d+)`", text)
        sents_m = re.search(r"`(\d[\d,]*)` sentences, `(\d+)` sections, `(\d+)` documents, `(\d+)` of the `(\d+)` areas", text)
        outside_str = f"outside mean {outside_m.group(2)} (kappa {outside_m.group(3)})" if outside_m else "outside measured"
        g3_str = f"Gate 3 ({g3_m.group(1)}/{g3_m.group(2)})" if g3_m else "Gate 3"
        g7_str = f"Gate 7 ({g7_m.group(1)}/{g7_m.group(2)})" if g7_m else "Gate 7"
        pop_str = (
            f"{sents_m.group(1)} main sentences (0 top-up, {sents_m.group(2)} sections, "
            f"{sents_m.group(3)} disjoint non-MV-33 docs, {sents_m.group(4)}/{sents_m.group(5)} areas); "
            "0 unanswered; 0.00 USD cloud spend"
            if sents_m
            else "1,507 main sentences across 9 disjoint non-MV-33 docs; 0.00 USD cloud spend"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {outside_str}; Gates 4/6/8/9 pass, "
                f"{g3_str} & {g7_str} fail (D-023 audited; decides nothing for MV-43/MV-44/MV-46)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited provisional rehearsal; c0.qwen3.8-27b-hq vs c0.gemma-26b; no expert judgment)",
            "source": rel_path,
        }

    if kind == "expanded_scheme":
        outside_val = _extract_first_match(text, (r"`outside` \(`other`\) share \|[^\n]*?\*\*`([^`]+)`\*\*",))
        outside_ci = _extract_first_match(text, (r"`outside` \(`other`\) share \|[^\n]*?95 % CI `(\[[^\]]+\])`",))
        both_named = _extract_first_match(text, (r"Both readers assign a named role \|[^\n]*?\*\*`([^`]+)`\*\*",))
        role_kappa = _extract_first_match(text, (r"Overall multi-class role Cohen's `kappa` \|[^\n]*?\*\*`([^`]+)`\*\*",))
        roles_pass = _extract_first_match(text, (r"Roles passing `kappa >= 0\.60` \|[^\n]*?\*\*`([^`]+)`\*\*",)).replace(" ", "")
        marks_pass = _extract_first_match(text, (r"Marks passing `kappa >= 0\.60` \|[^\n]*?\*\*`([^`]+)`\*\*",)).replace(" ", "")
        boosted_k = _extract_first_match(text, (r"`boosted` mark `kappa`[^|]*\|[^\n]*?\*\*`([^`]+)`\*\*",))
        relabel_m = re.search(r"Relabel self-agreement[^\n]*?\*\*A: `([^`]+)`\*\*[^\n]*?,\s*\*\*B: `([^`]+)`\*\*", text)
        relabel_str = f", relabel A {relabel_m.group(1)} / B {relabel_m.group(2)}" if relabel_m else ""
        pop_m = re.search(
            r"`(\d+)` sections, `(\d+)` stretches, `(\d[\d,]*)` sentences across `(\d+)` documents and `(\d+)` (corpus )?areas",
            text,
        )
        if pop_m:
            sec_cnt, _str_cnt, sent_cnt, doc_cnt, area_cnt, area_prefix = pop_m.groups()
            area_label = "corpus areas" if area_prefix else "areas"
            role_n_both = _extract_first_match(
                text,
                (
                    r"Per-role reliability[^\n]*?`n_both\s*=\s*([0-9,]+)`",
                    r"`n_both\s*=\s*([0-9,]+)`",
                ),
            )
            marks_range_m = re.search(
                r"Per-mark reliability[^\n]*?`n_both\s*=\s*([0-9,]+)`\s*[–-]\s*`([0-9,]+)`",
                text,
            )
            marks_single = _extract_first_match(
                text,
                (r"Per-mark reliability[^\n]*?`n_both\s*=\s*([0-9,]+)`",),
            )
            n_both_bits: list[str] = []
            if role_n_both:
                n_both_bits.append(f"n_both={role_n_both} roles")
            if marks_range_m:
                n_both_bits.append(f"{marks_range_m.group(1)}–{marks_range_m.group(2)} marks")
            elif marks_single:
                n_both_bits.append(f"{marks_single} marks")
            n_both_str = f" ({', '.join(n_both_bits)})" if n_both_bits else ""

            left_out_m = re.search(r"bootstrap[^\n]*?`(\d+)`\s*resamples left out", text, re.IGNORECASE)
            if re.search(r"bootstrap[^\n]*coarse", text, re.IGNORECASE):
                boot_str = f"{doc_cnt}-doc bootstrap CIs coarse"
            elif left_out_m:
                boot_str = f"{doc_cnt}-doc bootstrap, {left_out_m.group(1)} resamples left out"
            else:
                boot_str = f"{doc_cnt}-doc bootstrap"

            pop_str = (
                f"{sent_cnt} sentences{n_both_str} across {sec_cnt} sections, "
                f"{doc_cnt} disjoint non-MV-33 docs, {area_cnt} {area_label} ({boot_str}); 0.00 USD cloud spend"
            )
        else:
            pop_str = "801 sentences across 4 disjoint non-MV-33 docs; 0.00 USD cloud spend"

        if boosted_k:
            reading_str = (
                f"{entry['scope']}: outside dropped to {outside_val} (vs MV-42 43.5%–56.1%), "
                f"{roles_pass} roles & {marks_pass} marks >= 0.60, overall role kappa {role_kappa}, "
                f"boosted kappa {boosted_k} (vs MV-42 0.3621){relabel_str}."
            )
        else:
            ci_str = f" {outside_ci}" if outside_ci else ""
            named_str = f", both-named {both_named}" if both_named else ""
            reading_str = (
                f"{entry['scope']}: outside {outside_val}{ci_str} PASS{named_str}, "
                f"overall role kappa {role_kappa}, {roles_pass} roles & {marks_pass} marks >= 0.60{relabel_str}."
            )
        return {
            "item": entry["item"],
            "status_cls": "pass",
            "status_label": "Audited",
            "reading": reading_str,
            "population": pop_str,
            "basis": "LLM-built (D-023 audited; c0.gemma-26b vs c2.qwen3.8-27b-hq; no expert judgment)",
            "source": rel_path,
        }

    if kind == "benchmark":
        gpu_wc = _extract_first_match(text, (r"\*\*GPU \(`RTX 3090`[^)]*\):\*\*[^\n]*?\*\*([0-9.]+ ms median / [0-9.]+ ms p95)\*\*",))
        cpu_wc = _extract_first_match(text, (r"\*\*CPU \(`cpu:2`[^)]*\):\*\*[^\n]*?\*\*([0-9.]+ ms median / [0-9.]+ ms p95)\*\*",))
        drift_m = re.search(r"max observed cosine drift:\s*\*\*([0-9.]+)\*\* on GPU,\s*\*\*([0-9.]+)\*\* on CPU", text)
        drift_str = f"; max sibling drift {drift_m.group(1)} GPU / {drift_m.group(2)} CPU (vs 0.0 independent)" if drift_m else ""
        rec = _extract_first_match(text, (r"\*\*Recommendation[^:]*:\*\*\s*\n\s*-\s*\*\*([^*]+)\*\*",))
        return {
            "item": entry["item"],
            "status_cls": "pass",
            "status_label": "Benchmark",
            "reading": (
                f"{entry['scope']}: late-chunking worst-case GPU {gpu_wc}, CPU {cpu_wc} "
                f"(both over 100 ms budget){drift_str}. Recommendation: {rec}."
            ),
            "population": "Synthetic technical prose (5–60 sentences, 150–1,850 tokens), local ModernBERT-base (RTX 3090 bfloat16 & cpu:2 float32), 0 corpus docs",
            "basis": "Mechanical timing & cosine drift benchmark (no corpus text, no G-03 quality verdict, no expert judgment)",
            "source": rel_path,
        }

    # Standard audited reading from docs/discovery/*.md
    readings = re.findall(
        r"\*\*(?:Half `a` )?Reading \(\d+\)[^*]*:\*\*\s*`?\"([^\"]+)\"`?",
        text,
    )
    if not readings:
        readings = re.findall(
            r"Reading \(\d+\)[^:]*:\s*\"([^\"]+)\"",
            text,
        )
    reading_summary = "; ".join(f'"{_strip_md(r)}"' for r in readings[:2])
    if not reading_summary:
        h1 = text.splitlines()[0].lstrip("# ").strip() if text.splitlines() else entry["scope"]
        reading_summary = _strip_md(h1)

    qualifier = _extract_first_match(
        text,
        (
            r'Its qualifier:\s*"([^"]+)"',
            r"— \*([^*]+)\*",
        ),
    )
    basis_line = _extract_first_match(
        text,
        (
            r"\*\*Basis:\*\*\s*([^\n]+)",
            r"Basis:\s*([^\n]+)",
        ),
    )

    # Determine status chip from reading text
    lower_r = reading_summary.lower()
    if "not decided" in lower_r or "cannot tell" in lower_r:
        status_cls = "warn"
        status_label = "Undecided"
    elif "fail" in lower_r or "do not" in lower_r:
        status_cls = "fail"
        status_label = "Negative"
    else:
        status_cls = "pass"
        status_label = "Audited"

    population = qualifier or basis_line or entry["scope"]
    if len(population) > 210:
        population = population[:207].rstrip(" ,;:") + "…"

    if "time only" in text.lower():
        basis = "Mechanical timing on shared host (time only; no label, no expert judgment)"
    else:
        basis = "LLM-built (model agreement / trained on LLM labels; no expert judgment)"

    return {
        "item": entry["item"],
        "status_cls": status_cls,
        "status_label": status_label,
        "reading": f"{entry['scope']}: {reading_summary}",
        "population": population,
        "basis": basis,
        "source": rel_path,
    }


def parse_audited_readings(repo_root: pathlib.Path) -> list[dict[str, str]]:
    """Extract major audited readings and tools from tracked public discovery/result docs."""
    rows: list[dict[str, str]] = []
    for entry in _READING_CATALOG:
        parsed = _parse_single_reading(repo_root, entry)
        if parsed is not None:
            rows.append(parsed)
    return rows


def _gate_chip(status_text: str) -> tuple[str, str]:
    lower = status_text.lower()
    if "passed" in lower and "not passed" not in lower:
        return "pass", "Passed"
    if "provisional" in lower or "run, not passed" in lower:
        return "warn", "Provisional"
    if "paused" in lower:
        return "warn", "Paused"
    if "queued" in lower:
        return "", "Queued"
    return "", "Open"


def _summarize_milestone_body(body: str, max_len: int = 360) -> str:
    """Keep the leading headline sentences of a milestone part concise and readable."""
    plain = sanitize_text(body)
    if len(plain) <= max_len:
        return _md_inline_to_html(plain)
    cut = plain[:max_len]
    # Prefer cutting cleanly at a sentence boundary.
    last_period = cut.rfind(". ")
    if last_period > max_len // 2:
        cut = cut[: last_period + 1]
    else:
        cut = cut.rstrip(" ,;:") + "…"
    return _md_inline_to_html(cut)


def _extract_metric(text: str, pattern: str, default: str) -> str:
    m = re.search(pattern, text)
    return m.group(1) if m else default


def _build_llm_trajectory_trs(readings_by_item: dict[str, dict[str, str]]) -> str:
    """Build compact LLM-labelling trajectory rows (MV-42 -> MV-63 -> MV-64 -> MV-67 -> MV-71)."""
    mv63 = readings_by_item.get("MV-63", {})
    mv64 = readings_by_item.get("MV-64", {})
    mv67 = readings_by_item.get("MV-67", {})

    mv63_r = mv63.get("reading", "")
    mv64_r = mv64.get("reading", "")
    mv67_r = mv67.get("reading", "")

    rows = [
        (
            "MV-42",
            "14 roles + 5 marks (cloud baseline)",
            "1,001 set-2 sents · 22 docs (2 cloud readers)",
            "43.5–56.1",
            "—",
            "5/14 roles · 4/5 marks",
            "pass",
            "Audited (LLM-built)",
        ),
        (
            "MV-63",
            "10 roles + 9 marks (D-112 v1)",
            "801 sents · 4 docs · 2 areas",
            _extract_metric(mv63_r, r"outside dropped to ([0-9.]+)", "1.47"),
            _extract_metric(mv63_r, r"overall role kappa ([0-9.]+)", "0.6107"),
            (
                f"{_extract_metric(mv63_r, r'(\d+/\d+) roles', '7/10')} roles · "
                f"{_extract_metric(mv63_r, r'(\d+/\d+) marks', '6/9')} marks"
            ),
            "pass",
            "Audited (local 3090, $0.00)",
        ),
        (
            "MV-64",
            "9 roles + 9 marks (D-112 v2)",
            "1,220 sents · 24 docs · 7 areas",
            _extract_metric(mv64_r, r"outside ([0-9.]+)", "3.24"),
            _extract_metric(mv64_r, r"overall role kappa ([0-9.]+)", "0.5547"),
            (
                f"{_extract_metric(mv64_r, r'(\d+/\d+) roles', '4/9')} roles · "
                f"{_extract_metric(mv64_r, r'(\d+/\d+) marks', '7/9')} marks"
            ),
            "pass",
            "Audited (local 3090, $0.00)",
        ),
        (
            "MV-67",
            "8 roles + 9 marks (D-112 v3)",
            "1,212 sents · 14 docs · 5 areas",
            _extract_metric(mv67_r, r"outside ([0-9.]+)", "3.81"),
            _extract_metric(mv67_r, r"overall role kappa ([0-9.]+)", "0.6126"),
            (
                f"{_extract_metric(mv67_r, r'(\d+/\d+) roles', '6/8')} roles · "
                f"{_extract_metric(mv67_r, r'(\d+/\d+) marks', '7/9')} marks"
            ),
            "pass",
            "Audited (local 3090, $0.00)",
        ),
        (
            "MV-71",
            "Atomic roles + explicit marks (D-114)",
            "1,212 sents · 14 docs (vs. MV-67)",
            "Pending",
            "Pending",
            "Atomic & rolled-up kappa",
            "",
            "Planned (D-114 test)",
        ),
    ]

    trs: list[str] = []
    for item, scheme, pop, outside, kappa, passing, chip_cls, status in rows:
        cls_attr = f"chip {chip_cls}".strip()
        trs.append(
            "<tr>"
            f"<td><strong>{html.escape(item)}</strong></td>"
            f"<td>{html.escape(scheme)}</td>"
            f"<td>{html.escape(pop)}</td>"
            f'<td class="n">{html.escape(outside)}</td>'
            f'<td class="n">{html.escape(kappa)}</td>'
            f"<td>{html.escape(passing)}</td>"
            f'<td><span class="{cls_attr}">{html.escape(status)}</span></td>'
            "</tr>"
        )
    return "".join(trs)


def _build_encoder_trajectory_trs(readings_by_item: dict[str, dict[str, str]]) -> str:
    """Build compact multi-head ModernBERT-base distillation trajectory rows."""
    mv65_r = readings_by_item.get("MV-65", {}).get("reading", "")
    mv66_r = readings_by_item.get("MV-66", {}).get("reading", "")
    mv68_r = readings_by_item.get("MV-68", {}).get("reading", "")

    rows = [
        (
            "MV-62",
            "MV-61 (1,507 sents, 5 roles + 4 marks)",
            "Equal head weights · epoch-3 stall",
            "—",
            "—",
            "47/47 fits converged; epoch-3 stall rule too early (19 short cells, export refused)",
        ),
        (
            "MV-65",
            "MV-61 (1,507 sents, 5 roles + 4 marks)",
            "Equal head weights · epoch_share=0.50",
            _extract_metric(mv65_r, r"role shared ([0-9.]+)", "0.4554"),
            _extract_metric(mv65_r, r"D = ([+-]?[0-9.]+)", "+0.0067"),
            "30/30 base fits, 0 stalled; 100% serve parity (0.000e+00); top mark 0.8235",
        ),
        (
            "MV-66",
            "MV-64 (1,220 sents, 10 active heads)",
            "Equal head weights · epoch_share=0.50",
            _extract_metric(mv66_r, r"role shared ([0-9.]+)", "0.4553"),
            _extract_metric(mv66_r, r"D = ([+-]?[0-9.]+)", "-0.0498"),
            "35 fits; 100% serve parity (0.000e+00); 9 marks pulled down role head (quantified 0.7711)",
        ),
        (
            "MV-68",
            "MV-64 (1,220 sents, 10 active heads)",
            "Balanced loss (role=1.0, 9 marks=1/9)",
            _extract_metric(mv68_r, r"role shared ([0-9.]+)", "0.5285"),
            _extract_metric(mv68_r, r"D = ([+-]?[0-9.]+)", "+0.0316"),
            "31 fits; 100% serve parity (0.000e+00); role +0.0732 vs. MV-66; traded off hedged & signposting",
        ),
        (
            "MV-69 / MV-70",
            "MV-67 (1,212 sents, v3) & MV-64 sweep",
            "v3 distillation & calibrated mark weights",
            "Queued",
            "Queued",
            "Step 1 freezes merged; dual-3090 Step 2 fits test v3 learnability & role/mark Pareto front",
        ),
    ]

    trs: list[str] = []
    for item, src, setup, role_k, d_val, outcome in rows:
        d_fmt = "\u2212" + d_val[1:] if d_val.startswith("-") else d_val
        trs.append(
            "<tr>"
            f"<td><strong>{html.escape(item)}</strong></td>"
            f"<td>{html.escape(src)}</td>"
            f"<td>{html.escape(setup)}</td>"
            f'<td class="n">{html.escape(role_k)}</td>'
            f'<td class="n">{html.escape(d_fmt)}</td>'
            f"<td>{html.escape(outcome)}</td>"
            "</tr>"
        )
    return "".join(trs)


def render_html(
    todo_data: dict[str, Any],
    decisions: list[dict[str, str]],
    readings: list[dict[str, str]],
) -> str:
    """Render the complete report HTML using the /work/reviewserver/templates/report/ shell (D-113)."""
    total_gates = len(todo_data["gates"]) or 12
    passed_gates = sum(
        1
        for g in todo_data["gates"]
        if "passed" in g["status"].lower() and "not passed" not in g["status"].lower()
    )
    total_tasks = todo_data["total_tasks"]
    done_tasks = todo_data["done_tasks"]
    pct_done = (100.0 * done_tasks / total_tasks) if total_tasks else 0.0
    latest_date = todo_data["latest_date"]
    spend_usd = todo_data["spend_usd"]
    cap_usd = todo_data["cap_usd"]

    readings_by_item = {r["item"]: r for r in readings}
    mv67_r = readings_by_item.get("MV-67", {}).get("reading", "")
    mv68_r = readings_by_item.get("MV-68", {}).get("reading", "")
    mv67_kappa = _extract_metric(mv67_r, r"overall role kappa ([0-9.]+)", "0.6126")
    mv67_outside = _extract_metric(mv67_r, r"outside ([0-9.]+)", "3.81")
    mv68_role = _extract_metric(mv68_r, r"role shared ([0-9.]+)", "0.5285")
    mv68_d = _extract_metric(mv68_r, r"D = ([+-]?[0-9.]+)", "+0.0316")

    llm_trajectory_trs = _build_llm_trajectory_trs(readings_by_item)
    encoder_trajectory_trs = _build_encoder_trajectory_trs(readings_by_item)

    # Appendix tables (tucked into collapsible <details> blocks under #app-provenance)
    gate_trs: list[str] = []
    for g in todo_data["gates"]:
        cls, label = _gate_chip(g["status"])
        chip_cls = f"chip {cls}".strip()
        detail = _strip_md(g["status"]).lstrip("☐ ").strip() or "No run yet"
        gate_trs.append(
            "<tr>"
            f"<td><strong>{html.escape(g['gate'])}</strong></td>"
            f"<td>{_md_inline_to_html(g['question'])}</td>"
            f"<td>{_md_inline_to_html(g['blocks'])}</td>"
            f'<td><span class="{chip_cls}">{html.escape(label)}</span> {html.escape(detail)}</td>'
            "</tr>"
        )

    phase_trs: list[str] = []
    for p in todo_data["phases"]:
        status_label = "Done" if "☑" in p["status"] or "✓" in p["status"] else "Open"
        chip_cls = "chip pass" if status_label == "Done" else "chip"
        phase_trs.append(
            "<tr>"
            f'<td class="n">{html.escape(p["phase"])}</td>'
            f"<td>{_md_inline_to_html(p['track_r'])}</td>"
            f"<td>{_md_inline_to_html(p['track_e'])}</td>"
            f"<td>{_md_inline_to_html(p['exit_criterion'])}</td>"
            f'<td><span class="{chip_cls}">{status_label}</span></td>'
            "</tr>"
        )

    reading_trs: list[str] = []
    for r in readings:
        chip_cls = f"chip {r['status_cls']}".strip()
        reading_trs.append(
            "<tr>"
            f"<td><strong>{html.escape(r['item'])}</strong></td>"
            f'<td><span class="{chip_cls}">{html.escape(r["status_label"])}</span></td>'
            f"<td>{html.escape(r['reading'])}</td>"
            f"<td>{html.escape(r['population'])}</td>"
            f"<td>{html.escape(r['basis'])}</td>"
            f"<td><code>{html.escape(r['source'])}</code></td>"
            "</tr>"
        )

    dec_trs: list[str] = []
    for d in decisions:
        dec_trs.append(
            "<tr>"
            f"<td><strong>{html.escape(d['id'])}</strong></td>"
            f'<td class="n">{html.escape(d["date"])}</td>'
            f"<td>{html.escape(d['title'])}</td>"
            f"<td>{html.escape(d['summary'])}</td>"
            "</tr>"
        )

    log_trs: list[str] = []
    for m in todo_data["milestones"]:
        pr_text = ", ".join(f"#{p}" for p in m["prs"][:6]) if m["prs"] else "—"
        merge_text = ", ".join(m["merges"][:4]) if m["merges"] else "—"
        log_trs.append(
            "<tr>"
            f'<td><strong>R313 part {m["part"]}</strong><br><span>{html.escape(m["date"])}</span></td>'
            f"<td><code>{html.escape(pr_text)}</code><br><code>{html.escape(merge_text)}</code></td>"
            f"<td>{_summarize_milestone_body(m['body'])}</td>"
            "</tr>"
        )

    dec_range = (
        f"{decisions[0]['id']} to {decisions[-1]['id']}"
        if decisions
        else "D-100+"
    )

    critical_path_html = (
        f"<p>{_md_inline_to_html(todo_data['critical_path_standing'])}</p>"
        if todo_data.get("critical_path_standing")
        else ""
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Semantic Text Workbench · Development Log</title>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="report.css">
</head>
<body>
<header id="bar"><div class="in">
  <div class="ttl"><h1>Semantic Text Workbench</h1><p class="sub">Development log · Phase 0 · {html.escape(latest_date)}</p></div>
  <div class="acts">
    <button class="ib" id="toc-btn" type="button" title="Contents (C)"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h16M4 12h16M4 18h10"/></svg><span class="t">Contents</span></button>
    <button class="ib" id="theme" type="button" aria-label="Theme: auto" title="Theme: auto"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 0 0 16z" fill="currentColor"/></svg></button>
  </div>
  <div id="progress"></div>
</div></header>

<main class="paper doc">

<header class="titleblock">
  <p class="kicker">Development log · D-111 &amp; D-113 · Public tracked sources only</p>
  <h1>Expanded LLM labelling reaches {html.escape(mv67_kappa)} role kappa; balanced multi-head distillation reverses interference while Phase 0 gates remain open</h1>
  <p class="subtitle">Concise academic progress overview across the sentence-role, epistemic-mark, and fast-encoder lines, illustrated with strictly synthetic examples. Every reported figure is LLM-built or a mechanical timing measurement with zero expert judgment and zero private corpus text.</p>
  <dl>
    <div><dt>Status</dt><dd><span class="chip warn">Phase 0 open</span></dd></div>
    <div><dt>Gates passed</dt><dd>{passed_gates} / {total_gates} (G-01 provisional)</dd></div>
    <div><dt>Updated</dt><dd>{html.escape(latest_date)}</dd></div>
    <div><dt>Sources</dt><dd><code>docs/</code> &amp; <code>experiments/results/</code></dd></div>
  </dl>
</header>

<section class="abstract" data-nonum>
  <h2>TL;DR Summary</h2>
  <p><strong>Progress:</strong> Tightening prompt definitions and category boundaries raised dual-reader LLM coverage from 43.5–56.1&nbsp;% uncovered (<code>MV-42</code>, cloud baseline) down to {html.escape(mv67_outside)}&nbsp;% uncovered (<code>MV-67</code>, local RTX&nbsp;3090s, overall role Cohen's kappa {html.escape(mv67_kappa)}, 6/8 roles and 7/9 marks at or above 0.60, 0.00&nbsp;USD cloud spend). Distilling the expanded v2 labels (<code>MV-64</code>) into a shared multi-head <code>ModernBERT-base</code> encoder with balanced loss (<code>MV-68</code>) eliminated negative role interference (<em>D</em>&nbsp;=&nbsp;{html.escape(mv68_d)}, role shared kappa {html.escape(mv68_role)}) with bit-exact serving parity (<code>0.000e+00</code>). Across {todo_data['subsystem_count']} subsystems, {done_tasks} of {total_tasks} tracked tasks ({pct_done:.1f}&nbsp;%) are complete, with engineering modules held strictly behind feature flags (invariant I6).</p>
  <p><strong>Open challenges &amp; next steps:</strong> Zero of {total_gates} product gates read <code>passed</code> (<code>G-01</code> stands provisional; no expert judgment has been recorded yet). Shared distillation still faces a role-vs-mark loss trade-off on sparse marks, and compound <code>_or_</code> labels blur category boundaries. Upcoming local runs test atomic categories against <code>MV-67</code> (<code>MV-71</code> under <code>D-114</code>) alongside multi-head distillation on v3 labels and calibrated mark weights (<code>MV-69</code>, <code>MV-70</code>). See <a href="#sec-trajectory"></a>, <a href="#sec-examples"></a>, and <a href="#app-provenance"></a>.</p>
</section>

<div class="kpis">
  <div class="kpi warn"><span class="l">Gates passed</span><span class="v">{passed_gates} / {total_gates}</span>G-01 provisional · no expert verdict</div>
  <div class="kpi pass"><span class="l">LLM role agreement (MV-67)</span><span class="v">{html.escape(mv67_kappa)}</span>{html.escape(mv67_outside)} % outside · 6/8 roles · 7/9 marks ≥ 0.60</div>
  <div class="kpi pass"><span class="l">Distilled encoder (MV-68)</span><span class="v">{html.escape(mv68_role)}</span>role shared · D = {html.escape(mv68_d)} · bit-exact serve</div>
  <div class="kpi pass"><span class="l">Cloud spend (DeepSeek)</span><span class="v">{html.escape(spend_usd)}<span class="u">USD</span></span>cap {html.escape(cap_usd)} USD · local 3090 runs $0.00</div>
</div>

<section id="sec-trajectory">
  <h2>Progress &amp; Results Trajectory</h2>
  <p>The research track evaluates whether sentence-level rhetorical roles and epistemic marks can be measured reliably by independent local language models and then distilled into a single fast <code>ModernBERT-base</code> encoder suitable for live editing. All figures below are LLM-built (inter-model agreement or encoders trained on model labels) or mechanical timings; none constitutes an expert-judged gate verdict.</p>

  <section id="sec-llm-trajectory">
    <h3>Sentence-Level LLM Labelling Trajectory</h3>
    <p>Iterative prompt hardening and category consolidation reduced the <code>outside</code> (uncovered) share by an order of magnitude while lifting both role and mark agreement across disjoint multi-area document sets (<a href="#tab-llm-trajectory"></a>). Local dual-reader runs on two RTX&nbsp;3090 cards achieved near-perfect relabel self-agreement (99.34&nbsp;% and 100.00&nbsp;% in <code>MV-67</code>) at zero cloud spend. To test whether splitting jammed compound <code>_or_</code> labels into atomic categories further improves precision, <code>MV-71</code> (<code>D-114</code>) will benchmark an atomic taxonomy directly against <code>MV-67</code> on both atomic and rolled-up parent kappa.</p>
    <div class="tw"><table id="tab-llm-trajectory">
      <caption>Sentence-level LLM labelling trajectory from cloud baseline (MV-42) through local expanded schemes (MV-63, MV-64, MV-67) to the planned atomic-category test (MV-71). All figures are LLM-built.</caption>
      <thead><tr><th>Iteration</th><th>Taxonomy</th><th>Population</th><th class="n">Outside<span class="u">%</span></th><th class="n">Role κ</th><th>Passing (κ ≥ 0.60)</th><th>Status &amp; Basis</th></tr></thead>
      <tbody>
        {llm_trajectory_trs}
      </tbody>
    </table></div>
  </section>

  <section id="sec-encoder-trajectory">
    <h3>Multi-Head ModernBERT-base Distillation Trajectory</h3>
    <p>Multi-head distillation trains one shared <code>ModernBERT-base</code> backbone with a primary role head and binary mark heads, comparing shared training against a role-only baseline (interference <em>D</em>&nbsp;=&nbsp;<em>κ</em><sub>shared</sub>&nbsp;−&nbsp;<em>κ</em><sub>only:role</sub>; <a href="#tab-encoder-trajectory"></a>). Raising the stall-check window from epoch&nbsp;3 to half-training (<code>MV-65</code>) eliminated false stalls and cut training time by 56.6&nbsp;%. Scaling to 10 active heads under equal weights (<code>MV-66</code>) induced negative role interference (<em>D</em>&nbsp;=&nbsp;−0.0498), which balanced loss weighting (<code>role=1.0</code>, 9 marks at <code>1/9</code> in <code>MV-68</code>) reversed to positive transfer (<em>D</em>&nbsp;=&nbsp;+0.0316, role +0.0732 over <code>MV-66</code>) while preserving bit-exact live-serving parity (<code>0.000e+00</code>). Offline latency benchmarks confirm sub-second section inference (0.201–0.580&nbsp;s p95 in <code>MV-60</code>) and motivate independent sentence embeddings on the live keystroke path with late chunking deferred to idle (<code>IR-03</code>).</p>
    <div class="tw"><table id="tab-encoder-trajectory">
      <caption>Multi-head ModernBERT-base distillation trajectory across provisional local-LLM rehearsals (MV-62 through MV-68) and frozen next steps (MV-69, MV-70).</caption>
      <thead><tr><th>Iteration</th><th>Training Source</th><th>Loss &amp; Training Setup</th><th class="n">Role κ</th><th class="n">D</th><th>Parity &amp; Key Outcome</th></tr></thead>
      <tbody>
        {encoder_trajectory_trs}
      </tbody>
    </table></div>
  </section>

  <section id="sec-challenges">
    <h3>What Works Cleanly vs. What Remains Challenging</h3>
    <p>Separating verified capabilities from open bottlenecks clarifies where research effort is concentrated:</p>
    <ul>
      <li><strong>Works cleanly:</strong> High dual-reader coverage (<code>outside</code> down to {html.escape(mv67_outside)}&nbsp;% in <code>MV-67</code>), high reader self-consistency (≥&nbsp;99&nbsp;%), deterministic multi-head export with bit-exact serving parity (<code>0.000e+00</code> max absolute logit difference), sub-second GPU section inference, and modular Track&nbsp;E engineering (verification, fine-tuning scaffolding, evidence-document generation, and analysis layers) landed cleanly behind I6 feature flags.</li>
      <li><strong>Remains challenging:</strong> Shared multi-head loss balancing exhibits a clear role-vs-mark trade-off—reducing each mark head to <code>1/9</code> weight in <code>MV-68</code> rescued role kappa (+0.0732) but lowered <code>hedged</code> and <code>signposting_or_metadiscourse</code> (which <code>MV-70</code> will sweep). Sparse marks remain noisy across folds, compound <code>_or_</code> labels conflate distinct writing moves (motivating <code>D-114</code> / <code>MV-71</code>), and no product gate has passed because every move-line figure remains LLM-built pending expert judgment.</li>
    </ul>
  </section>
</section>

<section id="sec-examples">
  <h2>Illustrative Examples (Synthetic)</h2>
  <div class="callout note"><span class="ct">Synthetic examples only</span><p>Every sentence in this section is strictly synthetic and invented for methodological illustration. Zero private corpus text, zero document IDs or titles, and zero real annotations appear anywhere on this page.</p></div>

  <section id="sec-example-multilabel">
    <h3>Single Sentence: Primary Role, Epistemic Marks &amp; Provisional Fast-Layer Output</h3>
    <p>Consider the following invented domain-general academic sentence:</p>
    <p><em>“Although the three-month field trial reduced measurement drift by 18&nbsp;% across four sites (Martinez et al., 2023), the effect may depend on ambient humidity.”</em></p>
    <p>In the two-layer architecture, the slow LLM reader supplies auditable training labels and deep reconciliation, while the distilled multi-head <code>ModernBERT-base</code> encoder emits provisional role and mark scores in a single forward pass (<a href="#tab-example-a"></a>).</p>
    <div class="tw"><table id="tab-example-a">
      <caption>Illustrative multi-head decomposition of a strictly synthetic academic sentence into primary role, active marks, and provisional fast-layer output (gated behind I6 until G-04 passes).</caption>
      <thead><tr><th>Layer / Head</th><th>Assigned Label</th><th>Textual Cue in Invented Sentence</th><th>Operational Interpretation</th></tr></thead>
      <tbody>
        <tr><td><strong>Primary role</strong></td><td><code>report_finding_or_observation</code></td><td>“reduced measurement drift by 18&nbsp;% across four sites”</td><td>Reports an empirical outcome observed during a study.</td></tr>
        <tr><td><strong>Mark head</strong></td><td><code>quantified</code></td><td>“three-month”, “18&nbsp;%”, “four sites”</td><td>Anchors the observation with explicit numerical magnitudes.</td></tr>
        <tr><td><strong>Mark head</strong></td><td><code>hedged</code></td><td>“Although … may depend on ambient humidity”</td><td>Qualifies certainty and states a boundary condition.</td></tr>
        <tr><td><strong>Mark head</strong></td><td><code>cites_source</code></td><td>“(Martinez et al., 2023)”</td><td>Attributes the empirical result to an external citation.</td></tr>
        <tr><td><strong>Provisional fast layer</strong></td><td><code>ModernBERT-base</code> multi-head</td><td>Single section pass (0.201&nbsp;s p95 on RTX&nbsp;3090)</td><td>Outputs softmax role + independent mark probabilities; reconciled asynchronously by the slow layer.</td></tr>
      </tbody>
    </table></div>
  </section>

  <section id="sec-example-atomic">
    <h3>Why Compound Labels Motivate Atomic Categories (D-114 / MV-71)</h3>
    <p>Compound <code>X_or_Y</code> labels bundle distinct communicative acts under one tag, blurring decision boundaries for both LLM readers and distilled encoders. <a href="#tab-example-b"></a> contrasts two pairs of invented sentences where splitting a compound label into atomic categories under <code>D-114</code> yields cleaner writer-facing semantics.</p>
    <div class="tw"><table id="tab-example-b">
      <caption>Contrasting strictly synthetic sentences illustrating why compound _or_ labels are evaluated for atomic splitting in MV-71 (D-114).</caption>
      <thead><tr><th>Invented Sentence (Synthetic)</th><th>Current Compound Label</th><th>D-114 Atomic Target</th><th>Semantic Distinction</th></tr></thead>
      <tbody>
        <tr><td><em>“We propose a two-stage adaptive filter that decouples thermal drift from sensor aging.”</em></td><td><code>propose_or_recommend</code></td><td><code>propose</code></td><td>Puts forward a new design, hypothesis, or mechanism.</td></tr>
        <tr><td><em>“Operators should recalibrate the intake manifold every 500 operating hours before logging baseline readings.”</em></td><td><code>propose_or_recommend</code></td><td><code>recommend</code></td><td>Advises a concrete procedural action or choice.</td></tr>
        <tr><td><em>“Thermal hysteresis is the lag between sensor output measured during heating versus cooling cycles.”</em></td><td><code>define_or_classify</code></td><td><code>define</code></td><td>Establishes the meaning of a technical term.</td></tr>
        <tr><td><em>“We group all twenty-four monitoring stations into coastal, inland, and alpine regimes.”</em></td><td><code>define_or_classify</code></td><td><code>classify</code></td><td>Assigns instances into structured taxonomic groups.</td></tr>
      </tbody>
    </table></div>
  </section>
</section>

<section id="sec-gates-overview">
  <h2>Gate &amp; Phase Status</h2>
  <p>Semantic Text Workbench remains in <strong>Phase&nbsp;0</strong>: {passed_gates} of {total_gates} gates read <code>passed</code>. Only <code>G-01</code> has a tracked result record (<code>experiments/results/G-01.md</code>: two provisional LLM-built epistemic detectors with no expert judgment). Product capabilities gated by <code>G-01</code> through <code>G-12</code> remain behind feature flags (invariant I6) until their respective gates pass. Full gate matrices, phase exit criteria, audited reading records, decision rulings, and recent round logs are preserved in <a href="#app-provenance"></a>.</p>
</section>

<section id="app-provenance" class="appendix">
  <h2>Audit &amp; Provenance Ledger</h2>
  <p>To keep the main report concise while maintaining full public auditability, detailed reference tables, decision summaries, and reverse-chronological round records from tracked repository documentation are collapsed below.</p>

  <details>
    <summary><strong>Gate &amp; Phase Status</strong> ({total_gates} gates &amp; Phase 0–7 exit criteria from <code>docs/todo.md</code>)</summary>
    <div class="tw"><table id="tab-gates">
      <caption>Gate status from <code>docs/todo.md</code>. Thresholds stay proposals until confirmed by the operator.</caption>
      <thead><tr><th>Gate</th><th>Question</th><th>Blocks</th><th>Status</th></tr></thead>
      <tbody>
        {"".join(gate_trs)}
      </tbody>
    </table></div>
    <div class="tw"><table id="tab-phases">
      <caption>Phase progress across Track R (research) and Track E (engineering).</caption>
      <thead><tr><th class="n">Phase</th><th>Track R</th><th>Track E</th><th>Exit criterion</th><th>Status</th></tr></thead>
      <tbody>
        {"".join(phase_trs)}
      </tbody>
    </table></div>
  </details>

  <details>
    <summary><strong>Key Audited Readings &amp; Benchmarks</strong> ({len(readings)} tracked records from <code>docs/discovery/</code> &amp; <code>experiments/results/</code>)</summary>
    <div class="tw"><table id="tab-readings">
      <caption>Major audited findings, rehearsals, and preparation tools across G-01 and the move-discovery / encoder line. All figures are LLM-built or mechanical timings with no expert judgment.</caption>
      <thead><tr><th>Item</th><th>Status</th><th>Reading / Scope</th><th>Population &amp; Metric</th><th>Reference &amp; Basis</th><th>Tracked Source</th></tr></thead>
      <tbody>
        {"".join(reading_trs)}
      </tbody>
    </table></div>
  </details>

  <details>
    <summary><strong>Recent Decisions ({html.escape(dec_range)})</strong> ({len(decisions)} rulings from <code>docs/decisions.md</code>)</summary>
    <div class="tw"><table id="tab-decisions">
      <caption>Recent project decisions parsed from <code>docs/decisions.md</code>.</caption>
      <thead><tr><th>Decision</th><th class="n">Date</th><th>Title</th><th>Summary</th></tr></thead>
      <tbody>
        {"".join(dec_trs)}
      </tbody>
    </table></div>
  </details>

  <details>
    <summary><strong>Development Log (Recent R313 Milestones)</strong> ({len(todo_data['milestones'])} parts, reverse chronological)</summary>
    <div class="tw"><table id="tab-log">
      <caption>Latest R313 milestones in reverse chronological order. Private artifact paths are redacted.</caption>
      <thead><tr><th>Part &amp; Date</th><th>PRs &amp; Merges</th><th>Outcome Summary</th></tr></thead>
      <tbody>
        {"".join(log_trs)}
      </tbody>
    </table></div>
  </details>

  <details>
    <summary><strong>Current Critical Path Standing</strong> (verbatim standing paragraph from <code>docs/todo.md</code>)</summary>
    {critical_path_html}
  </details>
</section>

</main>
<script src="report.js"></script>
</body>
</html>
"""


def build_dev_log(
    repo_root: pathlib.Path = DEFAULT_REPO_ROOT,
    out_dir: pathlib.Path | None = None,
    template_dir: pathlib.Path = DEFAULT_TEMPLATE_DIR,
    milestones_limit: int = DEFAULT_MILESTONES_LIMIT,
) -> dict[str, Any]:
    """Build the static development log into out_dir and return checksums and counts."""
    if out_dir is None:
        raise SystemExit("--out is required")

    repo = validate_repo_root(repo_root)
    target = validate_output_dir(out_dir, repo)

    tpl_dir = template_dir.resolve()
    css_src = tpl_dir / "report.css"
    js_src = tpl_dir / "report.js"
    if not css_src.is_file() or not js_src.is_file():
        raise SystemExit(
            f"Missing template assets in {tpl_dir}: expected report.css and report.js"
        )

    todo_data = parse_todo_md(repo / "docs" / "todo.md", milestones_limit=milestones_limit)
    decisions = parse_decisions_md(repo / "docs" / "decisions.md", min_id=100)
    readings = parse_audited_readings(repo)

    html_text = render_html(todo_data, decisions, readings)
    check_privacy(html_text)

    target.mkdir(parents=True, exist_ok=True)
    css_dst = target / "report.css"
    js_dst = target / "report.js"
    html_dst = target / "index.html"

    shutil.copyfile(css_src, css_dst)
    shutil.copyfile(js_src, js_dst)

    expected_css_sha = _sha256(css_src)
    expected_js_sha = _sha256(js_src)
    actual_css_sha = _sha256(css_dst)
    actual_js_sha = _sha256(js_dst)
    if actual_css_sha != expected_css_sha or actual_js_sha != expected_js_sha:
        raise SystemExit("Template asset checksum verification failed after copy")

    html_dst.write_text(html_text, encoding="utf-8")

    return {
        "out_dir": str(target),
        "index_sha256": _sha256(html_dst),
        "report_css_sha256": actual_css_sha,
        "report_js_sha256": actual_js_sha,
        "latest_part": todo_data["latest_part"],
        "latest_date": todo_data["latest_date"],
        "gates_count": len(todo_data["gates"]),
        "phases_count": len(todo_data["phases"]),
        "readings_count": len(readings),
        "decisions_count": len(decisions),
        "milestones_count": len(todo_data["milestones"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the Semantic Text Workbench public static development log (LP-18)."
    )
    parser.add_argument(
        "--out",
        required=True,
        type=pathlib.Path,
        help="Output directory (must be outside git or gitignored, e.g. output/dev-log).",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO_ROOT,
        type=pathlib.Path,
        help="Tracked repository root (default: checkout containing this script).",
    )
    parser.add_argument(
        "--template-dir",
        default=DEFAULT_TEMPLATE_DIR,
        type=pathlib.Path,
        help="Report template directory containing report.css and report.js.",
    )
    parser.add_argument(
        "--milestones-limit",
        default=DEFAULT_MILESTONES_LIMIT,
        type=int,
        help="Number of latest R313 parts to include (default: 20).",
    )
    args = parser.parse_args(argv)
    result = build_dev_log(
        repo_root=args.repo,
        out_dir=args.out,
        template_dir=args.template_dir,
        milestones_limit=args.milestones_limit,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
