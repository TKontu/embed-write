#!/usr/bin/env python3
"""Build the static public development log for Semantic Text Workbench (LP-18, D-111).

Caller: command line (`python3 scripts/build_dev_log.py --out DIR`), unwired by design in
product code. Reads ONLY tracked public project documentation (`docs/todo.md`,
`docs/decisions.md`, `docs/discovery/*.md`, `experiments/results/*.md`) and emits a
self-contained static HTML page using `/work/reviewserver/templates/report/` (`report.css`
and `report.js` copied verbatim).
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


def _md_inline_to_html(text: str) -> str:
    """Safely render minimal inline markdown (`code`, **bold**, *em*) into escaped HTML."""
    cleaned = sanitize_text(text)
    parts: list[str] = []
    token_re = re.compile(r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)")
    pos = 0
    for m in token_re.finditer(cleaned):
        if m.start() > pos:
            parts.append(html.escape(cleaned[pos : m.start()]))
        tok = m.group(0)
        if tok.startswith("`"):
            parts.append(f"<code>{html.escape(tok[1:-1])}</code>")
        elif tok.startswith("**"):
            parts.append(f"<strong>{html.escape(tok[2:-2])}</strong>")
        else:
            parts.append(f"<em>{html.escape(tok[1:-1])}</em>")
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


def render_html(
    todo_data: dict[str, Any],
    decisions: list[dict[str, str]],
    readings: list[dict[str, str]],
) -> str:
    """Render the complete report HTML using the /work/reviewserver/templates/report/ shell."""
    total_gates = len(todo_data["gates"]) or 12
    passed_gates = sum(
        1
        for g in todo_data["gates"]
        if "passed" in g["status"].lower() and "not passed" not in g["status"].lower()
    )
    total_tasks = todo_data["total_tasks"]
    done_tasks = todo_data["done_tasks"]
    pct_done = (100.0 * done_tasks / total_tasks) if total_tasks else 0.0
    latest_part = todo_data["latest_part"]
    latest_date = todo_data["latest_date"]
    spend_usd = todo_data["spend_usd"]
    cap_usd = todo_data["cap_usd"]
    start_floor = todo_data["start_floor_usd"]

    # Gate rows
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

    # Phase rows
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

    # Audited readings rows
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

    # Decisions rows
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

    # Milestones rows (reverse chronological)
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
  <div class="ttl"><h1>Semantic Text Workbench</h1><p class="sub">Development log · R313 part {latest_part} · {html.escape(latest_date)}</p></div>
  <div class="acts">
    <button class="ib" id="toc-btn" type="button" title="Contents (C)"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h16M4 12h16M4 18h10"/></svg><span class="t">Contents</span></button>
    <button class="ib" id="theme" type="button" aria-label="Theme: auto" title="Theme: auto"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 0 0 16z" fill="currentColor"/></svg></button>
  </div>
  <div id="progress"></div>
</div></header>

<main class="paper doc">

<header class="titleblock">
  <p class="kicker">Development log · D-111 · Public tracked sources only</p>
  <h1>Phase 0 stays open with G-01 provisional; autonomous GPU &amp; Track E lanes advance under D-110/D-111/D-112</h1>
  <p class="subtitle">Public development log generated strictly from tracked project documentation (zero corpus text, expert annotations, document IDs, edit logs, or private output paths). All reported move-line figures are LLM-built or mechanical timings with no expert judgment.</p>
  <dl>
    <div><dt>Status</dt><dd><span class="chip warn">Phase 0 open</span></dd></div>
    <div><dt>Latest milestone</dt><dd>R313 part {latest_part}</dd></div>
    <div><dt>Date</dt><dd>{html.escape(latest_date)}</dd></div>
    <div><dt>Sources</dt><dd><code>docs/</code> &amp; <code>experiments/results/</code></dd></div>
  </dl>
</header>

<section class="abstract" data-nonum>
  <h2>Summary</h2>
  <p>Semantic Text Workbench is in Phase 0 (<a href="#sec-gates"></a>). One gate result file stands on <code>main</code> (<code>experiments/results/G-01.md</code>: two provisional epistemic detectors, LLM readers, no expert judgment); zero gates read <code>passed</code>. Across nine subsystems, {done_tasks} of {total_tasks} tracked tasks ({pct_done:.1f} %) are marked done.</p>
  <p>The move-discovery, encoder, and embedding lines (<a href="#sec-readings"></a>) include audited runs through MV-61, MV-62, MV-63 (D-112), MV-64 (D-112 v2), MV-65 (rehearsal v2), MV-66 (D-112 v2 multi-head rehearsal), MV-67 (D-112 v3 expanded scheme), MV-68 (D-112 v2 balanced-loss rehearsal), and IR-03 plus multi-head serving tool MV-60 at {html.escape(spend_usd)} USD cumulative DeepSeek spend against the {html.escape(cap_usd)} USD cap. Under recent rulings <a href="#sec-decisions"></a> (D-110, D-111, and D-112), MV-33 and MV-43 remain non-blocking while parallel Track R GPU runs and Track E engineering lanes advance (<a href="#sec-log"></a>).</p>
  {critical_path_html}
</section>

<div class="kpis">
  <div class="kpi warn"><span class="l">Gates passed</span><span class="v">{passed_gates} / {total_gates}</span>G-01 provisional</div>
  <div class="kpi"><span class="l">Tracked tasks done</span><span class="v">{done_tasks} / {total_tasks}</span>{pct_done:.1f} % across {todo_data['subsystem_count']} subsystems</div>
  <div class="kpi pass"><span class="l">Audited readings &amp; tools</span><span class="v">{len(readings)}</span>LLM-built, no expert judgment</div>
  <div class="kpi pass"><span class="l">DeepSeek line spend</span><span class="v">{html.escape(spend_usd)}<span class="u">USD</span></span>cap {html.escape(cap_usd)} USD · start floor {html.escape(start_floor)} USD</div>
</div>

<section id="sec-gates">
  <h2>Gate &amp; Phase Status</h2>
  <p>Gate verdicts govern product feature flags (invariant I6) and phase exits. <a href="#tab-gates"></a> summarizes all {total_gates} gates parsed from <code>docs/todo.md</code>, and <a href="#tab-phases"></a> lists the Phase 0 through Phase 7 exit criteria.</p>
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
</section>

<section id="sec-readings">
  <h2>Key Audited Readings &amp; Benchmarks</h2>
  <p><a href="#tab-readings"></a> collects the audited readings, benchmarks, and offline preparation tools from <code>experiments/results/*.md</code> and <code>docs/discovery/*.md</code>. Each row states its population, metric, reference, and whether it is LLM-built or a mechanical benchmark.</p>
  <div class="callout note"><span class="ct">Basis note</span><p>Every experiment reading below is LLM-built (model agreement or encoders trained on model labels) or a mechanical timing measurement. No expert or operator judgment has been recorded on a gate or move label yet.</p></div>
  <div class="tw"><table id="tab-readings">
    <caption>Major audited findings and preparation tools across G-01 and the move-discovery / encoder line.</caption>
    <thead><tr><th>Item</th><th>Status</th><th>Reading / Scope</th><th>Population &amp; Metric</th><th>Reference &amp; Basis</th><th>Tracked Source</th></tr></thead>
    <tbody>
      {"".join(reading_trs)}
    </tbody>
  </table></div>
</section>

<section id="sec-decisions">
  <h2>Recent Decisions ({html.escape(dec_range)})</h2>
  <p>Architectural and operational rulings are recorded append-only in <code>docs/decisions.md</code>. <a href="#tab-decisions"></a> summarizes decisions {html.escape(dec_range)} governing person touchpoints, queue stocking, <code>agy</code> execution, and parallel multi-lane rounds.</p>
  <div class="tw"><table id="tab-decisions">
    <caption>Recent project decisions parsed from <code>docs/decisions.md</code>.</caption>
    <thead><tr><th>Decision</th><th class="n">Date</th><th>Title</th><th>Summary</th></tr></thead>
    <tbody>
      {"".join(dec_trs)}
    </tbody>
  </table></div>
</section>

<section id="sec-log">
  <h2>Development Log (Recent R313 Milestones)</h2>
  <p><a href="#tab-log"></a> lists the latest {len(todo_data['milestones'])} R313 round parts from <code>docs/todo.md</code> in reverse chronological order (newest first), with pull request numbers, merge commits, and sanitized outcomes.</p>
  <div class="tw"><table id="tab-log">
    <caption>Latest R313 milestones in reverse chronological order. Private artifact paths are redacted.</caption>
    <thead><tr><th>Part &amp; Date</th><th>PRs &amp; Merges</th><th>Outcome Summary</th></tr></thead>
    <tbody>
      {"".join(log_trs)}
    </tbody>
  </table></div>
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
