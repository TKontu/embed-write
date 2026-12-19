"""Small local round ledger. Run writes serially from one coordinator checkout."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

FULL_SHA = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def git(repo, *args):
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True, stderr=subprocess.PIPE
        ).strip()
    except subprocess.CalledProcessError as error:
        raise ValueError(error.stderr.strip() or f"git {args[0]} failed") from None


def commit(repo, ref):
    return git(repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")


def identifier(value):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value), "Unsafe identifier")
    return value


def inside(root, relative):
    require(
        text(relative) and not Path(relative).is_absolute(), "Expected a relative path"
    )
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), "Path escapes its record directory")
    return path


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as handle:
        handle.write(json.dumps(data, indent=2) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def bound_packet(root, assignment):
    packet = inside(root, assignment["packet"])
    require(
        hashlib.sha256(packet.read_bytes()).hexdigest() == assignment["packet_sha256"],
        "Packet changed after assignment",
    )


def validate_result(repo, data, manifest, assignment):
    # The base the packet names: the lane's pinned base if `assign` was given one, else the round's.
    pinned = "pinned_base_sha" in assignment
    base = assignment["pinned_base_sha"] if pinned else manifest["base_sha"]
    mismatch = "Result base mismatch"
    if pinned:
        mismatch += f": not the pinned lane base {base} or a descendant"
    if data["base_sha"] != base:
        require(
            isinstance(data["base_sha"], str) and FULL_SHA.fullmatch(data["base_sha"]),
            mismatch,
        )
        try:
            git(repo, "merge-base", "--is-ancestor", base, data["base_sha"])
        except ValueError:
            raise ValueError(mismatch) from None
    require(
        data["packet_sha256"] == assignment["packet_sha256"], "Result packet mismatch"
    )
    status = data.get("status", "result-ready")
    require(status in {"result-ready", "blocked"}, "Unknown result status")
    if status == "blocked":
        require(text(data.get("reason")), "Blocked result needs a reason")
        return status
    require(
        isinstance(data["head_sha"], str) and FULL_SHA.fullmatch(data["head_sha"]),
        "Result needs a full head SHA",
    )
    require(text(data["pr"]), "Result needs a PR reference")
    require(
        isinstance(data["checks"], list) and data["checks"],
        "Result needs check evidence",
    )
    for check in data["checks"]:
        require(
            isinstance(check["command"], list)
            and check["command"]
            and all(text(arg) for arg in check["command"]),
            "Check needs command argv",
        )
        require(
            check["status"] in {"passed", "failed", "skipped", "unavailable"},
            "Unknown check status",
        )
        require(text(check["evidence"]), "Check needs an evidence reference or summary")
        if "na_keys" in check:
            require(
                isinstance(check["na_keys"], list)
                and check["na_keys"]
                and all(text(key) for key in check["na_keys"]),
                f"Check {check['command']!r}: na_keys must be a non-empty list of strings",
            )
    return status


def initialize(repo, root, args):
    require(not root.exists(), "Round already exists")
    require(not git(repo, "status", "--porcelain"), "Start from a clean checkout")
    try:
        git(repo, "check-ignore", "-q", ".agent-runs/probe")
    except ValueError:
        raise ValueError(
            "Add .agent-runs/ to .gitignore before initializing a round"
        ) from None
    base = commit(repo, args.base)
    for other in root.parent.glob("*/round.json"):
        try:
            state = read(other).get("state")
        except ValueError:
            raise ValueError(f"Unreadable round record: {other}") from None
        require(state == "closed", f"Unreconciled round: {other.parent.name}")
    leftover_preflight(repo, args.allow_leftovers)
    save(
        root / "round.json",
        {
            "version": 1,
            "id": args.round,
            "base_sha": base,
            "state": "open",
            "assignments": {},
        },
    )


def leftover_preflight(repo, allow):
    """Refuse a new round while an earlier closed round has what lane_cleanup would remove.

    Runs the repository's own scripts/lane_cleanup.py --preflight when it has one (iknosreview's
    dispatch preflight); a repository without it has no lane resources to check.
    """
    script = repo / "scripts" / "lane_cleanup.py"
    if not script.is_file():
        return
    try:
        done = subprocess.run(
            [sys.executable, str(script), "--preflight"],
            cwd=repo, capture_output=True, text=True, timeout=900, check=False,
        )
        code, out = done.returncode, (done.stdout + done.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        code, out = 1, f"lane_cleanup preflight did not run: {error}"
    if not code:
        return
    if allow:
        for line in out.splitlines():
            print(f"WARNING (--allow-leftovers): {line}", file=sys.stderr)
        return
    raise ValueError(
        "earlier rounds have leftovers; run python3 scripts/lane_cleanup.py --go --sweep, "
        f"or pass --allow-leftovers (operator only):\n{out}"
    )


def assign(repo, root, manifest, args):
    identifier(args.assignment)
    assignments = manifest["assignments"]
    require(args.assignment not in assignments, "Assignment already exists")
    require(text(args.item), "Item must not be empty")
    git(repo, "check-ref-format", "--branch", args.branch)
    require(
        all(
            (a["item"] != args.item or a["state"] == "cancelled")
            and a["branch"] != args.branch
            for a in assignments.values()
        ),
        "Item or branch already assigned",
    )
    spec = Path(args.spec).read_text()
    require(spec.strip(), "Assignment spec is empty")
    base = manifest["base_sha"]
    if args.lane_base is not None:
        # Checked before anything is written: a refused lane base leaves no packet behind.
        try:
            base = commit(repo, args.lane_base)
        except ValueError:
            raise ValueError(
                f"Lane base {args.lane_base!r} does not name a commit"
            ) from None
        try:
            git(repo, "merge-base", "--is-ancestor", manifest["base_sha"], base)
        except ValueError:
            raise ValueError(
                f"Lane base does not descend from the round base {manifest['base_sha']}"
            ) from None
    relative = f"prompts/{args.assignment}.md"
    packet = inside(root, relative)
    require(
        not packet.exists(), "Packet already exists; inspect interrupted assignment"
    )
    packet.parent.mkdir(parents=True, exist_ok=True)
    content = (
        f"# Assignment {manifest['id']}/{args.assignment}\n\n"
        f"Base-SHA: {base}\nItem: {args.item}\nBranch: {args.branch}\n\n"
        "Use an isolated checkout of this base. Return revision-bound evidence; do not merge.\n\n"
        + spec
    )
    packet.write_text(content)
    assignments[args.assignment] = {
        "item": args.item,
        "branch": args.branch,
        "packet": relative,
        "packet_sha256": hashlib.sha256(packet.read_bytes()).hexdigest(),
        "state": "assigned",
        "results": [],
    }
    if args.lane_base is not None:
        # Its own key: `lane_base_sha` is the base the latest result names (see record).
        assignments[args.assignment]["pinned_base_sha"] = base


def record(repo, root, manifest, args):
    data = read(Path(args.result))
    assignment = manifest["assignments"][data["assignment"]]
    require(
        assignment["state"] not in {"merged", "cancelled"}, "Assignment is terminal"
    )
    bound_packet(root, assignment)
    status = validate_result(repo, data, manifest, assignment)
    path = f"results/{data['assignment']}-{len(assignment['results']) + 1}.json"
    target = inside(root, path)
    require(
        not target.exists(), "Result already exists; inspect interrupted submission"
    )
    save(target, data)
    if data["base_sha"] != manifest["base_sha"]:
        assignment["lane_base_sha"] = data["base_sha"]
    else:
        assignment.pop("lane_base_sha", None)
    assignment["results"].append(path)
    assignment["state"] = status


def project_commands(repo):
    """Read the marked Project Commands table for resolve's n/a proof."""
    try:
        source = (repo / "CLAUDE.md").read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"Project Commands table unreadable: {error}") from None
    opening, closing = "<!-- claude:commands -->", "<!-- /claude:commands -->"
    require(source.count(opening) == source.count(closing) == 1,
            "Project Commands table missing or ambiguous markers")
    start, end = source.index(opening) + len(opening), source.index(closing)
    require(start < end, "Project Commands table markers out of order")
    lines = [line.strip() for line in source[start:end].splitlines() if line.strip()]
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.split("|")]
        require(len(cells) == 4 and cells[0] == cells[-1] == "",
                "Project Commands table malformed row")
        rows.append(cells[1:3])
    require(len(rows) >= 3 and rows[0] == ["Key", "Command"]
            and all(re.fullmatch(r":?-{3,}:?", cell) for cell in rows[1]),
            "Project Commands table malformed header or separator")
    commands = {}
    for key, command in rows[2:]:
        require(re.fullmatch(r"[a-z][a-z0-9-]*", key) and command and key not in commands,
                "Project Commands table malformed or duplicate key")
        commands[key] = command
    return commands


def not_applicable_checks(repo, checks):
    """Resolve calls this before recording a merge; no submitted result is changed."""
    accepted = []
    commands = None
    for index, check in enumerate(checks):
        if check["status"] == "passed":
            continue
        label = f"Check {index} {check['command']!r}"
        require(check["status"] == "skipped", f"{label}: status {check['status']} is refused")
        require("na_keys" in check, f"{label}: skipped without na_keys")
        if commands is None:
            try:
                commands = project_commands(repo)
            except ValueError as error:
                raise ValueError(f"{label}: {error}") from None
        for key in check["na_keys"]:
            require(key in commands, f"{label}: unknown Project Commands key {key!r}")
            require(commands[key] == "n/a", f"{label}: key {key!r} has a configured command")
        accepted.append({"check_index": index, "command": check["command"],
                         "na_keys": check["na_keys"]})
    return accepted


def resolve(repo, root, manifest, args):
    assignment = manifest["assignments"][args.assignment]
    require(
        assignment["state"] not in {"merged", "cancelled"}, "Assignment is terminal"
    )
    require(text(args.evidence), "Resolution needs review or cancellation evidence")
    if args.outcome == "merged":
        bound_packet(root, assignment)
        require(assignment["state"] == "result-ready", "No candidate result to resolve")
        result = read(inside(root, assignment["results"][-1]))
        validate_result(repo, result, manifest, assignment)
        require(text(args.head), "Merged resolution needs the reviewed --head")
        require(
            args.head == result["head_sha"],
            "Review does not match the current result head",
        )
        not_applicable = not_applicable_checks(repo, result["checks"])
        require(
            any(check["status"] == "passed" for check in result["checks"]),
            "Merged resolution: at least one passed check is required",
        )
        require(
            args.merge and FULL_SHA.fullmatch(args.merge),
            "Supply the actual full merge SHA",
        )
        assignment["merge_sha"] = commit(repo, args.merge)
        assignment["reviewed_head"] = args.head
        if not_applicable:
            assignment["not_applicable"] = not_applicable
    assignment["state"] = args.outcome
    assignment["resolution"] = args.evidence


def validate_handoff(handoff):
    """Shape checks shared by close and check-handoff; Main-SHA identity is close's job."""
    require(
        len(handoff.splitlines()) <= 50 and len(handoff.split()) <= 500,
        "Handoff is too long",
    )
    timestamp = re.search(
        r"^Generated-UTC: ([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z)$",
        handoff,
        re.MULTILINE,
    )
    require(timestamp is not None, "Handoff needs Generated-UTC: YYYY-MM-DDTHH:MM:SSZ")
    try:
        datetime.strptime(timestamp[1], "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise ValueError("Handoff Generated-UTC must be a valid UTC timestamp") from None
    for heading in ("Round delta", "Open work", "Next action"):
        section = re.search(
            rf"^## {heading}[ \t]*\n(.*?)(?=^## |\Z)",
            handoff,
            re.MULTILINE | re.DOTALL,
        )
        body = re.sub(r"<!--.*?-->", "", section[1], flags=re.DOTALL) if section else ""
        # Template placeholders such as <One exact action> are not content; autolinks are.
        body = re.sub(
            r"^[ \t]*<(?![^>\n]*://)[^<>\n]*>[ \t]*$", "", body, flags=re.MULTILINE
        )
        require(re.search(r"\w", body), f"Handoff needs a nonempty '{heading}' section")
    require(
        re.search(r"^Main-SHA: (?:[0-9a-f]{40}|[0-9a-f]{64})$", handoff, re.MULTILINE),
        "Handoff needs Main-SHA: <full commit SHA>",
    )


def close(repo, root, manifest, args):
    require(
        all(
            a["state"] in {"merged", "cancelled"}
            for a in manifest["assignments"].values()
        ),
        "Unresolved assignments remain",
    )
    final = commit(repo, args.main)
    for assignment in manifest["assignments"].values():
        if assignment["state"] == "merged":
            git(repo, "merge-base", "--is-ancestor", assignment["merge_sha"], final)
    reference = args.reconciliation
    url = urlsplit(reference)
    if url.scheme:
        require(
            url.scheme in {"https", "http"} and url.hostname,
            "Reconciliation URL needs HTTP(S) and a host",
        )
    else:
        reference = inside(repo, reference).relative_to(repo).as_posix()
        evidence = git(repo, "show", f"{final}:{reference}")
        require(
            evidence.strip(),
            "Local reconciliation evidence must be committed at final main",
        )
    handoff = inside(repo, args.handoff).read_text()
    require(
        f"Main-SHA: {final}" in handoff.splitlines(),
        "Handoff must name the final main SHA",
    )
    validate_handoff(handoff)
    require(text(args.evidence), "Closure needs final verification evidence")
    manifest.update(
        state="closed",
        final_main_sha=final,
        reconciliation=reference,
        handoff=args.handoff,
        closure_evidence=args.evidence,
    )


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--repo", type=Path, default=Path.cwd())
    actions = command.add_subparsers(dest="action", required=True)
    actions.add_parser(
        "check-handoff", help="Validate a handoff's shape without touching any round"
    ).add_argument("handoff", type=Path)
    for name in ("init", "assign", "record", "resolve", "close", "status"):
        sub = actions.add_parser(name)
        sub.add_argument("round")
        if name == "init":
            sub.add_argument("--base", required=True)
            sub.add_argument(
                "--allow-leftovers",
                action="store_true",
                help="operator only: start despite an earlier round's cleanup leftovers",
            )
        elif name == "assign":
            sub.add_argument("assignment")
            for field in ("item", "branch", "spec"):
                sub.add_argument(f"--{field}", required=True)
            sub.add_argument(
                "--lane-base",
                metavar="REF",
                help="the lane's pinned base, the round base or a descendant; written as the "
                "packet's Base-SHA and kept on the assignment as pinned_base_sha",
            )
        elif name == "record":
            sub.add_argument("--result", required=True)
        elif name == "resolve":
            sub.add_argument("assignment")
            sub.add_argument(
                "--outcome", choices=["merged", "cancelled"], required=True
            )
            sub.add_argument("--head")
            sub.add_argument("--merge")
            sub.add_argument("--evidence", required=True)
        elif name == "close":
            sub.add_argument(
                "--reconciliation",
                required=True,
                help="Tracked file path or HTTP(S) reconciliation evidence URL",
            )
            for field in ("main", "handoff", "evidence"):
                sub.add_argument(f"--{field}", required=True)
    return command


def main():
    args = parser().parse_args()
    try:
        if args.action == "check-handoff":
            validate_handoff(args.handoff.read_text())
            print(f"{args.handoff}: valid handoff")
            return 0
        repo = args.repo.resolve()
        require(
            Path(git(repo, "rev-parse", "--show-toplevel")).resolve() == repo,
            "--repo must name the repository root",
        )
        root = inside(repo, f".agent-runs/{identifier(args.round)}")
        if args.action == "init":
            initialize(repo, root, args)
        else:
            manifest = read(root / "round.json")
            require(
                manifest["version"] == 1 and manifest["id"] == args.round,
                "Unsupported or mismatched round record",
            )
            if args.action == "status":
                print(json.dumps(manifest, indent=2))
                return 0
            require(manifest["state"] == "open", "Round is closed")
            if args.action == "assign":
                assign(repo, root, manifest, args)
            elif args.action == "record":
                record(repo, root, manifest, args)
            elif args.action == "resolve":
                resolve(repo, root, manifest, args)
            elif args.action == "close":
                close(repo, root, manifest, args)
            save(root / "round.json", manifest)
        print(f"{args.round}: {args.action} recorded")
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"Cannot {args.action}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
