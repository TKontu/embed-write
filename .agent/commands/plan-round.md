# plan-round

Read project AGENTS.md and `.agent/config.toml`; follow [the protocol](../../SPEC.md).

Input: maximum assignment count, default one, or named ready items.

Read each selected item's entire detail and necessary architecture sections. Use only executable,
unclaimed work with satisfied dependencies. Check shared files, interfaces and mutable resources;
plan fewer assignments if they cannot safely overlap. This selection is a planner decision.

Refresh a clean default branch with fetch and fast-forward only, then create the round:

```sh
python3 scripts/round.py init ROUND --base main
```

Substitute the configured default branch. The CLI resolves the full commit and refuses a prior open
round. It also runs `python3 scripts/lane_cleanup.py --preflight` and refuses while an earlier closed
round still has a tab, worktree or branch the sweep would remove (or herdr/gh cannot answer); run
`python3 scripts/lane_cleanup.py --go --sweep` and retry. `--allow-leftovers` is the operator's
escape hatch, never the planner's.

Start each lane's tab in its own worktree: `herdr tab create --cwd <lane worktree> --label
<lane prefix>r<N>-a<M>`; a Claude lane gets its model from
the table and passes its prompt after a second `--` (`python3 scripts/loop_models.py run claude --role increment -- -p <flags> -- "<task>"`). It does not fetch, choose tasks, or detect all ownership/resource conflicts for you.

Write each spec using [the assignment template](../../templates/assignment.md), then:

```sh
python3 scripts/round.py assign ROUND A1 --item TASK-1 --branch task/short-name --spec /path/to/spec.md
```

A lane that starts from a commit later than the round base gets it pinned in the same call:

```sh
python3 scripts/round.py assign ROUND A1 --item TASK-1 --branch task/short-name --spec /path/to/spec.md --lane-base FULL_SHA_OR_REF
```

`--lane-base` must name a commit that is the round base or descends from it; otherwise `assign`
refuses and writes nothing. The packet header then names the lane's base as its one `Base-SHA`, so
the spec need not correct the header, and the ledger keeps both: the round's `base_sha` and the
assignment's `pinned_base_sha` (`status` shows them). A result for that lane must name the pinned
base or a descendant. Without the option the header names the round base, as before.

The generated packet includes identity/base and is bound by one stored SHA-256. Inspect its scope,
resource access and complete acceptance. Provision required ignored artifacts securely. The packet
must work in an isolated checkout without the planner's local files. Deliver the packet unchanged,
with its digest, to an authorized executor or provide it for manual delivery.

Planning stops at packets and the assignment table; execution starts only when authorized. Do not
change a packet after delivery. Cancel and reassign if its scope/base must change.
