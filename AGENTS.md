# Semantic Text Workbench agent contract

Canonical guide for every development agent. Vendor files (`CLAUDE.md`) point here and must not
duplicate it.

## Authority and context

- `docs/architecture.md` is the authoritative target. `docs/todo.md` is the sole plan/status
  registry; the subsystem file it links (`docs/todo-NN-*.md`) holds the task detail and its check.
  A handoff, prompt or summary never substitutes for those sources.
- Progressive disclosure: read the assigned row and its subsystem section, then the architecture
  sections the assignment names. Read the whole architecture only for a cross-cutting change or an
  unresolved conflict.
- Observed state first: probe the repository, PRs and running lanes before acting. Handoffs and
  memory are dated records, not facts.
- Task markers: `[A]` agent-executable with a mechanical check; `[H]` needs the expert's judgment;
  `[A→H]` the agent prepares, the expert decides. Never decide an `[H]` item or act as a judge in a
  gate. Product code for a gated capability stays behind its flag until the gate reads `passed`.

## Development loop

The Reconcile-loop protocol runs this project (`SPEC.md`, `.agent/commands/`, `.agent/config.toml`).

The planner owns selection, dependencies, assignment, shared resources and reconciliation. Executors
own only assigned code/records and work in isolated checkouts at the pinned base. Preserve unrelated
work; never force-push. Return target/scope conflicts to planning; make routine authorized choices.

For behavior changes show the intended failing test, implement the smallest fix and run targeted
checks. Run the configured gate once before the PR. A skipped check is not a pass. Review relevant
callers, data boundaries and scale.

- **Procedures:** use the `tdd`, `debug` and `verify` skills; run `/lint-fix` once the stack has a
  linter. Run the packet's premise checks before any code.
- **Done means seen:** a behaviour row is done only with `seen: <run id or artifact path>`. Merged
  but never exercised (flag off, gate not run) stays partial and names the run that will show it.
  A gate is `passed` only with its `experiments/results/G-XX.md` from an actual run.
- **Connections:** a new public symbol names its production caller, or is "unwired by design"
  with the row that wires it.
- **Scale:** loops over the corpus or its embeddings bound memory (stream, never hold the corpus),
  batch sizes and transaction size (LMDB/SQLite commits), or record the untested bound as a
  residual.
- **Private data is absent from fresh checkouts:** the corpus, annotations, models and `.env` are
  gitignored. A packet names where each comes from; a check skipped for lack of them is reported
  as skipped. Green CI does not mean the local-model path was exercised.
- **Who judged what:** say "expert" only for the expert's own judgment; anything a model produced
  is "LLM-built". Quote a figure only with its basis: population, metric, reference and who built
  it.
- **Flags have a lifecycle:** each flag names the gate that removes it; a shortcut is recorded as
  debt with its follow-up row.

Before publication inspect the diff for defects, secrets and private material. Corpus documents,
expert annotations and the edit log are private: they stay gitignored and are never quoted in PRs,
commits or handoffs. PRs record assignment identity, head, actual verification and residuals. The
designated reviewer checks the current head and merge authority; executors do not self-merge.

After integration, verify combined state, reconcile observed outcomes into `docs/todo.md` and the
subsystem file, and write a bounded `HANDOFF.md` (`templates/handoff.md`). Start the next round with
fresh context only after reconciliation closes the previous one. No conversation is project memory.

Architecture changes need a recorded decision in `docs/decisions.md`; never smuggle a design change
through implementation.

## Operator review pages (D-079, D-080)

Every new page the operator is asked to read or mark, and every older one still to be marked, shows
the paper itself: the running text in reading order, the item highlighted in place, and its question
and decision in a comment bubble in the side margin beside the highlight. Do not build card or list
layouts, or extracts cut away from the text, unless the operator asks for one.

Build it from the operator's shared template, never from a layout of our own (D-080):
`/work/reviewserver/templates/doc-review/`. Read its `README.md` first and keep its design rules;
generate only its JSON. A caveat goes in `subtitle` or `meta`, not in lines above the text.
A packet for such a page names D-079 and D-080, and its acceptance includes a look at the page in a
real browser. The loop manager opens and judges the page before the operator is asked.

## Local compute: lease with `gq` (D-069)

Every heavy local job takes a gpuqueue lease first: GPU/CUDA work, LLM runs through llama-swap
(the local gateway on 9292), embedding/rerank batches (TEI, Infinity), MinerU parsing, and large
CPU/RAM jobs. Wrap the command: `/work/gpuqueue/bin/gq run -c <claim> -e <estimate> -n "<row/lane>"
-- <cmd>`. Check `gq status` before assuming a GPU, model or service is free; `gq claims` lists
claims (`llm=<model>`, `mineru`, `tei`, `gpu.a2000#N:6GB`, `cpu:8`). Give an honest estimate and
revise it (`gq revise <id> --remaining 20m`). When queued, wait or report blocked; never bypass the
queue or swap llama-swap models outside a lease. If the broker cannot be reached, proceed and say so
in the result. A lane's assignment names the claim and estimate; its result records the lease id.
A job under a `cpu:N` lease caps its math threads at N in the command itself
(`OPENBLAS_NUM_THREADS=N OMP_NUM_THREADS=N MKL_NUM_THREADS=N`), and its run note records the cap
(D-081): numpy otherwise starts one thread per core of the box, which takes more than the lease and
runs slower on a loaded machine.

**Keep the queue stocked (D-102).** While runnable frozen work exists, at least one job of this project is
queued or running for each of c0, the second 3090 and the CPU. Submit a job as soon as its inputs exist and
let `gq` decide the order; chain dependent steps with a lane-side script that waits for its input (a review,
merge or audit counts as input where the row demands it) and then queues itself. Freeze and review two or
three runs ahead. An empty queue is reported in the news as an issue.

**Right-size GPU claims to A2000 for `< 10 GB` jobs (D-209).** Claim `gpu.a2000:6GB` (or `gpu.a2000:1` for `6–10 GB`) for all `< 10 GB` live/pilot/bench/service/inference GPU jobs (`analysis.live_*`, `service.live_analysis_server`, E2E runs) so they do not evict loaded 3090 LLM models. Reserve `gpu.3090:1` strictly for `> 10 GB` training or explicit 3090 latency benchmarks (note why in one line).

**Claim the model, not the card (D-196).** Claim a plain model name, `llm=gemma-26b`, never
`llm=c2.gemma-26b`, and send every request to the id the lease gives in `$GQ_MODEL` (several models:
`$GQ_MODELS`, comma-separated in claim order); never hard-code a card-prefixed id. gq and llama-swap pick
the card when the model loads, share it with other leases of the same model and evict only unbooked
models, so a lane never swaps or replaces models by hand. Name a card only when the work must stay on it,
and say why in the assignment.

**Unloading (D-089, amended by D-196).** A lane that loads a llama-swap model unloads it when its run
ends, also when the run fails or stops, so an idle model does not look like a reserved card to other
projects. Between stages that follow each other at once it may stay. Never take a lease just to unload:
it holds a card for nothing. Unload as the last step inside the run's own lease; two leases can share
one model, so `scripts/llm_unload.py` unloads only when no other lease, granted or queued, names it:

```sh
/work/gpuqueue/bin/gq run -c llm=<model> -e <estimate> -n "embed-write <row/lane>" -- bash -c '
  <run command using "$GQ_MODEL">; rc=$?
  python3 scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'
```

If the run ended without that step (killed, stopped), run `python3 scripts/llm_unload.py <model>` with
no lease; it leaves the model loaded while any lease names it. A few seconds later `gq status` no
longer lists the model. The result records the printed outcome; an unload that fails is reported there
and does not make the run itself failed or blocked.
Guide: `/work/gpuqueue/README.md`.

## Unattended rounds

`scripts/round_supervisor.py` runs one fresh Claude session per round inside Herdr; see
`.agent/supervisor.md`. A supervised orchestrator ends its round with
`python3 scripts/round_supervisor.py complete --outcome continue`, which refuses until
`HANDOFF.md` is fresh and valid. `/loop-manager` starts a session that watches the loop.

The analysis layer comes first (D-050, D-056): a round never ends with no analysis lane running
unless the analysis is truly blocked, and then the round's news says why. An editor lane runs
beside it, never instead of it.
