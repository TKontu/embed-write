# Task spec

- Item and complete detail: <canonical references>
- Architecture sections / approved decisions: <references>
- Objective: <one observable outcome>
- In scope / non-goals: <boundaries>
- Premises: <1–3 beliefs the objective rests on, each with the command or file:line that checks it>
- Expected files and editable records: <ownership; name shared seams>
- Resources / artifacts: <permitted services, exclusive ownership, provisioned data or none>
- Queue and chain (D-102): <per heavy job: its `gq` claim and honest estimate, submitted with `gq run` as soon as
  its inputs exist, the queue deciding the order; the trigger a lane-side script waits for before it queues (a
  file, or a record, merge or audit on origin/main where the row demands one); the job that follows this one and
  who submits it; otherwise N/A>
- Model unload: <for a lane that loads a llama-swap model: the model, and the step that unloads it when the
  run ends, fails or stops (command in AGENTS.md, "Local compute"; D-089, D-196: no lease of its own); otherwise N/A>
- Acceptance: <observable behavior and expected results>
- Connections / scale: <production caller of each new public symbol, producer/consumer of each data
  shape (or "unwired by design" plus the item that wires it); bounds on memory, batch sizes and
  transaction size for loops over full datasets; or N/A>
- Publication authority and PR evidence: <scope, required reports and residuals>

List only applicable gates (local, integration, live or final combined state). An unavailable required
gate remains pending; name its recovery owner and next action in the existing result/PR evidence.

| Gate | Command / environment | Owner | Required evidence |
| --- | --- | --- | --- |
| <applicable gate> | <exact invocation and safe environment> | <executor or coordinator> | <revision, results including skips, and durable reference> |

The round CLI adds identity, base and branch to the final packet. The packet must be sufficient in
an isolated checkout without access to planner-local records. No target changes or self-merging.
