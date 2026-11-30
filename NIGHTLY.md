# Nightly queue

Agents take the first task that is `todo` or `running`, one attempt per session, top to bottom.
You (the human) write specs and reorder tasks; agents only change `status:` and append to `Attempts`.
After 3 failed attempts a task becomes `blocked`. Agents skip a blocked task only to reach a
task marked `independent: yes`.

Fields: `status: todo | running | done | blocked` · `independent: yes | no` (default no) ·
`max_runtime:` per computation, e.g. `30m`, `12h` (default 1h).

<!-- Copy this block for each task. Keep the spec tight enough that a careful colleague
     could do it without asking you anything. -->

## T1: <short title>
status: todo
independent: no
max_runtime: 1h

**Question:** what this step should answer, in one sentence.
**Inputs:** paths under `data/raw/` (read-only), earlier results, model names (pre-downloaded).
**Do:** the concrete steps / fixed choices.
**Must not:** choices the agent may not change (sample sizes, metrics, models, ...).
**Done when:** the artefact + the check that it is right.
**Report:** the one table/figure you want to look at in the morning.

### Attempts
