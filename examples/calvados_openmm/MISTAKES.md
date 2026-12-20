# MISTAKES.md — operational lessons for agents working in this example

## 2026-12-20 — broad `rm` glob deleted historical job.sh records

What happened: while regenerating the design-sweep job.sh files, the agent
ran `rm -f */campaign_*/job.sh` at the example root. The glob's first `*`
matches *any* directory, so it also swept `ctd2_old/` — deleting the four
historical job.sh provenance records (`campaign_ctd2`, `campaign_ctd2_al20`,
`campaign_ctd2_friction_0_01`, `campaign_ctd2_test20`). Two were git-tracked
(restored with `git checkout --`), two were untracked (recovered with `scp`
from the Aurum copy of the repo; SHA1-verified byte-identical).
`ctd2_old/campaign_ctd2_design/` never had a job.sh on either machine
(Aurum listing confirms), so the recovery was complete: 4/4 restored,
nothing else in `ctd2_old/` touched.

Near miss: `a1/` holds the historical A1 pilot (`pilot/`, `pilot_a1/`,
`pilot_a1_50ns/`, `run_pilot_a1.py`). `a1/campaign_a1/` did not exist
before the design sweep staged protein A1, so nothing there was deleted —
but the sweep now shares the `a1/` namespace with the pilot, and the same
glob would have deleted a pilot job.sh had one existed.

Rules taken from this:

1. Never delete with globs that span shared or legacy trees (`ctd2_old/`,
   `a1/`, `qoi/`): enumerate the exact intended paths first (e.g. from
   `config/ensemble.yaml`) and delete only those.
2. Before any bulk `rm`, run the glob with `echo` and diff the expansion
   against the intended target list.
3. `ctd2_old/` is a record, not scratch (see AGENTS.md); any operation on
   `*/campaign_*/` patterns must be assumed to hit it.
