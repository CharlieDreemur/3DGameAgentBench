# Scoring API

Run the evaluator from the repository root with the local packages installed.

```sh
python -m app.main
```

The control API listens on `127.0.0.1:8400` by default. See [the local OpenAPI page](http://127.0.0.1:8400/docs) for request and response schemas. The separate preview process serves submitted files on port 8401. Use trusted local game files. Scoring may execute JavaScript in a browser and send source excerpts, task text and screenshots to the configured judge.

Use `ARENA_DATA_DIR` for the SQLite database and trajectory reports, and `ARENA_SANDBOX_DIR` for snapshots and evidence. Keep both outside the submitted game directory. Changing either listener to a non-loopback address requires `ARENA_API_TOKEN`. When configured, pass the token in the `Authorization: Bearer …` header for mutating requests.

| Request | Purpose |
| --- | --- |
| `POST /api/folder-eval/scan` | List HTML entries under an existing game directory. |
| `GET /api/folder-eval/evaluator` | Verify the local checkout and return the evaluator fingerprint. |
| `GET /api/folder-eval/judge-api` | Read the configured direct judge identity for fingerprint binding. |
| `POST /api/folder-eval/bound` | Submit existing entries with `scoring_mode="scene_harness"`, criteria, prompt, frozen specification and evaluator fingerprint. |
| `POST /api/folder-eval` | Submit an unbound scene evaluation against supplied criteria. |
| `GET /api/eval/{task_id}` | Read status, scores, evidence metadata and individual verdicts. |
| `GET /api/eval/{task_id}/stream` | Subscribe to scoring events. |
| `POST /api/eval/{task_id}/rejudge` | Repeat judgment on a saved snapshot. This can incur additional model costs. |
| `GET /api/trajectories/{report_id}` | Read checkpoint results and score summaries. |

## Supplied scoring packages

The [trajectory runner](../scripts/run_folder_trajectory.py) loads existing scoring packages. The `rubric_cp_v1` round record exposes its input as `frozen_rubric_input`. The function `app.services.rubric_specification.bind_frozen_pack(candidate, request, criteria)` checks the frozen history, text, weight, evidence contracts, parent tracks and candidate fingerprint. The `frozen_pack` assurance mode records that no new semantic review was performed. Existing reviewed specifications retain their own provenance checks. Runtime scene planning, adapter review, evidence checks, scoring and replay remain available.

The public API has no rubric authoring or game generation endpoints. Only the bridge JavaScript used by scene preview ships with the API. Run the service and scoring scripts from the same checkout. The fingerprint includes the published Python modules, worker scripts and scoring assets. An earlier release fingerprint will differ.

## Route A context

For [Route A](../scripts/run_route_a_cartographer.py) manifests, supply the task reference in each applicable `atom.prompt_context`. Set `atom.requires_prompt_context` to `true` for abbreviated criteria that depend on that text. The evaluator also recognizes nine earlier abbreviated identifiers. Their task text is omitted from this repository. A missing required reference yields `UNKNOWN` with reason `missing_prompt_context`. Re-run affected tasks with their complete scoring package before comparing results. An ordinary self-contained criterion needs no additional context.

The optional concurrency supervisor and standalone batched workers use `results/runtime_limits.json` by default. Set `ARENA_RESULTS_DIR` or pass `--limits-file` to override the location.

Set `atom.exact_frame_match` to `true` when the criterion requires matching decoded pixels. The earlier strict replay identifier retains that check automatically. A pixel discrepancy blocks a passing verdict even if the frames are visually similar.

Run the offline checks with `python -m pytest tests/test_public_app.py`. The test suite uses temporary files, an isolated database and a mock judge.
