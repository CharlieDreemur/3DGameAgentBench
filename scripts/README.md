# Running and scoring submissions

Run from the repository root after the [quick start](../README.md#quick-start). Activate the environment with `source .venv/bin/activate` or replace `python` with `uv run python`. The examples use the model name `demo` and task ID `T901`. Supply your own evaluation data. Both evaluation paths accept games at `runs/demo/T901/checkpoints/cp1/game/index.html`, with later rounds in `cp2`, `cp3` and so on. Keep each game's assets inside its game directory.

## Evaluate a final checkpoint from a pack

Use an existing evaluator pack containing `T901/T901.json`, the prompt and criteria files referenced by each round, and the supplied parent criteria and atoms. A pack can group task directories under a directory containing `package.json`. The launcher also accepts a single game directory or a packaged submission.

```sh
python scripts/launch_eval_from_pack.py --runs-dir runs --pack-dir pack \
  --tasks T901 --output-dir results/pack --prepare-only
```

Inspect `results/pack/launch_plan.json` and `results/pack/shard_list.txt`. Each shard evaluates one parent criterion. To validate its game and frozen specification locally, run the following command with the path from the first line of the list.

```sh
shard=$(head -n 1 results/pack/shard_list.txt)
python scripts/run_folder_trajectory.py "$shard/prepared/trajectory.json" --preflight-only
```

Remove `--prepare-only` to start evaluation. The launcher starts a local Arena server by default. Use `--api` to connect to an existing trusted server. Set `ARENA_API_TOKEN` if the server requires it. The default judge uses the Codex CLI. See `--help` for provider presets and harness overrides. Reuse the same inputs and output directory to resume. For multiple tasks use `--task-file` with one ID per line or `--tasks all`.

## Evaluate a model from a frozen manifest

This path consumes a JSON array of item records. Each record identifies a check by `task_id` and `atom_id` and includes `parent_id`, `bucket`, `evidence_kinds`, `has_visual` and the supplied `atom` with its `when`, `do`, `check` and `expect` fields. Keep the supplied `atom.prompt_context` for checks that depend on the task prompt. Unresolved context yields `UNKNOWN`. Retain `bench_tier`, baseline `verdicts` and `sources` for comparisons.

For native runner exports, pass `--runs-dir OUTPUT_DATA` and use the exact `adapter_id` from `run.json` as `--model`. Keep one completed batch per task and adapter under this root. The evaluator checks the recorded rounds and selects the last checkpoint. It rejects incomplete or ambiguous batches. If the adapter has multiple batches, copy the selected batch directories into a fresh root, preserving `<task>/<adapter>/<batch-id>/`. For snapshots without receipts keep separate model directories. The fallback selects the highest available checkpoint and cannot establish whether that is the intended delivery.

Configure `JUDGE_BASE_URL`, `JUDGE_MODEL` and `JUDGE_API_KEY` in the environment. The dry run checks that these variables are set and reports checkpoint coverage without starting Chromium or contacting the judge.

```sh
python scripts/eval_new_model_hardbench.py --model demo --manifest manifest.json \
  --runs-dir runs --out-dir results/demo --dry-run-preflight
```

Remove `--dry-run-preflight` to run the cascade. The first stage captures browser evidence. The second uses source and runtime evidence for unresolved checks. The third applies visual and state checks where needed. The evaluator can send game source, prompts and screenshots to the configured judge. Review the output under `results/demo/final_scores/` and keep raw logs private.

## Rescore saved results offline

```sh
python scripts/score_new_model_hardbench.py --manifest manifest.json --model demo \
  --stage1-dir results/demo/stage1_route_a_v5 \
  --stage2-dir results/demo/stage2_hybrid_v2 \
  --stage3-visual-dir results/demo/stage3_visual_hybrid \
  --stage3-state-dir results/demo/stage3_state_geom \
  --out-dir results/demo/final_scores
```

If the manifest includes `frozen_irt_beta` and `frozen_scheme_weight`, compute IRT-DW2 from the saved verdicts. The task and atom pairs must match exactly.

```sh
python scripts/hardbench_release/score_model_irt_dw2.py --manifest manifest.json \
  --rows results/demo/final_scores/hardbench_rows_demo.json --model demo
```

For a trajectory report, use `python scripts/hardbench_atom_pass_rate.py REPORT.json`.

## Rejudge saved evidence

Keep the manifest, game files and captured scenarios at their original locations. Build a lock from the completed first stage, then run a judge under a new tag using the judge environment variables above.

```sh
python scripts/hardbench_release/build_entries_lock.py --manifest manifest.json \
  --runs-dir runs --stage1-dir results/demo/stage1_route_a_v5 \
  --models demo --output results/lock.json
python scripts/hardbench_release/rejudge_fixed_evidence_v31.py \
  --lock-file results/lock.json --cmp-root results/rejudge --models demo --judge-tag judge_a
```

To compare two completed judge runs offline, replace `--judge-tag judge_a` with `--compare judge_a judge_b`. Lock files include local paths. Keep them with the run artifacts.

## Run archived task prompts

Supply all runtime assets with each archived task. For games that import Three.js add-ons, include the matching `jsm/` tree under `assets/_shared/three/` alongside `build/`. The example runner bundles only the core library.

A task directory contains consecutive round files such as `round1_prompt.md` and `round2_prompt.md` in the root or in `prompts/`. It can also contain `assets/`. The runner accepts `C1.md` and `c1_model_input.md` naming conventions.

```sh
python scripts/run_archive_tasks.py --task examples/tasks/T001 \
  --harness qodercli+qwen3.8-max-1m --session-mode same \
  --out results/archive --preflight-only
```

Preflight checks local dependencies without invoking a model. Execution requires replacing `--preflight-only` with `--allow-unsafe-local-agent`. This runs the local agent with permission checks disabled. Use trusted prompts in an isolated workspace and keep CLI traces private. Add `--resume` with the same output directory and configuration to continue an interrupted run.
