<h1 align="center">3DGameAgentBench</h1>
<p align="center"><strong>Evaluating Coding Agents under Changing Game Requirements</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.41291"><img src="docs/assets/paper.svg" alt="Paper on arXiv"></a>
  <a href="https://3dgameagentbench.github.io/"><img src="docs/assets/project.svg" alt="Project website"></a>
  <a href="https://3dgameagentbench.github.io/#leaderboard"><img src="docs/assets/leaderboard.svg" alt="Leaderboard"></a>
  <a href="https://suyoumo.github.io/3DGameAgentBench_Guess_Arena_latest_publish/#/"><img src="docs/assets/arena.svg" alt="Play in Arena"></a>
</p>
<p align="center"><a href="README.zh-CN.md">中文说明</a> · <a href="#benchmark-at-a-glance">Benchmark</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="https://arxiv.org/bibtex/2612.41291">BibTeX</a></p>

**How well can coding agents develop a game over many turns as users add, revise, or withdraw requirements?**

[![The 65 games across nine genres and the overall leaderboard for 25 agent configurations](docs/assets/overview.png)](https://3dgameagentbench.github.io/#leaderboard)

Of the 53 builds that passed every final-turn test, **25 failed at least one earlier test**. [See the results](#results) or [run the two-round example](#quick-start).

## Benchmark at a glance

Each agent works in one game project for **5–11 turns**. The runner saves a playable checkpoint after each request. Across **65 browser-based 3D games**, the benchmark contains **529 requests** and **1,071 tests**.

![Five builds of Expedition Survival, from the forest to the temple. Food carries over throughout, while the distance display disappears on turn five.](docs/assets/expedition.png)

In *Expedition Survival*, the player must carry food between stages. On turn five, the user asks to hide the distance to the destination. The evaluator now checks that the distance is gone **and** the food still carries over.

| Checks applied to the delivered build | Games | Functional modules | Checks |
| --- | ---: | ---: | ---: |
| Final-turn requirements | 65 | 199 | 580 |
| Earlier requirements still in force | 61 | 244 | 491 |
| Combined | 65 | 443 | 1,071 |

<details>
<summary><strong>How the browser tests work</strong></summary>

![From changing requests to playable checkpoints, browser actions, evidence and test outcomes](docs/assets/evaluation.png)

The evaluator runs a build in Chromium, sends player inputs and records the resulting state and frames. For example, a player with three food units should be unable to open a door that requires five. The test checks both the refusal message and whether the player can walk through.

Only the delivered build contributes to the leaderboard. We replay selected checks on earlier builds to see when a failure appeared and whether a requested change persisted. A regression requires evidence that the feature previously worked under the same rule.

</details>

## Results

**The top two swap places on the same delivered games.** GPT-6.2-Astra leads on final-turn tests. Including earlier requirements still in force puts GPT-6.3-Astra first overall.

Top five of 25 configurations by overall Module Score (%). Each column is fitted separately. Bold marks the highest score in each column.

| Model | Harness | Overall | Earlier turns | Final turn |
| --- | --- | ---: | ---: | ---: |
| GPT-6.3-Astra | Codex | **68.27** | **80.11** | 53.28 |
| GPT-6.2-Astra | Codex | 67.75 | 77.45 | **55.13** |
| GPT-6.2-Sol | Codex | 64.36 | 77.24 | 48.46 |
| Gemini-4-Neon | Antigravity | 59.08 | 77.87 | 38.19 |
| GPT-6-Astra | Codex | 58.06 | 72.43 | 40.52 |

[Full leaderboard](https://3dgameagentbench.github.io/#leaderboard) · [All 25 configurations and seven metrics (CSV)](docs/leaderboard.csv) · [Paper, Table 4](https://arxiv.org/pdf/2612.41291)

- **Earlier requirements.** Of 1,525 builds evaluated with both suites, 53 passed every final-turn test. Of those, 25 failed at least one earlier test, 16 passed all earlier tests, and 12 had unresolved checks with no confirmed failure.
- **Revised rules.** In a separate study of 19 changes, 72 of 76 runs met the new rule when it took effect. All 72 continued to meet it at every subsequent check through delivery.
- **Player preferences.** Across 11 configurations in 2,301 blind comparisons, overall Module Score and human Elo had a Spearman correlation of **0.891**.

<details>
<summary><strong>Which earlier requirements did the final-turn tests miss?</strong></summary>

![Earlier test outcomes by final-turn result and counts of earlier failures by subsystem](docs/assets/earlier-tests.png)

Core mechanics accounted for the most affected builds. Among the 25 builds that passed the final-turn suite but failed an earlier test, 16 had a failure in core mechanics. A build can have failures in several subsystems.

</details>

## Quick start

[Runner](authoring_module/README.md) · [Scoring CLI](scripts/README.md) · [Scoring API](app/README.md)

This repository contains the **runner**, **evaluator**, and a synthetic example. Full benchmark inputs, official scoring packs and model submissions are separate data. The identifier `T001` below belongs to the example.

The [two-round example](examples/tasks/T001/) starts with a cube that rotates and scores a point when the player presses Space. The second request changes its color and adds a reset button. The new button should work, and Space should still score a point.

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). Run commands from the checkout root. The shell examples use Bash or Zsh.

```sh
git clone https://github.com/suyoumo/3DGameAgentBench.git
cd 3DGameAgentBench
uv sync --frozen
uv run playwright install chromium
```

### 1. Run two requests locally

```sh
uv run arena-batch scan examples/tasks
uv run arena-batch import examples/tasks --game T001 --harness builtin-python --concurrency 1
```

The built-in probe writes an HTML digest for each request. It tests the runner without a provider account. A successful run prints `rounds 2/2` and the result path. Open the HTML checkpoints to inspect the two snapshots. Use a coding agent for a playable implementation.

```text
OUTPUT_DATA/T001/builtin-python/<batch-id>/
├── run.json              # adapter, status and completed rounds
├── checkpoints/
│   ├── cp1/index.html
│   └── cp2/index.html
├── final/                # most recent ready snapshot
├── logs/
└── token-usage.json
```

To browse checkpoints, run `uv run arena-authoring` and open [the local UI](http://127.0.0.1:8400). Port 8401 serves previews. The [runner guide](authoring_module/README.md) covers the controls, adapter setup, exports, and interrupted runs.

### 2. Check the handoff to the evaluator

After one example run, prepare the supplied [example evaluation pack](examples/evaluation/T001/) and validate the final checkpoint. Both commands run locally without a judge.

```sh
uv run python scripts/launch_eval_from_pack.py \
  --runs-dir OUTPUT_DATA --pack-dir examples/evaluation \
  --tasks T001 --output-dir results/demo --prepare-only

shard=$(head -n 1 results/demo/shard_list.txt)
uv run python scripts/run_folder_trajectory.py \
  "$shard/prepared/trajectory.json" --preflight-only
```

For a single run, `results/demo/launch_plan.json` lists one submission and one final-turn shard. Its game root ends in `cp02`. Preflight verifies the input files and scoring specification. It produces no verdict. The pack launcher selects final-turn criteria. Earlier-turn checks at delivery require a separate matching suite.

### 3. Run a coding agent and score its submission

Use an isolated environment. External adapters can execute commands, modify files and incur provider charges. Judges may receive game source, prompts and screenshots. Keep credentials, evaluation data and unrelated files outside the agent's input tree.

Install and authenticate a supported provider CLI, then choose an available adapter. The sample command uses Gemini CLI.

```sh
uv run arena-batch adapters --refresh
uv run arena-batch import examples/tasks --game T001 --harness geminicli+default --concurrency 1
```

Set `RUN_DIR` to the exact `Result:` directory printed for that build. Verify `status` is `completed` and the expected rounds are present in `run.json`. A partial run can have a `final/` directory. Use a fresh output directory for a different submission, pack or judge.

```sh
uv run python scripts/launch_eval_from_pack.py \
  --runs-dir "$RUN_DIR" --pack-dir examples/evaluation \
  --tasks T001 --output-dir results/agent --prepare-only
```

Check the paths and judge in the launch plan. To score, repeat the command without `--prepare-only`. The default judge uses the authenticated Codex CLI. For a supported HTTP judge, see `--help` and [the configuration template](.env.example). Pass credentials through the environment or a local `--env-file`. Keep that file out of Git.

The launcher starts an isolated scoring service and writes `summary.json` and `summary.md` on completion. Reuse the same command, inputs and output directory to resume. For multiple tasks use `--tasks all` with a matching pack.

## Choose a workflow

| Goal | Entry point |
| --- | --- |
| Run tasks, resume builds, preview checkpoints or export packages | [Runner and adapters](authoring_module/README.md) |
| Evaluate final checkpoints from an existing pack | [Pack launcher](scripts/README.md#evaluate-a-final-checkpoint-from-a-pack) |
| Score a model against a frozen JSON manifest | [Browser, source and specialist checks](scripts/README.md#evaluate-a-model-from-a-frozen-manifest) |
| Reuse recorded evidence or recompute a report | [Rejudge](scripts/README.md#rejudge-saved-evidence) · [Rescore](scripts/README.md#rescore-saved-results-offline) |
| Integrate with a local service | [Scoring API](app/README.md) · [Shared runtime](runtime_module/README.md) |

**Reading results.** A scene criterion passes when all required cases pass. A failed case fails the criterion. Incomplete evidence can leave a case unresolved (`UNKNOWN`). The paper's Module Score averages products of fitted item probabilities across modules, using a joint fit over configurations. A single run's pass rate and the optional frozen IRT-DW2 report measure different quantities.

## Tests and license

```sh
uv run python -m pytest -q
```

The tests use local fixtures, simulated provider responses and Chromium. The runner and the standalone scoring API both default to ports 8400 and 8401. Run them separately or configure distinct ports and data directories.

Project code is licensed under [Apache 2.0](LICENSE). The bundled [Three.js](authoring_module/arena_authoring/vendor/three/) files retain their [MIT license](authoring_module/arena_authoring/vendor/three/LICENSE).
