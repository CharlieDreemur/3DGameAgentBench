# Multi-round game runner

The runner accepts a folder of games. Each numbered Markdown file supplies one user request. A game and a harness share a workspace across rounds. Every successful round produces a checkpoint that you can play in a browser.

Use a trusted machine or an isolated development environment. Several integrations allow the agent to run commands, change files and use the network without interactive approval. Review inputs and attachments before running an external agent. The local control server has no account system. Keep it on loopback.

## Run the two-round example

Run these commands from the repository root with Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run playwright install chromium
uv run arena-batch scan examples/tasks
uv run arena-batch import examples/tasks --game T001 --harness builtin-python --concurrency 1
```

The built-in probe reads each prompt as plain text and writes a small HTML page containing a digest. It exercises the filesystem, browser checks, checkpoint publication and result export without an API key or model call. Its output is for testing the runner. A completed batch prints a batch ID and a result path.

## Play a checkpoint

```sh
uv run arena-authoring
```

Open [the local runner](http://127.0.0.1:8400) from the same working directory and configuration you used for the CLI. The control server uses port 8400. A separate preview server on port 8401 serves game files.

1. Select an existing task or open **批量导入与构建**, enter `examples/tasks` and click **扫描目录**.
2. For an offline run, keep direct import and **Built-in Python Probe** selected. Start the batch with **开始批量构建**.
3. Open the task, switch to **Harness 构建与试玩**, expand the build and load a checkpoint. You can open the preview in a separate tab.
4. Choose **导出整套任务包** to save the inputs, logs and checkpoints together. The Web UI can also import a package as a separate task.

The editor can save and duplicate a list of round prompts. A build uses the revision on which it was started. Rebuilding from a checkpoint replaces the later checkpoints in that build. Export a copy first if you need to keep them.

## Prepare inputs

```text
tasks/
  demo/
    round1_prompt.md
    round2_prompt.md
    assets/
    seed/
```

* Use 1–12 consecutive rounds beginning with 1. The scanner also accepts `c1_model_input.md` and `prompts/round-01.md` naming conventions. Use one convention per game.
* Markdown is UTF-8. Other Markdown files in the game root or its `prompts/` directory supply shared context for round one.
* Files under `seed/` initialize the workspace root. Additional payloads such as `assets/` retain their relative paths. Use ordinary files. Keep evaluation data, private files, credentials and unrelated notes outside the entire input tree.
* The game entry point is `index.html`. Each workspace includes Three.js r185 under `vendor/three/`. Reference local assets by relative URL. The preview blocks external dependencies.
* Direct import preserves the round requests and adds the runner's workspace instructions. The optional `--parser` selects an adapter to classify round types. An external parser can make additional billed requests.

## Use an external harness

Install and authenticate the selected provider's CLI or desktop application before starting the runner. The adapter list reports what is available on this machine. Discovery can launch version and model-list commands and contact provider services. Refresh after installing or reconfiguring a provider.

```sh
uv run arena-batch adapters --refresh
uv run arena-batch adapters --json
```

Choose an eligible adapter ID from the listing. The following example runs Gemini CLI and can incur provider charges.

```sh
uv run arena-batch import examples/tasks --game T001 --harness geminicli+default --concurrency 1 --through-round 2
```

Repeat `--game` to select more games. Omit it to run the collection. Pass up to ten space-separated adapter IDs after `--harness` to compare builds. Concurrency limits simultaneous targets and defaults to eight. Rounds for a single target run in order. The runner tracks the conversation when the adapter supports persistent sessions.

| Adapter family | Configuration |
| --- | --- |
| Gemini CLI, Qwen Code, Qoder CLI, OpenCode, Kimi, Grok, Antigravity | Install the corresponding CLI and configure it for the account running the service. Verify the selected model is available. |
| Codex | Install Codex, authenticate locally and provide Node.js with `npx` for the pinned ACP bridge. |
| Cursor | The local adapter uses `cursor-agent`. The separate cloud adapter needs `CURSOR_API_KEY` and access to the intended remote repository. |
| DeepSeek Harness | Install `dsh` and configure the headless profile. Set `ARENA_DSH_NO_SPAWN=1` to require an existing service. |
| MiniMax | Standard adapters use `mcode`. For the `-cn`, `-apikey` and `-acp-pool` profiles, point `MINIMAX_DATA_DIR` at your configured profile if needed. The `-session` wrapper supports `MCODE_BIN` and a local `MCODE_DATA_TEMPLATE` for per-workspace settings. |
| ZCode | Configure ZCode Desktop and its provider. Override the CLI location with `ARENA_ZCODE_CLI` and provider selection with `ARENA_ZCODE_PROVIDER`. |
| MiMo | Run MiMo Desktop, sign in and prepare an empty conversation for each simultaneous target. Allow spare conversations for rebuilds. |

Keep credentials in provider-managed settings or local environment variables. Some adapters use an operator-provided local profile, and the sandbox may contain session data. Inspect logs and packages before sharing them.

## Monitor and recover

Use the batch ID printed at start. Keep the same working directory, input path and settings when opening another terminal.

```sh
uv run arena-batch status "$BATCH_ID" --json
uv run arena-batch cancel "$BATCH_ID"
```

A new import normally starts at round one. To resume an interrupted run, keep the original source folder, database, workspace and adapter ID, and set `ARENA_AUTHORING_RESUME_EXISTING=1` for the import. The runner checks contiguous saved checkpoints. MiMo enables this behavior by default. The batch can resume from a checkpoint even if a provider must reconstruct its session.

| Setting | Default | Purpose |
| --- | --- | --- |
| `ARENA_DATA_DIR` | `./data` | SQLite state in `arena.db` |
| `ARENA_SANDBOX_DIR` | `./sandbox` | Frozen inputs, workspaces, attempts and task packages |
| `ARENA_AUTHORING_RESULTS_DIR` | `./OUTPUT_DATA` | CLI result exports |
| `ARENA_SERVER_PORT`, `ARENA_PREVIEW_PORT` | `8400`, `8401` | Distinct ports for controls and previews |
| `ARENA_AUTHORING_ATTEMPT_WALL_TIMEOUT_SECONDS` | `14400` | Attempt timeout in seconds |
| `ARENA_AUTHORING_ATTEMPT_WALL_TIMEOUT_FILE` | unset | Optional local file containing a timeout from 1 to 86400 seconds, read at attempt boundaries |
| `ARENA_AUTHORING_ATTEMPT_RETRY_COUNT` | `-1` | Unlimited transient transport retries. Use 0–10 for a finite budget. Provider capacity waits have their own schedules. |
| `ARENA_AUTHORING_BATCH_START_STAGGER_SECONDS` | `10` | Minimum interval between new target starts |

## Locate artifacts

CLI output appears under `OUTPUT_DATA/<game>/<adapter>/<batch-id>/`. Check `run.json` for status, errors and completed rounds. `checkpoints/cp1/`, `checkpoints/cp2/` and so on hold each playable snapshot. `final/` holds the latest ready checkpoint, including on partially completed runs. `logs/` and `token-usage.json` contain per-attempt records and available usage totals.

The runner also attempts to package finished builds under `sandbox/authoring-task-packages/<package-id>/` with a matching ZIP beside the folder. The package includes `package.json`, `task.json`, `rounds.json`, `manifest.json` and a `builds/` tree. Use these packages to transfer runs between local runner instances. Check each build's status before using it for evaluation.

## Test

```sh
uv run pytest -q authoring_module/tests/test_authoring_batch_scan_layouts.py authoring_module/tests/test_authoring_batch_cli.py
uv run pytest -q authoring_module/tests/test_runner_browser.py
uv run pytest -q authoring_module/tests
```

The browser test runs both servers on temporary loopback ports and limits discovery and execution to the built-in probe. The full suite requires Playwright Chromium. Platform-specific shim tests run on Windows.
