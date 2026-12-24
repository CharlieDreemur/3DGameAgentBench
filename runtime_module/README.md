# Arena shared runtime

This package provides the process, browser and protocol helpers used by the benchmark tools. The repository's `uv sync` installs it as an editable dependency. It has no server or CLI of its own.

| Module | Responsibility |
| --- | --- |
| `arena_runtime.harness_invocation` | Resolve a binary, arguments, prompt transport, working directory and allowlisted environment without shell interpolation |
| `arena_runtime.owned_process` | Start, supervise and stop subprocesses owned by a run |
| `arena_runtime.acp` | Discover models and manage Agent Client Protocol sessions |
| `arena_runtime.browser` | Select Chromium launch options for the host platform |

See the [multi-round runner](../authoring_module/README.md) for the CLI, Web UI, local setup and offline example.
