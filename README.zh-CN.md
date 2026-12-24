# 3DGameAgentBench

[English](README.md) · [项目主页](https://3dgameagentbench.github.io/) · [排行榜](https://3dgameagentbench.github.io/#leaderboard) · [跑题器手册](authoring_module/README.md) · [评分命令](scripts/README.md) · [评分 API](app/README.md)

当用户持续提出新需求，编程智能体能否改好游戏，同时保住原有功能？在 3DGameAgentBench 中，智能体沿用同一份游戏工程逐轮开发。跑题器保存每次交付的检查点，评分器在 Chromium 中运行指定版本，依据给定的评分包检查实际行为。

[两轮示例](examples/tasks/T001/)要求玩家按空格让立方体旋转并加一分。第二轮要求改变颜色、增加重置按钮。此时，除了验证按钮能否清零，还可以回到上一轮的问题，检查空格键是否仍能加分。

## 基准规模

论文评测了 25 组模型与运行工具组合。每组完成 65 款游戏，共 529 轮请求，每款游戏 5–11 轮。下表按一组模型的全部交付版本统计。

| 交付版本上检查的要求 | 游戏 | 功能模块 | 检查项 |
| --- | ---: | ---: | ---: |
| 末轮要求 | 65 | 199 | 580 |
| 交付时仍有效的早轮要求 | 61 | 244 | 491 |
| 合计 | 65 | 443 | 1,071 |

早轮要求在交付时失败，可能是最初就没实现，也可能是后续修改导致功能丢失。判断回归需要确认要求仍然适用，并在可比条件下复测早期版本。

本仓库提供完整的跑题和评分运行代码，以及用于验证流程的合成示例。运行正式评估时，需要另行准备题库、评分包和模型交付产物。以下 `T001` 是示例编号。

## 从零跑通

使用 Python 3.12 或更新版本和 [uv](https://docs.astral.sh/uv/)。以下命令适用于 Bash 或 Zsh。

```sh
git clone https://github.com/suyoumo/3DGameAgentBench.git
cd 3DGameAgentBench
uv sync --frozen
uv run playwright install chromium
```

### 1. 本地执行两轮

```sh
uv run arena-batch scan examples/tasks
uv run arena-batch import examples/tasks --game T001 --harness builtin-python --concurrency 1
```

内置探针会为每轮请求写入一个摘要网页，用于验证执行、快照和导出。无需登录模型账号。看到 `rounds 2/2` 后，在输出的 `Result:` 目录下查看 `run.json` 和 `checkpoints/cp1/`、`checkpoints/cp2/`。要获得实际游戏，请在第 3 步选择编程智能体。

运行 `uv run arena-authoring` 可打开 [网页控制台](http://127.0.0.1:8400)，预览服务使用 8401 端口。更多操作见[跑题器手册](authoring_module/README.md)。

### 2. 校验跑题与评分的衔接

在只有上述示例批次的情况下，使用[配套评分包](examples/evaluation/T001/)检查末轮产物。

```sh
uv run python scripts/launch_eval_from_pack.py \
  --runs-dir OUTPUT_DATA --pack-dir examples/evaluation \
  --tasks T001 --output-dir results/demo --prepare-only

shard=$(head -n 1 results/demo/shard_list.txt)
uv run python scripts/run_folder_trajectory.py \
  "$shard/prepared/trajectory.json" --preflight-only
```

单次示例会在 `results/demo/launch_plan.json` 中出现一份提交和一个末轮切片，切片里的游戏目录以 `cp02` 结尾。以上命令只做离线准备和校验，不调用裁判。此入口选用末轮要求，若要在交付版本上核查早轮要求，还要加载相应的早轮评分集。

### 3. 使用真实模型

外部适配器可能执行命令、改写文件并产生费用。建议在隔离环境中运行，并将密钥和评分资料放在模型输入目录之外。裁判服务可能接收题面、源码和截图。

安装并登录所选供应商的 CLI，查看本机可用适配器。以下使用 Gemini CLI 举例。

```sh
uv run arena-batch adapters --refresh
uv run arena-batch import examples/tasks --game T001 --harness geminicli+default --concurrency 1
```

将 `RUN_DIR` 设为本次 `Result:` 输出的准确目录，避免混用不同模型或批次。确认 `run.json` 的状态是 `completed` 且轮次完整。中断的运行也可能存在 `final/` 目录。

```sh
uv run python scripts/launch_eval_from_pack.py \
  --runs-dir "$RUN_DIR" --pack-dir examples/evaluation \
  --tasks T001 --output-dir results/agent --prepare-only
```

核对计划中的提交、轮次与裁判后，移除 `--prepare-only` 开始评分。默认裁判使用已认证的 Codex CLI。HTTP 裁判配置见 [环境变量示例](.env.example) 和启动器 `--help`。使用本地环境变量或 `--env-file` 注入凭据。

完成后查看 `summary.json` 和 `summary.md`。保持输入、配置和输出目录不变可续跑。更换模型、评分包或裁判时请使用独立的输出目录。批量评估可使用 `--tasks all`。

## 结果与测试

- [按清单评估、复算、重判](scripts/README.md)介绍如何使用冻结清单和已保存的证据。[评分 API](app/README.md) 支持查询进度、证据和判决。独立 API 与跑题器默认使用相同端口，同时运行时需要分别设置端口和数据目录。
- 场景评分中，只有全部必要用例通过，父项才通过。任一必要用例失败，父项就失败。证据不足时保留 `UNKNOWN`。论文的 Module Score 需要跨配置拟合每项的通过概率，再对模块内的概率乘积求平均。单次通过率和可选的 IRT-DW2 报告各有不同的统计口径。
- 使用 `uv run python -m pytest -q` 运行本地测试。测试使用合成数据、模拟模型响应和 Chromium。

项目代码遵循 [Apache 2.0](LICENSE)。随附的 Three.js 文件保留 [MIT 许可证](authoring_module/arena_authoring/vendor/three/LICENSE)。
