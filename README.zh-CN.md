<h1 align="center">3DGameAgentBench</h1>
<p align="center"><strong>在不断变化的游戏需求下评估编程智能体</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.41291"><img src="docs/assets/paper.svg" alt="Paper on arXiv"></a>
  <a href="https://3dgameagentbench.github.io/"><img src="docs/assets/project.svg" alt="Project website"></a>
  <a href="https://3dgameagentbench.github.io/#leaderboard"><img src="docs/assets/leaderboard.svg" alt="Leaderboard"></a>
  <a href="https://suyoumo.github.io/3DGameAgentBench_Guess_Arena_latest_publish/#/"><img src="docs/assets/arena.svg" alt="Play in Arena"></a>
</p>
<p align="center"><a href="README.md">English</a> · <a href="#基准规模">基准规模</a> · <a href="#实验结果">实验结果</a> · <a href="#从零跑通">快速开始</a> · <a href="https://arxiv.org/bibtex/2612.41291">BibTeX</a></p>

**当用户在多轮对话中不断新增、修改或撤销需求，编程智能体能否在持续开发同一款游戏时满足所有仍然有效的需求？**

[![65 款游戏的九类题材分布与 25 组智能体配置的总榜](docs/assets/overview.png)](https://3dgameagentbench.github.io/#leaderboard)

在通过全部末轮测试的 53 个交付版本中，**25 个**仍有早期需求未通过测试。[查看实验结果](#实验结果)或[在本地跑通两轮示例](#从零跑通)。

## 基准规模

智能体在同一个游戏工程中连续开发 **5–11 轮**，每轮结束后，跑题器保存一个可玩的版本。基准覆盖 **65 款 3D 网页游戏**，共 **529 次用户请求**和 **1,071 项测试**。

![Expedition Survival 从森林到神庙的五个版本。食物始终需要跨关保留，第五轮起隐藏距离。](docs/assets/expedition.png)

在《Expedition Survival》中，玩家进入下一关时需要保留食物。第五轮，用户要求隐藏到目的地的距离。此时，评测既要检查距离是否已经隐藏，也要确认**食物仍然能带到下一关**。

| 交付版本上检查的要求 | 游戏 | 功能模块 | 检查项 |
| --- | ---: | ---: | ---: |
| 末轮要求 | 65 | 199 | 580 |
| 交付时仍有效的早轮要求 | 61 | 244 | 491 |
| 合计 | 65 | 443 | 1,071 |

<details>
<summary><strong>浏览器如何验证游戏行为？</strong></summary>

![评测流程涵盖逐轮需求、可玩版本、浏览器操作、证据和测试判定](docs/assets/evaluation.png)

评测器在 Chromium 中运行游戏，模拟玩家操作，记录游戏状态与画面。例如，一扇门需要五份食物才能打开，而玩家只有三份。除了检查提示信息，还要实际操控角色向前走，确认玩家无法穿过这扇门。

排行榜只使用交付版本的得分。我们在早期版本上回放选定的测试，定位失败首次出现的时间，检查修改在后续轮次能否保持。要确认发生了功能回退，还需要证据表明这项功能此前在同样的规则下正常工作。

</details>

## 实验结果

**同一批交付版本，加入早期需求后，前两名互换了位置。** GPT-6.2-Astra 在末轮测试中领先，加入仍然有效的早期需求后，GPT-6.3-Astra 的总体得分最高。

下表按总体模块得分（Module Score，%）列出 25 组配置中的前五名。各列独立拟合，粗体表示该列最高分。

| 模型 | 运行工具 | 总体 | 早期需求 | 末轮需求 |
| --- | --- | ---: | ---: | ---: |
| GPT-6.3-Astra | Codex | **68.27** | **80.11** | 53.28 |
| GPT-6.2-Astra | Codex | 67.75 | 77.45 | **55.13** |
| GPT-6.2-Sol | Codex | 64.36 | 77.24 | 48.46 |
| Gemini-4-Neon | Antigravity | 59.08 | 77.87 | 38.19 |
| GPT-6-Astra | Codex | 58.06 | 72.43 | 40.52 |

[完整排行榜](https://3dgameagentbench.github.io/#leaderboard) · [25 组配置与七项指标（CSV）](docs/leaderboard.csv) · [论文表 4](https://arxiv.org/pdf/2612.41291)

- **早期需求。** 1,525 个交付版本同时接受两套测试，其中 53 个通过了所有末轮测试。在这 53 个版本中，25 个至少有一项早期测试失败，16 个通过了全部早期测试，另有 12 个没有确认失败，但部分结果无法判定。
- **需求变更。** 在单独回放的 19 次规则变更中，76 条运行轨迹有 72 条在变更当轮满足新规则。这 72 条轨迹在之后的每次检查中均满足该规则，直至交付。
- **玩家偏好。** 在参与 2,301 次盲测比较的 11 组配置中，总体模块得分与玩家 Elo 排名的 Spearman 相关系数为 **0.891**。

<details>
<summary><strong>末轮测试容易漏掉哪些早期需求？</strong></summary>

![按末轮测试结果分组的早期测试表现，以及不同子系统的失败数量](docs/assets/earlier-tests.png)

受影响最多的是核心玩法。在通过全部末轮测试但至少有一项早期测试失败的 25 个版本中，16 个涉及核心玩法。一个版本可能在多个子系统中出现问题。

</details>

## 从零跑通

[跑题器手册](authoring_module/README.md) · [评分命令](scripts/README.md) · [评分 API](app/README.md)

本仓库提供完整的跑题和评分运行代码，以及用于验证流程的合成示例。运行正式评估时，需要另行准备题库、评分包和模型交付产物。以下 `T001` 是示例编号。

[两轮示例](examples/tasks/T001/)要求玩家按空格让立方体旋转并加一分。第二轮要求改变颜色、增加重置按钮。此时，除了验证按钮能否清零，还可以回到上一轮的问题，检查空格键是否仍能加分。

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
