# AgentVLN 仿真实验清单

首轮只回答三个问题。当前 VLM 能否通过原生工具完成一条闭环指令？失败主要发生在选路、执行还是停止？在同一批任务上，保留历史图、使用摘要或提供像素导航，各自带来多少收益、多少调用成本？

**第一批只跑环境检查、smoke 和 B0。** 共 1 条短流程和 10 条完整任务。先看 B0 的调用分布，再挑一个对照。单卡机器一次启动一组。本表使用静态 R2R-CE，暂缓 Go2 和 SCAN-Planner。

**动态等待另走 [Event Monitor 的 W0–W4 实验清单](event-monitor.md)**。W0 不依赖 MP3D 或 RAC 数据。W1 检查 RAC 接口，W2 先用周期复查筛查 12 条候选 episode，W3 用相同的等待录像比对触发时刻，W4 再做配对闭环。两条实验线共用 Agent 决策循环，成绩分开统计。

## 0. 准备实验机

首次获取仓库，或将源码包解压后直接进入根目录。根目录同时包含 `experiments.py`、`pyproject.toml` 和内层 `agentvln/`。

```bash
git clone --branch main https://github.com/JingrongZheng/agentvln.git
cd agentvln
```

建议复用已能渲染 MP3D 的 Python 3.10+ 环境，目标版本为 [Habitat-Sim 0.3.3](https://github.com/facebookresearch/habitat-sim/tree/v0.3.3)。无显示器的计算节点需要可用的无头渲染环境。安装本包不会自动安装 Habitat-Sim。只跑 Habitat 时无需 Node.js。SkyDive 离线 demo 和全部单元测试需要 Node.js 22+。

```bash
python -m pip install -e .
python -m unittest tests.test_benchmark tests.test_experiments -v
python experiments.py plan
python -c 'import habitat_sim; print(habitat_sim.__file__)'
```

准备 [R2R-CE val-unseen](https://github.com/jacobkrantz/VLN-CE) 的 episode 文件和授权 MP3D 场景。若之前跑 LightNav 已备齐数据，可直接指向同一份文件。路径变量在每个新终端或作业脚本中重新设置。

```bash
export EPISODES=/path/to/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz
export SCENES=/path/to/scene_datasets/mp3d
```

- `EPISODES` 指向含 `episodes` 的 JSON 或 JSON.GZ，检查每条的 `scene_id`、`episode_id`、`instruction.instruction_text`、起始位姿和目标。不要选 `*_gt.json.gz`。
- `SCENES` 的下一层是场景文件夹。第一条任务对应 `$SCENES/2azQ1b91cZZ/2azQ1b91cZZ.glb`，还要有兼容的 NavMesh。记录实际使用的场景、NavMesh 版本和是否重烘焙。
- 代码包只含任务索引。测试脚本使用合成数据验证逻辑，不能据此确认实验机能渲染场景。

## 1. 首批运行顺序

| 编号 | 命令 | 工作量 | 通过条件和排错 |
|---|---|---|---|
| E0a | `python experiments.py check` | 10 条索引，0 次 VLM 请求 | `matched=10`。若缺 ID，核对数据版本、split 和场景名。此步只读清单与检查 GLB 路径 |
| E0b | `python experiments.py render` | 10 个场景，0 次 VLM 请求 | 每条检查可达的起终点、4 个 RGB-D 视角、4 次测深、局部地图、左转 15° 与计步。若失败，先排查 EGL、NavMesh、深度和相机坐标 |
| E1 | `python experiments.py run smoke` | 场景 2azQ1b91cZZ，episode 11，最多 6 轮、500 步 | 先配置 VLM。检查完整工具调用、回执进入下一轮、移动后位姿变化。允许 `turn_limit`。全程原地、立即 STOP 或连续拒绝需要先看日志 |
| E2 | `python experiments.py run B0` | 10 条，每条至多 200 轮、500 步 | 10 条均有记录，检查 `errors=0`、`ne_count=10`。区分执行异常与策略失败。预算耗尽保留为失败 |
| E2 汇总 | `python experiments.py report` | 只读已有结果，0 次 VLM 请求 | 生成 `runs/exp/dev10/paired.csv`。记录工具覆盖、拒绝数、超预算任务、到达后未成功停止的任务 |

E0b 输出到 `runs/exp/dev10/render/<场景-ID>/`。抽看前后左右图像与地图，确认相机顺序、深度合理、初始视角没有黑屏。自动检查只保证深度存在、查询可用、转向和初始测地距离等基本条件。

### E1 前配置模型

使用兼容 OpenAI Chat Completions 的多图 VLM，需支持原生 tool calls、SSE、`tool_choice=required`、`parallel_tool_calls=false` 及流式用量选项。将下面的示例值替换成实际端点和模型名。若服务需要密钥，通过环境变量 `AGENTVLN_API_KEY` 注入，勿提交到仓库。

```bash
export AGENTVLN_BASE_URL=http://127.0.0.1:8000/v1
export AGENTVLN_MODEL=your-vision-model
python experiments.py run smoke
```

`run` 会实际请求配置的服务，可能产生费用。其余命令不调用模型。E1 和 E2 合计最多 2006 次决策请求，实际成本还取决于每次发送的图像、文字和输出长度。先看 E1 的用量再决定是否运行 B0。E1 不计入 B0。

```bash
# 在仓库根目录查看 E1 决策和执行回执
python - <<'PY'
import json
from pathlib import Path
file = Path("runs/exp/dev10/smoke/2azQ1b91cZZ-11/events.jsonl")
for line in file.read_text().splitlines():
    e = json.loads(line)
    if e["event"] == "decision":
        print(e["name"], e["args"], e["elapsed_ms"], e["usage"])
    elif e["event"] == "result":
        print("  ->", e["result"], "steps", e["steps"])
PY
```

普通文本回复、丢失工具参数、`finish_reason` 异常先检查服务。出现 `Wrong source` 时检查模型是否回传最新 `observation_id`。反复出现 `Choose visible navigable floor` 时把归一化坐标乘以 511，回到该轮对应相机图核对落点，再检查深度和 NavMesh。模型反复选错点计作行为失败，不能只重跑失败样本。

## 2. 固定实验条件

- 基线 B0 使用 `visual + recent(5)`。每轮自动获得前视图和位姿。可用工具为 `observe4`、`pixel_depth`、`map`、`goto_pixel`、`step`、`stop`。实验脚本在所有组关闭 `wait`，静态场景中等待不会使环境推进。直接调用 `agentvln bench` 时需显式加 `--disable wait` 才与本表一致。
- 同一组内固定模型和服务版本、解码配置、系统提示词、数据版本、超时 60 秒、场景与任务顺序。脚本未强制服务端温度和随机种子。使用 `python experiments.py plan B0` 查看实际参数，记录 Git 提交和服务端设置。
- Habitat 提供 512×512、90° 视角，相机高 1.25 m。运动微调为 0.25 m 前进或左右 15° 转向。像素目标用 NavMesh 最短路，单次位置更新 ≤0.25 m，约每 0.5 m 提供途中帧。每次调用一个工具，统计模型轮次和实际运动步数。仿真同步执行，不能据此验证实时唤醒、真机爬楼或碰撞率。
- [dev10](../agentvln/splits/dev10.csv) 固定为下表 10 条。按场景与 episode ID 配对，表中数字为数据集 ID。

| 场景 | ID | 场景 | ID |
|---|---:|---|---:|
| 2azQ1b91cZZ | 11 | X7HyMhZNoso | 218 |
| 8194nk5LbLH | 1148 | Z6MFQCViBuw | 207 |
| EU6Fwq7SyZv | 321 | oLBMNvg9in8 | 232 |
| QUCTc6BB5sX | 94 | x8F5xyUWy9e | 7 |
| TbHJrupSAjP | 171 | zsNo4HB9uLZ | 13 |

## 3. 逐项消融

每个编号只执行一组，命令为 `python experiments.py run 编号`。每组复用同一批 10 条任务。执行完一组后再次运行 `python experiments.py report`。优先看最可能改变当前失败模式的一项。

| 编号 | 相对 B0 的唯一配置改动 | 要检验的问题 | 主要观察与限制 |
|---|---|---|---|
| R0 | 完全相同，独立复跑 | 服务波动多大 | 统计同一任务成功与失败的翻转。若消融差异与复跑相当，暂不下结论 |
| M1 | `--memory text` | 过去的相机画面值多少 | 看走错分支、重复探索、SR、SPL 和输入成本。保留最新工具返回图，移除历史相机图和更早的工具图 |
| M2 | `--memory last` | 多轮历史是否必要 | 只保留最近一轮完整交互。检查走回头路、重复工具调用和提前停止。该组仍有一轮记忆 |
| C1 | `--context summary` | 压缩后的早期进度能否减少遗忘 | 看实际收到摘要的任务数、收益、退化和额外调用。K=5 时累计 10 轮后启动摘要，异步完成后才进入上下文 |
| C2 | `--context full` | 全量历史相比窗口和摘要的代价 | 看输入 token、耗时和上下文溢出。先确认服务能容纳多图。优先与 C1 比较压缩成本 |
| T1 | 移除 `goto_pixel` | 长距离移动工具对效率的影响 | 比较轮数、SPL、超预算数。该操作同时去掉 NavMesh 长段执行和途中帧，不能把差异全部归因于视觉推理 |
| T2 | 移除 `observe4` | 环视能否改善岔路选择 | 查看转向次数、漏看地标与 SR。环视也会改变已观测地图覆盖范围 |
| T3 | 移除 `map` | 可见地图能否减少绕路 | 对照路径长度、重复到访、SPL。NavMesh 规划仍可用 |
| T4 | 移除 `pixel_depth` | 显式查询深度能否改善选点 | 对照拒绝原因和 NE。`goto_pixel` 内部仍使用深度，不能称为无深度导航 |

### 如何控制实验量

- **只验证框架**，E0 → E1 → B0。10 条完整任务，加 1 条短流程。
- **首轮建议**，B0 后先跑 M1。若 B0 大量使用 `goto_pixel`，追加 T1。若长任务多且模型上下文充足，追加 C1。四组共 40 条完整任务，另加 1 条短流程。C1 的后台摘要会产生额外请求。
- 若 B0 几乎没调用地图、环视或深度查询，对应消融先推迟。若 C1 的 `summary_used_episodes=0`，本批没有验证摘要被使用后的效果。若两组 SR 相同，也要检查新增成功和退化是否相互抵消。
- 新的重复实验用 `--root runs/repeat2`。同一 root 下的 B0 与对照配对。脚本不会覆盖已有运行目录。遇到异常保留原日志，修复后用新 root 重新跑同配置，报告所有重试。

## 4. 看结果与复核

每组目录下的 `metrics.jsonl` 每条一个任务，`summary.json` 为汇总，`*.path.json` 为位姿轨迹。任务目录中保存 `events.jsonl` 和对应图像。建议先检查以下字段。

| 输出 | 读法 |
|---|---|
| `sr / osr / spl` | 汇总用百分制，单任务用 0–1。SR 要求显式停止且终点测地距离 ≤3 m。OSR 检查途中是否曾进入 3 m。SPL 用最短距离除以最短与实际路程中的较大值，再乘成功标志 |
| `ne_m / ne_count` | 最终测地距离的均值及有效数量。缺测不能填 0 |
| `wins / losses / gained / lost` | 按同一任务相对 B0 的成功翻转次数和 ID。`delta_sr_pp`、`delta_spl_pp` 为实验组减基线的百分点 |
| `missed_stops / budget_exits` | 曾进入成功范围但最终失败的任务数，以及超步数或轮数预算的任务数。需要结合轨迹判断是否因停止错误 |
| `mean_requests / mean_turns / mean_steps` | 每条平均模型请求数（含发起的摘要）、决策轮次和运动步数 |
| `token_pairs / mean_delta_prompt_tokens` | 仅在双方都有完整用量的配对上比较输入 token。未上报或摘要被取消导致用量不全时保留缺失 |
| `*_episodes / rejected_calls` | 使用过相应工具的任务数、全部被拒的调用总数。`summary_used_episodes` 表示至少一次决策上下文真正带了摘要 |
| `mean_seconds` | 每条从运行时 start 到 end 的平均墙钟秒数，包含模型通信，排除场景初始化 |

汇总脚本拒绝混入不同模型名、错配配置、ID 缺失、起点或指令不一致、出现异常的批次。对每条成功翻转回看两条轨迹，记录首次分歧轮次、当时画面、工具参数与结果。区分选错方向、局部执行拒绝、停止错误、预算耗尽。不能确定原因时标为未定。

**最后再做留出复核。** 10 条中单条就占 10 个百分点。开发集只能用于排错与初筛。冻结模型、提示词和一个待复核方案后，在 [holdout90](../agentvln/splits/holdout90.csv) 上配对执行 B0 和该方案。该集合是 TERN 的 100 条减去开发集 10 条，覆盖 9 个场景，场景与开发集有重叠。共 180 条完整任务，单独预算，不在首批自动启动。

```bash
# 下例假设选中 M1。若实际选中其他方案，替换第二个 run 的组名。
python experiments.py check --split holdout90
python experiments.py run B0 --split holdout90
python experiments.py run M1 --split holdout90
python experiments.py report --split holdout90
```

留出集报告成功翻转、平均配对差值、按场景分层的结果和推理开销。若据此继续调参，需另选未参与调参的评测数据。
