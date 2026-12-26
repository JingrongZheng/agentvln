# Event Monitor · 谁来决定导航等待何时结束

**待验证的问题**　导航 Agent 选择原地等待时，它能否根据任务和当前画面给出比「前方没有行人阻挡」更有用的唤醒条件？先看公开任务中有多少次值得监测的等待。OneJev 是候选判别器。无需训练，暂不预设论文结论。

## 工作方式

例如行人挡住了指令要求进入的右侧通道，左侧有人先离开。Agent 可以决定等待，也可以直接绕行。如果选择等待，下面是一次可能的原生 `wait` 调用参数。

```json
{
  "source": "obs_000125",
  "timeout_s": 8,
  "until": ["The entrance to the right-hand passage is now visibly clear of pedestrians."]
}
```

1. 主 VLM 通过已有的 [决策循环](../agentvln/runtime.py) 生成完整调用。[工具层](../agentvln/tools.py) 校验源帧、时间和参数。允许一条可用 RGB 判断的当前状态，或用空数组只等时间。时间范围 0.5–20 秒，步长 0.5 秒。不可见的楼层、人物意图等留待重新观察。
2. [RAC 适配器](../agentvln/backends/rac.py) 在上一条动作结束后独占执行。每次只发 `step([4])`，随后 `observe` 取前视图。一次 WAIT 为 5 个 0.1 秒控制周期。以官方 `sim_time_s` 计时，禁止用进程休眠代替 WAIT。
3. [监测器](../agentvln/event_monitor.py) 在同一次工具调用内运行。等待期间没有主 VLM 轮询，A 组到复查点时结束工具。监测分数留在本地，只把一次回执和最新观测交给主模型。命中不授权通行。主模型可决定继续等、绕行、前进或显式 STOP。
4. 到期优先于同帧命中。重复帧、回退时间戳、判别超时或服务错误会提前返回，原因分别为 `stale_frame` 或 `monitor_error`。判别单次限时 5 秒墙钟，失败时不自动放行。取消会中断任务，预算耗尽不再请求模型。`step([0])` 仅由主模型显式 STOP 触发。

**适用范围**　当前只接了 [RAC-Nav 的 custom_vln / direct](https://github.com/SII-ESILab/RAC-Nav/blob/2b117b47c5454ad0c2282ef6f7ce206cbcb762cb/docs/VLN.md)。它在推理期间暂停仿真，所以首张新图来自注册后的第一步 WAIT。此版只验证静止等待期间的唤醒策略，未实现运动抢占、主模型生成期间的后台视频缓冲或 Go2 实时回调。静态 Habitat 的实验继续禁用 wait。

## 四组对照

各组使用同一个主 VLM、视觉历史、最近 5 轮上下文、前视 RGB、`step / wait / stop` 及相同参数格式。主 Agent 无需知道分组，不提示它尽量等待。每个 episode 只运行一组。

| 组 | 条件等待期间 | 能回答的问题 |
|---|---|---|
| A | 每 1 秒返回主模型复查，更短的请求按原期限返回 | 有多少可省的请求 |
| B | 对比参考帧与新帧中央半宽、下方三分之二的 RGB 平均绝对差，归一化阈值 0.08 | 画面变化是否足够 |
| C | OneJev 固定判断前方是否已无行人阻挡 | 通用避让规则是否足够 |
| D | 同一 OneJev 判断主模型在 `until` 里写的条件 | 自拟条件的边际价值 |

A 也记录提议的条件，便于事后回放。B/C/D 遇到 `until=[]` 均等到到期。B/C/D 默认连续两帧达标，C/D 的 Noul 初始阈值均为 0.8，参考图和当前图共享同一个请求。举例来说，1.5 秒首次达标、2 秒再次达标，则 2 秒时唤醒。请求时长不超过 1 秒时没有提前命中的窗口，单独计数。阈值未经校准，只能在开发集调整。当前版本使用图像对，不能据此验证复杂的运动事件。

## W0 · 本地测试，零模型调用

在 AgentVLN 仓库根目录运行。只要求 Python 3.10+ 和项目依赖。

```bash
python -m pip install -e .
python -m unittest -v tests.test_event_monitor
```

可选联调使用官方进程、配置解析器与 HTTP 桥，图像和模型响应均由测试代码生成。已对接的 RAC 版本为 `2b117b47c5454ad0c2282ef6f7ce206cbcb762cb`。下文假定 RAC-Nav 仓库在同级目录。

```bash
export RAC_REPO="$(cd ../RAC-Nav && pwd)"
export PYTHONPATH="$RAC_REPO${PYTHONPATH:+:$PYTHONPATH}"
python -m tests.rac_smoke
```

四组均应打印 `[4, 4, 0]`，A 返回 `poll`，其余返回 `event`。这只检验两次 WAIT、一次重新决策和显式 STOP 的协议。

## W1 · 接通评测器

按 [UnrealZoo 环境说明](https://github.com/SII-ESILab/RAC-Nav/blob/2b117b47c5454ad0c2282ef6f7ce206cbcb762cb/docs/UNREALZOO_SETUP.md) 安装官方评测器并设置 `RAC_DATA_ROOT`。RAC-NavBench 有独立的[数据包](https://huggingface.co/datasets/SII-ESILab/RAC-NavBench)，与 MP3D 无关。使用同一个 Python 环境安装 AgentVLN 和 RAC。VLM 要求同 [E1](experiments.md#e1-前配置模型)。以下示例使用本地兼容服务，按实际模型修改。

```bash
export AGENTVLN_BASE_URL=http://127.0.0.1:8000/v1
export AGENTVLN_MODEL=your-vision-model
export AGENTVLN_JEV_URL=http://127.0.0.1:8001
export RUN="$PWD/runs/rac"
mkdir -p "$RUN"
for arm in A B C D; do
  python -m agentvln.rac config --arm "$arm" --out "$RUN/traces" > "$RUN/$arm.json"
done
rac-nav-eval run --source-root "$RAC_DATA_ROOT/dev_city" --difficulty static \
  --episode-index 0 --agent-config "$RUN/A.json" --method agentvln-A \
  --output-dir "$RUN/dev" --no-video
rac-nav-report "$RUN/dev"
```

配置包含解释器和日志目录的绝对路径，移动环境后重新生成。评测器从临时目录启动 Agent，环境变量需要在同一作业中生效。先确认指令、动作、观测和 STOP 可用。静态开发任务只测接口。除 `--dry-run` 外，运行评测会实际请求主模型，单个 episode 的请求上限由官方公开步数预算给出。

## W2 · A 组机会筛查

先在 4 个场景各挑 1 条路线的静态、中密度和高密度版本，预期 12 个 episode。用 Bash 预览，核对官方路线数据中每组三个条件的 `source_route_family_id` 和原指令。索引相同不保证同路线。若不匹配，先按数据包校正索引再跑。

```bash
run_wait_arm() {
  local arm="$1" scene density
  shift
  for scene in Hospital Hotel_Corridor JapanTrainStation_Optimised supermarket; do
    for density in static dynamic_moderate dynamic_high; do
      rac-nav-eval run --source-root "$RAC_DATA_ROOT" --map-id "$scene" \
        --difficulty "$density" --episode-index 0 --agent-config "$RUN/$arm.json" \
        --method "agentvln-$arm" --output-dir "$RUN/eval/$arm/$scene-$density" "$@" || return 1
    done
  done
}
run_wait_arm A --dry-run
```

开发集与正式筛查的轨迹分目录保存。下面先将 W1 的配置改为专用筛查目录，然后才启动 W2。

```bash
for arm in A B C D; do
  python -m agentvln.rac config --arm "$arm" --out "$RUN/screen" > "$RUN/$arm.json"
done
run_wait_arm A
python event_experiments.py report "$RUN/screen/A" > "$RUN/A.jsonl"
```

查看 `wait_segments`、`wait_calls`、`proposed` 和 `wake_reasons`。连续等待合并成一段。`eligible_segments` 统计起始调用有条件且期限超过 1 秒的等待段。`recheck_requests / requests` 给出等待返回后紧接的主模型请求占比，其中也包含必要的重新决策。抽看无等待但险些碰撞的片段，区分漏等、主动让行、卡死和原地推理。若基本没有长于 1 秒且带条件的等待，先停在 W2。此时唤醒时机对这批路线的收益空间有限。

## W3 · 在相同的 A 组录像上比较 B/C/D

先启动 [OneJev System One 服务](https://github.com/OmniJev/OneJev/tree/13e2d6b49e385823ff449c8acbeb56987c6c3633)。例如在单独的推理环境安装 Flide 后运行下列命令。W3 可先释放主 VLM 和 UE 显存。

```bash
flide serve --model OmniJev/OneJev1.6-0.8B --port 8001
```

回到 AgentVLN 环境。每次回放用新的输出目录。此步会调用本地 OneJev，无需主 VLM。

```bash
python event_experiments.py replay "$RUN/screen/A" --out "$RUN/replay-1" > "$RUN/replay-1.jsonl"
```

回放冻结每段第一次等待时的参考图、Agent 命题和期限。遇到下一条非等待动作，片段结束。若仍未触发且未超时，记为 `censored`，不能当作漏报。纯定时记为 `timer_only`。人工标注可见事件的起止、未发生和不可判定片段，统计提前误报、窗口内命中、漏报及从事件开始到命中的延迟。单独列出 `monitor_error`。回放无法推算改变动作后的成功率。

## W4 · 闭环配对

同一作业环境保留 W2 的函数和配置。C/D 需要主 VLM 与判别器都可用。复用 W2 的 A 组，另外跑 36 个候选 episode，包含全程没等的任务。若在 W2 后调整过主模型或提示词，重跑 A。试验结果只作开发判断，确认实验用独立路线。

```bash
for arm in B C D; do run_wait_arm "$arm" || break; done
python event_experiments.py report "$RUN/screen" > "$RUN/costs.jsonl"
```

- 从官方 `results.csv` 和 `rac-nav-report` 读取 Strict-SafeSR、SR、SafeSR、SPL、RAC-SR@80 和行人接触数。按路线族和密度配对，报告完成数、有效数和异常。保留超时失败，不能只报成功的轨迹。
- 在每个 episode 的 `logs/agent_session/agent_stdout.jsonl` 中查找 `agentvln_trace`，用路径关联成本表。每个 `events.jsonl` 含主模型请求、等待帧、判别分数及单次回执。检查请求数、请求体字节数（不含网络协议开销）、监测次数和墙钟开销。`wait_sim_s` 由每次主动等待消耗的官方控制步数乘 0.1 秒得到，包含末尾被预算截断的 WAIT。
- 重点比较 D 和 C，同时检查 B。若 D 仅减少主模型调用而增加碰撞或未超过固定规则，不能主张自拟命题有独立价值。direct 冻结推理时间，不能由此推断真实响应速度。若有信号，再单独接入官方实时接口与 AgentClock，保持各组相同的控制器和保护策略。
