# AgentVLN

**开发交接**　[论文思路、代码边界与下一步](docs/handoff.md) · [J4 双梯实验记录和提示词](docs/j4/README.md)

J4 独立仿真中，预写动作分支组在右梯成功、左梯失败（1/2），事件确认后再决策组两次均失败（0/2）。本仓库包含导航程序框架和实验记录，复现实验还需实验机上的 Isaac、LightNav 和运行脚本。

> **Agent 不仅可以提前决定未来应该执行什么动作，还可以提前决定未来什么时候需要再次思考。**
>
> 前者减少响应延迟，后者减少不必要的推理成本。

**Event-Driven Nav-RUA** 的[导航程序模式](docs/program.md)允许模型在一次 `run_nav` 调用中安排等待、运动中断、条件分支与下一次 `look`。本地程序按需调用视觉判断器。启用程序时默认使用 `--context event`，仅回传实际执行记录和必要的图像，无需持续 FAST 或自动 Reflect。省略 `--program` 时运行原基线。响应与成本收益需在动态任务中验证。

```bash
python -m agentvln demo --program local
python -m agentvln demo --program stream --realtime
python -m unittest -v tests.test_program tests.test_event_program
```

两条演示命令均使用本地模拟器和脚本信号，不需要 OneJev、模型权重或 API 密钥。电梯穿越只在测试适配器上验证了上层流程及整机越界判定。接入 Isaac 时可参考[局部规划与执行器约定](docs/program.md#isaac)。

一个面向室内导航的 Native Agent 基线。VLM 直接读取相机图像、位姿与工具回执，通过原生函数调用选择下一步。Go2-SkyDive 本地模拟器、Go2 真机控制桥和 Habitat-Sim 使用同一个 [决策循环](agentvln/runtime.py)。

设计参考 [OpenXNav](https://arxiv.org/abs/2612.39195) §4 的观测绑定、运动与推理重叠、历史压缩，以及 [TERN](https://arxiv.org/abs/2612.18284) §3 和补充材料中的导航工具与评测协议。实现复用了 [Go2-SkyDive](https://github.com/JingrongZheng/Go2-SkyDive) 的代码。下文列出本项目的实现选择与论文差异。

**[仿真实验清单与命令](docs/experiments.md)** · 从零调用的渲染检查开始，按编号运行短流程、基线和配对消融。在仓库根目录执行 `python experiments.py plan` 可预览命令。

**[Event Monitor 动态等待实验](docs/event-monitor.md)** · 仅在 RAC-NavBench 的 VLN 分支启用。Agent 决定是否停下和等待什么，监测器检查前视 RGB，再把控制权交回 Agent。运行 `python -m unittest -v tests.test_event_monitor` 可离线检查四组策略和回放。静态 R2R-CE 与真机的工具列表保持原样。

## 本地跑通

需要 Python 3.10+。本地模拟器和完整测试还需 Node.js 22+，无需 npm 安装、GPU、机器人或 API 密钥。

```bash
python -m pip install -e .
python -m agentvln demo
python -m unittest -v
```

`demo` 将脚本生成的流式工具调用送进实际的 HTTP 响应解析器。它先查询前视地面深度，发出 `goto_pixel`，途中读取代价图，局部到达后发出 `stop`。默认起点为 (6.5, −8.30) m，目标约为 (6.5, −7.117) m，本地实测停在 (6.5, −7.16) m。用于验证软件链路，不能据此判断 VLM 的导航能力。

输出末尾的 `trace` 指向本轮运行目录。打开 `events.jsonl` 可按 `request` 串联每次请求、模型决策和工具反馈。`3-0.jpg` 是第 3 轮前视图，`3-result-0.jpg` 是该轮工具返回的地图。日志包含原始指令、图像、位姿、标定、工具定义、可见历史、摘要、耗时与服务端返回的用量。深度数组留在执行端。每次运行使用新目录，防止混写不同实验。数据默认保存在本机，使用远端 VLM 时会将所选图像和文本发送到配置的端点。

## 接入 VLM

固定使用 OpenAI 兼容的 Chat Completions 接口。模型和服务需要支持多图、原生函数调用、`tool_choice=required`、`parallel_tool_calls=false` 和流式 SSE。端点应包含 API 前缀，客户端会追加 `chat/completions`。启用鉴权时通过环境变量 `AGENTVLN_API_KEY` 提供密钥。

```bash
export AGENTVLN_BASE_URL=http://127.0.0.1:8000/v1
export AGENTVLN_MODEL=your-vision-model
python -m agentvln run '沿着前方通道前进约一米，然后停下。' --max-turns 12
python -m agentvln run '向前走到右侧空地后停下。' --realtime --context summary --window 4
```

可重复传入 `--reference path/to/photo.jpg`。用户参考图与任务文本会保留在每一轮上下文中。每轮决策只接受一个完整工具调用。默认在参数分片到齐且收到 `finish_reason=tool_calls` 后执行。显式启用 `--program stream` 后，完整的程序前缀可以在生成结束前执行。模型生成的普通文本和代码没有执行入口。未知工具、参数越界、错帧或选错相机时会返回拒绝原因，通信中断、超时或流格式错误会终止任务并请求停车。

## 运行时与工具

```text
Task + references ──┐
Memory ─────────────┼─ Context ── VLM ── one call ── Tools ── backend
Current observation ┘      ↑                          │        │
                           └──── complete turn ───────┘        │
                         next observation ←────────────────────┘
```

- 同一时刻只有一个运动决策请求。推理中不会向已有 HTTP 请求追加图像，下一轮重新采集。后台摘要只获得 `save_summary` 工具。
- Go2 和实时模拟器在推理期间继续执行已接收的目标。收到 `accepted` 后即可发起下一轮请求，新目标可以更新在途导航。检查 `motion` 区分在途、局部到达和失败。任务由模型显式 `stop` 结束。固定时长 `wait` 会先取消运动，等待 0.1 至 5 秒后重新观测。
- 默认本地模拟器在每次观测前推进一秒虚拟时间，便于复现。加 `--realtime` 后以墙钟推进。Habitat 采用同步路径执行，沿途返回前视图。三种执行方式的耗时和步数不能直接横比。
- 应用集成时，一次 `run` 对应一个任务。收到新任务或人工中断时先取消并等待旧协程退出，关闭旧后端，再以新的任务、记忆和上下文启动。独立硬件急停与遥控接管始终优先。

| 工具 | 本地 SkyDive | Go2 只读 | Go2 运动 | Habitat |
|---|---|---|---|---|
| 自动前视观测、`map`、`pixel_depth` | ✓ | ✓ | ✓ | ✓ |
| `step`、`goto_pixel` | ✓ | — | ✓ | ✓ |
| `goto_region` | ✓ | — | ✓ | — |
| `observe4` | — | — | — | ✓ |
| `wait`、`stop` | ✓ | 只控制会话 | ✓ | ✓ |

调用示例。假设当前观测编号是 `sim-2`，选择前视图的地面点。

```json
{"name":"goto_pixel","arguments":{"source":"sim-2","view":"front","u":0.5,"v":0.9}}
```

坐标从左上角开始，以图像宽高归一化至 [0,1]，换算到像素为 `(u*(W-1),v*(H-1))`。只有当前观测中存在的视角可用于选点。历史画面、地图和用户参考图均不提供可执行的新坐标。`observe4` 让下一轮显示同一位姿下的 front、right、back、left。地图为已观测的 6 m × 6 m 局部区域，+Y 朝上。角度为弧度，从 +X 逆时针增加。

## Fast 周期与 Reflect 压缩

`--context burst` 启用 [BurstContext](agentvln/burst.py)，搭配默认的 `--memory visual`。run、bench、飞书、RAC 和 demo 都可显式选择。旧入口的默认行为保持不变。离线演示使用真实本地模拟器和脚本化 SSE 回复，无需 API 密钥。

```bash
python -m agentvln demo --context burst --burst-steps 2
python -m unittest tests.test_burst
```

每个周期从原任务、上次摘要与计划、选留图开始。连续 Fast 只在既有消息后追加调用、工具反馈和观测。最后一条 CURRENT 才能选点。每次 HTTP 仍会重发周期内的全部图片。完整交互留在 Memory 和 trace。此模式不启动旧的后台摘要，忽略 `--window`。

- 默认 `--burst-steps 12`。主动 escalate、动作被拒、相同位姿下的短循环、候选 stop 或下一次 Fast 将超预算均可提前复核。wait 与 continue 不触发重复动作检测。Fast 消耗总轮次，Reflect 只计入复核请求与用量。到总轮次上限时仅允许完成最后一次 stop 核验。
- 默认 `--fast-bytes 524288 --fast-tokens 16384 --reflect-bytes 2097152 --reflect-tokens 32768`。字节数按最终 JSON 实测，Token 按每张图 900 加其余每 3 字节约 1 个估算。配置是实验起点，不能保证端点实际 token 数或延迟。Reflect 超限先剥离早期图像，保留文字和最新观测。新周期首轮可按优先级丢掉可选留图。必要输入仍超限则以 context_overflow 退出。
- Reflect 仅可调用 review_burst，返回完成或继续标志、计划、合并摘要及最多 3 个可见观测 ID。校验通过后才替换前缀，继续时重新观测。普通复核保持运动，stop 提案先暂停，核验通过后才向需要显式 STOP 的后端提交。模型返回非法复核结果会中止任务。
- 官方 api.deepseek.com 显式设置 thinking disabled / enabled，其他兼容端点沿用服务端推理配置。需自行确认端点支持图像和强制工具调用。稳定消息前缀不保证云端缓存命中。
- 检查 events.jsonl 中的 request、reflect_request、reflect_result。burst 为周期编号，trigger 为原因，body_bytes 为实际 JSON 字节数，frames 为观测 ID。summary_requests 在该模式下统计 Reflect 次数。演示脚本不测云端性能。

## 三组消融

| 组件 | 参数 | 影响 |
|---|---|---|
| [Tools](agentvln/tools.py) | `--disable map --disable pixel_depth` | 同时移除模型端定义与执行权限。保留终止工具 |
| [Memory](agentvln/history.py) | `--memory visual / text / last` | 完整视觉历史、仅文字历史并保留最新工具图、仅上一次完整交互 |
| [Context](agentvln/history.py) | `--context recent / full / summary` | 最近 K 轮、全部记忆、后台压缩前缀并保留新交互 |

未开启程序时，run、bench 和飞书默认 `visual + summary`，K 由 `--window` 指定，默认 5。`summary` 在未压缩历史达到 2K 轮时冻结较早的完整交互，同一个 VLM 在后台生成摘要，保留最近 K 轮。摘要完成后按轮次边界切换，压缩期间新增的交互原样保留。未压缩历史达到 3K 轮时等待摘要完成。阈值按轮数计算，长路径的中间图可能使上下文提前超出模型容量。`last` 模式不会发起摘要请求。

工具扩展使用 `Tools.register(schema, async_handler)`，处理函数接收 `Call` 和当前 `Observation`，返回 `Result`。按后端注册即可，无需改决策循环。示例见 [测试](tests/test_agent.py)。当前没有引入 Skill 层或模型供应商插件。

## R2R-CE 小规模评测

使用自己的 R2R-CE val-unseen 指令和授权 MP3D 数据。场景路径形如 `data/mp3d/<scene>/<scene>.glb`，仿真需要能加载对应 NavMesh。先检查 ID 配对和场景文件路径，此步骤不会加载模型或启动 Habitat。

```bash
python -m agentvln bench --episodes data/val_unseen.json.gz --scenes data/mp3d --check
```

在已安装 Habitat-Sim 0.3.3 且能渲染场景的 Python 环境中安装本包。配置 VLM 后先跑一个 episode，再跑固定的 10 条。

```bash
python -m agentvln bench --episodes data/val_unseen.json.gz --scenes data/mp3d --limit 1
python -m agentvln bench --episodes data/val_unseen.json.gz --scenes data/mp3d --split dev10 --out runs/dev10-base
python -m agentvln bench --episodes data/val_unseen.json.gz --scenes data/mp3d --split dev10 --disable map --out runs/dev10-no-map
```

- [tern-rand100](agentvln/splits/tern-rand100.csv) 来自 TERN 补充材料 §1.4 的 10 个场景、100 条 episode 索引。[dev10](agentvln/splits/dev10.csv) 从每个场景取列表第一条，作为开发集。两者有重叠，需要独立测试时应排除调参样本。
- 每个场景提供 4 个 512×512、水平视场角 90° 的 RGB-D 视角。相机高度暂定 1.25 m。`step` 可前进 0.25 m 或左右转 15°。`goto_pixel` 反投影后要求距 NavMesh 不超过 0.30 m，按最短路径每次至多 0.25 m 更新位姿，约每 0.5 m 采集途中帧。地图仅积累相机深度观测，导航规划和测距评估使用模拟器 NavMesh。目标真值不进入模型上下文。
- 默认 200 轮决策、500 步运动，计步包含路径中的位置更新。显式停止且终点测地距离 ≤ 3 m 才成功。`metrics.jsonl` 逐条记录 SR、OSR、SPL、NE、路径长度、调用数及可取得的 token 用量。`summary.json` 中前三者为百分制，NE 单位为米。OSR 检查起点和每步位姿。首条异常会中止批次，后续异常记入错误数。每条轨迹另存为 `*.path.json`。
- 本实现采用显式 `stop`、单次微调、每轮自动前视、归一化坐标和保守的地面落点检查。没有复刻 TERN 的障碍点转落地策略、俯仰动作、完整提示词或 OpenXNav 的路线搜索。当前适合作为对照实验起点，尚未取得论文可比成绩。

## Go2 接入

[SCAN-Planner 第三方接入、无电机验证与平地执行](docs/scan.md)。默认使用原 MPPI 配置。

[上下楼梯的实机观察与待验证项](docs/go2-stairs.md) 留到真机阶段。当前仿真优先跑通 R2R-CE `dev10`，再分别比较工具、记忆与上下文管理策略。

沿用 [Go2-SkyDive 的 NX 部署](https://github.com/JingrongZheng/Go2-SkyDive/tree/634945435a6dfaa87308ceee7874c1f9e31dbb41/robot_bridge) 和原有 MPPI。Agent 需在控制桥同一主机运行以共享单调时钟。依次检查前摄、BEV 和控制台服务。以下两条命令都不会打开运动控制连接。

```bash
python -m agentvln probe
python -m agentvln run '先检查前方地面的深度，再查看地图并停止。' --backend go2 --max-turns 3
```

`probe` 仅读取 4176 上的 `/rgbd` 和 `/data`，保存前视图和 BEV。第二条会将观测发送给配置的 VLM。Go2 深度工具返回机身坐标中的前向、左向和离地高度。本机使用原项目站姿标定，换相机位置或姿态后必须重新验证标定。

**仅在现场已完成安全预检且有人掌握独立急停时启用真机运动。** 额外提供 `--backend go2 --live` 会请求 4177 上的 `go2-v4` 独占控制权，桥端也必须已启用运动。首次观测后会自动请求授权，随后模型能够发出真实运动指令。客户端不直写 ROS，保留桥端刹车、遥控接管、地图检查与心跳租约。失去控制权会退出，禁止自动重连抢权。

目标使用捕获时的原始 `X-Frame` 和机身坐标交给控制桥，桥端按历史里程计投影。原项目的地面高度容差为 ±5 cm，距离 0.35–2.8 m，目标帧有效期 1.5 秒。微调指令另设 0.6 秒有效期。远端推理慢时会拒绝过期决策，检查日志中的 `elapsed_ms` 和拒绝原因。仅适用于已验证的平地场景。Go2 真机暂未实现楼梯、旋转环视、飞书、语音求助和语义事件唤醒。

## 代码来源与验证范围

`agentvln/vendor/go2` 保留了 Go2-SkyDive [6349454](https://github.com/JingrongZheng/Go2-SkyDive/tree/634945435a6dfaa87308ceee7874c1f9e31dbb41) 的 [MIT 许可证](agentvln/vendor/go2/LICENSE)。直接复用控制仲裁、局部目标校验、RGB-D 选区、模拟器和深度平面，`engine.js` 增加一行地图导出供无界面渲染。参考 `sim/sim.js` 重写渲染器。真机投影采用 `providers.js` 的 Python 移植并与上游 JS 做数值对照。

本地测试覆盖模拟器运动和改目标、取消与停车、工具校验、摘要切换、相机几何、评测索引及指标。可选的控制桥互通测试使用上游源码启动临时回环端口，注入模拟位姿和地图，不启动硬件线程。

```bash
python -m pip install -e '.[interop]'
python -m tests.bridge_smoke ../Go2-SkyDive
```

当前验证尚未覆盖外部 VLM、真实 MP3D 场景或真机运动。

### Go2 等待与人工协助

Go2 的固定等待先用受租约校验的 ping 检查动作。桥端空闲时不重复发 halt，避免把原有 500 ms 静置期重新计时。仍有动作时照常停车。显式 stop 和退出清理仍走停车路径。

已有飞书程序可在构造本轮 Tools 后、调用 run 前注册文字求助。传入的异步函数应绑定本次会话，仅发送纯文本，失败时抛出异常。默认 CLI 和 benchmark 不注册此工具。

```python
from agentvln.tools import Tools, register_help

tools = Tools(go2)
register_help(tools, reply_text)  # await reply_text(message) 回复当前飞书会话
```

求助时先停车，回执只表示已请求协助。继续通行前需观察环境。未启用 TTS。选择 SCAN 时由其规划并闭环跟踪，桥端保留仲裁，完全跳过 MPPI。
