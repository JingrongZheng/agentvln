# Event-Driven Nav-RUA 导航程序

> **Agent 不仅可以提前决定未来应该执行什么动作，还可以提前决定未来什么时候需要再次思考。**
>
> 前者减少响应延迟，后者减少不必要的推理成本。

这是待验证的设计目标。只要未来决策所需的剩余信息可以由本地程序获得，就可以提前安排这段决策。Jev 在此提供能直接参与控制流的视觉语义反馈。Agent 可以提前确定动作意图，在执行时借助最新观测计算运动参数。局部程序拿不到必要信息时，执行 `look` 将新画面交还主模型。

## 运行

```bash
python -m agentvln demo --program local
python -m agentvln demo --program stream --realtime
python -m unittest -v tests.test_program tests.test_event_program
```

演示使用 SkyDive 的实际运动和 RGB-D 几何，模型回复与视觉判断均为离线脚本。模拟左侧线索出现后切换在途目标，抵达后确认新画面可用，再由模型停止。默认两次主模型请求，零次复核。演示环境里没有真实的工作人员或电梯。演示用来核查调用次数和几何绑定，流式解码和执行重叠由 `test_streaming_motion_precedes_tool_end_and_look_uses_fast` 单独验证。

| 模式 | 适用范围 |
|---|---|
| `--program off` | 默认，原单工具基线 |
| `--program local` | 先校验整段程序，再在本地执行 |
| `--program stream` | SSE 中完整且独立的语句可以提前生效。最后一条等完整工具调用通过校验 |

`run` 和飞书入口接受相同选项。开启程序时默认选择 `--context event`。显式选择 `--context burst --memory visual` 可对照原 FAST / Reflect 策略。`run_nav` 统一接管像素目标、继续和等待，保留后端支持的读图、地图、单步、求助和终止工具。静态 Habitat 与 RAC 的旧评测入口保持原样。当前程序模式支持 SkyDive 和 Go2 的 live SCAN 路径。Go2 只做过离线检查，沿用已有真机启用要求和控制桥。更新控制桥使用的 agentvln 源码才能获得延迟目标相对当前机身的额外检查。

按 README 设置云端 VLM 后，可用下列命令测试本地模拟器。只有配置了视觉判断服务才会向模型提供条件操作。示例地址需换成实际运行的端点。

```bash
export AGENTVLN_JEV_URL=http://127.0.0.1:8001/
python -m agentvln run '沿通道向前走一米，在目的地停下。' --realtime --program stream
```

## 给模型的程序接口

一次原生工具调用传入 `source` 和 `steps`。`source` 必须是本轮 CURRENT 的观测 ID。语句为受限 JSON，模型无需编写采集循环，执行端也不会运行任意 Python。以下坐标仅供展示，实际由模型根据图像选择。最多 12 条语句，可在同一程序里连续完成多个动作。

**条件执行**　等待当前行人灯放行，再走向已经看得见的目标。若需在接近时中断，可以先执行带 `until` 的运动。接近段到达或检测到红灯都会结束该段，进入下一句。

```json
{"source":"front-41","steps":[
  {"go":[0.48,0.88],"until":"前方对应横道的行人灯已变红"},
  {"wait_until":"前方对应横道的行人灯是绿色"},
  {"go":[0.51,0.70]},
  {"look":true}
]}
```

信号判断仅控制入道前的运动。合法进入后不再沿用该中断条件。模型看不见对岸地面时应选可见的近端点。不能用脚本中的隐藏路缘线帮助模型选点。

**条件选择**　相同视角下同时判断 2–4 个互斥结果。可选的公共接近段使用 `"until":"event"`。若已经看到工作人员穿门，程序跳过尚未开始的公共段。`choose` 只派发胜出的一个目标。可选的 `when` 用于在选门后检查该门是否仍可通行。

```json
{"source":"front-52","steps":[
  {"watch":{"L":"工作人员正在穿过左门","R":"工作人员正在穿过右门"}},
  {"go":[0.50,0.94],"until":"event"},
  {"choose":{"L":[0.29,0.80],"R":[0.71,0.80]},
   "when":{"L":"左门敞开且门口无人","R":"右门敞开且门口无人"}},
  {"look":true}
]}
```

工作人员进过哪扇门是可保留的事实。门是否敞开是会变化的状态。`watch` 只锁存一次选择，`when` 和 `wait_until` 检查当前状态，许可超过有效期会重新检查。去掉 `when` 后，已准备就绪的目标可以直接替换公共接近目标。没有完整动作可接手时先停下。两侧都没有明确证据时继续观察，多个条件同时肯定时交还模型。`watch` 也可直接接 `look`，等待证据后把画面交回主模型。

**单次判断**　`check` 读取紧邻的触发帧或重新采集一帧。默认分数 ≥0.8 走 `then`，≤0.2 走 `else`，其余返回 `uncertain_check` 并交还主模型。任一分支可以是落点、入口或 `{"look":true}`。进入 `look` 分支将跳过整段剩余程序。对两个独立的候选入口使用上面的 `watch`，避免由“未看见左门”推断“确实走了右门”。

```json
{"source":"front-59","steps":[
  {"check":"前方人行信号灯为绿灯","then":[0.5,0.74],"else":{"look":true}},
  {"look":true}
]}
```

**执行时穿越**　假设机器人已在电梯前，图中可见左侧入口，门后地面暂时不可见。下面的程序要求后端支持穿越和转身。模型只标注入口框，位置是 CURRENT 前视图归一化的左上、右下角。此例在 [Lobby 测试适配器](../tests/test_event_program.py) 验证上层调用路径。

```json
{"source":"front-63","steps":[
  {"wait_until":"左侧上行电梯门已完全打开","timeout_s":12},
  {"go":{"through":[0.1,0.2,0.45,0.9]}},
  {"turn":180},
  {"look":true}
]}
```

- `turn` 的角度取 ±15、±90 或 180，正数左转。SkyDive 已实现转向。Go2 SCAN 未接入此接口。
- `through` 仅在后端实现 [PassageBackend](../agentvln/passage.py) 时开放。SkyDive 与 Go2 目前都缺少实际的入口几何解析器。缺少能力时可先等待开门，执行 `look`，由模型在新图中选取可见地面。
- 在 `choose` 中可写 `{"choose":{"L":{"through":[0.1,0.2,0.4,0.9]},"R":{"through":[0.6,0.2,0.9,0.9]}}}`。只为胜出分支计算穿越目标。
- 程序末尾的 `{"look":true}` 或自然结束都返回模型。若程序结束即可确定任务完成，可在最后写 `{"stop":true}`。它只在完整工具调用校验通过后生效。也可用单独的 `stop` 工具。Burst 对照模式坚持单独 `stop` 加 Reflect 复核。
- `accepted` 仅表示接收，程序会等待到达再执行后续动作。带 `until` 的动作被中断时也会进入下一条指令，需要根据任务选择检查、等待、改道或交还模型。

## 上下文与数据记录

默认 [EventContext](../agentvln/history.py) 从独立的 Memory 中提取最近 `--window` 轮（默认 5）的位姿、真实执行回执和原因。一次程序对应一轮。下一次请求保留原任务、参考图、最近一次工具输出的关键图和新的 CURRENT。未选择的分支、轮询帧、旧的前视图不会重发。原始程序和命中帧可在本地日志审计。`--memory text` 省去事件证据图，`--memory last` 只保留最后一轮。事件上下文不发起摘要请求。

运行结果分开统计 `llm_calls`、`judge_calls`、`summary_requests`。主模型未上报用量时 `prompt_tokens` 与 `completion_tokens` 对应字段为 null。判断器调用次数不能直接换算成本地推理费用。

## 判断器和运行时

- [VisualJudge](../agentvln/program.py) 接受源帧、当前前视 RGB 以及一个由 Agent 生成的可观察命题，异步返回 0–1 之间的概率。Python 调用可传 `run(..., program=Program(judge=my_judge, stream=True))` 并使用 `EventContext()`。未注入时隐藏视觉条件和分支语句。CLI 配置 `AGENTVLN_JEV_URL` 后复用 [OneJev](../agentvln/event_monitor.py) 的 `POST /v1/systemone` 接口，使用独立 HTTP 客户端。服务端自行决定模型型号与权重。
- 默认持续监测时同一候选连续两次达到 0.8、其余候选均不超过 0.2 才确认。多问共用一张当前帧，依次请求。默认采样间隔 0.1 秒，整组判断超时 3 秒，当前许可有效期 0.6 秒。这些是可调的工程初值，实际频率受推理耗时限制。`--program-timeout` 默认 30 秒，从本地执行开始计时。`wait_until` 的可选 `timeout_s` 只限制该次等待，超时即交还控制，不执行后续语句。VLM 请求超时和 episode 步数上限单独生效。
- [流式解析器](../agentvln/nav_schema.py) 要求先发 `source` 再发 `steps` 才会提前执行。收到完整对象和分隔逗号后才提交语句。不同字段顺序会退回整段校验。已生效的运动无法回滚，截断、取消或流损坏会终止剩余执行并要求停车。对已完成的调用，几何拒绝、判断异常、受阻、超时和冲突证据均会中止后续动作。格式错误按工具拒绝处理。
- 候选点来自同一源图上的归一化像素。SkyDive 固定源深度和位姿，派发时用实时地图复核。Go2 保留采集帧的深度、相机参数与时间戳，使用六自由度位姿历史变换目标。现有 SCAN 路径保留 8 秒源帧有效期和 0.35–2.8 m 目标范围。长等待可能导致目标失效，需重新看图。不要把旧像素套到新帧上。
- 原程序和实际执行回执是一轮记忆。未执行的候选只属于原计划。工具结果最多附上最后一张关键证据图，标为历史图。每次命中的证据帧另存到日志目录。`events.jsonl` 可按 `request` 串联 `program_watch`、`program_ready`、`program_hit`、`program_ground`、`program_dispatch`、`program_ack`、`program_motion` 和 `program_return`。`program_ready` 记录候选点准备完成，不保证此刻有通行许可。评测实际反应时还要使用底盘位姿变化及外部事件标注，不能仅报告发令时差。

<a id="isaac"></a>
## Isaac Sim 的局部执行器建议

本仓库尚无 Isaac / NavFactory 运行后端。下面是接入约定，未在 Isaac 中测过。首轮优先保证不同 Agent 共用同一套执行器、速度限制、传感器和实时推进逻辑。

1. 对现有平地短程任务，使用 RGB-D 和位姿构建滚动局部代价图，A* 为当前目标求短路径，Regulated Pure Pursuit（RPP）跟踪路径并发布线速度和角速度。如果现有 Isaac 场景没有 ROS 2，可先在仿真进程内实现相同分工，避免为首轮验证单独引入完整 Nav2 部署。RPP 只负责跟踪。几何被阻断时重新规划，仍无法通过则报告受阻。局部规划器不能读取隐藏分支、灯色、门时序或参考路线。
2. 采用带碰撞的底盘。按 NavFactory 的初始协议，物理 60 Hz，前视 RGB-D 和控制 10 Hz，限速 1 m/s、角速度 1 rad/s、加速度 1 m/s²、角加速度 1.5 rad/s²。以验收后的协议为准。物理时钟独立于 HTTP 和视觉判断。暂停行走时输出相对底盘的零驱动，不能冻结世界坐标。电梯运载后清空旧层代价图和旧层目标，重新观测出梯。楼梯和真机一致性另用 SCAN 验证。
3. 为 [ProgramBackend](../agentvln/contracts.py) 实现 `bind_program` 冻结源帧、`bind_point` 定位候选、`start_goal` 提交或换目标、`motion_status` 返回运动结果。沿用 `observe`、`execute` 和 `halt`。`observe` 必须返回同一采集时刻的图像和位姿，使用单调帧号与时间。控制器承担抢占、限速、几何避障和到达判断。已知延迟或控制命令过期时必须如实记录。
4. 对穿越任务，实现 `async resolve_through(source, current, region)`，返回 `Passage(goal, origin, normal, footprint, margin)` 或 `None`。计算前保持静止，使用新鲜的触发帧或重新采集的对齐深度。入口关联、开口宽度、远侧落点、路径经过指定开口及沿途避障由后端保证。无法确认时返回 `None`。后端不能在解析时直接运动。
5. `origin` 是门槛上的点，`normal` 是指向目标侧的单位法向量，均在与位姿相同的局部里程计坐标系内。`footprint` 包含机身后悬，坐标为机身前、左方向的米数。`margin` 为整机越界所需余量（米）。后端报告到达后，上层按实时平面位姿变换全部顶点，要求最小有符号距离达到余量。未达标返回 `incomplete_crossing`，取消后续动作。该检查只验证最终姿态，不能证明路径穿过了指定入口。
6. 实现可选的 `async start_turn(degrees)` 时，转身同样通过 `motion_status` 报告完成或受阻。
7. 先验证普通目标能到达、改目标后不再执行旧路径、临停可恢复、动态门关闭时不能穿透、乘梯零输入可随轿厢移动。用同一路线和相位比较单工具、触发后 `look`、本地条件动作及流式模式。分别报告首次机会成功率、未响应、任务完成率、总耗时、模型调用次数和费用。
