# Go2 接入 SCAN-Planner

仅用于 ROS 2 Humble，当前为待实机验证的可选配置。默认运行方式不变。选择 SCAN 后，原桥先把当前 RGB-D 地面目标投影到 odom，SCAN Mode 3 生成局部三维 B 样条。上游 closed_loop_controller 根据轨迹和里程计计算速度，桥端独立采样曲线检查高度与偏离，不加载 MPPI，沿用原桥的速度限幅、方向检查、前沿检查、急停与独占租约。没有第二个速度发布者。规划不可用时不回退到直线路径。

控制器仅向 `/agentvln_scan/tracked_command` 发送带目标、轨迹和生成时间的速度，冻结信号反馈至 SCAN。桥端拒绝非当前轨迹、超过 100 ms、倒退、横移或超限的速度。上游控制器参数限制为前向 0.30 m/s、横向 0、偏航 0.50 rad/s。只有桥端可向真机执行。使用旧版接入时需重新运行补丁并重新编译，不能混搭新旧版本。

## 1　独立工作区准备

在 AgentVLN 根目录执行。需要系统 ROS 2 Python 环境、vcstool、colcon、rosdep、sensor_msgs_py 以及原 NX 部署中的 local_bev 和 Unitree 驱动。使用新的源码副本，保留原有部署。脚本检查源文件版本，拒绝覆盖有其他改动的文件。

```bash
source /opt/ros/humble/setup.bash
export AV="$PWD" WS="$HOME/agentvln-scan-ws"
mkdir -p "$WS"
vcs import "$WS" < third_party/scan-planner.repos
export SCAN="$WS/SCAN-Planner" DOG="$WS/Go2-SkyDive"
git clone https://github.com/JingrongZheng/Go2-SkyDive.git "$DOG"
git -C "$DOG" checkout --detach 634945435a6dfaa87308ceee7874c1f9e31dbb41
python3 -m pip install -e '.[scan,interop]'
python3 third_party/prepare_scan.py "$SCAN" "$DOG" --check
python3 third_party/prepare_scan.py "$SCAN" "$DOG"
python3 -m tests.bridge_smoke "$DOG"
python3 -m tests.scan_smoke "$DOG"
cd "$SCAN"
rosdep install --from-paths src/planner --ignore-src -r -y
MAKEFLAGS=-j3 colcon build --base-paths src/planner --parallel-workers 2 --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
ros2 interface show scan_planner_msgs/msg/Bspline
ros2 interface show scan_planner_msgs/msg/TrackedCommand
```

核对消息包含 request_stamp、emergency。补丁改变本工作区的 Bspline 消息，发布者与接收者必须使用同一份构建。不要混用未修改的 overlay。编译依赖见[社区分支 README](https://github.com/wuyi2121/SCAN-Planner/tree/d0b921c9b05a6d291d144d60882b2e0e88d2c0e0)。两个 smoke 测试用回环控制桥，不运行真实规划器或电机。

### 离线 ROS 2 自检

在未连接真机的独立机器或容器中，用两个终端分别加载 ROS 及上述 overlay，均设置 `export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=97`。不要让此域连接控制桥、传感器或机器人。测试结束后关闭这两个终端。

```bash
# 终端 A
ros2 launch "$AV/third_party/scan.launch.py" body_height:=0.30
# 终端 B
cd "$AV"
python3 -m tests.scan_ros_smoke flat
```

每例重启 A 清空地图，再将 B 的 flat 换为 up 和 down。测试用静止里程计、合成地面点云和给定的目标高度，检查匹配轨迹的起终点以及平地跟踪器的接收或拒绝。上下行各有三级 12 cm 高的踏面。此测试不检查真实踏面识别、足端或运动闭环。

## 2　先断开运动执行，只观察 SCAN 输出

各终端继承上面的路径变量、ROS 环境和 SCAN overlay。使用隔离的 ROS 域。确保没有其他控制器订阅路径用于运动。不要同时启动上游 run.launch.py。先检查本机 /utlidar/robot_odom 为 odom → base_link，/utlidar/cloud 为 utlidar_lidar，消息时间与 ROS 时钟一致。打开原部署的 local_bev 搜索路径，确认外参正确。按实测站立 base_link 离地高度设置 BODY_HEIGHT（米），并确认平地 odom z 零点在地板。

```bash
# 终端 A。启动规划和跟踪，控制器仅发布带标识的内部速度消息
ros2 launch "$AV/third_party/scan.launch.py" body_height:="${BODY_HEIGHT:?set measured height}"
# 终端 B。复用原 Go2 外参，去除机身点，按邻近里程计将点云转到 odom
python3 -m agentvln.scan_ros
# 终端 C。检查输入和输出
ros2 topic hz /agentvln_scan/cloud
ros2 topic info /agentvln_scan/initial_path
python3 -m agentvln.scan_ros --probe route.json > spline.json
```

route.json 是非空的地面路径点列表，单位米，坐标系 odom。比如机器人位于原点且面朝 +X 时，平地可用 `[[1.0,0.0,0.0]]`。当前机身位置由规划器自行加入。上楼与下楼使用单独实测的踏面或平台坐标，不重复加机身高度。探针发布路径，输出首条匹配轨迹的 101 个三维采样点。探针不写电机，路径仍有可能被其他订阅者使用。检查方向、净空、末端和台阶相对位置。只收到首条轨迹不足以证明整段可行。

## 3　平地闭环（会驱动机器人）

完成无电机检查后退出探针，重启规划和跟踪节点清除旧目标。使用原 Go2 前摄、BEV、控制台和独立急停，停用旧 trial 进程。保留上述 A、B 两个进程。仅在有人掌握急停、空旷平地和原桥预检通过后执行。先配置 README 中的 VLM 环境变量。

```bash
# 终端 C，使用修改后的控制桥
python3 "$DOG/robot_bridge/trial.py" --live --scan
# 终端 D
python3 -m agentvln probe
python3 -m agentvln run '选择正前方一米内的空闲地面，导航到达后停止' --backend go2 --live --planner scan --disable step --max-turns 8
```

客户端与桥端规划器必须一致，握手校验在 arm 之前完成。仅 goto_pixel / goto_region 使用 SCAN，step 是直控微调，所以验证时禁用。查看 events.jsonl 中 motion.planner、目标和结果，同时检查 /agentvln_scan/planning/bspline。切回 MPPI 时停止并重启桥，去掉 --scan 和 --planner scan。

- 旧目标回包按 request_stamp 丢弃。等待首条路径期间只允许零速度。首包超过 0.8 秒、感知失联、急停、轨迹过期或偏离时停止。短时限是保守初值，未经 NX 实测。
- 当前 Go2 平地执行保留 ±5 cm 选点门限，并拒绝相对初始机身高度偏差超过 8 cm 的曲线。楼梯只通过三维探针检查。台阶运动还需要带姿态的目标投影、非平地可通行性与步态验证。不要通过放宽门限直接上楼。

## 离线验证记录

在 x86_64 ROS 2 Humble perception 容器中构建了 src/planner 下全部 6 个包。下表是单次合成输入的首条匹配轨迹，单位米。目标在前方 1.65 m，机身离地 0.30 m。

| 输入 | 期望机身终点 z | 规划终点 (x, y, z) | 平地跟踪入口 |
| --- | ---: | --- | --- |
| 平地 | 0.300 | (1.647, 0.000, 0.300) | 接收 |
| 上三级 | 0.660 | (1.643, 0.000, 0.659) | 拒绝 |
| 下三级 | 0.300 | (1.643, 0.000, 0.301) | 拒绝 |

本测试直接提供 odom 坐标系下的地面点和目标，绕过实际雷达外参、相机选点及电机。表中数值只能说明三维路径链路工作，不能推断楼梯通行成功率。

上表为接入闭环控制器后重跑的数据，三个场景均收到前向速度。此前一次上行测试在 2 秒内未收到前进指令，原因未定位。测试允许台阶场景在冻结轨迹时先原地转向。没有测试机器人实际移动或跟踪误差。
