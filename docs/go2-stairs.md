# Go2 上下楼梯观察备忘

**状态：留待真机阶段。** 保留现有平地控制与安全检查。当前 Habitat-Sim 沿 NavMesh 更新位姿，能够评估选路和停止决策，无法验证机身净空、足端接触或步态稳定性。

## 真机观察

在已有 Go2 使用经验中，上楼时躯体离台阶较近，下楼时距离增大。尚未量化差值。后续需要区分机身中心离地高度、前后部到台阶棱边的最小净空，以及俯仰角和步态造成的瞬时变化。

## 待验证假设

SCAN-Planner 社区 ROS 2 分支的 [Mode 3](https://github.com/wuyi2121/SCAN-Planner/blob/d0b921c9b05a6d291d144d60882b2e0e88d2c0e0/src/planner/plan_manage/src/scan_replan_fsm.cpp#L339-L361) 在参考点高度上加固定的 `body_height`。[局部初始路径](https://github.com/wuyi2121/SCAN-Planner/blob/d0b921c9b05a6d291d144d60882b2e0e88d2c0e0/src/planner/plan_manage/src/planner_manager.cpp#L10-L39) 按水平路程线性插值高度。[双圆柱碰撞查询](https://github.com/wuyi2121/SCAN-Planner/blob/d0b921c9b05a6d291d144d60882b2e0e88d2c0e0/src/planner/plan_env/include/plan_env/grid_map.h#L371-L380) 按航向计算同高的前后中心。应检查这些近似在上行和下行时是否产生不同的误报或漏报。OpenXNav 的具体楼梯参数与目标转换方式仍待核实。

## 恢复真机工作时

1. 优先回放同一楼梯的双向记录，分别标注入口、梯段、出口和转折平台。同步点云、机身六自由度位姿、速度、接触状态（如有）与规划器判定。
2. 在同一坐标系中估计机身前、中、后部与台阶的最小净空，按方向和阶段比较分布。对照独立标注，分别统计误判阻塞和漏判碰撞风险。
3. 先复现固定高度基线，再离线比较姿态修正和分方向高度补偿。保留落差、倾斜及接管保护，不凭规划通过率提高就放宽保护。
