# myCobot Pro 630 + myGripper F100 MuJoCo 仿真模型

基于大象机器人官方仓库 `elephantrobotics/mycobot_ros` (`noetic/mycobot_description/urdf/mycobot_pro_630` 与 `force_control_gripper`) 与官方规格参数构建的 MuJoCo 精确仿真模型。

## 目录结构

| 文件 / 目录 | 说明 |
| :--- | :--- |
| `mycobot_pro630.xml` | **myCobot Pro 630** 独立 6 轴机械臂模型（`nq=6, nu=6, nbody=8`） |
| `mygripper_f100.xml` | **myGripper F100** 独立力控平行夹爪模型（含法兰转接座，`nq=6, nu=1, nbody=9`） |
| `mycobot_pro630_f100.xml` | **Pro 630 + F100** 组合模型（通过 `MjSpec.attach()` 精确安装在 `j6_link` 法兰面，`nq=12, nu=7, nbody=16`） |
| `scene_pro630_f100.xml` | 桌面抓取测试场景（含桌面、30 mm 蓝色方块、三视角相机与关键帧，`nq=19, nu=7`） |
| `assets/arm/` | 官方 SolidWorks 导出 Pro 630 STL 网格（`base_link.STL`, `J1_Link.STL`..`J6_Link.STL`） |
| `assets/f100/` | 从官方 Collada `.dae` 转换并优化后的 F100 二进制 STL 网格（单位：米，满足 MuJoCo 单文件 < 20 万面限制） |
| `raw_official/` | 下载的官方原始 STL / DAE / URDF 文件存档 |
| `tools/convert_dae_to_stl.py` | Collada `.dae` 场景图展开 + 单位缩放 + 网格精简转二进制 STL 脚本 |
| `tools/build_pro630_mjcf.py` | MJCF 模型生成与装配脚本 |
| `tools/validate_pro630.py` | 运动学、质量、F100 行程/平行度、动态抓取及多视角渲染全量验证脚本 |
| `renders/` | 多视角与抓取验证渲染图（`01_upright_iso.png` ~ `09_grasp_lifted.png`） |

## 关键工程修正与校准

1. **运动学与 RoboFlow MDH 严格对齐**
   - 机械臂连杆长度与偏置完全匹配官方 MDH 参数：`a = [0, 0, 269, 266, 0, 0] mm`，`d = [205, 0, 0, 88, 95, 53] mm`，`α = [0, -90°, 0, 0, -90°, 90°]`（修正了官方 URDF 中 `J5` `rpy="0 0 3.14"` 舍入误差和 `J3` `0.01 mm` 偏置）。
   - `j6_link` 上的 `flange` site（`pos="0 -0.010 0"`, `quat="0.70710678 0.70710678 0 0"`）经 23 组姿态（含实机采样子）与 `pi05_pro630_kinematics.flange_fk` 对比，位置误差 `< 0.000001 mm`，姿态误差 `< 0.000003°`。
   - `qpos` 与 RoboFlow 关节角换算关系：
     `q_roboflow_deg = rad2deg(qpos[:6]) + [0, -90, 0, -90, 0, 0]`。
2. **修复 `J2_Link` 官方 URDF 惯量矩阵异常**
   - 官方 `pro630.urdf` 中 `J2_Link` 惯量不满足三角形不等式（`Iyy + Izz < Ixx`），MuJoCo 无法直接编译；已由 `J2_Link.STL` 闭网格积分计算真实惯量张量替换，整机质量保持官方 `7.2240 kg`。
3. **myGripper F100 装配、质量与 0–100 mm 行程校准**
   - 官方 `.dae` 含内嵌节点变换及最高 20.3 万面（`pro_gripper_base.dae`），已展开节点变换、缩放为米并精简至 `142,351` 面。
   - 转接件 `mygripper_f100_connection` 与 `J6_Link` ⌀60 法兰**同轴贴合安装**（修正了官方 URDF 中转接件偏心 +7 mm 的问题），并对齐左右指尖 Z 向高度（消除 1.30 mm 错位）。
   - F100 质量按实测网格体积比例缩放至官方标称 **0.340 kg**（转接座 **0.035 kg**），总重 **7.5990 kg**。
   - 采用 5 个 `<equality><joint>` 约束实现对称四连杆平行夹持（全程指垫偏斜 `< 0.001°`），并通过归一化腱 `f100_opening` 驱动：`ctrl[6] = 0.0` 为 **0.00 mm** 闭合，`ctrl[6] = 1.0` 为 **100.01 mm** 张开（对应 RoboFlow `force_set_angle(14, 0..100)`）。

## 快速启动与验证

```powershell
# 查看桌面组合场景
py -3.12 -m mujoco.viewer --mjcf="D:\Main\MuJoCo\mycobot_pro630\scene_pro630_f100.xml"

# 重新生成全部 MJCF 并运行全量验证（运动学 + 行程 + 抓取测试 + 渲染）
py -3.12 D:\Main\MuJoCo\mycobot_pro630\tools\build_pro630_mjcf.py
py -3.12 D:\Main\MuJoCo\mycobot_pro630\tools\validate_pro630.py
```
