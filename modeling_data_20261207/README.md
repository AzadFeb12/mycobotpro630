# Pro 630 + F100 场景与机械臂建模数据包（2026-12-07）

本目录包含 **6 份代表性三视角录制数据（`.zip`）** 与 **相机/运动学标定参数**，覆盖桌面近/中/远三段位置与双物体（蓝色方块 + 网球），可直接用于场景重建、相机外参校准和机械臂/夹爪建模。

## 1. 录制数据包清单（每份含 `episode.json`、`frames.jsonl`、`commands.jsonl` 及同步 `top/wrist/side` 图像）

| 文件名 | 目标 | 抓取位 `(X, Y, Z)` mm | 帧数 | 大小 |
| :--- | :--- | :--- | :---: | :---: |
| `01_blue_cube_near_episode_20261207_043201_041304_29c8a80e.zip` | `blue_cube` | `(185.3, 174.4, 176.2)` | 501 | 94.16 MB |
| `02_blue_cube_mid_episode_20261207_051649_917535_10bb0db5.zip` | `blue_cube` | `(344.6, 57.1, 176.2)` | 494 | 85.52 MB |
| `03_blue_cube_far_episode_20261207_050638_565591_54cba6f5.zip` | `blue_cube` | `(479.3, -103.4, 176.1)` | 603 | 98.91 MB |
| `04_tennis_ball_near_episode_20261207_050512_756189_c74dea94.zip` | `tennis_ball` | `(175.5, -219.1, 191.2)` | 421 | 74.34 MB |
| `05_tennis_ball_mid_episode_20261207_054038_996836_20895900.zip` | `tennis_ball` | `(343.5, -146.9, 191.2)` | 477 | 80.74 MB |
| `06_tennis_ball_far_episode_20261207_045958_634228_dcf5f52a.zip` | `tennis_ball` | `(472.1, -80.6, 191.2)` | 590 | 99.07 MB |

## 2. 标定与运动学参考（`calibration_and_geometry/`）

- `calibration.json`：光学面包板孔距（`25 mm`）、`board_to_world_2d` 刚体变换、工作空间边界、F100 夹爪参数及 Home 关节角。
- `top_oblique_anchor.json`：顶部相机实测外参（`cam_world_m`、`R_cb`、`fovy_deg=40.0`、`1280x720`）。
- `wrist_calibration.json`：法兰到腕部相机手眼标定。
- `initial_pose.json`：实机保存的 Home 初始位姿。
- `pi05_pro630_kinematics.py`：Pro 630 改进 DH 参数与正/逆运动学实现（法兰到 F100 TCP 偏置 `Z = 158.2857 mm`）。

## 3. 物体与桌面几何尺寸

- **光学面包板**：`25 mm` 标准孔距，桌面高度 `Z = 0 mm`。
- **蓝色方块**：边长 `30 mm` 立方体（中心 `Z = 15 mm`）。
- **网球**：直径约 `66 mm` 球体（中心 `Z = 33 mm`）。
- **F100 夹爪**：最大开度 `84 mm`，法兰至指尖 TCP `Z = 158.2857 mm`。
