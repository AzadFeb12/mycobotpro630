"""End-to-end validation and visual inspection for the myCobot Pro 630 + F100 MuJoCo models.

Checks:
  1. Forward kinematics of `flange` site against hardware-verified RoboFlow MDH
     (must match to < 0.001 mm and < 0.001 deg across real hardware & random poses).
  2. Link & gripper masses (Pro 630 = 7.224 kg, F100 = 0.340 kg + 0.035 kg bracket).
  3. F100 stroke (ctrl 0.0 -> 0.0 mm closed, ctrl 1.0 -> 100.0 mm open) & pad parallelism.
  4. Dynamic pick-and-lift of the 30 mm blue cube in `scene_pro630_f100.xml`.
  5. Multi-view & close-up PNG renders for visual verification.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(r"D:\Main\MuJoCo\mycobot_pro630")
RENDERS = ROOT / "renders"
RENDERS.mkdir(parents=True, exist_ok=True)

# Hardware-verified RoboFlow MDH (matches D:\Main\soarm\pro630_api\pi05_pro630_kinematics.py)
_A_M = (0.0, 0.0, 0.269, 0.266, 0.0, 0.0)
_D_M = (0.205, 0.0, 0.0, 0.088, 0.095, 0.053)
_TWIST_DEG = (0.0, -90.0, 0.0, 0.0, -90.0, 90.0)
_RF_OFFSET_DEG = np.array([0.0, -90.0, 0.0, -90.0, 0.0, 0.0])


def mdh_fk(q_rf_deg: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    for a, d, al, q in zip(_A_M, _D_M, np.deg2rad(_TWIST_DEG), np.deg2rad(q_rf_deg)):
        ca, sa = math.cos(al), math.sin(al)
        cq, sq = math.cos(q), math.sin(q)
        T = T @ np.array([
            [cq, -sq, 0.0, a],
            [ca * sq, ca * cq, -sa, -d * sa],
            [sa * sq, sa * cq, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ])
    return T


def rot_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    dR = R1.T @ R2
    c = np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.rad2deg(np.arccos(c)))


def test_arm_fk_and_mass() -> None:
    print("=== 1. Pro 630 Arm FK & Mass Verification ===")
    m = mujoco.MjModel.from_xml_path(str(ROOT / "mycobot_pro630_f100.xml"))
    d = mujoco.MjData(m)
    flange_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "flange")

    # Arm bodies mass (indices 1..7 are base_link..j6_link)
    arm_mass = sum(m.body_mass[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)]
                   for b in ["base_link", "j1_link", "j2_link", "j3_link", "j4_link", "j5_link", "j6_link"])
    grip_mass = m.body_mass.sum() - arm_mass
    print(f"  Arm mass = {arm_mass:.4f} kg, Gripper+bracket mass = {grip_mass:.4f} kg, Total = {m.body_mass.sum():.4f} kg")
    assert abs(arm_mass - 7.224) < 1e-3
    assert abs(grip_mass - 0.375) < 1e-3

    test_poses = [
        np.array([0.0, -90.0, 0.0, -90.0, 0.0, 0.0]),
        np.array([-37.750774, -134.125006, 117.072328, -74.670529, -87.764593, 119.45597]),
        np.array([-27.952979, -53.28485, 89.502266, -233.515924, -74.550577, 232.649721]),
    ]
    rng = np.random.default_rng(42)
    for _ in range(20):
        q_mj_deg = rng.uniform([-170, -150, -145, -165, -160, -170], [170, 150, 145, 165, 160, 170])
        test_poses.append(q_mj_deg + _RF_OFFSET_DEG)

    max_pos_mm = 0.0
    max_rot_deg = 0.0
    for q_rf in test_poses:
        q_mj_rad = np.deg2rad(q_rf - _RF_OFFSET_DEG)
        d.qpos[:6] = q_mj_rad
        mujoco.mj_kinematics(m, d)
        T_mj = np.eye(4)
        T_mj[:3, :3] = d.site_xmat[flange_id].reshape(3, 3)
        T_mj[:3, 3] = d.site_xpos[flange_id]
        T_mdh = mdh_fk(q_rf)
        pos_mm = float(np.linalg.norm(T_mj[:3, 3] - T_mdh[:3, 3]) * 1000.0)
        ang_deg = rot_angle_deg(T_mj[:3, :3], T_mdh[:3, :3])
        max_pos_mm = max(max_pos_mm, pos_mm)
        max_rot_deg = max(max_rot_deg, ang_deg)
    print(f"  23 poses checked vs RoboFlow MDH: max_pos_err = {max_pos_mm:.6f} mm, max_rot_err = {max_rot_deg:.6f} deg")
    assert max_pos_mm < 1e-3 and max_rot_deg < 1e-3


def test_f100_stroke() -> None:
    print("\n=== 2. myGripper F100 Stroke & Parallelism Verification ===")
    m = mujoco.MjModel.from_xml_path(str(ROOT / "mygripper_f100.xml"))
    d = mujoco.MjData(m)
    l_pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "f100_left1_pad_col")
    r_pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "f100_right1_pad_col")
    l_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "f100_left1")
    r_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "f100_right1")
    half_x = float(m.geom_size[l_pad, 0])

    for ctrl in (0.0, 0.25, 0.50, 0.75, 1.0):
        mujoco.mj_resetData(m, d)
        d.ctrl[0] = ctrl
        for _ in range(600):
            mujoco.mj_step(m, d)
        # Inner face separation along gripper X (in mount frame, left1 pad is at -X, right1 pad is at +X):
        # Wait: let's check both pad centers and subtract 2 * half_x
        xl = d.geom_xpos[l_pad, 0]
        xr = d.geom_xpos[r_pad, 0]
        gap_mm = (abs(xr - xl) - 2.0 * half_x) * 1000.0
        tilt_l = rot_angle_deg(d.xmat[l_body].reshape(3, 3), d.xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "f100_base")].reshape(3, 3))
        tilt_r = rot_angle_deg(d.xmat[r_body].reshape(3, 3), d.xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "f100_base")].reshape(3, 3))
        tip_z_mm = (d.geom_xpos[l_pad, 2] + m.geom_size[l_pad, 1]) * 1000.0
        print(f"  ctrl={ctrl:.2f} -> gap={gap_mm:6.2f} mm, tip_Z={tip_z_mm:6.2f} mm, jaw_tilt=({tilt_l:.3f}, {tilt_r:.3f}) deg")
        assert tilt_l < 0.5 and tilt_r < 0.5
        if ctrl == 0.0:
            assert abs(gap_mm) < 0.5, f"Expected ~0 mm at ctrl=0, got {gap_mm}"
        if ctrl == 1.0:
            assert abs(gap_mm - 100.0) < 1.5, f"Expected ~100 mm at ctrl=1, got {gap_mm}"


def solve_tcp_ik(m, d, site_id: int, target_pos: np.ndarray, target_mat: np.ndarray, q_init: np.ndarray) -> np.ndarray:
    """Damped least-squares IK for the 6 arm joints keeping gripper fixed."""
    d_ik = mujoco.MjData(m)
    d_ik.qpos[:] = d.qpos[:]
    d_ik.qpos[:6] = q_init
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    for _ in range(400):
        mujoco.mj_kinematics(m, d_ik)
        mujoco.mj_comPos(m, d_ik)
        err_p = target_pos - d_ik.site_xpos[site_id]
        R_cur = d_ik.site_xmat[site_id].reshape(3, 3)
        err_r = Rotation.from_matrix(target_mat @ R_cur.T).as_rotvec()
        err = np.concatenate([err_p, 0.3 * err_r])
        if np.linalg.norm(err_p) < 5e-5 and np.linalg.norm(err_r) < 5e-4:
            break
        mujoco.mj_jacSite(m, d_ik, jacp, jacr, site_id)
        J = np.vstack([jacp[:, :6], 0.3 * jacr[:, :6]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), err)
        d_ik.qpos[:6] = np.clip(d_ik.qpos[:6] + 0.5 * dq, m.jnt_range[:6, 0], m.jnt_range[:6, 1])
    mujoco.mj_kinematics(m, d_ik)
    pos_err_mm = float(np.linalg.norm(target_pos - d_ik.site_xpos[site_id]) * 1000.0)
    rot_err_deg = rot_angle_deg(target_mat, d_ik.site_xmat[site_id].reshape(3, 3))
    print(f"    IK target={np.round(target_pos, 3)} -> pos_err={pos_err_mm:.4f} mm, rot_err={rot_err_deg:.4f} deg")
    assert pos_err_mm < 1.0 and rot_err_deg < 1.0, f"IK failed: {pos_err_mm} mm, {rot_err_deg} deg"
    return d_ik.qpos[:6].copy()


def run_grasp_and_renders() -> None:
    print("\n=== 3. Dynamic Tabletop Grasp Verification & Rendering ===")
    m = mujoco.MjModel.from_xml_path(str(ROOT / "scene_pro630_f100.xml"))
    d = mujoco.MjData(m)
    tcp_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "f100/tcp")
    cube_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "blue_cube")

    # Start from ready_tabletop keyframe
    mujoco.mj_resetDataKeyframe(m, d, 2)
    mujoco.mj_forward(m, d)

    # Desired top-down grasp orientation for TCP:
    # TCP +Z points straight DOWN (world -Z), matching q_seed=[0, 30, 80, -20, -90, 0] deg
    R_down = np.array([
        [0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ])

    q_seed = np.deg2rad([0.0, 30.0, 80.0, -20.0, -90.0, 0.0])
    cube_xy = np.array([0.30, 0.088])
    q_pre = solve_tcp_ik(m, d, tcp_id, np.array([cube_xy[0], cube_xy[1], 0.11]), R_down, q_seed)
    q_grasp = solve_tcp_ik(m, d, tcp_id, np.array([cube_xy[0], cube_xy[1], 0.017]), R_down, q_pre)
    q_lift = solve_tcp_ik(m, d, tcp_id, np.array([cube_xy[0], cube_xy[1], 0.15]), R_down, q_grasp)

    renderer = mujoco.Renderer(m, height=960, width=1280)

    def save_cam(cam_name: str, out_name: str, show_collision: bool = False) -> None:
        opt = mujoco.MjvOption()
        if show_collision:
            opt.geomgroup[1] = 0
            opt.geomgroup[3] = 1
        renderer.update_scene(d, camera=cam_name, scene_option=opt)
        Image.fromarray(renderer.render()).save(RENDERS / out_name)

    # Render upright closed & upright open across elevated & extra camera angles
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    save_cam("cam_iso", "01_upright_iso.png")
    save_cam("cam_front", "02_upright_front.png")
    save_cam("cam_side", "03_upright_side.png")
    save_cam("cam_iso", "04_collision_geoms.png", show_collision=True)
    save_cam("cam_back_iso", "10_back_iso.png")
    save_cam("cam_top", "11_top_view.png")
    save_cam("cam_workspace", "12_workspace_view.png")

    # Close-up renders of flange + F100 using a free camera centered on F100 base
    flange_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "flange")
    f100_cam = mujoco.MjvCamera()
    f100_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    f100_cam.lookat[:] = 0.5 * (d.site_xpos[flange_id] + d.site_xpos[tcp_id])
    f100_cam.distance = 0.30
    f100_cam.azimuth = 145.0
    f100_cam.elevation = -10.0

    # Upright open render
    mujoco.mj_resetDataKeyframe(m, d, 1)
    mujoco.mj_forward(m, d)
    renderer.update_scene(d, camera=f100_cam)
    Image.fromarray(renderer.render()).save(RENDERS / "05_f100_closeup_open.png")

    # Upright closed render
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    renderer.update_scene(d, camera=f100_cam)
    Image.fromarray(renderer.render()).save(RENDERS / "06_f100_closeup_closed.png")

    # Now execute smooth dynamic pick-and-lift sequence
    mujoco.mj_resetDataKeyframe(m, d, 2)
    d.ctrl[:6] = q_pre
    d.ctrl[6] = 0.65  # ~65 mm open
    for _ in range(400):
        mujoco.mj_step(m, d)
    save_cam("cam_iso", "07_grasp_pregrasp.png")

    # Descend smoothly
    for k in range(300):
        a = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / 300))
        d.ctrl[:6] = (1 - a) * q_pre + a * q_grasp
        mujoco.mj_step(m, d)
    for _ in range(150):
        mujoco.mj_step(m, d)
    z_before = float(d.xpos[cube_id, 2])
    save_cam("cam_iso", "08_grasp_at_cube.png")
    save_cam("cam_wrist", "13_wrist_at_cube.png")

    # Close F100 onto 30 mm cube (target 0.10 -> 10 mm so force-limited pads clamp the 30 mm cube)
    d.ctrl[6] = 0.10
    for _ in range(300):
        mujoco.mj_step(m, d)

    # Lift smoothly +133 mm
    for k in range(400):
        a = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / 400))
        d.ctrl[:6] = (1 - a) * q_grasp + a * q_lift
        mujoco.mj_step(m, d)
    for _ in range(300):
        mujoco.mj_step(m, d)
    z_after = float(d.xpos[cube_id, 2])
    dz_mm = (z_after - z_before) * 1000.0
    print(f"  Cube Z before lift = {z_before*1000:.2f} mm, after lift & hold = {z_after*1000:.2f} mm (lift = +{dz_mm:.2f} mm)")
    save_cam("cam_iso", "09_grasp_lifted.png")
    renderer.close()

    assert dz_mm > 100.0, f"Cube was not lifted cleanly (dz={dz_mm:.2f} mm)"
    print("  ALL VALIDATION CHECKS PASSED!")


if __name__ == "__main__":
    test_arm_fk_and_mass()
    test_f100_stroke()
    run_grasp_and_renders()
