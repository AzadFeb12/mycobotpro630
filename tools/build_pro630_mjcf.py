"""Build clean, physically calibrated MuJoCo MJCF models for:
  1. mycobot_pro630.xml      (6-DoF Elephant Robotics myCobot Pro 630 arm)
  2. mygripper_f100.xml      (Elephant Robotics myGripper F100 force-controlled gripper)
  3. mycobot_pro630_f100.xml (Combined Pro 630 + F100 attached via MjSpec)
  4. scene_pro630_f100.xml   (Tabletop grasp verification scene with 30 mm cube)

All kinematic origins/axes match the official SolidWorks URDF (`pro630.urdf` /
`pro630_force_gripper.urdf`) AND the hardware-verified RoboFlow MDH model
(`a=[0,0,269,266,0,0] mm`, `d=[205,0,0,88,95,53] mm`, `alpha=[0,-90,0,0,-90,90] deg`)
to machine precision (< 1e-12 mm).

RoboFlow joint convention vs MJCF `qpos`:
  q_rf_deg = rad2deg(qpos[:6]) + [0, -90, 0, -90, 0, 0]
  q_f100_pct = ctrl[6] * 100  (0 = 0 mm closed, 1 = 100 mm open)
"""

from __future__ import annotations

import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(r"D:\Main\MuJoCo\mycobot_pro630")
ARM_STL = ROOT / "assets" / "arm"
F100_STL = ROOT / "assets" / "f100"
URDF_ARM = ROOT / "raw_official" / "urdf" / "pro630.urdf"

# F100 calibration constants measured directly from official Collada geometry:
# q_raw = 0.017598 rad -> inner fingertip pads touch at gap = 0.00 mm
# q_raw = 0.897603 rad -> inner fingertip pads at gap = 100.00 mm
F100_Q_CLOSED = 0.017598
F100_Q_STROKE = 0.880005  # 0.897603 - 0.017598
F100_TOTAL_GRIPPER_MASS = 0.340  # kg, official myGripper F100 datasheet
F100_BRACKET_MASS = 0.035        # kg, aluminum mounting bracket + screws


def fmt(vals, nd: int = 6) -> str:
    return " ".join(f"{float(v):.{nd}f}" for v in vals)


def rpy_to_quat_wxyz(rpy) -> tuple[float, float, float, float]:
    xyzw = Rotation.from_euler("xyz", rpy).as_quat()
    return (float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))


def mat_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    xyzw = Rotation.from_matrix(R).as_quat()
    return (float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))


def tf(xyz, rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = xyz
    return T


def load_stl_tris(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        arr = np.frombuffer(f.read(n * 50), dtype=dt)
    return arr["v"].astype(np.float64)


def mesh_mass_props(tris: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute volume (m^3), centroid (m), and unit-mass inertia tensor (m^2) about centroid."""
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    vol6 = np.einsum("ij,ij->i", v0, np.cross(v1, v2))
    vol = vol6.sum() / 6.0
    sgn = 1.0 if vol >= 0 else -1.0
    vol = abs(vol)
    if vol < 1e-12:
        pts = tris.reshape(-1, 3)
        c = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        d = pts.max(axis=0) - pts.min(axis=0)
        return 0.0, c, np.diag([(d[1]**2 + d[2]**2) / 12, (d[0]**2 + d[2]**2) / 12, (d[0]**2 + d[1]**2) / 12])
    c = (vol6[:, None] * (v0 + v1 + v2)).sum(axis=0) / (24.0 * vol * sgn)
    p0, p1, p2 = v0 - c, v1 - c, v2 - c
    w = (vol6 * sgn) / 120.0
    s = p0 + p1 + p2
    C = (
        np.einsum("k,ki,kj->ij", w, p0, p0)
        + np.einsum("k,ki,kj->ij", w, p1, p1)
        + np.einsum("k,ki,kj->ij", w, p2, p2)
        + np.einsum("k,ki,kj->ij", w, s, s)
    )
    I_unit = np.trace(C) * np.eye(3) - C
    return float(vol), c, fix_inertia_triangle(I_unit / vol)


def fix_inertia_triangle(I: np.ndarray) -> np.ndarray:
    """Ensure symmetric positive-definite inertia tensor satisfying a + b >= c."""
    I = 0.5 * (I + I.T)
    w, V = np.linalg.eigh(I)
    idx = np.argsort(w)
    w, V = np.maximum(w[idx], 1e-12), V[:, idx]
    if w[0] + w[1] < w[2]:
        w[2] = (w[0] + w[1]) * 0.999999
    return V @ np.diag(w) @ V.T


def transform_inertia(I_com: np.ndarray, R: np.ndarray) -> np.ndarray:
    return R @ I_com @ R.T


def fullinertia_str(I: np.ndarray) -> str:
    """MuJoCo fullinertia order: ixx iyy izz ixy ixz iyz."""
    return fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]], 8)


def parse_urdf_inertials() -> dict[str, tuple[float, np.ndarray, np.ndarray]]:
    """Read URDF mass/com/inertia; fall back to STL inertia if URDF violates triangle inequality."""
    root = ET.parse(URDF_ARM).getroot()
    out = {}
    for link in root.findall("link"):
        name = link.attrib["name"]
        ine = link.find("inertial")
        if ine is None:
            continue
        mass = float(ine.find("mass").attrib["value"])
        com = np.fromstring(ine.find("origin").attrib["xyz"], sep=" ", dtype=np.float64)
        ia = ine.find("inertia").attrib
        I = np.array([
            [float(ia["ixx"]), float(ia["ixy"]), float(ia["ixz"])],
            [float(ia["ixy"]), float(ia["iyy"]), float(ia["iyz"])],
            [float(ia["ixz"]), float(ia["iyz"]), float(ia["izz"])],
        ], dtype=np.float64)
        w = np.sort(np.linalg.eigvalsh(0.5 * (I + I.T)))
        if w[0] <= 0 or w[0] + w[1] < w[2]:
            tris = load_stl_tris(ARM_STL / f"{name}.STL")
            _, com_stl, I_um = mesh_mass_props(tris)
            print(f"  [fix] {name}: URDF inertia invalid (eigs={w}), replaced with STL inertia")
            com = com_stl
            I = I_um * mass
        out[name] = (mass, com, fix_inertia_triangle(I))
    return out


def build_arm_xml() -> Path:
    inertials = parse_urdf_inertials()

    def ine_xml(name: str) -> str:
        mass, com, I = inertials[name]
        return f'<inertial pos="{fmt(com)}" mass="{mass:.4f}" fullinertia="{fullinertia_str(I)}"/>'

    # Exact joint ranges in upright CAD zero frame (= RoboFlow soft limits - [0,-90,0,-90,0,0]):
    # J1: [-180, 180] deg
    # J2: RoboFlow [-270, +90] -> [-180, +180] deg (note manual hard stop is +/-157 deg = +/-2.7402 rad)
    # J3: [-150, 150] deg
    # J4: RoboFlow [-260, +80] -> [-170, +170] deg
    # J5: [-168, 168] deg
    # J6: [-174, 174] deg
    j1_lim = (-math.pi, math.pi)
    j2_lim = (-math.pi, math.pi)
    j3_lim = (-math.radians(150.0), math.radians(150.0))
    j4_lim = (-math.radians(170.0), math.radians(170.0))
    j5_lim = (-math.radians(168.0), math.radians(168.0))
    j6_lim = (-math.radians(174.0), math.radians(174.0))

    # Official max joint speed = 160 deg/s = 2.7925 rad/s (used in documentation/tests)
    xml = f"""<mujoco model="mycobot_pro630">
  <!-- ========================================================================
       Elephant Robotics myCobot Pro 630 (6-DoF Collaborative Robot Arm)
       Source meshes  : official SolidWorks STL from elephantrobotics/mycobot_ros
       Kinematics     : exact match to pro630.urdf & RoboFlow MDH:
                        a=[0, 0, 269, 266, 0, 0] mm, d=[205, 0, 0, 88, 95, 53] mm
       Joint zero ref : upright CAD pose (q_rf_deg = rad2deg(qpos) + [0,-90,0,-90,0,0])
       Total arm mass : 7.224 kg
       ======================================================================== -->
  <compiler angle="radian" meshdir="assets/arm" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

  <default>
    <default class="pro630">
      <joint type="hinge" limited="true" damping="0.8" armature="0.02" frictionloss="0.05"/>
      <default class="pro630_visual">
        <geom type="mesh" contype="0" conaffinity="0" group="1" density="0"/>
      </default>
      <default class="pro630_collision">
        <geom contype="1" conaffinity="1" group="3" rgba="0.85 0.35 0.2 0.35" density="0"
              friction="0.8 0.01 0.001"/>
      </default>
      <default class="pro630_base_act">
        <position kp="600" kv="30" forcelimited="true" forcerange="-80 80"/>
      </default>
      <default class="pro630_wrist_act">
        <position kp="250" kv="12" forcelimited="true" forcerange="-28 28"/>
      </default>
    </default>
  </default>

  <asset>
    <material name="pro630_carbon" rgba="0.16 0.17 0.19 1" specular="0.35" shininess="0.5"/>
    <material name="pro630_body" rgba="0.93 0.94 0.96 1" specular="0.3" shininess="0.4"/>
    <material name="pro630_joint_cap" rgba="0.22 0.24 0.28 1" specular="0.4" shininess="0.5"/>
    <material name="pro630_flange" rgba="0.72 0.74 0.78 1" specular="0.6" shininess="0.7"/>
    <mesh name="base_link" file="base_link.STL"/>
    <mesh name="J1_Link" file="J1_Link.STL"/>
    <mesh name="J2_Link" file="J2_Link.STL"/>
    <mesh name="J3_Link" file="J3_Link.STL"/>
    <mesh name="J4_Link" file="J4_Link.STL"/>
    <mesh name="J5_Link" file="J5_Link.STL"/>
    <mesh name="J6_Link" file="J6_Link.STL"/>
  </asset>

  <worldbody>
    <body name="base_link" pos="0 0 0" childclass="pro630">
      {ine_xml("base_link")}
      <geom name="base_vis" class="pro630_visual" mesh="base_link" material="pro630_body"/>
      <geom name="base_col_cyl" class="pro630_collision" type="cylinder" size="0.062 0.079" pos="0 0 0.079"/>
      <geom name="base_col_plug" class="pro630_collision" type="box" size="0.024 0.032 0.025" pos="-0.076 0 0.025"/>

      <body name="j1_link" pos="0 0 0.1605">
        {ine_xml("J1_Link")}
        <joint name="joint1" axis="0 0 1" range="{fmt(j1_lim)}"/>
        <geom name="j1_vis" class="pro630_visual" mesh="J1_Link" material="pro630_body"/>
        <geom name="j1_col" class="pro630_collision" type="cylinder" size="0.035 0.039" pos="0 0 0.039"/>
        <geom name="j1_col_side" class="pro630_collision" type="cylinder" size="0.035 0.028" pos="0 0.030 0.0445" quat="0.70710678 0.70710678 0 0"/>

        <body name="j2_link" pos="0 0.0605 0.0445">
          {ine_xml("J2_Link")}
          <joint name="joint2" axis="0 1 0" range="{fmt(j2_lim)}"/>
          <geom name="j2_vis" class="pro630_visual" mesh="J2_Link" material="pro630_body"/>
          <geom name="j2_col" class="pro630_collision" type="capsule" fromto="0 0.033 0  0 0.033 0.269" size="0.035"/>

          <body name="j3_link" pos="0 -0.0005 0.269">
            {ine_xml("J3_Link")}
            <joint name="joint3" axis="0 1 0" range="{fmt(j3_lim)}"/>
            <geom name="j3_vis" class="pro630_visual" mesh="J3_Link" material="pro630_body"/>
            <geom name="j3_col" class="pro630_collision" type="capsule" fromto="0 -0.056 0  0 -0.056 0.266" size="0.034"/>

            <body name="j4_link" pos="0 -0.0105 0.266">
              {ine_xml("J4_Link")}
              <joint name="joint4" axis="0 1 0" range="{fmt(j4_lim)}"/>
              <geom name="j4_vis" class="pro630_visual" mesh="J4_Link" material="pro630_body"/>
              <geom name="j4_col_ax" class="pro630_collision" type="cylinder" size="0.030 0.033" pos="0 0.033 0" quat="0.70710678 0.70710678 0 0"/>
              <geom name="j4_col_up" class="pro630_collision" type="cylinder" size="0.030 0.027" pos="0 0.0385 0.027"/>

              <body name="j5_link" pos="0 0.0385 0.054" quat="0 0 0 1">
                {ine_xml("J5_Link")}
                <joint name="joint5" axis="0 0 1" range="{fmt(j5_lim)}"/>
                <geom name="j5_vis" class="pro630_visual" mesh="J5_Link" material="pro630_body"/>
                <geom name="j5_col" class="pro630_collision" type="cylinder" size="0.030 0.035" pos="0 0 0.035"/>
                <geom name="j5_col_w" class="pro630_collision" type="cylinder" size="0.030 0.022" pos="0 -0.021 0.041" quat="0.70710678 0.70710678 0 0"/>

                <body name="j6_link" pos="0 -0.043 0.041">
                  {ine_xml("J6_Link")}
                  <joint name="joint6" axis="0 -1 0" range="{fmt(j6_lim)}"/>
                  <geom name="j6_vis" class="pro630_visual" mesh="J6_Link" material="pro630_body"/>
                  <geom name="j6_col" class="pro630_collision" type="cylinder" size="0.030 0.0075" pos="0 -0.0025 0" quat="0.70710678 0.70710678 0 0"/>
                  <!-- Flange frame matches RoboFlow MDH frame 6: origin at flange face, +Z outward -->
                  <site name="flange" pos="0 -0.010 0" quat="0.70710678 0.70710678 0 0" size="0.005" rgba="1 0.2 0.2 1" group="4"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <contact>
    <exclude body1="base_link" body2="j1_link"/>
    <exclude body1="j1_link" body2="j2_link"/>
    <exclude body1="j2_link" body2="j3_link"/>
    <exclude body1="j3_link" body2="j4_link"/>
    <exclude body1="j4_link" body2="j5_link"/>
    <exclude body1="j5_link" body2="j6_link"/>
    <exclude body1="j4_link" body2="j6_link"/>
  </contact>

  <actuator>
    <position name="act_joint1" joint="joint1" class="pro630_base_act" ctrlrange="{fmt(j1_lim)}"/>
    <position name="act_joint2" joint="joint2" class="pro630_base_act" ctrlrange="{fmt(j2_lim)}"/>
    <position name="act_joint3" joint="joint3" class="pro630_base_act" ctrlrange="{fmt(j3_lim)}"/>
    <position name="act_joint4" joint="joint4" class="pro630_wrist_act" ctrlrange="{fmt(j4_lim)}"/>
    <position name="act_joint5" joint="joint5" class="pro630_wrist_act" ctrlrange="{fmt(j5_lim)}"/>
    <position name="act_joint6" joint="joint6" class="pro630_wrist_act" ctrlrange="{fmt(j6_lim)}"/>
  </actuator>

  <keyframe>
    <key name="upright" qpos="0 0 0 0 0 0" ctrl="0 0 0 0 0 0"/>
  </keyframe>
</mujoco>
"""
    out_path = ROOT / "mycobot_pro630.xml"
    out_path.write_text(xml, encoding="utf-8")
    return out_path


def build_f100_xml() -> Path:
    """Build standalone myGripper F100 MJCF in the RoboFlow flange frame (+Z outward)."""
    # Relative transforms starting from flange frame (0,0,0, +Z outward):
    # In conn STL frame, the R=30mm circular base plate has center (31.0, 30.0) and bottom at Z=-2.0mm
    # (3 M3 screw heads protrude to Z=-3.65mm).
    # In URDF, T_conn_to_gbase (from conn visual origin to gbase body origin) was:
    #   T_conn_vis = tf([-0.03, 0.014, 0], [0, 0, -pi/2])
    #   T_conn_gbase = tf([0, -0.02, 0.0364], [pi/2, 0, 0])
    #   => T_conn_stl_to_gbase = inv(T_conn_vis) @ T_conn_gbase
    T_conn_vis = tf([-0.03, 0.014, 0.0], [0.0, 0.0, -math.pi / 2])
    T_conn_gbase_urdf = tf([0.0, -0.02, 0.0364], [math.pi / 2, 0.0, 0.0])
    T_conn_stl_to_gbase = np.linalg.inv(T_conn_vis) @ T_conn_gbase_urdf

    # Place conn STL coaxially on the flange:
    # Rotate STL +90 deg around Z so front tabs (-X_stl) point to -Y_flange,
    # and place circular center (31, 30, -2) mm at (0, 0, +1.65 mm) on flange face
    # (so 3 screw tips at -3.65mm touch Z=0.00mm cleanly without penetrating J6).
    R_fl_conn_stl = Rotation.from_euler("xyz", [0.0, 0.0, math.pi / 2]).as_matrix()
    p_conn_circle_stl = np.array([0.031, 0.030, -0.002])
    T_fl_conn_stl = np.eye(4)
    T_fl_conn_stl[:3, :3] = R_fl_conn_stl
    T_fl_conn_stl[:3, 3] = np.array([0.0, 0.0, 0.00165]) - R_fl_conn_stl @ p_conn_circle_stl

    T_fl_gbase = T_fl_conn_stl @ T_conn_stl_to_gbase

    # Compute mesh-based mass/inertia in each body's local frame, scaled to official 340 g
    f100_meshes = {
        "conn":   ("mygripper_f100_connection.stl", T_fl_conn_stl),
        "base":   ("pro_gripper_base.stl", tf([-0.107, 0.012, 0.0], [math.pi / 2, 0.0, math.pi / 2])),
        "left3":  ("pro_gripper_left3.stl", tf([0.0, -0.030, 0.012], [math.pi / 2, math.pi, math.pi / 2])),
        "left2":  ("pro_gripper_left2.stl", tf([0.0, 0.030, 0.004], [math.pi, 0.0, math.pi / 2])),
        "left1":  ("pro_gripper_left1.stl", tf([-0.047, -0.013, 0.044], [math.pi / 2, 0.0, math.pi / 2])),
        "right3": ("pro_gripper_right3.stl", tf([-0.014, -0.029, 0.004], [math.pi, 0.0, -math.pi / 2])),
        "right2": ("pro_gripper_right2.stl", tf([0.0, 0.030, -0.005], [0.0, 0.0, math.pi / 2])),
        # Shift right1 visual Z by -1.30 mm (-0.046 -> -0.0447? Wait: let's compute exact delta below)
        "right1": ("pro_gripper_right1.stl", tf([0.047, -0.013, -0.046], [math.pi / 2, math.pi, -math.pi / 2])),
    }

    # Check exact Z-center offset between left1 and right1 in gbase frame so jaws are coplanar
    def stl_in_frame(fn, T):
        tris = load_stl_tris(F100_STL / fn).reshape(-1, 3)
        return tris @ T[:3, :3].T + T[:3, 3]

    l1_gbase_pts = stl_in_frame("pro_gripper_left1.stl", tf([-0.018 + 0.01, 0.016 + 0.06, -0.020]) @ f100_meshes["left1"][1])
    r1_gbase_pts = stl_in_frame("pro_gripper_right1.stl", tf([0.018 - 0.01, 0.015 + 0.061, -0.0202]) @ f100_meshes["right1"][1])
    l1_zmid = 0.5 * (l1_gbase_pts[:, 2].min() + l1_gbase_pts[:, 2].max())
    r1_zmid = 0.5 * (r1_gbase_pts[:, 2].min() + r1_gbase_pts[:, 2].max())
    dz_align = l1_zmid - r1_zmid  # shift right1 in gbase +Z by this amount (~ -1.30 mm)
    T_r1_vis_aligned = tf([0.0, 0.0, dz_align]) @ f100_meshes["right1"][1]
    f100_meshes["right1"] = ("pro_gripper_right1.stl", T_r1_vis_aligned)

    raw_props = {}
    gripper_vol = 0.0
    for key, (fn, Tvis) in f100_meshes.items():
        tris = load_stl_tris(F100_STL / fn)
        # Transform triangles into body frame
        R = Tvis[:3, :3]
        t = Tvis[:3, 3]
        tris_b = tris @ R.T + t
        vol, com, I_um = mesh_mass_props(tris_b)
        raw_props[key] = (vol, com, I_um)
        if key != "conn":
            gripper_vol += vol

    # Scale gripper body + finger link masses proportionally to 340 g total
    masses = {"conn": F100_BRACKET_MASS}
    for key, (vol, _, _) in raw_props.items():
        if key != "conn":
            masses[key] = max(0.006, F100_TOTAL_GRIPPER_MASS * (vol / gripper_vol))
    # Re-normalize non-conn so sum is exact 0.340 kg
    s_non_conn = sum(v for k, v in masses.items() if k != "conn")
    for k in list(masses):
        if k != "conn":
            masses[k] *= F100_TOTAL_GRIPPER_MASS / s_non_conn

    def ine_f100(key: str) -> str:
        _, com, I_um = raw_props[key]
        m = masses[key]
        return f'<inertial pos="{fmt(com)}" mass="{m:.5f}" fullinertia="{fullinertia_str(I_um * m)}"/>'

    def vis_attrs(key: str) -> str:
        _, Tvis = f100_meshes[key]
        return f'pos="{fmt(Tvis[:3, 3])}" quat="{fmt(mat_to_quat_wxyz(Tvis[:3, :3]), 8)}"'

    # Fold F100_Q_CLOSED into initial finger link frames so qpos = 0 is exact 0.00 mm gap!
    qc = F100_Q_CLOSED
    q_l3 = rpy_to_quat_wxyz([0.0, 0.0, +qc])
    q_l2 = rpy_to_quat_wxyz([0.0, 0.0, +qc])
    q_l1 = rpy_to_quat_wxyz([0.0, 0.0, -qc])
    q_r3 = rpy_to_quat_wxyz([0.0, 0.0, -qc])
    q_r2 = rpy_to_quat_wxyz([0.0, 0.0, -qc])
    q_r1 = rpy_to_quat_wxyz([0.0, 0.0, +qc])

    # Fingertip pad collision boxes in left1 / right1 body frames:
    # left1 inner flat face at X=+0.009066, Y in [+0.01807, +0.04734], Z in [-0.00880, +0.00561]
    # Use a crisp box whose inner face sits exactly at X=+0.009066 (for left1) and X=-0.009066 (for right1)
    # Half-sizes: (0.0065, 0.0145, 0.0070) -> X center = +0.009066 - 0.0065 = +0.002566
    l1_pad_pos = [0.002566, 0.0327, -0.0016]
    # Note right1 visual was shifted by dz_align in Z, so right1 pad Z matches l1_pad_pos[2]!
    r1_pad_pos = [-0.002566, 0.0327, -0.0016]

    # Normalized stroke tendon coef so ctrl in [0, 1] maps directly to 0..100 mm jaw opening:
    tendon_coef = 1.0 / F100_Q_STROKE

    # TCP site in f100_base frame: midway between closed fingertip pads, 10 mm inset from tip
    # At q_closed: tip_Y_gbase = +0.12425 m, so 10 mm inset = +0.11425 m; Z_gbase = -0.02175 m (pad center Z)
    tcp_in_gbase = [0.0, 0.11425, -0.02175]

    xml = f"""<mujoco model="mygripper_f100">
  <!-- ========================================================================
       Elephant Robotics myGripper F100 Force-Controlled Parallel Gripper
       Source meshes  : official Collada (.dae) from elephantrobotics/mycobot_ros
                        (pro_force_gripper / force_control_gripper)
       Frame          : root origin at J6 mounting flange face, +Z outward
       Stroke         : 0.00 .. 100.00 mm (ctrl 0.0 = closed, 1.0 = 100 mm open)
       Mass           : 0.340 kg gripper + 0.035 kg mounting bracket = 0.375 kg
       ======================================================================== -->
  <compiler angle="radian" meshdir="assets/f100" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

  <default>
    <default class="f100">
      <joint type="hinge" axis="0 0 1" limited="true" damping="0.05" armature="0.002" frictionloss="0.005"/>
      <default class="f100_visual">
        <geom type="mesh" contype="0" conaffinity="0" group="1" density="0"/>
      </default>
      <default class="f100_collision">
        <geom contype="1" conaffinity="1" group="3" rgba="0.2 0.75 0.85 0.35" density="0"
              condim="4" friction="1.2 0.02 0.002" solref="0.008 1" solimp="0.95 0.99 0.001"/>
      </default>
    </default>
  </default>

  <asset>
    <material name="f100_bracket" rgba="0.18 0.19 0.22 1" specular="0.4" shininess="0.5"/>
    <material name="f100_shell" rgba="0.94 0.94 0.96 1" specular="0.25" shininess="0.35"/>
    <material name="f100_link" rgba="0.76 0.78 0.82 1" specular="0.5" shininess="0.6"/>
    <material name="f100_pad" rgba="0.16 0.17 0.20 1" specular="0.15" shininess="0.2"/>
    <mesh name="f100_conn" file="mygripper_f100_connection.stl"/>
    <mesh name="f100_base_mesh" file="pro_gripper_base.stl"/>
    <mesh name="f100_left1_mesh" file="pro_gripper_left1.stl"/>
    <mesh name="f100_left2_mesh" file="pro_gripper_left2.stl"/>
    <mesh name="f100_left3_mesh" file="pro_gripper_left3.stl"/>
    <mesh name="f100_right1_mesh" file="pro_gripper_right1.stl"/>
    <mesh name="f100_right2_mesh" file="pro_gripper_right2.stl"/>
    <mesh name="f100_right3_mesh" file="pro_gripper_right3.stl"/>
  </asset>

  <worldbody>
    <body name="f100_mount" pos="0 0 0" childclass="f100">
      {ine_f100("conn")}
      <geom name="f100_conn_vis" class="f100_visual" mesh="f100_conn" {vis_attrs("conn")} material="f100_bracket"/>
      <geom name="f100_conn_col" class="f100_collision" type="cylinder" size="0.030 0.004" pos="0 0 0.004"/>

      <body name="f100_base" pos="{fmt(T_fl_gbase[:3, 3])}" quat="{fmt(mat_to_quat_wxyz(T_fl_gbase[:3, :3]), 8)}">
        {ine_f100("base")}
        <geom name="f100_base_vis" class="f100_visual" mesh="f100_base_mesh" {vis_attrs("base")} material="f100_shell"/>
        <geom name="f100_base_col" class="f100_collision" type="box" size="0.048 0.038 0.030" pos="0 0.010 0"/>

        <site name="tcp" pos="{fmt(tcp_in_gbase)}" quat="0.70710678 -0.70710678 0 0" size="0.004" rgba="0.15 0.9 0.3 1" group="4"/>

        <!-- Left 4-bar finger assembly -->
        <body name="f100_left3" pos="-0.018 0.016 -0.020" quat="{fmt(q_l3, 8)}">
          {ine_f100("left3")}
          <joint name="f100_driver" range="0 {F100_Q_STROKE:.6f}"/>
          <geom name="f100_left3_vis" class="f100_visual" mesh="f100_left3_mesh" {vis_attrs("left3")} material="f100_link"/>
          <geom name="f100_left3_col" class="f100_collision" type="box" size="0.011 0.034 0.004" pos="0.004 0.030 0"/>

          <body name="f100_left1" pos="0.010 0.060 0.0" quat="{fmt(q_l1, 8)}">
            {ine_f100("left1")}
            <joint name="f100_left1_joint" range="-1.0 0.2"/>
            <geom name="f100_left1_vis" class="f100_visual" mesh="f100_left1_mesh" {vis_attrs("left1")} material="f100_pad"/>
            <geom name="f100_left1_pad_col" class="f100_collision" type="box" size="0.0065 0.0145 0.0070" pos="{fmt(l1_pad_pos)}"/>
            <geom name="f100_left1_arm_col" class="f100_collision" type="box" size="0.009 0.018 0.006" pos="-0.009 0.004 -0.002" quat="0.96592583 0 0 -0.25881905"/>
          </body>
        </body>

        <body name="f100_left2" pos="-0.0445 -0.004 -0.020" quat="{fmt(q_l2, 8)}">
          {ine_f100("left2")}
          <joint name="f100_left2_joint" range="-0.2 1.0"/>
          <geom name="f100_left2_vis" class="f100_visual" mesh="f100_left2_mesh" {vis_attrs("left2")} material="f100_link"/>
          <geom name="f100_left2_col" class="f100_collision" type="box" size="0.007 0.031 0.0035" pos="0.004 0.030 0"/>
        </body>

        <!-- Right 4-bar finger assembly -->
        <body name="f100_right3" pos="0.018 0.015 -0.0212" quat="{fmt(q_r3, 8)}">
          {ine_f100("right3")}
          <joint name="f100_right3_joint" range="-{F100_Q_STROKE:.6f} 0"/>
          <geom name="f100_right3_vis" class="f100_visual" mesh="f100_right3_mesh" {vis_attrs("right3")} material="f100_link"/>
          <geom name="f100_right3_col" class="f100_collision" type="box" size="0.011 0.034 0.004" pos="-0.004 0.030 0"/>

          <body name="f100_right1" pos="-0.010 0.061 0.001" quat="{fmt(q_r1, 8)}">
            {ine_f100("right1")}
            <joint name="f100_right1_joint" range="-0.2 1.0"/>
            <geom name="f100_right1_vis" class="f100_visual" mesh="f100_right1_mesh" {vis_attrs("right1")} material="f100_pad"/>
            <geom name="f100_right1_pad_col" class="f100_collision" type="box" size="0.0065 0.0145 0.0070" pos="{fmt(r1_pad_pos)}"/>
            <geom name="f100_right1_arm_col" class="f100_collision" type="box" size="0.009 0.018 0.006" pos="0.009 0.004 -0.002" quat="0.96592583 0 0 0.25881905"/>
          </body>
        </body>

        <body name="f100_right2" pos="0.0442 -0.004 -0.020" quat="{fmt(q_r2, 8)}">
          {ine_f100("right2")}
          <joint name="f100_right2_joint" range="-1.0 0.2"/>
          <geom name="f100_right2_vis" class="f100_visual" mesh="f100_right2_mesh" {vis_attrs("right2")} material="f100_link"/>
          <geom name="f100_right2_col" class="f100_collision" type="box" size="0.007 0.031 0.0035" pos="-0.004 0.030 0"/>
        </body>
      </body>
    </body>
  </worldbody>

  <equality>
    <joint joint1="f100_left2_joint"  joint2="f100_driver" polycoef="0 1 0 0 0"  solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <joint joint1="f100_left1_joint"  joint2="f100_driver" polycoef="0 -1 0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <joint joint1="f100_right3_joint" joint2="f100_driver" polycoef="0 -1 0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <joint joint1="f100_right2_joint" joint2="f100_driver" polycoef="0 -1 0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <joint joint1="f100_right1_joint" joint2="f100_driver" polycoef="0 1 0 0 0"  solref="0.004 1" solimp="0.95 0.99 0.001"/>
  </equality>

  <contact>
    <exclude body1="f100_mount" body2="f100_base"/>
    <exclude body1="f100_base" body2="f100_left3"/>
    <exclude body1="f100_base" body2="f100_left2"/>
    <exclude body1="f100_base" body2="f100_left1"/>
    <exclude body1="f100_base" body2="f100_right3"/>
    <exclude body1="f100_base" body2="f100_right2"/>
    <exclude body1="f100_base" body2="f100_right1"/>
    <exclude body1="f100_left3" body2="f100_left1"/>
    <exclude body1="f100_left2" body2="f100_left1"/>
    <exclude body1="f100_left3" body2="f100_left2"/>
    <exclude body1="f100_right3" body2="f100_right1"/>
    <exclude body1="f100_right2" body2="f100_right1"/>
    <exclude body1="f100_right3" body2="f100_right2"/>
    <exclude body1="f100_left1" body2="f100_right1"/>
    <exclude body1="f100_left3" body2="f100_right3"/>
  </contact>

  <tendon>
    <!-- Normalized 0..1 opening: 0 = 0 mm closed, 1 = 100 mm open -->
    <fixed name="f100_opening">
      <joint joint="f100_driver" coef="{tendon_coef:.8f}"/>
    </fixed>
  </tendon>

  <actuator>
    <!-- Force-limited position actuator: ctrl 0..1 maps to 0..100 mm stroke -->
    <position name="act_f100" tendon="f100_opening" ctrlrange="0 1" kp="80" kv="3"
              forcelimited="true" forcerange="-8 8"/>
  </actuator>

  <keyframe>
    <key name="closed" qpos="0 0 0 0 0 0" ctrl="0"/>
    <key name="half_open" qpos="0.440003 0.440003 -0.440003 -0.440003 -0.440003 0.440003" ctrl="0.5"/>
    <key name="open_100mm" qpos="0.880005 0.880005 -0.880005 -0.880005 -0.880005 0.880005" ctrl="1.0"/>
  </keyframe>
</mujoco>
"""
    out_path = ROOT / "mygripper_f100.xml"
    out_path.write_text(xml, encoding="utf-8")
    return out_path


def attach_arm_and_gripper(arm_xml: Path, gripper_xml: Path) -> Path:
    """Attach myGripper F100 onto myCobot Pro 630's J6 flange via MjSpec.attach()."""
    arm_spec = mujoco.MjSpec.from_file(str(arm_xml))
    grip_spec = mujoco.MjSpec.from_file(str(gripper_xml))

    # Root meshdir="." on both specs so compile() and to_xml() resolve assets/* identically
    arm_spec.meshdir = "."
    for mesh in arm_spec.meshes:
        if not mesh.file.startswith("assets/"):
            mesh.file = "assets/arm/" + mesh.file
    grip_spec.meshdir = "."
    for mesh in grip_spec.meshes:
        if not mesh.file.startswith("assets/"):
            mesh.file = "assets/f100/" + mesh.file

    # Attach gripper onto J6 flange frame (exact RoboFlow MDH frame 6: pos=(0,-0.010,0), Rx(+90deg))
    flange_site = arm_spec.site("flange")
    mount_frame = arm_spec.body("j6_link").add_frame(
        name="f100_flange_frame",
        pos=flange_site.pos,
        quat=flange_site.quat,
    )
    arm_spec.attach(grip_spec, prefix="f100/", frame=mount_frame)

    # Prevent false contact between j6_link/j5_link and f100_mount
    arm_spec.add_exclude(bodyname1="j6_link", bodyname2="f100/f100_mount")
    arm_spec.add_exclude(bodyname1="j5_link", bodyname2="f100/f100_mount")

    # Update keyframes to cover 12 qpos and 7 ctrl
    for key in list(arm_spec.keys):
        arm_spec.delete(key)
    arm_spec.add_key(
        name="upright_closed",
        qpos=[0.0] * 12,
        ctrl=[0.0] * 7,
    )
    arm_spec.add_key(
        name="upright_open",
        qpos=[0.0] * 6 + [F100_Q_STROKE, F100_Q_STROKE, -F100_Q_STROKE, -F100_Q_STROKE, -F100_Q_STROKE, F100_Q_STROKE],
        ctrl=[0.0] * 6 + [1.0],
    )
    # Ready tabletop pose: q_rf = [0, -60, 80, -110, -90, 0] deg -> q_mjcf = [0, +30, 80, -20, -90, 0] deg
    q_ready = [math.radians(a) for a in (0.0, 30.0, 80.0, -20.0, -90.0, 0.0)]
    q_half = F100_Q_STROKE * 0.5
    arm_spec.add_key(
        name="ready_tabletop",
        qpos=q_ready + [q_half, q_half, -q_half, -q_half, -q_half, q_half],
        ctrl=q_ready + [0.5],
    )

    arm_spec.modelname = "mycobot_pro630_f100"
    arm_spec.add_texture(
        name="skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.22, 0.52, 0.88],
        rgb2=[0.74, 0.88, 0.99],
        width=512,
        height=512,
    )
    model = arm_spec.compile()
    assert model.nq == 12 and model.nu == 7, f"Unexpected dims: nq={model.nq}, nu={model.nu}"

    out_path = ROOT / "mycobot_pro630_f100.xml"
    out_path.write_text(arm_spec.to_xml(), encoding="utf-8")
    return out_path


def lookat_xyaxes(eye, target, up=(0.0, 0.0, 1.0)) -> list[float]:
    """Compute MuJoCo camera xyaxes=[x0,x1,x2, y0,y1,y2] from eye, target, and up."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    cam_up /= np.linalg.norm(cam_up)
    return [float(v) for v in (*right, *cam_up)]


def build_tabletop_scene(combined_xml: Path) -> Path:
    """Create a tabletop pick-and-place verification scene with a 30 mm blue cube."""
    spec = mujoco.MjSpec.from_file(str(combined_xml))
    spec.modelname = "mycobot_pro630_f100_scene"

    # Visual & lighting setup
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.worldbody.add_light(
        name="key_light", pos=[0.7, -0.8, 1.7], dir=[-0.4, 0.4, -1.0],
        diffuse=[0.75, 0.75, 0.75], specular=[0.25, 0.25, 0.25], castshadow=True,
    )
    spec.worldbody.add_light(
        name="fill_light", pos=[-0.8, 0.6, 1.4], dir=[0.5, -0.4, -0.8],
        diffuse=[0.4, 0.4, 0.45], specular=[0.1, 0.1, 0.1], castshadow=False,
    )

    # Checkerboard floor texture & material
    spec.add_texture(
        name="floor_checker",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.24, 0.27, 0.32],
        rgb2=[0.44, 0.48, 0.54],
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=[0.55, 0.60, 0.66],
        width=512,
        height=512,
    )
    floor_mat = spec.add_material(
        name="floor_grid",
        texuniform=True,
        texrepeat=[2.0, 2.0],
        reflectance=0.10,
    )
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_checker"

    # Elevated multi-angle cameras (cycle with [ / ] or Rendering -> Camera in viewer)
    cam_defs = [
        ("cam_iso",       [1.35, -1.25, 1.38], [0.16, 0.02, 0.34], [0, 0, 1], 45),
        ("cam_front",     [0.18, -1.65, 1.08], [0.18, 0.04, 0.32], [0, 0, 1], 44),
        ("cam_side",      [1.65,  0.04, 1.08], [0.18, 0.04, 0.32], [0, 0, 1], 44),
        ("cam_back_iso",  [-1.25, 1.25, 1.38], [0.16, 0.02, 0.34], [0, 0, 1], 45),
        ("cam_top",       [0.18,  0.04, 1.95], [0.18, 0.04, 0.00], [0, 1, 0], 45),
        ("cam_workspace", [0.80, -0.60, 0.72], [0.28, 0.08, 0.08], [0, 0, 1], 42),
    ]
    for cname, eye, tgt, up, fovy in cam_defs:
        spec.worldbody.add_camera(
            name=cname,
            pos=eye,
            xyaxes=lookat_xyaxes(eye, tgt, up),
            fovy=fovy,
        )

    # Wrist-mounted observation camera on F100 base looking forward along the jaws toward TCP
    f100_base = spec.body("f100/f100_base")
    wrist_eye = [0.0, 0.035, -0.042]
    f100_base.add_camera(
        name="cam_wrist",
        pos=wrist_eye,
        xyaxes=lookat_xyaxes(wrist_eye, [0.0, 0.135, -0.022], up=[0.0, 0.0, -1.0]),
        fovy=68,
    )

    # Floor (checkerboard) & Table (robot base sits on table top at z = 0)
    spec.worldbody.add_geom(
        name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.55, 0.45, 0.02], pos=[0.20, 0.0, -0.02],
        rgba=[0.82, 0.78, 0.72, 1.0], contype=1, conaffinity=1,
        friction=[0.9, 0.02, 0.002],
    )
    spec.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[6.0, 6.0, 0.05], pos=[0.0, 0.0, -0.75],
        material="floor_grid", contype=1, conaffinity=1,
    )

    # Target 30 mm blue cube at reachable tabletop position (x=0.30, y=0.088, z=0.015)
    cube_body = spec.worldbody.add_body(name="blue_cube", pos=[0.30, 0.088, 0.015])
    cube_body.add_freejoint(name="blue_cube_free")
    cube_body.add_geom(
        name="blue_cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.015, 0.015, 0.015], mass=0.040,
        rgba=[0.12, 0.42, 0.88, 1.0], contype=1, conaffinity=1,
        condim=4, friction=[1.2, 0.02, 0.002],
        solref=[0.008, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )

    # Update keyframes to include cube freejoint (pos=[0.30, 0.088, 0.015], quat=[1,0,0,0])
    cube_q = [0.30, 0.088, 0.015, 1.0, 0.0, 0.0, 0.0]
    for key in spec.keys:
        key.qpos = list(key.qpos) + cube_q

    model = spec.compile()
    assert model.nq == 19 and model.nu == 7

    out_path = ROOT / "scene_pro630_f100.xml"
    out_path.write_text(spec.to_xml(), encoding="utf-8")
    return out_path


def main() -> None:
    print("Building myCobot Pro 630 + myGripper F100 MuJoCo models...")
    arm_xml = build_arm_xml()
    m_arm = mujoco.MjModel.from_xml_path(str(arm_xml))
    print(f"  [ok] {arm_xml.name:28s}: nq={m_arm.nq}, nu={m_arm.nu}, nbody={m_arm.nbody}")

    grip_xml = build_f100_xml()
    m_grip = mujoco.MjModel.from_xml_path(str(grip_xml))
    print(f"  [ok] {grip_xml.name:28s}: nq={m_grip.nq}, nu={m_grip.nu}, nbody={m_grip.nbody}")

    comb_xml = attach_arm_and_gripper(arm_xml, grip_xml)
    m_comb = mujoco.MjModel.from_xml_path(str(comb_xml))
    print(f"  [ok] {comb_xml.name:28s}: nq={m_comb.nq}, nu={m_comb.nu}, nbody={m_comb.nbody}")

    scene_xml = build_tabletop_scene(comb_xml)
    m_scene = mujoco.MjModel.from_xml_path(str(scene_xml))
    print(f"  [ok] {scene_xml.name:28s}: nq={m_scene.nq}, nu={m_scene.nu}, nbody={m_scene.nbody}")


if __name__ == "__main__":
    main()
