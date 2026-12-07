"""myCobot Pro 630 flange kinematics in RoboFlow socket joint coordinates.

Lengths/twists from Elephant Robotics' Pro 630 modified DH table:
https://docs.elephantrobotics.com/docs/pro630-en/2-ProductFeature/2.5-CoordinateSystem.html
With get_angles() in degrees, the MDH theta values already include the J2/J4
zero offsets. This convention was checked against paired get_coords() records.
No tool offsets are inferred from the flange or from joint feedback.
"""

import math

import numpy as np


_A_MM = (0, 0, 269, 266, 0, 0)
_D_MM = (205, 0, 0, 88, 95, 53)
_TWIST_DEG = (0, -90, 0, 0, -90, 90)
_COS_TWIST = np.cos(np.deg2rad(_TWIST_DEG))
_SIN_TWIST = np.sin(np.deg2rad(_TWIST_DEG))
IK_POSITION_TOL_MM = 0.05
IK_ROTATION_TOL_DEG = 0.03


def _six(value, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError(f"{name} requires six finite values")
    return value


def flange_fk(joints_deg):
    """RoboFlow base-from-nominal-flange homogeneous transform in millimetres."""
    angles = np.deg2rad(_six(joints_deg, "RoboFlow joint angles"))
    transform = np.eye(4)
    for a, d, ca, sa, cq, sq in zip(
            _A_MM, _D_MM, _COS_TWIST, _SIN_TWIST, np.cos(angles), np.sin(angles)):
        # Modified DH: Tx(a) Rx(alpha) Rz(q) Tz(d).
        transform = transform @ np.array([
            [cq, -sq, 0, a],
            [ca * sq, ca * cq, -sa, -d * sa],
            [sa * sq, sa * cq, ca, d * ca],
            [0, 0, 0, 1],
        ])
    return transform


def rpy_matrix(rpy_deg):
    """RoboFlow Rx, Ry, Rz in degrees, using its fixed-axis Rz @ Ry @ Rx convention."""
    angles = np.asarray(rpy_deg, dtype=float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("姿态需要三个有效角度")
    roll, pitch, yaw = np.deg2rad(angles)
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rotation_angle_deg(a, b):
    """Shortest angular distance between two rotation matrices, in degrees."""
    relative = np.asarray(a).T @ np.asarray(b)
    if relative.shape != (3, 3) or not np.isfinite(relative).all():
        raise ValueError("姿态矩阵无效")
    cosine = (np.trace(relative) - 1) / 2
    sine = np.linalg.norm([relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0],
                           relative[1, 0] - relative[0, 1]]) / 2
    return float(np.rad2deg(np.arctan2(sine, cosine)))


def roboflow_step_reference(start_rpy, change_rpy, measured_rotation, length, along, mm_tol, deg_tol):
    """Locate feedback on the XYZ/RPY segment sent to set_coords. Angles are in degrees."""
    def residual(t):
        return rotation_angle_deg(rpy_matrix(start_rpy + t * change_rpy), measured_rotation)

    # Use the independent XYZ projection when its position uncertainty is small
    # enough to resolve orientation. The sum bounds angular travel per unit t.
    angular_span = float(np.abs(change_rpy).sum())
    if length > 0 and angular_span * mm_tol <= length * deg_tol:
        progress = min(1., max(0., along / length))
        return progress, residual(progress)

    # For a turn in place or very little translation, fit the measured physical
    # orientation to the commanded Euler curve. This also accepts equivalent
    # readback representations across +/-180 degrees and at a pitch singularity.
    lower, upper = 0., 1.
    if length > 0:
        lower = min(1., max(0., (along - mm_tol) / length))
        upper = min(1., max(0., (along + mm_tol) / length))
    intervals = max(1, math.ceil((upper - lower) * angular_span / 15.))
    width = (upper - lower) / intervals
    error, progress = min((residual(t), t) for t in np.linspace(lower, upper, intervals + 1))
    while width * angular_span > deg_tol / 100:
        width *= .5
        for t in (max(lower, progress - width), min(upper, progress + width)):
            candidate = residual(t)
            if candidate < error:
                error, progress = candidate, t
    return float(progress), error


def _verify_flange_endpoint(start_joints, target_joints, delta_mm, orientation, joint_limits):
    start = _six(start_joints, "起始关节角")
    target = _six(target_joints, "目标关节角")
    delta = np.asarray(delta_mm, dtype=float)
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError("缺少有效的三轴平移量")
    lower, upper = np.asarray(joint_limits, dtype=float).T
    if (np.any(start < lower) or np.any(start > upper)
            or np.any(target < lower) or np.any(target > upper)):
        raise ValueError("起始或目标关节角超出机械臂行程")
    initial, final = flange_fk(start), flange_fk(target)
    error_mm = np.linalg.norm(final[:3, 3] - initial[:3, 3] - delta)
    expected = initial[:3, :3] if orientation is None else orientation
    angle_deg = rotation_angle_deg(expected, final[:3, :3])
    if error_mm > IK_POSITION_TOL_MM or angle_deg > IK_ROTATION_TOL_DEG:
        raise ValueError("逆解与当前起姿下的平移或目标姿态不符，请重新推理")


def verify_flange_translation(start_joints, target_joints, delta_mm, *, joint_limits):
    """Validate a flange translation at fixed orientation."""
    _verify_flange_endpoint(start_joints, target_joints, delta_mm, None, joint_limits)


def verify_flange_motion(start_joints, target_joints, flange_delta_mm, target_rpy_deg, *, joint_limits):
    """Validate flange displacement in base axes and absolute RoboFlow target orientation."""
    _verify_flange_endpoint(start_joints, target_joints, flange_delta_mm, rpy_matrix(target_rpy_deg), joint_limits)


def reported_pose(coords_mm_deg):
    """Decode RoboFlow XYZ, RX, RY, RZ using its SDK's Rz @ Ry @ Rx."""
    pose = _six(coords_mm_deg, "RoboFlow Cartesian pose")
    transform = np.eye(4)
    transform[:3, 3] = pose[:3]
    transform[:3, :3] = rpy_matrix(pose[3:])
    return transform


def flange_feedback_error(joints_deg, coords_mm_deg):
    """Difference between nominal flange FK and independent Cartesian readback."""
    actual = reported_pose(coords_mm_deg)
    nominal = flange_fk(joints_deg)
    mm = np.linalg.norm(nominal[:3, 3] - actual[:3, 3])
    return float(mm), rotation_angle_deg(actual[:3, :3], nominal[:3, :3])


def solve_flange_ik(target_mm, seed_deg, *, lower_deg, upper_deg, max_step_deg=None):
    """Start IK at the previous joint pose within the controller's absolute joint range."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from pi05_retarget import validate_se3

    target = validate_se3(target_mm, "Pro 630 nominal flange target")
    seed = _six(seed_deg, "Pro 630 seed angles")
    lo = _six(lower_deg, "lower joint limits")
    hi = _six(upper_deg, "upper joint limits")
    if np.any(lo >= hi) or np.any(seed < lo) or np.any(seed > hi):
        raise ValueError("invalid joint bounds or seed outside supplied joint bounds")
    if max_step_deg is not None:  # Explicit bounds used by historical offline diagnostics.
        if not np.isfinite(max_step_deg) or max_step_deg <= 0:
            raise ValueError("max_step_deg must be a positive, finite angle")
        lo = np.maximum(lo, seed - max_step_deg)
        hi = np.minimum(hi, seed + max_step_deg)

    def residual(joints):
        current = flange_fk(joints)
        rotation = Rotation.from_matrix(target[:3, :3].T @ current[:3, :3])
        return np.r_[current[:3, 3] - target[:3, 3], 100 * rotation.as_rotvec()]

    result = least_squares(residual, seed, bounds=(lo, hi), max_nfev=200,
                           ftol=1e-11, xtol=1e-11, gtol=1e-11)
    mm = np.linalg.norm(result.fun[:3])
    deg = np.rad2deg(np.linalg.norm(result.fun[3:]) / 100)
    if not result.success or mm > IK_POSITION_TOL_MM or deg > IK_ROTATION_TOL_DEG:
        raise ValueError(f"flange IK outside requested bounds/tolerance ({mm:.3f} mm, {deg:.3f} deg)")
    if np.linalg.cond(result.jac) > 1e6:
        raise ValueError("flange IK local Jacobian is singular or poorly conditioned")
    return result.x
