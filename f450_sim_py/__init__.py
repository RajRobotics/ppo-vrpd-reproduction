"""F450 nonlinear quadcopter simulator — Python port of model/F450-Simulation-main."""

from .quat_utils import (
    qmul,
    qinv,
    canon,
    quat_to_R,
    quat_omega,
    dcm_z,
    q_between,
    yaw_quat,
    quat_to_eul_zyx,
)
from .quad_params import QuadParams, BatteryParams, baseline_params, real_drone_params
from .quad_dynamics import quad_deriv, rk4_step, ocv_from_charge, battery_voltage, pack_current
from .quad_control_cascade import (
    CascadeState,
    build_mixer,
    rotor_command,
    cascade_init,
    cascade_step,
    attitude_control,
    rate_thrust_step,
)
from .quad_trajectory import build_mission_traj, build_lemniscate

__all__ = [
    "qmul",
    "qinv",
    "canon",
    "quat_to_R",
    "quat_omega",
    "dcm_z",
    "q_between",
    "yaw_quat",
    "quat_to_eul_zyx",
    "QuadParams",
    "BatteryParams",
    "baseline_params",
    "real_drone_params",
    "quad_deriv",
    "rk4_step",
    "ocv_from_charge",
    "battery_voltage",
    "pack_current",
    "CascadeState",
    "build_mixer",
    "rotor_command",
    "cascade_init",
    "cascade_step",
    "attitude_control",
    "rate_thrust_step",
    "build_mission_traj",
    "build_lemniscate",
]
