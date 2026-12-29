"""
quad_params.py — Configuration dataclasses matching src/quadParams.m.

Provides:
    - baseline_params():   Exact 1-to-1 match to model/F450-Simulation-main/src/quadParams.m
    - real_drone_params(): Loads verified real F450 parameters from f450_real_params.json
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class BatteryParams:
    NS: int = 8
    Q0: float = 5.0
    Crating: float = 100.0
    E0: float = 8 * 3.8
    Epol: float = 8 * 0.045
    Eexp: float = 8 * 0.30
    Qexp: float = 0.35
    Rbat: float = 0.010
    Q_init: float = 5.0

    @property
    def Imax(self) -> float:
        return self.Q0 * self.Crating


@dataclass
class QuadParams:
    # Physical model
    m: float = 1.5
    g: float = 9.81
    Jb: np.ndarray = field(default_factory=lambda: np.diag([0.02, 0.02, 0.04]))
    JR: float = 6e-5

    # Motor / ESC (BLDC)
    kT: float = 0.02894
    ke: float = 0.02894
    Rmot: float = 0.08
    Lmot: float = 0.0
    MF: float = 0.0
    cT: float = 1.5e-5
    cQ: float = 2.5e-7

    # Battery
    bat: BatteryParams = field(default_factory=BatteryParams)

    # Geometry: F450 X-config
    # M1 front-right (CCW), M2 rear-left (CCW), M3 front-left (CW), M4 rear-right (CW)
    arm: float = 0.225
    pos: np.ndarray = field(default_factory=lambda: np.zeros((4, 3)))
    dir: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, -1.0, -1.0]))
    n: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1.0]))

    # Optional linear airframe drag (0.0 matches quadDynamics.m exactly)
    drag_coeff: float = 0.0

    # Derived hover trim (computed in __post_init__)
    Om_hover: float = 0.0
    delta_hover: float = 0.0

    # Controller gains (baseline cascade)
    Kp_rate: np.ndarray = field(default_factory=lambda: np.array([0.15, 0.15, 0.20]))
    Ki_rate: np.ndarray = field(default_factory=lambda: np.array([0.20, 0.20, 0.10]))
    Kd_rate: np.ndarray = field(default_factory=lambda: np.array([0.003, 0.003, 0.0]))
    Kff_rate: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    int_lim: float = 0.30

    Kp_att: np.ndarray = field(default_factory=lambda: np.array([6.5, 6.5, 2.8]))
    rate_max: np.ndarray = field(default_factory=lambda: np.deg2rad([220.0, 220.0, 200.0]))
    yaw_w: float = 0.4

    Kp_pos: np.ndarray = field(default_factory=lambda: np.array([1.5, 1.5, 2.0]))
    Kp_vel: np.ndarray = field(default_factory=lambda: np.array([2.5, 2.5, 4.0]))
    Ki_vel: np.ndarray = field(default_factory=lambda: np.array([0.4, 0.4, 2.0]))
    Kd_vel: np.ndarray = field(default_factory=lambda: np.array([0.2, 0.2, 0.0]))
    hover_thr: float = 0.5
    vmax_xy: float = 12.0
    vmax_up: float = 3.0
    vmax_dn: float = 1.5

    # Simulation (multi-rate)
    f_phys: float = 1000.0
    f_rate: float = 1000.0
    f_att: float = 250.0
    f_pos: float = 50.0
    dt: float = 0.001

    # Trajectory
    use_double_scurve: bool = True

    def __post_init__(self) -> None:
        self.Jb = np.asarray(self.Jb, dtype=np.float64)
        self.dir = np.asarray(self.dir, dtype=np.float64)
        self.n = np.asarray(self.n, dtype=np.float64)
        self.Kp_rate = np.asarray(self.Kp_rate, dtype=np.float64)
        self.Ki_rate = np.asarray(self.Ki_rate, dtype=np.float64)
        self.Kd_rate = np.asarray(self.Kd_rate, dtype=np.float64)
        self.Kff_rate = np.asarray(self.Kff_rate, dtype=np.float64)
        self.Kp_att = np.asarray(self.Kp_att, dtype=np.float64)
        self.rate_max = np.asarray(self.rate_max, dtype=np.float64)
        self.Kp_pos = np.asarray(self.Kp_pos, dtype=np.float64)
        self.Kp_vel = np.asarray(self.Kp_vel, dtype=np.float64)
        self.Ki_vel = np.asarray(self.Ki_vel, dtype=np.float64)
        self.Kd_vel = np.asarray(self.Kd_vel, dtype=np.float64)

        if self.pos.shape != (4, 3) or not np.any(self.pos):
            az = np.deg2rad([45.0, 225.0, 315.0, 135.0])
            self.pos = np.column_stack(
                [self.arm * np.cos(az), self.arm * np.sin(az), np.zeros(4, dtype=np.float64)]
            )
        else:
            self.pos = np.asarray(self.pos, dtype=np.float64)

        self.dt = 1.0 / self.f_phys
        self.recompute_hover_trim()

    def recompute_hover_trim(self) -> None:
        """Match lines 56-61 of src/quadParams.m."""
        self.Om_hover = math.sqrt(self.m * self.g / (4.0 * self.cT))
        e_hat_full = self.bat.E0 - self.bat.Epol + self.bat.Eexp
        self.delta_hover = (
            self.kT * self.Om_hover
            + self.Rmot * (self.cQ * self.Om_hover**2 + self.MF) / self.kT
        ) / e_hat_full


def baseline_params() -> QuadParams:
    """Exact replica of model/F450-Simulation-main/src/quadParams.m."""
    return QuadParams()


def real_drone_params(json_path: str | Path | None = None) -> QuadParams:
    """
    Build QuadParams populated with the verified physical F450 parameters from
    f450_rate_thrust_plan/f450_real_params.json.
    """
    if json_path is None:
        json_path = (
            Path(__file__).resolve().parent.parent
            / "f450_rate_thrust_plan"
            / "f450_real_params.json"
        )
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    mi = data["mass_and_inertia"]
    mot = data["motor_and_esc"]
    prop = data["propeller"]
    bat_d = data["battery"]
    fc = data["ardupilot_fc"]
    geom = data["geometry"]

    bat = BatteryParams(
        NS=int(bat_d["NS"]["value"]),
        Q0=float(bat_d["Q0_Ah"]["value"]),
        Crating=float(bat_d["Crating"]["value"]),
        E0=float(bat_d["E0_V"]["value"]),
        Epol=float(bat_d["Epol_V"]["value"]),
        Eexp=float(bat_d["Eexp_V"]["value"]),
        Qexp=float(bat_d["Qexp_Ah"]["value"]),
        Rbat=float(bat_d["Rbat_ohm"]["value"]),
        Q_init=float(bat_d["Q0_Ah"]["value"]),
    )

    return QuadParams(
        m=float(mi["m_total_kg"]["value"]),
        g=float(mi["g_m_s2"]["value"]),
        Jb=np.diag(mi["Jb_kg_m2"]["diag"]),
        JR=float(mi["JR_kg_m2"]["value"]),
        kT=float(mot["kT_Nm_per_A"]["value"]),
        ke=float(mot["ke_V_per_rad_s"]["value"]),
        Rmot=float(mot["Rmot_ohm"]["value"]),
        Lmot=float(mot["Lmot_H"]["value"]),
        MF=float(mot["MF_Nm"]["value"]),
        cT=float(prop["cT_N_per_rad_s2"]["value"]),
        cQ=float(prop["cQ_Nm_per_rad_s2"]["value"]),
        bat=bat,
        arm=float(geom["arm_m"]["value"]),
        dir=np.array(geom["motor_spin_dir"], dtype=np.float64),
        n=np.array(geom["thrust_axis_body"], dtype=np.float64),
        Kp_rate=np.array(
            [fc["ATC_RAT_RLL"]["P"], fc["ATC_RAT_PIT"]["P"], fc["ATC_RAT_YAW"]["P"]],
            dtype=np.float64,
        ),
        Ki_rate=np.array(
            [fc["ATC_RAT_RLL"]["I"], fc["ATC_RAT_PIT"]["I"], fc["ATC_RAT_YAW"]["I"]],
            dtype=np.float64,
        ),
        Kd_rate=np.array(
            [fc["ATC_RAT_RLL"]["D"], fc["ATC_RAT_PIT"]["D"], fc["ATC_RAT_YAW"]["D"]],
            dtype=np.float64,
        ),
        Kff_rate=np.array(
            [fc["ATC_RAT_RLL"]["FF"], fc["ATC_RAT_PIT"]["FF"], fc["ATC_RAT_YAW"]["FF"]],
            dtype=np.float64,
        ),
        int_lim=float(fc["ATC_RAT_RLL"]["IMAX"]),
        Kp_att=np.array(
            [fc["ATC_ANG_P"]["RLL"], fc["ATC_ANG_P"]["PIT"], fc["ATC_ANG_P"]["YAW"]],
            dtype=np.float64,
        ),
        rate_max=np.deg2rad(
            [
                fc["ACRO_RP_RATE_deg_s"],
                fc["ACRO_RP_RATE_deg_s"],
                fc["ACRO_Y_RATE_deg_s"],
            ]
        ),
        hover_thr=float(fc["MOT_THST_HOVER"]),
        f_phys=1000.0,
        f_rate=float(fc["SCHED_LOOP_RATE_Hz"]),
        f_att=250.0,
        f_pos=50.0,
    )
