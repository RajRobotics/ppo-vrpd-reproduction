# Verified Real F450 Drone Parameters

Consolidated physical, electrical, aerodynamic, and ArduPilot flight-controller parameters for the custom **DJI F450 autonomous visual gate navigation drone**, verified on **2026-12-20** from:
1. **Direct USB MAVLink dump** of all 916 FC parameters (`fc_params.json`, device `1209:5741 Generic fmuv2`).
2. **16 inspection & scale photos** (`images/Photos-1-001.zip`).
3. **Component datasheets / product specs** (A2212/13T 1000KV, Pro-Range 5200/3S-40 on Robu.in).
4. **Parallel-axis inertia calculation** matching exact measured mass.

Machine-readable version: [`f450_real_params.json`](f450_real_params.json) | Raw FC dump: [`fc_params.json`](fc_params.json)

---

## 1. Confirmed Hardware Inventory

| Subsystem | Identified Component | Verification Source |
| :--- | :--- | :--- |
| **Frame** | DJI F450 X-frame (black + white front arms, 2 red rear arms) | Photos (`arm = 0.225 m`) |
| **Motors (×4)** | **A2212/13T 1000KV** (all 4 confirmed identical) | Photos + user confirmation |
| **ESCs (×4)** | **SimonK 30A** (red heatshrink) | Photos |
| **Propellers (×4)** | **1045** (10" × 4.5" 2-blade plastic, bullet/collet adapters) | User confirmation + photos |
| **Battery** | **Pro-Range 5200 mAh, 3S (11.1 V), 40C LiPo** (`Pro-Range 5200/3S-40`) | Photos + Robu.in listing |
| **Flight Controller** | Pixhawk (`fmuv2`, ArduCopter 4.7 parameter naming) | USB MAVLink + photos |
| **Power Module** | **POWER MODULE RRC V1.2** (inline on XT60; powers FC, monitoring disabled) | Photos + `BATT_MONITOR = 0` |
| **Companion Computer** | Raspberry Pi (middle deck) + blue 5 V buck/BEC | Photos |
| **Forward Vision** | Dual IMX219 stereo camera in white 3D-printed front housing | Photos |
| **Downward Sensors** | Bitcraze Flow deck v2 (taped beneath battery tray) | Photos |
| **RC Receiver** | FlySky FS-iA6B (top rear) | Photos |
| **Landing Gear** | 4× tall 3D-printed black truss legs under arm tips | Photos |

---

## 2. Measured Mass & Estimated Inertia

### Scale Readings (Confirmed)
* **Drone without battery** (acrylic sheet tared; Flow v2, stereo cam, RPi, Pixhawk, legs, and 4× 1045 props mounted): **`1,058 g` (`1.058 kg`)**
* **Battery alone** (Pro-Range 5200 mAh 3S 40C; spec weight `360 g`): **`355 g` (`0.355 kg`)**
* **Total All-Up Flying Weight (`P.m`)**: **`1,413 g` (`1.413 kg`)**

### Component Mass Budget & Inertia Estimate (`P.Jb`)
Computed using the parallel-axis theorem around the computed **Center of Gravity** (`+X` forward toward stereo camera, `+Y` right, `+Z` down; CoG offset from bottom plate center ≈ `[+4.4, +0.6, -6.1] mm`):

| Component | Est. Mass | Notes / Approx. Position |
| :--- | :---: | :--- |
| F450 plates + 4 arms | `280 g` | Standard F450 (`50 g/arm` + `80 g` plates) |
| 4× A2212/13T motors + collets | `224 g` | `56 g` each at `r = 0.225 m`, `z ≈ -50 mm` |
| 4× 1045 propellers | `48 g` | `12 g` each at `r = 0.225 m`, `z ≈ -72 mm` |
| 4× SimonK 30A ESCs | `100 g` | `25 g` each at `r ≈ 0.13 m` under arms |
| 4× 3D-printed tall landing legs | `160 g` | `40 g` each, hanging `~16 cm` below arms |
| Raspberry Pi 4 | `46 g` | Middle deck center |
| Pixhawk + dampers + buzzer + FS-iA6B + BEC/PM/wires | `115 g` | Upper deck stack |
| Stereo camera housing + dual IMX219 | `45 g` | Front edge (`x ≈ +105 mm`) |
| White battery tray + Flow deck v2 + tape/misc | `40 g` | Remainder matching exact `1,058 g` |
| Pro-Range 3S 5200 mAh battery | `355 g` | Measured; `134 × 40 × 27 mm`, lengthwise underneath |
| **Total** | **`1,413 g`** | **Exact match to scale** |

```text
Full estimated tensor (kg·m²):
Jb ≈ [  0.01783    0.00000   -0.00001 ]
     [  0.00000    0.01885    0.00003 ]
     [ -0.00001    0.00003    0.03108 ]
```
Off-diagonal terms are `< 0.2%` of the diagonal, so use:
* **`P.Jb = diag([0.018, 0.019, 0.031]) kg·m²`**
* **Sensitivity range** (legs `25–48 g`, battery height `±15 mm`):
  * `Ixx`: `0.0155 – 0.0192 kg·m²`
  * `Iyy`: `0.0166 – 0.0202 kg·m²`
  * `Izz`: `0.0277 – 0.0329 kg·m²`

### Rotor + Prop Rotational Inertia (`P.JR`)
* Motor bell (`~24 g`, `r ≈ 13.5 mm`, hollow cylinder): `4.37 × 10⁻⁶ kg·m²`
* 1045 prop (`~12 g`, `D = 0.254 m`, tapered blade ≈ `0.55×` uniform rod): `3.55 × 10⁻⁵ kg·m²`
* **Combined `P.JR ≈ 4.0 × 10⁻⁵ kg·m²`** *(range `3.5e-5` to `6.0e-5 kg·m²`)*

---

## 3. Motor, Propeller & Battery Parameters

### A2212/13T 1000KV Motor (Datasheet + Derived)
| Parameter | Value | Source / Formula |
| :--- | :---: | :--- |
| `kV` | `1000 RPM/V` | Motor label / datasheet |
| `P.kT`, `P.ke` | `0.0095493 Nm/A` (`V/(rad/s)`) | `30 / (π × 1000)` |
| `P.Rmot` | `0.090 Ω` (`90 mΩ`) | Datasheet internal resistance |
| `P.Lmot` | `0.0 H` | Quasi-static current assumption in `quadDynamics.m` |
| `I0` (no-load) | `0.50 A` @ `10 V` | Datasheet |
| `P.MF` | `0.004775 Nm` | `kT × I0` |
| Max current / power | `13 A` (60 s) / `150 W` | Datasheet |
| Poles / Shaft | `14` poles / `3.17 mm` | Datasheet |
| Max static thrust (3S + 1045) | `~800 g` / motor | Datasheet |
| Rotor time constant `τ_mot` | `39.5 ms` | `JR × Rmot / kT²` |

### 1045 Propeller
| Parameter | Value | Source / Notes |
| :--- | :---: | :--- |
| Diameter / Pitch | `10" (0.254 m)` / `4.5"` | Confirmed by user |
| `P.cT` | `1.5e-5 N/(rad/s)²` | Matches `C_T ≈ 0.116` at `ρ = 1.225 kg/m³` |
| `P.cQ` | `2.5e-7 Nm/(rad/s)²` | Matches `C_P ≈ 0.048` at `ρ = 1.225 kg/m³` |
| Ideal `Ω_hover` (`m = 1.413 kg`) | `480.65 rad/s` (`4,590 RPM`) | `sqrt(m·g / (4·cT))` |
| Ideal `δ_hover` (@ `Efull = 12.165 V`) | `0.4257` | `quadParams.m` stationary inversion |

### Pro-Range 5200 mAh 3S 40C LiPo (`Pro-Range 5200/3S-40`)
| Parameter | Value | Source / Formula |
| :--- | :---: | :--- |
| `P.bat.NS` | `3` | Label (`3Cell 11.1V`) |
| `P.bat.Q0` | `5.2 Ah` | Label (`5200 mAh`) |
| `P.bat.Crating` | `40 C` (`80 C` burst) | Label / Robu.in |
| `P.bat.Imax` | `208 A` | `Q0 × Crating` |
| Dimensions | `134 × 40 × 27 mm` | Robu.in spec |
| `P.bat.E0` | `11.4 V` | `3 × 3.8 V` |
| `P.bat.Epol` | `0.135 V` | `3 × 0.045 V` |
| `P.bat.Eexp` | `0.90 V` | `3 × 0.30 V` |
| `P.bat.Qexp` | `0.35 Ah` | Model default |
| `Efull` (OCV at `Q = Q0`) | `12.165 V` | `E0 - Epol + Eexp` |
| `P.bat.Rbat` | `0.018 Ω` (`18 mΩ`) | Estimate (`6 mΩ/cell × 3`; typical good pack `4–8 mΩ/cell`; Robu.in only lists "IR-matched") |

---

## 4. Fetched ArduPilot Flight Controller Parameters (`fc_params.json`)

| Group | Parameter | Value | Notes |
| :--- | :--- | :---: | :--- |
| **Frame / Rate** | `FRAME_CLASS` / `FRAME_TYPE` | `1` / `1` | Quad X |
| | `SCHED_LOOP_RATE` | `400 Hz` | Inner rate loop rate (vs. 1000 Hz in MATLAB default) |
| **Motors / Thrust** | `MOT_PWM_TYPE` | `0` | Standard PWM (`1000–2000 µs`) |
| | `MOT_SPIN_ARM` / `MIN` / `MAX` | `0.10` / `0.15` / `0.95` | Output fraction bounds |
| | `MOT_SPOOL_TIME` | `0.5 s` | Spool-up duration |
| | `MOT_THST_HOVER` | **`0.6801`** | Learned in flight (`MOT_HOVER_LEARN = 2`) |
| | `MOT_THST_EXPO` | `0.65` | Hover thrust maps to `out ≈ 0.781` (`~1781 µs` PWM) |
| **Battery Mon.** | `BATT_MONITOR` | **`0`** | **Disabled** (RRC V1.2 powers FC but not configured) |
| | `MOT_BAT_VOLT_MAX` / `MIN` | `0` / `0` | Voltage sag compensation **disabled** |
| **Rate PID (Roll/Pitch)** | `ATC_RAT_{RLL,PIT}_P` / `I` / `D` | `0.085` / `0.085` / `0.0036` | `IMAX = 0.5`, `FF = 0`, `FLTD/FLTT = 20 Hz` |
| **Rate PID (Yaw)** | `ATC_RAT_YAW_P` / `I` / `D` | `0.180` / `0.018` / `0.0` | `IMAX = 0.5`, `FLTE = 2.5 Hz`, `FLTD/FLTT = 20 Hz` |
| **Attitude / Limits** | `ATC_ANG_{RLL,PIT,YAW}_P` | `4.5` / `4.5` / `4.5` | Outer attitude P gains |
| | `ATC_ANGLE_MAX` | `30.0 deg` | Max tilt angle |
| | `ATC_ACC_{R,P,Y}_MAX` | `1100` / `1100` / `270 deg/s²` | Angular acceleration limits |
| | `ACRO_RP_RATE` / `ACRO_Y_RATE` | `360` / `202.5 deg/s` | Max acro rates (`RP_EXPO = 0.30`) |
| **Outer Pos/Vel** | `PSC_NE_POS_P` / `VEL_P,I,D` | `1.0` / `2.0, 1.0, 0.25` | Current kinematic horizontal controller |
| | `PSC_D_POS_P` / `VEL_P` / `ACC_P,I` | `1.0` / `5.0` / `0.05, 0.10` | Current vertical controller |
| **Indoor EKF3** | `EK3_SRC1_{POSXY,POSZ,VELXY,VELZ,YAW}` | `0, 2, 5, 0, 1` | Rangefinder height (`2`) + Optical flow velocity (`5`) |

---

## 5. Copy-Paste MATLAB `quadParams.m` Block

```matlab
%% Physical model (measured + datasheet + estimated)
P.m   = 1.413;                           % total flying mass [kg] (1058g + 355g)
P.g   = 9.81;                            % gravity [m/s^2]
P.Jb  = diag([0.018, 0.019, 0.031]);     % estimated body inertia [kg m^2]
P.JR  = 4.0e-5;                          % rotor + motor bell inertia [kg m^2]

%% Motor / ESC (A2212/13T 1000KV + SimonK 30A)
P.kT   = 0.0095493;                      % 30 / (pi * 1000 KV) [Nm/A]
P.ke   = P.kT;                           % back-EMF constant [V/(rad/s)]
P.Rmot = 0.090;                          % datasheet internal resistance [Ohm]
P.Lmot = 0.0;                            % quasi-static current assumption
P.MF   = 0.004775;                       % kT * I0 (I0 = 0.50 A @ 10V) [Nm]
P.cT   = 1.5e-5;                         % 1045 prop thrust coeff [N/(rad/s)^2]
P.cQ   = 2.5e-7;                         % 1045 prop drag coeff [Nm/(rad/s)^2]

%% Battery (Pro-Range 5200mAh 3S 40C LiPo)
P.bat.NS      = 3;                       % 3S pack
P.bat.Q0      = 5.2;                     % capacity [Ah]
P.bat.Crating = 40;                      % 40C continuous
P.bat.Imax    = P.bat.Q0 * P.bat.Crating;% 208 A
P.bat.E0      = 11.4;                    % 3 * 3.8 V
P.bat.Epol    = 0.135;                   % 3 * 0.045 V
P.bat.Eexp    = 0.90;                    % 3 * 0.30 V
P.bat.Qexp    = 0.35;                    % curve-shape default [Ah]
P.bat.Rbat    = 0.018;                   % est. 6 mOhm/cell x 3 [Ohm]
P.bat.Q_init  = P.bat.Q0;

%% Geometry: F450 X-config
P.arm = 0.225;                           % [m]

%% ArduPilot FC parameters (fetched from /dev/ttyACM0)
P.f_rate    = 400;                       % SCHED_LOOP_RATE = 400 Hz
P.hover_thr = 0.6801;                    % MOT_THST_HOVER (learned)
P.Kp_rate   = [0.085; 0.085; 0.180];     % ATC_RAT_{RLL,PIT,YAW}_P
P.Ki_rate   = [0.085; 0.085; 0.018];     % ATC_RAT_{RLL,PIT,YAW}_I
P.Kd_rate   = [0.0036; 0.0036; 0.0];     % ATC_RAT_{RLL,PIT,YAW}_D
P.Kp_att    = [4.5; 4.5; 4.5];           % ATC_ANG_{RLL,PIT,YAW}_P
P.rate_max  = deg2rad([360; 360; 202.5]);% ACRO_RP_RATE / ACRO_Y_RATE
```

---

## 6. Critical Sim-to-Real Notes & Domain Randomization

1. **Hover Thrust Mismatch (`0.6801` real vs. `0.4257` ideal model)**:
   * Standard `1045` aerodynamics (`C_T ≈ 0.116`, `C_P ≈ 0.048`) genuinely match `cT = 1.5e-5, cQ = 2.5e-7`.
   * However, `quadParams.m` assumes an ideal ESC, zero wiring/PDB resistance, rigid blades, and no voltage sag override. On real generic A2212 + SimonK 30A hardware with `BATT_MONITOR = 0`, the FC learned **`MOT_THST_HOVER = 0.6801`** (`~1781 µs` PWM at `expo = 0.65`).
   * **For Option A (`SET_ATTITUDE_TARGET`)**: ALWAYS use **`hover_thrust = 0.68`** (not `0.50`).
   * **For Option B RL training**: Randomize `Rmot` (effective motor+ESC+wire resistance), `cT`, `Rbat`, and `Jb` so the policy is robust to real-world thrust efficiency loss.
2. **Recommended Domain Randomization Ranges**:
   * `m`: `1.35 – 1.50 kg`
   * `Jb`: `±20%` around `diag([0.018, 0.019, 0.031])`
   * `JR`: `3.5e-5 – 6.0e-5 kg·m²`
   * `Rmot` (effective): `0.09 – 0.22 Ω`
   * `Rbat`: `0.012 – 0.035 Ω`
   * `cT`: `1.0e-5 – 1.55e-5 N/(rad/s)²` | `cQ`: `1.8e-7 – 2.8e-7 Nm/(rad/s)²`
   * Observation & action delay: `20 – 60 ms` each
3. **Motor Ordering Check**: `quadParams.m` uses PX4 motor numbering (`M1` front-right CCW, `M2` rear-left CCW, `M3` front-left CW, `M4` rear-right CW). Verify physical spin directions / frame convention when porting to Python.
4. **Power Module**: `RRC V1.2` is powering the Pixhawk, so configuring `BATT_MONITOR` is optional for safety/hover, but recommended for live voltage compensation when commanding normalized thrust via `SET_ATTITUDE_TARGET`.
