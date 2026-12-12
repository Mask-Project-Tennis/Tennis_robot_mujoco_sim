# Tennis Robot — MPC + iLQR + Tube Hitting: Simulation and Real-Robot Platform

**English** | [简体中文](README.zh-CN.md)

A tennis-hitting robot platform shared by the **dual-arm RM-65B** manipulator and
the **Unitree R1-A7-D** single-arm (7-DoF) robot. **MPC (model predictive control)**
forms the outer closed loop, **iLQR (iterative linear quadratic regulator)** is the
inner trajectory optimizer, a **spatial-corridor ("Tube") terminal cost** provides
spatio-temporal robustness under prediction error, and a **multi-layer safety
filter** enforces the joint/TCP constraints.

Current focus is the **R1D right-arm real-robot hitting path and its safety
planning**; RM-65B support is retained and the manuscript statistics remain
RM-65B only. Offline simulation, software-layer verification and real-robot
acceptance are reported separately — an unverified capability is never described
as accepted.

Two control modes are supported:
- **Torque mode (default)**: MPC outputs joint torques, applied directly in MuJoCo
- **Position mode (`--position-mode`)**: MPC outputs joint angles; MuJoCo PD
  actuators emulate the real controller and iLQR plans the q_desired trajectory

Real-robot deployment keeps per-machine facts in its own subpackage: the RM-65B
path uses position control through the Realman SDK (IP communication,
`rm_movej_follow`) with a three-layer safety architecture (controller firmware +
software monitor + emergency stop), while the R1D path uses `unitree_sdk2py`
behind a staged acceptance chain. The R1D chain is software-complete and verified
offline/fake only: G3 real-robot read-only / G4 pre-motion freeze / G5 real-robot
acceptance are **not started** (see
[`docs/unitree_real_acceptance.md`](docs/unitree_real_acceptance.md)), and stage-3
NPZs marked `simulation_only=true` must pass stage-5 conversion validation before
they may be sent to hardware.

---

## Environment Setup

**One-command setup:** `bash install.sh` — creates the conda environment, installs
the dependencies, builds the optional C++ extension, and runs a one-episode smoke
test (`hit_type=active` expected). Idempotent; manual steps below.

```bash
# Create the conda environment
conda create -n mujoco_tennis python=3.11
conda activate mujoco_tennis
pip install -r requirements.txt

# Build the C++ acceleration module (iLQR linearization + forward/backward passes, 1.50x speedup)
python setup.py build_ext --inplace

# Linux: point MuJoCo at its shared libraries
export LD_LIBRARY_PATH="$(python -c 'import mujoco, os; print(os.path.dirname(mujoco.__file__))'):$LD_LIBRARY_PATH"
```

Dependencies: `mujoco>=3.0`, `numpy>=1.24`, `scipy>=1.10`, `matplotlib>=3.7`, `pyyaml>=6.0`

---

## Quick Start

### Simulation

```bash
# V12 — current main script (EpisodeRunner pipeline, torque mode by default)
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --viewer

# Position mode (emulates real-robot angle control)
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --position-mode --viewer

# Fixed random seed
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --seed 42 --viewer

# Offline run (no rendering, faster)
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 9 --no-plot

# Joint viewer (slider control of every joint)
python scripts/tools/rm65_joint_viewer.py
```

### Unitree R1-A7-D (Current Real-Robot Focus)

The paper and its statistics remain **RM-65B only**. The R1-A7-D path is the
current real-robot focus: a single active 7-DoF right arm plus a static opposite
arm for bilateral rendering, an RM65-style court/pedestal, and right-arm
fixed-case acceptance. It does not change any manuscript result.

```bash
# Right-arm fixed reachable case (native V12 config), bilateral viewer
python scripts/rm65_mpc_v12.py \
  --robot-config configs/robots/r1d_right.yaml \
  --runtime-config configs/robots/r1d_sim_runtime_right.yaml \
  --task-config configs/r1d_v12_fixed_right.yaml \
  --output results/r1d_fixed_right --seed 42 --no-plot
```

Expected: real `physical_hit_type=active` (frozen case retains the original
`hit.step=209`; the 2026-12-09 migration re-run first hit is at step 210 — see
`docs/r1d_v12_usage.md` §5.1 for the known frozen difference). `--viewer` opens
a MuJoCo window titled `MuJoCo : r1d_right_tennis_scene`; close it to exit. The
passive left arm has no joints/actuators, so `nq/nv/nu` stay 7 and the planner
contract is unchanged. The retired `--sim-task-config` entry is rejected by the
parser (exit 2), not auto-translated.

The R1D acceptance tooling lives in
[`scripts/tools/test_unitree_robot/`](scripts/tools/test_unitree_robot/README.md)
(staged items `01`–`07`, executed in order under the G3/G4 gates). Stage 5 adds
an offline V12 position-trajectory converter
(`08_convert_v12_trajectory.py`) and a precheck-first, speed-limited replay
(`09_trajectory_replay.py`); both are software-complete and verified
offline/fake only, and their `--dry-run` path connects to no hardware.

### Real-Robot Deployment

```bash
# 1. Edit the real-robot configuration (IP address, safety limits, PD gains)
vim configs/real_robot.yaml

# 2. Verify the SDK interfaces one by one (read-only first, motion later)
python scripts/tools/test_real_robot/01_connect_disconnect.py    # connect / disconnect
python scripts/tools/test_real_robot/02_read_joints.py           # read joint angles
python scripts/tools/test_real_robot/04_send_zero_pose.py        # move to zero pose
# ...see scripts/tools/test_real_robot/README.md for the full list
```

### Tests

```bash
# Full test suite
pytest tests/

# Repository governance sensors (static checks; no physics stepping)
pytest tests/test_repo_governance_sensors.py -q

# Linting — rules are pinned in pyproject.toml (T201 print ban, TID252 absolute imports)
ruff check src/ tests/ scripts/
```

---

## Reproducing the RM-65B Simulation Study

The statistics and figures of the accompanying manuscript are regenerated from
the tracked per-episode results by three scripts; no simulation re-runs are
required (the single-episode run below is an optional sanity check).

### 1. Setup

Follow [Environment Setup](#environment-setup). The C++ module is optional (a
NumPy fallback exists), but it is used for the numbers reported here.

### 2. Sanity check: one simulated episode

```bash
MUJOCO_GL=egl python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --seed 1 --no-plot
```

Expected: a final `__RESULT__` line with `hit_type=active` (about 1.4 s on a
single workstation; exact error values may vary slightly across platforms).

### 3. Reproduce all statistics

```bash
python scripts/extract/paired_stats.py   # per-episode paired analysis -> statistics JSON
python scripts/extract/aux_stats.py      # sensitivity sweep + TCP-cap diagnostics
```

`paired_stats.py` writes `experiment_data/paper_stats_active.json` — the exact
statistics JSON used by the manuscript (tracked reference copy, sha256
`4cddd8aa87cab34b724b273ff26a9960d59af757394869faedcb1b80b8f0cd4c`).
`aux_stats.py` writes `experiment_data/aux_stats.json` and reproduces the
sensitivity sweep (93.9–94.9 %; corridor-only 84.8 %) and the TCP-cap
diagnostics (19.2 % of episodes exceed 1.0 m/s, mean 1.09, p90 1.01).

### 4. Reproduce figures and tables

```bash
python scripts/plot/paper_figs.py --fig 1hero 3alt 4 5 6 7 8 table --out repro_outputs
```

Writes `repro_outputs/*.pdf` (Fig. 1 and Fig. 3–7 of the manuscript, plus the
representative-diagnostic figure `fig7_diagnostic.pdf`, which the manuscript
cites as artifact-only) and
`repro_outputs/table_data/table1_comparison.tex` + `table2_ablation.tex`
(Tables I–II), identical to the manuscript versions.

### 5. Expected outputs

| Quantity | Expected |
|---|---|
| `paper_stats_active.json` sha256 | `4cddd8aa87cab34b724b273ff26a9960d59af757394869faedcb1b80b8f0cd4c` |
| Table I, nominal 7 m/s, full | 83.8 % |
| Table I, nominal 9 m/s, full | 95.9 % |
| E1 speed sweep, 7 m/s | 84.3 % |
| E2 TCP 1.0 m/s cap, 7 m/s | 35.9 % (vs 84.4 % uncapped) |
| Sensitivity sweep (9 m/s) | 93.9–94.9 % (corridor-only 84.8 %) |
| TCP-cap exceedance | 19.2 % of episodes (mean 1.09, p90 1.01 m/s) |

### 6. Data map

| Experiment | Directory | Feeds |
|---|---|---|
| E1 capability sweep | `experiment_data/exp15_speed_v2` | Fig. 5, text |
| E2 limit cost | `experiment_data/exp16_limits_v2` | Fig. 5, TCP diagnostics |
| E3 nominal four-tier | `experiment_data/exp17d_mechanism` | Fig. 6(a), Table I |
| E4 perturbation grid | `experiment_data/exp17b_perturb`, `exp17f_mechanism_perturb` | Fig. 6(b,c), Table I |
| E4b 7 m/s grid | `experiment_data/exp17e_perturb7` | Fig. 6(b,c), Table I |
| E5 perception sweep | `experiment_data/exp17a_noise`, `exp17c_obsfreq` | artifact only |
| E7 high-power corners | `experiment_data/exp17g_spatial_power`, `exp17h_extreme` | Fig. 6(d), Table I |
| E8 limit x mechanism | `experiment_data/exp17i_limits_ablation` | Table II, text |
| E6 real-time budget | `experiment_data/exp18_fig_assets/timing.json` | Fig. 7 |
| Trajectory assets | `experiment_data/exp18_fig_assets/raw/*.npz` | Fig. 1, 3, 4; artifact-only diagnostic figure |
| Sensitivity sweep | `experiment_data/exp18_sensitivity` | text (Sec. VI) |
| TCP exemption | `experiment_data/exp18_tcp_exempt` | text (Sec. VI) |
| Hard-min baseline | `experiment_data/exp19_hardmin` | text (Sec. VI-C) |
| Hard-min under TCP cap | `experiment_data/exp21_hardmin_tcp10` | text (Sec. VI-D) |
| Shared-input check | `experiment_data/exp22_shared_spatial` | text (Sec. VI-C); `check_shared_input.py` |
| Protocol pilots | `experiment_data/exp20_shared_pilot`, `exp20b_shared_fb`, `exp20c_shared_targets` | design record |

---

## Dual-Mode Actuator

Both modes share the same MPC + iLQR framework; the difference is what the
controller outputs and how the linearization treats the actuator.

### Torque Mode (default)

MPC outputs joint torques `u = tau(6)`; MuJoCo `motor` actuators apply them
directly to the joints.

```bash
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7
```

### Position Mode (`--position-mode`)

MPC outputs desired joint angles `u = q_desired(6)`; MuJoCo `general` actuators
close the PD loop internally:

```
tau = Kp * (q_desired - q) - Kd * qdot
```

iLQR plans the optimal q_desired trajectory under the PD-actuator dynamics,
with feedforward compensation of gravity and Coriolis terms.

```bash
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --position-mode
```

**The real robot uses position mode** — the Realman SDK `rm_movej_follow` accepts
angle commands, and `PlanningEnv` models the real controller with MuJoCo PD
actuators.

### Key Differences

| Property | Torque mode | Position mode |
|----------|-------------|---------------|
| Control input u | tau(6) torques | q_desired(6) angles |
| B matrix | `dt * M^-1` | `dt * M^-1 * diag(Kp)` |
| Safety-filter beta scaling | `beta * u` (torque) | `q + beta*(u - q)` (position) |
| Emergency braking | `u = -20*qdot` damping torque | hold current angles |
| Follow-through | `J^T * F` PD controller | `solve_ik()` inverse kinematics |
| Real-robot deployment | no (SDK has no torque API) | yes (`rm_movej_follow`) |

---

## Real-Robot Deployment Architecture

```
                    Real-robot control pipeline
+---------------------------------------------------+
|  Every control tick:                              |
|                                                   |
|  RobotInterface.get_arm_state()   <- joint angles |
|  BallPerceiver.get_latest_filtered() <- mocap+KF  |
|           |                                       |
|  PlanningEnv (pure MuJoCo computation)            |
|    * set_arm_state(x_real)  <- inject real state  |
|    * iLQR plans the optimal trajectory            |
|    * step_from_state(x, u)  <- try control inputs |
|           |                                       |
|  RobotInterface.send_joint_command(q_desired)     |
|    -> rm_movej_follow -> real robot               |
+---------------------------------------------------+
```

| Module | File | Responsibility |
|--------|------|----------------|
| **PlanningEnv** | `src/ilqt/planning_env.py` | Pure MuJoCo computation (FK/Jacobian/forward simulation), no hardware |
| **RM-65B real-robot layer** | `src/real/rm65/` | Realman SDK wrapper, executor/runner factory, safety monitor, trajectory record/replay |
| **R1D real-robot layer** | `src/real/r1d/` | `unitree_sdk2py` transport, state buffer/mapping, command policy, SDK probe, stage-5 bundle + replay |
| **Perception** | `src/perception/` | explicit-time ball estimation (`BallObservationGate` + `BallEstimator`, `observed_at` / `state_at`) |
| **Configuration** | `configs/real_robot.yaml`, `configs/robots/r1d_*.yaml` | RM-65B real-robot sections; R1D hardware/replay templates keep unknowns `null` until G4 freeze |

Legacy top-level modules in `src/real/` (e.g. `robot_interface.py`) remain
same-object compatibility facades; per-machine responsibilities live in the
subpackages above (see [`src/real/README.md`](src/real/README.md)).

### Three-Layer Safety Architecture (RM-65B Path)

The three layers below — `rm_set_*` firmware configuration, `SafetyMonitor`, and
`rm_set_arm_stop` — apply only to the RM-65B real-robot path; they do not cover
the Unitree R1D path.

```
Layer 1: Controller firmware (configured at connect time)
  rm_set_collision_state / rm_set_self_collision_enable / rm_set_controller_torque_limit

Layer 2: SafetyMonitor (software check every tick)
  joint position / velocity / TCP speed violation -> slow_stop()

Layer 3: Emergency stop (last resort)
  rm_set_arm_stop() (not recoverable) / hardware e-stop button
```

### Interface Test Tools

SDK APIs are verified one at a time before being integrated. The RM-65B tools
are located in `scripts/tools/test_real_robot/`:

| Script | Risk | Purpose |
|--------|------|---------|
| `01_connect_disconnect.py` | none | connect -> configure safety -> read angles -> disconnect |
| `02_read_joints.py` | none | continuous table of angles/velocities |
| `03_read_temperature.py` | none | continuous temperature/voltage/current readout |
| `04_send_zero_pose.py` | low | streamed interpolation back to zero pose |
| `05_send_joint_command.py` | medium | send arbitrary angles (`--deg`/`--rad`/interactive) |
| `06_safety_config_verify.py` | none | read back and verify safety parameters |
| `07_emergency_stop.py` | medium | slow-stop and emergency-stop tests |
| `08_full_motion_test.py` | medium | sinusoidal motion test |

See [`scripts/tools/test_real_robot/README.md`](scripts/tools/test_real_robot/README.md) (Chinese).

The R1D staged acceptance chain is `scripts/tools/test_unitree_robot/`; later
items require the earlier gate to pass, and there is no "run every hardware item"
entry point:

| Item | Script | Gate | Purpose |
|------|--------|------|---------|
| `01` | `01_sdk_offline.py` | environment | installed-SDK version/source, IDL, CRC; no DDS, no install |
| `02` | `02_read_only.py` | G3 real-robot read-only | 35-slot state sampling; publish/send must stay empty |
| `03` | `03_control_hold.py` | G4 pre-motion freeze | control hold with stable feedback |
| `04` | `04_point_to_point.py` | G4 | bounded point-to-point motion and direction check |
| `05` | `05_stop_exit.py` | G4 | stop-sequence feedback and exit observability |
| `06` | `06_single_joint.py` | G4 | one explicitly selected joint (wave or ramp) |
| `07` | `07_multi_joint.py` | G4 | sequential / simultaneous multi-joint items |
| `08` | `08_convert_v12_trajectory.py` | stage 5A (offline) | V12 `position` episode -> self-verified replay bundle; zero hardware, zero SDK |
| `09` | `09_trajectory_replay.py` | stage 5B (offline precheck) | precheck-first, speed-limited replay; `--dry-run` connects to no hardware |

See [`scripts/tools/test_unitree_robot/README.md`](scripts/tools/test_unitree_robot/README.md)
(Chinese) for the safety rules, gates and verdict semantics.

---

## Core Algorithms

### MPC + iLQR Closed Loop

```
Replan every N steps (controlled by replan-interval):
  1. Observe the current ball position and velocity
  2. find_hitting_point_physics -> physics-based hit-point prediction
  3. Softmin multi-terminal cost -> allow hitting anywhere in the candidate time window
  4. Generate a warm-start control sequence (backswing trajectory PD)
  5. solve_few_iters -> iLQR trajectory optimization
  6. Safety filtering (joint / TCP / half-space constraints)
  7. Execute the first control command (torque or angle)
  8. Repeat at the next time step
```

### Spatial-Corridor Robust Hitting ("Tube")

The robustness layer does not model a time-varying uncertainty tube; it shapes
the terminal cost so that a band of feasible contact states is accepted:

```
Candidate window: centered on the predicted best hit step best_k,
                  half-width window_half_ms (default 50 ms)

Spatial corridor (perpendicular hinge loss, no time-space correspondence):
  cost = 0.5 * s_k * Q_p_tube * max(0, ||P_perp (p_ee - p_ball,k)|| - r_racket)^2
  half-width = racket radius (0.12 m), zero cost inside the corridor

Softmin terminal aggregation over candidate ball states (sharpness beta):
  l_N^sm = softmin_i ( c_i ),  all candidates evaluated at the shared terminal state
```

Velocity-direction and racket-normal terms are carried by the terminal cost, not
by the corridor, which keeps the corridor a pure spatial relaxation. The
`Tube*` module names are historical; in the manuscript this relaxation is called
the spatial corridor.

### Multi-Layer Safety Filter

```
1. Joint constraints: position / velocity / acceleration / torque
2. TCP speed hard limit (default 1.8 m/s in simulation)
3. X-plane wall: the arm must stay at X >= -0.1 (no crossing the body midline)
4. Stepwise safety filter: beta descent [0.8, 0.6, 0.4, 0.2, 0.0];
   if every beta fails -> emergency braking
```

### Perception: Explicit-Time Estimation (`src/perception/`)

Perception is an upstream planning input, not part of the environment. The
contract is explicit physical time:

- `BallObservationGate` decides at each sampling boundary whether an observation
  is due (via the `observed_at` physical timestamp) and owns the sampling schedule.
- `BallEstimator` fuses observations and answers read-only queries through
  `estimate_at(state_at)`; a query earlier than the last fused observation time is
  rejected instead of being silently extrapolated.
- `RM65Env` keeps no built-in estimator — `get_ball_state()` returns ground truth
  only, so observation noise/gating must stay on the planner's input path.

Simulation chain: ground truth -> injected observation noise -> observation gate +
Kalman filter -> planner consumption. Details: [`src/perception/`](src/perception/)
and [`src/ilqt/README.md`](src/ilqt/README.md).

---

## V12 Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--serve-box` | flag | — | box-shaped serve region |
| `--ball-speed` | float | None | horizontal ball speed at the hit point (m/s) |
| `--position-mode` | flag | — | position mode (default: torque) |
| `--seed` | int | None | random seed |
| `--viewer` | flag | — | MuJoCo viewer replay |
| `--no-plot` | flag | — | disable matplotlib visualization |
| `--horizon` | int | None | short horizon length (steps) |
| `--iter` | int | None | iLQR iterations per replan |
| `--replan-interval` | int | None | replanning interval (steps) |
| `--window-ms` | float | 50.0 | candidate time-window half-width (ms) |
| `--softmin-beta` | float | 5.0 | softmin sharpness |
| `--corridor-radius` | float | 0.12 | corridor half-width (m) |
| `--max-tcp` | float | None | TCP speed hard limit (m/s) |
| `--terminal-exempt-steps` | int | None | final-segment qdot/TCP exemption steps |

> V11 is retired; use V12. Full argument list: `python scripts/rm65_mpc_v12.py --help`

---

## Repository Layout

```
.
├── README.md                             # this file (English)
├── README.zh-CN.md                       # Chinese version
├── AGENTS.md                             # detailed project conventions (Chinese)
├── pyproject.toml                        # ruff rules (T201 print ban, TID252 absolute imports)
├── requirements.txt
├── setup.py                              # C++ extension build (pybind11)
│
├── configs/
│   ├── default.yaml                      # base simulation parameters
│   ├── mpc.yaml                          # MPC-specific parameters
│   ├── v5_active_hit.yaml                # V5 active-hit configuration
│   └── real_robot.yaml                   # real-robot configuration (7 sections)
│
├── scripts/
│   ├── rm65_mpc_v12.py                   # current main simulation script (EpisodeRunner pipeline)
│   ├── rm65_mpc_v11.py                   # V11 shim (delegates to V12)
│   ├── archive/                          # archived scripts (V6-V10 + tube + old experiments)
│   ├── tools/
│   │   ├── rm65_joint_viewer.py          # joint-slider viewer
│   │   ├── test_real_robot/              # RM-65B interface test tools (01-08)
│   │   ├── test_unitree_robot/           # R1D staged acceptance (01-07) + stage-5 (08-09)
│   │   └── ...
│   ├── exp/                              # batch experiments + paper_smoke/ subpackage
│   ├── extract/                          # result extraction + paired_analysis/ subpackage
│   └── plot/                             # paper figures/tables + paper/ subpackage
│
├── src/
│   ├── robot/
│   │   ├── model_assets/                 # model-file dependency scanner (references/closure/missing)
│   │   ├── model_building/               # model assembly (template/racket/scene/loading)
│   │   ├── model_factory.py              # compatibility facade
│   │   └── rm65_model.xml                # MuJoCo model (dual arm 12 DOF + racket + ball)
│   ├── sim/                              # MuJoCo simulation + replay + hit detection
│   │   ├── configuration/                # V12 config: types/validation/selection/resolution
│   │   ├── episode/                      # V12 episode stage functions + result type
│   │   ├── artifacts/                    # v2 artifact schema/snapshot/replay
│   │   ├── v12_config.py                 # compatibility facade
│   │   ├── v12_episode.py                # compatibility facade
│   │   └── episode_artifacts.py          # compatibility facade
│   ├── ilqt/                             # iLQR + MPC + pipeline + strategies + components
│   │   ├── solver.py                     # iLQR backward-forward iteration
│   │   ├── cost.py                       # cost terms (corridor + softmin)
│   │   ├── planning_env.py               # PlanningEnv planning environment
│   │   ├── mpc_controller.py             # MPCController (strategy injection + MPCConfig)
│   │   ├── episode_runner.py             # EpisodeRunner (4 components + 5 hooks)
│   │   ├── strategies/                   # pluggable strategies
│   │   └── components/                   # composable pipeline components
│   ├── real/                             # real-robot boundary layer
│   │   ├── rm65/                         # RM-65B: Realman SDK, executor, safety, record/replay
│   │   └── r1d/                          # R1D: unitree SDK, policy, stage-5 bundle/replay
│   ├── dynamics/                         # dynamics linearization
│   ├── perception/                       # explicit-time ball estimation (gate + Kalman filter)
│   ├── tennis/                           # ball trajectory prediction + hit-point computation
│   ├── cpp/                              # C++ acceleration (pybind11)
│   └── utils/                            # shared utilities (model loading / noise / math)
│
├── tests/                                # unit/regression tests + static governance sensors
├── experiment_data/                      # per-episode results, logs, figure assets (tracked subset)
├── docs/                                 # technical documentation (Chinese)
└── paper/                                # manuscript LaTeX project (local only, not tracked)
```

> Module details: [`src/README.md`](src/README.md); script index: [`scripts/README.md`](scripts/README.md) (both Chinese).

### Maintainability layout (2026-11-21)

The simulation/experiment chain is split into deep subpackages while the old module
paths are kept as same-object compatibility facades (no second implementation).
The full registry (recommended import -> facade kept for compatibility) and the
dependency-direction rules are single-sourced in [`src/README.md`](src/README.md)
and [`scripts/README.md`](scripts/README.md); do not duplicate the table here.
Changing a compatibility path must forward to the same object (`is`-identity),
which is enforced by `tests/test_repo_governance_sensors.py` for the non-`src.real`
facade groups and by `tests/test_real_package_contracts.py` for `src.real`.

---

## Configuration

### `configs/default.yaml` — simulation parameters

```yaml
sim:
  dt: 0.005              # simulation step (s)

cost:
  Q_p: [50000, 50000, 50000]   # terminal position cost weights
  Q_v: [200, 200, 200]         # terminal velocity cost weights
  R: 0.0001                    # control cost weight

hitting:
  racket_speed: 5.0            # nominal racket speed (m/s)
  workspace_radius: 0.85       # reachable workspace radius (m)
```

### `configs/real_robot.yaml` — real-robot configuration

```yaml
robot:
  ip: "192.168.1.18"             # arm IP address
  port: 8080

control:
  control_mode: "ip"             # "ip" (rm_movej_follow) | "canfd" (rm_movej_canfd)
  dt: 0.005                      # MPC planning step

safety:
  collision_stage: 5             # collision sensitivity 0-8 (start at 5; lower later)
  torque_limit: [50, 50, 50, 30, 30, 30]  # N*m
  max_tcp_speed: 1.0             # TCP speed limit (m/s)

position_mode:
  kp: [200, 200, 100, 50, 50, 20]   # PD position gains
  kd: [20, 20, 10, 5, 5, 2]         # PD velocity gains
  enable_feedforward: true           # gravity + Coriolis feedforward

perception:
  sensor_type: "simulated"       # "simulated" / "optitrack" / "realsense"
  pos_noise_std: 0.005           # position noise (m)
```

> Full parameter documentation: comments inside `configs/real_robot.yaml` and
> [`AGENTS.md`](AGENTS.md) (Chinese).
