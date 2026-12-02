"""iLQR 求解器（C++ 加速版）。

在 solve_few_iters / solve 内部，当 C++ 模块可用时，使用 C++ 加速：
  - 解析动力学线性化（~10× 加速）
  - 前向传递（~6× 加速）

C++ 模块不可用时自动回退到 Python 实现。
用法与原始 ILQTSolver 完全一致。

objective-refactor-v1 Task 2（后端契约，单一 C++ 局部内核）：
  - 构造时可传入目标规划对象 ``objective``（PlanningObjective 合同）与
    ``horizon``；目标需求不满足旧六维局部内核能力时，在**任何内核调用前**
    抛 ``ValueError``（禁止静默丢弃目标能力、禁止运行期混用 Python 增广后端）。
  - 每轮后向传递前对 objective.prepare 得到的阶段联合 Hessian
    ``[[lxx, lux.T], [lux, luu]]`` 与终端 Hessian ``lxx_N`` 做联合 PSD 认证；
    舍入级负特征值投影到 PSD 后送入内核，并记录修正次数/最大修正范数。
  - 目标模式下前向传递的成本历史使用真实 ``objective.evaluate`` 计值，
    不再使用 C++ 前向内核的 0.0 成本哨兵。
"""

import logging
from typing import Any, ClassVar, cast

import numpy as np

from src.ilqt.components.protocols import RunningCost, SmoothnessMixin
from src.ilqt.robot_env_protocol import RobotEnv

logger = logging.getLogger(__name__)


def _get_model_ptr(model) -> int:
    """获取 MuJoCo MjModel / MjData C 结构体指针。"""
    try:
        return model._address  # MuJoCo 3.x Python bindings
    except AttributeError:
        pass
    try:
        return model.ptr
    except AttributeError:
        pass
    try:
        import ctypes
        return ctypes.addressof(model._model)
    except (AttributeError, TypeError):
        pass
    raise RuntimeError("无法获取 MuJoCo 结构体指针")


# 尝试加载 C++ 加速模块
try:
    from src.cpp.iLQR_Core import (
        backward_pass as cpp_backward_pass,
    )
    from src.cpp.iLQR_Core import (
        forward_pass_single as cpp_forward_pass_single,
    )
    from src.cpp.iLQR_Core import (
        linearize_analytical_batch,
    )
    _CPP_AVAILABLE = True
    logger.info("iLQR C++ 加速模块已加载")
except (ImportError, ModuleNotFoundError):
    _CPP_AVAILABLE = False
    logger.info("C++ 加速模块未找到，使用纯 Python iLQR")


def _backward_pass_numpy(
    As, Bs, l_xs, l_us, l_xxs, l_uxs, l_uus, l_x_N, l_xx_N, mu
):
    """纯 numpy Riccati 后向传递（C++ 回退参考实现）。

    Args:
        As: (N,) list of (12,12) 动力学雅可比。
        Bs: (N,) list of (12,6) 控制雅可比。
        l_xs/l_us/l_xxs/l_uxs/l_uus: 运行代价导数列表。
        l_x_N: (12,) 终端代价一阶导数。
        l_xx_N: (12,12) 终端代价二阶导数。
        mu: 正则化参数。

    Returns:
        (Ks, ks) 增益列表，或 None（Q_uu_reg 奇异）。
    """
    N = len(As)
    n_u = Bs[0].shape[1]
    reg = mu * np.eye(n_u)
    Ks = []
    ks = []
    V_x = l_x_N.copy()
    V_xx = l_xx_N.copy()
    for k in range(N - 1, -1, -1):
        A_T = As[k].T
        B_T = Bs[k].T
        Q_x = l_xs[k] + A_T @ V_x
        Q_u = l_us[k] + B_T @ V_x
        Q_xx = l_xxs[k] + A_T @ V_xx @ As[k]
        Q_ux = l_uxs[k] + B_T @ V_xx @ As[k]
        Q_uu = l_uus[k] + B_T @ V_xx @ Bs[k]
        Q_uu_reg = Q_uu + reg
        try:
            Q_uu_inv = np.linalg.solve(Q_uu_reg, np.eye(n_u))
        except np.linalg.LinAlgError:
            return None
        K_k = -Q_uu_inv @ Q_ux
        k_k = -Q_uu_inv @ Q_u
        Ks.insert(0, K_k)
        ks.insert(0, k_k)
        Q_ux_T = Q_ux.T
        V_x = Q_x - Q_ux_T @ Q_uu_inv @ Q_u
        V_xx = Q_xx - Q_ux_T @ Q_uu_inv @ Q_ux
        V_xx = 0.5 * (V_xx + V_xx.T)
    return Ks, ks

if not _CPP_AVAILABLE:
    # 如果没有 C++ 模块，直接导入原始求解器
    from src.ilqt.solver import ILQTSolver
else:
    from src.dynamics.linearize import (
        linearize_analytical_trajectory,
        linearize_trajectory,
    )
    from src.ilqt.robot_limits import RobotLimits
    from src.ilqt.solver import (
        SolveDiagnostics,
        normalize_backend_termination,
    )
    from src.ilqt.utils import (
        compute_total_cost,
        forward_pass_with_linesearch,
    )

    #: Task 2 统一 PSD 相对容差：tol = _PSD_REL_TOL * max(1, ||H||_2)。
    _PSD_REL_TOL: float = 1e-12

    def _stage_joint_hessian(lxx, lux, luu) -> np.ndarray:
        """构造阶段联合 Hessian 块 ``[[lxx, lux.T], [lux, luu]]`` 并对称化。

        Args:
            lxx: 状态二阶导数，形状 (NX, NX)。
            lux: 控制-状态交叉二阶导数，形状 (NU, NX)。
            luu: 控制二阶导数，形状 (NU, NU)。

        Returns:
            (NX+NU, NX+NU) 对称矩阵。
        """
        nx = lxx.shape[0]
        nu = luu.shape[0]
        H = np.empty((nx + nu, nx + nu), dtype=np.float64)
        H[:nx, :nx] = lxx
        H[:nx, nx:] = lux.T
        H[nx:, :nx] = lux
        H[nx:, nx:] = luu
        return 0.5 * (H + H.T)

    def _min_eig_and_spectral_norm(H) -> tuple[float, float]:
        """返回对称矩阵的最小特征值与谱范数（绝对值最大特征值）。

        Raises:
            ValueError: 特征值非有限（拒绝把 NaN/Inf 曲率送入内核）。
        """
        eigvals = np.linalg.eigvalsh(H)
        if not np.all(np.isfinite(eigvals)):
            raise ValueError(
                "Hessian 特征值非有限（NaN/Inf），拒绝进入 C++ 后向内核"
            )
        return float(eigvals[0]), float(np.max(np.abs(eigvals)))

    def _project_psd(H) -> tuple[np.ndarray, float]:
        """把对称矩阵投影到 PSD（截断负特征值后重建）。

        Args:
            H: 对称矩阵。

        Returns:
            (H_psd, correction_norm)：投影矩阵与修正量的谱范数
            ``||H_psd - H||_2``（即被截断负特征值的最大幅值）。
        """
        eigvals, eigvecs = np.linalg.eigh(H)
        eigvals = np.clip(eigvals, 0.0, None)
        H_psd = (eigvecs * eigvals) @ eigvecs.T
        H_psd = 0.5 * (H_psd + H_psd.T)
        correction_norm = float(np.linalg.norm(H_psd - H, 2))
        return H_psd, correction_norm

    def _require_cpp_compatible_env(env) -> None:
        """C++ 内核 Python 入口能力拒绝（Task 3.5，仅 Python 层守卫）。

        本类直接把 ``env.model``/``env.data`` 的 C 指针交给六维内核
        （kNQ=6/kNX=12/kNU=6 硬编码，含前缀布局假设），任何非兼容环境
        （七维 R1D、六维但地址重排的绑定环境、缺 RM65 专属属性的环境）
        进入内核都会读/写错误内存布局。守卫复用
        ``src.ilqt.solver.is_cpp_kernel_compatible`` 的判定规则（延迟
        导入避免模块级环），在任何内核调用前抛 ``ValueError``。

        Raises:
            ValueError: 环境与旧六维 C++ 内核不兼容。
        """
        from src.ilqt.solver import is_cpp_kernel_compatible

        if not is_cpp_kernel_compatible(env):
            raise ValueError(
                "C++ 内核为六维 RM65 前缀布局专用"
                f"（kNQ=6/kNX=12/kNU=6），当前环境 NQ={env.NQ}/"
                f"NX={env.NX}/NU={env.NU} 或地址布局不兼容；"
                "请改用 build_solver(..., backend='python') 或 'auto'"
                "（R1D 自动选择 Python FD）"
            )

    class CppILQTSolver:
        """iLQR 求解器（自动使用 C++ 加速）。

        与 src.ilqt.solver.ILQTSolver 接口完全兼容。
        """

        def __init__(
            self,
            config: dict,
            use_analytical: bool = True,
            horizon_override: int | None = None,
            objective: Any | None = None,
            horizon: int | None = None,
            *,
            candidate_validator: Any | None = None,
            candidate_initializer: Any | None = None,
        ) -> None:
            """初始化求解器。

            Args:
                config: iLQR 超参数字典。
                use_analytical: 是否使用解析线性化（True=快速，False=有限差分）。
                horizon_override: 覆盖 config 中的 horizon 值（旧合同）。
                objective: 目标规划对象（PlanningObjective 合同：需实现
                    ``requirements(horizon)``/``prepare(X,U,As,Bs)``/``evaluate(X,U)``）。
                    None 表示继续使用旧 ``RunningCost`` 合同。
                horizon: 目标模式下的规划时域，必须显式给出，用于
                    ``objective.requirements(horizon)``（决定控制差分是否激活等）。
                candidate_validator: 可选执行层候选准入回调
                    ``(X, U) -> str``；空串通过。C++ 包装层对名义轨迹、
                    每个前向候选与最终返回计划调用同一回调（与 Python
                    目标路径同源），拒绝候选不进入真实成本/基线。
                candidate_initializer: 可选初值修复回调，签名
                    ``(x0, U_init) -> U_repaired | None``；仅当名义轨迹被
                    执行层准入拒绝时用于生成可行初始猜测。不改变目标、
                    预算或安全阈值。

            Raises:
                ValueError: objective 非空但 horizon 为 None。
                TypeError: candidate_validator / candidate_initializer 不可调用。
            """
            if candidate_validator is not None and not callable(candidate_validator):
                raise TypeError(
                    "candidate_validator 必须可调用（(X, U) -> str），实际 "
                    f"{type(candidate_validator).__name__}"
                )
            self.candidate_validator = candidate_validator
            if candidate_initializer is not None and not callable(
                candidate_initializer
            ):
                raise TypeError("candidate_initializer 必须可调用")
            self.candidate_initializer = candidate_initializer
            self.max_iter = int(config["max_iter"])
            self.tol = float(config["tol"])
            self.mu_min = float(config["mu_min"])
            self.mu_max = float(config["mu_max"])
            self.mu_init = float(config["mu_init"])
            self.delta_0 = float(config["delta_0"])
            self.alpha_list = [float(a) for a in config["alpha_list"]]
            self.lin_eps = float(config["lin_eps"])
            # 与 Python 目标路径共享的驻点判据参数（M1/M2 修复）。
            self.stationarity_step = float(config.get("stationarity_step", 1.0))
            self.stationarity_tol = float(config.get("stationarity_tol", self.tol))
            self.use_analytical = use_analytical
            self._ball_geom_start: int | None = None

            # Task 2 目标合同：objective 非空时 horizon 必须显式给出，
            # 并在构造时固化需求快照（solve 入口会按实际 U 长度重新校验）。
            self.objective = objective
            if objective is not None:
                if horizon is None:
                    raise ValueError(
                        "objective 非空时必须显式提供 horizon"
                        "（用于 objective.requirements(horizon)，"
                        "决定是否需要增广控制记忆等后端能力）"
                    )
                for name in ("requirements", "prepare", "evaluate"):
                    if not callable(getattr(objective, name, None)):
                        raise TypeError(
                            f"objective 必须实现 PlanningObjective 合同的 {name}()，"
                            f"实际类型 {type(objective).__name__}"
                        )
                self.horizon = int(horizon)
                self._requirements = objective.requirements(self.horizon)
            else:
                self.horizon = (
                    horizon_override if horizon_override is not None
                    else int(config["horizon"])
                )
                self._requirements = None
            self._active_requirements = None

            # PSD 认证统计（供 solver.py 诊断读取；每次 solve 入口重置）
            self.last_cpp_curvature_corrections: int = 0
            self.last_cpp_curvature_correction_norm_max: float = 0.0
            # 统一外部诊断合同：与 Python 入口共享 SolveDiagnostics 字段语义；
            # 未 solve 前为 None（每次 solve 入口重置，结束时写入）。
            self.last_solve_diagnostics: SolveDiagnostics | None = None
            # 后端内部明细 dict（候选成本/接受标志/前向拒绝原因等），
            # 保留给需要排障细节的调用方，不作为对外状态判定词表。
            self.last_backend_diagnostics: dict[str, Any] | None = None

        def _linearize(self, env, X, U):
            """线性化：C++ 解析 > Python 解析 > Python 有限差分。"""
            use_ff = getattr(env, 'use_feedforward', False)
            if self.use_analytical and _CPP_AVAILABLE:
                return self._linearize_cpp(env, X, U)
            if self.use_analytical:
                actuator_mode = getattr(env, 'actuator_mode', 0)
                kp = getattr(env, 'kp', None)
                kd = getattr(env, 'kd', None)
                return linearize_analytical_trajectory(
                    env, X, U, self.lin_eps,
                    actuator_mode=actuator_mode, kp=kp, kd=kd,
                    use_feedforward=use_ff,
                )
            return linearize_trajectory(env, X, U, self.lin_eps)

        def _linearize_fast(self, env, X, U):
            """快速线性化（仅 M^{-1}，跳过 ∂h/∂q, ∂h/∂qdot 有限差分）。"""
            from src.dynamics.linearize import linearize_fast_trajectory
            actuator_mode = getattr(env, 'actuator_mode', 0)
            kp = getattr(env, 'kp', None)
            kd = getattr(env, 'kd', None)
            return linearize_fast_trajectory(
                env, X, U, actuator_mode=actuator_mode, kp=kp, kd=kd,
            )

        def _linearize_cpp(self, env, X, U):
            """C++ 加速的解析线性化。"""
            _require_cpp_compatible_env(env)
            N = len(U)
            A_all = np.zeros((N, 12, 12))
            B_all = np.zeros((N, 12, 6))
            x_next_all = np.zeros((N, 12))
            actuator_mode = getattr(env, 'actuator_mode', 0)
            kp = getattr(env, 'kp', None)
            kd = getattr(env, 'kd', None)
            use_ff = getattr(env, 'use_feedforward', False)
            linearize_analytical_batch(
                A_all, B_all, x_next_all, X, U,
                _get_model_ptr(env.model), _get_model_ptr(env.data),
                env.init_q_left,
                self.lin_eps, env.dt,
                actuator_mode, kp, kd,
                use_ff,
            )
            As = [A_all[k] for k in range(N)]
            Bs = [B_all[k] for k in range(N)]
            fs = [x_next_all[k] for k in range(N)]
            return As, Bs, fs

        def _rollout(self, env, x0, U):
            """前向仿真获取轨迹。"""
            has_collision_ctrl = hasattr(env, "set_arm_collision")
            if has_collision_ctrl:
                env.set_arm_collision(False)
            N = len(U)
            X = np.zeros((N + 1, env.NX))
            env.set_arm_state(x0)
            X[0] = x0.copy()
            for k in range(N):
                X[k + 1] = env.step_from_state(X[k], U[k])
            if has_collision_ctrl:
                env.set_arm_collision(True)
            return X

        def _control_bounds(
            self, env: RobotEnv
        ) -> tuple[np.ndarray, np.ndarray] | None:
            """按执行器绑定序返回控制盒上下界；环境未暴露时返回 None。

            与 ``src.ilqt.solver.ILQTSolver._control_bounds`` 同一口径，
            供 C++ 目标状态机做初值投影与驻点归一化使用。
            """
            ctrl_range = getattr(env, "control_range", None)
            if ctrl_range is None:
                return None
            arr = np.asarray(ctrl_range, dtype=np.float64)
            if arr.shape != (env.NU, 2):
                raise ValueError(
                    f"env.control_range 形状应为 ({env.NU}, 2)，实际 {arr.shape}"
                )
            lo = arr[:, 0].copy()
            hi = arr[:, 1].copy()
            if np.any(hi < lo):
                raise ValueError("env.control_range 存在上界小于下界的分量")
            return lo, hi

        def _running_cost_derivatives(self, cost_fn, X, U):
            l_xs, l_us, l_xxs, l_uxs, l_uus = [], [], [], [], []
            for k in range(len(U)):
                if k > 0 and isinstance(cost_fn, SmoothnessMixin):
                    cost_fn.set_u_prev(U[k - 1])
                lx, lu, lxx, lux, luu = cost_fn.running_derivatives(
                    X[k], U[k], k
                )
                # 必须复制：CompositeCost（Flyweight 模式）返回持久引用，
                # 不复制会导致列表中所有元素指向同一数组（aliasing）
                l_xs.append(lx.copy())
                l_us.append(lu.copy())
                l_xxs.append(lxx.copy())
                l_uxs.append(lux.copy())
                l_uus.append(luu.copy())
            return l_xs, l_us, l_xxs, l_uxs, l_uus

        def _linearization_mode(self, use_fast_lin: bool) -> str:
            """返回当前实际使用的线性化后端标签（供诊断记录）。"""
            if use_fast_lin:
                return "fast"
            if self.use_analytical and _CPP_AVAILABLE:
                return "cpp_analytical"
            if self.use_analytical:
                return "python_analytical"
            return "python_fd"

        #: C++ 内部线性化标签 → 共享 ``SolveDiagnostics.linearization`` 词表。
        #: 共享词表只允许 ``fast`` / ``analytical`` / ``fd``（Python 入口
        #: 目标路径与旧路径均使用这三个值），C++ 内部的 Python/C++ 解析
        #: 线性化统一如实记为 ``analytical``。
        _LINEARIZATION_KIND_MAP: ClassVar[dict[str, str]] = {
            "fast": "fast",
            "cpp_analytical": "analytical",
            "python_analytical": "analytical",
            "python_fd": "fd",
        }

        @classmethod
        def _shared_linearization_kind(cls, raw: str) -> str:
            """把内部线性化标签映射为共享词表值。

            Args:
                raw: :meth:`_linearization_mode` 的返回值。

            Returns:
                ``"fast"`` / ``"analytical"`` / ``"fd"`` 之一；未知标签
                返回 ``"none"``（不编造具体线性化方法）。
            """
            mapped = cls._LINEARIZATION_KIND_MAP.get(str(raw))
            if mapped is None:
                logger.warning(
                    "未知线性化标签 %r，诊断记录 linearization='none'", raw
                )
                return "none"
            return mapped

        def _accepted_candidate_cost(
            self, diag: dict[str, Any]
        ) -> float | None:
            """返回最后一次被接受候选的真实成本（无则 None）。"""
            costs = diag.get("candidate_costs", ())
            accepted = diag.get("accepted", ())
            for idx in range(len(costs) - 1, -1, -1):
                if idx >= len(accepted) or not accepted[idx]:
                    continue
                if costs[idx] is None:
                    continue
                value = float(costs[idx])
                if np.isfinite(value):
                    return value
            return None

        def _fallback_candidate_cost(
            self, diag: dict[str, Any]
        ) -> float | None:
            """后端没有候选成本时的真实成本回退（禁止 0.0 哨兵冒充）。

            旧 RunningCost 的 C++ 前向内核返回 0.0 成本哨兵，``cost_history``
            后续项可能是该哨兵，不能当作候选成本。只有「零迭代」时首项来自
            ``compute_total_cost`` 真实计值；目标模式的 ``cost_history`` 全部
            来自 ``objective.evaluate``，可取最后真实值。
            """
            history = [float(c) for c in diag.get("cost_history", ())]
            if bool(diag.get("objective_mode", False)):
                for value in reversed(history):
                    if np.isfinite(value):
                        return value
                return None
            if len(history) == 1 and np.isfinite(history[0]):
                return history[0]
            return None

        def _candidate_cost(
            self, diag: dict[str, Any], *, usable: bool
        ) -> float | None:
            """按可用性选择候选成本（对齐 Python 入口的选取语义）。

            Args:
                diag: 后端内部诊断 dict。
                usable: 本次 solve 是否存在有效候选。

            Returns:
                ``usable`` 时返回最后一次被接受候选的真实成本；否则返回
                最后一次候选的有限成本；均无法判定时返回 None（不编造）。
            """
            costs = diag.get("candidate_costs", ())
            if usable:
                accepted_cost = self._accepted_candidate_cost(diag)
                if accepted_cost is not None:
                    return accepted_cost
                return self._fallback_candidate_cost(diag)
            for value in reversed(costs):
                if value is None:
                    continue
                float_value = float(value)
                if np.isfinite(float_value):
                    return float_value
            return self._fallback_candidate_cost(diag)

        def _build_solve_diagnostics(
            self, diag: dict[str, Any], *, usable: bool
        ) -> SolveDiagnostics:
            """把后端内部诊断 dict 映射为共享 ``SolveDiagnostics`` 合同。

            目标模式状态机（M1/M2）会写入 nominal_feasible/驻点/裁剪步数等
            字段，这里按写入值搬运；旧 cost_fn 路径没有这些记录，保持
            dataclass 默认值（不编造数值）。termination 与 usable 的一致
            性在这里统一：预算耗尽但无有效候选时标 no_usable_candidate。

            Args:
                diag: 后端内部诊断 dict（``last_backend_diagnostics``）。
                usable: 本次 solve 是否存在有效候选。

            Returns:
                冻结 dataclass ``SolveDiagnostics``。
            """
            termination = normalize_backend_termination(
                str(diag.get("termination", "iteration_budget")),
                backend="cpp",
            )
            if not usable and termination == "iteration_budget":
                termination = normalize_backend_termination(
                    "no_usable_candidate", backend="cpp"
                )
            accepted = list(diag.get("accepted", ()))
            candidate_accepted: bool | None
            if "candidate_accepted" in diag:
                raw_accepted = diag.get("candidate_accepted")
                candidate_accepted = (
                    None if raw_accepted is None else bool(raw_accepted)
                )
            elif usable:
                candidate_accepted = True
            elif accepted:
                candidate_accepted = bool(accepted[-1])
            else:
                candidate_accepted = None
            candidate_cost = diag.get("candidate_cost")
            if candidate_cost is None and not isinstance(
                candidate_cost, (int, float)
            ):
                candidate_cost = self._candidate_cost(diag, usable=usable)
            return SolveDiagnostics(
                usable=bool(usable),
                converged=bool(
                    diag.get("converged", termination == "stationarity")
                ),
                termination=termination,
                stationarity_kind=str(
                    diag.get("stationarity_kind", "not_checked")
                ),
                projected_gradient_norm=diag.get("projected_gradient_norm"),
                nominal_feasible=bool(diag.get("nominal_feasible", False)),
                feasibility_scope=str(diag.get("feasibility_scope", "none")),
                clipped_steps=int(diag.get("clipped_steps", 0)),
                regularization_retries=int(
                    diag.get("regularization_retries", 0)
                ),
                curvature_corrections=int(diag.get("curvature_corrections", 0)),
                curvature_correction_norm_max=float(
                    diag.get("curvature_correction_norm_max", 0.0)
                ),
                backend="cpp",
                linearization=self._shared_linearization_kind(
                    str(diag.get("linearization", ""))
                ),
                candidate_cost=candidate_cost,
                candidate_accepted=candidate_accepted,
                descent_check=str(diag.get("descent_check", "none")),
                acceptance_reason=diag.get("acceptance_reason"),
            )

        def _reset_solve_state(self, use_fast_lin: bool) -> dict[str, Any]:
            """每次 solve 入口重置 PSD 统计与诊断记录。"""
            self.last_cpp_curvature_corrections = 0
            self.last_cpp_curvature_correction_norm_max = 0.0
            # 统一诊断每次 solve 入口先清空，防止上一轮结果被误读为本轮状态；
            # 后端明细 dict 重新构造并在本轮结束时映射为 dataclass。
            self.last_solve_diagnostics = None
            diag: dict[str, Any] = {
                "backend": "cpp",
                "objective_mode": self.objective is not None,
                "linearization": self._linearization_mode(use_fast_lin),
                "iterations": 0,
                "candidate_costs": [],
                "accepted": [],
                "forward_rejections": [],
                "regularization_retries": 0,
                "curvature_corrections": 0,
                "curvature_correction_norm_max": 0.0,
                "termination": "not_started",
                "reject_reason": None,
                "cost_history": [],
            }
            self.last_backend_diagnostics = diag
            return diag

        def _mark_solve_rejected(self, reason: str) -> None:
            """标记本次 solve 被显式拒绝（在 raise 前调用）。

            同时写后端明细 dict 与统一 ``SolveDiagnostics``：拒绝路径没有
            候选/线性化，``linearization="none"`` 如实表示「未运行线性化」。
            """
            diag = self.last_backend_diagnostics
            if isinstance(diag, dict):
                diag["termination"] = "rejected"
                diag["reject_reason"] = reason
            self.last_solve_diagnostics = SolveDiagnostics(
                usable=False,
                converged=False,
                termination=normalize_backend_termination(
                    "rejected", backend="cpp"
                ),
                stationarity_kind="not_checked",
                backend="cpp",
                linearization="none",
                acceptance_reason=reason,
            )

        def _finalize_solve_state(
            self,
            diag: dict[str, Any],
            cost_history: list[float],
            termination: str,
            iterations: int,
        ) -> None:
            """solve 结束时写入 PSD 修正统计、终止原因与成本历史。"""
            diag["iterations"] = int(iterations)
            diag["curvature_corrections"] = int(
                self.last_cpp_curvature_corrections
            )
            diag["curvature_correction_norm_max"] = float(
                self.last_cpp_curvature_correction_norm_max
            )
            diag["termination"] = str(termination)
            diag["cost_history"] = [float(c) for c in cost_history]

        def _record_candidate(
            self,
            diag: dict[str, Any],
            cost: float | None,
            accepted: bool,
            reject_reason: str = "",
        ) -> None:
            """记录一次前向候选的真实成本/是否被接受/拒绝原因。"""
            diag["candidate_costs"].append(
                None if cost is None else float(cost)
            )
            diag["accepted"].append(bool(accepted))
            diag["forward_rejections"].append(reject_reason or None)

        def _total_cost(self, env, objective, cost_fn, X, U) -> float:
            """按当前模式计算轨迹总成本（目标模式用真实 objective.evaluate）。"""
            if objective is not None:
                return float(objective.evaluate(X, U))
            return float(compute_total_cost(env, cost_fn, X, U))

        def _validate_objective_for_cpp(self, horizon: int) -> None:
            """C++ 单后端能力门：目标需求不满足时在**任何内核调用前**拒绝。

        允许的目标：纯局部代价（无控制记忆增广）、无 transition/full-FD、
        声明 ``psd_local_model`` 且 ``supports_cpp=True``。禁止把不支持的目标
        静默降级或运行期混用 Python 增广后端。

            Args:
                horizon: 本次 solve 的实际控制序列长度 N。

            Raises:
                ValueError: 目标需求超出旧六维局部 C++ 内核能力。
            """
            objective = self.objective
            if objective is None:
                raise RuntimeError("目标路径缺少 PlanningObjective 绑定")
            req = objective.requirements(int(horizon))
            self._active_requirements = req
            reasons = tuple(getattr(req, "reasons", ()))
            if bool(getattr(req, "needs_control_augmentation", False)):
                self._mark_solve_rejected("needs_control_augmentation")
                raise ValueError(
                    "target requires augmented control memory; "
                    "original C++ kernel is local-only"
                    f"（horizon={horizon}, requirements={reasons}）。"
                    "目标含激活的控制差分代价 Jdu，需要 z=[x,p] 增广状态；"
                    "旧六维 C++ 内核只支持纯局部代价，"
                    "请改用 build_solver(..., backend='python')"
                )
            if bool(getattr(req, "needs_full_fd", False)):
                self._mark_solve_rejected("needs_full_fd")
                raise ValueError(
                    "target requires full finite-difference dynamics; "
                    "original C++ kernel is local-only"
                    f"（horizon={horizon}, requirements={reasons}）。"
                    "目标含 transition 惩罚或需要 full FD 的局部代价项，"
                    "旧 C++ 内核的动力学近似不满足要求；请改用 backend='python'"
                )
            contract = str(
                getattr(req, "curvature_contract", "general_symmetric")
            )
            if contract != "psd_local_model":
                self._mark_solve_rejected("general_symmetric_curvature")
                raise ValueError(
                    "target curvature contract is general_symmetric; "
                    "original C++ kernel requires psd_local_model"
                    f"（horizon={horizon}, requirements={reasons}）。"
                    "一般对称曲率需要 Python 后向路径（逐控制块 Cholesky "
                    "正则化），C++ 旧内核不提供该路径；请改用 backend='python'"
                )
            if not bool(getattr(req, "supports_cpp", False)):
                self._mark_solve_rejected("supports_cpp_false")
                raise ValueError(
                    "target declares supports_cpp=False; "
                    "original C++ kernel is local-only"
                    f"（horizon={horizon}, requirements={reasons}）。"
                    "请改用 build_solver(..., backend='python')"
                )

        def _objective_derivatives(self, objective, X, U, As, Bs):
            """取得目标导数并在后向内核调用前做联合 PSD 认证。

        阶段 Hessian 为 ``[[lxx, lux.T], [lux, luu]]``（(NX+NU, NX+NU) 对称化），
        终端 Hessian 为 ``lxx_N``。容差 ``tol = 1e-12*max(1, ||H||_2)``：
          - 最小特征值 < -tol：显著负曲率，抛 ValueError（拒绝进入内核）；
          - -tol <= 最小特征值 < 0：舍入级负特征，投影到 PSD 后送入内核
            （只改二阶块 lxx/lux/luu 或终端 lxx_N，lx/lu 不变），并累计
            ``last_cpp_curvature_corrections`` /
            ``last_cpp_curvature_correction_norm_max``。

            Returns:
                (l_xs, l_us, l_xxs, l_uxs, l_uus, l_x_N, l_xx_N)：可直接交给
                ``_backward_pass`` 的导数（投影后版本）。
            """
            problem = objective.prepare(X, U, As, Bs)
            if bool(getattr(problem, "control_memory_enabled", False)):
                self._mark_solve_rejected("augmented_control_memory")
                raise ValueError(
                    "target requires augmented control memory; "
                    "original C++ kernel is local-only"
                    "（objective.prepare 返回了增广控制记忆问题，"
                    "旧六维 C++ 内核无法处理）"
                )

            N = len(U)
            stage = tuple(problem.stage_derivatives)
            if len(stage) != N:
                raise ValueError(
                    f"objective.prepare 返回 {len(stage)} 个阶段导数，"
                    f"与控制序列长度 N={N} 不一致"
                )

            l_xs: list[np.ndarray] = []
            l_us: list[np.ndarray] = []
            l_xxs: list[np.ndarray] = []
            l_uxs: list[np.ndarray] = []
            l_uus: list[np.ndarray] = []

            for k, deriv in enumerate(stage):
                lx, lu, lxx, lux, luu = [
                    np.asarray(a, dtype=np.float64) for a in deriv
                ]
                if not (
                    np.isfinite(lx).all()
                    and np.isfinite(lu).all()
                    and np.isfinite(lxx).all()
                    and np.isfinite(lux).all()
                    and np.isfinite(luu).all()
                ):
                    raise ValueError(
                        f"objective 阶段导数含非有限值（k={k}），"
                        "拒绝进入 C++ 后向内核"
                    )

                H = _stage_joint_hessian(lxx, lux, luu)
                min_eig, norm2 = _min_eig_and_spectral_norm(H)
                tol = _PSD_REL_TOL * max(1.0, norm2)
                if min_eig < -tol:
                    self._mark_solve_rejected(
                        "significant_negative_stage_curvature"
                    )
                    raise ValueError(
                        "C++ kernel requires joint stage Hessian "
                        "[[lxx, lux.T], [lux, luu]] PSD: "
                        f"k={k} min eigenvalue={min_eig:.6e} < -tol"
                        f"（tol={tol:.3e}, ||H||2={norm2:.3e}）；"
                        "目标声明 psd_local_model 但二阶导数显著不定，"
                        "拒绝进入 C++ 后向内核（请改用 backend='python'）"
                    )
                if min_eig < 0.0:
                    H, correction_norm = _project_psd(H)
                    nx = lxx.shape[0]
                    lxx = H[:nx, :nx].copy()
                    lux = H[:nx, nx:].T.copy()
                    luu = H[nx:, nx:].copy()
                    self.last_cpp_curvature_corrections += 1
                    self.last_cpp_curvature_correction_norm_max = max(
                        self.last_cpp_curvature_correction_norm_max,
                        correction_norm,
                    )
                    logger.debug(
                        "k=%d 阶段 Hessian 舍入级负特征 (min=%.3e, tol=%.3e)，"
                        "投影到 PSD（修正范数=%.3e）",
                        k, min_eig, tol, correction_norm,
                    )

                l_xs.append(lx.copy())
                l_us.append(lu.copy())
                l_xxs.append(lxx.copy())
                l_uxs.append(lux.copy())
                l_uus.append(luu.copy())

            l_x_N, l_xx_N = [
                np.asarray(a, dtype=np.float64)
                for a in problem.terminal_derivatives
            ]
            if not (np.isfinite(l_x_N).all() and np.isfinite(l_xx_N).all()):
                raise ValueError(
                    "objective 终端导数含非有限值（k=N），"
                    "拒绝进入 C++ 后向内核"
                )
            H_term = 0.5 * (l_xx_N + l_xx_N.T)
            min_eig, norm2 = _min_eig_and_spectral_norm(H_term)
            tol = _PSD_REL_TOL * max(1.0, norm2)
            if min_eig < -tol:
                self._mark_solve_rejected(
                    "significant_negative_terminal_curvature"
                )
                raise ValueError(
                    "C++ kernel requires terminal Hessian lxx_N PSD: "
                    f"k={N}(terminal) min eigenvalue={min_eig:.6e} < -tol"
                    f"（tol={tol:.3e}, ||H||2={norm2:.3e}）；"
                    "目标声明 psd_local_model 但终端二阶导数显著不定，"
                    "拒绝进入 C++ 后向内核（请改用 backend='python'）"
                )
            if min_eig < 0.0:
                H_term, correction_norm = _project_psd(H_term)
                l_xx_N = H_term
                self.last_cpp_curvature_corrections += 1
                self.last_cpp_curvature_correction_norm_max = max(
                    self.last_cpp_curvature_correction_norm_max,
                    correction_norm,
                )
                logger.debug(
                    "终端 Hessian 舍入级负特征 (min=%.3e, tol=%.3e)，"
                    "投影到 PSD（修正范数=%.3e）",
                    min_eig, tol, correction_norm,
                )

            return (
                l_xs, l_us, l_xxs, l_uxs, l_uus,
                l_x_N.copy(), l_xx_N.copy(),
            )

        def _forward_pass_linesearch_objective(
            self, env, objective, X, U, Ks, ks, cost_old, limits=None,
        ):
            """目标模式线搜索：C++ 前向 + 真实 ``objective.evaluate`` 计值。

            候选是否被接受由真实目标成本严格下降决定（与旧
            ``forward_pass_with_linesearch`` 的接受规则一致），不使用 0.0
            成本哨兵。

            Returns:
                (X_new, U_new, cost_new, accepted, records)；``records`` 为
                每个 alpha 的真实候选记录（``cost``/``accepted``/
                ``rejection``），无论是否接受都保留，供诊断复核候选事实。
                全部 alpha 失败时返回 (None, None, inf, False, records)。
            """
            records: list[dict[str, object]] = []
            for alpha in self.alpha_list:
                X_new, U_new, _cost_sentinel, reject_reason = \
                    self._forward_pass_single(
                        env, None, X, U, Ks, ks, alpha=alpha,
                        limits=limits,
                    )
                if X_new is None:
                    records.append({
                        "cost": None,
                        "accepted": False,
                        "rejection": reject_reason or "forward_rejected",
                    })
                    continue
                if not np.all(np.isfinite(X_new[-1])):
                    records.append({
                        "cost": None,
                        "accepted": False,
                        "rejection": "non_finite_state",
                    })
                    continue
                execution_reject = self._candidate_validation_reason(
                    X_new, U_new
                )
                if execution_reject:
                    records.append({
                        "cost": None,
                        "accepted": False,
                        "rejection": (
                            "candidate_rejected: " f"{execution_reject}"
                        ),
                    })
                    continue
                cost_new = float(objective.evaluate(X_new, U_new))
                if not np.isfinite(cost_new):
                    records.append({
                        "cost": None,
                        "accepted": False,
                        "rejection": "non_finite_objective_cost",
                    })
                    continue
                accepted = bool(cost_new < cost_old)
                records.append({
                    "cost": float(cost_new),
                    "accepted": accepted,
                    "rejection": "" if accepted else "no_descent",
                })
                if accepted:
                    return X_new, U_new, cost_new, True, records
            return None, None, float("inf"), False, records

        def _backward_pass(self, As, Bs, l_xs, l_us, l_xxs, l_uxs, l_uus,
                           l_x_N, l_xx_N, mu):
            """后向传递：C++ 加速。

            C++ 路径报告奇异（ok=False）时返回 None，触发外层正则化。
            numpy 回退路径：模块级 ``_backward_pass_numpy``（测试 monkeypatch 使用）。
            """
            N = len(As)
            ok, Ks_arr, ks_arr = cpp_backward_pass(
                np.stack(As), np.stack(Bs),
                np.stack(l_xs), np.stack(l_us),
                np.stack(l_xxs), np.stack(l_uxs), np.stack(l_uus),
                l_x_N, l_xx_N, mu,
            )
            if ok:
                return [Ks_arr[k] for k in range(N)], \
                       [ks_arr[k] for k in range(N)]
            return None

        def _get_ball_geom_start(self, env) -> int:
            """获取球 body 的 geom 起始索引（惰性缓存）。"""
            if self._ball_geom_start is None:
                self._ball_geom_start = env.model.body("ball").geomadr[0]
            return self._ball_geom_start

        def _build_check_params(self, limits, dt, actuator_mode) -> dict:
            """从 RobotLimits 构造 C++ check_step 参数字典。"""
            return {
                "q_lo": limits.q_lower, "q_hi": limits.q_upper,
                "qd_max": limits.qdot_max,
                "u_lo": limits.u_min, "u_hi": limits.u_max,
                "qdd_max": limits.qddot_max,
                "margin": limits.forward_pass_margin,
                "fp_q_tol": limits.forward_pass_q_tol_rad,
                "actuator_mode": actuator_mode,
                "qdd_window": limits.qddot_window_size,
                "dt": dt,
                "qdd_hard_reject": limits.qddot_hard_reject,
            }

        def _forward_pass_single(self, env, cost_fn, X, U, Ks, ks, alpha=0.5,
                                 limits=None):
            """前向传递：优先 C++（含碰撞禁用），limits 用 alpha 回退。"""
            if limits is None:
                return self._forward_pass_cpp(env, X, U, Ks, ks, alpha)
            # limits 模式：C++ + alpha 回退
            actuator_mode = getattr(env, 'actuator_mode', 0)
            check_params = self._build_check_params(limits, env.dt, actuator_mode)
            alphas_to_try = [alpha]
            for a in limits.alpha_fallback:
                if a not in alphas_to_try:
                    alphas_to_try.append(a)
            for alpha_try in alphas_to_try:
                result = self._forward_pass_cpp(env, X, U, Ks, ks, alpha_try,
                                                check_params)
                if result[0] is not None:
                    return result
            return None, None, float("inf"), "all alphas rejected by limits"

        def _forward_pass_cpp(self, env, X, U, Ks, ks, alpha, check_params=None):
            """C++ 前向传递（含 collision disable + actuator mode + optional limits）。"""
            _require_cpp_compatible_env(env)
            N = len(U)
            X_new = np.zeros_like(X)
            U_new = np.zeros_like(U)

            actuator_mode = getattr(env, 'actuator_mode', 0)
            kp = getattr(env, 'kp', None)
            kd = getattr(env, 'kd', None)
            use_ff = getattr(env, 'use_feedforward', False)
            # B3 前向发散根因（cpp-probe 定位）：``actuator_ctrlrange`` 的
            # 列切片与 ``_torque_ctrlrange`` 的列视图都是非 C 连续数组
            # （strides=(16,)），pybind11 绑定按普通 ``py::array_t<double>``
            # 接收后内核按裸指针连续读取，会把 lo/hi 读错位。这里显式复制为
            # C 连续数组后再交给内核（与 Python 参考实现同一边界口径）。
            torque_max = np.ascontiguousarray(env._torque_ctrlrange[:, 1])
            ctrl_lo = np.ascontiguousarray(
                env.model.actuator_ctrlrange[:env.NU, 0]
            )
            ctrl_hi = np.ascontiguousarray(
                env.model.actuator_ctrlrange[:env.NU, 1]
            )
            ball_geom_start = self._get_ball_geom_start(env)

            Ks_flat = np.asarray(Ks).reshape(N, 72) if not isinstance(Ks, np.ndarray) else Ks
            ks_arr = np.asarray(ks).reshape(N, 6) if not isinstance(ks, np.ndarray) else ks

            ok, reason = cpp_forward_pass_single(
                X_new, U_new, X, U, Ks_flat, ks_arr,
                _get_model_ptr(env.model), _get_model_ptr(env.data),
                env.init_q_left,
                ctrl_lo, ctrl_hi, alpha,
                actuator_mode, kp, kd, use_ff, torque_max,
                ball_geom_start, True,
                check_params if check_params is not None else None,
            )
            if ok:
                return X_new, U_new, 0.0, ""
            return None, None, float("inf"), reason

        def _forward_pass_linesearch(
            self, env, cost_fn, X, U, Ks, ks, cost_old,
            limits=None,
        ):
            """线搜索前向传递：Python（C++版缺 collision disable，结果不一致）。"""
            return forward_pass_with_linesearch(
                env, cost_fn, X, U, Ks, ks, self.alpha_list, cost_old,
                limits=limits,
            )

        def _validate_regularization_params(self) -> None:
            """校验正则化参数，保证内层重试必然有限终止（R3-M2）。

            后向失败时按 ``mu = min(mu * delta_0, mu_max)`` 增长重试；
            ``mu`` 必须严格为正、``delta_0`` 必须大于 1、``mu_max`` 必须
            不小于 ``mu_min`` 且全部有限，否则同一 ``mu`` 可能被无限重试。
            非法配置在进入求解前立即报错，不消耗优化预算、不误报收敛。

            Raises:
                ValueError: 正则化参数为 0/负/非有限或无法增长。
            """
            for name, value in (
                ("mu_min", self.mu_min),
                ("mu_max", self.mu_max),
                ("mu_init", self.mu_init),
                ("delta_0", self.delta_0),
            ):
                if not np.isfinite(value):
                    raise ValueError(
                        f"C++ 求解器正则化参数 {name} 必须是有限数值，实际 {value}"
                    )
            if self.mu_init <= 0.0:
                raise ValueError(
                    "C++ 求解器正则化参数 mu_init 必须 > 0"
                    f"（保证重试可增长），实际 {self.mu_init}"
                )
            if self.mu_min <= 0.0:
                raise ValueError(
                    "C++ 求解器正则化参数 mu_min 必须 > 0，"
                    f"实际 {self.mu_min}"
                )
            if self.mu_max < self.mu_min:
                raise ValueError(
                    "C++ 求解器正则化参数 mu_max 必须 >= mu_min，"
                    f"实际 mu_max={self.mu_max}, mu_min={self.mu_min}"
                )
            if self.delta_0 <= 1.0:
                raise ValueError(
                    "C++ 求解器正则化倍率 delta_0 必须 > 1（保证 mu 有限增长），"
                    f"实际 {self.delta_0}"
                )

        def _candidate_validation_reason(self, X, U) -> str:
            """调用执行层候选准入回调并规范化返回值（与 Python 路径同语义）。

            未绑定回调时返回空串。回调必须返回 ``str``；其他返回类型视为
            合同违反并抛 ``TypeError``，不得把异常静默当成通过。

            Args:
                X: 候选状态轨迹，形状 (N+1, NX)。
                U: 候选控制序列，形状 (N, NU)。

            Returns:
                空串表示通过；否则为拒绝原因。
            """
            validator = self.candidate_validator
            if validator is None:
                return ""
            reason = validator(X, U)
            if not isinstance(reason, str):
                raise TypeError(
                    "candidate_validator 必须返回 str，实际 "
                    f"{type(reason).__name__}"
                )
            return reason

        def _solve_objective_cpp(
            self,
            env: RobotEnv,
            x0: np.ndarray,
            U_init: np.ndarray,
            max_iter: int,
            skip_linesearch: bool,
            limits: RobotLimits | None,
            use_fast_lin: bool,
            diag: dict[str, Any],
        ) -> tuple[np.ndarray, np.ndarray, list[float], bool]:
            """目标模式统一“可行基线/候选接受/驻点”状态机（M1/M2/M5）。

            C++ 包装层只保留内核前向/后向与导数计算；可行性、可行成本
            基线、候选接受规则与驻点判据复用 :mod:`src.ilqt.solver` 的
            模块级共享函数，与 Python 目标路径语义一致：
              - 初值先投影到控制盒，并对投影后轨迹做名义可行检查；
              - 基线仅由名义可行且成本有限的轨迹建立；
              - 首有效候选可建立基线（feasibility_initialization），即使
                其成本高于不可行初值；
              - line search 要求真实成本严格下降；fixed 接受有效候选并
                真实记录成本（允许成本升高）；
              - 驻点只按约化梯度投影范数判定：仅 fd 线性化可 converged，
                analytical/fast 只能 model_stationary；
              - candidate_accepted/candidate_cost 与返回 usable 分离。

            Returns:
                (X, U, cost_history, usable)；usable 与
                ``last_solve_diagnostics.usable`` 一致。
            """
            from src.ilqt.solver import (
                reduced_gradient_norm,
                trajectory_reject_reason,
            )

            objective = self.objective
            if objective is None:
                raise ValueError("_solve_objective_cpp 需要 objective")
            self._validate_regularization_params()
            bounds = self._control_bounds(env)
            if bounds is None:
                lo = np.full(int(env.NU), -np.inf)
                hi = np.full(int(env.NU), np.inf)
                feasibility_scope = "none"
            else:
                lo, hi = bounds
                feasibility_scope = "control_box"
            U_raw = np.asarray(U_init, dtype=np.float64).copy()
            U = np.clip(U_raw, lo, hi)
            clipped_steps = int(np.count_nonzero(np.abs(U - U_raw) > 0.0))
            X = self._rollout(env, x0, U)
            reject = trajectory_reject_reason(env, X, U, limits)
            nominal_execution_reject = self._candidate_validation_reason(X, U)
            if (
                nominal_execution_reject
                and self.candidate_initializer is not None
            ):
                repaired = self.candidate_initializer(x0, U)
                if repaired is not None:
                    repaired_arr = np.array(
                        repaired, dtype=np.float64, copy=True
                    )
                    if repaired_arr.shape == (int(U.shape[0]), int(env.NU)):
                        U = np.clip(repaired_arr, lo, hi)
                        X = self._rollout(env, x0, U)
                        reject = trajectory_reject_reason(env, X, U, limits)
                        nominal_execution_reject = (
                            self._candidate_validation_reason(X, U)
                        )
            if nominal_execution_reject:
                reject = (
                    f"{reject}; {nominal_execution_reject}"
                    if reject else nominal_execution_reject
                )
            nominal_feasible = reject == ""
            # R1-S05：被拒绝的名义轨迹不进优化历史；仅在可行时计值，
            # 避免“仅可行域”目标在拒绝路径上被强制 evaluate 而伪造失败。
            if nominal_feasible:
                cost0 = float(self._total_cost(env, objective, None, X, U))
                cost_history: list[float] = (
                    [cost0] if np.isfinite(cost0) else []
                )
            else:
                cost0 = float("inf")
                cost_history = []
            baseline: float | None = (
                cost0 if nominal_feasible and np.isfinite(cost0) else None
            )
            plan_X: np.ndarray | None = None
            plan_U: np.ndarray | None = None
            plan_cost = float("inf")
            if baseline is not None:
                plan_X = X.copy()
                plan_U = U.copy()
                plan_cost = baseline
            mu = self.mu_init
            rejection_streak = 0
            max_rejection_streak = 3
            iterations_done = 0
            termination = "iteration_budget"
            converged = False
            stationarity_kind = "not_checked"
            pg_norm: float | None = None
            descent_check = "none"
            acceptance_reason: str | None = None
            last_candidate_cost: float | None = None
            last_candidate_accepted: bool | None = None
            diag["clipped_steps"] = clipped_steps
            diag["nominal_feasible"] = bool(nominal_feasible)
            diag["feasibility_scope"] = feasibility_scope

            for iteration in range(int(max_iter)):
                iterations_done = iteration + 1
                if use_fast_lin:
                    As, Bs, _fs = self._linearize_fast(env, X, U)
                else:
                    As, Bs, _fs = self._linearize(env, X, U)
                raw_linearization = self._linearization_mode(use_fast_lin)
                linearization_kind = self._shared_linearization_kind(
                    raw_linearization
                )
                diag["linearization"] = raw_linearization
                (
                    l_xs, l_us, l_xxs, l_uxs, l_uus,
                    l_x_N, l_xx_N,
                ) = self._objective_derivatives(objective, X, U, As, Bs)
                stages = list(zip(l_xs, l_us, l_xxs, l_uxs, l_uus))
                terminal = (l_x_N, l_xx_N)
                model_kind = (
                    "projected_gradient"
                    if linearization_kind == "fd"
                    else "model_stationary"
                )
                if baseline is not None:
                    pg_norm = reduced_gradient_norm(
                        As, Bs, stages, terminal, U, lo, hi,
                        self.stationarity_step,
                    )
                    if (
                        pg_norm is not None
                        and pg_norm <= self.stationarity_tol
                    ):
                        stationarity_kind = model_kind
                        converged = linearization_kind == "fd"
                        termination = (
                            "stationarity" if converged else "model_stationary"
                        )
                        break
                # 后向正则化重试必须在本优化迭代内完成：重试次数单独累计，
                # 不消耗优化迭代预算或前向拒绝计数（Task 2）。
                result = None
                while True:
                    result = self._backward_pass(
                        As, Bs, l_xs, l_us, l_xxs, l_uxs, l_uus,
                        l_x_N, l_xx_N, mu,
                    )
                    if result is not None:
                        break
                    diag["regularization_retries"] += 1
                    mu = min(mu * self.delta_0, self.mu_max)
                    if mu >= self.mu_max:
                        termination = "regularization_failed"
                        break
                if result is None:
                    break
                Ks, ks = result
                accepted = False
                cost_new = float("inf")
                reject_reason = ""
                blocked_by_constraints = False
                candidate_records: list[dict[str, object]] = []
                if skip_linesearch:
                    X_new, U_new, _sentinel, reject_reason =                         self._forward_pass_single(
                            env, None, X, U, Ks, ks, alpha=0.5,
                            limits=limits,
                        )
                    if X_new is None:
                        reject_reason = reject_reason or "forward_rejected"
                        candidate_records.append({
                            "cost": None,
                            "accepted": False,
                            "rejection": reject_reason,
                        })
                    else:
                        fixed_execution_reject = self._candidate_validation_reason(
                            X_new, U_new
                        )
                        if fixed_execution_reject:
                            reject_reason = (
                                "candidate_rejected: "
                                f"{fixed_execution_reject}"
                            )
                            candidate_records.append({
                                "cost": None,
                                "accepted": False,
                                "rejection": reject_reason,
                            })
                        else:
                            cost_new = float(
                                self._total_cost(
                                    env, objective, None, X_new, U_new
                                )
                            )
                            reject_reason = trajectory_reject_reason(
                                env, X_new, U_new, limits
                            )
                            if not reject_reason and not np.isfinite(cost_new):
                                reject_reason = "non_finite_objective_cost"
                            if not reject_reason:
                                accepted = True
                            candidate_records.append({
                                "cost": (
                                    float(cost_new)
                                    if np.isfinite(cost_new) else None
                                ),
                                "accepted": bool(accepted),
                                "rejection": "" if accepted else reject_reason,
                            })
                else:
                    cost_old = (
                        baseline if baseline is not None else float("inf")
                    )
                    (
                        X_new, U_new, cost_new, accepted,
                        candidate_records,
                    ) = self._forward_pass_linesearch_objective(
                        env, objective, X, U, Ks, ks, cost_old,
                        limits=limits,
                    )
                    if accepted:
                        reject_reason = trajectory_reject_reason(
                            env, X_new, U_new, limits
                        )
                        if reject_reason:
                            accepted = False
                            for record in candidate_records:
                                if record["accepted"]:
                                    record["accepted"] = False
                                    record["rejection"] = reject_reason
                # 先保留本轮全部真实候选事实，再决定是否更新计划。
                for record in candidate_records:
                    self._record_candidate(
                        diag,
                        cast(float | None, record["cost"]),
                        bool(record["accepted"]),
                        "" if record["accepted"] else str(record["rejection"]),
                    )
                finite_candidate_costs = [
                    float(cast(float, record["cost"]))
                    for record in candidate_records
                    if record["cost"] is not None
                ]
                last_candidate_cost = (
                    min(finite_candidate_costs)
                    if finite_candidate_costs else None
                )
                last_candidate_accepted = bool(
                    candidate_records
                    and candidate_records[-1]["accepted"]
                )
                rejected_records = [
                    record for record in candidate_records
                    if not record["accepted"]
                ]
                blocked_by_constraints = bool(rejected_records) and all(
                    any(
                        token in str(record["rejection"]).lower()
                        for token in (
                            "limit", "constraint", "bound",
                            "overspeed", "braking",
                        )
                    )
                    for record in rejected_records
                )
                if accepted:
                    if baseline is None:
                        acceptance_reason = "feasibility_initialization"
                        descent_check = "feasibility_initialization"
                    elif skip_linesearch:
                        acceptance_reason = "fixed_step"
                        descent_check = "fixed_step"
                    else:
                        acceptance_reason = "strict_descent"
                        descent_check = "strict_descent"
                    X = X_new
                    U = U_new
                    baseline = float(cost_new)
                    plan_X = X.copy()
                    plan_U = U.copy()
                    plan_cost = baseline
                    mu = max(mu / self.delta_0, self.mu_min)
                    rejection_streak = 0
                    cost_history.append(baseline)
                else:
                    # R3-M1：descent_check 必须与同一份末次候选/比较事实一致。
                    # 只有真实做了成本比较并判定未下降的候选才记 no_descent；
                    # 轨迹/限位等未做成本比较的拒绝保持 none，不伪造下降判据。
                    last_reject_reason = (
                        str(candidate_records[-1]["rejection"])
                        if candidate_records
                        else ""
                    )
                    descent_check = (
                        "no_descent"
                        if last_reject_reason == "no_descent"
                        else "none"
                    )
                    rejection_streak += 1
                    mu = min(mu * self.delta_0, self.mu_max)
                    cost_history.append(
                        baseline if baseline is not None else cost0
                    )
                    if rejection_streak >= max_rejection_streak:
                        # 只有真实状态约束挡住候选时才归为约束停滞；
                        # 无约束搜索未下降/候选无效统一记 search_stalled。
                        if (
                            blocked_by_constraints
                            and pg_norm is not None
                            and pg_norm > self.stationarity_tol
                        ):
                            termination = "constraint_stalled"
                        else:
                            termination = "search_stalled"
                        break
                    if mu >= self.mu_max:
                        termination = "regularization_failed"
                        break

            final_execution_reject = ""
            if plan_X is not None and plan_U is not None:
                final_execution_reject = self._candidate_validation_reason(
                    plan_X, plan_U
                )
                if final_execution_reject:
                    plan_X = None
                    plan_U = None
                    plan_cost = float("inf")
                    acceptance_reason = (
                        "final_validation_failed: "
                        f"{final_execution_reject}"
                    )
                    last_candidate_accepted = False
            if plan_X is None or plan_U is None:
                usable = False
            else:
                usable = bool(
                    np.isfinite(plan_X).all()
                    and np.isfinite(plan_U).all()
                    and np.isfinite(plan_cost)
                )
            if not usable:
                termination = "no_usable_candidate"
                if final_execution_reject:
                    acceptance_reason = (
                        "final_validation_failed: "
                        f"{final_execution_reject}"
                    )
                elif nominal_execution_reject and acceptance_reason is None:
                    acceptance_reason = "rejected: " f"{nominal_execution_reject}"
                converged = False
            self._finalize_solve_state(
                diag, cost_history, termination, iterations_done,
            )
            diag["converged"] = bool(converged)
            diag["stationarity_kind"] = stationarity_kind
            diag["projected_gradient_norm"] = pg_norm
            diag["descent_check"] = descent_check
            diag["acceptance_reason"] = acceptance_reason
            diag["candidate_cost"] = last_candidate_cost
            diag["candidate_accepted"] = last_candidate_accepted
            # 恢复调用前环境状态，避免求解过程污染调用方的 scratch 状态。
            try:
                env.set_arm_state(x0)
                update = getattr(env, "update_kinematics", None)
                if callable(update):
                    update()
            except Exception:  # 恢复失败不得掩盖求解结果
                logger.warning(
                    "C++ 目标求解结束后恢复环境状态失败", exc_info=True
                )
            X_ret = plan_X if plan_X is not None else X
            U_ret = plan_U if plan_U is not None else U
            return X_ret, U_ret, cost_history, usable

        def solve_few_iters(
            self,
            env: RobotEnv,
            cost_fn: RunningCost | None,
            x0: np.ndarray,
            U_init: np.ndarray,
            max_iter: int = 3,
            skip_linesearch: bool = True,
            limits: RobotLimits | None = None,
            use_fast_lin: bool = False,
        ) -> tuple[np.ndarray, np.ndarray, list[float], bool]:
            """运行指定次数的 iLQR 迭代（MPC 模式）。

            C++ 模块可用时自动使用 C++ 加速线性化和前向传递。目标模式
            （构造时传入 objective）下：
              - 旧 ``cost_fn`` 可为 None（被忽略），但目标能力不足会在任何
                C++ 内核调用之前抛 ``ValueError``（禁止静默丢弃目标能力）；
              - 每轮后向传递前对 objective.prepare 得到的联合阶段 Hessian
                ``[[lxx, lux.T], [lux, luu]]`` 与终端 Hessian 做 PSD 认证，
                舍入级负特征投影到 PSD 后再送入内核；
              - 前向成本历史使用真实 ``objective.evaluate`` 计值，不使用
                C++ 前向内核的 0.0 成本哨兵。

            Args:
                env: MuJoCo 环境实例。
                cost_fn: 旧的 RunningCost 代价实例；目标模式下可为 None。
                x0: 初始臂状态，形状 (12,)。
                U_init: 初始控制序列，形状 (N, 6)。
                max_iter: 最大迭代次数。
                skip_linesearch: 是否跳过线搜索。
                limits: 真实机器人硬约束参数。None 表示不启用。
                use_fast_lin: 是否使用快速线性化（跳过 ∂h/∂q, ∂h/∂qdot）。

            Returns:
                (X_opt, U_opt, cost_history, success):
                  success=False 表示硬约束饱和（旧语义）。
            """
            # 每次 solve 入口先重置诊断（与 Python 目标路径每 solve 重置一致）。
            diag = self._reset_solve_state(use_fast_lin)
            # Task 3.5：Python 入口能力拒绝——任何内核调用前拦截非兼容环境
            try:
                _require_cpp_compatible_env(env)
            except ValueError:
                self._mark_solve_rejected("incompatible_env")
                raise
            objective = self.objective
            if objective is None and cost_fn is None:
                raise ValueError(
                    "未提供 objective 时必须传入旧 RunningCost cost_fn"
                )
            if objective is None and cost_fn is not None:
                # 旧评分入口显式适配：含 Q_du 的 CompositeCost 不得在 C++ 内核前
                # 静默丢弃控制差分惩罚（与 Python 旧入口共用同一守卫）。
                from src.ilqt.cost import (
                    raise_if_legacy_cost_drops_control_difference,
                )

                raise_if_legacy_cost_drops_control_difference(cost_fn)
            if objective is not None:
                # Task 2：目标能力门必须在任何 C++ 内核调用之前
                self._validate_objective_for_cpp(len(U_init))
                X_ret, U_ret, cost_history_ret, usable = \
                    self._solve_objective_cpp(
                        env=env,
                        x0=x0,
                        U_init=np.asarray(U_init, dtype=np.float64),
                        max_iter=int(max_iter),
                        skip_linesearch=bool(skip_linesearch),
                        limits=limits,
                        use_fast_lin=bool(use_fast_lin),
                        diag=diag,
                    )
                self.last_solve_diagnostics = self._build_solve_diagnostics(
                    diag, usable=usable,
                )
                return X_ret, U_ret, cost_history_ret, usable

            U = U_init.copy()
            X = self._rollout(env, x0, U)
            cost_old = self._total_cost(env, objective, cost_fn, X, U)
            cost_history = [cost_old]

            mu = self.mu_init
            rejection_streak: int = 0
            max_rejection_streak: int = 3
            solver_success: bool = True
            iterations_done: int = 0
            termination: str = "iteration_budget"

            for iteration in range(max_iter):
                iterations_done = iteration + 1
                if use_fast_lin:
                    As, Bs, _ = self._linearize_fast(env, X, U)
                else:
                    As, Bs, _ = self._linearize(env, X, U)

                if objective is not None:
                    (
                        l_xs, l_us, l_xxs, l_uxs, l_uus,
                        l_x_N, l_xx_N,
                    ) = self._objective_derivatives(objective, X, U, As, Bs)
                else:
                    legacy_cost = cost_fn
                    if legacy_cost is None:
                        raise ValueError("旧评分路径缺少 RunningCost")
                    l_xs, l_us, l_xxs, l_uxs, l_uus = \
                        self._running_cost_derivatives(legacy_cost, X, U)
                    l_x_N, l_xx_N = cast(Any, legacy_cost).terminal_derivatives(X[-1])

                result = self._backward_pass(
                    As, Bs, l_xs, l_us, l_xxs, l_uxs, l_uus,
                    l_x_N, l_xx_N, mu,
                )

                if result is None:
                    diag["regularization_retries"] += 1
                    mu = min(mu * self.delta_0, self.mu_max)
                    continue

                Ks, ks = result

                if skip_linesearch:
                    X_new, U_new, cost_new, reject_reason = \
                        self._forward_pass_single(
                            env, cost_fn, X, U, Ks, ks,
                            limits=limits,
                        )
                    if X_new is None:
                        self._record_candidate(
                            diag, None, False, reject_reason,
                        )
                        rejection_streak += 1
                        mu = min(mu * self.delta_0, self.mu_max)
                        cost_history.append(cost_old)
                        logger.warning(
                            "迭代 %d: forward pass 硬约束拒绝 (%s), "
                            "rejection_streak=%d, mu=%.2e",
                            iteration, reject_reason, rejection_streak, mu,
                        )
                        if rejection_streak >= max_rejection_streak:
                            solver_success = False
                            termination = "search_stalled"
                            logger.warning(
                                "迭代 %d: 连续 %d 次硬约束拒绝，求解失败",
                                iteration, rejection_streak,
                            )
                            break
                        continue
                    else:
                        rejection_streak = 0

                    if objective is not None:
                        # 目标模式：用真实目标成本计值（禁止 0.0 哨兵）
                        cost_new = float(objective.evaluate(X_new, U_new))
                        finite_ok = bool(
                            np.isfinite(X_new[-1]).all()
                            and np.isfinite(cost_new)
                        )
                        self._record_candidate(
                            diag, cost_new, finite_ok,
                            "" if finite_ok else "non_finite_objective_cost",
                        )
                        if finite_ok:
                            X = X_new
                            U = U_new
                            mu = max(mu / self.delta_0, self.mu_min)
                            cost_old = cost_new
                            cost_history.append(cost_old)
                        else:
                            mu = min(mu * self.delta_0, self.mu_max)
                            cost_history.append(cost_old)
                            logger.warning(
                                "迭代 %d: 目标成本非有限，拒绝候选",
                                iteration,
                            )
                    else:
                        # 旧 RunningCost 路径行为保持不变（cost_new 来自 C++ 前向）
                        finite_ok = bool(np.isfinite(X_new[-1]).all())
                        self._record_candidate(diag, None, finite_ok)
                        if finite_ok:
                            X = X_new
                            U = U_new
                            mu = max(mu / self.delta_0, self.mu_min)
                            cost_history.append(cost_new)
                        else:
                            mu = min(mu * self.delta_0, self.mu_max)
                            cost_history.append(cost_old)
                else:
                    if objective is not None:
                        (
                            X_new, U_new, cost_new, accepted,
                            _candidate_records,
                        ) = self._forward_pass_linesearch_objective(
                            env, objective, X, U, Ks, ks, cost_old,
                            limits=limits,
                        )
                        for _record in _candidate_records:
                            self._record_candidate(
                                diag,
                                _record["cost"],
                                bool(_record["accepted"]),
                                "" if _record["accepted"]
                                else str(_record["rejection"]),
                            )
                    else:
                        X_new, U_new, cost_new, accepted = \
                            self._forward_pass_linesearch(
                                env, cost_fn, X, U, Ks, ks, cost_old,
                                limits=limits,
                            )
                        self._record_candidate(
                            diag,
                            cost_new if accepted else float("inf"),
                            accepted,
                        )
                    if accepted:
                        X = X_new
                        U = U_new
                        mu = max(mu / self.delta_0, self.mu_min)
                        cost_old = cost_new
                        cost_history.append(cost_old)
                        rejection_streak = 0
                    else:
                        rejection_streak += 1
                        mu = min(mu * self.delta_0, self.mu_max)
                        cost_history.append(cost_old)
                        if rejection_streak >= max_rejection_streak:
                            solver_success = False
                            termination = "search_stalled"
                            break
                        if mu >= self.mu_max:
                            solver_success = False
                            termination = "regularization_failed"
                            break

            self._finalize_solve_state(
                diag, cost_history, termination, iterations_done,
            )
            # usable 语义 = 「存在有效候选」：零预算路径退回名义计划有限性
            # 检查（与 Python 零迭代语义一致）；有迭代时要求求解成功且至少
            # 接受过一个候选，避免把「只有被拒绝候选」的轨迹标成可用。
            if iterations_done == 0:
                usable = bool(np.isfinite(X).all() and np.isfinite(U).all())
            else:
                usable = bool(solver_success) and bool(any(diag["accepted"]))
            self.last_solve_diagnostics = self._build_solve_diagnostics(
                diag, usable=usable,
            )
            return X, U, cost_history, solver_success

        def solve(
            self,
            env: RobotEnv,
            cost_fn: RunningCost | None,
            x0: np.ndarray,
            U_init: np.ndarray | None = None,
            limits: RobotLimits | None = None,
        ) -> tuple[np.ndarray, np.ndarray, list[float]]:
            """运行 iLQT 优化（与 Python ILQTSolver.solve 接口对齐）。

            始终使用线搜索（``self.alpha_list``），接受规则为真实成本严格
            下降。目标模式合同与 ``solve_few_iters`` 相同：目标能力不足在
            任何 C++ 内核调用前拒绝、每轮后向传递前联合 PSD 认证、成本历史
            用真实 ``objective.evaluate`` 计值。

            Args:
                env: MuJoCo 环境实例。
                cost_fn: 旧的 RunningCost 代价实例；目标模式下可为 None。
                x0: 初始臂状态，形状 (12,)。
                U_init: 初始控制序列；None 时按 (self.horizon, env.NU) 零初始化。
                limits: 真实机器人硬约束参数。None 表示不启用。

            Returns:
                (X_opt, U_opt, cost_history)。
            """
            # 每次 solve 入口先重置诊断（与 Python 目标路径每 solve 重置一致）。
            diag = self._reset_solve_state(use_fast_lin=False)
            # Task 3.5：Python 入口能力拒绝——任何内核调用前拦截非兼容环境
            try:
                _require_cpp_compatible_env(env)
            except ValueError:
                self._mark_solve_rejected("incompatible_env")
                raise
            objective = self.objective
            if objective is None and cost_fn is None:
                raise ValueError(
                    "未提供 objective 时必须传入旧 RunningCost cost_fn"
                )
            if objective is None and cost_fn is not None:
                # 旧评分入口显式适配：含 Q_du 的 CompositeCost 不得在 C++ 内核前
                # 静默丢弃控制差分惩罚（与 Python 旧入口共用同一守卫）。
                from src.ilqt.cost import (
                    raise_if_legacy_cost_drops_control_difference,
                )

                raise_if_legacy_cost_drops_control_difference(cost_fn)
            U = (
                np.zeros((self.horizon, env.NU))
                if U_init is None else U_init.copy()
            )
            if objective is not None:
                self._validate_objective_for_cpp(len(U))
                X_ret, U_ret, cost_history_ret, usable = \
                    self._solve_objective_cpp(
                        env=env,
                        x0=x0,
                        U_init=np.asarray(U, dtype=np.float64),
                        max_iter=int(self.max_iter),
                        skip_linesearch=False,
                        limits=limits,
                        use_fast_lin=False,
                        diag=diag,
                    )
                self.last_solve_diagnostics = self._build_solve_diagnostics(
                    diag, usable=usable,
                )
                return X_ret, U_ret, cost_history_ret

            X = self._rollout(env, x0, U)
            cost_old = self._total_cost(env, objective, cost_fn, X, U)
            cost_history = [cost_old]

            mu = self.mu_init
            iterations_done: int = 0
            termination: str = "iteration_budget"

            for iteration in range(self.max_iter):
                iterations_done = iteration + 1
                As, Bs, _ = self._linearize(env, X, U)

                if objective is not None:
                    (
                        l_xs, l_us, l_xxs, l_uxs, l_uus,
                        l_x_N, l_xx_N,
                    ) = self._objective_derivatives(objective, X, U, As, Bs)
                else:
                    legacy_cost = cost_fn
                    if legacy_cost is None:
                        raise ValueError("旧评分路径缺少 RunningCost")
                    l_xs, l_us, l_xxs, l_uxs, l_uus = \
                        self._running_cost_derivatives(legacy_cost, X, U)
                    l_x_N, l_xx_N = cast(Any, legacy_cost).terminal_derivatives(X[-1])

                result = self._backward_pass(
                    As, Bs, l_xs, l_us, l_xxs, l_uxs, l_uus,
                    l_x_N, l_xx_N, mu,
                )

                if result is None:
                    diag["regularization_retries"] += 1
                    mu = min(mu * self.delta_0, self.mu_max)
                    if mu >= self.mu_max:
                        termination = "regularization_failed"
                        logger.warning("正则化参数达到上限，停止迭代")
                        break
                    continue

                Ks, ks = result

                if objective is not None:
                    (
                        X_new, U_new, cost_new, accepted,
                        _candidate_records,
                    ) = self._forward_pass_linesearch_objective(
                        env, objective, X, U, Ks, ks, cost_old,
                        limits=limits,
                    )
                    for _record in _candidate_records:
                        self._record_candidate(
                            diag,
                            _record["cost"],
                            bool(_record["accepted"]),
                            "" if _record["accepted"]
                            else str(_record["rejection"]),
                        )
                else:
                    X_new, U_new, cost_new, accepted = \
                        self._forward_pass_linesearch(
                            env, cost_fn, X, U, Ks, ks, cost_old,
                            limits=limits,
                        )
                    self._record_candidate(
                        diag,
                        cost_new if accepted else float("inf"),
                        accepted,
                    )

                if accepted:
                    X = X_new
                    U = U_new
                    mu = max(mu / self.delta_0, self.mu_min)

                    rel_improve = (
                        abs(cost_old - cost_new) / max(abs(cost_old), 1.0)
                    )
                    cost_old = cost_new
                    cost_history.append(cost_old)

                    logger.info(
                        "迭代 %d: 代价 = %.6f, 相对改进 = %.2e, mu = %.2e",
                        iteration, cost_old, rel_improve, mu,
                    )
                    if rel_improve < self.tol:
                        termination = "converged"
                        logger.info("收敛于迭代 %d", iteration)
                        break
                else:
                    mu = min(mu * self.delta_0, self.mu_max)
                    cost_history.append(cost_old)
                    logger.info("迭代 %d: 未改进, mu = %.2e", iteration, mu)
                    if mu >= self.mu_max:
                        termination = "regularization_failed"
                        logger.warning("正则化参数达到上限，停止迭代")
                        break

            self._finalize_solve_state(
                diag, cost_history, termination, iterations_done,
            )
            # usable 语义 = 「存在有效候选」：零预算路径退回名义计划有限性
            # 检查（与 Python 零迭代语义一致）；有迭代时要求至少接受过一个
            # 候选（本入口无独立 success 返回值，不能用未经前向校验的轨迹
            # 冒充可用计划）。
            if iterations_done == 0:
                usable = bool(np.isfinite(X).all() and np.isfinite(U).all())
            else:
                usable = bool(any(diag["accepted"]))
            self.last_solve_diagnostics = self._build_solve_diagnostics(
                diag, usable=usable,
            )
            return X, U, cost_history

if _CPP_AVAILABLE:
    # 兼容别名：旧调用方以 ``ILQTSolver`` 名称导入 C++ 实现；与
    # ``CppILQTSolver`` 是同一个类对象（类名保持 CppILQTSolver 供新合同识别）。
    ILQTSolver = CppILQTSolver  # type: ignore[misc,assignment]
else:
    # 无 C++ 扩展时模块级 ILQTSolver 是 Python 实现；新合同名称同步转发，
    # 保持同一对象（build_solver 在 backend='cpp' 时会先检查 _CPP_AVAILABLE）。
    CppILQTSolver = ILQTSolver  # type: ignore[misc,assignment]
