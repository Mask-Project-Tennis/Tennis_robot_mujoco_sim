"""跨控制步惩罚项：控制差分（Qdu）与离散平均加速度（Qacc）。

本模块提供两类**纯计值**的跨阶段惩罚：它们不加载环境、不推进状态，
只消费求解器给出的轨迹/阶段动力学雅可比。

控制差分（Qdu）数学定义（公式细节以 ``docs/rm65_mpc_ilqr_core.md`` 为准）::

    J_du(U) = 1/2 * Σ_{k=1..N-1} (u_k - u_{k-1})^T W_k (u_k - u_{k-1})

窗口内第 k 步的差分旧控制量记为 ``p_k = u_{k-1}``（``p_0 = 0`` 不参与
计值），对 ``(u_k, p_k)`` 的局部贡献为::

    r_k = u_k - p_k
    l = 1/2 r_k^T W_k r_k
    dp = -W_k r_k, du = W_k r_k
    Hpp = Huu = W_k, Hup = -W_k

k=0 恒为零（窗口第一帧没有上一帧命令）；因此 N=1 时差分项为 0 且不
触发控制记忆增广。权重必须是有限、对称、半正定矩阵：Qdu 是凸惩罚，
非 PSD 权重属于目标声明错误，直接失败而不是静默裁剪。

离散平均加速度（Qacc，``DiscreteAccelerationPenalty``）数学定义::

    a_k = (v_{k+1} - v_k) / dt,   v_k = S_v x_k
    f_k = 1/2 * a_k^T W_k a_k

其中 ``S_v`` 取物理状态的速度块（``x`` 布局 ``[q, qdot]``，索引
``nq:2nq``）。启用该项时求解器必须提供已 rollout 的 ``x_{k+1}`` 与
本步动力学雅可比 ``A``/``B``（Python 完整 FD 线性化），本模块不调用
``env.step``、不自行推进共享环境。它是**一个控制步内的平均加速度**，
不是 MuJoCo 的瞬时 ``qacc``。
"""

from __future__ import annotations

import hashlib

import numpy as np

from src.ilqt.objectives.types import (
    F64,
    StageD,
    TermDescriptor,
    as_float64,
    copy_frozen,
    freeze_json_mapping,
    require_shape,
)

#: PSD 判定的数值容差（只容忍舍入级负特征值）。
_PSD_TOL = 1e-12


class ControlDifferencePenalty:
    """固定控制差分权重 ``(N, NU, NU)`` 的纯 Python 惩罚实现。

    该类只负责计值与二次化，不依赖环境/求解器；后端能力由
    ``PlanningObjective.requirements`` 依据是否 active 判断。

    残差 ``r_k = u_k - u_{k-1}`` 对 U 线性，故二次化返回的
    ``Hpp/Hup/Huu`` 块就是精确 Hessian（无丢弃高阶项），梯度与 Hessian
    均声明为解析精确（``analytic``）。
    """

    #: 报告声明：梯度/Hessian 均为解析精确（二次型，无近似）。
    gradient_method = "analytic"
    hessian_method = "analytic"

    def __init__(self, weights: object) -> None:
        """构造控制差分惩罚。

        Args:
            weights: 形状 ``(N, NU, NU)`` 的权重数组；N>=1、NU>=1，
                每个 W_k 必须有限、对称、半正定。

        Raises:
            ValueError: 形状、有限性、对称性或半正定性不满足合同。
        """
        arr = as_float64(weights, name="control_difference.weights")
        if arr.ndim != 3:
            raise ValueError(
                "control_difference.weights 必须是三维 (N,NU,NU)，"
                f"实际形状 {tuple(arr.shape)}"
            )
        n_steps, n_u, n_u2 = (int(v) for v in arr.shape)
        if n_steps < 1:
            raise ValueError("control_difference.weights 至少需要 1 行（N>=1）")
        if n_u < 1:
            raise ValueError("control_difference.weights 的 NU 必须为正")
        if n_u != n_u2:
            raise ValueError(
                "control_difference.weights 每个 W_k 必须是方阵，"
                f"实际 ({n_u},{n_u2})"
            )
        for k in range(n_steps):
            block = arr[k]
            scale = max(1.0, float(np.max(np.abs(block))) if block.size else 1.0)
            asym = float(np.max(np.abs(block - block.T))) if block.size else 0.0
            if asym > 1e-10 * scale:
                raise ValueError(
                    f"control_difference.weights[{k}] 必须对称："
                    f"最大非对称量 {asym:.3e} > 容差 {1e-10 * scale:.3e}"
                )
            if block.size:
                eigvals = np.linalg.eigvalsh(block)
                tol = _PSD_TOL * max(1.0, float(np.max(np.abs(eigvals))))
                if float(np.min(eigvals)) < -tol:
                    raise ValueError(
                        f"control_difference.weights[{k}] 必须半正定（Qdu 是凸惩罚）："
                        f"最小特征值 {float(np.min(eigvals)):.3e} < -{tol:.3e}"
                    )
        self._weights = copy_frozen(arr)
        self._n_steps = n_steps
        self._n_u = n_u

    @property
    def weights(self) -> F64:
        """冻结的控制差分权重数组 ``(N, NU, NU)``（只读）。"""
        return self._weights

    @property
    def horizon(self) -> int:
        """权重支持的控制窗口长度 N。"""
        return self._n_steps

    @property
    def nu(self) -> int:
        """控制维数 NU。"""
        return self._n_u

    def _isotropic_weight(self) -> tuple[bool, float | None]:
        """判断全部 W_k 是否为同一标量乘单位阵（各向同性）。"""
        dim = self._n_u
        matrices = self._weights.reshape(-1, dim, dim)
        diagonal = np.diagonal(matrices, axis1=1, axis2=2)
        scalar = float(diagonal[0, 0])
        expected = np.eye(dim) * scalar
        if np.allclose(matrices, expected, rtol=0.0, atol=1e-12):
            return True, scalar
        return False, None

    @property
    def effective_definition(self) -> object:
        """实际生效定义：逐步步长权重矩阵内容、差分定义与精确求导方法。"""
        isotropic, scalar = self._isotropic_weight()
        weights = tuple(
            tuple(tuple(float(value) for value in row) for row in matrix)
            for matrix in self._weights
        )
        array = np.ascontiguousarray(self._weights)
        return freeze_json_mapping(
            {
                "kind": "control_difference_quadratic",
                "cost_function": (
                    "0.5 * sum_{k=1..N-1} "
                    "(u_k-u_{k-1})^T W_k (u_k-u_{k-1})"
                ),
                "residual": "r_k = u_k - u_{k-1}（k>=1；k=0 不贡献）",
                "quadratic_coefficient": 0.5,
                "weights": weights,
                "weights_shape": tuple(int(size) for size in self._weights.shape),
                "weights_definition": (
                    "scalar_times_identity" if isotropic else "per_step_matrix"
                ),
                "scalar_weight": scalar,
                "weights_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
                "horizon": int(self._n_steps),
                "nu": int(self._n_u),
                "gradient_method": self.gradient_method,
                "hessian_method": self.hessian_method,
                "hessian_derivation": (
                    "残差对 U 线性，二次化块 Hpp=Huu=W_k、Hup=-W_k 为精确 Hessian"
                ),
            },
            name="ControlDifferencePenalty.effective_definition",
        )

    def is_active(self, horizon: int) -> bool:
        """判断给定窗口长度下差分项是否实际生效。

        Args:
            horizon: 控制窗口长度 N（必须 1 <= horizon <= 权重行数）。

        Returns:
            horizon>=2 且 k=1..horizon-1 中存在非零 W_k 时为 True。

        Raises:
            TypeError: horizon 不是整数。
            ValueError: horizon 越界（N=0 或不大于 0）。
        """
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
            raise TypeError(f"horizon 必须是整数，实际 {type(horizon).__name__}")
        n = int(horizon)
        if n < 1:
            raise ValueError(f"horizon 必须 >=1（N=0 被拒绝），实际 {n}")
        if n > self._n_steps:
            raise ValueError(
                f"horizon={n} 超出 control_difference.weights 行数 {self._n_steps}；"
                "目标与权重必须按同一窗口构造"
            )
        if n <= 1:
            return False
        return bool(np.any(self._weights[1:n] != 0.0))

    def _validate_controls(self, U: object) -> F64:
        """校验控制轨迹形状与权重行数一致。"""
        Ua = as_float64(U, name="U")
        require_shape(Ua, (self._n_steps, self._n_u), name="U")
        return Ua

    def cost(self, U: object) -> float:
        """计算控制差分总代价 J_du(U)。

        Args:
            U: 控制轨迹 ``(N, NU)``，N 必须等于权重行数。

        Returns:
            差分代价标量；N=1 时为 0.0。
        """
        Ua = self._validate_controls(U)
        total = 0.0
        for k in range(1, self._n_steps):
            r = Ua[k] - Ua[k - 1]
            total += float(r @ self._weights[k] @ r)
        return 0.5 * total

    def quadraticize(
        self, U: object
    ) -> tuple[tuple[F64, F64, F64, F64, F64], ...]:
        """把差分代价对 (u_k, p_k=u_{k-1}) 二次化。

        Args:
            U: 控制轨迹 ``(N, NU)``。

        Returns:
            长度 N 的元组，每步为 ``(dp, du, Hpp, Hup, Huu)``：
            ``dp`` 对旧控制 ``p_k=u_{k-1}``，``du`` 对 ``u_k``；
            矩阵形状均为 ``(NU, NU)``。k=0 全零。
        """
        Ua = self._validate_controls(U)
        steps: list[tuple[F64, F64, F64, F64, F64]] = []
        zero_u = np.zeros(self._n_u, dtype=np.float64)
        zero_uu = np.zeros((self._n_u, self._n_u), dtype=np.float64)
        for k in range(self._n_steps):
            if k == 0:
                steps.append(
                    (
                        zero_u.copy(),
                        zero_u.copy(),
                        zero_uu.copy(),
                        zero_uu.copy(),
                        zero_uu.copy(),
                    )
                )
                continue
            w = np.array(self._weights[k], dtype=np.float64, copy=True)
            r = Ua[k] - Ua[k - 1]
            dp = -(w @ r)
            du = w @ r
            steps.append(
                (
                    dp,
                    du,
                    w.copy(),
                    -w.copy(),
                    w.copy(),
                )
            )
        return tuple(steps)


class DiscreteAccelerationPenalty:
    """固定离散平均加速度权重 ``(N, NQ, NQ)`` 的纯 Python 转移惩罚。

    对第 k 个阶段（转移 ``x_k -> x_{k+1}``）::

        v_k = S_v x_k,  v_{k+1} = S_v x_{k+1}
        a_k = (v_{k+1} - v_k) / dt
        f_k = 1/2 * a_k^T W_k a_k

    ``S_v`` 取物理状态 ``[q, qdot]`` 的速度块（列索引 ``nq:2nq``）。
    ``x_{k+1}``、``A = ∂F/∂x``、``B = ∂F/∂u`` 由求解器通过 rollout /
    FD 线性化提供；本类不加载环境、不调用 ``env.step``、不推进或修改
    任何共享仿真状态。

    二次化返回的阶段块为 **Gauss–Newton** 型::

        G_x = (S_v A - S_v) / dt,   G_u = S_v B / dt
        l_x = G_x^T W a,  l_u = G_u^T W a
        l_xx = G_x^T W G_x,  l_ux = G_u^T W G_x,  l_uu = G_u^T W G_u

    即先用 ``A``/``B`` 把依赖 ``x_{k+1}`` 的梯度折叠回 ``(x_k, u_k)``，
    再对残差 ``a`` 做一阶近似构造二阶块。它**不含**动力学二阶导
    ``∂²F``、**不做 DDP**，因此不是总成本的精确 Hessian；启用非零
    权重时求解器必须使用 Python 完整 FD 线性化（``needs_full_fd``）。
    """

    #: 非零加速度权重要求完整 FD 动力学线性化（供 requirements/报告使用）。
    needs_full_fd = True

    def __init__(self, weights: object, dt: float, nq: int) -> None:
        """构造离散平均加速度惩罚。

        Args:
            weights: 形状 ``(N, NQ, NQ)`` 的权重数组，N>=1、NQ>=1；
                每个 W_k 必须有限、对称、半正定（凸惩罚）。
            dt: 控制步长（秒），必须有限且 >0。
            nq: 物理广义坐标维数（状态中 ``qdot`` 块大小为 nq，
                速度块位于索引 ``nq:2nq``）。

        Raises:
            TypeError: ``dt`` 不是实数、``nq`` 不是整数。
            ValueError: 形状、有限性、对称性、半正定性、dt<=0、
                NQ 与 ``nq`` 不一致等合同违规。
        """
        arr = as_float64(weights, name="discrete_acceleration.weights")
        if arr.ndim != 3:
            raise ValueError(
                "discrete_acceleration.weights 必须是三维 (N,NQ,NQ)，"
                f"实际形状 {tuple(arr.shape)}"
            )
        n_steps, block_nq, block_nq2 = (int(v) for v in arr.shape)
        if n_steps < 1:
            raise ValueError(
                "discrete_acceleration.weights 至少需要 1 行（N>=1）"
            )
        if isinstance(nq, bool) or not isinstance(nq, (int, np.integer)):
            raise TypeError(f"nq 必须是整数，实际 {type(nq).__name__}")
        n_q = int(nq)
        if n_q < 1:
            raise ValueError(f"nq 必须 >=1，实际 {n_q}")
        if block_nq != block_nq2:
            raise ValueError(
                "discrete_acceleration.weights 每个 W_k 必须是方阵，"
                f"实际 ({block_nq},{block_nq2})"
            )
        if block_nq < 1:
            raise ValueError("discrete_acceleration.weights 的 NQ 必须为正")
        if block_nq != n_q:
            raise ValueError(
                "discrete_acceleration.weights 的 NQ "
                f"({block_nq}) 与 nq ({n_q}) 不一致；"
                "状态速度块索引必须按同一 nq 解释"
            )
        if isinstance(dt, bool) or not isinstance(
            dt, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"dt 必须是实数，实际 {type(dt).__name__}")
        dt_value = float(dt)
        if not np.isfinite(dt_value) or dt_value <= 0.0:
            raise ValueError(f"dt 必须是有限正数，实际 {dt_value!r}")
        # 与 Qdu 一致：对称与 PSD 逐块校验，显式失败而非静默裁剪。
        for k in range(n_steps):
            block = arr[k]
            scale = max(1.0, float(np.max(np.abs(block))))
            asym = float(np.max(np.abs(block - block.T)))
            if asym > 1e-10 * scale:
                raise ValueError(
                    f"discrete_acceleration.weights[{k}] 必须对称："
                    f"最大非对称量 {asym:.3e} > 容差 {1e-10 * scale:.3e}"
                )
            eigvals = np.linalg.eigvalsh(block)
            tol = _PSD_TOL * max(1.0, float(np.max(np.abs(eigvals))))
            if float(np.min(eigvals)) < -tol:
                raise ValueError(
                    f"discrete_acceleration.weights[{k}] 必须半正定"
                    "（加速度是凸惩罚）："
                    f"最小特征值 {float(np.min(eigvals)):.3e} < -{tol:.3e}"
                )
        self._weights = copy_frozen(arr)
        self._n_steps = n_steps
        self._n_q = n_q
        self._dt = dt_value

    @property
    def weights(self) -> F64:
        """冻结的加速度权重数组 ``(N, NQ, NQ)``（只读）。"""
        return self._weights

    @property
    def horizon(self) -> int:
        """权重支持的阶段长度 N。"""
        return self._n_steps

    @property
    def nq(self) -> int:
        """物理广义坐标维数 NQ（状态速度块大小）。"""
        return self._n_q

    @property
    def dt(self) -> float:
        """控制步长（秒）。"""
        return self._dt

    def is_active(self, horizon: int) -> bool:
        """判断给定阶段长度下加速度项是否实际生效。

        与逐控制差分不同，``a_k`` 依赖本阶段的 ``x_{k+1}``，因此
        ``k=0`` 的转移也在窗口内：判断范围是 ``weights[0:horizon]``。

        Args:
            horizon: 阶段长度 N（必须 1 <= horizon <= 权重行数）。

        Returns:
            前 horizon 个阶段中存在非零 W_k 时为 True。

        Raises:
            TypeError: horizon 不是整数。
            ValueError: horizon 越界。
        """
        if isinstance(horizon, bool) or not isinstance(
            horizon, (int, np.integer)
        ):
            raise TypeError(
                f"horizon 必须是整数，实际 {type(horizon).__name__}"
            )
        n = int(horizon)
        if n < 1:
            raise ValueError(f"horizon 必须 >=1（N=0 被拒绝），实际 {n}")
        if n > self._n_steps:
            raise ValueError(
                f"horizon={n} 超出 discrete_acceleration.weights 行数 "
                f"{self._n_steps}；目标与权重必须按同一窗口构造"
            )
        return bool(np.any(self._weights[0:n] != 0.0))

    def describe(self, horizon: int) -> TermDescriptor:
        """声明给定窗口长度下的转移项描述（报告只读取声明字段）。

        ``enabled`` 复用 :meth:`is_active` 的活动性判定；``weight_values``
        为窗口内实际使用的权重块展平值，``weight_shape`` 与之对应，供
        reporting 在实例身份/项清单中声明真实有效权重。

        Args:
            horizon: 阶段长度 N（必须 1 <= N <= 权重行数）。

        Returns:
            冻结的项描述（role="transition"、Gauss–Newton 二阶方法）。

        Raises:
            TypeError: horizon 不是整数。
            ValueError: horizon 越界。
        """
        active = self.is_active(horizon)
        steps = min(int(horizon), self._n_steps)
        weights = np.ascontiguousarray(self._weights[:steps])
        return TermDescriptor(
            id=f"transition:{type(self).__name__}",
            role="transition",
            enabled=active,
            weight_values=tuple(float(v) for v in weights.ravel()),
            weight_shape=(steps, self._n_q, self._n_q),
            units="acceleration^2",
            gradient_method="analytic",
            hessian_method="gauss_newton",
            effective_definition=freeze_json_mapping(
                {
                    "kind": "discrete_average_acceleration",
                    "cost_function": (
                        "0.5 * a_k^T W_k a_k，"
                        "a_k = (v_{k+1}-v_k)/dt（一个控制步内的平均加速度）"
                    ),
                    "dt": float(self._dt),
                    "velocity_slice": (self._n_q, 2 * self._n_q),
                    "weights_shape": (steps, self._n_q, self._n_q),
                    "weights_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
                    "gradient_method": "analytic",
                    "hessian_method": "gauss_newton",
                    "hessian_derivation": (
                        "Gauss-Newton: G_x^T W_k G_x / G_u^T W_k G_u 等块，"
                        "不含 ∂²F 高阶项"
                    ),
                    "integration": (
                        "离散平均加速度（非 MuJoCo 瞬时 qacc；a_k 依赖 x_{k+1}）"
                    ),
                },
                name=f"DiscreteAccelerationPenalty.describe({int(horizon)}).effective_definition",
            ),
        )

    def _weights_at(self, k: int) -> tuple[int, F64]:
        """取第 k 个阶段的权重并校验索引。"""
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
            raise TypeError(f"k 必须是整数，实际 {type(k).__name__}")
        kk = int(k)
        if kk < 0 or kk >= self._n_steps:
            raise ValueError(
                f"k={kk} 越界；weights 支持 0..{self._n_steps - 1}"
            )
        return kk, self._weights[kk]

    def _validate_state_pair(
        self, x: object, x_next: object
    ) -> tuple[F64, F64]:
        """校验 ``x``/``x_next`` 为同长一维物理状态（至少包含速度块）。"""
        xa = as_float64(x, name="x")
        xna = as_float64(x_next, name="x_next")
        if xa.ndim != 1:
            raise ValueError(f"x 必须是一维状态，实际 {xa.ndim} 维")
        if xna.ndim != 1:
            raise ValueError(f"x_next 必须是一维状态，实际 {xna.ndim} 维")
        if xa.shape != xna.shape:
            raise ValueError(
                f"x 与 x_next 形状必须一致，实际 {xa.shape} vs {xna.shape}"
            )
        if xa.size < 2 * self._n_q:
            raise ValueError(
                f"状态长度 {xa.size} 不足以容纳 [q, qdot]（2*nq="
                f"{2 * self._n_q}）"
            )
        return xa, xna

    def cost(self, x: object, u: object, x_next: object, k: int) -> float:
        """计算第 k 个转移的离散平均加速度代价 ``f_k``。

        Args:
            x: 当前物理状态（布局 ``[q, qdot]``，长度 >= 2*nq）。
            u: 当前控制（协议要求；``a_k`` 由给出的 ``x_next`` 决定，
                本计值不使用 ``u``，仅做形状/有限性校验）。
            x_next: 调用方已 rollout 的下一物理状态（同 ``x`` 长度）。
            k: 阶段索引（0 <= k < horizon）。

        Returns:
            加速度代价标量。
        """
        xa, xna = self._validate_state_pair(x, x_next)
        ua = as_float64(u, name="u")
        if ua.ndim != 1:
            raise ValueError(f"u 必须是一维控制，实际 {ua.ndim} 维")
        _, w = self._weights_at(k)
        n_q = self._n_q
        v = xa[n_q : 2 * n_q]
        v_next = xna[n_q : 2 * n_q]
        acc = (v_next - v) / self._dt
        return 0.5 * float(acc @ w @ acc)

    def quadraticize(
        self,
        x: object,
        u: object,
        x_next: object,
        A: object,
        B: object,
        k: int,
    ) -> StageD:
        """把第 k 个转移的加速度代价二次化（Gauss–Newton 阶段块）。

        返回顺序与 ``StageD`` 合同一致：``(lx, lu, lxx, lux, luu)``，
        分别对 ``x_k`` 与 ``u_k``；``lxx``/``luu`` 精确对称。

        Args:
            x: 当前物理状态（``[q, qdot]``）。
            u: 当前控制 ``(NU,)``。
            x_next: 调用方已 rollout 的下一物理状态。
            A: 本步动力学对 ``x`` 的雅可比 ``(NX, NX)``。
            B: 本步动力学对 ``u`` 的雅可比 ``(NX, NU)``。
            k: 阶段索引（0 <= k < horizon）。

        Returns:
            ``(lx, lu, lxx, lux, luu)``，形状分别为
            ``(NX,)``、``(NU,)``、``(NX,NX)``、``(NU,NX)``、``(NU,NU)``。
        """
        xa, xna = self._validate_state_pair(x, x_next)
        ua = as_float64(u, name="u")
        if ua.ndim != 1:
            raise ValueError(f"u 必须是一维控制，实际 {ua.ndim} 维")
        n_x = int(xa.size)
        n_u = int(ua.size)
        Aa = as_float64(A, name="A")
        Ba = as_float64(B, name="B")
        require_shape(Aa, (n_x, n_x), name="A")
        require_shape(Ba, (n_x, n_u), name="B")
        _, w = self._weights_at(k)

        n_q = self._n_q
        # 选择矩阵 S_v：把 x 的物理速度块抽成 (NQ, NX)。
        sv = np.zeros((n_q, n_x), dtype=np.float64)
        sv[:, n_q : 2 * n_q] = np.eye(n_q)
        v = xa[n_q : 2 * n_q]
        v_next = xna[n_q : 2 * n_q]
        acc = (v_next - v) / self._dt
        # 复合残差雅可比：x_{k+1}=F(x,u) 已代入。
        gx = (sv @ Aa - sv) / self._dt
        gu = (sv @ Ba) / self._dt
        w_acc = w @ acc
        lx = gx.T @ w_acc
        lu = gu.T @ w_acc
        lxx = gx.T @ w @ gx
        lux = gu.T @ w @ gx
        luu = gu.T @ w @ gu
        # GN 形式本身对称；显式对称化只消除浮点舍入级非对称。
        lxx = 0.5 * (lxx + lxx.T)
        luu = 0.5 * (luu + luu.T)
        return lx, lu, lxx, lux, luu
