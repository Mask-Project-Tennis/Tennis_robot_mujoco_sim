"""规划目标统一计值与求解问题准备。

``PlanningObjective`` 把「纯局部目标」（``LocalCost``）、跨控制步的
控制差分惩罚（``ControlDifferencePenalty``）与转移惩罚（后续任务接入）
组合成一个可独立计值、可准备成求解器问题的最小合同对象。

职责边界：

- 只做纯计值、导数合并与按能力增广，不接触环境、不执行仿真、不写文件；
- 求解器/后端选择由调用方（``build_solver``）依据
  ``requirements(horizon)`` 决定；
- 输入数组在 ``prepare`` 中复制为写保护快照，外部修改不改变已准备问题；
- 普通局部目标保持原维度；仅当控制差分项真实生效时才增广 ``z=[x,p]``。

本模块不依赖 ``tennis.py``/``reference.py``/``sim`` 配置。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np

from src.ilqt.objectives.penalties import ControlDifferencePenalty
from src.ilqt.objectives.types import (
    F64,
    FrozenJsonMapping,
    LocalCost,
    ObjectiveRequirements,
    SolverReadyProblem,
    StageD,
    TermDescriptor,
    TransitionPenalty,
    as_float64,
    copy_frozen,
    freeze_json_mapping,
    require_shape,
    require_symmetric,
    validate_stage_derivatives,
    validate_terminal_derivatives,
    validate_trajectory,
)


def _transition_is_active(term: TransitionPenalty, horizon: int) -> bool:
    """判断转移惩罚在给定窗口长度下是否生效。

    ``TransitionPenalty`` 公开协议只要求 ``cost``/``quadraticize``；
    ``is_active`` 是可选（已文档化）的活动性提示。未声明该方法的合规项
    无法自证"全零/不生效"，因此保守视为生效（需要 full-FD 后端），不强迫
    插件实现未声明的接口。
    """
    probe = getattr(term, "is_active", None)
    if callable(probe):
        return bool(probe(horizon))
    return True


def _freeze_stage(stage: StageD) -> StageD:
    """把阶段导数五元组复制为独立写保护快照。

    局部项常复用同一组导数缓冲（Flyweight）；若直接保存
    ``running_derivatives`` 返回的视图，后续步会覆盖先前步的快照。
    这里立即复制，保证 ``prepare`` 输出的各步导数互不影响。
    """
    return (
        copy_frozen(stage[0]),
        copy_frozen(stage[1]),
        copy_frozen(stage[2]),
        copy_frozen(stage[3]),
        copy_frozen(stage[4]),
    )


class PlanningObjective:
    """组合目标：纯局部项 + 控制差分项（+ 预留转移项）。

    数学形式::

        J(X, U) = Σ_{k=0..N-1} l_k(x_k, u_k) + l_N(x_N)
                  + J_du(U) + Σ_k transition_k(x_k, u_k, x_(k+1))

    其中 ``J_du`` 由 :class:`ControlDifferencePenalty` 提供。计值入口只
    做一次轨迹级汇总，不对分项重复计值。
    """

    def __init__(
        self,
        local_cost: LocalCost,
        control_difference: ControlDifferencePenalty | None = None,
        transitions: tuple[TransitionPenalty, ...] = (),
        *,
        effective_identity: Mapping[str, object] | None = None,
    ) -> None:
        """构造组合目标。

        Args:
            local_cost: 纯局部目标（实现 ``LocalCost`` 协议）。
            control_difference: 控制差分惩罚；None 表示没有跨控制步项。
            transitions: 转移惩罚元组；本阶段只定义协议，生产装配由
                后续任务接入（此处实现通用合并，便于独立数值核验）。
            effective_identity: 目标实际生效配置的只读摘要（E1 实例身份
                上游事实，由工厂构建时填写）；None 表示该目标未声明。

        Raises:
            TypeError: local_cost/control_difference/transition 不满足接口，
                或 effective_identity 不是字符串键映射。
            ValueError: effective_identity 含非有限数值。
        """
        if not isinstance(local_cost, LocalCost):
            raise TypeError(
                "local_cost 必须实现 LocalCost 协议（running_cost/"
                "running_derivatives/terminal_cost/terminal_derivatives/"
                "breakdown/describe）"
            )
        if control_difference is not None and not isinstance(
            control_difference, ControlDifferencePenalty
        ):
            raise TypeError(
                "control_difference 必须是 ControlDifferencePenalty，"
                f"实际 {type(control_difference).__name__}"
            )
        transitions_tuple = tuple(transitions)
        for idx, term in enumerate(transitions_tuple):
            if not isinstance(term, TransitionPenalty):
                raise TypeError(
                    f"transitions[{idx}] 必须实现 TransitionPenalty 协议"
                    f"（cost/quadraticize），实际 {type(term).__name__}"
                )
        if effective_identity is not None and not isinstance(
            effective_identity, Mapping
        ):
            raise TypeError(
                "effective_identity 必须是字符串键映射（Mapping），"
                f"实际 {type(effective_identity).__name__}"
            )
        self._local_cost = local_cost
        self._control_difference = control_difference
        self._transitions = transitions_tuple
        self._effective_identity = (
            None
            if effective_identity is None
            else freeze_json_mapping(
                effective_identity,
                name="PlanningObjective.effective_identity",
            )
        )

    # ── 只读访问（工厂/报告/求解器装配只读，不暴露可写内部状态）──

    @property
    def local_cost(self) -> LocalCost:
        """纯局部目标实例。"""
        return self._local_cost

    @property
    def control_difference(self) -> ControlDifferencePenalty | None:
        """控制差分惩罚实例（可能为 None）。"""
        return self._control_difference

    @property
    def transitions(self) -> tuple[TransitionPenalty, ...]:
        """转移惩罚元组。"""
        return self._transitions

    def describe_effective(self) -> FrozenJsonMapping | None:
        """返回构建期填写的"实际生效配置"只读摘要（E1 实例身份上游事实）。

        摘要由工厂在构建时填写，包含 horizon/horizon_full、运动阶段、
        终端权重调度、实际 R 退火序列摘要、有效项清单与有效权重；全部数值
        有限（无上限的 ``inf`` 阈值以 ``None`` 表示）。未声明的目标返回 None。

        Returns:
            递归冻结的有限 JSON 映射；未声明时为 None。
        """
        return self._effective_identity

    # ── 计值 / 分解 ──

    def evaluate(self, X: object, U: object) -> float:
        """计算整条轨迹的目标值。

        Args:
            X: 状态轨迹 ``(N+1, NX)``。
            U: 控制轨迹 ``(N, NU)``。

        Returns:
            目标标量 ``J = Σ local.running + local.terminal + J_du + Σ transition``。
        """
        Xa, Ua, n_steps, _nx, _nu = validate_trajectory(X, U)
        total = 0.0
        for k in range(n_steps):
            total += float(self._local_cost.running_cost(Xa[k], Ua[k], k))
        total += float(self._local_cost.terminal_cost(Xa[n_steps]))
        if self._control_difference is not None:
            total += float(self._control_difference.cost(Ua))
        for term in self._transitions:
            for k in range(n_steps):
                total += float(term.cost(Xa[k], Ua[k], Xa[k + 1], k))
        return float(total)

    def breakdown(self, X: object, U: object) -> dict[str, float]:
        """按项 ID 分解整条轨迹目标值（诊断/报告用）。

        Args:
            X: 状态轨迹 ``(N+1, NX)``。
            U: 控制轨迹 ``(N, NU)``。

        Returns:
            项 ID → 该轨迹上的数值贡献；``control_difference`` 与
            ``transition[i]`` 为组合目标新增的键。
        """
        Xa, Ua, n_steps, _nx, _nu = validate_trajectory(X, U)
        parts: dict[str, float] = {
            str(key): float(value)
            for key, value in dict(
                self._local_cost.breakdown(Xa, Ua)  # type: ignore[arg-type]
            ).items()
        }
        if self._control_difference is not None:
            parts["control_difference"] = float(self._control_difference.cost(Ua))
        for idx, term in enumerate(self._transitions):
            value = 0.0
            for k in range(n_steps):
                value += float(term.cost(Xa[k], Ua[k], Xa[k + 1], k))
            parts[f"transition[{idx}]"] = float(value)
        return parts

    # ── 能力声明 ──

    def requirements(self, horizon: int) -> ObjectiveRequirements:
        """声明给定窗口长度下求解器需要的能力。

        Args:
            horizon: 控制窗口长度 N（必须 >=1；N=0 被拒绝）。

        Returns:
            冻结的能力需求数据。

        Raises:
            TypeError: horizon 不是整数。
            ValueError: horizon 越界、曲率合同声明非法或控制差分权重与
                窗口不一致。
        """
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
            raise TypeError(f"horizon 必须是整数，实际 {type(horizon).__name__}")
        n_steps = int(horizon)
        if n_steps < 1:
            raise ValueError(f"horizon 必须 >=1（N=0 被拒绝），实际 {n_steps}")
        augmented = False
        if self._control_difference is not None:
            augmented = bool(self._control_difference.is_active(n_steps))
        curvature = str(
            getattr(self._local_cost, "curvature_contract", "general_symmetric")
        )
        if curvature not in {"psd_local_model", "general_symmetric"}:
            raise ValueError(
                "local_cost.curvature_contract 只能是 psd_local_model 或 "
                f"general_symmetric，实际 {curvature!r}"
            )
        transitions = tuple(self._transitions)
        transitions_active = any(
            _transition_is_active(term, n_steps) for term in transitions
        )
        local_needs_full_fd = bool(
            getattr(self._local_cost, "needs_full_fd", False)
        )
        needs_full_fd = transitions_active or local_needs_full_fd
        supports_cpp = (
            (not augmented)
            and (not needs_full_fd)
            and curvature == "psd_local_model"
        )
        reasons: list[str] = [f"curvature_contract={curvature}"]
        if augmented:
            reasons.append("control_difference_active:needs_augmented_state")
        if transitions_active:
            reasons.append("transition_active:needs_full_fd")
        if local_needs_full_fd:
            reasons.append("local:needs_full_fd")
        reasons.append("cpp_local_psd_model" if supports_cpp else "python_only")
        return ObjectiveRequirements(
            needs_control_augmentation=augmented,
            needs_full_fd=needs_full_fd,
            supports_cpp=supports_cpp,
            curvature_contract=curvature,  # type: ignore[arg-type]
            reasons=tuple(reasons),
        )

    # ── 求解问题准备 ──

    def prepare(
        self,
        X: object,
        U: object,
        As: Any,
        Bs: Any,
    ) -> SolverReadyProblem:
        """合并局部/差分/转移导数并准备求解问题。

        物理局部目标保持原维度；控制差分项真实生效时增广
        ``z=[x,p]``：``p_0=0``、``p_(k+1)=u_k``，
        ``Abar=[[A,0],[0,0]]``、``Bbar=[[B],[I]]``。所有输出数组都是
        写保护快照，不受外部数组或局部项 Flyweight 缓冲修改影响。

        Args:
            X: 状态轨迹 ``(N+1, NX)``。
            U: 控制轨迹 ``(N, NU)``。
            As: 各步状态雅可比序列，长度 N，元素 ``(NX,NX)``。
            Bs: 各步控制雅可比序列，长度 N，元素 ``(NX,NU)``。

        Returns:
            ``SolverReadyProblem``。

        Raises:
            ValueError: 轨迹/雅可比/导数维度、有限性、对称性不合法，
                或 As/Bs 长度与 N 不一致。
        """
        Xa, Ua, n_steps, nx, nu = validate_trajectory(X, U)
        requirements = self.requirements(n_steps)

        if len(As) != n_steps or len(Bs) != n_steps:
            raise ValueError(
                f"As/Bs 长度必须等于控制步数 N={n_steps}："
                f"len(As)={len(As)}, len(Bs)={len(Bs)}"
            )
        a_list: list[F64] = []
        b_list: list[F64] = []
        for k in range(n_steps):
            a_k = as_float64(As[k], name=f"As[{k}]")
            b_k = as_float64(Bs[k], name=f"Bs[{k}]")
            require_shape(a_k, (nx, nx), name=f"As[{k}]")
            require_shape(b_k, (nx, nu), name=f"Bs[{k}]")
            a_list.append(a_k)
            b_list.append(b_k)

        # 1) 纯局部导数（统一校验，错误信息带 local/k/期望维度）
        stage_derivatives: list[StageD] = []
        for k in range(n_steps):
            derivative = self._local_cost.running_derivatives(Xa[k], Ua[k], k)
            stage_derivatives.append(
                _freeze_stage(
                    validate_stage_derivatives(
                        derivative, term_id="local", k=k, nx=nx, nu=nu
                    )
                )
            )
        terminal = validate_terminal_derivatives(
            self._local_cost.terminal_derivatives(Xa[n_steps]),
            term_id="local",
            nx=nx,
        )

        # 2) 转移惩罚：先合并到物理阶段导数（本阶段生产未接入）
        for idx, term in enumerate(self._transitions):
            for k in range(n_steps):
                contribution = validate_stage_derivatives(
                    term.quadraticize(
                        Xa[k], Ua[k], Xa[k + 1], a_list[k], b_list[k], k
                    ),
                    term_id=f"transition[{idx}]",
                    k=k,
                    nx=nx,
                    nu=nu,
                )
                base = stage_derivatives[k]
                stage_derivatives[k] = (
                    base[0] + contribution[0],
                    base[1] + contribution[1],
                    base[2] + contribution[2],
                    base[3] + contribution[3],
                    base[4] + contribution[4],
                )
        for k in range(n_steps):
            require_symmetric(stage_derivatives[k][2], name=f"local+transition k={k} lxx")
            require_symmetric(stage_derivatives[k][4], name=f"local+transition k={k} luu")

        if not requirements.needs_control_augmentation:
            return self._physical_problem(
                Xa, a_list, b_list, stage_derivatives, terminal, nx
            )

        # 3) 控制记忆增广：z=[x,p]，p_0=0，p_(k+1)=u_k
        assert self._control_difference is not None
        quadraticized = self._control_difference.quadraticize(Ua)
        nx_aug = nx + nu
        z = np.zeros((n_steps + 1, nx_aug), dtype=np.float64)
        z[:, :nx] = Xa
        z[0, nx:] = 0.0
        z[1:, nx:] = Ua

        a_aug: list[F64] = []
        b_aug: list[F64] = []
        for k in range(n_steps):
            a_ab = np.zeros((nx_aug, nx_aug), dtype=np.float64)
            a_ab[:nx, :nx] = a_list[k]
            b_ab = np.zeros((nx_aug, nu), dtype=np.float64)
            b_ab[:nx, :] = b_list[k]
            b_ab[nx:, :] = np.eye(nu, dtype=np.float64)
            a_aug.append(a_ab)
            b_aug.append(b_ab)

        stage_aug: list[StageD] = []
        for k in range(n_steps):
            lx, lu, lxx, lux, luu = stage_derivatives[k]
            dp, du, h_pp, h_up, h_uu = quadraticized[k]
            l_z = np.concatenate([lx, dp])
            l_zz = np.zeros((nx_aug, nx_aug), dtype=np.float64)
            l_zz[:nx, :nx] = lxx
            l_zz[nx:, nx:] = h_pp
            l_uz = np.concatenate([lux, h_up], axis=1)
            l_uu_aug = luu + h_uu
            require_symmetric(l_zz, name=f"augmented k={k} lzz")
            require_symmetric(l_uu_aug, name=f"augmented k={k} luu")
            stage_aug.append((l_z, lu + du, l_zz, l_uz, l_uu_aug))

        terminal_lx, terminal_lxx = terminal
        terminal_lx_aug = np.concatenate(
            [terminal_lx, np.zeros(nu, dtype=np.float64)]
        )
        terminal_lxx_aug = np.zeros((nx_aug, nx_aug), dtype=np.float64)
        terminal_lxx_aug[:nx, :nx] = terminal_lxx

        return SolverReadyProblem(
            Z=copy_frozen(z),
            As=tuple(copy_frozen(a) for a in a_aug),
            Bs=tuple(copy_frozen(b) for b in b_aug),
            stage_derivatives=cast(
                Any,
                tuple(
                    tuple(copy_frozen(array) for array in step)
                    for step in stage_aug
                ),
            ),
            terminal_derivatives=(
                copy_frozen(terminal_lx_aug),
                copy_frozen(terminal_lxx_aug),
            ),
            physical_nx=nx,
            control_memory_enabled=True,
        )

    def _physical_problem(
        self,
        Xa: F64,
        As: list[F64],
        Bs: list[F64],
        stage_derivatives: list[StageD],
        terminal: tuple[F64, F64],
        nx: int,
    ) -> SolverReadyProblem:
        """未增广时的求解问题（保持物理维度）。"""
        return SolverReadyProblem(
            Z=copy_frozen(Xa),
            As=tuple(copy_frozen(a) for a in As),
            Bs=tuple(copy_frozen(b) for b in Bs),
            stage_derivatives=cast(
                Any,
                tuple(
                    tuple(copy_frozen(array) for array in step)
                    for step in stage_derivatives
                ),
            ),
            terminal_derivatives=(
                copy_frozen(terminal[0]),
                copy_frozen(terminal[1]),
            ),
            physical_nx=nx,
            control_memory_enabled=False,
        )


class LegacyRunningCostAdapter:
    """把旧 ``RunningCost`` 显式适配为 ``LocalCost``。

    旧生产/测试调用者只提供三参数运行代价（并可能提供终端代价）。
    适配后统一在 ``breakdown`` 中记作 ``legacy_local_total``，
    曲率合同保守声明为 ``general_symmetric``（旧实现未声明 PSD 性质），
    因此不会被误送进 C++ 局部内核。
    """

    def __init__(self, running_cost: object, terminal_cost: object | None = None) -> None:
        """构造适配器。

        Args:
            running_cost: 实现 ``running_cost(x,u,k)`` 与
                ``running_derivatives(x,u,k)`` 的旧对象。
            terminal_cost: 可选的旧终端对象（``terminal_cost(x)`` /
                ``terminal_derivatives(x)``）；None 表示终端代价为 0。

        Raises:
            TypeError: running_cost 缺少必要方法。
        """
        for method_name in ("running_cost", "running_derivatives"):
            if not callable(getattr(running_cost, method_name, None)):
                raise TypeError(
                    f"legacy running_cost 缺少 {method_name}() 方法"
                )
        if terminal_cost is not None:
            for method_name in ("terminal_cost", "terminal_derivatives"):
                if not callable(getattr(terminal_cost, method_name, None)):
                    raise TypeError(
                        f"legacy terminal_cost 缺少 {method_name}() 方法"
                    )
        self._running_cost: Any = running_cost
        self._terminal_cost: Any | None = terminal_cost
        #: 旧实现未声明局部模型 PSD 性质：保守走 general_symmetric。
        self.curvature_contract = "general_symmetric"

    def running_cost(self, x: F64, u: F64, k: int) -> float:
        """计算旧运行代价。"""
        return float(self._running_cost.running_cost(x, u, k))

    def running_derivatives(self, x: F64, u: F64, k: int) -> StageD:
        """返回旧运行导数五元组（由求解器负责复制）。"""
        return self._running_cost.running_derivatives(x, u, k)  # type: ignore[no-any-return]

    def terminal_cost(self, x: F64) -> float:
        """计算旧终端代价；未提供时为 0。"""
        if self._terminal_cost is None:
            return 0.0
        return float(self._terminal_cost.terminal_cost(x))

    def terminal_derivatives(self, x: F64) -> tuple[F64, F64]:
        """返回旧终端导数；未提供时为零。"""
        if self._terminal_cost is not None:
            lx, lxx = self._terminal_cost.terminal_derivatives(x)
            return np.asarray(lx, dtype=np.float64), np.asarray(lxx, dtype=np.float64)
        xa = np.asarray(x, dtype=np.float64)
        nx = int(xa.shape[0])
        return np.zeros(nx), np.zeros((nx, nx))

    def breakdown(self, X: F64, U: F64) -> dict[str, float]:
        """把整条轨迹的旧运行代价汇总为 ``legacy_local_total``。"""
        Xa, Ua, n_steps, _nx, _nu = validate_trajectory(X, U)
        total = 0.0
        for k in range(n_steps):
            total += float(self._running_cost.running_cost(Xa[k], Ua[k], k))
        if self._terminal_cost is not None:
            total += float(self._terminal_cost.terminal_cost(Xa[n_steps]))
        return {"legacy_local_total": float(total)}

    def describe(self) -> tuple[TermDescriptor, ...]:
        """旧运行代价只有一个不可拆分的 ``legacy_local_total`` 描述。"""
        return (
            TermDescriptor(
                id="legacy_local_total",
                role="running",
                enabled=True,
                weight_values=(),
                weight_shape=(),
                units="未声明（旧 RunningCost 适配）",
                gradient_method="旧 RunningCost 提供",
                hessian_method="旧 RunningCost 提供",
            ),
        )
