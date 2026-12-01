"""Tube + Softmin 代价包装器（T3 重构版）。

本模块提供两个正交的鲁棒层能力，可以单独启用，也可以组合成完整 Tube 终端：

- **空间走廊运行代价**（``enable_corridor``）：在候选击球窗口内的每个 iLQR 步，
  用 hinge 二次惩罚约束末端到「球轨迹线」的垂直偏离；走廊内零代价、走廊外温和惩罚。
  速度/法向不对齐由终端项负责，走廊只做空间引导，不绑定「时间-空间」对应。
- **候选化 softmin 击球终端**（``enable_softmin``）：把候选化击球项替换为多个候选
  击球位姿的 log-sum-exp 聚合，容忍击球时刻的预测不确定性；求解器只需到达某个
  候选位姿即可获得低代价。

T3 重构（objective-refactor-v1）要点：

- 走廊与 softmin 的 FK **全部经共享** :class:`~src.ilqt.cost.FKContext` 获取
  （``fk.update(x)`` + ``p_ee``/``v_ee``/``J_p``/``n_rack``/``J_n``/
  ``velocity_jacobian``），不再直接调用 ``env.set_arm_state``；``CompositeCost``
  已声明 ``fk``，wrapper 与其共享同一份 FK 缓存，避免重复前向。
- **额外终端项显式叠加**：softmin 分支只替换 ``hit_term``（候选化击球项），
  ``extra_terminal_terms`` 的代价与导数逐项累加；击球项绝不双计——softmin 分支
  不再调用 ``base_cost.terminal_cost``。
- softmin 终端 Hessian 采用 **weighted Gauss-Newton 近似**
  ``Σ_i α_i J_iᵀ Q J_i``（省略 softmin 权重一阶协方差修正项与候选代价二阶
  曲率项），因此这里**不宣称精确 Hessian**；一阶梯度是精确的 α 加权。
- ``describe()``/``breakdown()`` 使 wrapper 满足 :class:`~src.ilqt.objectives.types.LocalCost`
  合同；走廊描述 ``id="running:tube_corridor"``、``hessian_method="gauss_newton"``。
- 维度无关：NQ/NX 取自 env 实例属性（RM65 n=6 / BoundRobotEnv n=7 通吃）。

消融组合（由 :func:`src.ilqt.objectives.tennis.assemble_tennis_local_cost` 装配）：

- ``none``：无走廊、无 softmin（直接返回 CompositeCost）；
- ``tube_only``：仅走廊（:class:`TubeOnlyCost`）；
- ``softmin_only``：仅 softmin 终端（:class:`SoftminOnlyCost`）；
- ``full``：走廊 + softmin（:class:`TubeHittingCostWrapper` 默认值）。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from src.ilqt.cost import CompositeCost, FKContext
from src.ilqt.objectives.types import (
    StageD,
    TermDescriptor,
    TerminalD,
    freeze_json_mapping,
    validate_trajectory,
)
from src.ilqt.tube_types import (
    HittingTube,
    TubeConfig,
)

# base_cost 类型别名：旧 HittingCost 巨石已删除（Task 16），现在统一为 CompositeCost。
# 保留别名以维持 TubeHittingCostWrapper 构造签名的语义化类型标注。
BaseCost = CompositeCost

if TYPE_CHECKING:
    from src.ilqt.components.protocols import TerminalTerm
    from src.ilqt.robot_env_protocol import RobotEnv


logger = logging.getLogger(__name__)


def _definition_matrix(matrix: np.ndarray) -> tuple[tuple[float, ...], ...]:
    """把权重矩阵转换为可冻结的有限嵌套元组（有效定义要求可查内容）。"""
    array = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("effective_definition 不接受非有限权重元素")
    return tuple(tuple(float(value) for value in row) for row in array)

# 标称拍面半径（米）。实际走廊半宽优先取 TubeConfig.corridor_radius。
RACKET_RADIUS: float = 0.12

# 旧式 base_cost（未声明 hit_term 的 CompositeCost 构造）兼容回退：仅提示一次，
# 避免 MPC 每次重规划重建 wrapper 时刷屏。新代码应显式传 hit_term=
_LEGACY_HIT_FALLBACK_WARNED: bool = False


def _quadratic_matrix(value: Any, name: str) -> np.ndarray:
    """把 (3,) 对角向量或 (3,3) 矩阵规范化为二次型权重矩阵。

    Args:
        value: 3 维对角向量或 3x3 矩阵。
        name: 参数名（用于错误信息）。

    Returns:
        形状 (3, 3) 的 float64 矩阵。

    Raises:
        ValueError: 形状不合法或含非有限值。
    """
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (3,):
        arr = np.diag(arr)
    if arr.shape != (3, 3):
        raise ValueError(f"{name} 形状必须为 (3,) 或 (3,3)，实际为 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} 必须全部为有限值")
    return arr


def _log_weights(weights: np.ndarray) -> np.ndarray:
    """计算候选权重的自然对数，零权重映射为 -inf。

    注意：按 T3 合同不使用 ``np.log(w + 1e-30)`` 的平滑 floor；权重非负且总和
    为正已在装配/重建时校验，零权重在 log-sum-exp 中权重恰为 0。

    Args:
        weights: 候选权重 (M,)。

    Returns:
        对数权重 (M,)，零权重项为 -inf。
    """
    log_w = np.full(weights.shape, -np.inf, dtype=np.float64)
    positive = weights > 0.0
    log_w[positive] = np.log(weights[positive])
    return log_w


class TubeHittingCostWrapper:
    """包装 CompositeCost，组合空间走廊运行代价与候选化 softmin 击球终端。

    维度无关（阶段 3 Task 3.6）：env 仅要求满足 RobotEnv 协议
    （RM65Env n=6 / BoundRobotEnv n=7 通吃），NQ/NX 取实例属性；
    走廊/softmin 的导数缓冲维数全部随 env。

    空间走廊（hinge loss）：
      - 走廊半宽 = ``TubeConfig.corridor_radius``（标称 0.12 m）
      - ``margin = perp_dist - r``；走廊内（margin <= 0）零代价，走廊外二次惩罚
      - ``cost_k = 0.5 * scale_k * Q_p_tube * max(0, margin)^2``

    Softmin 多终端代价：
      - 对每个候选 i 计算
        ``c_i = 0.5*||p_ee - p_ball_i||²_Qp + 0.5*||v_ee - v_des_i||²_Qv
                + 0.5*Q_n*||n_rack - n_des_i||²``
      - 聚合 ``-log(Σ_i w_i exp(-β c_i)) / β``（log-sum-exp 减最大值稳定化）
      - 一阶梯度 ``Σ_i α_i ∂c_i/∂x``（精确 α 加权）
      - Hessian 采用 weighted Gauss-Newton：``Σ_i α_i J_iᵀ Q J_i``；由于省略了
        softmin 权重的协方差修正项与候选代价二阶曲率项，**这是近似而非精确 Hessian**。
    """

    #: 标称拍面半径（米）；实际值优先取配置。
    RACKET_RADIUS: float = RACKET_RADIUS

    #: 局部模型曲率契约：走廊与 softmin 的 Hessian 均为 PSD 局部模型近似。
    curvature_contract: str = "psd_local_model"

    #: 是否必须启用完整有限差分：否（导数全部解析/weighted-GN 给出）。
    needs_full_fd: bool = False

    def __init__(
        self,
        env: RobotEnv,
        base_cost: BaseCost,
        hitting_tube: HittingTube,
        horizon: int,
        config: TubeConfig,
        *,
        enable_corridor: bool = True,
        enable_softmin: bool | None = None,
    ) -> None:
        """初始化 Tube 代价包装器。

        Args:
            env: 满足 RobotEnv 协议的环境实例（维数任意，n=6/7）。
            base_cost: 基础代价实例（CompositeCost，提供运行代价与终端代价）。
            hitting_tube: 击球管道（候选窗口与候选位姿）。
            horizon: 规划地平线步数（非负）。
            config: Tube 配置。
            enable_corridor: 是否启用空间走廊运行代价（keyword-only）。
            enable_softmin: 是否启用候选化 softmin 击球终端（keyword-only）。
                None 时取 ``config.use_softmin_terminal``。

        Raises:
            ValueError: horizon 为负、softmin β 非有限/非正、候选数据或权重非法。
        """
        self.env = env
        self.base_cost = base_cost
        self.hitting_tube = hitting_tube
        self.horizon = int(horizon)
        if self.horizon < 0:
            raise ValueError(f"horizon 必须为非负整数，实际为 {horizon!r}")
        self.config = config

        # 共享 FK 上下文：CompositeCost 已声明 fk；旧式/测试 mock base 缺失时自建。
        base_fk = getattr(base_cost, "fk", None)
        self.fk: FKContext = base_fk if base_fk is not None else FKContext(env)

        self._n_q = self._resolve_dimension("NQ", "J_p", 1)
        self._n_x = self._resolve_dimension("NX", "J_n", 2)

        # ── 显式终端项集合（禁止靠 hasattr 猜测角色；仅保留旧式 base 的兼容回退）──
        self._hit_term: TerminalTerm | None = getattr(base_cost, "hit_term", None)
        self._legacy_hit_term: TerminalTerm | None = None
        has_extra_attr = hasattr(base_cost, "extra_terminal_terms")
        extra_terms = tuple(getattr(base_cost, "extra_terminal_terms", ()) or ())
        if self._hit_term is None:
            # 旧式 CompositeCost（脚本仍在用 3 位置参数构造）+ 测试 mock 的兼容路径。
            self._legacy_hit_term = self._find_legacy_hit_term()
            if self._legacy_hit_term is not None:
                extra_terms = tuple(
                    term for term in extra_terms if term is not self._legacy_hit_term
                )
                self._warn_legacy_hit_fallback()
        elif not has_extra_attr:
            # base 声明了 hit_term 但没有 extra_terminal_terms 属性：从 terminal_terms 推导。
            terminal_terms = tuple(getattr(base_cost, "terminal_terms", ()) or ())
            extra_terms = tuple(
                term for term in terminal_terms if term is not self._hit_term
            )
        if self._hit_term is not None and any(
            term is self._hit_term for term in extra_terms
        ):
            raise ValueError(
                "extra_terminal_terms 不得包含 hit_term：击球终端只由 hit_term 承担，"
                "否则 softmin 分支会重复计入击球项"
            )
        self._extra_terms: tuple[TerminalTerm, ...] = extra_terms

        # ── Tube 权重/几何参数 ──
        self._tube_ratio = float(config.tube_cost_ratio)
        self._current_ratio = float(config.tube_cost_ratio)
        self._anchor_alpha: float = 0.9
        self._Q_p_tube = float(config.Q_p_tube)
        self._Q_v_tube = float(config.Q_v_tube)
        self._Q_n_tube = float(config.Q_n_tube)
        # 走廊半宽：标称 = 拍半径 RACKET_RADIUS，敏感性实验可经 TubeConfig 覆盖
        self._r_racket: float = float(config.corridor_radius)

        # ── 两个正交开关 ──
        self._enable_corridor: bool = bool(enable_corridor)
        if enable_softmin is None:
            self._use_softmin = bool(config.use_softmin_terminal)
        else:
            self._use_softmin = bool(enable_softmin)

        # softmin 参数与 β 早失败校验（即使候选数 <= 1 也校验配置合法性）
        self._softmin_beta = float(config.softmin_beta)
        if self._use_softmin and (
            not np.isfinite(self._softmin_beta) or self._softmin_beta <= 0.0
        ):
            raise ValueError(
                "softmin 已启用，但 softmin_beta 必须为有限正数，"
                f"实际为 {config.softmin_beta!r}"
            )

        # ── 走廊/候选缓存（属性名与旧实现保持一致，供诊断与既有测试读取）──
        self._tube_steps: set[int] = set()
        self._tube_weight_scales: dict[int, float] = {}
        self._d_ball: np.ndarray = np.zeros(3)
        self._P_perp: np.ndarray = np.zeros((3, 3))
        self._p_ball_ref: np.ndarray = np.zeros(3)
        self._n_des_common: np.ndarray = np.zeros(3)
        self._p_ball_candidates: np.ndarray = np.zeros((0, 3))
        self._v_des_candidates: np.ndarray = np.zeros((0, 3))
        self._n_des_candidates: np.ndarray = np.zeros((0, 3))
        self._candidate_weights: np.ndarray = np.zeros(0)
        # 可解释性日志：最近一次 softmin 权重与候选代价
        self._last_softmin_alphas: np.ndarray = np.zeros(0)
        self._last_softmin_costs: np.ndarray = np.zeros(0)
        # 可解释性日志：最近一次走廊 hinge margin（按步）
        self._last_tube_margins: dict[int, float] = {}
        # 兼容：旧式 fk 缺少 velocity_jacobian 时只提示一次
        self._velocity_fallback_warned: bool = False

        self._rebuild_tube_maps(hitting_tube, self.horizon)

    # ------------------------------------------------------------------
    # 公开只读属性
    # ------------------------------------------------------------------

    @property
    def enable_corridor(self) -> bool:
        """是否启用空间走廊运行代价。"""
        return self._enable_corridor

    @property
    def enable_softmin(self) -> bool:
        """是否启用候选化 softmin 击球终端。"""
        return self._use_softmin

    @property
    def _softmin_active(self) -> bool:
        """softmin 是否在本次求值中真正生效（启用且候选数 > 1）。"""
        return self._use_softmin and self._p_ball_candidates.shape[0] > 1

    # ------------------------------------------------------------------
    # 维度与终端项解析
    # ------------------------------------------------------------------

    def _resolve_dimension(self, env_attr: str, fk_attr: str, multiple: int) -> int:
        """解析 NQ/NX 维数：优先 env 属性，其次 FK 缓冲形状。

        Args:
            env_attr: env 上的维数属性名（"NQ"/"NX"）。
            fk_attr: FK 上下文上可推断该维度的缓冲属性名（"J_p"/"J_n"）。
            multiple: 推断值相对另一维度的倍数（NX=2*NQ）。

        Returns:
            解析出的维数。

        Raises:
            ValueError: 无法解析出正的维数。
        """
        value = int(getattr(self.env, env_attr, 0) or 0)
        if value > 0:
            return value
        buffer = getattr(self.fk, fk_attr, None)
        if buffer is not None and np.ndim(buffer) == 2 and buffer.shape[1] > 0:
            return int(buffer.shape[1])
        if multiple == 2:
            return 2 * self._resolve_dimension("NQ", "J_p", 1)
        raise ValueError(f"无法从 env 或 FK 上下文解析 {env_attr} 维数")

    def _find_legacy_hit_term(self) -> TerminalTerm | None:
        """旧式 base（未声明 hit_term）兼容：从 terminal_terms 中识别击球项。

        仅用于兼容 ``CompositeCost(env, running_terms, terminal_terms)`` 旧构造
        与测试 mock；新代码必须显式传 ``hit_term=``，装配层
        :func:`src.ilqt.objectives.tennis.assemble_tennis_local_cost` 不走本回退。

        Returns:
            首个带击球目标属性（``p_hit``/``Q_p``）的终端项；找不到返回 None。
        """
        terminal_terms = getattr(self.base_cost, "terminal_terms", None)
        if not terminal_terms:
            return None
        for term in terminal_terms:
            if hasattr(term, "p_hit") and hasattr(term, "Q_p"):
                return term
        return None

    @staticmethod
    def _warn_legacy_hit_fallback() -> None:
        """旧式 base 回退识别击球项时提示一次（进程级去重）。"""
        global _LEGACY_HIT_FALLBACK_WARNED
        if _LEGACY_HIT_FALLBACK_WARNED:
            return
        logger.warning(
            "TubeHittingCostWrapper: base_cost 未声明 hit_term，已从 terminal_terms "
            "回退识别击球项（兼容旧式 CompositeCost 构造）；请改用 "
            "CompositeCost(..., hit_term=hit_term) 显式声明击球角色"
        )
        _LEGACY_HIT_FALLBACK_WARNED = True

    def _resolve_softmin_weight_source(self) -> Any:
        """返回 softmin 候选权重来源（显式 hit_term > 旧式回退项 > base 自身）。

        Returns:
            暴露 ``Q_p``/``Q_v``/``Q_n`` 属性的对象。

        Raises:
            ValueError: 均不可用时在取权重处抛出（见 :meth:`_resolve_softmin_matrices`）。
        """
        if self._hit_term is not None:
            return self._hit_term
        if self._legacy_hit_term is not None:
            return self._legacy_hit_term
        return self.base_cost

    # ------------------------------------------------------------------
    # 候选窗口/权重重建与校验
    # ------------------------------------------------------------------

    def _rebuild_tube_maps(self, tube: HittingTube, horizon: int) -> None:
        """重建候选步集合、权重缓存、球轨迹线与 softmin 候选数组。

        Args:
            tube: 新的击球管道。
            horizon: 规划地平线步数。

        Raises:
            ValueError: 候选数据形状/有限性/权重非法。
        """
        self._validate_tube_data(tube)
        self._last_tube_margins.clear()
        self._tube_steps.clear()
        self._tube_weight_scales.clear()

        k_candidates = np.asarray(tube.k_candidates)
        num_candidates = int(k_candidates.shape[0])
        if num_candidates == 0:
            self._d_ball = np.zeros(3)
            self._P_perp = np.zeros((3, 3))
            self._p_ball_ref = np.zeros(3)
            self._n_des_common = np.zeros(3)
            self._p_ball_candidates = np.zeros((0, 3))
            self._v_des_candidates = np.zeros((0, 3))
            self._n_des_candidates = np.zeros((0, 3))
            self._candidate_weights = np.zeros(0)
            return

        p_ball = np.asarray(tube.p_ball, dtype=np.float64)
        v_racket_des = np.asarray(tube.v_racket_des, dtype=np.float64)
        n_racket_des = np.asarray(tube.n_racket_des, dtype=np.float64)
        weights = np.asarray(tube.weights, dtype=np.float64)

        # 候选步与走廊权重（仅启用走廊时注入运行代价步集合）
        if self._enable_corridor:
            for i in range(num_candidates):
                k = int(k_candidates[i])
                if 0 <= k < horizon:
                    self._tube_steps.add(k)
                    self._tube_weight_scales[k] = (
                        float(weights[i]) * self._current_ratio
                    )

        # 球轨迹线方向：窗口内所有候选球速度的加权平均方向
        weights_col = weights[:, np.newaxis]
        v_ball_mean = np.sum(weights_col * np.asarray(tube.v_ball, dtype=np.float64), axis=0)
        v_norm = float(np.linalg.norm(v_ball_mean))
        if v_norm > 1e-6:
            self._d_ball = v_ball_mean / v_norm
        else:
            self._d_ball = np.array([0.0, -1.0, 0.0])

        # 垂直投影矩阵：P_perp = I - d_ball d_ballᵀ
        self._P_perp = np.eye(3) - np.outer(self._d_ball, self._d_ball)

        # 参考点：best_k 时刻的球位置（走廊中心线上的参考）
        best_idx = int(np.argmin(np.abs(k_candidates - float(tube.best_k))))
        self._p_ball_ref = p_ball[best_idx].copy()
        # 法向量：best_k 对应的拍面法向（保留旧属性以兼容诊断侧引用）
        self._n_des_common = n_racket_des[best_idx].copy()

        # softmin 多终端候选（副本，避免上游原地修改影响缓存）
        self._p_ball_candidates = p_ball.copy()
        self._v_des_candidates = v_racket_des.copy()
        self._n_des_candidates = n_racket_des.copy()
        self._candidate_weights = weights.copy()

        top_k = min(3, num_candidates)
        top_indices = np.argsort(self._candidate_weights)[-top_k:][::-1]
        weight_summary = ", ".join(
            f"k={int(k_candidates[i])}:w={self._candidate_weights[i]:.3f}"
            for i in top_indices
        )
        logger.debug("[Softmin诊断] 候选权重TOP3: %s", weight_summary)

    def _validate_tube_data(self, tube: HittingTube) -> None:
        """校验击球管道候选数据（形状/有限性/权重非负且总和为正）。

        Args:
            tube: 待校验的击球管道。

        Raises:
            ValueError: 任一字段非法（早失败，避免 NaN 静默传播到求解器）。
        """
        k_candidates = np.asarray(tube.k_candidates)
        if k_candidates.ndim != 1:
            raise ValueError(
                "HittingTube.k_candidates 必须是一维数组，"
                f"实际 ndim={k_candidates.ndim}"
            )
        num_candidates = int(k_candidates.shape[0])
        if num_candidates > 0 and not np.all(np.isfinite(k_candidates.astype(np.float64))):
            raise ValueError("HittingTube.k_candidates 必须全部为有限值")

        for name, value in (
            ("p_ball", tube.p_ball),
            ("v_racket_des", tube.v_racket_des),
            ("n_racket_des", tube.n_racket_des),
            ("v_ball", tube.v_ball),
        ):
            array = np.asarray(value, dtype=np.float64)
            if array.shape != (num_candidates, 3):
                raise ValueError(
                    f"HittingTube.{name} 形状必须为 ({num_candidates}, 3)，"
                    f"实际为 {array.shape}"
                )
            if not np.all(np.isfinite(array)):
                raise ValueError(f"HittingTube.{name} 必须全部为有限值")

        weights = np.asarray(tube.weights, dtype=np.float64)
        if weights.shape != (num_candidates,):
            raise ValueError(
                f"HittingTube.weights 形状必须为 ({num_candidates},)，"
                f"实际为 {weights.shape}"
            )
        if num_candidates > 0:
            if not np.all(np.isfinite(weights)):
                raise ValueError("HittingTube.weights 必须全部为有限值")
            if np.any(weights < 0.0):
                raise ValueError("HittingTube.weights 必须非负")
            if float(np.sum(weights)) <= 0.0:
                raise ValueError("HittingTube.weights 总和必须为正（softmin/log-sum-exp 归一化需要）")
            if not np.isfinite(float(tube.best_k)):
                raise ValueError(f"HittingTube.best_k 必须为有限值，实际为 {tube.best_k!r}")

    def _resolve_softmin_matrices(self) -> tuple[np.ndarray, np.ndarray, float]:
        """读取 softmin 候选代价的二次型权重 (Q_p, Q_v, Q_n)。

        权重每次求值实时从击球终端项读取，支持 MPC far/near 阶段的
        ``update_weights`` 缩放；不做跨调用缓存。

        Returns:
            (Q_p(3,3), Q_v(3,3), Q_n 标量)。

        Raises:
            ValueError: 未声明 hit_term 且 base 不提供 Q_p/Q_v/Q_n（旧式 base 兼容失败），
                或权重形状非法。
        """
        source = self._resolve_softmin_weight_source()
        try:
            q_p = _quadratic_matrix(source.Q_p, "Q_p")
            q_v = _quadratic_matrix(source.Q_v, "Q_v")
            q_n = float(source.Q_n)
        except (AttributeError, RuntimeError, TypeError) as exc:
            raise ValueError(
                "softmin 击球终端需要显式 hit_term（base_cost 未提供 Q_p/Q_v/Q_n）；"
                "请用 CompositeCost(..., hit_term=hit_term) 装配，禁止靠 hasattr 猜测角色"
            ) from exc
        if not np.isfinite(q_n) or q_n < 0.0:
            raise ValueError(f"Q_n 必须为非负有限标量，实际为 {q_n!r}")
        return q_p, q_v, q_n

    # ------------------------------------------------------------------
    # 走廊代价（值/导数）
    # ------------------------------------------------------------------

    def _compute_tube_cost_at_k(self, x: np.ndarray, k: int) -> float:
        """计算步骤 k 处的空间走廊 hinge 代价值。

        Args:
            x: 状态 ``[q, qdot]``，形状 (NX,)。
            k: iLQR 步索引。

        Returns:
            该步走廊代价（未启用走廊或 k 不在窗口内时为 0）。
        """
        if not self._enable_corridor or k not in self._tube_steps:
            return 0.0
        self.fk.update(np.asarray(x, dtype=np.float64))
        scale = self._tube_weight_scales.get(k, 1.0)
        margin, _dp_perp, _perp_dist = self._corridor_geometry()
        pos_err = max(0.0, margin)
        return float(0.5 * scale * self._Q_p_tube * pos_err**2)

    def _compute_tube_derivatives_at_k(
        self, x: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """计算步骤 k 处空间走廊 hinge 代价的梯度与 Hessian（解析）。

        走廊内（margin <= 0）与轴线奇点（perp_dist <= 1e-8）处导数置零。

        Args:
            x: 状态 ``[q, qdot]``，形状 (NX,)。
            k: iLQR 步索引。

        Returns:
            (l_x(NX,), l_xx(NX,NX))，仅 q 块非零。
        """
        l_x = np.zeros(self._n_x)
        l_xx = np.zeros((self._n_x, self._n_x))
        if not self._enable_corridor or k not in self._tube_steps:
            return l_x, l_xx

        self.fk.update(np.asarray(x, dtype=np.float64))
        scale = self._tube_weight_scales.get(k, 1.0)
        margin, dp_perp, perp_dist = self._corridor_geometry()
        self._last_tube_margins[k] = margin

        if margin > 0.0 and perp_dist > 1e-8:
            dp_perp_hat = dp_perp / perp_dist
            grad_perp_q = dp_perp_hat @ self._P_perp @ self.fk.J_p
            l_x[: self._n_q] += self._Q_p_tube * margin * grad_perp_q
            l_xx[: self._n_q, : self._n_q] += self._Q_p_tube * np.outer(
                grad_perp_q, grad_perp_q
            )

        l_x *= scale
        l_xx *= scale
        return l_x, l_xx

    def _corridor_geometry(self) -> tuple[float, np.ndarray, float]:
        """计算当前 FK 状态下的走廊几何量（要求 fk 已 update）。

        Returns:
            (margin, dp_perp(3,), perp_dist)；margin = perp_dist - 走廊半宽。
        """
        dp = self.fk.p_ee - self._p_ball_ref
        dp_perp = self._P_perp @ dp
        perp_dist = float(np.linalg.norm(dp_perp))
        margin = perp_dist - self._r_racket
        return margin, dp_perp, perp_dist

    # ------------------------------------------------------------------
    # softmin 终端（值/导数）
    # ------------------------------------------------------------------

    def _candidate_costs(
        self,
        p_ee: np.ndarray,
        v_ee: np.ndarray,
        n_rack: np.ndarray,
        q_p: np.ndarray,
        q_v: np.ndarray,
        q_n: float,
    ) -> np.ndarray:
        """计算全部候选的二次击球代价 (M,)（向量化，无 Python 数组循环）。

        Args:
            p_ee: 末端位置 (3,)，来自 fk 缓存。
            v_ee: 末端速度 (3,)，来自 fk 缓存。
            n_rack: 拍面法向 (3,)，来自 fk 缓存。
            q_p: 位置权重 (3,3)。
            q_v: 速度权重 (3,3)。
            q_n: 法向权重标量。

        Returns:
            每个候选的代价 (M,)。
        """
        residual_p = p_ee[np.newaxis, :] - self._p_ball_candidates
        costs = 0.5 * np.einsum("mi,ij,mj->m", residual_p, q_p, residual_p)

        residual_v = v_ee[np.newaxis, :] - self._v_des_candidates
        costs = costs + 0.5 * np.einsum("mi,ij,mj->m", residual_v, q_v, residual_v)

        if q_n != 0.0:
            residual_n = n_rack[np.newaxis, :] - self._n_des_candidates
            costs = costs + 0.5 * q_n * np.einsum("mi,mi->m", residual_n, residual_n)
        return costs

    def _softmin_alpha_and_logsum(
        self, costs: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """计算 softmin 权重 α 与 log-sum-exp（减最大值稳定化）。

        Args:
            costs: 候选代价 (M,)，M > 1。

        Returns:
            (alpha(M,), log_sum)；log_sum = log Σ_i w_i exp(-β c_i)。

        Raises:
            ValueError: 归一化失败（如候选代价溢出为非有限值）。
        """
        beta = self._softmin_beta
        combined = -beta * costs + _log_weights(self._candidate_weights)
        max_combined = float(np.max(combined))
        exp_combined = np.exp(combined - max_combined)
        total = float(np.sum(exp_combined))
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError(
                "softmin 归一化失败：候选代价或权重可能溢出/非有限，"
                f"combined={combined!r}"
            )
        alpha = exp_combined / total
        log_sum = max_combined + float(np.log(total))
        return alpha, log_sum

    def _compute_softmin_terminal(self) -> float:
        """计算 softmin 聚合击球终端值（要求 fk 已 update(x)）。

        Returns:
            ``-log(Σ_i w_i exp(-β c_i)) / β``。
        """
        q_p, q_v, q_n = self._resolve_softmin_matrices()
        costs = self._candidate_costs(
            self.fk.p_ee, self.fk.v_ee, self.fk.n_rack, q_p, q_v, q_n
        )
        _alpha, log_sum = self._softmin_alpha_and_logsum(costs)
        return float(-log_sum / self._softmin_beta)

    def _extra_terminal_cost(self, x: np.ndarray) -> float:
        """累加额外终端项代价（不含击球项，避免双计）。

        Args:
            x: 终端状态 (NX,)（fk 已 update 到同一状态）。

        Returns:
            额外终端项代数和。
        """
        total = 0.0
        for term in self._extra_terms:
            total += float(term.terminal_cost(x, self.fk))
        return total

    def _compute_softmin_terminal_derivatives(self) -> tuple[np.ndarray, np.ndarray]:
        """计算 softmin 击球终端的一阶梯度与 weighted-GN Hessian。

        一阶梯度（精确 α 加权）::

            l_x = Σ_i α_i [J_pᵀ Q_p r_p,i + J_vᵀ Q_v r_v,i + Q_n J_nᵀ r_n,i]

        其中 ``r_p,i = p_ee - p_ball_i``，``J_v`` 为末端速度对完整状态
        ``[q, qdot]`` 的雅可比（qdot 块 = J_p，q 块为中心差分）。Hessian 采用
        weighted-GN::

            l_xx = J_pᵀ Q_p J_p + J_vᵀ Q_v J_v + Q_n J_nᵀ J_n

        ``Σ_i α_i = 1`` 使加权和退化为共享 Jacobian 形式。注意这里省略了
        softmin 权重的一阶协方差修正项与候选代价二阶曲率项，因此 **Hessian
        是 Gauss-Newton 近似，不宣称精确**。

        Returns:
            (l_x(NX,), l_xx(NX,NX))。
        """
        q_p, q_v, q_n = self._resolve_softmin_matrices()
        p_ee = self.fk.p_ee
        v_ee = self.fk.v_ee
        n_rack = self.fk.n_rack
        j_p = self.fk.J_p

        costs = self._candidate_costs(p_ee, v_ee, n_rack, q_p, q_v, q_n)
        alpha, _log_sum = self._softmin_alpha_and_logsum(costs)
        self._last_softmin_alphas = alpha.copy()
        self._last_softmin_costs = costs.copy()

        l_x = np.zeros(self._n_x)
        l_xx = np.zeros((self._n_x, self._n_x))

        # 位置项：Σα r_p,i 后与共享 Jacobian 相乘
        mean_residual_p = alpha @ (p_ee[np.newaxis, :] - self._p_ball_candidates)
        l_x[: self._n_q] += j_p.T @ (q_p @ mean_residual_p)
        l_xx[: self._n_q, : self._n_q] += j_p.T @ q_p @ j_p

        # 速度项：J_v 为完整 (3, NX)；Q_v == 0 时跳过（省 2*NQ 次环境前向）
        if np.any(q_v != 0.0):
            j_v = self._velocity_jacobian_or_fallback()
            mean_residual_v = alpha @ (v_ee[np.newaxis, :] - self._v_des_candidates)
            l_x += j_v.T @ (q_v @ mean_residual_v)
            l_xx += j_v.T @ q_v @ j_v

        # 法向项：J_n = skew(-n) @ J_r（前 NQ 列非零）
        if q_n != 0.0:
            j_n = self.fk.J_n
            mean_residual_n = alpha @ (
                n_rack[np.newaxis, :] - self._n_des_candidates
            )
            l_x += q_n * (j_n.T @ mean_residual_n)
            l_xx += q_n * (j_n.T @ j_n)

        return l_x, l_xx

    def _velocity_jacobian_or_fallback(self) -> np.ndarray:
        """获取末端速度对完整状态的雅可比 (3, NX)。

        优先使用 ``fk.velocity_jacobian(fk.velocity_epsilon)``（T3 合同：qdot
        块 = J_p，q 块为中心差分）。旧式 FK 上下文未实现该方法时退回旧近似
        （qdot 块 = J_p、q 块 = 0）并只告警一次，属兼容路径。

        Returns:
            (3, NX) 速度雅可比。

        Raises:
            ValueError: ``velocity_jacobian()`` 返回形状非法。
        """
        velocity_fn = getattr(self.fk, "velocity_jacobian", None)
        if callable(velocity_fn):
            epsilon = float(getattr(self.fk, "velocity_epsilon", 1e-6))
            j_v = np.asarray(velocity_fn(epsilon), dtype=np.float64)
            if j_v.shape != (3, self._n_x):
                raise ValueError(
                    f"fk.velocity_jacobian() 形状必须为 (3, {self._n_x})，"
                    f"实际为 {j_v.shape}"
                )
            return j_v

        if not self._velocity_fallback_warned:
            logger.warning(
                "FK 上下文未实现 velocity_jacobian()：softmin 速度项退回旧近似"
                "（qdot 块 = J_p、q 块 = 0），请升级 FKContext 实现"
            )
            self._velocity_fallback_warned = True
        j_v = np.zeros((3, self._n_x))
        j_v[:, self._n_q : 2 * self._n_q] = self.fk.J_p
        return j_v

    def _extra_terminal_derivatives(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """累加额外终端项导数 (l_x, l_xx)（不含击球项，避免双计）。

        Args:
            x: 终端状态 (NX,)（fk 已 update 到同一状态）。

        Returns:
            (l_x(NX,), l_xx(NX,NX)) 的额外终端项之和。
        """
        l_x = np.zeros(self._n_x)
        l_xx = np.zeros((self._n_x, self._n_x))
        for term in self._extra_terms:
            derivatives = term.terminal_derivatives(x, self.fk)
            d_l_x = getattr(derivatives, "l_x", None)
            d_l_xx = getattr(derivatives, "l_xx", None)
            if d_l_x is None or d_l_xx is None:
                # 兼容返回普通二元组的终端项实现。
                try:
                    d_l_x, d_l_xx = derivatives  # type: ignore[misc]
                except (TypeError, ValueError) as exc:
                    raise TypeError(
                        "额外终端项的 terminal_derivatives 必须返回 "
                        "(l_x, l_xx) 或带 l_x/l_xx 字段的 TerminalDerivatives"
                    ) from exc
            if d_l_x is not None:
                array_x = np.asarray(d_l_x, dtype=np.float64)
                if array_x.shape != (self._n_x,):
                    raise ValueError(
                        f"额外终端项 l_x 形状必须为 ({self._n_x},)，"
                        f"实际为 {array_x.shape}"
                    )
                l_x += array_x
            if d_l_xx is not None:
                array_xx = np.asarray(d_l_xx, dtype=np.float64)
                if array_xx.shape != (self._n_x, self._n_x):
                    raise ValueError(
                        f"额外终端项 l_xx 形状必须为 ({self._n_x}, {self._n_x})，"
                        f"实际为 {array_xx.shape}"
                    )
                l_xx += array_xx
        return l_x, l_xx

    # ------------------------------------------------------------------
    # LocalCost 合同：运行/终端计值与导数
    # ------------------------------------------------------------------

    def running_cost(
        self, x: np.ndarray, u: np.ndarray, k: int | None = None
    ) -> float:
        """运行代价 = 基础运行代价 + 走廊代价（k 在候选窗口内时）。

        Args:
            x: 状态 (NX,)。
            u: 控制 (NU,)。
            k: iLQR 步索引；None 表示不计走廊。

        Returns:
            该步运行代价。
        """
        cost = self.base_cost.running_cost(x, u, k)
        if k is not None and k in self._tube_steps:
            cost += self._compute_tube_cost_at_k(x, k)
        return float(cost)

    def running_derivatives(
        self, x: np.ndarray, u: np.ndarray, k: int | None = None
    ) -> StageD:
        """运行导数 = 基础运行导数 + 走廊导数（k 在候选窗口内时）。

        Args:
            x: 状态 (NX,)。
            u: 控制 (NU,)。
            k: iLQR 步索引；None 表示不计走廊。

        Returns:
            (l_x, l_u, l_xx, l_ux, l_uu)。
        """
        l_x, l_u, l_xx, l_ux, l_uu = self.base_cost.running_derivatives(x, u, k)
        if k is not None and k in self._tube_steps:
            tube_l_x, tube_l_xx = self._compute_tube_derivatives_at_k(x, k)
            l_x += tube_l_x
            l_xx += tube_l_xx
        return l_x, l_u, l_xx, l_ux, l_uu

    def terminal_cost(self, x: np.ndarray) -> float:
        """终端代价。

        - softmin 关闭（或候选数 <= 1）：原样委托 ``base_cost.terminal_cost``
          （含击球项与额外终端项，单候选回退语义与旧实现一致）；
        - softmin 生效：``softmin(候选化击球项) + Σ 额外终端项``，**不**调用
          ``base_cost.terminal_cost``，避免击球项被重复计入。

        Args:
            x: 终端状态 (NX,)。

        Returns:
            终端代价值。
        """
        if not self._softmin_active:
            return float(self.base_cost.terminal_cost(x))

        x_float = np.asarray(x, dtype=np.float64)
        self.fk.update(x_float)
        total = self._compute_softmin_terminal()
        total += self._extra_terminal_cost(x_float)
        return float(total)

    def terminal_derivatives(self, x: np.ndarray) -> TerminalD:
        """终端代价导数。

        - softmin 关闭（或候选数 <= 1）：原样委托 ``base_cost.terminal_derivatives``；
        - softmin 生效：softmin 的 α 加权导数 + 额外终端项导数（击球项不双计）。

        注意 Hessian 使用 weighted Gauss-Newton 近似（见
        :meth:`_compute_softmin_terminal_derivatives` 的推导与局限说明）。

        Args:
            x: 终端状态 (NX,)。

        Returns:
            (l_x(NX,), l_xx(NX,NX))。
        """
        if not self._softmin_active:
            return self.base_cost.terminal_derivatives(x)

        x_float = np.asarray(x, dtype=np.float64)
        self.fk.update(x_float)
        l_x, l_xx = self._compute_softmin_terminal_derivatives()
        extra_l_x, extra_l_xx = self._extra_terminal_derivatives(x_float)
        return l_x + extra_l_x, l_xx + extra_l_xx

    # ------------------------------------------------------------------
    # 诊断：describe / breakdown（LocalCost 合同）
    # ------------------------------------------------------------------

    def _base_hit_breakdown_keys(self) -> tuple[str, ...]:
        """按 hit_term 身份计算基础分解中"普通击球终端项"的键（M6 剔除用）。

        base 为 ``CompositeCost`` 时键格式为
        ``terminal:{index}:{type(hit_term).__name__}``；旧式回退命中的
        ``_legacy_hit_term`` 同一口径处理。找不到身份对应关系时返回空元组
        （无法安全剔除，保持基础分解原样）。

        Returns:
            需要从基础分解中剔除的键元组。
        """
        terminal_terms = tuple(getattr(self.base_cost, "terminal_terms", ()) or ())
        keys: list[str] = []
        for hit_term in (self._hit_term, self._legacy_hit_term):
            if hit_term is None:
                continue
            for index, candidate in enumerate(terminal_terms):
                if candidate is hit_term:
                    keys.append(f"terminal:{index}:{type(hit_term).__name__}")
                    break
        return tuple(keys)

    def describe(self) -> tuple[TermDescriptor, ...]:
        """返回实际生效的项描述（基础项 + 走廊 + softmin 终端）。

        - 基础项描述委托 ``base_cost.describe()``；
        - softmin 真正生效（启用且候选数 >1）时，按 ``hit_term`` 身份剔除
          基础描述中的普通击球终端行，并追加实际 softmin 终端行，与
          ``terminal_cost``/``breakdown`` 的计值口径一致（M6）；
        - 走廊启用时追加 ``id="running:tube_corridor"``，并声明真实有效的
          逐步权重 ``Q_p_tube * tube_cost_ratio * 候选权重``（E2）。

        Returns:
            按 running→terminal 顺序排列的 ``TermDescriptor`` 元组。
        """
        base_describe = getattr(self.base_cost, "describe", None)
        descriptors: list[TermDescriptor] = (
            list(base_describe()) if callable(base_describe) else []
        )
        softmin_active = self._softmin_active
        if softmin_active:
            excluded = set(self._base_hit_breakdown_keys())
            descriptors = [
                descriptor
                for descriptor in descriptors
                if descriptor.id not in excluded
            ]
        if self._enable_corridor:
            corridor_steps = sorted(self._tube_steps)
            corridor_weights = tuple(
                float(self._Q_p_tube) * float(self._tube_weight_scales[k])
                for k in corridor_steps
            )
            descriptors.append(
                TermDescriptor(
                    id="running:tube_corridor",
                    role="running",
                    enabled=True,
                    weight_values=corridor_weights,
                    weight_shape=(len(corridor_weights),),
                    units="m^-2",
                    gradient_method="analytic",
                    hessian_method="gauss_newton",
                    effective_definition=freeze_json_mapping(
                        {
                            "kind": "tube_corridor_hinge",
                            "cost_function": (
                                "0.5 * Q_p_tube * tube_cost_ratio_k * "
                                "max(0, margin_k)^2"
                            ),
                            "corridor_radius": float(self._r_racket),
                            "Q_p_tube": float(self._Q_p_tube),
                            "tube_cost_ratio": float(self._tube_ratio),
                            "tube_steps": tuple(int(k) for k in corridor_steps),
                            "weights": corridor_weights,
                            "margin_definition": (
                                "末端相对候选击球管轴线的垂直距离超出走廊半宽的量"
                            ),
                            "gradient_method": "analytic",
                            "hessian_method": "gauss_newton",
                        },
                        name="TubeHittingCostWrapper.corridor.effective_definition",
                    ),
                )
            )
        if self._use_softmin:
            q_p, q_v, q_n = self._resolve_softmin_matrices()
            descriptors.append(
                TermDescriptor(
                    id="terminal:tube_softmin",
                    role="terminal",
                    enabled=softmin_active,
                    weight_values=(
                        *tuple(float(value) for value in q_p.ravel()),
                        *tuple(float(value) for value in q_v.ravel()),
                        float(q_n),
                    ),
                    weight_shape=(19,),
                    units="mixed",
                    gradient_method="analytic",
                    hessian_method="gauss_newton",
                    effective_definition=freeze_json_mapping(
                        {
                            "kind": "tube_softmin_terminal",
                            "cost_function": (
                                "-log(sum_i w_i * exp(-beta * c_i)) / beta"
                            ),
                            "softmin_beta": float(self._softmin_beta),
                            "candidate_weights": tuple(
                                float(value)
                                for value in np.asarray(
                                    self._candidate_weights, dtype=np.float64
                                ).ravel()
                            ),
                            "candidate_count": int(
                                np.asarray(self._candidate_weights).size
                            ),
                            "Q_p": _definition_matrix(q_p),
                            "Q_v": _definition_matrix(q_v),
                            "Q_n": float(q_n),
                            "weight_values_order": "Q_p 展平 + Q_v 展平 + Q_n",
                            "candidate_cost_definition": (
                                "c_i = 0.5(p_ee-p_i)^T Q_p(p_ee-p_i) "
                                "+ 0.5(v_ee-v_i)^T Q_v(v_ee-v_i) "
                                "+ 0.5*Q_n*||n_rack-n_i||^2"
                            ),
                            "gradient_method": "analytic",
                            "hessian_method": "gauss_newton",
                            "hessian_derivation": (
                                "weighted Gauss-Newton: sum_i alpha_i J_i^T Q J_i"
                            ),
                        },
                        name="TubeHittingCostWrapper.softmin.effective_definition",
                    ),
                )
            )
        return tuple(descriptors)

    def breakdown(self, X: np.ndarray, U: np.ndarray) -> dict[str, float]:
        """按项 ID 分解整条轨迹代价（诊断/报告用）。

        基础项分解委托 ``base_cost.breakdown``；走廊按步追加
        ``running:tube_corridor:{k}``（仅启用走廊时）。

        Args:
            X: 状态轨迹 ``(N+1, NX)``。
            U: 控制轨迹 ``(N, NU)``。

        Returns:
            ��� ID → 该项在整条轨迹上的代数和。

        Raises:
            TypeError: base_cost 未实现 breakdown。
            ValueError: 轨迹形状/有限性非法。
        """
        base_breakdown = getattr(self.base_cost, "breakdown", None)
        if not callable(base_breakdown):
            raise TypeError(
                "base_cost 未实现 breakdown()，无法分解 Tube 组合代价；"
                "请使用 CompositeCost 作为 base_cost"
            )
        values: dict[str, float] = dict(base_breakdown(X, U))
        softmin_active = self._softmin_active
        corridor_active = bool(self._enable_corridor and self._tube_steps)
        if not softmin_active and not corridor_active:
            return values

        X_array, _U_array, num_steps, _n_x, _n_u = validate_trajectory(X, U)
        if softmin_active:
            # M6：softmin 生效时普通击球终端项不再参与终值；基础分解里
            # 按 hit_term 身份剔除，再加入与 terminal_cost 同口径的分项。
            for key in self._base_hit_breakdown_keys():
                values.pop(key, None)
            self.fk.update(X_array[num_steps])
            values["terminal:tube_softmin"] = float(self._compute_softmin_terminal())
        if corridor_active:
            for k in sorted(self._tube_steps):
                if 0 <= k < num_steps:
                    values[f"running:tube_corridor:{k}"] = self._compute_tube_cost_at_k(
                        X_array[k], k
                    )
        return values

    # ------------------------------------------------------------------
    # MPC 动态更新（显式委托 base_cost，禁止静默丢更新）
    # ------------------------------------------------------------------

    def update_target(
        self,
        p_hit: np.ndarray,
        v_hit: np.ndarray,
        n_des: np.ndarray | None = None,
    ) -> None:
        """委托更新击球目标（TerminalHitTerm 实现 TargetUpdatable）。"""
        self.base_cost.update_target(p_hit, v_hit, n_des=n_des)

    def update_weights(
        self, Q_p_scale: float = 1.0, Q_v_scale: float = 1.0
    ) -> None:
        """委托更新终端权重缩放（MPC far/near 调度）。"""
        self.base_cost.update_weights(Q_p_scale, Q_v_scale)

    def set_u_prev(self, u_prev: np.ndarray) -> None:
        """委托设置上一帧控制量（SmoothnessTerm 的 Q_du 项唯一计一次）。"""
        self.base_cost.set_u_prev(u_prev)

    def set_R_schedule(self, R_schedule: np.ndarray | None) -> None:
        """委托设置 R 调度（ControlEffortTerm 的 R 退火）。"""
        self.base_cost.set_R_schedule(R_schedule)

    def set_q_des_traj(
        self,
        q_des_traj: np.ndarray | None,
        Q_joint: dict[str, Any] | None = None,
    ) -> None:
        """委托到 base 代价；该入口已退役，任何调用都会显式抛 ValueError。

        旧在线关节轨迹不是统一目标的绝对时序 ``(N+1, NQ)`` 参考文件，
        base ``CompositeCost.set_q_des_traj`` 不再静默忽略；请改用
        ``cost.objective=tennis_joint_reference`` 的 ``reference_path``。
        """
        self.base_cost.set_q_des_traj(q_des_traj, Q_joint)

    def set_smoothness_scale(
        self, qdot_scale: float, qddot_scale: float, du_scale: float
    ) -> None:
        """委托分阶段平滑度缩放（SmoothnessTerm 的 SmoothnessScaleUpdatable）。

        注意：旧版 wrapper 未委托此方法，旧脚本的 ``hasattr`` 守卫在 Tube
        模式下会跳过平滑度调度；T3 起改为显式委托，使旧脚本的显式调度在
        Tube 模式同样生效（V12 生产规划期不再调用本入口）。
        """
        self.base_cost.set_smoothness_scale(qdot_scale, qddot_scale, du_scale)

    def update_hitting_tube(
        self, hitting_tube: HittingTube, horizon: int | None = None
    ) -> None:
        """更新击球管道（MPC 重规划调用）。

        Args:
            hitting_tube: 新的击球管道（k_candidates 为当前 iLQR 相对步）。
            horizon: 新的规划地平线步数；None 表示保持原值。
        """
        if horizon is not None:
            self.horizon = int(horizon)
            if self.horizon < 0:
                raise ValueError(f"horizon 必须为非负整数，实际为 {horizon!r}")
        self.hitting_tube = hitting_tube
        self._rebuild_tube_maps(hitting_tube, self.horizon)

    def update_tube_params(self, ratio: float, anchor_alpha: float) -> None:
        """更新 tube 代价参数（渐进衰减策略）。

        Args:
            ratio: 新的有效 tube 代价比例（clamp 到 [0, 1]）。
            anchor_alpha: 终端锚定强度（clamp 到 [0, 1]；0=全约束，1=沿 d_ball 自由）。
        """
        self._current_ratio = max(0.0, min(1.0, float(ratio)))
        self._anchor_alpha = max(0.0, min(1.0, float(anchor_alpha)))
        self._rebuild_tube_maps(self.hitting_tube, self.horizon)


class TubeOnlyCost(TubeHittingCostWrapper):
    """消融：仅空间走廊运行代价 + 单点终端（无 softmin）。

    与父类的唯一差别是强制关闭 softmin 终端：终端代价退化为
    ``base_cost`` 的单点精确击打目标，但保留全部走廊逻辑。
    """

    def __init__(
        self,
        env: RobotEnv,
        base_cost: BaseCost,
        hitting_tube: HittingTube,
        horizon: int,
        config: TubeConfig,
    ) -> None:
        """构造仅走廊消融代价（5 个位置参数，与既有脚本调用兼容）。"""
        super().__init__(
            env,
            base_cost,
            hitting_tube,
            horizon,
            config,
            enable_corridor=True,
            enable_softmin=False,
        )


class SoftminOnlyCost(TubeHittingCostWrapper):
    """消融：仅候选化 softmin 终端，无走廊运行代价。

    与父类的唯一差别是强制关闭走廊并强制启用 softmin：该消融的作用就是
    单独检验候选化终端本身，因此不继承 ``config.use_softmin_terminal``。
    """

    def __init__(
        self,
        env: RobotEnv,
        base_cost: BaseCost,
        hitting_tube: HittingTube,
        horizon: int,
        config: TubeConfig,
    ) -> None:
        """构造仅 softmin 消融代价（5 个位置参数，与既有脚本调用兼容）。"""
        super().__init__(
            env,
            base_cost,
            hitting_tube,
            horizon,
            config,
            enable_corridor=False,
            enable_softmin=True,
        )
