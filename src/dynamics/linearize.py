"""动力学线性化（有限差分法 + 解析法）。

维度约定（Task 3.5 起）：
- **有限差分路径**（``linearize_dynamics``/``linearize_trajectory``）完全
  维度无关：维数取自 ``env.NX/NQ/NU`` 实例属性，状态推进走
  ``env.step_from_state``（按环境绑定地址读写），n=6/7 及地址重排模型
  均正确——R1D 的既定线性化路径。
- **解析路径**（``linearize_analytical``/``linearize_fast_trajectory``）
  含**前缀布局假设**：质量矩阵子块直接取 ``M_full[:nv,:nv]``、偏置力
  偏导直接写 ``data.qpos[:nv]``，仅适用于臂占据模型地址前缀的旧 RM65
  环境（RM65Env/PlanningEnv）。非前缀布局环境（free joint 前置、执行器
  乱序）不得走解析路径——``build_solver`` 已按
  ``is_cpp_kernel_compatible`` 同源规则强制此类环境使用 FD。

控制雅可比的**控制盒边界可行 stencil**（Task 2）：``linearize_dynamics``
的 B 矩阵按 ``env.control_range``（(NU,2)，行序=执行器绑定顺序）逐分量
选择采样点——内点中心差分；距上/下界不足 ``eps`` 时改用二阶内向单侧
差分，并把步长压到两个采样点都落在 ``[lo,hi]`` 内；``lo==hi`` 的固定
控制分量 B 列恒 0 且不采样。这样避免采样点越界后被执行器 ``ctrlrange``
裁剪而把可行方向斜率错误地低估（clip 边界中心差分会把斜率 1 算成 0.5）。
``env`` 无 ``control_range`` 属性时退回原中心差分（兼容旧 mock）。
"""

import mujoco
import numpy as np

from src.ilqt.robot_env_protocol import RobotEnv


def _select_control_stencil(
    u_j: float,
    lo: float,
    hi: float,
    eps: float,
) -> tuple[str, float]:
    """为单个控制分量选择控制盒内的差分 stencil。

    控制盒 ``[lo, hi]`` 由 ``env.control_range`` 给出，超出盒的采样点会被
    执行器 ``ctrlrange`` 裁剪，从而把可行方向的斜率错误地压平。因此：

    - ``lo == hi``：控制固定在唯一可行值，返回 ``("fixed", 0.0)``，
      调用方直接把 B 列置 0 且**不采样**；
    - 内点（``u_j - eps >= lo`` 且 ``u_j + eps <= hi``）：中心差分
      ``(f(u+h)-f(u-h))/(2h)``，``h = eps``；
    - 近上界：二阶内向单侧（后向）差分
      ``f'(u) ≈ (3f(u) - 4f(u-h) + f(u-2h)) / (2h)``；
    - 近下界：二阶内向单侧（前向）差分
      ``f'(u) ≈ (-3f(u) + 4f(u+h) - f(u+2h)) / (2h)``。

    近边界时把步长压到 ``min(eps, 可用盒宽/2)``，保证 ``u±h``、``u±2h``
    两个采样点都在盒内（``u_j`` 由调用方先投影到 ``[lo,hi]``）。若两侧都
    不足 ``eps``（盒子极窄），走向空间更大的一侧，仍能取到盒内采样点。

    Args:
        u_j: 已投影到 ``[lo,hi]`` 的控制分量。
        lo: 控制分量下界（``hi > lo`` 时要求有限）。
        hi: 控制分量上界。
        eps: 期望差分步长（正数）。

    Returns:
        ``(kind, h)``：``kind`` 为 ``"fixed"``/``"central"``/
        ``"forward"``/``"backward"``；``fixed`` 时 ``h = 0.0``。

    Raises:
        ValueError: ``lo > hi``（非法的控制盒区间）。
    """
    if hi < lo:
        raise ValueError(
            f"控制盒区间非法：lo={lo} > hi={hi}（control_range 行应为 [lo, hi]）"
        )
    if hi == lo:
        return "fixed", 0.0

    # 距两侧边界的可用空间（u_j 已投影，二者均 >= 0）
    room_down = u_j - lo
    room_up = hi - u_j

    # 内点：u_j - eps >= lo 且 u_j + eps <= hi（用可用空间判定，避免浮点
    # 减法把采样点推到盒外一个 ulp）
    if room_down >= eps and room_up >= eps:
        return "central", float(eps)

    # 近边界：走向空间更大的一侧（上界→后向，下界→前向）。
    # 二阶单侧差分需要两个内向采样点，h 取可用空间一半保证 u±2h 在盒内；
    # 盒子极窄（两侧都不足 eps）时该规则仍给出盒内采样点。
    if room_up <= room_down:  # 近上界（含 u_j == hi）
        h = min(eps, room_down / 2.0)
        return "backward", float(h)
    # 近下界（含 u_j == lo）
    h = min(eps, room_up / 2.0)
    return "forward", float(h)


def linearize_dynamics(
    env: RobotEnv,
    x: np.ndarray,
    u: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在 (x, u) 处用有限差分线性化动力学（控制雅可比感知控制盒）。

    计算 A = ∂f/∂x, B = ∂f/∂u, 以及 f(x, u) 的基准下一步状态。
    完全维度无关（n=6/7 通吃）：所有扰动经 ``env.step_from_state``
    推进，按环境绑定地址生效，不依赖前缀布局假设。

    状态雅可比 A 仍为状态中心差分（``±eps``）。控制雅可比 B 逐分量按
    ``env.control_range``（形状 (NU,2)，行序=执行器绑定顺序）选择**盒内
    可行 stencil**：

    - 内点：中心差分 ``(f(u+h)-f(u-h))/(2h)``，``h = eps``；
    - 距上界不足 ``eps``（``u_j + eps > hi``，且 ``hi > lo``）：二阶内向
      单侧差分 ``(3f(u) - 4f(u-h) + f(u-2h)) / (2h)``，``h`` 压到
      ``min(eps, (u_j-lo)/2)`` 保证 ``u_j-h``、``u_j-2h`` 均在盒内；
    - 距下界不足 ``eps``：对称的前向公式
      ``(-3f(u) + 4f(u+h) - f(u+2h)) / (2h)``，``h`` 压到
      ``min(eps, (hi-u_j)/2)`` 保证 ``u_j+h``、``u_j+2h`` 均在盒内；
    - ``lo == hi`` 的固定控制分量：B 列恒 0，**不产生采样**；
    - ``env`` 无 ``control_range`` 属性（旧 mock）：退回中心差分。

    若 ``u`` 有分量在盒外，差分基准点先逐分量投影到 ``[lo,hi]`` 再采样，
    使 B 反映**可行方向**的内侧斜率而不是被裁剪后的 0；但返回的
    ``x_next`` 仍按需求用**原始 u** 做一次前向（裁剪由环境内部完成），
    不改变基准下一步状态语义。

    Args:
        env: MuJoCo 环境实例。
        x: 当前臂状态，形状 (NX,)。
        u: 当前控制，形状 (NU,)。
        eps: 有限差分步长。

    Returns:
        (A, B, x_next): A 形状 (NX,NX)，B 形状 (NX,NU)，x_next 形状 (NX,)。

    Raises:
        ValueError: ``env.control_range`` 存在但形状不是 (NU,2)，
            或某行 ``lo > hi``。
    """
    n_x = env.NX
    n_u = env.NU
    A = np.zeros((n_x, n_x))
    B = np.zeros((n_x, n_u))

    # 基准下一步（用原始 u 的一次前向，保持既有调用约定与返回值语义）
    x_next_base = env.step_from_state(x, u)

    # ∂f/∂x（状态中心差分，不做边界感知）
    for j in range(n_x):
        x_plus = x.copy()
        x_plus[j] += eps
        x_next_plus = env.step_from_state(x_plus, u)

        x_minus = x.copy()
        x_minus[j] -= eps
        x_next_minus = env.step_from_state(x_minus, u)

        A[:, j] = (x_next_plus - x_next_minus) / (2.0 * eps)

    # ---- ∂f/∂u：控制盒边界可行的差分 stencil ----
    control_range = getattr(env, "control_range", None)
    if control_range is None:
        # 兼容无控制盒的 mock：保持原中心差分行为
        for j in range(n_u):
            u_plus = u.copy()
            u_plus[j] += eps
            x_next_plus = env.step_from_state(x, u_plus)

            u_minus = u.copy()
            u_minus[j] -= eps
            x_next_minus = env.step_from_state(x, u_minus)

            B[:, j] = (x_next_plus - x_next_minus) / (2.0 * eps)
        return A, B, x_next_base

    ctrl = np.asarray(control_range, dtype=np.float64)
    if ctrl.shape != (n_u, 2):
        raise ValueError(
            f"env.control_range 形状应为 ({n_u}, 2)，实际 {ctrl.shape}"
        )
    ctrl_lo = ctrl[:, 0]
    ctrl_hi = ctrl[:, 1]
    # 差分基准点：盒外分量先投影到可行域，保证 B 反映可行方向斜率
    u_base = np.clip(np.asarray(u, dtype=np.float64), ctrl_lo, ctrl_hi)

    for j in range(n_u):
        kind, h = _select_control_stencil(u_base[j], ctrl_lo[j], ctrl_hi[j], eps)
        if kind == "fixed":
            # 固定控制分量：B 列保持 0，且不调用 step_from_state
            continue

        if kind == "central":
            u_plus = u_base.copy()
            u_plus[j] += h
            u_minus = u_base.copy()
            u_minus[j] -= h
            x_next_plus = env.step_from_state(x, u_plus)
            x_next_minus = env.step_from_state(x, u_minus)
            B[:, j] = (x_next_plus - x_next_minus) / (2.0 * h)
            continue

        # 二阶内向单侧差分：f(u)、f(u±h)、f(u±2h) 三点都在盒内
        u_1 = u_base.copy()
        u_2 = u_base.copy()
        direction = 1.0 if kind == "forward" else -1.0
        u_1[j] += direction * h
        u_2[j] += direction * 2.0 * h
        x_next_0 = env.step_from_state(x, u_base)
        x_next_1 = env.step_from_state(x, u_1)
        x_next_2 = env.step_from_state(x, u_2)
        if kind == "forward":
            # f'(u) ≈ (-3f(u) + 4f(u+h) - f(u+2h)) / (2h)
            B[:, j] = (-3.0 * x_next_0 + 4.0 * x_next_1 - x_next_2) / (2.0 * h)
        else:
            # f'(u) ≈ (3f(u) - 4f(u-h) + f(u-2h)) / (2h)
            B[:, j] = (3.0 * x_next_0 - 4.0 * x_next_1 + x_next_2) / (2.0 * h)

    return A, B, x_next_base


def linearize_trajectory(
    env: RobotEnv,
    X: np.ndarray,
    U: np.ndarray,
    eps: float = 1e-5,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """沿整条轨迹线性化动力学（有限差分法）。

    逐步复用 ``linearize_dynamics``：控制盒边界的可行 stencil、固定控制
    分量 B=0、无 ``control_range`` 时退回中心差分等行为与单点线性化完全
    一致（Task 2）。

    Args:
        env: MuJoCo 环境实例。
        X: 状态轨迹，形状 (N+1, NX)。
        U: 控制轨迹，形状 (N, NU)。
        eps: 有限差分步长。

    Returns:
        (As, Bs, fs): 每步的 A_k, B_k, f_k 列表，各长度 N。
    """
    N = len(U)
    As: list[np.ndarray] = []
    Bs: list[np.ndarray] = []
    fs: list[np.ndarray] = []

    for k in range(N):
        A_k, B_k, f_k = linearize_dynamics(env, X[k], U[k], eps)
        As.append(A_k)
        Bs.append(B_k)
        fs.append(f_k)

    return As, Bs, fs


def linearize_analytical(
    env: RobotEnv,
    x: np.ndarray,
    u: np.ndarray,
    eps: float = 1e-5,
    actuator_mode: int = 0,
    kp: np.ndarray | None = None,
    kd: np.ndarray | None = None,
    use_feedforward: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """使用 MuJoCo 解析函数线性化臂动力学。

    计算 A = I + A_c * dt, B = B_c * dt，其中 A_c, B_c 从
    连续时间刚体动力学 M*q̈ + h(q,q̇) = τ 推导得到。

    连续状态空间：
      dx/dt = [q̇; M^{-1} * (τ - h(q, q̇))]
    其中 h(q, q̇) = C(q,q̇)*q̇ + g(q)

    力矩模式 (actuator_mode=0):
      τ = u（直接施加力矩）
      A_c = [0, I; -M^{-1}*H_q, -M^{-1}*H_qdot]
      B_c = [0; M^{-1}]

    位置模式 (actuator_mode=1, use_feedforward=False):
      τ = Kp*(u - q) - Kd*qdot（PD 位置控制）
      A_c = [0, I; -M^{-1}*(H_q + diag(Kp)), -M^{-1}*(H_qdot + diag(Kd))]
      B_c = [0; M^{-1}*diag(Kp)]

    位置模式+前馈 (actuator_mode=1, use_feedforward=True):
      τ = Kp*(u - q) - Kd*qdot + h(q,qdot)（PD + 重力/科氏力补偿）
      前馈抵消偏置力后等效动力学: M*q̈ = Kp*(u-q) - Kd*q̇
      A_c = [0, I; -M^{-1}*diag(Kp), -M^{-1}*diag(Kd)]
      B_c = [0; M^{-1}*diag(Kp)]
      跳过 H_q/H_qdot 计算（约 50% 加速）。

    ⚠️ 布局假设（模块 docstring）：质量矩阵/偏置力偏导按
    ``M_full[:nv,:nv]``、``data.qpos[:nv]`` **前缀地址**取子块，仅适用
    于臂占据模型地址前缀的旧 RM65 环境；非前缀布局环境（R1D 带球模型
    等）不得调用本函数（走有限差分路径）。

    方法：
    1. mj_fullM 一次求 M（解析质量矩阵）
    2. mj_rne 多次求 h 和其偏导数 H_q, Ḣ（中心差分，前馈模式跳过）
    3. 组装 A_c, B_c 后用欧拉法离散化

    Args:
        env: MuJoCo 环境实例。
        x: 当前臂状态 [q; q̇]，形状 (12,)。
        u: 当前控制，形状 (6,)。力矩模式为力矩，位置模式为期望角度。
        eps: 有限差分步长（仅用于计算 h 的偏导）。
        actuator_mode: 0=力矩模式, 1=位置模式。
        kp: 位置模式比例增益 (6,)。位置模式时必填。
        kd: 位置模式微分增益 (6,)。位置模式时必填。
        use_feedforward: 位置模式下是否启用前馈补偿。True 时跳过 H_q/H_qdot。

    Returns:
        (A, B, x_next): A (12,12), B (12,6), x_next (12,)。
    """
    nv = env.NQ
    n_x = env.NX
    n_u = env.NU
    dt = env.dt
    model = env.model
    data = env.data

    # 设置臂状态并前向运动学
    env.set_arm_state(x)

    # ---- 1. 计算质量矩阵 M (nv x nv)，仅取臂关节子块 ----
    M_full = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, M_full, data.qM)
    M = M_full[:nv, :nv].copy()
    M_inv = np.linalg.solve(M, np.eye(nv))

    # ---- 2. 计算基准偏置力 h(q, qdot) ----
    # mj_rne(flq_acc=0) 返回 h = C*qdot + g(q)；h 本身不直接使用，
    # 其偏导 H_q/H_qdot 在下方以差分计算（此处调用仅为保持与既有
    # 实现一致的 RNE 状态序列）
    data.qacc[:] = 0.0
    h_base = np.zeros(model.nv)
    mujoco.mj_rne(model, data, 0, h_base)

    # ---- 3-4. 计算 ∂h/∂q 和 ∂h/∂qdot（前馈模式跳过） ----
    H_q = np.zeros((nv, nv))
    H_qdot = np.zeros((nv, nv))
    if not use_feedforward:
        # ∂h/∂q（中心差分）
        q_orig = data.qpos[:nv].copy()
        for j in range(nv):
            data.qpos[:nv] = q_orig.copy()
            data.qpos[j] += eps
            mujoco.mj_forward(model, data)
            data.qacc[:] = 0.0
            h_plus = np.zeros(model.nv)
            mujoco.mj_rne(model, data, 0, h_plus)

            data.qpos[:nv] = q_orig.copy()
            data.qpos[j] -= eps
            mujoco.mj_forward(model, data)
            data.qacc[:] = 0.0
            h_minus = np.zeros(model.nv)
            mujoco.mj_rne(model, data, 0, h_minus)

            H_q[:, j] = (h_plus[:nv] - h_minus[:nv]) / (2.0 * eps)
        data.qpos[:nv] = q_orig
        mujoco.mj_forward(model, data)

        # ∂h/∂qdot（中心差分）
        qdot_orig = data.qvel[:nv].copy()
        for j in range(nv):
            data.qvel[:nv] = qdot_orig.copy()
            data.qvel[j] += eps
            mujoco.mj_forward(model, data)
            data.qacc[:] = 0.0
            h_plus = np.zeros(model.nv)
            mujoco.mj_rne(model, data, 0, h_plus)

            data.qvel[:nv] = qdot_orig.copy()
            data.qvel[j] -= eps
            mujoco.mj_forward(model, data)
            data.qacc[:] = 0.0
            h_minus = np.zeros(model.nv)
            mujoco.mj_rne(model, data, 0, h_minus)

            H_qdot[:, j] = (h_plus[:nv] - h_minus[:nv]) / (2.0 * eps)
        data.qvel[:nv] = qdot_orig
        mujoco.mj_forward(model, data)

    # ---- 5. 组装连续时间 A_c, B_c（分模式） ----
    A_c = np.zeros((n_x, n_x))
    A_c[:nv, nv:] = np.eye(nv)
    # 前馈模式下 H_q=H_qdot=0，等效于跳过偏置力项
    A_c[nv:, :nv] = -M_inv @ H_q
    A_c[nv:, nv:] = -M_inv @ H_qdot

    B_c = np.zeros((n_x, n_u))
    if actuator_mode == 0:
        # 力矩模式: B_c = [0; M^{-1}]
        B_c[nv:, :] = M_inv
    else:
        # 位置模式:
        #   B_c = [0; M^{-1}*diag(Kp)]
        #   A_c 额外: -M^{-1}*diag(Kp) → A_c[nv:, :nv]
        #   A_c 额外: -M^{-1}*diag(Kd) → A_c[nv:, nv:]
        kp_row = kp[np.newaxis, :]  # (1, 6) 广播
        kd_row = kd[np.newaxis, :]
        B_c[nv:, :] = M_inv * kp_row
        A_c[nv:, :nv] -= M_inv * kp_row
        A_c[nv:, nv:] -= M_inv * kd_row

    # ---- 6. 欧拉法离散化 ----
    A = np.eye(n_x) + A_c * dt
    B = B_c * dt

    # ---- 7. 基准下一步状态 ----
    x_next = env.step_from_state(x, u)

    return A, B, x_next


def linearize_analytical_trajectory(
    env: RobotEnv,
    X: np.ndarray,
    U: np.ndarray,
    eps: float = 1e-5,
    actuator_mode: int = 0,
    kp: np.ndarray | None = None,
    kd: np.ndarray | None = None,
    use_feedforward: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """沿整条轨迹线性化动力学（解析法）。

    Args:
        env: MuJoCo 环境实例。
        X: 状态轨迹，形状 (N+1, 12)。
        U: 控制轨迹，形状 (N, 6)。
        eps: 有限差分步长（仅用于 h 的偏导）。
        actuator_mode: 0=力矩模式, 1=位置模式。
        kp: 位置模式比例增益 (6,)。
        kd: 位置模式微分增益 (6,)。
        use_feedforward: 位置模式下是否启用前馈补偿。

    Returns:
        (As, Bs, fs): 每步的 A_k, B_k, f_k 列表，各长度 N。
    """
    N = len(U)
    As: list[np.ndarray] = []
    Bs: list[np.ndarray] = []
    fs: list[np.ndarray] = []

    for k in range(N):
        A_k, B_k, f_k = linearize_analytical(
            env, X[k], U[k], eps,
            actuator_mode=actuator_mode, kp=kp, kd=kd,
            use_feedforward=use_feedforward,
        )
        As.append(A_k)
        Bs.append(B_k)
        fs.append(f_k)

    return As, Bs, fs


def linearize_fast_trajectory(
    env: RobotEnv,
    X: np.ndarray,
    U: np.ndarray,
    actuator_mode: int = 0,
    kp: np.ndarray | None = None,
    kd: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """沿轨迹快速线性化（仅计算 M^{-1}，跳过 ∂h/∂q 和 ∂h/∂qdot 有限差分）。

    力矩模式:
      A ≈ [I, dt*I; 0, I]
      B = [0; dt*M^{-1}]

    位置模式:
      A ≈ [I, dt*I; -dt*M^{-1}*diag(Kp), I - dt*M^{-1}*diag(Kd)]
      B = [0; dt*M^{-1}*diag(Kp)]

    f 通过完整动力学 step_from_state 计算，保证前向传递精度。

    适用于 far 阶段 MPC 重规划：线性模型精度较低但计算速度约快 10×。

    ⚠️ 布局假设（模块 docstring）：``M_full[:nv,:nv]`` 取前缀子块，
    仅适用于臂占据模型地址前缀的旧 RM65 环境；非前缀布局环境不得
    调用本函数（FD 后端的求解器在 ``use_fast_lin=True`` 时由
    ``ILQTSolver._linearize_fast`` 自动回退完整 FD，Task 3.5）。

    Args:
        env: MuJoCo 环境实例。
        X: 状态轨迹，形状 (N+1, 12)。
        U: 控制轨迹，形状 (N, 6)。
        actuator_mode: 0=力矩模式, 1=位置模式。
        kp: 位置模式比例增益 (6,)。
        kd: 位置模式微分增益 (6,)。

    Returns:
        (As, Bs, fs): 每步的 A_k, B_k, f_k 列表，各长度 N。
    """
    nv = env.NQ
    n_x = env.NX
    n_u = env.NU
    dt = env.dt
    model = env.model
    data = env.data

    # 预分配/预计算循环不变量（消除每步 np.eye / np.zeros 重复分配）
    I_nv = np.eye(nv)
    I_nx = np.eye(n_x)
    M_full = np.zeros((model.nv, model.nv))

    As: list[np.ndarray] = []
    Bs: list[np.ndarray] = []
    fs: list[np.ndarray] = []

    for k in range(len(U)):
        # 设置状态并刷新运动学（mj_forward），供 mj_fullM 读取 data.qM
        env.set_arm_state(X[k])

        mujoco.mj_fullM(model, M_full, data.qM)
        M = M_full[:nv, :nv]
        M_inv = np.linalg.solve(M, I_nv)

        # A_k 上块 [[I, dt*I]] 每步相同，复制后按模式改写下块
        A_k = I_nx.copy()
        A_k[:nv, nv:] = dt * I_nv

        B_k = np.zeros((n_x, n_u))
        B_k[nv:, :] = dt * M_inv

        if actuator_mode == 1:
            kp_row = kp[np.newaxis, :]
            kd_row = kd[np.newaxis, :]
            A_k[nv:, :nv] -= dt * M_inv * kp_row
            A_k[nv:, nv:] -= dt * M_inv * kd_row
            B_k[nv:, :] = dt * M_inv * kp_row

        # f_k: 状态已在上方 set_arm_state 中设好且 mj_forward 已执行，
        # 此处直接 step 即可——跳过 step_from_state 内重复的 set_arm_state/mj_forward
        # （profiling 显示该冗余 mj_forward 占生产路径 ~11%）
        f_k = env.step(U[k])

        As.append(A_k)
        Bs.append(B_k)
        fs.append(f_k)

    return As, Bs, fs
