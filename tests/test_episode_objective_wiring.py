"""B2/T6：episode 目标输入接线契约测试。

本文件只验证「准备一次 → 组装同身份注入 → 结果层冻结快照 → 写盘」的
episode 层接线事实；artifacts 层的持久化/篡改/重定位语义已由
``tests/test_artifact_generation_binding.py`` 覆盖，这里不重复：

* ``prepare_episode`` 每回合恰调用一次 ``DEFAULT_OBJECTIVE_FACTORY.prepare``
  （包括不可达早退回合），组装阶段只透传同一 factory/Inputs 对象、不重新
  prepare；
* 声明输入（``tennis_joint_reference``）在准备阶段只读一次，结果层
  ``input_snapshots`` 就是该次读取的原始字节/哈希，同回合改盘不影响；
* 结果对象经 ``artifacts`` writer 真正写盘后，删源文件仍能从产物快照重建参考
  轨迹，且 ``relative_path`` 使用中性 ``inputs/<role>.bin``（不泄漏源路径）。

全部用例使用真实配置解析、真实 prepare/assemble/结果构造与真实
artifacts writer/reader；测试替身只用于替换 MPC 控制器构造（记录注入参数）。
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("mujoco")

from src.ilqt.objectives.factory import DEFAULT_OBJECTIVE_FACTORY
from src.ilqt.objectives.reference import (
    JointReference,
    load_joint_reference_from_bytes,
)
from src.ilqt.objectives.types import ObjectiveSpec
from src.sim.artifacts import load_episode_artifacts
from src.sim.artifacts.snapshot import write_v12_r1d_artifacts
from src.sim.configuration.resolution import resolve_v12_config
from src.sim.episode.assembly import assemble_episode
from src.sim.episode.objective_wiring import (
    objective_inputs_to_artifact_snapshots,
    resolve_objective_base_dir,
)
from src.sim.episode.preparation import prepare_episode
from src.sim.episode.results import build_unreachable_result

#: R1D 右臂 overlay 解析入口（与生产 ``--robot-config`` 同源，不加载模型）。
_R1D_EXPLICIT_OPTIONS = frozenset({"--robot-config", "--seed", "--no-plot"})

#: 规划判定不可达的来球初态（远场、零速度；与既有早退用例同构）。
def _unreachable_ball() -> tuple[np.ndarray, np.ndarray]:
    """构造规划判定不可达的来球初态（远场、零速度）。"""
    return np.array([100.0, 100.0, 100.0]), np.zeros(3, dtype=np.float64)


def _rm65_config() -> Any:
    """解析默认 RM65 配置（不加载机器人模型）。"""
    return resolve_v12_config(argparse.Namespace(seed=42))


def _r1d_config() -> Any:
    """解析 R1D 右臂 overlay 配置（不加载机器人模型）。"""
    return resolve_v12_config(
        argparse.Namespace(
            robot_config="configs/robots/r1d_right.yaml",
            seed=42,
            no_plot=True,
        ),
        _R1D_EXPLICIT_OPTIONS,
    )


def _reference_bytes(
    joint_names: tuple[str, ...],
    dt: float,
    *,
    rows: int = 10,
) -> bytes:
    """构造参考轨迹原始字节（JSON 是 YAML 子集，只含契约必需键）。"""
    payload = {
        "schema_version": 1,
        "dt": float(dt),
        "joint_names": list(joint_names),
        "q_ref": [
            [0.01 * (row + 0.5 * column) for column in range(len(joint_names))]
            for row in range(rows)
        ],
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _with_reference_objective(config: Any, reference_path: Path) -> Any:
    """派生一份显式使用 ``tennis_joint_reference`` 的已解析配置。"""
    spec = ObjectiveSpec(
        id="tennis_joint_reference",
        params={"reference_path": str(reference_path)},
        spec_version=1,
    )
    return dataclasses.replace(config, objective_spec=spec)


class _PrepareSpy:
    """统计 ``DEFAULT_OBJECTIVE_FACTORY.prepare`` 调用（不改生产接口）。"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[dict[str, Any]] = []
        real_prepare = DEFAULT_OBJECTIVE_FACTORY.prepare

        def _counting(spec: Any, **kwargs: Any) -> Any:
            record = {"spec": spec}
            record.update(kwargs)
            self.calls.append(record)
            return real_prepare(spec, **kwargs)

        monkeypatch.setattr(DEFAULT_OBJECTIVE_FACTORY, "prepare", _counting)

    def __len__(self) -> int:
        return len(self.calls)

    @property
    def last(self) -> dict[str, Any]:
        assert self.calls, "prepare 尚未被调用"
        return self.calls[-1]


class _RecordingMPC:
    """记录构造参数的最小 MPC 替身（只满足组装阶段的真实读取面）。"""

    instances: ClassVar[list[_RecordingMPC]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs
        # ``_effective_backend`` 读取求解器实际后端标签。
        self.effective_backend = "python-analytic"
        # I1：真实组装会注入执行安全候选准入回调；替身记录后即可断言透传。
        self.execution_candidate_validator: Any = None
        self.execution_candidate_initializer: Any = None
        # R1-S02：真实组装会注入 worker 专属执行安全工厂；替身记录后断言透传。
        self.execution_safety_factory: Any = None
        _RecordingMPC.instances.append(self)

    def set_execution_candidate_validator(self, validator: Any) -> None:
        """记录说明：组装阶段必须把执行安全回调注入真实控制器。"""
        self.execution_candidate_validator = validator

    def set_execution_candidate_initializer(self, initializer: Any) -> None:
        """记录说明：组装阶段必须把候选初值修复回调注入真实控制器。"""
        self.execution_candidate_initializer = initializer

    def set_execution_safety_factory(self, factory: Any) -> None:
        """记录说明：异步 worker 必须获得独立执行安全上下文工厂。"""
        self.execution_safety_factory = factory


def _joint_names_from_prep(prep: Any) -> tuple[str, ...]:
    """从准备结果冻结的目标 settings 中取出本回合关节名（与工厂同源）。"""
    robot = prep.objective_inputs.settings["robot"]
    return tuple(str(name) for name in robot["joint_names"])


def test_prepare_episode_builds_objective_once_and_assembly_keeps_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RM65 缺省目标：每回合恰 prepare 一次，组装透传同一对象。"""
    spy = _PrepareSpy(monkeypatch)
    config = _rm65_config()

    prep = prepare_episode(config)

    # 准备阶段恰一次，且入参来自本回合事实（无目标配置时取缺省 tennis_hit）。
    assert len(spy) == 1
    call = spy.last
    assert call["spec"].id == "tennis_hit"
    assert call["dt"] == pytest.approx(float(config.dt))
    assert call["joint_names"] == tuple(str(name) for name in prep.bundle.joint_names)
    assert call["actuator_mode"] == "torque"
    assert call["base_dir"] == resolve_objective_base_dir(config)
    # settings 已把 resolved mpc/cost/tube 投影成工厂白名单键。
    assert {"phases", "tube", "R", "normal_weight"} <= set(call["settings"])
    assert prep.is_position_mode is False

    assert prep.objective_factory is DEFAULT_OBJECTIVE_FACTORY
    inputs = prep.objective_inputs
    assert inputs.spec.id == "tennis_hit"
    assert inputs.sources == ()

    # 组装阶段只透传同一 factory/Inputs，不重新 prepare、不复制。
    assembly = assemble_episode(prep, mpc_controller_cls=_RecordingMPC)
    assert len(spy) == 1
    assert assembly.mpc.kwargs["objective_factory"] is prep.objective_factory
    assert assembly.mpc.kwargs["objective_inputs"] is inputs

    # 同一配置再次准备 → 新回合重新 prepare，得到新的冻结 Inputs（不缓存）。
    second = prepare_episode(config)
    assert len(spy) == 2
    assert second.objective_inputs is not inputs
    assert second.objective_inputs.spec.id == "tennis_hit"


def test_joint_reference_objective_freezes_bytes_and_result_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """RM65 声明输入：准备只读一次字节，结果层快照即为该次读取。"""
    base = _rm65_config()
    probe = prepare_episode(base)
    joint_names = _joint_names_from_prep(probe)
    assert len(joint_names) == 6
    reference_bytes = _reference_bytes(joint_names, float(base.dt))
    reference_path = tmp_path / "joint_reference.yaml"
    reference_path.write_bytes(reference_bytes)
    config = _with_reference_objective(base, reference_path)

    spy = _PrepareSpy(monkeypatch)
    prep = prepare_episode(config)

    assert len(spy) == 1
    assert spy.last["spec"].id == "tennis_joint_reference"
    inputs = prep.objective_inputs
    assert [source.role for source in inputs.sources] == ["joint_reference"]
    source = inputs.sources[0]
    expected_sha = hashlib.sha256(reference_bytes).hexdigest()
    assert source.raw_bytes == reference_bytes
    assert source.sha256 == expected_sha
    assert source.source_path == reference_path

    snapshots = objective_inputs_to_artifact_snapshots(inputs)
    assert len(snapshots) == 1
    snapshot = snapshots[0]
    assert snapshot.role == "joint_reference"
    assert snapshot.sha256 == expected_sha
    assert snapshot.raw_bytes == reference_bytes
    assert snapshot.relative_path == "inputs/joint_reference.bin"
    # 中性数据不得携带源文件路径（artifacts 只消费字节+哈希）。
    assert "source_path" not in {field.name for field in dataclasses.fields(snapshot)}
    assert str(tmp_path) not in repr(snapshot)

    # 同回合改盘：已读快照字节不随源文件变化（准备阶段只读一次）。
    reference_path.write_bytes(reference_bytes.replace(b"0.01", b"9.99"))
    assert source.raw_bytes == reference_bytes
    assert snapshot.raw_bytes == reference_bytes

    # 组装同身份注入，且 objective_spec 随 MPCConfig 下传（直接入口不分叉）。
    assembly = assemble_episode(prep, mpc_controller_cls=_RecordingMPC)
    assert len(spy) == 1
    assert assembly.mpc.kwargs["objective_inputs"] is inputs
    assert assembly.mpc.kwargs["objective_factory"] is prep.objective_factory
    assert assembly.mpc_config.objective_spec is config.objective_spec

    # 结果层把冻结 sources 转成 ArtifactInputSnapshot（不可变、可比较）。
    result = build_unreachable_result(prep)
    assert len(result.input_snapshots) == 1
    result_snapshot = result.input_snapshots[0]
    assert result_snapshot.role == "joint_reference"
    assert result_snapshot.sha256 == expected_sha
    assert result_snapshot.raw_bytes == reference_bytes
    assert result_snapshot.relative_path == "inputs/joint_reference.bin"


def test_r1d_unreachable_result_carries_snapshot_into_artifact_writer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R1D 不可达早退：prepare 一次、快照随结果经 artifacts writer 落盘可重建。"""
    base = _r1d_config()
    probe = prepare_episode(base)
    joint_names = _joint_names_from_prep(probe)
    assert len(joint_names) == 7
    assert resolve_objective_base_dir(base) == ROOT / "configs"

    reference_bytes = _reference_bytes(joint_names, float(base.dt))
    reference_path = tmp_path / "joint_reference.yaml"
    reference_path.write_bytes(reference_bytes)
    config = _with_reference_objective(base, reference_path)

    spy = _PrepareSpy(monkeypatch)
    prep = prepare_episode(config, ball_initial_state=_unreachable_ball())

    # 早退（不可达）回合同样在返回前恰准备一次。
    assert prep.hit_info is None
    assert len(spy) == 1
    assert spy.last["spec"].id == "tennis_joint_reference"
    assert spy.last["joint_names"] == joint_names
    assert spy.last["actuator_mode"] == "torque"
    assert spy.last["dt"] == pytest.approx(float(base.dt))

    inputs = prep.objective_inputs
    source = inputs.sources[0]
    expected_sha = hashlib.sha256(reference_bytes).hexdigest()
    assert source.role == "joint_reference"
    assert source.raw_bytes == reference_bytes
    assert source.sha256 == expected_sha

    # 改盘后本回合已读快照字节不变。
    reference_path.write_bytes(reference_bytes.replace(b"0.01", b"0.99"))
    assert source.raw_bytes == reference_bytes

    result = build_unreachable_result(prep)
    assert result.input_snapshots == objective_inputs_to_artifact_snapshots(inputs)
    snapshot = result.input_snapshots[0]
    assert snapshot.relative_path == "inputs/joint_reference.bin"
    assert str(tmp_path) not in repr(snapshot)
    # R1D 早退结果自带 r1d_artifact，可直接进入 r1d 产物写出入口。
    assert "r1d_artifact" in result.metrics

    output_dir = tmp_path / "episode_artifacts"
    write_v12_r1d_artifacts(result, output_dir)

    # 写盘后删源文件：产物快照仍持有加载时字节/哈希，并可重建参考轨迹。
    loaded = load_episode_artifacts(output_dir)
    loaded_snapshot = loaded.input_snapshots["joint_reference"]
    assert loaded_snapshot.raw_bytes == reference_bytes
    assert loaded_snapshot.sha256 == expected_sha
    assert loaded_snapshot.relative_path.endswith("joint_reference.bin")

    reference_path.unlink()
    reloaded = load_episode_artifacts(output_dir)
    reloaded_snapshot = reloaded.input_snapshots["joint_reference"]
    assert reloaded_snapshot.raw_bytes == reference_bytes
    assert reloaded_snapshot.sha256 == expected_sha

    rebuilt = load_joint_reference_from_bytes(reloaded_snapshot.raw_bytes)
    reference = JointReference.from_snapshot(rebuilt)
    window = reference.window(0, horizon=2, dt=float(base.dt), joint_names=joint_names)
    expected_rows = np.asarray(
        json.loads(reference_bytes.decode("utf-8"))["q_ref"][:3],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(window, expected_rows)


def test_bad_reference_input_fails_fast_without_silent_fallback(
    tmp_path: Path,
) -> None:
    """声明输入缺失/与本回合不一致时必须明确报错，不得静默回退缺省目标。"""
    base = _rm65_config()
    probe = prepare_episode(base)
    joint_names = _joint_names_from_prep(probe)

    # 源文件不存在 → 加载入口的明确错误（不是静默降级）。
    missing = _with_reference_objective(base, tmp_path / "missing.yaml")
    with pytest.raises(FileNotFoundError):
        prepare_episode(missing)

    # dt 与本回合不一致 → 工厂的明确 ValueError（不做隐式插值/重采样）。
    mismatch_path = tmp_path / "dt_mismatch.yaml"
    mismatch_path.write_bytes(_reference_bytes(joint_names, float(base.dt) * 0.5))
    mismatch = _with_reference_objective(base, mismatch_path)
    with pytest.raises(ValueError, match="dt"):
        prepare_episode(mismatch)
