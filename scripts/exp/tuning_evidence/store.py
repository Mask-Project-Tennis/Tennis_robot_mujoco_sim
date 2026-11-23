"""证据文件（``evidence.json``/``evidence.npz``）写入、读取与 artifact 校验。

写端保持“规范化空历史后严格校验”，读端保持“不规范化、坏 shape 抛裸
``ValueError``”的不对称合同；评分契约常量经 :mod:`scoring_contract` 获取，
保持 ``assessment.scoring`` 的单点 import 约束。
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scripts.exp.r1d_tuning_schema import atomic_write_text, canonical_json, sha256_file
from scripts.exp.tuning_evidence.arrays import (
    _array_values_of_evidence,
    _load_npz_arrays,
    _normalize_empty_history,
    _to_storage_array,
    _validate_array_shapes,
)
from scripts.exp.tuning_evidence.codec import (
    _decode_bool,
    _decode_contact_event,
    _decode_int,
    _decode_optional_nonfinite_float,
    _decode_optional_str,
    _decode_positive_int,
    _decode_recovery,
    _decode_run_metrics,
    _decode_sha256,
    _encode_contact_event,
    _encode_optional_nonfinite_float,
    _encode_recovery,
    _encode_run_metrics,
    _plain_bool,
    _plain_int,
    _plain_optional_str,
)
from scripts.exp.tuning_evidence.constants import (
    EVIDENCE_JSON_ARTIFACT,
    EVIDENCE_JSON_NAME,
    EVIDENCE_KINDS,
    EVIDENCE_NPZ_ARTIFACT,
    EVIDENCE_NPZ_NAME,
    EVIDENCE_SCHEMA,
    IDENTITY_KEYS,
    READ_EVIDENCE_ARRAY_NAMES,
    REQUIRED_ARRAY_NAMES,
)
from scripts.exp.tuning_evidence.errors import (
    AttemptResolutionError,
    EvidenceIdentityError,
    EvidenceIncompleteError,
    EvidenceIntegrityError,
)
from scripts.exp.tuning_evidence.identity import (
    _check_protocol_identity,
    _evidence_identity_for_write,
    _protocol_from_payload,
    _require_protocol,
    _resolve_within_root,
    _validate_identity_mapping,
)
from scripts.exp.tuning_evidence.scoring_contract import (
    index_convention_contract as _index_convention_contract,
)
from src.sim.episode.assessment.records import EvaluationEvidence
from src.sim.episode.evaluation_protocol import EvaluationProtocol


def _artifact_entry(path: Path) -> dict[str, Any]:
    """构造 completion artifacts 的既有条目格式 ``{path, sha256, size}``。"""
    return {
        "path": Path(path).name,
        "sha256": sha256_file(Path(path)),
        "size": Path(path).stat().st_size,
    }


def _read_json_file(path: Path, *, what: str) -> Any:
    """读 JSON；解析/IO 失败统一包装为证据损坏错误。"""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceIntegrityError(f"{what} 无法读取/解析：{exc}") from exc


def _atomic_write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """同目录临时文件 + ``os.replace`` 原子写 NPZ。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, **dict(arrays))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_json_exclusive(path: Path, payload: Any) -> None:
    """原子创建 JSON 文件；目标已存在时抛 ``AttemptResolutionError``。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = canonical_json(payload) + "\n"
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError as exc:
            raise AttemptResolutionError(
                f"{path.name} 已存在；attempt_resolution 不可覆盖"
            ) from exc
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _encode_safety_evidence(
    value: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """把执行安全证据快照编码为 JSON 原生字典（合同 S3）。

    B3/S8 新增的单源执行安全证据是跨层透传的嵌套映射；写盘前必须做一次
    规范化深拷贝，保证 ``canonical_json`` 可序列化（拒绝 NaN/Inf）且读回
    后与写入语义一致。``None`` 保持 ``None``（旧证据没有该字段），不得
    伪造空字典或补零。

    Args:
        value: 观察器 finalize 产出的安全证据映射，或 ``None``。

    Returns:
        JSON 原生独立字典；输入为 ``None`` 时返回 ``None``。

    Raises:
        TypeError: 输入不是映射。
        ValueError: 映射含不可规范化值（NaN/Inf、非 JSON 类型等）。
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(
            f"safety_evidence 必须是映射或 None：{type(value).__name__}"
        )
    try:
        text = canonical_json(dict(value))
    except (TypeError, ValueError) as exc:
        # 语义上仍归为“证据内容不合法”，对调用方统一暴露 ValueError；
        # TRY004 建议的 TypeError 会破坏 store 现有错误契约。
        raise ValueError(
            f"safety_evidence 不是可 JSON 规范化的映射：{exc}"
        ) from exc
    decoded = json.loads(text)
    if not isinstance(decoded, dict):
        raise ValueError("safety_evidence 编码后必须是字典")  # noqa: TRY004
    return decoded


def _decode_safety_evidence(value: Any) -> dict[str, Any] | None:
    """读取执行安全证据快照（缺失/``None`` → ``None``，旧证据兼容）。

    Args:
        value: ``evidence.json`` 中的原始值。

    Returns:
        独立字典；缺失时为 ``None``。

    Raises:
        EvidenceIntegrityError: 存在但不是映射。
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise EvidenceIntegrityError(
            f"safety_evidence 必须是映射：{type(value).__name__}"
        )
    return dict(value)


def write_evaluation_evidence(
    evidence: EvaluationEvidence,
    protocol: EvaluationProtocol,
    destination: Path,
    *,
    identity: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """把完整评价证据写成 ``evidence.json`` + ``evidence.npz``。

    本函数只写证据文件，不写 completion；返回 completion artifacts 的既有
    条目格式，供 worker 组装 completion。

    Args:
        evidence: E1 的不可变评价证据对象（真实类型，不做鸭子类型）。
        protocol: E1 的评价协议对象；其摘要必须等于 ``identity["protocol_hash"]``。
        destination: attempt 目录；文件名固定为 ``evidence.json`` /
            ``evidence.npz``。
        identity: 六个身份键的映射（campaign/task/attempt/code_identity_hash/
            protocol_hash/task_payload_hash）。

    Returns:
        ``{"evidence_json": {path, sha256, size}, "evidence_npz": {...}}``。

    Raises:
        TypeError: evidence/protocol/identity 类型不符合契约。
        ValueError: 身份不完整、协议摘要不符、数组维数不符或证据不完整。
    """
    if not isinstance(evidence, EvaluationEvidence):
        raise TypeError(
            f"evidence 必须是 EvaluationEvidence：{type(evidence).__name__}"
        )
    protocol = _require_protocol(protocol)
    destination = Path(destination)
    normalized_identity = _evidence_identity_for_write(destination, identity)
    _check_protocol_identity(protocol, normalized_identity)

    nq = _plain_int(evidence.nq, field="nq")
    nu = _plain_int(evidence.nu, field="nu")
    if nq < 1 or nu < 1:
        raise ValueError(f"nq/nu 必须为正整数：nq={nq!r}, nu={nu!r}")
    dt_value = _encode_optional_nonfinite_float(evidence.dt, field="dt")
    if dt_value is None:
        raise ValueError("dt 不允许为 None")
    history_includes_initial_state = _plain_bool(
        evidence.history_includes_initial_state,
        field="history_includes_initial_state",
    )
    wall_time_s = _encode_optional_nonfinite_float(
        evidence.wall_time_s, field="wall_time_s"
    )
    last_stop_reason = _plain_optional_str(
        evidence.last_stop_reason, field="last_stop_reason"
    )
    recovery_payload = _encode_recovery(evidence.recovery)
    safety_evidence_payload = _encode_safety_evidence(evidence.safety_evidence)
    contact_events = [_encode_contact_event(event) for event in evidence.contact_events]
    run_metrics, run_metrics_presence = _encode_run_metrics(evidence.run_metrics)

    raw_arrays = _array_values_of_evidence(evidence)
    arrays: dict[str, np.ndarray] = {}
    arrays_presence: dict[str, bool] = {}
    for name in READ_EVIDENCE_ARRAY_NAMES:
        value = raw_arrays[name]
        if value is None:
            if name in REQUIRED_ARRAY_NAMES:
                raise ValueError(f"证据数组 {name} 不允许为 None（可重评分必需）")
            arrays_presence[name] = False
            continue
        array = _to_storage_array(value, name=name)
        # E01：合法一维空历史先按字段角色规范化为明确二维存储，再严格校验；
        # 规范化只作用于写出的独立数组，不含借用自证据对象的原输入。
        array = _normalize_empty_history(array, name=name, nq=nq, nu=nu)
        _validate_array_shapes({name: array}, nq=nq, nu=nu, what="写入证据时")
        arrays[name] = array
        arrays_presence[name] = True

    destination.mkdir(parents=True, exist_ok=True)
    npz_path = destination / EVIDENCE_NPZ_NAME
    json_path = destination / EVIDENCE_JSON_NAME
    _atomic_write_npz(npz_path, arrays)

    payload = {
        "schema": EVIDENCE_SCHEMA,
        "kind": "evaluation",
        "identity": normalized_identity,
        "nq": nq,
        "nu": nu,
        "dt": dt_value,
        "history_includes_initial_state": history_includes_initial_state,
        "index_convention": _index_convention_contract(),
        "recovery": recovery_payload,
        # B3/S8：单源执行安全证据快照（合同 S3）。旧证据无此键 → 读回 None，
        # 评分层保持 legacy_v1；新证据如常保存完整嵌套字段。
        "safety_evidence": safety_evidence_payload,
        "last_stop_reason": last_stop_reason,
        "protocol": protocol.to_dict(),
        "protocol_hash": protocol.hash,
        "wall_time_s": wall_time_s,
        "contact_events": contact_events,
        "run_metrics": run_metrics,
        "run_metrics_presence": run_metrics_presence,
        "arrays_presence": arrays_presence,
    }
    atomic_write_text(json_path, canonical_json(payload) + "\n")
    return {
        EVIDENCE_JSON_ARTIFACT: _artifact_entry(json_path),
        EVIDENCE_NPZ_ARTIFACT: _artifact_entry(npz_path),
    }


# ---------------------------------------------------------------------------
# 证据读取
# ---------------------------------------------------------------------------


def _verify_artifact_entries(
    root: Path, artifacts: Mapping[str, Any]
) -> dict[str, Path]:
    """校验 artifacts 全部条目：路径在根内、文件存在、摘要/size 相符。"""
    if not isinstance(artifacts, Mapping):
        raise TypeError(f"artifacts 必须是映射：{type(artifacts).__name__}")
    verified: dict[str, Path] = {}
    for name, entry in artifacts.items():
        if not isinstance(name, str) or not name:
            raise EvidenceIntegrityError(f"artifact 名称非法：{name!r}")
        expected_sha256: str | None = None
        expected_size: int | None = None
        if isinstance(entry, str):
            relative = entry
        elif isinstance(entry, Mapping):
            relative = entry.get("path")
            if not isinstance(relative, str) or not relative:
                raise EvidenceIntegrityError(
                    f"artifact {name!r} 缺少合法 path：{dict(entry)!r}"
                )
            expected_sha256 = _decode_sha256(
                entry.get("sha256"), field=f"artifact.{name}.sha256"
            )
            raw_size = entry.get("size")
            if raw_size is not None:
                expected_size = _decode_int(
                    raw_size, field=f"artifact.{name}.size"
                )
                if expected_size < 0:
                    raise EvidenceIntegrityError(
                        f"artifact {name!r} size 非法：{expected_size!r}"
                    )
        else:
            raise EvidenceIntegrityError(
                f"artifact {name!r} 条目格式不支持：{type(entry).__name__}"
            )
        path = _resolve_within_root(root, relative, field=f"artifact {name!r}")
        if not path.is_file():
            raise EvidenceIntegrityError(
                f"artifact 文件缺失：{name!r} -> {relative!r}"
            )
        if expected_size is not None and path.stat().st_size != expected_size:
            raise EvidenceIntegrityError(
                f"artifact {name!r} 大小不符："
                f"{path.stat().st_size} != {expected_size}"
            )
        if expected_sha256 is not None and sha256_file(path) != expected_sha256:
            raise EvidenceIntegrityError(
                f"artifact {name!r} 摘要不符（文件被篡改或替换）：{relative!r}"
            )
        verified[name] = path
    return verified


def _require_digest_artifact(
    artifacts: Mapping[str, Any], name: str
) -> Mapping[str, Any]:
    """证据条目必须带摘要/size，不能只有路径字符串。"""
    entry = artifacts.get(name)
    if not isinstance(entry, Mapping):
        raise EvidenceIntegrityError(
            f"completion artifacts 缺少带摘要的 {name!r} 条目：{entry!r}"
        )
    if entry.get("sha256") is None or entry.get("size") is None:
        raise EvidenceIntegrityError(
            f"completion artifacts 的 {name!r} 条目缺少 sha256/size"
        )
    return entry


def _require_artifact_path(
    verified: Mapping[str, Path], name: str
) -> Path:
    """从已校验的 artifact 路径表取路径。"""
    path = verified.get(name)
    if path is None:
        raise EvidenceIntegrityError(f"completion artifacts 缺少 {name!r} 条目")
    return path


def _decode_presence_flags(
    payload: Mapping[str, Any], *, field: str, names: Sequence[str]
) -> dict[str, bool]:
    """解码 presence 标志映射，键集合必须完全一致。"""
    raw = payload.get(field)
    if not isinstance(raw, Mapping):
        raise EvidenceIntegrityError(f"evidence.json 缺少 {field} 字典")
    expected = set(names)
    if set(raw.keys()) != expected:
        raise EvidenceIntegrityError(
            f"{field} 键集合与规范不一致："
            f"缺少 {sorted(expected - set(raw))}，"
            f"多出 {sorted(set(raw) - expected)}"
        )
    return {
        name: _decode_bool(raw[name], field=f"{field}.{name}")
        for name in names
    }


def _read_evidence_document(
    source: Path,
    *,
    identity: Mapping[str, str],
    artifacts: Mapping[str, Any],
) -> tuple[dict[str, Any], EvaluationProtocol, Path, dict[str, Path]]:
    """读取并校验证据 JSON 骨架，返回 (payload, protocol, root, 已校验路径)。"""
    root = Path(source)
    if not root.is_dir():
        raise EvidenceIntegrityError(f"证据 source 必须是 attempt 目录：{root}")
    root = root.resolve()
    expected_identity = _validate_identity_mapping(identity)
    if root.name != expected_identity["attempt"]:
        raise EvidenceIdentityError(
            "attempt 目录名与身份 attempt 不一致："
            f"{root.name!r} != {expected_identity['attempt']!r}"
        )
    verified = _verify_artifact_entries(root, artifacts)
    json_path = _require_artifact_path(verified, EVIDENCE_JSON_ARTIFACT)
    payload = _read_json_file(json_path, what="evidence.json")
    if not isinstance(payload, Mapping):
        raise EvidenceIntegrityError("evidence.json 顶层必须是字典")
    if payload.get("schema") != EVIDENCE_SCHEMA:
        raise EvidenceIntegrityError(
            f"evidence schema 不支持：{payload.get('schema')!r}"
        )
    kind = payload.get("kind")
    if kind not in EVIDENCE_KINDS:
        raise EvidenceIntegrityError(f"evidence kind 不支持：{kind!r}")
    stored_identity = payload.get("identity")
    if not isinstance(stored_identity, Mapping):
        raise EvidenceIntegrityError("evidence.json 缺少 identity 字典")
    for key in IDENTITY_KEYS:
        if stored_identity.get(key) != expected_identity[key]:
            raise EvidenceIdentityError(
                f"证据身份 {key!r} 与任务身份不一致："
                f"{stored_identity.get(key)!r} != {expected_identity[key]!r}"
            )
    protocol = _protocol_from_payload(
        payload, identity=expected_identity, what="evidence.json"
    )
    return payload, protocol, root, verified


def _build_evaluation_evidence(
    payload: Mapping[str, Any], verified: Mapping[str, Path]
) -> EvaluationEvidence:
    """由已校验 JSON/NPZ 重建 EvaluationEvidence（保持原始数值与缺失状态）。"""
    if payload.get("kind") != "evaluation":
        raise EvidenceIntegrityError(
            f"read_evaluation_evidence 只接受 kind='evaluation'："
            f"{payload.get('kind')!r}"
        )
    nq = _decode_positive_int(payload.get("nq"), field="nq")
    nu = _decode_positive_int(payload.get("nu"), field="nu")
    dt = _decode_optional_nonfinite_float(payload.get("dt"), field="dt")
    if dt is None:
        raise EvidenceIntegrityError("evidence.json 的 dt 不允许为 null")
    history_includes_initial_state = _decode_bool(
        payload.get("history_includes_initial_state"),
        field="history_includes_initial_state",
    )
    raw_index_convention = payload.get("index_convention")
    if not isinstance(raw_index_convention, Mapping) or dict(
        raw_index_convention
    ) != _index_convention_contract():
        raise EvidenceIntegrityError(
            "evidence.json 的 index_convention 与评分契约不一致"
        )
    presence = _decode_presence_flags(
        payload, field="arrays_presence", names=READ_EVIDENCE_ARRAY_NAMES
    )
    present_names = [
        name for name in READ_EVIDENCE_ARRAY_NAMES if presence[name]
    ]
    for name in REQUIRED_ARRAY_NAMES:
        if not presence[name]:
            raise EvidenceIncompleteError(
                f"证据不完整：缺少可重评分必需的数组 {name!r}"
            )
    npz_path = _require_artifact_path(verified, EVIDENCE_NPZ_ARTIFACT)
    arrays = _load_npz_arrays(npz_path, expected_names=present_names)
    for name, array in arrays.items():
        if array.dtype.kind in "OUSV":
            raise EvidenceIntegrityError(
                f"evidence.npz 数组 {name!r} dtype 不支持：{array.dtype}"
            )
    _validate_array_shapes(arrays, nq=nq, nu=nu, what="读取证据时")

    contact_events_raw = payload.get("contact_events")
    if not isinstance(contact_events_raw, list):
        raise EvidenceIntegrityError("evidence.json 缺少 contact_events 列表")
    contact_events = tuple(
        _decode_contact_event(item) for item in contact_events_raw
    )
    run_metrics = _decode_run_metrics(
        payload.get("run_metrics"), payload.get("run_metrics_presence")
    )
    last_stop_reason = _decode_optional_str(
        payload.get("last_stop_reason"), field="last_stop_reason"
    )
    wall_time_s = _decode_optional_nonfinite_float(
        payload.get("wall_time_s"), field="wall_time_s"
    )
    recovery = _decode_recovery(payload.get("recovery"))
    safety_evidence = _decode_safety_evidence(payload.get("safety_evidence"))
    return EvaluationEvidence(
        nq=nq,
        nu=nu,
        dt=dt,
        history_includes_initial_state=history_includes_initial_state,
        x_history=arrays["X"],
        u_history=arrays["U"],
        ball_pos_history=arrays.get("ball_pos"),
        ball_vel_history=arrays.get("ball_vel"),
        tcp_speed_history=arrays.get("TCP"),
        tau_history=arrays.get("tau"),
        contact_events=contact_events,
        q_lower=arrays["q_lower"],
        q_upper=arrays["q_upper"],
        qdot_max=arrays["qdot_max"],
        run_metrics=run_metrics,
        last_stop_reason=last_stop_reason,
        recovery=recovery,
        wall_time_s=wall_time_s,
        # B3/S8：读回安全证据快照；旧证据缺失该键时为 None（legacy_v1）。
        safety_evidence=safety_evidence,
    )


def read_evaluation_evidence(
    source: Path,
    *,
    identity: Mapping[str, str],
    artifacts: Mapping[str, Any],
) -> tuple[EvaluationEvidence, EvaluationProtocol]:
    """从 attempt 目录读回完整评价证据并校验摘要/身份/维数。

    Args:
        source: attempt 目录（必须是 ``attempt-`` 目录且与 identity 一致）。
        identity: 六个身份键；必须与证据内记录逐项相等。
        artifacts: completion artifacts 映射；所有条目都会被校验路径与摘要。

    Returns:
        ``(EvaluationEvidence, EvaluationProtocol)``；读回的数组为 ndarray，
        dtype/数值（含 NaN/Inf）与写入时一致。

    Raises:
        EvidenceIntegrityError: 文件缺失、摘要不符、schema/内容损坏、NPZ 需
            pickle 或路径越界。
        EvidenceIncompleteError: 必要数组缺失（证据不完整）。
        EvidenceIdentityError: 身份/协议摘要冲突。
    """
    payload, protocol, _root, verified = _read_evidence_document(
        Path(source), identity=identity, artifacts=artifacts
    )
    _require_digest_artifact(artifacts, EVIDENCE_JSON_ARTIFACT)
    if payload.get("kind") == "evaluation":
        _require_digest_artifact(artifacts, EVIDENCE_NPZ_ARTIFACT)
    evidence = _build_evaluation_evidence(payload, verified)
    return evidence, protocol
