"""S1 产物基础能力迁移（encoding/config_codec/source_paths）行为与兼容测试。

覆盖 ``design.md`` 与 ``plan.md`` S1 段要求的六类断言：

- 编码函数已知字节/JSON 样例与 ``_jsonable`` 递归转换规则；
- 行尾归一化角色摘要、模型原始字节摘要与资产集合摘要的稳定性；
- 配置字典往返的 Path/ndarray/frozenset 语义与缺省/显式覆盖两种配置；
- 非仓库 CWD 下的仓库根、显式 RM65 profile 与五角色路径解析；
- 16 个迁移函数在定义模块/旧 serialization/旧 facade 三处为同一对象；
- 旧 facade patch 能到达基础模块的真实消费者，且撤销后恢复原值。

测试只做行为与契约断言，不把迁移后的实现与旧实现互相当作数值 oracle。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: 16 个迁移函数 → 新定义模块短名（迁移目标的唯一事实来源）。
_MOVED_EXPORTS: dict[str, str] = {
    "_sha256_bytes": "encoding",
    "_sha256_file": "encoding",
    "_is_eol_normalized_role": "encoding",
    "_read_normalized_text": "encoding",
    "_role_file_digest": "encoding",
    "_jsonable": "encoding",
    "_canonical_json": "encoding",
    "_assets_digest": "encoding",
    "_read_json": "encoding",
    "config_to_dict": "config_codec",
    "config_from_dict": "config_codec",
    "_repo_root": "source_paths",
    "_profile_path_for_config": "source_paths",
    "_model_path_for_profile": "source_paths",
    "_role_paths": "source_paths",
    "_role_paths_from_payload": "source_paths",
}


def _foundation_modules() -> dict[str, Any]:
    """返回三个基础模块对象（模块不存在时抛 ``ImportError``，即 red 证据）。"""
    from src.sim.artifacts import config_codec, encoding, source_paths

    return {
        "encoding": encoding,
        "config_codec": config_codec,
        "source_paths": source_paths,
    }


def test_encoding_fixed_examples(tmp_path: Path) -> None:
    """摘要与规范 JSON 的已知样例，以及 ``_jsonable`` 的递归转换规则。"""
    from src.sim.artifacts import encoding

    assert encoding._sha256_bytes(b"abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )

    raw = b"frame-01\r\nframe-02\nRAW\x00\xff"
    sample = tmp_path / "sample.bin"
    sample.write_bytes(raw)
    assert encoding._sha256_file(sample) == hashlib.sha256(raw).hexdigest()

    assert encoding._canonical_json({"b": np.nan, "a": np.array([1, 2])}) == (
        '{"a":[1,2],"b":null}'
    )

    # numpy 数组/标量：数组转嵌套 list，标量按 Python 原生类型递归。
    assert encoding._jsonable(np.array([[1, 2], [3, 4]])) == [[1, 2], [3, 4]]
    assert encoding._jsonable(np.float64(1.5)) == 1.5
    assert encoding._jsonable(np.int32(7)) == 7
    # 非有限浮点统一转 None（含 numpy 浮点）。
    assert encoding._jsonable(float("nan")) is None
    assert encoding._jsonable(float("inf")) is None
    assert encoding._jsonable(np.float32("-inf")) is None
    # Path/set/frozenset 与嵌套结构。
    assert encoding._jsonable(Path("cfg/x.yaml")) == "cfg/x.yaml"
    assert encoding._jsonable(frozenset({3, 1, 2})) == [1, 2, 3]
    assert encoding._jsonable({1: np.float64("nan")}) == {"1": None}
    nested = {
        "array": (np.array([1.0, np.nan]),),
        "set": frozenset({"b", "a"}),
        "path": Path("cfg/x.yaml"),
        "scalar": np.int64(3),
    }
    assert encoding._jsonable(nested) == {
        "array": [[1.0, None]],
        "set": ["a", "b"],
        "path": "cfg/x.yaml",
        "scalar": 3,
    }

    # _read_json：顶层对象原样读出，非对象按既有错误语义拒绝。
    json_path = tmp_path / "payload.json"
    json_path.write_text('{"k": [1, 2]}', encoding="utf-8")
    assert encoding._read_json(json_path) == {"k": [1, 2]}
    list_path = tmp_path / "list.json"
    list_path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError):
        encoding._read_json(list_path)


def test_role_digest_eol_policy(tmp_path: Path) -> None:
    """EOL 归一化角色的行尾无关摘要、model 原始字节摘要与资产集合摘要。"""
    from src.sim.artifacts import encoding
    from src.sim.artifacts.types import EOL_NORMALIZED_ROLES

    crlf_bytes = b"schema: 1\r\nrobot_id: rm65\r\n"
    lf_bytes = crlf_bytes.replace(b"\r\n", b"\n")
    crlf_path = tmp_path / "config_crlf.yaml"
    lf_path = tmp_path / "config_lf.yaml"
    crlf_path.write_bytes(crlf_bytes)
    lf_path.write_bytes(lf_bytes)

    assert EOL_NORMALIZED_ROLES, "EOL 归一化角色集合不应为空"
    for role in EOL_NORMALIZED_ROLES:
        assert encoding._is_eol_normalized_role(role) is True
        assert encoding._read_normalized_text(crlf_path) == lf_bytes
        assert encoding._read_normalized_text(lf_path) == lf_bytes
        assert encoding._role_file_digest(crlf_path, role) == (
            encoding._role_file_digest(lf_path, role)
        )
        assert encoding._role_file_digest(crlf_path, role) == (
            hashlib.sha256(lf_bytes).hexdigest()
        )

    # model 不在 EOL 归一化角色内：直接对原始字节求哈希。
    assert encoding._is_eol_normalized_role("model") is False
    assert encoding._role_file_digest(crlf_path, "model") == (
        hashlib.sha256(crlf_bytes).hexdigest()
    )
    assert encoding._role_file_digest(crlf_path, "model") != (
        encoding._role_file_digest(lf_path, "model")
    )

    # 资产集合摘要：条目顺序无关，relative_path/sha256 任一变化必变。
    entries = [
        {"relative_path": "meshes/b.stl", "sha256": "b" * 64},
        {"relative_path": "meshes/a.stl", "sha256": "a" * 64},
    ]
    digest = encoding._assets_digest(entries)
    assert len(digest) == 64
    assert encoding._assets_digest(list(reversed(entries))) == digest
    changed_path = [
        {"relative_path": "meshes/c.stl", "sha256": "b" * 64},
        {"relative_path": "meshes/a.stl", "sha256": "a" * 64},
    ]
    changed_sha = [
        {"relative_path": "meshes/b.stl", "sha256": "c" * 64},
        {"relative_path": "meshes/a.stl", "sha256": "a" * 64},
    ]
    assert encoding._assets_digest(changed_path) != digest
    assert encoding._assets_digest(changed_sha) != digest


def test_config_codec_roundtrip() -> None:
    """配置字典往返保留字段集合、路径/数组容器类型与显式覆盖语义。"""
    from src.sim.artifacts import config_codec
    from src.sim.artifacts.types import _CONFIG_ARRAY_FIELDS, _CONFIG_PATH_FIELDS
    from src.sim.configuration.resolution import resolve_v12_config
    from src.sim.configuration.types import ResolvedV12Config

    field_names = {field.name for field in fields(ResolvedV12Config)}
    configs = [
        resolve_v12_config(),
        resolve_v12_config(
            argparse.Namespace(seed=123),
            explicit_options=["--seed"],
        ),
    ]

    for config in configs:
        payload = config_codec.config_to_dict(config)
        assert set(payload) == field_names

        restored = config_codec.config_from_dict(payload)
        assert isinstance(restored, ResolvedV12Config)
        assert set(config_codec.config_to_dict(restored)) == field_names
        assert config_codec.config_to_dict(restored) == payload

        for name in _CONFIG_PATH_FIELDS:
            value = getattr(restored, name)
            assert value is None or isinstance(value, Path)
        for name in _CONFIG_ARRAY_FIELDS:
            original = getattr(config, name)
            value = getattr(restored, name)
            if original is None:
                assert value is None
            else:
                assert isinstance(value, np.ndarray)
                assert value.dtype == np.dtype(float)
                assert np.array_equal(
                    np.asarray(original, dtype=float), np.asarray(value, dtype=float)
                )
        assert isinstance(restored.explicit_options, frozenset)
        assert restored.sources
        assert all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in restored.sources.items()
        )

    # 显式覆盖的 seed 与 explicit_options 在往返后保持（基线语义不变）。
    override = configs[1]
    assert override.seed == 123
    assert "seed" in override.explicit_options
    override_payload = config_codec.config_to_dict(override)
    assert override_payload["seed"] == 123
    assert override_payload["explicit_options"] == sorted(override.explicit_options)


def test_source_paths_from_non_repo_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """临时 CWD 下仓库根、RM65 profile/model 与五角色路径解析保持基线。"""
    from src.sim.artifacts import config_codec, source_paths
    from src.sim.configuration.resolution import resolve_v12_config

    expected_profile = (ROOT / "configs" / "robots" / "rm65.yaml").resolve()
    expected_model = (ROOT / "src" / "robot" / "rm65_model.xml").resolve()
    monkeypatch.chdir(tmp_path)
    assert source_paths._repo_root().resolve() == ROOT.resolve()

    default_config = resolve_v12_config()
    explicit_config = resolve_v12_config(
        argparse.Namespace(robot_config=str(expected_profile)),
        explicit_options=["--robot-config"],
    )
    for config in (default_config, explicit_config):
        profile_path = source_paths._profile_path_for_config(config)
        assert profile_path is not None
        assert Path(profile_path).resolve() == expected_profile
        assert source_paths._model_path_for_profile(Path(profile_path)).resolve() == (
            expected_model
        )

    role_paths = source_paths._role_paths(default_config)
    assert set(role_paths) == {"robot_profile", "runtime", "task", "racket", "model"}
    assert Path(role_paths["robot_profile"]).resolve() == expected_profile
    assert Path(role_paths["model"]).resolve() == expected_model
    assert role_paths["runtime"] is None
    assert role_paths["task"] is None
    assert role_paths["racket"] is None
    assert source_paths._role_paths(explicit_config) == role_paths

    for config in (default_config, explicit_config):
        # 该函数接受产物 payload（含 ``config`` 键的字典），而非裸 config 字典。
        payload = {"config": config_codec.config_to_dict(config)}
        assert source_paths._role_paths_from_payload(payload) == (
            source_paths._role_paths(config)
        )


def test_moved_exports_are_identical() -> None:
    """16 个迁移函数在定义模块/旧 serialization/旧 facade 为同一对象。"""
    from src.sim import episode_artifacts as legacy
    from src.sim.artifacts import serialization

    modules = _foundation_modules()
    for name, module_name in _MOVED_EXPORTS.items():
        module = modules[module_name]
        definition = getattr(module, name)
        assert getattr(serialization, name) is definition
        assert getattr(legacy, name) is definition
        assert definition.__module__ == module.__name__
        assert module.__name__ == f"src.sim.artifacts.{module_name}"

    for module in modules.values():
        assert module in legacy._ARTIFACT_MODULES

    from src.sim import artifacts as artifacts_package

    assert artifacts_package.config_from_dict is modules["config_codec"].config_from_dict
    assert artifacts_package.config_to_dict is modules["config_codec"].config_to_dict


def test_facade_patch_reaches_foundations_and_restores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """facade patch 到达基础模块真实消费者，撤销后恢复原值与真实摘要。"""
    from src.sim import episode_artifacts as legacy
    from src.sim.artifacts import encoding
    from src.sim.artifacts.types import EOL_NORMALIZED_ROLES

    role = EOL_NORMALIZED_ROLES[0]
    raw = b"alpha: 1\r\nbeta: 2\r\n"
    normalized = raw.replace(b"\r\n", b"\n")
    sample = tmp_path / "config.yaml"
    sample.write_bytes(raw)
    expected_digest = hashlib.sha256(normalized).hexdigest()
    assert legacy._role_file_digest(sample, role) == expected_digest

    seen_payloads: list[bytes] = []

    def _fake_sha256_bytes(data: bytes) -> str:
        """哨兵摘要：记录输入字节并返回固定标记。"""
        seen_payloads.append(data)
        return "sentinel-digest"

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(legacy, "_sha256_bytes", _fake_sha256_bytes)
        assert legacy._role_file_digest(sample, role) == "sentinel-digest"
        assert seen_payloads == [normalized]
    assert legacy._role_file_digest(sample, role) == expected_digest
    assert legacy._sha256_bytes is encoding._sha256_bytes

    # 第二个真实消费者：dependencies 的 _snapshot_relative_path 读取 _repo_root。
    source = ROOT / "configs" / "robots" / "rm65.yaml"
    assert source.is_file()
    expected_relative = Path("configs") / "robots" / "rm65.yaml"
    assert legacy._snapshot_relative_path(source) == expected_relative

    replacement_root = tmp_path / "replacement-root"
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(legacy, "_repo_root", lambda: replacement_root)
        assert legacy._snapshot_relative_path(source) == (
            Path("external") / source.name
        )
    assert legacy._snapshot_relative_path(source) == expected_relative
    assert legacy._repo_root().resolve() == ROOT.resolve()
