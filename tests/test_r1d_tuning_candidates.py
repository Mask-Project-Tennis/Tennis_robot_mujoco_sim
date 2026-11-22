"""候选生成纯入口的固定输出矩阵与依赖方向契约测试。

固定矩阵来自基点 ``I=2168e62dcedcea5c16f51df4c8280683dc645653`` 的旧实现
（候选生成原本内联在 ``scripts.exp.r1d_tuning_cases``）：对
``configs/experiments/r1d_v12_tuning.yaml`` 生成两模式各 48 组候选后，记录
每个候选 ``(candidate_id, sha256(canonical_json(to_dict())))`` 以及顺序敏感的
候选列表聚合哈希。测试只读配置、只在内存生成候选：不创建 MuJoCo 环境、不跑
campaign、不写 ``results/``。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp import r1d_tuning_candidates, r1d_tuning_cases
from scripts.exp.r1d_tuning_candidates import (
    CANDIDATE_GENERATOR_VERSION,
    CandidateGenerationError,
    generate_candidates,
)
from scripts.exp.r1d_tuning_schema import (
    CANDIDATE_SCHEMA_VERSION,
    MODES,
    CampaignConfig,
    CandidateSpec,
    canonical_json,
    compute_candidate_id,
    load_campaign,
    sha256_payload,
)

CONFIG_PATH = REPO_ROOT / "configs/experiments/r1d_v12_tuning.yaml"
CANDIDATES_MODULE_PATH = Path(r1d_tuning_candidates.__file__)
CASES_MODULE_PATH = Path(r1d_tuning_cases.__file__)

#: 固定基点的候选生成器版本。
_EXPECTED_GENERATOR_VERSION = "r1d_tuning_candidate_v1"

#: 第 0 组基线与随机候选的固定 notes 文案（行为契约的一部分）。
_BASELINE_NOTES = "第 0 组：原 T7 控制参数"
_RANDOM_NOTES = "由 default_rng(20261120) 独立均匀抽取"

#: 候选 payload 的固定键集合（两模式一致）。
_EXPECTED_PAYLOAD_KEYS = frozenset(
    {
        "candidate_id",
        "control_identity",
        "follow_enabled",
        "generator_version",
        "is_baseline",
        "mode",
        "notes",
        "ordinal",
        "overrides",
        "schema_version",
    }
)

#: 两模式 control_identity 的固定键集合（torque 含/不含随挥组两种形态）。
_EXPECTED_TORQUE_CONTROL_KEYS = frozenset(
    {
        "Q_du",
        "R",
        "no_follow_through",
        "normal_weight",
        "racket_speed",
        "target_speed",
    }
)
_EXPECTED_TORQUE_FOLLOW_CONTROL_KEYS = frozenset(
    {
        "Q_du",
        "R",
        "follow_kd",
        "follow_kp",
        "follow_through_length",
        "follow_through_steps",
        "follow_through_v_terminal",
        "follow_trigger",
        "no_follow_through",
        "normal_weight",
        "racket_speed",
        "target_speed",
    }
)
_EXPECTED_POSITION_CONTROL_KEYS = frozenset(
    {
        "Q_du",
        "R",
        "kd",
        "kp",
        "normal_weight",
        "racket_speed",
        "target_speed",
    }
)

#: 随机候选 overrides 允许出现的键集合（torque 有两类：含/不含随挥组）。
_EXPECTED_TORQUE_OVERRIDE_KEYS = frozenset(
    {
        "cost.Q_du",
        "cost.R",
        "mpc.follow_kd",
        "mpc.follow_kp",
        "mpc.follow_through_length",
        "mpc.follow_through_steps",
        "mpc.follow_through_v_terminal",
        "mpc.follow_trigger",
        "mpc.no_follow_through",
        "mpc.normal_weight",
        "mpc.racket_speed",
        "mpc.target_speed",
    }
)
_EXPECTED_TORQUE_BASE_OVERRIDE_KEYS = frozenset(
    {
        "cost.Q_du",
        "cost.R",
        "mpc.no_follow_through",
        "mpc.normal_weight",
        "mpc.racket_speed",
        "mpc.target_speed",
    }
)
_EXPECTED_POSITION_OVERRIDE_KEYS = frozenset(
    {
        "actuator.kd",
        "actuator.kp",
        "cost.Q_du",
        "cost.R",
        "mpc.normal_weight",
        "mpc.racket_speed",
        "mpc.target_speed",
    }
)

_EXPECTED_IDS: dict[str, tuple[str, ...]] = {
    "torque": (
        "torque-00a3d03eb5c9edf4",
        "torque-ea2e2749482022ef",
        "torque-be86afb9746af930",
        "torque-5e1b5a8794ab8573",
        "torque-0b896aa03b0f94a8",
        "torque-44155679d6ef1632",
        "torque-28d0ec34efe8238f",
        "torque-219ebfb0669a3a45",
        "torque-a20e468fb6be10c0",
        "torque-dc96f3937317eb0e",
        "torque-50b06405d78d7769",
        "torque-c60d3864f7a21878",
        "torque-19f8c3b66f255976",
        "torque-076753945a19e190",
        "torque-9e7d923f4816842b",
        "torque-93521ae3b9e41d36",
        "torque-aa0d77f7da181d56",
        "torque-ef7a94217867e364",
        "torque-8ec9d6ed88dc5539",
        "torque-372ac320312d00fd",
        "torque-07b28d37953bd4be",
        "torque-96adf979ad4c32d6",
        "torque-ddf3a932d1cfe3d2",
        "torque-a6d19bc18181e71e",
        "torque-41163a751da6ff34",
        "torque-13474b13dae3c20f",
        "torque-2103f87486d05f34",
        "torque-6ac025565e7fa526",
        "torque-22f52ffb88be812d",
        "torque-7ca6d1e4bbcf5122",
        "torque-94b1b8519db87beb",
        "torque-c94564ecefa282f2",
        "torque-f6d9a3afcd00fa3b",
        "torque-a8dcc59e204a7b12",
        "torque-d3d28989a9c46bd8",
        "torque-91e3bfcdc9ada23d",
        "torque-ff8d4e9bcdf8c0df",
        "torque-2d1a1117f7148d4f",
        "torque-40f596446e6570b9",
        "torque-3412e2d3186b24a2",
        "torque-25d931f27a1c232e",
        "torque-0614bdec4118b94d",
        "torque-fe45d001cb728629",
        "torque-f9e75017fd953f11",
        "torque-0bf7b9b657af2a97",
        "torque-3fff033a0d47a1eb",
        "torque-e36a07c988fdb0b1",
        "torque-c23074651554810f",
    ),
    "position": (
        "position-9a687629c45c650b",
        "position-1089509685676863",
        "position-05214810d8a41b2c",
        "position-beb372d5d2250d1e",
        "position-6445cd96a4d786ad",
        "position-c23fd345008e93c0",
        "position-b15541f930acc0be",
        "position-f60198f283b0b492",
        "position-b88bded41a227bc1",
        "position-9aa152010a0119c8",
        "position-3a56575c2d26124f",
        "position-81a2e508d571c419",
        "position-04c25c3a3de95859",
        "position-17570808c6ef30ca",
        "position-8810413b6181cfd2",
        "position-69fddd27abb17352",
        "position-6f18a1c793c4d2c8",
        "position-a838511c1ec92170",
        "position-a9312aad1cbeaada",
        "position-2dfd2e8626cbb1e5",
        "position-4800d2cc8d8e7fad",
        "position-751f3710e1146589",
        "position-466cde6a0c6a9484",
        "position-cd824be88621924e",
        "position-a6535fcc274fb378",
        "position-89ac2664a317850f",
        "position-c1f9229a8b9eda82",
        "position-cff63e1e4dfe6d13",
        "position-860ae565464306ec",
        "position-e76c36500931ed7a",
        "position-02663dd149cdb493",
        "position-c2453c10ac915959",
        "position-60f9a65ee0466068",
        "position-c1758d3dd59912c4",
        "position-22b0f4767ae663c0",
        "position-149c25d87cf6c27c",
        "position-5fb549d6adc9d0b8",
        "position-4a0aed8393802acc",
        "position-cf5485853c1fce3d",
        "position-7160dcfbeaaeb0c7",
        "position-81d86394052ecc55",
        "position-dc1751e0c1e37b6a",
        "position-4d429d66aea4d2c0",
        "position-4df8802313adf030",
        "position-9aef57cc0131d3f8",
        "position-35571c012db6c6f5",
        "position-eeb636222161097b",
        "position-fa8a28653eaad1c5",
    ),
}
_EXPECTED_HASHES: dict[str, tuple[str, ...]] = {
    "torque": (
        "298544dd95e9936d86fae6a9ae7820ed4664441bbcaa926777d43eb5dacbae73",
        "2ff929dfa0426320a7da88940dbd867f1d356a83b3e2c8abf45c6c67ae43ee18",
        "6d00e43b655a7f0e13c98b006fd53736971a3fdbe15eef272847478f04dc887a",
        "ad342abcefd1074d4a3e6053d74fa6b2a540b04fa6b2a6342565a00c1a8a6b38",
        "cf5bdec50df51f3381b4c3b4ea7599f42475d6b4c6c77951eaa6fb6ff1974916",
        "16b8172985c8dce2eca7c2fc73caf472e7e78acbeedeaaaa4c348c87b78df39a",
        "a0c595b93764f266a676b2a18ca474619ab08c94015badf41cea41e439aeac15",
        "1592fe4c6d94f0e8b79c2a51275135b1a476d635902fda1d1fe6bf7c4bc3e031",
        "f03778ee600fbd5ff76ac805a7fb7f492dddccfff4f6243d4158fa967e138c7c",
        "dbfc18a32d182e9817803ef88a52563c8b7f12cbc9ab04e8fe96b65ed642c1cb",
        "4c2a028cdecb685dd2ae92c62afda641caa7fa64f1803377849ac782111cc285",
        "e8b8492707e0ac313d0870594a5661e8c9d74699d336d7acba0ce42ab4d5ec21",
        "46fd689de3bbb62ae532a67a8bb46fdda3d59c9d23c1ad38cbf1dd2fa5dd2b22",
        "90c30713bb7cb233d9bff84206116fb73cff6b813adbccdbc3700871d804c96d",
        "161262c1b601e8800bfa0486d981e95430c7de41e98952569bbe95f31a109565",
        "dd4a31f734540c4981d50dcdbdad7925bef846ac9237826cb491047f24a28ba4",
        "f76ddc75a708ffa47acbaa6efdfb76fde851cd67f330a2cc17d5843d97d23fc7",
        "b5df3a142b28d79179955b09ef64454ef09e114b12f07fac2cd9675b52558303",
        "c5d7bd9cfdad17a6d4506fc526dfe9324337338c709d5f3cb7830bdfaaba325a",
        "c0d5dfbfb3f89b3192b844b8f85cbe6f655d075b5e3499daf1a0118f90fce745",
        "94cabd153b184cf5ac844fe824fa767dd37d0bbe62671c807f96a51995f5cf7a",
        "1399d1e4ab86c3959ab537d23413a192194b6020b2fca0e15e581d284d8564c0",
        "4f8de2eae4d27dfe7bf8435da70faf46ef836c57411236eba61b78b1438c2feb",
        "02d251919076a7d467402486b09891b7dd1566b8bdf51b724799595f5d7d5318",
        "db0a35fbde5723c9ba91eb9f7d3fd8fba48f1556b8aa767b54a1339c26ef033f",
        "ad26e687c08deecd3a7aa3db8fb5d62faf13c770bb8f5cc3c767dac49f2ab326",
        "f9872c1f7b393911f8cefe4e33b828b872ba1262a42ba535a8a3c8a247cdf840",
        "a8fbacc62439cfe28c0109f371794b31c81bba6603e440c8bc39b2ed2c4d6a51",
        "dc8c430569f64e07ca9e82d7df5b06ddb99f84859e67faf75059657f1877ee68",
        "68e13beef8861963bb20248ac81dbad89bd6b0fbad60abb6f29124b2eb1fbb4e",
        "8714cd0c67bc9ae4acf1db5a3eeac8e30bb6976f4a83e9c5fac4321319d58a86",
        "56570fdf3104efcac190fb0181a22fa0baebb300b624ea23e6265976d4b124cb",
        "144a5b039b268c6a42e878a1ac50840be586c78eb1ce394ae4aa8d33c21b7418",
        "0019d187d5c0075c17677ec318962c9680f30187898a101d17227d1c88d96bc4",
        "929f044e1e7e0bdc7b68ffc9ddc7596b6fb575fd036f2703d67def6da9796aaa",
        "bf995a837cd78705000bc4e58eb260d6c8737d1a868c238474599c4e52feaa98",
        "6422fb839344230b567e4696cb8b1107965e2a160eb38aa773a2adc3442fd9e4",
        "994630f4e783a6f39b78401c4cf4a81d7f8752347d15f66e989181c5d2d01b10",
        "7d3aa6630f4c6fb9fb222bec6227a1da3cbab6983a9f56eb3b95b11a4d7a8afd",
        "3133930f91c701d86fd742163603cbc00fad824cf8b1ac94eed1b80d89f6e571",
        "a30a86f67285c4604a8f64589573c37a035c5a5ec21c58d35503091f96e5912c",
        "483a99a39b634feb2bb27591cd88d615c940a949d5f3139b88832c45278c5539",
        "cce56bc989e474d49c37bb169093d29ccd5b001e923e7731a8d15efbc588a092",
        "1791f841e3cf2ee01eb5411a6f164439917bf2ebbb2804b7d25a8a3f4d2d0399",
        "c53fb0c20476cef77ac25f3cee23276c756319a5effd89b2718abebe73fee45a",
        "c6d5839c6cd59f1abacf3bf53cb65853f5487b36d7cdac779f850d34dbf30c55",
        "f758eaa3ecbde1c685024d50ba7c8993af7c8ae46f449727854a5ea841867946",
        "1b9b7a1de721173a61918232c0cf4af67aade7b439ed39ab43840f868b46e7c1",
    ),
    "position": (
        "3cb1ea461ec39b5b9610b5684b2255497a11ebd9da541e4130943a51de2851d2",
        "d711b1a4458d601a12beba5ce92496c23df108f25be640431e4d70ff657a6ab7",
        "177377c7f9a223fd28603daa523c35f2d54ce22bd6141c098532cc2dd6476fb2",
        "f7fd2383379cf59e832c8029a1b550647290ba5af147f0ccce93d6d59f328475",
        "c09f88774c58245c40a898eee5aa317e11c8694d29cf47d9b9531962e911489f",
        "28829e4cbac598f5c1f740389c268f61a3870d539d7f43f728b97a0c30be06e9",
        "6c420a2a48393e3e13c6680ee747b410b0a6afa5e217f0b2b05a024b77a85983",
        "31a804699a8ea28b337d79475b61fe6e875d94744755139e8e561c39d745e717",
        "184d8ff40d40226a225aacdd1797f6d2e10c04d4f57fb0373554c6dd98f95434",
        "7479160ae25b230e3597dd9d3a705aa1c8449cc9163d70ebdc480760acd35b55",
        "d537bc872ab6cb0d6b9cf0738a861bec5b4e44c7bb10ae6195dd9aa8bffe6887",
        "ad696648b072252970ed6235f07f29eb76b9974150323c67326dc5c17a4050b9",
        "6a9fb9c8449a9be80eaffc8af491cdd8747818e71a32bb5d1859eda85fb3648e",
        "ffceab6e7a4fc6eb07d73af6e8b3cab91e7464517adc21e3f9ec4498bd4ade47",
        "dbc7b9528ca274c8b34c0998ad957fd96acd8a185c2d6a401e91241d901e8cce",
        "075d801d986ae87d6b43b26ec46b5ca3138e9d6af9038b164d2681287d05892a",
        "b14bdd1f380f826d80d9e040c220b7c79bb0aeb3635d69863942dc74174a5781",
        "d32fef3057764c4966f3af1a460d8fb42cdcc017874f7a6ef4fd96ceb85cf79a",
        "2ed0287f511f82f0fb76d50854e8b926df6d13a3f55e72c13a158205c591de55",
        "7463a552e48fecb774a4458f553731611c50bdd94efd59b51a21a8884dc0676d",
        "2d23dc5c2bb745d1b13cb6a44b004dd2b8f36a7689c9780b6311516af77ac6fe",
        "bc4d3a5e699b2ce0c838e6551989c16128622e7c3d342219d1f7a779fc4b14c8",
        "8392013adfaaaf06e0b68e42171b4c61e8740d980706b744fc777bff4f37afee",
        "e337f17c3fbf1b840d2c79f662d5384ae5c02d5a981f4383559201c58531b362",
        "8448036b0f232de56a2603bbba226b915fedf3d4df4a54ab1c2f8f925791252f",
        "f9a8652a83f3331e938f57bdf7cc74638b0a6b8496becd69b5cf954f61f88179",
        "7d2ca1503cbb79881a2b3b1688051246a7900042f439f1a93b2892cf8e16fdf2",
        "d0f39026cca58bbd99bce688594e3ade1179d9bd8a137443822684b3bef974ec",
        "b04e3aba23c661e3e84cab243d0a83fa3fcd21230a29a854551090cd795de1f2",
        "baf255943028727b17628c8e1fa802aa4cadbe57e60fe147dda7e0b53e92db41",
        "040b25a438ef210a5c8465fbdda791638d6c2851d89c4f06060232271c418d47",
        "3f32e605988aa7e614b295fe20f379d06c17b914f1c42eecfec16e1617fc6f2f",
        "9620f580f450edf2ead3a0ac5d13f4b5143c5fe6e0aca31b50a74f180121c2a2",
        "367370ed2b8010a6467867c242190d6ba62a30ab6ea1cd5c6cd76cb9a522a443",
        "4c22f004583c07b637c7e98de0cc0ec3e613271f37c24541e2811752329becf8",
        "311c81f34660aabdfa28e0ca4efd66923f0a54c05f0fe2467ef23cd950e904cb",
        "8137e635f04457591a8696ef84c7fe3d6587a6d207e2017092f539dab915f19e",
        "2bfee03ddedf215fe97f5df11ce47c2f6bd594bc04350606538813365645611a",
        "b3b1af42243aea54693615226a1925145ba0b7e9790e60fa467ba34cf061a232",
        "5b46b134e43c32211b65b0098675085a2fa59b378f7ab58a5fb2f480793267b1",
        "9ab09a1af597eca3ecc2dfd8c4a24018ebfc6860fbddb61d7fdef933d5abb0e7",
        "df36481972dce2c56bcb4ca8e0602041347246fc9576fd841cd03be6aea1700e",
        "5de3983b75c472de4aa1af9adda87fc074a1628e5b5ac5c2215a2de61062668a",
        "ba93b505fc9e407034f2dbcad4f43f20b98d267565415fff00064abe3851b472",
        "6b2f7dc8575b31030c9f8d9d69d7354a779ff051bd16ab9fe04b4f18d8608c89",
        "18f3129ca7d880db611fdea23fe4b2cd85da41bc3906b5b5d6eb00c53f73bdd6",
        "6f10645bfbf6f6a179efbc51da8225bf8070a0f72e01370d6f75f9ac1c814379",
        "100869d13e45fd11f30ef6e5afb59dde0f3d135803767b6f5afe4911c735d0be",
    ),
}
_EXPECTED_AGGREGATE: dict[str, str] = {
    "torque": (
        "b79bd08f5b160ffc65ccf0f6f8a596671c54cd1940691d1f537d8e7dff4f7016"
    ),
    "position": (
        "69d00978d3fd5d5ffa78ed1663b3457e468690f49aa94fd86a2056539a2040cc"
    ),
}


@pytest.fixture(scope="module")
def campaign() -> CampaignConfig:
    """加载冻结 campaign 配置（只读 YAML）。"""
    return load_campaign(CONFIG_PATH)


@pytest.fixture(scope="module")
def generated(campaign: CampaignConfig) -> dict[str, list[CandidateSpec]]:
    """生成两模式候选，整个模块只生成一次。"""
    return generate_candidates(campaign)


def _import_refs(tree: ast.Module) -> list[str]:
    """收集源码中全部 import 目标（含函数内 import，覆盖别名形式）。"""
    refs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            refs.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                refs.append(f"{node.module}.{alias.name}" if node.module else alias.name)
    return refs


def test_candidate_generator_version_is_frozen() -> None:
    """候选生成器版本号不得随模块拆分变化。"""
    assert CANDIDATE_GENERATOR_VERSION == _EXPECTED_GENERATOR_VERSION


def test_candidate_matrix_matches_frozen_baseline(
    generated: dict[str, list[CandidateSpec]],
) -> None:
    """两模式候选的顺序、ID、payload 哈希与基线逐项一致。"""
    assert set(generated) == set(MODES)
    for mode in MODES:
        candidates = generated[mode]
        expected_ids = _EXPECTED_IDS[mode]
        expected_hashes = _EXPECTED_HASHES[mode]
        assert [candidate.candidate_id for candidate in candidates] == list(
            expected_ids
        )
        assert [sha256_payload(candidate.to_dict()) for candidate in candidates] == list(
            expected_hashes
        )
        payloads = [candidate.to_dict() for candidate in candidates]
        assert sha256_payload(payloads) == _EXPECTED_AGGREGATE[mode]
        assert len(candidates) == len(expected_ids) == 48
        assert len({candidate.candidate_id for candidate in candidates}) == 48
        for ordinal, candidate in enumerate(candidates):
            payload = candidate.to_dict()
            assert set(payload) == _EXPECTED_PAYLOAD_KEYS
            assert payload["schema_version"] == CANDIDATE_SCHEMA_VERSION
            assert payload["generator_version"] == _EXPECTED_GENERATOR_VERSION
            assert payload["mode"] == mode
            assert payload["ordinal"] == ordinal
            assert payload["is_baseline"] is (ordinal == 0)
            assert candidate.candidate_id == compute_candidate_id(
                mode, candidate.control_identity
            )
            control_keys = set(candidate.control_identity)
            if mode == "position":
                assert control_keys == _EXPECTED_POSITION_CONTROL_KEYS
            else:
                has_follow = "mpc.follow_kp" in payload["overrides"]
                expected_keys = (
                    _EXPECTED_TORQUE_FOLLOW_CONTROL_KEYS
                    if has_follow
                    else _EXPECTED_TORQUE_CONTROL_KEYS
                )
                assert control_keys == expected_keys
            if ordinal == 0:
                assert payload["overrides"] == {}
                assert payload["notes"] == _BASELINE_NOTES
            else:
                assert payload["notes"] == _RANDOM_NOTES
                keys = set(payload["overrides"])
                if mode == "position":
                    assert keys == _EXPECTED_POSITION_OVERRIDE_KEYS
                else:
                    assert keys in (
                        _EXPECTED_TORQUE_OVERRIDE_KEYS,
                        _EXPECTED_TORQUE_BASE_OVERRIDE_KEYS,
                    )
        if mode == "position":
            assert all(
                candidate.follow_enabled is None for candidate in candidates
            )
        else:
            assert all(
                isinstance(candidate.follow_enabled, bool) for candidate in candidates
            )


def test_candidate_generation_is_deterministic(campaign: CampaignConfig) -> None:
    """同一 campaign 连续生成两次，候选内容逐字节一致。"""
    first = generate_candidates(campaign)
    second = generate_candidates(campaign)
    for mode in MODES:
        assert canonical_json([c.to_dict() for c in first[mode]]) == canonical_json(
            [c.to_dict() for c in second[mode]]
        )


def test_cases_reexports_the_same_objects() -> None:
    """兼容 facade 必须是同一对象，不得复制第二份实现。"""
    assert r1d_tuning_cases.generate_candidates is r1d_tuning_candidates.generate_candidates
    assert (
        r1d_tuning_cases.CandidateGenerationError
        is r1d_tuning_candidates.CandidateGenerationError
    )
    assert (
        r1d_tuning_cases.CANDIDATE_GENERATOR_VERSION
        is r1d_tuning_candidates.CANDIDATE_GENERATOR_VERSION
    )
    assert r1d_tuning_cases._json_value is r1d_tuning_candidates._json_value
    assert (
        r1d_tuning_cases.resolve_mode_config
        is r1d_tuning_candidates.resolve_mode_config
    )
    assert (
        r1d_tuning_cases._validate_resolved_candidate
        is r1d_tuning_candidates._validate_resolved_candidate
    )
    assert CandidateGenerationError.__module__ == "scripts.exp.r1d_tuning_candidates"


def test_candidates_module_does_not_import_cases_or_gates() -> None:
    """候选模块（含函数内延迟导入）不得引用 cases/gates，也不得用相对导入。"""
    tree = ast.parse(CANDIDATES_MODULE_PATH.read_text(encoding="utf-8"))
    assert all(
        node.level == 0
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    )
    refs = _import_refs(tree)
    forbidden = ("r1d_tuning_cases", "r1d_tuning_gates", "importlib")
    assert [ref for ref in refs if any(token in ref for token in forbidden)] == []


def test_candidates_module_has_no_dynamic_import() -> None:
    """动态导入无法静态校验依赖方向，模块中不得出现。"""
    tree = ast.parse(CANDIDATES_MODULE_PATH.read_text(encoding="utf-8"))
    forbidden_names = {"__import__", "exec", "eval", "compile"}
    dynamic: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in forbidden_names:
                dynamic.append(func.id)
            elif isinstance(func, ast.Attribute) and func.attr in {
                "import_module",
                "load_module",
            }:
                dynamic.append(func.attr)
    assert dynamic == []


def test_candidates_module_import_has_no_side_effect() -> None:
    """模块顶层只允许导入/常量/函数/类定义与 docstring，导入期不得执行 I/O。"""
    tree = ast.parse(CANDIDATES_MODULE_PATH.read_text(encoding="utf-8"))
    allowed = (
        ast.Import,
        ast.ImportFrom,
        ast.Assign,
        ast.AnnAssign,
        ast.FunctionDef,
        ast.ClassDef,
        ast.Expr,
    )
    for node in tree.body:
        assert isinstance(node, allowed), type(node).__name__
        if isinstance(node, ast.Expr):
            assert isinstance(node.value, ast.Constant)
            assert isinstance(node.value.value, str)


def test_cases_has_no_second_candidate_implementation() -> None:
    """cases 只重导出候选模块符号，不得保留候选生成/抽取的实现副本。"""
    tree = ast.parse(CASES_MODULE_PATH.read_text(encoding="utf-8"))
    top_names = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    moved = {
        "generate_candidates",
        "CandidateGenerationError",
        "_control_identity",
        "_draw_torque",
        "_draw_position",
        "_validate_override_keys",
        "_validate_resolved_candidate",
        "_json_value",
        "resolve_mode_config",
    }
    assert top_names & moved == set()
    imports = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module == "scripts.exp.r1d_tuning_candidates"
    ]
    assert imports
    imported = {alias.name for node in imports for alias in node.names}
    assert {
        "CANDIDATE_GENERATOR_VERSION",
        "CandidateGenerationError",
        "generate_candidates",
        "_json_value",
        "_validate_resolved_candidate",
        "resolve_mode_config",
    } <= imported
