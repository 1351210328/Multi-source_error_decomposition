"""V12 静态冻结机器人资产目录、质量拓扑聚合、额定负载解析、零断层构型采样与同空间精准 512 切分器。

所有静态资产严格从 `code/configs/assets/` 读取，彻底不依赖任何历史版本目录：
- `split_manifest_assets.json`：79 个冻结运动学代表机型清单（SHA-256 字节锁定）；
- `usd_snapshot.json.gz`：OpenUSD 运动链与惯性快照（SHA-256 字节锁定）；
- `stage_mass.jsonl`：连杆刚体质量单位与质心补充记录。
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .kinematics import chain_frames, pose, skew
from .types import BUDGETS_V12, SUPPORT_CONFIGS_EXACT, visible

CODE_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = CODE_ROOT / "configs" / "assets"
DEFAULT_MANIFEST_V12_PATH = CODE_ROOT / "configs" / "split_manifest.v12.json"

FROZEN_ASSET_SPLIT_SHA256 = "50cddb8cc235ad47c026f0ea74da97e26bdeb9dca92a47dbd5828a64690d3821"
FROZEN_USD_SNAPSHOT_SHA256 = "0a5d9525756b3cbcb4d9cb32c141989828b6241904eebad70fdb6459d47d3fb1"

MODES: tuple[str, ...] = ("finite",) * 6
TOOL_FIXTURE_KG: float = 0.25
TOOL_FIXTURE_COM_M = np.array([0.01, -0.01, 0.035], dtype=float)

TOLERANCES = {
    "position_mm": 2.0,
    "angle_rad": float(np.deg2rad(0.5)),
    "pair_joint_l2": 0.25,
    "near_linf": 0.02,
    "boundary_distance_fraction": 0.025,
    "limit_guard_fraction": 0.05,
    "high_torque_quantile": 0.8,
}

# 公开厂家额定负载补充参考表（用于 USD 快照未内置 historical_reference_payload_kg 的机型）
_FANUC = "https://www.fanuc.co.jp/en/product/"
_SPEC = "exact model column; Max. payload at wrist"
_PAYLOAD_REFERENCES = [
    ("https://addverb.ai/collaborative-robot-syncro", "Technical Specifications / GENERAL / PAYLOAD",
     {"Syncro 5": 5.0, "Syncro 10": 10.0}),
    ("https://www.fanucamerica.com/products/robot/crx-10ia-l-paint", "CRX-10iA/L Paint payload",
     {"CRX-10iA/L Paint": 10.0}),
    ("https://www.fanucamerica.com/docs/default-source/default-document-library/2024-robot-product-overview-brochure-poster.pdf",
     "Overview poster, ER-4iA row, max payload kg", {"ER-4iA": 4.0}),
    ("https://www.fanucamerica.com/products/robot/lr-mate-200id-7c", "General Specifications / Max Payload",
     {"LR Mate 200iD/7C": 7.0}),
    ("https://www.fanucamerica.com/products/robot/lr-mate-200id-7lc", "General Specifications / Max Payload",
     {"LR Mate 200iD/7LC": 7.0}),
    (_FANUC + "robot/model/f_r_mini.html", "LR Mate models and M-10 models; " + _SPEC,
     {"LR Mate/10-11A": 10.0, "LR Mate/10-11A Food/Clean": 10.0, "LR Mate/25-19A": 25.0,
      "LR Mate/25-19A Food/Clean": 25.0, "LR Mate/35-14A": 35.0, "M-10/10-16D": 10.0, "M-10/16-11D": 16.0}),
    (_FANUC + "robot/f_r_large.html", "M-950 and M-1000 tables; " + _SPEC,
     {"M-950/500F-28A": 500.0, "M-1000/1000F-33A": 1000.0, "M-1000/550F-46A": 550.0}),
    (_FANUC + "catalog/pdf/robot/RM-710iC%28E%29-12.pdf", "M-710iC brochure",
     {"M-710iC/12L": 12.0, "M-710iC/20M": 20.0, "M-710iC/45M": 45.0, "M-710iC/50S": 50.0}),
    (_FANUC + "catalog/pdf/robot/Roboti%28E%29-44.pdf", "Robot i series specification tables; " + _SPEC,
     {"R-2000iC/125L": 125.0, "R-2000iC/165R": 165.0, "R-2000iC/190S": 190.0, "R-2000iC/210WE": 210.0,
      "R-2000iC/270F": 270.0, "R-2000iC/270R": 270.0, "R-2000iD/100FH": 100.0, "M-710iD/70": 70.0,
      "R-2000iC/100P": 100.0}),
    ("https://www.fanuc.eu/eu-en/product/robot/m-710ic50e", "M-710iC/50E / Robot Payload",
     {"M-710iC/50E": 50.0}),
    ("https://www.ufactory.cc/products/ufactory-lite-6", "Specifications / Payload",
     {"Lite 6": 0.6}),
    ("https://www.ufactory.cc/products/ufactory-850", "850 model Payload",
     {"UFACTORY 850": 5.0}),
    ("https://www.universal-robots.com/manuals/EN/HTML/SW5_20/Content/prod-usr-man/complianceUR3e/H_g5_sections/appendix_g5/tech_spec_data.htm",
     "UR3e Maximum payload", {"UR3e": 3.0}),
    ("https://s3-eu-west-1.amazonaws.com/ur-support-site/105310/99241_UR3_User_Manual_en_Global.pdf",
     "UR3 Maximum payload", {"UR3": 3.0}),
    ("https://www.yaskawa.eu.com/Global%20Assets/Downloads/Brochures_Catalogues/Robotics/MOTOMAN_Robots/nex-series/Yas_2S_NEX4_E_Floor.pdf",
     "NEX4 Max payload", {"NEX4": 4.0}),
    ("https://resources.mecademic.com/en/doc/MC-UM-MECA500/latest/manual/technical-specifications.html",
     "Meca500 R4 Rated payload", {"Meca500 R4": 0.5}),
    ("https://docs.xarm.ufactory.cc/8.technical_specifications.html",
     "xArm 6 Max Payload", {"xArm 6": 5.0}),
]


def _usd_frame(record, unit: float) -> np.ndarray:
    t, quat = record
    return pose(np.array(t) * unit, Rotation.from_quat(quat, scalar_first=True).as_matrix())


def read_snapshot(path: Path) -> dict:
    """读取 gzip 压缩的冻结 OpenUSD 审计快照。"""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def compile_chain(model: dict) -> dict:
    """由 OpenUSD 刚体固定连接图编译六轴串联机械臂名义运动学链。"""
    record = model["usd"]
    unit = record["meters_per_unit"]
    fixed = defaultdict(list)
    mount_points = {}
    for joint in record["fixed"]:
        a, b = joint["body0"], joint["body1"]
        f0, f1 = (_usd_frame(joint[key], unit) for key in ("frame0", "frame1"))
        ab = f0 @ np.linalg.inv(f1)
        fixed[a].append((b, ab))
        fixed[b].append((a, np.linalg.inv(ab)))
        mount_points[joint["name"]] = f0

    def rigid_transform(start: str, end: str) -> np.ndarray:
        pending = deque([(start, np.eye(4))])
        seen = {start}
        while pending:
            current, t = pending.popleft()
            if current == end:
                return t
            for neighbor, relative in fixed[current]:
                if neighbor not in seen:
                    pending.append((neighbor, t @ relative))
                    seen.add(neighbor)
        raise ValueError(f"Missing fixed path {start!r} to {end!r}")

    before, after, axes = [], [], []
    previous = record["base"]
    for joint in record["axes"]:
        before.append(rigid_transform(previous, joint["body0"]) @ _usd_frame(joint["frame0"], unit))
        after.append(np.linalg.inv(_usd_frame(joint["frame1"], unit)))
        axes.append(np.eye(3)["XYZ".index(joint["axis"])])
        previous = joint["body1"]
    tip = record["tip"]
    refs = record["flange_refs"]
    registered = record["registered"]
    if registered:
        chosen = registered["asset_definition"].removeprefix("parent_joint_frame:")
    else:
        chosen = tip + "/flange" if tip + "/flange" in refs else tip
        if model["brand"] == "Kinova":
            chosen = next(x for x in mount_points if x.endswith("_joint_end_effector"))
    if chosen in refs:
        flange = np.array(refs[chosen], dtype=float)
        flange[:3, 3] *= unit
    elif chosen in mount_points:
        flange = mount_points[chosen]
    elif chosen == tip:
        flange = np.eye(4)
    else:
        raise ValueError(f"Unresolved flange {model['path']}")
    bodies, directions, origins = chain_frames(np.zeros(6), before, axes, after)
    return dict(
        before=np.array(before),
        after=np.array(after),
        axes=np.array(axes),
        flange=flange,
        zero_flange=bodies[-1] @ flange,
        flange_source=chosen,
        provisional_flange=chosen == tip,
        directions=directions,
        origins=origins,
        axis_points=origins - np.sum(directions * origins, axis=-1, keepdims=True) * directions,
    )


def _frozen_asset_manifest(data: bytes) -> dict:
    if sha256(data).hexdigest() != FROZEN_ASSET_SPLIT_SHA256:
        raise ValueError("Frozen asset split manifest SHA-256 mismatch")
    manifest = json.loads(data)
    if len(manifest["models"]) != 79 or len({m["structure"] for m in manifest["models"]}) != 71:
        raise ValueError("Unexpected representative counts")
    return manifest


def load_frozen_models(assets_dir: Path = ASSETS_DIR) -> list[tuple[dict, dict]]:
    """读取 79 个冻结代表机型清单与对应的 OpenUSD 资产记录。"""
    assets_dir = Path(assets_dir)
    split_path = assets_dir / "split_manifest_assets.json"
    snap_path = assets_dir / "usd_snapshot.json.gz"
    manifest = _frozen_asset_manifest(split_path.read_bytes())
    models_by_path = {m["path"]: m for m in read_snapshot(snap_path)["models"]}
    entries = []
    for group in manifest["models"]:
        model = models_by_path[group["path"]]
        if model["audit"]["closed"] or model["label"] != group["model"]:
            raise ValueError("Representative does not match its frozen definition")
        entries.append((group, model))
    return entries


@lru_cache(maxsize=4)
def _frozen_identities(assets_dir_str: str) -> dict:
    assets_dir = Path(assets_dir_str)
    snap_path = assets_dir / "usd_snapshot.json.gz"
    if sha256(snap_path.read_bytes()).hexdigest() != FROZEN_USD_SNAPSHOT_SHA256:
        raise ValueError("Frozen USD snapshot SHA-256 mismatch")
    return {
        g["path"]: (g["signature"], m["audit"]["sha"], m["label"], m.get("historical_reference_payload_kg"))
        for g, m in load_frozen_models(assets_dir)
    }


def candidate_rating(model: dict, group: dict, stage: dict, *, historical_only: bool = False, assets_dir: Path = ASSETS_DIR) -> float:
    """解析冻结代表机型的额定负载标称值（kg）。"""
    path = group["path"]
    expected = _frozen_identities(str(Path(assets_dir).resolve())).get(path)
    actual = (group["signature"], model["asset_sha256"], model["label"], model["historical_reference_payload_kg"])
    if (
        expected != actual
        or path != model["path"]
        or path != stage["path"]
        or model["asset_sha256"] != stage["source_sha256"]
        or model["audit"]["sha"] != stage["source_sha256"]
    ):
        raise ValueError("Rating requires pinned representative path, digest and FK signature")
    rating = expected[3]
    if rating is None:
        if historical_only:
            raise ValueError("Missing historical payload reference")
        hits = [values[model["label"]] for _, _, values in _PAYLOAD_REFERENCES if model["label"] in values]
        if len(hits) != 1:
            raise ValueError("Missing or ambiguous model-specific manufacturer payload")
        rating = hits[0]
    if not np.isfinite(float(rating)) or float(rating) <= 0:
        raise ValueError("Invalid rated payload")
    return float(rating)


# ---------------------------------------------------------------------------
# 连杆刚体质量拓扑聚合
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MovingMass:
    path: str
    owner: int
    mass_kg: float
    com_owner_m: np.ndarray


def _valid_properties(mass, com) -> bool:
    return (
        isinstance(mass, (int, float))
        and not isinstance(mass, bool)
        and np.isfinite(mass)
        and mass > 0
        and isinstance(com, (list, tuple))
        and len(com) == 3
        and np.asarray(com).dtype.kind in "iuf"
        and np.isfinite(com).all()
    )


def inspect_mass(model: dict, supplemental: dict | None = None) -> tuple[list[dict], list[MovingMass]]:
    """审核并聚合各运动刚体分组的国际单位制质量与质心。"""
    usd = model["usd"]
    unit = usd["meters_per_unit"]
    kg = None if supplemental is None else supplemental["kilograms_per_unit"]
    if not np.isfinite(unit) or unit <= 0 or (kg is not None and (not np.isfinite(kg) or kg <= 0)):
        raise ValueError("Invalid stage units")
    extra = {} if supplemental is None else supplemental["bodies"]
    if supplemental is not None:
        if supplemental.get("source_sha256", model.get("asset_sha256")) != model.get("asset_sha256"):
            raise ValueError("Stage evidence is bound to a different USD asset")
        if supplemental.get("meters_per_unit", unit) != unit:
            raise ValueError("Stage units differ from the baseline transform chain")
    authored = {p["path"]: p for p in model["body_properties"]}
    if len(authored) != len(model["body_properties"]):
        raise ValueError("Duplicate RigidBodyAPI path")
    if supplemental is not None and set(authored) != set(extra):
        raise ValueError("Composed RigidBodyAPI inventory differs from snapshot")
    graph = defaultdict(list)
    for j in usd["fixed"]:
        a, b = j["body0"], j["body1"]
        tf = _usd_frame(j["frame0"], unit) @ np.linalg.inv(_usd_frame(j["frame1"], unit))
        graph[a].append((b, tf))
        graph[b].append((a, np.linalg.inv(tf)))
    owners: dict[str, tuple[int, np.ndarray]] = {}
    anchors = [usd["base"]] + [a["body1"] for a in usd["axes"]]
    for owner, anchor in enumerate(anchors, -1):
        queue = deque([(anchor, np.eye(4))])
        while queue:
            path, tf = queue.popleft()
            if path in owners:
                i, prior = owners[path]
                if owner != i or not np.allclose(tf, prior, rtol=0, atol=1e-7):
                    raise ValueError(f"Inconsistent or ambiguous fixed transform for {path}")
                continue
            owners[path] = (owner, tf)
            queue.extend((p, tf @ edge) for p, edge in graph[path] if p not in owners or p != anchor)
    rows, terms = [], []
    for path, body in authored.items():
        meta = extra.get(path, {})
        owner, tf = owners.get(path, (None, None))
        mass, center = body["Mass"], body["CenterOfMass"]
        row = dict(path=path, owner=owner, mass_kg=None, com_owner_m=None)
        if meta.get("rigid_enabled") is False:
            decision = "excluded_disabled"
        elif owner == -1:
            decision = "excluded_static_base"
        elif owner is None:
            decision = "blocked_attachment_state"
        elif meta.get("kinematic") is True:
            decision = "blocked_kinematic_motion"
        elif meta.get("scale") is not None and not np.allclose(meta["scale"], 1.0, rtol=0, atol=1e-6):
            decision = "blocked_scaled_rigid_frame"
        elif not _valid_properties(mass, center):
            decision = "blocked_mass_or_com"
        else:
            center_owner = tf[:3, :3] @ (np.asarray(center) * unit) + tf[:3, 3]
            mass_kg = mass * (kg if kg is not None else 1.0)
            terms.append(MovingMass(path, owner, mass_kg, center_owner))
            row.update(mass_kg=mass_kg, com_owner_m=center_owner.tolist())
            decision = "included_authored" if kg is not None else "included_kg_fixture_assumption"
        row["decision"] = decision
        rows.append(row)
    return rows, terms


def aggregate_mass(terms: list[MovingMass]) -> tuple[np.ndarray, np.ndarray]:
    """将各刚体项按 6 个运动连杆归组聚合，返回质量 (6,) 与一阶矩质心 (6, 3)。"""
    mass = np.zeros(6)
    first = np.zeros((6, 3))
    seen = set()
    for term in terms:
        if (
            term.path in seen
            or not 0 <= term.owner < 6
            or not np.isfinite(term.mass_kg)
            or term.mass_kg <= 0
            or np.shape(term.com_owner_m) != (3,)
            or not np.isfinite(term.com_owner_m).all()
        ):
            raise ValueError("Duplicate or invalid moving mass")
        seen.add(term.path)
        mass[term.owner] += term.mass_kg
        first[term.owner] += term.mass_kg * term.com_owner_m
    return mass, np.divide(first, mass[:, None], out=np.zeros_like(first), where=mass[:, None] > 0)


def require_complete_mass(rows: list[dict], terms: list[MovingMass]) -> tuple[np.ndarray, np.ndarray]:
    """验证 6 个运动连杆的质量与质心完整无缺失并返回聚合结果。"""
    issues = [
        r["path"]
        for r in rows
        if r["decision"] not in {"included_authored", "excluded_disabled", "excluded_static_base"}
    ]
    if issues:
        raise ValueError(f"Unresolved motion mass or stage evidence: {issues}")
    if {t.owner for t in terms} != set(range(6)):
        raise ValueError("Effective mass is missing for one or more motion groups")
    return aggregate_mass(terms)


def flange_point(path: str, mass: float, com_flange: np.ndarray, owner_to_flange: np.ndarray) -> MovingMass:
    """将安装在末端法兰上的固定工装表示为第 6 连杆坐标系下的刚体质量项。"""
    com = owner_to_flange[:3, :3] @ com_flange + owner_to_flange[:3, 3]
    return MovingMass(path, 5, mass, com)


def nominal_assets(manifest: dict, assets_dir: Path = ASSETS_DIR) -> dict[str, dict]:
    """按冻结清单解析全部机型的公开名义运动学链、限位、连杆质量与额定负载字典。"""
    assets_dir = Path(assets_dir)
    by_signature = {group["signature"]: (group, asset) for group, asset in load_frozen_models(assets_dir)}
    with (assets_dir / "stage_mass.jsonl").open(encoding="utf-8") as stream:
        stage = {item["path"]: item for item in map(json.loads, stream)}
    result = {}
    for row in manifest["models"]:
        signature = row["signature"]
        group, asset = by_signature[signature]
        if group["path"] != row["path"] or asset["label"] != row["model"]:
            raise ValueError("Frozen representative does not match nominal asset")
        chain = compile_chain(asset)
        links, terms = inspect_mass(asset, stage[group["path"]])
        require_complete_mass(links, terms)
        tool = flange_point("v12-production-tool", TOOL_FIXTURE_KG, TOOL_FIXTURE_COM_M, chain["flange"])
        mass, com = aggregate_mass([*terms, tool])
        result[signature] = {
            "nominal_chain": {
                "mask": True,
                "value": {
                    "joint_pre_m": chain["before"].tolist(),
                    "joint_post_m": chain["after"].tolist(),
                    "joint_axis_local": chain["axes"].tolist(),
                    "link6_to_flange_m": chain["flange"].tolist(),
                },
            },
            "joint_limits_rad": visible(np.deg2rad(np.asarray(asset["audit"]["limits"], dtype=float))),
            "link_mass_kg": visible(mass),
            "link_com_body_m": visible(com),
            "payload_rating_kg": visible(candidate_rating(asset, group, stage[group["path"]], assets_dir=assets_dir)),
        }
    return result


# ---------------------------------------------------------------------------
# 构型分组、支撑/查询两折切分与四分层构型采样
# ---------------------------------------------------------------------------
def axis_delta(a, b, modes) -> np.ndarray:
    """按关节拓扑模式（finite / periodic / multi_turn）计算关节角差值。"""
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if len(modes) != delta.shape[-1] or any(m not in ("periodic", "finite", "multi_turn") for m in modes):
        raise ValueError("Unverified joint axis modes")
    for i, mode in enumerate(modes):
        if mode == "periodic":
            delta[..., i] = (delta[..., i] + np.pi) % (2.0 * np.pi) - np.pi
    return delta


def configuration_groups(q, modes, scales, inverse_pairs, *, equality=1e-8, near_cutoff=0.02):
    """基于归一化关节距离将近邻构型与逆解分支对聚类为防泄漏分组。"""
    q = np.asarray(q, dtype=float)
    scales = np.asarray(scales, dtype=float)
    if q.ndim != 2 or q.shape[1] != 6 or len(modes) != 6 or scales.shape != (6,) or np.any(scales <= 0):
        raise ValueError("Invalid axes or configured joint scales")
    if not 0 <= equality < near_cutoff or not np.isfinite(q).all() or not np.isfinite(scales).all():
        raise ValueError("Invalid grouping coordinates or thresholds")
    distance = np.max(np.abs(axis_delta(q[:, None], q[None, :], modes)) / scales, axis=-1)
    close = {frozenset((int(a), int(b))) for a, b in np.argwhere(np.triu(distance <= near_cutoff, 1))}
    equivalent = {frozenset((int(a), int(b))) for a, b in np.argwhere(np.triu(distance <= equality, 1))}

    def components(edges):
        parents = list(range(len(q)))

        def root(x):
            while x != parents[x]:
                parents[x] = parents[parents[x]]
                x = parents[x]
            return x

        for edge in edges:
            a, b = sorted(edge)
            roots = sorted((root(a), root(b)))
            parents[roots[1]] = roots[0]
        return {i: root(i) for i in range(len(q))}

    if any(len(e) != 2 or min(e) < 0 or max(e) >= len(q) for e in inverse_pairs):
        raise ValueError("Invalid pre-registered pair identities")
    equivalent_ids = components(equivalent)
    if any(len({equivalent_ids[i] for i in e}) != 2 or e in close for e in inverse_pairs):
        raise ValueError("An inverse pair needs two non-neighbor configuration branches")
    groups = defaultdict(list)
    for i, g in components(close | inverse_pairs).items():
        groups[g].append(i)
    return dict(groups), equivalent_ids, close


def split_groups(groups, eligible, seed, maximum_budget=BUDGETS_V12[-1]):
    """将构型分组均衡划分为满足最大支撑预算约束的两折。"""
    configs = [q for members in groups.values() for q in members]
    if len(configs) != len(set(configs)) or set(eligible) - set(configs):
        raise ValueError("Configuration-to-group mapping is not a partition")
    if any(len(rows) != len(set(rows)) for rows in eligible.values()):
        raise ValueError("Repeated eligible support record")
    group_order = sorted(groups)
    random.Random(seed).shuffle(group_order)
    weights = {g: sum(len(eligible.get(q, ())) for q in groups[g]) for g in group_order}
    total = sum(weights.values())
    paths = {0: ()}
    for g in group_order:
        for n, subset in list(paths.items()):
            paths.setdefault(n + weights[g], subset + (g,))
    admissible = [n for n in paths if maximum_budget <= n <= total - maximum_budget]
    if not admissible:
        raise ValueError("The two grouped support pools do not have sufficient eligible rows")
    left = set(paths[min(admissible, key=lambda n: (abs(2 * n - total), n))])
    return left, set(group_order) - left


def nested_order(groups, rows, seed):
    """按构型组轮转、负载分散与重复到达次序构造嵌套支撑集排列。"""
    rng = random.Random(seed)
    group_order = sorted(groups)
    rng.shuffle(group_order)
    queues = []
    by_condition = defaultdict(lambda: defaultdict(list))
    for q, load, repeat in rows:
        by_condition[q][load].append(repeat)
    if len(rows) != len(set(rows)):
        raise ValueError("Repeated record ID")
    poses = [q for group in groups.values() for q in group]
    if set(by_condition) - set(poses) or len(poses) != len(set(poses)):
        raise ValueError("Configuration-to-group mapping is not a partition")
    for group in group_order:
        ids = sorted(q for q in groups[group] if q in by_condition)
        rng.shuffle(ids)
        queues.append(deque(ids))
    order = []
    while any(queues):
        for queue in queues:
            if queue:
                order.append(queue.popleft())
    loads = {}
    load_seen = defaultdict(int)
    for q in order:
        loads[q] = sorted(by_condition[q])
        rng.shuffle(loads[q])
        loads[q].sort(key=load_seen.__getitem__)
        if loads[q]:
            load_seen[loads[q][0]] += 1
        for load in loads[q]:
            by_condition[q][load].sort()
            rng.shuffle(by_condition[q][load])
    return [
        (q, load, sequence[repeat])
        for repeat in range(max((len(reps) for q in order for reps in by_condition[q].values()), default=0))
        for idx in range(max(map(len, loads.values()), default=0))
        for q in order if idx < len(loads[q])
        for load in [loads[q][idx]]
        for sequence in [by_condition[q][load]]
        if repeat < len(sequence)
    ]


def select_special(kind, support_ids, query_ids, *, equivalence, near, inverse_pairs):
    """校验支撑/查询构型划分满足常规隔离、局部插值或逆解对专项约束。"""
    s, q = set(support_ids), set(query_ids)
    if not s or not q or s & q:
        raise ValueError("Empty task or identical configuration present on both sides")
    if {equivalence[x] for x in s} & {equivalence[x] for x in q}:
        raise ValueError("Equivalent configurations cross the task")
    cross = {frozenset((i, j)) for i in s for j in q}
    if kind == "inverse":
        if not all(any(frozenset((i, j)) in inverse_pairs for i in s) for j in q):
            raise ValueError("Each inverse query needs a preregistered inverse pair")
        if cross & near:
            raise ValueError("Near-neighbor exceptions only belong to local interpolation")
    elif kind == "local":
        if not all(any(frozenset((i, j)) in near for i in s) for j in q):
            raise ValueError("Each local query needs a distinct neighbor")
    elif kind == "regular":
        if cross & (near | inverse_pairs):
            raise ValueError("Near or preregistered pair crosses regular folds")
    else:
        raise ValueError("Unknown evaluation panel")
    return True


@dataclass
class Sample:
    q: np.ndarray
    labels: list
    groups: dict
    equivalent: dict
    near: set
    pairs: set
    local_parent: dict
    metrics: dict


def _fk_with_axes(chain: dict, q: np.ndarray):
    bodies, axes, origins = chain_frames(q, chain["before"], chain["axes"], chain["after"])
    target = bodies[..., -1, :, :] @ chain["flange"]
    return target, axes, origins


def _nominal_limits(bounds) -> tuple[np.ndarray, np.ndarray]:
    bounds = np.asarray(bounds, float)
    if bounds.shape != (6, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Six finite approved work windows are required")
    return bounds[:, 0], bounds[:, 1] - bounds[:, 0]


def _inverse_solution(chain: dict, lower: np.ndarray, upper: np.ndarray, target: np.ndarray, guess: np.ndarray):
    pos = target[:3, 3]
    rt = target[:3, :3].T
    cached = ()

    def residual(q):
        nonlocal cached
        t, a, o = _fk_with_axes(chain, q)
        rot = Rotation.from_matrix(t[:3, :3] @ rt).as_rotvec()
        z = skew(rot)
        norm = np.linalg.norm(rot)
        factor = 1.0 / 12.0 + norm**2 / 720.0 if norm < 1e-4 else (1.0 - norm / (2.0 * np.tan(norm / 2.0))) / norm**2
        inverse_left = np.eye(3) - 0.5 * z + factor * z @ z
        cached = (q.copy(), np.vstack([np.cross(a, t[:3, 3] - o).T, inverse_left @ a.T]))
        return np.r_[t[:3, 3] - pos, rot]

    def jac(q):
        if not cached or not np.array_equal(cached[0], q):
            residual(q)
        return cached[1]

    fit = least_squares(residual, guess, jac=jac, bounds=(lower, upper), max_nfev=75, ftol=1e-9, xtol=1e-9, gtol=1e-9)
    return fit.x, residual(fit.x)


def split_support_query_v12(
    q: np.ndarray,
    groups: dict[int, list[int]],
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    target_support: int = SUPPORT_CONFIGS_EXACT,
    seed: int = 721,
    max_center_shift: float = 0.08,
    std_ratio_range: tuple[float, float] = (0.85, 1.15),
    min_in_env_frac: float = 0.90,
) -> tuple[set[int], set[int], dict]:
    """在同一工作空间超盒内按 6 维空间分层随机交错切分精准 512 支撑池与零浪费查询集。

    严格杜绝“左半空间采样支持集、右半空间采样查询集”，通过 8 象限空间分层随机抽样与
    三项同分布硬指标（均值中心偏移、标准差比、查询落入支持包络率）自动筛选最优划分。
    """
    q = np.asarray(q, dtype=np.float64)
    n_total = len(q)
    if target_support >= n_total or target_support <= 0:
        raise ValueError(f"非法切分目标: target_support={target_support}, n_total={n_total}")

    sub_span = np.maximum(np.asarray(hi, dtype=np.float64) - np.asarray(lo, dtype=np.float64), 0.0)
    active_axes = [j for j in range(6) if sub_span[j] > 1e-3]
    if not active_axes:
        active_axes = list(range(6))
    # 选取跨度最大的前 3 根活动轴构造 2x2x2=8 个空间分层象限桶
    top_axes = sorted(active_axes, key=lambda j: -sub_span[j])[:3]
    medians = {j: float(np.median(q[:, j])) for j in top_axes}

    group_ids = sorted(groups.keys())
    group_sizes = {g: len(groups[g]) for g in group_ids}
    buckets: dict[int, list[int]] = defaultdict(list)
    for g in group_ids:
        centroid = np.mean(q[groups[g]], axis=0)
        code = 0
        for bit, ax in enumerate(top_axes):
            if centroid[ax] >= medians[ax]:
                code |= (1 << bit)
        buckets[code].append(g)

    def _eval_split(sup_g: set[int]) -> dict:
        s_idx = np.array([i for g in sup_g for i in groups[g]], dtype=int)
        q_idx = np.array([i for g in group_ids if g not in sup_g for i in groups[g]], dtype=int)
        qs = q[s_idx]
        qq = q[q_idx]
        shifts = []
        std_ratios = []
        for j in active_axes:
            sp = max(float(np.ptp(q[:, j])), 1e-3)
            shifts.append(abs(float(np.mean(qs[:, j]) - np.mean(qq[:, j]))) / sp)
            sd_s = max(float(np.std(qs[:, j])), 1e-6)
            sd_q = float(np.std(qq[:, j]))
            std_ratios.append(sd_q / sd_s)
        s_lo = np.min(qs, axis=0)
        s_hi = np.max(qs, axis=0)
        tol_vec = 0.01 * np.maximum(s_hi - s_lo, 1e-4)
        in_env = np.all((qq >= (s_lo - tol_vec)[None, :]) & (qq <= (s_hi + tol_vec)[None, :]), axis=1)
        env_frac = float(np.mean(in_env))
        max_shift = float(max(shifts)) if shifts else 0.0
        min_sr = float(min(std_ratios)) if std_ratios else 1.0
        max_sr = float(max(std_ratios)) if std_ratios else 1.0
        ok = (
            max_shift < max_center_shift
            and std_ratio_range[0] <= min_sr
            and max_sr <= std_ratio_range[1]
            and env_frac >= min_in_env_frac
        )
        pen = (
            max(0.0, max_shift - max_center_shift) * 10.0
            + max(0.0, std_ratio_range[0] - min_sr) * 5.0
            + max(0.0, max_sr - std_ratio_range[1]) * 5.0
            + max(0.0, min_in_env_frac - env_frac) * 5.0
            + max_shift
            + 0.2 * max(abs(1.0 - min_sr), abs(max_sr - 1.0))
        )
        return {
            "passed": bool(ok),
            "penalty": float(pen),
            "max_center_shift_frac": round(max_shift, 5),
            "std_ratio_min": round(min_sr, 5),
            "std_ratio_max": round(max_sr, 5),
            "query_in_envelope_frac": round(env_frac, 5),
        }

    rng = np.random.default_rng(seed)
    ratio = float(target_support) / float(n_total)
    best_split = None
    best_stats = None

    for _attempt in range(32):
        sup_g: set[int] = set()
        sup_n = 0
        rem_buckets: dict[int, list[int]] = {}
        for code, g_list in buckets.items():
            perm = list(g_list)
            rng.shuffle(perm)
            b_total = sum(group_sizes[g] for g in perm)
            b_target = int(round(b_total * ratio))
            b_cur = 0
            leftovers = []
            for g in perm:
                sz = group_sizes[g]
                if b_cur + sz <= b_target and sup_n + sz <= target_support:
                    sup_g.add(g)
                    b_cur += sz
                    sup_n += sz
                else:
                    leftovers.append(g)
            rem_buckets[code] = leftovers

        # 精确补齐至 target_support（优先用小原子组跨象限均衡补齐）
        if sup_n < target_support:
            pool_rem = [g for g_list in rem_buckets.values() for g in g_list]
            rng.shuffle(pool_rem)
            pool_rem.sort(key=lambda g: group_sizes[g])
            for g in pool_rem:
                sz = group_sizes[g]
                if sup_n + sz <= target_support:
                    sup_g.add(g)
                    sup_n += sz
                if sup_n == target_support:
                    break
        # 若因多点组卡差 1-2 点，用子集和微调单个组置换凑到精确 512
        if sup_n != target_support:
            need = target_support - sup_n
            qry_list = [g for g in group_ids if g not in sup_g]
            sup_list = list(sup_g)
            rng.shuffle(qry_list)
            rng.shuffle(sup_list)
            fixed = False
            for g_out in sup_list:
                for g_in in qry_list:
                    if group_sizes[g_in] - group_sizes[g_out] == need:
                        sup_g.remove(g_out)
                        sup_g.add(g_in)
                        sup_n = target_support
                        fixed = True
                        break
                if fixed:
                    break
        if sup_n != target_support:
            continue

        # 强制把极值边界点所属原子组优先留在支撑池（若其替换不破坏精确 512），可极大抬升包络覆盖率
        stats = _eval_split(sup_g)
        if not stats["passed"] and stats["query_in_envelope_frac"] < min_in_env_frac:
            # 将每根活动轴上处于极小/极大的单点组尽量置换进支撑池以包住查询集
            s_idx = [i for g in sup_g for i in groups[g]]
            q_idx = [i for g in group_ids if g not in sup_g for i in groups[g]]
            s_lo = np.min(q[s_idx], axis=0)
            s_hi = np.max(q[s_idx], axis=0)
            single_sup = [g for g in sup_g if group_sizes[g] == 1]
            # 找落在当前支撑池内部、可以安全换出的普通单点组
            inner_sup = [
                g for g in single_sup
                if all(s_lo[j] < q[groups[g][0], j] < s_hi[j] for j in active_axes)
            ]
            rng.shuffle(inner_sup)
            for j in active_axes:
                for ext_idx in (int(np.argmin(q[:, j])), int(np.argmax(q[:, j]))):
                    g_ext = next(g for g in group_ids if ext_idx in groups[g])
                    if g_ext not in sup_g and group_sizes[g_ext] == 1 and inner_sup:
                        g_drop = inner_sup.pop()
                        sup_g.remove(g_drop)
                        sup_g.add(g_ext)
            stats = _eval_split(sup_g)

        if best_stats is None or stats["penalty"] < best_stats["penalty"]:
            best_split = set(sup_g)
            best_stats = stats
        if stats["passed"]:
            break

    if best_split is None:
        raise RuntimeError(f"无法精确切分出 {target_support} 支撑构型（总组数={len(group_ids)}, 总点数={n_total}）")
    qry_g = set(group_ids) - best_split
    return best_split, qry_g, best_stats


def sample_configuration_grid_v12(
    chain,
    bounds,
    modes,
    seed,
    valid,
    torque_score,
    *,
    sampling_regime: str = "wide_workspace",
    regime_spec: dict | None = None,
    limit_guard_fraction: float = 0.05,
) -> Sample:
    """GER-v12 无断层连续跨度构型采样器（[0.12, 0.90] + 单轴锁死 + 精确 N_q 点联合低差异生成）。"""
    if regime_spec is None:
        defaults = {
            "ultra_narrow_cell": {"span_range": [0.12, 0.35], "single_axis_lock_prob": 0.30, "single_axis_lock_span_range": [0.00, 0.12], "num_configs": 640},
            "moderate_subspace": {"span_range": [0.35, 0.62], "single_axis_lock_prob": 0.0, "single_axis_lock_span_range": [0.0, 0.0], "num_configs": 768},
            "wide_workspace": {"span_range": [0.62, 0.90], "single_axis_lock_prob": 0.0, "single_axis_lock_span_range": [0.0, 0.0], "num_configs": 896},
        }
        if sampling_regime not in defaults:
            raise ValueError(f"非法 V12 采样体制 sampling_regime={sampling_regime!r}")
        regime_spec = defaults[sampling_regime]

    low, span = _nominal_limits(bounds)
    guard = float(limit_guard_fraction)
    full_lo = low + span * guard
    full_hi = low + span * (1.0 - guard)
    max_allowed_span = 1.0 - 2.0 * guard  # 严格 <= 0.90，绝不触碰 1.00 硬限位
    rng = np.random.default_rng(seed)

    f_lo, f_hi = float(regime_spec["span_range"][0]), min(float(regime_spec["span_range"][1]), max_allowed_span)
    span_frac = rng.uniform(f_lo, f_hi, size=6)
    locked_axis = -1
    lock_prob = float(regime_spec.get("single_axis_lock_prob", 0.0))
    if lock_prob > 0.0 and rng.random() < lock_prob:
        locked_axis = int(rng.integers(1, 6))  # 模拟中/腕部单轴近锁死（对标 KR300_SW1 J4=0°）
        l_lo, l_hi = regime_spec.get("single_axis_lock_span_range", [0.0, 0.12])
        span_frac[locked_axis] = float(rng.uniform(float(l_lo), float(l_hi)))

    max_start = np.maximum(1.0 - guard - span_frac, guard + 1e-6)
    start_frac = rng.uniform(guard, max_start)
    lo = low + span * start_frac
    hi = np.minimum(low + span * (start_frac + span_frac), full_hi)
    sub_span = hi - lo
    target_total = int(regime_spec["num_configs"])

    # 在唯一连续超盒 [lo, hi] 内一次性联合撒出 4,096 个低差异 Sobol 候选点
    sobol_pts = qmc.Sobol(6, scramble=True, seed=int(rng.integers(2**31))).random_base2(12)
    pool = lo + sub_span * sobol_pts
    good = pool[valid(pool)]

    xs: list[np.ndarray] = []
    labels: list[str] = []
    parents: dict[int, int] = {}
    pairs: set[frozenset[int]] = set()
    pair_checks = []
    rejects: Counter = Counter()
    rejects["global_pool_invalid"] = len(pool) - len(good)

    def item(q_cand: np.ndarray, label: str, *, already_valid: bool = False, min_full_dist: float = 0.022) -> bool:
        if xs and np.any(np.max(np.abs(axis_delta(np.asarray(xs), q_cand, modes)) / span, axis=1) < min_full_dist):
            rejects[label + "_too_close"] += 1
            return False
        if not already_valid and not valid(np.asarray(q_cand)[None])[0]:
            rejects[label + "_invalid"] += 1
            return False
        xs.append(q_cand.copy())
        labels.append(label)
        return True

    # 1) 全超盒主均匀覆盖点（保证绝大部分为独立单点原子组，距离 > 0.022，杜绝粘连）
    n_global_target = max(target_total - 84, 520)
    for q_c in good:
        if len(xs) >= n_global_target:
            break
        item(q_c, "global", already_valid=True, min_full_dist=0.024)

    # 2) 少量局部近邻点对（约 12 对 = 24 点，保留局部平滑测试结构而不破坏切分粒度）
    anchors = np.array(xs) if xs else np.zeros((0, 6))
    n_local_added = 0
    if len(anchors) > 0:
        for parent in rng.permutation(len(anchors))[:14]:
            if n_local_added >= 24:
                break
            accepted = 0
            for _ in range(28):
                move = rng.normal(size=6)
                move *= rng.uniform(0.004, 0.016) / max(float(np.max(np.abs(move))), 1e-9)
                q_c = anchors[parent] + move * span
                if np.any(q_c < lo) or np.any(q_c > hi):
                    continue
                if item(q_c, "local", already_valid=False, min_full_dist=1e-6):
                    parents[len(xs) - 1] = int(parent)
                    accepted += 1
                    n_local_added += 1
                    if accepted == 2 or n_local_added >= 24:
                        break

    # 3) 超盒边缘采样点（24 点，支撑包络稳固）
    n_boundary = 0
    for i in range(min(360, max(len(pool) - 300, 0))):
        if n_boundary >= 24:
            break
        q_c = pool[300 + i].copy()
        j = i % 6
        if sub_span[j] > 1e-4:
            offset = rng.uniform(0.002, TOLERANCES["boundary_distance_fraction"])
            q_c[j] = lo[j] + sub_span[j] * (offset if (i // 6) % 2 == 0 else 1.0 - offset)
        if item(q_c, "boundary", already_valid=False, min_full_dist=0.022):
            n_boundary += 1

    # 4) 高力矩采样点（24 点，强化重力弹性激励）
    score = torque_score(good) if len(good) else np.empty(0)
    threshold = float(np.quantile(score, TOLERANCES["high_torque_quantile"])) if len(score) else None
    highs = []
    if threshold is not None:
        for i in np.argsort(-score, kind="stable"):
            if score[i] < threshold or len(highs) >= 24:
                break
            if item(good[i], "high_torque", already_valid=True, min_full_dist=0.022):
                highs.append(float(score[i]))

    # 5) 逆解分支对（中等与宽空间最多尝试 6 对 = 12 点）
    max_ik_pairs = 6 if sampling_regime != "ultra_narrow_cell" else 2
    for first in good[1000:1160]:
        if len(pairs) >= max_ik_pairs or len(xs) + 2 > target_total:
            break
        if xs and np.any(np.max(np.abs(axis_delta(np.asarray(xs), first, modes)) / span, axis=1) < 0.022):
            continue
        target, *_ = _fk_with_axes(chain, first)
        for guess in rng.uniform(lo, hi, (6, 6)):
            other, error = _inverse_solution(chain, lo, hi, target, guess)
            rejects["ik_attempts"] += 1
            diff = np.linalg.norm(axis_delta(first, other, modes) / span)
            physical = np.linalg.norm(axis_delta(first, other, ("periodic",) * 6))
            dp = 1000.0 * np.linalg.norm(error[:3])
            dr = np.linalg.norm(error[3:])
            if diff < TOLERANCES["pair_joint_l2"] or physical < 0.05 or dp > TOLERANCES["position_mm"] or dr > TOLERANCES["angle_rad"]:
                continue
            if item(other, "inverse", already_valid=False, min_full_dist=0.022):
                first_id = len(xs) - 1
                if not item(first, "inverse", already_valid=True, min_full_dist=0.022):
                    xs.pop()
                    labels.pop()
                    continue
                pair = frozenset((first_id, len(xs) - 1))
                pairs.add(pair)
                pair_checks.append((first_id, len(xs) - 1, float(dp), float(dr), float(diff), float(physical)))
                break

    # 6) 使用同超盒内大间距合法点精确补齐至 target_total（保持独立原子组比例高）
    for min_d in (0.022, 0.0205, 1e-6):
        if len(xs) >= target_total:
            break
        for cand in good:
            if len(xs) >= target_total:
                break
            item(cand, "uniform_fill", already_valid=True, min_full_dist=min_d)
        for _ in range(20):
            if len(xs) >= target_total:
                break
            extra = rng.uniform(lo, hi, size=(512, 6))
            extra_good = extra[valid(extra)]
            for cand in extra_good:
                if len(xs) >= target_total:
                    break
                item(cand, "uniform_fill", already_valid=True, min_full_dist=min_d)

    q = np.asarray(xs, dtype=np.float64).reshape(-1, 6)
    if len(q) != target_total:
        raise RuntimeError(f"构型采样未达预期数量: 实际 {len(q)} vs 目标 {target_total} ({sampling_regime})")

    groups, equiv, near = configuration_groups(q, modes, span, pairs, near_cutoff=TOLERANCES["near_linf"])
    fractions = (q - low) / span
    coverage_info = {
        "range_fraction": np.ptp(fractions, axis=0).tolist(),
        "occupied_quintiles": [len(set(np.clip((col * 5).astype(int), 0, 4))) for col in fractions.T],
    }
    counts = dict(Counter(labels))
    metrics = dict(
        sampling_regime=sampling_regime,
        locked_axis=int(locked_axis),
        subspace_lo_frac=start_frac.tolist(),
        subspace_hi_frac=(start_frac + span_frac).tolist(),
        subspace_span_frac=span_frac.tolist(),
        subspace_lo_rad=lo.tolist(),
        subspace_hi_rad=hi.tolist(),
        counts=counts,
        attempts=dict(rejects),
        coverage=coverage_info,
        minimum_limit_fraction=float(np.minimum(fractions, 1.0 - fractions).min()),
        n_groups=int(len(groups)),
        complete=(len(q) == target_total),
    )
    return Sample(q, labels, groups, equiv, near, pairs, parents, metrics)
