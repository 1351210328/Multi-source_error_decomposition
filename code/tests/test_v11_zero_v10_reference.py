"""V11 零旧版引用、数据生成零 Matérn 防循环论证与 A3/A4 存疑标注静态强检测试。"""
from __future__ import annotations

from pathlib import Path
import re
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent


def test_zero_v10_and_deprecated_route_references() -> None:
    """扫描 V11 全部源码、配置与过程脚本，严禁任何跨版本旧代码引用或废弃平行路线残留。"""
    # 排除本静态检查测试文件自身（其断言说明中含被禁关键词字面量）
    self_path = Path(__file__).resolve()
    v10_pat = re.compile(r"(?<![0-9a-fA-F])(?:v10|ger_v10|split_manifest\.v10|protocol\.v10)(?![0-9a-fA-F])", re.IGNORECASE)
    old_route_pat = re.compile(r"\b(?:se_pddeq|po_icnp|pfg_vnp|js_pno)\b", re.IGNORECASE)

    scan_dirs = [CODE_ROOT, PROJECT_ROOT / "results" / "process_scripts"]
    suffixes = {".py", ".json", ".sh"}
    v10_hits = []
    route_hits = []

    for root in scan_dirs:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.resolve() == self_path or "__pycache__" in p.parts:
                continue
            if p.suffix not in suffixes:
                continue
            # 跳过静态二进制/快照资产目录与 sync_policy.json（sync_policy 显式将历史目录名列入拒绝同步黑名单）
            if "assets" in p.parts or p.name == "sync_policy.json":
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m1 = v10_pat.findall(txt)
            if m1:
                v10_hits.append((str(p.relative_to(PROJECT_ROOT)), m1[:5]))
            m2 = old_route_pat.findall(txt)
            if m2:
                route_hits.append((str(p.relative_to(PROJECT_ROOT)), m2[:5]))

    assert not v10_hits, f"检测到旧版引用残留: {v10_hits}"
    assert not route_hits, f"检测到废弃四条平行路线残留: {route_hits}"
    print("[PASS] 静态扫描确认 V11 零旧版引用、零废弃平行路线残留")


def test_zero_matern_in_data_generation_stack() -> None:
    """强检 GER-v11 数据生成核心引擎与参数协议彻底不含任何 Matérn 核实现或参数键。"""
    matern_pat = re.compile(r"matern52|matern32|ContinuousMatern|r_num_inducing_knots|r_mean_base_lengths", re.IGNORECASE)
    gen_targets = [
        *(CODE_ROOT / "src" / "core").glob("*.py"),
        *(CODE_ROOT / "src" / "dataset").glob("*.py"),
        CODE_ROOT / "configs" / "generation_parameter_protocol.v11.json",
    ]
    hits = []
    for p in sorted(gen_targets):
        txt = p.read_text(encoding="utf-8")
        m = matern_pat.findall(txt)
        if m:
            hits.append((str(p.relative_to(PROJECT_ROOT)), m[:5]))
    assert not hits, f"GER-v11 数据生成链路检测到禁止的 Matérn 实现或键: {hits}"
    print("[PASS] 静态强检确认 GER-v11 数据生成代码与协议零 Matérn 实现")


def test_a3_a4_doubt_markers_present() -> None:
    """确认 A3 与 A4 在模型代码、消融启动脚本与方法文档中均已显式标注【存疑】。"""
    checks = [
        CODE_ROOT / "src" / "models" / "ec_nreml.py",
        PROJECT_ROOT / "results" / "process_scripts" / "launch_v11_m160_het_ablation.sh",
        PROJECT_ROOT / "docs" / "04_方法总体设计与消融存疑标注规范.md",
    ]
    for p in checks:
        assert p.exists(), f"缺失必要文件: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "存疑" in txt and ("A3" in txt or "use_multi_roughness_h34" in txt) and ("A4" in txt or "use_dkl_branch" in txt), (
            f"文件 {p} 缺失对 A3/A4 的【存疑】显式标注"
        )
    print("[PASS] 确认 A3 与 A4 已在代码、消融脚本与中文规范文档中完整标注【存疑】")


if __name__ == "__main__":
    test_zero_v10_and_deprecated_route_references()
    test_zero_matern_in_data_generation_stack()
    test_a3_a4_doubt_markers_present()
    print("=== ALL V11 ZERO-REFERENCE & NON-MATERN STATIC TESTS PASSED ===")
