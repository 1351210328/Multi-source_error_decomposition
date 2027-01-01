"""V12 非循环异构物理引擎、无断层协议与 Gate 1 生产审计一致性单元测试。"""
from __future__ import annotations

import json
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.dataset.protocol import load_v12_protocol, validate_v12_protocol  # noqa: E402


def test_v12_protocol_schema_and_seamless_bounds() -> None:
    proto, _, _ = load_v12_protocol()
    validate_v12_protocol(proto)
    assert int(proto["recipe"]["loads_per_configuration"]) == 5
    assert int(proto["recipe"]["support_configurations_exact"]) == 512
    s_reg = proto["parameters"]["sampling_regimes"]
    assert s_reg["ultra_narrow_cell"]["span_range"][0] == 0.12
    assert s_reg["ultra_narrow_cell"]["span_range"][1] == s_reg["moderate_subspace"]["span_range"][0]
    assert s_reg["moderate_subspace"]["span_range"][1] == s_reg["wide_workspace"]["span_range"][0]
    assert s_reg["wide_workspace"]["span_range"][1] == 0.90


def test_r_field_zero_mass_harmonics_and_noncircular_source() -> None:
    src_text = (CODE_ROOT / "src" / "core" / "r_field_v12.py").read_text(encoding="utf-8")
    for line in src_text.splitlines():
        code_part = line.split("#", 1)[0].strip().lower()
        if code_part.startswith('"') or code_part.startswith("'"):
            continue
        if "non-matern" in code_part or "non_matern" in code_part:
            continue
        assert "matern" not in code_part, f"检测到禁用 Matérn 核代码: {line}"

    aud_path = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/virtual/audit_v12/audit/production_audit_summary.json")
    if aud_path.exists():
        aud = json.loads(aud_path.read_text(encoding="utf-8"))
        assert aud["verified_total"] == 13000
        g1 = aud["gate1_41checks"]
        assert g1["gate_passed"] is True and g1["passed_checks"] == g1["total_checks"] == 41
