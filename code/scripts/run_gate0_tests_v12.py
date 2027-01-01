#!/usr/bin/env python3
"""V12 Phase 0 强制门禁（Gate 0）无 pytest 依赖一键全量验收脚本。"""
from __future__ import annotations

from pathlib import Path
import sys
import time

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.types import POS3D_VIEW_V12, POSE6D_VIEW_V12  # noqa: E402
from tests.test_v12_gpu_parity_and_speed import (  # noqa: E402
    test_gate0_batched_fp64_and_h2_parity_with_serial_ref,
    test_gate0_gpu_throughput_speedup,
    test_gate0_pure_gpu_qp_vs_scipy_under_1e10,
)
from tests.test_v12_models_contracts import (  # noqa: E402
    test_all_system_ablations_b1_to_b9_instantiate_and_run,
    test_ec_nreml_v12_all_5_contracts_fp64_under_1e11,
    test_meta_sota_s5_to_s8_closure_and_dual_view,
)
from tests.test_v12_noncircular_physics import (  # noqa: E402
    test_r_field_zero_mass_harmonics_and_noncircular_source,
    test_v12_protocol_schema_and_seamless_bounds,
)
from tests.test_v12_zero_legacy_reference import test_zero_legacy_references_in_v12_code  # noqa: E402


def main() -> None:
    checks = [
        ("1. 零旧版依赖与零 full 死分支静态检查", test_zero_legacy_references_in_v12_code),
        ("2. V12 无断层协议与 512/5 载规范检查", test_v12_protocol_schema_and_seamless_bounds),
        ("3. 非圆周物理引擎与精确零点谐波检查", test_r_field_zero_mass_harmonics_and_noncircular_source),
        ("4. EC-NREML-V12 双视图 5 项物理对称契约 (<1e-11)", test_ec_nreml_v12_all_5_contracts_fp64_under_1e11),
        ("5. 全套系统级消融 B1–B9 实例化与对称契约检查", test_all_system_ablations_b1_to_b9_instantiate_and_run),
        ("6. 跨机型神经 SOTA S5–S8 双视图闭环检查", test_meta_sota_s5_to_s8_closure_and_dual_view),
        ("7. Gate 0-1: 纯 GPU FP64 24×24 NNLS-QP vs SciPy (<1e-10)", test_gate0_pure_gpu_qp_vs_scipy_under_1e10),
        ("8. Gate 0-2/3 (pose6d): 批维 FP64 & H2 与串行等价性", lambda: test_gate0_batched_fp64_and_h2_parity_with_serial_ref(POSE6D_VIEW_V12)),
        ("9. Gate 0-2/3 (pos3d): 批维 FP64 & H2 与串行等价性", lambda: test_gate0_batched_fp64_and_h2_parity_with_serial_ref(POS3D_VIEW_V12)),
        ("10. Gate 0-4: GPU H2 (B=10x2) 真实吞吐与显存压测", test_gate0_gpu_throughput_speedup),
    ]
    t0 = time.perf_counter()
    for name, fn in checks:
        ts = time.perf_counter()
        print(f"=== RUNNING {name} ===", flush=True)
        fn()
        print(f"    [PASS] {name} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(f"\n[ALL GATE 0 CHECKS PASSED] {len(checks)}/{len(checks)} in {time.perf_counter() - t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
