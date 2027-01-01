"""V12 零旧版依赖（零 v10/v11 引用与零 full 双编码器可执行代码残留）静态门禁测试。"""
from __future__ import annotations

import ast
from pathlib import Path
import re

CODE_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bger_v10\b|\bger_v11\b", "严禁引用旧版 GER-v10 / GER-v11 数据集路径"),
    (r"/v10/|/v11/", "严禁引用服务器 v10/ 或 v11/ 目录"),
    (r"\bECNREMLModelV11\b|\bUnifiedRequestV11\b|\bPredictionV11\b|\bProductionV11\b", "严禁使用 V11 遗留类"),
    (r"\bFULL_VIEW_V11\b|\bMISSING_OBS_Q_VIEW_V11\b|\bhas_dual_encoder\b", "严禁残留无真机对应的 full 双编码器死分支"),
)


def _strip_docstrings_and_comments(source: str) -> str:
    """移除注释与模块/类/函数文档字符串，仅保留可执行代码正文进行严格扫描。"""
    tree = ast.parse(source)
    doc_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                st = node.body[0].lineno
                ed = getattr(node.body[0], "end_lineno", st)
                for ln in range(st, ed + 1):
                    doc_lines.add(ln)
    out = []
    for idx, line in enumerate(source.splitlines(), start=1):
        if idx in doc_lines:
            out.append("")
        else:
            out.append(line.split("#", 1)[0])
    return "\n".join(out)


def test_zero_legacy_references_in_v12_code() -> None:
    hits: list[str] = []
    for sub in ("src", "scripts"):
        for py_path in sorted((CODE_ROOT / sub).rglob("*.py")):
            if py_path.name == "check_git_payload.py":
                continue
            raw = py_path.read_text(encoding="utf-8")
            code_only = _strip_docstrings_and_comments(raw)
            tree = ast.parse(raw)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and re.search(r"v10|v11", node.module):
                    hits.append(f"{py_path.relative_to(CODE_ROOT)}:{node.lineno} -> from {node.module}")
                if isinstance(node, ast.Import):
                    for a in node.names:
                        if re.search(r"v10|v11", a.name):
                            hits.append(f"{py_path.relative_to(CODE_ROOT)}:{node.lineno} -> import {a.name}")
            for pat, reason in FORBIDDEN_PATTERNS:
                for m in re.finditer(pat, code_only):
                    line_no = code_only.count("\n", 0, m.start()) + 1
                    hits.append(f"{py_path.relative_to(CODE_ROOT)}:{line_no} -> {m.group(0)!r} ({reason})")
    assert not hits, "检测到违背 V12 零旧版依赖红线的引用:\n" + "\n".join(hits)
