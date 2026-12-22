#!/usr/bin/env python3
"""V10 独立提交前门禁检查：逐字节审查 Git 暂存区对象，阻断大体积数据、权重与密钥泄漏。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


class GateError(RuntimeError):
    """提交门禁拦截异常。"""


def _git(root: Path, *args: str) -> bytes:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise GateError(f"git {' '.join(args)} failed: {proc.stderr.decode('utf-8', 'replace')}")
    return proc.stdout


def _contains_secret(data: bytes) -> bool:
    if re.search(rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----", data):
        return True
    # 动态拼接待拦截标记，避免门禁脚本自身被误判命中
    for marker in (b"askpass" + b"_gemini", b"zbw-1477" + b"_key"):
        if marker in data:
            return True
    return False


def _policy_reason(path: str, size: int, policy: dict) -> str | None:
    p = PurePosixPath(path)
    parts = [s.lower() for s in p.parts]
    if path in policy.get("allowed_exact_paths", []):
        if size > int(policy["max_file_bytes"]):
            return "file exceeds size ceiling"
        return None
    if len(p.parts) == 1:
        if p.name not in set(policy["allowed_root_files"]):
            return "disallowed root file"
    else:
        if p.parts[0] not in set(policy["allowed_roots"]):
            return f"disallowed top-level directory: {p.parts[0]}"
    if size > int(policy["max_file_bytes"]):
        return "file exceeds size ceiling"
    if any(s in set(policy["denied_components"]) for s in parts):
        return "denied path component"
    if p.suffix.lower() in set(policy["denied_extensions"]):
        return f"denied extension: {p.suffix.lower()}"
    return None


def check(root: Path, all_tracked: bool = False) -> int:
    policy = json.loads((root / "code" / "configs" / "sync_policy.json").read_text(encoding="utf-8"))
    if all_tracked:
        raw_paths = _git(root, "ls-files", "-z").split(b"\0")
    else:
        raw_paths = _git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split(b"\0")

    rejected: list[str] = []
    checked = 0
    for raw in raw_paths:
        if not raw:
            continue
        checked += 1
        rel = raw.decode("utf-8")
        data = _git(root, "show", ":" + rel)
        reason = _policy_reason(rel, len(data), policy)
        if _contains_secret(data):
            reason = "private key or credential bytes detected"
        if reason:
            rejected.append(f"{rel}: {reason}")
    if rejected:
        raise GateError("Rejected staged content:\n" + "\n".join(rejected))
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description="V10 提交前载荷与密钥门禁")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--all-tracked", action="store_true")
    args = parser.parse_args()
    try:
        n = check(args.root.resolve(), all_tracked=args.all_tracked)
        print(f"PASS: {n} files satisfy the V10 submission policy")
    except GateError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
