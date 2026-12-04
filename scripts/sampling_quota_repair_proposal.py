"""Build an UNAPPLIED proposal for the local rejection-attempt engineering cap.

This module never writes or replaces a generation module. Its CLI prints a
unified diff; tests compile only generate() into a separate in-memory namespace
with synthetic kinematics and validity gates. Production approval is separate.
"""
from __future__ import annotations

import argparse
import ast
import copy
import difflib
import importlib
from pathlib import Path
import sys


SAMPLING = "docs/geu_v5/geu_v5/sampling.py"
LEGACY_SIGNATURE = "def generate(chain,bounds,modes,seed,valid,torque_score):"
PROPOSED_SIGNATURE = "def generate(chain,bounds,modes,seed,valid,torque_score, *, local_attempt_limit=32):"
LEGACY_LOOP = "        for _ in range(32):"
PROPOSED_LOOP = "        for _ in range(local_attempt_limit):"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Frozen source changed; proposal requires manual review: " + old)
    return text.replace(old, new, 1)


def proposed_sampling_source(source):
    changed = replace_once(source, LEGACY_SIGNATURE, PROPOSED_SIGNATURE)
    changed = replace_once(changed, LEGACY_LOOP, PROPOSED_LOOP)
    return changed


def proposal_diff(root):
    before = (Path(root) / SAMPLING).read_text(encoding="utf-8")
    after = proposed_sampling_source(before)
    return "".join(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                        fromfile="a/" + SAMPLING, tofile="b/" + SAMPLING))


def isolated_generate(root, *, proposed=False, replacements=None):
    """Compile a private function for synthetic tests without patching modules."""
    root = Path(root).resolve()
    sys.path.insert(0, str(root / "docs/geu_v5"))
    original = importlib.import_module("geu_v5.sampling")
    if Path(original.__file__).resolve() != root / SAMPLING:
        raise ValueError("An unexpected sampling module is already imported")
    source = (root / SAMPLING).read_text(encoding="utf-8")
    if proposed:
        source = proposed_sampling_source(source)
    tree = ast.parse(source)
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "generate"]
    if len(nodes) != 1:
        raise ValueError("Expected exactly one frozen generate function")
    module = ast.Module(body=[copy.deepcopy(nodes[0])], type_ignores=[])
    namespace = dict(original.__dict__)
    namespace.update(replacements or {})
    exec(compile(ast.fix_missing_locations(module), "<UNAPPLIED-local-attempt-proposal>", "exec"), namespace)
    return namespace["generate"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(proposal_diff(args.source_root))


if __name__ == "__main__":
    main()
