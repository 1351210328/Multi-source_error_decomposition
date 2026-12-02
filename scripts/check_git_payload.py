"""Pre-commit gate: inspect staged blob bytes, including force-added files."""
import argparse
from pathlib import Path
from sync_common import SyncError, contains_private_key, git, load_policy, main_guard, policy_reason


def check(root, all_tracked=False):
    policy = load_policy(root)
    if all_tracked:
        paths = git(root, "ls-files", "-z").split(b"\0")
    else:
        paths = git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split(b"\0")
    rejected = []
    for raw in paths:
        if not raw:
            continue
        path = raw.decode("utf-8")
        data = git(root, "show", ":" + path)
        reason = policy_reason(path, len(data), policy)
        if contains_private_key(data):
            reason = "private key bytes"
        if reason:
            rejected.append(path + ": " + reason)
    if rejected:
        raise SyncError("Rejected staged content:\n" + "\n".join(rejected))
    return len([x for x in paths if x])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--all-tracked", action="store_true")
    args = parser.parse_args()
    print("PASS:", check(args.root, args.all_tracked), "files satisfy the submission policy")


if __name__ == "__main__":
    main_guard(main)
