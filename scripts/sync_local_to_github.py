"""Stage only explicit approved paths, commit, then push. Preview is the default."""
import argparse
from pathlib import Path
from sync_common import (SyncError, contains_private_key, git, load_policy, main_guard, policy_reason, relpath, reject_symlink_parents, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--path", action="append", required=True, help="Explicit file, never a directory; repeat as needed")
    parser.add_argument("--message", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root, policy = args.root.resolve(), load_policy(args.root)
    branch = git(root, "branch", "--show-current").decode().strip()
    if not branch or branch in ("main", "master"):
        raise SyncError("Use a named review branch, not main/master/detached HEAD")
    if git(root, "remote", "get-url", "origin").decode().strip() != policy["repository_url"]:
        raise SyncError("origin differs from configured repository")
    if git(root, "diff", "--cached", "--name-only", "-z").strip(b"\0"):
        raise SyncError("Index is not empty; review existing staged changes separately")
    paths = sorted(set(relpath(p) for p in args.path))
    for rel in paths:
        target = root / rel
        reject_symlink_parents(target)
        if target.is_symlink() or root not in target.resolve().parents or not target.is_file():
            raise SyncError("Only existing regular files may be submitted: " + rel)
        reason = policy_reason(rel, target.stat().st_size, policy)
        if reason:
            raise SyncError(rel + ": " + reason)
        content = target.read_bytes()
        if contains_private_key(content):
            raise SyncError("Private key content detected")
    print("Explicit approved files:", "\n".join(paths), sep="\n")
    if args.dry_run or not args.apply:
        print("DRY RUN: no index, commit or remote changes")
        return
    git(root, "-c", "core.autocrlf=false", "add", "--", *paths)
    # Preserve audited Windows CRLF bytes without treating CR as trailing space.
    git(root, "-c", "core.whitespace=cr-at-eol", "diff", "--cached", "--check")
    if not git(root, "diff", "--cached", "--name-only").strip():
        print("No content changes; nothing committed or pushed")
        return
    run(["git", "-C", root, "commit", "-m", args.message], capture=False)
    run(["git", "-C", root, "push", "-u", "origin", "HEAD:refs/heads/" + branch], capture=False)


if __name__ == "__main__":
    main_guard(main)
