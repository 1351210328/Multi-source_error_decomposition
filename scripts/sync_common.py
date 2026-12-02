"""Fail-closed file selection and non-destructive SSH primitives (stdlib only)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
from datetime import datetime, timezone


class SyncError(RuntimeError):
    pass


def contains_private_key(data):
    # Match an actual PEM/OpenSSH header, not separate explanatory string tokens.
    return re.search(rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----", data) is not None


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def relpath(value):
    if not isinstance(value, str) or not value or "\\" in value or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise SyncError("Expected a non-empty POSIX relative path")
    p = PurePosixPath(value)
    if p.is_absolute() or any(x in ("", ".", "..") for x in value.split("/")) or ":" in value:
        raise SyncError("Unsafe relative path: " + value)
    return p.as_posix()


def load_policy(root, policy=None):
    path = Path(policy) if policy else Path(root) / "configs/sync_policy.json"
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    if obj.get("schema_version") != 1 or obj.get("ssh_alias") != "Ubuntu_4k":
        raise SyncError("Unsupported sync policy or SSH alias")
    if not obj["server_root"].startswith("/home/ubuntu/") or ".." in obj["server_root"].split("/"):
        raise SyncError("Unsafe server root")
    return obj


def policy_reason(path, size, policy, report=False):
    path = relpath(path)
    p = PurePosixPath(path)
    parts = [s.lower() for s in p.parts]
    name = p.name.lower()
    limit = policy["max_file_bytes"] if report else policy.get("documentation_size_limits", {}).get(path, policy["max_file_bytes"])
    if size > limit:
        return "file exceeds size ceiling"
    if size < 0:
        return "invalid size"
    if any(s in {x.lower() for x in policy["denied_components"]} for s in parts) and not (
        not report and path in policy["allowed_exact_paths"]):
        return "denied path component"
    if p.suffix.lower() in policy["denied_extensions"]:
        return "denied extension"
    if name.startswith(".env") or name.startswith("id_rsa") or name.startswith("id_ed25519"):
        return "credential-like filename"
    if any(s.lower() in name for s in policy["denied_name_fragments"]):
        # Observation generation source code is code, not observation data.
        if p.suffix.lower() not in (".py", ".md"):
            return "raw result filename"
    if report:
        if p.parts[0] not in policy["report_allowed_roots"]:
            return "outside report roots"
        if p.suffix.lower() not in policy["report_extensions"]:
            return "not a report extension"
        if not any(s.lower() in name for s in policy["report_name_markers"]):
            return "not a named statistical report"
        return None
    if path in policy["allowed_exact_paths"]:
        return None
    if len(p.parts) == 1:
        return None if path in policy["allowed_root_files"] else "root filename not allowed"
    if p.parts[0] not in policy["allowed_roots"]:
        return "source root not allowed"
    if p.suffix.lower() not in policy["allowed_extensions"] and p.name not in (".gitkeep", "pre-commit"):
        return "extension not allowed"
    return None


def run(args, cwd=None, capture=True, check=True):
    result = subprocess.run([str(a) for a in args], cwd=cwd, check=False,
                            stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.PIPE if capture else None)
    if check and result.returncode:
        err = ((result.stderr or b"") + (result.stdout or b"")).decode("utf-8", "replace")
        raise SyncError(f"Command failed ({args[0]}, exit {result.returncode}): {err[-2000:]}")
    return result


def git(root, *args):
    return run(["git", "-c", "core.quotepath=false", "-C", str(root), *args]).stdout


def blob_contents(root, blob_ids):
    """Read unique blobs in one Git process, preserving exact bytes and line endings."""
    ids = list(dict.fromkeys(blob_ids))
    if not ids:
        return {}
    if any(not re.fullmatch(r"[0-9a-f]{40}", value) for value in ids):
        raise SyncError("Invalid blob ID")
    result = subprocess.run(["git", "-C", str(root), "cat-file", "--batch"],
                            input=("\n".join(ids) + "\n").encode("ascii"),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise SyncError("Git batch blob read failed")
    output, offset, blobs = result.stdout, 0, {}
    for wanted in ids:
        end = output.index(b"\n", offset)
        header = output[offset:end].decode("ascii").split()
        if len(header) != 3 or header[0] != wanted or header[1] != "blob":
            raise SyncError("Missing or invalid Git blob")
        length = int(header[2])
        start = end + 1
        blobs[wanted] = output[start:start + length]
        if len(blobs[wanted]) != length or output[start + length:start + length + 1] != b"\n":
            raise SyncError("Truncated Git batch content")
        offset = start + length + 1
    if offset != len(output):
        raise SyncError("Unexpected Git batch content")
    return blobs


def commit_sha(root, ref="HEAD"):
    value = git(root, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise SyncError("Expected a full commit SHA")
    return value


def ensure_published(root, sha, branch, policy):
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", branch) or ".." in branch:
        raise SyncError("Unsafe branch")
    remote = git(root, "remote", "get-url", "origin").decode().strip()
    if remote != policy["repository_url"]:
        raise SyncError("origin differs from the configured GitHub repository")
    lines = git(root, "ls-remote", "origin", "refs/heads/" + branch).decode().splitlines()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise SyncError("Expected a full commit SHA")
    if not lines:
        raise SyncError("Published branch does not exist")
    tip = lines[0].split()[0]
    if tip == sha:
        return
    # Fetch only this branch's commit graph (not main, no checkout or data blobs).
    # FETCH_HEAD is read immediately; a racing update is rejected rather than assumed.
    git(root, "fetch", "--no-tags", "--filter=blob:none", "origin", "refs/heads/" + branch)
    fetched = commit_sha(root, "FETCH_HEAD")
    if fetched != tip:
        raise SyncError("Published branch changed during verification; retry")
    result = run(["git", "-C", str(root), "merge-base", "--is-ancestor", sha, tip], check=False)
    if result.returncode == 0:
        return
    shallow = git(root, "rev-parse", "--is-shallow-repository").decode().strip() == "true"
    if shallow or result.returncode != 1:
        raise SyncError("Cannot verify published ancestry: commit history is incomplete; fetch the required branch history explicitly")
    raise SyncError("Requested commit is not reachable from the published branch")


def ensure_clean(root):
    if git(root, "status", "--porcelain", "--untracked-files=no").strip():
        raise SyncError("Tracked worktree or index differs from HEAD; commit before deployment")


def git_files(root, sha, policy):
    selected, excluded = [], []
    for entry in git(root, "ls-tree", "-rlz", sha).split(b"\0"):
        if not entry:
            continue
        meta, rawpath = entry.split(b"\t", 1)
        mode, kind, blob, size = meta.decode().split()
        path = rawpath.decode("utf-8")
        size = int(size) if size.isdigit() else 0
        reason = policy_reason(path, size, policy) if kind == "blob" else "not a regular blob"
        if mode not in ("100644", "100755"):
            reason = "non-regular Git file"
        record = {"path": path, "size": size, "git_blob": blob, "mode": mode}
        if reason:
            excluded.append({**record, "reason": reason})
        else:
            selected.append(record)
    blobs = blob_contents(root, (r["git_blob"] for r in selected))
    for record in selected:
        record["sha256"] = sha256(blobs[record["git_blob"]])
    return selected, excluded


def compare_records(expected, actual):
    exp = {r["path"]: r for r in expected}
    act = {r["path"]: r for r in actual}
    return [{"path": p, "status": "missing" if p not in act else "extra" if p not in exp else "different"}
            for p in sorted(exp.keys() | act.keys())
            if p not in exp or p not in act or exp[p].get("sha256") != act[p].get("sha256")]


def local_records(root, expected):
    result = []
    root = Path(root).resolve()
    for record in expected:
        path = root / relpath(record["path"])
        reject_symlink_parents(path)
        if path.is_symlink() or root not in path.resolve().parents:
            raise SyncError("Symlink or path escape in local source")
        if path.is_file():
            result.append({"path": record["path"], "sha256": file_hash(path), "size": path.stat().st_size})
    return result


def write_exclusive(path, data):
    path = Path(path)
    reject_symlink_parents(path)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != data:
            raise SyncError("Refusing to overwrite differing file: " + str(path))
        return "identical"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)
    return "created"


def reject_symlink_parents(path):
    """Reject symlinks/junctions in the destination itself or any ancestor."""
    path = Path(path).absolute()
    for entry in (path, *path.parents):
        if entry.is_symlink() or (hasattr(entry, "is_junction") and entry.is_junction()):
            raise SyncError("Symlink/junction in path: " + str(entry))


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def ssh_ready(policy):
    # Read local OpenSSH config, then let OpenSSH resolve its IdentityFile.
    config = Path.home() / ".ssh/config"
    if not config.is_file():
        raise SyncError("Local OpenSSH config is missing")
    config.read_text(encoding="utf-8-sig")
    resolved = run(["ssh", "-G", policy["ssh_alias"]]).stdout.decode("utf-8", "replace")
    if not any(line.startswith("identityfile ") for line in resolved.splitlines()):
        raise SyncError("No configured IdentityFile")
    probe = run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12",
                 "-o", "StrictHostKeyChecking=yes", policy["ssh_alias"], "true"], check=False)
    return probe.returncode == 0


def remote_python(policy, code, capture=True):
    # Remote validation uses assertions; refuse environments that disable them.
    guard = "if not __debug__:\n raise RuntimeError('Python optimization disables required validation')\n"
    encoded = base64.b64encode((guard + code).encode()).decode("ascii")
    command = "python3 -c " + shlex.quote("import base64;exec(base64.b64decode(" + repr(encoded) + "))")
    return run(["ssh", "-T", "-o", "StrictHostKeyChecking=yes", policy["ssh_alias"], command], capture=capture).stdout


def scp(policy, source, destination, upload=True):
    if upload:
        args = [source, policy["ssh_alias"] + ":" + destination]
    else:
        args = [policy["ssh_alias"] + ":" + source, destination]
    run(["scp", "-o", "StrictHostKeyChecking=yes", *args], capture=False)


def main_guard(fn):
    try:
        fn()
    except (SyncError, OSError, ValueError, KeyError) as exc:
        raise SystemExit("SYNC FAILED: " + str(exc)) from exc
