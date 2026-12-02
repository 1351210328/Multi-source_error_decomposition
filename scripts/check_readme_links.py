"""Read-only README relative-link check; does not download or execute anything."""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import re
from urllib.parse import unquote


INLINE = re.compile(r"!?\[[^\]]*\]\(([^\n]*?)\)")
REFERENCE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*(\S+)", re.MULTILINE)
HTML = re.compile(r"(?:href|src)\s*=\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)


def check(root: Path, exclude_root: bool = False) -> dict:
    root = root.resolve()
    files = []
    records = []
    skipped = 0
    for path in sorted(root.rglob("README.md")):
        if ".git" in path.relative_to(root).parts:
            continue
        if exclude_root and path == root / "README.md":
            continue
        files.append(path.relative_to(root).as_posix())
        text = path.read_text(encoding="utf-8-sig")
        # Fenced examples are prose examples rather than page navigation.
        text = re.sub(r"(?ms)^\s*```.*?^\s*```[^\n]*", "", text)
        for pattern in (INLINE, REFERENCE, HTML):
            for match in pattern.finditer(text):
                url = match.group(1).strip()
                if url.startswith("<"):
                    url = url[1 : url.find(">")]
                else:
                    url = re.split(r"\s+[\"']", url, maxsplit=1)[0]
                decoded = unquote(url)
                if not decoded or decoded.startswith("#") or re.match(r"^[A-Za-z][\w+.-]*:", decoded):
                    skipped += 1
                    continue
                file_part, _, fragment = decoded.partition("#")
                target = (root / file_part.lstrip("/") if file_part.startswith("/") else path.parent / file_part).resolve()
                status = "PASS" if target.exists() else "FAIL"
                note = "relative file/directory exists" if status == "PASS" else "target missing"
                # Explicit anchors introduced for the server navigation are also checked.
                if status == "PASS" and fragment.startswith("artifact-") and target.is_file():
                    body = target.read_text(encoding="utf-8-sig")
                    if f'id="{fragment}"' not in body and f"id='{fragment}'" not in body:
                        status, note = "FAIL", "server navigation anchor missing"
                records.append({"readme": path.relative_to(root).as_posix(), "url": url,
                                "status": status, "note": note})
    failures = [item for item in records if item["status"] == "FAIL"]
    return {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "scope": "README local Markdown/HTML links; HTTP/mailto and ordinary anchor-only links skipped",
            "root_readme_excluded": exclude_root, "readme_count": len(files),
            "checked_local_links": len(records), "skipped_external_or_anchor_links": skipped,
            "broken_link_count": len(failures), "status": "PASS" if not failures else "FAIL",
            "limitation": "A valid server-navigation page does not prove historical artifact availability; see its per-path status.",
            "files": files, "links": records, "broken_links": failures}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--exclude-root", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = check(args.root, args.exclude_root)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("readme_count", "checked_local_links", "broken_link_count", "status")}, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
