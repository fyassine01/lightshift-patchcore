"""Non-mutation check of the mandatory CI (docs/MILESTONE3_PILOT_PLAN.md D13; Stage 3 review, decision C).

    python scripts/check_worktree.py snapshot BEFORE.json            # after installation, before the tests
    python scripts/check_worktree.py verify BEFORE.json [--strict]   # after the tests

`verify` fails (exit 1) if, compared with the snapshot, the tests
  * changed, deleted or staged any tracked file,
  * left any new untracked file, or
  * left any new git-ignored file (for example under outputs/ or results/milestone3 outputs of a run).
Python bytecode caches (__pycache__/, *.pyc) are the only exception: importing the package writes them.
With --strict (CI) the snapshot itself must show no tracked change and no untracked file: the job starts
from a clean checkout. Files are listed one by one (-uall, --ignored), so a new file inside an already
ignored folder is detected.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _is_cache(path: str) -> bool:
    return "__pycache__/" in path or path.endswith((".pyc", ".pyo"))


def status(cwd=None) -> dict:
    """{"tracked": {path: XY}, "untracked": [paths], "ignored": [paths]} of the working tree."""
    out = subprocess.run(["git", "status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored"],
                         cwd=cwd, check=True, capture_output=True).stdout.decode("utf-8", "surrogateescape")
    tokens = out.split("\0")
    tracked, untracked, ignored = {}, [], []
    i = 0
    while i < len(tokens):
        entry = tokens[i]
        i += 1
        if not entry:
            continue
        code, path = entry[:2], entry[3:]
        if code[0] in "RC":                      # rename / copy: the source path follows
            i += 1
        if _is_cache(path):
            continue
        if code == "??":
            untracked.append(path)
        elif code == "!!":
            ignored.append(path)
        else:
            tracked[path] = code
    return {"tracked": tracked, "untracked": sorted(untracked), "ignored": sorted(ignored)}


def problems(before: dict, after: dict, strict: bool = False) -> list[str]:
    found = []
    if strict:
        found += [f"not clean at start (tracked change): {p}" for p in before["tracked"]]
        found += [f"not clean at start (untracked file): {p}" for p in before["untracked"]]
    for path, code in after["tracked"].items():
        if before["tracked"].get(path) != code:
            found.append(f"tracked file changed: {code} {path}")
    for path in before["tracked"]:
        if path not in after["tracked"]:
            found.append(f"tracked change reverted or rewritten during the tests: {path}")
    found += [f"new untracked file: {p}" for p in sorted(set(after["untracked"]) - set(before["untracked"]))]
    found += [f"new ignored file: {p}" for p in sorted(set(after["ignored"]) - set(before["ignored"]))]
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("snapshot", "verify"))
    parser.add_argument("state", type=Path)
    parser.add_argument("--strict", action="store_true", help="CI: the snapshot must come from a clean checkout")
    parser.add_argument("--repo", type=Path, default=None)
    args = parser.parse_args(argv)
    now = status(args.repo)
    if args.command == "snapshot":
        args.state.write_text(json.dumps(now, indent=1), encoding="utf-8")
        print(f"snapshot: {len(now['tracked'])} tracked changes, {len(now['untracked'])} untracked, "
              f"{len(now['ignored'])} ignored files")
        return 0
    found = problems(json.loads(args.state.read_text(encoding="utf-8")), now, args.strict)
    for line in found:
        print(line)
    print("worktree check:", "FAIL" if found else "PASS")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
