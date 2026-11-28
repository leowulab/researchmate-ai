"""Fail if git is tracking any paper-derived file. Run before every push (or as a pre-commit hook)."""
import subprocess
import sys

ALLOWED_NAMES = {".gitkeep"}


def main() -> int:
    files = subprocess.run(
        ["git", "ls-files", "--cached"], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    bad = [
        f for f in files
        if f.split("/")[-1] not in ALLOWED_NAMES
        and (f.lower().endswith(".pdf") or f.startswith("data/"))
    ]
    if bad:
        print("BLOCKED: these tracked files look paper-derived:")
        for f in bad:
            print("  ", f)
        print("Fix: git rm --cached <file>, then check .gitignore")
        return 1
    print("OK: no paper-derived files are tracked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
