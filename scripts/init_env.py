"""Create a project-root .env with a fresh random SECRET_KEY.

    python scripts/init_env.py            refuses to touch an existing .env
    python scripts/init_env.py --force    replaces it
"""

import argparse
import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace an existing .env")
    args = parser.parse_args()

    target = ROOT / ".env"
    if target.exists() and not args.force:
        print(".env already exists. Use --force to replace it.", file=sys.stderr)
        return 1
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    content, replaced = re.subn(
        r"^SECRET_KEY=.*$", f"SECRET_KEY={secrets.token_hex(32)}", template, flags=re.MULTILINE
    )
    if replaced != 1:
        print(".env.example must contain exactly one SECRET_KEY line.", file=sys.stderr)
        return 1
    target.write_text(content, encoding="utf-8")
    print("Wrote .env with a new random SECRET_KEY.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
