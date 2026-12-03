"""Workspace ke liye API key banao — seedha DB mein (server chalu ho ya na ho).

python scripts/create_api_key.py hr            ->  rag_xxxxx  (sirf ek baar dikhega)
python scripts/create_api_key.py hr --name ci-bot
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.db import get_db  # noqa: E402
from app.schemas import WORKSPACE_PATTERN  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workspace_id")
    ap.add_argument("--name", default="default")
    args = ap.parse_args()
    if not re.fullmatch(WORKSPACE_PATTERN, args.workspace_id):
        sys.exit("workspace_id: sirf letters, digits, _ aur - (max 64)")
    print(get_db().create_api_key(args.workspace_id, args.name))


if __name__ == "__main__":
    main()
