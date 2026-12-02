#!/usr/bin/env python3
"""Run purge_no_etalon_users.py with `gcloud auth print-access-token` credentials."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from google.cloud import firestore
from google.oauth2.credentials import Credentials

ROOT = Path(__file__).resolve().parents[1]


def _token() -> str:
    env_tok = os.getenv("GOOGLE_OAUTH_ACCESS_TOKEN", "").strip()
    if env_tok:
        return env_tok
    out = subprocess.check_output(
        ["gcloud", "auth", "print-access-token"],
        text=True,
    ).strip()
    if not out:
        raise SystemExit("empty access token from gcloud")
    return out


def main() -> int:
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    creds = Credentials(token=_token())
    spec = importlib.util.spec_from_file_location(
        "purge", ROOT / "scripts" / "purge_no_etalon_users.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _fs(project: str, database: str):
        return firestore.Client(project=project, database=database, credentials=creds)

    mod._fs = _fs
    argv = sys.argv[1:]
    if argv[:1] == ["--"]:
        argv = argv[1:]
    sys.argv = ["purge_no_etalon_users.py", *argv]
    return int(mod.main())


if __name__ == "__main__":
    raise SystemExit(main())
