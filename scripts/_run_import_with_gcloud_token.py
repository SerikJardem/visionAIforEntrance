#!/usr/bin/env python3
"""Run import_hostai_512d_faces.py with `gcloud auth print-access-token` credentials.

Admin VM compute SA lacks Firestore OAuth scopes; local ADC may be missing.
Use the active gcloud user token instead.

  python scripts/_run_import_with_gcloud_token.py -- --venue hookahplace-estet-2 --dry-run
  python scripts/_run_import_with_gcloud_token.py -- --venue hookahplace-estet-2 --venue shishka-markova
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from google.cloud import firestore, storage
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
        "imp", ROOT / "scripts" / "import_hostai_512d_faces.py"
    )
    assert spec and spec.loader
    imp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imp)

    def _fs(project: str, database: str):
        return firestore.Client(project=project, database=database, credentials=creds)

    def _gcs_client():
        if imp._GCS_CLIENT is not None:
            return imp._GCS_CLIENT
        imp._GCS_CLIENT = storage.Client(
            project=os.getenv("GOOGLE_CLOUD_PROJECT") or imp.PROJECT,
            credentials=creds,
        )
        return imp._GCS_CLIENT

    imp._fs = _fs
    imp._gcs_client = _gcs_client

    # Pass through args after optional `--`
    argv = sys.argv[1:]
    if argv[:1] == ["--"]:
        argv = argv[1:]
    sys.argv = ["import_hostai_512d_faces.py", *argv]
    return int(imp.main())


if __name__ == "__main__":
    raise SystemExit(main())
