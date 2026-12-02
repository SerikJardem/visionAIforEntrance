#!/usr/bin/env python3
"""Run promote_legacy_galleries.py with `gcloud auth print-access-token` credentials."""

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
        "promote", ROOT / "scripts" / "promote_legacy_galleries.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Patch Client construction inside promote main via firestore module monkeypatch.
    _orig = firestore.Client

    def _client(*args, **kwargs):
        kwargs.setdefault("credentials", creds)
        return _orig(*args, **kwargs)

    firestore.Client = _client  # type: ignore[misc, assignment]
    argv = sys.argv[1:]
    if argv[:1] == ["--"]:
        argv = argv[1:]
    sys.argv = ["promote_legacy_galleries.py", *argv]
    return int(mod.main())


if __name__ == "__main__":
    raise SystemExit(main())
