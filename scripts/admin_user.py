#!/usr/bin/env python3
"""Manage sign-in accounts for the HostAI Admin console (hostai.kz/admin).

Accounts live in Secret Manager (hostai-product-admin-users) as salted scrypt
hashes; passwords are never stored. After a change the Vision service is rolled
so running instances pick the new list up (about a minute, no downtime).

    .venv/bin/python scripts/admin_user.py list
    .venv/bin/python scripts/admin_user.py add someone@example.com --name "Someone"
    .venv/bin/python scripts/admin_user.py set-password someone@example.com
    .venv/bin/python scripts/admin_user.py remove someone@example.com

``add`` and ``set-password`` ask for the password without echoing it; pass
``--generate`` to have one made and printed once instead.
"""

from __future__ import annotations

import argparse
import getpass
import json
import secrets
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.admin_auth import new_user_record  # noqa: E402

PROJECT = "hostai-505414"
REGION = "asia-south1"
SERVICE = "sj-test-vision"
SECRET = "hostai-product-admin-users"
MIN_PASSWORD_LENGTH = 12


def _gcloud(*args: str, stdin: str | None = None) -> str:
    done = subprocess.run(
        ["gcloud", f"--project={PROJECT}", *args], input=stdin, capture_output=True, text=True
    )
    if done.returncode != 0:
        sys.exit(f"gcloud {' '.join(args[:3])} failed: {done.stderr.strip()[-400:]}")
    return done.stdout


def load_users() -> list[dict]:
    return json.loads(_gcloud("secrets", "versions", "access", "latest", f"--secret={SECRET}"))


def save_users(users: list[dict]) -> None:
    _gcloud("secrets", "versions", "add", SECRET, "--data-file=-", stdin=json.dumps(users, indent=1))
    # A setting change makes Cloud Run start instances that read the new list.
    _gcloud(
        "run", "services", "update", SERVICE, f"--region={REGION}", "--container=api",
        f"--update-env-vars=ADMIN_USERS_REV={int(time.time())}",
    )
    print(f"Saved {len(users)} account(s); {SERVICE} rolled.")


def read_password(generate: bool) -> str:
    if generate:
        password = secrets.token_urlsafe(18)
        print(f"Generated password (shown once): {password}")
        return password
    password = getpass.getpass("New password: ")
    if len(password) < MIN_PASSWORD_LENGTH:
        sys.exit(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    if getpass.getpass("Repeat password: ") != password:
        sys.exit("Passwords do not match.")
    return password


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    add = commands.add_parser("add")
    add.add_argument("email")
    add.add_argument("--name", default="")
    add.add_argument("--generate", action="store_true")
    change = commands.add_parser("set-password")
    change.add_argument("email")
    change.add_argument("--generate", action="store_true")
    commands.add_parser("remove").add_argument("email")
    args = parser.parse_args()

    users = load_users()
    if args.command == "list":
        for user in users:
            state = "active" if user.get("active", True) else "disabled"
            print(f"{user['email']:40s} {user.get('name', ''):24s} {state}")
        return

    email = args.email.strip().lower()
    existing = next((u for u in users if u["email"] == email), None)
    if args.command == "add":
        if existing:
            sys.exit(f"{email} already has an account; use set-password.")
        users.append(new_user_record(email, args.name, read_password(args.generate)))
    elif args.command == "set-password":
        if not existing:
            sys.exit(f"No account for {email}.")
        fresh = new_user_record(email, existing.get("name", ""), read_password(args.generate))
        existing.update(salt=fresh["salt"], hash=fresh["hash"])
    elif args.command == "remove":
        if not existing:
            sys.exit(f"No account for {email}.")
        if len(users) == 1:
            sys.exit("Refusing to remove the last account: nobody could sign in.")
        users = [u for u in users if u["email"] != email]
    save_users(users)


if __name__ == "__main__":
    main()
