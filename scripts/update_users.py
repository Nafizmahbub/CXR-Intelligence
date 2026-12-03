"""Apply local USER_SETTINGS.py to existing accounts, preserving their IDs."""
from contextlib import closing
from datetime import datetime, timezone, timedelta
import argparse
import hmac
from pathlib import Path
import runpy
import secrets
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.accounts import ITERATIONS, password_digest


def apply_users(settings, database, backup_dir, check_only=False):
    if not isinstance(settings, list) or not settings:
        raise ValueError("USERS must be a non-empty list.")
    database = Path(database).resolve()
    with closing(sqlite3.connect(database.as_uri() + "?mode=rw", uri=True, timeout=15)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        existing = {row["id"]: row for row in db.execute("SELECT * FROM users")}
        seen_ids, seen_names, changes = set(), set(), []
        for item in settings:
            if not isinstance(item, dict) or set(item) != {"id", "username", "display_name", "password"}:
                raise ValueError("Each row needs id, username, display_name and password.")
            uid = item["id"]
            if type(uid) is not int or uid not in existing or uid in seen_ids:
                raise ValueError("Keep each existing user ID exactly once.")
            if not all(isinstance(item[key], str) for key in ("username", "display_name", "password")):
                raise ValueError("Username, display name and password must be quoted text.")
            username = item["username"].strip().lower()
            display = item["display_name"].strip()
            password = item["password"]
            if not username or len(username) > 64:
                raise ValueError(f"User ID {uid}: username needs 1-64 characters.")
            if not display or len(display) > 100:
                raise ValueError(f"User ID {uid}: display name needs 1-100 characters.")
            if len(password) > 1024 or (password and password.isspace()):
                raise ValueError(f"User ID {uid}: invalid password length or whitespace-only password.")
            if username in seen_names:
                raise ValueError("Two users cannot have the same username.")
            seen_ids.add(uid)
            seen_names.add(username)
            old = existing[uid]
            password_changed = bool(password) and not hmac.compare_digest(
                password_digest(password, old["salt"], old["iterations"]), old["password_hash"])
            if username != old["username"] or display != old["display_name"] or password_changed:
                changes.append((uid, username, display, password, password_changed))
        if seen_ids != set(existing):
            raise ValueError("Keep all existing user rows and IDs; this tool does not add or delete accounts.")
        if check_only or not changes:
            return {"updated": 0, "pending": len(changes), "backup": None}

        backup_dir = Path(backup_dir)
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone(timedelta(hours=6))).strftime("%Y%m%d_%H%M%S_%f")
        backup = backup_dir / f"accounts_before_{stamp}_{secrets.token_hex(3)}.sqlite3"
        # A separate read connection can snapshot while this connection holds
        # the reserved write lock; no account mutations have happened yet.
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(backup)) as destination:
                source.backup(destination)
                if destination.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise RuntimeError("Backup verification failed; no users changed.")

        occupied = seen_names | {row["username"] for row in existing.values()}
        for uid, username, _, _, _ in changes:
            if username != existing[uid]["username"]:
                temporary = "_cxr_move_" + secrets.token_hex(16)
                while temporary in occupied:
                    temporary = "_cxr_move_" + secrets.token_hex(16)
                occupied.add(temporary)
                db.execute("UPDATE users SET username=? WHERE id=?", (temporary, uid))

        for uid, username, display, password, password_changed in changes:
            if password_changed:
                salt = secrets.token_hex(16)
                db.execute("UPDATE users SET salt=?,password_hash=?,iterations=? WHERE id=?",
                           (salt, password_digest(password, salt), ITERATIONS, uid))
            db.execute("UPDATE users SET username=?,display_name=?,failed_attempts=0,locked_until=0 WHERE id=?",
                       (username, display, uid))
            db.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
        return {"updated": len(changes), "pending": 0, "backup": str(backup)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate settings without changing accounts.")
    args = parser.parse_args()
    try:
        settings = runpy.run_path(str(ROOT / "USER_SETTINGS.py")).get("USERS")
        result = apply_users(settings, ROOT / "data/cxr.sqlite3",
                             ROOT / "backups/account_changes", check_only=args.check)
    except SyntaxError:
        print("USER_SETTINGS.py has a Python syntax error. Check quotes and commas. No accounts changed.")
        return 1
    except (ValueError, OSError, sqlite3.Error, RuntimeError) as exc:
        print(f"Update stopped: {exc}")
        return 1
    if args.check:
        print(f"Settings valid. {result['pending']} account(s) would change. No changes applied.")
    elif result["updated"]:
        print(f"Updated {result['updated']} account(s).")
        print(f"Database backup: {result['backup']}")
        print("Sign in again with your new details. Unchanged accounts were preserved.")
        print("DEMO_CREDENTIALS.txt is the initial credential list; it is not updated by this tool.")
    else:
        print("No changes needed. Edit USER_SETTINGS.py, save it, then run UPDATE_USERS.bat.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
