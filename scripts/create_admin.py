"""Create the first administrator in an empty database; never replace accounts."""
from contextlib import closing
from getpass import getpass
from pathlib import Path
import re
import secrets
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import accounts


def create_first_admin(username, display_name, password):
    username = username.strip().lower()
    display_name = display_name.strip()
    if not re.fullmatch(r'[a-z0-9][a-z0-9_.-]{0,63}', username):
        raise ValueError('Username: 1-64 letters, numbers, dots, underscores or hyphens.')
    if not 1 <= len(display_name) <= 100:
        raise ValueError('Display name: 1-100 characters.')
    if not 8 <= len(password) <= 1024 or password.isspace():
        raise ValueError('Password: 8-1024 characters; not whitespace only.')
    # Refuse any populated database before initialization/migrations.
    path = accounts.database_path().resolve()
    if path.exists():
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='users'").fetchone():
                if db.execute('SELECT COUNT(*) FROM users').fetchone()[0]:
                    raise ValueError('Accounts already exist. Use the Admin panel; no accounts changed.')
    accounts.initialize()
    with closing(accounts.connect()) as db, db:
        db.execute('BEGIN IMMEDIATE')
        if db.execute('SELECT COUNT(*) FROM users').fetchone()[0]:
            raise ValueError('Accounts already exist. No accounts changed.')
        salt = secrets.token_hex(16)
        db.execute('''INSERT INTO users
            (username,display_name,salt,password_hash,iterations,role)
            VALUES(?,?,?,?,?,'admin')''',
            (username, display_name, salt, accounts.password_digest(password, salt), accounts.ITERATIONS))


def main():
    try:
        username = input('First admin username: ')
        display = input('Display name: ')
        password = getpass('Password (8-1024 characters): ')
        if password != getpass('Confirm password: '):
            raise ValueError('Passwords do not match.')
        create_first_admin(username, display, password)
    except (ValueError, sqlite3.Error, OSError) as exc:
        print(f'Setup stopped: {exc}')
        return 1
    except (EOFError, KeyboardInterrupt):
        print('\nSetup cancelled.')
        return 1
    print('Administrator created. Sign in through the website.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
