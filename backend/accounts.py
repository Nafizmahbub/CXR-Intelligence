"""Local accounts with hashed passwords, roles and revocable sessions."""
from contextlib import closing
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import sqlite3
import time

ITERATIONS = 600_000
SESSION_SECONDS = 8 * 60 * 60


def database_path():
    return Path(os.environ.get('CXR_DATABASE_PATH', str(Path(__file__).resolve().parents[1] / 'data' / 'cxr.sqlite3')))


def connect():
    connection = sqlite3.connect(database_path(), timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA foreign_keys = ON')
    return connection


def initialize():
    database_path().parent.mkdir(parents=True, exist_ok=True)
    with closing(connect()) as db, db:
        db.executescript('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL, salt TEXT NOT NULL,
                password_hash TEXT NOT NULL, iterations INTEGER NOT NULL,
                failed_attempts INTEGER NOT NULL DEFAULT 0,
                locked_until REAL NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL
                    REFERENCES users(id), expires_at REAL NOT NULL
            );
        ''')
        db.execute('BEGIN IMMEDIATE')
        from backend.admin_service import initialize_schema
        initialize_schema(db)


def password_digest(password, salt, iterations=ITERATIONS):
    return hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), bytes.fromhex(salt), iterations).hex()


def seed_demo_users(credentials_path):
    """Create missing demo accounts only; never reset existing passwords."""
    initialize()
    credentials_path = Path(credentials_path)
    with closing(connect()) as db, db:
        missing = [f'demo{i:02}' for i in range(1, 11)
                   if not db.execute('SELECT 1 FROM users WHERE username=?', (f'demo{i:02}',)).fetchone()]
        if not missing:
            return 0
        # Exclusive creation prevents silently overwriting an earlier credential list.
        with credentials_path.open('x', encoding='utf-8') as output:
            output.write('CXR Intelligence — local dummy accounts\nKeep this file private. These accounts have identical access.\n\n')
            for username in missing:
                password = secrets.token_urlsafe(12)
                salt = secrets.token_hex(16)
                db.execute('INSERT INTO users(username,display_name,salt,password_hash,iterations) VALUES(?,?,?,?,?)',
                           (username, f'Demo User {int(username[-2:])}', salt, password_digest(password, salt), ITERATIONS))
                output.write(f'{username}\t{password}\n')
        return len(missing)


def authenticate(username, password):
    """Return an opaque session token on success; generic failure otherwise."""
    username = username.strip().lower()
    if len(username) > 64 or not password or len(password) > 1024:
        return None
    now = time.time()
    with closing(connect()) as db, db:
        db.execute('BEGIN IMMEDIATE')
        user = db.execute('SELECT * FROM users WHERE username=?', (username,)).fetchone()
        if user is None:
            password_digest(password, '00' * 16)
            return None
        if not user['is_active'] or user['locked_until'] > now:
            return None
        valid = hmac.compare_digest(password_digest(password, user['salt'], user['iterations']), user['password_hash'])
        if not valid:
            attempts = user['failed_attempts'] + 1
            db.execute('UPDATE users SET failed_attempts=?, locked_until=? WHERE id=?',
                       (0 if attempts >= 5 else attempts, now + 300 if attempts >= 5 else 0, user['id']))
            return None
        db.execute('UPDATE users SET failed_attempts=0, locked_until=0 WHERE id=?', (user['id'],))
        db.execute('DELETE FROM sessions WHERE expires_at <= ?', (now,))
        token = secrets.token_urlsafe(32)
        db.execute('INSERT INTO sessions VALUES(?,?,?)', (hashlib.sha256(token.encode()).hexdigest(), user['id'], now + SESSION_SECONDS))
        return token


def current_user(token):
    if not isinstance(token, str) or not token:
        return None
    with closing(connect()) as db:
        row = db.execute('''SELECT users.id, username, display_name, role FROM sessions
            JOIN users ON users.id=sessions.user_id
            WHERE token_hash=? AND expires_at>? AND users.is_active=1''',
            (hashlib.sha256(token.encode()).hexdigest(), time.time())).fetchone()
        return dict(row) if row else None


def logout(token):
    if token:
        with closing(connect()) as db, db:
            db.execute('DELETE FROM sessions WHERE token_hash=?', (hashlib.sha256(token.encode()).hexdigest(),))
