"""Administration operations. Authorization is checked inside each transaction."""
from contextlib import closing, contextmanager
import hashlib
import json
import re
import secrets
import sqlite3
import time

from backend import accounts
from backend.model_catalog import MODELS, HYBRID, checkpoint_status
from backend.secret_storage import protect, unprotect


def initialize_schema(db):
    # Called by accounts.initialize, including on databases created before admin support.
    columns = {r[1] for r in db.execute('PRAGMA table_info(users)')}
    if 'role' not in columns:
        db.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user' CHECK(role IN ('user','admin'))")
    if 'is_active' not in columns:
        db.execute('ALTER TABLE users ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1 CHECK(is_active IN (0,1))')
    for sql in [
        'CREATE TABLE IF NOT EXISTS admin_audit (id INTEGER PRIMARY KEY, at REAL NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL, target TEXT NOT NULL, details TEXT NOT NULL)',
        "CREATE TABLE IF NOT EXISTS model_settings (model TEXT PRIMARY KEY, enabled INTEGER NOT NULL CHECK(enabled IN (0,1)))",
        'CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)',
        'CREATE TABLE IF NOT EXISTS inference_events (id INTEGER PRIMARY KEY, at REAL NOT NULL, user_id INTEGER NOT NULL REFERENCES users(id), model TEXT NOT NULL, status TEXT NOT NULL, duration REAL, error TEXT NOT NULL DEFAULT \'\')',
        'CREATE INDEX IF NOT EXISTS inference_events_at ON inference_events(at)',
    ]:
        db.execute(sql)


def _user(db, token, admin=False):
    if not isinstance(token, str) or not token:
        raise PermissionError('Please sign in again.')
    row = db.execute('''SELECT u.id,u.username,u.display_name,u.role FROM sessions s
        JOIN users u ON u.id=s.user_id WHERE s.token_hash=? AND s.expires_at>?
        AND u.is_active=1''', (hashlib.sha256(token.encode()).hexdigest(), time.time())).fetchone()
    if row is None:
        raise PermissionError('Your session has ended. Please sign in again.')
    if admin and row['role'] != 'admin':
        raise PermissionError('Administrator access is required.')
    return dict(row)


@contextmanager
def authorized(token, *, admin=True, write=False):
    with closing(accounts.connect()) as db, db:
        if write:
            db.execute('BEGIN IMMEDIATE')
        actor = _user(db, token, admin)
        yield db, actor


def require_admin(token):
    with authorized(token) as (_, actor):
        return actor


def _audit(db, actor, action, target, details=''):
    db.execute('INSERT INTO admin_audit(at,actor,action,target,details) VALUES(?,?,?,?,?)',
               (time.time(), actor['username'], action, str(target), details))


def _password(password):
    if not isinstance(password, str) or not 8 <= len(password) <= 1024 or password.isspace():
        raise ValueError('Use a password between 8 and 1024 characters.')


def _display(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 100:
        raise ValueError('Display name must contain 1–100 characters.')
    return value.strip()


def _role(value):
    if value not in ('user', 'admin'):
        raise ValueError('Choose User or Admin.')
    return value


def list_users(token):
    with authorized(token) as (db, _):
        return [dict(r) for r in db.execute('''SELECT id,username,display_name,role,is_active,
            failed_attempts,locked_until FROM users ORDER BY username''')]


def create_user(token, username, display_name, password, role='user'):
    with authorized(token, write=True) as (db, actor):
        if not isinstance(username, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_.-]{0,63}', username.strip().lower()):
            raise ValueError('Username: 1–64 letters, numbers, dots, underscores or hyphens.')
        username = username.strip().lower()
        display_name = _display(display_name)
        _password(password)
        _role(role)
        salt = secrets.token_hex(16)
        try:
            cursor = db.execute('''INSERT INTO users(username,display_name,salt,password_hash,iterations,role)
                VALUES(?,?,?,?,?,?)''', (username, display_name, salt,
                accounts.password_digest(password, salt), accounts.ITERATIONS, role))
        except sqlite3.IntegrityError as exc:
            raise ValueError('That username already exists.') from exc
        _audit(db, actor, 'Create user', username, f'Role: {role}')
        return cursor.lastrowid


def _target(db, uid):
    if type(uid) is not int:
        raise ValueError('Choose a valid user.')
    row = db.execute('SELECT * FROM users WHERE id=?', (uid,)).fetchone()
    if row is None:
        raise ValueError('User no longer exists.')
    return row


def update_user(token, uid, display_name, role, is_active):
    with authorized(token, write=True) as (db, actor):
        old = _target(db, uid)
        display_name = _display(display_name)
        _role(role)
        if type(is_active) is not bool:
            raise ValueError('Invalid account status.')
        removing_admin = old['role'] == 'admin' and old['is_active'] and (role != 'admin' or not is_active)
        if removing_admin and db.execute("SELECT COUNT(*) FROM users WHERE role='admin' AND is_active=1").fetchone()[0] <= 1:
            raise ValueError('Keep at least one active administrator.')
        if uid == actor['id'] and (not is_active or role != 'admin'):
            raise ValueError('Another administrator must change your own access.')
        db.execute('UPDATE users SET display_name=?,role=?,is_active=? WHERE id=?',
                   (display_name, role, int(is_active), uid))
        access_changed = role != old['role'] or int(is_active) != old['is_active']
        if access_changed:
            db.execute('DELETE FROM sessions WHERE user_id=?', (uid,))
        _audit(db, actor, 'Update user', old['username'],
               f'Role: {role}; active: {is_active}; sessions revoked: {access_changed}')


def reset_password(token, uid, password):
    with authorized(token, write=True) as (db, actor):
        target = _target(db, uid)
        _password(password)
        salt = secrets.token_hex(16)
        db.execute('UPDATE users SET salt=?,password_hash=?,iterations=?,failed_attempts=0,locked_until=0 WHERE id=?',
                   (salt, accounts.password_digest(password, salt), accounts.ITERATIONS, uid))
        db.execute('DELETE FROM sessions WHERE user_id=?', (uid,))
        _audit(db, actor, 'Reset password', target['username'], 'All sessions revoked')


def unlock_user(token, uid):
    with authorized(token, write=True) as (db, actor):
        target = _target(db, uid)
        db.execute('UPDATE users SET failed_attempts=0,locked_until=0 WHERE id=?', (uid,))
        _audit(db, actor, 'Unlock account', target['username'])


def revoke_sessions(token, uid):
    with authorized(token, write=True) as (db, actor):
        target = _target(db, uid)
        count = db.execute('DELETE FROM sessions WHERE user_id=?', (uid,)).rowcount
        _audit(db, actor, 'Revoke sessions', target['username'], f'{count} session(s)')


def list_sessions(token):
    with authorized(token) as (db, _):
        # Never expose tokens or their hashes to the browser.
        return [dict(r) for r in db.execute('''SELECT u.username,u.display_name,u.role,s.expires_at
            FROM sessions s JOIN users u ON u.id=s.user_id
            WHERE s.expires_at>? AND u.is_active=1 ORDER BY s.expires_at DESC''', (time.time(),))]


def enabled_models(token):
    with authorized(token, admin=False) as (db, _):
        disabled = {r[0] for r in db.execute('SELECT model FROM model_settings WHERE enabled=0')}
        return [m for m in MODELS if m not in disabled]


def set_model_enabled(token, model, enabled):
    with authorized(token, write=True) as (db, actor):
        if model not in MODELS or type(enabled) is not bool:
            raise ValueError('Invalid model setting.')
        db.execute('INSERT INTO model_settings VALUES(?,?) ON CONFLICT(model) DO UPDATE SET enabled=excluded.enabled',
                   (model, int(enabled)))
        _audit(db, actor, 'Enable model' if enabled else 'Disable model', model)


def models_overview(token):
    require_admin(token)
    enabled = enabled_models(token)
    return [{'Model': m, 'Enabled': m in enabled,
             'Execution': 'Kaggle GPU' if m == HYBRID else 'Local CPU',
             'Checkpoint status': checkpoint_status(m)} for m in MODELS]


def _setting(db, key, default=''):
    row = db.execute('SELECT value FROM app_settings WHERE key=?', (key,)).fetchone()
    return row[0] if row else default


def _put(db, key, value):
    db.execute('INSERT INTO app_settings VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value', (key, value))


def gpu_status(token):
    with authorized(token, admin=False) as (db, actor):
        has_password = bool(_setting(db, 'gpu_password'))
        url = _setting(db, 'gpu_url')
        result = {'configured': bool(url and has_password)}
        if actor['role'] == 'admin':
            result.update(url=url, has_password=has_password,
                          last_test=_setting(db, 'gpu_test', 'Not tested'))
        return result


def save_gpu(token, url, password=''):
    from backend.model3_kaggle_live_bridge import URL_RE
    with authorized(token, write=True) as (db, actor):
        if not isinstance(url, str) or not URL_RE.fullmatch(url.strip()):
            raise ValueError('Enter the HTTPS Gradio or ngrok share URL from Kaggle.')
        if not isinstance(password, str) or len(password) > 1024:
            raise ValueError('Invalid session password.')
        url = url.strip().rstrip('/')
        if not password.strip() and (url != _setting(db, 'gpu_url') or not _setting(db, 'gpu_password')):
            raise ValueError('Enter the session password for this connection.')
        if password.strip():
            _put(db, 'gpu_password', protect(password.strip()))
        _put(db, 'gpu_url', url)
        _put(db, 'gpu_test', 'Not tested since last save')
        _audit(db, actor, 'Save GPU connection', 'Hybrid model', 'Connection details updated')


def clear_gpu(token):
    with authorized(token, write=True) as (db, actor):
        db.execute("DELETE FROM app_settings WHERE key IN ('gpu_url','gpu_password','gpu_test')")
        _audit(db, actor, 'Disconnect GPU', 'Hybrid model')


def gpu_credentials(token):
    # Server-side only. Call immediately before inference; never bind to UI/session state.
    with authorized(token, admin=False) as (db, _):
        url, password = _setting(db, 'gpu_url'), _setting(db, 'gpu_password')
        if not url or not password:
            raise ValueError('The GPU connection is not configured. Ask an administrator to connect Kaggle.')
        return url, unprotect(password)


def test_gpu(token):
    require_admin(token)
    url, password = gpu_credentials(token)
    from gradio_client import Client
    client = None
    try:
        client = Client(url, auth=('cxr', password), verbose=False, httpx_kwargs={'timeout': 15.0},
                        headers={'ngrok-skip-browser-warning': '1'})
        api = client.view_api(return_format='dict', print_info=False)
        if not isinstance(api, dict) or '/predict' not in api.get('named_endpoints', {}):
            raise ValueError('Prediction endpoint missing.')
        message = 'Reachable: authentication and /predict verified (no inference run)'
        ok = True
    except Exception:
        message = 'Connection failed: check the URL, password and running Kaggle notebook'
        ok = False
    finally:
        if client is not None:
            close = getattr(client, 'close', None)
            if close:
                try:
                    close()
                except Exception:
                    pass
    with authorized(token, write=True) as (db, actor):
        # Do not mark newly replaced credentials as tested by an earlier network result.
        saved = _setting(db, 'gpu_password')
        if _setting(db, 'gpu_url') == url and saved and unprotect(saved) == password:
            _put(db, 'gpu_test', f'{message}; checked at {time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}')
        _audit(db, actor, 'Test GPU connection', 'Hybrid model', message)
    return ok, message


def start_inference(token, model):
    with authorized(token, admin=False, write=True) as (db, actor):
        if model not in MODELS:
            raise ValueError('Choose an available model.')
        row = db.execute('SELECT enabled FROM model_settings WHERE model=?', (model,)).fetchone()
        if row is not None and not row[0]:
            raise ValueError('This model has been disabled by an administrator.')
        return db.execute("INSERT INTO inference_events(at,user_id,model,status) VALUES(?,?,?,'running')",
                          (time.time(), actor['id'], model)).lastrowid


def safe_error(error):
    """Store useful categories only, never raw remote responses, URLs or report text."""
    text = str(error).lower()
    for words, message in [
        (('ram', 'memory'), 'Insufficient available memory'),
        (('another report',), 'Another inference request is running'),
        (('checkpoint',), 'Checkpoint unavailable or invalid'),
        (('kaggle', 'gpu', 'gradio', 'connection'), 'GPU connection or inference failed'),
        (('empty',), 'The model returned an empty report'),
        (('session', 'sign in', 'access'), 'Session or access ended'),
        (('disabled',), 'Model disabled'),
    ]:
        if any(word in text for word in words):
            return message
    return 'Model processing failed'


def finish_inference(event_id, duration, error=None):
    # Internal completion can still be recorded if the user was revoked mid-inference.
    with closing(accounts.connect()) as db, db:
        db.execute("UPDATE inference_events SET status=?,duration=?,error=? WHERE id=? AND status='running'",
                   ('failed' if error else 'success', max(0, duration), safe_error(error) if error else '', event_id))


def activity(token, kind='inference'):
    with authorized(token) as (db, _):
        if kind == 'inference':
            return [dict(r) for r in db.execute('''SELECT e.at,u.username,e.model,e.status,e.duration,e.error
                FROM inference_events e JOIN users u ON u.id=e.user_id ORDER BY e.id DESC LIMIT 500''')]
        if kind == 'admin':
            return [dict(r) for r in db.execute('SELECT at,actor,action,target,details FROM admin_audit ORDER BY id DESC LIMIT 500')]
        raise ValueError('Invalid log category.')


def overview(token):
    with authorized(token) as (db, _):
        counts = {r[0]: r[1] for r in db.execute('SELECT status,COUNT(*) FROM inference_events GROUP BY status')}
        return {'users': db.execute('SELECT COUNT(*) FROM users').fetchone()[0],
                'active_users': db.execute('SELECT COUNT(*) FROM users WHERE is_active=1').fetchone()[0],
                'sessions': db.execute('SELECT COUNT(*) FROM sessions s JOIN users u ON u.id=s.user_id WHERE expires_at>? AND u.is_active=1', (time.time(),)).fetchone()[0],
                'requests': sum(counts.values()), 'success': counts.get('success', 0),
                'failed': counts.get('failed', 0)}
