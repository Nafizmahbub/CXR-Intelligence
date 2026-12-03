"""Admin permissions and workflows. Uses disposable databases, never real accounts."""
from contextlib import closing
import io
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image
from streamlit.testing.v1 import AppTest
from backend import accounts, admin_service as service
from backend.model_catalog import MODELS, HYBRID
from backend.inference_service import run
from backend.secret_storage import protect, unprotect


class AdminTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {'CXR_DATABASE_PATH': str(Path(self.temp.name) / 'test.sqlite3')})
        self.env.start()
        accounts.initialize()
        salt = 'ab' * 16
        self.password = 'Test-password-26'
        with closing(accounts.connect()) as db, db:
            db.execute('''INSERT INTO users(username,display_name,salt,password_hash,iterations,role)
                VALUES(?,?,?,?,?,'admin')''', ('owner', 'Owner', salt, accounts.password_digest(self.password, salt), accounts.ITERATIONS))
        self.admin = accounts.authenticate('owner', self.password)
        self.uid = service.create_user(self.admin, 'reader', 'Reader', self.password)
        self.user = accounts.authenticate('reader', self.password)

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def test_migration_preserves_credentials_and_is_idempotent(self):
        with closing(accounts.connect()) as db:
            before = [tuple(r) for r in db.execute('SELECT username,salt,password_hash FROM users')]
        accounts.initialize()
        accounts.initialize()
        with closing(accounts.connect()) as db:
            self.assertEqual(before, [tuple(r) for r in db.execute('SELECT username,salt,password_hash FROM users')])
        self.assertIsNotNone(accounts.current_user(self.user))

    def test_old_schema_migrates_without_resetting_passwords(self):
        other = Path(self.temp.name) / 'legacy.sqlite3'
        with closing(sqlite3.connect(other)) as db, db:
            db.executescript('''CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL,salt TEXT NOT NULL,password_hash TEXT NOT NULL,iterations INTEGER NOT NULL,
                failed_attempts INTEGER NOT NULL DEFAULT 0,locked_until REAL NOT NULL DEFAULT 0);''')
            db.execute('INSERT INTO users(username,display_name,salt,password_hash,iterations) VALUES(?,?,?,?,?)',
                       ('legacy', 'Legacy', 'cd' * 16, accounts.password_digest(self.password, 'cd' * 16), accounts.ITERATIONS))
        with patch.dict(os.environ, {'CXR_DATABASE_PATH': str(other)}):
            accounts.initialize()
            session = accounts.authenticate('legacy', self.password)
            self.assertEqual(accounts.current_user(session)['role'], 'user')

    def test_user_and_revoked_admin_cannot_call_privileged_operations(self):
        calls = [lambda t: service.list_users(t), lambda t: service.list_sessions(t),
                 lambda t: service.create_user(t, 'attacker', 'Attacker', self.password, 'admin'),
                 lambda t: service.update_user(t, self.uid, 'Reader', 'admin', True),
                 lambda t: service.reset_password(t, self.uid, self.password),
                 lambda t: service.unlock_user(t, self.uid), lambda t: service.revoke_sessions(t, self.uid),
                 lambda t: service.set_model_enabled(t, MODELS[1], False),
                 lambda t: service.save_gpu(t, 'https://test.gradio.live', 'secret-value'),
                 lambda t: service.clear_gpu(t), lambda t: service.test_gpu(t),
                 lambda t: service.activity(t), lambda t: service.overview(t)]
        for call in calls:
            with self.assertRaises(PermissionError):
                call(self.user)
        accounts.logout(self.admin)
        for call in calls:
            with self.assertRaises(PermissionError):
                call(self.admin)

    def test_deactivation_revokes_sessions_and_reactivation_allows_login(self):
        service.update_user(self.admin, self.uid, 'Reader', 'user', False)
        self.assertIsNone(accounts.current_user(self.user))
        self.assertIsNone(accounts.authenticate('reader', self.password))
        with self.assertRaises(PermissionError):
            service.start_inference(self.user, MODELS[1])
        service.update_user(self.admin, self.uid, 'Reader', 'user', True)
        self.assertIsNotNone(accounts.authenticate('reader', self.password))

    def test_last_admin_and_self_access_protection(self):
        owner = accounts.current_user(self.admin)['id']
        for role, active in [('user', True), ('admin', False)]:
            with self.assertRaises(ValueError):
                service.update_user(self.admin, owner, 'Owner', role, active)
        service.update_user(self.admin, self.uid, 'Reader', 'admin', True)
        self.assertIsNone(accounts.current_user(self.user))
        second = accounts.authenticate('reader', self.password)
        service.update_user(second, owner, 'Owner', 'user', True)
        self.assertIsNone(accounts.current_user(self.admin))

    def test_password_reset_and_session_revocation(self):
        service.reset_password(self.admin, self.uid, 'Replacement-password')
        self.assertIsNone(accounts.current_user(self.user))
        self.assertIsNone(accounts.authenticate('reader', self.password))
        new_session = accounts.authenticate('reader', 'Replacement-password')
        self.assertIsNotNone(new_session)
        service.revoke_sessions(self.admin, self.uid)
        self.assertIsNone(accounts.current_user(new_session))
        self.assertNotIn('Replacement-password', str(service.activity(self.admin, 'admin')))

    def test_account_validation_and_unlock(self):
        with self.assertRaises(ValueError):
            service.create_user(self.admin, 'reader', 'Duplicate', self.password)
        with self.assertRaises(ValueError):
            service.create_user(self.admin, 'new', 'New', 'short')
        with self.assertRaises(ValueError):
            service.update_user(self.admin, self.uid, 'Reader', 'superuser', True)
        for _ in range(5):
            accounts.authenticate('reader', 'wrong')
        self.assertIsNone(accounts.authenticate('reader', self.password))
        service.unlock_user(self.admin, self.uid)
        self.assertIsNotNone(accounts.authenticate('reader', self.password))

    def test_disabled_models_cannot_be_run_with_stale_selection(self):
        service.set_model_enabled(self.admin, MODELS[6], False)
        self.assertNotIn(MODELS[6], service.enabled_models(self.user))
        with self.assertRaises(ValueError):
            run(self.user, MODELS[6], Image.new('RGB', (10, 10)))
        service.set_model_enabled(self.admin, MODELS[6], True)
        self.assertIn(MODELS[6], service.enabled_models(self.user))

    def test_gpu_secret_encryption_and_visibility(self):
        secret = 'test-gpu-private-password'
        self.assertEqual(unprotect(protect(secret)), secret)
        service.save_gpu(self.admin, 'https://test.gradio.live', secret)
        self.assertEqual(service.gpu_credentials(self.user), ('https://test.gradio.live', secret))
        self.assertEqual(service.gpu_status(self.user), {'configured': True})
        self.assertNotIn(secret, str(service.gpu_status(self.admin)))
        with closing(accounts.connect()) as db:
            self.assertNotIn(secret, str([tuple(r) for r in db.execute('SELECT * FROM app_settings')]))
        self.assertNotIn(secret, str(service.activity(self.admin, 'admin')))
        for url in ['http://localhost:8501', 'https://test.gradio.live.evil.com', 'https://test.gradio.live/path']:
            with self.assertRaises(ValueError):
                service.save_gpu(self.admin, url, secret)
        with self.assertRaises(ValueError):
            service.save_gpu(self.admin, 'https://different.gradio.live', '')
        service.clear_gpu(self.admin)
        self.assertFalse(service.gpu_status(self.user)['configured'])

    def test_inference_logs_success_failure_and_never_report_text(self):
        fake = types.ModuleType('backend.report_generator')
        fake.generate_report = lambda img: 'Private sample report'
        with patch.dict('sys.modules', {'backend.report_generator': fake}):
            self.assertEqual(run(self.user, MODELS[6], Image.new('RGB', (10, 10))), 'Private sample report')
        def fail(img):
            raise RuntimeError('GPU password=secret https://private.gradio.live')
        fake.generate_report = fail
        with patch.dict('sys.modules', {'backend.report_generator': fake}), self.assertRaises(RuntimeError):
            run(self.user, MODELS[6], Image.new('RGB', (10, 10)))
        rows = service.activity(self.admin)
        self.assertEqual([r['status'] for r in rows], ['failed', 'success'])
        self.assertTrue(all(r['duration'] >= 0 for r in rows))
        self.assertNotIn('Private sample report', str(rows))
        self.assertNotIn('password=', str(rows))
        self.assertNotIn('gradio.live', str(rows))

    def test_revoked_mid_inference_cannot_receive_results(self):
        fake = types.ModuleType('backend.report_generator')
        def finish(img):
            service.revoke_sessions(self.admin, self.uid)
            return 'Private report'
        fake.generate_report = finish
        with patch.dict('sys.modules', {'backend.report_generator': fake}), self.assertRaises(PermissionError):
            run(self.user, MODELS[6], Image.new('RGB', (10, 10)))

    def test_admin_pages_and_account_creation_in_ui(self):
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30)
        app.session_state['login_token'] = self.admin
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, 'Admin overview')
        for page in ['users', 'models', 'gpu', 'activity', 'workspace']:
            app.switch_page(f'app_pages/{page}.py').run()
            self.assertFalse(app.exception, page)
        app.switch_page('app_pages/users.py').run()
        app.text_input(key='admin_new_username').set_value('newperson')
        app.text_input(key='admin_new_display').set_value('New Person')
        app.text_input(key='admin_new_password').set_value(self.password)
        app.text_input(key='admin_new_confirm').set_value(self.password)
        app.button(key='FormSubmitter:admin_create_user-Create account').click().run()
        self.assertFalse(app.exception)
        self.assertIsNotNone(accounts.authenticate('newperson', self.password))
        app.selectbox(key='admin_target_user').select(self.uid).run()
        app.checkbox(key=f'admin_active_{self.uid}').uncheck()
        app.checkbox(key=f'admin_confirm_access_{self.uid}').check()
        app.button(key=f'FormSubmitter:admin_edit_{self.uid}-Save account').click().run()
        self.assertFalse(app.exception)
        self.assertIsNone(accounts.current_user(self.user))

    def test_user_workspace_hides_admin_settings_and_gpu_secrets(self):
        service.save_gpu(self.admin, 'https://shared.gradio.live', 'shared-secret')
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30)
        app.session_state['login_token'] = self.user
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.file_uploader), 1)
        app.selectbox(key='selected_architecture').select(HYBRID).run()
        self.assertFalse(app.exception)
        self.assertNotIn('model3_gpu_password', [e.key for e in app.text_input])
        service.revoke_sessions(self.admin, self.uid)
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.file_uploader), 0)


    def test_personal_gpu_routing_does_not_change_shared_settings(self):
        service.save_gpu(self.admin, 'https://shared.gradio.live', 'shared-secret')
        image = Image.new('RGB', (10, 10))
        with patch('backend.model3_kaggle_live_bridge.generate_remote_model3_report', return_value='Report') as remote:
            self.assertEqual(run(self.user, HYBRID, image,
                                 gpu_connection=(' https://personal.gradio.live/ ', ' personal-secret ')), 'Report')
            self.assertEqual(remote.call_args.args[1:], ('https://personal.gradio.live', 'personal-secret'))
            self.assertEqual(run(self.user, HYBRID, image), 'Report')
            self.assertEqual(remote.call_args.args[1:], ('https://shared.gradio.live', 'shared-secret'))
        self.assertEqual(service.gpu_credentials(self.user), ('https://shared.gradio.live', 'shared-secret'))
        self.assertNotIn('personal-secret', str(service.activity(self.admin)))
        with closing(accounts.connect()) as db:
            self.assertNotIn('personal', str([tuple(r) for r in db.execute('SELECT * FROM app_settings')]))

    def test_personal_gpu_validation_and_access_controls(self):
        image = Image.new('RGB', (10, 10))
        own = ('https://personal.gradio.live', 'personal-secret')
        with patch('backend.model3_kaggle_live_bridge.generate_remote_model3_report', return_value='Report') as remote:
            self.assertEqual(run(self.user, HYBRID, image, gpu_connection=own), 'Report')
            remote.reset_mock()
            for connection in [('', ''), ('http://localhost:8501', 'secret'),
                               ('https://test.gradio.live.evil.com', 'secret'),
                               ('https://test.gradio.live', ''), ('https://test.gradio.live', 'x' * 1025)]:
                with self.assertRaises(ValueError):
                    run(self.user, HYBRID, image, gpu_connection=connection)
            remote.assert_not_called()
            service.set_model_enabled(self.admin, HYBRID, False)
            with self.assertRaises(ValueError):
                run(self.user, HYBRID, image, gpu_connection=own)
            service.set_model_enabled(self.admin, HYBRID, True)
            service.revoke_sessions(self.admin, self.uid)
            with self.assertRaises(PermissionError):
                run(self.user, HYBRID, image, gpu_connection=own)
            remote.assert_not_called()

    def test_personal_gpu_ui_is_session_scoped_and_cleared_on_logout(self):
        service.save_gpu(self.admin, 'https://shared.gradio.live', 'shared-secret')
        first = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30)
        first.session_state['login_token'] = self.user
        first.run().selectbox(key='selected_architecture').select(HYBRID).run()
        self.assertFalse(first.toggle(key='model3_use_personal_gpu').value)
        first.toggle(key='model3_use_personal_gpu').set_value(True).run()
        first.text_input(key='model3_gpu_url').set_value('https://personal.gradio.live')
        first.text_input(key='model3_gpu_password').set_value('personal-secret').run()
        self.assertFalse(first.exception)
        self.assertEqual(first.text_input(key='model3_gpu_password').proto.type, 1)
        first.selectbox(key='selected_architecture').select(MODELS[1]).run()
        first.selectbox(key='selected_architecture').select(HYBRID).run()
        self.assertEqual(first.text_input(key='model3_gpu_password').value, 'personal-secret')
        second = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30)
        second.session_state['login_token'] = self.user
        second.run().selectbox(key='selected_architecture').select(HYBRID).run()
        second.toggle(key='model3_use_personal_gpu').set_value(True).run()
        self.assertEqual(second.text_input(key='model3_gpu_password').value, '')
        self.assertEqual(second.text_input(key='model3_gpu_url').value, '')
        first.button(key='logout').click().run()
        self.assertNotIn('model3_gpu_password', first.session_state)
        self.assertNotIn('model3_gpu_url', first.session_state)
        self.assertFalse(first.exception)


if __name__ == '__main__':
    unittest.main(verbosity=2)
