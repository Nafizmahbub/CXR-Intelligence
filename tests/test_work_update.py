import io
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sqlite3
import tempfile
import time
import types
import unittest
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest
from backend import accounts
from backend.ranking import load_ranking, model_label


class WorkUpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(dir=ROOT / 'tests')
        cls.env = patch.dict(os.environ, {'CXR_DATABASE_PATH': str(Path(cls.temp.name)/'test.sqlite3')})
        cls.env.start()
        cls.credentials = Path(cls.temp.name)/'credentials.txt'
        assert accounts.seed_demo_users(cls.credentials) == 10
        cls.passwords = dict(line.split('\t') for line in cls.credentials.read_text(encoding='utf-8').splitlines() if '\t' in line)

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.temp.cleanup()

    def test_accounts_are_hashed_and_seed_is_idempotent(self):
        self.assertEqual(accounts.seed_demo_users(self.credentials), 0)
        with sqlite3.connect(accounts.database_path()) as db:
            rows = db.execute('SELECT username,password_hash,salt FROM users').fetchall()
        self.assertEqual(len(rows), 10)
        self.assertEqual(len({r[2] for r in rows}), 10)
        for username, digest, _ in rows:
            self.assertNotEqual(digest, self.passwords[username])

    def test_authentication_expiry_revocation_and_sql_input(self):
        self.assertIsNone(accounts.authenticate("' OR 1=1 --", 'anything'))
        self.assertIsNone(accounts.authenticate('demo02', 'wrong'))
        token = accounts.authenticate('demo02', self.passwords['demo02'])
        self.assertEqual(accounts.current_user(token)['username'], 'demo02')
        accounts.logout(token)
        self.assertIsNone(accounts.current_user(token))
        token = accounts.authenticate('demo02', self.passwords['demo02'])
        with patch('backend.accounts.time.time', return_value=time.time()+accounts.SESSION_SECONDS+1):
            self.assertIsNone(accounts.current_user(token))

    def test_repeated_failures_lock_account(self):
        for _ in range(5):
            self.assertIsNone(accounts.authenticate('demo03', 'wrong'))
        self.assertIsNone(accounts.authenticate('demo03', self.passwords['demo03']))
        with patch('backend.accounts.time.time', return_value=time.time()+301):
            self.assertIsNotNone(accounts.authenticate('demo03', self.passwords['demo03']))

    def test_rank_labels_fail_closed(self):
        path = Path(self.temp.name)/'ranking.json'
        names = ['a','b','c','Original Baseline']
        path.write_text('{', encoding='utf-8')
        self.assertEqual(load_ranking(names,path), {})
        exports = {'a':['one','two','three','four'], 'b':['one','two','two','two'], 'c':['one']*4}
        def write_exports():
            for name, predictions in exports.items():
                with (path.parent/f'{name}.csv').open('w',newline='',encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(['report_id','reference_report','generated_report'])
                    writer.writerows((i,f'reference {i}',p) for i,p in enumerate(predictions))
        write_exports()
        config = dict(status='pending',basis='report_diversity',prediction_files={n:f'{n}.csv' for n in exports})
        path.write_text(json.dumps(config))
        self.assertEqual(load_ranking(names,path), {})
        config['status']='verified'
        path.write_text(json.dumps(config))
        ranks = load_ranking(names,path)
        self.assertEqual([model_label(n,ranks) for n in names[:3]], ['a — Best Model','b — 2nd Best','c — 3rd Best'])
        exports['b']=['one']*4
        write_exports()
        self.assertEqual(load_ranking(names,path)['b'],'2nd Best (tie)')
        self.assertEqual(load_ranking(names,path)['c'],'2nd Best (tie)')
        exports['c']=['one']*3
        write_exports()
        self.assertEqual(load_ranking(names,path),{})

    def test_ui_login_generation_upload_change_and_logout(self):
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.file_uploader), 0)
        app.text_input(key='login_username').set_value('demo01')
        app.text_input(key='login_password').set_value('incorrect')
        app.button[0].click().run()
        self.assertTrue(app.error)
        app.text_input(key='login_username').set_value('demo01')
        app.text_input(key='login_password').set_value(self.passwords['demo01'])
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.file_uploader), 1)
        app.selectbox(key='selected_architecture').select('DenseNet121 + Qwen-3B').run()
        app.button(key='generate_report').click().run()
        self.assertIn('Please upload', app.error[0].value)
        data = io.BytesIO()
        Image.new('RGB',(20,20), 'gray').save(data,format='PNG')
        app.file_uploader(key='xray_upload').upload('test.png',data.getvalue()).run()
        fake = types.ModuleType('backend.report_generator')
        fake.generate_report = lambda image: 'Test report <script>alert(1)</script>\nSecond line.'
        with patch.dict('sys.modules', {'backend.report_generator': fake}):
            app.button(key='generate_report').click().run()
        self.assertFalse(app.exception)
        markup = '\n'.join(x.value for x in app.markdown)
        self.assertIn('&lt;script&gt;', markup)
        self.assertIn('report-text', markup)
        self.assertIn('Second line.', markup)
        app.radio(key='appearance_mode').set_value('🌙 Dark Mode').run()
        self.assertFalse(app.exception)
        app.file_uploader(key='xray_upload').clear().run()
        self.assertEqual(app.session_state.reports_by_model, {})
        token = app.session_state.login_token
        app.button(key='logout').click().run()
        self.assertFalse(app.exception)
        self.assertIsNone(accounts.current_user(token))
        self.assertEqual(len(app.file_uploader), 0)
        app.text_input(key='login_username').set_value('demo04')
        app.text_input(key='login_password').set_value(self.passwords['demo04'])
        app.button[0].click().run()
        self.assertEqual(app.session_state.reports_by_model, {})
        self.assertFalse(app.exception)


if __name__ == '__main__':
    unittest.main(verbosity=2)
