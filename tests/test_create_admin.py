"""Fresh installation setup, using temporary databases only."""
from contextlib import closing
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from backend import accounts
from scripts.create_admin import create_first_admin


class FirstAdminTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'fresh.sqlite3'
        env = patch.dict(os.environ, {'CXR_DATABASE_PATH': str(self.path)})
        env.start()
        self.addCleanup(env.stop)

    def test_fresh_account_can_authenticate_as_admin(self):
        create_first_admin('Research.Admin', 'Research Admin', 'Example-test-password')
        token = accounts.authenticate('research.admin', 'Example-test-password')
        self.assertEqual(accounts.current_user(token)['role'], 'admin')
        with closing(accounts.connect()) as db:
            row = db.execute('SELECT salt,password_hash FROM users').fetchone()
            self.assertNotEqual(row['password_hash'], 'Example-test-password')
            self.assertEqual(row['password_hash'], accounts.password_digest('Example-test-password', row['salt']))

    def test_existing_database_is_not_changed(self):
        create_first_admin('owner', 'Owner', 'Example-test-password')
        before = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'already exist'):
            create_first_admin('another', 'Another', 'Different-test-password')
        self.assertEqual(before, self.path.read_bytes())

    def test_invalid_input_does_not_create_database(self):
        for username, display, password in [('bad name', 'Name', '12345678'),
                                             ('owner', '', '12345678'),
                                             ('owner', 'Owner', 'short')]:
            with self.assertRaises(ValueError):
                create_first_admin(username, display, password)
        self.assertFalse(self.path.exists())


if __name__ == '__main__':
    unittest.main()
