from contextlib import closing
import copy
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import accounts
from scripts.update_users import apply_users


class UpdateUsersTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "tests")
        self.db = Path(self.temp.name) / "accounts.sqlite3"
        self.backups = Path(self.temp.name) / "backups"
        self.env = patch.dict(os.environ, {"CXR_DATABASE_PATH": str(self.db)})
        self.env.start()
        accounts.initialize()
        self.settings = [
            {"id": 1, "username": "alpha", "display_name": "Alpha", "password": ""},
            {"id": 2, "username": "beta", "display_name": "Beta", "password": ""},
        ]
        with closing(sqlite3.connect(self.db)) as db, db:
            for row in self.settings:
                salt = "12" * 16
                db.execute("INSERT INTO users(id,username,display_name,salt,password_hash,iterations) VALUES(?,?,?,?,?,?)",
                           (row["id"], row["username"], row["display_name"], salt,
                            accounts.password_digest("old-test-password", salt), accounts.ITERATIONS))

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def test_blank_and_check_only_do_not_change_accounts(self):
        token = accounts.authenticate("alpha", "old-test-password")
        self.assertEqual(apply_users(self.settings, self.db, self.backups)["updated"], 0)
        self.settings[0]["password"] = "new-test-password"
        self.assertEqual(apply_users(self.settings, self.db, self.backups, check_only=True)["pending"], 1)
        self.assertIsNotNone(accounts.current_user(token))
        self.assertFalse(self.backups.exists())

    def test_update_hash_backup_and_session_isolation(self):
        token_a = accounts.authenticate("alpha", "old-test-password")
        token_b = accounts.authenticate("beta", "old-test-password")
        self.settings[0].update(username=" Nafiz ", display_name="Nafiz", password="new-test-password")
        result = apply_users(self.settings, self.db, self.backups)
        self.assertEqual(result["updated"], 1)
        self.assertIsNone(accounts.current_user(token_a))
        self.assertIsNotNone(accounts.current_user(token_b))
        self.assertIsNone(accounts.authenticate("nafiz", "old-test-password"))
        token = accounts.authenticate("nafiz", "new-test-password")
        self.assertEqual(accounts.current_user(token)["id"], 1)
        with closing(sqlite3.connect(result["backup"])) as before:
            self.assertEqual(before.execute("SELECT username FROM users WHERE id=1").fetchone()[0], "alpha")
        with closing(sqlite3.connect(self.db)) as after:
            row = after.execute("SELECT password_hash,salt FROM users WHERE id=1").fetchone()
            self.assertNotEqual(row[0], "new-test-password")
            self.assertNotEqual(row[1], "12"*16)
            self.assertEqual(after.execute("SELECT count(*) FROM users").fetchone()[0], 2)
        self.assertEqual(apply_users(self.settings, self.db, self.backups)["updated"], 0)
        self.assertIsNotNone(accounts.current_user(token))

    def test_invalid_batch_leaves_every_account_unchanged(self):
        bad = copy.deepcopy(self.settings)
        bad[0]["password"] = "would-change"
        bad[1]["username"] = " ALPHA "
        with self.assertRaises(ValueError):
            apply_users(bad, self.db, self.backups)
        self.assertIsNotNone(accounts.authenticate("alpha", "old-test-password"))
        self.assertFalse(self.backups.exists())

    def test_username_swap_preserves_ids_and_passwords(self):
        self.settings[0]["username"] = "beta"
        self.settings[1]["username"] = "alpha"
        self.assertEqual(apply_users(self.settings, self.db, self.backups)["updated"], 2)
        token = accounts.authenticate("beta", "old-test-password")
        self.assertEqual(accounts.current_user(token)["id"], 1)

    def test_removed_id_is_rejected(self):
        with self.assertRaises(ValueError):
            apply_users(self.settings[:1], self.db, self.backups)
        self.assertFalse(self.backups.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
