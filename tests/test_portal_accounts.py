"""
Tests for src/database/portal_accounts.py and the account section of
Manage Personnel. Temporary databases and synthetic employees only.
"""

import gc
import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

from src.database import portal_accounts as pa
from src.database import test_data
from src.database.db_manager import AttendanceDatabase

NOW = datetime(2026, 11, 27, 9, 0)


class AccountCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path = Path(self.temp_dir.name) / "portal.db"
        self.db = AttendanceDatabase(db_path=self.path)
        self.db.enroll_employee("SYN-1", "Alpha Person", np.ones(512, dtype=np.float32), category="Faculty Member")
        self.accounts = pa.PortalAccounts(self.db)

    def tearDown(self):
        del self.db, self.accounts
        gc.collect()
        self.temp_dir.cleanup()

    def stored_hash(self, emp="SYN-1"):
        conn = sqlite3.connect(self.path)
        try:
            return conn.execute("SELECT password_hash FROM portal_accounts WHERE employee_id = ?", (emp,)).fetchone()
        finally:
            conn.close()

    def activate(self, password="NewPass123"):
        temp = self.accounts.create("SYN-1", now=NOW)
        self.accounts.change_password("SYN-1", temp, password, now=NOW)
        return password


class TestPasswords(unittest.TestCase):
    def test_hash_and_verify(self):
        stored = pa.hash_password("Secret123")
        self.assertTrue(stored.startswith("scrypt$"))
        self.assertNotIn("Secret123", stored)
        self.assertTrue(pa.verify_password("Secret123", stored))
        self.assertFalse(pa.verify_password("secret123", stored))
        self.assertNotEqual(stored, pa.hash_password("Secret123"), "salted")
        self.assertFalse(pa.verify_password("x", "not-a-hash"))

    def test_temporary_passwords(self):
        temps = {pa.generate_temp_password() for _ in range(200)}
        self.assertEqual(len(temps), 200)
        for t in temps:
            self.assertRegex(t, r"^[A-Za-z2-9]{4}-[A-Za-z2-9]{4}$")
            self.assertFalse(set(t) & set("0O1lI"), "no look-alike characters")

    def test_password_rules(self):
        self.assertEqual(pa.password_problems("Good1234", "SYN-1"), [])
        self.assertTrue(pa.password_problems("short1"))
        self.assertTrue(pa.password_problems("lettersonly"))
        self.assertTrue(pa.password_problems("12345678"))
        self.assertTrue(pa.password_problems("syn-1abcd9", "SYN-1"), "contains the Employee ID")


class TestAccounts(AccountCase):
    def test_create_shows_temp_once_and_requires_change(self):
        temp = self.accounts.create("SYN-1", actor="Admin (dashboard)", now=NOW)
        self.assertEqual(self.accounts.state("SYN-1", now=NOW), pa.STATE_TEMP)
        self.assertNotIn(temp, self.stored_hash()[0])
        self.assertNotIn("password_hash", self.accounts.get("SYN-1"))
        result = self.accounts.authenticate("SYN-1", temp, now=NOW)
        self.assertEqual(result.status, pa.MUST_CHANGE)
        self.assertTrue(result.signed_in)
        with self.assertRaises(ValueError):
            self.accounts.create("SYN-1")
        with self.assertRaises(KeyError):
            self.accounts.create("NOBODY")

    def test_change_password_then_normal_login(self):
        temp = self.accounts.create("SYN-1", now=NOW)
        with self.assertRaisesRegex(ValueError, "current password"):
            self.accounts.change_password("SYN-1", "wrong", "NewPass123", now=NOW)
        with self.assertRaisesRegex(ValueError, "letter and one number"):
            self.accounts.change_password("SYN-1", temp, "abcdefgh", now=NOW)
        self.accounts.change_password("SYN-1", temp, "NewPass123", now=NOW)
        self.assertEqual(self.accounts.state("SYN-1", now=NOW), pa.STATE_ACTIVE)
        self.assertEqual(self.accounts.authenticate("SYN-1", "NewPass123", now=NOW).status, pa.OK)
        self.assertEqual(self.accounts.authenticate("SYN-1", temp, now=NOW).status, pa.INVALID,
                         "the temporary password no longer works")
        self.assertIsNotNone(self.accounts.get("SYN-1")["last_login_at"])

    def test_unknown_id_and_wrong_password_look_the_same(self):
        self.activate()
        self.assertEqual(self.accounts.authenticate("NOBODY", "x", now=NOW).status, pa.INVALID)
        self.assertEqual(self.accounts.authenticate("SYN-1", "x", now=NOW).status, pa.INVALID)
        self.assertEqual(self.accounts.authenticate("", "", now=NOW).status, pa.INVALID)

    def test_lock_after_repeated_wrong_passwords(self):
        password = self.activate()
        for _ in range(pa.MAX_FAILED_ATTEMPTS - 1):
            self.assertEqual(self.accounts.authenticate("SYN-1", "wrong", now=NOW).status, pa.INVALID)
        locked = self.accounts.authenticate("SYN-1", "wrong", now=NOW)
        self.assertEqual(locked.status, pa.LOCKED)
        self.assertEqual(self.accounts.authenticate("SYN-1", password, now=NOW).status, pa.LOCKED,
                         "even the right password is refused while locked")
        self.assertEqual(self.accounts.state("SYN-1", now=NOW), pa.STATE_LOCKED)
        later = NOW + timedelta(minutes=pa.LOCK_MINUTES + 1)
        self.assertEqual(self.accounts.authenticate("SYN-1", password, now=later).status, pa.OK)
        actions = [e["action"] for e in self.db.list_audit_log()]
        self.assertIn("PORTAL_ACCOUNT_LOCKED", actions)

    def test_reset_unlocks_and_requires_change(self):
        self.activate()
        for _ in range(pa.MAX_FAILED_ATTEMPTS):
            self.accounts.authenticate("SYN-1", "wrong", now=NOW)
        temp = self.accounts.reset_password("SYN-1", actor="Admin (dashboard)", now=NOW)
        self.assertEqual(self.accounts.authenticate("SYN-1", temp, now=NOW).status, pa.MUST_CHANGE)
        with self.assertRaises(KeyError):
            self.accounts.reset_password("NOBODY")

    def test_temporary_password_expires(self):
        temp = self.accounts.create("SYN-1", now=NOW)
        later = NOW + timedelta(hours=pa.TEMP_PASSWORD_HOURS + 1)
        self.assertEqual(self.accounts.state("SYN-1", now=later), pa.STATE_EXPIRED)
        self.assertEqual(self.accounts.authenticate("SYN-1", temp, now=later).status, pa.EXPIRED)
        with self.assertRaisesRegex(ValueError, "expired"):
            self.accounts.change_password("SYN-1", temp, "NewPass123", now=later)

    def test_disable_and_enable(self):
        password = self.activate()
        self.accounts.set_disabled("SYN-1", True, actor="Admin (dashboard)")
        self.assertEqual(self.accounts.state("SYN-1"), pa.STATE_DISABLED)
        self.assertEqual(self.accounts.authenticate("SYN-1", password).status, pa.DISABLED)
        self.assertEqual(self.accounts.authenticate("SYN-1", "wrong").status, pa.INVALID,
                         "a wrong password does not reveal that the account is disabled")
        self.accounts.set_disabled("SYN-1", False, actor="Admin (dashboard)")
        self.assertEqual(self.accounts.authenticate("SYN-1", password).status, pa.OK)

    def test_audit_entries_never_contain_passwords(self):
        temp = self.accounts.create("SYN-1", actor="Admin (dashboard)", now=NOW)
        self.accounts.change_password("SYN-1", temp, "NewPass123", now=NOW)
        temp2 = self.accounts.reset_password("SYN-1", actor="Admin (dashboard)", now=NOW)
        entries = self.db.list_audit_log()
        text = json.dumps(entries, default=str)
        for secret in (temp, temp2, "NewPass123"):
            self.assertNotIn(secret, text)
        actions = [e["action"] for e in entries]
        for action in ("PORTAL_ACCOUNT_CREATED", "PORTAL_PASSWORD_CHANGED", "PORTAL_PASSWORD_RESET"):
            self.assertIn(action, actions)
        changed = next(e for e in entries if e["action"] == "PORTAL_PASSWORD_CHANGED")
        self.assertEqual(changed["actor"], "Employee SYN-1 (portal)")
        self.assertTrue(self.db.verify_audit_chain()[0])

    def test_account_removed_with_employee_and_test_data(self):
        self.accounts.create("SYN-1")
        self.db.delete_employee("SYN-1")
        self.assertIsNone(self.accounts.get("SYN-1"))
        test_data.load_test_data(self.db)
        self.assertIsNotNone(self.accounts.get("TEST-F01"), "Load Test Data creates test accounts")
        test_data.clear_test_data(self.db)
        self.assertIsNone(self.accounts.get("TEST-F01"))


class TestManagePersonnelSection(AccountCase):
    def run_page(self, click=None):
        from streamlit.testing.v1 import AppTest
        with mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.path)}):
            at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app_dashboard.py"),
                                   default_timeout=60)
            at.session_state["current_view"] = "Manage Personnel"
            at.run()
            if click:
                at.button(key=click).click().run()
        return at

    def test_create_shows_temporary_password_once(self):
        at = self.run_page(click="portal_create_SYN-1")
        self.assertEqual(len(at.exception), 0)
        codes = [c.value for c in at.code]
        self.assertEqual(len(codes), 1)
        self.assertRegex(codes[0], r"^[A-Za-z2-9]{4}-[A-Za-z2-9]{4}$")
        self.assertEqual(self.accounts.authenticate("SYN-1", codes[0]).status, pa.MUST_CHANGE)
        at.run()
        self.assertEqual(len(at.code), 0, "not shown again")

    def test_roster_shows_account_state(self):
        at = self.run_page()
        roster = at.dataframe[0].value
        self.assertEqual(roster.loc[roster["employee_id"] == "SYN-1", "portal"].iloc[0], pa.STATE_NONE)


if __name__ == "__main__":
    unittest.main()
