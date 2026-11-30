"""Daily backups, backup before reset, and restore."""

import gc
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

from src.database import backup
from src.database.db_manager import AttendanceDatabase


class TestBackups(unittest.TestCase):
    def setUp(self):
        # A folder name with a space, like "Program Files" or OneDrive paths.
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.temp_dir.name) / "my data"
        self.db = AttendanceDatabase(db_path=self.root / "attendance.db")
        self.db.enroll_employee("E1", "Employee One", np.ones(512, dtype=np.float32), category="Faculty Member")

    def tearDown(self):
        del self.db
        gc.collect()
        self.temp_dir.cleanup()

    def employees(self, db=None):
        return [e["employee_id"] for e in (db or self.db).list_employees()]

    def test_daily_backup_once_a_day(self):
        now = datetime(2026, 12, 1, 7, 0)
        first = backup.auto_backup_if_due(self.db, now=now)
        self.assertTrue(first.exists())
        self.assertEqual(first.parent, self.root / "backups")
        self.assertIsNone(backup.auto_backup_if_due(self.db, now=now + timedelta(hours=5)), "already done today")
        self.assertIsNotNone(backup.auto_backup_if_due(self.db, now=now + timedelta(days=1)))
        listed = backup.list_backups(self.db)
        self.assertEqual([b["reason"] for b in listed], ["Daily (automatic)"] * 2)
        self.assertEqual(listed[0]["created"], now + timedelta(days=1), "newest first")
        ok, details = backup.check_backup(first)
        self.assertTrue(ok)
        self.assertIn("1 employee", details)

    def test_old_backups_are_pruned(self):
        start = datetime(2026, 1, 1, 7, 0)
        for i in range(backup.KEEP_BACKUPS + 4):
            backup.create_backup(self.db, reason="daily", now=start + timedelta(days=i))
        listed = backup.list_backups(self.db)
        self.assertEqual(len(listed), backup.KEEP_BACKUPS)
        self.assertEqual(listed[-1]["created"], start + timedelta(days=4), "the oldest four were deleted")

    def test_same_second_does_not_overwrite(self):
        now = datetime(2026, 12, 1, 7, 0)
        a = backup.create_backup(self.db, reason="manual", now=now)
        b = backup.create_backup(self.db, reason="manual", now=now)
        self.assertNotEqual(a, b)
        self.assertEqual(len(backup.list_backups(self.db)), 2)

    def test_restore_brings_data_back_and_can_be_undone(self):
        saved = backup.create_backup(self.db, reason="before-reset", actor="HR")
        self.db.reset_database(actor="HR")
        self.assertEqual(self.employees(), [])
        safety = backup.restore_backup(self.db, saved.name, actor="HR")
        self.assertEqual(self.employees(), ["E1"])
        self.assertTrue(safety.name.endswith("_before-restore.db"))
        self.assertTrue(backup.check_backup(safety)[1].startswith("0 employee"), "the emptied state is kept too")
        restored_log = self.db.list_audit_log()
        self.assertEqual([e["action"] for e in restored_log], ["DATABASE_RESTORED", "EMPLOYEE_ENROLLED"],
                         "the audit log is as it was in the backup, plus the restore")
        self.assertEqual(restored_log[0]["details"]["safety_backup"], safety.name)
        old = AttendanceDatabase(db_path=safety)
        self.assertIn("DATABASE_RESET", [e["action"] for e in old.list_audit_log()],
                      "later entries are kept in the before-restore backup")
        del old
        ok, _, _ = self.db.verify_audit_chain()
        self.assertTrue(ok, "the restored audit log is still a valid chain")

    def test_restore_adds_tables_missing_from_older_backups(self):
        saved = backup.create_backup(self.db, reason="manual")
        import sqlite3
        conn = sqlite3.connect(saved)
        conn.execute("DROP TABLE holidays;")
        conn.commit()
        conn.close()
        backup.restore_backup(self.db, saved.name)
        from src.database.days_off import DaysOff
        self.assertEqual(DaysOff(self.db).list_holidays(), [])

    def test_restore_refuses_bad_files_and_other_paths(self):
        folder = backup.backup_dir(self.db)
        folder.mkdir(parents=True, exist_ok=True)
        bad = folder / "attendance_20261201_070000_manual.db"
        bad.write_bytes(b"not a database")
        with self.assertRaises(ValueError):
            backup.restore_backup(self.db, bad.name)
        with self.assertRaises(KeyError):
            backup.restore_backup(self.db, "../attendance.db")
        self.assertEqual(self.employees(), ["E1"], "nothing changed")

    def test_backup_dir_can_be_another_drive(self):
        other = Path(self.temp_dir.name) / "usb"
        with mock.patch.dict(os.environ, {"DCCP_BACKUP_DIR": str(other)}):
            path = backup.create_backup(self.db, reason="manual")
        self.assertEqual(path.parent, other)


if __name__ == "__main__":
    unittest.main()
