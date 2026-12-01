"""
Tests for src/database/test_data.py (load / clear TEST- data) and its
dashboard buttons. Uses temporary databases only.
"""

import gc
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

from src.dashboard import analytics, export_utils
from src.database import test_data
from src.database.db_manager import AttendanceDatabase

NOW = datetime(2026, 11, 27, 18, 0)  # a Friday evening


class TestDataCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path = Path(self.temp_dir.name) / "testdata.db"
        self.db = AttendanceDatabase(db_path=self.path)
        # A real (non-test) employee with a log, a schedule and a ticket that must survive.
        self.db.enroll_employee("DCCP-1001", "Real Person", np.ones(512, dtype=np.float32), category="Faculty Member")
        self.db.log_attendance("DCCP-1001", spoof_detected=False)
        self.db.save_employee_schedule("DCCP-1001", [{"day": "Mon", "start": "08:00", "end": "09:00"}], None, None)
        self.db.create_ticket("DCCP-1001", {"email": "real@example.edu"})

    def tearDown(self):
        del self.db
        gc.collect()
        self.temp_dir.cleanup()

    def count(self, sql, *args):
        conn = self.db._get_connection()
        try:
            return conn.execute(sql, args).fetchone()[0]
        finally:
            conn.close()

    def load(self):
        return test_data.load_test_data(self.db, actor="Admin (dashboard)", now=NOW)


class TestLoadAndClear(TestDataCase):
    def test_load_creates_employees_schedules_logs_and_tickets(self):
        result = self.load()
        self.assertEqual(result["employees"], 6)
        self.assertEqual(result["schedules"], 6)
        self.assertGreater(result["log_rows"], 200)
        self.assertEqual(result["tickets"], 4)
        self.assertTrue(test_data.has_test_data(self.db))
        source, blocks = self.db.effective_schedule("TEST-F01", date(2026, 11, 28))  # Saturday
        self.assertEqual(source, "custom")
        self.assertEqual([b["label"] for b in blocks], ["MLS 315 (R206)"])
        for emp_id, *_ in test_data.TEST_EMPLOYEES:
            source, blocks = self.db.effective_schedule(emp_id, date(2026, 11, 30))  # Monday
            with self.subTest(emp_id):
                self.assertEqual(source, "custom", "no SAMPLE template placeholders")
                self.assertFalse(any(b["label"].startswith("SAMPLE") for b in blocks))
        self.assertEqual([b["label"] for b in self.db.effective_schedule("TEST-N01", date(2026, 11, 30))[1]],
                         ["Registrar's Office (AM)", "Registrar's Office (PM)"])
        self.assertEqual(self.count("SELECT COUNT(*) FROM logs WHERE date > ? AND employee_id GLOB 'TEST-*'",
                                    NOW.date().isoformat()), 0,
                         "no scans in the future")
        self.assertEqual(self.count("SELECT COUNT(*) FROM employees"), 7)
        actions = [e["action"] for e in self.db.list_audit_log()]
        self.assertIn("TEST_DATA_LOADED", actions)

    def test_generated_data_feeds_analytics_and_alerts(self):
        self.load()
        with mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.path)}):
            logs = export_utils.fetch_attendance_logs()
            employees = export_utils.fetch_enrolled_employees()
        employees = employees[employees["employee_id"].str.startswith("TEST-")]
        comp = analytics.schedule_compliance(analytics.sessions_from_logs(logs), employees,
                                             self.db.list_schedule_rows(), NOW.date() - timedelta(days=29),
                                             NOW.date(), now=NOW)
        results = set(comp["result"])
        for expected in ("On time", "Absent"):
            self.assertIn(expected, results)
        self.assertTrue(any("Late" in r for r in results))
        self.assertTrue(any("Undertime" in r for r in results))
        self.assertTrue(any("Missing time-out" in r for r in results))
        self.assertEqual(comp["date"].min(), NOW.date() - timedelta(days=29), "history covers the whole range")
        alerts = self.db.find_security_alerts()
        self.assertTrue(any(a["employee_id"] == "TEST-N02" for a in alerts), "recent burst raises an alert")

    def test_every_employee_has_every_result(self):
        self.load()
        with mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.path)}):
            logs = export_utils.fetch_attendance_logs()
            employees = export_utils.fetch_enrolled_employees()
        sessions = analytics.sessions_from_logs(logs)
        rows = self.db.list_schedule_rows()
        start = NOW.date() - timedelta(days=29)
        for emp in employees[employees["employee_id"].str.startswith("TEST-")].to_dict("records"):
            one = employees[employees["employee_id"] == emp["employee_id"]]
            comp = analytics.schedule_compliance(sessions, one, rows, start, NOW.date(), now=NOW)
            results = comp["result"]
            with self.subTest(emp["employee_id"]):
                for flag in ("Late", "Undertime", "Missing time-out"):
                    self.assertGreaterEqual(int(results.str.contains(flag).sum()), 2, flag)
                self.assertGreaterEqual(int((results == "Absent").sum()), 2)
                if emp["employee_id"] not in ("TEST-F02", "TEST-N02"):  # the habitual late-comers
                    self.assertGreater(int((results == "On time").sum()), int((results != "On time").sum()),
                                       "mostly on time, so problems stand out")
                days = analytics.dtr_day_statuses(sessions, comp, emp, rows, NOW.year, NOW.month, NOW.date())
                statuses = set(days["status"])
                for status in (analytics.DAY_ON_TIME, analytics.DAY_ISSUE, analytics.DAY_NO_TIME_OUT):
                    self.assertIn(status, statuses)
                self.assertTrue(statuses & {analytics.DAY_ABSENT, analytics.DAY_PART_ABSENT})
                if emp["employee_id"] in ("TEST-N01", "TEST-N02", "TEST-I01", "TEST-F03"):  # 2 blocks every day
                    self.assertIn(analytics.DAY_PART_ABSENT, statuses)
                    self.assertIn(analytics.DAY_ABSENT, statuses)
                if emp["employee_id"] == "TEST-F03":
                    self.assertIn(analytics.DAY_UNSCHEDULED, statuses, "Sunday make-up class")

    def test_random_embeddings_do_not_resemble_each_other(self):
        self.load()
        conn = self.db._get_connection()
        try:
            embs = [np.frombuffer(r[0], dtype=np.float32) for r in
                    conn.execute("SELECT embedding FROM employees WHERE employee_id GLOB 'TEST-*'")]
        finally:
            conn.close()
        sims = [float(a @ b) for i, a in enumerate(embs) for b in embs[i + 1:]]
        self.assertLess(max(abs(s) for s in sims), 0.5, "below the recognition threshold")

    def test_leave_falls_on_working_days(self):
        from src.database.days_off import DaysOff
        for offset in range(7):  # loading on any day of the week
            now = NOW + timedelta(days=offset)
            test_data.load_test_data(self.db, now=now)
            for leave in DaysOff(self.db).list_leave():
                day = date.fromisoformat(leave["start_date"])
                with self.subTest(now=now.date(), employee=leave["employee_id"]):
                    while day <= date.fromisoformat(leave["end_date"]):
                        self.assertTrue(self.db.effective_schedule(leave["employee_id"], day)[1],
                                        f"{day} is a working day")
                        day += timedelta(days=1)

    def test_clear_removes_only_test_data(self):
        self.load()
        removed = test_data.clear_test_data(self.db, actor="Admin (dashboard)")
        self.assertEqual(removed["employees_removed"], 6)
        self.assertFalse(test_data.has_test_data(self.db))
        self.assertEqual(self.count("SELECT COUNT(*) FROM logs WHERE employee_id GLOB 'TEST-*'"), 0)
        self.assertEqual(self.count("SELECT COUNT(*) FROM tickets WHERE employee_id GLOB 'TEST-*'"), 0)
        self.assertEqual(self.count("SELECT COUNT(*) FROM schedule_blocks WHERE owner_id GLOB 'TEST-*'"), 0)
        # The real employee's data is untouched.
        self.assertIsNotNone(self.db.get_employee("DCCP-1001"))
        self.assertEqual(self.count("SELECT COUNT(*) FROM logs WHERE employee_id = 'DCCP-1001'"), 1)
        self.assertEqual(self.count("SELECT COUNT(*) FROM tickets WHERE employee_id = 'DCCP-1001'"), 1)
        self.assertEqual(self.db.effective_schedule("DCCP-1001", date(2026, 11, 23))[0], "custom")
        self.assertGreater(self.count("SELECT COUNT(*) FROM schedule_blocks WHERE owner_type = 'TEMPLATE'"), 0)
        self.assertTrue(self.db.verify_audit_chain()[0])
        self.assertEqual(test_data.clear_test_data(self.db), {k: 0 for k in removed}, "clearing twice is harmless")

    def test_loading_again_replaces_instead_of_duplicating(self):
        first = self.load()
        second = self.load()
        self.assertEqual(first["log_rows"], second["log_rows"])
        self.assertEqual(self.count("SELECT COUNT(*) FROM logs WHERE employee_id GLOB 'TEST-*'"), second["log_rows"])
        self.assertEqual(self.count("SELECT COUNT(*) FROM employees WHERE employee_id GLOB 'TEST-*'"), 6)

    def test_example_tickets_can_be_limited_to_given_employees(self):
        self.load()
        test_data.clear_test_data(self.db)
        self.load()
        tickets = self.db.list_tickets(status="PENDING")
        self.assertEqual({t["employee_id"] for t in tickets if t["employee_id"] == "DCCP-1001"}, {"DCCP-1001"},
                         "the real employee's own request is still there")
        self.assertTrue(all(t["employee_id"].startswith("TEST-") or t["employee_id"] == "DCCP-1001"
                            for t in tickets))


class TestDashboardButtons(TestDataCase):
    def run_app(self, click):
        from streamlit.testing.v1 import AppTest
        with mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.path)}):
            at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app_dashboard.py"), default_timeout=60)
            at.run()
            at.button(key=click).click().run()
        return at

    def test_load_button_opens_schedules_on_the_timetable(self):
        at = self.run_app("load_test_data")
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.session_state["current_view"], "Schedules")
        self.assertTrue(any("Loaded test data" in s.value for s in at.success))
        self.assertTrue(test_data.has_test_data(self.db))

    def test_clear_button_removes_test_data(self):
        test_data.load_test_data(self.db)
        at = self.run_app("clear_test_data")
        self.assertEqual(len(at.exception), 0)
        self.assertFalse(test_data.has_test_data(self.db))
        self.assertIsNotNone(self.db.get_employee("DCCP-1001"))
        self.assertTrue(any("Removed 6 TEST- employees" in i.value for i in at.info))


if __name__ == "__main__":
    unittest.main()
