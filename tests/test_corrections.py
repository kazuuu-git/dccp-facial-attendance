"""Attendance corrections: missed scans and wrong or missing time-outs, asked for by employees, decided by HR."""

import gc
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

from src.dashboard import analytics, export_utils
from src.database import corrections as cr
from src.database.db_manager import AttendanceDatabase

MON, WED = date(2026, 11, 23), date(2026, 11, 25)
NOW = datetime(2026, 12, 1, 9, 0)
HR = "Admin (dashboard)"
PORTAL = "Employee E1 (portal)"


class DbCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db = AttendanceDatabase(db_path=Path(self.temp_dir.name) / "fix.db")
        for emp in ("E1", "E2"):
            self.db.enroll_employee(emp, f"Employee {emp[1]}", np.ones(512, dtype=np.float32), category="Faculty Member")
            # Classes on Mondays and Wednesdays, 8-10 AM.
            self.db.save_employee_schedule(emp, [{"day": "Mon", "start": "08:00", "end": "10:00", "label": "IT 101"},
                                                 {"day": "Wed", "start": "08:00", "end": "10:00", "label": "IT 102"}])
        with self.db._write_transaction() as cursor:
            cursor.execute("UPDATE employees SET created_at = '2026-11-01 08:00:00';")

    def tearDown(self):
        del self.db
        gc.collect()
        self.temp_dir.cleanup()

    def add_log(self, emp, day, time_in, time_out="--"):
        with self.db._write_transaction() as cursor:
            cursor.execute("INSERT INTO logs (employee_id, date, time_in, time_out, spoof_status) "
                           "VALUES (?, ?, ?, ?, 'Passed');", (emp, day.isoformat(), time_in, time_out))
            return cursor.lastrowid

    def results(self, day):
        sessions = analytics.sessions_from_logs(export_utils.fetch_attendance_logs(self.db.db_path))
        employees = export_utils.fetch_enrolled_employees(self.db.db_path)
        comp = analytics.schedule_compliance(sessions, employees[employees["employee_id"] == "E1"],
                                             self.db.list_schedule_rows(), day, day, now=NOW)
        return list(comp["result"])

    def audit(self):
        return [e["action"] for e in self.db.list_audit_log()]

    def notices(self, emp="E1"):
        return [n["text"] for n in self.db.list_notifications(emp, unread_only=False)]


class TestHrFixes(DbCase):
    def test_missing_time_out_fixed_by_hr(self):
        log_id = self.add_log("E1", MON, "07:55:00 AM")
        self.assertEqual(self.results(MON), ["Missing time-out"])
        cid = cr.request_correction(self.db, "E1", cr.TIME_OUT, MON, "Forgot to scan out", HR,
                                    time_out="10:05", log_id=log_id, apply_now=True, now=NOW)
        self.assertEqual(self.results(MON), ["On time"])
        c = cr.list_corrections(self.db)[0]
        self.assertEqual((c["id"], c["status"], c["old_time_out"], c["decided_by"]), (cid, cr.APPROVED, "--", HR))
        self.assertEqual(cr.sessions_on(self.db, "E1", MON)[0]["time_out_manual"], 1)
        self.assertEqual(self.audit()[:2], ["CORRECTION_APPLIED", "CORRECTION_REQUESTED"])
        self.assertIn("HR corrected your attendance: time-out 10:05 AM on Nov 23", self.notices()[0])

        sessions = analytics.sessions_from_logs(export_utils.fetch_attendance_logs(self.db.db_path))
        dtr = analytics.daily_time_record(sessions, sessions.iloc[:0].reindex(columns=analytics.COMPLIANCE_COLUMNS),
                                          "E1", 2026, 11)
        row = dtr[dtr["Day"] == 23].iloc[0]
        self.assertEqual((row["AM Arrival"], row["AM Departure"]), ("07:55", "10:05" + analytics.MANUAL_MARK))
        logs = export_utils.fetch_attendance_logs(self.db.db_path)
        self.assertEqual(list(logs["entry"]), ["HR: time-out fixed"])

    def test_missed_day_added_by_hr(self):
        self.assertEqual(self.results(WED), [analytics.RESULT_ABSENT])
        cr.request_correction(self.db, "E1", cr.ADD_SESSION, WED, "Scanner was off (power outage)", HR,
                              time_in="07:50", time_out="10:00", apply_now=True, now=NOW)
        self.assertEqual(self.results(WED), ["On time"])
        logs = export_utils.fetch_attendance_logs(self.db.db_path)
        self.assertEqual(list(logs["entry"]), ["HR: added"])
        self.assertEqual(cr.list_corrections(self.db)[0]["log_id"], int(logs["log_id"].iloc[0]))

    def test_checks(self):
        log_id = self.add_log("E1", MON, "07:55:00 AM")
        self.add_log("E1", MON, "01:00:00 PM", "02:00:00 PM")
        other = self.add_log("E2", MON, "07:58:00 AM")
        bad = [
            dict(kind=cr.TIME_OUT, day=MON, log_id=log_id, time_out="07:00"),          # before the time-in
            dict(kind=cr.TIME_OUT, day=MON, log_id=log_id, time_out="13:30"),          # after the next time-in
            dict(kind=cr.TIME_OUT, day=MON, log_id=other, time_out="10:00"),           # someone else's scan
            dict(kind=cr.TIME_OUT, day=MON, log_id=log_id),                            # no time
            dict(kind=cr.ADD_SESSION, day=MON, time_in="13:30", time_out="15:00"),     # overlaps 1-2 PM
            dict(kind=cr.ADD_SESSION, day=MON, time_in="11:00", time_out="10:00"),     # out before in
            dict(kind=cr.ADD_SESSION, day=date(2026, 12, 2), time_in="08:00"),         # future
            dict(kind=cr.ADD_SESSION, day=WED, time_in="8 o'clock"),                   # not a time
            dict(kind="DELETE", day=WED, time_in="08:00"),
        ]
        for args in bad:
            with self.subTest(**args), self.assertRaises(ValueError):
                cr.request_correction(self.db, "E1", reason="Scanner was off", requested_by=HR, apply_now=True,
                                      now=NOW, **args)
        with self.assertRaises(ValueError):
            cr.request_correction(self.db, "E1", cr.ADD_SESSION, WED, "", HR, time_in="08:00", apply_now=True, now=NOW)
        with self.assertRaises(ValueError):
            cr.request_correction(self.db, "NOBODY", cr.ADD_SESSION, WED, "Scanner off", HR, time_in="08:00",
                                  apply_now=True, now=NOW)
        self.assertEqual(cr.list_corrections(self.db), [], "nothing was stored")


class TestRequests(DbCase):
    def test_employee_request_waits_then_is_approved(self):
        cid = cr.request_correction(self.db, "E1", cr.ADD_SESSION, WED, "Scanner could not read my face", PORTAL,
                                    time_in="07:58", time_out="10:02", now=NOW)
        self.assertEqual(self.results(WED), [analytics.RESULT_ABSENT], "nothing changes before HR decides")
        with self.assertRaises(ValueError):
            cr.request_correction(self.db, "E1", cr.ADD_SESSION, WED, "Again", PORTAL, time_in="07:58", now=NOW)
        cr.approve_correction(self.db, cid, actor=HR, note="Checked with the guard's logbook", now=NOW)
        self.assertEqual(self.results(WED), ["On time"])
        self.assertIn("HR approved your correction request", self.notices()[0])
        self.assertIn("in 7:58 AM, out 10:02 AM on Nov 25", self.notices()[0])
        with self.assertRaises(ValueError):
            cr.approve_correction(self.db, cid, actor=HR, now=NOW)  # already approved

    def test_approval_is_checked_again(self):
        cid = cr.request_correction(self.db, "E1", cr.ADD_SESSION, WED, "Scanner was off", PORTAL,
                                    time_in="07:58", time_out="10:02", now=NOW)
        self.add_log("E1", WED, "08:30:00 AM", "09:00:00 AM")  # the scanner did record something after all
        with self.assertRaises(ValueError):
            cr.approve_correction(self.db, cid, actor=HR, now=NOW)
        self.assertEqual(cr.list_corrections(self.db)[0]["status"], cr.PENDING)

    def test_decline_and_cancel(self):
        first = cr.request_correction(self.db, "E1", cr.ADD_SESSION, WED, "Scanner was off", PORTAL,
                                      time_in="07:58", now=NOW)
        cr.decline_correction(self.db, first, actor=HR, note="You were on leave")
        self.assertIn("HR declined your correction request", self.notices()[0])
        second = cr.request_correction(self.db, "E1", cr.ADD_SESSION, WED, "Scanner was off", PORTAL,
                                       time_in="07:58", now=NOW)
        with self.assertRaises(ValueError):
            cr.cancel_correction(self.db, second, "E2", actor="Employee E2 (portal)")
        cr.cancel_correction(self.db, second, "E1", actor=PORTAL)
        self.assertEqual([c["status"] for c in cr.list_corrections(self.db)], [cr.CANCELLED, cr.DECLINED])
        self.assertIn("CORRECTION_CANCELLED", self.audit())
        self.assertIn("CORRECTION_DECLINED", self.audit())

    def test_employees_ask_about_the_last_month_only(self):
        old = NOW.date() - timedelta(days=cr.EMPLOYEE_MAX_DAYS_BACK + 1)
        with self.assertRaises(ValueError):
            cr.request_correction(self.db, "E1", cr.ADD_SESSION, old, "Scanner was off", PORTAL, time_in="08:00",
                                  now=NOW)
        cr.request_correction(self.db, "E1", cr.ADD_SESSION, old, "Payroll dispute", HR, time_in="08:00",
                              apply_now=True, now=NOW)

    def test_scanner_closes_a_manual_open_session(self):
        today = datetime.now().date()
        cr.request_correction(self.db, "E1", cr.ADD_SESSION, today, "Scanner was off this morning", HR,
                              time_in="00:01", apply_now=True)
        self.assertEqual(self.db.log_attendance("E1", spoof_detected=False), "TIME_OUT")

    def test_reset_clears_corrections(self):
        cr.request_correction(self.db, "E1", cr.ADD_SESSION, WED, "Scanner was off", PORTAL, time_in="07:58", now=NOW)
        self.db.reset_database(clear_employees=False, clear_logs=True)
        self.assertEqual(cr.list_corrections(self.db), [])


class TestDashboard(unittest.TestCase):
    def test_hr_approves_a_request_on_the_corrections_page(self):
        from src.dashboard import ui_views
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            path = Path(d) / "page.db"
            db = AttendanceDatabase(db_path=path)
            db.enroll_employee("E1", "Employee One", np.ones(512, dtype=np.float32), category="Faculty Member")
            yesterday = datetime.now().date() - timedelta(days=1)
            cid = cr.request_correction(db, "E1", cr.ADD_SESSION, yesterday, "Scanner was off", PORTAL,
                                        time_in="08:00", time_out="09:00")
            self.assertIn(f"correction-{cid}", ui_views.pending_requests(db))
            with mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(path)}):
                app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app_dashboard.py"),
                                        default_timeout=60)
                app.session_state["current_view"] = "Attendance Corrections"
                app.run()
                self.assertEqual(len(app.exception), 0)
                self.assertTrue(any(b.label == "Attendance Corrections (1)" for b in app.sidebar.button))
                app.button(key=f"fix_approve_{cid}").click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertTrue(any("applied" in s.value for s in app.success))
            self.assertEqual(cr.list_corrections(db)[0]["status"], cr.APPROVED)
            self.assertEqual(len(cr.sessions_on(db, "E1", yesterday)), 1)
            del db
            gc.collect()


from tests.test_portal_pages import PortalPagesCase  # noqa: E402  (starts a portal server for this class only)


class TestPortal(PortalPagesCase):
    def test_employee_asks_for_a_fix_and_cancels(self):
        day = date.today() - timedelta(days=1)
        browser = self.sign_in("TEST-N01")
        _, _, page = browser.get(f"/attendance?m={day:%Y-%m}&day={day.isoformat()}")
        self.assertIn("Ask HR to fix it", page)
        form = {"csrf": browser.csrf("/attendance"), "day": day.isoformat(), "what": "add",
                "time_in": "23:00", "time_out": "23:30", "reason": "Scanner could not read my face"}
        status, _, page = browser.post("/attendance", form)
        self.assertEqual(status, 200)
        self.assertIn("sent to HR", page)
        self.assertIn("My correction requests", page)
        mine = cr.list_corrections(self.db, employee_id="TEST-N01")
        self.assertEqual((len(mine), mine[0]["status"], mine[0]["requested_by"]),
                         (1, cr.PENDING, "Employee TEST-N01 (portal)"))
        status, _, page = browser.post("/attendance", dict(form, what="not-a-scan"))
        self.assertIn("Choose what happened", page)
        self.assertEqual(browser.post("/attendance", dict(form, csrf="bad"))[0], 403)
        status, headers, _ = browser.post("/attendance/correction/cancel",
                                          {"csrf": browser.csrf("/attendance"), "id": str(mine[0]["id"])})
        self.assertEqual(status, 303)
        self.assertEqual(cr.list_corrections(self.db, employee_id="TEST-N01")[0]["status"], cr.CANCELLED)


if __name__ == "__main__":
    unittest.main()
