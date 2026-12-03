"""Holidays and leave: stored, decided and audited, and never counted as Absent."""

import gc
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.dashboard import analytics, predictive
from src.dashboard.dtr_calendar import month_calendar_html
from src.database import days_off as do
from src.database.db_manager import AttendanceDatabase
from tests.test_schedules import EMPLOYEES, ROWS

MON = date(2026, 11, 23)  # F1 has two classes every Monday (tests/test_schedules.py)


class DbCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db = AttendanceDatabase(db_path=Path(self.temp_dir.name) / "days_off.db")
        self.db.enroll_employee("E1", "Employee One", np.ones(512, dtype=np.float32), category="Faculty Member")
        self.db.enroll_employee("E2", "Employee Two", np.ones(512, dtype=np.float32), category="Faculty Member")
        self.off = do.DaysOff(self.db)

    def tearDown(self):
        del self.off, self.db
        gc.collect()
        self.temp_dir.cleanup()

    def actions(self):
        return [e["action"] for e in self.db.list_audit_log()]


class TestStorage(DbCase):
    def test_holidays_add_rename_remove(self):
        self.off.add_holiday("2026-12-25", "Christmas Day", actor="HR")
        self.off.add_holiday(date(2026, 12, 25), "  Christmas   Day (no classes) ", actor="HR")
        self.assertEqual(self.off.list_holidays(), [{"day": "2026-12-25", "name": "Christmas Day (no classes)"}])
        self.assertEqual(self.off.list_holidays("2026-01-01", "2026-12-24"), [])
        self.assertTrue(self.off.remove_holiday("2026-12-25", actor="HR"))
        self.assertFalse(self.off.remove_holiday("2026-12-25", actor="HR"))
        self.assertEqual(self.actions().count("HOLIDAY_ADDED"), 1)
        self.assertIn("HOLIDAY_UPDATED", self.actions())
        self.assertIn("HOLIDAY_REMOVED", self.actions())
        for bad in ("", "x" * 81):
            with self.assertRaises(ValueError):
                self.off.add_holiday("2026-12-25", bad)
        with self.assertRaises(ValueError):
            self.off.add_holiday("25/12/2026", "Christmas")

    def test_leave_used_per_year_counts_emergencies(self):
        self.assertIn(do.EMERGENCY_LEAVE, do.LEAVE_TYPES)
        for start, end, kind in (("2026-03-02", "2026-03-03", do.EMERGENCY_LEAVE),
                                 ("2026-05-04", "2026-05-04", do.EMERGENCY_LEAVE),
                                 ("2026-12-30", "2027-01-02", "Vacation leave")):
            self.off.request_leave("E1", start, end, kind, reason="x", submitted_by="HR", approved_by="HR",
                                   today=date(2026, 1, 1))
        self.off.request_leave("E2", "2026-06-01", "2026-06-01", do.EMERGENCY_LEAVE, reason="x",
                               submitted_by="Employee E2 (portal)", today=date(2026, 1, 1))  # still pending
        used = self.off.leave_used(2026)
        self.assertEqual(len(used), 1, "pending leave is not counted")
        e1 = used[0]
        self.assertEqual((e1["times"][do.EMERGENCY_LEAVE], e1["days"][do.EMERGENCY_LEAVE]), (2, 3))
        self.assertEqual((e1["days"]["Vacation leave"], e1["total_days"]), (2, 5), "only the days inside 2026")
        self.assertEqual(self.off.leave_used(2027)[0]["days"], {"Vacation leave": 2})

    def test_leave_request_and_decisions(self):
        today = date(2026, 12, 1)
        lid = self.off.request_leave("E1", "2026-12-07", "2026-12-09", "Sick leave", reason="Flu",
                                     submitted_by="Employee E1 (portal)", today=today)
        row = self.off.list_leave(employee_id="E1")[0]
        self.assertEqual((row["status"], row["days"], row["employee_name"]), ("PENDING", 3, "Employee One"))
        self.assertEqual(self.off.days_off_map("2026-12-01", "2026-12-31"), {}, "pending leave excuses nothing")
        self.off.approve_leave(lid, actor="HR", note="Get well")
        days = self.off.days_off_map("2026-12-08", "2026-12-31")
        self.assertEqual(sorted(k[1].day for k in days), [8, 9], "clipped to the range asked for")
        self.assertEqual(days[("E1", date(2026, 12, 8))], ("On leave", "Sick leave"))
        with self.assertRaises(ValueError):
            self.off.reject_leave(lid, actor="HR")
        with self.assertRaises(ValueError):
            self.off.cancel_leave(lid, actor="E1", employee_id="E1"), "employees cannot cancel approved leave"
        self.off.cancel_leave(lid, actor="HR")
        self.assertEqual(self.off.days_off_map("2026-12-01", "2026-12-31"), {})
        for action in ("LEAVE_REQUESTED", "LEAVE_APPROVED", "LEAVE_CANCELLED"):
            self.assertIn(action, self.actions())
        ok, _, _ = self.db.verify_audit_chain()
        self.assertTrue(ok)

    def test_leave_rules(self):
        today = date(2026, 12, 1)
        ask = lambda emp="E1", s="2026-12-07", e="2026-12-07", t="Vacation leave", r="Trip", **kw: \
            self.off.request_leave(emp, s, e, t, reason=r, today=today, **kw)
        ask()
        with self.assertRaisesRegex(ValueError, "overlap"):
            ask(s="2026-12-06", e="2026-12-08")
        ask(emp="E2")  # another employee on the same day is fine
        for kwargs in ({"s": "2026-12-10", "e": "2026-12-09"}, {"t": "Holiday"}, {"r": "  "},
                       {"s": "2026-12-10", "e": "2027-03-01"}, {"s": "2026-10-01", "e": "2026-10-01"},
                       {"r": "x" * 301}):
            with self.subTest(kwargs), self.assertRaises(ValueError):
                ask(**kwargs)
        with self.assertRaises(KeyError):
            ask(emp="NOPE", s="2026-12-20", e="2026-12-20")
        lid = ask(s="2026-10-01", e="2026-10-01", approved_by="HR")
        self.assertEqual(self.off.list_leave(status="APPROVED")[0]["id"], lid, "HR can record past leave")

    def test_employee_can_only_cancel_own_pending_request(self):
        lid = self.off.request_leave("E1", "2026-12-07", "2026-12-07", "Other", reason="Errand",
                                     today=date(2026, 12, 1))
        with self.assertRaises(KeyError):
            self.off.cancel_leave(lid, actor="E2", employee_id="E2")
        self.off.cancel_leave(lid, actor="E1", employee_id="E1")
        self.assertEqual(self.off.list_leave()[0]["status"], "CANCELLED")

    def test_reset_everything_clears_leave_but_keeps_holidays(self):
        self.off.add_holiday("2026-12-25", "Christmas Day")
        self.off.request_leave("E1", "2026-12-07", "2026-12-07", "Other", reason="Errand", today=date(2026, 12, 1))
        self.db.reset_database()
        self.assertEqual(self.off.list_leave(), [])
        self.assertEqual(len(self.off.list_holidays()), 1)


class TestAttendance(unittest.TestCase):
    """F1 (tests/test_schedules.py) has a 7:30 and a 3:30 class on Mondays."""

    def compliance(self, days_off, start=MON, end=MON, scans=()):
        logs = pd.DataFrame([dict(employee_id="F1", full_name="Faculty One", category="Faculty Member",
                                  date=d.isoformat(), time_in=i, time_out=o, spoof_status="Passed")
                             for d, i, o in scans],
                            columns=["employee_id", "full_name", "category", "date", "time_in", "time_out",
                                     "spoof_status"])
        sessions = analytics.sessions_from_logs(logs)
        comp = analytics.schedule_compliance(sessions, EMPLOYEES, ROWS, start, end,
                                             now=datetime(2026, 11, 30, 23, 0), days_off=days_off)
        return sessions, comp

    def test_no_scans_is_absent_unless_excused(self):
        _, comp = self.compliance(None)
        self.assertEqual(list(comp["result"]), ["Absent", "Absent"])
        for off in ({MON: ("Holiday", "Founding Day")}, {("F1", MON): ("On leave", "Sick leave")}):
            with self.subTest(off):
                _, comp = self.compliance(off)
                self.assertTrue(comp.empty, "excused blocks are not counted at all")
        _, comp = self.compliance({("SOMEONE-ELSE", MON): ("On leave", "Sick leave")})
        self.assertEqual(len(comp), 2, "leave only excuses that employee")

    def test_percentages_ignore_excused_days(self):
        nov30 = MON + timedelta(days=7)
        scans = [(nov30, "07:25:00 AM", "08:55:00 AM"), (nov30, "03:25:00 PM", "05:02:00 PM")]
        _, comp = self.compliance(None, MON, nov30, scans)
        self.assertEqual(analytics.period_kpis(comp, pd.DataFrame())["attendance_pct"], 50.0)
        _, comp = self.compliance({("F1", MON): ("On leave", "Vacation leave")}, MON, nov30, scans)
        self.assertEqual(analytics.period_kpis(comp, pd.DataFrame())["attendance_pct"], 100.0)
        self.assertNotIn("Absent", set(analytics.employee_scorecard(comp, pd.DataFrame())["Absent"].astype(str))
                         - {"0"})

    def test_calendar_and_dtr_show_the_day_off(self):
        off = {MON: ("Holiday", "Founding Day"), ("F1", MON + timedelta(days=7)): ("On leave", "Sick leave")}
        sessions, comp = self.compliance(off, date(2026, 11, 1), date(2026, 11, 30))
        employee = EMPLOYEES.assign(created_at="2026-11-01 08:00:00").iloc[0].to_dict()
        days = analytics.dtr_day_statuses(sessions, comp, employee, ROWS, 2026, 11, date(2026, 11, 30), days_off=off)
        by_day = {r["date"].day: r for r in days.to_dict("records")}
        self.assertEqual((by_day[23]["status"], by_day[23]["details"]), (analytics.DAY_HOLIDAY, ["Founding Day"]))
        self.assertEqual(by_day[30]["status"], analytics.DAY_LEAVE)
        self.assertEqual(by_day[16]["status"], analytics.DAY_ABSENT, "other Mondays are unchanged")
        html = month_calendar_html(days, 2026, 11)
        self.assertIn("Holiday: Founding Day", html)
        self.assertIn("On leave: Sick leave", html)
        dtr = analytics.daily_time_record(sessions, comp, "F1", 2026, 11, days_off=off)
        self.assertEqual(dtr[dtr["Day"] == 23].iloc[0]["AM Arrival"], "FOUNDING DAY")
        self.assertEqual(dtr[dtr["Day"] == 30].iloc[0]["AM Arrival"], "ON LEAVE")

    def test_forecast_skips_days_off(self):
        model = {"trained": True, "_params": (0.0, np.zeros(len(predictive.FEATURE_KEYS)),
                                              np.zeros(len(predictive.FEATURE_KEYS)),
                                              np.ones(len(predictive.FEATURE_KEYS)))}
        kwargs = dict(from_date=MON, horizon_days=1, now=datetime(2026, 11, 23, 0, 0))
        empty = pd.DataFrame(columns=analytics.COMPLIANCE_COLUMNS)
        self.assertEqual(len(predictive.predict_upcoming_lateness(model, empty, EMPLOYEES, ROWS, **kwargs)), 2)
        self.assertEqual(len(predictive.predict_upcoming_lateness(
            model, empty, EMPLOYEES, ROWS, days_off={MON: ("Holiday", "x")}, **kwargs)), 0)


class TestRegularHolidays(unittest.TestCase):
    def test_moving_dates(self):
        h = dict((n, d) for d, n in do.ph_regular_holidays(2026))
        self.assertEqual(h["Maundy Thursday"], date(2026, 4, 2))
        self.assertEqual(h["Good Friday"], date(2026, 4, 3))
        self.assertEqual(h["National Heroes Day"], date(2026, 8, 31))
        h = dict((n, d) for d, n in do.ph_regular_holidays(2027))
        self.assertEqual(h["Good Friday"], date(2027, 3, 26))
        self.assertEqual(h["National Heroes Day"], date(2027, 8, 30))
        self.assertEqual(len(do.ph_regular_holidays(2026)), 10)


if __name__ == "__main__":
    unittest.main()
