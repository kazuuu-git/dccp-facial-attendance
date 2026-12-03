"""Lateness policy: 3 lates in a month -> memo -> suspension -> extended suspension, decided by HR."""

import gc
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.dashboard import analytics, dtr_calendar, late_policy as lp
from src.database import days_off as do
from src.database.db_manager import AttendanceDatabase

SETTINGS = {"threshold": 3, "suspension_days": 1, "extended_days": 3, "reset_months": 12,
            "effective_from": date(2026, 1, 1)}
TODAY = date(2026, 11, 30)
NOV = [date(2026, 11, d) for d in (3, 10, 17, 20, 24, 27)]


def action(step, through, status=lp.ACTIVE, emp="E1"):
    return {"employee_id": emp, "step": step, "through_date": through, "status": status}


class TestRule(unittest.TestCase):
    def evaluate(self, lates, actions=(), today=TODAY, **settings):
        return lp.evaluate({"E1": lates}, list(actions), {**SETTINGS, **settings}, today)

    def test_three_lates_in_a_month_is_a_memo(self):
        r = self.evaluate(NOV[:2])
        self.assertEqual(r["pending"], [])
        self.assertEqual([(w["lates"], w["step"]) for w in r["watch"]], [(2, lp.MEMO)], "one late from the limit")
        r = self.evaluate(NOV[:3])
        self.assertEqual([(p["step"], p["late_dates"], p["month"]) for p in r["pending"]],
                         [(lp.MEMO, NOV[:3], "November 2026")])
        self.assertEqual(r["watch"], [])

    def test_months_do_not_add_up_and_old_lates_do_not_count(self):
        oct_nov = [date(2026, 10, 5), date(2026, 10, 6), *NOV[:2]]
        self.assertEqual(self.evaluate(oct_nov)["pending"], [], "2 in October + 2 in November is no offense")
        self.assertEqual(self.evaluate(NOV[:3], effective_from=date(2026, 11, 4))["pending"], [],
                         "lates before the policy started are not counted")
        self.assertEqual(self.evaluate(NOV[:3], today=date(2026, 11, 12))["pending"], [], "future days ignored")

    def test_steps_go_memo_suspension_extended(self):
        memo = action(lp.MEMO, NOV[2])
        r = self.evaluate(NOV, [memo])
        self.assertEqual([(p["step"], p["late_dates"], p["prior"]) for p in r["pending"]],
                         [(lp.SUSPENSION, NOV[3:], 1)], "lates after the memo start a new count")
        r = self.evaluate(NOV + [date(2026, 12, d) for d in (1, 2, 3)],
                          [memo, action(lp.SUSPENSION, NOV[5])], today=date(2026, 12, 4))
        self.assertEqual([p["step"] for p in r["pending"]], [lp.EXTENDED_SUSPENSION])
        r = self.evaluate(NOV + [date(2026, 12, d) for d in (1, 2, 3)],
                          [memo, action(lp.SUSPENSION, NOV[5]), action(lp.EXTENDED_SUSPENSION, date(2026, 12, 3))],
                          today=date(2026, 12, 4))
        self.assertEqual(r["pending"], [], "everything is covered")

    def test_one_pending_offense_at_a_time(self):
        r = self.evaluate(NOV)
        self.assertEqual(len(r["pending"]), 1)
        self.assertEqual((r["pending"][0]["late_dates"], r["pending"][0]["more"]), (NOV[:3], 3))

    def test_excused_and_withdrawn_actions(self):
        r = self.evaluate(NOV, [action(lp.EXCUSED, NOV[2])])
        self.assertEqual([p["step"] for p in r["pending"]], [lp.MEMO], "an excuse covers the lates, not a step")
        r = self.evaluate(NOV[:3], [action(lp.MEMO, NOV[2], status=lp.REVOKED)])
        self.assertEqual([p["late_dates"] for p in r["pending"]], [NOV[:3]], "withdrawn: the lates count again")

    def test_clean_record_after_reset_months(self):
        old = action(lp.MEMO, date(2025, 10, 31))
        settings = {"effective_from": date(2025, 1, 1)}
        self.assertEqual([p["step"] for p in self.evaluate(NOV[:3], [old], **settings)["pending"]], [lp.MEMO])
        self.assertEqual([p["step"] for p in self.evaluate(NOV[:3], [old], reset_months=24, **settings)["pending"]],
                         [lp.SUSPENSION])

    def test_late_days_count_each_day_once(self):
        comp = pd.DataFrame([
            {"employee_id": "E1", "date": NOV[0], "result": "Late"},
            {"employee_id": "E1", "date": NOV[0], "result": "Late, Undertime"},
            {"employee_id": "E1", "date": NOV[1], "result": "On time"},
            {"employee_id": "E2", "date": NOV[1], "result": "Absent"},
        ])
        self.assertEqual(lp.late_days(comp), {"E1": [NOV[0]]})
        self.assertEqual(lp.late_days(pd.DataFrame()), {})

    def test_employee_status_for_the_portal(self):
        s = lp.employee_status(NOV[:2], [], SETTINGS, TODAY)
        self.assertEqual((s["lates"], s["threshold"], s["step"], s["pending"]), (2, 3, "a memo", None))
        s = lp.employee_status([], [action(lp.MEMO, date(2026, 10, 30))], SETTINGS, TODAY)
        self.assertEqual((s["lates"], s["step"]), (0, "a suspension"), "after a memo the next step is a suspension")
        s = lp.employee_status(NOV[:3], [], SETTINGS, TODAY)
        self.assertEqual(s["pending"], {"month": "November 2026", "step": "a memo"})

    def test_wording(self):
        self.assertEqual(lp.date_list([date(2026, 11, 3)]), "Nov 3")
        self.assertEqual(lp.date_list(NOV[:3]), "Nov 3, 10 and 17")
        self.assertEqual(lp.date_list([date(2026, 11, 30), date(2026, 12, 1)]), "Nov 30 and Dec 1")
        self.assertEqual(lp._months_before(date(2026, 3, 31), 1), date(2026, 2, 28))


class DbCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db = AttendanceDatabase(db_path=Path(self.temp_dir.name) / "policy.db")
        self.db.enroll_employee("E1", "Employee One", np.ones(512, dtype=np.float32), category="Faculty Member")
        # Classes on Mondays and Wednesdays only.
        self.db.save_employee_schedule("E1", [{"day": "Mon", "start": "08:00", "end": "10:00", "label": "IT 101"},
                                              {"day": "Wed", "start": "08:00", "end": "10:00", "label": "IT 102"}])

    def tearDown(self):
        del self.db
        gc.collect()
        self.temp_dir.cleanup()

    def audit(self):
        return [e["action"] for e in self.db.list_audit_log()]

    def notices(self):
        return [n["text"] for n in self.db.list_notifications("E1", unread_only=False)]


class TestActions(DbCase):
    def test_settings_default_validate_and_audit(self):
        s = lp.get_settings(self.db, today=date(2026, 12, 3))
        self.assertEqual((s["threshold"], s["effective_from"]), (3, date(2026, 12, 1)))
        self.assertEqual(lp.get_settings(self.db, today=date(2027, 5, 3))["effective_from"], date(2026, 12, 1),
                         "the start date is saved, not recomputed")
        self.assertEqual(lp.save_settings(self.db, {"threshold": 4}, actor="HR"), {"threshold": ["3", "4"]})
        self.assertEqual(lp.save_settings(self.db, {"threshold": 4}, actor="HR"), {})
        for bad in ({"threshold": 0}, {"extended_days": 999}, {"reset_months": "x"}):
            with self.assertRaises(ValueError):
                lp.save_settings(self.db, bad, actor="HR")
        self.assertEqual(self.audit().count("LATE_POLICY_SETTINGS"), 1)

    def test_memo_notifies_and_is_audited_once(self):
        aid = lp.record_action(self.db, "E1", lp.MEMO, NOV[:3], actor="HR", note="See me Monday.")
        row = lp.list_actions(self.db)[0]
        self.assertEqual((row["id"], row["step"], row["late_dates"], row["employee_name"]),
                         (aid, lp.MEMO, NOV[:3], "Employee One"))
        self.assertIn("LATE_POLICY_MEMO", self.audit())
        self.assertEqual(len(self.notices()), 1)
        self.assertIn("late 3 times in November 2026 (Nov 3, 10 and 17)", self.notices()[0])
        self.assertIn("See me Monday.", self.notices()[0])
        with self.assertRaises(ValueError):
            lp.record_action(self.db, "E1", lp.MEMO, NOV[:3], actor="HR")  # a double click
        with self.assertRaises(ValueError):
            lp.record_action(self.db, "NOBODY", lp.MEMO, NOV[3:], actor="HR")
        with self.assertRaises(ValueError):
            lp.record_action(self.db, "E1", lp.EXCUSED, NOV[3:], actor="HR")  # excusing needs a reason

    def test_suspension_days_are_working_days_and_never_absent(self):
        do.DaysOff(self.db).add_holiday("2026-12-09", "Founding Day", actor="HR")
        lp.save_settings(self.db, {"suspension_days": 2}, actor="HR")
        lp.record_action(self.db, "E1", lp.MEMO, NOV[:3], actor="HR")
        lp.record_action(self.db, "E1", lp.SUSPENSION, NOV[3:], actor="HR", suspension_start=date(2026, 12, 7))
        row = lp.list_actions(self.db)[0]
        self.assertEqual(row["suspension_days"], [date(2026, 12, 7), date(2026, 12, 14)],
                         "Mondays and Wednesdays only, skipping the holiday on Wed Dec 9")
        self.assertIn("suspended on Dec 7 and 14 (2 working days)", self.notices()[0])

        days_off = do.DaysOff(self.db).days_off_map(date(2026, 12, 1), date(2026, 12, 31))
        self.assertEqual(do.day_off(days_off, "E1", date(2026, 12, 7)), (do.KIND_SUSPENDED, "Suspension"))
        self.assertIsNone(do.day_off(days_off, "E1", date(2026, 12, 16)))
        employees = pd.DataFrame([{"employee_id": "E1", "full_name": "Employee One", "category": "Faculty Member",
                                   "created_at": "2026-11-01 08:00:00"}])
        comp = analytics.schedule_compliance(analytics.sessions_from_logs(pd.DataFrame()), employees,
                                             self.db.list_schedule_rows(), date(2026, 12, 7), date(2026, 12, 16),
                                             now=datetime(2026, 12, 17), days_off=days_off)
        self.assertEqual(sorted(comp["date"].unique()), [date(2026, 12, 16)],
                         "Dec 7 and 14 suspended, Dec 9 holiday: only Dec 16 is counted (absent)")
        status = analytics.dtr_day_statuses(analytics.sessions_from_logs(pd.DataFrame()), comp,
                                            employees.iloc[0].to_dict(), self.db.list_schedule_rows(), 2026, 12,
                                            today=date(2026, 12, 31), days_off=days_off)
        self.assertEqual(status[status["date"] == date(2026, 12, 7)].iloc[0]["status"], analytics.DAY_SUSPENDED)
        self.assertIn(analytics.DAY_SUSPENDED, dtr_calendar.STATUS_STYLE)

        with self.assertRaises(ValueError):
            lp.record_action(self.db, "E1", lp.EXTENDED_SUSPENSION, [date(2026, 12, 21)], actor="HR")  # no start

    def test_withdraw_frees_the_days_and_tells_the_employee(self):
        aid = lp.record_action(self.db, "E1", lp.SUSPENSION, NOV[:3], actor="HR", suspension_start=date(2026, 12, 7))
        with self.assertRaises(ValueError):
            lp.revoke_action(self.db, aid, "  ", actor="HR")
        lp.revoke_action(self.db, aid, "Recorded for the wrong person.", actor="HR")
        with self.assertRaises(ValueError):
            lp.revoke_action(self.db, aid, "again", actor="HR")
        self.assertEqual(lp.list_actions(self.db)[0]["status"], lp.REVOKED)
        self.assertEqual(do.DaysOff(self.db).days_off_map(date(2026, 12, 7), date(2026, 12, 7)), {})
        self.assertIn("HR withdrew the suspension", self.notices()[0])
        self.assertIn("LATE_POLICY_REVOKED", self.audit())
        lp.record_action(self.db, "E1", lp.MEMO, NOV[:3], actor="HR")  # the lates can be decided again

    def test_reset_everything_clears_actions(self):
        lp.record_action(self.db, "E1", lp.MEMO, NOV[:3], actor="HR")
        self.db.reset_database()
        self.assertEqual(lp.list_actions(self.db), [])


class TestDashboard(unittest.TestCase):
    def test_late_policy_page_issues_a_memo(self):
        from src.dashboard import ui_views
        from src.database import test_data
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            path = Path(d) / "page.db"
            db = AttendanceDatabase(db_path=path)
            test_data.load_test_data(db)
            lp.save_settings(db, {"effective_from": date.today() - timedelta(days=60)}, actor="HR")
            pending = lp.check(db)["pending"]
            self.assertTrue(pending, "the test data has employees with 3 lates in a month")
            self.assertTrue(any(k.startswith("policy-") for k in ui_views.pending_requests(db)))
            with mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(path)}):
                app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app_dashboard.py"),
                                        default_timeout=60)
                app.session_state["current_view"] = "Late Policy"
                app.run()
                self.assertEqual(len(app.exception), 0)
                self.assertTrue(any(b.label == f"Late Policy ({len(pending)})" for b in app.sidebar.button))
                first = next(b for b in app.button if b.key.startswith("policy_record_"))
                first.click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertTrue(any("recorded" in s.value for s in app.success))
            recorded = lp.list_actions(db)
            self.assertEqual(len(recorded), 1)
            decided = (recorded[0]["employee_id"], recorded[0]["through_date"])
            self.assertNotIn(decided, [(p["employee_id"], p["late_dates"][-1]) for p in lp.check(db)["pending"]],
                             "the decided offense is no longer waiting")
            del db
            gc.collect()


from tests.test_portal_pages import PortalPagesCase  # noqa: E402  (starts a portal server for this class only)


class TestPortal(PortalPagesCase):
    def test_employee_sees_the_suspension(self):
        today = date.today()
        lp.record_action(self.db, "TEST-N01", lp.SUSPENSION, [today - timedelta(days=d) for d in (3, 2, 1)],
                         actor="HR", suspension_start=today)
        day = lp.list_actions(self.db, "TEST-N01")[0]["suspension_days"][0]
        browser = self.sign_in("TEST-N01")
        _, _, page = browser.get(f"/attendance?m={day:%Y-%m}&day={day.isoformat()}")
        self.assertIn('class="pill suspended"', page)
        self.assertIn('class="suspended', page, "the calendar day is marked")
        _, _, page = browser.get("/home")
        self.assertIn("Suspension:", page, "the notice is in Updates")
        self.assertIn("Lates this month", page)
        if day == today:
            self.assertIn("You are suspended today (suspension)", page)


if __name__ == "__main__":
    unittest.main()
