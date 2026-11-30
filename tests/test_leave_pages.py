"""Leave and holidays in the portal (Schedule, Home, Attendance) and the dashboard (Leave & Holidays, Backups)."""

import os
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from src.database import backup
from src.database.days_off import DaysOff
from tests.test_portal_pages import PortalPagesCase


class TestPortalLeave(PortalPagesCase):
    def test_ask_for_leave_and_cancel(self):
        browser = self.sign_in("TEST-N02")
        _, _, page = browser.get("/schedule")
        self.assertIn("Ask for leave", page)
        self.assertIn("No leave requests yet.", page)
        csrf = browser.csrf("/schedule")
        day = (datetime.now() + timedelta(days=20)).date()
        _, _, page = browser.post("/schedule", {"csrf": csrf, "leave_type": "Sick leave", "start": day.isoformat(),
                                                "end": (day - timedelta(days=1)).isoformat(), "reason": "Check-up"})
        self.assertIn("before the first day", page)
        _, _, page = browser.post("/schedule", {"csrf": csrf, "leave_type": "Sick leave", "start": day.isoformat(),
                                                "end": "", "reason": "Check-up"})
        self.assertIn("sent to HR", page)
        mine = DaysOff(self.db).list_leave(employee_id="TEST-N02")
        self.assertEqual((mine[0]["status"], mine[0]["days"], mine[0]["submitted_by"]),
                         ("PENDING", 1, "Employee TEST-N02 (portal)"))
        # Someone else cannot cancel it.
        other = self.sign_in("TEST-F01")
        other.post("/leave/cancel", {"csrf": other.csrf("/schedule"), "id": str(mine[0]["id"])})
        self.assertEqual(DaysOff(self.db).list_leave(employee_id="TEST-N02")[0]["status"], "PENDING")
        status, headers, _ = browser.post("/leave/cancel", {"csrf": csrf, "id": str(mine[0]["id"])})
        self.assertEqual(status, 303)
        self.assertEqual(DaysOff(self.db).list_leave(employee_id="TEST-N02")[0]["status"], "CANCELLED")
        self.assertEqual(browser.post("/schedule", {"csrf": "bad", "leave_type": "Other"})[0], 403)

    def test_other_employees_leave_is_not_shown(self):
        _, _, page = self.sign_in("TEST-F01").get("/schedule")
        self.assertIn("TEST: Medical check-up.", page, "TEST-F01's own pending request from the test data")
        self.assertNotIn("TEST: Family trip.", page, "TEST-N01's leave")

    def test_holiday_today_shows_everywhere(self):
        today = datetime.now().date()
        DaysOff(self.db).add_holiday(today, "Test Holiday")
        try:
            browser = self.sign_in("TEST-N01")
            _, _, page = browser.get("/home")
            self.assertIn("Holiday: Test Holiday", page)
            _, _, page = browser.get("/schedule")
            self.assertIn("Holiday · Test Holiday", page)
            _, _, page = browser.get(f"/attendance?m={today:%Y-%m}&day={today.isoformat()}")
            self.assertIn("Not counted as absent", page)
            self.assertIn('class="holiday', page)
        finally:
            DaysOff(self.db).remove_holiday(today)


class TestDashboardPages(PortalPagesCase):
    def setUp(self):
        # Every rerun after a click must use the test database too.
        patcher = mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.path)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_app(self, view=None, click=None):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app_dashboard.py"), default_timeout=60)
        if view:
            at.session_state["current_view"] = view
        at.run()
        if click:
            at.button(key=click).click().run()
        return at

    def test_leave_page_approve_and_add_holidays(self):
        at = self.run_app("Leave & Holidays")
        self.assertEqual(len(at.exception), 0)
        pending = DaysOff(self.db).list_leave(status="PENDING")
        self.assertTrue(pending, "the test data has a pending request")
        self.assertTrue(any("Leave & Holidays (" in b.label for b in at.sidebar.button), "pending count badge")
        lid = pending[0]["id"]
        at.button(key=f"leave_approve_{lid}").click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(next(r for r in DaysOff(self.db).list_leave() if r["id"] == lid)["status"], "APPROVED")
        at.button(key="add_ph_holidays").click().run()
        self.assertEqual(len(at.exception), 0)
        year = datetime.now().year
        self.assertEqual(len(DaysOff(self.db).list_holidays(f"{year}-01-01", f"{year}-12-31")), 10)
        for h in DaysOff(self.db).list_holidays():
            DaysOff(self.db).remove_holiday(h["day"])

    def test_daily_backup_and_back_up_now(self):
        at = self.run_app()
        self.assertEqual(len(at.exception), 0)
        self.assertTrue(any(b["reason"] == "Daily (automatic)" for b in backup.list_backups(self.db)))
        at = self.run_app(click="backup_now")
        self.assertEqual(len(at.exception), 0)
        self.assertTrue(any(b["reason"] == "Backed up by HR" for b in backup.list_backups(self.db)))

    def test_dtr_and_analytics_still_render(self):
        for view in ("Daily Time Record", "Analytics"):
            with self.subTest(view):
                self.assertEqual(len(self.run_app(view).exception), 0)


if __name__ == "__main__":
    unittest.main()
