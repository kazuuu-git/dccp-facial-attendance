"""
Tests for the portal pages (Home, Attendance, Schedule, Profile) with the
TEST- data loaded. Runs the real app on a local port with a temporary database.
"""

import gc
import socket
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path

import uvicorn

from src.database import test_data
from src.database.db_manager import AttendanceDatabase
from src.portal.app import create_app
from tests.test_portal_web import Browser


class PortalPagesCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.path = Path(cls.temp_dir.name) / "portal_pages.db"
        cls.db = AttendanceDatabase(db_path=cls.path)
        cls.loaded = test_data.load_test_data(cls.db, actor="Admin (dashboard)")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        cls.server = uvicorn.Server(uvicorn.Config(create_app(str(cls.path)), host="127.0.0.1", port=port,
                                                   log_level="error"))
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        for _ in range(100):
            if cls.server.started:
                break
            time.sleep(0.05)
        cls.base = f"http://127.0.0.1:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5)
        del cls.db
        gc.collect()
        cls.temp_dir.cleanup()

    def sign_in(self, emp="TEST-F01"):
        browser = Browser(self.base)
        status, headers, _ = browser.post("/login", {"employee_id": emp, "password": test_data.TEST_PORTAL_PASSWORD})
        self.assertEqual((status, headers["location"]), (303, "/home"), "test accounts need no password change")
        return browser


class TestPages(PortalPagesCase):
    def test_test_accounts_are_created(self):
        self.assertEqual(self.loaded["portal_accounts"], 6)

    def test_home(self):
        _, _, page = self.sign_in().get("/home")
        self.assertIn("Test", page)
        self.assertIn("Today", page)
        self.assertIn("so far", page)
        self.assertRegex(page, r"Good (morning|afternoon|evening)")

    def test_attendance_month_day_and_dtr(self):
        browser = self.sign_in()
        now = datetime.now()
        status, _, page = browser.get(f"/attendance?m={now:%Y-%m}")
        self.assertEqual(status, 200)
        self.assertIn(f"{now:%B} {now.year}", page)
        self.assertIn("Recent scans", page)
        self.assertIn('class="cal"', page)
        status, _, page = browser.get("/attendance?m=bad-value&day=nope")
        self.assertEqual(status, 200, "bad parameters fall back to this month")
        status, headers, csv = browser.get(f"/attendance/dtr.csv?m={now:%Y-%m}")
        self.assertEqual(status, 200)
        self.assertIn("text/csv", {k.lower(): v for k, v in headers.items()}["content-type"])
        self.assertTrue(csv.startswith("Day,Weekday,AM Arrival"))

    def test_schedule_shows_only_own_blocks(self):
        _, _, page = self.sign_in("TEST-F01").get("/schedule")
        self.assertIn("This week", page)
        self.assertIn("Your own schedule", page)
        self.assertIn("MLS 31", page)
        self.assertNotIn("IT 101", page, "TEST-F02's classes are not shown to TEST-F01")
        _, _, page = self.sign_in("TEST-N01").get("/schedule")
        self.assertIn("Office (AM)", page)
        self.assertNotIn("SAMPLE", page)

    def test_profile_and_change_request_becomes_ticket(self):
        browser = self.sign_in("TEST-I01")
        _, _, page = browser.get("/profile")
        self.assertIn("My details", page)
        self.assertIn("test-i01@example.com", page)
        csrf = browser.csrf("/profile")
        _, _, page = browser.post("/profile", {"csrf": csrf, "full_name": "Test IT Admin One",
                                               "email": "new-it@example.com", "contact_number": "0917 555 0105",
                                               "reason": ""})
        self.assertIn("say why", page)
        _, _, page = browser.post("/profile", {"csrf": csrf, "full_name": "Test IT Admin One",
                                               "email": "new-it@example.com", "contact_number": "0917 555 0105",
                                               "reason": "New school email"})
        self.assertIn("sent to HR", page)
        ticket = next(t for t in self.db.list_tickets(status="PENDING")
                      if t["employee_id"] == "TEST-I01" and t["reason"] == "New school email")
        self.assertEqual(ticket["submitted_by"], "Employee TEST-I01 (portal)")
        self.assertIn("email", ticket["requested_changes"])
        self.assertEqual(self.db.get_employee("TEST-I01")["email"], "test-i01@example.com",
                         "details only change after HR approves")

    def test_appearance_choice_is_remembered(self):
        browser = self.sign_in("TEST-N01")
        _, _, page = browser.get("/profile")
        self.assertIn("Appearance", page)
        self.assertIn('<html lang="en">', page, "System by default: no forced theme")
        csrf = browser.csrf("/profile")
        status, headers, _ = browser.post("/appearance", {"csrf": csrf, "theme": "dark"})
        self.assertEqual((status, headers["location"]), (303, "/profile"))
        for path in ("/home", "/attendance", "/schedule", "/profile"):
            _, _, page = browser.get(path)
            self.assertIn('<html lang="en" data-theme="dark">', page, path)
        browser.post("/appearance", {"csrf": csrf, "theme": "light"})
        self.assertIn('data-theme="light"', browser.get("/home")[2])
        browser.post("/appearance", {"csrf": csrf, "theme": "system"})
        self.assertIn('<html lang="en">', browser.get("/home")[2])
        browser.post("/appearance", {"csrf": csrf, "theme": "<script>"})
        self.assertNotIn("<script>", browser.get("/home")[2], "unknown values are ignored")
        self.assertEqual(browser.post("/appearance", {"csrf": "bad", "theme": "dark"})[0], 403)

    def test_avatar_initials(self):
        from src.portal.app import initials
        self.assertEqual(initials("Test Faculty One (MLS)"), "TO")
        self.assertEqual(initials("Juan dela Cruz"), "JC")
        self.assertEqual(initials("Maria"), "M")
        self.assertEqual(initials(""), "?")

    def test_other_employees_data_never_shown(self):
        _, _, page = self.sign_in("TEST-F01").get("/profile")
        self.assertNotIn("TEST-F02", page)
        self.assertNotIn("test-f02@example.com", page)

    def test_block_in_progress_is_shown_as_now(self):
        from datetime import timedelta
        from unittest import mock
        from src.portal import data as portal_data
        day = datetime.now().date() - timedelta(days=1)
        while day.weekday() >= 5:  # TEST-N01 works 8-12 and 1-5 on weekdays
            day -= timedelta(days=1)
        mid_morning = datetime.combine(day, datetime.min.time()).replace(hour=10)
        real = portal_data.EmployeeData
        with mock.patch("src.portal.app.EmployeeData", lambda db, emp: real(db, emp, now=mid_morning)):
            browser = self.sign_in("TEST-N01")
            _, _, page = browser.get("/home")
            self.assertIn("Now", page)
            self.assertIn("until 12:00 PM", page)
            self.assertNotIn("No more classes or work blocks today.", page)
            _, _, page = browser.get(f"/attendance?m={day:%Y-%m}&day={day.isoformat()}")
            self.assertIn("Office (PM)", page, "blocks still to come today are listed too")
            self.assertIn("Upcoming", page)


if __name__ == "__main__":
    unittest.main()
