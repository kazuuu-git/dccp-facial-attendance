"""
The partner's requests: ticket notifications, charts on Live Attendance Logs,
locked and tamper-checked exports, and snapshots of repeated blocked attempts.
"""

import gc
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import app_scanner
from src.dashboard import exports, ui_views
from src.database import snapshots
from src.database.days_off import DaysOff
from src.database.db_manager import AttendanceDatabase
from tests.test_portal_pages import PortalPagesCase


class DbCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path = Path(self.temp_dir.name) / "partner.db"
        self.db = AttendanceDatabase(db_path=self.path)
        self.db.enroll_employee("E1", "Employee One", np.ones(512, dtype=np.float32), category="Faculty Member")
        patcher = mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.path)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        del self.db
        gc.collect()
        self.temp_dir.cleanup()

    def actions(self):
        return [e["action"] for e in self.db.list_audit_log()]

    def blocked(self, at, emp="UNKNOWN"):
        conn = self.db._get_connection()
        try:
            conn.execute("INSERT INTO logs (employee_id, date, time_in, time_out, spoof_status, last_event_at) "
                         "VALUES (?, ?, '--', '--', 'Failed (Spoof Detected, Score: 0.10)', ?);",
                         (emp, at.date().isoformat(), at.strftime("%Y-%m-%d %H:%M:%S")))
            conn.commit()
        finally:
            conn.close()


# ------------------------------------------------------------- notifications

class TestNotifications(DbCase):
    def test_ticket_and_leave_decisions_notify_the_employee(self):
        t1 = self.db.create_ticket("E1", {"email": "one@example.edu"})
        t2 = self.db.create_ticket("E1", {"email": "two@example.edu"})
        self.db.approve_ticket(t1, actor="HR")
        self.db.reject_ticket(t2, actor="HR", note="  Use your school   email. ")
        off = DaysOff(self.db)
        today = date(2026, 12, 1)
        l1 = off.request_leave("E1", "2026-12-07", "2026-12-08", "Sick leave", reason="Flu", today=today)
        off.approve_leave(l1, actor="HR")
        l2 = off.request_leave("E1", "2026-12-14", "2026-12-14", "Other", reason="Errand", today=today)
        off.cancel_leave(l2, actor="E1", employee_id="E1")  # withdrawn by the employee: no notice
        off.request_leave("E1", "2026-12-21", "2026-12-21", "Vacation leave", reason="Trip", today=today,
                          approved_by="HR")
        texts = [n["text"] for n in reversed(self.db.list_notifications("E1"))]
        self.assertEqual(texts, [
            f"HR approved your request to change your details (ticket #{t1}).",
            f"HR declined your request to change your details (ticket #{t2}). Note from HR: Use your school email.",
            "HR approved your sick leave for Dec 7–8.",
            "HR recorded your vacation leave for Dec 21.",
        ])
        self.assertEqual([n["kind"] for n in self.db.list_notifications("E1")], ["ok", "ok", "warn", "ok"])
        self.assertEqual(self.db.mark_notifications_read("E1"), 4)
        self.assertEqual(self.db.list_notifications("E1"), [])
        self.assertEqual(len(self.db.list_notifications("E1", unread_only=False)), 4)
        self.db.reset_database()
        self.assertEqual(self.db.list_notifications("E1", unread_only=False), [])

    def test_hr_popups_for_new_requests(self):
        st = mock.MagicMock()
        st.session_state = {}
        with mock.patch.object(ui_views, "st", st):
            ui_views.watch_requests()
            st.toast.assert_not_called()  # nothing waiting
            tid = self.db.create_ticket("E1", {"email": "new@example.edu"})
            ui_views.watch_requests()
            self.assertIn(f"New ticket #{tid} from Employee One", st.toast.call_args.args[0])
            DaysOff(self.db).request_leave("E1", "2026-12-07", "2026-12-07", "Sick leave", reason="Flu",
                                           today=date(2026, 12, 1))
            ui_views.watch_requests()
            self.assertIn("New leave request from Employee One: sick leave", st.toast.call_args.args[0])
            st.toast.reset_mock()
            ui_views.watch_requests()
            st.toast.assert_not_called()  # nothing new
            st.session_state.clear()
            ui_views.watch_requests()  # dashboard opened again
            self.assertIn("2 request(s) waiting for HR", st.toast.call_args.args[0])


class TestPortalUpdates(PortalPagesCase):
    def test_updates_card_dot_and_mark_as_read(self):
        browser = self.sign_in("TEST-N01")  # HR recorded TEST-N01's leave in the test data
        _, _, page = browser.get("/home")
        self.assertIn("Updates", page)
        self.assertIn("HR recorded your vacation leave", page)
        self.assertIn('class="badge"', page)
        self.assertEqual(browser.post("/notifications/read", {"csrf": "bad"})[0], 403)
        status, headers, _ = browser.post("/notifications/read", {"csrf": browser.csrf("/home")})
        self.assertEqual((status, headers["location"]), (303, "/home"))
        _, _, page = browser.get("/home")
        self.assertNotIn("HR recorded your vacation leave", page)
        self.assertNotIn('class="badge"', page)
        _, _, page = self.sign_in("TEST-F01").get("/home")
        self.assertNotIn("Updates", page, "another employee's notices are not shown")


# ------------------------------------------------------------------- charts

class TestLiveCharts(unittest.TestCase):
    def test_counts_by_hour_and_day(self):
        today = date(2026, 12, 3)
        df = pd.DataFrame([
            dict(date="2026-12-03", time_in="07:55:00 AM", time_out="12:05:00 PM", spoof_status="Passed",
                 last_activity="2026-12-03 12:05:00"),
            dict(date="2026-12-03", time_in="08:10:00 AM", time_out="--", spoof_status="Passed",
                 last_activity="2026-12-03 08:10:00"),
            dict(date="2026-12-03", time_in="--", time_out="--", spoof_status="Failed (Spoof Detected, Score: 0.1)",
                 last_activity="2026-12-03 19:30:00"),
            dict(date="2026-12-01", time_in="08:00:00 AM", time_out="05:00:00 PM", spoof_status="Passed",
                 last_activity="2026-12-01 17:00:00"),
            dict(date="2026-11-20", time_in="08:00:00 AM", time_out="--", spoof_status="Passed",
                 last_activity="2026-11-20 08:00:00"),
        ])
        by_hour, by_day = ui_views.live_chart_data(df, today)
        count = lambda d, label, event: int(d[(d["label"] == label) & (d["Event"] == event)]["Count"].sum())
        self.assertEqual(count(by_hour, "7 AM", "Time-in"), 1)
        self.assertEqual(count(by_hour, "8 AM", "Time-in"), 1)
        self.assertEqual(count(by_hour, "12 PM", "Time-out"), 1)
        self.assertEqual(count(by_hour, "7 PM", "Blocked attempt"), 1, "the range grows to fit late scans")
        self.assertEqual(by_hour["label"].iloc[0], "7 AM")
        self.assertEqual(by_day["label"].nunique(), 7)
        self.assertEqual(count(by_day, "Today", "Time-in"), 2)
        self.assertEqual(count(by_day, "Tue 1", "Time-out"), 1)
        self.assertEqual(int(by_day["Count"].sum()), 2 + 1 + 1 + 2, "older than 7 days is left out")
        empty_hour, empty_day = ui_views.live_chart_data(pd.DataFrame(), today)
        self.assertEqual(int(empty_hour["Count"].sum()) + int(empty_day["Count"].sum()), 0)


# ------------------------------------------------------------------ exports

class TestExports(DbCase):
    def test_locked_pdf_has_page_images_not_text(self):
        df = pd.DataFrame({"Employee ID": [f"ZZQX-{i:03d}" for i in range(60)], "Status": ["Passed"] * 60})
        data = exports.locked_pdf(df, "Attendance Log", "60 record(s)", footer="Check it.")
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertNotIn(b"ZZQX", data, "the table is a picture, not editable text")
        self.assertIn(b"/Count 3", data, "60 rows take three pages")
        self.assertTrue(exports.locked_pdf(df.iloc[:0], "Empty").startswith(b"%PDF"))

    def test_fingerprint_detects_changes(self):
        csv = b"employee_id,date\nE1,2026-12-01\n"
        exports.record_export(self.db, csv, "log.csv", exports.KIND_CSV, 1, "HR")
        match = exports.check_file(self.db, csv)
        self.assertEqual((match[0]["file_name"], match[0]["rows"], match[0]["created_by"]), ("log.csv", 1, "HR"))
        self.assertEqual(exports.check_file(self.db, csv.replace(b"E1", b"E2")), [], "an edit is detected")
        self.assertEqual(exports.check_file(self.db, csv.replace(b"\n", b"\r\n")), [], "so is re-saving")
        self.assertIn("EXPORT_DOWNLOADED", self.actions())
        ok, _, _ = self.db.verify_audit_chain()
        self.assertTrue(ok)

    def test_dashboard_download_records_the_exact_file(self):
        df = pd.DataFrame({"employee_id": ["E1"], "date": ["2026-12-01"], "last_activity": ["2026-12-01 08:00:00"]})
        st = mock.MagicMock()
        st.columns.side_effect = lambda n, **kw: [mock.MagicMock() for _ in range(n)]
        with mock.patch.object(ui_views, "st", st):
            ui_views._locked_downloads(df, "log", "Attendance Log", "1 record", key="k",
                                       pdf_columns=["employee_id", "date"])
        buttons = {c.kwargs["file_name"][-3:]: c.kwargs for c in st.download_button.call_args_list}
        self.assertEqual(set(buttons), {"pdf", "csv"})
        self.assertEqual(self.db._get_connection().execute("SELECT COUNT(*) FROM exports").fetchone()[0], 0,
                         "nothing is recorded until a button is clicked")
        pdf = buttons["pdf"]["data"]()  # what the browser downloads on click
        self.assertEqual(exports.check_file(self.db, pdf)[0]["kind"], "PDF")
        csv = buttons["csv"]["data"]()
        self.assertIn(b"E1", csv)
        self.assertEqual(exports.check_file(self.db, csv)[0]["kind"], "CSV")


# ---------------------------------------------------------------- snapshots

class TestSnapshots(DbCase):
    def test_burst_count_follows_the_alert_rule(self):
        t = datetime(2026, 12, 3, 8, 0)
        self.blocked(t - timedelta(minutes=40))  # an older, separate burst
        for minutes in (0, 4, 9):
            self.blocked(t + timedelta(minutes=minutes))
        self.blocked(t, emp="E1")  # someone else
        self.assertEqual(snapshots.blocked_burst_count(self.db, None), 3)
        self.assertEqual(snapshots.blocked_burst_count(self.db, "E1"), 1)
        self.assertEqual([n for n in range(1, 13) if snapshots.should_take(n, threshold=3)], [3, 6, 9])

    def test_save_list_prune_and_reset(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        old = snapshots.save_snapshot(self.db, None, frame, 3, now=datetime(2026, 10, 1, 9, 0))
        new = snapshots.save_snapshot(self.db, "E1", frame, 3)
        self.assertTrue(old.is_file() and new.is_file())
        self.assertEqual(new.parent, self.path.parent / "snapshots")
        self.assertEqual([s["employee_id"] for s in snapshots.list_snapshots(self.db)], ["E1", "UNKNOWN"])
        self.assertIn("SNAPSHOT_TAKEN", self.actions())
        self.assertEqual(snapshots.prune(self.db), 1)
        self.assertFalse(old.exists())
        self.db.reset_database(clear_employees=False, clear_logs=True)
        self.assertFalse(new.exists(), "clearing the logs removes the pictures too")
        self.assertEqual(snapshots.list_snapshots(self.db), [])

    def test_scanner_takes_a_snapshot_when_the_alert_starts(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        now = datetime.now()
        for i, minutes in enumerate((-4, -2, 0)):
            self.blocked(now + timedelta(minutes=minutes))
            app_scanner._snapshot_if_repeated(self.db, None, frame, [100, 100, 300, 300])
            self.assertEqual(len(snapshots.list_snapshots(self.db)), 1 if i == 2 else 0)
        pic = snapshots.list_snapshots(self.db)[0]
        self.assertEqual((pic["employee_id"], pic["blocked_count"]), ("UNKNOWN", 3))
        broken = mock.Mock(side_effect=RuntimeError("disk full"))
        with mock.patch.object(snapshots, "blocked_burst_count", broken), mock.patch("builtins.print"):
            app_scanner._snapshot_if_repeated(self.db, None, frame, None)  # never stops the scanner

    def _alert_with_two_snapshots(self):
        now = datetime.now().replace(microsecond=0)
        for minutes in range(-8, 1, 2):
            self.blocked(now + timedelta(minutes=minutes))
        for count, minutes in ((3, -4), (6, 0)):
            snapshots.save_snapshot(self.db, None, np.zeros((60, 80, 3), dtype=np.uint8), count,
                                    now=now + timedelta(minutes=minutes))
        return self.db.find_security_alerts()[0]

    @staticmethod
    def _mock_st(**buttons):
        st = mock.MagicMock()
        st.columns.side_effect = lambda spec, **kw: [mock.MagicMock() for _ in range(spec if isinstance(spec, int)
                                                                                     else len(spec))]
        st.tabs.side_effect = lambda labels: [mock.MagicMock() for _ in labels]
        st.dialog.side_effect = lambda *a, **kw: (lambda body: body)
        st.button.side_effect = lambda label, **kw: buttons.get(label.split(" (")[0], False)
        return st

    def test_overview_alert_is_one_compact_row_with_the_newest_snapshot(self):
        alert = self._alert_with_two_snapshots()
        st = self._mock_st()
        with mock.patch.object(ui_views, "st", st):
            ui_views._render_alert_row(self.db, alert, compact=True)
        self.assertEqual(st.image.call_count, 1)
        path, kwargs = st.image.call_args.args[0], st.image.call_args.kwargs
        self.assertIn("_6.jpg", path, "the newest snapshot")
        self.assertEqual(kwargs["width"], ui_views.OVERVIEW_SNAPSHOT_PX)
        self.assertEqual([c.args[0] for c in st.button.call_args_list], ["Acknowledge", "Snapshots"])

    def test_logs_alert_shows_thumbnails_and_all_snapshots_full_size(self):
        alert = self._alert_with_two_snapshots()
        st = self._mock_st(**{"View full size": True})
        with mock.patch.object(ui_views, "st", st):
            ui_views._render_alert_row(self.db, alert)
        thumbs = st.image.call_args_list[0]
        self.assertEqual(len(thumbs.args[0]), 2, "both thumbnails in one row")
        self.assertEqual(thumbs.kwargs["width"], ui_views.SNAPSHOT_THUMB_WIDTH)
        self.assertTrue(thumbs.kwargs["caption"][0].startswith("Attempt 6"), "newest first")
        self.assertEqual(st.image.call_count, 1 + 2, "thumbnails, then each picture full size in the pop-up")
        self.assertEqual(st.dialog.call_args.kwargs, {"width": "large"})
        st.tabs.assert_called_once()

    def test_alert_on_the_dashboard_shows_the_snapshot(self):
        now = datetime.now().replace(microsecond=0)
        for minutes in (-4, -2, 0):
            self.blocked(now + timedelta(minutes=minutes))
        snapshots.save_snapshot(self.db, None, np.zeros((60, 80, 3), dtype=np.uint8), 3, now=now)
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app_dashboard.py"), default_timeout=60)
        at.run()
        self.assertEqual(len(at.exception), 0)
        labels = [b.label for b in at.button]
        self.assertIn("Snapshots", labels, "the Overview's alert panel has the picture")
        self.assertFalse(any("No snapshot" in c.value for c in at.caption))
        at.session_state["current_view"] = "Live Attendance Logs"
        at.run()
        self.assertEqual(len(at.exception), 0)
        self.assertIn("View full size (1)", [b.label for b in at.button])
        self.assertIn("Snapshots are kept for", " ".join(c.value for c in at.caption))

if __name__ == "__main__":
    unittest.main()
