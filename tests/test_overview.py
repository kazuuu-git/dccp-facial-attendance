"""The dashboard's Overview page: today's status, the activity feed and scanner check-ins."""

import gc
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.dashboard import analytics, overview
from src.database import scanner_status
from src.database.db_manager import AttendanceDatabase
from tests.test_schedules import EMPLOYEES, MON, ROWS, at

# F1 has IT 101 (7:30-8:50) and IT 205 (3:30-5:00) on Mondays; F2 has the same timetable.
TWO = pd.concat([EMPLOYEES, EMPLOYEES.assign(employee_id="F2", full_name="Faculty Two")], ignore_index=True)
TWO_ROWS = ROWS + [dict(r, owner_id="F2") for r in ROWS]


def sessions(*scans):
    logs = pd.DataFrame([dict(employee_id=e, full_name=e, category="Faculty Member", date=MON.isoformat(),
                              time_in=i, time_out=o, spoof_status="Passed") for e, i, o in scans],
                        columns=["employee_id", "full_name", "category", "date", "time_in", "time_out",
                                 "spoof_status"])
    return analytics.sessions_from_logs(logs)


class TestTodayStatus(unittest.TestCase):
    def test_morning_class_in_progress(self):
        s = sessions(("F1", "07:50:00 AM", "--"))  # 20 minutes late, still in class
        st = overview.today_status(s, TWO, TWO_ROWS, now=at("08:00"))
        self.assertEqual(st["expected"], {"F1", "F2"})
        self.assertEqual(st["present"], {"F1"})
        self.assertEqual(st["late"], {"F1"})
        missing = st["missing"].to_dict("records")
        self.assertEqual([(m["Status"], m["Employee ID"], m["Waiting (min)"]) for m in missing],
                         [(overview.NOT_IN_YET, "F2", 30)])
        self.assertEqual(missing[0]["Block"], "IT 101")

    def test_after_the_class_ends_it_is_missed(self):
        s = sessions(("F1", "07:25:00 AM", "08:55:00 AM"))
        st = overview.today_status(s, TWO, TWO_ROWS, now=at("10:00"))
        self.assertEqual(st["present"], set(), "F1 timed out")
        self.assertEqual(st["late"], set())
        missing = st["missing"]
        self.assertEqual(list(missing["Status"]), [overview.MISSED])
        self.assertEqual(missing.iloc[0]["Employee ID"], "F2")
        self.assertTrue(pd.isna(missing.iloc[0]["Waiting (min)"]))

    def test_leave_and_holidays_are_not_expected(self):
        empty = sessions()
        st = overview.today_status(empty, TWO, TWO_ROWS, now=at("08:00"),
                                   days_off={("F2", MON): ("On leave", "Sick leave")})
        self.assertEqual((st["expected"], st["off"]), ({"F1"}, {"F2"}))
        self.assertEqual(list(st["missing"]["Employee ID"]), ["F1"])
        st = overview.today_status(empty, TWO, TWO_ROWS, now=at("08:00"), days_off={MON: ("Holiday", "Founding Day")})
        self.assertEqual((st["expected"], st["holiday"]), (set(), "Founding Day"))
        self.assertTrue(st["missing"].empty)

    def test_nothing_enrolled(self):
        st = overview.today_status(sessions(), EMPLOYEES.iloc[:0], [], now=at("08:00"))
        self.assertEqual((st["expected"], st["missing"].empty), (set(), True))


class TestUpcomingToday(unittest.TestCase):
    def test_soonest_first_and_leave_skipped(self):
        up = overview.upcoming_today(TWO, TWO_ROWS, now=at("07:00"))
        self.assertEqual(list(up.columns), overview.UPCOMING_COLUMNS)
        self.assertEqual(list(up["Starts"]), ["7:30 AM", "7:30 AM", "3:30 PM", "3:30 PM"])
        self.assertEqual(up.iloc[0]["In"], "30 min")
        self.assertEqual(up.iloc[2]["In"], "8 h 30 min")
        up = overview.upcoming_today(TWO, TWO_ROWS, now=at("08:00"), days_off={("F2", MON): ("On leave", "Sick")})
        self.assertEqual(list(zip(up["Name"], up["Starts"])), [("Faculty One", "3:30 PM")],
                         "F2 is on leave; F1's morning class has started")
        self.assertTrue(overview.upcoming_today(TWO, TWO_ROWS, now=at("18:00")).empty, "nothing left today")


class TestOverviewLists(unittest.TestCase):
    def test_list_escapes_text_and_numbers_rows_for_the_css(self):
        from src.dashboard import ui_views
        df = pd.DataFrame([{"Status": overview.MISSED, "Name": "<b>Eve</b>"}, {"Status": overview.NOT_IN_YET,
                                                                             "Name": "Al"}])
        st = mock.MagicMock()
        with mock.patch.object(ui_views, "st", st):
            ui_views._ov_list(df, ["Status", "Name"], chips={"Status": ui_views.STATUS_CHIPS}, natural=True)
        markup = st.markdown.call_args.args[0]
        self.assertIn("&lt;b&gt;Eve&lt;/b&gt;", markup)
        self.assertNotIn("<b>Eve", markup)
        self.assertIn('class="ov-fill nat-2"', markup)
        self.assertIn('<tr class="r1">', markup)
        self.assertIn('<tr class="r2">', markup)
        self.assertIn('ov-chip red', markup)
        css = ui_views._overview_css(banners=1)
        self.assertIn(f"100vh - {ui_views.OV_ABOVE_PANELS_PX + ui_views.OV_BANNER_PX}px", css)
        self.assertIn("tr.r30", css)


class TestRecentEvents(unittest.TestCase):
    def test_newest_first_and_limited(self):
        today = datetime.now().date().isoformat()
        logs = pd.DataFrame([
            dict(employee_id="A", full_name="Ann", date=today, time_in="07:00:00 AM", time_out="05:00:00 PM",
                 spoof_status="Passed", last_activity=f"{today} 17:00:00"),
            dict(employee_id="B", full_name="Ben", date=today, time_in="08:00:00 AM", time_out="--",
                 spoof_status="Passed", last_activity=f"{today} 08:00:00"),
            dict(employee_id="UNKNOWN", full_name="Unknown", date=today, time_in="--", time_out="--",
                 spoof_status="Failed (Spoof Detected, Score: 0.10)", last_activity=f"{today} 09:15:00"),
        ])
        events = overview.recent_events(logs, n=3)
        self.assertEqual(list(events["Event"]), [overview.EVENT_OUT, overview.EVENT_BLOCKED, overview.EVENT_IN])
        self.assertEqual(list(events["When"]), ["05:00:00 PM", "09:15:00 AM", "08:00:00 AM"])
        self.assertEqual(len(overview.recent_events(logs, n=2)), 2)
        self.assertTrue(overview.recent_events(pd.DataFrame()).empty)


class TestScannerStatus(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path = Path(self.temp_dir.name) / "overview.db"
        self.db = AttendanceDatabase(db_path=self.path)

    def tearDown(self):
        del self.db
        gc.collect()
        self.temp_dir.cleanup()

    def test_online_offline_stopped(self):
        t = datetime(2026, 12, 3, 8, 0)
        self.assertEqual(scanner_status.list_scanners(self.db), [])
        scanner_status.check_in(self.db, "PC · camera 0", started_at=t, now=t)
        state = lambda now: [(s["name"], s["state"]) for s in scanner_status.list_scanners(self.db, now=now)]
        self.assertEqual(state(t + timedelta(seconds=60)), [("PC · camera 0", scanner_status.ONLINE)])
        self.assertEqual(state(t + timedelta(minutes=5)), [("PC · camera 0", scanner_status.OFFLINE)],
                         "no check-in for a while: crashed or the PC is off")
        scanner_status.mark_stopped(self.db, "PC · camera 0", now=t + timedelta(minutes=6))
        self.assertEqual(state(t + timedelta(minutes=7)), [("PC · camera 0", scanner_status.STOPPED)])
        scanner_status.check_in(self.db, "PC · camera 0", started_at=t + timedelta(minutes=8),
                                now=t + timedelta(minutes=8))
        self.assertEqual(state(t + timedelta(minutes=8)), [("PC · camera 0", scanner_status.ONLINE)],
                         "started again")

    def test_scanner_checks_in_and_marks_stop(self):
        import app_scanner
        from tests.test_scanner_safety import ScannerHarness

        h = ScannerHarness([-1, -1, ord("q")])
        h.db = self.db
        with mock.patch.object(app_scanner, "AttendanceDatabase", return_value=self.db), \
                mock.patch.object(app_scanner, "PassiveLivenessEngine", return_value=h.liveness), \
                mock.patch.object(app_scanner, "FaceRecognitionEngine", return_value=h.recognition), \
                mock.patch.object(app_scanner.cv2, "VideoCapture", return_value=h.capture), \
                mock.patch.object(app_scanner.cv2, "imshow"), \
                mock.patch.object(app_scanner.cv2, "destroyAllWindows"), \
                mock.patch.object(app_scanner.cv2, "waitKey", side_effect=h._wait_key), \
                mock.patch.dict(os.environ, {"DCCP_CAMERA_INDEX": "0"}):
            app_scanner.run_attendance_scanner(process_interval=float("inf"))
        rows = scanner_status.list_scanners(self.db)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["name"].endswith("· camera 0"))
        self.assertEqual(rows[0]["state"], scanner_status.STOPPED, "pressing q records the stop")


class TestOverviewPage(unittest.TestCase):
    def test_overview_is_the_landing_page_and_renders(self):
        from src.database import test_data
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            path = Path(d) / "page.db"
            db = AttendanceDatabase(db_path=path)
            test_data.load_test_data(db)
            scanner_status.check_in(db, "PC · camera 0", started_at=datetime.now())
            with mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(path)}):
                app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app_dashboard.py"),
                                        default_timeout=60)
                app.run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(app.session_state["current_view"], "Overview")
                labels = [m.label for m in app.metric]
                for label in ("Scanner", "Expected", "Present", "Not in yet", "Late", "Blocked", "HR queue"):
                    self.assertIn(label, labels)
                scanner = next(m for m in app.metric if m.label == "Scanner")
                self.assertEqual(scanner.value, "Running")
                self.assertEqual(len(app.error), 0, "no banner while the scanner runs")
                self.assertTrue(any("Overview (" in b.label for b in app.sidebar.button), "open alert badge")
            del db
            gc.collect()


if __name__ == "__main__":
    unittest.main()
