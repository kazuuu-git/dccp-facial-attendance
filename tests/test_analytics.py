"""
Tests for src/dashboard/analytics.py and the Analytics page.

Uses a small synthetic attendance log with known answers:
- 2026-11-23 (Mon): F1 08:05-12:00 and 13:00-17:05 (two sessions: first in 08:05,
  last out 17:05, hours = 3.92 + 4.08 = 8.0, not 9.0), N1 08:40 in / 17:40 out (late).
- 2026-11-24 (Tue): F1 08:20 in, no time-out (late, missing time-out).
- 2 blocked attempts for UNKNOWN on 2026-11-24.
"""

import os
import tempfile
import unittest
from datetime import date, time
from pathlib import Path
from unittest import mock

import pandas as pd

from src.dashboard import analytics, ui_views
from src.database.db_manager import AttendanceDatabase

FAC, NT = "Faculty Member", "Non-Teaching Personnel"


def sample_logs():
    rows = [
        ("F1", "Faculty One", FAC, "2026-11-23", "08:05:00 AM", "12:00:00 PM", "Passed"),
        ("F1", "Faculty One", FAC, "2026-11-23", "01:00:00 PM", "05:05:00 PM", "Passed"),
        ("N1", "Staff One", NT, "2026-11-23", "08:40:00 AM", "05:40:00 PM", "Passed"),
        ("F1", "Faculty One", FAC, "2026-11-24", "08:20:00 AM", "--", "Passed"),
        ("UNKNOWN", "Unknown / Not Enrolled", "Not Enrolled", "2026-11-24", "--", "--",
         "Failed (Spoof Detected, Score: 0.10)"),
        ("UNKNOWN", "Unknown / Not Enrolled", "Not Enrolled", "2026-11-24", "--", "--",
         "Failed (Spoof Detected, Score: 0.05)"),
    ]
    return pd.DataFrame(rows, columns=["employee_id", "full_name", "category", "date",
                                       "time_in", "time_out", "spoof_status"])


class TestCalculations(unittest.TestCase):
    def setUp(self):
        self.daily = analytics.daily_attendance(sample_logs())
        self.punct = analytics.add_punctuality(self.daily, {FAC: time(8, 0), NT: time(8, 0)}, 15)

    def test_first_in_last_out_per_person_per_day(self):
        self.assertEqual(len(self.daily), 3)
        f1 = self.daily[(self.daily["employee_id"] == "F1") & (self.daily["date"] == date(2026, 11, 23))].iloc[0]
        self.assertEqual(f1["first_in"].strftime("%H:%M"), "08:05")
        self.assertEqual(f1["last_out"].strftime("%H:%M"), "17:05")
        # Hours are the sum of sessions: the 12:00-13:00 gap is not counted.
        self.assertAlmostEqual(f1["hours"], 8.0)
        self.assertNotIn("UNKNOWN", set(self.daily["employee_id"]), "blocked attempts are not attendance")

    def test_late_uses_start_time_plus_grace(self):
        late = {(r.employee_id, r.date): r.late for r in self.punct.itertuples()}
        self.assertFalse(late[("F1", date(2026, 11, 23))])   # 08:05 <= 08:15
        self.assertTrue(late[("N1", date(2026, 11, 23))])    # 08:40 > 08:15
        self.assertTrue(late[("F1", date(2026, 11, 24))])    # 08:20 > 08:15
        n1 = self.punct[self.punct["employee_id"] == "N1"].iloc[0]
        self.assertAlmostEqual(n1["minutes_late"], 25.0)

    def test_punctuality_and_hours_by_category(self):
        punct = analytics.punctuality_by_category(self.punct)
        self.assertEqual(punct.loc[FAC, "On time"], 1)
        self.assertEqual(punct.loc[FAC, "Late"], 1)
        self.assertEqual(punct.loc[NT, "Late %"], 100.0)
        hours = analytics.hours_by_category(self.daily)
        self.assertEqual(hours.loc[FAC, "Days"], 1, "days without a time-out are excluded")

    def test_trend_includes_days_without_attendance(self):
        trend = analytics.presence_trend(self.daily, date(2026, 11, 22), date(2026, 11, 25))
        self.assertEqual(len(trend), 4)
        self.assertEqual(trend.loc[date(2026, 11, 23), FAC], 1)
        self.assertEqual(trend.loc[date(2026, 11, 22)].sum(), 0)

    def test_security_figures(self):
        blocked = analytics.blocked_per_day(sample_logs(), date(2026, 11, 23), date(2026, 11, 24))
        self.assertEqual(list(blocked["Blocked attempts"]), [0, 2])
        top = analytics.top_blocked(sample_logs(), date(2026, 11, 23), date(2026, 11, 24))
        self.assertEqual(top.iloc[0]["Employee ID"], "UNKNOWN")

    def test_follow_up_lists(self):
        missing = analytics.missing_time_outs(self.daily, today=date(2026, 11, 27))
        self.assertEqual(list(missing["Employee ID"]), ["F1"])
        self.assertTrue(analytics.missing_time_outs(self.daily, today=date(2026, 11, 24)).empty,
                        "today's open session is not 'missing' yet")
        top = analytics.top_late(self.punct)
        self.assertEqual(top.iloc[0]["Employee ID"], "F1")
        self.assertEqual(top.iloc[0]["Late days"], 1)

    def test_kpis_and_heatmap(self):
        today_rows = analytics.filter_range(self.punct, date(2026, 11, 23), date(2026, 11, 23))
        kpi = analytics.summary_kpis(today_rows, enrolled_count=4, blocked_in_range=2)
        self.assertEqual((kpi["present"], kpi["late"], kpi["attendance_rate"]), (2, 1, 50.0))
        heat = analytics.arrival_heatmap(self.daily)
        self.assertEqual(int(heat["arrivals"].sum()), 3)
        self.assertIn("Mon", set(heat["weekday"]))

    def test_empty_inputs_do_not_crash(self):
        empty = analytics.daily_attendance(pd.DataFrame())
        self.assertTrue(empty.empty)
        self.assertTrue(analytics.add_punctuality(empty).empty)
        self.assertTrue(analytics.punctuality_by_category(analytics.add_punctuality(empty)).empty)
        self.assertEqual(analytics.summary_kpis(empty, 0, 0)["attendance_rate"], None)


def fake_streamlit():
    st = mock.MagicMock()
    st.columns.side_effect = lambda spec, **kw: [mock.MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.tabs.side_effect = lambda labels: [mock.MagicMock() for _ in labels]
    st.selectbox.side_effect = lambda label, options=None, *a, **k: options[0]
    st.date_input.side_effect = lambda label, value=None, *a, **k: value
    st.time_input.side_effect = lambda label, value=None, *a, **k: value
    st.number_input.side_effect = lambda label, *a, value=None, **k: value
    return st


class TestAnalyticsPage(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self.temp_dir.name) / "analytics.db"
        self.db = AttendanceDatabase(db_path=self.db_path)

    def tearDown(self):
        import gc
        del self.db
        gc.collect()
        self.temp_dir.cleanup()

    def render(self):
        st = fake_streamlit()
        with mock.patch.object(ui_views, "st", st), \
             mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.db_path)}):
            ui_views.render_analytics_view()
        return st

    def test_empty_database_shows_message_only(self):
        st = self.render()
        st.info.assert_called_once()
        st.metric.assert_not_called()

    def test_populated_database_renders_metrics_and_charts(self):
        import numpy as np
        self.db.enroll_employee("SYN-1", "Alpha", np.ones(512, dtype=np.float32), category=FAC)
        self.db.log_attendance("SYN-1", spoof_detected=False)
        self.db.log_attendance(None, spoof_detected=True)
        st = self.render()
        labels = [c.args[0] for c in st.metric.call_args_list]
        self.assertEqual(labels, ["Present today", "Attendance rate today", "Late today", "Blocked attempts (range)"])
        present = st.metric.call_args_list[0].args[1]
        self.assertEqual(present, "1 of 1")
        # Static Altair charts (no scroll-zoom), not st.line_chart/st.bar_chart.
        st.line_chart.assert_not_called()
        st.bar_chart.assert_not_called()
        self.assertGreaterEqual(st.altair_chart.call_count, 4)


if __name__ == "__main__":
    unittest.main()
