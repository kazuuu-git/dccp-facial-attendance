"""
Tests for src/dashboard/predictive.py (lateness forecast + attendance check-in
watchlist) and the Predictive tab on Analytics.
"""

import gc
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd

from src.dashboard import analytics, export_utils, predictive, ui_views
from src.database import test_data
from src.database.db_manager import AttendanceDatabase


def _synthetic_compliance() -> pd.DataFrame:
    """
    24 scheduled blocks across 2 employees over 3 weeks:
    - EMP-LATE is late on 75% of early morning blocks (07:30-09:00).
    - EMP-OK is consistently on time across afternoon blocks (13:00-17:00).
    """
    rows = []
    base = date(2026, 11, 2)  # Monday
    for week in range(3):
        for offset in range(4):  # Mon..Thu
            d = base + timedelta(days=week * 7 + offset)
            is_late = offset in (0, 1, 2)
            rows.append({
                "date": d,
                "employee_id": "EMP-LATE",
                "full_name": "Habitual Late",
                "category": "Faculty Member",
                "block": "Morning Class",
                "scheduled": "07:30-09:00",
                "time_in": "07:55 AM" if is_late else "07:28 AM",
                "time_out": "09:02 AM",
                "minutes_late": 25.0 if is_late else 0.0,
                "minutes_undertime": 0.0,
                "result": "Late" if is_late else "On time",
            })
            rows.append({
                "date": d,
                "employee_id": "EMP-OK",
                "full_name": "Punctual Staff",
                "category": "Non-Teaching Personnel",
                "block": "Afternoon Shift",
                "scheduled": "13:00-17:00",
                "time_in": "12:55 PM",
                "time_out": "05:01 PM",
                "minutes_late": 0.0,
                "minutes_undertime": 0.0,
                "result": "On time",
            })
    return pd.DataFrame(rows, columns=analytics.COMPLIANCE_COLUMNS)


class TestLatenessPredictor(unittest.TestCase):
    def test_graceful_fallback_when_insufficient_data(self):
        empty_model = predictive.fit_lateness_model(pd.DataFrame(columns=analytics.COMPLIANCE_COLUMNS))
        self.assertFalse(empty_model["trained"])
        self.assertIsNone(empty_model["metrics"])
        self.assertTrue(empty_model["drivers"].empty)

    def test_model_forecasts_higher_risk_for_late_prone_slots_and_positive_influence(self):
        comp = _synthetic_compliance()
        model = predictive.fit_lateness_model(comp)
        self.assertTrue(model["trained"])
        self.assertEqual(model["sample_size"], 24)
        self.assertGreaterEqual(model["metrics"]["accuracy_pct"], 75.0)
        self.assertGreaterEqual(model["metrics"]["roc_auc"], 0.75)
        self.assertEqual(model["metrics"]["reliability"], predictive.RELIABILITY_GOOD)

        drivers = model["drivers"]
        self.assertTrue((drivers["Influence %"] >= 0.0).all(), "influence bars are always non-negative")
        self.assertAlmostEqual(float(drivers["Influence %"].sum()), 100.0, delta=0.5)

        employees = pd.DataFrame([
            {"employee_id": "EMP-LATE", "full_name": "Habitual Late", "category": "Faculty Member"},
            {"employee_id": "EMP-OK", "full_name": "Punctual Staff", "category": "Non-Teaching Personnel"},
        ])
        schedule_rows = [
            {"owner_type": "EMPLOYEE", "owner_id": "EMP-LATE", "weekday": 0, "start": "07:30", "end": "09:00",
             "label": "Morning Class", "valid_from": None, "valid_to": None},
            {"owner_type": "EMPLOYEE", "owner_id": "EMP-OK", "weekday": 0, "start": "13:00", "end": "17:00",
             "label": "Afternoon Shift", "valid_from": None, "valid_to": None},
        ]
        next_mon = date(2026, 11, 23)
        forecast = predictive.predict_upcoming_lateness(
            model, comp, employees, schedule_rows,
            from_date=next_mon, horizon_days=2, now=datetime(2026, 11, 23, 6, 0),
        )
        self.assertEqual(len(forecast), 2)
        by_emp = forecast.set_index("Employee ID")
        self.assertGreater(
            by_emp.loc["EMP-LATE", "Chance of arriving late"],
            by_emp.loc["EMP-OK", "Chance of arriving late"] + 30.0,
        )
        self.assertEqual(by_emp.loc["EMP-OK", "Risk"], predictive.RISK_LOW)
        self.assertTrue(by_emp.loc["EMP-LATE", "Main reason"])


class TestForecastHonesty(unittest.TestCase):
    """Regression tests for the review findings on the first version."""

    def test_reliability_bands(self):
        self.assertEqual(predictive.reliability_label(0.88), predictive.RELIABILITY_GOOD)
        self.assertEqual(predictive.reliability_label(0.70), predictive.RELIABILITY_FAIR)
        self.assertEqual(predictive.reliability_label(0.51), predictive.RELIABILITY_WEAK)
        self.assertEqual(predictive.reliability_label(None), predictive.RELIABILITY_WEAK)

    def test_no_overlapping_factors(self):
        labels = [label for _, label in predictive.FEATURE_SPEC]
        self.assertNotIn("Recent streak", labels)
        self.assertNotIn("Later start time", labels)
        self.assertEqual(len(predictive.FEATURE_KEYS), len(set(predictive.FEATURE_KEYS)))
        model = predictive.fit_lateness_model(_synthetic_compliance())
        drivers = model["drivers"].set_index("Factor")
        self.assertNotEqual(drivers.loc["Past late habit", "Effect"], predictive.EFFECT_REDUCES,
                            "being late before never 'helps arrive on time'")

    def test_reasons_never_repeat(self):
        import numpy as np
        contrib = np.array([0.0, 0.9, 0.0, 0.0, 0.0, 0.8])  # early morning + busy day
        why = predictive._explain_block_prediction(
            prob=0.6, contrib=contrib, prior_total=10, prior_late=0, recent_total=3, recent_late=0,
            start_str="07:30", weekday=1, blocks_that_day=2)
        parts = why.split(" · ")
        self.assertEqual(len(parts), len(set(parts)))
        self.assertIn("Early morning start (7:30 AM)", parts)
        self.assertIn("Busy day (2 scheduled blocks)", parts)

    def test_result_colours_match_the_calendar(self):
        colours = dict(zip(ui_views.RESULT_COLOR_DOMAIN, ui_views.RESULT_COLOR_RANGE))
        self.assertEqual(colours["Missing time-out"], "#9333ea", "purple = forgot to time out, as in the DTR calendar")
        self.assertEqual(colours["Absent"], "#dc2626")
        self.assertEqual(colours["On time"], "#16a34a")
        self.assertNotEqual(colours["Undertime"], colours["Missing time-out"])


class TestRetentionRiskAndTestDataIntegration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self.temp_dir.name) / "predictive.db"
        self.db = AttendanceDatabase(db_path=self.db_path)

    def tearDown(self):
        del self.db
        gc.collect()
        self.temp_dir.cleanup()

    def test_insufficient_blocks_not_falsely_flagged(self):
        employees = pd.DataFrame([
            {"employee_id": "NEW-1", "full_name": "Brand New", "category": "Faculty Member"}
        ])
        comp = _synthetic_compliance().iloc[:2].assign(employee_id="NEW-1")
        risk = predictive.retention_risk_table(comp, employees)
        self.assertEqual(risk.iloc[0]["Priority"], predictive.RISK_INSUFFICIENT)
        self.assertTrue(pd.isna(risk.iloc[0]["Attention score"]))

    def test_end_to_end_on_seeded_30_day_test_dataset(self):
        now = datetime(2026, 11, 28, 12, 0)
        test_data.load_test_data(self.db, now=now, seed=2026)

        with mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.db_path)}):
            logs = export_utils.fetch_attendance_logs()
            employees = export_utils.fetch_enrolled_employees()

        sessions = analytics.sessions_from_logs(logs)
        schedule_rows = self.db.list_schedule_rows()
        comp = analytics.schedule_compliance(
            sessions, employees, schedule_rows,
            now.date() - timedelta(days=29), now.date(), now=now,
        )

        model = predictive.fit_lateness_model(comp)
        self.assertTrue(model["trained"])
        self.assertGreater(model["sample_size"], 100)

        forecast = predictive.predict_upcoming_lateness(
            model, comp, employees, schedule_rows, from_date=now.date(), horizon_days=7, now=now,
        )
        self.assertFalse(forecast.empty)

        # High-issue profiles (TEST-F02, TEST-N02) must rank top-2 above punctual TEST-F03
        risk_table = predictive.retention_risk_table(comp, employees)
        self.assertEqual(set(risk_table.iloc[:2]["Employee ID"]), {"TEST-F02", "TEST-N02"})
        risk = risk_table.set_index("Employee ID")
        self.assertGreater(risk.loc["TEST-F02", "Attention score"], risk.loc["TEST-F03", "Attention score"] + 15.0)
        self.assertGreater(risk.loc["TEST-N02", "Attention score"], risk.loc["TEST-F03", "Attention score"] + 8.0)
        self.assertEqual(risk.loc["TEST-F03", "Priority"], predictive.RISK_LOW)

        # Verify Analytics UI renders horizontal-label Altair charts and plain-English metrics
        from tests.test_analytics import fake_streamlit
        st = fake_streamlit()
        with mock.patch.object(ui_views, "st", st), \
             mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.db_path)}):
            ui_views.render_analytics_view()
        metric_labels = [c.args[0] for c in st.metric.call_args_list]
        self.assertIn("Forecast reliability", metric_labels)
        self.assertNotIn("Forecast accuracy", metric_labels, "accuracy is misleading when most shifts are on time")
        self.assertNotIn("ROC-AUC", metric_labels)
        self.assertNotIn("Brier score", metric_labels)
        chart_spec = st.altair_chart.call_args_list[-1].args[0].to_dict()
        self.assertEqual(chart_spec["encoding"]["x"]["axis"]["labelAngle"], 0)


if __name__ == "__main__":
    unittest.main()
