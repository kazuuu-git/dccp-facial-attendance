"""
Tests for schedules: rules, storage, CSV import, the scanner's forgotten
time-out handling, schedule compliance, the Daily Time Record and the pages.

The instructor example: classes 7:30-8:50 and 3:30-5:00 on the same day.
All tests use temporary databases and synthetic employees.
"""

import gc
import os
import sqlite3
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.dashboard import analytics, export_utils, ui_views
from src.database import db_manager, schedule_rules
from src.database.db_manager import AttendanceDatabase

MON = date(2026, 11, 23)  # a Monday
SPLIT = [{"day": "Mon", "start": "07:30", "end": "08:50", "label": "IT 101"},
         {"day": "Mon", "start": "15:30", "end": "17:00", "label": "IT 205"}]


def at(hhmm, day=MON):
    return datetime.combine(day, datetime.strptime(hhmm, "%H:%M").time())


class TestRules(unittest.TestCase):
    def test_normalize_validates(self):
        out = schedule_rules.normalize_blocks(SPLIT)
        self.assertEqual([(b["weekday"], b["start"]) for b in out], [(0, "07:30"), (0, "15:30")])
        for bad in ([{"day": "Xyz", "start": "07:00", "end": "08:00"}],
                    [{"day": "Mon", "start": "09:00", "end": "08:00"}],
                    [{"day": "Mon", "start": "7.30", "end": "08:00"}],
                    [{"day": "Mon", "start": "07:00", "end": "09:00"}, {"day": "Mon", "start": "08:00", "end": "10:00"}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                schedule_rules.normalize_blocks(bad)

    def test_new_session_only_near_a_later_block_start(self):
        blocks = schedule_rules.normalize_blocks(SPLIT)
        new = schedule_rules.should_start_new_session
        self.assertTrue(new(blocks, at("07:25"), at("15:25")), "forgot to time out after the 7:30 class")
        self.assertFalse(new(blocks, at("07:25"), at("08:55")), "leaving after class is a normal time-out")
        self.assertFalse(new(blocks, at("07:25"), at("12:00")), "midday, not near a class start")
        self.assertFalse(new(blocks, at("15:25"), at("17:05")), "no later block")
        self.assertFalse(new([], at("07:25"), at("15:25")), "no schedule: old behaviour")

    def test_effective_blocks_prefers_own_schedule_in_its_dates(self):
        rows = [
            {"owner_type": "TEMPLATE", "owner_id": "Faculty Member", "weekday": 0, "start": "08:00",
             "end": "17:00", "label": "", "valid_from": None, "valid_to": None},
            {"owner_type": "EMPLOYEE", "owner_id": "F1", "weekday": 2, "start": "07:30",
             "end": "08:50", "label": "", "valid_from": "2026-08-12", "valid_to": "2026-12-20"},
        ]
        src, blocks = schedule_rules.effective_blocks(rows, "F1", "Faculty Member", MON)
        self.assertEqual((src, blocks), ("custom", []), "own schedule applies even on a day without classes")
        src, blocks = schedule_rules.effective_blocks(rows, "F1", "Faculty Member", date(2027, 1, 4))
        self.assertEqual((src, len(blocks)), ("template", 1), "after the semester, back to the template")
        self.assertEqual(schedule_rules.effective_blocks(rows, "X", None, MON)[0], "none")


class DbCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path = Path(self.tmp.name) / "sched.db"
        self.db = AttendanceDatabase(db_path=self.path)
        self.db.enroll_employee("F1", "Faculty One", np.ones(512, dtype=np.float32), category="Faculty Member")

    def tearDown(self):
        del self.db
        gc.collect()
        self.tmp.cleanup()


class TestStorage(DbCase):
    def test_sample_templates_are_seeded_for_every_category(self):
        rows = self.db.list_schedule_rows()
        cats = {r["owner_id"] for r in rows if r["owner_type"] == "TEMPLATE"}
        self.assertEqual(cats, set(db_manager.EMPLOYEE_CATEGORIES))
        self.assertTrue(all(r["label"].startswith("SAMPLE") for r in rows))

    def test_save_clear_and_audit(self):
        self.db.save_employee_schedule("F1", SPLIT, "2026-08-12", "2026-12-20", actor="Admin (dashboard)")
        self.assertEqual(self.db.effective_schedule("F1", MON)[0], "custom")
        self.assertEqual(self.db.list_audit_log()[0]["action"], "SCHEDULE_UPDATED")
        self.assertTrue(self.db.clear_employee_schedule("F1"))
        self.assertEqual(self.db.effective_schedule("F1", MON)[0], "template")
        with self.assertRaises(KeyError):
            self.db.save_employee_schedule("MISSING", SPLIT)
        with self.assertRaises(ValueError):
            self.db.save_employee_schedule("F1", SPLIT, "2026-12-20", "2026-08-12")

    def test_csv_import(self):
        csv_text = ("employee_id,day,start,end,label,valid_from,valid_to\n"
                    "F1,Mon,07:30,08:50,IT 101,2026-08-12,2026-12-20\n"
                    "F1,Mon,15:30,17:00,IT 205,2026-08-12,2026-12-20\n"
                    "NOPE,Mon,07:30,08:50,,,\n"
                    "F1X,Funday,07:30,08:50,,,\n")
        imported, errors = self.db.import_schedules_csv(csv_text)
        self.assertEqual(imported, 1)
        self.assertEqual(len(errors), 2)
        self.assertEqual(len(self.db.effective_schedule("F1", MON)[1]), 2)
        self.assertEqual(self.db.import_schedules_csv("a,b\n1,2\n")[0], 0)

    def test_delete_employee_removes_their_schedule(self):
        self.db.save_employee_schedule("F1", SPLIT)
        self.db.delete_employee("F1")
        self.assertFalse([r for r in self.db.list_schedule_rows() if r["owner_type"] == "EMPLOYEE"])


class TestScannerForgottenTimeOut(DbCase):
    def scan(self, hhmm):
        with mock.patch.object(db_manager, "datetime") as fake_dt:
            fake_dt.now.return_value = at(hhmm)
            fake_dt.strptime.side_effect = datetime.strptime
            return self.db.log_attendance("F1", spoof_detected=False)

    def rows(self):
        conn = sqlite3.connect(self.path)
        try:
            return conn.execute("SELECT time_in, time_out FROM logs ORDER BY id").fetchall()
        finally:
            conn.close()

    def test_forgot_to_time_out_between_classes(self):
        self.db.save_employee_schedule("F1", SPLIT)
        self.assertEqual(self.scan("07:25"), "TIME_IN")
        self.assertEqual(self.scan("15:25"), "TIME_IN", "near the 3:30 class: a new session, not a time-out")
        self.assertEqual(self.scan("17:02"), "TIME_OUT")
        self.assertEqual(self.rows(), [("07:25:00 AM", "--"), ("03:25:00 PM", "05:02:00 PM")])

    def test_normal_split_day_unchanged(self):
        self.db.save_employee_schedule("F1", SPLIT)
        self.assertEqual([self.scan(t) for t in ("07:25", "08:55", "15:25", "17:02")],
                         ["TIME_IN", "TIME_OUT", "TIME_IN", "TIME_OUT"])

    def test_no_schedule_keeps_alternating(self):
        self.db.update_employee("F1", {"category": "Faculty Member"})
        conn = sqlite3.connect(self.path)
        conn.execute("DELETE FROM schedule_blocks")
        conn.commit()
        conn.close()
        self.assertEqual([self.scan(t) for t in ("07:25", "15:25")], ["TIME_IN", "TIME_OUT"])


def logs_frame(rows):
    return pd.DataFrame([dict(employee_id="F1", full_name="Faculty One", category="Faculty Member",
                              date=MON.isoformat(), time_in=i, time_out=o, spoof_status="Passed")
                         for i, o in rows])


EMPLOYEES = pd.DataFrame([{"employee_id": "F1", "full_name": "Faculty One", "category": "Faculty Member",
                           "created_at": "2026-11-01 08:00:00"}])
ROWS = [{"owner_type": "EMPLOYEE", "owner_id": "F1", "weekday": b["weekday"], "start": b["start"],
         "end": b["end"], "label": b["label"], "valid_from": None, "valid_to": None}
        for b in schedule_rules.normalize_blocks(SPLIT)]


class TestCompliance(unittest.TestCase):
    def compliance(self, rows, now=at("23:00")):
        sessions = analytics.sessions_from_logs(logs_frame(rows))
        return analytics.schedule_compliance(sessions, EMPLOYEES, ROWS, MON, MON, now=now)

    def results(self, rows, **kw):
        return list(self.compliance(rows, **kw)["result"])

    def test_examples(self):
        self.assertEqual(self.results([("07:25:00 AM", "08:55:00 AM"), ("03:25:00 PM", "05:02:00 PM")]),
                         ["On time", "On time"])
        self.assertEqual(self.results([("07:48:00 AM", "08:55:00 AM"), ("03:25:00 PM", "05:02:00 PM")]),
                         ["Late", "On time"])
        self.assertEqual(self.results([("07:25:00 AM", "--"), ("03:25:00 PM", "05:02:00 PM")]),
                         ["Missing time-out", "On time"])
        self.assertEqual(self.results([("03:25:00 PM", "05:02:00 PM")]), ["Absent", "On time"])
        self.assertEqual(self.results([("07:25:00 AM", "08:20:00 AM"), ("03:25:00 PM", "05:02:00 PM")]),
                         ["Undertime", "On time"])

    def test_minutes_and_unfinished_blocks(self):
        comp = self.compliance([("07:48:00 AM", "08:20:00 AM")])
        first = comp.iloc[0]
        self.assertEqual((first["minutes_late"], first["minutes_undertime"]), (18.0, 30.0))
        self.assertEqual(first["result"], "Late, Undertime")
        self.assertEqual(len(self.compliance([("07:25:00 AM", "08:55:00 AM")], now=at("12:00"))), 1,
                         "the 3:30 class has not happened yet at noon")

    def test_hours_are_sum_of_sessions(self):
        daily = analytics.daily_attendance(logs_frame([("07:30:00 AM", "09:00:00 AM"), ("03:30:00 PM", "05:00:00 PM")]))
        self.assertAlmostEqual(daily.iloc[0]["hours"], 3.0)

    def test_dtr_layout(self):
        rows = [("07:48:00 AM", "08:55:00 AM"), ("03:25:00 PM", "04:40:00 PM")]
        sessions = analytics.sessions_from_logs(logs_frame(rows))
        comp = analytics.schedule_compliance(sessions, EMPLOYEES, ROWS, MON, MON, now=at("23:00"))
        dtr = analytics.daily_time_record(sessions, comp, "F1", 2026, 11)
        self.assertEqual(len(dtr), 30)
        day = dtr[dtr["Day"] == 23].iloc[0]
        self.assertEqual((day["AM Arrival"], day["AM Departure"], day["PM Arrival"], day["PM Departure"]),
                         ("07:48", "08:55", "03:25", "04:40"))
        # 18 min late + 20 min early = 38 min
        self.assertEqual((day["Undertime Hours"], day["Undertime Minutes"]), (0, 38))
        self.assertEqual(dtr[dtr["Day"] == 24].iloc[0]["AM Arrival"], "")



class TestDtrCalendar(unittest.TestCase):
    """F1 has classes only on Mondays (7:30-8:50, 3:30-5:00); enrolled Nov 10."""

    def statuses(self, scans):
        logs = pd.DataFrame([dict(employee_id="F1", full_name="Faculty One", category="Faculty Member",
                                  date=d, time_in=i, time_out=o, spoof_status="Passed") for d, i, o in scans])
        employees = EMPLOYEES.assign(created_at="2026-11-10 08:00:00")
        today = date(2026, 11, 27)
        sessions = analytics.sessions_from_logs(logs)
        comp = analytics.schedule_compliance(sessions, employees, ROWS, date(2026, 11, 1), today,
                                             now=datetime(2026, 11, 27, 23, 0))
        days = analytics.dtr_day_statuses(sessions, comp, employees.iloc[0].to_dict(), ROWS, 2026, 11, today)
        return days, {r["date"].day: r for r in days.to_dict("records")}

    def test_day_colours_follow_the_schedule(self):
        days, by_day = self.statuses([
            ("2026-11-16", "07:48:00 AM", "08:55:00 AM"), ("2026-11-16", "03:25:00 PM", "05:01:00 PM"),  # late
            ("2026-11-23", "03:25:00 PM", "05:01:00 PM"),                                                # part absent
            ("2026-11-24", "09:00:00 AM", "10:00:00 AM"),                                                # Tue, extra
        ])
        self.assertEqual(len(days), 30)
        self.assertEqual(by_day[2]["status"], analytics.DAY_NOT_ENROLLED)
        self.assertEqual(by_day[16]["status"], analytics.DAY_ISSUE)
        self.assertEqual(by_day[23]["status"], analytics.DAY_PART_ABSENT)
        self.assertEqual(by_day[24]["status"], analytics.DAY_UNSCHEDULED)
        self.assertEqual(by_day[22]["status"], analytics.DAY_NO_SCHEDULE, "Sunday: no classes, never absent")
        self.assertEqual(by_day[30]["status"], analytics.DAY_SCHEDULED, "future Monday")
        self.assertEqual(by_day[16]["times"], ["7:48 AM – 8:55 AM", "3:25 PM – 5:01 PM"])
        self.assertTrue(any("7:30 AM – 8:50 AM" in d and "18 min late" in d for d in by_day[16]["details"]))
        counts = analytics.dtr_status_counts(days)
        self.assertEqual(counts[analytics.DAY_ISSUE], 1)

    def test_absent_on_time_and_no_time_out(self):
        _, by_day = self.statuses([
            ("2026-11-16", "07:25:00 AM", "08:55:00 AM"), ("2026-11-16", "03:25:00 PM", "05:01:00 PM"),
            ("2026-11-23", "07:25:00 AM", "--"), ("2026-11-23", "03:25:00 PM", "05:01:00 PM"),
        ])
        self.assertEqual(by_day[16]["status"], analytics.DAY_ON_TIME)
        self.assertEqual(by_day[23]["status"], analytics.DAY_NO_TIME_OUT)
        self.assertEqual(by_day[23]["times"][0], "7:25 AM – no out")
        _, none = self.statuses([])
        self.assertEqual(none[16]["status"], analytics.DAY_ABSENT)

    def test_month_calendar_html(self):
        from src.dashboard.dtr_calendar import month_calendar_html
        days, _ = self.statuses([("2026-11-16", "07:48:00 AM", "08:55:00 AM")])
        page = month_calendar_html(days, 2026, 11, today=date(2026, 11, 27))
        self.assertEqual(page.count('class="dccp-mc-head"'), 7)
        self.assertEqual(page.count('class="dccp-mc-num"'), 30, "one box per day")
        self.assertIn(">27<span class=\"dccp-mc-tag\">Today</span>", page)
        self.assertIn("dccp-mc-day absent", page)       # Nov 23, no scans
        self.assertIn("Late or left early", page)        # legend
        self.assertIn("7:48 AM – 8:55 AM", page)            # full time in the hover text
        self.assertIn('class="dccp-mc-times">7:48–8:55<', page)  # compact in the box
        # Nov 1 2026 is a Sunday, so the grid starts without blank boxes.
        first_box = page.split('class="dccp-mc-head">Sat</div>')[1]
        self.assertTrue(first_box.startswith('<div class="dccp-mc-day none'))


def fake_st():
    st = mock.MagicMock()
    st.columns.side_effect = lambda spec, **kw: [mock.MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.tabs.side_effect = lambda labels: [mock.MagicMock() for _ in labels]
    st.selectbox.side_effect = lambda label, options=None, *a, **k: list(options)[k.get("index", 0) or 0]
    st.data_editor.side_effect = lambda frame, **kw: frame
    st.date_input.return_value = None
    st.button.return_value = False
    st.file_uploader.return_value = None
    st.session_state = {}
    return st


class TestPages(DbCase):
    def render(self, view, st):
        with mock.patch.object(ui_views, "st", st), mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.path)}):
            view()

    def test_schedules_page_shows_template_and_saves_own_schedule(self):
        st = fake_st()
        st.button.side_effect = lambda label, **kw: label.startswith("Save as this employee")
        self.render(ui_views.render_schedules_view, st)
        self.assertEqual(self.db.effective_schedule("F1", MON)[0], "custom",
                         "saving the pre-filled template creates the employee's own schedule")
        self.assertIn("Saved F1", st.session_state["schedules_flash"])

    def test_dtr_page_renders_and_offers_download(self):
        self.db.log_attendance("F1", spoof_detected=False)
        st = fake_st()
        self.render(ui_views.render_dtr_view, st)
        st.dataframe.assert_called()
        self.assertIn("dccp-mc-day", st.html.call_args.args[0], "month calendar shown")
        self.assertTrue(st.download_button.call_args.kwargs["file_name"].startswith("DTR_F1_"))

    KEY = "schedule_editor_F1"

    def row_ids(self, st):
        return st.session_state[f"{self.KEY}_rows"]

    def test_save_refused_while_a_row_is_invalid(self):
        st = fake_st()
        self.render(ui_views.render_schedules_view, st)          # fills the rows from the template
        first = self.row_ids(st)[0]
        st.session_state[f"{self.KEY}_{first}_start"] = "3:30"   # no AM/PM
        st.button.side_effect = lambda label, **kw: label.startswith("Save as this employee")
        self.render(ui_views.render_schedules_view, st)
        self.assertNotEqual(self.db.effective_schedule("F1", MON)[0], "custom")
        self.assertTrue(any("AM or PM" in c.args[0] for c in st.warning.call_args_list))
        self.assertTrue(any("fix the rows" in c.args[0] for c in st.error.call_args_list))

    def test_trash_button_deletes_row_and_add_block_adds_one(self):
        st = fake_st()
        self.render(ui_views.render_schedules_view, st)
        ids = self.row_ids(st)
        before = len(ids)
        with mock.patch.object(ui_views, "st", st):
            ui_views._delete_row(self.KEY, ids[1])               # what the trash button does
            self.assertNotIn(f"{self.KEY}_{ids[1]}_start", st.session_state)
            ui_views._add_row(self.KEY)                          # Add block: empty row, ignored until filled
        self.assertEqual(len(self.row_ids(st)), before)
        st.button.side_effect = lambda label, **kw: label.startswith("Save as this employee")
        self.render(ui_views.render_schedules_view, st)
        self.assertTrue(any("unsaved changes" in c.args[0] for c in st.caption.call_args_list))
        source, _ = self.db.effective_schedule("F1", MON)
        self.assertEqual(source, "custom")
        saved = [r for r in self.db.list_schedule_rows() if r["owner_id"] == "F1"]
        self.assertEqual(len(saved), before - 1, "the deleted row is gone; the empty new row is ignored")

    def test_discard_restores_the_saved_rows(self):
        st = fake_st()
        self.render(ui_views.render_schedules_view, st)
        ids = list(self.row_ids(st))
        with mock.patch.object(ui_views, "st", st):
            original = ui_views._draft_frame(self.KEY)
            ui_views._delete_row(self.KEY, ids[0])
            ui_views._load_draft(self.KEY, original)             # what Discard changes does
            restored = ui_views._draft_frame(self.KEY)
        self.assertEqual(ui_views._frame_signature(restored), ui_views._frame_signature(original))

    def test_schedules_page_shows_weekly_calendar(self):
        st = fake_st()
        self.render(ui_views.render_schedules_view, st)
        pages = [c.args[0] for c in st.html.call_args_list]
        self.assertEqual(len(pages), 2, "one calendar on each editing tab")
        self.assertIn("SAMPLE class A", pages[0])
        self.assertIn("7:30 - 8:50", pages[0])


class TestTwelveHourEntry(unittest.TestCase):
    def test_parse_time_input(self):
        from datetime import time
        parse = schedule_rules.parse_time_input
        for text, expected in [("7:30 AM", time(7, 30)), ("7:30am", time(7, 30)), ("3:30 pm", time(15, 30)),
                               ("3:30 P.M.", time(15, 30)), ("7 PM", time(19, 0)), ("730pm", time(19, 30)),
                               ("12:00 PM", time(12, 0)), ("12:15 AM", time(0, 15)), ("13:00", time(13, 0)),
                               ("19:30", time(19, 30)), ("00:30", time(0, 30))]:
            self.assertEqual(parse(text), expected, text)
        for bad in ("7:30", "3:30", "13:30 PM", "0:30 AM", "7:75 AM", "seven", "", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                parse(bad)
        with self.assertRaisesRegex(ValueError, "AM or PM"):
            parse("3:30")

    def test_format_and_stored_values(self):
        self.assertEqual(schedule_rules.format_12h("07:30"), "7:30 AM")
        self.assertEqual(schedule_rules.format_12h("15:05"), "3:05 PM")
        self.assertEqual(schedule_rules.format_12h("12:00"), "12:00 PM")
        self.assertEqual(schedule_rules.format_12h("00:10"), "12:10 AM")
        # Stored/CSV values stay 24-hour; CSV may also use 12-hour.
        self.assertEqual(schedule_rules.normalize_blocks(
            [{"day": "Mon", "start": "3:30 PM", "end": "17:00"}])[0]["start"], "15:30")

    def test_editor_rows_and_problems(self):
        frame = pd.DataFrame([
            {"Day": "Mon", "Start": "7:30 AM", "End": "8:50 AM", "Label": "IT 101"},
            {"Day": "Tue", "Start": "3:30", "End": "5:00 PM", "Label": "ambiguous"},
            {"Day": "Wed", "Start": "5:00 PM", "End": "3:00 PM", "Label": "backwards"},
            {"Day": "Thu", "Start": "", "End": "", "Label": ""},
        ])
        blocks, problems = ui_views._frame_to_blocks(frame)
        self.assertEqual([(b["day"], b["label"]) for b in blocks], [("Mon", "IT 101")])
        self.assertEqual(len(problems), 2, "a new empty row is ignored")
        self.assertTrue(problems[0].startswith("Row 2:") and "AM or PM" in problems[0])
        self.assertTrue(problems[1].startswith("Row 3:"))
        self.assertEqual(list(ui_views._blocks_frame(schedule_rules.normalize_blocks(SPLIT))["Start"]),
                         ["7:30 AM", "3:30 PM"])


class TestWeekCalendar(unittest.TestCase):
    def test_blocks_placed_by_day_and_time(self):
        from src.dashboard.schedule_calendar import HOUR_PX, week_calendar_html
        page = week_calendar_html([
            {"day": "Tue", "start": "07:30", "end": "08:30", "label": "MLS 315 (R206)"},
            {"day": "Fri", "start": "15:30", "end": "16:30", "label": "MLS 313 (A403)"},
            {"day": "Fri", "start": "16:30", "end": "19:30", "label": "MLS 315L (A204A)"},
        ], today_weekday=4)
        heads = page.split('class="dccp-cal-head')[1:]
        self.assertEqual([h.split(">")[1].split("<")[0] for h in heads],
                         ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"], "week starts on Sunday")
        self.assertIn("dccp-cal-today", heads[5], "Friday highlighted")
        self.assertIn(">Today<", heads[5], "today is labelled")
        self.assertNotIn(">Today<", "".join(heads[:5] + heads[6:]))
        self.assertIn("7:30 - 8:30", page)
        self.assertIn("4:30 - 7:30", page)
        self.assertIn(f"top:{0.5 * HOUR_PX:.1f}px;height:{HOUR_PX:.1f}px", page, "7:30-8:30 from a 7am start")
        self.assertIn(f"height:{3 * HOUR_PX:.1f}px", page, "three-hour lab")
        self.assertIn(">7am<", page)
        self.assertIn(">8pm<", page)
        self.assertNotIn("No scheduled blocks", page)

    def test_range_widens_labels_are_escaped_and_bad_rows_skipped(self):
        from src.dashboard.schedule_calendar import week_calendar_html
        page = week_calendar_html([
            {"day": "Sat", "start": "06:00", "end": "07:00", "label": "<b>x</b>"},
            {"day": "Sun", "start": "21:00", "end": "22:30", "label": "Late class"},
            {"day": "Mon", "start": "10:00", "end": "09:00", "label": "invalid"},
            {"day": "Nope", "start": "10:00", "end": "11:00", "label": "invalid day"},
        ])
        self.assertIn(">6am<", page)
        self.assertIn(">10pm<", page)
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", page)
        self.assertNotIn("<b>x</b>", page)
        self.assertNotIn("invalid", page)
        self.assertNotIn("dccp-cal-today", page.split("</style>")[1])
        self.assertIn("No scheduled blocks", week_calendar_html([]))


if __name__ == "__main__":
    unittest.main()
