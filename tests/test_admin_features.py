"""
Tests for the panel-requested admin features:
- employee categories and editing,
- tamper-evident audit log,
- tickets (personal-detail change requests),
- newest-activity-first logs, auto-refresh, default "Passed" filter and
  category filter,
- automatic upgrade of databases created by older versions.

All tests use temporary SQLite databases and synthetic employee IDs; Streamlit
is replaced with a mock for the page tests.
"""

import gc
import os
import sqlite3
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

from src.dashboard import export_utils, ui_views
from src.database import db_manager
from src.database.db_manager import EMPLOYEE_CATEGORIES, AttendanceDatabase

FACULTY, NON_TEACHING, IT_ADMIN = EMPLOYEE_CATEGORIES


def emb(seed=0):
    v = np.random.default_rng(seed).standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


class DbTestCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self.temp_dir.name) / "admin.db"
        self.db = AttendanceDatabase(db_path=self.db_path)

    def tearDown(self):
        del self.db
        gc.collect()
        self.temp_dir.cleanup()

    def raw(self, sql, params=()):
        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute(sql, params).fetchall()
            conn.commit()
            return rows
        finally:
            conn.close()

    def enroll(self, emp_id="SYN-1", name="Alpha Person", category=FACULTY, **kw):
        self.db.enroll_employee(emp_id, name, emb(hash(emp_id) % 1000), category=category, **kw)


class TestSchemaUpgrade(unittest.TestCase):
    def test_old_database_is_upgraded_without_losing_data(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = Path(tmp) / "old.db"
            conn = sqlite3.connect(path)
            conn.executescript("""
                CREATE TABLE employees (employee_id TEXT PRIMARY KEY, full_name TEXT NOT NULL,
                    embedding BLOB NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
                CREATE TABLE logs (id INTEGER PRIMARY KEY AUTOINCREMENT, employee_id TEXT,
                    date TEXT NOT NULL, time_in TEXT NOT NULL, time_out TEXT NOT NULL,
                    spoof_status TEXT NOT NULL, liveness_score REAL DEFAULT 0.0,
                    similarity_score REAL DEFAULT 0.0, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
            """)
            conn.execute("INSERT INTO employees (employee_id, full_name, embedding) VALUES (?, ?, ?)",
                         ("OLD-1", "Old Person", emb(1).tobytes()))
            conn.execute("INSERT INTO logs (employee_id, date, time_in, time_out, spoof_status) "
                         "VALUES ('OLD-1', '2026-11-01', '08:00:00 AM', '--', 'Passed')")
            conn.commit()
            conn.close()

            db = AttendanceDatabase(db_path=path)
            self.assertEqual(db.get_employee("OLD-1")["full_name"], "Old Person")
            self.assertIsNone(db.get_employee("OLD-1")["category"])
            conn = sqlite3.connect(path)
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            backfilled = conn.execute("SELECT last_event_at FROM logs").fetchone()[0]
            conn.close()
            self.assertTrue({"audit_log", "tickets"} <= tables)
            self.assertIsNotNone(backfilled, "existing log rows get an activity time")
            del db
            gc.collect()


class TestEmployeesAndAudit(DbTestCase):
    def test_enroll_records_category_and_audit_without_face_data(self):
        self.enroll(email="alpha@example.edu", contact_number="0917 123 4567")
        emp = self.db.get_employee("SYN-1")
        self.assertEqual((emp["category"], emp["email"]), (FACULTY, "alpha@example.edu"))
        entry = self.db.list_audit_log()[0]
        self.assertEqual((entry["action"], entry["target"]), ("EMPLOYEE_ENROLLED", "SYN-1"))
        self.assertNotIn("embedding", entry["details"])

    def test_invalid_values_are_rejected(self):
        with self.assertRaises(ValueError):
            self.enroll(category="Janitor")
        self.enroll()
        for changes in ({"email": "not-an-email"}, {"full_name": "  "}, {"contact_number": "abc"},
                        {"employee_id": "NEW-ID"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.db.update_employee("SYN-1", changes)

    def test_update_applies_and_audits_only_real_changes(self):
        self.enroll()
        diff = self.db.update_employee("SYN-1", {"full_name": "Alpha Renamed", "category": FACULTY},
                                       actor="Admin (dashboard)")
        self.assertEqual(diff, {"full_name": {"from": "Alpha Person", "to": "Alpha Renamed"}})
        self.assertEqual(self.db.get_employee("SYN-1")["full_name"], "Alpha Renamed")
        entry = self.db.list_audit_log()[0]
        self.assertEqual((entry["action"], entry["actor"]), ("EMPLOYEE_UPDATED", "Admin (dashboard)"))

        before = len(self.db.list_audit_log())
        self.assertEqual(self.db.update_employee("SYN-1", {"full_name": "Alpha Renamed"}), {})
        self.assertEqual(len(self.db.list_audit_log()), before, "no-op edits are not audited")
        with self.assertRaises(KeyError):
            self.db.update_employee("MISSING", {"full_name": "X"})

    def test_reenroll_keeps_category_when_not_given(self):
        self.enroll(category=IT_ADMIN)
        self.db.enroll_employee("SYN-1", "Alpha Person", emb(5))  # e.g. scanner quick-enroll
        self.assertEqual(self.db.get_employee("SYN-1")["category"], IT_ADMIN)
        self.assertEqual(self.db.list_audit_log()[0]["action"], "EMPLOYEE_RE_ENROLLED")

    def test_delete_and_reset_are_audited_and_audit_log_survives(self):
        self.enroll()
        self.db.delete_employee("SYN-1", actor="Admin (dashboard)")
        self.assertEqual(self.db.list_audit_log()[0]["action"], "EMPLOYEE_DELETED")
        self.enroll("SYN-2", "Bravo")
        self.db.reset_database(actor="Admin (dashboard)")
        actions = [e["action"] for e in self.db.list_audit_log()]
        self.assertEqual(actions[0], "DATABASE_RESET")
        self.assertIn("EMPLOYEE_DELETED", actions, "a reset never clears the audit log")
        self.assertEqual(self.db.list_employees(), [])


class TestAuditChain(DbTestCase):
    def test_chain_is_intact_then_detects_tampering(self):
        self.enroll("SYN-1")
        self.enroll("SYN-2", "Bravo")
        self.db.update_employee("SYN-2", {"category": NON_TEACHING})
        self.assertEqual(self.db.verify_audit_chain(), (True, 3, None))

        second_id = self.raw("SELECT id FROM audit_log ORDER BY id LIMIT 1 OFFSET 1")[0][0]
        self.raw("UPDATE audit_log SET actor = 'Someone else' WHERE id = ?", (second_id,))
        intact, _, broken = self.db.verify_audit_chain()
        self.assertFalse(intact)
        self.assertEqual(broken, second_id)

    def test_deleting_an_entry_is_detected(self):
        for i in range(3):
            self.enroll(f"SYN-{i}", f"Person {i}")
        first_id = self.raw("SELECT MIN(id) FROM audit_log")[0][0]
        self.raw("DELETE FROM audit_log WHERE id = ?", (first_id,))
        self.assertFalse(self.db.verify_audit_chain()[0])


class TestTickets(DbTestCase):
    def test_approve_applies_changes_and_audits(self):
        self.enroll()
        tid = self.db.create_ticket("SYN-1", {"full_name": "Alpha New", "category": FACULTY,
                                              "email": "new@example.edu"}, reason="Married name")
        ticket = self.db.get_ticket(tid)
        self.assertEqual(ticket["requested_changes"], {"full_name": "Alpha New", "email": "new@example.edu"},
                         "unchanged fields are not part of the request")
        self.assertEqual(self.db.get_employee("SYN-1")["full_name"], "Alpha Person", "nothing changes before approval")

        diff = self.db.approve_ticket(tid, actor="Admin (dashboard)", note="Verified ID")
        self.assertEqual(set(diff), {"full_name", "email"})
        self.assertEqual(self.db.get_employee("SYN-1")["full_name"], "Alpha New")
        self.assertEqual(self.db.get_ticket(tid)["status"], "APPROVED")
        actions = [e["action"] for e in self.db.list_audit_log()]
        self.assertEqual(actions[:3], ["TICKET_APPROVED", "EMPLOYEE_UPDATED", "TICKET_CREATED"])
        with self.assertRaises(ValueError):
            self.db.approve_ticket(tid)

    def test_reject_leaves_employee_unchanged(self):
        self.enroll()
        tid = self.db.create_ticket("SYN-1", {"full_name": "Wrong Name"})
        self.db.reject_ticket(tid, actor="Admin (dashboard)", note="No proof")
        self.assertEqual(self.db.get_employee("SYN-1")["full_name"], "Alpha Person")
        self.assertEqual(self.db.get_ticket(tid)["status"], "REJECTED")

    def test_invalid_requests_are_refused(self):
        self.enroll()
        with self.assertRaises(ValueError):
            self.db.create_ticket("SYN-1", {"full_name": "Alpha Person"})  # no actual change
        with self.assertRaises(ValueError):
            self.db.create_ticket("SYN-1", {"category": "Janitor"})
        with self.assertRaises(KeyError):
            self.db.create_ticket("MISSING", {"full_name": "X"})

    def test_deleting_employee_cancels_pending_tickets(self):
        self.enroll()
        tid = self.db.create_ticket("SYN-1", {"full_name": "Someone"})
        self.db.delete_employee("SYN-1")
        self.assertEqual(self.db.get_ticket(tid)["status"], "CANCELLED")
        with self.assertRaises(ValueError):
            self.db.approve_ticket(tid)


class TestExampleTickets(DbTestCase):
    def test_creates_one_of_each_kind_and_is_approvable(self):
        for i, cat in enumerate([FACULTY, NON_TEACHING, FACULTY, NON_TEACHING, FACULTY]):
            self.enroll(f"SYN-{i}", f"Person{i} Last", category=cat)
        ids = self.db.create_example_tickets(actor="Admin (dashboard)")
        self.assertEqual(len(ids), 4, "at most 4 by default")
        tickets = [self.db.get_ticket(t) for t in ids]
        kinds = [set(t["requested_changes"]) for t in tickets]
        self.assertEqual(kinds, [{"email"}, {"contact_number"}, {"full_name"}, {"category"}])
        self.assertTrue(all(t["reason"].startswith("EXAMPLE:") and t["status"] == "PENDING" for t in tickets))
        self.assertEqual(tickets[2]["requested_changes"]["full_name"], "Person2 A. Last")
        self.assertIn(tickets[3]["requested_changes"]["category"], EMPLOYEE_CATEGORIES)
        audited = [e for e in self.db.list_audit_log() if e["action"] == "TICKET_CREATED"]
        self.assertEqual(len(audited), 4)
        # Approving an example works like any ticket.
        self.db.approve_ticket(ids[0], actor="Admin (dashboard)")
        self.assertEqual(self.db.get_employee(tickets[0]["employee_id"])["email"], tickets[0]["requested_changes"]["email"])

    def test_skips_employees_with_pending_requests(self):
        self.enroll("SYN-1", "Alpha Person")
        self.assertEqual(len(self.db.create_example_tickets()), 1)
        self.assertEqual(self.db.create_example_tickets(), [], "no duplicates on a second click")

    def test_no_employees_creates_nothing(self):
        self.assertEqual(self.db.create_example_tickets(), [])


class TestNewestActivityFirst(DbTestCase):
    def test_time_out_moves_row_to_top(self):
        self.enroll("SYN-A", "Alpha")
        self.enroll("SYN-B", "Bravo", category=NON_TEACHING)
        self.db.log_attendance("SYN-A", spoof_detected=False)
        time.sleep(1.1)
        self.db.log_attendance("SYN-B", spoof_detected=False)
        with mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.db_path)}):
            self.assertEqual(list(export_utils.fetch_attendance_logs()["employee_id"]), ["SYN-B", "SYN-A"])
            time.sleep(1.1)
            self.db.log_attendance("SYN-A", spoof_detected=False)  # SYN-A times out
            df = export_utils.fetch_attendance_logs()
        self.assertEqual(list(df["employee_id"]), ["SYN-A", "SYN-B"], "latest activity is listed first")
        self.assertEqual(list(df["category"]), [FACULTY, NON_TEACHING])


def fake_streamlit(choices=None, text="", checkbox=False, button=False, submit=False):
    """Mocked Streamlit. `choices` maps a selectbox label to the option to return."""
    choices = choices or {}
    st = mock.MagicMock()
    st.columns.side_effect = lambda spec, **kw: [
        mock.MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))
    ]
    st.button.return_value = button
    st.form_submit_button.return_value = submit
    st.checkbox.return_value = checkbox
    st.text_area.return_value = ""
    st.text_input.side_effect = lambda label, value="", **kw: text if text is not None else value

    def selectbox(label, options=None, *a, **kw):
        if label in choices:
            return choices[label]
        index = kw.get("index", 0)
        return None if index is None else list(options)[index]

    st.selectbox.side_effect = selectbox
    st.session_state = {}
    st.fragment.side_effect = lambda func=None, **kw: func if func is not None else (lambda f: f)
    return st


class PageTestCase(DbTestCase):
    def render(self, view, **kwargs):
        st = fake_streamlit(**kwargs)
        with mock.patch.object(ui_views, "st", st), \
             mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.db_path)}):
            view()
        return st


class TestLogsPage(PageTestCase):
    def populate(self):
        self.enroll("SYN-F", "Faculty One", category=FACULTY)
        self.enroll("SYN-N", "Staff One", category=NON_TEACHING)
        self.db.log_attendance("SYN-F", spoof_detected=False)
        self.db.log_attendance("SYN-N", spoof_detected=False)
        self.db.log_attendance("SYN-F", spoof_detected=True, liveness_score=0.1)
        self.db.log_attendance(None, spoof_detected=True)

    def test_default_shows_passed_only_and_auto_refreshes(self):
        self.populate()
        st = self.render(ui_views.render_logs_view, text=None)
        status_call = [c for c in st.selectbox.call_args_list if c.args[0].startswith("Filter Display")][0]
        self.assertEqual(status_call.args[1][status_call.kwargs["index"]], "Passed")
        st.fragment.assert_called_once()
        self.assertEqual(st.fragment.call_args.kwargs["run_every"], ui_views.AUTO_REFRESH_SECONDS)
        shown = st.dataframe.call_args.args[0]
        self.assertTrue((shown["spoof_status"] == "Passed").all())
        self.assertEqual(list(shown.columns[:3]), ["date", "time_in", "time_out"])

    def test_category_filter(self):
        self.populate()
        st = self.render(ui_views.render_logs_view, text=None, choices={"Category": NON_TEACHING})
        shown = st.dataframe.call_args.args[0]
        self.assertEqual(list(shown["employee_id"]), ["SYN-N"])

    def test_filter_helper(self):
        self.populate()
        with mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.db_path)}):
            df = export_utils.fetch_attendance_logs()
        self.assertEqual(len(ui_views.filter_logs(df, ui_views.STATUS_ALL, ui_views.CATEGORY_NOT_ENROLLED)), 1)
        self.assertEqual(len(ui_views.filter_logs(df, ui_views.STATUS_BLOCKED, FACULTY)), 1)
        self.assertEqual(len(ui_views.filter_logs(df, ui_views.STATUS_ALL, search="staff")), 1)


class TestPersonnelEditPage(PageTestCase):
    def test_save_changes_updates_employee_with_dashboard_actor(self):
        self.enroll()
        st = self.render(ui_views.render_manage_personnel_view, text=None, submit=True,
                         choices={"Category": IT_ADMIN})
        self.assertEqual(self.db.get_employee("SYN-1")["category"], IT_ADMIN)
        entry = self.db.list_audit_log()[0]
        self.assertEqual((entry["action"], entry["actor"]), ("EMPLOYEE_UPDATED", ui_views.DASHBOARD_ACTOR))
        self.assertIn("Saved 1 change", st.session_state["personnel_flash"])


class TestTicketsPage(PageTestCase):
    def test_approve_button_applies_ticket(self):
        self.enroll()
        tid = self.db.create_ticket("SYN-1", {"full_name": "Alpha Approved"})
        self.render(ui_views.render_tickets_view, text=None, button=True)
        self.assertEqual(self.db.get_ticket(tid)["status"], "APPROVED")
        self.assertEqual(self.db.get_employee("SYN-1")["full_name"], "Alpha Approved")

    def test_log_request_on_behalf_creates_pending_ticket(self):
        self.enroll()
        self.render(ui_views.render_tickets_view, text=None, submit=True,
                    choices={"Category": NON_TEACHING})
        pending = self.db.list_tickets(status="PENDING")
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["requested_changes"], {"category": NON_TEACHING})
        self.assertIn("on behalf of SYN-1", pending[0]["submitted_by"])


class TestSecurityAlerts(PageTestCase):
    def blocked(self, emp_id, minutes_ago):
        at = (datetime.now() - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%d %H:%M:%S")
        self.raw(
            "INSERT INTO logs (employee_id, date, time_in, time_out, spoof_status, last_event_at) "
            "VALUES (?, ?, '--', '--', 'Failed (Spoof Detected, Score: 0.10)', ?)",
            (emp_id, at[:10], at),
        )

    def test_burst_of_blocked_attempts_raises_one_alert(self):
        self.enroll("SYN-1", "Alpha")
        for m in (30, 26, 22, 18):  # 4 attempts, 4 minutes apart
            self.blocked("SYN-1", m)
        alerts = self.db.find_security_alerts(threshold=3, window_minutes=10)
        self.assertEqual(len(alerts), 1)
        self.assertEqual((alerts[0]["employee_id"], alerts[0]["count"], alerts[0]["full_name"]), ("SYN-1", 4, "Alpha"))
        self.assertFalse(alerts[0]["acknowledged"])

    def test_spread_out_or_mixed_people_do_not_alert(self):
        for m in (300, 200, 100):  # far apart
            self.blocked("SYN-1", m)
        self.blocked("SYN-2", 5)
        self.blocked("UNKNOWN", 4)
        self.blocked("SYN-3", 3)  # three people, one attempt each
        self.assertEqual(self.db.find_security_alerts(threshold=3, window_minutes=10), [])

    def test_unknown_faces_can_alert(self):
        for m in (9, 6, 3):
            self.blocked("UNKNOWN", m)
        self.assertEqual(self.db.find_security_alerts(threshold=3, window_minutes=10)[0]["employee_id"], "UNKNOWN")

    def test_acknowledge_is_audited_and_reopens_on_new_attempts(self):
        for m in (9, 6, 3):
            self.blocked("UNKNOWN", m)
        alert = self.db.find_security_alerts(threshold=3, window_minutes=10)[0]
        self.db.acknowledge_alert(alert["key"], alert["count"], actor="Admin (dashboard)")
        self.assertTrue(self.db.find_security_alerts(threshold=3, window_minutes=10)[0]["acknowledged"])
        self.assertEqual(self.db.list_audit_log()[0]["action"], "ALERT_ACKNOWLEDGED")
        self.blocked("UNKNOWN", 1)  # the same burst continues
        reopened = self.db.find_security_alerts(threshold=3, window_minutes=10)[0]
        self.assertEqual((reopened["count"], reopened["acknowledged"]), (4, False))
        self.assertEqual(reopened["key"], alert["key"])

    def test_logs_page_shows_alert_and_acknowledge_button_works(self):
        for m in (9, 6, 3):
            self.blocked("UNKNOWN", m)
        st = self.render(ui_views.render_logs_view, text=None, button=True)
        self.assertIn("security alert", st.error.call_args_list[0].args[0])
        self.assertTrue(all(a["acknowledged"] for a in self.db.find_security_alerts()))


class TestTicketTextIsEscaped(PageTestCase):
    def test_names_and_reasons_cannot_inject_formatting_or_links(self):
        self.enroll("SYN-1", "Evil **Bold** [click](http://example.invalid)")
        self.db.create_ticket("SYN-1", {"category": IT_ADMIN}, reason="see [here](http://example.invalid)")
        st = self.render(ui_views.render_tickets_view, text=None)
        header = next(c.args[0] for c in st.markdown.call_args_list if "Ticket #" in c.args[0])
        self.assertNotIn("**Bold**", header)
        self.assertNotIn("](http", header)
        self.assertIn(r"\*\*Bold\*\*", header)
        reason = [c.args[0] for c in st.caption.call_args_list if c.args[0].startswith("Reason:")][0]
        self.assertNotIn("](http", reason)

    def test_md_escape(self):
        self.assertEqual(ui_views.md_escape("a*b_[c](d)"), r"a\*b\_\[c\]\(d\)")


class TestAuditPage(PageTestCase):
    def test_audit_page_lists_entries_and_verifies(self):
        self.enroll()
        self.db.update_employee("SYN-1", {"category": IT_ADMIN})
        st = self.render(ui_views.render_audit_view, button=True)
        shown = st.dataframe.call_args.args[0]
        self.assertEqual(list(shown["Action"]), ["Employee details changed", "Employee enrolled"])
        self.assertIn("Category: Faculty Member → IT Administrator", shown["Details"].iloc[0])
        st.success.assert_called()
        self.assertIn("intact", st.success.call_args.args[0])


class TestEnrollmentGuards(PageTestCase):
    def test_existing_id_is_not_replaced_without_confirmation(self):
        self.enroll()
        st = fake_streamlit(text="SYN-1", submit=True, choices={"Category": FACULTY})
        st.camera_input.return_value = mock.Mock(read=mock.Mock(return_value=b"x"))
        recognition = mock.Mock()
        with mock.patch.object(ui_views, "st", st), \
             mock.patch.dict(os.environ, {"DCCP_DB_PATH": str(self.db_path)}), \
             mock.patch.object(ui_views, "FaceRecognitionEngine", return_value=recognition):
            ui_views.render_enrollment_view()
        recognition.extract_embedding.assert_not_called()
        self.assertIn("already enrolled", st.error.call_args.args[0])

    def test_category_is_required(self):
        st = fake_streamlit(text="SYN-9", submit=True, choices={"Category": None})
        st.camera_input.return_value = mock.Mock()
        with mock.patch.object(ui_views, "st", st):
            ui_views.render_enrollment_view()
        self.assertIn("category", st.error.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
