"""
Milestone 2: SQLite Attendance Database Manager
Owner: Earl (Adapter & Full Implementation)

Provides persistent SQLite storage for:
  1. Enrolled employee facial embeddings (512-D float32 vectors) and profile
     details (name, category, contact details).
  2. Attendance event logs (TIME_IN, TIME_OUT, SPOOF_BLOCKED).
  3. A tamper-evident audit log of administrative changes.
  4. Tickets: requests to change an employee's personal details, approved or
     rejected by an administrator.

Compatible with:
  - Scanner pipeline (app_scanner.py)
  - Streamlit dashboard (src/dashboard/export_utils.py, ui_views.py)

Existing databases are upgraded in place on first use: missing columns and
tables are added; no data is removed.
"""

import hashlib
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

from src.database import schedule_rules

# Canonical database path: <project_root>/data/attendance.db
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "attendance.db"

# Personnel categories used by the institution.
EMPLOYEE_CATEGORIES = ("Faculty Member", "Non-Teaching Personnel", "IT Administrator")

# Profile fields an administrator (or an approved ticket) may change.
# employee_id is deliberately not editable: attendance logs reference it.
EDITABLE_EMPLOYEE_FIELDS = ("full_name", "category", "email", "contact_number")

# Actor recorded in the audit log when no specific actor is given
# (scanner quick-enroll, command-line utilities, tests).
SYSTEM_ACTOR = "System"

TICKET_PENDING = "PENDING"
TICKET_APPROVED = "APPROVED"
TICKET_REJECTED = "REJECTED"
TICKET_CANCELLED = "CANCELLED"
TICKET_TYPE_PROFILE_CHANGE = "PROFILE_CHANGE"

AUDIT_GENESIS_HASH = "0" * 64

# Security alerts: this many blocked attempts for the same person (or UNKNOWN)
# with no more than ALERT_WINDOW_MINUTES between consecutive attempts.
ALERT_THRESHOLD = int(os.getenv("DCCP_ALERT_THRESHOLD", "3"))
ALERT_WINDOW_MINUTES = float(os.getenv("DCCP_ALERT_WINDOW_MINUTES", "10"))
ALERT_LOOKBACK_DAYS = 7

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_CONTACT_RE = re.compile(r"^[0-9+()\-\s]{7,20}$")


def _now_str() -> str:
    """Local timestamp used for audit entries, tickets and log activity."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _ticket_notice(ticket_id: int, decision: str, note: str) -> str:
    note = " ".join((note or "").split())
    return f"HR {decision} your request to change your details (ticket #{ticket_id})." + (
        f" Note from HR: {note}" if note else "")


def validate_employee_changes(changes: Dict[str, object]) -> Dict[str, Optional[str]]:
    """
    Validates and normalises a dict of profile changes.

    Raises ValueError for unknown fields or invalid values. Empty optional
    values (email, contact_number) become None.
    """
    unknown = set(changes) - set(EDITABLE_EMPLOYEE_FIELDS)
    if unknown:
        raise ValueError(f"These fields cannot be changed: {', '.join(sorted(unknown))}")

    cleaned: Dict[str, Optional[str]] = {}
    for field, raw in changes.items():
        value = None if raw is None else str(raw).strip()
        if field == "full_name":
            if not value:
                raise ValueError("Full name cannot be empty.")
        elif field == "category":
            if value not in EMPLOYEE_CATEGORIES:
                raise ValueError(f"Category must be one of: {', '.join(EMPLOYEE_CATEGORIES)}.")
        elif field == "email":
            value = value or None
            if value is not None and not _EMAIL_RE.match(value):
                raise ValueError("Email address is not valid.")
        elif field == "contact_number":
            value = value or None
            if value is not None and not _CONTACT_RE.match(value):
                raise ValueError("Contact number may contain only digits, spaces, +, - and brackets (7-20 characters).")
        cleaned[field] = value
    return cleaned


def _audit_hash(prev_hash: str, at: str, actor: str, action: str, target: str, details: str) -> str:
    payload = "\x1f".join([prev_hash, at, actor, action, target, details])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AttendanceDatabase:
    """Manages employee embeddings, attendance logs, audit log and tickets in SQLite."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        if db_path is None:
            env_path = os.getenv("DCCP_DB_PATH")
            self.db_path = Path(env_path) if env_path else DEFAULT_DB_PATH
        else:
            self.db_path = Path(db_path)

        # Ensure the data directory exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Returns a configured SQLite connection."""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _write_transaction(self) -> Iterator[sqlite3.Cursor]:
        """
        Exclusive-write transaction for changes that are audited.

        BEGIN IMMEDIATE takes the write lock before the previous audit hash is
        read, so two writers can never chain onto the same audit entry.
        """
        conn = self._get_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()
            yield cursor
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _add_missing_columns(cursor: sqlite3.Cursor, table: str, columns: Dict[str, str]) -> None:
        existing = {row[1] for row in cursor.execute(f"PRAGMA table_info({table});").fetchall()}
        for name, decl in columns.items():
            if name not in existing:
                cursor.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl};")

    def _init_db(self) -> None:
        """Initializes tables and indexes if they do not exist, and upgrades older schemas."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # 1. Employees table: stores 512-D float32 embeddings as binary BLOBs
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS employees (
                    employee_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            self._add_missing_columns(cursor, "employees", {
                "category": "TEXT",
                "email": "TEXT",
                "contact_number": "TEXT",
                "updated_at": "TEXT",
            })

            # 2. Attendance logs table: schema matches Earl's Streamlit query
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_id TEXT,
                    date TEXT NOT NULL,
                    time_in TEXT NOT NULL,
                    time_out TEXT NOT NULL,
                    spoof_status TEXT NOT NULL,
                    liveness_score REAL DEFAULT 0.0,
                    similarity_score REAL DEFAULT 0.0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            # last_event_at: local time of the row's most recent event (time-in,
            # time-out or block). Used to list the newest activity first.
            # Attendance corrections (src/database/corrections.py): which times HR
            # entered by hand, and the correction that did it.
            self._add_missing_columns(cursor, "logs", {
                "last_event_at": "TEXT",
                "time_in_manual": "INTEGER NOT NULL DEFAULT 0",
                "time_out_manual": "INTEGER NOT NULL DEFAULT 0",
                "correction_id": "INTEGER",
            })
            cursor.execute(
                "UPDATE logs SET last_event_at = datetime(created_at, 'localtime') "
                "WHERE last_event_at IS NULL AND created_at IS NOT NULL;"
            )

            # 3. Audit log: append-only, each entry hash-chained to the previous one
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    at TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target TEXT NOT NULL DEFAULT '',
                    details TEXT NOT NULL DEFAULT '{}',
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                );
                """
            )

            # 4. Tickets: personal-detail change requests awaiting admin decision
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_id TEXT NOT NULL,
                    ticket_type TEXT NOT NULL DEFAULT 'PROFILE_CHANGE',
                    requested_changes TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    submitted_by TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    resolved_by TEXT,
                    resolution_note TEXT
                );
                """
            )

            # Performance indexes
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_logs_date ON logs(date);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_logs_employee ON logs(employee_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_logs_last_event ON logs(last_event_at);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets(status);")

            # 6. Weekly schedules: category templates and per-employee timetables
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS schedule_blocks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    owner_type TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    weekday INTEGER NOT NULL,
                    start TEXT NOT NULL,
                    end TEXT NOT NULL,
                    label TEXT NOT NULL DEFAULT '',
                    valid_from TEXT,
                    valid_to TEXT
                );
                """
            )
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_schedule_owner ON schedule_blocks(owner_type, owner_id);")
            has_templates = cursor.execute(
                "SELECT 1 FROM schedule_blocks WHERE owner_type = ? LIMIT 1;", (schedule_rules.OWNER_TEMPLATE,)
            ).fetchone()
            if not has_templates:
                # Sample templates until the institution's real schedules are entered.
                cursor.executemany(
                    "INSERT INTO schedule_blocks (owner_type, owner_id, weekday, start, end, label) VALUES (?, ?, ?, ?, ?, ?);",
                    [(schedule_rules.OWNER_TEMPLATE, cat, day, start, end, label)
                     for cat, blocks in schedule_rules.SAMPLE_TEMPLATES.items()
                     for day, start, end, label in blocks],
                )

            # 5. Acknowledged security alerts (alerts themselves are computed from logs)
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS alert_acks (
                    alert_key TEXT PRIMARY KEY,
                    acknowledged_count INTEGER NOT NULL,
                    acknowledged_at TEXT NOT NULL,
                    acknowledged_by TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT ''
                );
                """
            )

            # 6. Employee portal accounts (see src/database/portal_accounts.py).
            #    Only a salted password hash is stored, never the password.
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS portal_accounts (
                    employee_id TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    must_change INTEGER NOT NULL DEFAULT 1,
                    temp_expires_at TEXT,
                    failed_attempts INTEGER NOT NULL DEFAULT 0,
                    locked_until TEXT,
                    disabled INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    password_changed_at TEXT,
                    last_login_at TEXT
                );
                """
            )

            # 7. Portal sign-in sessions. Only a SHA-256 of each session token is
            #    stored, so a copy of the database cannot be used to sign in.
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS portal_sessions (
                    token_hash TEXT PRIMARY KEY,
                    employee_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                """
            )
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_portal_sessions_emp ON portal_sessions(employee_id);")

            # 8. Holidays (no one is expected at work) and leave (one employee
            #    is excused). See src/database/days_off.py.
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS holidays (
                    day TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    created_by TEXT NOT NULL
                );
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS leave_requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_id TEXT NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    leave_type TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    submitted_by TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    resolved_by TEXT,
                    resolution_note TEXT
                );
                """
            )
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_leave_emp ON leave_requests(employee_id, status);")

            # Messages for an employee about HR decisions, shown in the portal until read.
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    read_at TEXT
                );
                """
            )
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_notifications_emp ON notifications(employee_id, read_at);")

            # Scanner pictures taken during repeated blocked attempts (src/database/snapshots.py).
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_id TEXT NOT NULL,
                    taken_at TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    blocked_count INTEGER NOT NULL
                );
                """
            )
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_snapshots_emp ON snapshots(employee_id, taken_at);")

            # Fingerprints of exported files, to check later that a file was not changed (src/dashboard/exports.py).
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS exports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sha256 TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    rows INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    created_by TEXT NOT NULL
                );
                """
            )
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_exports_sha ON exports(sha256);")

            # Attendance scanner check-ins (src/database/scanner_status.py).
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS scanner_status (
                    name TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    stopped_at TEXT,
                    pid INTEGER
                );
                """
            )

            # Lateness policy (src/database/late_policy.py): its settings and
            # the memos and suspensions HR has recorded.
            cursor.execute("CREATE TABLE IF NOT EXISTS policy_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS disciplinary_actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_id TEXT NOT NULL,
                    step TEXT NOT NULL,
                    lates INTEGER NOT NULL,
                    late_dates TEXT NOT NULL,
                    through_date TEXT NOT NULL,
                    suspension_days TEXT NOT NULL DEFAULT '[]',
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    revoked_at TEXT,
                    revoked_by TEXT,
                    revoke_reason TEXT
                );
                """
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_disciplinary_employee ON disciplinary_actions(employee_id, status);"
            )

            # Attendance corrections: a missed scan or a wrong/missing time-out,
            # asked for by the employee in the portal or entered by HR.
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS attendance_corrections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    day TEXT NOT NULL,
                    log_id INTEGER,
                    time_in TEXT,
                    time_out TEXT,
                    old_time_out TEXT,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    requested_by TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    decided_by TEXT,
                    decided_at TEXT,
                    decision_note TEXT
                );
                """
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_corrections_emp ON attendance_corrections(employee_id, status);"
            )

    # ---------------------------------------------------------- notifications

    @staticmethod
    def _notify(cursor: sqlite3.Cursor, employee_id: str, kind: str, text: str) -> None:
        """Adds a portal notification for an employee inside the caller's write transaction."""
        cursor.execute(
            "INSERT INTO notifications (employee_id, created_at, kind, text) VALUES (?, ?, ?, ?);",
            (employee_id, _now_str(), kind, text),
        )

    def list_notifications(self, employee_id: str, unread_only: bool = True, limit: int = 20) -> List[dict]:
        """An employee's notifications, newest first."""
        conn = self._get_connection()
        try:
            return [dict(r) for r in conn.execute(
                "SELECT id, created_at, kind, text, read_at FROM notifications WHERE employee_id = ?"
                + (" AND read_at IS NULL" if unread_only else "") + " ORDER BY id DESC LIMIT ?;",
                (employee_id, int(limit)),
            ).fetchall()]
        finally:
            conn.close()

    def mark_notifications_read(self, employee_id: str) -> int:
        """Marks all of an employee's notifications as read; returns how many changed."""
        with self._write_transaction() as cursor:
            return cursor.execute(
                "UPDATE notifications SET read_at = ? WHERE employee_id = ? AND read_at IS NULL;",
                (_now_str(), employee_id),
            ).rowcount

    # ------------------------------------------------------------------ audit

    @staticmethod
    def _write_audit(
        cursor: sqlite3.Cursor, actor: str, action: str, target: str = "", details: Optional[dict] = None
    ) -> None:
        """Appends one audit entry inside the caller's write transaction."""
        prev = cursor.execute("SELECT entry_hash FROM audit_log ORDER BY id DESC LIMIT 1;").fetchone()
        prev_hash = prev[0] if prev else AUDIT_GENESIS_HASH
        at = _now_str()
        details_json = json.dumps(details or {}, sort_keys=True, ensure_ascii=False)
        entry_hash = _audit_hash(prev_hash, at, actor, action, target, details_json)
        cursor.execute(
            """
            INSERT INTO audit_log (at, actor, action, target, details, prev_hash, entry_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (at, actor, action, target, details_json, prev_hash, entry_hash),
        )

    def list_audit_log(self, limit: Optional[int] = None) -> List[dict]:
        """Returns audit entries, newest first, with details decoded."""
        query = "SELECT id, at, actor, action, target, details FROM audit_log ORDER BY id DESC"
        params: tuple = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (int(limit),)
        conn = self._get_connection()
        try:
            rows = [dict(r) for r in conn.execute(query, params).fetchall()]
        finally:
            conn.close()
        for row in rows:
            row["details"] = json.loads(row["details"] or "{}")
        return rows

    def verify_audit_chain(self) -> Tuple[bool, int, Optional[int]]:
        """
        Recomputes the hash chain.

        Returns (intact, entries_checked, first_broken_id). Any edit, deletion or
        reordering of past entries breaks the chain from that entry onward.
        """
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT id, at, actor, action, target, details, prev_hash, entry_hash FROM audit_log ORDER BY id ASC;"
            ).fetchall()
        finally:
            conn.close()
        expected_prev = AUDIT_GENESIS_HASH
        for count, row in enumerate(rows, start=1):
            recomputed = _audit_hash(row["prev_hash"], row["at"], row["actor"], row["action"],
                                     row["target"], row["details"])
            if row["prev_hash"] != expected_prev or recomputed != row["entry_hash"]:
                return False, count, row["id"]
            expected_prev = row["entry_hash"]
        return True, len(rows), None

    # -------------------------------------------------------------- employees

    def load_enrolled_embeddings(self) -> Dict[str, np.ndarray]:
        """
        Loads all enrolled employee embeddings from the database.

        Returns:
            Dict mapping employee_id to normalized 512-D float32 numpy array.
        """
        enrolled: Dict[str, np.ndarray] = {}
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT employee_id, embedding FROM employees;")
            for row in cursor.fetchall():
                emp_id = row["employee_id"]
                blob = row["embedding"]
                embedding = np.frombuffer(blob, dtype=np.float32).copy()
                if embedding.shape == (512,):
                    enrolled[emp_id] = embedding
                else:
                    print(
                        f"[WARN] Skipping {emp_id}: invalid embedding shape {embedding.shape}"
                    )
        return enrolled

    def enroll_employee(
        self,
        employee_id: str,
        full_name: str,
        embedding: np.ndarray,
        category: Optional[str] = None,
        email: Optional[str] = None,
        contact_number: Optional[str] = None,
        actor: str = SYSTEM_ACTOR,
    ) -> bool:
        """
        Enrolls or re-enrolls an employee's 512-D embedding and profile details.

        Re-enrolling an existing ID replaces the face embedding and name; category,
        email and contact number are only changed when a value is given. The change
        is recorded in the audit log (never the embedding itself).

        Returns:
            True if enrollment succeeded.
        """
        arr = np.asarray(embedding, dtype=np.float32).flatten()
        if arr.shape != (512,):
            raise ValueError(f"Expected 512-D embedding, got shape {arr.shape}")

        employee_id = employee_id.strip()
        if not employee_id:
            raise ValueError("Employee ID cannot be empty.")
        profile = {"full_name": full_name}
        for field, value in (("category", category), ("email", email), ("contact_number", contact_number)):
            if value is not None and str(value).strip():
                profile[field] = value
        profile = validate_employee_changes(profile)

        blob = sqlite3.Binary(arr.tobytes())
        now = _now_str()
        with self._write_transaction() as cursor:
            existed = cursor.execute(
                "SELECT 1 FROM employees WHERE employee_id = ?;", (employee_id,)
            ).fetchone() is not None
            cursor.execute(
                """
                INSERT INTO employees (employee_id, full_name, embedding, category, email, contact_number, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(employee_id) DO UPDATE SET
                    full_name = excluded.full_name,
                    embedding = excluded.embedding,
                    category = COALESCE(excluded.category, employees.category),
                    email = COALESCE(excluded.email, employees.email),
                    contact_number = COALESCE(excluded.contact_number, employees.contact_number),
                    updated_at = excluded.updated_at,
                    created_at = CURRENT_TIMESTAMP;
                """,
                (employee_id, profile["full_name"], blob, profile.get("category"),
                 profile.get("email"), profile.get("contact_number"), now),
            )
            self._write_audit(
                cursor, actor,
                "EMPLOYEE_RE_ENROLLED" if existed else "EMPLOYEE_ENROLLED",
                employee_id,
                {k: v for k, v in profile.items()},
            )
        print(f"[DB] Successfully enrolled/updated employee {employee_id} ({profile['full_name']}).")
        return True

    def get_employee(self, employee_id: str) -> Optional[dict]:
        """Fetches employee record metadata without raw embedding bytes."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT employee_id, full_name, category, email, contact_number, created_at, updated_at "
                "FROM employees WHERE employee_id = ?;",
                (employee_id,),
            )
            row = cursor.fetchone()
            if row:
                return dict(row)
        return None

    def list_employees(self) -> List[dict]:
        """Returns list of enrolled employee records (excluding embedding blobs)."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT employee_id, full_name, category, email, contact_number, created_at, updated_at "
                "FROM employees ORDER BY full_name ASC;"
            )
            return [dict(row) for row in cursor.fetchall()]

    def _apply_employee_changes(
        self, cursor: sqlite3.Cursor, employee_id: str, changes: Dict[str, object],
        actor: str, ticket_id: Optional[int] = None,
    ) -> Dict[str, Dict[str, Optional[str]]]:
        """Validates, applies and audits profile changes inside a write transaction."""
        cleaned = validate_employee_changes(changes)
        row = cursor.execute(
            "SELECT employee_id, full_name, category, email, contact_number FROM employees WHERE employee_id = ?;",
            (employee_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Employee {employee_id} is not enrolled.")

        diff = {
            field: {"from": row[field], "to": value}
            for field, value in cleaned.items()
            if row[field] != value
        }
        if not diff:
            return {}

        assignments = ", ".join(f"{field} = ?" for field in diff)
        cursor.execute(
            f"UPDATE employees SET {assignments}, updated_at = ? WHERE employee_id = ?;",
            [diff[f]["to"] for f in diff] + [_now_str(), employee_id],
        )
        details: dict = {"changes": diff}
        if ticket_id is not None:
            details["ticket_id"] = ticket_id
        self._write_audit(cursor, actor, "EMPLOYEE_UPDATED", employee_id, details)
        return diff

    def update_employee(
        self, employee_id: str, changes: Dict[str, object], actor: str = SYSTEM_ACTOR
    ) -> Dict[str, Dict[str, Optional[str]]]:
        """
        Updates an employee's profile details (not the ID or face embedding).

        Returns the applied changes as {field: {"from": old, "to": new}}; an empty
        dict means nothing changed (and nothing is audited).
        Raises KeyError for an unknown employee and ValueError for invalid values.
        """
        with self._write_transaction() as cursor:
            return self._apply_employee_changes(cursor, employee_id.strip(), changes, actor)

    def delete_employee(self, employee_id: str, actor: str = SYSTEM_ACTOR) -> bool:
        """
        Deletes an enrolled employee by ID.

        Pending tickets for the employee are closed as CANCELLED. Attendance logs
        are kept. The deletion is recorded in the audit log.
        """
        employee_id = employee_id.strip()
        with self._write_transaction() as cursor:
            row = cursor.execute(
                "SELECT full_name, category FROM employees WHERE employee_id = ?;", (employee_id,)
            ).fetchone()
            if row is None:
                return False
            cursor.execute("DELETE FROM employees WHERE employee_id = ?;", (employee_id,))
            cursor.execute("DELETE FROM portal_accounts WHERE employee_id = ?;", (employee_id,))
            cursor.execute("DELETE FROM portal_sessions WHERE employee_id = ?;", (employee_id,))
            cursor.execute("DELETE FROM schedule_blocks WHERE owner_type = ? AND owner_id = ?;",
                           (schedule_rules.OWNER_EMPLOYEE, employee_id))
            pending = [r[0] for r in cursor.execute(
                "SELECT id FROM tickets WHERE employee_id = ? AND status = ?;", (employee_id, TICKET_PENDING)
            ).fetchall()]
            if pending:
                cursor.execute(
                    "UPDATE tickets SET status = ?, resolved_at = ?, resolved_by = ?, resolution_note = ? "
                    "WHERE employee_id = ? AND status = ?;",
                    (TICKET_CANCELLED, _now_str(), actor, "Employee was deleted.", employee_id, TICKET_PENDING),
                )
            self._write_audit(cursor, actor, "EMPLOYEE_DELETED", employee_id, {
                "full_name": row["full_name"], "category": row["category"], "cancelled_tickets": pending,
            })
        print(f"[DB] Successfully deleted employee {employee_id}.")
        return True

    def load_enrolled_profiles(self) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
        """
        Loads all enrolled employee embeddings and their corresponding full names.

        Returns:
            Tuple of (embeddings_dict, names_dict) mapping employee_id to vector and name.
        """
        enrolled: Dict[str, np.ndarray] = {}
        names: Dict[str, str] = {}
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT employee_id, full_name, embedding FROM employees;")
            for row in cursor.fetchall():
                emp_id = row["employee_id"]
                full_name = row["full_name"]
                blob = row["embedding"]
                embedding = np.frombuffer(blob, dtype=np.float32).copy()
                if embedding.shape == (512,):
                    enrolled[emp_id] = embedding
                    names[emp_id] = full_name
                else:
                    print(
                        f"[WARN] Skipping {emp_id}: invalid embedding shape {embedding.shape}"
                    )
        return enrolled, names

    # ---------------------------------------------------------------- tickets

    def create_ticket(
        self, employee_id: str, requested_changes: Dict[str, object], reason: str = "",
        submitted_by: str = SYSTEM_ACTOR,
    ) -> int:
        """
        Creates a pending personal-detail change request.

        Only fields that differ from the employee's current details are kept.
        Raises KeyError for an unknown employee and ValueError if nothing would change
        or a value is invalid.
        """
        employee_id = employee_id.strip()
        cleaned = validate_employee_changes(requested_changes)
        with self._write_transaction() as cursor:
            row = cursor.execute(
                "SELECT full_name, category, email, contact_number FROM employees WHERE employee_id = ?;",
                (employee_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Employee {employee_id} is not enrolled.")
            effective = {f: v for f, v in cleaned.items() if row[f] != v}
            if not effective:
                raise ValueError("The request does not change any details.")
            cursor.execute(
                """
                INSERT INTO tickets (employee_id, ticket_type, requested_changes, reason, status, submitted_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (employee_id, TICKET_TYPE_PROFILE_CHANGE, json.dumps(effective, sort_keys=True),
                 (reason or "").strip(), TICKET_PENDING, submitted_by, _now_str()),
            )
            ticket_id = cursor.lastrowid
            self._write_audit(cursor, submitted_by, "TICKET_CREATED", f"ticket #{ticket_id}", {
                "employee_id": employee_id, "requested_changes": effective,
            })
        return ticket_id

    def create_example_tickets(
        self, actor: str = SYSTEM_ACTOR, limit: int = 4, employee_ids: Optional[Iterable[str]] = None,
    ) -> List[int]:
        """
        Files sample change requests (for demos and testing) for up to `limit`
        enrolled employees who have no pending request yet, one kind each:
        email, contact number, name correction, category change. Reasons start
        with "EXAMPLE:". Each is an ordinary pending ticket (audited, approvable).
        Returns the new ticket ids. `employee_ids` limits it to those employees.
        """
        pending = {t["employee_id"] for t in self.list_tickets(status=TICKET_PENDING)}
        allowed = set(employee_ids) if employee_ids is not None else None
        candidates = [e for e in self.list_employees() if e["employee_id"] not in pending
                      and (allowed is None or e["employee_id"] in allowed)][:limit]
        created = []
        for i, emp in enumerate(candidates):
            name = (emp["full_name"] or emp["employee_id"]).strip()
            kind = i % 4
            if kind == 0:
                handle = re.sub(r"[^a-z0-9]+", ".", emp["employee_id"].lower()).strip(".") or "employee"
                changes = {"email": f"{handle}@example.com"}
                reason = "EXAMPLE: Please use my new school email address."
            elif kind == 1:
                changes = {"contact_number": "0917 555 0" + str(100 + i)}
                reason = "EXAMPLE: I changed my mobile number."
            elif kind == 2:
                first, _, rest = name.partition(" ")
                changes = {"full_name": f"{first} A. {rest}".strip() if rest else f"{name} A."}
                reason = "EXAMPLE: Add my middle initial, as written on my Personal Data Sheet."
            else:
                others = [c for c in EMPLOYEE_CATEGORIES if c != emp["category"]]
                changes = {"category": others[0]}
                reason = f"EXAMPLE: I was reassigned and am now {others[0]}."
            try:
                created.append(self.create_ticket(emp["employee_id"], changes, reason=reason, submitted_by=actor))
            except (KeyError, ValueError):
                continue  # already has these details, or was removed meanwhile
        return created

    def get_ticket(self, ticket_id: int) -> Optional[dict]:
        conn = self._get_connection()
        try:
            row = conn.execute("SELECT * FROM tickets WHERE id = ?;", (int(ticket_id),)).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        ticket = dict(row)
        ticket["requested_changes"] = json.loads(ticket["requested_changes"])
        return ticket

    def list_tickets(self, status: Optional[str] = None) -> List[dict]:
        """Returns tickets (optionally filtered by status), newest first, with employee names."""
        query = (
            "SELECT t.*, e.full_name AS employee_name FROM tickets t "
            "LEFT JOIN employees e ON e.employee_id = t.employee_id"
        )
        params: tuple = ()
        if status is not None:
            query += " WHERE t.status = ?"
            params = (status,)
        query += " ORDER BY t.id DESC;"
        conn = self._get_connection()
        try:
            rows = [dict(r) for r in conn.execute(query, params).fetchall()]
        finally:
            conn.close()
        for row in rows:
            row["requested_changes"] = json.loads(row["requested_changes"])
        return rows

    def _resolve_ticket(self, cursor: sqlite3.Cursor, ticket_id: int, status: str, actor: str, note: str) -> sqlite3.Row:
        row = cursor.execute("SELECT * FROM tickets WHERE id = ?;", (int(ticket_id),)).fetchone()
        if row is None:
            raise KeyError(f"Ticket #{ticket_id} does not exist.")
        if row["status"] != TICKET_PENDING:
            raise ValueError(f"Ticket #{ticket_id} is already {row['status'].lower()}.")
        cursor.execute(
            "UPDATE tickets SET status = ?, resolved_at = ?, resolved_by = ?, resolution_note = ? WHERE id = ?;",
            (status, _now_str(), actor, (note or "").strip(), int(ticket_id)),
        )
        return row

    def approve_ticket(self, ticket_id: int, actor: str = SYSTEM_ACTOR, note: str = "") -> Dict[str, dict]:
        """
        Approves a pending ticket and applies its changes to the employee in the
        same transaction. Both the decision and the profile change are audited.
        """
        with self._write_transaction() as cursor:
            row = self._resolve_ticket(cursor, ticket_id, TICKET_APPROVED, actor, note)
            changes = json.loads(row["requested_changes"])
            diff = self._apply_employee_changes(cursor, row["employee_id"], changes, actor, ticket_id=int(ticket_id))
            self._write_audit(cursor, actor, "TICKET_APPROVED", f"ticket #{ticket_id}", {
                "employee_id": row["employee_id"], "applied_changes": diff, "note": (note or "").strip(),
            })
            self._notify(cursor, row["employee_id"], "ok", _ticket_notice(ticket_id, "approved", note))
        return diff

    def reject_ticket(self, ticket_id: int, actor: str = SYSTEM_ACTOR, note: str = "") -> None:
        """Rejects a pending ticket; the employee's details are not changed."""
        with self._write_transaction() as cursor:
            row = self._resolve_ticket(cursor, ticket_id, TICKET_REJECTED, actor, note)
            self._write_audit(cursor, actor, "TICKET_REJECTED", f"ticket #{ticket_id}", {
                "employee_id": row["employee_id"], "note": (note or "").strip(),
            })
            self._notify(cursor, row["employee_id"], "warn", _ticket_notice(ticket_id, "declined", note))

    # ------------------------------------------------------------- schedules

    def list_schedule_rows(self) -> List[dict]:
        """All schedule blocks (templates and employee timetables)."""
        conn = self._get_connection()
        try:
            return [dict(r) for r in conn.execute(
                "SELECT owner_type, owner_id, weekday, start, end, label, valid_from, valid_to "
                "FROM schedule_blocks ORDER BY owner_type, owner_id, weekday, start;"
            ).fetchall()]
        finally:
            conn.close()

    def effective_schedule(self, employee_id: str, on_date) -> Tuple[str, List[dict]]:
        """(source, blocks) for an employee on a date: their own timetable, else their category template."""
        emp = self.get_employee(employee_id)
        category = emp["category"] if emp else None
        return schedule_rules.effective_blocks(self.list_schedule_rows(), employee_id, category, on_date)

    def _replace_blocks(self, cursor, owner_type, owner_id, blocks, valid_from=None, valid_to=None) -> None:
        cursor.execute("DELETE FROM schedule_blocks WHERE owner_type = ? AND owner_id = ?;", (owner_type, owner_id))
        cursor.executemany(
            "INSERT INTO schedule_blocks (owner_type, owner_id, weekday, start, end, label, valid_from, valid_to) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
            [(owner_type, owner_id, b["weekday"], b["start"], b["end"], b["label"], valid_from, valid_to)
             for b in blocks],
        )

    @staticmethod
    def _check_validity(valid_from: Optional[str], valid_to: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
        valid_from = str(valid_from) if valid_from else None
        valid_to = str(valid_to) if valid_to else None
        for value in (valid_from, valid_to):
            if value:
                datetime.strptime(value, "%Y-%m-%d")
        if valid_from and valid_to and valid_to < valid_from:
            raise ValueError("The schedule's end date is before its start date.")
        return valid_from, valid_to

    def save_template(self, category: str, blocks: List[dict], actor: str = SYSTEM_ACTOR) -> None:
        """Replaces a category's schedule template (validated); audited."""
        if category not in EMPLOYEE_CATEGORIES:
            raise ValueError(f"Unknown category: {category}")
        clean = schedule_rules.normalize_blocks(blocks)
        with self._write_transaction() as cursor:
            self._replace_blocks(cursor, schedule_rules.OWNER_TEMPLATE, category, clean)
            self._write_audit(cursor, actor, "SCHEDULE_TEMPLATE_UPDATED", category, {"blocks": len(clean)})

    def save_employee_schedule(
        self, employee_id: str, blocks: List[dict], valid_from: Optional[str] = None,
        valid_to: Optional[str] = None, actor: str = SYSTEM_ACTOR,
    ) -> None:
        """Gives an employee their own weekly timetable (e.g. for one semester); audited."""
        employee_id = employee_id.strip()
        if self.get_employee(employee_id) is None:
            raise KeyError(f"Employee {employee_id} is not enrolled.")
        clean = schedule_rules.normalize_blocks(blocks)
        if not clean:
            raise ValueError("A schedule needs at least one block. To use the category template, remove the custom schedule.")
        valid_from, valid_to = self._check_validity(valid_from, valid_to)
        with self._write_transaction() as cursor:
            self._replace_blocks(cursor, schedule_rules.OWNER_EMPLOYEE, employee_id, clean, valid_from, valid_to)
            self._write_audit(cursor, actor, "SCHEDULE_UPDATED", employee_id, {
                "blocks": len(clean), "valid_from": valid_from, "valid_to": valid_to,
            })

    def clear_employee_schedule(self, employee_id: str, actor: str = SYSTEM_ACTOR) -> bool:
        """Removes an employee's own timetable so their category template applies again."""
        with self._write_transaction() as cursor:
            cursor.execute(
                "DELETE FROM schedule_blocks WHERE owner_type = ? AND owner_id = ?;",
                (schedule_rules.OWNER_EMPLOYEE, employee_id.strip()),
            )
            removed = cursor.rowcount > 0
            if removed:
                self._write_audit(cursor, actor, "SCHEDULE_REMOVED", employee_id.strip(), {})
        return removed

    def import_schedules_csv(self, csv_text: str, actor: str = SYSTEM_ACTOR) -> Tuple[int, List[str]]:
        """
        Imports employee timetables from CSV with columns:
        employee_id, day, start, end, label, valid_from, valid_to (label and dates optional).

        Each employee in the file gets their timetable replaced by their rows.
        Returns (employees imported, error messages). Employees with any error are skipped.
        """
        import csv
        import io

        reader = csv.DictReader(io.StringIO(csv_text.lstrip("﻿")))
        required = {"employee_id", "day", "start", "end"}
        if not reader.fieldnames or not required <= {f.strip() for f in reader.fieldnames}:
            return 0, [f"The CSV needs the columns: {', '.join(sorted(required))} (plus optional label, valid_from, valid_to)."]

        grouped: Dict[str, List[dict]] = {}
        for row in reader:
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            if not any(row.values()):
                continue
            grouped.setdefault(row["employee_id"], []).append(row)

        imported, errors = 0, []
        for emp_id, rows in grouped.items():
            try:
                dates = {(r.get("valid_from") or None, r.get("valid_to") or None) for r in rows}
                if len(dates) > 1:
                    raise ValueError("all rows for one employee must share the same valid_from/valid_to.")
                valid_from, valid_to = dates.pop()
                self.save_employee_schedule(emp_id, rows, valid_from, valid_to, actor=actor)
                imported += 1
            except (KeyError, ValueError) as e:
                errors.append(f"{emp_id}: {e}")
        return imported, errors

    # ---------------------------------------------------------------- alerts

    def find_security_alerts(
        self,
        threshold: int = ALERT_THRESHOLD,
        window_minutes: float = ALERT_WINDOW_MINUTES,
        lookback_days: int = ALERT_LOOKBACK_DAYS,
    ) -> List[dict]:
        """
        Finds bursts of blocked attempts that may indicate a spoofing attempt.

        A burst is a run of blocked attempts for the same employee ID (or UNKNOWN)
        where each attempt is at most `window_minutes` after the previous one. A
        burst with at least `threshold` attempts is an alert. Each alert has a
        stable key (person + first attempt time). An acknowledged alert re-opens
        if more attempts join the burst afterwards. Newest alerts first.
        """
        since = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        try:
            rows = conn.execute(
                """
                SELECT l.employee_id, l.last_event_at, e.full_name
                FROM logs l LEFT JOIN employees e ON e.employee_id = l.employee_id
                WHERE l.spoof_status LIKE 'Failed%' AND l.last_event_at >= ?
                ORDER BY l.employee_id, l.last_event_at;
                """,
                (since,),
            ).fetchall()
            acks = {r["alert_key"]: dict(r) for r in conn.execute("SELECT * FROM alert_acks;").fetchall()}
        finally:
            conn.close()

        window = timedelta(minutes=window_minutes)
        bursts: List[dict] = []
        current: Optional[dict] = None
        for row in rows:
            at = datetime.strptime(row["last_event_at"], "%Y-%m-%d %H:%M:%S")
            if current and current["employee_id"] == row["employee_id"] and at - current["_last"] <= window:
                current["count"] += 1
                current["_last"] = at
                current["last_at"] = row["last_event_at"]
                continue
            current = {
                "employee_id": row["employee_id"],
                "full_name": row["full_name"],
                "first_at": row["last_event_at"],
                "last_at": row["last_event_at"],
                "count": 1,
                "_last": at,
            }
            bursts.append(current)

        alerts = []
        for burst in bursts:
            if burst["count"] < threshold:
                continue
            burst.pop("_last")
            burst["key"] = f"{burst['employee_id']}|{burst['first_at']}"
            ack = acks.get(burst["key"])
            burst["acknowledged"] = bool(ack and ack["acknowledged_count"] >= burst["count"])
            burst["acknowledged_by"] = ack["acknowledged_by"] if ack else None
            alerts.append(burst)
        alerts.sort(key=lambda a: a["last_at"], reverse=True)
        return alerts

    def acknowledge_alert(self, alert_key: str, count: int, actor: str = SYSTEM_ACTOR, note: str = "") -> None:
        """Marks an alert (up to `count` attempts) as reviewed; recorded in the audit log."""
        employee_id, _, first_at = alert_key.partition("|")
        with self._write_transaction() as cursor:
            cursor.execute(
                """
                INSERT INTO alert_acks (alert_key, acknowledged_count, acknowledged_at, acknowledged_by, note)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(alert_key) DO UPDATE SET
                    acknowledged_count = excluded.acknowledged_count,
                    acknowledged_at = excluded.acknowledged_at,
                    acknowledged_by = excluded.acknowledged_by,
                    note = excluded.note;
                """,
                (alert_key, int(count), _now_str(), actor, (note or "").strip()),
            )
            self._write_audit(cursor, actor, "ALERT_ACKNOWLEDGED", employee_id, {
                "blocked_attempts": int(count), "first_attempt": first_at, "note": (note or "").strip(),
            })

    # ------------------------------------------------------------- attendance

    def log_attendance(
        self,
        employee_id: Optional[str],
        spoof_detected: bool,
        liveness_score: float = 0.0,
        similarity_score: float = 0.0,
    ) -> str:
        """
        Records an attendance attempt or spoof alert into the logs table.

        Behavior:
          - If spoof_detected is True: logs a blocked spoof attempt and returns "SPOOF_BLOCKED".
          - If verified employee:
              * If there is an open record for today (time_in present, time_out == '--'),
                updates time_out and returns "TIME_OUT".
              * Otherwise, creates a new record with time_in and returns "TIME_IN".

        Every insert or update also sets last_event_at, so the row with the most
        recent activity is listed first.

        Returns:
            "TIME_IN" | "TIME_OUT" | "SPOOF_BLOCKED"
        """
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%I:%M:%S %p")
        event_at = now.strftime("%Y-%m-%d %H:%M:%S")

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Case 1: Spoof attempt detected
            if spoof_detected or employee_id is None:
                emp = employee_id or "UNKNOWN"
                status = f"Failed (Spoof Detected, Score: {liveness_score:.2f})"
                cursor.execute(
                    """
                    INSERT INTO logs (employee_id, date, time_in, time_out, spoof_status, liveness_score, similarity_score, last_event_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (emp, date_str, "--", "--", status, float(liveness_score), float(similarity_score), event_at),
                )
                print(f"[DB] Logged SPOOF_BLOCKED for {emp} (Score: {liveness_score:.2f})")
                return "SPOOF_BLOCKED"

            # Case 2: Verified employee — find today's latest open session.
            # Blocked audit rows also have time_out = '--' (and time_in = '--'),
            # so only a genuine TIME_IN row may be treated as an open session.
            cursor.execute(
                """
                SELECT id, time_in, time_out FROM logs
                WHERE employee_id = ? AND date = ? AND time_out = '--'
                  AND spoof_status = 'Passed' AND time_in <> '--'
                ORDER BY id DESC LIMIT 1;
                """,
                (employee_id, date_str),
            )
            open_record = cursor.fetchone()

            # Schedule-aware: if the open session belongs to an earlier block that
            # has ended and this scan is near the start of a later block, the
            # person most likely forgot to time out. Start a new session instead;
            # the earlier one stays without a time-out and is flagged in reports.
            if open_record and self._starts_new_scheduled_session(cursor, employee_id, open_record["time_in"], now):
                open_record = None

            if open_record:
                # Close the session with TIME_OUT
                record_id = open_record["id"]
                cursor.execute(
                    """
                    UPDATE logs
                    SET time_out = ?, similarity_score = ?, last_event_at = ?
                    WHERE id = ?;
                    """,
                    (time_str, float(similarity_score), event_at, record_id),
                )
                print(f"[DB] Logged TIME_OUT for {employee_id} at {time_str}")
                return "TIME_OUT"
            else:
                # Open a new session with TIME_IN
                cursor.execute(
                    """
                    INSERT INTO logs (employee_id, date, time_in, time_out, spoof_status, liveness_score, similarity_score, last_event_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (employee_id, date_str, time_str, "--", "Passed", float(liveness_score), float(similarity_score), event_at),
                )
                print(f"[DB] Logged TIME_IN for {employee_id} at {time_str}")
                return "TIME_IN"

    @staticmethod
    def _starts_new_scheduled_session(cursor, employee_id: str, open_time_in: str, now: datetime) -> bool:
        try:
            open_since = datetime.strptime(f"{now:%Y-%m-%d} {open_time_in}", "%Y-%m-%d %I:%M:%S %p")
        except ValueError:
            return False
        category_row = cursor.execute("SELECT category FROM employees WHERE employee_id = ?;", (employee_id,)).fetchone()
        rows = [dict(r) for r in cursor.execute(
            "SELECT owner_type, owner_id, weekday, start, end, label, valid_from, valid_to FROM schedule_blocks;"
        ).fetchall()]
        _, blocks = schedule_rules.effective_blocks(
            rows, employee_id, category_row["category"] if category_row else None, now.date())
        return schedule_rules.should_start_new_session(blocks, open_since, now)

    def reset_database(
        self, clear_employees: bool = True, clear_logs: bool = True, actor: str = SYSTEM_ACTOR
    ) -> None:
        """
        Clears all records from logs and/or employees tables.
        Useful for resetting test data between test runs.

        Clearing employees also clears their tickets. The audit log is never
        cleared; the reset itself is recorded in it.
        """
        conn = self._get_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()
            counts = {}
            if clear_logs:
                counts["logs_removed"] = cursor.execute("SELECT COUNT(*) FROM logs;").fetchone()[0]
                cursor.execute("DELETE FROM logs;")
                cursor.execute("DELETE FROM attendance_corrections;")
                snapshot_files = [r[0] for r in cursor.execute("SELECT file_name FROM snapshots;")]
                counts["snapshots_removed"] = len(snapshot_files)
                cursor.execute("DELETE FROM snapshots;")
                print("[DB] Cleared all attendance logs.")
            if clear_employees:
                counts["employees_removed"] = cursor.execute("SELECT COUNT(*) FROM employees;").fetchone()[0]
                counts["tickets_removed"] = cursor.execute("SELECT COUNT(*) FROM tickets;").fetchone()[0]
                cursor.execute("DELETE FROM employees;")
                cursor.execute("DELETE FROM portal_accounts;")
                cursor.execute("DELETE FROM portal_sessions;")
                cursor.execute("DELETE FROM tickets;")
                cursor.execute("DELETE FROM leave_requests;")
                cursor.execute("DELETE FROM disciplinary_actions;")
                cursor.execute("DELETE FROM attendance_corrections;")
                cursor.execute("DELETE FROM notifications;")
                cursor.execute("DELETE FROM schedule_blocks WHERE owner_type = ?;", (schedule_rules.OWNER_EMPLOYEE,))
                print("[DB] Cleared all enrolled employee profiles.")
            if clear_logs or clear_employees:
                action = "DATABASE_RESET" if (clear_logs and clear_employees) else (
                    "LOGS_CLEARED" if clear_logs else "EMPLOYEES_CLEARED")
                self._write_audit(cursor, actor, action, "", counts)
            conn.commit()
            if clear_logs:  # the pictures go with the blocked attempts they belong to
                folder = Path(self.db_path).parent / "snapshots"
                for name in snapshot_files:
                    (folder / Path(name).name).unlink(missing_ok=True)
            # VACUUM must run outside an active transaction in autocommit mode
            conn.isolation_level = None
            conn.execute("VACUUM;")
        except BaseException:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()
        print("[DB] Database reset complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DCCP Attendance Database Utility")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset entire database (clears both enrolled employees and attendance logs)",
    )
    parser.add_argument(
        "--clear-logs",
        action="store_true",
        help="Clear only attendance logs (preserves enrolled employee profiles)",
    )
    parser.add_argument(
        "--clear-employees",
        action="store_true",
        help="Clear only enrolled employee embeddings",
    )
    parser.add_argument(
        "--verify-audit",
        action="store_true",
        help="Check that the audit log has not been altered",
    )
    args = parser.parse_args()

    db = AttendanceDatabase()

    if args.reset:
        db.reset_database(clear_employees=True, clear_logs=True)
    elif args.clear_logs:
        db.reset_database(clear_employees=False, clear_logs=True)
    elif args.clear_employees:
        db.reset_database(clear_employees=True, clear_logs=False)
    elif args.verify_audit:
        intact, checked, broken = db.verify_audit_chain()
        print(f"[AUDIT] {'Intact' if intact else f'BROKEN at entry #{broken}'} ({checked} entries checked)")
    else:
        enrolled = db.load_enrolled_embeddings()
        print(f"[INFO] Database at: {db.db_path}")
        print(f"[INFO] Total enrolled employee profile(s): {len(enrolled)}")
