"""
Test data for demos and team testing: load it, clear it, load it again.

Everything created here uses employee IDs starting with TEST- so it can be
removed without touching real records:
- 6 test employees (3 Faculty Member, 2 Non-Teaching Personnel, 1 IT Administrator)
  with random face embeddings that cannot match a real face;
- an own schedule for every employee, with real-looking subjects, rooms and
  offices (not the SAMPLE category templates): a split MLS timetable with a
  Saturday class, an IT timetable, a general-education load, and office hours
  for the staff and the IT administrator;
- about 30 days of attendance generated from those schedules. Every employee
  has on-time days, late arrivals, early departures, forgotten time-outs,
  part-day and whole-day absences (DAY_PATTERN), and TEST-F03 attends a
  Sunday make-up class (attended without a schedule);
- blocked attempts, including a recent burst that raises a security alert;
- example ticket requests;
- upcoming leave on days those employees work (one approved, one pending);
- employee portal accounts for every TEST- employee, all with the password
  TEST_PORTAL_PASSWORD below (already set, no first-login change needed).

Loading again first clears the previous test data, so the dates move up to today.
The audit log keeps one entry for each load and clear (it is never edited).

Command line:
    python -m src.database.test_data --load
    python -m src.database.test_data --clear
"""

import random
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np

from src.database import schedule_rules
from src.database.db_manager import EMPLOYEE_CATEGORIES, SYSTEM_ACTOR, AttendanceDatabase

TEST_PREFIX = "TEST-"
# Portal password for the TEST- accounts (test data only; never used for real employees).
TEST_PORTAL_PASSWORD = "Portal-Test-2026"
_GLOB = TEST_PREFIX + "*"  # case-sensitive match in SQLite
FACULTY, NON_TEACHING, IT_ADMIN = EMPLOYEE_CATEGORIES
LOG_TIME = "%I:%M:%S %p"

# Split timetable with a Saturday class and back-to-back Friday blocks.
MLS_SCHEDULE = [
    ("Tue", "07:30", "08:30", "MLS 315 (R206)"),
    ("Thu", "07:30", "08:30", "MLS 315 (R206)"),
    ("Sat", "07:30", "08:30", "MLS 315 (R206)"),
    ("Tue", "10:30", "13:30", "MLS 313L (A414A)"),
    ("Mon", "15:30", "16:30", "MLS 313 (A403)"),
    ("Wed", "15:30", "16:30", "MLS 313 (A403)"),
    ("Fri", "15:30", "16:30", "MLS 313 (A403)"),
    ("Fri", "16:30", "19:30", "MLS 315L (A204A)"),
]
IT_SCHEDULE = [
    ("Mon", "09:00", "10:30", "IT 101 (R204)"),
    ("Wed", "09:00", "10:30", "IT 101 (R204)"),
    ("Fri", "09:00", "10:30", "IT 101 (R204)"),
    ("Tue", "13:00", "16:00", "IT 101L (Lab 2)"),
    ("Thu", "13:00", "16:00", "IT 101L (Lab 2)"),
]
# Two blocks every weekday (same times as the faculty template).
GE_SCHEDULE = [
    (day, "07:30", "08:50", "GE 101 Purposive Communication (R105)") for day in ("Mon", "Wed", "Fri")
] + [
    (day, "15:30", "17:00", "GE 104 Mathematics in the Modern World (R107)") for day in ("Mon", "Wed", "Fri")
] + [
    (day, "10:00", "11:30", "GE 102 Readings in Philippine History (R105)") for day in ("Tue", "Thu")
] + [
    (day, "13:00", "14:30", "GE 105 Science, Technology and Society (R110)") for day in ("Tue", "Thu")
]
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri")


def _office_hours(office: str) -> list:
    """8-12 and 1-5, Monday to Friday."""
    return [(day, start, end, f"{office} ({half})") for day in WEEKDAYS
            for start, end, half in (("08:00", "12:00", "AM"), ("13:00", "17:00", "PM"))]


# Outcome of each scheduled day, in a repeating pattern of 10 scheduled days,
# so every result appears at least twice per employee in 30 days.
ON_TIME, LATE, LEFT_EARLY, FORGOT_TIME_OUT, PART_ABSENT, ABSENT_DAY = (
    "on_time", "late", "left_early", "forgot_time_out", "part_absent", "absent")
DAY_PATTERN = [ON_TIME, LATE, ON_TIME, LEFT_EARLY, ON_TIME, FORGOT_TIME_OUT, ON_TIME, PART_ABSENT, ON_TIME,
               ABSENT_DAY]

# Employees whose chance of late arrival is at least this are habitual
# late-comers: also late on some ordinary days. Everyone else is on time on
# ordinary days, so their problem days stand out.
HABITUAL_LATE = 0.30

# employee_id, name, category, own schedule,
# behaviour: chance of late arrival (used for habitual late-comers), plus
# chances of absence, early departure and forgotten time-out (kept for
# reference; those days now come from DAY_PATTERN).
TEST_EMPLOYEES = [
    ("TEST-F01", "Test Faculty One (MLS)", FACULTY, MLS_SCHEDULE, (0.10, 0.05, 0.05, 0.05)),
    ("TEST-F02", "Test Faculty Two (IT)", FACULTY, IT_SCHEDULE, (0.30, 0.08, 0.10, 0.10)),
    ("TEST-F03", "Test Faculty Three", FACULTY, GE_SCHEDULE, (0.05, 0.03, 0.03, 0.03)),
    ("TEST-N01", "Test Staff One", NON_TEACHING, _office_hours("Registrar's Office"), (0.15, 0.05, 0.05, 0.05)),
    ("TEST-N02", "Test Staff Two", NON_TEACHING, _office_hours("Accounting Office"), (0.35, 0.10, 0.15, 0.10)),
    ("TEST-I01", "Test IT Admin One", IT_ADMIN, _office_hours("IT Office"), (0.08, 0.03, 0.05, 0.03)),
]


def _utc(dt: datetime) -> str:
    """Local naive datetime -> UTC text, matching SQLite CURRENT_TIMESTAMP."""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _blocks(rows: List[dict], employee_id: str, category: str, day: date) -> List[dict]:
    return schedule_rules.effective_blocks(rows, employee_id, category, day)[1]


def clear_test_data(db: AttendanceDatabase, actor: str = SYSTEM_ACTOR) -> Dict[str, int]:
    """Removes every TEST- employee and their logs, schedules, requests, actions and alert acknowledgements."""
    with db._write_transaction() as cursor:
        counts = {}
        for key, sql in (
            ("logs_removed", "DELETE FROM logs WHERE employee_id GLOB ?;"),
            ("tickets_removed", "DELETE FROM tickets WHERE employee_id GLOB ?;"),
            ("leave_removed", "DELETE FROM leave_requests WHERE employee_id GLOB ?;"),
            ("corrections_removed", "DELETE FROM attendance_corrections WHERE employee_id GLOB ?;"),
            ("disciplinary_removed", "DELETE FROM disciplinary_actions WHERE employee_id GLOB ?;"),
            ("notifications_removed", "DELETE FROM notifications WHERE employee_id GLOB ?;"),
            ("portal_accounts_removed", "DELETE FROM portal_accounts WHERE employee_id GLOB ?;"),
            ("portal_sessions_removed", "DELETE FROM portal_sessions WHERE employee_id GLOB ?;"),
            ("schedule_blocks_removed",
             f"DELETE FROM schedule_blocks WHERE owner_type = '{schedule_rules.OWNER_EMPLOYEE}' AND owner_id GLOB ?;"),
            ("alert_acks_removed", "DELETE FROM alert_acks WHERE alert_key GLOB ?;"),
            ("employees_removed", "DELETE FROM employees WHERE employee_id GLOB ?;"),
        ):
            counts[key] = cursor.execute(sql, (_GLOB,)).rowcount
        if any(counts.values()):
            db._write_audit(cursor, actor, "TEST_DATA_CLEARED", TEST_PREFIX + "*", counts)
    return counts


def has_test_data(db: AttendanceDatabase) -> bool:
    conn = db._get_connection()
    try:
        return conn.execute("SELECT 1 FROM employees WHERE employee_id GLOB ? LIMIT 1;", (_GLOB,)).fetchone() is not None
    finally:
        conn.close()


def load_test_data(
    db: AttendanceDatabase, actor: str = SYSTEM_ACTOR, days: int = 30,
    now: Optional[datetime] = None, seed: int = 2026,
) -> Dict[str, int]:
    """
    Replaces any previous test data with fresh test data covering the last
    `days` days up to `now`. Only blocks that have started by `now` get scans.
    Returns counts of what was created.
    """
    now = (now or datetime.now()).replace(microsecond=0)
    rng = random.Random(seed)
    emb_rng = np.random.default_rng(seed)
    clear_test_data(db, actor=actor)

    first_day = now.date() - timedelta(days=days - 1)
    enrolled_at = datetime.combine(first_day - timedelta(days=1), datetime.min.time()).replace(hour=8)
    logs = []

    with db._write_transaction() as cursor:
        # 1. Employees (random unit embeddings: similarity to any real face is ~0).
        for i, (emp_id, name, category, _, _) in enumerate(TEST_EMPLOYEES):
            emb = emb_rng.standard_normal(512).astype(np.float32)
            emb /= np.linalg.norm(emb)
            cursor.execute(
                "INSERT INTO employees (employee_id, full_name, embedding, category, email, contact_number, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
                (emp_id, name, emb.tobytes(), category, f"{emp_id.lower()}@example.com",
                 f"0917 555 01{i:02d}", _utc(enrolled_at), enrolled_at.strftime("%Y-%m-%d %H:%M:%S")),
            )

        # 2. Own schedules.
        for emp_id, _, _, schedule, _ in TEST_EMPLOYEES:
            for block in schedule_rules.normalize_blocks(
                    [{"day": d, "start": s, "end": e, "label": l} for d, s, e, l in schedule or []]):
                cursor.execute(
                    "INSERT INTO schedule_blocks (owner_type, owner_id, weekday, start, end, label) "
                    "VALUES (?, ?, ?, ?, ?, ?);",
                    (schedule_rules.OWNER_EMPLOYEE, emp_id, block["weekday"], block["start"], block["end"],
                     block["label"]),
                )
        rows = [dict(r) for r in cursor.execute(
            "SELECT owner_type, owner_id, weekday, start, end, label, valid_from, valid_to FROM schedule_blocks;"
        ).fetchall()]

        # 3. Attendance generated from each schedule. Every employee cycles
        #    through DAY_PATTERN over their scheduled days (offset per person),
        #    so each result appears for everyone; ordinary days are on time,
        #    except habitual late-comers are sometimes late.
        scheduled_days = {e[0]: i * 3 for i, e in enumerate(TEST_EMPLOYEES)}
        day = first_day
        while day <= now.date():
            for emp_id, _, category, _, (p_late, _, _, _) in TEST_EMPLOYEES:
                blocks = _blocks(rows, emp_id, category, day)
                if not blocks:
                    continue
                outcome = DAY_PATTERN[scheduled_days[emp_id] % len(DAY_PATTERN)]
                scheduled_days[emp_id] += 1
                if outcome == ABSENT_DAY or (outcome == PART_ABSENT and len(blocks) == 1):
                    continue
                for n, block in enumerate(blocks):
                    start, end = schedule_rules.block_window(block, day)
                    first, last_block = n == 0, n == len(blocks) - 1
                    if outcome == PART_ABSENT and first:
                        continue
                    late = (outcome == LATE and first) or (outcome == ON_TIME and p_late >= HABITUAL_LATE and rng.random() < p_late)
                    t_in = start + timedelta(minutes=rng.randint(17, 40)) if late \
                        else start - timedelta(minutes=rng.randint(3, 20))
                    if t_in > now:
                        continue  # not arrived yet
                    t_in += timedelta(seconds=rng.randint(0, 59))
                    t_out = None
                    if not (outcome == FORGOT_TIME_OUT and first):
                        if outcome == LEFT_EARLY and last_block:
                            t_out = end - timedelta(minutes=rng.randint(25, 45))
                        else:
                            t_out = end + timedelta(minutes=rng.randint(0, 10))
                        t_out += timedelta(seconds=rng.randint(0, 59))
                        if t_out > now or t_out <= t_in:
                            t_out = None
                    logs.append(_passed(emp_id, day, t_in, t_out, rng))

            # A Sunday make-up class: attended without a schedule.
            if day.weekday() == 6:
                t_in = datetime.combine(day, datetime.min.time()).replace(hour=9, minute=2)
                t_out = t_in + timedelta(hours=2, minutes=5)
                if t_out <= now:
                    logs.append(_passed("TEST-F03", day, t_in, t_out, rng))
            # A few scattered blocked attempts.
            if rng.random() < 0.25:
                who = rng.choice(TEST_EMPLOYEES)[0]
                at = datetime.combine(day, datetime.min.time()) + timedelta(hours=rng.randint(7, 17),
                                                                            minutes=rng.randint(0, 59))
                if at <= now:
                    logs.append(_blocked(who, at, rng))
            day += timedelta(days=1)

        # A recent burst of blocked attempts (raises a security alert).
        burst_start = now - timedelta(hours=3)
        for minutes in (0, 2, 5, 7):
            logs.append(_blocked("TEST-N02", burst_start + timedelta(minutes=minutes), rng))

        cursor.executemany(
            "INSERT INTO logs (employee_id, date, time_in, time_out, spoof_status, liveness_score, "
            "similarity_score, last_event_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);",
            logs,
        )
        counts = {
            "employees": len(TEST_EMPLOYEES),
            "schedules": sum(1 for e in TEST_EMPLOYEES if e[3]),
            "log_rows": len(logs),
            "days": days,
        }
        db._write_audit(cursor, actor, "TEST_DATA_LOADED", TEST_PREFIX + "*", counts)

    counts["tickets"] = len(db.create_example_tickets(
        actor=actor, employee_ids=[e[0] for e in TEST_EMPLOYEES]))
    counts["portal_accounts"] = _create_portal_accounts(db, actor, now)
    counts["leave"] = _create_leave(db, actor, now.date(), rows)
    return counts


def _work_days(rows: List[dict], employee_id: str, earliest: date, count: int) -> tuple:
    """(first, last) of the first `count` days in a row, on or after `earliest`, that all have work."""
    category = next(e[2] for e in TEST_EMPLOYEES if e[0] == employee_id)
    first = earliest
    while not all(_blocks(rows, employee_id, category, first + timedelta(days=i)) for i in range(count)):
        first += timedelta(days=1)
    return first, first + timedelta(days=count - 1)


def _create_leave(db: AttendanceDatabase, actor: str, today: date, rows: List[dict]) -> int:
    """
    Upcoming leave only, so the generated attendance history (DAY_PATTERN) is
    unchanged, and only on days the employee works: approved leave for
    TEST-N01 and a pending request from TEST-F01 for HR to decide.
    """
    from src.database.days_off import DaysOff

    days_off = DaysOff(db)
    start, end = _work_days(rows, "TEST-N01", today + timedelta(days=3), 2)
    days_off.request_leave("TEST-N01", start, end, "Vacation leave",
                           reason="TEST: Family trip.", submitted_by=actor, approved_by=actor, today=today)
    start, end = _work_days(rows, "TEST-F01", today + timedelta(days=8), 1)
    days_off.request_leave("TEST-F01", start, end, "Sick leave",
                           reason="TEST: Medical check-up.", submitted_by="Employee TEST-F01 (portal)", today=today)
    return 2


def _create_portal_accounts(db: AttendanceDatabase, actor: str, now: datetime) -> int:
    """Active portal accounts for the TEST- employees (password TEST_PORTAL_PASSWORD)."""
    from src.database.portal_accounts import hash_password

    stamp = now.strftime("%Y-%m-%d %H:%M:%S")
    with db._write_transaction() as cursor:
        for emp_id, *_ in TEST_EMPLOYEES:
            cursor.execute(
                "INSERT OR REPLACE INTO portal_accounts (employee_id, password_hash, must_change, temp_expires_at, "
                "failed_attempts, locked_until, disabled, created_at, updated_at, password_changed_at) "
                "VALUES (?, ?, 0, NULL, 0, NULL, 0, ?, ?, ?);",
                (emp_id, hash_password(TEST_PORTAL_PASSWORD), stamp, stamp, stamp),
            )
        db._write_audit(cursor, actor, "PORTAL_ACCOUNT_CREATED", TEST_PREFIX + "*",
                        {"test_accounts": len(TEST_EMPLOYEES)})
    return len(TEST_EMPLOYEES)


def _passed(employee_id: str, day: date, t_in: datetime, t_out: Optional[datetime], rng: random.Random) -> tuple:
    last = t_out or t_in
    return (employee_id, day.isoformat(), t_in.strftime(LOG_TIME), t_out.strftime(LOG_TIME) if t_out else "--",
            "Passed", round(rng.uniform(0.86, 0.99), 2), round(rng.uniform(0.62, 0.92), 2),
            last.strftime("%Y-%m-%d %H:%M:%S"), _utc(t_in))


def _blocked(employee_id: str, at: datetime, rng: random.Random) -> tuple:
    score = rng.uniform(0.02, 0.35)
    return (employee_id, at.date().isoformat(), "--", "--", f"Failed (Spoof Detected, Score: {score:.2f})",
            round(score, 2), 0.0, at.strftime("%Y-%m-%d %H:%M:%S"), _utc(at))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Load or clear DCCP test data (TEST- employees).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--load", action="store_true", help="Replace test data with fresh test data")
    group.add_argument("--clear", action="store_true", help="Remove all test data")
    args = parser.parse_args()
    database = AttendanceDatabase()
    result = load_test_data(database) if args.load else clear_test_data(database)
    print(("Loaded" if args.load else "Cleared") + f" test data in {database.db_path}: {result}")
