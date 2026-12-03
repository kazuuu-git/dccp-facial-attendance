"""
Attendance corrections: fixing the record when a scan was missed or wrong.

Two kinds:
- TIME_OUT:  set the time-out of a session (one with no time-out, for
             example someone forgot to scan when leaving, or a wrong one,
             for example they walked past the scanner minutes after timing in).
- ADD_SESSION: add a time-in (and optionally a time-out) for a day the
             scanner missed (it was off, the camera broke, or the person's
             face could not be scanned after an accident).

Employees ask for a correction in the portal; it waits for HR (PENDING) and
HR approves or declines it. HR can also enter one directly, which is applied
at once. A reason is always required.

Applying a correction changes the logs table the same way the scanner would,
so the DTR, analytics, exports and the lateness policy all use the corrected
times. The changed times are marked (time_in_manual / time_out_manual and
correction_id), so the DTR shows them as entered by hand, and the original
time-out is kept in the correction. Every step is written to the audit log
and every decision notifies the employee.
"""

from datetime import date, datetime, time, timedelta
from typing import List, Optional, Union

from src.database.db_manager import AttendanceDatabase

TIME_OUT, ADD_SESSION = "TIME_OUT", "ADD_SESSION"
KINDS = (TIME_OUT, ADD_SESSION)
KIND_LABELS = {TIME_OUT: "Set time-out", ADD_SESSION: "Add missed scan"}
PENDING, APPROVED, DECLINED, CANCELLED = "PENDING", "APPROVED", "DECLINED", "CANCELLED"

MAX_REASON_LENGTH = 300
EMPLOYEE_MAX_DAYS_BACK = 31  # employees can ask about the last month; HR has no limit

LOG_TIME = "%I:%M:%S %p"   # how the logs table stores times
_TS = "%Y-%m-%d %H:%M:%S"

TimeLike = Union[str, time, None]


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except ValueError:
        raise ValueError(f"'{value}' is not a valid date (use YYYY-MM-DD).") from None


def _as_time(value: TimeLike) -> Optional[time]:
    """A time from a time object, 'HH:MM' (24-hour) or a logs value ('07:05:00 AM'); None if blank."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, datetime):
        return value.time().replace(microsecond=0)
    if isinstance(value, time):
        return value.replace(microsecond=0)
    text = str(value).strip()
    for fmt in ("%H:%M", "%H:%M:%S", LOG_TIME, "%I:%M %p"):
        try:
            return datetime.strptime(text, fmt).time()
        except ValueError:
            continue
    raise ValueError(f"'{value}' is not a valid time (use HH:MM).")


def _log_time(t: time) -> str:
    return t.strftime(LOG_TIME)


def short_time(text: Optional[str]) -> str:
    """'07:05:00 AM' -> '7:05 AM'; '--' or empty -> '—'."""
    if not text or text == "--":
        return "—"
    t = _as_time(text)
    return f"{t.hour % 12 or 12}:{t.minute:02d} {'AM' if t.hour < 12 else 'PM'}"


def describe(c: dict) -> str:
    """One line for lists and notifications: 'Time-out 5:00 PM on Dec 2' / 'In 7:30 AM, out 5:00 PM on Dec 2'."""
    day = _as_date(c["day"])
    when = f"{day:%b} {day.day}"
    if c["kind"] == TIME_OUT:
        return f"time-out {short_time(c['time_out'])} on {when}"
    out = f", out {short_time(c['time_out'])}" if c.get("time_out") else ""
    return f"in {short_time(c['time_in'])}{out} on {when}"


# ------------------------------------------------------------------ reading

def _rows(db: AttendanceDatabase, query: str, params: tuple = ()) -> List[dict]:
    conn = db._get_connection()
    try:
        return [dict(r) for r in conn.execute(query, params).fetchall()]
    finally:
        conn.close()


def list_corrections(db: AttendanceDatabase, status: Optional[str] = None,
                     employee_id: Optional[str] = None) -> List[dict]:
    """Corrections, newest first, with the employee's name."""
    query = ("SELECT c.*, e.full_name AS employee_name FROM attendance_corrections c "
             "LEFT JOIN employees e ON e.employee_id = c.employee_id")
    where, params = [], []
    if status:
        where.append("c.status = ?")
        params.append(status)
    if employee_id:
        where.append("c.employee_id = ?")
        params.append(employee_id)
    if where:
        query += " WHERE " + " AND ".join(where)
    return _rows(db, query + " ORDER BY c.id DESC;", tuple(params))


def sessions_on(db: AttendanceDatabase, employee_id: str, day) -> List[dict]:
    """The employee's passed sessions on a day, earliest first: id, time_in, time_out, manual flags."""
    return _rows(db, "SELECT id, time_in, time_out, time_in_manual, time_out_manual FROM logs "
                     "WHERE employee_id = ? AND date = ? AND spoof_status = 'Passed' AND time_in <> '--' "
                     "ORDER BY id;", (employee_id, _as_date(day).isoformat()))


# --------------------------------------------------------------- the checks

def _span(day: date, row: dict):
    start = datetime.combine(day, _as_time(row["time_in"]))
    end = datetime.combine(day, _as_time(row["time_out"])) if row["time_out"] not in (None, "", "--") else start
    return start, end


def _check(db: AttendanceDatabase, employee_id: str, kind: str, day: date, log_id: Optional[int],
           t_in: Optional[time], t_out: Optional[time], now: datetime) -> Optional[dict]:
    """Raises ValueError if the correction cannot be applied as it stands; returns the session it changes."""
    if kind not in KINDS:
        raise ValueError(f"Unknown kind of correction '{kind}'.")
    if day > now.date():
        raise ValueError("You cannot correct a day that has not happened yet.")
    sessions = sessions_on(db, employee_id, day)
    if kind == TIME_OUT:
        target = next((s for s in sessions if s["id"] == log_id), None)
        if target is None:
            raise ValueError("That scan was not found for this employee on that day.")
        if t_out is None:
            raise ValueError("Give the time-out.")
        start = datetime.combine(day, _as_time(target["time_in"]))
        new_end = datetime.combine(day, t_out)
        if new_end <= start:
            raise ValueError(f"The time-out must be after the time-in ({short_time(target['time_in'])}).")
        later = [s for s in sessions if _span(day, s)[0] > start]
        if later and new_end > _span(day, later[0])[0]:
            raise ValueError(f"The time-out must be before the next time-in ({short_time(later[0]['time_in'])}).")
        if new_end > now:
            raise ValueError("The time-out cannot be in the future.")
        return target
    if t_in is None:
        raise ValueError("Give the time-in.")
    start = datetime.combine(day, t_in)
    end = datetime.combine(day, t_out) if t_out else start
    if t_out and end <= start:
        raise ValueError("The time-out must be after the time-in.")
    if end > now:
        raise ValueError("The times cannot be in the future.")
    for s in sessions:
        s_start, s_end = _span(day, s)
        if start <= s_end and s_start <= end:
            raise ValueError(f"It overlaps a scan already recorded that day (in {short_time(s['time_in'])}"
                             f"{', out ' + short_time(s['time_out']) if s['time_out'] != '--' else ''}).")
    return None


def _apply(cursor, correction_id: int, employee_id: str, kind: str, day: date, log_id: Optional[int],
           t_in: Optional[time], t_out: Optional[time], now: datetime) -> Optional[int]:
    """Changes the logs inside the caller's transaction; returns the log row id."""
    event_at = now.strftime(_TS)
    if kind == TIME_OUT:
        old = cursor.execute("SELECT time_out FROM logs WHERE id = ?;", (log_id,)).fetchone()[0]
        cursor.execute("UPDATE logs SET time_out = ?, time_out_manual = 1, correction_id = ?, last_event_at = ? "
                       "WHERE id = ?;", (_log_time(t_out), correction_id, event_at, log_id))
        cursor.execute("UPDATE attendance_corrections SET old_time_out = ? WHERE id = ?;", (old, correction_id))
        return log_id
    cursor.execute(
        "INSERT INTO logs (employee_id, date, time_in, time_out, spoof_status, liveness_score, similarity_score, "
        "last_event_at, time_in_manual, time_out_manual, correction_id) VALUES (?, ?, ?, ?, 'Passed', 0, 0, ?, 1, ?, ?);",
        (employee_id, day.isoformat(), _log_time(t_in), _log_time(t_out) if t_out else "--", event_at,
         1 if t_out else 0, correction_id),
    )
    new_id = cursor.lastrowid
    cursor.execute("UPDATE attendance_corrections SET log_id = ? WHERE id = ?;", (new_id, correction_id))
    return new_id


# ------------------------------------------------------------------ actions

def request_correction(db: AttendanceDatabase, employee_id: str, kind: str, day, reason: str,
                       requested_by: str, time_in: TimeLike = None, time_out: TimeLike = None,
                       log_id: Optional[int] = None, apply_now: bool = False,
                       now: Optional[datetime] = None) -> int:
    """
    Files a correction. From the portal it waits for HR. With apply_now (HR
    entering it in the dashboard) it is approved and applied at once.
    """
    now = now or datetime.now()
    employee_id = (employee_id or "").strip()
    day = _as_date(day)
    reason = " ".join((reason or "").split())
    if len(reason) < 3:
        raise ValueError("Give a reason (for example: the scanner was off, or I forgot to time out).")
    if len(reason) > MAX_REASON_LENGTH:
        raise ValueError(f"The reason is too long (at most {MAX_REASON_LENGTH} characters).")
    if db.get_employee(employee_id) is None:
        raise ValueError(f"No employee with ID '{employee_id}'.")
    if not apply_now and day < now.date() - timedelta(days=EMPLOYEE_MAX_DAYS_BACK):
        raise ValueError(f"You can only ask about the last {EMPLOYEE_MAX_DAYS_BACK} days. Please talk to HR.")
    log_id = int(log_id) if log_id not in (None, "") else None
    t_in, t_out = _as_time(time_in), _as_time(time_out)
    if kind == TIME_OUT:
        t_in = None
    _check(db, employee_id, kind, day, log_id, t_in, t_out, now)
    if not apply_now and any(
        c["kind"] == kind and c["day"] == day.isoformat() and (kind == ADD_SESSION or c["log_id"] == log_id)
        for c in list_corrections(db, PENDING, employee_id)
    ):
        raise ValueError("You already asked HR about this. Wait for the decision, or cancel that request first.")

    stamp = now.strftime(_TS)
    with db._write_transaction() as cursor:
        cursor.execute(
            "INSERT INTO attendance_corrections (employee_id, kind, day, log_id, time_in, time_out, reason, status, "
            "requested_by, created_at, decided_by, decided_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
            (employee_id, kind, day.isoformat(), log_id, _log_time(t_in) if t_in else None,
             _log_time(t_out) if t_out else None, reason, APPROVED if apply_now else PENDING, requested_by, stamp,
             requested_by if apply_now else None, stamp if apply_now else None),
        )
        cid = cursor.lastrowid
        details = {"correction_id": cid, "kind": kind, "day": day.isoformat(), "log_id": log_id,
                   "time_in": _log_time(t_in) if t_in else None, "time_out": _log_time(t_out) if t_out else None,
                   "reason": reason}
        db._write_audit(cursor, requested_by, "CORRECTION_REQUESTED", employee_id, details)
        if apply_now:
            details["log_id"] = _apply(cursor, cid, employee_id, kind, day, log_id, t_in, t_out, now)
            db._write_audit(cursor, requested_by, "CORRECTION_APPLIED", employee_id, details)
            db._notify(cursor, employee_id, "ok",
                       f"HR corrected your attendance: {describe({'kind': kind, 'day': day, 'time_in': _log_time(t_in) if t_in else None, 'time_out': _log_time(t_out) if t_out else None})}. "
                       f"Reason: {reason}")
    return cid


def _pending(cursor, correction_id: int) -> dict:
    row = cursor.execute("SELECT * FROM attendance_corrections WHERE id = ?;", (int(correction_id),)).fetchone()
    if row is None:
        raise ValueError(f"No correction #{correction_id}.")
    row = dict(row)
    if row["status"] != PENDING:
        raise ValueError(f"Correction #{correction_id} was already {row['status'].lower()}.")
    return row


def approve_correction(db: AttendanceDatabase, correction_id: int, actor: str, note: str = "",
                       now: Optional[datetime] = None) -> None:
    """Applies a pending correction (checked again against the current record) and tells the employee."""
    now = now or datetime.now()
    note = " ".join((note or "").split())[:MAX_REASON_LENGTH]
    conn = db._get_connection()
    try:
        c = _pending(conn.cursor(), correction_id)
    finally:
        conn.close()
    day, t_in, t_out = _as_date(c["day"]), _as_time(c["time_in"]), _as_time(c["time_out"])
    _check(db, c["employee_id"], c["kind"], day, c["log_id"], t_in, t_out, now)
    with db._write_transaction() as cursor:
        _pending(cursor, correction_id)  # still pending inside the transaction
        log_id = _apply(cursor, c["id"], c["employee_id"], c["kind"], day, c["log_id"], t_in, t_out, now)
        cursor.execute("UPDATE attendance_corrections SET status = ?, decided_by = ?, decided_at = ?, "
                       "decision_note = ? WHERE id = ?;", (APPROVED, actor, now.strftime(_TS), note, c["id"]))
        db._write_audit(cursor, actor, "CORRECTION_APPLIED", c["employee_id"],
                        {"correction_id": c["id"], "kind": c["kind"], "day": c["day"], "log_id": log_id,
                         "time_in": c["time_in"], "time_out": c["time_out"], "note": note})
        db._notify(cursor, c["employee_id"], "ok", f"HR approved your correction request #{c['id']} "
                   f"({describe(c)})." + (f" Note: {note}" if note else ""))


def decline_correction(db: AttendanceDatabase, correction_id: int, actor: str, note: str = "",
                       now: Optional[datetime] = None) -> None:
    now = now or datetime.now()
    note = " ".join((note or "").split())[:MAX_REASON_LENGTH]
    with db._write_transaction() as cursor:
        c = _pending(cursor, correction_id)
        cursor.execute("UPDATE attendance_corrections SET status = ?, decided_by = ?, decided_at = ?, "
                       "decision_note = ? WHERE id = ?;", (DECLINED, actor, now.strftime(_TS), note, c["id"]))
        db._write_audit(cursor, actor, "CORRECTION_DECLINED", c["employee_id"],
                        {"correction_id": c["id"], "note": note})
        db._notify(cursor, c["employee_id"], "warn", f"HR declined your correction request #{c['id']} "
                   f"({describe(c)})." + (f" Note: {note}" if note else ""))


def cancel_correction(db: AttendanceDatabase, correction_id: int, employee_id: str, actor: str) -> None:
    """An employee withdraws their own pending request."""
    with db._write_transaction() as cursor:
        c = _pending(cursor, correction_id)
        if c["employee_id"] != employee_id:
            raise ValueError(f"Correction #{correction_id} is not yours.")
        cursor.execute("UPDATE attendance_corrections SET status = ?, decided_by = ?, decided_at = ? WHERE id = ?;",
                       (CANCELLED, actor, datetime.now().strftime(_TS), c["id"]))
        db._write_audit(cursor, actor, "CORRECTION_CANCELLED", employee_id, {"correction_id": c["id"]})
