"""
Holidays and leave: days on which someone is not expected at work.

- A holiday applies to everyone (for example a regular or special
  non-working holiday, or a school event with no classes).
- Leave applies to one employee for a range of whole days. Employees ask for
  it in the portal (PENDING until HR decides); HR can also record leave that
  is already approved.

Only APPROVED leave and holidays excuse a day. On those days scheduled
blocks are not counted at all, so they are never "Absent" and do not lower
anyone's attendance or on-time percentage (analytics.schedule_compliance).

Every change is recorded in the audit log.
"""

import json
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

from src.database.db_manager import SYSTEM_ACTOR, AttendanceDatabase

PENDING, APPROVED, REJECTED, CANCELLED = "PENDING", "APPROVED", "REJECTED", "CANCELLED"
EMERGENCY_LEAVE = "Emergency leave"
LEAVE_TYPES = ("Vacation leave", "Sick leave", EMERGENCY_LEAVE, "Official business", "Other")
MAX_LEAVE_DAYS = 60
MAX_REASON_LENGTH = 300
MAX_HOLIDAY_NAME_LENGTH = 80

# Kinds of day off, as shown on calendars (see analytics.DAY_HOLIDAY / DAY_LEAVE).
KIND_HOLIDAY = "Holiday"
KIND_LEAVE = "On leave"
KIND_SUSPENDED = "Suspended"  # days of a suspension HR recorded under the lateness policy

_TS = "%Y-%m-%d %H:%M:%S"


def _span(start: date, end: date) -> str:
    """'Dec 7', 'Dec 7-8' or 'Dec 30 - Jan 2' (with en dashes)."""
    first = f"{start:%b} {start.day}"
    if end == start:
        return first
    if (end.year, end.month) == (start.year, start.month):
        return f"{first}–{end.day}"
    return f"{first} – {end:%b} {end.day}"


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        raise ValueError(f"'{value}' is not a valid date (use YYYY-MM-DD).") from None


class DaysOff:
    def __init__(self, db: Optional[AttendanceDatabase] = None):
        self.db = db or AttendanceDatabase()

    def _rows(self, query: str, params: tuple = ()) -> List[dict]:
        conn = self.db._get_connection()
        try:
            return [dict(r) for r in conn.execute(query, params).fetchall()]
        finally:
            conn.close()

    # ------------------------------------------------------------ holidays

    def add_holiday(self, day, name: str, actor: str = SYSTEM_ACTOR) -> None:
        """Adds a holiday, or renames the one already on that date."""
        day = _as_date(day)
        name = " ".join((name or "").split())
        if not name:
            raise ValueError("Give the holiday a name.")
        if len(name) > MAX_HOLIDAY_NAME_LENGTH:
            raise ValueError(f"Keep the name under {MAX_HOLIDAY_NAME_LENGTH} characters.")
        with self.db._write_transaction() as cursor:
            old = cursor.execute("SELECT name FROM holidays WHERE day = ?;", (day.isoformat(),)).fetchone()
            cursor.execute(
                "INSERT INTO holidays (day, name, created_at, created_by) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(day) DO UPDATE SET name = excluded.name;",
                (day.isoformat(), name, datetime.now().strftime(_TS), actor),
            )
            self.db._write_audit(cursor, actor, "HOLIDAY_UPDATED" if old else "HOLIDAY_ADDED", day.isoformat(),
                                 {"name": name, **({"old_name": old[0]} if old else {})})

    def remove_holiday(self, day, actor: str = SYSTEM_ACTOR) -> bool:
        day = _as_date(day)
        with self.db._write_transaction() as cursor:
            old = cursor.execute("SELECT name FROM holidays WHERE day = ?;", (day.isoformat(),)).fetchone()
            if old is None:
                return False
            cursor.execute("DELETE FROM holidays WHERE day = ?;", (day.isoformat(),))
            self.db._write_audit(cursor, actor, "HOLIDAY_REMOVED", day.isoformat(), {"name": old[0]})
        return True

    def list_holidays(self, start=None, end=None) -> List[dict]:
        """Holidays (day, name), oldest first, optionally limited to [start, end]."""
        query, params = "SELECT day, name FROM holidays", []
        if start is not None:
            query += " WHERE day >= ?"
            params.append(_as_date(start).isoformat())
        if end is not None:
            query += (" AND" if params else " WHERE") + " day <= ?"
            params.append(_as_date(end).isoformat())
        return self._rows(query + " ORDER BY day;", tuple(params))

    # --------------------------------------------------------------- leave

    def request_leave(self, employee_id: str, start, end, leave_type: str, reason: str = "",
                      submitted_by: str = SYSTEM_ACTOR, approved_by: Optional[str] = None,
                      today: Optional[date] = None) -> int:
        """
        Files a leave request (PENDING). With `approved_by` (HR recording leave
        directly) it is approved at once. Employees cannot ask for leave that
        starts more than 30 days ago; HR can record any past leave.
        """
        employee_id = employee_id.strip()
        start, end = _as_date(start), _as_date(end)
        today = today or date.today()
        reason = " ".join((reason or "").split())
        if end < start:
            raise ValueError("The last day is before the first day.")
        if (end - start).days + 1 > MAX_LEAVE_DAYS:
            raise ValueError(f"One request can cover at most {MAX_LEAVE_DAYS} days.")
        if leave_type not in LEAVE_TYPES:
            raise ValueError("Choose a leave type.")
        if not reason:
            raise ValueError("Please say briefly why.")
        if len(reason) > MAX_REASON_LENGTH:
            raise ValueError(f"Keep the reason under {MAX_REASON_LENGTH} characters.")
        if approved_by is None and start < today - timedelta(days=30):
            raise ValueError("Leave more than 30 days ago has to be recorded by HR.")
        with self.db._write_transaction() as cursor:
            if cursor.execute("SELECT 1 FROM employees WHERE employee_id = ?;", (employee_id,)).fetchone() is None:
                raise KeyError(f"Employee {employee_id} is not enrolled.")
            overlap = cursor.execute(
                "SELECT id FROM leave_requests WHERE employee_id = ? AND status IN (?, ?) "
                "AND start_date <= ? AND end_date >= ? LIMIT 1;",
                (employee_id, PENDING, APPROVED, end.isoformat(), start.isoformat()),
            ).fetchone()
            if overlap:
                raise ValueError(f"These dates overlap leave request #{overlap[0]}.")
            now = datetime.now().strftime(_TS)
            status = APPROVED if approved_by else PENDING
            cursor.execute(
                "INSERT INTO leave_requests (employee_id, start_date, end_date, leave_type, reason, status, "
                "submitted_by, created_at, resolved_at, resolved_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                (employee_id, start.isoformat(), end.isoformat(), leave_type, reason, status, submitted_by, now,
                 now if approved_by else None, approved_by),
            )
            leave_id = cursor.lastrowid
            self.db._write_audit(cursor, approved_by or submitted_by,
                                 "LEAVE_RECORDED" if approved_by else "LEAVE_REQUESTED", f"leave #{leave_id}", {
                                     "employee_id": employee_id, "start": start.isoformat(),
                                     "end": end.isoformat(), "type": leave_type})
            if approved_by:
                self.db._notify(cursor, employee_id, "ok",
                                f"HR recorded your {leave_type.lower()} for {_span(start, end)}.")
        return leave_id

    def _decide(self, leave_id: int, status: str, actor: str, note: str, allowed_from: Tuple[str, ...],
                employee_id: Optional[str] = None) -> None:
        with self.db._write_transaction() as cursor:
            row = cursor.execute("SELECT * FROM leave_requests WHERE id = ?;", (int(leave_id),)).fetchone()
            if row is None or (employee_id is not None and row["employee_id"] != employee_id):
                raise KeyError(f"Leave request #{leave_id} does not exist.")
            if row["status"] not in allowed_from:
                raise ValueError(f"Leave request #{leave_id} is already {row['status'].lower()}.")
            cursor.execute(
                "UPDATE leave_requests SET status = ?, resolved_at = ?, resolved_by = ?, resolution_note = ? "
                "WHERE id = ?;",
                (status, datetime.now().strftime(_TS), actor, " ".join((note or "").split()), int(leave_id)),
            )
            self.db._write_audit(cursor, actor, f"LEAVE_{status}", f"leave #{leave_id}", {
                "employee_id": row["employee_id"], "start": row["start_date"], "end": row["end_date"],
                "was": row["status"], "note": " ".join((note or "").split())})
            if employee_id is None:  # decided by HR (an employee withdrawing their own request is not told)
                verb = {APPROVED: "approved", REJECTED: "declined", CANCELLED: "cancelled"}[status]
                clean = " ".join((note or "").split())
                self.db._notify(
                    cursor, row["employee_id"], "ok" if status == APPROVED else "warn",
                    f"HR {verb} your {row['leave_type'].lower()} for "
                    f"{_span(_as_date(row['start_date']), _as_date(row['end_date']))}."
                    + (f" Note from HR: {clean}" if clean else ""))

    def approve_leave(self, leave_id: int, actor: str = SYSTEM_ACTOR, note: str = "") -> None:
        self._decide(leave_id, APPROVED, actor, note, (PENDING,))

    def reject_leave(self, leave_id: int, actor: str = SYSTEM_ACTOR, note: str = "") -> None:
        self._decide(leave_id, REJECTED, actor, note, (PENDING,))

    def cancel_leave(self, leave_id: int, actor: str = SYSTEM_ACTOR, employee_id: Optional[str] = None,
                     note: str = "") -> None:
        """
        Cancels leave. HR can cancel pending or approved leave (for example
        entered by mistake); an employee (`employee_id` given) only their own
        pending request.
        """
        allowed = (PENDING,) if employee_id is not None else (PENDING, APPROVED)
        self._decide(leave_id, CANCELLED, actor, note, allowed, employee_id=employee_id)

    def list_leave(self, status: Optional[str] = None, employee_id: Optional[str] = None) -> List[dict]:
        """Leave requests with employee names, newest first."""
        query = ("SELECT l.*, e.full_name AS employee_name FROM leave_requests l "
                 "LEFT JOIN employees e ON e.employee_id = l.employee_id")
        where, params = [], []
        if status is not None:
            where.append("l.status = ?")
            params.append(status)
        if employee_id is not None:
            where.append("l.employee_id = ?")
            params.append(employee_id)
        if where:
            query += " WHERE " + " AND ".join(where)
        rows = self._rows(query + " ORDER BY l.id DESC;", tuple(params))
        for r in rows:
            r["days"] = (_as_date(r["end_date"]) - _as_date(r["start_date"])).days + 1
        return rows

    def leave_used(self, year: int, employee_id: Optional[str] = None) -> List[dict]:
        """
        Approved leave per employee in a calendar year (days inside that year):
        employee_id, employee_name, days {leave type: days}, times {leave type:
        requests}, total_days. Sorted by total days, most first.
        """
        first, last = date(year, 1, 1), date(year, 12, 31)
        out: Dict[str, dict] = {}
        for r in self.list_leave(status=APPROVED, employee_id=employee_id):
            start, end = max(first, _as_date(r["start_date"])), min(last, _as_date(r["end_date"]))
            if start > end:
                continue
            row = out.setdefault(r["employee_id"], {"employee_id": r["employee_id"],
                                                    "employee_name": r.get("employee_name") or r["employee_id"],
                                                    "days": {}, "times": {}, "total_days": 0})
            days = (end - start).days + 1
            row["days"][r["leave_type"]] = row["days"].get(r["leave_type"], 0) + days
            row["times"][r["leave_type"]] = row["times"].get(r["leave_type"], 0) + 1
            row["total_days"] += days
        return sorted(out.values(), key=lambda x: (-x["total_days"], x["employee_id"]))

    # ----------------------------------------------------- for the analytics

    def days_off_map(self, start, end) -> Dict[object, Tuple[str, str]]:
        """
        Excused days in [start, end] for analytics:
        {date: ("Holiday", name)} for everyone and
        {(employee_id, date): ("On leave", leave type)} for approved leave and
        {(employee_id, date): ("Suspended", "Suspension")} for suspension days.
        """
        start, end = _as_date(start), _as_date(end)
        out: Dict[object, Tuple[str, str]] = {}
        for h in self.list_holidays(start, end):
            out[_as_date(h["day"])] = (KIND_HOLIDAY, h["name"])
        for r in self._rows(
            "SELECT employee_id, start_date, end_date, leave_type FROM leave_requests "
            "WHERE status = ? AND start_date <= ? AND end_date >= ?;",
            (APPROVED, end.isoformat(), start.isoformat()),
        ):
            day = max(start, _as_date(r["start_date"]))
            last = min(end, _as_date(r["end_date"]))
            while day <= last:
                out[(r["employee_id"], day)] = (KIND_LEAVE, r["leave_type"])
                day += timedelta(days=1)
        # Suspensions (src/dashboard/late_policy.py) win over leave on the same day.
        for r in self._rows("SELECT employee_id, step, suspension_days FROM disciplinary_actions "
                            "WHERE status = 'ACTIVE' AND suspension_days != '[]';"):
            label = "Extended suspension" if r["step"] == "EXTENDED_SUSPENSION" else "Suspension"
            for text in json.loads(r["suspension_days"]):
                day = _as_date(text)
                if start <= day <= end:
                    out[(r["employee_id"], day)] = (KIND_SUSPENDED, label)
        return out


def day_off(days_off: Optional[dict], employee_id: str, day: date) -> Optional[Tuple[str, str]]:
    """("Holiday", name), ("On leave", type) or ("Suspended", ...) if the employee is not expected that day."""
    if not days_off:
        return None
    return days_off.get(day) or days_off.get((employee_id, day))


def _easter(year: int) -> date:
    """Western (Gregorian) Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = (h + l_ - 7 * m + 114) % 31 + 1
    return date(year, month, day)


def ph_regular_holidays(year: int) -> List[Tuple[date, str]]:
    """
    The Philippine regular holidays whose dates follow a fixed rule (RA 9492).
    Eid'l Fitr, Eid'l Adha and special non-working days are proclaimed each
    year, so HR adds those by hand.
    """
    easter = _easter(year)
    aug_last = date(year, 8, 31)
    heroes = aug_last - timedelta(days=aug_last.weekday())  # last Monday of August
    return [
        (date(year, 1, 1), "New Year's Day"),
        (easter - timedelta(days=3), "Maundy Thursday"),
        (easter - timedelta(days=2), "Good Friday"),
        (date(year, 4, 9), "Araw ng Kagitingan"),
        (date(year, 5, 1), "Labor Day"),
        (date(year, 6, 12), "Independence Day"),
        (heroes, "National Heroes Day"),
        (date(year, 11, 30), "Bonifacio Day"),
        (date(year, 12, 25), "Christmas Day"),
        (date(year, 12, 30), "Rizal Day"),
    ]
