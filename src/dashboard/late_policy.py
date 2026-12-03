"""
Lateness policy: 3 lates in a month -> memo; the next time -> suspension;
after that -> extended suspension.

How lates are counted
- A late day is a day on which the employee arrived after the grace period
  for at least one scheduled block (analytics.schedule_compliance "Late").
  Several late blocks on one day count as one late.
- Only days from the policy's start date (effective_from) count, so turning
  the policy on does not punish lates from before it was announced.
- Lates are counted per calendar month. Reaching the limit (threshold) in one
  month is an offense. Lates already covered by a recorded action (up to its
  through_date) are not counted again, so the next lates in the same month
  start the count toward the next offense.

Which step an offense gets
- The number of memos and suspensions the employee received in the last
  reset_months: none -> memo, one -> suspension, two or more -> extended
  suspension.

Nothing happens automatically. The dashboard lists offenses; HR records the
memo or suspension (or excuses the offense) and can withdraw a recorded
action later with a reason. Each of these notifies the employee in the portal
and is written to the audit log. Suspension days count as days off
(days_off.KIND_SUSPENDED), so they are never "Absent".
"""

import json
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

import pandas as pd

from src.dashboard import analytics, export_utils
from src.database import schedule_rules
from src.database.days_off import DaysOff, day_off
from src.database.db_manager import AttendanceDatabase

MEMO = "MEMO"
SUSPENSION = "SUSPENSION"
EXTENDED_SUSPENSION = "EXTENDED_SUSPENSION"
EXCUSED = "EXCUSED"
STEPS = (MEMO, SUSPENSION, EXTENDED_SUSPENSION, EXCUSED)
COUNTED_STEPS = (MEMO, SUSPENSION, EXTENDED_SUSPENSION)  # excused offenses do not move anyone up a step
STEP_LABELS = {MEMO: "Memo", SUSPENSION: "Suspension", EXTENDED_SUSPENSION: "Extended suspension",
               EXCUSED: "Excused"}
ACTIVE, REVOKED = "ACTIVE", "REVOKED"

DEFAULTS = {"threshold": 3, "suspension_days": 1, "extended_days": 3, "reset_months": 12}
LIMITS = {"threshold": (1, 31), "suspension_days": (1, 30), "extended_days": (1, 60), "reset_months": (1, 60)}
MAX_NOTE_LENGTH = 300
SEARCH_DAYS = 120  # how far ahead suspension days are looked for

_TS = "%Y-%m-%d %H:%M:%S"


# ----------------------------------------------------------------- helpers

def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value).strip()[:10])


def _months_before(day: date, months: int) -> date:
    y, m = divmod(day.year * 12 + day.month - 1 - months, 12)
    m += 1
    last = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)).day
    return date(y, m, min(day.day, last))


def short_date(day: date) -> str:
    return f"{day:%b} {day.day}"


def date_list(days) -> str:
    """'Nov 3', 'Nov 3 and 10' or 'Nov 3, 10 and 17' (month repeated only when it changes)."""
    parts, month = [], None
    for d in days:
        parts.append(short_date(d) if d.month != month else str(d.day))
        month = d.month
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def month_label(day: date) -> str:
    return f"{day:%B %Y}"


def next_step(prior_count: int) -> str:
    return MEMO if prior_count == 0 else SUSPENSION if prior_count == 1 else EXTENDED_SUSPENSION


# ---------------------------------------------------------------- settings

def get_settings(db: AttendanceDatabase, today: Optional[date] = None) -> dict:
    """
    The policy's settings. The first time, the defaults are saved with the
    policy starting on the first day of the current month.
    """
    conn = db._get_connection()
    try:
        stored = {k: v for k, v in conn.execute("SELECT key, value FROM policy_settings;")}
    finally:
        conn.close()
    if "effective_from" not in stored:
        today = today or date.today()
        stored = {**{k: str(v) for k, v in DEFAULTS.items()}, **stored,
                  "effective_from": today.replace(day=1).isoformat()}
        with db._write_transaction() as cursor:
            for key, value in stored.items():
                cursor.execute("INSERT OR IGNORE INTO policy_settings (key, value) VALUES (?, ?);", (key, value))
    out = {k: int(stored.get(k, v)) for k, v in DEFAULTS.items()}
    out["effective_from"] = _as_date(stored["effective_from"])
    return out


def save_settings(db: AttendanceDatabase, values: dict, actor: str) -> dict:
    """Validates and saves new settings; returns what changed ({key: [old, new]})."""
    current = get_settings(db)
    new = dict(current)
    for key, (low, high) in LIMITS.items():
        if key in values:
            try:
                number = int(values[key])
            except (TypeError, ValueError):
                raise ValueError(f"{key.replace('_', ' ').capitalize()} must be a whole number.") from None
            if not low <= number <= high:
                raise ValueError(f"{key.replace('_', ' ').capitalize()} must be between {low} and {high}.")
            new[key] = number
    if "effective_from" in values:
        new["effective_from"] = _as_date(values["effective_from"])
    changes = {k: [str(current[k]), str(new[k])] for k in new if new[k] != current[k]}
    if changes:
        with db._write_transaction() as cursor:
            for key in changes:
                value = new[key].isoformat() if isinstance(new[key], date) else str(new[key])
                cursor.execute("INSERT INTO policy_settings (key, value) VALUES (?, ?) "
                               "ON CONFLICT(key) DO UPDATE SET value = excluded.value;", (key, value))
            db._write_audit(cursor, actor, "LATE_POLICY_SETTINGS", "", changes)
    return changes


# ----------------------------------------------------------------- actions

def list_actions(db: AttendanceDatabase, employee_id: Optional[str] = None,
                 status: Optional[str] = None) -> List[dict]:
    """Recorded actions, newest first, with dates decoded and the employee's name."""
    query = ("SELECT a.*, e.full_name AS employee_name FROM disciplinary_actions a "
             "LEFT JOIN employees e ON e.employee_id = a.employee_id")
    where, params = [], []
    if employee_id:
        where.append("a.employee_id = ?")
        params.append(employee_id)
    if status:
        where.append("a.status = ?")
        params.append(status)
    if where:
        query += " WHERE " + " AND ".join(where)
    conn = db._get_connection()
    try:
        rows = [dict(r) for r in conn.execute(query + " ORDER BY a.id DESC;", tuple(params))]
    finally:
        conn.close()
    for r in rows:
        r["late_dates"] = [_as_date(d) for d in json.loads(r["late_dates"])]
        r["suspension_days"] = [_as_date(d) for d in json.loads(r["suspension_days"])]
        r["through_date"] = _as_date(r["through_date"])
    return rows


def suspension_dates(db: AttendanceDatabase, employee_id: str, start, count: int,
                     schedule_rows: Optional[list] = None) -> List[date]:
    """
    The employee's next `count` working days from `start`: days with a
    scheduled block that are not a holiday, leave or another suspension.
    """
    start = _as_date(start)
    employee = db.get_employee(employee_id)
    if not employee:
        raise ValueError(f"No employee with ID '{employee_id}'.")
    rows = db.list_schedule_rows() if schedule_rows is None else schedule_rows
    last = start + timedelta(days=SEARCH_DAYS)
    days_off = DaysOff(db).days_off_map(start, last)
    out, day = [], start
    while day <= last and len(out) < count:
        _, blocks = schedule_rules.effective_blocks(rows, employee_id, employee.get("category"), day)
        if blocks and not day_off(days_off, employee_id, day):
            out.append(day)
        day += timedelta(days=1)
    return out


def _notice(step: str, late_dates: List[date], days: List[date], note: str) -> str:
    lates = f"you were late {len(late_dates)} times in {month_label(late_dates[-1])} ({date_list(late_dates)})"
    if step == MEMO:
        text = f"Memo from HR: {lates}. Further lates may lead to suspension. Please see HR."
    else:
        kind = "Suspension" if step == SUSPENSION else "Extended suspension"
        n = len(days)
        text = (f"{kind}: {lates}, after an earlier {'memo' if step == SUSPENSION else 'suspension'}. "
                f"You are suspended on {date_list(days)} ({n} working day{'s' if n != 1 else ''}). "
                "Do not report for work on those days. Please see HR.")
    return text + (f" Note from HR: {note}" if note else "")


def record_action(db: AttendanceDatabase, employee_id: str, step: str, late_dates, actor: str, note: str = "",
                  suspension_start=None, settings: Optional[dict] = None) -> int:
    """
    Records HR's decision on an offense: a memo, a suspension (on the
    employee's next working days from `suspension_start`) or excusing it.
    Notifies the employee (except when excused) and writes the audit log.
    """
    if step not in STEPS:
        raise ValueError(f"Unknown step '{step}'.")
    dates = sorted({_as_date(d) for d in late_dates})
    if not dates:
        raise ValueError("No late days given.")
    note = (note or "").strip()
    if len(note) > MAX_NOTE_LENGTH:
        raise ValueError(f"The note is too long (at most {MAX_NOTE_LENGTH} characters).")
    if step == EXCUSED and not note:
        raise ValueError("Write why the lates are excused.")
    if db.get_employee(employee_id) is None:
        raise ValueError(f"No employee with ID '{employee_id}'.")
    covered = [a for a in list_actions(db, employee_id, ACTIVE) if a["through_date"] >= dates[-1]]
    if covered:
        raise ValueError(f"These lates are already covered by action #{covered[0]['id']}.")
    days: List[date] = []
    if step in (SUSPENSION, EXTENDED_SUSPENSION):
        settings = settings or get_settings(db)
        count = settings["suspension_days" if step == SUSPENSION else "extended_days"]
        if suspension_start is None:
            raise ValueError("Pick the first day of the suspension.")
        days = suspension_dates(db, employee_id, suspension_start, count)
        if len(days) < count:
            raise ValueError(f"Found only {len(days)} working day(s) for this employee in the "
                             f"{SEARCH_DAYS} days from {_as_date(suspension_start)}; check their schedule.")

    with db._write_transaction() as cursor:
        cursor.execute(
            "INSERT INTO disciplinary_actions (employee_id, step, lates, late_dates, through_date, suspension_days, "
            "note, created_at, created_by, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
            (employee_id, step, len(dates), json.dumps([d.isoformat() for d in dates]), dates[-1].isoformat(),
             json.dumps([d.isoformat() for d in days]), note, datetime.now().strftime(_TS), actor, ACTIVE),
        )
        action_id = cursor.lastrowid
        if step != EXCUSED:
            db._notify(cursor, employee_id, "warn", _notice(step, dates, days, note))
        db._write_audit(cursor, actor, f"LATE_POLICY_{step}", employee_id, {
            "action_id": action_id, "late_dates": [d.isoformat() for d in dates],
            "suspension_days": [d.isoformat() for d in days], "note": note,
        })
    return action_id


def revoke_action(db: AttendanceDatabase, action_id: int, reason: str, actor: str) -> None:
    """
    Withdraws a recorded action (for example one recorded by mistake). Its
    lates count again and its suspension days are working days again.
    """
    reason = (reason or "").strip()
    if not reason:
        raise ValueError("Give a reason for withdrawing it.")
    if len(reason) > MAX_NOTE_LENGTH:
        raise ValueError(f"The reason is too long (at most {MAX_NOTE_LENGTH} characters).")
    with db._write_transaction() as cursor:
        row = cursor.execute("SELECT employee_id, step, status, created_at FROM disciplinary_actions WHERE id = ?;",
                             (int(action_id),)).fetchone()
        if row is None:
            raise ValueError(f"No action #{action_id}.")
        employee_id, step, status, created_at = row[0], row[1], row[2], row[3]
        if status != ACTIVE:
            raise ValueError(f"Action #{action_id} was already withdrawn.")
        cursor.execute("UPDATE disciplinary_actions SET status = ?, revoked_at = ?, revoked_by = ?, revoke_reason = ? "
                       "WHERE id = ?;", (REVOKED, datetime.now().strftime(_TS), actor, reason, int(action_id)))
        if step != EXCUSED:
            db._notify(cursor, employee_id, "ok",
                       f"HR withdrew the {STEP_LABELS[step].lower()} of {short_date(_as_date(created_at))}. "
                       f"Reason: {reason}")
        db._write_audit(cursor, actor, "LATE_POLICY_REVOKED", employee_id,
                        {"action_id": int(action_id), "step": step, "reason": reason})


# ----------------------------------------------------------- the rule itself

def late_days(compliance: pd.DataFrame) -> Dict[str, List[date]]:
    """{employee_id: sorted late days} from schedule_compliance rows."""
    if compliance is None or compliance.empty:
        return {}
    late = compliance[compliance["result"].astype(str).str.contains("Late")]
    return {emp: sorted({_as_date(d) for d in g["date"]}) for emp, g in late.groupby("employee_id")}


def evaluate(lates: Dict[str, List[date]], actions: List[dict], settings: dict, today: date) -> dict:
    """
    pending:  one offense per employee waiting for HR (the oldest one):
              employee_id, step, late_dates, month, prior (memos/suspensions
              in the last reset_months), more (uncounted lates after it)
    watch:    employees with lates this month who have not reached the limit:
              employee_id, lates, late_dates, step (what reaching it would mean)
    """
    threshold = settings["threshold"]
    active = [a for a in actions if a["status"] == ACTIVE]
    pending, watch = [], []
    for emp, days in sorted(lates.items()):
        mine = [a for a in active if a["employee_id"] == emp]
        covered = max((a["through_date"] for a in mine), default=None)
        days = [d for d in days if d >= settings["effective_from"] and d <= today
                and (covered is None or d > covered)]

        def prior_before(day: date) -> int:
            since = _months_before(day, settings["reset_months"])
            return sum(1 for a in mine if a["step"] in COUNTED_STEPS and since < a["through_date"] < day)

        by_month: Dict[tuple, List[date]] = {}
        for d in days:
            by_month.setdefault((d.year, d.month), []).append(d)
        offense = next((m for m in sorted(by_month) if len(by_month[m]) >= threshold), None)
        if offense is not None:
            hit = by_month[offense][:threshold]
            prior = prior_before(hit[0])
            pending.append({"employee_id": emp, "step": next_step(prior), "late_dates": hit,
                            "month": month_label(hit[0]), "prior": prior,
                            "more": sum(1 for d in days if d > hit[-1])})
            continue
        this_month = by_month.get((today.year, today.month), [])
        if this_month:
            watch.append({"employee_id": emp, "lates": len(this_month), "late_dates": this_month,
                          "step": next_step(prior_before(today))})
    watch.sort(key=lambda w: (-w["lates"], w["employee_id"]))
    return {"pending": pending, "watch": watch}


STEP_FOR_EMPLOYEE = {MEMO: "a memo", SUSPENSION: "a suspension", EXTENDED_SUSPENSION: "an extended suspension"}


def employee_status(lates: List[date], actions: List[dict], settings: dict, today: date) -> dict:
    """
    For the employee portal: lates counted this month (not covered by an
    action yet), the limit, what reaching it means, and any offense already
    waiting for HR (pending: {"month", "step"} or None).
    """
    emp = "_"
    mine = [dict(a, employee_id=emp) for a in actions]
    result = evaluate({emp: lates}, mine, settings, today)
    pending = result["pending"][0] if result["pending"] else None
    watch = result["watch"][0] if result["watch"] else None
    since = _months_before(today, settings["reset_months"])
    prior = sum(1 for a in actions if a["status"] == ACTIVE and a["step"] in COUNTED_STEPS
                and since < a["through_date"] <= today)
    return {
        "lates": watch["lates"] if watch else 0,
        "late_dates": watch["late_dates"] if watch else [],
        "threshold": settings["threshold"],
        "step": STEP_FOR_EMPLOYEE[next_step(prior)] if not pending else None,
        "pending": {"month": pending["month"], "step": STEP_FOR_EMPLOYEE[pending["step"]]} if pending else None,
    }


def check(db: AttendanceDatabase, now: Optional[datetime] = None, settings: Optional[dict] = None) -> dict:
    """evaluate() on the database: everyone's lates from the policy's start date to now, with names."""
    now = now or datetime.now()
    today = now.date()
    settings = settings or get_settings(db, today)
    out = {"pending": [], "watch": [], "settings": settings}
    start = settings["effective_from"]
    if start > today:
        return out
    employees = export_utils.fetch_enrolled_employees(db.db_path)
    if employees.empty:
        return out
    sessions = analytics.sessions_from_logs(export_utils.fetch_attendance_logs(db.db_path))
    days_off = DaysOff(db).days_off_map(start, today)
    compliance = analytics.schedule_compliance(sessions, employees, db.list_schedule_rows(), start, today, now=now,
                                               days_off=days_off)
    result = evaluate(late_days(compliance), list_actions(db), settings, today)
    names = dict(zip(employees["employee_id"], employees["full_name"]))
    categories = dict(zip(employees["employee_id"], employees["category"]))
    for item in result["pending"] + result["watch"]:
        item["full_name"] = names.get(item["employee_id"], item["employee_id"])
        item["category"] = categories.get(item["employee_id"], "")
    out.update(result)
    return out
