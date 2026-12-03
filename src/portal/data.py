"""
Read-only data for one employee's portal pages.

Every function takes the signed-in employee's ID and only reads that
employee's records. Blocked (failed liveness) scans are never included. The
results reuse the dashboard's calculations (src/dashboard/analytics.py), so
the portal and the HR dashboard always agree.
"""

from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

import pandas as pd

from src.dashboard import analytics
from src.database import corrections, schedule_rules
from src.database.days_off import DaysOff, day_off
from src.database.db_manager import AttendanceDatabase

LOG_COLUMNS = ["employee_id", "full_name", "category", "date", "time_in", "time_out", "spoof_status", "log_id",
               "time_in_manual", "time_out_manual"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def t12(value) -> str:
    """datetime/time -> '7:26 AM'."""
    return f"{value.hour % 12 or 12}:{value.minute:02d} {'AM' if value.hour < 12 else 'PM'}"


def span12(start, end) -> str:
    return f"{schedule_rules.format_12h(start)} – {schedule_rules.format_12h(end)}"


class EmployeeData:
    def __init__(self, db: AttendanceDatabase, employee_id: str, now: Optional[datetime] = None):
        self.db = db
        self.employee_id = employee_id
        self.now = now or datetime.now()
        self.today = self.now.date()
        conn = db._get_connection()
        try:
            row = conn.execute(
                "SELECT employee_id, full_name, COALESCE(category, '') AS category, email, contact_number, "
                "datetime(created_at, 'localtime') AS created_at FROM employees WHERE employee_id = ?;",
                (employee_id,),
            ).fetchone()
            self.employee = dict(row) if row else None
            logs = conn.execute(
                "SELECT l.employee_id, e.full_name, COALESCE(e.category, '') AS category, l.date, l.time_in, "
                "l.time_out, l.spoof_status, l.id AS log_id, l.time_in_manual, l.time_out_manual FROM logs l JOIN employees e ON e.employee_id = l.employee_id "
                "WHERE l.employee_id = ? AND l.spoof_status = 'Passed' ORDER BY l.date, l.id;",
                (employee_id,),
            ).fetchall()
        finally:
            conn.close()
        self.logs = pd.DataFrame([dict(r) for r in logs], columns=LOG_COLUMNS)
        self.sessions = analytics.sessions_from_logs(self.logs)
        self.schedule_rows = db.list_schedule_rows()
        self.employees = pd.DataFrame([self.employee]) if self.employee else pd.DataFrame()

    # ------------------------------------------------------------ helpers
    def days_off(self, start: date, end: date) -> dict:
        """Holidays and this employee's approved leave and suspension days in [start, end]."""
        return {k: v for k, v in DaysOff(self.db).days_off_map(start, end).items()
                if not isinstance(k, tuple) or k[0] == self.employee_id}

    def day_off(self, day: date):
        """("Holiday", name), ("On leave", type) or ("Suspended", ...) for that day, else None."""
        return day_off(self.days_off(day, day), self.employee_id, day)

    def blocks_on(self, day: date) -> List[dict]:
        return schedule_rules.effective_blocks(self.schedule_rows, self.employee_id,
                                               (self.employee or {}).get("category"), day)[1]

    def compliance(self, start: date, end: date) -> pd.DataFrame:
        if self.employees.empty:
            return pd.DataFrame(columns=analytics.COMPLIANCE_COLUMNS)
        return analytics.schedule_compliance(self.sessions, self.employees, self.schedule_rows, start,
                                             min(end, self.today), now=self.now,
                                             days_off=self.days_off(start, end))

    def sessions_on(self, day: date) -> pd.DataFrame:
        if self.sessions.empty:
            return self.sessions
        return self.sessions[self.sessions["date"] == day].sort_values("in_dt")

    # -------------------------------------------------------------- home
    def today_blocks(self) -> List[dict]:
        """Today's classes/work blocks with what the scanner recorded, in time order (none on a day off)."""
        if self.day_off(self.today):
            return []
        blocks = self.blocks_on(self.today)
        todays = self.sessions_on(self.today)
        comp = self.compliance(self.today, self.today)
        finished = {r["scheduled"]: r for r in comp.to_dict("records")} if not comp.empty else {}
        used, out = set(), []
        early = timedelta(minutes=schedule_rules.EARLY_MINUTES)
        for block in blocks:
            b_start, b_end = schedule_rules.block_window(block, self.today)
            match = None
            for idx, s in todays.iterrows():
                if idx not in used and b_start - early <= s["in_dt"] < b_end:
                    match, _ = s, used.add(idx)
                    break
            key = f"{block['start']}-{block['end']}"
            item = {"label": block.get("label") or "Scheduled block", "when": span12(block["start"], block["end"]),
                    "time_in": t12(match["in_dt"]) if match is not None else None,
                    "time_out": t12(match["out_dt"]) if match is not None and pd.notna(match["out_dt"]) else None}
            if key in finished:
                result = finished[key]
                item["status"] = _status_from_result(result["result"])
                item["note"] = _result_note(result)
            elif b_start > self.now:
                item["status"], item["note"] = "upcoming", f"Starts {t12(b_start)}"
            elif match is not None:
                item["status"], item["note"] = "active", f"Timed in {item['time_in']}"
            else:
                item["status"], item["note"] = "waiting", "Not timed in yet"
            out.append(item)
        return out

    def next_block(self) -> Optional[dict]:
        for item in self.today_blocks():
            if item["status"] == "upcoming":
                return item
        return None

    def month_counts(self) -> Dict[str, int]:
        days = self.month_days(self.today.year, self.today.month)
        counts = analytics.dtr_status_counts(days)
        return {
            "on_time": counts.get(analytics.DAY_ON_TIME, 0),
            "late": counts.get(analytics.DAY_ISSUE, 0),
            "absent": counts.get(analytics.DAY_ABSENT, 0) + counts.get(analytics.DAY_PART_ABSENT, 0),
            "no_out": counts.get(analytics.DAY_NO_TIME_OUT, 0),
        }

    def late_policy(self) -> Optional[dict]:
        """This month's lates against the lateness policy (late_policy.employee_status), or None before it starts."""
        from src.dashboard import late_policy as lp
        settings = lp.get_settings(self.db, self.today)
        start = max(settings["effective_from"], self.today - timedelta(days=366))
        if start > self.today or self.employees.empty:
            return None
        lates = lp.late_days(self.compliance(start, self.today)).get(self.employee_id, [])
        status = lp.employee_status(lates, lp.list_actions(self.db, self.employee_id), settings, self.today)
        status["late_text"] = lp.date_list(status["late_dates"]) if status["late_dates"] else ""
        return status

    def notifications(self) -> List[dict]:
        """Unread messages about HR's decisions on this employee's requests, newest first."""
        return self.db.list_notifications(self.employee_id)

    def reminders(self) -> List[dict]:
        """Things that need the employee's attention (last 7 days), newest first."""
        items = []
        comp = self.compliance(self.today - timedelta(days=7), self.today - timedelta(days=1))
        for r in comp.sort_values("date", ascending=False).to_dict("records") if not comp.empty else []:
            if "Missing time-out" in r["result"]:
                items.append({"kind": "warn", "text": f"No time-out recorded after {r['block'] or 'your block'} "
                              f"on {r['date']:%a, %b %d}. Remember to scan when you leave."})
        for t in self.tickets()[:5]:
            if t["status"] in ("APPROVED", "REJECTED") and t.get("resolved_at", "") >= \
                    (self.now - timedelta(days=14)).strftime("%Y-%m-%d"):
                word = "approved" if t["status"] == "APPROVED" else "not approved"
                items.append({"kind": "ok" if t["status"] == "APPROVED" else "alert",
                              "text": f"Your change request #{t['id']} was {word}."
                              + (f" HR note: {t['resolution_note']}" if t.get("resolution_note") else "")})
        return items[:5]

    # -------------------------------------------------------- attendance
    def month_days(self, year: int, month: int) -> pd.DataFrame:
        first = date(year, month, 1)
        last = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
        comp = self.compliance(first, last)
        return analytics.dtr_day_statuses(self.sessions, comp, self.employee or {"employee_id": self.employee_id},
                                          self.schedule_rows, year, month, self.today,
                                          days_off=self.days_off(first, last))

    def day_detail(self, day: date) -> dict:
        if day == self.today:  # includes the block in progress and the ones still to come
            blocks = [{k: b[k] for k in ("label", "when", "status", "note")} for b in self.today_blocks()]
        else:
            comp = self.compliance(day, day)
            blocks = [{"label": r["block"] or "Scheduled block", "when": span12(*r["scheduled"].split("-")),
                       "status": _status_from_result(r["result"]), "note": _result_note(r)}
                      for r in (comp.to_dict("records") if not comp.empty else [])]
        return {
            "off": self.day_off(day),
            "blocks": blocks,
            "scans": [{"in": t12(s["in_dt"]), "out": t12(s["out_dt"]) if pd.notna(s["out_dt"]) else None,
                       "log_id": int(s["log_id"]), "manual": bool(s["manual_in"] or s["manual_out"])}
                      for _, s in self.sessions_on(day).iterrows()],
            "can_fix": self.today - timedelta(days=corrections.EMPLOYEE_MAX_DAYS_BACK) <= day <= self.today,
        }

    def recent_logs(self, days: int = 14) -> List[dict]:
        """Scans grouped by day, newest day first."""
        if self.sessions.empty:
            return []
        recent = self.sessions[self.sessions["date"] >= self.today - timedelta(days=days - 1)]
        out = []
        for day, group in sorted(recent.groupby("date"), key=lambda g: g[0], reverse=True):
            out.append({"date": day, "scans": [
                {"in": t12(s["in_dt"]), "out": t12(s["out_dt"]) if pd.notna(s["out_dt"]) else None,
                 "manual": bool(s["manual_in"] or s["manual_out"])}
                for _, s in group.sort_values("in_dt").iterrows()]})
        return out

    def dtr(self, year: int, month: int) -> pd.DataFrame:
        first = date(year, month, 1)
        last = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
        return analytics.daily_time_record(self.sessions, self.compliance(first, last), self.employee_id,
                                           year, month, days_off=self.days_off(first, last))

    # ---------------------------------------------------------- schedule
    def week(self) -> List[dict]:
        """This week (Monday to Sunday) with each day's blocks."""
        monday = self.today - timedelta(days=self.today.weekday())
        off = self.days_off(monday, monday + timedelta(days=6))
        days = []
        for i in range(7):
            day = monday + timedelta(days=i)
            days.append({"date": day, "is_today": day == self.today, "off": day_off(off, self.employee_id, day),
                         "blocks": [{"label": b.get("label") or "Scheduled block",
                                     "when": span12(b["start"], b["end"])} for b in self.blocks_on(day)]})
        return days

    def schedule_source(self) -> str:
        source, _ = schedule_rules.effective_blocks(self.schedule_rows, self.employee_id,
                                                    (self.employee or {}).get("category"), self.today)
        return {"custom": "Your own schedule", "template": f"{(self.employee or {}).get('category')} schedule",
                "none": "No schedule yet"}[source]

    # ----------------------------------------------------------- profile
    def leave(self) -> List[dict]:
        return DaysOff(self.db).list_leave(employee_id=self.employee_id)

    def leave_used(self) -> dict:
        """This year's approved leave: {"year", "total_days", "emergency_times", "emergency_days"}."""
        from src.database.days_off import EMERGENCY_LEAVE
        mine = DaysOff(self.db).leave_used(self.today.year, employee_id=self.employee_id)
        u = mine[0] if mine else {"days": {}, "times": {}, "total_days": 0}
        return {"year": self.today.year, "total_days": u["total_days"],
                "emergency_times": u["times"].get(EMERGENCY_LEAVE, 0),
                "emergency_days": u["days"].get(EMERGENCY_LEAVE, 0)}

    def upcoming_holidays(self, days: int = 60) -> List[dict]:
        return DaysOff(self.db).list_holidays(self.today, self.today + timedelta(days=days))

    def corrections(self, limit: int = 10) -> List[dict]:
        rows = corrections.list_corrections(self.db, employee_id=self.employee_id)[:limit]
        for r in rows:
            r["text"] = f"{corrections.KIND_LABELS[r['kind']]}: {corrections.describe(r)}"
        return rows

    def tickets(self) -> List[dict]:
        return [t for t in self.db.list_tickets() if t["employee_id"] == self.employee_id]


def _status_from_result(result: str) -> str:
    if result == analytics.RESULT_ON_TIME:
        return "ok"
    if result == analytics.RESULT_ABSENT:
        return "absent"
    if "Late" in result or "Undertime" in result:
        return "late"
    return "noout"


def _result_note(r: dict) -> str:
    parts = []
    if r["time_in"]:
        parts.append(f"In {r['time_in'].lstrip('0')}")
    if r["time_out"]:
        parts.append(f"out {r['time_out'].lstrip('0')}")
    if r["minutes_late"]:
        parts.append(f"{r['minutes_late']:.0f} min late")
    if r["minutes_undertime"]:
        parts.append(f"left {r['minutes_undertime']:.0f} min early")
    if "Missing time-out" in r["result"]:
        parts.append("no time-out")
    return " · ".join(parts) if parts else "Absent"
