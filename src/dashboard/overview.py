"""
Numbers and lists for the dashboard's Overview page: today at a glance.

today_status() compares today's schedules with today's scans, using the same
rules as Analytics and the Daily Time Record (schedule_compliance for blocks
that have ended; the same early-arrival window and grace period for blocks in
progress). recent_events() turns log rows into a feed of time-ins, time-outs
and blocked attempts.
"""

from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from src.dashboard import analytics
from src.database import schedule_rules
from src.database.days_off import KIND_HOLIDAY, day_off

NOT_IN_YET = "Not in yet"
MISSED = "Missed"
EVENT_IN, EVENT_OUT, EVENT_BLOCKED = "Time-in", "Time-out", "Blocked attempt"
MISSING_COLUMNS = ["Status", "Employee ID", "Name", "Category", "Block", "Scheduled", "Waiting (min)"]


def today_status(sessions: pd.DataFrame, employees: pd.DataFrame, schedule_rows: list, now: Optional[datetime] = None,
                 days_off: Optional[dict] = None,
                 grace_minutes: int = schedule_rules.DEFAULT_GRACE_MINUTES) -> dict:
    """
    expected:  people with a class or work block today (not on leave or a holiday)
    present:   people timed in right now (an open session)
    late:      people late for at least one block today
    missing:   blocks in progress with no time-in (NOT_IN_YET) and ended
               blocks with no time-in (MISSED), as a table
    off:       people on leave today; holiday: today's holiday name or None
    """
    now = now or datetime.now()
    today = now.date()
    grace = timedelta(minutes=grace_minutes)
    early = timedelta(minutes=schedule_rules.EARLY_MINUTES)
    finished = analytics.schedule_compliance(sessions, employees, schedule_rows, today, today, now=now,
                                             grace_minutes=grace_minutes, days_off=days_off)
    todays = sessions[sessions["date"] == today] if not sessions.empty else sessions

    expected, present, late, off = set(), set(), set(), set()
    missing = []
    holiday = None
    for emp in employees.to_dict("records") if not employees.empty else []:
        emp_id = emp["employee_id"]
        reason = day_off(days_off, emp_id, today)
        if reason:
            if reason[0] == KIND_HOLIDAY:
                holiday = reason[1]
            else:
                off.add(emp_id)
            continue
        enrolled_on = pd.to_datetime(emp.get("created_at"), errors="coerce")
        if pd.notna(enrolled_on) and enrolled_on.date() > today:
            continue
        mine = todays[todays["employee_id"] == emp_id] if not todays.empty else todays
        if not mine.empty and (mine["out_dt"].isna() & (mine["in_dt"] <= now)).any():
            present.add(emp_id)
        _, blocks = schedule_rules.effective_blocks(schedule_rows, emp_id, emp.get("category"), today)
        if blocks:
            expected.add(emp_id)
        for block in blocks:
            b_start, b_end = schedule_rules.block_window(block, today)
            if b_start > now or b_end <= now:
                continue  # not started yet, or ended (in `finished` below)
            match = mine[(mine["in_dt"] >= b_start - early) & (mine["in_dt"] < b_end)] if not mine.empty else mine
            if match.empty:
                missing.append(_missing_row(NOT_IN_YET, emp, block, b_start, now))
            elif match["in_dt"].min() > b_start + grace:
                late.add(emp_id)

    if not finished.empty:
        late |= set(finished.loc[finished["result"].str.contains("Late"), "employee_id"])
        by_id = {e["employee_id"]: e for e in employees.to_dict("records")}
        for r in finished[finished["result"] == analytics.RESULT_ABSENT].to_dict("records"):
            start_txt, end_txt = r["scheduled"].split("-")
            block = {"start": start_txt, "end": end_txt, "label": r["block"]}
            b_start, _ = schedule_rules.block_window(block, today)
            missing.append(_missing_row(MISSED, by_id.get(r["employee_id"], r), block, b_start, now))

    table = pd.DataFrame(missing, columns=MISSING_COLUMNS)
    if not table.empty:
        table["_order"] = (table["Status"] != NOT_IN_YET).astype(int)
        table["Waiting (min)"] = table["Waiting (min)"].astype("Int64")
        table = table.sort_values(["_order", "Waiting (min)"], ascending=[True, False],
                                  na_position="last").drop(columns="_order")
    return {"expected": expected, "present": present, "late": late, "off": off, "holiday": holiday,
            "missing": table.reset_index(drop=True)}


def _missing_row(status: str, emp: dict, block: dict, b_start: datetime, now: datetime) -> dict:
    return {"Status": status, "Employee ID": emp.get("employee_id"), "Name": emp.get("full_name"),
            "Category": emp.get("category"), "Block": block.get("label") or "Scheduled block",
            "Scheduled": analytics._span12(block["start"], block["end"]),
            # How long HR has been waiting for a time-in (blank for a block that has ended).
            "Waiting (min)": max(0, int((now - b_start).total_seconds() // 60)) if status == NOT_IN_YET else None}


UPCOMING_COLUMNS = ["Starts", "Name", "Block", "In"]


def upcoming_today(employees: pd.DataFrame, schedule_rows: list, now: Optional[datetime] = None,
                   days_off: Optional[dict] = None) -> pd.DataFrame:
    """Classes and shifts that start later today (soonest first), for people not on leave or a holiday."""
    now = now or datetime.now()
    today = now.date()
    rows = []
    for emp in employees.to_dict("records") if not employees.empty else []:
        if day_off(days_off, emp["employee_id"], today):
            continue
        _, blocks = schedule_rules.effective_blocks(schedule_rows, emp["employee_id"], emp.get("category"), today)
        for block in blocks:
            b_start, _ = schedule_rules.block_window(block, today)
            if b_start <= now:
                continue
            minutes = int((b_start - now).total_seconds() // 60)
            rows.append((b_start, {"Starts": schedule_rules.format_12h(block["start"]),
                                   "Name": emp.get("full_name") or emp["employee_id"],
                                   "Block": block.get("label") or "Scheduled block",
                                   "In": f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"}))
    rows.sort(key=lambda r: (r[0], r[1]["Name"]))
    return pd.DataFrame([r[1] for r in rows], columns=UPCOMING_COLUMNS)


def recent_events(logs: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """The latest `n` time-ins, time-outs and blocked attempts, newest first."""
    columns = ["When", "Event", "Employee ID", "Name"]
    events = []
    for row in logs.itertuples(index=False) if not logs.empty else []:
        status = str(row.spoof_status)
        if status == "Passed":
            for value, kind in ((row.time_in, EVENT_IN), (row.time_out, EVENT_OUT)):
                try:
                    events.append((datetime.strptime(f"{row.date} {value}", "%Y-%m-%d %I:%M:%S %p"), kind,
                                   row.employee_id, row.full_name))
                except ValueError:
                    pass  # "--"
        elif status.startswith("Failed"):
            try:
                at = datetime.strptime(str(row.last_activity)[:19], "%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
            events.append((at, EVENT_BLOCKED, row.employee_id, row.full_name))
    events.sort(key=lambda e: e[0], reverse=True)
    out = pd.DataFrame(events[:n], columns=columns)
    if not out.empty:
        today = datetime.now().date()
        out["When"] = [t.strftime("%I:%M:%S %p") if t.date() == today else t.strftime("%b %d, %I:%M %p")
                       for t in out["When"]]
    return out
