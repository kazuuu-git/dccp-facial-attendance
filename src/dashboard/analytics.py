"""
Descriptive attendance analytics computed from the attendance log.

All functions are pure (DataFrame in, DataFrame/dict out) so they can be tested
without Streamlit. Attendance is summarised per person per day (first time-in,
last time-out, hours = sum of in/out sessions) and per scheduled block
(schedule compliance). Blocked attempts are used only for the security figures.
"""

from datetime import date, datetime, time, timedelta
from typing import Dict, Optional

import pandas as pd

from src.database import schedule_rules
from src.database.days_off import KIND_HOLIDAY, KIND_LEAVE, KIND_SUSPENDED, day_off

TIME_FORMAT = "%Y-%m-%d %I:%M:%S %p"
DEFAULT_START_TIME = time(8, 0)
DEFAULT_GRACE_MINUTES = 15
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

DAILY_COLUMNS = ["date", "employee_id", "full_name", "category", "first_in", "last_out", "hours"]


SESSION_COLUMNS = ["date", "employee_id", "full_name", "category", "in_dt", "out_dt", "hours",
                   "manual_in", "manual_out", "log_id"]
MANUAL_MARK = "*"  # after a DTR time HR entered by hand (attendance correction)


def sessions_from_logs(logs: pd.DataFrame) -> pd.DataFrame:
    """One row per passed in/out session (a time-in with its time-out, if any)."""
    if logs.empty or "spoof_status" not in logs.columns:
        return pd.DataFrame(columns=SESSION_COLUMNS)
    df = logs[logs["spoof_status"] == "Passed"].copy()
    if df.empty:
        return pd.DataFrame(columns=SESSION_COLUMNS)
    df["in_dt"] = pd.to_datetime(df["date"] + " " + df["time_in"], format=TIME_FORMAT, errors="coerce")
    time_out = df["time_out"].where(df["time_out"] != "--")
    df["out_dt"] = pd.to_datetime(df["date"] + " " + time_out, format=TIME_FORMAT, errors="coerce")
    df = df.dropna(subset=["in_dt"])
    if df.empty:
        return pd.DataFrame(columns=SESSION_COLUMNS)
    df["hours"] = (df["out_dt"] - df["in_dt"]).dt.total_seconds() / 3600.0
    df.loc[df["hours"] < 0, "hours"] = float("nan")
    df["date"] = pd.to_datetime(df["date"]).dt.date
    for flag, column in (("manual_in", "time_in_manual"), ("manual_out", "time_out_manual")):
        df[flag] = df[column].fillna(0).astype(int).astype(bool) if column in df.columns else False
    if "log_id" not in df.columns:
        df["log_id"] = None
    return df[SESSION_COLUMNS].sort_values(["employee_id", "in_dt"]).reset_index(drop=True)


def daily_attendance(logs: pd.DataFrame) -> pd.DataFrame:
    """
    One row per employee per day: first time-in, last time-out and hours worked.

    Hours are the SUM of completed sessions, so time away between sessions
    (e.g. between a 7:30 class and a 3:30 class) is not counted.
    """
    sessions = sessions_from_logs(logs)
    if sessions.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)
    daily = (
        sessions.groupby(["date", "employee_id"], as_index=False)
        .agg(full_name=("full_name", "first"), category=("category", "first"),
             first_in=("in_dt", "min"), last_out=("out_dt", "max"),
             hours=("hours", lambda h: h.sum() if h.notna().any() else float("nan")))
    )
    return daily[DAILY_COLUMNS]


def filter_range(daily: pd.DataFrame, start: date, end: date, category: Optional[str] = None) -> pd.DataFrame:
    out = daily[(daily["date"] >= start) & (daily["date"] <= end)]
    if category:
        out = out[out["category"] == category]
    return out


def add_punctuality(
    daily: pd.DataFrame,
    start_times: Optional[Dict[str, time]] = None,
    grace_minutes: int = DEFAULT_GRACE_MINUTES,
) -> pd.DataFrame:
    """Adds 'late' (bool) and 'minutes_late' using each category's start time plus a grace period."""
    out = daily.copy()
    if out.empty:
        out["late"] = pd.Series(dtype=bool)
        out["minutes_late"] = pd.Series(dtype=float)
        return out
    start_times = start_times or {}

    def deadline(row):
        start = start_times.get(row["category"], DEFAULT_START_TIME)
        return datetime.combine(row["date"], start) + timedelta(minutes=grace_minutes)

    deadlines = out.apply(deadline, axis=1)
    delay = (out["first_in"] - pd.to_datetime(deadlines)).dt.total_seconds() / 60.0
    out["late"] = delay > 0
    out["minutes_late"] = delay.clip(lower=0)
    return out


def summary_kpis(daily_today: pd.DataFrame, enrolled_count: int, blocked_in_range: int) -> dict:
    """Headline numbers for the selected 'today'."""
    present = daily_today["employee_id"].nunique() if not daily_today.empty else 0
    late = int(daily_today["late"].sum()) if "late" in daily_today.columns and not daily_today.empty else 0
    rate = (present / enrolled_count * 100.0) if enrolled_count else None
    return {
        "present": present,
        "enrolled": enrolled_count,
        "attendance_rate": rate,
        "late": late,
        "blocked": blocked_in_range,
    }


def presence_trend(daily: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """People present per day, one column per category (every day in the range, zeros included)."""
    days = pd.date_range(start, end, freq="D").date
    if daily.empty:
        return pd.DataFrame(index=pd.Index(days, name="date"))
    counts = daily.groupby(["date", "category"])["employee_id"].nunique().unstack(fill_value=0)
    return counts.reindex(days, fill_value=0).rename_axis("date")


def punctuality_by_category(daily_p: pd.DataFrame) -> pd.DataFrame:
    """On-time and late day counts per category, plus the late percentage."""
    if daily_p.empty:
        return pd.DataFrame(columns=["On time", "Late", "Late %"])
    grouped = daily_p.groupby("category")["late"].agg(["sum", "count"])
    out = pd.DataFrame({
        "On time": grouped["count"] - grouped["sum"],
        "Late": grouped["sum"],
    })
    out["Late %"] = (out["Late"] / grouped["count"] * 100.0).round(1)
    return out.astype({"On time": int, "Late": int})


def arrival_histogram(daily: pd.DataFrame) -> pd.DataFrame:
    """Number of first arrivals per hour of the day."""
    if daily.empty:
        return pd.DataFrame(columns=["Arrivals"])
    hours = daily["first_in"].dt.hour
    counts = hours.value_counts().sort_index()
    counts.index = [f"{h:02d}:00" for h in counts.index]
    return counts.to_frame("Arrivals")


def arrival_heatmap(daily: pd.DataFrame) -> pd.DataFrame:
    """Arrivals by weekday and hour, in long form for a heatmap."""
    if daily.empty:
        return pd.DataFrame(columns=["weekday", "hour", "arrivals"])
    df = pd.DataFrame({
        "weekday": daily["first_in"].dt.dayofweek.map(lambda d: WEEKDAYS[d]),
        "hour": daily["first_in"].dt.hour.map(lambda h: f"{h:02d}:00"),
    })
    return df.groupby(["weekday", "hour"]).size().reset_index(name="arrivals")


def hours_by_category(daily: pd.DataFrame) -> pd.DataFrame:
    """Average and total hours per category (days with a time-out only)."""
    with_hours = daily.dropna(subset=["hours"])
    if with_hours.empty:
        return pd.DataFrame(columns=["Average hours", "Total hours", "Days"])
    grouped = with_hours.groupby("category")["hours"].agg(["mean", "sum", "count"])
    return pd.DataFrame({
        "Average hours": grouped["mean"].round(2),
        "Total hours": grouped["sum"].round(1),
        "Days": grouped["count"].astype(int),
    })


def blocked_per_day(logs: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Blocked attempts per day across the range (zeros included)."""
    days = pd.date_range(start, end, freq="D").date
    if logs.empty:
        return pd.DataFrame({"Blocked attempts": 0}, index=pd.Index(days, name="date"))
    blocked = logs[logs["spoof_status"].astype(str).str.startswith("Failed")]
    counts = pd.to_datetime(blocked["date"]).dt.date.value_counts()
    return counts.reindex(days, fill_value=0).rename_axis("date").to_frame("Blocked attempts")


def top_blocked(logs: pd.DataFrame, start: date, end: date, n: int = 10) -> pd.DataFrame:
    """People (or UNKNOWN) with the most blocked attempts in the range."""
    if logs.empty:
        return pd.DataFrame(columns=["Employee ID", "Name", "Blocked attempts"])
    dates = pd.to_datetime(logs["date"]).dt.date
    blocked = logs[logs["spoof_status"].astype(str).str.startswith("Failed") & (dates >= start) & (dates <= end)]
    if blocked.empty:
        return pd.DataFrame(columns=["Employee ID", "Name", "Blocked attempts"])
    out = (blocked.groupby(["employee_id", "full_name"]).size().sort_values(ascending=False)
           .head(n).reset_index(name="Blocked attempts"))
    return out.rename(columns={"employee_id": "Employee ID", "full_name": "Name"})


def top_late(daily_p: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Employees with the most late days, with their average minutes late."""
    late = daily_p[daily_p["late"]] if "late" in daily_p.columns else daily_p.iloc[0:0]
    if late.empty:
        return pd.DataFrame(columns=["Employee ID", "Name", "Category", "Late days", "Avg minutes late"])
    grouped = late.groupby(["employee_id", "full_name", "category"])["minutes_late"].agg(["count", "mean"])
    out = grouped.sort_values("count", ascending=False).head(n).reset_index()
    out.columns = ["Employee ID", "Name", "Category", "Late days", "Avg minutes late"]
    out["Avg minutes late"] = out["Avg minutes late"].round(1)
    return out


# ---------------------------------------------------------------- schedules

COMPLIANCE_COLUMNS = [
    "date", "employee_id", "full_name", "category", "block", "scheduled", "time_in", "time_out",
    "minutes_late", "minutes_undertime", "result",
]
RESULT_ON_TIME = "On time"
RESULT_ABSENT = "Absent"


def schedule_compliance(
    sessions: pd.DataFrame,
    employees: pd.DataFrame,
    schedule_rows: list,
    start: date,
    end: date,
    now: Optional[datetime] = None,
    grace_minutes: int = schedule_rules.DEFAULT_GRACE_MINUTES,
    days_off: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Compares each enrolled employee's sessions with their schedule, block by block.

    For every scheduled block that has ended by `now`: the earliest session that
    starts within [block start - EARLY_MINUTES, block end) is matched to it.
    Results combine: "Late" (arrived after start + grace), "Undertime" (left
    before end - grace), "Missing time-out", or "On time"; no session = "Absent".
    Days before an employee was enrolled are skipped, and so are holidays and
    approved leave (`days_off`, from DaysOff.days_off_map): nobody is expected
    then, so those blocks are not counted at all.
    """
    now = now or datetime.now()
    if employees.empty:
        return pd.DataFrame(columns=COMPLIANCE_COLUMNS)
    grace = timedelta(minutes=grace_minutes)
    early = timedelta(minutes=schedule_rules.EARLY_MINUTES)
    by_emp_day = {key: grp for key, grp in sessions.groupby(["employee_id", "date"])} if not sessions.empty else {}

    rows = []
    for emp in employees.to_dict("records"):
        enrolled_on = pd.to_datetime(emp.get("created_at"), errors="coerce")
        first_day = max(start, enrolled_on.date()) if pd.notna(enrolled_on) else start
        category = emp.get("category")
        day = first_day
        while day <= end:
            if day_off(days_off, emp["employee_id"], day):
                day += timedelta(days=1)
                continue
            _, blocks = schedule_rules.effective_blocks(schedule_rows, emp["employee_id"], category, day)
            day_sessions = by_emp_day.get((emp["employee_id"], day))
            used = set()
            for block in blocks:
                b_start, b_end = schedule_rules.block_window(block, day)
                if b_end > now:
                    continue  # block not finished yet
                match = None
                if day_sessions is not None:
                    for idx, s in day_sessions.iterrows():
                        if idx not in used and b_start - early <= s["in_dt"] < b_end:
                            match = (idx, s)
                            break
                row = {
                    "date": day, "employee_id": emp["employee_id"], "full_name": emp.get("full_name"),
                    "category": category, "block": block.get("label") or "",
                    "scheduled": f"{block['start']}-{block['end']}",
                    "time_in": None, "time_out": None, "minutes_late": 0.0, "minutes_undertime": 0.0,
                }
                if match is None:
                    row["result"] = RESULT_ABSENT
                else:
                    used.add(match[0])
                    s = match[1]
                    row["time_in"] = s["in_dt"].strftime("%I:%M %p")
                    flags = []
                    late = (s["in_dt"] - (b_start + grace)).total_seconds() / 60.0
                    if late > 0:
                        row["minutes_late"] = round((s["in_dt"] - b_start).total_seconds() / 60.0, 1)
                        flags.append("Late")
                    if pd.isna(s["out_dt"]):
                        flags.append("Missing time-out")
                    else:
                        row["time_out"] = s["out_dt"].strftime("%I:%M %p")
                        early_leave = ((b_end - grace) - s["out_dt"]).total_seconds() / 60.0
                        if early_leave > 0:
                            row["minutes_undertime"] = round((b_end - s["out_dt"]).total_seconds() / 60.0, 1)
                            flags.append("Undertime")
                    row["result"] = ", ".join(flags) if flags else RESULT_ON_TIME
                rows.append(row)
            day += timedelta(days=1)
    return pd.DataFrame(rows, columns=COMPLIANCE_COLUMNS)


def compliance_summary(compliance: pd.DataFrame) -> pd.DataFrame:
    """Per category: scheduled blocks and how many were on time, late, undertime, absent or missing a time-out."""
    cols = ["Scheduled", "On time", "Late", "Undertime", "Missing time-out", "Absent", "On-time %"]
    if compliance.empty:
        return pd.DataFrame(columns=cols)
    res = compliance["result"]
    summary = pd.DataFrame({
        "category": compliance["category"],
        "Scheduled": 1,
        "On time": (res == RESULT_ON_TIME).astype(int),
        "Late": res.str.contains("Late").astype(int),
        "Undertime": res.str.contains("Undertime").astype(int),
        "Missing time-out": res.str.contains("Missing time-out").astype(int),
        "Absent": (res == RESULT_ABSENT).astype(int),
    }).groupby("category").sum()
    summary["On-time %"] = (summary["On time"] / summary["Scheduled"] * 100.0).round(1)
    return summary[cols]


def daily_time_record(sessions: pd.DataFrame, compliance: pd.DataFrame, employee_id: str,
                      year: int, month: int, days_off: Optional[dict] = None) -> pd.DataFrame:
    """
    Monthly Daily Time Record: for each day of the month,
    AM arrival/departure, PM arrival/departure, and undertime (tardiness plus
    early departure, from the schedule) in hours and minutes. Times HR entered
    by hand (attendance corrections) end with MANUAL_MARK. A holiday or
    leave day with no scans says so in the AM Arrival column, as on a paper DTR.
    """
    first = date(year, month, 1)
    last = (date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1))
    emp_sessions = sessions[sessions["employee_id"] == employee_id] if not sessions.empty else sessions
    emp_comp = compliance[compliance["employee_id"] == employee_id] if not compliance.empty else compliance

    def fmt(ts, manual=False):
        if ts is None or pd.isna(ts):
            return ""
        return ts.strftime("%I:%M") + (MANUAL_MARK if manual else "")

    rows = []
    day = first
    while day <= last:
        todays = emp_sessions[emp_sessions["date"] == day] if not emp_sessions.empty else emp_sessions
        am = todays[todays["in_dt"].dt.hour < 12] if not todays.empty else todays
        pm = todays[todays["in_dt"].dt.hour >= 12] if not todays.empty else todays
        am_s = am.iloc[0] if not am.empty else None
        pm_s = pm.iloc[0] if not pm.empty else None
        minutes = 0.0
        if not emp_comp.empty:
            comp_day = emp_comp[emp_comp["date"] == day]
            minutes = float(comp_day["minutes_late"].sum() + comp_day["minutes_undertime"].sum())
        off = day_off(days_off, employee_id, day)
        rows.append({
            "Day": day.day,
            "Weekday": WEEKDAYS[day.weekday()],
            "AM Arrival": fmt(am_s["in_dt"], am_s["manual_in"]) if am_s is not None else (
                off[1].upper() if off and off[0] == KIND_HOLIDAY and pm_s is None else
                off[0].upper() if off and pm_s is None else ""),
            "AM Departure": fmt(am_s["out_dt"], am_s["manual_out"]) if am_s is not None else "",
            "PM Arrival": fmt(pm_s["in_dt"], pm_s["manual_in"]) if pm_s is not None else "",
            "PM Departure": fmt(pm_s["out_dt"], pm_s["manual_out"]) if pm_s is not None else "",
            "Undertime Hours": int(minutes // 60) if minutes else "",
            "Undertime Minutes": int(round(minutes % 60)) if minutes else "",
        })
        day += timedelta(days=1)
    return pd.DataFrame(rows)


def missing_time_outs(daily: pd.DataFrame, today: date) -> pd.DataFrame:
    """Past days where someone timed in but never timed out (today is excluded)."""
    if daily.empty:
        return pd.DataFrame(columns=["Date", "Employee ID", "Name", "Category", "Time in"])
    missing = daily[daily["last_out"].isna() & (daily["date"] < today)].sort_values("date", ascending=False)
    return pd.DataFrame({
        "Date": missing["date"],
        "Employee ID": missing["employee_id"],
        "Name": missing["full_name"],
        "Category": missing["category"],
        "Time in": missing["first_in"].dt.strftime("%I:%M %p"),
    }).reset_index(drop=True)


# ------------------------------------------------------- period comparisons

def previous_period(start: date, end: date):
    """The equally long period right before [start, end]."""
    length = (end - start).days + 1
    prev_end = start - timedelta(days=1)
    return prev_end - timedelta(days=length - 1), prev_end


def _pct(part, whole):
    return round(part / whole * 100.0, 1) if whole else None


def period_kpis(compliance: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """
    Range-level figures: attendance % (scheduled blocks attended), on-time %
    (of scheduled blocks), average minutes late (late blocks only), undertime
    hours, average hours per completed day and missing time-outs.
    """
    n = len(compliance)
    res = compliance["result"].astype(str) if n else pd.Series(dtype=str)
    late = compliance[res.str.contains("Late")] if n else compliance
    hours = daily["hours"].dropna() if not daily.empty else pd.Series(dtype=float)
    return {
        "scheduled": n,
        "attendance_pct": _pct(int((res != RESULT_ABSENT).sum()), n),
        "on_time_pct": _pct(int((res == RESULT_ON_TIME).sum()), n),
        "avg_minutes_late": round(float(late["minutes_late"].mean()), 1) if not late.empty else None,
        "undertime_hours": round(float(compliance["minutes_undertime"].sum()) / 60.0, 1) if n else None,
        "avg_hours": round(float(hours.mean()), 2) if not hours.empty else None,
        "missing_time_outs": int(res.str.contains("Missing time-out").sum()) if n else 0,
    }


def compliance_trend(compliance: pd.DataFrame) -> pd.DataFrame:
    """Attendance % and on-time % per day (only days that had scheduled blocks)."""
    if compliance.empty:
        return pd.DataFrame(columns=["Attendance %", "On-time %"])
    res = compliance["result"].astype(str)
    df = pd.DataFrame({
        "date": compliance["date"],
        "scheduled": 1,
        "attended": (res != RESULT_ABSENT).astype(int),
        "on_time": (res == RESULT_ON_TIME).astype(int),
    }).groupby("date").sum()
    return pd.DataFrame({
        "Attendance %": (df["attended"] / df["scheduled"] * 100.0).round(1),
        "On-time %": (df["on_time"] / df["scheduled"] * 100.0).round(1),
    }).rename_axis("date")


ISSUE_RESULTS = ["Late", "Undertime", "Missing time-out", "Absent"]


def weekday_pattern(compliance: pd.DataFrame) -> pd.DataFrame:
    """Issues per weekday (long form: weekday, Result, Blocks), to spot e.g. late Mondays."""
    if compliance.empty:
        return pd.DataFrame(columns=["weekday", "Result", "Blocks"])
    res = compliance["result"].astype(str)
    weekday = pd.to_datetime(compliance["date"]).dt.dayofweek.map(lambda d: WEEKDAYS[d])
    rows = []
    for day in WEEKDAYS:
        mask = weekday == day
        if not mask.any():
            continue
        for issue in ISSUE_RESULTS:
            hit = (res[mask] == issue) if issue == RESULT_ABSENT else res[mask].str.contains(issue)
            rows.append({"weekday": day, "Result": issue, "Blocks": int(hit.sum())})
    return pd.DataFrame(rows, columns=["weekday", "Result", "Blocks"])


SCORECARD_COLUMNS = [
    "Employee ID", "Name", "Category", "Scheduled blocks", "Attendance %", "On-time %", "Late",
    "Avg minutes late", "Absent", "Undertime hours", "Missing time-outs", "Days present",
    "Total hours", "Avg hours per day",
]


def employee_scorecard(compliance: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """
    One row per employee for the range, lowest on-time % first so the people
    who need follow-up are at the top. Employees with attendance but no
    schedule still appear (with blank schedule figures).
    """
    parts = []
    if not compliance.empty:
        res = compliance["result"].astype(str)
        is_late = res.str.contains("Late")
        c = compliance.assign(
            scheduled=1,
            attended=(res != RESULT_ABSENT).astype(int),
            on_time=(res == RESULT_ON_TIME).astype(int),
            late=is_late.astype(int),
            absent=(res == RESULT_ABSENT).astype(int),
            missing=res.str.contains("Missing time-out").astype(int),
            late_minutes=compliance["minutes_late"].where(is_late),
        )
        g = c.groupby("employee_id").agg(
            name=("full_name", "first"), category=("category", "first"),
            scheduled=("scheduled", "sum"), attended=("attended", "sum"), on_time=("on_time", "sum"),
            late=("late", "sum"), late_minutes=("late_minutes", "mean"), absent=("absent", "sum"),
            undertime=("minutes_undertime", "sum"), missing=("missing", "sum"),
        )
        parts.append(pd.DataFrame({
            "Name": g["name"], "Category": g["category"],
            "Scheduled blocks": g["scheduled"],
            "Attendance %": (g["attended"] / g["scheduled"] * 100.0).round(1),
            "On-time %": (g["on_time"] / g["scheduled"] * 100.0).round(1),
            "Late": g["late"], "Avg minutes late": g["late_minutes"].round(1),
            "Absent": g["absent"], "Undertime hours": (g["undertime"] / 60.0).round(1),
            "Missing time-outs": g["missing"],
        }))
    if not daily.empty:
        d = daily.groupby("employee_id").agg(
            name=("full_name", "first"), category=("category", "first"),
            days=("date", "nunique"), total=("hours", "sum"), avg=("hours", "mean"),
        )
        parts.append(pd.DataFrame({
            "Name": d["name"], "Category": d["category"], "Days present": d["days"],
            "Total hours": d["total"].round(1), "Avg hours per day": d["avg"].round(2),
        }))
    if not parts:
        return pd.DataFrame(columns=SCORECARD_COLUMNS)
    out = parts[0] if len(parts) == 1 else parts[0].combine_first(parts[1])
    out = out.rename_axis("Employee ID").reset_index()
    for col in SCORECARD_COLUMNS:
        if col not in out.columns:
            out[col] = float("nan")
    out["Days present"] = out["Days present"].fillna(0).astype(int)
    return (out[SCORECARD_COLUMNS]
            .sort_values(["On-time %", "Attendance %", "Employee ID"], na_position="last")
            .reset_index(drop=True))


# ------------------------------------------------------ DTR month calendar

DAY_ON_TIME = "On time"
DAY_ISSUE = "Late / left early"
DAY_NO_TIME_OUT = "No time-out"
DAY_ABSENT = "Absent"
DAY_PART_ABSENT = "Partly absent"
DAY_UNSCHEDULED = "Attended, not scheduled"
DAY_HOLIDAY = KIND_HOLIDAY
DAY_LEAVE = KIND_LEAVE
DAY_SUSPENDED = KIND_SUSPENDED
DAY_SCHEDULED = "Scheduled"      # today/future blocks not finished yet
DAY_NO_SCHEDULE = "No schedule"
DAY_NOT_ENROLLED = "Not enrolled yet"
DAY_STATUS_COLUMNS = ["date", "status", "times", "details"]


def _t12(ts) -> str:
    return f"{ts.hour % 12 or 12}:{ts.minute:02d} {'AM' if ts.hour < 12 else 'PM'}"


def _span12(start, end) -> str:
    return f"{schedule_rules.format_12h(start)} – {schedule_rules.format_12h(end)}"


def dtr_day_statuses(sessions: pd.DataFrame, compliance: pd.DataFrame, employee: dict,
                     schedule_rows: list, year: int, month: int, today: date,
                     days_off: Optional[dict] = None) -> pd.DataFrame:
    """
    One row per day of the month for the DTR calendar: a status from that day's
    scheduled blocks (the same results as schedule_compliance), the day's
    in/out times, and detail lines for hovering. Status order of importance:
    absent (all blocks) > partly absent > late / left early > no time-out > on time.
    Holidays and approved leave (`days_off`) show as such, with any scans.
    """
    first = date(year, month, 1)
    last = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    emp_id = employee["employee_id"]
    emp_sessions = sessions[sessions["employee_id"] == emp_id] if not sessions.empty else sessions
    emp_comp = compliance[compliance["employee_id"] == emp_id] if not compliance.empty else compliance
    enrolled = pd.to_datetime(employee.get("created_at"), errors="coerce")
    enrolled_on = enrolled.date() if pd.notna(enrolled) else None

    rows = []
    day = first
    while day <= last:
        todays = emp_sessions[emp_sessions["date"] == day] if not emp_sessions.empty else emp_sessions
        times = [f"{_t12(s['in_dt'])} – {_t12(s['out_dt']) if pd.notna(s['out_dt']) else 'no out'}"
                 for _, s in todays.sort_values("in_dt").iterrows()] if not todays.empty else []
        comp = emp_comp[emp_comp["date"] == day] if not emp_comp.empty else emp_comp
        _, blocks = schedule_rules.effective_blocks(schedule_rows, emp_id, employee.get("category"), day)
        details = []
        for r in comp.to_dict("records") if not comp.empty else []:
            extra = []
            if r["minutes_late"]:
                extra.append(f"{r['minutes_late']:.0f} min late")
            if r["minutes_undertime"]:
                extra.append(f"left {r['minutes_undertime']:.0f} min early")
            label = f"{r['block']} " if r["block"] else ""
            details.append(f"{label}({_span12(*r['scheduled'].split('-'))}): {r['result']}" + (f", {', '.join(extra)}" if extra else ""))

        off = day_off(days_off, emp_id, day)
        if enrolled_on and day < enrolled_on:
            status = DAY_NOT_ENROLLED
        elif off:
            status = off[0]
            details = [off[1]] + (["Came in anyway"] if times else [])
        elif not comp.empty:
            res = comp["result"].astype(str)
            if (res == RESULT_ABSENT).all():
                status = DAY_ABSENT
            elif (res == RESULT_ABSENT).any():
                status = DAY_PART_ABSENT
            elif res.str.contains("Late|Undertime").any():
                status = DAY_ISSUE
            elif res.str.contains("Missing time-out").any():
                status = DAY_NO_TIME_OUT
            else:
                status = DAY_ON_TIME
            pending = len(blocks) - len(comp)
            if pending > 0:
                details.append(f"{pending} more block(s) later today")
        elif blocks:
            status = DAY_SCHEDULED
            details = [f"{b.get('label') or 'Block'} ({_span12(b['start'], b['end'])})" for b in blocks]
        elif times:
            status = DAY_UNSCHEDULED
        else:
            status = DAY_NO_SCHEDULE
        rows.append({"date": day, "status": status, "times": times, "details": details})
        day += timedelta(days=1)
    return pd.DataFrame(rows, columns=DAY_STATUS_COLUMNS)


def dtr_status_counts(days: pd.DataFrame) -> Dict[str, int]:
    """How many days of the month had each status (only statuses that occur)."""
    if days.empty:
        return {}
    return {k: int(v) for k, v in days["status"].value_counts().items()}
