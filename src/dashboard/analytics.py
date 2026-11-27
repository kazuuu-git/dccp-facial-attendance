"""
Descriptive attendance analytics computed from the attendance log.

All functions are pure (DataFrame in, DataFrame/dict out) so they can be tested
without Streamlit. Attendance is summarised per person per day using
"first in, last out": the earliest passed time-in and the latest time-out.
Blocked attempts are used only for the security figures.
"""

from datetime import date, datetime, time, timedelta
from typing import Dict, Optional

import pandas as pd

TIME_FORMAT = "%Y-%m-%d %I:%M:%S %p"
DEFAULT_START_TIME = time(8, 0)
DEFAULT_GRACE_MINUTES = 15
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

DAILY_COLUMNS = ["date", "employee_id", "full_name", "category", "first_in", "last_out", "hours"]


def daily_attendance(logs: pd.DataFrame) -> pd.DataFrame:
    """One row per employee per day: first time-in, last time-out and hours (if timed out)."""
    if logs.empty or "spoof_status" not in logs.columns:
        return pd.DataFrame(columns=DAILY_COLUMNS)
    df = logs[logs["spoof_status"] == "Passed"].copy()
    if df.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)

    df["in_dt"] = pd.to_datetime(df["date"] + " " + df["time_in"], format=TIME_FORMAT, errors="coerce")
    time_out = df["time_out"].where(df["time_out"] != "--")
    df["out_dt"] = pd.to_datetime(df["date"] + " " + time_out, format=TIME_FORMAT, errors="coerce")
    df = df.dropna(subset=["in_dt"])
    if df.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)

    daily = (
        df.groupby(["date", "employee_id"], as_index=False)
        .agg(full_name=("full_name", "first"), category=("category", "first"),
             first_in=("in_dt", "min"), last_out=("out_dt", "max"))
    )
    daily["hours"] = (daily["last_out"] - daily["first_in"]).dt.total_seconds() / 3600.0
    daily.loc[daily["hours"] < 0, "hours"] = float("nan")
    daily["date"] = pd.to_datetime(daily["date"]).dt.date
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
