"""
Month calendar for the Daily Time Record page: one box per day, coloured by
that day's result against the employee's schedule. Rendered as HTML for
st.html; pure function so it can be tested.
"""

import calendar
import html
import re
from datetime import date
from typing import Dict, Optional

import pandas as pd

from src.dashboard import analytics

# status -> (CSS class, legend text)
STATUS_STYLE = {
    analytics.DAY_ON_TIME: ("ok", "On time"),
    analytics.DAY_ISSUE: ("issue", "Late or left early"),
    analytics.DAY_NO_TIME_OUT: ("noout", "Forgot to time out"),
    analytics.DAY_ABSENT: ("absent", "Absent"),
    analytics.DAY_PART_ABSENT: ("absent", "Absent (part of the day)"),
    analytics.DAY_UNSCHEDULED: ("extra", "Attended, not scheduled"),
    analytics.DAY_SCHEDULED: ("pending", "Scheduled (not finished yet)"),
    analytics.DAY_NO_SCHEDULE: ("none", "No classes or work"),
    analytics.DAY_NOT_ENROLLED: ("none", "Not enrolled yet"),
    analytics.DAY_LEAVE: ("leave", "On leave"),
    analytics.DAY_SUSPENDED: ("suspended", "Suspended"),
    analytics.DAY_HOLIDAY: ("holiday", "Holiday"),
}
LEGEND_ORDER = [analytics.DAY_ON_TIME, analytics.DAY_ISSUE, analytics.DAY_NO_TIME_OUT, analytics.DAY_ABSENT,
                analytics.DAY_UNSCHEDULED, analytics.DAY_LEAVE, analytics.DAY_SUSPENDED, analytics.DAY_HOLIDAY,
                analytics.DAY_SCHEDULED, analytics.DAY_NO_SCHEDULE]
WEEK_HEADS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]


def _compact(span: str) -> str:
    """'7:11 AM – 8:31 AM' -> '7:11–8:31' for the small day boxes (full text stays in the hover)."""
    return re.sub(r"\s*–\s*", "–", re.sub(r"\s?[AP]M", "", span))

_CSS = """
<style>
.dccp-mc-wrap { overflow-x: auto; }
.dccp-mc { min-width: 700px; display: grid; grid-template-columns: repeat(7, 1fr); gap: 6px; font-size: 0.875rem;
  line-height: 1.35; font-variant-numeric: tabular-nums; }
.dccp-mc-head { text-align: center; font-weight: 600; font-size: 0.875rem; padding: 4px 0; opacity: .75; }
.dccp-mc-day { min-height: 6.5rem; border-radius: 6px; padding: 0.5rem 0.6rem; box-sizing: border-box;
  border: 1px solid rgba(128,128,128,.3); position: relative; overflow: hidden; }
.dccp-mc-num { font-weight: 700; font-size: 1rem; }
.dccp-mc-status { font-size: 0.8125rem; font-weight: 600; margin-top: 0.2rem; }
.dccp-mc-times { font-size: 0.8125rem; opacity: .85; margin-top: 0.15rem; white-space: nowrap; }
.dccp-mc-blank { border: none; }
.dccp-mc-today { box-shadow: inset 0 0 0 2px #ca9a00; }
.dccp-mc-tag { margin-left: 4px; padding: 0 5px; border-radius: 8px; font-size: 0.7rem; font-weight: 600;
  background: #ca9a00; color: #1a1a1a; vertical-align: 1px; }
.dccp-mc .ok { background: rgba(22,163,74,.16); border-color: #16a34a; }
.dccp-mc .issue { background: rgba(217,119,6,.18); border-color: #d97706; }
.dccp-mc .noout { background: rgba(147,51,234,.16); border-color: #9333ea; }
.dccp-mc .absent { background: rgba(220,38,38,.16); border-color: #dc2626; }
.dccp-mc .extra { background: rgba(37,99,235,.14); border-color: #2563eb; }
.dccp-mc .leave { background: rgba(13,148,136,.16); border-color: #0d9488; }
.dccp-mc .holiday { background: rgba(100,116,139,.18); border-color: #64748b; }
.dccp-mc .suspended { background: rgba(190,24,93,.14); border-color: #be185d; }
.dccp-mc .pending { border-style: dashed; border-color: rgba(128,128,128,.6); }
.dccp-mc .none { opacity: .55; }
.dccp-mc-legend { display: flex; flex-wrap: wrap; gap: 6px 16px; margin: 10px 0 2px; font-size: 0.875rem; }
.dccp-mc-legend span.sw { display: inline-block; width: 12px; height: 12px; border-radius: 3px;
  border: 1px solid rgba(128,128,128,.5); vertical-align: -2px; margin-right: 5px; }
.dccp-mc-legend .ok { background: rgba(22,163,74,.35); border-color: #16a34a; }
.dccp-mc-legend .issue { background: rgba(217,119,6,.4); border-color: #d97706; }
.dccp-mc-legend .noout { background: rgba(147,51,234,.35); border-color: #9333ea; }
.dccp-mc-legend .absent { background: rgba(220,38,38,.35); border-color: #dc2626; }
.dccp-mc-legend .extra { background: rgba(37,99,235,.3); border-color: #2563eb; }
.dccp-mc-legend .leave { background: rgba(13,148,136,.35); border-color: #0d9488; }
.dccp-mc-legend .holiday { background: rgba(100,116,139,.35); border-color: #64748b; }
.dccp-mc-legend .suspended { background: rgba(190,24,93,.35); border-color: #be185d; }
.dccp-mc-legend .pending { border-style: dashed; }
</style>
"""


def month_calendar_html(days: pd.DataFrame, year: int, month: int, today: Optional[date] = None) -> str:
    """HTML month grid (Sunday first) for the rows of analytics.dtr_day_statuses."""
    by_day: Dict[date, dict] = {r["date"]: r for r in days.to_dict("records")} if not days.empty else {}
    cells = [f'<div class="dccp-mc-head">{h}</div>' for h in WEEK_HEADS]
    for week in calendar.Calendar(firstweekday=6).monthdatescalendar(year, month):
        for d in week:
            if d.month != month:
                cells.append('<div class="dccp-mc-day dccp-mc-blank"></div>')
                continue
            info = by_day.get(d, {"status": analytics.DAY_NO_SCHEDULE, "times": [], "details": []})
            css, text = STATUS_STYLE.get(info["status"], ("none", info["status"]))
            if info["status"] in (analytics.DAY_LEAVE, analytics.DAY_HOLIDAY, analytics.DAY_SUSPENDED) and info["details"]:
                text = f"{text}: {info['details'][0]}"
            classes = f"dccp-mc-day {css}" + (" dccp-mc-today" if d == today else "")
            tag = '<span class="dccp-mc-tag">Today</span>' if d == today else ""
            hover = "\n".join([f"{d:%a %b %d}: {text}", *info["details"], *[f"In/out: {t}" for t in info["times"]]])
            times = "<br>".join(html.escape(_compact(t)) for t in info["times"][:3])
            if len(info["times"]) > 3:
                times += f"<br>+{len(info['times']) - 3} more"
            show_status = info["status"] not in (analytics.DAY_NO_SCHEDULE, analytics.DAY_NOT_ENROLLED) \
                or d == today
            cells.append(
                f'<div class="{classes}" title="{html.escape(hover)}">'
                f'<div class="dccp-mc-num">{d.day}{tag}</div>'
                + (f'<div class="dccp-mc-status">{html.escape(text)}</div>' if show_status else "")
                + (f'<div class="dccp-mc-times">{times}</div>' if times else "")
                + "</div>"
            )
    legend = "".join(
        f'<span><span class="sw {STATUS_STYLE[s][0]}"></span>{html.escape(STATUS_STYLE[s][1])}</span>'
        for s in LEGEND_ORDER
    )
    return (f'{_CSS}<div class="dccp-mc-wrap"><div class="dccp-mc">{"".join(cells)}</div></div>'
            f'<div class="dccp-mc-legend">{legend}</div>')
