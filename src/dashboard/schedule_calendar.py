"""
Weekly calendar view of a schedule (Sun-Sat columns, hourly rows), rendered
as self-contained HTML for st.html. Pure function, so it can be tested.
"""

import html
from typing import Iterable, List, Optional

from src.database import schedule_rules

# Columns run Sunday to Saturday; schedule_rules weekdays are 0 = Monday.
DAY_ORDER = [6, 0, 1, 2, 3, 4, 5]
HOUR_PX = 52
DEFAULT_FIRST_HOUR = 7
DEFAULT_LAST_HOUR = 21
TODAY_TAG = '<span class="dccp-cal-tag">Today</span>'


def _minutes(t) -> int:
    return t.hour * 60 + t.minute


def _short_time(t) -> str:
    return f"{t.hour % 12 or 12}:{t.minute:02d}"


def _hour_label(hour: int) -> str:
    suffix = "am" if hour < 12 or hour == 24 else "pm"
    return f"{hour % 12 or 12}{suffix}"


def _clean(blocks: Iterable[dict]) -> List[dict]:
    """Blocks with weekday/day, start, end, label; incomplete or invalid ones are skipped."""
    out = []
    for b in blocks:
        try:
            weekday = schedule_rules.parse_weekday(b.get("weekday", b.get("day")))
            start = schedule_rules.parse_hhmm(b["start"])
            end = schedule_rules.parse_hhmm(b["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        out.append({"weekday": weekday, "start": start, "end": end, "label": str(b.get("label") or "").strip()})
    return out


def week_calendar_html(blocks: Iterable[dict], today_weekday: Optional[int] = None) -> str:
    """
    HTML for a weekly calendar. The visible hours are 7am-9pm, widened to fit
    any block outside them. `today_weekday` (0 = Monday) highlights that column.
    """
    items = _clean(blocks)
    first = DEFAULT_FIRST_HOUR
    last = DEFAULT_LAST_HOUR
    if items:
        first = min(first, min(b["start"].hour for b in items))
        last = max(last, max(-(-_minutes(b["end"]) // 60) for b in items))
    last = min(max(last, first + 1), 24)
    height = (last - first) * HOUR_PX

    hours = "".join(
        f'<div class="dccp-cal-hour" style="top:{(h - first) * HOUR_PX}px">{_hour_label(h)}</div>'
        for h in range(first, last + 1) if h < last
    )
    columns = []
    for wd in DAY_ORDER:
        cls = "dccp-cal-col dccp-cal-today" if wd == today_weekday else "dccp-cal-col"
        events = []
        for b in sorted((b for b in items if b["weekday"] == wd), key=lambda b: b["start"]):
            top = (_minutes(b["start"]) - first * 60) * HOUR_PX / 60
            h = (_minutes(b["end"]) - _minutes(b["start"])) * HOUR_PX / 60
            when = f"{_short_time(b['start'])} - {_short_time(b['end'])}"
            label = html.escape(b["label"]) if b["label"] else "&nbsp;"
            events.append(
                f'<div class="dccp-cal-event" style="top:{top:.1f}px;height:{max(h, 18):.1f}px" '
                f'title="{html.escape(when)} {html.escape(b["label"])}">'
                f'<div class="dccp-cal-when">{when}</div><div class="dccp-cal-label">{label}</div></div>'
            )
        columns.append(f'<div class="{cls}" style="height:{height}px">{"".join(events)}</div>')

    heads = "".join(
        f'<div class="dccp-cal-head{" dccp-cal-today" if wd == today_weekday else ""}">'
        f'{schedule_rules.WEEKDAYS[wd]}{TODAY_TAG if wd == today_weekday else ""}</div>'
        for wd in DAY_ORDER
    )
    empty = "" if items else '<div class="dccp-cal-empty">No scheduled blocks.</div>'
    return f"""
<style>
.dccp-cal-wrap {{ overflow-x: auto; border: 1px solid rgba(128,128,128,.35); border-radius: 8px; }}
.dccp-cal {{ min-width: 700px; font-family: inherit; font-size: 0.8125rem; color: inherit; position: relative; }}
.dccp-cal-row {{ display: grid; grid-template-columns: 56px repeat(7, 1fr); }}
.dccp-cal-head {{ text-align: center; font-weight: 600; font-size: 0.875rem; padding: 8px 0;
  border-left: 1px solid rgba(128,128,128,.3); border-bottom: 1px solid rgba(128,128,128,.35); }}
.dccp-cal-corner {{ border-bottom: 1px solid rgba(128,128,128,.35); }}
.dccp-cal-gutter {{ position: relative; }}
.dccp-cal-hour {{ position: absolute; right: 6px; transform: translateY(-1px); opacity: .7; font-size: 0.75rem; }}
.dccp-cal-col {{ position: relative; border-left: 1px solid rgba(128,128,128,.3);
  background-image: repeating-linear-gradient(to bottom, rgba(128,128,128,.28) 0 1px, transparent 1px {HOUR_PX / 2}px); }}
.dccp-cal-today {{ background-color: rgba(202,160,0,.18); }}
.dccp-cal-tag {{ margin-left: 6px; padding: 1px 6px; border-radius: 9px; font-size: 0.7rem; font-weight: 600;
  background: #ca9a00; color: #1a1a1a; vertical-align: 1px; }}
.dccp-cal-event {{ position: absolute; left: 3px; right: 3px; overflow: hidden; border-radius: 4px;
  background: #1e3a6e; border: 1px solid #5b7fc4; color: #fff; box-sizing: border-box; }}
.dccp-cal-when {{ background: rgba(255,255,255,.10); padding: 2px 6px; font-size: 0.75rem; white-space: nowrap; }}
.dccp-cal-label {{ padding: 3px 6px; line-height: 1.3; font-weight: 500; }}
.dccp-cal-empty {{ position: absolute; top: 50%; left: 0; right: 0; text-align: center; opacity: .6; }}
</style>
<div class="dccp-cal-wrap"><div class="dccp-cal">
  <div class="dccp-cal-row"><div class="dccp-cal-corner"></div>{heads}</div>
  <div class="dccp-cal-row"><div class="dccp-cal-gutter" style="height:{height}px">{hours}</div>{"".join(columns)}</div>
  {empty}
</div></div>
"""
