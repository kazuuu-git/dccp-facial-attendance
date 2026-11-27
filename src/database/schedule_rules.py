"""
Work/class schedule rules shared by the database layer, analytics and the DTR.

A schedule is a list of weekly blocks: weekday (0 = Monday), start and end
time ("HH:MM") and a label (e.g. a subject and room). Blocks belong either to a
category TEMPLATE (e.g. office hours for Non-Teaching Personnel) or to one
EMPLOYEE (e.g. a faculty member's class timetable for a semester, with optional
valid_from / valid_to dates). An employee with their own blocks valid on a date
uses them; otherwise their category template applies.

The SAMPLE_TEMPLATES below are placeholders until the institution's real
schedules are entered.
"""

import re
from datetime import date, datetime, time, timedelta
from typing import Dict, Iterable, List, Optional, Tuple

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# A scan up to this many minutes before a block starts counts for that block.
EARLY_MINUTES = 60
# When someone with an open session scans within this many minutes of a LATER
# block's start (after the earlier block ended), the scan starts a new session:
# they most likely forgot to time out of the earlier block.
NEW_SESSION_WINDOW_MINUTES = 60
# Arrivals up to this many minutes after a block starts are not counted as late,
# and departures up to this many minutes before it ends are not undertime.
DEFAULT_GRACE_MINUTES = 15

OWNER_TEMPLATE = "TEMPLATE"
OWNER_EMPLOYEE = "EMPLOYEE"

SAMPLE_LABEL_PREFIX = "SAMPLE"

_OFFICE_HOURS = [
    (day, "08:00", "12:00", f"{SAMPLE_LABEL_PREFIX} office hours (AM)") for day in range(5)
] + [
    (day, "13:00", "17:00", f"{SAMPLE_LABEL_PREFIX} office hours (PM)") for day in range(5)
]

SAMPLE_TEMPLATES: Dict[str, List[Tuple[int, str, str, str]]] = {
    "Faculty Member": [
        (day, start, end, f"{SAMPLE_LABEL_PREFIX} class {name}")
        for day in (0, 2, 4)
        for start, end, name in (("07:30", "08:50", "A"), ("15:30", "17:00", "B"))
    ] + [
        (day, start, end, f"{SAMPLE_LABEL_PREFIX} class {name}")
        for day in (1, 3)
        for start, end, name in (("10:00", "11:30", "C"), ("13:00", "14:30", "D"))
    ],
    "Non-Teaching Personnel": list(_OFFICE_HOURS),
    "IT Administrator": list(_OFFICE_HOURS),
}


_TIME_12H_RE = re.compile(r"^(\d{1,2})(?::?(\d{2}))?\s*([ap])\.?\s*m?\.?$", re.IGNORECASE)
_TIME_24H_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


def parse_time_input(value) -> time:
    """
    Parses a time typed by a person: 12-hour ("7:30 AM", "7:30am", "3:30 pm",
    "7 PM", "730pm") or 24-hour from 13:00 ("13:00", "19:30") and "00:xx".
    "7:30" without AM/PM is refused because it is ambiguous. Raises ValueError.
    """
    if isinstance(value, time):
        return value.replace(second=0, microsecond=0)
    text = str(value or "").strip()
    match = _TIME_12H_RE.match(text)
    if match:
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        if not 1 <= hour <= 12 or minute > 59:
            raise ValueError(f"{text!r} is not a valid time.")
        hour = hour % 12 + (12 if match.group(3).lower() == "p" else 0)
        return time(hour, minute)
    match = _TIME_24H_RE.match(text)
    if match:
        hour, minute = int(match.group(1)), int(match.group(2))
        if hour > 23 or minute > 59:
            raise ValueError(f"{text!r} is not a valid time.")
        if 1 <= hour <= 12:
            raise ValueError(f"Add AM or PM to {text!r} (for example {hour}:{minute:02d} AM).")
        return time(hour, minute)
    raise ValueError(f"Time must look like 7:30 AM or 3:30 PM, got {text!r}." if text else "Time is missing.")


def format_12h(value) -> str:
    """time or "HH:MM" -> "7:30 AM"."""
    t = parse_hhmm(value)
    return f"{t.hour % 12 or 12}:{t.minute:02d} {'AM' if t.hour < 12 else 'PM'}"


def parse_hhmm(value) -> time:
    """
    Parses stored "HH:MM" (24-hour) or a datetime.time; also accepts 12-hour
    text such as "3:30 PM" (e.g. from a CSV import). Raises ValueError.
    """
    if isinstance(value, time):
        return value.replace(second=0, microsecond=0)
    text = str(value).strip()
    try:
        return datetime.strptime(text, "%H:%M").time()
    except ValueError:
        pass
    if _TIME_12H_RE.match(text):
        return parse_time_input(text)
    raise ValueError(f"Time must be HH:MM (24-hour) or like 3:30 PM, got {text!r}.")


def parse_weekday(value) -> int:
    """Accepts 0-6 or Mon..Sun (any case, full names allowed)."""
    if isinstance(value, int) and 0 <= value <= 6:
        return value
    text = str(value).strip()[:3].title()
    if text in WEEKDAYS:
        return WEEKDAYS.index(text)
    if text.isdigit() and 0 <= int(text) <= 6:
        return int(text)
    raise ValueError(f"Day must be Mon-Sun, got {value!r}.")


def normalize_blocks(blocks: Iterable[dict]) -> List[dict]:
    """
    Validates blocks given as dicts with day/weekday, start, end and optional label.
    Returns [{"weekday", "start", "end", "label"}] sorted by day and start.
    Raises ValueError for invalid days/times, end <= start, or overlaps on a day.
    """
    out = []
    for i, block in enumerate(blocks, start=1):
        try:
            weekday = parse_weekday(block.get("weekday", block.get("day")))
            start = parse_hhmm(block["start"])
            end = parse_hhmm(block["end"])
        except (KeyError, ValueError) as e:
            raise ValueError(f"Row {i}: {e}")
        if end <= start:
            raise ValueError(f"Row {i}: end time must be after start time.")
        out.append({
            "weekday": weekday,
            "start": start.strftime("%H:%M"),
            "end": end.strftime("%H:%M"),
            "label": str(block.get("label") or "").strip(),
        })
    out.sort(key=lambda b: (b["weekday"], b["start"]))
    for prev, cur in zip(out, out[1:]):
        if prev["weekday"] == cur["weekday"] and cur["start"] < prev["end"]:
            raise ValueError(
                f"{WEEKDAYS[cur['weekday']]} {prev['start']}-{prev['end']} overlaps {cur['start']}-{cur['end']}."
            )
    return out


def _valid_on(row: dict, on_date: date) -> bool:
    start = row.get("valid_from")
    end = row.get("valid_to")
    day = on_date.isoformat()
    return (not start or start <= day) and (not end or day <= end)


def effective_blocks(
    rows: Iterable[dict], employee_id: str, category: Optional[str], on_date: date
) -> Tuple[str, List[dict]]:
    """
    Returns (source, blocks for that date) where source is "custom", "template" or "none".
    An employee's own schedule applies on any date it is valid for (even on days
    with no classes); otherwise the category template applies.
    """
    rows = list(rows)
    own = [r for r in rows if r["owner_type"] == OWNER_EMPLOYEE and r["owner_id"] == employee_id
           and _valid_on(r, on_date)]
    if own:
        source, pool = "custom", own
    else:
        pool = [r for r in rows if r["owner_type"] == OWNER_TEMPLATE and r["owner_id"] == category]
        source = "template" if pool else "none"
    weekday = on_date.weekday()
    blocks = sorted((r for r in pool if r["weekday"] == weekday), key=lambda r: r["start"])
    return source, blocks


def block_window(block: dict, on_date: date) -> Tuple[datetime, datetime]:
    return (datetime.combine(on_date, parse_hhmm(block["start"])),
            datetime.combine(on_date, parse_hhmm(block["end"])))


def block_for_time(blocks: List[dict], moment: datetime) -> Optional[int]:
    """Index of the block whose window [start - EARLY, end) contains `moment`."""
    for i, block in enumerate(blocks):
        start, end = block_window(block, moment.date())
        if start - timedelta(minutes=EARLY_MINUTES) <= moment < end:
            return i
    return None


def should_start_new_session(blocks: List[dict], open_since: datetime, now: datetime) -> bool:
    """
    True when a scan at `now` should start a new session even though a session
    opened at `open_since` has no time-out yet: the open session belongs to an
    earlier block that has already ended, and `now` is near the start of a
    later block. Far from a block start (e.g. leaving at 4:59 PM), the scan is
    a normal time-out.
    """
    if not blocks or open_since.date() != now.date():
        return False
    open_idx = block_for_time(blocks, open_since)
    if open_idx is None:
        return False
    _, open_end = block_window(blocks[open_idx], now.date())
    if now < open_end:
        return False
    for block in blocks[open_idx + 1:]:
        start, _ = block_window(block, now.date())
        if start - timedelta(minutes=EARLY_MINUTES) <= now <= start + timedelta(minutes=NEW_SESSION_WINDOW_MINUTES):
            return True
    return False
