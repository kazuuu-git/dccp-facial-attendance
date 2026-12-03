import html
import re
from datetime import datetime, timedelta
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard import analytics, export_utils, exports, late_policy, overview, predictive
from src.dashboard.dtr_calendar import month_calendar_html
from src.dashboard.schedule_calendar import week_calendar_html
from src.database.db_manager import (
    ALERT_THRESHOLD,
    ALERT_WINDOW_MINUTES,
    EMPLOYEE_CATEGORIES,
    TICKET_APPROVED,
    TICKET_CANCELLED,
    TICKET_PENDING,
    TICKET_REJECTED,
    AttendanceDatabase,
)
from src.database import corrections, portal_accounts, scanner_status, schedule_rules, snapshots
from src.database.days_off import EMERGENCY_LEAVE, LEAVE_TYPES, DaysOff, ph_regular_holidays
from src.liveness.anti_spoof import PassiveLivenessEngine
from src.recognition.matcher import FaceRecognitionEngine

# Recorded as "who" in the audit log for changes made from this dashboard.
# Replace with the signed-in administrator once dashboard login exists.
DASHBOARD_ACTOR = "Admin (dashboard)"

# The attendance table refreshes itself this often (seconds).
AUTO_REFRESH_SECONDS = 5

FIELD_LABELS = {
    "full_name": "Full name",
    "category": "Category",
    "email": "Email",
    "contact_number": "Contact number",
}

CATEGORY_ALL = "All categories"
CATEGORY_UNASSIGNED = "Unassigned"
CATEGORY_NOT_ENROLLED = "Not Enrolled"
CATEGORY_FILTER_OPTIONS = [CATEGORY_ALL, *EMPLOYEE_CATEGORIES, CATEGORY_UNASSIGNED, CATEGORY_NOT_ENROLLED]

AUDIT_ACTION_LABELS = {
    "EMPLOYEE_ENROLLED": "Employee enrolled",
    "EMPLOYEE_RE_ENROLLED": "Employee re-enrolled (face replaced)",
    "EMPLOYEE_UPDATED": "Employee details changed",
    "EMPLOYEE_DELETED": "Employee deleted",
    "TICKET_CREATED": "Ticket submitted",
    "TICKET_APPROVED": "Ticket approved",
    "TICKET_REJECTED": "Ticket rejected",
    "LOGS_CLEARED": "Attendance logs cleared",
    "EMPLOYEES_CLEARED": "All employees cleared",
    "DATABASE_RESET": "Database reset",
    "ALERT_ACKNOWLEDGED": "Security alert acknowledged",
    "SCHEDULE_UPDATED": "Employee schedule saved",
    "SCHEDULE_REMOVED": "Employee schedule removed",
    "SCHEDULE_TEMPLATE_UPDATED": "Category schedule template saved",
    "TEST_DATA_LOADED": "Test data loaded",
    "TEST_DATA_CLEARED": "Test data cleared",
    "PORTAL_ACCOUNT_CREATED": "Portal account created",
    "PORTAL_PASSWORD_RESET": "Portal password reset",
    "PORTAL_ACCOUNT_DISABLED": "Portal account disabled",
    "PORTAL_ACCOUNT_ENABLED": "Portal account enabled",
    "PORTAL_ACCOUNT_LOCKED": "Portal account locked (wrong passwords)",
    "PORTAL_PASSWORD_CHANGED": "Portal password changed by employee",
}


def inject_custom_css():
    """Injects custom CSS to style the Streamlit interface cleanly."""
    st.markdown("""
        <style>
        /* Custom Header Banners: colours derive from the active theme's text
           colour (currentColor), so they follow light/dark switching. */
        .dashboard-header {
            padding: 0 0 14px 0;
            margin-bottom: 20px;
            border-bottom: 1px solid rgba(128, 128, 128, 0.25);
            border-bottom: 1px solid color-mix(in srgb, currentColor 14%, transparent);
        }
        .dashboard-header h2 { margin: 0; padding: 0; color: inherit; font-size: 1.4rem; font-weight: 600; }
        .dashboard-header p { margin: 4px 0 0 0; color: inherit; opacity: 0.72; font-size: 0.9rem; }
        /* Page title with its sidebar group: clearly the largest text on the
           page; sections below use the smaller .section-head. */
        .dashboard-header .eyebrow { margin: 0 0 4px 0; font-size: 0.72rem; font-weight: 600;
            letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.55; }
        .dashboard-header.large h2 { font-size: 1.9rem; font-weight: 700; letter-spacing: -0.015em; line-height: 1.2; }
        .dashboard-header.large p { font-size: 0.95rem; margin-top: 6px; }
        .section-head { margin: 1.6rem 0 0.15rem 0; font-size: 1.0625rem; font-weight: 600; line-height: 1.3; }
        .section-head.first { margin-top: 0.4rem; }
        .section-label { margin: 0.2rem 0 0.35rem 0; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.06em;
            text-transform: uppercase; opacity: 0.6; }
        /* Desktop console: narrower side margins than Streamlit's 5rem, so
           tables fit a 1366 px laptop screen without scrolling sideways. */
        [data-testid="stMainBlockContainer"] { padding: 2.75rem 2rem 1rem 2rem; }
        [data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] style) { display: none; }
        /* Overview panels */
        .panel-head { display: flex; align-items: center; gap: 0.5rem; margin: 0 0 0.35rem 0;
            font-size: 1rem; font-weight: 600; line-height: 1.4; }
        .panel-count { font-size: 0.75rem; font-weight: 600; padding: 0 0.5rem; border-radius: 999px;
            background: color-mix(in srgb, currentColor 12%, transparent); }
        .panel-count.alarm { background: rgba(220, 38, 38, 0.18); color: #ef4444; }
        .st-key-overview_tiles [data-testid="stMetricValue"] { font-size: 1.7rem; }
        /* Below 1400 px (small laptops) the Overview's panel rows stack, so tables keep their width. */
        @media (max-width: 1399px) {
            .st-key-overview_tiles [data-testid="stMetricValue"] { font-size: 1.3rem; }
            .st-key-ov_attention > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"],
            .st-key-ov_activity > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap; }
            .st-key-ov_attention > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
            .st-key-ov_activity > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {
                flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important; }
            .st-key-ov_activity > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 calc(50% - 1rem) !important; }
        }
        </style>
    """, unsafe_allow_html=True)


def _header(title, subtitle, group=None):
    """Page title. With `group` (the sidebar group, e.g. "Records") it uses the larger style."""
    if group:
        st.markdown(f"""
            <div class="dashboard-header large">
                <div class="eyebrow">{html.escape(group)}</div>
                <h2>{title}</h2>
                <p>{subtitle}</p>
            </div>
        """, unsafe_allow_html=True)
        return
    st.markdown(f"""
        <div class="dashboard-header">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
    """, unsafe_allow_html=True)


def _section(title, first=False):
    """Section heading inside a page: smaller than the page title."""
    css = "section-head first" if first else "section-head"
    st.markdown(f'<div class="{css}">{html.escape(title)}</div>', unsafe_allow_html=True)


def _label(text):
    """Small uppercase label above a group of cards."""
    st.markdown(f'<div class="section-label">{html.escape(text)}</div>', unsafe_allow_html=True)


_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:])")


def md_escape(text):
    """Escapes Markdown so user-supplied text is displayed literally."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", str(text))


def _show_flash(key):
    """Shows a one-time message saved before st.rerun()."""
    message = st.session_state.pop(key, None)
    if message:
        st.success(message)


def _employee_choices(rows):
    return [f"{r['employee_id']} — {r['full_name']}" for r in rows]


def _choice_id(choice):
    return choice.split(" — ")[0] if choice else None


# Status filter options, matched against the values the database actually stores:
# "Passed" for verified attendance, "Failed (...)" for blocked attempts.
STATUS_ALL = "All"
STATUS_PASSED = "Passed"
STATUS_BLOCKED = "Blocked (liveness check did not pass)"
STATUS_FILTER_OPTIONS = [STATUS_ALL, STATUS_PASSED, STATUS_BLOCKED]

LOG_DISPLAY_COLUMNS = ["date", "time_in", "time_out", "employee_id", "full_name", "category", "spoof_status",
                       "entry"]
LOG_COLUMN_LABELS = {
    "date": "Date",
    "time_in": "Time In",
    "time_out": "Time Out",
    "employee_id": "Employee ID",
    "full_name": "Name",
    "category": "Category",
    "spoof_status": "Status",
    "entry": "Recorded by",  # the scanner, or HR through an attendance correction
}

METRIC_HELP_ENTRIES = (
    "Stored attendance and blocked-attempt rows. A time-in and its time-out "
    "share one row. This is not a count of every camera scan."
)
METRIC_HELP_PASSED = (
    "Rows where the face matched an enrolled employee and the liveness check "
    "passed. The time-out, if any, is stored on the same row."
)
METRIC_HELP_BLOCKED = (
    "Rows stored when the liveness check did not pass, for recognized or "
    "unrecognized (UNKNOWN) faces. A blocked attempt is not necessarily a "
    "confirmed spoof; failed or invalid checks are included. Repeated blocks "
    "within the scanner's cooldown are stored once."
)


def summarize_logs(df):
    """Returns (log entries, passed entries, blocked entries) for real log rows."""
    total_logs = len(df)
    passed_logs = len(df[df["spoof_status"] == "Passed"]) if "spoof_status" in df.columns else 0
    return total_logs, passed_logs, total_logs - passed_logs


def filter_logs_by_status(df, choice):
    """Filters log rows by a STATUS_FILTER_OPTIONS choice using stored status values."""
    if choice == STATUS_PASSED:
        return df[df["spoof_status"] == "Passed"]
    if choice == STATUS_BLOCKED:
        return df[df["spoof_status"].astype(str).str.startswith("Failed")]
    return df


def filter_logs(df, status_choice, category_choice=CATEGORY_ALL, search=""):
    """Applies the status, category and name/ID search filters of the logs page."""
    out = filter_logs_by_status(df, status_choice)
    if category_choice and category_choice != CATEGORY_ALL and "category" in out.columns:
        out = out[out["category"] == category_choice]
    query = (search or "").strip().lower()
    if query:
        out = out[
            out["employee_id"].astype(str).str.lower().str.contains(query, regex=False)
            | out["full_name"].astype(str).str.lower().str.contains(query, regex=False)
        ]
    return out


def _sample_preview_logs():
    """Display-only layout preview rows. Never written to the database or exported."""
    return pd.DataFrame({
        "employee_id": ["SAMPLE-01", "SAMPLE-02", "SAMPLE-03", "SAMPLE-04"],
        "full_name": ["Juan Dela Cruz", "Maria Santos", "Pedro Penduko", "Unknown / Not Enrolled"],
        "category": ["Faculty Member", "Non-Teaching Personnel", "IT Administrator", CATEGORY_NOT_ENROLLED],
        "date": ["2026-10-28", "2026-10-28", "2026-10-28", "2026-10-28"],
        "time_in": ["08:05 AM", "07:52 AM", "07:45 AM", "--"],
        "time_out": ["--", "--", "--", "--"],
        "spoof_status": ["Passed", "Passed", "Passed", "Failed (Spoof Detected, Score: 0.12)"],
    })


def _alert_rule():
    return (f"Alert rule: {ALERT_THRESHOLD} or more blocked attempts, each within {ALERT_WINDOW_MINUTES:g} minutes "
            "of the previous one. A blocked attempt is not necessarily a confirmed spoof (e.g. poor lighting). "
            f"Snapshots are kept for {snapshots.KEEP_DAYS} days.")


def _render_security_alerts():
    """Open security alerts (repeated blocked attempts) on Live Attendance Logs, one compact row each."""
    db = AttendanceDatabase()
    open_alerts = [a for a in db.find_security_alerts() if not a["acknowledged"]]
    if not open_alerts:
        return
    st.error(f"{len(open_alerts)} security alert(s): repeated blocked attempts. Check who was at the scanner, "
             "then acknowledge the alert.", icon=":material/gpp_maybe:")
    for alert in open_alerts:
        _render_alert_row(db, alert)
    st.caption(_alert_rule())


LIVE_EVENTS = ["Time-in", "Time-out", "Blocked attempt"]
LIVE_EVENT_COLORS = ["#16a34a", "#2563eb", "#dc2626"]


def _hour_label(hour):
    return f"{hour % 12 or 12} {'AM' if hour < 12 else 'PM'}"


def live_chart_data(df, today=None):
    """
    (today_by_hour, last_7_days) for the Live Attendance Logs charts, long
    format with columns label / Event / Count. Time-ins and time-outs count
    scans that passed; blocked attempts count by the time they happened.
    """
    today = today or datetime.now().date()
    events = []  # (date, hour, event)
    if not df.empty:
        for row in df.itertuples(index=False):
            status = str(row.spoof_status)
            if status == "Passed":
                for value, event in ((row.time_in, "Time-in"), (row.time_out, "Time-out")):
                    try:
                        events.append((row.date, datetime.strptime(str(value), "%I:%M:%S %p").hour, event))
                    except ValueError:
                        pass  # "--": no time-out yet
            elif status.startswith("Failed"):
                try:
                    at = datetime.strptime(str(row.last_activity)[:19], "%Y-%m-%d %H:%M:%S")
                    events.append((at.date().isoformat(), at.hour, "Blocked attempt"))
                except ValueError:
                    pass
    ev = pd.DataFrame(events, columns=["date", "hour", "Event"])

    todays = ev[ev["date"] == today.isoformat()]
    hours = list(todays["hour"]) + [7, 18]  # always show at least 7 AM to 6 PM
    rows = []
    for hour in range(min(hours), max(hours) + 1):
        for event in LIVE_EVENTS:
            rows.append({"label": _hour_label(hour), "Event": event,
                         "Count": int(((todays["hour"] == hour) & (todays["Event"] == event)).sum())})
    by_hour = pd.DataFrame(rows)

    rows = []
    for back in range(6, -1, -1):
        day = today - timedelta(days=back)
        on_day = ev[ev["date"] == day.isoformat()]
        for event in LIVE_EVENTS:
            rows.append({"label": "Today" if back == 0 else f"{day:%a} {day.day}", "Event": event,
                         "Count": int((on_day["Event"] == event).sum())})
    return by_hour, pd.DataFrame(rows)


def _live_chart(data, height=240):
    chart = _bar(data, "label", "Count", y_title="Scans", stack_field="Event",
                 color_domain=LIVE_EVENTS, color_range=LIVE_EVENT_COLORS)
    return chart.properties(height=height or "container")


def _render_live_charts(df):
    """Today by hour and the last 7 days, side by side."""
    by_hour, by_day = live_chart_data(df)
    for col, data, title in zip(st.columns(2), (by_hour, by_day), ("Today by hour", "Last 7 days")):
        with col:
            st.markdown(f"**{title}**")
            st.altair_chart(_live_chart(data), use_container_width=True)


SNAPSHOT_THUMB_WIDTH = 150  # Live Attendance Logs; the Overview fits one picture to its panel
SNAPSHOTS_PER_ROW = 3


def _short_time(ts, today):
    """'5:57 PM' today, 'Dec 02, 5:57 PM' on another day."""
    dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
    clock = dt.strftime("%I:%M %p").lstrip("0")
    return clock if dt.date() == today else f"{dt:%b %d}, {clock}"


def _alert_pictures(db, alert):
    """The scanner's snapshots from this burst (src/database/snapshots.py), newest first, with a label."""
    until = (datetime.strptime(alert["last_at"], "%Y-%m-%d %H:%M:%S") + timedelta(minutes=1)).strftime(
        "%Y-%m-%d %H:%M:%S")
    pictures = snapshots.list_snapshots(db, alert["employee_id"], since=alert["first_at"], until=until)
    for pic in pictures:
        taken = datetime.strptime(pic["taken_at"], "%Y-%m-%d %H:%M:%S")
        pic["label"] = f"Attempt {pic['blocked_count']} · {taken:%I:%M:%S %p}"
    return sorted(pictures, key=lambda p: p["taken_at"], reverse=True)


def _show_snapshots_full_size(title, pictures):
    """Pop-up with every snapshot of an alert at full size, one tab each (newest first)."""
    def body():
        for tab, pic in zip(st.tabs([p["label"] for p in pictures]), pictures):
            with tab:
                st.image(str(pic["path"]), use_container_width=True)
    st.dialog(title, width="large")(body)()


def _render_alert_row(db, alert, compact=False):
    """
    One alert in a bordered row: who and when, the snapshots and the buttons.
    `compact` (the Overview panel): the newest snapshot only, fitted to a
    narrow panel. Otherwise (Live Attendance Logs): up to SNAPSHOTS_PER_ROW
    thumbnails side by side; "View full size" shows them all.
    """
    pictures = _alert_pictures(db, alert)
    who = alert.get("full_name") or ("Unknown face" if alert["employee_id"] == "UNKNOWN" else alert["employee_id"])
    today = datetime.now().date()
    when = f"{_short_time(alert['first_at'], today)} → {_short_time(alert['last_at'], today)}"
    title = f"{alert['count']} blocked attempts · {who}"
    where = "c" if compact else "f"
    with st.container(border=True):
        if compact:
            col_pic, col_text, col_btn = st.columns([1, 2, 1.7], vertical_alignment="center")
        else:
            col_text, col_pic, col_btn = st.columns([3, 5, 2], vertical_alignment="center")
        with col_text:
            st.markdown(f"**{alert['count']} blocked attempts**  \n{md_escape(who)} · "
                        f"{md_escape(alert['employee_id'])}  \n:gray[{md_escape(when)}]")
        with col_pic:
            if not pictures:
                st.caption("No snapshot (taken when an alert is raised).")
            elif compact:
                st.image(str(pictures[0]["path"]), width=OVERVIEW_SNAPSHOT_PX)
            else:
                shown = pictures[:SNAPSHOTS_PER_ROW]
                st.image([str(p["path"]) for p in shown], width=SNAPSHOT_THUMB_WIDTH,
                         caption=[p["label"] for p in shown])
        with col_btn:
            if st.button("Acknowledge", key=f"ack_{alert['key']}_{where}", use_container_width=True,
                         icon=":material/done:"):
                db.acknowledge_alert(alert["key"], alert["count"], actor=DASHBOARD_ACTOR)
                st.rerun()
            if pictures and st.button("Snapshots" if compact else f"View full size ({len(pictures)})",
                                      key=f"snap_{alert['key']}_{where}", use_container_width=True,
                                      icon=":material/zoom_in:"):
                _show_snapshots_full_size(title, pictures)


def _render_live_logs(status_choice, category_choice, search):
    """Security alerts, metrics and attendance table; re-run every AUTO_REFRESH_SECONDS."""
    _render_security_alerts()
    df = export_utils.fetch_attendance_logs()

    # Empty log: show a display-only sample table, but never derive counts from it.
    is_sample = df.empty
    if is_sample:
        st.info(
            "No attendance records found in the configured database. The table below is "
            "**sample data for layout preview only**; it is not from the database."
        )
        df = _sample_preview_logs()
        metric_values = ("—", "—", "—")
    else:
        metric_values = summarize_logs(df)

    met1, met2, met3 = st.columns(3)
    with met1:
        st.metric(label="Log entries", value=metric_values[0], help=METRIC_HELP_ENTRIES, border=True)
    with met2:
        st.metric(label="Passed entries", value=metric_values[1], help=METRIC_HELP_PASSED, border=True)
    with met3:
        st.metric(label="Blocked attempts", value=metric_values[2], help=METRIC_HELP_BLOCKED, border=True)

    if not is_sample:
        # Charts follow the category and search filters, and always show passed and blocked scans.
        _render_live_charts(filter_logs(df, STATUS_ALL, category_choice, search))

    display_df = filter_logs(df, status_choice, category_choice, search)
    columns = [c for c in LOG_DISPLAY_COLUMNS if c in display_df.columns]

    st.caption(
        f"Newest activity first · refreshes automatically every {AUTO_REFRESH_SECONDS} s · "
        f"last updated {datetime.now().strftime('%I:%M:%S %p')} · "
        f"showing {len(display_df)} of {len(df)} row(s)"
    )
    if is_sample:
        st.caption("Sample data: display only, not stored or exported.")
    st.dataframe(
        display_df[columns],
        use_container_width=True,
        hide_index=True,
        column_config={c: LOG_COLUMN_LABELS[c] for c in columns},
    )


REQUEST_CHECK_SECONDS = 15


def pending_requests(db):
    """Pending tickets, leave, attendance corrections and late-policy offenses for HR: {key: message}."""
    out = {}
    for t in reversed(db.list_tickets(status="PENDING")):
        who = t.get("employee_name") or t["employee_id"]
        out[f"ticket-{t['id']}"] = f"New ticket #{t['id']} from {who}: change of details."
    for r in reversed(DaysOff(db).list_leave(status="PENDING")):
        who = r.get("employee_name") or r["employee_id"]
        out[f"leave-{r['id']}"] = (f"New leave request from {who}: {r['leave_type'].lower()}, "
                                   f"{r['start_date']} to {r['end_date']}.")
    for c in reversed(corrections.list_corrections(db, status=corrections.PENDING)):
        who = c.get("employee_name") or c["employee_id"]
        out[f"correction-{c['id']}"] = f"Attendance correction #{c['id']} from {who}: {corrections.describe(c)}."
    for p in policy_check(db)["pending"]:
        out[f"policy-{p['employee_id']}-{p['late_dates'][-1]}"] = (
            f"Late policy: {p['full_name']} was late {len(p['late_dates'])} times in {p['month']}. "
            f"{late_policy.STEP_LABELS[p['step']]} waiting for HR's decision.")
    return out


def watch_requests():
    """
    Pop-up notifications for HR. On opening the dashboard: how many requests
    are waiting. Afterwards, checked every REQUEST_CHECK_SECONDS: each new
    ticket or leave request. Runs as a fragment, so it never reloads the page.
    """
    current = pending_requests(AttendanceDatabase())
    seen = st.session_state.get("seen_requests")
    st.session_state["seen_requests"] = set(current)
    if seen is None:
        if current:
            st.toast(f"{len(current)} item(s) waiting for HR. See the HR queue on the Overview.",
                     icon=":material/notifications:", duration="long")
        return
    for key, message in current.items():
        if key not in seen:
            st.toast(message, icon=":material/notifications_active:", duration="long")


# ---------------------------------------------------------------- overview

OVERVIEW_REFRESH_SECONDS = 10
# The Overview is one screen of fixed panels (like a SIEM home page): each
# list shows a fixed number of rows, never scrolls, and links to the full page.
OVERVIEW_ALERTS = 2
OVERVIEW_SNAPSHOT_PX = 104
OVERVIEW_LIST_ROWS = 30   # rows sent to each list; the browser shows as many as fit (see _overview_css)
# Panel height: half of the window below the page title and tiles, never
# less than OV_MIN_PANEL_PX (small screens then scroll the page instead).
OV_ABOVE_PANELS_PX = 360  # page title + tiles + the gaps and bottom margin (measured)
OV_BANNER_PX = 75         # each warning banner above the tiles
OV_MIN_PANEL_PX = 240
OV_SUBTITLE_PX = 32       # the title of a second list inside a panel
OV_TABLE_ROW_PX = 34


def _overview_css(banners=0):
    """
    The Overview fills the browser window at any size: each panel row takes
    half of the height left under the tiles, charts stretch to their panel,
    and each list shows only the rows that fit its panel (CSS container
    queries), so there is no scrollbar and no empty tail on a big screen.
    """
    reveal = chr(10).join(
        f"@container ovlist (min-height: {OV_TABLE_ROW_PX * (k + 1) + 2}px) "
        f"{{ .ov-fill:not(.titled) tbody tr.r{k} {{ display: table-row; }} }}" + chr(10)
        + f"@container ovlist (min-height: {OV_SUBTITLE_PX + OV_TABLE_ROW_PX * (k + 1) + 2}px) "
        f"{{ .ov-fill.titled tbody tr.r{k} {{ display: table-row; }} }}"
        for k in range(1, OVERVIEW_LIST_ROWS + 1))
    # A "natural" list with n rows asks for its full height first and shrinks if the panel is short.
    natural = "\n".join(
        f'[class*="st-key-ov_p_"] [data-testid="stElementContainer"]:has(.ov-fill.nat-{n}) '
        f"{{ flex: 0 0 {OV_TABLE_ROW_PX * (n + 1) + 4}px; max-height: calc(100% - 3rem); }}"
        for n in range(1, OVERVIEW_LIST_ROWS + 1))
    return f"""<style>
    [data-testid="stLayoutWrapper"]:has(> [class*="st-key-ov_p_"]) {{
        height: max({OV_MIN_PANEL_PX}px, calc((100vh - {OV_ABOVE_PANELS_PX + banners * OV_BANNER_PX}px) / 2)); }}
    [class*="st-key-ov_p_"] {{ height: 100%; overflow: hidden; flex-wrap: nowrap; }}
    [class*="st-key-ov_p_"] [data-testid="stElementContainer"]:has(.ov-fill),
    [class*="st-key-ov_p_"] [data-testid="stElementContainer"]:has([data-testid="stVegaLiteChart"]) {{
        flex: 1 1 0; min-height: 0; }}
    {natural}
    [class*="st-key-ov_p_"] [data-testid="stElementContainer"]:has(.ov-fill) div:has(.ov-fill) {{ height: 100%; }}
    .ov-fill {{ height: 100%; container: ovlist / size; overflow: hidden; }}
    .ov-table {{ width: 100%; border-collapse: collapse; font-size: 0.875rem; table-layout: auto; margin: 0; }}
    .ov-table th, .ov-table td {{ height: {OV_TABLE_ROW_PX}px; padding: 0 0.6rem; text-align: left;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 15rem;
        border: none; border-bottom: 1px solid color-mix(in srgb, currentColor 10%, transparent); }}
    .ov-table th {{ font-weight: 500; opacity: 0.65; background: color-mix(in srgb, currentColor 5%, transparent); }}
    .ov-table tbody tr {{ display: none; }}
    .ov-fill.titled .ov-sub, .ov-fill.titled thead {{ display: none; }}
    @container ovlist (min-height: {OV_SUBTITLE_PX + OV_TABLE_ROW_PX * 2 + 2}px) {{
        .ov-fill.titled .ov-sub {{ display: flex; }} .ov-fill.titled thead {{ display: table-header-group; }} }}
    .ov-sub {{ height: {OV_SUBTITLE_PX}px; align-items: center; }}
    .ov-fill.titled.empty .ov-sub, .ov-fill.titled.empty .ov-empty {{ display: none; }}
    .ov-empty {{ font-size: 0.875rem; opacity: 0.6; }}
    @container ovlist (min-height: {OV_SUBTITLE_PX + 26}px) {{
        .ov-fill.titled.empty .ov-sub {{ display: flex; }} .ov-fill.titled.empty .ov-empty {{ display: block; }} }}
    .ov-table tbody tr:hover {{ background: color-mix(in srgb, currentColor 5%, transparent); }}
    .ov-chip {{ display: inline-block; padding: 0 0.45rem; border-radius: 999px; font-size: 0.78rem;
        line-height: 1.35rem; font-weight: 500; }}
    .ov-chip.red {{ background: rgba(220, 38, 38, 0.18); color: #f87171; }}
    .ov-chip.amber {{ background: rgba(217, 119, 6, 0.2); color: #fbbf24; }}
    .ov-chip.green {{ background: rgba(22, 163, 74, 0.2); color: #4ade80; }}
    .ov-chip.blue {{ background: rgba(37, 99, 235, 0.22); color: #60a5fa; }}
    {reveal}
    </style>"""


def _ov_list(df, columns, chips=None, empty="Nothing to show.", natural=False, title=None):
    """
    A plain table for an Overview panel. All OVERVIEW_LIST_ROWS rows are sent;
    the panel's CSS shows only those that fit (row k needs k+1 row heights).
    `chips`: {column: {value: colour}} draws those values as coloured labels.
    `natural`: take only the height its rows need (shrinking if the panel is
    short), so a list below it gets the rest of the panel.
    `title`: a heading for a second list in a panel, shown only when at
    least one row fits.
    """
    if df.empty:
        if title:  # title and note, shown only if they fit
            st.markdown(f'<div class="ov-fill titled empty"><div class="panel-head ov-sub">{html.escape(title)}'
                        f'<span class="panel-count">0</span></div><div class="ov-empty">{html.escape(empty)}</div>'
                        '</div>', unsafe_allow_html=True)
        else:
            st.caption(empty)
        return
    chips = chips or {}
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    body = []
    for k, row in enumerate(df[columns].head(OVERVIEW_LIST_ROWS).itertuples(index=False), start=1):
        cells = []
        for col, value in zip(columns, row):
            text = "" if pd.isna(value) else str(value)
            colour = chips.get(col, {}).get(text)
            inner = f'<span class="ov-chip {colour}">{html.escape(text)}</span>' if colour else html.escape(text)
            cells.append(f'<td title="{html.escape(text)}">{inner}</td>')
        body.append(f'<tr class="r{k}">{"".join(cells)}</tr>')
    fill = "ov-fill" + (f" nat-{len(body)}" if natural else "") + (" titled" if title else "")
    sub = (f'<div class="panel-head ov-sub">{html.escape(title)}<span class="panel-count">{len(df)}</span></div>'
           if title else "")
    st.markdown(f'<div class="{fill}">{sub}<table class="ov-table"><thead><tr>{head}</tr></thead>'
                f'<tbody>{"".join(body)}</tbody></table></div>', unsafe_allow_html=True)


def _ago(seconds):
    if seconds < 90:
        return f"{seconds} s ago"
    if seconds < 5400:
        return f"{seconds // 60} min ago"
    return f"{seconds // 3600} h ago"


def _scanner_tile(scanners):
    """(value, detail, ok) for the Scanner tile (src/database/scanner_status.py)."""
    if not scanners:
        return "Not seen", "No scanner has checked in yet. Start attendance.bat.", False
    online = [sc for sc in scanners if sc["state"] == scanner_status.ONLINE]
    if online:
        value = "Running" if len(online) == 1 else f"{len(online)} running"
        return value, _ago(online[0]["seconds_ago"]), True
    newest = scanners[0]
    value = "Offline" if newest["state"] == scanner_status.OFFLINE else "Stopped"
    return value, _ago(newest["seconds_ago"]), False


def _render_scanner_problems(scanners, someone_expected_now):
    """A banner only when a scanner needs attention; a running scanner is just the tile. Returns the banner count."""
    shown = 0
    for sc in scanners:
        name = f"**{md_escape(sc['name'])}**"
        if sc["state"] == scanner_status.OFFLINE:
            st.error(f"Scanner not responding · {name} · last check-in {_ago(sc['seconds_ago'])}. It may have "
                     "crashed or the PC may be off" + (" while classes or work are in progress" if
                                                      someone_expected_now else "") + ".", icon=":material/error:")
            shown += 1
        elif sc["state"] == scanner_status.STOPPED and someone_expected_now:
            st.error(f"Scanner stopped · {name} · closed {_ago(sc['seconds_ago'])} · classes or work are in "
                     "progress, so scans are being missed.", icon=":material/videocam_off:")
            shown += 1
    return shown


def _panel_head(title, count=None, alarm=False, link=None):
    """Panel title with an optional count badge and, on the right, an optional (label, view, key) link."""
    badge = ""
    if count is not None:
        badge = f'<span class="panel-count{" alarm" if alarm and count else ""}">{count}</span>'
    head = f'<div class="panel-head">{html.escape(title)}{badge}</div>'
    if not link:
        st.markdown(head, unsafe_allow_html=True)
        return
    col_title, col_link = st.columns([3, 2], vertical_alignment="center")
    col_title.markdown(head, unsafe_allow_html=True)
    with col_link, st.container(horizontal=True, horizontal_alignment="right"):
        _go_button(*link)


def _go_button(label, view, key):
    """A link-style button that opens another page of the dashboard."""
    if st.button(label, key=key, type="tertiary", icon=":material/arrow_forward:"):
        st.session_state.current_view = view
        st.rerun()


STATUS_CHIPS = {overview.NOT_IN_YET: "amber", overview.MISSED: "red"}
EVENT_CHIPS = {overview.EVENT_IN: "green", overview.EVENT_OUT: "blue", overview.EVENT_BLOCKED: "red"}


def _render_missing_panel(missing, upcoming):
    _panel_head("Not timed in", len(missing), alarm=True,
                link=("Daily Time Record", "Daily Time Record", "ov_more_missing") if not missing.empty else None)
    if missing.empty:
        st.success("Everyone expected so far has timed in.", icon=":material/check_circle:")
    else:
        shown = missing.rename(columns={"Waiting (min)": "Waiting"})
        shown["Waiting"] = [f"{int(v)} min" if pd.notna(v) else "" for v in shown["Waiting"]]
        _ov_list(shown, ["Status", "Name", "Block", "Scheduled", "Waiting"], chips={"Status": STATUS_CHIPS},
                 natural=True)
    # The rest of the panel: who is expected next.
    _ov_list(upcoming, overview.UPCOMING_COLUMNS, empty="No more classes or shifts today.", title="Starting soon")


def _render_alerts_panel(db, alerts, logs):
    more = len(alerts) - OVERVIEW_ALERTS
    _panel_head("Security alerts", len(alerts), alarm=True,
                link=(f"{more} more · Live Attendance Logs", "Live Attendance Logs", "ov_more_alerts")
                if more > 0 else None)
    if not alerts:
        st.success("No open alerts.", icon=":material/verified_user:")
    for alert in alerts[:OVERVIEW_ALERTS]:
        _render_alert_row(db, alert, compact=True)
    # The rest of the panel: the latest blocked attempts, as many as fit.
    events = overview.recent_events(logs, n=200)
    blocked = events[events["Event"] == overview.EVENT_BLOCKED] if not events.empty else events
    _ov_list(blocked, ["When", "Name", "Employee ID"], empty="No blocked attempts.", title="Recent blocked attempts")


def _render_overview():
    db = AttendanceDatabase()
    now = datetime.now()
    logs = export_utils.fetch_attendance_logs()
    employees = export_utils.fetch_enrolled_employees()
    sessions = analytics.sessions_from_logs(logs)
    days_off = DaysOff(db).days_off_map(now.date(), now.date())
    schedule_rows = db.list_schedule_rows()
    status = overview.today_status(sessions, employees, schedule_rows, now, days_off)
    missing = status["missing"]
    not_in = missing[missing["Status"] == overview.NOT_IN_YET] if not missing.empty else missing
    alerts = [a for a in db.find_security_alerts() if not a["acknowledged"]]
    blocked_today = 0
    if not logs.empty:
        blocked_today = int((logs["spoof_status"].astype(str).str.startswith("Failed")
                             & (logs["date"] == now.date().isoformat())).sum())
    scanners = scanner_status.list_scanners(db)
    pending = pending_requests(db)
    tickets = sum(k.startswith("ticket-") for k in pending)
    leave = sum(k.startswith("leave-") for k in pending)
    fixes = sum(k.startswith("correction-") for k in pending)
    policy = len(pending) - tickets - leave - fixes

    banners = _render_scanner_problems(scanners, someone_expected_now=not not_in.empty or bool(status["present"]))
    if status["holiday"]:
        st.info(f"Today is a holiday ({md_escape(status['holiday'])}): nobody is expected.",
                icon=":material/celebration:")
        banners += 1
    st.markdown(_overview_css(banners), unsafe_allow_html=True)  # panel sizes depend on the banners

    # Row 1: the numbers.
    scan_value, scan_detail, scan_ok = _scanner_tile(scanners)
    tiles = [
        ("Scanner", scan_value, scan_detail, "normal" if scan_ok else "inverse",
         "Whether the attendance scanner (attendance.bat) is running, and its last check-in (every "
         f"{scanner_status.CHECK_IN_SECONDS} s)."),
        ("Expected", len(status["expected"]), f"{len(status['off'])} off today" if status["off"] else None,
         "off", "People with a class or work block today. Not counted: people on leave or suspended."),
        ("Present", len(status["present"]), None, "off", "Timed in now and not timed out yet."),
        ("Not in yet", len(not_in), None, "off", "Blocks in progress with no time-in yet."),
        ("Late", len(status["late"]), None, "off",
         "Arrived after the grace period for at least one block today."),
        ("Blocked", blocked_today, None, "off", "Blocked attempts at the scanner today."),
        ("HR queue", len(pending),
         " · ".join(f"{n} {what}" for n, what in ((tickets, "ticket"), (leave, "leave"), (fixes, "fix"),
                                                     (policy, "late"))
                    if n) or None, "off",
         "Waiting for HR: tickets, leave requests, attendance corrections and late-policy offenses."),
    ]
    tile_row = st.container(key="overview_tiles")
    for col, (label, value, delta, delta_color, help_text) in zip(tile_row.columns(len(tiles)), tiles):
        with col:
            st.metric(label, value, delta=delta, delta_color=delta_color, delta_arrow="off", help=help_text,
                      border=True)

    # Row 2: what needs attention. Panel heights follow the window (_overview_css).
    col_missing, col_alerts = st.container(key="ov_attention").columns([3, 2])
    with col_missing, st.container(border=True, key="ov_p_missing"):
        _render_missing_panel(missing, overview.upcoming_today(employees, schedule_rows, now, days_off))
    with col_alerts, st.container(border=True, key="ov_p_alerts"):
        _render_alerts_panel(db, alerts, logs)

    # Row 3: what is happening.
    by_hour, by_day = live_chart_data(logs)
    col_feed, col_hour, col_day = st.container(key="ov_activity").columns([5, 4, 3])
    with col_feed, st.container(border=True, key="ov_p_feed"):
        _panel_head("Latest activity", link=("All logs", "Live Attendance Logs", "ov_all_logs"))
        _ov_list(overview.recent_events(logs, OVERVIEW_LIST_ROWS), ["When", "Event", "Name"],
                 chips={"Event": EVENT_CHIPS}, empty="No scans yet.")
    for col, data, title, key in ((col_hour, by_hour, "Today by hour", "ov_p_hour"),
                                  (col_day, by_day, "Last 7 days", "ov_p_day")):
        with col, st.container(border=True, key=key):
            _panel_head(title)
            st.altair_chart(_live_chart(data, height=None), width="stretch", height="stretch")


def render_overview_view():
    inject_custom_css()
    _header("Overview", "Today at a glance: who is in, who is missing, alerts and the latest scans. "
            f"Updates every {OVERVIEW_REFRESH_SECONDS} seconds.", group="Monitoring")
    st.fragment(_render_overview, run_every=OVERVIEW_REFRESH_SECONDS)()


def render_logs_view():
    inject_custom_css()
    _header(
        "Live Attendance Logs",
        "Scans as they happen, newest first.",
        group="Monitoring",
    )

    col_cat, col_search, col_status = st.columns(3)
    with col_cat:
        category_choice = st.selectbox("Category", CATEGORY_FILTER_OPTIONS, key="logs_category")
    with col_search:
        search = st.text_input("Search", placeholder="Name or Employee ID", key="logs_search")
    with col_status:
        status_choice = st.selectbox(
            "Filter Display by Verification Status",
            STATUS_FILTER_OPTIONS,
            index=STATUS_FILTER_OPTIONS.index(STATUS_PASSED),
            key="logs_status",
        )

    # Only this part refreshes on the timer, so the filters above keep their values.
    st.fragment(_render_live_logs, run_every=AUTO_REFRESH_SECONDS)(status_choice, category_choice, search)


def render_enrollment_view():
    inject_custom_css()
    _header(
        "Biometric Enrollment Module",
        "Register a new employee's face and details.",
        group="Personnel",
    )

    col_form, col_cam = st.columns([1, 1], gap="large")

    with col_form:
        _section("1. Employee Information", first=True)
        with st.form("enrollment_form", clear_on_submit=False):
            emp_id = st.text_input("Employee ID", placeholder="e.g. DCCP-1001")
            emp_name = st.text_input("Full Name", placeholder="e.g. Juan Cruz")
            emp_category = st.selectbox(
                "Category", EMPLOYEE_CATEGORIES, index=None, placeholder="Select a category",
            )
            emp_email = st.text_input("Email (optional)", placeholder="e.g. juan.cruz@dccp.edu.ph")
            emp_contact = st.text_input("Contact Number (optional)", placeholder="e.g. 0917 123 4567")
            replace_existing = st.checkbox(
                "If this Employee ID is already enrolled, replace their face data",
                value=False,
            )

            st.info("💡 Ensure the face is well-lit and directly facing the camera for optimal embedding extraction.")

            _section("3. Verification")
            submit_btn = st.form_submit_button("Extract & Save Embedding", type="primary", use_container_width=True)

    with col_cam:
        _section("2. Face Capture", first=True)
        image_data = st.camera_input("Position face within the frame", label_visibility="collapsed")
        st.caption("Wrong camera? Click the camera icon in the browser's address bar, choose another one, "
                   "then reload the page.")

    # Handle Submission (Outside the columns to use full width for alerts)
    if submit_btn:
        if not emp_id or not emp_name:
            st.error("⚠️ Please provide both an Employee ID and Full Name.")
        elif emp_category is None:
            st.error("⚠️ Please select the employee's category.")
        elif image_data is None:
            st.error("📸 Please capture a photo using the camera input above.")
        else:
            with st.spinner("Extracting 512-D embedding via InsightFace..."):
                try:
                    db = AttendanceDatabase()
                    if db.get_employee(emp_id.strip()) is not None and not replace_existing:
                        st.error(
                            f"⚠️ Employee ID {emp_id.strip()} is already enrolled. To change their details use "
                            "**Manage Personnel**; to replace their face data tick the replace option."
                        )
                        return

                    # Convert uploaded camera bytes to OpenCV BGR image
                    file_bytes = np.asarray(bytearray(image_data.read()), dtype=np.uint8)
                    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

                    rec_engine = FaceRecognitionEngine()
                    result = rec_engine.extract_embedding(frame)

                    if result is None:
                        st.error("❌ No face detected in the image. Please position your face clearly in the camera and try again.")
                    else:
                        embedding, bbox = result
                        # Strict passive liveness verification
                        liveness_engine = PassiveLivenessEngine()
                        is_real, live_score = liveness_engine.check_passive_liveness(frame, bbox)

                        if not is_real:
                            st.error(
                                f"❌ Biometric Enrollment Blocked: Anti-spoofing verification failed "
                                f"(Live score: {live_score:.2f}). Please present a live, physical face in good lighting."
                            )
                        else:
                            db.enroll_employee(
                                emp_id.strip(), emp_name.strip(), embedding,
                                category=emp_category, email=emp_email, contact_number=emp_contact,
                                actor=DASHBOARD_ACTOR,
                            )

                            st.toast(f"Embedding generated for {emp_id}!", icon="🧬")
                            st.success(f"✅ Successfully enrolled **{emp_name}** ({emp_id})! 512-D embedding saved to SQLite.")
                except Exception as e:
                    st.error(f"Enrollment failed: {e}")


def _render_portal_account(accounts, emp_id):
    """Portal account status and HR actions for one employee (Manage Personnel)."""
    _section("Employee Portal Account")
    shown = st.session_state.get("portal_temp_password")
    if shown and shown[0] == emp_id:
        st.session_state.pop("portal_temp_password", None)
        st.success(f"Temporary password for {emp_id} (shown only once):")
        st.code(shown[1], language=None)
        st.caption(f"Give it to the employee in person. It expires on {shown[2]}, and they must choose their "
                   "own password at the first login. It is not stored and cannot be shown again; use Reset "
                   "password if it is lost.")

    account = accounts.get(emp_id)
    state = portal_accounts.account_state(account)
    if account is None:
        st.caption("This employee has no portal account yet. The portal lets them see their own attendance, "
                   "schedule and Daily Time Record, and request changes to their details.")
        if st.button("Create portal account", type="primary", key=f"portal_create_{emp_id}"):
            _run_account_action(lambda: accounts.create(emp_id, actor=DASHBOARD_ACTOR), emp_id, accounts)
        return

    details = [f"Status: **{state}**"]
    if state == portal_accounts.STATE_TEMP and account.get("temp_expires_at"):
        details.append(f"temporary password expires {account['temp_expires_at']}")
    if state == portal_accounts.STATE_LOCKED:
        details.append(f"locked until {account['locked_until']} after repeated wrong passwords")
    details.append(f"last login: {account.get('last_login_at') or 'never'}")
    st.markdown(" · ".join(details))

    col_reset, col_toggle = st.columns(2)
    with col_reset:
        if st.button("Reset password", key=f"portal_reset_{emp_id}", use_container_width=True,
                     help="Makes a new temporary password and unlocks the account."):
            _run_account_action(lambda: accounts.reset_password(emp_id, actor=DASHBOARD_ACTOR), emp_id, accounts)
    with col_toggle:
        disabled = bool(account["disabled"])
        if st.button("Enable account" if disabled else "Disable account", key=f"portal_toggle_{emp_id}",
                     use_container_width=True,
                     help="A disabled account cannot sign in. Attendance and scanning are not affected."):
            try:
                accounts.set_disabled(emp_id, not disabled, actor=DASHBOARD_ACTOR)
                st.session_state["personnel_flash"] = (
                    f"Portal account for {emp_id} {'enabled' if disabled else 'disabled'}.")
                st.rerun()
            except KeyError as e:
                st.error(str(e))


def _run_account_action(action, emp_id, accounts):
    try:
        temp = action()
    except (ValueError, KeyError) as e:
        st.error(str(e))
        return
    expires = (accounts.get(emp_id) or {}).get("temp_expires_at", "")
    st.session_state["portal_temp_password"] = (emp_id, temp, expires)
    st.rerun()


def render_manage_personnel_view():
    inject_custom_css()
    _header(
        "Personnel Directory & Management",
        "View, edit or remove enrolled employees.",
        group="Personnel",
    )
    _show_flash("personnel_flash")

    db = AttendanceDatabase()
    emp_df = export_utils.fetch_enrolled_employees()
    total_enrolled = len(emp_df)

    col_m1, col_m2, col_m3 = st.columns([1, 2, 1])
    with col_m1:
        st.metric(label="Total Enrolled Personnel", value=total_enrolled, border=True)
    with col_m2:
        search_query = st.text_input("🔍 Search Personnel", placeholder="Filter by Employee ID or Full Name...")
    with col_m3:
        category_filter = st.selectbox(
            "Category", [CATEGORY_ALL, *EMPLOYEE_CATEGORIES, CATEGORY_UNASSIGNED], key="personnel_category"
        )

    st.divider()

    if emp_df.empty:
        st.info("No personnel currently enrolled in the database. Use the **Enroll New Employee** module to register personnel.")
        return

    filtered_df = emp_df.copy()
    if search_query:
        q = search_query.lower()
        # regex=False: characters such as "(" or "*" are matched literally.
        filtered_df = filtered_df[
            filtered_df["employee_id"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered_df["full_name"].astype(str).str.lower().str.contains(q, regex=False)
        ]
    if category_filter and category_filter != CATEGORY_ALL:
        filtered_df = filtered_df[filtered_df["category"] == category_filter]

    accounts = portal_accounts.PortalAccounts(db)
    account_states = accounts.states()
    filtered_df = filtered_df.assign(
        portal=filtered_df["employee_id"].map(lambda e: account_states.get(e, portal_accounts.STATE_NONE)))

    _section("Active Roster")
    for col in ("created_at", "updated_at"):  # the date is enough here (keeps the table on one screen)
        if col in filtered_df.columns:
            filtered_df[col] = filtered_df[col].astype(str).str[:10]
    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "employee_id": "Employee ID",
            "full_name": "Full Name",
            "category": "Category",
            "email": "Email",
            "contact_number": "Contact Number",
            "created_at": "Enrolled On",
            "updated_at": "Last Updated",
            "portal": "Portal Account",
        },
    )

    emp_choices = _employee_choices(emp_df.to_dict("records"))
    col_edit, col_del = st.columns([3, 2], gap="medium")

    with col_edit:
        _section("Edit Employee Details", first=True)
        edit_id = _choice_id(st.selectbox("Select Employee to Edit", options=emp_choices, key="edit_emp_select"))
        current = db.get_employee(edit_id) if edit_id else None
        if current:
            with st.form(f"edit_employee_{edit_id}"):
                new_name = st.text_input("Full Name", value=current["full_name"] or "")
                category_index = (
                    EMPLOYEE_CATEGORIES.index(current["category"])
                    if current["category"] in EMPLOYEE_CATEGORIES else None
                )
                new_category = st.selectbox(
                    "Category", EMPLOYEE_CATEGORIES, index=category_index, placeholder="Select a category",
                )
                new_email = st.text_input("Email (optional)", value=current["email"] or "")
                new_contact = st.text_input("Contact Number (optional)", value=current["contact_number"] or "")
                st.caption("The Employee ID cannot be changed. Saved changes are recorded in the Audit Log.")
                saved = st.form_submit_button("Save Changes", type="primary", use_container_width=True)

            if saved:
                changes = {"full_name": new_name, "email": new_email, "contact_number": new_contact}
                if new_category is not None:
                    changes["category"] = new_category
                try:
                    diff = db.update_employee(edit_id, changes, actor=DASHBOARD_ACTOR)
                    if diff:
                        st.session_state["personnel_flash"] = (
                            f"Saved {len(diff)} change(s) to {edit_id}: "
                            + ", ".join(FIELD_LABELS[f] for f in diff) + "."
                        )
                        st.rerun()
                    else:
                        st.info("No changes to save.")
                except (ValueError, KeyError) as e:
                    st.error(f"Could not save: {e}")

            _render_portal_account(accounts, edit_id)

    with col_del:
        _section("Deregister Employee", first=True)
        st.caption("Permanently remove an employee profile and facial embedding from the system.")

        selected_emp_del = st.selectbox("Select Employee to Deregister", options=emp_choices)

        if selected_emp_del:
            del_id = _choice_id(selected_emp_del)
            # One confirmation per employee: a tick never carries over to the
            # next person selected after a deletion.
            confirm_key = f"confirm_emp_del_{del_id}"
            confirm_del = st.checkbox(f"Confirm deletion of {del_id}", key=confirm_key)

            if st.button("🗑️ Delete Employee", type="primary", disabled=not confirm_del,
                         use_container_width=True, key="delete_employee"):
                success = db.delete_employee(del_id, actor=DASHBOARD_ACTOR)
                st.session_state.pop(confirm_key, None)
                if success:
                    st.session_state["personnel_flash"] = (
                        f"Employee {del_id} removed. Active roster will auto-sync with the kiosk."
                    )
                    st.rerun()
                else:
                    st.error(f"Failed to delete {del_id}. Record may have already been removed.")


def _changes_table(requested, current):
    rows = []
    for field, new_value in requested.items():
        rows.append({
            "Field": FIELD_LABELS.get(field, field),
            "Current": (current or {}).get(field) or "—",
            "Requested": new_value or "—",
        })
    return pd.DataFrame(rows)


def _summarize_changes(changes):
    return "; ".join(f"{FIELD_LABELS.get(f, f)} → {v or '—'}" for f, v in changes.items())


def render_tickets_view():
    inject_custom_css()
    _header(
        "Tickets",
        "Employee requests to change their details.",
        group="Monitoring",
    )
    _show_flash("tickets_flash")

    db = AttendanceDatabase()
    tickets = db.list_tickets()
    pending = [t for t in tickets if t["status"] == TICKET_PENDING]

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Pending", len(pending), border=True)
    with m2:
        st.metric("Approved", sum(t["status"] == TICKET_APPROVED for t in tickets), border=True)
    with m3:
        st.metric("Rejected", sum(t["status"] == TICKET_REJECTED for t in tickets), border=True)

    _section("Pending Requests")
    if not pending:
        st.info("No pending requests.")
    for i, ticket in enumerate(pending):
        tid = ticket["id"]
        current = db.get_employee(ticket["employee_id"])
        if i % 2 == 0:  # two cards per row: full-width cards were mostly empty on a desktop screen
            row = st.columns(2)
        with row[i % 2], st.container(border=True):
            # Names, IDs and reasons can come from employees (future portal), so they
            # are escaped: formatting characters or links in them are shown as text.
            st.markdown(
                f"**Ticket #{tid}** · {md_escape(ticket['employee_id'])} — "
                f"{md_escape(ticket.get('employee_name') or 'Unknown')}  \n"
                f"Submitted {md_escape(ticket['created_at'])} by {md_escape(ticket['submitted_by'])}"
            )
            st.dataframe(_changes_table(ticket["requested_changes"], current), hide_index=True,
                         use_container_width=True)
            if ticket["reason"]:
                st.caption(f"Reason: {md_escape(ticket['reason'])}")
            note = st.text_input("Decision note (optional)", key=f"ticket_note_{tid}")
            col_ok, col_no = st.columns(2)
            with col_ok:
                approve = st.button("Approve", key=f"ticket_approve_{tid}", type="primary", use_container_width=True)
            with col_no:
                reject = st.button("Reject", key=f"ticket_reject_{tid}", use_container_width=True)
            try:
                if approve:
                    diff = db.approve_ticket(tid, actor=DASHBOARD_ACTOR, note=note)
                    st.session_state["tickets_flash"] = (
                        f"Ticket #{tid} approved; {len(diff)} change(s) applied to {ticket['employee_id']}."
                    )
                    st.rerun()
                elif reject:
                    db.reject_ticket(tid, actor=DASHBOARD_ACTOR, note=note)
                    st.session_state["tickets_flash"] = f"Ticket #{tid} rejected; no details were changed."
                    st.rerun()
            except (ValueError, KeyError) as e:
                st.error(f"Ticket #{tid}: {e}")

    with st.expander("Log a change request on behalf of an employee"):
        st.caption(
            "Until the employee portal is available, requests received in person or by email "
            "can be logged here. They still need approval above."
        )
        employees = db.list_employees()
        if not employees:
            st.info("No employees are enrolled yet.")
        else:
            req_id = _choice_id(st.selectbox("Employee", _employee_choices(employees), key="new_ticket_employee"))
            current = db.get_employee(req_id) if req_id else None
            if current:
                with st.form(f"new_ticket_{req_id}", clear_on_submit=True):
                    req_name = st.text_input("Full Name", value=current["full_name"] or "")
                    category_index = (
                        EMPLOYEE_CATEGORIES.index(current["category"])
                        if current["category"] in EMPLOYEE_CATEGORIES else None
                    )
                    req_category = st.selectbox(
                        "Category", EMPLOYEE_CATEGORIES, index=category_index, placeholder="Select a category",
                    )
                    req_email = st.text_input("Email (optional)", value=current["email"] or "")
                    req_contact = st.text_input("Contact Number (optional)", value=current["contact_number"] or "")
                    req_reason = st.text_area("Reason for the change")
                    submitted = st.form_submit_button("Submit Request")
                if submitted:
                    requested = {"full_name": req_name, "email": req_email, "contact_number": req_contact}
                    if req_category is not None:
                        requested["category"] = req_category
                    try:
                        new_id = db.create_ticket(
                            req_id, requested, reason=req_reason,
                            submitted_by=f"{DASHBOARD_ACTOR}, on behalf of {req_id}",
                        )
                        st.session_state["tickets_flash"] = f"Ticket #{new_id} created and waiting for approval."
                        st.rerun()
                    except (ValueError, KeyError) as e:
                        st.error(f"Could not create the request: {e}")

    _section("History")
    resolved = [t for t in tickets if t["status"] != TICKET_PENDING]
    if not resolved:
        st.caption("No resolved tickets yet.")
    else:
        status_labels = {TICKET_APPROVED: "Approved", TICKET_REJECTED: "Rejected", TICKET_CANCELLED: "Cancelled"}
        st.dataframe(
            pd.DataFrame([{
                "Ticket": f"#{t['id']}",
                "Employee": f"{t['employee_id']} — {t.get('employee_name') or 'deleted'}",
                "Requested": _summarize_changes(t["requested_changes"]),
                "Status": status_labels.get(t["status"], t["status"]),
                "Decided By": t["resolved_by"],
                "Decided At": t["resolved_at"],
                "Note": t["resolution_note"] or "",
            } for t in resolved]),
            hide_index=True,
            use_container_width=True,
        )


def summarize_audit_details(action, details):
    """Short, readable description of an audit entry (never contains face data)."""
    if action == "EMPLOYEE_UPDATED":
        parts = [
            f"{FIELD_LABELS.get(f, f)}: {c.get('from') or '—'} → {c.get('to') or '—'}"
            for f, c in details.get("changes", {}).items()
        ]
        suffix = f" (ticket #{details['ticket_id']})" if details.get("ticket_id") else ""
        return "; ".join(parts) + suffix
    if action in ("EMPLOYEE_ENROLLED", "EMPLOYEE_RE_ENROLLED"):
        return "; ".join(f"{FIELD_LABELS.get(f, f)}: {v}" for f, v in details.items() if v)
    if action == "EMPLOYEE_DELETED":
        text = f"{details.get('full_name', '')} ({details.get('category') or 'no category'})"
        if details.get("cancelled_tickets"):
            text += f"; cancelled tickets {details['cancelled_tickets']}"
        return text
    if action == "TICKET_CREATED":
        return f"{details.get('employee_id')}: {_summarize_changes(details.get('requested_changes', {}))}"
    if action in ("TICKET_APPROVED", "TICKET_REJECTED"):
        note = f" · note: {details['note']}" if details.get("note") else ""
        return f"{details.get('employee_id')}{note}"
    return ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in details.items())


def render_audit_view():
    inject_custom_css()
    _header(
        "Audit Log",
        "Every change made in the system, newest first.",
        group="Records",
    )

    db = AttendanceDatabase()
    entries = db.list_audit_log()

    col_count, col_verify = st.columns([1, 2])
    with col_count:
        st.metric("Audit entries", len(entries), border=True)
    with col_verify:
        st.write("")
        if st.button("Verify integrity", icon=":material/verified_user:", use_container_width=True,
                     key="verify_audit"):
            intact, checked, broken = db.verify_audit_chain()
            if intact:
                st.success(f"Audit log intact: all {checked} entries verified.")
            else:
                st.error(
                    f"Audit log has been altered: the chain breaks at entry #{broken}. "
                    "Entries from that point on cannot be trusted."
                )

    if not entries:
        st.info("No audited changes yet.")
        return

    col_action, col_search = st.columns(2)
    with col_action:
        actions = sorted({e["action"] for e in entries})
        action_filter = st.selectbox(
            "Action", ["All actions", *actions],
            format_func=lambda a: AUDIT_ACTION_LABELS.get(a, a), key="audit_action",
        )
    with col_search:
        search = st.text_input("Search", placeholder="Employee ID, ticket or actor", key="audit_search")

    rows = []
    for entry in entries:
        if action_filter != "All actions" and entry["action"] != action_filter:
            continue
        summary = summarize_audit_details(entry["action"], entry["details"])
        haystack = f"{entry['target']} {entry['actor']} {summary}".lower()
        if search and search.strip().lower() not in haystack:
            continue
        rows.append({
            "When": entry["at"],
            "Who": entry["actor"],
            "Action": AUDIT_ACTION_LABELS.get(entry["action"], entry["action"]),
            "Target": entry["target"],
            "Details": summary,
        })
    st.caption(f"Showing {len(rows)} of {len(entries)} entries.")
    st.dataframe(pd.DataFrame(rows, columns=["When", "Who", "Action", "Target", "Details"]),
                 hide_index=True, use_container_width=True)


# ---------------------------------------------------------------- schedules

SCHEDULE_COLUMNS = ["Day", "Start", "End", "Label"]
SCHEDULE_CSV_EXAMPLE = (
    "employee_id,day,start,end,label,valid_from,valid_to\n"
    "DCCP-1001,Mon,07:30,08:50,IT 101 Room 204,2026-08-12,2026-12-20\n"
    "DCCP-1001,Mon,15:30,17:00,IT 205 Room 301,2026-08-12,2026-12-20\n"
    "DCCP-1001,Wed,07:30,08:50,IT 101 Room 204,2026-08-12,2026-12-20\n"
)


def _blocks_frame(blocks):
    return pd.DataFrame(
        [{"Day": schedule_rules.WEEKDAYS[b["weekday"]], "Start": schedule_rules.format_12h(b["start"]),
          "End": schedule_rules.format_12h(b["end"]), "Label": b.get("label") or ""} for b in blocks],
        columns=SCHEDULE_COLUMNS,
    )


def _blank(value):
    return value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == ""


def _frame_to_blocks(frame):
    """
    Editor rows -> (blocks, problems). Rows with no start, end or label are skipped. Each
    other row needs a day and 12-hour start and end times; rows that do not
    are listed in `problems` (row numbers as shown).
    """
    blocks, problems = [], []
    for number, row in enumerate(frame.to_dict("records"), start=1):
        if all(_blank(row.get(col)) for col in ("Start", "End", "Label")):
            continue  # an empty row (e.g. just added); its day alone does not count
        try:
            if _blank(row.get("Day")):
                raise ValueError("choose a day.")
            start = schedule_rules.parse_time_input(row.get("Start"))
            end = schedule_rules.parse_time_input(row.get("End"))
            if end <= start:
                raise ValueError("end time must be after the start time.")
        except ValueError as e:
            problems.append(f"Row {number}: {e}")
            continue
        blocks.append({"day": row["Day"], "start": start, "end": end,
                       "label": "" if _blank(row.get("Label")) else str(row["Label"]).strip()})
    return blocks, problems


# Field name -> frame column, for the row editor's widget keys.
_ROW_FIELDS = {"day": "Day", "start": "Start", "end": "End", "label": "Label"}


def _draft_rows(key):
    return st.session_state.get(f"{key}_rows", [])


def _load_draft(key, frame):
    """(Re)fills the editor's rows from the saved schedule; ids keep widget keys unique."""
    for row_id in _draft_rows(key):
        for field in _ROW_FIELDS:
            st.session_state.pop(f"{key}_{row_id}_{field}", None)
    next_id = st.session_state.get(f"{key}_next", 0)
    ids = []
    for record in frame.to_dict("records"):
        for field, col in _ROW_FIELDS.items():
            st.session_state[f"{key}_{next_id}_{field}"] = record.get(col) or ("Mon" if field == "day" else "")
        ids.append(next_id)
        next_id += 1
    st.session_state[f"{key}_rows"] = ids
    st.session_state[f"{key}_next"] = next_id
    st.session_state[f"{key}_source"] = _frame_signature(frame)


def _frame_signature(frame):
    return tuple(tuple(str(r.get(c) or "") for c in SCHEDULE_COLUMNS) for r in frame.to_dict("records"))


def _draft_frame(key):
    return pd.DataFrame(
        [{col: st.session_state.get(f"{key}_{row_id}_{field}") for field, col in _ROW_FIELDS.items()}
         for row_id in _draft_rows(key)],
        columns=SCHEDULE_COLUMNS,
    )


def _delete_row(key, row_id):
    st.session_state[f"{key}_rows"] = [r for r in _draft_rows(key) if r != row_id]
    for field in _ROW_FIELDS:
        st.session_state.pop(f"{key}_{row_id}_{field}", None)


def _add_row(key):
    row_id = st.session_state.get(f"{key}_next", 0)
    rows = _draft_rows(key)
    last_day = st.session_state.get(f"{key}_{rows[-1]}_day") if rows else None
    st.session_state[f"{key}_{row_id}_day"] = last_day or "Mon"
    for field in ("start", "end", "label"):
        st.session_state[f"{key}_{row_id}_{field}"] = ""
    st.session_state[f"{key}_rows"] = rows + [row_id]
    st.session_state[f"{key}_next"] = row_id + 1


def _schedule_editor(frame, key):
    """
    Schedule rows (Day, Start, End, Label) with a trash button on each row and
    an Add block button. Edits stay in this browser session until saved.
    Returns (blocks, problems) for the current rows.
    """
    if f"{key}_rows" not in st.session_state or st.session_state.get(f"{key}_source") != _frame_signature(frame):
        _load_draft(key, frame)

    st.caption("Type times as 12-hour, e.g. **7:30 AM** or **3:30 PM**. Changes are kept until you save.")
    widths = [1.1, 1.2, 1.2, 3, 0.5]
    head = st.columns(widths)
    for col, title in zip(head, ["Day", "Start", "End", "Label (subject, room, ...)", ""]):
        col.markdown(f"**{title}**" if title else "")
    for row_id in _draft_rows(key):
        c_day, c_start, c_end, c_label, c_del = st.columns(widths, vertical_alignment="center")
        c_day.selectbox("Day", schedule_rules.WEEKDAYS, key=f"{key}_{row_id}_day", label_visibility="collapsed")
        c_start.text_input("Start", key=f"{key}_{row_id}_start", placeholder="7:30 AM",
                           label_visibility="collapsed")
        c_end.text_input("End", key=f"{key}_{row_id}_end", placeholder="8:50 AM", label_visibility="collapsed")
        c_label.text_input("Label", key=f"{key}_{row_id}_label", placeholder="e.g. IT 101, Room 204",
                           label_visibility="collapsed")
        c_del.button("", icon=":material/delete:", key=f"{key}_{row_id}_delete", help="Delete this block",
                     on_click=_delete_row, args=(key, row_id), use_container_width=True)
    if not _draft_rows(key):
        st.caption("No blocks. Add one below.")

    col_add, col_discard, _ = st.columns([1, 1, 3])
    col_add.button("Add block", icon=":material/add:", key=f"{key}_add", on_click=_add_row, args=(key,),
                   use_container_width=True)
    draft = _draft_frame(key)
    changed = _frame_signature(draft) != st.session_state.get(f"{key}_source")
    if changed:
        col_discard.button("Discard changes", key=f"{key}_discard", on_click=_load_draft, args=(key, frame),
                           use_container_width=True)
        st.caption("You have unsaved changes.")

    blocks, problems = _frame_to_blocks(draft)
    for problem in problems:
        st.warning(problem)
    return blocks, problems


def _render_week_calendar(blocks):
    """Weekly calendar of the blocks in the editor (including unsaved edits); today is highlighted."""
    st.markdown("**Weekly view**")
    st.html(week_calendar_html(blocks, today_weekday=datetime.now().weekday()))
    st.caption("Shows the table below, including changes not saved yet. Today is highlighted.")


def render_schedules_view():
    inject_custom_css()
    _header(
        "Schedules",
        "Weekly class and work schedules.",
        group="Personnel",
    )
    _show_flash("schedules_flash")
    st.caption(
        "Blocks labelled SAMPLE are placeholders. Replace them with DCCP's actual schedules "
        "(edit below or import a CSV)."
    )

    db = AttendanceDatabase()
    rows = db.list_schedule_rows()
    employees = db.list_employees()

    tab_emp, tab_tpl, tab_csv = st.tabs(["Employee schedules", "Category templates", "Import CSV"])

    with tab_emp:
        if not employees:
            st.info("No employees are enrolled yet.")
        else:
            emp_id = _choice_id(st.selectbox("Employee", _employee_choices(employees), key="schedule_employee"))
            emp = db.get_employee(emp_id) if emp_id else None
            if emp:
                own = [r for r in rows if r["owner_type"] == schedule_rules.OWNER_EMPLOYEE and r["owner_id"] == emp_id]
                template = [r for r in rows if r["owner_type"] == schedule_rules.OWNER_TEMPLATE
                            and r["owner_id"] == emp["category"]]
                if own:
                    period = (f"{own[0]['valid_from'] or 'start'} to {own[0]['valid_to'] or 'no end date'}")
                    st.success(f"{emp_id} has their own schedule ({len(own)} blocks), valid {period}.")
                elif emp["category"]:
                    st.info(f"{emp_id} follows the **{md_escape(emp['category'])}** template. Edit below and save "
                            "to give them their own schedule.")
                else:
                    st.warning(f"{emp_id} has no category, so no template applies. Set their category in "
                               "Manage Personnel or give them their own schedule here.")
                calendar_slot = st.container()
                st.markdown("**Edit blocks**")
                blocks, problems = _schedule_editor(_blocks_frame(own or template), key=f"schedule_editor_{emp_id}")
                with calendar_slot:
                    _render_week_calendar(blocks)
                col_from, col_to = st.columns(2)
                with col_from:
                    valid_from = st.date_input("Valid from (optional, e.g. semester start)",
                                               value=pd.to_datetime(own[0]["valid_from"]).date()
                                               if own and own[0]["valid_from"] else None,
                                               key=f"schedule_from_{emp_id}")
                with col_to:
                    valid_to = st.date_input("Valid to (optional, e.g. semester end)",
                                             value=pd.to_datetime(own[0]["valid_to"]).date()
                                             if own and own[0]["valid_to"] else None,
                                             key=f"schedule_to_{emp_id}")
                col_save, col_clear = st.columns(2)
                with col_save:
                    if st.button("Save as this employee's schedule", type="primary", use_container_width=True,
                                 key=f"schedule_save_{emp_id}"):
                        try:
                            if problems:
                                raise ValueError("fix the rows listed above first.")
                            db.save_employee_schedule(
                                emp_id, blocks,
                                valid_from.isoformat() if valid_from else None,
                                valid_to.isoformat() if valid_to else None,
                                actor=DASHBOARD_ACTOR,
                            )
                            st.session_state["schedules_flash"] = f"Saved {emp_id}'s schedule."
                            st.rerun()
                        except (ValueError, KeyError) as e:
                            st.error(f"Could not save: {e}")
                with col_clear:
                    if own and st.button("Remove own schedule (use category template)", use_container_width=True,
                                         key=f"schedule_clear_{emp_id}"):
                        db.clear_employee_schedule(emp_id, actor=DASHBOARD_ACTOR)
                        st.session_state["schedules_flash"] = f"{emp_id} now follows the category template."
                        st.rerun()

    with tab_tpl:
        category = st.selectbox("Category", EMPLOYEE_CATEGORIES, key="schedule_template_category")
        template = [r for r in rows if r["owner_type"] == schedule_rules.OWNER_TEMPLATE and r["owner_id"] == category]
        st.caption("Applies to every employee in this category who has no schedule of their own.")
        calendar_slot = st.container()
        st.markdown("**Edit blocks**")
        tpl_blocks, tpl_problems = _schedule_editor(_blocks_frame(template), key=f"template_editor_{category}")
        with calendar_slot:
            _render_week_calendar(tpl_blocks)
        if st.button("Save template", type="primary", key=f"template_save_{category}"):
            try:
                if tpl_problems:
                    raise ValueError("fix the rows listed above first.")
                db.save_template(category, tpl_blocks, actor=DASHBOARD_ACTOR)
                st.session_state["schedules_flash"] = f"Saved the {category} template."
                st.rerun()
            except ValueError as e:
                st.error(f"Could not save: {e}")

    with tab_csv:
        st.markdown(
            "Upload a CSV with one row per class or work block. Columns: **employee_id, day, start, end**, "
            "and optional **label, valid_from, valid_to** (YYYY-MM-DD). Times can be 24-hour (15:30) or 12-hour (3:30 PM). Each "
            "employee in the file gets their schedule replaced by their rows."
        )
        st.code(SCHEDULE_CSV_EXAMPLE, language="csv")
        st.download_button("Download example CSV", SCHEDULE_CSV_EXAMPLE.encode("utf-8"),
                           file_name="schedule_import_example.csv", mime="text/csv")
        upload = st.file_uploader("Schedule CSV", type=["csv"], key="schedule_csv")
        if upload is not None and st.button("Import schedules", type="primary", key="schedule_import"):
            imported, errors = db.import_schedules_csv(upload.getvalue().decode("utf-8", errors="replace"),
                                                       actor=DASHBOARD_ACTOR)
            if imported:
                st.success(f"Imported schedules for {imported} employee(s).")
            for err in errors:
                st.error(err)


def render_dtr_view():
    inject_custom_css()
    _header(
        "Daily Time Record",
        "Monthly time record per employee.",
        group="Records",
    )
    employees = export_utils.fetch_enrolled_employees()
    if employees.empty:
        st.info("No employees are enrolled yet.")
        return

    today = datetime.now().date()
    col_emp, col_month, col_year = st.columns([2, 1, 1])
    with col_emp:
        emp_id = _choice_id(st.selectbox("Employee", _employee_choices(employees.to_dict("records")), key="dtr_employee"))
    months = ["January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December"]
    with col_month:
        month_name = st.selectbox("Month", months, index=today.month - 1, key="dtr_month")
    with col_year:
        years = list(range(today.year, today.year - 5, -1))
        year = st.selectbox("Year", years, index=0, key="dtr_year")
    month = months.index(month_name) + 1

    db = AttendanceDatabase()
    emp_row = employees[employees["employee_id"] == emp_id]
    first = datetime(year, month, 1).date()
    last = (datetime(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)).date()
    sessions = analytics.sessions_from_logs(export_utils.fetch_attendance_logs())
    days_off = DaysOff(db).days_off_map(first, last)
    compliance = analytics.schedule_compliance(sessions, emp_row, db.list_schedule_rows(), first, min(last, today),
                                               days_off=days_off)
    dtr = analytics.daily_time_record(sessions, compliance, emp_id, year, month, days_off=days_off)

    emp = emp_row.iloc[0]
    source, _ = db.effective_schedule(emp_id, min(last, today))
    source_text = {"custom": "own schedule", "template": f"{emp['category']} template", "none": "no schedule"}[source]
    st.markdown(f"**{md_escape(emp['full_name'])}** ({md_escape(emp_id)}) · {md_escape(emp['category'])} · "
                f"{month_name} {year} · schedule: {md_escape(source_text)}")
    total_minutes = float(compliance["minutes_late"].sum() + compliance["minutes_undertime"].sum()) if not compliance.empty else 0.0
    days = analytics.dtr_day_statuses(sessions, compliance, emp.to_dict(), db.list_schedule_rows(),
                                      year, month, today, days_off=days_off)
    counts = analytics.dtr_status_counts(days)
    absent_days = counts.get(analytics.DAY_ABSENT, 0) + counts.get(analytics.DAY_PART_ABSENT, 0)
    summary = [f"{counts.get(analytics.DAY_ON_TIME, 0)} on time",
               f"{counts.get(analytics.DAY_ISSUE, 0)} late or left early",
               f"{absent_days} absent",
               f"{counts.get(analytics.DAY_NO_TIME_OUT, 0)} forgot to time out"]
    if counts.get(analytics.DAY_UNSCHEDULED):
        summary.append(f"{counts[analytics.DAY_UNSCHEDULED]} attended without a schedule")
    if counts.get(analytics.DAY_LEAVE):
        summary.append(f"{counts[analytics.DAY_LEAVE]} on leave")
    if counts.get(analytics.DAY_HOLIDAY):
        summary.append(f"{counts[analytics.DAY_HOLIDAY]} holiday(s)")
    _section("Month at a glance")
    st.markdown(" · ".join(f"**{part}**" for part in summary))
    st.html(month_calendar_html(days, year, month, today=today))
    st.caption("Colours compare each day's scans with that day's schedule (own schedule, or the category "
               "template). Hover over a day for each class or work block and the in/out times.")

    _section("Daily Time Record")
    st.caption(f"Total undertime this month: {int(total_minutes // 60)} h {int(round(total_minutes % 60))} min. "
               "AM = sessions starting before 12:00 noon; PM = from 12:00 noon. Times are 12-hour. "
               f"{analytics.MANUAL_MARK} = entered by HR (attendance correction).")
    st.dataframe(dtr, hide_index=True, use_container_width=True)
    if st.button("Fix a missed scan or time-out", icon=":material/edit_calendar:", key="dtr_fix"):
        st.session_state["fix_employee"] = f"{emp_id} — {emp['full_name']}"
        st.session_state.current_view = "Attendance Corrections"
        st.rerun()
    emp_name = emp_row.iloc[0]["full_name"] if not emp_row.empty else emp_id
    _locked_downloads(dtr, f"DTR_{emp_id}_{year}-{month:02d}", f"Daily Time Record – {month_name} {year}",
                      f"{emp_name} ({emp_id})", key="dtr_download")
    st.caption("To print, use the browser's Print (Ctrl+P).")


# Analytics charts are static (no scroll-zoom), so scrolling the page over a
# chart scrolls the page. Hovering still shows tooltips.

def _line_by_category(wide, value_title, series_title="Category", y_domain=None):
    import altair as alt

    long = wide.reset_index().melt(id_vars="date", var_name=series_title, value_name=value_title)
    long["date"] = pd.to_datetime(long["date"])
    y_scale = alt.Scale(domain=y_domain) if y_domain else alt.Undefined
    return (
        alt.Chart(long)
        .mark_line(point=True)
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y(f"{value_title}:Q", title=value_title, scale=y_scale),
            color=alt.Color(f"{series_title}:N", legend=alt.Legend(orient="bottom")),
            tooltip=[alt.Tooltip("date:T"), series_title, alt.Tooltip(f"{value_title}:Q")],
        )
        .properties(height=280)
    )


def _delta(current, previous, unit=""):
    """Metric delta text versus the previous period, or None when either side is missing."""
    if current is None or previous is None:
        return None
    return f"{current - previous:+.1f}{unit}"


def _fmt(value, unit="", digits=1):
    return "—" if value is None else f"{value:.{digits}f}{unit}"


# Same meanings as the Daily Time Record calendar and the portal: green on
# time, amber/orange late or left early, purple forgot to time out, red absent.
RESULT_COLOR_DOMAIN = ["On time", "Late", "Undertime", "Missing time-out", "Absent"]
RESULT_COLOR_RANGE = ["#16a34a", "#d97706", "#c2410c", "#9333ea", "#dc2626"]


def _bar(df, x, y, x_title=None, y_title=None, x_type="N", color=None, stack_field=None,
         color_domain=None, color_range=None):
    import altair as alt

    is_discrete = x_type in ("N", "O")
    n_bars = int(df[x].nunique()) if is_discrete and x in df.columns and not df.empty else 0
    x_axis = (
        alt.Axis(labelAngle=0, labelLimit=180, labelOverlap=False, labelPadding=8)
        if is_discrete else alt.Axis()
    )
    x_scale = alt.Scale(paddingInner=0.35, paddingOuter=0.25) if is_discrete else alt.Undefined

    enc = {
        "x": alt.X(f"{x}:{x_type}", title=x_title, sort=None, axis=x_axis, scale=x_scale),
        "y": alt.Y(f"{y}:Q", title=y_title or y),
        "tooltip": [x, y] + ([stack_field] if stack_field and stack_field != x else []),
    }
    if stack_field:
        if color_domain and color_range:
            scale = alt.Scale(domain=color_domain, range=color_range)
        elif stack_field == "Result":
            present = [r for r in RESULT_COLOR_DOMAIN if stack_field in df.columns and r in set(df[stack_field])]
            palette = [RESULT_COLOR_RANGE[RESULT_COLOR_DOMAIN.index(r)] for r in present]
            scale = alt.Scale(domain=present, range=palette) if present else alt.Undefined
        else:
            scale = alt.Undefined
        enc["color"] = alt.Color(
            f"{stack_field}:N",
            scale=scale,
            legend=alt.Legend(orient="bottom", title=None),
        )

    # Keep bars proportionate on wide monitors when there are only a few categories
    bar_kwargs = {"cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4}
    if is_discrete and 0 < n_bars <= 8:
        bar_kwargs["size"] = 68 if n_bars <= 4 else 48
    if color and not stack_field:
        bar_kwargs["color"] = color
    return alt.Chart(df).mark_bar(**bar_kwargs).encode(**enc).properties(height=300)


def _heatmap_chart(heat):
    import altair as alt

    return (
        alt.Chart(heat)
        .mark_rect()
        .encode(
            x=alt.X("hour:O", title="Hour of arrival"),
            y=alt.Y("weekday:O", title=None, sort=analytics.WEEKDAYS),
            color=alt.Color("arrivals:Q", title="Arrivals", scale=alt.Scale(scheme="blues")),
            tooltip=["weekday", "hour", "arrivals"],
        )
        .properties(height=240)
    )


def render_analytics_view():
    inject_custom_css()
    _header(
        "Analytics",
        "Attendance, punctuality and security trends.",
        group="Records",
    )

    logs = export_utils.fetch_attendance_logs()
    employees = export_utils.fetch_enrolled_employees()
    if logs.empty:
        st.info("No attendance data yet. Analytics appear once employees start scanning in.")
        return

    today = datetime.now().date()
    col_range, col_cat = st.columns([2, 1])
    with col_range:
        date_range = st.date_input("Date range", value=(today - timedelta(days=29), today), key="analytics_range")
    with col_cat:
        category = st.selectbox("Category", [CATEGORY_ALL, *EMPLOYEE_CATEGORIES], key="analytics_category")
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start, end = date_range
    else:
        start = end = date_range[0] if isinstance(date_range, (list, tuple)) and date_range else today
    category_filter = None if category == CATEGORY_ALL else category

    with st.expander("Schedule rules"):
        st.caption(
            "Late, undertime and absences are measured against each employee's schedule (Personnel → "
            "Schedules). Arrivals within the grace period after a block starts are on time; departures "
            "within the grace period before it ends are not undertime."
        )
        grace = st.number_input("Grace period (minutes)", min_value=0, max_value=120,
                                value=schedule_rules.DEFAULT_GRACE_MINUTES, step=5, key="analytics_grace")

    daily = analytics.daily_attendance(logs)
    in_range = analytics.filter_range(daily, start, end, category_filter)
    today_rows = analytics.filter_range(daily, today, today, category_filter)
    scoped_logs = logs if category_filter is None else logs[logs["category"] == category_filter]
    enrolled = employees if category_filter is None or employees.empty else employees[employees["category"] == category_filter]
    blocked_range = analytics.blocked_per_day(scoped_logs, start, end)

    sessions = analytics.sessions_from_logs(logs)
    schedule_rows = AttendanceDatabase().list_schedule_rows()
    # The equally long period just before, for "compared with" deltas.
    prev_start, prev_end = analytics.previous_period(start, end)
    # Holidays and approved leave from the earliest day used below (forecast
    # history) to a week ahead (forecast).
    days_off = DaysOff().days_off_map(min(prev_start, today - timedelta(days=59)),
                                      max(end, today + timedelta(days=7)))
    compliance = analytics.schedule_compliance(
        sessions, enrolled, schedule_rows, start, min(end, today), grace_minutes=int(grace), days_off=days_off,
    )
    prev_compliance = analytics.schedule_compliance(
        sessions, enrolled, schedule_rows, prev_start, min(prev_end, today), grace_minutes=int(grace),
        days_off=days_off,
    )
    period = analytics.period_kpis(compliance, in_range)
    prev = analytics.period_kpis(prev_compliance, analytics.filter_range(daily, prev_start, prev_end, category_filter))
    late_today = compliance[(compliance["date"] == today) & compliance["result"].str.contains("Late")] \
        if not compliance.empty else compliance
    kpi = analytics.summary_kpis(today_rows, len(enrolled), int(blocked_range["Blocked attempts"].sum()))
    kpi["late"] = late_today["employee_id"].nunique() if not late_today.empty else 0

    _label("Today")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Present today", f"{kpi['present']} of {kpi['enrolled']}", border=True,
                  help="Employees with a passed time-in today, out of those currently enrolled.")
    with k2:
        rate = "—" if kpi["attendance_rate"] is None else f"{kpi['attendance_rate']:.0f}%"
        st.metric("Attendance rate today", rate, border=True)
    with k3:
        st.metric("Late today", kpi["late"], border=True,
                  help="Employees who arrived after a scheduled block's start plus the grace period today.")
    with k4:
        st.metric("Blocked attempts (range)", kpi["blocked"], border=True,
                  help="Liveness checks that did not pass in the selected date range.")

    days = (end - start).days + 1
    _label("Selected range")
    st.caption(f"{start:%b %d} – {end:%b %d, %Y}, compared with the previous {days} day(s) "
               f"({prev_start:%b %d} – {prev_end:%b %d}).")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.metric("Attendance (range)", _fmt(period["attendance_pct"], "%"), border=True,
                  delta=_delta(period["attendance_pct"], prev["attendance_pct"], " pts"),
                  help="Share of finished scheduled blocks (classes or work blocks) the employee attended.")
    with p2:
        st.metric("On time (range)", _fmt(period["on_time_pct"], "%"), border=True,
                  delta=_delta(period["on_time_pct"], prev["on_time_pct"], " pts"),
                  help="Share of scheduled blocks with no late arrival, undertime or missing time-out.")
    with p3:
        st.metric("Avg hours per day", _fmt(period["avg_hours"], " h", 2), border=True,
                  delta=_delta(period["avg_hours"], prev["avg_hours"], " h"),
                  help="Average of the sum of sessions per person per day (days with a time-out only).")
    with p4:
        st.metric("Undertime (range)", _fmt(period["undertime_hours"], " h"), border=True,
                  delta=_delta(period["undertime_hours"], prev["undertime_hours"], " h"), delta_color="inverse",
                  help="Total time employees left scheduled blocks early.")

    tab_att, tab_punct, tab_emp, tab_hours, tab_sec, tab_follow, tab_pred = st.tabs(
        ["Attendance", "Schedule compliance", "Employees", "Hours worked", "Security", "Follow-up", "Predictive"]
    )

    with tab_att:
        _section("Attendance and on-time rate per day", first=True)
        rates = analytics.compliance_trend(compliance)
        if rates.empty:
            st.caption("No finished scheduled blocks in the selected range.")
        else:
            st.altair_chart(_line_by_category(rates, "Percent", series_title="Measure", y_domain=[0, 100]),
                            use_container_width=True)
        _section("People present per day")
        trend = analytics.presence_trend(in_range, start, end)
        if trend.empty or trend.shape[1] == 0:
            st.caption("No arrivals in the selected range.")
        else:
            st.altair_chart(_line_by_category(trend, "People present"), use_container_width=True)
        _section("Busiest arrival times")
        heat = analytics.arrival_heatmap(in_range)
        if heat.empty:
            st.caption("No arrivals in the selected range.")
        else:
            st.altair_chart(_heatmap_chart(heat), use_container_width=True)

    with tab_punct:
        _section("Scheduled blocks by result, per category", first=True)
        st.caption("Each class or work block that has ended, compared with the employee's sessions.")
        summary = analytics.compliance_summary(compliance)
        if summary.empty:
            st.caption("No finished scheduled blocks in the selected range.")
        else:
            stacked = summary[["On time", "Late", "Undertime", "Missing time-out", "Absent"]].reset_index().melt(
                id_vars="category", var_name="Result", value_name="Blocks")
            st.altair_chart(_bar(stacked, "category", "Blocks", x_title=None, stack_field="Result"),
                            use_container_width=True)
            st.dataframe(summary, use_container_width=True)
        _section("Blocks needing attention")
        flagged = compliance[compliance["result"] != analytics.RESULT_ON_TIME] if not compliance.empty else compliance
        st.dataframe(
            flagged.sort_values(["date", "employee_id"], ascending=[False, True]) if not flagged.empty else flagged,
            hide_index=True, use_container_width=True,
            column_config={"date": "Date", "employee_id": "Employee ID", "full_name": "Name", "category": "Category",
                           "block": "Block", "scheduled": "Scheduled", "time_in": "Time in", "time_out": "Time out",
                           "minutes_late": "Min late", "minutes_undertime": "Min undertime", "result": "Result"},
        )
        st.download_button(
            "Download schedule compliance (CSV)",
            data=export_utils.convert_df_to_csv(compliance) if not compliance.empty else b"",
            file_name=f"schedule_compliance_{start:%Y%m%d}-{end:%Y%m%d}.csv", mime="text/csv",
            disabled=compliance.empty, key="analytics_compliance_csv",
        )
        _section("Issues by weekday")
        st.caption("Shows recurring patterns, for example more late arrivals on Mondays.")
        pattern = analytics.weekday_pattern(compliance)
        if pattern.empty or pattern["Blocks"].sum() == 0:
            st.caption("No late arrivals, undertime, missing time-outs or absences in the selected range.")
        else:
            st.altair_chart(_bar(pattern, "weekday", "Blocks", x_title=None, stack_field="Result"),
                            use_container_width=True)
        _section("Arrival time distribution")
        hist = analytics.arrival_histogram(in_range).reset_index(names="Hour")
        if not hist.empty:
            st.altair_chart(_bar(hist, "Hour", "Arrivals", x_title="Hour of first arrival", color="#2563eb"),
                            use_container_width=True)

    with tab_emp:
        _section("Employee scorecard", first=True)
        st.caption("One row per employee for the selected range, lowest on-time rate first.")
        scorecard = analytics.employee_scorecard(compliance, in_range)
        if scorecard.empty:
            st.caption("No scheduled blocks or attendance in the selected range.")
        else:
            st.dataframe(
                scorecard, hide_index=True, use_container_width=True,
                column_config={
                    "Attendance %": st.column_config.ProgressColumn("Attendance %", min_value=0, max_value=100,
                                                                    format="%.0f%%", width="small"),
                    "On-time %": st.column_config.ProgressColumn("On-time %", min_value=0, max_value=100,
                                                                 format="%.0f%%", width="small"),
                },
            )
            st.download_button(
                "Download scorecard (CSV)", data=export_utils.convert_df_to_csv(scorecard),
                file_name=f"employee_scorecard_{start:%Y%m%d}-{end:%Y%m%d}.csv", mime="text/csv",
                key="analytics_scorecard_csv",
            )

            _section("Employee detail")
            labels = {f"{r['Employee ID']} — {r['Name']}": r["Employee ID"] for r in scorecard.to_dict("records")}
            choice = st.selectbox("Employee", list(labels), key="analytics_employee")
            emp_id = labels.get(choice)
            if emp_id is not None:
                emp_comp = compliance[compliance["employee_id"] == emp_id] if not compliance.empty else compliance
                emp_prev = prev_compliance[prev_compliance["employee_id"] == emp_id] \
                    if not prev_compliance.empty else prev_compliance
                emp_days = in_range[in_range["employee_id"] == emp_id]
                emp_now = analytics.period_kpis(emp_comp, emp_days)
                prev_days = analytics.filter_range(daily, prev_start, prev_end, category_filter)
                emp_before = analytics.period_kpis(emp_prev, prev_days[prev_days["employee_id"] == emp_id])
                e1, e2, e3, e4 = st.columns(4)
                with e1:
                    st.metric("Attendance", _fmt(emp_now["attendance_pct"], "%"), border=True,
                              delta=_delta(emp_now["attendance_pct"], emp_before["attendance_pct"], " pts"))
                with e2:
                    st.metric("On time", _fmt(emp_now["on_time_pct"], "%"), border=True,
                              delta=_delta(emp_now["on_time_pct"], emp_before["on_time_pct"], " pts"))
                with e3:
                    st.metric("Avg minutes late", _fmt(emp_now["avg_minutes_late"], " min"), border=True,
                              help="Average over late blocks only.")
                with e4:
                    st.metric("Avg hours per day", _fmt(emp_now["avg_hours"], " h", 2), border=True)
                emp_rates = analytics.compliance_trend(emp_comp)
                if not emp_rates.empty:
                    st.altair_chart(_line_by_category(emp_rates, "Percent", series_title="Measure",
                                                      y_domain=[0, 100]), use_container_width=True)
                flagged_emp = emp_comp[emp_comp["result"] != analytics.RESULT_ON_TIME] \
                    if not emp_comp.empty else emp_comp
                if flagged_emp.empty:
                    st.caption("No issues for this employee in the selected range.")
                else:
                    st.dataframe(
                        flagged_emp.drop(columns=["employee_id", "full_name", "category"])
                        .sort_values("date", ascending=False),
                        hide_index=True, use_container_width=True,
                        column_config={"date": "Date", "block": "Block", "scheduled": "Scheduled",
                                       "time_in": "Time in", "time_out": "Time out", "minutes_late": "Min late",
                                       "minutes_undertime": "Min undertime", "result": "Result"},
                    )

    with tab_hours:
        _section("Hours worked by category", first=True)
        st.caption("Sum of each time-in to time-out session, so time away between classes is not counted. "
                   "Sessions without a time-out are not counted.")
        hours = analytics.hours_by_category(in_range)
        if hours.empty:
            st.caption("No completed days (with a time-out) in the selected range.")
        else:
            st.altair_chart(_bar(hours.reset_index(), "category", "Average hours", x_title=None, color="#2563eb"),
                            use_container_width=True)
            st.dataframe(hours, use_container_width=True)

    with tab_sec:
        _section("Blocked attempts per day", first=True)
        blocked_chart = blocked_range.reset_index()
        blocked_chart["date"] = pd.to_datetime(blocked_chart["date"])
        st.altair_chart(_bar(blocked_chart, "date", "Blocked attempts", x_type="T", color="#b91c1c"),
                        use_container_width=True)
        _section("Most blocked attempts")
        st.dataframe(analytics.top_blocked(scoped_logs, start, end), hide_index=True, use_container_width=True)
        st.caption("A blocked attempt means the liveness check did not pass; it is not necessarily a confirmed spoof.")

    with tab_follow:
        _section("Most late arrivals", first=True)
        late_blocks = compliance[compliance["result"].str.contains("Late")] if not compliance.empty else compliance
        if late_blocks.empty:
            st.caption("No late arrivals in the selected range.")
        else:
            top = (late_blocks.groupby(["employee_id", "full_name", "category"])["minutes_late"]
                   .agg(["count", "mean"]).sort_values("count", ascending=False).head(10).reset_index())
            top.columns = ["Employee ID", "Name", "Category", "Late blocks", "Avg minutes late"]
            top["Avg minutes late"] = top["Avg minutes late"].round(1)
            st.dataframe(top, hide_index=True, use_container_width=True)
        _section("Missing time-outs")
        st.caption("Past days where someone timed in but never timed out.")
        st.dataframe(analytics.missing_time_outs(in_range, today), hide_index=True, use_container_width=True)

    with tab_pred:
        hist_start = min(start, today - timedelta(days=59))
        hist_compliance = (
            compliance
            if hist_start == start and end >= today
            else analytics.schedule_compliance(
                sessions, enrolled, schedule_rows, hist_start, today, grace_minutes=int(grace), days_off=days_off,
            )
        )
        model_info = predictive.fit_lateness_model(hist_compliance)
        retention_df = predictive.retention_risk_table(hist_compliance, enrolled)
        upcoming_df = (
            predictive.predict_upcoming_lateness(
                model_info, hist_compliance, enrolled, schedule_rows, from_date=today, horizon_days=7,
                days_off=days_off,
            )
            if model_info["trained"] else pd.DataFrame(columns=predictive.UPCOMING_COLUMNS)
        )

        flagged_staff = (
            int(retention_df["Priority"].isin([predictive.RISK_HIGH, predictive.RISK_MODERATE]).sum())
            if not retention_df.empty else 0
        )

        if model_info["trained"]:
            m = model_info["metrics"]
            likely_late_count = (
                int((upcoming_df["Chance of arriving late"] >= 50.0).sum())
                if not upcoming_df.empty else 0
            )
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Past shifts reviewed", model_info["sample_size"], border=True,
                          help="Completed classes and work shifts used to learn attendance habits.")
            with m2:
                st.metric("Forecast reliability", m["reliability"], border=True,
                          help="How well the forecast tells shifts that turned out late apart from on-time ones "
                               f"({m['evaluation']}). Good: it ranks risk well. Weak: no better than a guess, "
                               "so treat the percentages as rough.")
            with m3:
                st.metric("Likely late (next 7 days)", likely_late_count, border=True,
                          help="Upcoming classes or shifts with at least a 50% chance of starting late.")
            with m4:
                st.metric("Staff needing check-in", flagged_staff, border=True,
                          help="Employees rated Moderate or High priority on the attendance watchlist below.")

        _section("Upcoming classes & shifts: chance of arriving late (next 7 days)", first=not model_info["trained"])
        st.caption(
            "Estimates how likely each upcoming class or shift is to start late, based on the employee's "
            "past attendance habits, start time, and day of the week."
        )
        if not model_info["trained"]:
            st.caption(model_info["reason"])
        else:
            if model_info["metrics"]["reliability"] == predictive.RELIABILITY_WEAK:
                st.warning("The forecast is not reliable yet for this data (no better than a guess on recent "
                           "shifts). Treat the percentages below as rough until more attendance is recorded.")
            if upcoming_df.empty:
                st.caption("No upcoming scheduled classes or shifts in the next 7 days for the selected category.")
            else:
                st.dataframe(
                    upcoming_df.drop(columns=["Category"]),  # filtered above; still in the CSV
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "Chance of arriving late": st.column_config.ProgressColumn(
                            "Chance of arriving late", min_value=0, max_value=100, format="%.0f%%", width="small"
                        ),
                        "Main reason": st.column_config.TextColumn(width="large"),
                    },
                )
                st.download_button(
                    "Download lateness forecast (CSV)",
                    data=export_utils.convert_df_to_csv(upcoming_df),
                    file_name=f"lateness_forecast_{today:%Y%m%d}.csv",
                    mime="text/csv",
                    key="analytics_lateness_forecast_csv",
                )

            _section("What makes late arrivals more likely")
            st.caption(
                "Shows which factors matter most across past shifts. Amber bars mean a higher chance of "
                "arriving late; green bars mean people are more likely to arrive on time."
            )
            drivers_df = model_info["drivers"]
            st.altair_chart(
                _bar(
                    drivers_df,
                    "Factor",
                    "Influence %",
                    x_title=None,
                    y_title="Share of influence (%)",
                    stack_field="Effect",
                    color_domain=[
                        predictive.EFFECT_INCREASES,
                        predictive.EFFECT_REDUCES,
                        predictive.EFFECT_NEUTRAL,
                    ],
                    color_range=["#d97706", "#16a34a", "#64748b"],
                ),
                use_container_width=True,
            )
            st.dataframe(drivers_df, hide_index=True, use_container_width=True)

        _section("Employees who may need a check-in")
        st.caption(
            "Highlights staff with missed shifts, frequent late arrivals, or a slipping recent pattern so HR "
            "can check in early. Based on attendance habits only (not resignation records)."
        )
        if retention_df.empty:
            st.caption("No enrolled employees in the selected category.")
        else:
            st.dataframe(
                retention_df.drop(columns=["Category"]),  # filtered above; still in the CSV
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Attention score": st.column_config.ProgressColumn(
                        "Attention score", min_value=0, max_value=100, format="%.0f / 100", width="small"
                    ),
                    "Why flagged": st.column_config.TextColumn(width="large"),
                    "Suggested follow-up": st.column_config.TextColumn(width="large"),
                },
            )
            st.download_button(
                "Download check-in watchlist (CSV)",
                data=export_utils.convert_df_to_csv(retention_df),
                file_name=f"checkin_watchlist_{today:%Y%m%d}.csv",
                mime="text/csv",
                key="analytics_retention_risk_csv",
            )


EXPORT_CHECK_HINT = "Check it in the dashboard: Export Attendance > Check an exported file."


def _locked_downloads(df, base_name, title, subtitle, key, column_labels=None, disabled=False, pdf_columns=None):
    """
    "Locked PDF" and "CSV" download buttons. Each file is made when its
    button is clicked, and its fingerprint is saved then, so the exact file
    handed out can be checked later (src/dashboard/exports.py).
    """
    db = AttendanceDatabase()
    pdf_df = (df[pdf_columns] if pdf_columns else df).rename(columns=column_labels or {})

    def build(kind):
        def make():
            if kind == exports.KIND_PDF:
                data = exports.locked_pdf(pdf_df, title, subtitle, footer=EXPORT_CHECK_HINT)
                name = f"{base_name}.pdf"
            else:
                data = export_utils.convert_df_to_csv(df)
                name = f"{base_name}.csv"
            exports.record_export(db, data, name, kind, len(df), DASHBOARD_ACTOR)
            return data
        return make

    col_pdf, col_csv = st.columns(2)
    with col_pdf:
        st.download_button("Locked PDF", data=build(exports.KIND_PDF), file_name=f"{base_name}.pdf",
                           mime="application/pdf", type="primary", use_container_width=True,
                           disabled=disabled, on_click="ignore", key=f"{key}_pdf",
                           help="Pages are pictures of the table, so the text can't be edited.")
    with col_csv:
        st.download_button("CSV", data=build(exports.KIND_CSV), file_name=f"{base_name}.csv",
                           mime="text/csv", use_container_width=True, disabled=disabled, on_click="ignore",
                           key=f"{key}_csv", help="For Excel or payroll. A CSV can be edited, but any change "
                                                  "is detected by 'Check an exported file'.")
    st.caption("Every download is fingerprinted and recorded in the audit log, so a file handed back later can "
               "be checked for changes.")


def _render_export_check():
    """Upload a file that was handed back: is it exactly as exported?"""
    _section("Check an exported file")
    st.caption("Upload a PDF or CSV downloaded from this dashboard to see whether it was changed. Even opening "
               "a CSV in Excel and saving it again counts as a change.")
    upload = st.file_uploader("Exported file", type=["pdf", "csv"], key="export_check",
                              label_visibility="collapsed")
    data = upload.getvalue() if upload is not None else None
    if not isinstance(data, bytes) or not data:
        return
    matches = exports.check_file(AttendanceDatabase(), data)
    if matches:
        first = matches[0]
        st.success(f"Unchanged. This is exactly the {first['kind']} \"{md_escape(first['file_name'])}\" "
                   f"({first['rows']} row(s)) downloaded on {md_escape(first['created_at'])} by "
                   f"{md_escape(first['created_by'])}.")
    else:
        st.error("Not an unchanged export. This file was edited after it was downloaded, or it was not "
                 "downloaded from this dashboard.")


def render_export_view():
    inject_custom_css()
    _header(
        "Data Export Hub",
        "Download attendance records as a locked PDF or CSV.",
        group="Records",
    )

    df = export_utils.fetch_attendance_logs()
    has_records = not df.empty

    col_filter, col_preview = st.columns([1, 2], gap="medium")

    with col_filter:
        _section("Filter Parameters", first=True)

        # 1. Employee filter
        emp_options = ["All Personnel"]
        if has_records and "employee_id" in df.columns:
            unique_emps = df[["employee_id", "full_name"]].drop_duplicates()
            for _, r in unique_emps.iterrows():
                eid = str(r["employee_id"])
                fname = str(r.get("full_name", ""))
                label = f"{eid} — {fname}" if fname and fname != "Unknown / Not Enrolled" else eid
                emp_options.append(label)
        selected_emp = st.selectbox("Select Employee", options=emp_options, disabled=not has_records)

        # 2. Category filter
        selected_category = st.selectbox(
            "Category", options=CATEGORY_FILTER_OPTIONS, disabled=not has_records, key="export_category"
        )

        # 3. Date Range filter: defaults to every recorded date, so an export
        #    never silently covers only today.
        today = datetime.now().date()
        default_range = (today, today)
        if has_records and "date" in df.columns:
            recorded = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce").dropna()
            if not recorded.empty:
                default_range = (recorded.min().date(), recorded.max().date())
        date_selection = st.date_input("Select Date Range", value=default_range, disabled=not has_records)

        # 4. Status filter (Payroll vs Audit)
        payroll_only = st.checkbox(
            "Payroll-ready only (exclude blocked attempts)",
            value=False,
            disabled=not has_records,
        )

        st.write("---")

        # Apply filtering
        filtered_export_df = df.copy() if has_records else pd.DataFrame()

        if has_records:
            # Employee filter
            if selected_emp != "All Personnel":
                target_id = selected_emp.split(" — ")[0]
                filtered_export_df = filtered_export_df[filtered_export_df["employee_id"] == target_id]

            # Category filter
            if selected_category and selected_category != CATEGORY_ALL and "category" in filtered_export_df.columns:
                filtered_export_df = filtered_export_df[filtered_export_df["category"] == selected_category]

            # Date filter (handles single date or range tuple)
            if isinstance(date_selection, (list, tuple)) and len(date_selection) == 2:
                start_date, end_date = date_selection
                start_str = start_date.strftime("%Y-%m-%d")
                end_str = end_date.strftime("%Y-%m-%d")
                filtered_export_df = filtered_export_df[
                    (filtered_export_df["date"] >= start_str) & (filtered_export_df["date"] <= end_str)
                ]
            elif isinstance(date_selection, (list, tuple)) and len(date_selection) == 1:
                start_str = date_selection[0].strftime("%Y-%m-%d")
                filtered_export_df = filtered_export_df[filtered_export_df["date"] >= start_str]

            # Status filter
            if payroll_only:
                filtered_export_df = filtered_export_df[filtered_export_df["spoof_status"] == "Passed"]

        has_filtered_records = not filtered_export_df.empty

        st.caption(
            f"Export contains **{len(filtered_export_df)}** record(s) matching current filters."
        )
        st.caption(
            "Unless 'Payroll-ready only' is ticked, the download includes both passed and "
            "blocked log entries. It is a raw attendance-log export, not a calculated payroll report."
        )

        _locked_downloads(
            filtered_export_df, f"attendance_log_{datetime.now():%Y%m%d_%H%M}", "DCCP Attendance Log",
            f"{len(filtered_export_df)} record(s)" + (" · payroll-ready only" if payroll_only else ""),
            key="export_log", column_labels=LOG_COLUMN_LABELS, disabled=not has_filtered_records,
            pdf_columns=[c for c in LOG_DISPLAY_COLUMNS if c in filtered_export_df.columns],
        )

    with col_preview:
        _section("Live Data Preview", first=True)
        if has_filtered_records:
            preview = filtered_export_df[[c for c in LOG_DISPLAY_COLUMNS if c in filtered_export_df.columns]]
            st.dataframe(preview.rename(columns=LOG_COLUMN_LABELS), use_container_width=True, hide_index=True)
        elif has_records:
            st.info("No records match the selected filter criteria.")
        else:
            st.info("No attendance records to export yet.")
        _render_export_check()


# ------------------------------------------------------------ leave & holidays

LEAVE_TABLE_COLUMNS = {"id": "#", "employee_id": "Employee ID", "employee_name": "Name", "leave_type": "Type",
                       "start_date": "From", "end_date": "To", "days": "Days", "status": "Status",
                       "reason": "Reason", "resolved_by": "Decided by", "resolution_note": "Note"}


def _clean_error(e):
    """KeyError messages come wrapped in quotes."""
    return str(e).strip("'\"")


def _render_leave_used(days_off, today):
    """Approved leave per employee in a year: days by type, and how many times they took emergency leave."""
    year = st.selectbox("Year", [today.year, today.year - 1, today.year - 2], key="leave_used_year")
    used = days_off.leave_used(year)
    if not used:
        st.info(f"No approved leave in {year}.")
        return
    rows = []
    for u in used:
        row = {"Employee ID": u["employee_id"], "Name": u["employee_name"],
               "Emergency (times)": u["times"].get(EMERGENCY_LEAVE, 0)}
        for kind in LEAVE_TYPES:
            row[kind] = u["days"].get(kind, 0)
        row["Total days"] = u["total_days"]
        rows.append(row)
    table = pd.DataFrame(rows)
    unused = [k for k in LEAVE_TYPES if not table[k].any()]
    st.dataframe(table.drop(columns=unused), hide_index=True, width="stretch")
    st.caption("Days are calendar days of approved leave inside the year. Leave types nobody used are hidden.")


def render_leave_view():
    inject_custom_css()
    _header(
        "Leave & Holidays",
        "Days off that are not counted as absent.",
        group="Personnel",
    )
    _show_flash("leave_flash")
    days_off = DaysOff()
    today = datetime.now().date()
    leave = days_off.list_leave()
    pending = [r for r in leave if r["status"] == "PENDING"]
    on_leave_today = {r["employee_id"] for r in leave if r["status"] == "APPROVED"
                      and r["start_date"] <= today.isoformat() <= r["end_date"]}
    holidays_this_year = days_off.list_holidays(f"{today.year}-01-01", f"{today.year}-12-31")

    used = days_off.leave_used(today.year)
    emergencies = sum(u["times"].get(EMERGENCY_LEAVE, 0) for u in used)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Pending requests", len(pending), border=True)
    with m2:
        st.metric("On leave today", len(on_leave_today), border=True)
    with m3:
        st.metric(f"Emergency leave in {today.year}", emergencies, border=True,
                  help="Approved emergency leave requests this year (see Used this year).")
    with m4:
        st.metric(f"Holidays in {today.year}", len(holidays_this_year), border=True)
    st.caption("Holidays and approved leave are left out of attendance: they never show as Absent and do not "
               "lower anyone's attendance or on-time percentage.")

    tab_leave, tab_used, tab_holidays = st.tabs(["Leave", f"Used in {today.year}", "Holidays"])
    with tab_used:
        _render_leave_used(days_off, today)
    with tab_leave:
        _section("Pending requests", first=True)
        if not pending:
            st.info("No pending leave requests.")
        for i, r in enumerate(pending):
            lid = r["id"]
            if i % 2 == 0:  # two cards per row, like Tickets
                row = st.columns(2)
            with row[i % 2], st.container(border=True):
                span = r["start_date"] if r["start_date"] == r["end_date"] else f"{r['start_date']} to {r['end_date']}"
                st.markdown(
                    f"**Leave #{lid}** · {md_escape(r['employee_id'])} — {md_escape(r.get('employee_name') or 'Unknown')}  \n"
                    f"{md_escape(r['leave_type'])} · {md_escape(span)} ({r['days']} day{'s' if r['days'] != 1 else ''})"
                    f" · asked {md_escape(r['created_at'][:16])}"
                )
                st.caption(f"Reason: {md_escape(r['reason'])}")
                note = st.text_input("Decision note (optional)", key=f"leave_note_{lid}")
                col_ok, col_no = st.columns(2)
                approve = col_ok.button("Approve", key=f"leave_approve_{lid}", type="primary", use_container_width=True)
                reject = col_no.button("Decline", key=f"leave_reject_{lid}", use_container_width=True)
                try:
                    if approve:
                        days_off.approve_leave(lid, actor=DASHBOARD_ACTOR, note=note)
                        st.session_state["leave_flash"] = f"Leave #{lid} approved."
                        st.rerun()
                    elif reject:
                        days_off.reject_leave(lid, actor=DASHBOARD_ACTOR, note=note)
                        st.session_state["leave_flash"] = f"Leave #{lid} declined."
                        st.rerun()
                except (ValueError, KeyError) as e:
                    st.error(f"Leave #{lid}: {_clean_error(e)}")

        with st.expander("Record leave for an employee"):
            st.caption("For leave HR already approved (a paper form, or past leave). It is approved at once.")
            employees = AttendanceDatabase().list_employees()
            if not employees:
                st.info("No employees are enrolled yet.")
            else:
                with st.form("record_leave", clear_on_submit=True):
                    emp_choice = st.selectbox("Employee", _employee_choices(employees))
                    leave_type = st.selectbox("Type", LEAVE_TYPES)
                    c_from, c_to = st.columns(2)
                    start = c_from.date_input("From", value=today)
                    end = c_to.date_input("To", value=today)
                    reason = st.text_input("Reason", max_chars=300)
                    submitted = st.form_submit_button("Record leave", type="primary")
                if submitted:
                    try:
                        lid = days_off.request_leave(
                            _choice_id(emp_choice), start, end, leave_type, reason=reason,
                            submitted_by=DASHBOARD_ACTOR, approved_by=DASHBOARD_ACTOR)
                        st.session_state["leave_flash"] = f"Leave #{lid} recorded for {_choice_id(emp_choice)}."
                        st.rerun()
                    except (ValueError, KeyError) as e:
                        st.error(_clean_error(e))

        _section("All leave")
        if not leave:
            st.info("No leave yet.")
        else:
            table = pd.DataFrame(leave)[list(LEAVE_TABLE_COLUMNS)].rename(columns=LEAVE_TABLE_COLUMNS)
            table["Status"] = table["Status"].str.capitalize()
            empty = [c for c in ("Decided by", "Note") if table[c].fillna("").astype(str).str.strip().eq("").all()]
            st.dataframe(table.drop(columns=empty), hide_index=True, use_container_width=True)
            active = [r for r in leave if r["status"] in ("PENDING", "APPROVED")]
            if active:
                c_pick, c_btn = st.columns([3, 1], vertical_alignment="bottom")
                pick = c_pick.selectbox(
                    "Cancel leave (for example entered by mistake)",
                    [f"#{r['id']} · {r['employee_id']} · {r['start_date']}" for r in active], key="leave_cancel_pick")
                if c_btn.button("Cancel leave", key="leave_cancel", use_container_width=True):
                    lid = int(pick.split(" ")[0][1:])
                    try:
                        days_off.cancel_leave(lid, actor=DASHBOARD_ACTOR)
                        st.session_state["leave_flash"] = f"Leave #{lid} cancelled; those days count normally again."
                        st.rerun()
                    except (ValueError, KeyError) as e:
                        st.error(_clean_error(e))

    with tab_holidays:
        _section("Add a holiday", first=True)
        with st.form("add_holiday", clear_on_submit=True):
            c_day, c_name = st.columns([1, 2])
            h_day = c_day.date_input("Date", value=today)
            h_name = c_name.text_input("Name", placeholder="For example: Foundation Day (no classes)", max_chars=80)
            add = st.form_submit_button("Add holiday", type="primary")
        if add:
            try:
                days_off.add_holiday(h_day, h_name, actor=DASHBOARD_ACTOR)
                st.session_state["leave_flash"] = f"{h_day:%b %d, %Y} is now a holiday."
                st.rerun()
            except ValueError as e:
                st.error(str(e))
        year = st.selectbox("Year", [today.year + 1, today.year, today.year - 1], index=1, key="holiday_year")
        known = {h["day"] for h in days_off.list_holidays()}
        missing = [(d, n) for d, n in ph_regular_holidays(year) if d.isoformat() not in known]
        if st.button(f"Add the Philippine regular holidays for {year}" + (f" ({len(missing)})" if missing else ""),
                     icon=":material/event:", disabled=not missing, key="add_ph_holidays"):
            for d, n in missing:
                days_off.add_holiday(d, n, actor=DASHBOARD_ACTOR)
            st.session_state["leave_flash"] = f"Added {len(missing)} regular holiday(s) for {year}."
            st.rerun()
        st.caption("Adds the regular holidays with fixed rules (New Year's Day, Holy Week, Araw ng Kagitingan, "
                   "Labor Day, Independence Day, National Heroes Day, Bonifacio Day, Christmas, Rizal Day). "
                   "Eid holidays and special non-working days change every year: add them from the proclamation.")

        _section(f"Holidays in {year}")
        rows = days_off.list_holidays(f"{year}-01-01", f"{year}-12-31")
        if not rows:
            st.info(f"No holidays for {year} yet.")
        for h in rows:
            day = datetime.strptime(h["day"], "%Y-%m-%d").date()
            c_date, c_name, c_del = st.columns([2, 5, 1], vertical_alignment="center")
            c_date.markdown(f"**{day:%a, %b %d}**")
            c_name.markdown(md_escape(h["name"]))
            if c_del.button("", icon=":material/delete:", key=f"holiday_del_{h['day']}", help="Remove this holiday"):
                days_off.remove_holiday(day, actor=DASHBOARD_ACTOR)
                st.session_state["leave_flash"] = f"Removed the holiday on {day:%b %d, %Y}."
                st.rerun()


# ------------------------------------------------------------- late policy

POLICY_CACHE_SECONDS = 60
_policy_cache = {}


def policy_check(db, fresh=False):
    """
    late_policy.check() for this database, reused for POLICY_CACHE_SECONDS:
    the sidebar badge and HR pop-ups ask for it on every run. Recording or
    withdrawing an action passes fresh=True.
    """
    key = str(db.db_path)
    hit = _policy_cache.get(key)
    now = datetime.now()
    if fresh or hit is None or (now - hit[0]).total_seconds() > POLICY_CACHE_SECONDS or hit[0].date() != now.date():
        hit = (now, late_policy.check(db, now=now))
        _policy_cache[key] = hit
    return hit[1]


def _policy_offense_text(p, settings):
    lates = (f"Late {len(p['late_dates'])} times in {p['month']}: "
             f"{late_policy.date_list(p['late_dates'])}")
    if p["more"]:
        lates += f" (and {p['more']} more late{'s' if p['more'] != 1 else ''} after that)"
    prior = p["prior"]
    why = ("no memo or suspension" if prior == 0 else
           f"{prior} memo or suspension" if prior == 1 else f"{prior} memos or suspensions")
    return lates, f"{why} in the last {settings['reset_months']} months"


def _render_policy_offense(db, p, settings, today):
    emp, step = p["employee_id"], p["step"]
    key = f"{emp}_{p['late_dates'][-1].isoformat()}"
    lates, why = _policy_offense_text(p, settings)
    st.markdown(f"**{md_escape(p['full_name'])}** · {md_escape(emp)} · {md_escape(p['category'])}  \n"
                f"{md_escape(lates)}")
    st.markdown(f"Next step: **{late_policy.STEP_LABELS[step]}** ({md_escape(why)})")
    start = None
    if step != late_policy.MEMO:
        start = st.date_input("Suspension starts on", value=today + timedelta(days=1), min_value=today,
                              key=f"policy_start_{key}")
        days = settings["suspension_days" if step == late_policy.SUSPENSION else "extended_days"]
        try:
            picked = late_policy.suspension_dates(db, emp, start, days)
            st.caption(f"Working days: {late_policy.date_list(picked)} ({len(picked)} of {days}). Days with no "
                       "class or work, holidays and leave are skipped." if picked else
                       "No working days found from that date; check their schedule.")
        except ValueError as e:
            st.caption(_clean_error(e))
    note = st.text_input("Note to the employee (needed to excuse)", max_chars=late_policy.MAX_NOTE_LENGTH,
                         key=f"policy_note_{key}")
    c_ok, c_excuse = st.columns(2)
    label = "Issue memo" if step == late_policy.MEMO else f"Record {late_policy.STEP_LABELS[step].lower()}"
    record = c_ok.button(label, type="primary", width="stretch", key=f"policy_record_{key}")
    excuse = c_excuse.button("Excuse", width="stretch", key=f"policy_excuse_{key}",
                             help="For valid reasons (for example a documented emergency). The lates are not "
                                  "counted again and do not move the employee up a step.")
    if record or excuse:
        try:
            action_id = late_policy.record_action(
                db, emp, late_policy.EXCUSED if excuse else step, p["late_dates"], actor=DASHBOARD_ACTOR,
                note=note, suspension_start=start, settings=settings)
            policy_check(db, fresh=True)
            done = "excused" if excuse else f"{late_policy.STEP_LABELS[step].lower()} recorded"
            st.session_state["policy_flash"] = (
                f"#{action_id}: {done} for {p['full_name']}." + ("" if excuse else " They were notified in the portal."))
            st.rerun()
        except ValueError as e:
            st.error(_clean_error(e))


POLICY_HISTORY_COLUMNS = ["#", "Recorded", "Employee ID", "Name", "Step", "Late days", "Suspended on", "Note",
                          "By", "Status"]


def _policy_history_table(actions):
    rows = []
    for a in actions:
        status = "Active" if a["status"] == late_policy.ACTIVE else f"Withdrawn: {a['revoke_reason']}"
        rows.append([a["id"], a["created_at"][:16], a["employee_id"], a.get("employee_name") or "",
                     late_policy.STEP_LABELS.get(a["step"], a["step"]), late_policy.date_list(a["late_dates"]),
                     late_policy.date_list(a["suspension_days"]) if a["suspension_days"] else "", a["note"],
                     a["created_by"], status])
    table = pd.DataFrame(rows, columns=POLICY_HISTORY_COLUMNS)
    empty = [c for c in ("Suspended on", "Note") if table[c].astype(str).str.strip().eq("").all()]
    return table.drop(columns=empty)


def render_late_policy_view():
    inject_custom_css()
    db = AttendanceDatabase()
    today = datetime.now().date()
    result = policy_check(db)
    settings = result["settings"]
    _header(
        "Late Policy",
        f"{settings['threshold']} lates in a month: memo, then suspension, then extended suspension. "
        "HR confirms every step.",
        group="Personnel",
    )
    _show_flash("policy_flash")
    pending, watch = result["pending"], result["watch"]
    actions = late_policy.list_actions(db)
    active = [a for a in actions if a["status"] == late_policy.ACTIVE]
    since = late_policy._months_before(today, settings["reset_months"])
    suspended_today = {a["employee_id"] for a in active if today in a["suspension_days"]}
    near = sum(w["lates"] >= settings["threshold"] - 1 for w in watch)

    m = st.columns(4)
    m[0].metric("Needs HR decision", len(pending), border=True)
    m[1].metric("One late from the limit", near, border=True,
                help=f"{settings['threshold'] - 1} lates this month; one more is an offense.")
    m[2].metric("Memos & suspensions",
                sum(a["step"] in late_policy.COUNTED_STEPS and a["through_date"] > since for a in active),
                border=True, help=f"Recorded in the last {settings['reset_months']} months and not withdrawn.")
    m[3].metric("Suspended today", len(suspended_today), border=True)
    st.caption(
        f"A late is a day with at least one class or work block started after the grace period, counted from "
        f"{settings['effective_from']:%b %d, %Y}. Every {settings['threshold']} lates in a calendar month is an "
        f"offense. The first offense in {settings['reset_months']} months gets a memo, the second a "
        f"{settings['suspension_days']}-day suspension and later ones a {settings['extended_days']}-day suspension. "
        "Suspension days are not counted as absent."
    )

    tab_pending, tab_watch, tab_history, tab_settings = st.tabs(
        [f"Needs action ({len(pending)})", f"This month ({len(watch)})", "History", "Settings"])
    with tab_pending:
        if not pending:
            st.info("Nobody has reached the limit. Nothing to decide.")
        for i, p in enumerate(pending):
            if i % 2 == 0:
                row = st.columns(2)
            with row[i % 2], st.container(border=True):
                _render_policy_offense(db, p, settings, today)

    with tab_watch:
        if not watch:
            st.info("No lates counted this month yet.")
        else:
            table = pd.DataFrame([{
                "Employee ID": w["employee_id"], "Name": w["full_name"], "Category": w["category"],
                "Lates": f"{w['lates']} of {settings['threshold']}",
                "Late days": late_policy.date_list(w["late_dates"]),
                "At the limit": late_policy.STEP_LABELS[w["step"]],
            } for w in watch])
            st.dataframe(table, hide_index=True, width="stretch")
            st.caption("Lates already covered by a memo, suspension or excuse are not counted again.")

    with tab_history:
        if not actions:
            st.info("No memos or suspensions yet.")
        else:
            st.dataframe(_policy_history_table(actions), hide_index=True, width="stretch")
            if active:
                c_pick, c_reason, c_btn = st.columns([2, 3, 1], vertical_alignment="bottom")
                pick = c_pick.selectbox(
                    "Withdraw (for example recorded by mistake)",
                    [f"#{a['id']} · {a['employee_id']} · {late_policy.STEP_LABELS[a['step']]}" for a in active],
                    key="policy_revoke_pick")
                reason = c_reason.text_input("Reason", max_chars=late_policy.MAX_NOTE_LENGTH,
                                             key="policy_revoke_reason")
                if c_btn.button("Withdraw", width="stretch", key="policy_revoke"):
                    action_id = int(pick.split(" ")[0][1:])
                    try:
                        late_policy.revoke_action(db, action_id, reason, actor=DASHBOARD_ACTOR)
                        policy_check(db, fresh=True)
                        st.session_state["policy_flash"] = (
                            f"#{action_id} withdrawn. Its lates count again and any suspension days are working "
                            "days again.")
                        st.rerun()
                    except ValueError as e:
                        st.error(_clean_error(e))

    with tab_settings:
        with st.form("policy_settings"):
            c1, c2, c3, c4, c5 = st.columns(5)
            values = {
                "threshold": c1.number_input("Lates per offense", *late_policy.LIMITS["threshold"],
                                             value=settings["threshold"]),
                "suspension_days": c2.number_input("Suspension (working days)",
                                                   *late_policy.LIMITS["suspension_days"],
                                                   value=settings["suspension_days"]),
                "extended_days": c3.number_input("Extended suspension (working days)",
                                                 *late_policy.LIMITS["extended_days"],
                                                 value=settings["extended_days"]),
                "reset_months": c4.number_input("Clean record after (months)", *late_policy.LIMITS["reset_months"],
                                                value=settings["reset_months"]),
                "effective_from": c5.date_input("Count lates from", value=settings["effective_from"]),
            }
            st.caption("Changes apply to offenses not decided yet; recorded memos and suspensions stay as they are.")
            saved = st.form_submit_button("Save settings", type="primary")
        if saved:
            try:
                changes = late_policy.save_settings(db, values, actor=DASHBOARD_ACTOR)
                policy_check(db, fresh=True)
                st.session_state["policy_flash"] = "Settings saved." if changes else "Nothing changed."
                st.rerun()
            except ValueError as e:
                st.error(_clean_error(e))


# --------------------------------------------------- attendance corrections

CORRECTION_TABLE_COLUMNS = ["#", "Asked", "Employee ID", "Name", "Change", "Reason", "Asked by", "Status",
                            "Decided by", "Note"]


def _scan_line(s):
    """'In 7:25 AM · no time-out' for one session row from corrections.sessions_on()."""
    out = "no time-out" if s["time_out"] == "--" else f"out {corrections.short_time(s['time_out'])}"
    marks = " (HR)" if s["time_in_manual"] or s["time_out_manual"] else ""
    return f"In {corrections.short_time(s['time_in'])} · {out}{marks}"


def _day_scans_caption(db, emp_id, day):
    scans = corrections.sessions_on(db, emp_id, day)
    st.caption("Scans that day: " + ("; ".join(_scan_line(s) for s in scans) if scans else "none"))
    return scans


def _render_correction_request(db, c):
    cid = c["id"]
    kind = corrections.KIND_LABELS[c["kind"]]
    st.markdown(f"**#{cid}** · {md_escape(c['employee_id'])} — {md_escape(c.get('employee_name') or 'Unknown')}  \n"
                f"{kind}: {md_escape(corrections.describe(c))} · asked {md_escape(c['created_at'][:16])}")
    st.caption(f"Reason: {md_escape(c['reason'])}")
    _day_scans_caption(db, c["employee_id"], c["day"])
    note = st.text_input("Decision note (optional)", key=f"fix_note_{cid}", max_chars=corrections.MAX_REASON_LENGTH)
    col_ok, col_no = st.columns(2)
    approve = col_ok.button("Approve", key=f"fix_approve_{cid}", type="primary", width="stretch")
    decline = col_no.button("Decline", key=f"fix_decline_{cid}", width="stretch")
    try:
        if approve:
            corrections.approve_correction(db, cid, actor=DASHBOARD_ACTOR, note=note)
            policy_check(db, fresh=True)
            st.session_state["fix_flash"] = f"Correction #{cid} applied. The employee was notified."
            st.rerun()
        elif decline:
            corrections.decline_correction(db, cid, actor=DASHBOARD_ACTOR, note=note)
            st.session_state["fix_flash"] = f"Correction #{cid} declined. The employee was notified."
            st.rerun()
    except ValueError as e:
        st.error(f"#{cid}: {_clean_error(e)}")


def _render_fix_form(db, employees, today):
    choices = _employee_choices(employees)
    wanted = st.session_state.pop("fix_employee", None)
    if wanted in choices:
        st.session_state["fix_pick"] = wanted
    c_emp, c_day = st.columns([2, 1])
    emp_choice = c_emp.selectbox("Employee", choices, key="fix_pick")
    day = c_day.date_input("Day", value=today, max_value=today, key="fix_day")
    emp_id = _choice_id(emp_choice)
    scans = _day_scans_caption(db, emp_id, day)
    options = ["Add a missed scan"] + (["Set the time-out of a scan"] if scans else [])
    action = st.radio("What to fix", options, horizontal=True, key="fix_action",
                      index=1 if any(s["time_out"] == "--" for s in scans) else 0)
    log_id, t_in, t_out = None, None, None
    if action == options[0]:
        c_in, c_out, c_has = st.columns([1, 1, 1], vertical_alignment="bottom")
        t_in = c_in.time_input("Time-in", value=None, step=60, key="fix_in")
        has_out = c_has.checkbox("Also a time-out", value=True, key="fix_has_out")
        t_out = c_out.time_input("Time-out", value=None, step=60, key="fix_out", disabled=not has_out)
        if not has_out:
            t_out = None
        kind = corrections.ADD_SESSION
    else:
        c_scan, c_out = st.columns([2, 1])
        labels = {_scan_line(s): s["id"] for s in scans}
        log_id = labels[c_scan.selectbox("Scan", list(labels), key="fix_scan")]
        t_out = c_out.time_input("Time-out", value=None, step=60, key="fix_new_out")
        kind = corrections.TIME_OUT
    reason = st.text_input("Reason (shown to the employee and kept in the audit log)",
                           max_chars=corrections.MAX_REASON_LENGTH, key="fix_reason",
                           placeholder="For example: scanner was off 7-9 AM (power outage)")
    if st.button("Apply correction", type="primary", key="fix_apply"):
        try:
            cid = corrections.request_correction(db, emp_id, kind, day, reason, requested_by=DASHBOARD_ACTOR,
                                                 time_in=t_in, time_out=t_out, log_id=log_id, apply_now=True)
            policy_check(db, fresh=True)
            for k in ("fix_reason", "fix_in", "fix_out", "fix_new_out"):
                st.session_state.pop(k, None)
            st.session_state["fix_flash"] = (f"Correction #{cid} applied for {emp_id}. The DTR now uses it "
                                             f"(marked {analytics.MANUAL_MARK}) and the employee was notified.")
            st.rerun()
        except ValueError as e:
            st.error(_clean_error(e))


def render_corrections_view():
    inject_custom_css()
    _header(
        "Attendance Corrections",
        "Missed scans and wrong or missing time-outs: employees ask in the portal, HR approves or fixes them here.",
        group="Monitoring",
    )
    _show_flash("fix_flash")
    db = AttendanceDatabase()
    today = datetime.now().date()
    every = corrections.list_corrections(db)
    pending = [c for c in every if c["status"] == corrections.PENDING]
    month = today.strftime("%Y-%m")
    applied = [c for c in every if c["status"] == corrections.APPROVED and (c["decided_at"] or "")[:7] == month]

    m = st.columns(3)
    m[0].metric("Waiting for HR", len(pending), border=True)
    m[1].metric("Applied this month", len(applied), border=True)
    m[2].metric("Declined this month", sum(c["status"] == corrections.DECLINED and (c["decided_at"] or "")[:7] == month
                                           for c in every), border=True)
    st.caption(f"Corrected times count in the DTR, analytics, exports and the late policy, and are marked "
               f"{analytics.MANUAL_MARK} on the DTR. The original scan is kept in the audit log. Recorded memos or "
               "suspensions are not changed automatically; withdraw them on Late Policy if a correction removes a late.")

    tab_requests, tab_fix, tab_history = st.tabs([f"Requests ({len(pending)})", "Fix a record", "History"])
    with tab_requests:
        if not pending:
            st.info("No correction requests waiting.")
        for i, c in enumerate(reversed(pending)):  # oldest first
            if i % 2 == 0:
                row = st.columns(2)
            with row[i % 2], st.container(border=True):
                _render_correction_request(db, c)
    with tab_fix:
        employees = db.list_employees()
        if not employees:
            st.info("No employees are enrolled yet.")
        else:
            _render_fix_form(db, employees, today)
    with tab_history:
        if not every:
            st.info("No corrections yet.")
        else:
            table = pd.DataFrame([[c["id"], c["created_at"][:16], c["employee_id"], c.get("employee_name") or "",
                                   f"{corrections.KIND_LABELS[c['kind']]}: {corrections.describe(c)}", c["reason"],
                                   c["requested_by"], c["status"].capitalize(), c["decided_by"] or "",
                                   c["decision_note"] or ""] for c in every], columns=CORRECTION_TABLE_COLUMNS)
            empty = [col for col in ("Decided by", "Note") if table[col].astype(str).str.strip().eq("").all()]
            st.dataframe(table.drop(columns=empty), hide_index=True, width="stretch")
