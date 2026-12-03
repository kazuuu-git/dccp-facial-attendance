"""
DCCP Employee Portal: a small phone-first website for employees.

Built on Starlette + uvicorn (already installed with Streamlit). Pages are
rendered on the server with Jinja templates, so it works in any browser.

Security:
- Sign-in uses src/database/portal_accounts.py (hashed passwords, lockout,
  temporary passwords that must be changed at first login).
- The session cookie is HttpOnly, SameSite=Lax, and Secure when served over
  HTTPS; only a hash of the token is stored in the database.
- Every form that changes something carries a per-session CSRF token, and
  POSTs from another site (Origin header) are refused.
- An employee only ever sees their own records.
"""

import calendar
import hashlib
import hmac
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, PlainTextResponse, RedirectResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates

from src.dashboard import analytics
from src.database import corrections
from src.database import portal_accounts as pa
from src.database.days_off import LEAVE_TYPES, DaysOff
from src.portal.data import MONTHS, EmployeeData
from src.portal.icons import render_portal_icon_png
from src.database.db_manager import AttendanceDatabase

HERE = Path(__file__).resolve().parent
COOKIE = "dccp_portal"
THEME_COOKIE = "dccp_theme"
THEMES = ("system", "light", "dark")
templates = Jinja2Templates(directory=str(HERE / "templates"))

# Day status -> CSS class used by the attendance calendar.
STATUS_CLASS = {
    analytics.DAY_ON_TIME: "ok", analytics.DAY_ISSUE: "late", analytics.DAY_NO_TIME_OUT: "noout",
    analytics.DAY_ABSENT: "absent", analytics.DAY_PART_ABSENT: "absent", analytics.DAY_UNSCHEDULED: "extra",
    analytics.DAY_SCHEDULED: "pending", analytics.DAY_NO_SCHEDULE: "none", analytics.DAY_NOT_ENROLLED: "none",
    analytics.DAY_LEAVE: "leave", analytics.DAY_HOLIDAY: "holiday", analytics.DAY_SUSPENDED: "suspended",
}

LOGIN_MESSAGES = {
    pa.INVALID: "Wrong Employee ID or password.",
    pa.LOCKED: "Too many wrong passwords. Try again after {until}, or ask HR to reset your password.",
    pa.DISABLED: "This account is turned off. Please contact HR.",
    pa.EXPIRED: "Your temporary password has expired. Ask HR for a new one.",
}


class SecurityHeaders(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin and origin != "null" and urlparse(origin).netloc != request.headers.get("host"):
                return PlainTextResponse("Request refused.", status_code=403)
        response = await call_next(request)
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
            "manifest-src 'self'; worker-src 'self'; "
            "frame-ancestors 'none'; form-action 'self'; base-uri 'none'")
        path = request.url.path
        if path == "/sw.js":
            response.headers["Cache-Control"] = "no-cache"
            response.headers["Service-Worker-Allowed"] = "/"
        elif path.startswith("/static/") or path in (
            "/manifest.webmanifest", "/icon-192.png", "/icon-512.png", "/icon-maskable-512.png", "/apple-touch-icon.png"
        ):
            response.headers.setdefault("Cache-Control", "public, max-age=86400")
        else:
            response.headers["Cache-Control"] = "no-store"
        return response


def _accounts(request: Request) -> pa.PortalAccounts:
    return request.app.state.accounts


def _csrf(token: str) -> str:
    return hmac.new(token.encode(), b"dccp-portal-csrf", hashlib.sha256).hexdigest()


def _csrf_ok(request: Request, form) -> bool:
    token = request.cookies.get(COOKIE)
    return bool(token) and hmac.compare_digest(_csrf(token), str(form.get("csrf", "")))


def _set_cookie(request: Request, response: Response, token: str) -> None:
    response.set_cookie(COOKIE, token, max_age=pa.SESSION_DAYS * 86400, httponly=True, samesite="lax",
                        secure=request.url.scheme == "https", path="/")


def _signed_in(request: Request) -> Optional[str]:
    return _accounts(request).session_employee(request.cookies.get(COOKIE))


def _page(request: Request, name: str, **context) -> Response:
    token = request.cookies.get(COOKIE)
    context.setdefault("csrf", _csrf(token) if token else "")
    theme = request.cookies.get(THEME_COOKIE, "system")
    context.setdefault("theme", theme if theme in THEMES else "system")
    employee = context.get("employee")
    if employee and "unread" not in context:  # the dot on the Home tab
        context["unread"] = len(request.app.state.db.list_notifications(employee["employee_id"]))
    return templates.TemplateResponse(request, name, context)


def _require(request: Request):
    """(employee_id, account) for a signed-in employee who has a real password, else a redirect."""
    emp_id = _signed_in(request)
    if emp_id is None:
        return None, RedirectResponse("/login", status_code=303)
    account = _accounts(request).get(emp_id)
    if account is None:
        return None, RedirectResponse("/login", status_code=303)
    if account["must_change"]:
        return None, RedirectResponse("/change-password", status_code=303)
    return emp_id, None


# ------------------------------------------------------------------- routes

async def index(request: Request):
    return RedirectResponse("/home" if _signed_in(request) else "/login", status_code=303)


async def login(request: Request):
    if request.method == "GET":
        if _signed_in(request):
            return RedirectResponse("/home", status_code=303)
        return _page(request, "login.html", error=None, employee_id="")
    form = await request.form()
    emp_id = str(form.get("employee_id", "")).strip()
    result = _accounts(request).authenticate(emp_id, str(form.get("password", "")))
    if not result.signed_in:
        until = result.locked_until.strftime("%I:%M %p").lstrip("0") if result.locked_until else ""
        return _page(request, "login.html", error=LOGIN_MESSAGES[result.status].format(until=until),
                     employee_id=emp_id)
    _accounts(request).end_session(request.cookies.get(COOKIE))
    token = _accounts(request).start_session(result.employee_id)
    response = RedirectResponse("/change-password" if result.status == pa.MUST_CHANGE else "/home",
                                status_code=303)
    _set_cookie(request, response, token)
    return response


async def change_password(request: Request):
    emp_id = _signed_in(request)
    if emp_id is None:
        return RedirectResponse("/login", status_code=303)
    account = _accounts(request).get(emp_id) or {}
    first = bool(account.get("must_change"))
    if request.method == "GET":
        return _page(request, "change_password.html", first=first, error=None, done=False)
    form = await request.form()
    if not _csrf_ok(request, form):
        return PlainTextResponse("Your session expired. Please reload the page.", status_code=403)
    new, again = str(form.get("new_password", "")), str(form.get("confirm_password", ""))
    if new != again:
        return _page(request, "change_password.html", first=first, error="The two new passwords do not match.",
                     done=False)
    try:
        _accounts(request).change_password(emp_id, str(form.get("current_password", "")), new,
                                           keep_session=request.cookies.get(COOKIE))
    except ValueError as e:
        return _page(request, "change_password.html", first=first, error=str(e), done=False)
    if first:
        return RedirectResponse("/home?welcome=1", status_code=303)
    return _page(request, "change_password.html", first=False, error=None, done=True)


async def logout(request: Request):
    if request.method == "POST":
        form = await request.form()
        if _csrf_ok(request, form):
            _accounts(request).end_session(request.cookies.get(COOKIE))
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie(COOKIE, path="/")
    return response


def _data(request: Request, emp_id: str) -> EmployeeData:
    return EmployeeData(request.app.state.db, emp_id)


def _greeting(now: datetime) -> str:
    return "Good morning" if now.hour < 12 else "Good afternoon" if now.hour < 18 else "Good evening"


async def home(request: Request):
    emp_id, redirect = _require(request)
    if redirect:
        return redirect
    data = _data(request, emp_id)
    return _page(request, "home.html", tab="home", employee=data.employee, now=data.now,
                 greeting=_greeting(data.now), blocks=data.today_blocks(), counts=data.month_counts(),
                 off=data.day_off(data.today),
                 reminders=data.reminders(), month_name=MONTHS[data.today.month - 1], policy=data.late_policy(),
                 notices=data.notifications(),
                 welcome=request.query_params.get("welcome") == "1")


def _month_param(request: Request, today: date):
    try:
        year, month = (int(x) for x in request.query_params.get("m", "").split("-"))
        if 2000 <= year <= 2100 and 1 <= month <= 12:
            return year, month
    except ValueError:
        pass
    return today.year, today.month


async def attendance(request: Request):
    """Month calendar, day detail and recent scans. POST asks HR to correct the selected day."""
    emp_id, redirect = _require(request)
    if redirect:
        return redirect
    message, error, fix_form, posted_day = None, None, {}, None
    if request.method == "POST":
        form = await request.form()
        if not _csrf_ok(request, form):
            return PlainTextResponse("Your session expired. Please reload the page.", status_code=403)
        fix_form = {k: str(form.get(k, "")) for k in ("day", "what", "time_in", "time_out", "reason")}
        what = fix_form["what"]
        try:
            posted_day = date.fromisoformat(fix_form["day"])
            if what != "add" and not what.isdigit():
                raise ValueError("Choose what happened.")
            cid = corrections.request_correction(
                request.app.state.db, emp_id, corrections.ADD_SESSION if what == "add" else corrections.TIME_OUT,
                posted_day, fix_form["reason"], requested_by=pa.portal_actor(emp_id),
                time_in=fix_form["time_in"], time_out=fix_form["time_out"], log_id=None if what == "add" else what)
            message, fix_form = f"Correction request #{cid} sent to HR. You will see the decision here.", {}
        except (ValueError, KeyError) as e:
            error = str(e).strip("'\"")
    elif request.query_params.get("cancelled"):
        message = "Correction request cancelled."
    data = _data(request, emp_id)
    if posted_day:
        year, month = posted_day.year, posted_day.month
    else:
        year, month = _month_param(request, data.today)
    days = data.month_days(year, month)
    prev_m = date(year, month, 1) - timedelta(days=1)
    next_m = date(year + (month == 12), month % 12 + 1, 1)
    selected = None
    try:
        picked = posted_day or date.fromisoformat(request.query_params.get("day", ""))
        if picked.year == year and picked.month == month:
            selected = picked
    except ValueError:
        pass
    if selected is None and year == data.today.year and month == data.today.month:
        selected = data.today
    weeks = calendar.Calendar(firstweekday=6).monthdatescalendar(year, month)
    by_day = {r["date"]: r for r in days.to_dict("records")}
    return _page(request, "attendance.html", tab="attendance", employee=data.employee,
                 year=year, month=month, month_name=MONTHS[month - 1], weeks=weeks, by_day=by_day,
                 today=data.today, selected=selected, detail=data.day_detail(selected) if selected else None,
                 counts=analytics.dtr_status_counts(days), status_class=STATUS_CLASS,
                 prev_m=f"{prev_m.year}-{prev_m.month:02d}", next_m=f"{next_m.year}-{next_m.month:02d}",
                 show_next=next_m <= data.today.replace(day=1), logs=data.recent_logs(14),
                 fixes=data.corrections(), message=message, error=error, fix_form=fix_form)


async def cancel_correction(request: Request):
    """An employee withdraws their own pending correction request."""
    emp_id, redirect = _require(request)
    if redirect:
        return redirect
    form = await request.form()
    if not _csrf_ok(request, form):
        return PlainTextResponse("Your session expired. Please reload the page.", status_code=403)
    try:
        corrections.cancel_correction(request.app.state.db, int(str(form.get("id", "0"))), emp_id,
                                      actor=pa.portal_actor(emp_id))
    except ValueError:
        pass  # not theirs, or already decided: nothing to do
    return RedirectResponse("/attendance?cancelled=1#fixes", status_code=303)


async def dtr_csv(request: Request):
    emp_id, redirect = _require(request)
    if redirect:
        return redirect
    data = _data(request, emp_id)
    year, month = _month_param(request, data.today)
    csv = data.dtr(year, month).to_csv(index=False)
    return Response(csv, media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="DTR_{emp_id}_{year}-{month:02d}.csv"'})


async def schedule(request: Request):
    """This week's schedule, holidays, and leave requests (POST files one for HR to decide)."""
    emp_id, redirect = _require(request)
    if redirect:
        return redirect
    message, error, form_values = None, None, {}
    if request.method == "POST":
        form = await request.form()
        if not _csrf_ok(request, form):
            return PlainTextResponse("Your session expired. Please reload the page.", status_code=403)
        form_values = {k: str(form.get(k, "")) for k in ("leave_type", "start", "end", "reason")}
        try:
            leave_id = DaysOff(request.app.state.db).request_leave(
                emp_id, form_values["start"], form_values["end"] or form_values["start"], form_values["leave_type"],
                reason=form_values["reason"], submitted_by=pa.portal_actor(emp_id))
            message, form_values = f"Leave request #{leave_id} sent to HR. You will see the decision here.", {}
        except (ValueError, KeyError) as e:
            error = str(e).strip("'\"")
    elif request.query_params.get("cancelled"):
        message = "Leave request cancelled."
    data = _data(request, emp_id)
    return _page(request, "schedule.html", tab="schedule", employee=data.employee, week=data.week(),
                 source=data.schedule_source(), leave=data.leave(), holidays=data.upcoming_holidays(),
                 leave_types=LEAVE_TYPES, form=form_values, message=message, error=error, used=data.leave_used(),
                 min_date=(data.today - timedelta(days=30)).isoformat())


async def read_notifications(request: Request):
    """Marks the employee's notifications as read (the Updates card on Home)."""
    emp_id, redirect = _require(request)
    if redirect:
        return redirect
    form = await request.form()
    if not _csrf_ok(request, form):
        return PlainTextResponse("Your session expired. Please reload the page.", status_code=403)
    request.app.state.db.mark_notifications_read(emp_id)
    return RedirectResponse("/home", status_code=303)


async def cancel_leave(request: Request):
    """An employee withdraws their own pending leave request."""
    emp_id, redirect = _require(request)
    if redirect:
        return redirect
    form = await request.form()
    if not _csrf_ok(request, form):
        return PlainTextResponse("Your session expired. Please reload the page.", status_code=403)
    try:
        DaysOff(request.app.state.db).cancel_leave(int(str(form.get("id", "0"))), actor=pa.portal_actor(emp_id),
                                                   employee_id=emp_id)
    except (ValueError, KeyError):
        pass  # not theirs, or already decided: nothing to do
    return RedirectResponse("/schedule?cancelled=1#leave", status_code=303)


PROFILE_FIELDS = [("full_name", "Full name"), ("email", "Email"), ("contact_number", "Contact number")]


def initials(full_name: str) -> str:
    """'Juan dela Cruz' -> 'JC'; words not starting with a letter (e.g. '(MLS)') are skipped."""
    words = [w for w in (full_name or "").split() if w[:1].isalpha()]
    if not words:
        return "?"
    return (words[0][0] + (words[-1][0] if len(words) > 1 else "")).upper()


async def profile(request: Request):
    emp_id, redirect = _require(request)
    if redirect:
        return redirect
    data = _data(request, emp_id)
    message, error, values, reason = None, None, None, ""
    if request.method == "POST":
        form = await request.form()
        if not _csrf_ok(request, form):
            return PlainTextResponse("Your session expired. Please reload the page.", status_code=403)
        values = {f: str(form.get(f, "")) for f, _ in PROFILE_FIELDS}
        reason = str(form.get("reason", "")).strip()
        try:
            if not reason:
                raise ValueError("Please say why the details should change.")
            ticket_id = request.app.state.db.create_ticket(emp_id, values, reason=reason,
                                                           submitted_by=pa.portal_actor(emp_id))
            message, values, reason = f"Request #{ticket_id} sent to HR. You will see the decision here.", None, ""
        except (ValueError, KeyError) as e:
            error = str(e)
        data = _data(request, emp_id)
    account = _accounts(request).get(emp_id) or {}
    return _page(request, "profile.html", tab="profile", employee=data.employee, tickets=data.tickets(),
                 initials=initials((data.employee or {}).get("full_name", "")),
                 fields=PROFILE_FIELDS, values=values or data.employee, message=message, error=error, reason=reason,
                 last_login=account.get("last_login_at"), field_labels=dict(PROFILE_FIELDS + [("category", "Category")]))


async def appearance(request: Request):
    """Saves the chosen theme (System / Light / Dark) in a cookie for this browser."""
    emp_id, redirect = _require(request)
    if redirect:
        return redirect
    form = await request.form()
    if not _csrf_ok(request, form):
        return PlainTextResponse("Your session expired. Please reload the page.", status_code=403)
    theme = str(form.get("theme", "system"))
    response = RedirectResponse("/profile", status_code=303)
    if theme in THEMES:
        response.set_cookie(THEME_COOKIE, theme, max_age=365 * 86400, httponly=True, samesite="lax",
                            secure=request.url.scheme == "https", path="/")
    return response


async def manifest(request: Request):
    return FileResponse(HERE / "static" / "manifest.webmanifest", media_type="application/manifest+json")


async def service_worker(request: Request):
    return FileResponse(HERE / "static" / "sw.js", media_type="application/javascript")


async def offline(request: Request):
    return _page(request, "offline.html")


async def icon_192(request: Request):
    return Response(render_portal_icon_png(192, maskable=False), media_type="image/png")


async def icon_512(request: Request):
    return Response(render_portal_icon_png(512, maskable=False), media_type="image/png")


async def icon_maskable_512(request: Request):
    return Response(render_portal_icon_png(512, maskable=True), media_type="image/png")


async def apple_touch_icon(request: Request):
    return Response(render_portal_icon_png(180, maskable=True), media_type="image/png")


def create_app(db_path: Optional[str] = None) -> Starlette:
    app = Starlette(
        routes=[
            Route("/", index),
            Route("/login", login, methods=["GET", "POST"]),
            Route("/change-password", change_password, methods=["GET", "POST"]),
            Route("/logout", logout, methods=["GET", "POST"]),
            Route("/home", home),
            Route("/attendance", attendance, methods=["GET", "POST"]),
            Route("/attendance/correction/cancel", cancel_correction, methods=["POST"]),
            Route("/attendance/dtr.csv", dtr_csv),
            Route("/schedule", schedule, methods=["GET", "POST"]),
            Route("/leave/cancel", cancel_leave, methods=["POST"]),
            Route("/notifications/read", read_notifications, methods=["POST"]),
            Route("/profile", profile, methods=["GET", "POST"]),
            Route("/appearance", appearance, methods=["POST"]),
            Route("/manifest.webmanifest", manifest),
            Route("/sw.js", service_worker),
            Route("/offline", offline),
            Route("/icon-192.png", icon_192),
            Route("/icon-512.png", icon_512),
            Route("/icon-maskable-512.png", icon_maskable_512),
            Route("/apple-touch-icon.png", apple_touch_icon),
            Mount("/static", StaticFiles(directory=str(HERE / "static")), name="static"),
        ],
        middleware=[Middleware(SecurityHeaders)],
    )
    app.state.db = AttendanceDatabase(db_path=db_path) if db_path else AttendanceDatabase()
    app.state.accounts = pa.PortalAccounts(app.state.db)
    return app
