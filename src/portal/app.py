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

import hashlib
import hmac
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import PlainTextResponse, RedirectResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates

from src.database import portal_accounts as pa
from src.database.db_manager import AttendanceDatabase

HERE = Path(__file__).resolve().parent
COOKIE = "dccp_portal"
templates = Jinja2Templates(directory=str(HERE / "templates"))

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
            "frame-ancestors 'none'; form-action 'self'; base-uri 'none'")
        if request.url.path not in ("/static/portal.css",):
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


async def home(request: Request):
    emp_id, redirect = _require(request)
    if redirect:
        return redirect
    employee = request.app.state.db.get_employee(emp_id) or {"employee_id": emp_id, "full_name": emp_id}
    return _page(request, "home.html", employee=employee, tab="home",
                 welcome=request.query_params.get("welcome") == "1")


async def coming_soon(request: Request):
    emp_id, redirect = _require(request)
    if redirect:
        return redirect
    tab = request.url.path.strip("/")
    return _page(request, "coming_soon.html", tab=tab, title=tab.capitalize())


def create_app(db_path: Optional[str] = None) -> Starlette:
    app = Starlette(
        routes=[
            Route("/", index),
            Route("/login", login, methods=["GET", "POST"]),
            Route("/change-password", change_password, methods=["GET", "POST"]),
            Route("/logout", logout, methods=["GET", "POST"]),
            Route("/home", home),
            Route("/attendance", coming_soon),
            Route("/schedule", coming_soon),
            Route("/profile", coming_soon),
            Mount("/static", StaticFiles(directory=str(HERE / "static")), name="static"),
        ],
        middleware=[Middleware(SecurityHeaders)],
    )
    app.state.db = AttendanceDatabase(db_path=db_path) if db_path else AttendanceDatabase()
    app.state.accounts = pa.PortalAccounts(app.state.db)
    return app
