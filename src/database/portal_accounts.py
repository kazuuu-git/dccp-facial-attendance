"""
Employee portal accounts.

- HR creates an account for an enrolled employee from the dashboard. A random
  temporary password is shown once; it expires after TEMP_PASSWORD_HOURS and
  must be changed at the first login.
- Only a salted scrypt hash is stored (Python standard library, no extra
  packages). Passwords are never stored or logged.
- MAX_FAILED_ATTEMPTS wrong passwords in a row lock the account for
  LOCK_MINUTES. HR can reset the password (which also unlocks) or disable
  the account.
- Creating, resetting, disabling/enabling, locking and password changes are
  recorded in the audit log (never the password).
"""

import base64
import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from src.database.db_manager import SYSTEM_ACTOR, AttendanceDatabase

TEMP_PASSWORD_HOURS = 72
MAX_FAILED_ATTEMPTS = 5
LOCK_MINUTES = 15
# A signed-in phone stays signed in this long at most, and is signed out
# after SESSION_IDLE_HOURS without use.
SESSION_DAYS = 7
SESSION_IDLE_HOURS = 72
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128

# scrypt cost: ~16 MB memory, a few tens of milliseconds per check.
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2 ** 14, 8, 1
_TS = "%Y-%m-%d %H:%M:%S"
# No 0/O, 1/l/I: easy to read aloud and type on a phone.
_TEMP_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789"

# Login results
OK = "ok"
MUST_CHANGE = "must_change"
INVALID = "invalid"
LOCKED = "locked"
DISABLED = "disabled"
EXPIRED = "expired"

# Account states shown on the dashboard
STATE_NONE = "No account"
STATE_ACTIVE = "Active"
STATE_TEMP = "Waiting for first login"
STATE_EXPIRED = "Temporary password expired"
STATE_LOCKED = "Locked"
STATE_DISABLED = "Disabled"


def portal_actor(employee_id: str) -> str:
    """Audit-log actor for actions an employee takes in the portal."""
    return f"Employee {employee_id} (portal)"


# ----------------------------------------------------------------- passwords

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P,
                            maxmem=64 * 1024 * 1024)
    return "scrypt${}${}${}${}${}".format(_SCRYPT_N, _SCRYPT_R, _SCRYPT_P,
                                          base64.b64encode(salt).decode(), base64.b64encode(digest).decode())


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(digest_b64)
        actual = hashlib.scrypt(password.encode("utf-8"), salt=base64.b64decode(salt_b64), n=int(n), r=int(r),
                                p=int(p), maxmem=64 * 1024 * 1024, dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


# Used so a login with an unknown Employee ID takes as long as a real one.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def generate_temp_password() -> str:
    """Like 'Kp7w-Rm3x': 8 random characters (~45 bits) in two groups."""
    chars = "".join(secrets.choice(_TEMP_ALPHABET) for _ in range(8))
    return f"{chars[:4]}-{chars[4:]}"


def password_problems(password: str, employee_id: str = "") -> List[str]:
    """Reasons a new password is not allowed (empty list = acceptable)."""
    problems = []
    if len(password) < MIN_PASSWORD_LENGTH:
        problems.append(f"Use at least {MIN_PASSWORD_LENGTH} characters.")
    if len(password) > MAX_PASSWORD_LENGTH:
        problems.append(f"Use at most {MAX_PASSWORD_LENGTH} characters.")
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        problems.append("Use at least one letter and one number.")
    if employee_id and employee_id.lower() in password.lower():
        problems.append("Do not include your Employee ID.")
    return problems


# ------------------------------------------------------------------ accounts

@dataclass
class LoginResult:
    status: str
    employee_id: Optional[str] = None
    locked_until: Optional[datetime] = None

    @property
    def signed_in(self) -> bool:
        return self.status in (OK, MUST_CHANGE)


class PortalAccounts:
    def __init__(self, db: Optional[AttendanceDatabase] = None):
        self.db = db or AttendanceDatabase()

    # -- reading
    def get(self, employee_id: str) -> Optional[dict]:
        """Account details without the password hash, or None."""
        conn = self.db._get_connection()
        try:
            row = conn.execute("SELECT * FROM portal_accounts WHERE employee_id = ?;",
                               (employee_id.strip(),)).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        account = dict(row)
        account.pop("password_hash", None)
        return account

    def state(self, employee_id: str, now: Optional[datetime] = None) -> str:
        return account_state(self.get(employee_id), now)

    def states(self, now: Optional[datetime] = None) -> Dict[str, str]:
        """employee_id -> state for every account."""
        conn = self.db._get_connection()
        try:
            rows = [dict(r) for r in conn.execute("SELECT * FROM portal_accounts;").fetchall()]
        finally:
            conn.close()
        return {r["employee_id"]: account_state(r, now) for r in rows}

    # -- HR actions (dashboard)
    def create(self, employee_id: str, actor: str = SYSTEM_ACTOR, now: Optional[datetime] = None) -> str:
        """Creates an account and returns its temporary password (show it once)."""
        employee_id = employee_id.strip()
        now = now or datetime.now()
        temp = generate_temp_password()
        with self.db._write_transaction() as cursor:
            if cursor.execute("SELECT 1 FROM employees WHERE employee_id = ?;", (employee_id,)).fetchone() is None:
                raise KeyError(f"Employee {employee_id} is not enrolled.")
            if cursor.execute("SELECT 1 FROM portal_accounts WHERE employee_id = ?;",
                              (employee_id,)).fetchone() is not None:
                raise ValueError(f"{employee_id} already has a portal account. Use Reset password instead.")
            expires = (now + timedelta(hours=TEMP_PASSWORD_HOURS)).strftime(_TS)
            cursor.execute(
                "INSERT INTO portal_accounts (employee_id, password_hash, must_change, temp_expires_at, "
                "created_at, updated_at) VALUES (?, ?, 1, ?, ?, ?);",
                (employee_id, hash_password(temp), expires, now.strftime(_TS), now.strftime(_TS)),
            )
            self.db._write_audit(cursor, actor, "PORTAL_ACCOUNT_CREATED", employee_id,
                                 {"temporary_password_expires": expires})
        return temp

    def reset_password(self, employee_id: str, actor: str = SYSTEM_ACTOR, now: Optional[datetime] = None) -> str:
        """New temporary password (also unlocks and requires a change at next login)."""
        employee_id = employee_id.strip()
        now = now or datetime.now()
        temp = generate_temp_password()
        expires = (now + timedelta(hours=TEMP_PASSWORD_HOURS)).strftime(_TS)
        with self.db._write_transaction() as cursor:
            updated = cursor.execute(
                "UPDATE portal_accounts SET password_hash = ?, must_change = 1, temp_expires_at = ?, "
                "failed_attempts = 0, locked_until = NULL, updated_at = ? WHERE employee_id = ?;",
                (hash_password(temp), expires, now.strftime(_TS), employee_id),
            ).rowcount
            if not updated:
                raise KeyError(f"{employee_id} has no portal account.")
            cursor.execute("DELETE FROM portal_sessions WHERE employee_id = ?;", (employee_id,))
            self.db._write_audit(cursor, actor, "PORTAL_PASSWORD_RESET", employee_id,
                                 {"temporary_password_expires": expires})
        return temp

    def set_disabled(self, employee_id: str, disabled: bool, actor: str = SYSTEM_ACTOR) -> None:
        employee_id = employee_id.strip()
        with self.db._write_transaction() as cursor:
            updated = cursor.execute(
                "UPDATE portal_accounts SET disabled = ?, updated_at = ? WHERE employee_id = ?;",
                (int(bool(disabled)), datetime.now().strftime(_TS), employee_id),
            ).rowcount
            if not updated:
                raise KeyError(f"{employee_id} has no portal account.")
            if disabled:
                cursor.execute("DELETE FROM portal_sessions WHERE employee_id = ?;", (employee_id,))
            self.db._write_audit(cursor, actor,
                                 "PORTAL_ACCOUNT_DISABLED" if disabled else "PORTAL_ACCOUNT_ENABLED", employee_id)

    # -- employee actions (portal)
    def authenticate(self, employee_id: str, password: str, now: Optional[datetime] = None) -> LoginResult:
        """
        Checks a login. Unknown IDs and wrong passwords both return INVALID (the
        portal shows the same message). Wrong passwords count towards a lock.
        """
        employee_id = (employee_id or "").strip()
        now = now or datetime.now()
        with self.db._write_transaction() as cursor:
            row = cursor.execute("SELECT * FROM portal_accounts WHERE employee_id = ?;", (employee_id,)).fetchone()
            if row is None:
                verify_password(password or "", _DUMMY_HASH)
                return LoginResult(INVALID)
            locked_until = _parse(row["locked_until"])
            if locked_until and locked_until > now:
                return LoginResult(LOCKED, employee_id, locked_until)
            if not verify_password(password or "", row["password_hash"]):
                attempts = row["failed_attempts"] + 1
                if attempts >= MAX_FAILED_ATTEMPTS:
                    until = now + timedelta(minutes=LOCK_MINUTES)
                    cursor.execute("UPDATE portal_accounts SET failed_attempts = 0, locked_until = ? "
                                   "WHERE employee_id = ?;", (until.strftime(_TS), employee_id))
                    self.db._write_audit(cursor, SYSTEM_ACTOR, "PORTAL_ACCOUNT_LOCKED", employee_id,
                                         {"failed_attempts": attempts, "locked_minutes": LOCK_MINUTES})
                    return LoginResult(LOCKED, employee_id, until)
                cursor.execute("UPDATE portal_accounts SET failed_attempts = ? WHERE employee_id = ?;",
                               (attempts, employee_id))
                return LoginResult(INVALID)
            # Correct password from here on.
            if row["disabled"]:
                return LoginResult(DISABLED, employee_id)
            expires = _parse(row["temp_expires_at"])
            if row["must_change"] and expires and expires <= now:
                return LoginResult(EXPIRED, employee_id)
            cursor.execute("UPDATE portal_accounts SET failed_attempts = 0, locked_until = NULL, "
                           "last_login_at = ? WHERE employee_id = ?;", (now.strftime(_TS), employee_id))
            return LoginResult(MUST_CHANGE if row["must_change"] else OK, employee_id)

    def change_password(self, employee_id: str, current: str, new: str, now: Optional[datetime] = None,
                        keep_session: Optional[str] = None) -> None:
        """
        Raises ValueError with a message for the employee if it cannot be changed.
        Other signed-in sessions are signed out; `keep_session` (a token) stays.
        """
        employee_id = employee_id.strip()
        now = now or datetime.now()
        problems = password_problems(new, employee_id)
        if current == new:
            problems.append("Choose a password different from the current one.")
        with self.db._write_transaction() as cursor:
            row = cursor.execute("SELECT * FROM portal_accounts WHERE employee_id = ?;", (employee_id,)).fetchone()
            if row is None or row["disabled"]:
                raise ValueError("This account cannot be used. Please contact HR.")
            if not verify_password(current or "", row["password_hash"]):
                raise ValueError("Your current password is not correct.")
            expires = _parse(row["temp_expires_at"])
            if row["must_change"] and expires and expires <= now:
                raise ValueError("Your temporary password has expired. Ask HR for a new one.")
            if problems:
                raise ValueError(" ".join(problems))
            cursor.execute(
                "UPDATE portal_accounts SET password_hash = ?, must_change = 0, temp_expires_at = NULL, "
                "failed_attempts = 0, locked_until = NULL, password_changed_at = ?, updated_at = ? "
                "WHERE employee_id = ?;",
                (hash_password(new), now.strftime(_TS), now.strftime(_TS), employee_id),
            )
            cursor.execute("DELETE FROM portal_sessions WHERE employee_id = ? AND token_hash <> ?;",
                           (employee_id, _token_hash(keep_session) if keep_session else ""))
            self.db._write_audit(cursor, portal_actor(employee_id), "PORTAL_PASSWORD_CHANGED", employee_id,
                                 {"first_login": bool(row["must_change"])})


    # -- sessions (portal sign-in)
    def start_session(self, employee_id: str, now: Optional[datetime] = None) -> str:
        """Returns a new random session token for the cookie; only its hash is stored."""
        now = now or datetime.now()
        token = secrets.token_urlsafe(32)
        with self.db._write_transaction() as cursor:
            cursor.execute("DELETE FROM portal_sessions WHERE expires_at <= ?;", (now.strftime(_TS),))
            cursor.execute(
                "INSERT INTO portal_sessions (token_hash, employee_id, created_at, last_seen_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?);",
                (_token_hash(token), employee_id, now.strftime(_TS), now.strftime(_TS),
                 (now + timedelta(days=SESSION_DAYS)).strftime(_TS)),
            )
        return token

    def session_employee(self, token: Optional[str], now: Optional[datetime] = None) -> Optional[str]:
        """
        Employee ID for a valid session token, or None (unknown, expired, idle
        too long, or the account was disabled/removed). Refreshes last use.
        """
        if not token:
            return None
        now = now or datetime.now()
        with self.db._write_transaction() as cursor:
            row = cursor.execute(
                "SELECT s.employee_id, s.last_seen_at, s.expires_at, a.disabled FROM portal_sessions s "
                "JOIN portal_accounts a ON a.employee_id = s.employee_id WHERE s.token_hash = ?;",
                (_token_hash(token),),
            ).fetchone()
            if row is None:
                return None
            expires, last_seen = _parse(row["expires_at"]), _parse(row["last_seen_at"])
            if row["disabled"] or not expires or expires <= now or not last_seen                     or last_seen + timedelta(hours=SESSION_IDLE_HOURS) <= now:
                cursor.execute("DELETE FROM portal_sessions WHERE token_hash = ?;", (_token_hash(token),))
                return None
            cursor.execute("UPDATE portal_sessions SET last_seen_at = ? WHERE token_hash = ?;",
                           (now.strftime(_TS), _token_hash(token)))
            return row["employee_id"]

    def end_session(self, token: Optional[str]) -> None:
        if not token:
            return
        with self.db._write_transaction() as cursor:
            cursor.execute("DELETE FROM portal_sessions WHERE token_hash = ?;", (_token_hash(token),))


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _parse(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.strptime(value, _TS)
    except ValueError:
        return None


def account_state(account: Optional[dict], now: Optional[datetime] = None) -> str:
    """Plain-language state of an account row (with or without the hash)."""
    if account is None:
        return STATE_NONE
    now = now or datetime.now()
    if account["disabled"]:
        return STATE_DISABLED
    locked = _parse(account.get("locked_until"))
    if locked and locked > now:
        return STATE_LOCKED
    if account["must_change"]:
        expires = _parse(account.get("temp_expires_at"))
        return STATE_EXPIRED if expires and expires <= now else STATE_TEMP
    return STATE_ACTIVE
