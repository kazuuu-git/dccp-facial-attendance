"""
Database backups.

- One automatic backup a day: the first time the dashboard or the kiosk
  starts that day (auto_backup_if_due).
- A backup is also taken right before "Reset Everything", "Clear Logs Only"
  and a restore, so those can be undone.
- HR can back up now and restore any backup from the dashboard sidebar.
  A restore brings back the audit log as it was in that backup too; the
  entries made after it stay in the "before-restore" backup, and the new
  DATABASE_RESTORED entry names that file.
- The newest KEEP_BACKUPS files are kept; older ones are deleted.

Copies are made with SQLite's own backup API, so they are consistent even
while the kiosk or portal is writing. They are saved in data/backups next to
the database (ignored by git: they contain face embeddings and personal
details). Set DCCP_BACKUP_DIR to keep them on another drive, for example a
USB drive, which also protects against the PC's own disk failing.
"""

import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from src.database.db_manager import SYSTEM_ACTOR, AttendanceDatabase

KEEP_BACKUPS = 30
_NAME = re.compile(r"^attendance_(\d{8}_\d{6})_([a-z-]+?(?:-\d+)?)\.db$")
REASONS = {"daily": "Daily (automatic)", "manual": "Backed up by HR", "before-reset": "Before a reset",
           "before-restore": "Before a restore"}
REQUIRED_TABLES = {"employees", "logs", "audit_log"}


def backup_dir(db: AttendanceDatabase) -> Path:
    env = os.getenv("DCCP_BACKUP_DIR")
    return Path(env) if env else Path(db.db_path).parent / "backups"


def _ro_uri(path) -> str:
    """Read-only SQLite URI (handles spaces and Windows drive letters)."""
    return Path(path).resolve().as_uri() + "?mode=ro"


def _copy(src_path: Path, dst_path: Path) -> None:
    """Consistent copy of a live SQLite database (written to a temporary name first)."""
    tmp = dst_path.with_suffix(".tmp")
    src = sqlite3.connect(_ro_uri(src_path), uri=True, timeout=15.0)
    try:
        dst = sqlite3.connect(str(tmp))
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()
    os.replace(tmp, dst_path)


def create_backup(db: AttendanceDatabase, reason: str = "manual", actor: Optional[str] = None,
                  now: Optional[datetime] = None, keep: Optional[int] = KEEP_BACKUPS) -> Path:
    """
    Saves a copy of the database and returns its path. With `actor` the
    backup is also recorded in the audit log (after the copy, so the entry is
    not inside the backup itself).
    """
    if reason not in REASONS:
        raise ValueError(f"Unknown backup reason: {reason}")
    folder = backup_dir(db)
    folder.mkdir(parents=True, exist_ok=True)
    now = now or datetime.now()
    path = folder / f"attendance_{now:%Y%m%d_%H%M%S}_{reason}.db"
    n = 1
    while path.exists():  # two backups in the same second
        n += 1
        path = folder / f"attendance_{now:%Y%m%d_%H%M%S}_{reason}-{n}.db"
    _copy(Path(db.db_path), path)
    if actor:
        with db._write_transaction() as cursor:
            db._write_audit(cursor, actor, "BACKUP_CREATED", path.name, {"reason": reason})
    if keep:
        prune(db, keep)
    return path


def list_backups(db: AttendanceDatabase) -> List[dict]:
    """Backups, newest first: name, path, created (datetime), reason label, size in MB."""
    folder = backup_dir(db)
    if not folder.is_dir():
        return []
    out = []
    for p in folder.iterdir():
        m = _NAME.match(p.name)
        if not m or not p.is_file():
            continue
        reason = re.sub(r"-\d+$", "", m.group(2))
        out.append({"name": p.name, "path": p, "created": datetime.strptime(m.group(1), "%Y%m%d_%H%M%S"),
                    "reason": REASONS.get(reason, reason), "size_mb": round(p.stat().st_size / 1_048_576, 2)})
    return sorted(out, key=lambda b: b["name"], reverse=True)


def prune(db: AttendanceDatabase, keep: int = KEEP_BACKUPS) -> int:
    """Deletes all but the newest `keep` backups; returns how many were deleted."""
    old = list_backups(db)[keep:]
    for b in old:
        b["path"].unlink(missing_ok=True)
    return len(old)


def auto_backup_if_due(db: AttendanceDatabase, now: Optional[datetime] = None) -> Optional[Path]:
    """Makes today's automatic backup unless any backup was already made today."""
    now = now or datetime.now()
    if not Path(db.db_path).exists():
        return None
    if any(b["created"].date() == now.date() for b in list_backups(db)):
        return None
    return create_backup(db, reason="daily", now=now)


def check_backup(path: Path) -> Tuple[bool, str]:
    """(usable, message): the file is an intact attendance database."""
    try:
        conn = sqlite3.connect(_ro_uri(path), uri=True)
        try:
            if conn.execute("PRAGMA integrity_check;").fetchone()[0] != "ok":
                return False, "The backup file is damaged."
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table';")}
            if not REQUIRED_TABLES <= tables:
                return False, "This is not an attendance database."
            employees = conn.execute("SELECT COUNT(*) FROM employees;").fetchone()[0]
            logs = conn.execute("SELECT COUNT(*) FROM logs;").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        return False, "The backup file is damaged or not a database."
    return True, f"{employees} employee(s), {logs} log row(s)"


def restore_backup(db: AttendanceDatabase, name: str, actor: str = SYSTEM_ACTOR) -> Path:
    """
    Replaces the current database with the named backup (only files in the
    backup folder can be restored). The current data is backed up first, so
    a restore can itself be undone. Returns that safety backup's path.
    """
    match = next((b for b in list_backups(db) if b["name"] == name), None)
    if match is None:
        raise KeyError(f"There is no backup called {name}.")
    ok, message = check_backup(match["path"])
    if not ok:
        raise ValueError(message)
    safety = create_backup(db, reason="before-restore", keep=None)  # pruning could remove `name` first
    src = sqlite3.connect(_ro_uri(match["path"]), uri=True)
    try:
        dst = sqlite3.connect(str(db.db_path), timeout=15.0)
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()
    restored = AttendanceDatabase(db_path=db.db_path)  # adds tables that older backups do not have
    with restored._write_transaction() as cursor:
        restored._write_audit(cursor, actor, "DATABASE_RESTORED", name, {"safety_backup": safety.name})
    return safety
