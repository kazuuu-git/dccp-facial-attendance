"""
Pictures taken by the scanner during repeated blocked attempts.

When the same person (or an unrecognised face, "UNKNOWN") is blocked
ALERT_THRESHOLD times in a row, each attempt within ALERT_WINDOW_MINUTES of
the previous one, the scanner saves the camera picture. That is the same rule
that raises a security alert on the dashboard, so every alert has a picture
of who was at the scanner. Another picture is taken at twice and three times
the threshold (at most MAX_PER_BURST per burst).

Pictures are saved in data/snapshots next to the database (ignored by git:
they show faces) and deleted after KEEP_DAYS days, or when the logs are
cleared.
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

from src.database.db_manager import ALERT_THRESHOLD, ALERT_WINDOW_MINUTES, AttendanceDatabase

KEEP_DAYS = 30
MAX_PER_BURST = 3
_TS = "%Y-%m-%d %H:%M:%S"


def snapshot_dir(db: AttendanceDatabase) -> Path:
    return Path(db.db_path).parent / "snapshots"


def blocked_burst_count(db: AttendanceDatabase, employee_id: Optional[str],
                        window_minutes: float = ALERT_WINDOW_MINUTES) -> int:
    """
    How many blocked attempts in a row the person has right now: the latest
    attempt, plus each earlier one within `window_minutes` of the next.
    """
    conn = db._get_connection()
    try:
        rows = conn.execute(
            "SELECT last_event_at FROM logs WHERE employee_id = ? AND spoof_status LIKE 'Failed%' "
            "ORDER BY last_event_at DESC, id DESC LIMIT 200;",
            (employee_id or "UNKNOWN",),
        ).fetchall()
    finally:
        conn.close()
    window = timedelta(minutes=window_minutes)
    count, previous = 0, None
    for (stamp,) in rows:
        at = datetime.strptime(stamp, _TS)
        if previous is not None and previous - at > window:
            break
        count, previous = count + 1, at
    return count


def should_take(count: int, threshold: int = ALERT_THRESHOLD) -> bool:
    """A picture at the threshold, twice it and three times it."""
    return count >= threshold and count % threshold == 0 and count // threshold <= MAX_PER_BURST


def save_snapshot(db: AttendanceDatabase, employee_id: Optional[str], image_bgr, blocked_count: int,
                  now: Optional[datetime] = None) -> Path:
    """Saves the picture as a JPEG and records it; returns the file's path."""
    import cv2

    now = now or datetime.now()
    who = employee_id or "UNKNOWN"
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in who)[:40]
    folder = snapshot_dir(db)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"blocked_{now:%Y%m%d_%H%M%S}_{safe}_{blocked_count}.jpg"
    if not cv2.imwrite(str(path), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        raise OSError(f"Could not save the snapshot to {path}.")
    with db._write_transaction() as cursor:
        cursor.execute(
            "INSERT INTO snapshots (employee_id, taken_at, file_name, blocked_count) VALUES (?, ?, ?, ?);",
            (who, now.strftime(_TS), path.name, int(blocked_count)),
        )
        db._write_audit(cursor, "Attendance scanner", "SNAPSHOT_TAKEN", who,
                        {"file": path.name, "blocked_attempts": int(blocked_count)})
    return path


def list_snapshots(db: AttendanceDatabase, employee_id: Optional[str] = None, since: Optional[str] = None,
                   until: Optional[str] = None) -> List[dict]:
    """Snapshots (newest first) whose files still exist, each with its `path`."""
    where, params = [], []
    for clause, value in (("employee_id = ?", employee_id), ("taken_at >= ?", since), ("taken_at <= ?", until)):
        if value is not None:
            where.append(clause)
            params.append(value)
    conn = db._get_connection()
    try:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM snapshots" + (" WHERE " + " AND ".join(where) if where else "")
            + " ORDER BY taken_at DESC, id DESC;", tuple(params)).fetchall()]
    finally:
        conn.close()
    folder = snapshot_dir(db)
    for r in rows:
        r["path"] = folder / Path(r["file_name"]).name
    return [r for r in rows if r["path"].is_file()]


def prune(db: AttendanceDatabase, keep_days: int = KEEP_DAYS, now: Optional[datetime] = None) -> int:
    """Deletes snapshots older than `keep_days`; returns how many."""
    cutoff = ((now or datetime.now()) - timedelta(days=keep_days)).strftime(_TS)
    with db._write_transaction() as cursor:
        old = [r[0] for r in cursor.execute("SELECT file_name FROM snapshots WHERE taken_at < ?;", (cutoff,))]
        cursor.execute("DELETE FROM snapshots WHERE taken_at < ?;", (cutoff,))
    folder = snapshot_dir(db)
    for name in old:
        (folder / Path(name).name).unlink(missing_ok=True)
    return len(old)
