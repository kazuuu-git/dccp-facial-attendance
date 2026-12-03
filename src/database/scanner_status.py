"""
Scanner check-ins, so the dashboard can tell whether the attendance scanner
is running.

The scanner checks in when it starts, every CHECK_IN_SECONDS while it runs,
and once more when it stops properly ('q'). The dashboard's Overview reads
this: no check-in for OFFLINE_AFTER_SECONDS means the scanner crashed, was
closed without 'q', or the PC is off. Diagnostics mode does not check in
(it writes nothing).

One row per scanner (PC name and camera number), so a second scanner on
another PC or camera shows up separately.
"""

import os
import socket
from datetime import datetime
from typing import List, Optional

from src.database.db_manager import AttendanceDatabase

CHECK_IN_SECONDS = 30
OFFLINE_AFTER_SECONDS = 90
_TS = "%Y-%m-%d %H:%M:%S"

ONLINE, STOPPED, OFFLINE = "online", "stopped", "offline"


def scanner_name(camera_index: int) -> str:
    return f"{socket.gethostname()} · camera {camera_index}"


def check_in(db: AttendanceDatabase, name: str, started_at: datetime, now: Optional[datetime] = None) -> None:
    now = now or datetime.now()
    with db._write_transaction() as cursor:
        cursor.execute(
            "INSERT INTO scanner_status (name, started_at, last_seen, stopped_at, pid) VALUES (?, ?, ?, NULL, ?) "
            "ON CONFLICT(name) DO UPDATE SET started_at = excluded.started_at, last_seen = excluded.last_seen, "
            "stopped_at = NULL, pid = excluded.pid;",
            (name, started_at.strftime(_TS), now.strftime(_TS), os.getpid()),
        )


def mark_stopped(db: AttendanceDatabase, name: str, now: Optional[datetime] = None) -> None:
    now = (now or datetime.now()).strftime(_TS)
    with db._write_transaction() as cursor:
        cursor.execute("UPDATE scanner_status SET stopped_at = ?, last_seen = ? WHERE name = ?;", (now, now, name))


def list_scanners(db: AttendanceDatabase, now: Optional[datetime] = None) -> List[dict]:
    """
    Every scanner that has checked in, most recent first, with `state`
    (online / stopped / offline) and `seconds_ago` since its last check-in.
    """
    now = now or datetime.now()
    conn = db._get_connection()
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM scanner_status ORDER BY last_seen DESC;")]
    finally:
        conn.close()
    for r in rows:
        r["seconds_ago"] = max(0, int((now - datetime.strptime(r["last_seen"], _TS)).total_seconds()))
        r["state"] = STOPPED if r["stopped_at"] else ONLINE if r["seconds_ago"] <= OFFLINE_AFTER_SECONDS else OFFLINE
    return rows
