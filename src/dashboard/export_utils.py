import os
import sqlite3
from pathlib import Path
import pandas as pd

from src.database.db_manager import AttendanceDatabase

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "attendance.db"


def _resolve_path(db_path=None):
    if db_path is None:
        env_path = os.getenv("DCCP_DB_PATH")
        return Path(env_path) if env_path else DEFAULT_DB_PATH
    return Path(db_path)


def get_db_connection(db_path=None):
    """Establishes a connection to the SQLite database, upgrading its schema if needed."""
    path = _resolve_path(db_path)
    # Creates missing tables/columns (e.g. on a database from an older version).
    AttendanceDatabase(db_path=path)
    conn = sqlite3.connect(str(path))
    return conn


def fetch_attendance_logs(db_path=None):
    """
    Queries all attendance records joined with employee names and categories.

    Rows are ordered by their most recent activity (time-in, time-out or block),
    newest first.
    """
    conn = get_db_connection(db_path)

    query = """
        SELECT
            l.employee_id,
            COALESCE(e.full_name, 'Unknown / Not Enrolled') AS full_name,
            CASE
                WHEN e.employee_id IS NULL THEN 'Not Enrolled'
                ELSE COALESCE(e.category, 'Unassigned')
            END AS category,
            l.date,
            l.time_in,
            l.time_out,
            l.spoof_status,
            l.id AS log_id,
            l.time_in_manual,
            l.time_out_manual,
            CASE
                WHEN l.time_in_manual = 1 THEN 'HR: added'
                WHEN l.time_out_manual = 1 THEN 'HR: time-out fixed'
                ELSE 'Scanner'
            END AS entry,
            COALESCE(l.last_event_at, datetime(l.created_at, 'localtime')) AS last_activity
        FROM logs l
        LEFT JOIN employees e ON l.employee_id = e.employee_id
        ORDER BY last_activity DESC, l.id DESC
    """

    try:
        df = pd.read_sql_query(query, conn)
        return df
    except Exception as e:
        print(f"Database error: {e}")
        return pd.DataFrame()  # Return empty dataframe on failure
    finally:
        conn.close()


def fetch_enrolled_employees(db_path=None):
    """Queries the database for all enrolled employee profiles."""
    conn = get_db_connection(db_path)
    query = """
        SELECT employee_id, full_name, COALESCE(category, 'Unassigned') AS category,
               email, contact_number,
               datetime(created_at, 'localtime') AS created_at, updated_at
        FROM employees
        ORDER BY full_name ASC
    """
    try:
        df = pd.read_sql_query(query, conn)
        return df
    except Exception as e:
        print(f"Database error fetching employees: {e}")
        return pd.DataFrame()
    finally:
        conn.close()


def convert_df_to_csv(df):
    """Converts a Pandas dataframe to a CSV format for Streamlit downloading."""
    return df.to_csv(index=False).encode("utf-8")
