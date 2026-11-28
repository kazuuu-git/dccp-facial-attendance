"""
Runs the employee portal:  python -m src.portal [--host 127.0.0.1] [--port 8600]

Uses the same database as the dashboard and scanner (DCCP_DB_PATH, or the
default data/attendance.db). The default host 127.0.0.1 only allows this
computer; phones on the network need --host 0.0.0.0 and HTTPS (later step).
"""

import argparse
import os

import uvicorn

from src.portal.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="DCCP Employee Portal")
    parser.add_argument("--host", default=os.getenv("DCCP_PORTAL_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("DCCP_PORTAL_PORT", "8600")))
    args = parser.parse_args()
    app = create_app(os.getenv("DCCP_DB_PATH") or None)
    print(f"DCCP Employee Portal: http://{args.host}:{args.port}  (database: {app.state.db.db_path})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", server_header=False)


if __name__ == "__main__":
    main()
