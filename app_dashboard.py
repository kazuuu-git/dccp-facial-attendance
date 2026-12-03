import streamlit as st
from src.dashboard import ui_views
from src.database import backup, test_data
from src.database.days_off import DaysOff
from src.database.db_manager import AttendanceDatabase

st.set_page_config(
    page_title="HR Admin Dashboard | DCCP",
    layout="wide",
    initial_sidebar_state="expanded",
    # With toolbarMode = "minimal" (.streamlit/config.toml) the top-right menu
    # shows only these items plus the light/dark/system theme picker.
    menu_items={
        "About": "**DCCP AI Facial Attendance System** — HR Admin Dashboard.\n\n"
                 "Facial recognition with passive liveness detection, schedules, analytics "
                 "and the Daily Time Record.",
    },
)

def render_backups(db):
    """Sidebar: back up now, and restore a backup (asks for confirmation)."""
    backups = backup.list_backups(db)
    flash = st.session_state.pop("backup_flash", None)
    if flash:
        st.success(flash)
    if backups:
        st.caption(f"Last backup: {backups[0]['created']:%b %d, %I:%M %p}. A backup is made every day; "
                   f"the newest {backup.KEEP_BACKUPS} are kept in {backup.backup_dir(db)}.")
    else:
        st.caption(f"No backups yet. They are saved in {backup.backup_dir(db)}.")
    if st.button("Back up now", icon=":material/save:", use_container_width=True, key="backup_now"):
        path = backup.create_backup(db, reason="manual", actor=ui_views.DASHBOARD_ACTOR)
        st.session_state["backup_flash"] = f"Saved {path.name}."
        st.rerun()
    if not backups:
        return
    labels = {f"{b['created']:%b %d, %Y %I:%M %p} · {b['reason']}": b["name"] for b in backups}
    choice = st.selectbox("Restore a backup", list(labels), index=None, placeholder="Choose a backup",
                          key="restore_choice")
    if choice:
        ok, details = backup.check_backup(backup.backup_dir(db) / labels[choice])
        if not ok:
            st.error(details)
            return
        st.caption(f"This backup has {details}.")
        sure = st.checkbox("Replace all current records with this backup", key="restore_confirm")
        if st.button("Restore", icon=":material/restore:", disabled=not sure, use_container_width=True,
                     key="restore_backup"):
            try:
                safety = backup.restore_backup(db, labels[choice], actor=ui_views.DASHBOARD_ACTOR)
            except (KeyError, ValueError) as e:
                st.error(str(e).strip("'\""))
                return
            st.session_state["backup_flash"] = (f"Restored the backup from {choice.split(' · ')[0]}. "
                                                f"The records from before are saved as {safety.name}.")
            for key in ("restore_choice", "restore_confirm"):
                st.session_state.pop(key, None)
            st.rerun()


def main():
    st.markdown("""
        <style>
        /* :not(:disabled) keeps Streamlit's own disabled styling visible. */
        button[kind="primary"]:not(:disabled),
        button[kind="primaryFormSubmit"]:not(:disabled) {
            background-color: #2563eb !important;
            border-color: #2563eb !important;
            color: white !important;
        }
        button[kind="primary"]:not(:disabled):hover,
        button[kind="primary"]:not(:disabled):active,
        button[kind="primary"]:not(:disabled):focus,
        button[kind="primaryFormSubmit"]:not(:disabled):hover,
        button[kind="primaryFormSubmit"]:not(:disabled):active,
        button[kind="primaryFormSubmit"]:not(:disabled):focus {
            background-color: #1d4ed8 !important;
            border-color: #1d4ed8 !important;
            color: white !important;
        }
        button[kind="primary"]:focus-visible,
        button[kind="primaryFormSubmit"]:focus-visible {
            outline: 2px solid #60a5fa !important;
            outline-offset: 2px;
        }
        /* Destructive controls: distinct from the blue active-navigation button. */
        .st-key-reset_everything button[kind],
        .st-key-delete_employee button[kind]:not(:disabled) {
            background-color: #b91c1c !important;
            border-color: #b91c1c !important;
            color: white !important;
        }
        .st-key-reset_everything button[kind]:hover,
        .st-key-reset_everything button[kind]:active,
        .st-key-reset_everything button[kind]:focus,
        .st-key-delete_employee button[kind]:not(:disabled):hover,
        .st-key-delete_employee button[kind]:not(:disabled):active,
        .st-key-delete_employee button[kind]:not(:disabled):focus {
            background-color: #991b1b !important;
            border-color: #991b1b !important;
        }
        </style>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("""
        <div style="padding-bottom: 10px;">
            <h2 style="margin-bottom: 0px; color: #3b82f6;">DCCP Console</h2>
            <p style="margin-top: 5px; font-size: 0.95rem; color: inherit; opacity: 0.7;">AI Facial Attendance System</p>
        </div>
    """, unsafe_allow_html=True)

    # 1. Pages grouped by how often an admin uses them: daily monitoring first,
    #    people management next, records and oversight last.
    menu_groups = {
        "Monitoring": {
            "Overview": {
                "func": ui_views.render_overview_view,
                "icon": ":material/dashboard:"
            },
            "Live Attendance Logs": {
                "func": ui_views.render_logs_view,
                "icon": ":material/monitoring:"
            },
            "Tickets": {
                "func": ui_views.render_tickets_view,
                "icon": ":material/confirmation_number:"
            },
            "Attendance Corrections": {
                "func": ui_views.render_corrections_view,
                "icon": ":material/edit_calendar:"
            },
        },
        "Personnel": {
            "Manage Personnel": {
                "func": ui_views.render_manage_personnel_view,
                "icon": ":material/badge:"
            },
            "Enroll New Employee": {
                "func": ui_views.render_enrollment_view,
                "icon": ":material/person_add:"
            },
            "Schedules": {
                "func": ui_views.render_schedules_view,
                "icon": ":material/calendar_month:"
            },
            "Leave & Holidays": {
                "func": ui_views.render_leave_view,
                "icon": ":material/event_busy:"
            },
            "Late Policy": {
                "func": ui_views.render_late_policy_view,
                "icon": ":material/gavel:"
            },
        },
        "Records": {
            "Analytics": {
                "func": ui_views.render_analytics_view,
                "icon": ":material/insights:"
            },
            "Daily Time Record": {
                "func": ui_views.render_dtr_view,
                "icon": ":material/event_note:"
            },
            "Export Attendance": {
                "func": ui_views.render_export_view,
                "icon": ":material/folder_zip:"
            },
            "Audit Log": {
                "func": ui_views.render_audit_view,
                "icon": ":material/history:"
            },
        },
    }
    menu_options = {name: config for group in menu_groups.values() for name, config in group.items()}

    if st.session_state.get("current_view") not in menu_options:
        st.session_state.current_view = "Overview"

    # Pending tickets and open security alerts are counted next to their pages.
    db = AttendanceDatabase()
    try:
        backup.auto_backup_if_due(db)
    except Exception as e:  # never block the dashboard over a backup problem
        st.sidebar.warning(f"Daily backup failed: {e}")
    st.fragment(ui_views.watch_requests, run_every=ui_views.REQUEST_CHECK_SECONDS)()
    pending_tickets = len(db.list_tickets(status="PENDING"))
    open_alerts = sum(not a["acknowledged"] for a in db.find_security_alerts())
    pending_leave = len(DaysOff(db).list_leave(status="PENDING"))
    pending_policy = len(ui_views.policy_check(db)["pending"])
    pending_fixes = len(ui_views.corrections.list_corrections(db, status="PENDING"))
    badges = {"Tickets": f" ({pending_tickets})" if pending_tickets else "",
              "Leave & Holidays": f" ({pending_leave})" if pending_leave else "",
              "Late Policy": f" ({pending_policy})" if pending_policy else "",
              "Attendance Corrections": f" ({pending_fixes})" if pending_fixes else "",
              "Overview": f" (⚠ {open_alerts})" if open_alerts else ""}

    # 2. Apply the 'icon' parameter directly to the buttons
    for group_name, group in menu_groups.items():
        st.sidebar.markdown(
            f"<p style='color: inherit; opacity: 0.7; font-size: 0.8rem; font-weight: 600; "
            f"letter-spacing: 0.04em; text-transform: uppercase; margin: 10px 0 4px 0;'>{group_name}</p>",
            unsafe_allow_html=True,
        )
        for view_name, config in group.items():
            is_active = (st.session_state.current_view == view_name)
            button_type = "primary" if is_active else "secondary"
            label = view_name + badges.get(view_name, "")

            if st.sidebar.button(label, icon=config["icon"], type=button_type, use_container_width=True,
                                 key=f"nav_{view_name}"):
                st.session_state.current_view = view_name
                st.rerun()

    st.sidebar.markdown("---")
    with st.sidebar.expander("Backups", icon=":material/backup:"):
        render_backups(db)

    st.sidebar.subheader("⚙️ Testing Controls")
    
    with st.sidebar.expander("Test Data"):
        st.caption("Adds 6 TEST- employees with schedules (including a weekly class timetable), "
                   "30 days of attendance, blocked attempts and tickets. Real records are not touched. "
                   "Loading again refreshes the dates to today. Test employees can sign in to the "
                   "Employee Portal with the test password in src/database/test_data.py.")
        if st.button("Load Test Data", icon=":material/dataset:", use_container_width=True, key="load_test_data"):
            result = test_data.load_test_data(AttendanceDatabase(), actor=ui_views.DASHBOARD_ACTOR)
            st.session_state["schedules_flash"] = (
                f"Loaded test data: {result['employees']} TEST- employees, {result['log_rows']} log rows, "
                f"{result['tickets']} tickets. TEST-F01 has a weekly class timetable."
            )
            st.session_state.current_view = "Schedules"
            st.session_state["schedule_employee"] = "TEST-F01 — " + test_data.TEST_EMPLOYEES[0][1]
            st.rerun()
        if st.button("Clear Test Data", icon=":material/delete:", use_container_width=True, key="clear_test_data"):
            removed = test_data.clear_test_data(AttendanceDatabase(), actor=ui_views.DASHBOARD_ACTOR)
            st.session_state["test_data_flash"] = (
                f"Removed {removed['employees_removed']} TEST- employees and {removed['logs_removed']} log rows."
                if removed.get("employees_removed") else "There is no test data to clear."
            )
            st.rerun()
        flash = st.session_state.pop("test_data_flash", None)
        if flash:
            st.info(flash)
        st.caption("Example tickets: sample change requests (marked EXAMPLE) for up to 4 employees. "
                   "Approving one really changes that employee's details.")
        if st.button("Add Example Tickets", icon=":material/confirmation_number:", use_container_width=True,
                     key="add_example_tickets"):
            created = AttendanceDatabase().create_example_tickets(actor=ui_views.DASHBOARD_ACTOR)
            if created:
                st.session_state["tickets_flash"] = f"Added {len(created)} example ticket(s)."
                st.session_state.current_view = "Tickets"
                st.rerun()
            st.warning("No example tickets added: enroll employees first, or every employee "
                       "already has a pending request.")

    with st.sidebar.expander("Reset Database / Logs"):
        st.caption("Convenient shortcuts for capstone testing cycles:")
        # You can add Material Icons to the testing buttons as well!
        st.caption("A backup is saved first, so a reset can be undone under Backups.")
        if st.button("Clear Logs Only", icon=":material/delete_sweep:", use_container_width=True):
            db = AttendanceDatabase()
            backup.create_backup(db, reason="before-reset")
            db.reset_database(clear_employees=False, clear_logs=True, actor=ui_views.DASHBOARD_ACTOR)
            st.success("Attendance logs cleared!")
            st.rerun()

        if st.button("Reset Everything", type="primary", icon=":material/warning:", use_container_width=True, key="reset_everything"):
            db = AttendanceDatabase()
            backup.create_backup(db, reason="before-reset")
            db.reset_database(clear_employees=True, clear_logs=True, actor=ui_views.DASHBOARD_ACTOR)
            st.warning("Database completely reset!")
            st.rerun()

    # 3. Execute the function stored inside the dictionary
    menu_options[st.session_state.current_view]["func"]()


if __name__ == "__main__":
    main()