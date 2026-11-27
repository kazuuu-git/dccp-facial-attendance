import streamlit as st
from src.dashboard import ui_views
from src.database.db_manager import AttendanceDatabase

st.set_page_config(
    page_title="HR Admin Dashboard | DCCP",
    layout="wide",
    initial_sidebar_state="expanded",
)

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

    # 1. Map views to professional Google Material Icons instead of text emojis
    menu_options = {
        "Live Attendance Logs": {
            "func": ui_views.render_logs_view, 
            "icon": ":material/monitoring:"
        },
        "Enroll New Employee": {
            "func": ui_views.render_enrollment_view, 
            "icon": ":material/person_add:"
        },
        "Manage Personnel": {
            "func": ui_views.render_manage_personnel_view,
            "icon": ":material/badge:"
        },
        "Tickets": {
            "func": ui_views.render_tickets_view,
            "icon": ":material/confirmation_number:"
        },
        "Audit Log": {
            "func": ui_views.render_audit_view,
            "icon": ":material/history:"
        },
        "Export Payroll Data": {
            "func": ui_views.render_export_view, 
            "icon": ":material/folder_zip:"
        },
    }

    if "current_view" not in st.session_state:
        st.session_state.current_view = "Live Attendance Logs"

    st.sidebar.markdown("<p style='color: inherit; opacity: 0.7; font-size: 0.9rem; margin-bottom: 5px;'>Navigation</p>", unsafe_allow_html=True)

    # Pending ticket count shown next to the Tickets button.
    pending_tickets = len(AttendanceDatabase().list_tickets(status="PENDING"))

    # 2. Apply the 'icon' parameter directly to the buttons
    for view_name, config in menu_options.items():
        is_active = (st.session_state.current_view == view_name)
        button_type = "primary" if is_active else "secondary"
        label = f"{view_name} ({pending_tickets})" if view_name == "Tickets" and pending_tickets else view_name

        if st.sidebar.button(label, icon=config["icon"], type=button_type, use_container_width=True,
                             key=f"nav_{view_name}"):
            st.session_state.current_view = view_name
            st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Testing Controls")
    
    with st.sidebar.expander("Reset Database / Logs"):
        st.caption("Convenient shortcuts for capstone testing cycles:")
        # You can add Material Icons to the testing buttons as well!
        if st.button("Clear Logs Only", icon=":material/delete_sweep:", use_container_width=True):
            db = AttendanceDatabase()
            db.reset_database(clear_employees=False, clear_logs=True, actor=ui_views.DASHBOARD_ACTOR)
            st.success("Attendance logs cleared!")
            st.rerun()

        if st.button("Reset Everything", type="primary", icon=":material/warning:", use_container_width=True, key="reset_everything"):
            db = AttendanceDatabase()
            db.reset_database(clear_employees=True, clear_logs=True, actor=ui_views.DASHBOARD_ACTOR)
            st.warning("Database completely reset!")
            st.rerun()

    # 3. Execute the function stored inside the dictionary
    menu_options[st.session_state.current_view]["func"]()


if __name__ == "__main__":
    main()