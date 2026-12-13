"""Streamlit dashboard for the Intelligent Face Recognition Attendance System."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

try:
    from streamlit_webrtc import webrtc_streamer
except ImportError:  # The browser feature becomes available after requirements install.
    webrtc_streamer = None

from src.attendance import get_daily_attendance
from src.database import delete_student, get_students
from src.registration import BrowserRegistrationProcessor
from src.recognition import BrowserRecognitionProcessor


PROJECT_ROOT = Path(__file__).resolve().parent
STUDENT_IMAGES_DIR = PROJECT_ROOT / "data" / "student_images"
PROCESS_KEY = "webcam_process"
DELETE_CONFIRMATION_KEY = "delete_confirmation_student_id"
DELETE_SUCCESS_KEY = "delete_success_message"
DELETE_WARNING_KEY = "delete_warning_message"
BROWSER_REGISTRATION_KEY = "browser_registration_details"
RECOGNITION_SHUTDOWN_KEY = "browser_recognition_shutdown"
RECOGNITION_STATUS_KEY = "browser_recognition_status"
RECOGNITION_GENERATION_KEY = "browser_recognition_generation"


def _format_error(error: Exception) -> str:
    """Return a short, user-friendly error message."""
    message = str(error).strip()
    return message or error.__class__.__name__


def _navigate_to_page(page: str) -> None:
    """Set the requested page before the navigation radio is instantiated."""
    st.session_state["page"] = page


def _get_process() -> subprocess.Popen[Any] | None:
    """Return the current webcam process, clearing it when no longer active."""
    process = st.session_state.get(PROCESS_KEY)
    if process is None:
        return None
    if process.poll() is not None:
        st.session_state["last_process_code"] = process.returncode
        st.session_state.pop(PROCESS_KEY, None)
        return None
    return process


def _start_webcam_process(command: list[str]) -> None:
    """Start a webcam workflow without blocking Streamlit."""
    if _get_process() is not None:
        raise RuntimeError("Another webcam operation is already running.")

    creation_flags = 0
    if os.name == "nt":
        creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP

    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
    )
    st.session_state[PROCESS_KEY] = process
    st.session_state["last_process_code"] = None


def _stop_webcam_process() -> None:
    """Ask the active webcam process to stop and release its camera."""
    process = _get_process()
    if process is None:
        return
    process.terminate()
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=3)
    st.session_state.pop(PROCESS_KEY, None)
    st.session_state["last_process_code"] = process.returncode


def _students_dataframe() -> pd.DataFrame:
    """Load registered students without exposing their face embeddings."""
    students = get_students()
    return pd.DataFrame(
        [
            {
                "Student ID": student["student_id"],
                "Name": student["name"],
                "Registered At": student.get("registered_at") or "",
            }
            for student in students
        ],
        columns=["Student ID", "Name", "Registered At"],
    )


def _attendance_dataframe(selected_date: date) -> pd.DataFrame:
    """Load attendance for one date as a display-ready DataFrame."""
    records = get_daily_attendance(selected_date)
    return pd.DataFrame(
        [
            {
                "Student ID": record["student_id"],
                "Date": record["attendance_date"],
                "Time": record["attendance_time"],
                "Status": record["status"],
            }
            for record in records
        ],
        columns=["Student ID", "Date", "Time", "Status"],
    )


def _delete_student_images(student_id: str) -> int:
    """Delete only image files clearly belonging to one student ID."""
    if not STUDENT_IMAGES_DIR.is_dir():
        return 0

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    deleted_count = 0

    for image_path in STUDENT_IMAGES_DIR.iterdir():
        if not image_path.is_file() or image_path.suffix.lower() not in image_extensions:
            continue

        file_stem = image_path.stem
        belongs_to_student = file_stem == student_id or file_stem.startswith(
            (f"{student_id}_", f"{student_id}-")
        )

        if belongs_to_student:
            image_path.unlink()
            deleted_count += 1

    return deleted_count


def _show_process_status() -> None:
    """Display the state of the separate webcam process."""
    process = _get_process()
    if process is not None:
        st.info("A webcam operation is running in a separate process. Close its OpenCV window when finished.")
        if st.button("Stop webcam operation", type="secondary"):
            _stop_webcam_process()
            st.rerun()
        return

    last_code = st.session_state.get("last_process_code")
    if last_code is not None:
        if last_code == 0:
            st.success("The webcam operation completed successfully.")
        else:
            st.warning(f"The webcam operation ended with exit code {last_code}.")


def _dashboard_page() -> None:
    """Render the dashboard overview."""
    students_df = _students_dataframe()
    today_df = _attendance_dataframe(date.today())
    present_count = int(
        today_df.loc[today_df["Status"] == "PRESENT", "Student ID"].nunique()
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Registered Students", len(students_df))
    col2.metric("Present Today", present_count)
    col3.metric("Attendance Records Today", len(today_df))

    st.subheader("Today's Attendance")
    if today_df.empty:
        st.info("No attendance has been recorded today.")
    else:
        st.dataframe(today_df, width="stretch", hide_index=True)

    st.subheader("Quick Actions")
    action_col1, action_col2 = st.columns(2)
    with action_col1:
        st.button(
            "Register a student",
            width="stretch",
            on_click=_navigate_to_page,
            args=("Register Student",),
        )
    with action_col2:
        st.button(
            "Start face recognition",
            width="stretch",
            on_click=_navigate_to_page,
            args=("Recognition",),
        )


def _register_page() -> None:
    """Render browser-based registration while retaining the local workflow."""
    st.subheader("Register Student")
    st.write("Enter the student's details, then start the browser webcam below.")

    registration_details = st.session_state.get(BROWSER_REGISTRATION_KEY)
    if registration_details is None:
        with st.form("registration_form"):
            student_id = st.text_input("Student ID", max_chars=100)
            name = st.text_input("Name", max_chars=150)
            submitted = st.form_submit_button(
                "Start browser registration",
                type="primary",
            )

        if submitted:
            if not student_id.strip() or not name.strip():
                st.error("Student ID and name are required.")
                return
            st.session_state[BROWSER_REGISTRATION_KEY] = {
                "student_id": student_id.strip(),
                "name": name.strip(),
            }
            st.rerun()
        return

    st.info(
        f"Registering {registration_details['name']} "
        f"({registration_details['student_id']}). Show exactly one face. "
        "Five valid samples are required."
    )

    if webrtc_streamer is None:
        st.error(
            "Browser registration requires streamlit-webrtc. "
            "Install the project requirements first."
        )
        return

    try:
        webrtc_context = webrtc_streamer(
            key="browser-registration",
            video_processor_factory=lambda: BrowserRegistrationProcessor(
                registration_details["student_id"],
                registration_details["name"],
            ),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        st.error(_format_error(error))
        return

    processor = webrtc_context.video_processor
    if processor is not None:
        status = processor.get_status()
        st.progress(
            status["samples"] / status["sample_count"],
            text=(
                f"Registration progress: {status['samples']}/"
                f"{status['sample_count']} samples"
            ),
        )
        if status["completed"]:
            st.success("Student registered successfully.")
        elif status["message"].startswith("Registration could not be completed:"):
            st.error(status["message"])
        elif status["cancelled"]:
            st.warning(status["message"])
        elif status["message"] and status["message"] != "Samples: 0/5":
            st.caption(status["message"])

    if st.button("Stop registration", type="secondary"):
        if processor is not None:
            processor.stop()
        st.session_state.pop(BROWSER_REGISTRATION_KEY, None)
        st.rerun()


def _attendance_page() -> None:
    """Render date-filtered attendance and CSV download."""
    st.subheader("Attendance Records")
    selected_date = st.date_input("Select attendance date", value=date.today())

    try:
        attendance_df = _attendance_dataframe(selected_date)
    except ValueError as error:
        st.error(_format_error(error))
        return

    if attendance_df.empty:
        st.info(f"No attendance records found for {selected_date.isoformat()}.")
    else:
        st.dataframe(attendance_df, width="stretch", hide_index=True)

    st.download_button(
        "Download selected day's CSV",
        data=attendance_df.to_csv(index=False).encode("utf-8"),
        file_name=f"attendance_{selected_date.isoformat()}.csv",
        mime="text/csv",
        disabled=attendance_df.empty,
    )


def _recognition_page() -> None:
    """Render browser-based face recognition and attendance."""
    st.subheader("Face Recognition")
    st.write(
        "Start the browser webcam to recognize registered students and mark attendance. "
        "A student must match for five consecutive frames before attendance is recorded."
    )

    if webrtc_streamer is None:
        st.error(
            "Browser recognition requires streamlit-webrtc. "
            "Install the project requirements first."
        )
        return

    if st.session_state.get(RECOGNITION_SHUTDOWN_KEY):
        status = st.session_state.get(RECOGNITION_STATUS_KEY)
        if status:
            if status["timed_out"]:
                st.success(status["message"])
            elif status["error"]:
                st.error(status["error"])
            else:
                st.info(status["message"])
            if status["last_attendance_message"]:
                st.success(status["last_attendance_message"])

        if st.button("Start New Recognition Session", type="primary"):
            st.session_state.pop(RECOGNITION_SHUTDOWN_KEY, None)
            st.session_state.pop(RECOGNITION_STATUS_KEY, None)
            st.session_state[RECOGNITION_GENERATION_KEY] = (
                st.session_state.get(RECOGNITION_GENERATION_KEY, 0) + 1
            )
            st.rerun()
        return

    try:
        webrtc_context = webrtc_streamer(
            key=(
                "browser-recognition-"
                f"{st.session_state.get(RECOGNITION_GENERATION_KEY, 0)}"
            ),
            video_processor_factory=BrowserRecognitionProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        st.error(_format_error(error))
        return

    processor = webrtc_context.video_processor

    @st.fragment(run_every=0.25)
    def _recognition_status_fragment() -> None:
        """Refresh recognition status without touching widgets from recv()."""
        current_processor = webrtc_context.video_processor
        if current_processor is None:
            st.caption("Waiting for the browser camera to start...")
            return

        status = current_processor.get_status()
        if status["timed_out"]:
            current_processor.stop()
            st.session_state[RECOGNITION_STATUS_KEY] = current_processor.get_status()
            st.session_state[RECOGNITION_SHUTDOWN_KEY] = True
            st.rerun(scope="app")
            return

        if status["error"]:
            st.error(status["error"])
        elif status["last_attendance_message"]:
            st.success(status["last_attendance_message"])

        if status["remaining_seconds"] is not None:
            st.caption(f"Time remaining: {status['remaining_seconds']:.1f}s")
        if status["message"]:
            st.caption(status["message"])

        if status["consecutive_frames"]:
            st.progress(
                min(
                    status["consecutive_frames"] / status["confirmation_frames"],
                    1.0,
                ),
                text=(
                    f"Confirmation progress: {status['consecutive_frames']}/"
                    f"{status['confirmation_frames']} frames"
                ),
            )

    _recognition_status_fragment()

    if st.button("Stop Recognition", type="secondary"):
        if processor is not None:
            processor.stop()
            st.session_state[RECOGNITION_STATUS_KEY] = processor.get_status()
        st.session_state[RECOGNITION_SHUTDOWN_KEY] = True
        st.rerun()


def _students_page() -> None:
    """Render the registered student table."""
    st.subheader("Registered Students")
    students_df = _students_dataframe()
    if students_df.empty:
        st.info("No students are registered yet.")
    else:
        st.dataframe(students_df, width="stretch", hide_index=True)


def _delete_student_page() -> None:
    """Render the protected student deletion workflow."""
    st.subheader("Delete Student")

    success_message = st.session_state.pop(DELETE_SUCCESS_KEY, None)
    warning_message = st.session_state.pop(DELETE_WARNING_KEY, None)
    if success_message:
        st.success(success_message)
    if warning_message:
        st.warning(warning_message)

    st.warning(
        "Deleting a student is permanent. Historical attendance records will be preserved."
    )

    if _get_process() is not None:
        st.error(
            "Student deletion is disabled while webcam registration or recognition is running."
        )
        return

    students = get_students()
    if not students:
        st.info("No registered students are available to delete.")
        return

    students_df = _students_dataframe()
    st.dataframe(students_df, width="stretch", hide_index=True)

    student_by_id = {student["student_id"]: student for student in students}
    selected_id = st.selectbox(
        "Select Student ID",
        options=list(student_by_id),
        format_func=lambda value: f"{value} - {student_by_id[value]['name']}",
    )
    selected_student = student_by_id[selected_id]

    st.write(f"Selected Student ID: **{selected_student['student_id']}**")
    st.write(f"Selected Name: **{selected_student['name']}**")

    if st.button("Delete Student", type="primary"):
        st.session_state[DELETE_CONFIRMATION_KEY] = selected_id
        st.rerun()

    pending_id = st.session_state.get(DELETE_CONFIRMATION_KEY)
    if pending_id is None:
        return

    pending_student = student_by_id.get(pending_id)
    if pending_student is None:
        st.session_state.pop(DELETE_CONFIRMATION_KEY, None)
        return

    st.error(
        f"Confirm permanent deletion of {pending_student['name']} "
        f"({pending_student['student_id']})?"
    )
    confirm_col, cancel_col = st.columns(2)

    with confirm_col:
        if st.button("Confirm Permanent Deletion", type="primary"):
            if _get_process() is not None:
                st.error("Stop the active webcam operation before deleting a student.")
            else:
                try:
                    deleted = delete_student(pending_id)
                    if not deleted:
                        raise ValueError("The selected student no longer exists.")

                    try:
                        deleted_images = _delete_student_images(pending_id)
                        image_warning = None
                    except OSError as error:
                        deleted_images = 0
                        image_warning = (
                            "The student was removed from SQLite, but some face images "
                            f"could not be removed: {_format_error(error)}"
                        )

                    st.session_state.pop(DELETE_CONFIRMATION_KEY, None)
                    image_message = (
                        f" Removed {deleted_images} registered face image(s)."
                        if deleted_images
                        else " No registered face images were found."
                    )
                    if image_warning:
                        image_message = " Face image cleanup needs attention."
                    st.session_state[DELETE_SUCCESS_KEY] = (
                        f"Student {pending_student['name']} ({pending_id}) was deleted."
                        + image_message
                    )
                    if image_warning:
                        st.session_state[DELETE_WARNING_KEY] = image_warning
                    st.rerun()
                except (OSError, ValueError) as error:
                    st.error(f"Could not delete the student: {_format_error(error)}")

    with cancel_col:
        if st.button("Cancel Deletion"):
            st.session_state.pop(DELETE_CONFIRMATION_KEY, None)
            st.rerun()


def _launch_registration(student_id: str, name: str) -> None:
    """Start registration through its existing module entry point."""
    _start_webcam_process(
        [sys.executable, "-m", "src.registration", student_id, name]
    )


def _launch_recognition() -> None:
    """Start recognition through its existing module entry point."""
    _start_webcam_process([sys.executable, "-m", "src.recognition"])


def main() -> None:
    """Render the Streamlit application."""
    st.set_page_config(
        page_title="Intelligent Face Recognition Attendance System",
        page_icon=":mortar_board:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Intelligent Face Recognition Attendance System")
    st.caption("Manage student registration, facial recognition, and attendance records.")

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Go to",
            [
                "Dashboard",
                "Register Student",
                "Recognition",
                "Attendance",
                "Registered Students",
                "Delete Student",
            ],
            key="page",
        )
        st.divider()
        _show_process_status()

    try:
        if page == "Dashboard":
            _dashboard_page()
        elif page == "Register Student":
            _register_page()
        elif page == "Recognition":
            _recognition_page()
        elif page == "Attendance":
            _attendance_page()
        elif page == "Registered Students":
            _students_page()
        else:
            _delete_student_page()
    except Exception as error:
        st.error(f"Could not load this section: {_format_error(error)}")


if __name__ == "__main__":
    main()
