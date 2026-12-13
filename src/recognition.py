"""Real-time face recognition with optional same-day attendance marking."""

from __future__ import annotations

import argparse
import sqlite3
import time
from typing import Any

import cv2

try:
    from .attendance import mark_attendance
    from .database import get_students
    from .face_engine import FaceEngine
except ImportError:  # Allows direct execution: python src/recognition.py
    from attendance import mark_attendance
    from database import get_students
    from face_engine import FaceEngine


WINDOW_NAME = "Face Recognition"
DEFAULT_SIMILARITY_THRESHOLD = 0.363
DEFAULT_CONFIRMATION_FRAMES = 5
DEFAULT_WEBCAM_DURATION = 5.0


def _face_box(face: Any, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
    """Convert a YuNet face row into a clipped integer drawing rectangle."""
    x, y, width, height = (int(round(value)) for value in face[:4])
    x = max(0, min(x, frame_width - 1))
    y = max(0, min(y, frame_height - 1))
    right = max(x + 1, min(x + max(width, 1), frame_width))
    bottom = max(y + 1, min(y + max(height, 1), frame_height))
    return x, y, right - x, bottom - y


def _draw_recognition_result(frame: Any, face: Any, label: str, color: tuple[int, int, int]) -> None:
    """Draw a face rectangle and its label on the current frame."""
    frame_height, frame_width = frame.shape[:2]
    x, y, width, height = _face_box(face, frame_width, frame_height)
    cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)

    text_y = max(24, y - 10)
    cv2.putText(
        frame,
        label,
        (x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def recognize_from_webcam(
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    camera_index: int = 0,
    engine: FaceEngine | None = None,
    confirmation_delay: float = 2.0,
    confirmation_frames: int = DEFAULT_CONFIRMATION_FRAMES,
    duration_seconds: float = DEFAULT_WEBCAM_DURATION,
) -> int:
    """Run the recognition window until Q/Escape is pressed or an error occurs."""
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between 0.0 and 1.0.")
    if confirmation_delay < 0:
        raise ValueError("confirmation_delay must be zero or greater.")
    if confirmation_frames < 5:
        raise ValueError("confirmation_frames must be at least 5.")
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be greater than zero.")

    students = get_students()
    if not students:
        print("No registered students found. Register a student before recognition.")
        return 1

    face_engine = engine or FaceEngine()
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        print(f"Could not open webcam at camera index {camera_index}.")
        return 1

    deadline = time.monotonic() + duration_seconds
    confirming_student_id: str | None = None
    consecutive_frames = 0
    confirmation_started_at: float | None = None
    attendance_status: dict[str, str] = {}

    try:
        print("Recognition started. Press Q or ESC to exit.")
        while time.monotonic() < deadline:
            ok, frame = camera.read()
            if not ok or frame is None or frame.size == 0:
                print("Could not read a frame from the webcam.")
                return 1

            faces = face_engine.detect_faces(frame)
            recognition_results: list[tuple[Any, dict[str, Any] | None, float]] = []

            for face in faces:
                try:
                    embedding = face_engine.extract_embedding(frame, face)
                    student, similarity = face_engine.match_embedding(
                        embedding,
                        students,
                        threshold=similarity_threshold,
                    )
                except (ValueError, TypeError, cv2.error) as error:
                    student, similarity = None, -1.0
                    print(f"Skipped invalid face embedding: {error}")

                recognition_results.append((face, student, similarity))

            # Confirmation is frame-based. Any unknown, different, or ambiguous
            # frame breaks the run of consecutive frames for the current student.
            recognized_students = [
                student for _, student, _ in recognition_results if student is not None
            ]
            if len(recognition_results) != 1 or len(recognized_students) != 1:
                confirming_student_id = None
                consecutive_frames = 0
                confirmation_started_at = None
            else:
                recognized_student_id = str(recognized_students[0]["student_id"])
                if recognized_student_id == confirming_student_id:
                    consecutive_frames += 1
                else:
                    confirming_student_id = recognized_student_id
                    consecutive_frames = 1
                    confirmation_started_at = time.monotonic()

            current_time = time.monotonic()
            for face, student, similarity in recognition_results:
                if student is None:
                    label = f"UNKNOWN PERSON | score: {similarity:.3f}"
                    color = (0, 0, 255)
                else:
                    student_id = str(student["student_id"])
                    status = attendance_status.get(student_id)

                    if status is None:
                        is_confirmed = (
                            student_id == confirming_student_id
                            and consecutive_frames >= confirmation_frames
                        )
                        delay_finished = (
                            confirmation_started_at is not None
                            and current_time - confirmation_started_at >= confirmation_delay
                            and current_time < deadline
                        )

                        if is_confirmed and delay_finished:
                            try:
                                attendance_result = mark_attendance(student_id)
                                status = attendance_result.get("status", "ATTENDANCE ERROR")
                            except sqlite3.Error as error:
                                status = "ATTENDANCE ERROR"
                                print(f"Could not mark attendance for {student_id}: {error}")
                            attendance_status[student_id] = status
                        else:
                            status = "VERIFYING..."

                    label = (
                        f"{student['name']} ({student_id}) | {status} "
                        f"| score: {similarity:.3f}"
                    )
                    color = (0, 180, 0)
                _draw_recognition_result(frame, face, label, color)

            remaining = max(0.0, deadline - time.monotonic())
            cv2.putText(
                frame,
                f"Time remaining: {remaining:.1f}s",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                return 0

            if remaining <= 0:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> int:
    """Parse command-line options and start webcam recognition."""
    parser = argparse.ArgumentParser(description="Recognize registered faces from a webcam.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help="Minimum cosine similarity for a recognized student (default: 0.363).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--confirmation-delay",
        type=float,
        default=2.0,
        help="Seconds between repeated attendance attempts for one student (default: 2.0).",
    )
    parser.add_argument(
        "--confirmation-frames",
        type=int,
        default=DEFAULT_CONFIRMATION_FRAMES,
        help="Consecutive frames required before attendance (minimum: 5; default: 5).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_WEBCAM_DURATION,
        help="Maximum webcam session duration in seconds (default: 5).",
    )
    args = parser.parse_args()

    try:
        return recognize_from_webcam(
            args.threshold,
            args.camera,
            confirmation_delay=args.confirmation_delay,
            confirmation_frames=args.confirmation_frames,
            duration_seconds=args.duration,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"Recognition could not start: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
