"""Webcam-based student face registration workflow."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

try:
    from .database import register_student
    from .face_engine import FaceEngine
except ImportError:  # Allows direct execution: python src/registration.py ...
    from database import register_student
    from face_engine import FaceEngine


DEFAULT_WEBCAM_DURATION = 5.0


def register_from_webcam(
    student_id: str,
    name: str,
    engine: FaceEngine | None = None,
    camera_index: int = 0,
    sample_count: int = 5,
    countdown_seconds: float = 1.0,
    duration_seconds: float = DEFAULT_WEBCAM_DURATION,
) -> dict[str, Any]:
    """Capture multiple single-face samples and save their averaged embedding.

    Press Q or Escape to cancel. The caller receives a small result dictionary so
    a Streamlit UI can display the outcome without this module depending on UI code.
    """
    student_id = student_id.strip()
    name = name.strip()
    if not student_id or not name:
        raise ValueError("Student ID and name are required.")
    if sample_count < 1:
        raise ValueError("sample_count must be at least 1.")
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be greater than zero.")
    if countdown_seconds < 0:
        raise ValueError("countdown_seconds must be zero or greater.")

    face_engine = engine or FaceEngine()
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open the laptop webcam.")

    deadline = time.monotonic() + duration_seconds
    embeddings: list[np.ndarray] = []
    try:
        while len(embeddings) < sample_count:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Registration timed out after {duration_seconds:g} seconds. "
                    f"Captured {len(embeddings)} of {sample_count} samples; "
                    "the student was not registered."
                )

            ok, frame = camera.read()
            if not ok or frame is None or frame.size == 0:
                raise RuntimeError("Could not read a frame from the webcam.")

            faces = face_engine.detect_faces(frame)
            message = f"Samples: {len(embeddings)}/{sample_count}"
            if len(faces) == 1:
                message += " | Hold still, then change head position slightly"
                if countdown_seconds <= 0:
                    embeddings.append(face_engine.extract_embedding(frame, faces[0]))
                    continue

                samples_remaining = sample_count - len(embeddings)
                time_available = max(0.0, deadline - time.monotonic())
                # Leave time for the remaining samples and frame processing.
                effective_countdown = min(
                    countdown_seconds,
                    time_available / max(samples_remaining + 2, 1),
                )
                started = time.monotonic()
                while (
                    time.monotonic() - started < effective_countdown
                    and time.monotonic() < deadline
                ):
                    remaining = max(0.0, deadline - time.monotonic())
                    display_frame = frame.copy()
                    cv2.putText(
                        display_frame,
                        message,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                    )
                    cv2.putText(
                        display_frame,
                        f"Time remaining: {remaining:.1f}s",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 255),
                        2,
                    )
                    cv2.imshow("Face registration", display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        return {"success": False, "message": "Registration cancelled."}
                    ok, frame = camera.read()
                    if not ok or frame is None:
                        raise RuntimeError("Could not read a frame from the webcam.")

                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Registration timed out after {duration_seconds:g} seconds. "
                        f"Captured {len(embeddings)} of {sample_count} samples; "
                        "the student was not registered."
                    )

                refreshed_faces = face_engine.detect_faces(frame)
                if len(refreshed_faces) == 1:
                    embeddings.append(face_engine.extract_embedding(frame, refreshed_faces[0]))
                    message = f"Captured sample {len(embeddings)}/{sample_count}"
                else:
                    message = "Face changed during capture; try again."
            elif len(faces) == 0:
                message += " | No face detected"
            else:
                message += " | Show exactly one face"

            remaining = max(0.0, deadline - time.monotonic())
            cv2.putText(frame, message, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Time remaining: {remaining:.1f}s",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Face registration", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                return {"success": False, "message": "Registration cancelled."}

            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Registration timed out after {duration_seconds:g} seconds. "
                    f"Captured {len(embeddings)} of {sample_count} samples; "
                    "the student was not registered."
                )

        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Registration timed out after {duration_seconds:g} seconds. "
                "The student was not registered."
            )
        average_embedding = face_engine.normalize_embedding(np.mean(np.vstack(embeddings), axis=0))
        register_student(student_id, name, average_embedding)
        return {"success": True, "student_id": student_id, "name": name, "samples": len(embeddings)}
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Register a student from the laptop webcam.")
    parser.add_argument("student_id")
    parser.add_argument("name")
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_WEBCAM_DURATION,
        help="Maximum webcam session duration in seconds (default: 5).",
    )
    args = parser.parse_args()
    try:
        print(
            register_from_webcam(
                args.student_id,
                args.name,
                duration_seconds=args.duration,
            )
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"Registration could not start: {error}")
        raise SystemExit(1)
