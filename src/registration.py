"""Webcam-based student face registration workflow."""

from __future__ import annotations

import time
import threading
from typing import Any

import cv2
import numpy as np

try:
    import av
    from streamlit_webrtc import VideoProcessorBase
except ImportError:  # Keeps the existing local workflow importable before installation.
    av = None

    class VideoProcessorBase:
        """Fallback base used only when the optional browser dependency is absent."""

        pass

try:
    from .database import register_student
    from .face_engine import FaceEngine
except ImportError:  # Allows direct execution: python src/registration.py ...
    from database import register_student
    from face_engine import FaceEngine


DEFAULT_WEBCAM_DURATION = 5.0


def _validate_registration_inputs(student_id: str, name: str, sample_count: int) -> tuple[str, str]:
    """Validate registration values shared by local and browser workflows."""
    student_id = student_id.strip()
    name = name.strip()
    if not student_id or not name:
        raise ValueError("Student ID and name are required.")
    if sample_count < 1:
        raise ValueError("sample_count must be at least 1.")
    return student_id, name


class BrowserRegistrationProcessor(VideoProcessorBase):
    """Process browser camera frames and register one student safely."""

    def __init__(
        self,
        student_id: str,
        name: str,
        engine: FaceEngine | None = None,
        sample_count: int = 5,
    ) -> None:
        self.student_id, self.name = _validate_registration_inputs(
            student_id,
            name,
            sample_count,
        )
        self.sample_count = sample_count
        self.face_engine = engine or FaceEngine()
        self._embeddings: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._save_started = False
        self._completed = False
        self._cancelled = False
        self._error: str | None = None
        self._message = f"Samples: 0/{self.sample_count}"

    def recv(self, frame: Any) -> Any:
        """Process one browser frame and return an annotated browser frame."""
        if av is None:
            raise RuntimeError(
                "Browser registration requires streamlit-webrtc and PyAV. "
                "Install the project requirements first."
            )

        image = frame.to_ndarray(format="bgr24")
        output = image.copy()

        with self._lock:
            if not self._completed and not self._cancelled and self._error is None:
                self._process_frame(image, output)
            message = self._message
            completed = self._completed
            cancelled = self._cancelled
            error = self._error

        if error:
            message = error
        elif cancelled:
            message = "Registration stopped."
        elif completed:
            message = f"Registration complete: {self.name}"

        cv2.putText(
            output,
            message,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0) if not error else (0, 0, 255),
            2,
        )
        return av.VideoFrame.from_ndarray(output, format="bgr24")

    def _process_frame(self, image: np.ndarray, output: np.ndarray) -> None:
        """Process one frame while the caller holds the state lock."""
        faces = self.face_engine.detect_faces(image)
        for face in faces:
            x, y, width, height = self._face_box(face, output.shape[1], output.shape[0])
            cv2.rectangle(output, (x, y), (x + width, y + height), (0, 255, 0), 2)

        if len(faces) == 0:
            self._message = f"Samples: {len(self._embeddings)}/{self.sample_count} | No face detected"
            return
        if len(faces) != 1:
            self._message = (
                f"Samples: {len(self._embeddings)}/{self.sample_count} | "
                "Show exactly one face"
            )
            return

        try:
            embedding = self.face_engine.extract_embedding(image, faces[0])
        except (ValueError, TypeError, cv2.error):
            self._message = (
                f"Samples: {len(self._embeddings)}/{self.sample_count} | "
                "Could not extract a valid face sample"
            )
            return

        if len(self._embeddings) >= self.sample_count:
            return

        self._embeddings.append(embedding)
        self._message = f"Captured sample {len(self._embeddings)}/{self.sample_count}"

        if len(self._embeddings) == self.sample_count:
            self._save_registration()

    def _save_registration(self) -> None:
        """Save the averaged embedding once, even if recv is invoked repeatedly."""
        if self._save_started:
            return
        self._save_started = True

        try:
            average_embedding = self.face_engine.normalize_embedding(
                np.mean(np.vstack(self._embeddings), axis=0)
            )
            register_student(self.student_id, self.name, average_embedding)
        except (OSError, TypeError, ValueError, cv2.error) as error:
            self._error = f"Registration could not be completed: {error}"
            return

        self._completed = True

    @staticmethod
    def _face_box(
        face: Any,
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int, int, int]:
        """Convert a YuNet face row into a clipped drawing rectangle."""
        x, y, width, height = (int(round(value)) for value in face[:4])
        x = max(0, min(x, frame_width - 1))
        y = max(0, min(y, frame_height - 1))
        right = max(x + 1, min(x + max(width, 1), frame_width))
        bottom = max(y + 1, min(y + max(height, 1), frame_height))
        return x, y, right - x, bottom - y

    def stop(self) -> None:
        """Stop registration without changing the database."""
        with self._lock:
            if not self._completed:
                self._cancelled = True

    def get_status(self) -> dict[str, Any]:
        """Return UI-safe progress without exposing face embeddings."""
        with self._lock:
            return {
                "success": self._completed,
                "completed": self._completed,
                "cancelled": self._cancelled,
                "samples": len(self._embeddings),
                "sample_count": self.sample_count,
                "message": self._message if self._error is None else self._error,
            }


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
    student_id, name = _validate_registration_inputs(student_id, name, sample_count)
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
