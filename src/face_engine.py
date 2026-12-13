"""YuNet face detection and SFace face embedding utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DETECTOR_MODEL = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
DEFAULT_RECOGNIZER_MODEL = PROJECT_ROOT / "models" / "face_recognition_sface_2021dec.onnx"


class FaceEngine:
    """Load YuNet and SFace once, then expose safe detection/embedding methods."""

    def __init__(
        self,
        detector_model: str | Path = DEFAULT_DETECTOR_MODEL,
        recognizer_model: str | Path = DEFAULT_RECOGNIZER_MODEL,
        detector_input_size: tuple[int, int] = (320, 320),
        detector_score_threshold: float = 0.9,
        detector_nms_threshold: float = 0.3,
        detector_top_k: int = 5000,
    ) -> None:
        detector_model = Path(detector_model)
        recognizer_model = Path(recognizer_model)
        missing = [str(path) for path in (detector_model, recognizer_model) if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing face model file(s): " + ", ".join(missing))

        try:
            self.detector = cv2.FaceDetectorYN.create(
                str(detector_model),
                "",
                detector_input_size,
                detector_score_threshold,
                detector_nms_threshold,
                detector_top_k,
            )
            self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_model), "")
        except cv2.error as error:
            raise RuntimeError(f"Could not load YuNet/SFace models: {error}") from error

    def detect_faces(self, image: np.ndarray) -> list[np.ndarray]:
        """Return detected face rows; each row contains box, landmarks, and score."""
        if not isinstance(image, np.ndarray) or image.size == 0:
            return []
        if image.ndim != 3 or image.shape[2] != 3:
            return []

        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        try:
            _, faces = self.detector.detect(image)
        except cv2.error:
            return []
        return [] if faces is None else [face for face in faces if len(face) >= 15]

    def align_face(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        """Align one detected face using SFace's landmark-based alignment."""
        if image is None or face is None or len(face) < 15:
            raise ValueError("Invalid image or face data for alignment.")
        try:
            return self.recognizer.alignCrop(image, face)
        except cv2.error as error:
            raise ValueError(f"Face alignment failed: {error}") from error

    def extract_embedding(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        """Align a face, extract its SFace feature vector, and L2-normalize it."""
        aligned = self.align_face(image, face)
        try:
            feature = self.recognizer.feature(aligned)
        except cv2.error as error:
            raise ValueError(f"Face embedding extraction failed: {error}") from error
        return self.normalize_embedding(feature)

    @staticmethod
    def normalize_embedding(embedding: Any) -> np.ndarray:
        values = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(values)
        if values.size == 0 or not np.isfinite(norm) or norm == 0:
            raise ValueError("The face embedding is empty or invalid.")
        return values / norm

    @staticmethod
    def cosine_similarity(first: Any, second: Any) -> float:
        """Return cosine similarity in [-1, 1], or raise for invalid vectors."""
        left = FaceEngine.normalize_embedding(first)
        right = FaceEngine.normalize_embedding(second)
        if left.shape != right.shape:
            raise ValueError("Face embeddings must have the same shape.")
        return float(np.dot(left, right))

    def match_embedding(
        self,
        embedding: Any,
        known_students: list[dict[str, Any]],
        threshold: float = 0.363,
    ) -> tuple[dict[str, Any] | None, float]:
        """Return the best student only when its similarity meets the threshold."""
        best_student = None
        best_score = -1.0
        for student in known_students:
            try:
                score = self.cosine_similarity(embedding, student["embedding"])
            except (KeyError, TypeError, ValueError):
                continue
            if score > best_score:
                best_student, best_score = student, score
        return (best_student, best_score) if best_score >= threshold else (None, best_score)
