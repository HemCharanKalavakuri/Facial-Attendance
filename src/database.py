"""SQLite helpers for student registration and attendance records."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "data" / "attendance.db"


@contextmanager
def _connection(database_path: str | Path):
    """Open a SQLite connection and always close it on exit."""
    connection = sqlite3.connect(database_path)
    try:
        yield connection
    finally:
        connection.close()


def initialize_database(database_path: str | Path = DATABASE_PATH) -> Path:
    """Create the database and required tables if they do not exist."""
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with _connection(path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                embedding TEXT NOT NULL,
                registered_at TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance (
                attendance_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT,
                attendance_date TEXT,
                attendance_time TEXT,
                status TEXT
            )
            """
        )
        connection.commit()
    return path


def register_student(
    student_id: str,
    name: str,
    embedding: Any,
    registered_at: str | None = None,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    """Register one student, rejecting an already-used student ID."""
    student_id = student_id.strip()
    name = name.strip()
    if not student_id or not name:
        raise ValueError("Student ID and name are required.")

    embedding_values = embedding.tolist() if hasattr(embedding, "tolist") else embedding
    embedding_json = json.dumps(embedding_values)
    initialize_database(database_path)

    try:
        with _connection(database_path) as connection:
            connection.execute(
                """
                INSERT INTO students (student_id, name, embedding, registered_at)
                VALUES (?, ?, ?, COALESCE(?, datetime('now')))
                """,
                (student_id, name, embedding_json, registered_at),
            )
            connection.commit()
    except sqlite3.IntegrityError as error:
        raise ValueError(f"Student ID '{student_id}' is already registered.") from error


def get_students(database_path: str | Path = DATABASE_PATH) -> list[dict[str, Any]]:
    """Return all registered students with JSON embeddings decoded."""
    initialize_database(database_path)
    with _connection(database_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT student_id, name, embedding, registered_at FROM students ORDER BY student_id"
        ).fetchall()

    students = []
    for row in rows:
        student = dict(row)
        student["embedding"] = json.loads(student["embedding"])
        students.append(student)
    return students


def delete_student(
    student_id: str,
    database_path: str | Path = DATABASE_PATH,
) -> bool:
    """Delete one registered student without deleting attendance history.

    Returns True when a student row was deleted and False when the ID was not
    registered. The attendance table is intentionally not modified.
    """
    student_id = student_id.strip()
    if not student_id:
        raise ValueError("Student ID is required.")

    initialize_database(database_path)
    with _connection(database_path) as connection:
        cursor = connection.execute(
            "DELETE FROM students WHERE student_id = ?",
            (student_id,),
        )
        connection.commit()
        return cursor.rowcount == 1


def get_attendance(database_path: str | Path = DATABASE_PATH) -> list[dict[str, Any]]:
    """Return attendance records without adding or modifying any records."""
    initialize_database(database_path)
    with _connection(database_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT attendance_id, student_id, attendance_date, attendance_time, status
            FROM attendance
            ORDER BY attendance_date DESC, attendance_time DESC, attendance_id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


if __name__ == "__main__":
    print(f"Database ready at: {initialize_database()}")
