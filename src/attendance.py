"""Attendance recording and daily attendance queries."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any

try:
    from .database import DATABASE_PATH, get_students, initialize_database
except ImportError:  # Allows direct execution/import from the src directory.
    from database import DATABASE_PATH, get_students, initialize_database


def mark_attendance(
    student_id: str,
    database_path: str | Path = DATABASE_PATH,
) -> dict[str, Any]:
    """Mark a student PRESENT once for the current date.

    The result contains ``marked`` and ``already_marked`` flags so callers can
    display a useful status without interpreting database details.
    """
    student_id = student_id.strip()
    if not student_id:
        return {
            "success": False,
            "marked": False,
            "already_marked": False,
            "message": "Student ID is required.",
        }

    initialize_database(database_path)
    now = datetime.now()
    attendance_date = now.date().isoformat()
    attendance_time = now.strftime("%H:%M:%S")

    # A transaction keeps the duplicate check and insert together.
    connection = sqlite3.connect(database_path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        student = connection.execute(
            "SELECT 1 FROM students WHERE student_id = ?",
            (student_id,),
        ).fetchone()
        if student is None:
            connection.rollback()
            return {
                "success": False,
                "marked": False,
                "already_marked": False,
                "message": f"Student ID '{student_id}' is not registered.",
            }

        existing = connection.execute(
            """
            SELECT 1 FROM attendance
            WHERE student_id = ? AND attendance_date = ?
            LIMIT 1
            """,
            (student_id, attendance_date),
        ).fetchone()
        if existing is not None:
            connection.rollback()
            return {
                "success": True,
                "marked": False,
                "already_marked": True,
                "status": "ALREADY MARKED",
                "message": f"Attendance already recorded for '{student_id}' today.",
            }

        connection.execute(
            """
            INSERT INTO attendance
                (student_id, attendance_date, attendance_time, status)
            VALUES (?, ?, ?, ?)
            """,
            (student_id, attendance_date, attendance_time, "PRESENT"),
        )
        connection.commit()
        return {
            "success": True,
            "marked": True,
            "already_marked": False,
            "status": "PRESENT",
            "message": f"Attendance marked PRESENT for '{student_id}'.",
        }
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def get_daily_attendance(
    attendance_date: str | date | None = None,
    database_path: str | Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    """Return attendance rows for one date, defaulting to today."""
    if attendance_date is None:
        date_text = date.today().isoformat()
    elif isinstance(attendance_date, date):
        date_text = attendance_date.isoformat()
    else:
        try:
            date_text = date.fromisoformat(str(attendance_date)).isoformat()
        except ValueError as error:
            raise ValueError("attendance_date must be an ISO date such as YYYY-MM-DD.") from error

    initialize_database(database_path)
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT attendance_id, student_id, attendance_date, attendance_time, status
            FROM attendance
            WHERE attendance_date = ?
            ORDER BY attendance_time ASC, attendance_id ASC
            """,
            (date_text,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()
