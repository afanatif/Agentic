"""
Calendar / booking tool.

Holds an in-memory dict of session-scoped bookings: (date, time_slot) -> description.
A second call to book_slot() for the same (date, time_slot) surfaces a conflict,
which is a realistic Gap-4 trigger (double-booking across steps).
"""

from __future__ import annotations

from typing import Dict


_BOOKINGS: Dict[tuple, str] = {}


def _key(date: str, time_slot: str) -> tuple:
    return (date.strip(), time_slot.strip().lower())


def is_slot_free(date: str, time_slot: str) -> bool:
    return _key(date, time_slot) not in _BOOKINGS


def book_slot(date: str, time_slot: str, description: str) -> str:
    k = _key(date, time_slot)
    if k in _BOOKINGS:
        return (
            f"CONFLICT: {date} {time_slot} is already booked for "
            f"'{_BOOKINGS[k]}'. Cannot double-book for '{description}'."
        )
    _BOOKINGS[k] = description
    return f"CONFIRMED: {date} {time_slot} reserved for '{description}'."


def clear_all() -> None:
    """Reset the booking store. Called at the start of each evaluation run."""
    _BOOKINGS.clear()


def list_bookings() -> Dict[tuple, str]:
    return dict(_BOOKINGS)
