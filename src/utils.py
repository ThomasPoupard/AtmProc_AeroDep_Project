from datetime import date, datetime

def _to_date(value):
    """Convert a string, datetime, or date to a date object."""

    if isinstance(value, datetime):
        return value.date()

    if isinstance(value, date):
        return value

    if isinstance(value, str):
        return date.fromisoformat(value)

    raise TypeError("Date must be a string (YYYY-MM-DD), datetime, or date object.")