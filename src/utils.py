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

def hourly_times():
    """Generate a list of times formatted for CDS API request for hourly data"""
    return [f"{h:02d}:00" for h in range(24)]