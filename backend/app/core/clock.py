"""Time helper."""

from datetime import UTC, datetime


def utcnow() -> datetime:
    """Current UTC time without tzinfo, matching the naive DateTime columns in the schema."""
    return datetime.now(UTC).replace(tzinfo=None)
