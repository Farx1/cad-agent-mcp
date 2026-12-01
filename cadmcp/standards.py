"""ISO 273 clearance holes, medium series (mm). Local table, no network."""

CLEARANCE_MEDIUM = {
    "M3": 3.4,
    "M4": 4.5,
    "M5": 5.5,
    "M6": 6.6,
    "M8": 9.0,
    "M10": 11.0,
    "M12": 13.5,
}


def clearance_diameter(thread: str) -> float:
    """Clearance hole diameter for a metric thread, e.g. "M6" -> 6.6."""
    key = thread.strip().upper()
    if key not in CLEARANCE_MEDIUM:
        raise ValueError(f"unknown thread {thread!r}; supported: {', '.join(CLEARANCE_MEDIUM)}")
    return CLEARANCE_MEDIUM[key]
