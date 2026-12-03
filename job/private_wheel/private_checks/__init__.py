"""A stand-in for a private package. An evaluator imports it to show that a wheel baked into a snapshot works."""

__version__ = "0.1.0"


def risk_band(dscr: float | None) -> str:
    """The credit policy's risk band for a debt service coverage ratio."""
    if dscr is None:
        return "unknown"
    return "low" if dscr >= 1.5 else "medium" if dscr >= 1.25 else "high"
