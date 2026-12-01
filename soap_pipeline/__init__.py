"""Medical dictation -> verbatim transcript -> validated SOAP note."""

from .config import Settings
from .pipeline import run

__all__ = ["Settings", "run"]
