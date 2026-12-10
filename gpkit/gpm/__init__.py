"GPM, the gpkit model language: docs/source/gpm.md is its specification."

from .build import load
from .parse import GPMError

__all__ = ["GPMError", "load"]
