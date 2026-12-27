"GPM, the gpkit model language: docs/source/gpm.md is its specification."

from .build import files, load, loads
from .parse import GPMError

__all__ = ["GPMError", "files", "load", "loads"]
