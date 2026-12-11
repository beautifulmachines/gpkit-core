"""Assorted helper methods"""


def computed_element(fn, i):
    """The function computing element i of the vector fn computes.

    `original_fn` exposes the whole vector's function, so a caller holding every
    element can evaluate it once for the whole vector instead of once per index
    (see evaluate_computed).
    """

    def element(c):
        "Element i of fn's vector"
        return fn(c)[i]

    element.original_fn = fn
    return element


def appendsolwarning(
    message, result, category="uncategorized", subject=None, value=None
):
    """Record a warning on a solution.

    message is the line printed; subject is what the warning is about (a
    constraint, a variable, or None); value is the number that triggered it.
    """
    warnings = result.meta.setdefault("warnings", {})
    warnings.setdefault(category, []).append(
        {"message": message, "subject": subject, "value": value}
    )


def mag(c):
    "Return magnitude of a Number or Quantity"
    return getattr(c, "magnitude", c)
