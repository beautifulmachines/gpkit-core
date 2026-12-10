"""A lineage: where a variable or constraint sits in the model tree.

A lineage is a tuple of segments, root first.  A segment is a scope's name
("tank", "points[2]"), or, for a model built by setup(), a (class name,
instance number) pair.  It is part of identity -- refs, instance ids and
per-model sensitivities are all spelled from it -- so its one spelling lives
here, not in the display layer.
"""

Lineage = tuple[str | tuple[str, int], ...]


def segment(seg, modelnums=True) -> str:
    "One segment as written: tank, Wing, or Wing2 for a numbered instance."
    if isinstance(seg, str):
        return seg
    name, num = seg
    return f"{name}{num}" if num and modelnums else name


def segments(lineage, modelnums=True) -> list[str]:
    "Each segment of a lineage as written."
    return [segment(s, modelnums) for s in lineage or ()]


def lineage_ir(lineage) -> list:
    "A lineage as JSON: a name stays a string, a pair becomes a list."
    return [s if isinstance(s, str) else list(s) for s in lineage]


def lineage_from_ir(ir) -> Lineage:
    "lineage_ir's inverse."
    return tuple(s if isinstance(s, str) else tuple(s) for s in ir)


def lineagestr(lineage, modelnums=True) -> str:
    "A lineage, or anything that has one, as a dotted path: Aircraft.Wing2."
    if not isinstance(lineage, tuple):
        lineage = getattr(lineage, "lineage", None)
    return ".".join(segments(lineage, modelnums))
