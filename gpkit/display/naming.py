"""Naming variables relative to a point in the model tree.

A VarKey's ``lineage`` is a path in the model tree, and naming a variable for
display is producing a path relative to some node of that tree.  ``DisplayScope``
is that node plus the set of variables being displayed alongside it, and it
answers the single question:
*given this variable and this place I am showing it, what do I call it?*

One rule: a variable below the anchor is named by its path down from the
anchor, shortened until unambiguous among `shown`; any other variable is named
by its full path.  So a section anchored at ``Aircraft.Wing`` calls its own
``S`` just ``S``, a sub-model's variable ``Spar.t``, and one owned elsewhere
``Aircraft.Fuselage.Tank.m`` -- never a bare name, which would imply it was
local.

A const, which no model owns, is named ``g`` everywhere, or ``physics::g``, with
the file it is defined in, where another variable shown is called ``g``.

``abbreviate`` shortens the foreign names too, for renderers that publish
``legend()`` alongside to say where they live.

A scope also carries ``excluded``, the format flags saying which parts to show.
Naming and formatting stay separate concerns, but share one lifetime and one
call path, so a scope is what gets threaded through rendering.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache

from ..util.lineage import Lineage
from ..util.lineage import segments as _segments
from ..varkey import decorated, marks_vector
from .spelling import latexify, merge_subscript


def latex_path_label(names) -> str:
    "Model names as latex subscript content; a class name may hold `_`, escaped."
    return ",".join(r"\text{%s}" % n.lower().replace("_", r"\_") for n in names)


def _kept(path: Lineage, depth: int) -> Lineage:
    "The last `depth` segments of a path."
    return path[len(path) - depth :] if depth else ()


def _contains(anchor: Lineage, lineage: Lineage) -> bool:
    "Whether `lineage` names a node at or below `anchor`."
    return lineage[: len(anchor)] == anchor


@lru_cache(maxsize=256)
def _ambiguous(_units: frozenset, shown: frozenset) -> frozenset:
    """Each const in `shown` whose name another key in `shown` has too.

    _units is as for _resolve."""
    keys = {vk.veckey or vk for vk in shown}
    count = Counter(key.name for key in keys)
    return frozenset(k for k in keys if k.namespace and count[k.name] > 1)


@lru_cache(maxsize=256)
def _resolve(
    _units: frozenset, anchor: Lineage, shown: frozenset, abbreviate: bool
) -> dict:
    """Displayed path for every key in `shown`, as {canonical key: lineage}.

    Vector elements resolve through their parent veckey, so siblings share one
    name and never count as colliding with each other.  Memoized because a
    section renders many constraints against one scope.  _units only tells apart
    two builds that give one ref different units, which would not compare.
    """
    # Names shorten against the full lineage, not the part below the anchor, so
    # one sitting at the anchor can still grow a path when it has to share a
    # name with a variable declared outside any model.
    paths, shortenable = {}, {}
    for vk in shown:
        key = vk.veckey or vk
        if key in paths:
            continue
        paths[key] = key.lineage or ()
        shortenable[key] = abbreviate or _contains(anchor, paths[key])

    resolved = {k: v for k, v in paths.items() if not shortenable[k]}
    depths = dict.fromkeys((k for k in paths if shortenable[k]), 0)
    # How far a name may grow before it starts naming models the section is
    # already inside: those segments say nothing a reader does not know.
    inside = {
        key: len(paths[key]) - len(anchor) * _contains(anchor, paths[key])
        for key in depths
    }

    while True:
        groups = defaultdict(list)
        for key, depth in depths.items():
            shown_as = _segments(_kept(paths[key], depth)) + [key.name]
            groups[tuple(shown_as)].append(key)
        widened = False
        for keys in groups.values():
            if len(keys) == 1:
                continue
            # Widen every member that still has section-local path to give;
            # only when none has do names reach outside the section.
            movers = [k for k in keys if depths[k] < inside[k]]
            for key in movers or keys:
                if depths[key] < len(paths[key]):
                    depths[key] += 1
                    widened = True
        if not widened:
            break

    for key, depth in depths.items():
        resolved[key] = _kept(paths[key], depth)
    return resolved


@dataclass(frozen=True)
class DisplayScope:
    """How to name variables displayed together under one node of the model tree.

    Arguments
    ---------
    anchor : tuple
        Lineage of the model-tree node this display sits at.  ``()`` contains
        everything, reducing the rule to "shortest unambiguous suffix".
    shown : iterable of VarKey
        The VarKeys displayed together here, which set how much of each path
        is needed to stay unambiguous.
    excluded : iterable of str
        Format flags ("units", "idx", "vec", "lineage", "modelnums", ...).  A
        scope goes anywhere a bare set of these does, and supports ``in``.
    abbreviate : bool
        Shorten variables the anchor does not contain.  Set only when
        rendering ``legend()`` nearby, which says where they live.

    Ownership is derived from `anchor`, not passed, so it cannot disagree with
    the shortening about what this section contains.
    """

    anchor: Lineage = ()
    shown: frozenset = frozenset()
    excluded: frozenset = frozenset()
    abbreviate: bool = False
    _units: frozenset = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "anchor", tuple(self.anchor or ()))
        object.__setattr__(self, "shown", frozenset(self.shown or ()))
        object.__setattr__(self, "excluded", frozenset(self.excluded or ()))
        units = frozenset((vk.ref, vk.unitrepr) for vk in self.shown)
        object.__setattr__(self, "_units", units)

    @classmethod
    def of(cls, excluded) -> "DisplayScope":
        "excluded as a scope: a scope as is, a bare flag set as one naming full paths."
        return excluded if isinstance(excluded, cls) else cls(excluded=excluded)

    # -- format-flag protocol, so a scope goes wherever a flag set went ------

    def __contains__(self, flag) -> bool:
        return flag in self.excluded

    def __iter__(self):
        return iter(self.excluded)

    def also_excluding(self, *flags) -> "DisplayScope":
        "This scope with additional format flags set."
        return replace(self, excluded=self.excluded.union(flags))

    # -- the naming rule ---------------------------------------------------

    def owns(self, vk) -> bool:
        "Whether vk lives at or below this scope's anchor."
        return _contains(self.anchor, vk.lineage or ())

    def path(self, vk) -> Lineage:
        "Lineage segments shown before vk's name; unshown keys get a full path."
        key = vk.veckey or vk
        resolved = _resolve(self._units, self.anchor, self.shown, self.abbreviate)
        if key in resolved:
            return resolved[key]
        lineage = key.lineage or ()
        return lineage[len(self.anchor) :] if self.owns(key) else lineage

    def legend(self) -> dict:
        "{display name: full dotted path} for variables the anchor lacks."
        entries = {}
        for vk in self.shown:
            key = vk.veckey or vk
            if self.owns(key):
                continue
            entries[self.name(key)] = ".".join(
                _segments(key.lineage or ()) + [key.qualname]
            )
        return entries

    # -- the name-resolver protocol ----------------------------------------

    def name(self, vk) -> str:
        "Display name for vk; index decoration is the caller's to append."
        key = vk.veckey or vk
        if "lineage" in self.excluded:
            return key.name
        segments = _segments(self.path(key), "modelnums" not in self.excluded)
        ambiguous = key in _ambiguous(self._units, self.shown)
        name = key.qualname if ambiguous else key.name
        return ".".join(segments + [name])

    def latex_path(self, vk) -> str:
        'vk\'s resolved path as latex subscript content, or "" if it has none.'
        key = vk.veckey or vk
        if "lineage" in self.excluded:
            return ""
        if key in _ambiguous(self._units, self.shown):
            return latex_path_label([key.namespace])
        return latex_path_label(
            _segments(self.path(key), "modelnums" not in self.excluded)
        )

    def text(self, vk) -> str:
        "vk as a reader sees it in text: its name, then its index or [:]."
        return decorated(self.name(vk), vk.idx, vk.shape, self)

    def latex(self, vk) -> str:
        """vk as a reader sees it in LaTeX, composed in the order text uses.

        Path and index share the subscript, latex's prefix slot, in the order
        text writes them -- so `Spar.c[1]` sets as {c}_{spar,1}.  A whole vector
        is set bold where text writes "[:]"; an element is a scalar, identified
        by its index instead.
        """
        name = latexify(vk.name, marks_vector(vk.idx, vk.shape, self.excluded))
        parts = [p for p in (self.latex_path(vk),) if p]
        if vk.idx and "idx" not in self.excluded:
            parts.append(",".join(map(str, vk.idx)))
        return merge_subscript(name, ",".join(parts)) if parts else name


def display_names(varkeys, excluded=()) -> dict:
    """{VarKey: its shortest unambiguous name among varkeys}.

    excluded is the format flags ("units", "idx", ...) the names are spelled
    with.
    """
    varkeys = list(varkeys)
    scope = DisplayScope(shown=varkeys, excluded=excluded)
    return {vk: scope.text(vk) for vk in varkeys}
