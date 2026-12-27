"The IR documents produced by Model.to_ir() and Solution.to_ir(), and diffs over them."

from .exceptions import IRVersionError
from .units import Quantity, ureg

# One version for both documents, because a solution IR joins a model IR: two
# numbers would admit pairings neither document could describe.
#
# Bump the major when a field is removed, re-keyed, or changes meaning; bump the
# minor when one is added, or starts appearing where it did not before. Readers
# check the major alone, so a minor bump never breaks one.
IR_VERSION = "10.0"


def check_ir_version(doc):
    """Raise unless `doc` is an IR document this gpkit can read.

    Checks the major alone: a minor bump is additive, so a document from a newer
    minor still carries every field this reader needs.
    """
    version = doc.get("gpkit_ir_version")
    parts = version.split(".") if isinstance(version, str) else []
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise IRVersionError(
            f"gpkit_ir_version {version!r} is not a 'major.minor' version string"
        )
    if parts[0] != IR_VERSION.partition(".")[0]:
        raise IRVersionError(
            f"gpkit_ir_version {version} cannot be read by this gpkit, which "
            f"writes {IR_VERSION}: a differing major version means a field was "
            f"removed, re-keyed, or redefined"
        )


def ir_units(obj) -> str:
    """The unit string an IR document carries, for anything bearing units.

    Full unit names ("meter**2", "USD"), because that is the only spelling that is
    both canonical and readable back by the unit registry:

    - VarKey.unitrepr keeps the user's own spelling, so m^2, m ** 2 and m*m all
      survive distinctly, by design, for TOML round-trips
    - the symbol form drops to glyphs a registry cannot parse -- USD becomes "$"
    - the display form substitutes a middle dot for products ("m⋅N"), and is
      platform-dependent besides

    Display spells units separately (display.spelling.unitstr), from the same
    live units.
    """
    if isinstance(getattr(obj, "units", None), Quantity):
        obj = obj.units  # a nomial or VarKey, whose units are a Quantity
    if not isinstance(obj, Quantity):
        return ""
    spelled = f"{obj.units:C}".replace(" ", "")
    return "" if spelled == "dimensionless" else spelled


def shown_whole(constraint) -> bool:
    """Whether a model IR constraint entry is shown as one relation.

    Every entry is, except a vector constraint with a side never written as one
    expression: only its elements' math is known, so each element is shown.
    The document's counterpart of constraints.set.shown_as.
    """
    if constraint.get("type") != "ArrayConstraint":
        return True
    return all("ast" in constraint[side] for side in ("left", "right"))


def _compare_values(baseline: dict, scenario: dict) -> tuple[float | None, bool]:
    """Ratio between two values, converting units, or None where undefined.

    The second return says the dimension changed, which is a different finding
    from a number moving.
    """
    b = ureg.Quantity(baseline["value"], baseline.get("units") or "dimensionless")
    s = ureg.Quantity(scenario["value"], scenario.get("units") or "dimensionless")
    if b.dimensionality != s.dimensionality:
        return None, True
    converted = s.to(b.units).magnitude
    if not b.magnitude:
        # Growing away from zero is an unbounded ratio, and JSON cannot carry
        # infinity -- the caller reports it as from_zero instead. Zero to zero
        # is no change. Shrinking *to* zero is just -1, so it needs none of this.
        return (0.0 if not converted else None), False
    return converted / b.magnitude - 1, False


def _diff_section(baseline: dict, scenario: dict, relative: bool) -> dict:
    """Partition two ref-keyed maps, and compare what they share.

    Values compare multiplicatively -- GP quantities are positive and the problem
    is convex in log space.  Sensitivities are already log derivatives, so they
    compare additively, and need no unit conversion at all.
    """
    matched, dimension_changed, from_zero = {}, {}, []
    for ref, old in baseline.items():
        if ref not in scenario:
            continue
        new = scenario[ref]
        if relative:
            rel, dim_changed = _compare_values(old, new)
            if dim_changed:
                dimension_changed[ref] = [old.get("units", ""), new.get("units", "")]
            elif rel is None:  # grew away from zero: the ratio is unbounded
                from_zero.append(ref)
            else:
                matched[ref] = float(rel)
        else:
            matched[ref] = float(new - old)
    section = {
        "matched": matched,
        "only_in_baseline": [r for r in baseline if r not in scenario],
        "only_in_scenario": [r for r in scenario if r not in baseline],
        "dimension_changed": dimension_changed,
        "from_zero": from_zero,
    }
    return {k: v for k, v in section.items() if v}


def _section_changed(section: dict, tol: float) -> bool:
    "Any key gained or lost, units or dimension changed, or a number beyond tol."
    for bucket in (
        "only_in_baseline",
        "only_in_scenario",
        "dimension_changed",
        "from_zero",
    ):
        if section.get(bucket):
            return True
    return any(abs(v) > tol for v in section.get("matched", {}).values())


def diff_solutions(baseline: dict, scenario: dict, tol: float = 1e-6) -> dict:
    """Compare two Solution.to_ir() documents.

    Reports which quantities each document has and how the shared ones moved. It
    carries neither values nor units, because both inputs already do, keyed by
    the same refs -- so it joins them the way a solution IR joins a model IR.
    Keys are the baseline's refs.
    """
    check_ir_version(baseline)
    check_ir_version(scenario)
    diff = {"cost": {}}
    rel, dim_changed = _compare_values(baseline["cost"], scenario["cost"])
    if dim_changed:  # the objective was rewritten, e.g. from a mass to a cost
        diff["cost"]["dimension_changed"] = [
            baseline["cost"].get("units", ""),
            scenario["cost"].get("units", ""),
        ]
    elif rel is None:
        diff["cost"]["from_zero"] = True
    else:
        diff["cost"]["rel"] = float(rel)

    sections = {}
    for name in ("primal", "constants"):
        section = _diff_section(baseline.get(name, {}), scenario.get(name, {}), True)
        if section:
            sections[name] = diff[name] = section
    sens = _diff_section(
        baseline["sensitivities"]["variables"],
        scenario["sensitivities"]["variables"],
        False,
    )
    if sens:
        sections["sensitivities"] = sens
        diff["sensitivities"] = {"variables": sens}

    diff["changed"] = (
        "dimension_changed" in diff["cost"]
        or "from_zero" in diff["cost"]
        or abs(diff["cost"].get("rel", 0)) > tol
        or any(_section_changed(s, tol) for s in sections.values())
    )
    return diff
