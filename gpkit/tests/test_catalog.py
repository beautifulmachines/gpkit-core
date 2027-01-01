"""Catalog smoke test: every registered model must build, solve, and match cost.

Public API (importable by other repos):
  load_catalog(start)          — load models list from catalog.toml nearest to `start`
  catalog_model(entry)         — the built model for one entry
  catalog_ids(models)          — generate pytest parametrize IDs
  run_catalog_test(entry)      — the shared test body
  run_catalog_snapshots(entry, start)
                               — write structure and solution snapshots for one
                                 entry into <start's dir>/snapshots/; drift shows
                                 up as a git diff, like docs/source/examples
  run_catalog_to_ir(entry)     — the IR document serializes and is self-consistent
"""

import importlib
import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

from gpkit import gpm
from gpkit.util.small_scripts import mag

# Expected (cost, rel_tol) for each gpkit-core catalog entry by id.
# External repos using run_catalog_test can put expected_cost/expected_cost_tol
# directly in their catalog.toml entries instead.
_EXPECTED_COSTS = {
    "minimal": (1, 1e-6),
    "air_tank": (2.3526, 1e-3),  # just above 1.5*pV*rho*SF/sigma, plus 10% growth
    "beam": (32.633, 1e-3),
    "pipeline": (391108.9, 0.001),
    "uav": (7105.40, 0.001),  # the thesis's 3731 N + 3374 N, to its 4 digits
}


def _find_catalog(start):
    """Walk up from `start` to find catalog.toml."""
    p = Path(start).resolve().parent
    for _ in range(4):
        candidate = p / "catalog.toml"
        if candidate.exists():
            return candidate
        p = p.parent
    raise FileNotFoundError("catalog.toml not found in any parent directory")


def load_catalog(start):
    """Load models list from the catalog.toml nearest to `start`.

    An entry's `gpm` path is written relative to catalog.toml, and comes back
    absolute, so an entry builds from any working directory.
    """
    path = _find_catalog(start)
    with open(path, "rb") as f:
        models = tomllib.load(f).get("models", [])
    for entry in models:
        if "gpm" in entry:
            entry["gpm"] = path.parent / entry["gpm"]
    return models


def catalog_ids(models):
    """Return pytest parametrize IDs for a list of catalog model entries."""
    return [m["id"] if "id" in m else f"{m['module']}:{m['class']}" for m in models]


def run_catalog_test(model_entry):
    """Each catalog entry must: import, build, and solve. Assert cost if provided."""
    m = catalog_model(model_entry)
    name = type(m).__name__

    assert m.cost is not None, (
        f"{name} did not set self.cost. setup() must assign self.cost."
    )

    sol = _solve(m)
    assert sol is not None
    for val in sol.primal.values():
        assert not np.isnan(np.atleast_1d(mag(val))).any(), f"{name}: NaN in solution"

    # expected_cost in the catalog entry takes precedence (for external repos);
    # fall back to the built-in table for gpkit-core entries.
    if "expected_cost" in model_entry:
        expected = model_entry["expected_cost"]
        tol = model_entry.get("expected_cost_tol", 0.01)
    else:
        entry = _EXPECTED_COSTS.get(model_entry.get("id"))
        if entry is None:
            return
        expected, tol = entry

    assert mag(sol.cost) == pytest.approx(expected, rel=tol), (
        f"{name} cost {mag(sol.cost):.6g} does not match "
        f"expected {expected} (rel tol {tol})"
    )


def catalog_model(model_entry):
    """The built model for a catalog entry: a model in its GPM file, or its class.

    A file with several models that state objectives needs the entry to name
    one, as `model`.
    """
    if "gpm" in model_entry:
        return gpm.load(model_entry["gpm"], model_entry.get("model"))
    mod = importlib.import_module(model_entry["module"])
    return getattr(mod, model_entry["class"]).default()


def _solve(model):
    "Solve however the model's own math requires."
    return model.solve(verbosity=0) if model.is_gp() else model.localsolve(verbosity=0)


def run_catalog_to_ir(model_entry):
    """The IR document survives JSON and declares every variable it substitutes.

    The IR is export only, so what it owes a consumer is a complete and
    self-consistent document rather than a reconstructable one.
    """
    ir = catalog_model(model_entry).to_ir()
    assert json.loads(json.dumps(ir)) == ir
    dangling = sorted(set(ir.get("substitutions", {})) - set(ir["variables"]))
    assert not dangling, f"substitutions name undeclared variables: {dangling}"

    def tree_refs(node):
        yield from node["constraints"]
        for child in node["children"]:
            yield from tree_refs(child)

    # every written constraint claimed by exactly one node, and every element
    # belonging to one of them, which is what lets a consumer join the two
    constraints = ir["constraints"]
    written = [ref for ref, c in constraints.items() if "veckey_ref" not in c]
    claimed = list(tree_refs(ir["model_tree"]))
    assert sorted(claimed) == sorted(written)
    assert all(
        constraints[c["veckey_ref"]]["shape"] == c["shape"]
        for c in constraints.values()
        if "veckey_ref" in c
    )


def _under_range(parts, j):
    "Whether index j is in a row whose section heading already shows a range."
    *above, line = "[0]".join(parts[:j:2]).split("\n")
    heading = next((s for s in reversed(above) if s.startswith("[")), "")
    return not line.startswith("[") and ".." in heading


def _snapshot_children(children):
    """Show consecutive array elements with matching submodels once.

    In a run each bracketed index either stays put or advances by one each
    time. Thus a binding like W_end = W[i+1] shows [1..5] under [legs[0..4]].
    Other numbers, names and constraint text must match exactly. In a section whose
    heading already shows a range, a row's range follows that one, so a row that would
    follow an outer array instead ends the run.
    """
    i = 0
    while i < len(children):
        path, block = children[i]
        i += 1
        member = re.fullmatch(r"(.+)\[(\d+)\]", path)
        if not member:
            yield block
            continue
        name, start = member.groups()
        # Odd positions hold the indices, even ones the intervening text.
        first = re.split(r"\[(\d+)\]", block)
        last = first
        moving = None
        offset = 0
        while i < len(children):
            path, other = children[i]
            if path != f"{name}[{int(start) + offset + 1}]":
                break
            parts = re.split(r"\[(\d+)\]", other)
            if first[::2] != parts[::2]:
                break
            changed = [j for j in range(1, len(first), 2) if first[j] != parts[j]]
            if moving is not None and changed != moving:
                break
            if any(parts[j] != str(int(first[j]) + offset + 1) for j in changed):
                break
            if any(_under_range(first, j) for j in changed):
                break
            moving = changed
            last = parts
            offset += 1
            i += 1
        for j in range(1, len(first), 2):
            index = first[j] if first[j] == last[j] else f"{first[j]}..{last[j]}"
            first[j] = f"[{index}]"
        yield "".join(first)


def structure_digest(model) -> str:
    """Line-per-item rendering of a model's variable names and constraints.

    Built from an unsolved report, so it holds no values and needs no solver:
    it changes only when naming or structure changes.  One line per item keeps
    diffs minimal.
    """

    def walk(section):
        lines = [f"[{section['lineage_path'] or section['title']}]"]
        for kind in ("free", "fixed"):
            for v in section[f"{kind}_variables"]:
                # source locates variables owned elsewhere, whose displayed
                # names are shortened against this section
                src = f"  [{v['source']}]" if v["source"] else ""
                lines.append(f"  {kind:5} {v['name']}{src}")
        for group in section["constraint_groups"]:
            label = f" ({group['label']})" if group["label"] else ""
            for c in group["constraints"]:
                lines.append(f"  cons{label}  {c['str']}")
        children = [
            (child["lineage_path"], walk(child)) for child in section["children"]
        ]
        lines.extend(_snapshot_children(children))
        return "\n".join(lines)

    return walk(model.report(fmt="dict")) + "\n"


def _write_snapshot(path: Path, content: str):
    "Write content to path, creating parent dirs. Drift surfaces as a git diff."
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def run_catalog_snapshots(model_entry, start):
    """Write structure and solution snapshots for one catalog entry.

    Snapshots land in <start's directory>/snapshots/.  Following the
    docs/source/examples convention, these are regenerated rather than
    asserted — a change shows up as a git diff to review, so deliberate
    improvements are as easy to land as regressions are to spot.
    """
    m = catalog_model(model_entry)
    entry_id = model_entry.get("id", type(m).__name__)
    outdir = Path(start).resolve().parent / "snapshots"

    _write_snapshot(outdir / f"{entry_id}.structure.txt", structure_digest(m))
    _write_snapshot(outdir / f"{entry_id}.solution.txt", m.table(_solve(m)))


try:
    _CATALOG = load_catalog(__file__)
except FileNotFoundError:
    _CATALOG = []


_LEGS = """\
model Leg
  uses start: dimensionless
  uses end: dimensionless
  x
  rise: x >= start*end
model Path
  minimize sum(legs.x)
  w = [1, 2, 3, 4, 5, 6]
  legs(5) = Leg(start = w[:-1], end = w[1:])
"""


def test_snapshot_follows_the_array_index():
    digest = structure_digest(gpm.loads(_LEGS))
    assert "[legs[0..4]]" in digest
    assert "  fixed start  [w[0..4]]" in digest
    assert "  fixed end  [w[1..5]]" in digest
    assert digest.count("  cons  ") == 1
    changed = structure_digest(gpm.loads(_LEGS.replace("start*end", "2*start*end")))
    lines = zip(digest.splitlines(), changed.splitlines(), strict=True)
    assert sum(old != new for old, new in lines) == 1


def test_a_shared_source_keeps_its_index():
    digest = structure_digest(gpm.loads(_LEGS.replace("w[:-1]", "w[2]")))
    assert "[legs[0..4]]" in digest
    assert "  fixed start  [w[2]]" in digest
    assert "  fixed end  [w[1..5]]" in digest


def test_a_fixed_element_breaks_a_run():
    model = gpm.loads(_LEGS, settings={"legs[2].x": "10"})
    digest = structure_digest(model)
    assert "[legs[0..1]]\n  free  x" in digest
    assert "[legs[2]]\n  fixed x" in digest
    assert "[legs[3..4]]\n  free  x" in digest
    assert "  fixed end  [w[4..5]]" in digest
    assert digest.count("  cons  ") == 3


def test_nested_ranges_compare_whole_subtrees():
    text = """\
model Cell
  x
  low: x >= 2
model Panel
  cells(3) = Cell()
model Board
  minimize sum(panels.cells.x)
  panels(2) = Panel()
"""
    digest = structure_digest(gpm.loads(text))
    assert "[panels[0..1].cells[0..2]]" in digest
    assert digest.count("  cons  ") == 1
    changed = gpm.loads(text, settings={"panels[0].cells[1].x": "4"})
    digest = structure_digest(changed)
    assert "[panels[0].cells[1]]\n  fixed x" in digest
    assert "[panels[1].cells[0..2]]" in digest
    assert digest.count("  cons  ") == 4


def test_a_range_follows_the_innermost_array():
    text = """\
model Tank
  w
  low: w >= 1
model Bank
  tanks(2) = Tank()
model Cell
  uses q: dimensionless
  x
  c: x >= q
model Panel
  uses t: Tank
  cells(2) = Cell(q = t.w)
model Board
  minimize sum(panels.cells.x)
  bank = Bank()
  panels(2) = Panel(t = bank.tanks)
"""
    by_panel = structure_digest(gpm.loads(text))
    for i in range(2):
        rows = f"[panels[{i}].cells[0..1]]\n  free  x\n  free  q  [bank.tanks[{i}].w]"
        assert rows in by_panel
    text = text.replace("uses t: Tank", "uses b: Bank").replace("t.w", "b.tanks.w")
    by_cell = structure_digest(gpm.loads(text.replace("t = bank.tanks", "b = bank")))
    rows = "[panels[0..1].cells[0..1]]\n  free  x\n  free  q  [bank.tanks[0..1].w]"
    assert rows in by_cell


def test_an_index_that_skips_breaks_a_run():
    text = _LEGS.replace("legs(5)", "legs(3)").replace("w[:-1]", "w[::2]")
    digest = structure_digest(gpm.loads(text.replace("w[1:]", "w[1]")))
    for i in range(3):
        assert f"  fixed start  [w[{2 * i}]]" in digest


def test_an_index_that_stops_advancing_breaks_a_run():
    children = [
        (f"a[{i}]", f"[a[{i}]]\n  fixed q  [w[{j}]]")
        for i, j in ((0, 0), (1, 1), (2, 0))
    ]
    assert list(_snapshot_children(children)) == [
        "[a[0..1]]\n  fixed q  [w[0..1]]",
        "[a[2]]\n  fixed q  [w[0]]",
    ]


def test_an_entry_names_one_of_its_files_models(tmp_path):
    path = tmp_path / "two.gpm"
    path.write_text(
        "model Small\n  minimize x\n  x [m]\n  c: x >= 1 [m]\n"
        "model Big\n  minimize x\n  x [m]\n  c: x >= 2 [m]\n"
    )
    model = catalog_model({"gpm": path, "model": "Big"})
    assert mag(_solve(model).cost) == pytest.approx(2)


@pytest.mark.parametrize("model_entry", _CATALOG, ids=catalog_ids(_CATALOG))
def test_catalog_model(model_entry):
    """Each catalog entry must: import, build, and solve. Assert cost if provided."""
    run_catalog_test(model_entry)


@pytest.mark.parametrize("model_entry", _CATALOG, ids=catalog_ids(_CATALOG))
def test_catalog_snapshots(model_entry):
    """Regenerate each catalog entry's snapshots; drift shows as a git diff."""
    run_catalog_snapshots(model_entry, __file__)


@pytest.mark.parametrize("model_entry", _CATALOG, ids=catalog_ids(_CATALOG))
def test_catalog_to_ir(model_entry):
    run_catalog_to_ir(model_entry)
