"Model nodes built from explicit parts, as a model language lowers to them."

import pytest

from gpkit import Model, Variable
from gpkit.toml import save_subs


def _store():
    "A tank inside a store: two nodes, named by path, with named constraints."
    tank_kind = type("Tank", (Model,), {"__doc__": "A thin-walled spherical tank."})
    store_kind = type("Store", (Model,), {"__doc__": "Air and the tank holding it."})
    tank_vars = {
        "V": Variable("V", "m^3", "volume", value=1, lineage=("tank",)),
        "rho": Variable("rho", "kg/m^3", "wall density", value=1000, lineage=("tank",)),
        "r": Variable("r", "m", "radius", lineage=("tank",)),
        "t": Variable("t", "m", "wall thickness", lineage=("tank",)),
        "m": Variable("m", "kg", "tank mass", lineage=("tank",)),
    }
    V, rho, r, t, m_tank = tank_vars.values()
    m = Variable("m", "kg", "total mass")
    tank = tank_kind._node(
        ("tank",),
        {
            "": {"volume": 4.19 * r**3 >= V},
            "walls": {0: t >= 0.01 * r, 1: m_tank >= 12.6 * rho * r**2 * t},
        },
        {},
        [v.key for v in tank_vars.values()],
    )
    return store_kind._node(
        (), {"": {"mass": m >= m_tank}}, {"tank": tank}, [m.key], cost=m
    )


class TestModelNode:
    def test_refs_are_paths(self):
        ir = _store().to_ir()
        assert {"tank.r", "tank.t", "tank.m", "m"} <= set(ir["variables"])
        assert set(ir["constraints"]) == {
            "mass",
            "tank.volume",
            "tank.walls[0]",
            "tank.walls[1]",
        }

    def test_model_tree_has_classes_and_paths(self):
        tree = _store().to_ir()["model_tree"]
        assert (tree["class"], tree["instance_id"]) == ("Store", "")
        (child,) = tree["children"]
        assert (child["class"], child["instance_id"]) == ("Tank", "tank")
        assert child["constraints"] == ["tank.volume", "tank.walls[0]", "tank.walls[1]"]

    def test_sensitivities_by_constraint_name(self):
        "Mass grows as r^3, and r^3 as the volume, so the volume binds one to one."
        sol = _store().solve(verbosity=0)
        assert sol.sens.constraints_by_key["tank.volume"] == pytest.approx(1)

    def test_report_sections_carry_class_and_description(self):
        (tank,) = _store().report(fmt="dict")["children"]
        assert tank["title"] == "Tank"
        assert tank["description"] == "A thin-walled spherical tank."

    def test_get_var_follows_child_names(self):
        assert _store().get_var("tank.r").key.ref == "tank.r"

    def test_scope_names_read_as_model_names(self):
        store = _store()
        assert store.get_var("tank.r").key.models == ("tank",)
        assert "[tank]" in save_subs(store)
