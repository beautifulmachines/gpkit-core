"""Tests for gpkit.budgets — variable budget computation and display."""

import json
import math
import pickle
import warnings

import pytest

from gpkit import Model, Variable, VectorVariable, exp_guess, units
from gpkit.budgets import Budget, build_budget, find_budget_constraints
from gpkit.constraints.set import constraint_keys, constraint_senss

# ---------------------------------------------------------------------------
# Test models
# Each submodel exposes self.m (the mass Variable, with kg units) and uses
# properly-unitized lower bounds so GP constraints are dimensionally consistent.
# ---------------------------------------------------------------------------


class Spar(Model):
    """Spar submodel fixture: single mass variable with a lower bound."""

    m: Variable

    def setup(self):
        m_min = Variable("m_min", "kg", "spar minimum mass", value=10)
        self.m = Variable("m", "kg", "spar mass")
        self.cost = self.m
        return [self.m >= m_min]


class Skin(Model):
    """Skin submodel fixture: single mass variable with a lower bound."""

    m: Variable

    def setup(self):
        m_min = Variable("m_min", "kg", "skin minimum mass", value=5)
        self.m = Variable("m", "kg", "skin mass")
        self.cost = self.m
        return [self.m >= m_min]


class Wing(Model):
    """Wing submodel fixture: mass budgeted across spar and skin."""

    spar: Spar
    skin: Skin
    m: Variable

    def setup(self):
        self.spar = Spar()
        self.skin = Skin()
        self.m = Variable("m", "kg", "wing mass")
        self.cost = self.m
        return [self.m >= self.spar.m + self.skin.m, self.spar, self.skin]


class Aircraft(Model):
    """Top-level aircraft fixture: total mass budgeted by wing mass."""

    wing: Wing
    m: Variable

    def setup(self):
        self.wing = Wing()
        self.m = Variable("m", "kg", "total mass")
        self.cost = self.m
        return [self.m >= self.wing.m, self.wing]


class SlackModel(Model):
    """Budget constraint that is NOT tight at the optimum.

    m_total is fixed at 100 kg; m_wing optimizes to its lower bound of 60 kg.
    The budget constraint m_total >= m_wing is slack (100 > 60).
    """

    m_wing: Variable
    m_total: Variable

    def setup(self):
        m_wing_min = Variable("m_wing_min", "kg", "wing mass lower bound", value=60)
        self.m_wing = Variable("m_wing", "kg", "wing mass")
        self.m_total = Variable("m_total", "kg", "total mass (fixed)", value=100)
        self.cost = self.m_wing
        return [
            self.m_total >= self.m_wing,  # budget constraint (slack: 100 > 60)
            self.m_wing >= m_wing_min,  # wing: forces m_wing = 60 kg
        ]


class ZeroTermBudgetModel(Model):
    """Budget where one term has a zero substitution (value=0).

    Substituting 0 into a GP Monomial can produce a Signomial rather than a
    numeric quantity, causing _make_term to silently return NaN and to_dict()
    to emit values that strict JSON serializers reject.
    """

    def setup(self):
        m_pay = Variable("m_pay", "kg", "zero-valued term", value=0)
        self.m_struct = Variable("m_struct", "kg", "structural mass")
        self.m = Variable("m", "kg", "total mass")
        self.cost = self.m
        return [
            self.m >= self.m_struct + m_pay,
            self.m_struct >= Variable("m_struct_min", "kg", value=10),
        ]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def solve(model):
    """Solve *model* silently and return (solution, model)."""
    sol = model.solve(verbosity=0)
    return sol, model


# ---------------------------------------------------------------------------
# Tests: find_budget_constraints
# ---------------------------------------------------------------------------


class TestFindBudgetConstraints:
    """Tests for find_budget_constraints()."""

    def test_wing_budget(self):
        model = Aircraft()
        sol, _ = solve(model)
        matches = find_budget_constraints(
            model.wing.m.key, constraint_senss(model, sol)
        )
        # Wing has one budget constraint: wing.m >= spar.m + skin.m
        assert len(matches) >= 1
        _, lt, _ = matches[0]
        # lt should have two terms (spar.m and skin.m)
        assert len(lt.hmap) == 2

    def test_top_level(self):
        model = Aircraft()
        sol, _ = solve(model)
        matches = find_budget_constraints(model.m.key, constraint_senss(model, sol))
        assert len(matches) >= 1

    def test_leaf_budget_has_constant_term(self):
        model = Aircraft()
        sol, _ = solve(model)
        # Spar mass has budget constraint m >= m_min, where m_min is a constant
        matches = find_budget_constraints(
            model.wing.spar.m.key, constraint_senss(model, sol)
        )
        assert len(matches) >= 1
        _, lt, _ = matches[0]
        # m_min is a substituted constant, so lt has exactly one constant term
        assert len(lt.hmap) == 1

    def test_skips_a_function_side(self):
        x, y, w = Variable("x"), Variable("y"), Variable("w")
        model = Model(w, [w >= x + y + 1, y <= exp_guess(x, 1), y >= 2])
        sol = model.localsolve(verbosity=0)
        budget = build_budget(model, sol, w)
        assert len(budget.children) == 3


# ---------------------------------------------------------------------------
# Tests: build_budget — basic decomposition
# ---------------------------------------------------------------------------


class TestBuildBudgetBasic:
    """Tests for build_budget() basic decomposition."""

    def test_returns_budget(self):
        model = Aircraft()
        sol, _ = solve(model)
        assert isinstance(build_budget(model, sol, model.m), Budget)

    def test_total_correct(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert abs(b.total - float(sol[model.m].magnitude)) < 1e-6

    def test_units(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert b.units == "kg"

    def test_children_sum_to_total(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        child_sum = sum(n.value for n in b.children)
        assert abs(child_sum - b.total) / b.total < 1e-4

    def test_fractions_sum_to_one(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        frac_sum = sum(n.fraction for n in b.children)
        assert abs(frac_sum - 1.0) < 1e-4

    def test_recursion_into_wing(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        # One child (wing.m), which itself has two children (spar.m, skin.m)
        assert len(b.children) == 1
        wing_node = b.children[0]
        assert len(wing_node.children) == 2

    def test_display_units(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m, display_units="g")
        assert b.units == "g"
        assert b.total > 1000  # 15 kg → 15000 g

    def test_child_labels_include_model_context(self):
        # Child labels must include lineage so "m" is not ambiguous
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        wing_node = b.children[0]
        assert "Wing" in wing_node.label
        spar_node = next(n for n in wing_node.children if abs(n.value - 10) < 1e-3)
        assert "Spar" in spar_node.label

    def test_child_labels_drop_parent_lineage(self):
        # Under Aircraft, the wing node should be "Wing.m" not "Aircraft.Wing.m"
        # Under Wing, the spar node should be "Spar.m" not "Aircraft.Wing.Spar.m"
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        wing_node = b.children[0]
        assert wing_node.label == "Wing.m"
        spar_node = next(n for n in wing_node.children if abs(n.value - 10) < 1e-3)
        assert spar_node.label == "Spar.m"


# ---------------------------------------------------------------------------
# Tests: slack detection
# ---------------------------------------------------------------------------


class TestBudgetSlack:
    """Tests for slack detection when a budget constraint is not tight."""

    def test_slack_node_added(self):
        model = SlackModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m_total)
        labels = [n.label for n in b.children]
        assert "[slack]" in labels

    def test_slack_node_value(self):
        model = SlackModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m_total)
        slack_node = next(n for n in b.children if n.label == "[slack]")
        # m_total=100 kg, m_wing=60 kg → slack = 40 kg
        assert slack_node.value == pytest.approx(40.0, rel=1e-4)


# ---------------------------------------------------------------------------
# Tests: Model.budget() method
# ---------------------------------------------------------------------------


class TestModelBudgetMethod:
    """Tests for the Model.budget() convenience method."""

    def test_method_returns_budget(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = model.budget(sol, model.m)
        assert isinstance(b, Budget)

    def test_a_restored_solution_joins_its_model(self):
        "A solution holds constraints by key, so one that left the process still joins."
        model = Aircraft()
        sol, _ = solve(model)
        restored = pickle.loads(pickle.dumps(sol))
        assert isinstance(model.budget(restored, model.m), Budget)


# ---------------------------------------------------------------------------
# Tests: rendering
# ---------------------------------------------------------------------------


class TestBudgetRendering:
    """Tests for Budget.text(), .markdown(), .to_dict(), and __repr__."""

    def test_text_contains_units(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert "[kg]" in b.text()

    def test_text_contains_percent(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert "%" in b.text()

    def test_markdown_has_table(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        md = b.markdown()
        assert "| --- |" in md
        assert "[kg]" in md

    def test_to_dict(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        d = b.to_dict()
        assert d["units"] == "kg"
        assert d["value"] == pytest.approx(b.total)
        assert d["fraction"] == 1.0
        # the top row is shaped like every other row, and named as text() names it
        assert d.keys() == d["children"][0].keys()
        assert f"Budget  —  {d['label']}" in b.text()

    def test_to_dict_zero_term_json_safe(self):
        """A zero-substituted budget term must not produce NaN in to_dict().

        Substituting 0 into a GP Monomial via Solution.__getitem__ returns a
        Signomial rather than a numeric quantity, making _make_term fall back
        to NaN.  NaN is not valid JSON when serialized with allow_nan=False
        (as used by Starlette and other strict HTTP frameworks).
        """
        model = ZeroTermBudgetModel()
        sol, _ = solve(model)
        d = build_budget(model, sol, model.m).to_dict()
        # allow_nan=False mirrors strict serializers (e.g. Starlette JSONResponse)
        json.dumps(d, allow_nan=False)

    def test_repr_is_text(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert repr(b) == b.text()


# ---------------------------------------------------------------------------
# Tests: error handling
# ---------------------------------------------------------------------------


class TestBudgetErrors:
    """Tests for error handling in build_budget()."""

    def test_type_error_on_string(self):
        model = Aircraft()
        sol, _ = solve(model)
        with pytest.raises(TypeError):
            build_budget(model, sol, "m")

    def test_spar_budget_leaf(self):
        # Spar.m >= m_min: m_min is a bare variable, kept as a child row.
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.wing.spar.m)
        assert any("m_min" in c.label for c in b.children)

    def test_compound_leaf_suppressed_when_alone(self):
        # Compound monomial expressions (multiple variables, like rho*A*L)
        # are dropped when they're the only child of their parent.
        class Inner(Model):
            """Mass equals a 3-variable compound monomial expression."""

            m: Variable

            def setup(self):
                rho = Variable("rho", "kg/m^3", value=7800)
                length = Variable("L", "m", value=0.1)
                area = Variable("A", "m^2", value=1e-4)
                self.m = Variable("m", "kg")
                self.cost = self.m
                return [self.m >= rho * length * area]

        model = Inner()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert not b.children

    def test_multi_term_posynomial_keeps_children(self):
        # Wing.m >= Spar.m + Skin.m has two terms — both rows must stay.
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        wing_node = b.children[0]
        assert len(wing_node.children) == 2


# ---------------------------------------------------------------------------
# Tests: growth allowance integration
# ---------------------------------------------------------------------------


class GrowthSpar(Model):
    """Leaf component with a 20% growth allowance."""

    m: Variable

    def setup(self):
        e = Variable("e", "kg", "spar nominal estimate", value=50)
        self.m = Variable("m", "kg", "spar mass", growth=0.20)
        self.cost = self.m
        return [self.m >= e]


class GrowthSkin(Model):
    """Leaf component without a growth allowance."""

    m: Variable

    def setup(self):
        e = Variable("e", "kg", "skin nominal estimate", value=30)
        self.m = Variable("m", "kg", "skin mass")
        self.cost = self.m
        return [self.m >= e]


class GrowthWing(Model):
    """Wing with 10% subsystem growth budgeted across two spars."""

    spar1: GrowthSpar
    spar2: GrowthSpar
    m: Variable

    def setup(self):
        self.spar1 = GrowthSpar()
        self.spar2 = GrowthSpar()
        self.m = Variable("m", "kg", "wing mass", growth=0.10)
        self.cost = self.m
        return [
            self.m >= self.spar1.m + self.spar2.m,
            self.spar1,
            self.spar2,
        ]


class GrowthMixedWing(Model):
    """Wing with 10% growth, mixing a growth-enabled spar and a plain skin."""

    spar: GrowthSpar
    skin: GrowthSkin
    m: Variable

    def setup(self):
        self.spar = GrowthSpar()
        self.skin = GrowthSkin()
        self.m = Variable("m", "kg", "wing mass", growth=0.10)
        self.cost = self.m
        return [
            self.m >= self.spar.m + self.skin.m,
            self.spar,
            self.skin,
        ]


class BareParentGrowthChild(Model):
    """Bare (no-growth) parent with one growth child and one plain child."""

    spar: GrowthSpar
    skin: GrowthSkin
    m: Variable

    def setup(self):
        self.spar = GrowthSpar()  # m with growth=0.20, e=50 → m=60
        self.skin = GrowthSkin()  # m with no growth, e=30 → m=30
        self.m = Variable("m", "kg", "total mass")  # NO growth declared
        self.cost = self.m
        return [
            self.m >= self.spar.m + self.skin.m,  # m declares no growth
            self.spar,
            self.skin,
        ]


class BareGrandparentGrowthGrandchild(Model):
    """Two levels of bare (no-growth) parents; growth only in the grandchild."""

    wing: BareParentGrowthChild
    m: Variable

    def setup(self):
        self.wing = BareParentGrowthChild()  # bare parent with growth grandchild
        skin2 = GrowthSkin()  # no growth, e=30
        self.m = Variable("m", "kg", "aircraft mass")  # NO growth
        self.cost = self.m
        return [
            self.m >= self.wing.m + skin2.m,  # bare, no growth
            self.wing,
            skin2,
        ]


class TestBudgetWithGrowth:
    """Budget walker peels off allowance terms and computes Nominal/Growth columns."""

    def test_allowance_term_not_rendered_as_child(self):
        model = GrowthSpar()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        labels = [n.label for n in b.children]
        assert not any("growth" in (lbl or "") for lbl in labels)

    def test_leaf_cbe_plus_ga_equals_total(self):
        model = GrowthSpar()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        # m = 1.20 * 50 = 60; cbe = 50 (from leaf expr); ga = 10
        assert b.total == pytest.approx(60.0, rel=1e-4)
        assert b.cbe_total == pytest.approx(50.0, rel=1e-4)
        assert b.ga_total == pytest.approx(10.0, rel=1e-4)
        assert b.cbe_total + b.ga_total == pytest.approx(b.total, rel=1e-4)

    def test_two_level_recursive_ga_accumulation(self):
        model = GrowthWing()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        # spar_total = 60 each; wing_cbe constraint = 120; wing.m = 132
        # leaf cbe sum (recursive) = 50 + 50 = 100
        # ga (recursive) = 132 - 100 = 32 (wing's 12 + two spars' 10 each)
        assert b.total == pytest.approx(132.0, rel=1e-4)
        assert b.cbe_total == pytest.approx(100.0, rel=1e-4)
        assert b.ga_total == pytest.approx(32.0, rel=1e-4)

    def test_invariant_at_every_node(self):
        model = GrowthWing()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        for node in _walk_all_nodes(b.children):
            assert node.cbe_value + node.ga_value == pytest.approx(node.value, rel=1e-4)

    def test_growth_leaf_keeps_named_var(self):
        # GrowthSpar has m >= e·(1 + f); e is a bare variable so its row
        # is kept (the user named it for a reason).
        model = GrowthSpar()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert any(c.label == "e" for c in b.children)
        assert b.cbe_total == pytest.approx(50.0, rel=1e-4)
        assert b.ga_total == pytest.approx(10.0, rel=1e-4)

    def test_growth_with_compound_rollup_keeps_cbe_ga_split(self):
        # When the rollup is compound (rho*A*L), the lone non-growth term
        # is dropped — but the parent's cbe/ga split must still match
        # value/(1+growth) and value*growth/(1+growth) respectively.
        class GrowthCompoundExpr(Model):
            """Mass with growth declared on a compound rollup expression."""

            m: Variable

            def setup(self):
                rho = Variable("rho", "kg/m^3", value=7800)
                length = Variable("L", "m", value=0.1)
                area = Variable("A", "m^2", value=1e-4)
                self.m = Variable("m", "kg", growth=0.20)
                self.cost = self.m
                return [self.m >= rho * length * area]

        model = GrowthCompoundExpr()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        # rho * L * A = 7800 * 0.1 * 1e-4 = 0.078 kg.
        # m = 0.078 * 1.20 = 0.0936 kg; cbe = 0.078; ga = 0.0156.
        assert b.total == pytest.approx(0.0936, rel=1e-4)
        assert b.cbe_total == pytest.approx(0.078, rel=1e-4)
        assert b.ga_total == pytest.approx(0.0156, rel=1e-4)
        # Compound term collapsed; no children rendered.
        assert not b.children

    def test_mixed_growth_and_plain_children(self):
        model = GrowthMixedWing()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        # Spar: cbe=50, ga=10, total=60
        # Skin: cbe=30, ga=0, total=30 (no growth declared)
        # Wing.m_cbe = spar.m + skin.m = 90; Wing.m_growth = 9; Wing.m = 99
        # Recursive cbe at wing = 50 + 30 = 80; ga = 99 - 80 = 19
        assert b.total == pytest.approx(99.0, rel=1e-4)
        assert b.cbe_total == pytest.approx(80.0, rel=1e-4)
        assert b.ga_total == pytest.approx(19.0, rel=1e-4)
        # Skin's row should have ga=0
        skin_node = next(
            n
            for n in b.children
            if n.vk and n.vk.name == "m" and "skin" in n.vk.lineagestr().lower()
        )
        assert skin_node.ga_value == pytest.approx(0.0, abs=1e-4)


class TestBudgetRenderingWithGrowth:
    """Text/markdown render adds Nominal and Growth columns when growth is present."""

    def test_text_includes_nominal_and_growth_columns(self):
        model = GrowthWing()
        sol, _ = solve(model)
        out = build_budget(model, sol, model.m).text()
        assert "Nominal" in out
        assert "Growth" in out

    def test_markdown_includes_nominal_and_growth_columns(self):
        model = GrowthWing()
        sol, _ = solve(model)
        out = build_budget(model, sol, model.m).markdown()
        assert "Nominal" in out
        assert "Growth" in out

    def test_text_unchanged_for_no_growth_budget(self):
        model = Aircraft()
        sol, _ = solve(model)
        out = build_budget(model, sol, model.m).text()
        assert "Nominal" not in out
        assert "Growth" not in out

    def test_to_dict_always_has_cbe_ga(self):
        model = GrowthSpar()
        sol, _ = solve(model)
        d = build_budget(model, sol, model.m).to_dict()
        assert d["cbe_value"] + d["ga_value"] == pytest.approx(d["value"], rel=1e-4)


class TestBudgetGrowthCellBlanking:
    """GA cell renders blank for rows with no growth in their subtree."""

    def test_leaf_row_in_growth_subtree_has_blank_ga(self):
        # The 'e' row (bare named variable) is rendered; its Growth column
        # should be blank because e itself has no growth allowance.
        model = GrowthSpar()
        sol, _ = solve(model)
        out = build_budget(model, sol, model.m).text()
        e_line = next(
            line for line in out.splitlines() if line.lstrip().startswith("e ")
        )
        tokens = e_line.split()
        assert tokens == ["e", "50", "50", "[kg]", "83.3%"]

    def test_non_growth_submodel_has_blank_ga_despite_noise(self):
        model = GrowthMixedWing()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        # Find the GrowthSkin.m node (no growth declared)
        skin_node = next(n for n in b.children if n.vk and "Skin" in n.label)
        assert skin_node.has_growth is False
        # Even if numerical noise made ga_value tiny non-zero, render should
        # be blank. Check the rendered line.
        out = b.text()
        skin_line = next(line for line in out.splitlines() if "GrowthSkin.m" in line)
        # No numeric token between Nominal=30 and Total=30
        tokens = skin_line.split()
        assert tokens == ["GrowthSkin.m", "30", "30", "[kg]", "30.3%"]

    def test_growth_enabled_row_still_renders_numeric_ga(self):
        model = GrowthSpar()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert b.has_growth is True
        # The top-row entry in the rendered table should carry the numeric GA
        out = b.text()
        # The first row beneath the divider line is the top-level "Spar.m"
        # row; it should contain "10" (the growth allowance value).
        top_row = next(
            line
            for line in out.splitlines()
            if "GrowthSpar" in line and "Budget" not in line
        )
        tokens = top_row.split()
        # Tokens: ['GrowthSpar.m', nominal=50, growth=10, total=60, units, frac]
        assert "10" in tokens

    def test_has_growth_propagates_in_to_dict(self):
        model = GrowthSpar()
        sol, _ = solve(model)
        d = build_budget(model, sol, model.m).to_dict()
        assert d["has_growth"] is True
        # The leaf 'e' child has no growth of its own.
        e_child = next(c for c in d["children"] if c["label"] == "e")
        assert e_child["has_growth"] is False


def _walk_all_nodes(nodes):
    "Yield every BudgetNode in a tree (depth-first)."
    for n in nodes:
        yield n
        yield from _walk_all_nodes(n.children)


# ---------------------------------------------------------------------------
# Tests: bare parent (no growth) with growth child
# ---------------------------------------------------------------------------


class TestBareParentWithGrowthChild:
    """Budget correctly propagates growth through parents that declare none."""

    def test_budget_has_growth_true(self):
        # Budget.has_growth must be True even though the top var declares no growth
        model = BareParentGrowthChild()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert b.has_growth is True

    def test_cbe_and_ga_totals(self):
        # ga_total should equal the leaf's 10 kg growth; cbe = 80; total = 90
        model = BareParentGrowthChild()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert b.total == pytest.approx(90.0, rel=1e-4)
        assert b.cbe_total == pytest.approx(80.0, rel=1e-4)
        assert b.ga_total == pytest.approx(10.0, rel=1e-4)

    def test_growth_child_node_has_growth_true(self):
        model = BareParentGrowthChild()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        spar_node = next(n for n in b.children if n.vk and "Spar" in n.vk.lineagestr())
        assert spar_node.has_growth is True
        assert spar_node.ga_value == pytest.approx(10.0, rel=1e-4)

    def test_plain_child_node_has_growth_false(self):
        model = BareParentGrowthChild()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        skin_node = next(n for n in b.children if n.vk and "Skin" in n.vk.lineagestr())
        assert skin_node.has_growth is False

    def test_growth_columns_rendered_in_text(self):
        model = BareParentGrowthChild()
        sol, _ = solve(model)
        out = build_budget(model, sol, model.m).text()
        assert "Nominal" in out
        assert "Growth" in out

    def test_invariant_at_every_node(self):
        model = BareParentGrowthChild()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        for node in _walk_all_nodes(b.children):
            assert node.cbe_value + node.ga_value == pytest.approx(node.value, rel=1e-4)

    def test_three_level_bare_grandparent_growth_propagates(self):
        # Two levels of bare parents above leaf; growth must bubble all the way up.
        # aircraft.m (no growth) >= wing.m (no growth) + skin2.m (no growth)
        # wing.m (no growth) >= spar.m (growth=0.20) + skin.m (no growth)
        # spar: e=50 → m=60 (10 growth); skin: 30; wing.m=90; skin2=30; aircraft.m=120
        # cbe: spar_cbe=50, skin_cbe=30, wing_cbe=80, skin2_cbe=30, total_cbe=110; ga=10
        model = BareGrandparentGrowthGrandchild()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert b.has_growth is True
        assert b.total == pytest.approx(120.0, rel=1e-4)
        assert b.cbe_total == pytest.approx(110.0, rel=1e-4)
        assert b.ga_total == pytest.approx(10.0, rel=1e-4)

    def test_three_level_all_nodes_invariant(self):
        model = BareGrandparentGrowthGrandchild()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        for node in _walk_all_nodes(b.children):
            assert node.cbe_value + node.ga_value == pytest.approx(node.value, rel=1e-4)


# ---------------------------------------------------------------------------
# Tests: unit-mismatch coefficient bug
# ---------------------------------------------------------------------------


class MixedUnitMass(Model):
    """Budget constraint where variables have compatible but different mass units.

    m (kg) >= m_pay (kg) + m_struct (g) — physically correct but GP coefficient
    for m_struct will be 0.001 (g/kg), NOT 1.0.  The budget must show the
    physical value (m_struct converted to kg), not 0.001 * m_struct_in_g.
    """

    def setup(self):
        self.m = Variable("m", "kg", "total mass")
        self.m_struct = Variable("m_struct", "g", "structural mass (in grams)")
        m_pay = Variable("m_pay", "kg", "payload", value=100)
        f = Variable("f", "-", "structural fraction", value=0.03)
        self.cost = self.m
        return [
            self.m >= m_pay + self.m_struct,
            self.m_struct >= f * self.m,
        ]


class TestBudgetUnitMismatchCoeff:
    """GP hmap coefficient encodes unit conversion; budget must use physical value."""

    def test_value_is_physical(self):
        model = MixedUnitMass()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        struct_node = next(
            n for n in b.children if n.vk is not None and "m_struct" in n.label
        )
        # m_struct is declared in grams; value should be in g, not the hmap coefficient
        assert struct_node.units == "g"
        expected_g = float(sol[model.m_struct].to("g").magnitude)
        assert abs(struct_node.value - expected_g) / expected_g < 1e-4

    def test_label_has_no_spurious_coeff(self):
        model = MixedUnitMass()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        struct_node = next(
            n for n in b.children if n.vk is not None and "m_struct" in n.label
        )
        # label should not start with a numeric coefficient like "0.001⋅m_struct"
        assert not struct_node.label[0].isdigit()

    def test_no_growth_when_none_declared(self):
        """A row in grams under a total in kg must not read as growth (#396)."""
        model = MixedUnitMass()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert b.cbe_total == pytest.approx(b.total, rel=1e-6)
        assert b.ga_total == pytest.approx(0.0, abs=1e-6 * b.total)
        assert "Growth" not in b.text()

    def test_growth_in_other_units_rolls_up(self):
        """Growth on a row in grams reaches a total in kg at its physical size."""

        class Part(Model):
            "A part massed in grams, with a 20% growth allowance."

            def setup(self):
                self.m = Variable("m", "g", "part mass", growth=0.20)
                return [self.m >= Variable("e", "g", "estimate", value=5000)]

        class Assembly(Model):
            "A kg total over a kg payload and a gram part."

            def setup(self):
                self.part = Part()
                self.m = Variable("m", "kg", "total mass")
                self.cost = self.m
                payload = Variable("m_pay", "kg", "payload", value=10)
                return [self.part, self.m >= payload + self.part.m]

        model = Assembly()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        # part: 5 kg nominal + 1 kg growth; total 16 kg
        assert b.total == pytest.approx(16.0, rel=1e-4)
        assert b.cbe_total == pytest.approx(15.0, rel=1e-4)
        assert b.ga_total == pytest.approx(1.0, rel=1e-4)
        part = next(n for n in b.children if n.vk == model.part.m.key)
        assert part.units == "g"
        assert part.cbe_value == pytest.approx(5000.0, rel=1e-4)
        assert part.ga_value == pytest.approx(1000.0, rel=1e-4)


# ---------------------------------------------------------------------------
# Tests: mixed units (issue #161)
# ---------------------------------------------------------------------------


class Cylinder(Model):
    """Cylinder model with variables spanning different unit dimensions."""

    def setup(self):
        self.m = Variable("m", "kg", "mass")
        vol = Variable("V", "m^3", "volume")
        rho = Variable("rho", "kg/m^3", "density", value=7800)
        length = Variable("L", "m", "length", value=1)
        area = Variable("A", "m^2", "cross-sectional area")
        self.cost = self.m
        return [
            self.m >= rho * vol,
            vol >= length * area,
            area >= 0.01 * units("m^2"),
        ]


class TestBuildBudgetMixedUnits:
    """Tests for budget() when sub-variables have different units than top variable."""

    def test_no_crash(self):
        # Should not raise pint.DimensionalityError (issue #161)
        model = Cylinder()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert isinstance(b, Budget)

    def test_total_correct(self):
        model = Cylinder()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        # rho=7800 kg/m^3, L=1 m, A=0.01 m^2 → m = 78 kg
        assert abs(b.total - 78.0) < 1e-4

    def test_children_have_finite_values(self):
        model = Cylinder()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert all(c.value == c.value for c in b.children)  # no NaN

    def test_model_budget_method(self):
        model = Cylinder()
        sol = model.solve(verbosity=0)
        b = model.budget(sol, model.m)
        assert isinstance(b, Budget)

    def test_no_cross_unit_recursion(self):
        # m >= rho*V is a single-monomial RHS; V also has different units
        # so no recursion is possible. Result: budget renders with no children.
        model = Cylinder()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert not b.children


# ---------------------------------------------------------------------------
# Tests: mixed-unit coefficient (issue #162)
# ---------------------------------------------------------------------------


class MixedUnitCoeffModel(Model):
    """Constraint has terms in different units; hmap carries conversion factor."""

    def setup(self):
        self.m = Variable("m", "kg", "total mass")
        m_a = Variable("m_a", "lbs", "component A (1 lb ≈ 0.4536 kg)", value=1)
        m_b = Variable("m_b", "kg", "component B (1 kg)", value=1)
        self.cost = self.m
        return [self.m >= m_a + m_b]


class TestMixedUnitCoeff:
    """Values must be correct when unit conversion is baked into hmap coefficient."""

    def test_total_in_kg(self):
        # Top total is in the parent's level units (kg) regardless of how
        # children are rendered.
        model = MixedUnitCoeffModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        # 1 lb (≈ 0.4536 kg) + 1 kg ≈ 1.4536 kg total
        assert b.total == pytest.approx(1.45359237, rel=1e-4)

    def test_component_values_in_native_units(self):
        # Each child renders in its declared units: m_a in lbs, m_b in kg.
        model = MixedUnitCoeffModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        m_a_node = next(n for n in b.children if "m_a" in n.label)
        assert m_a_node.units == "lbs"
        assert m_a_node.value == pytest.approx(1.0, rel=1e-4)
        m_b_node = next(n for n in b.children if "m_b" in n.label)
        assert m_b_node.units == "kg"
        assert m_b_node.value == pytest.approx(1.0, rel=1e-4)

    def test_labels_show_physical_coeff(self):
        """Pure unit-conversion terms should NOT show a numeric coefficient."""
        model = MixedUnitCoeffModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        # m_a and m_b each appear with coefficient 1 in the original expression —
        # neither label should start with a digit (no spurious "0.4536⋅m_a")
        for node in b.children:
            assert not node.label[0].isdigit(), (
                f"spurious coeff in label: {node.label!r}"
            )


# ---------------------------------------------------------------------------
# Tests: physical coefficient preserved in label (issue #163)
# ---------------------------------------------------------------------------


class PhysCoeffModel(Model):
    """Budget where one term has a genuine physical scale factor (0.25)."""

    def setup(self):
        self.m = Variable("m", "kg", "total mass")
        m_a = Variable("m_a", "kg", "component A", value=4)
        m_b = Variable("m_b", "kg", "component B", value=1)
        self.cost = self.m
        # 0.25 is a real physical factor, not a unit artifact
        return [self.m >= 0.25 * m_a + m_b]


class TestPhysCoeff:
    """Physical coefficients (not unit conversions) must appear in the label."""

    def test_coeff_shown_in_label(self):
        model = PhysCoeffModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        # 0.25*m_a contributes 0.25*4 = 1 kg; label should mention 0.25
        m_a_node = next(n for n in b.children if "m_a" in n.label)
        assert "0.25" in m_a_node.label

    def test_value_correct(self):
        model = PhysCoeffModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        m_a_node = next(n for n in b.children if "m_a" in n.label)
        assert m_a_node.value == pytest.approx(1.0, rel=1e-4)  # 0.25 * 4 kg

    def test_children_sum_to_total(self):
        model = PhysCoeffModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        child_sum = sum(n.value for n in b.children)
        assert abs(child_sum - b.total) / b.total < 1e-4


# ---------------------------------------------------------------------------
# Tests: per-row units column
# ---------------------------------------------------------------------------


class TestBudgetNodeUnits:
    """Each BudgetNode carries its own units; mixed-unit budgets show per-row units."""

    def test_uniform_units_all_kg(self):
        """Aircraft budget: all nodes in kg, units column shows kg everywhere."""
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        wing_node = b.children[0]
        assert wing_node.units == "kg"
        for child in wing_node.children:
            assert child.units == "kg"

    def test_mixed_unit_node_shows_native_units(self):
        """m_struct (declared in g) should have units='g' and value in grams."""
        model = MixedUnitMass()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        struct_node = next(
            n for n in b.children if n.vk is not None and "m_struct" in n.label
        )
        assert struct_node.units == "g"
        # Value in grams should be ~1000x the kg value
        kg_val = float(sol[model.m_struct].to("kg").magnitude)
        assert struct_node.value == pytest.approx(kg_val * 1000, rel=1e-3)

    def test_fraction_consistent_across_units(self):
        """Fractions sum to 1 regardless of per-row units."""
        model = MixedUnitMass()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        frac_sum = sum(n.fraction for n in b.children)
        assert abs(frac_sum - 1.0) < 1e-4

    def test_text_units_column(self):
        """text() output contains a units column with per-row units."""
        model = MixedUnitMass()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        text = b.text()
        assert "[g]" in text
        assert "[kg]" in text

    def test_markdown_units_column(self):
        """markdown() contains a Units column header and per-row units."""
        model = MixedUnitMass()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        md = b.markdown()
        assert "| Units |" in md
        assert "[g]" in md

    def test_to_dict_includes_units(self):
        """to_dict() includes a 'units' key on each child node."""
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        child_dict = b.to_dict()["children"][0]
        assert "units" in child_dict
        assert child_dict["units"] == "kg"

    @pytest.mark.parametrize("model_cls", [Aircraft, SlackModel])
    def test_to_dict_refs_join_ir(self, model_cls):
        """Rows backed by a variable carry its ref, which keys the model IR;
        rows that are not a variable, like [slack], carry none."""
        model = model_cls()
        sol, _ = solve(model)
        top = model.m if model_cls is Aircraft else model.m_total
        b = build_budget(model, sol, top)
        d = b.to_dict()
        assert d["ref"] == top.key.ref
        ir_vars = model.to_ir()["variables"]
        unreffed = []

        def walk(rows):
            for row, node in rows:
                if node.vk is None:
                    assert "ref" not in row
                    unreffed.append(row["label"])
                else:
                    assert row["ref"] == node.vk.ref
                    assert row["ref"] in ir_vars
                walk(zip(row["children"], node.children))

        walk(zip(d["children"], b.children))
        if model_cls is SlackModel:
            assert "[slack]" in unreffed

    def test_slack_node_units(self):
        """Slack node units match the budget level units."""
        model = SlackModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m_total)
        slack_node = next(n for n in b.children if n.label == "[slack]")
        assert slack_node.units == "kg"


# ---------------------------------------------------------------------------
# Tests: depth parameter
# ---------------------------------------------------------------------------


class TestBudgetDepth:
    """Tests for build_budget() depth parameter."""

    def test_depth_zero_no_children(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m, depth=0)
        assert not b.children

    def test_depth_one_no_grandchildren(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m, depth=1)
        assert len(b.children) == 1
        wing_node = b.children[0]
        assert not wing_node.children

    def test_depth_two_has_grandchildren(self):
        model = Aircraft()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m, depth=2)
        assert len(b.children) == 1
        wing_node = b.children[0]
        assert len(wing_node.children) == 2
        for grandchild in wing_node.children:
            assert not grandchild.children

    def test_depth_inf_same_as_default(self):
        model = Aircraft()
        sol, _ = solve(model)
        b_default = build_budget(model, sol, model.m)
        b_inf = build_budget(model, sol, model.m, depth=math.inf)
        assert len(b_default.children) == len(b_inf.children)
        assert len(b_default.children[0].children) == len(b_inf.children[0].children)

    def test_compound_leaf_dropped_at_depth_boundary(self):
        # Compound monomial expressions (rho*A*L) must be suppressed even
        # when they happen to land at the depth boundary the user picked.
        class Inner(Model):
            """Mass equals a 3-variable compound monomial expression."""

            m: Variable

            def setup(self):
                rho = Variable("rho", "kg/m^3", value=7800)
                length = Variable("L", "m", value=0.1)
                area = Variable("A", "m^2", value=1e-4)
                self.m = Variable("m", "kg")
                self.cost = self.m
                return [self.m >= rho * length * area]

        class Outer(Model):
            """Wraps Inner with a single-monomial relay constraint."""

            inner: Inner
            m: Variable

            def setup(self):
                self.inner = Inner()
                self.m = Variable("m", "kg")
                self.cost = self.m
                return [self.m >= self.inner.m, self.inner]

        model = Outer()
        sol = model.solve(verbosity=0)
        # depth=2 traverses Outer -> Inner -> rho*L*A; the compound
        # grandchild row should be dropped, leaving Inner.m as a leaf.
        b = build_budget(model, sol, model.m, depth=2)
        inner_node = b.children[0]
        assert "Inner.m" in inner_node.label
        assert inner_node.children == []

    def test_model_budget_depth_kwarg(self):
        """Model.budget() accepts and respects depth=."""
        model = Aircraft()
        sol, _ = solve(model)
        b = model.budget(sol, model.m, depth=1)
        assert len(b.children) == 1
        assert not b.children[0].children

    def test_depth_does_not_hide_growth_totals(self):
        # Growth lives at the leaf level (GrowthSpar.e); the top budget variable
        # has no growth itself.  Requesting depth=1 stops expansion at the spar
        # row, but the cbe/ga totals and has_growth must still reflect the full tree.
        model = BareParentGrowthChild()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m, depth=1)
        assert b.has_growth is True
        assert b.ga_total == pytest.approx(10.0, rel=1e-4)
        spar_node = next(n for n in b.children if n.vk and "Spar" in n.vk.lineagestr())
        assert spar_node.has_growth is True
        assert spar_node.ga_value == pytest.approx(10.0, rel=1e-4)
        assert not spar_node.children  # depth=1: display is trimmed


# ---------------------------------------------------------------------------
# Tests: dimensionless top-level budget variable (Bug 1)
# ---------------------------------------------------------------------------


class DimensionlessBudgetModel(Model):
    """Budget where the top-level variable is dimensionless."""

    def setup(self):
        self.f = Variable("f", "-", "total fraction")
        f_a = Variable("f_a", "-", "fraction a")
        f_b = Variable("f_b", "-", "fraction b")
        self.cost = self.f
        return [
            self.f >= f_a + f_b,
            f_a >= Variable("f_a_min", "-", value=0.3),
            f_b >= Variable("f_b_min", "-", value=0.4),
        ]


class TestDimensionlessBudget:
    """build_budget() must not crash when the top-level variable has no units."""

    def test_no_crash(self):
        model = DimensionlessBudgetModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.f)
        assert isinstance(b, Budget)

    def test_units_is_dimensionless(self):
        model = DimensionlessBudgetModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.f)
        assert b.units == "dimensionless"

    def test_total_correct(self):
        model = DimensionlessBudgetModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.f)
        assert abs(b.total - 0.7) < 1e-4  # f_a_min=0.3, f_b_min=0.4 → f=0.7


# ---------------------------------------------------------------------------
# Tests: scaled term does not recurse (Bug 2)
# ---------------------------------------------------------------------------


class ScaledTermModel(Model):
    """Budget constraint has a term f_scale * m_sub where f_scale is a constant.

    m_sub has its own budget constraint. The f_scale * m_sub node must NOT
    have children — recursing into m_sub's budget would produce sub-totals
    that don't match the scaled node value.
    """

    def setup(self):
        f_scale = Variable("f_scale", "-", "scaling factor", value=0.5)
        self.m_sub = Variable("m_sub", "kg", "sub mass")
        m_sub_min = Variable("m_sub_min", "kg", value=10)
        self.m = Variable("m", "kg", "total mass")
        self.cost = self.m
        return [
            self.m >= f_scale * self.m_sub,
            self.m_sub >= m_sub_min,
        ]


class TestScaledTermNoRecursion:
    """Scaled-term leaves (f * m_sub) collapse — single-monomial RHS suppressed"""

    def test_scaled_term_leaf_has_no_children(self):
        # m >= 0.5 * m_sub is a single monomial with a scaled simple term;
        # the row is redundant with the parent total, so no child is rendered.
        model = ScaledTermModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert not b.children

    def test_scaled_term_total_correct(self):
        """Top total reflects 0.5 * 10 = 5 kg, even with no child row."""
        model = ScaledTermModel()
        sol, _ = solve(model)
        b = build_budget(model, sol, model.m)
        assert b.total == pytest.approx(5.0, rel=1e-4)


_r, _A, _a = Variable("r", value=2), Variable("A", value=3), Variable("a", value=2)
_x = VectorVariable(2, "x", value=[1, 2])


@pytest.mark.parametrize(
    "rest, rows",
    [
        # the same variables to different powers are different terms
        (_r * _A + _r * _A**2, {"A⋅r": 6, "A²⋅r": 18}),
        # like terms are one term
        (_a + 2 * _a, {"3⋅a": 6}),
        (1, {"1": 1}),
        (_x.sum(), {"x[0]": 1, "x[1]": 2}),
        ((2 * _x).sum(), {"2⋅x[0]": 2, "2⋅x[1]": 4}),
        (_x.prod(), {"x[0]⋅x[1]": 2}),
    ],
)
def test_each_term_is_one_row_labelled_from_its_math(rest, rows):
    w, m = Variable("W"), Variable("m")
    model = Model(w, [w >= m + rest, m >= 1])
    sol = model.solve(verbosity=0)
    got = {c.label: c.value for c in build_budget(model, sol, w).children}
    assert got == pytest.approx({"m": 1, **rows}, rel=1e-4)


def test_a_constant_with_units_is_a_row():
    w, m = Variable("W", "kg"), Variable("m", "kg")
    model = Model(w, [w >= m + 5 * units("kg"), m >= 1 * units("kg")])
    sol = model.solve(verbosity=0)
    got = {c.label: c.value for c in build_budget(model, sol, w).children}
    assert got == pytest.approx({"m": 1, "5": 5}, rel=1e-4)


# ---------------------------------------------------------------------------
# Tests: multiple budget constraints (issue #185)
# ---------------------------------------------------------------------------


class TightAndSlackBoundsOnSub(Model):
    """Sub-variable has one tight bound (rollup) and one slack bound (floor).

    The slack bound has near-zero sensitivity at the optimum and should be
    filtered out — leaving the rollup as the unique budget constraint.
    """

    spar: Spar
    skin: Skin
    m: Variable

    def setup(self):
        self.spar = Spar()
        self.skin = Skin()
        self.m = Variable("m", "kg", "wing mass")
        self.cost = self.m
        slack_floor = Variable("m_floor", "kg", "non-binding floor", value=1)
        return [
            self.m >= self.spar.m + self.skin.m,  # tight rollup, m = 15
            self.m >= slack_floor,  # slack at optimum, sens ≈ 0
            self.spar,
            self.skin,
        ]


class TwoTightBoundsOnSub(Model):
    """Sub-variable with two distinct lower bounds, both equal at the optimum.

    Real-world cases (e.g. propellant mass with a physics rollup AND a tank
    minimum-fill bound) can produce non-trivial dual splits across both
    constraints. Conic solvers usually collapse the dual onto one when the
    constraints are exact duplicates, so the tests below patch the sens
    dict to simulate the genuinely-ambiguous case.
    """

    m: Variable

    def setup(self):
        a = Variable("a", "kg", value=5)
        b = Variable("b", "kg", value=5)
        c = Variable("c", "kg", value=10)
        self.m = Variable("m", "kg", "ambiguous mass")
        self.cost = self.m
        return [
            self.m >= a + b,
            self.m >= c,
        ]


def _force_both_tight(model, sol, m_var):
    """Patch the solution so both budget constraints on m have sens > threshold."""
    matches = find_budget_constraints(m_var.key, constraint_senss(model, sol))
    assert len(matches) == 2, "fixture must have exactly two matches"
    keys = constraint_keys(model)
    for c, _, _ in matches:
        sol.sens.constraints_by_key[keys[c]] = 0.5


class TestMultipleBudgetConstraints:
    """Tests for ambiguity handling and near-zero sensitivity filtering."""

    def test_no_warning_for_tight_plus_slack_at_top_level(self):
        # Slack-bound noise must not raise a warning at the top level.
        model = TightAndSlackBoundsOnSub()
        sol, _ = solve(model)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            build_budget(model, sol, model.m)

    def test_no_warning_for_tight_plus_slack_at_sub_budget(self):
        # Same model exercised through a parent so it lands in _attach_sub_budget.
        class Outer(Model):
            inner: TightAndSlackBoundsOnSub
            m: Variable

            def setup(self):
                self.inner = TightAndSlackBoundsOnSub()
                self.m = Variable("m", "kg")
                self.cost = self.m
                return [self.m >= self.inner.m, self.inner]

        model = Outer()
        sol, _ = solve(model)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            build_budget(model, sol, model.m)

    def test_sub_budget_ambiguity_silent_leaf(self):
        # Sub-variable with two genuinely tight bounds: leaf with no children.
        class Outer(Model):
            sub: TwoTightBoundsOnSub
            m: Variable

            def setup(self):
                self.sub = TwoTightBoundsOnSub()
                self.m = Variable("m", "kg")
                self.cost = self.m
                return [self.m >= self.sub.m, self.sub]

        model = Outer()
        sol, _ = solve(model)
        _force_both_tight(model, sol, model.sub.m)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            b = build_budget(model, sol, model.m)
        assert len(b.children) == 1
        assert not b.children[0].children

    def test_top_level_ambiguity_raises(self):
        # User explicitly asked for a budget on the ambiguous variable.
        model = TwoTightBoundsOnSub()
        sol, _ = solve(model)
        _force_both_tight(model, sol, model.m)
        with pytest.raises(ValueError, match="multiple"):
            build_budget(model, sol, model.m)
