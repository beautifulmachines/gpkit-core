"""Tests for Model graph: _children, submodels, walk(), and get_var()."""

from functools import partial

import pytest

from gpkit import Model, SignomialEquality, SignomialsEnabled, Var, Variable
from gpkit.constraints.bounded import Bounded
from gpkit.constraints.loose import Loose
from gpkit.constraints.set import (
    build_model_tree,
    solver_constraints,
    walk_owned,
    written_keyed_constraints,
)
from gpkit.constraints.tight import Tight
from gpkit.exceptions import AmbiguousVariable, VariableNotFound
from gpkit.model_view import model_view
from gpkit.tests.conftest import load_example

_uav = partial(load_example, "uav")
_pipeline = partial(load_example, "pipeline")


class TestModelGraph:
    """Tests for Model._children explicit graph (GRAPH-01)."""

    def test_flat_model_has_empty_children(self):
        x = Variable("x")
        m = Model(x, [x >= 1])
        assert not m.submodels

    def test_single_child_in_children(self):
        class _MGWing(Model):
            def setup(self):
                S = Variable("S")
                self.cost = S
                return [S >= 10]

        class _MGAircraft(Model):
            wing: "_MGWing"

            def setup(self):
                W = Variable("W")
                self.wing = _MGWing()
                self.cost = W
                return [W >= self.wing.cost * 1.2, self.wing]

        a = _MGAircraft()
        assert len(a.submodels) == 1
        assert a.submodels[0] is a.wing
        # Confirm get_var() resolves through the child attr mapping
        assert a.get_var("wing.S").key.name == "S"

    def test_two_children_order_preserved(self):
        class _MGSubA(Model):
            def setup(self):
                x = Variable("x")
                self.cost = x
                return [x >= 1]

        class _MGSubB(Model):
            def setup(self):
                y = Variable("y")
                self.cost = y
                return [y >= 2]

        class _MGTop(Model):
            a: "_MGSubA"
            b: "_MGSubB"

            def setup(self):
                W = Variable("W")
                self.a = _MGSubA()
                self.b = _MGSubB()
                self.cost = W
                return [W >= self.a.cost + self.b.cost, self.a, self.b]

        t = _MGTop()
        assert len(t.submodels) == 2
        assert t.submodels[0] is t.a
        assert t.submodels[1] is t.b

    def test_dict_return_children_detected(self):
        """Children inside a dict constraint return are found by _scan_for_children."""

        class _MGInner(Model):
            def setup(self):
                x = Variable("x")
                self.cost = x
                return [x >= 1]

        class _MGOuter(Model):
            inner: "_MGInner"

            def setup(self):
                W = Variable("W")
                self.inner = _MGInner()
                self.cost = W
                return {"constraints": [self.inner, W >= self.inner.cost * 1.1]}

        m = _MGOuter()
        assert m.submodels == [m.inner]

    def test_two_identical_empty_children_both_registered(self):
        """Two distinct instances of an empty model must both appear in _children.

        Regression: _scan_for_children used list `in` (which calls __eq__) rather
        than identity checks, so two empty models ([] == []) collapsed to one.
        """

        class _EmptyChild(Model):
            pass

        class _Parent(Model):
            def setup(self):
                c1 = _EmptyChild()
                c2 = _EmptyChild()
                self.cost = Variable("W")
                return [self.cost >= 1, c1, c2]

        p = _Parent()
        assert len(p.submodels) == 2
        assert p.submodels[0] is not p.submodels[1]

    def test_children_of_same_class_are_distinguishable(self):
        """Two children of the same class are distinguished by attr name."""

        class _MGSub(Model):
            def setup(self):
                x = Variable("x")
                self.cost = x
                return [x >= 1]

        class _MGMultiTop(Model):
            sub1: "_MGSub"
            sub2: "_MGSub"

            def setup(self):
                W = Variable("W")
                self.sub1 = _MGSub()
                self.sub2 = _MGSub()
                self.cost = W
                return [W >= self.sub1.cost + self.sub2.cost, self.sub1, self.sub2]

        t = _MGMultiTop()
        x1 = t.get_var("sub1.x")
        x2 = t.get_var("sub2.x")
        assert x1.key != x2.key  # different VarKeys despite same class


class TestSubmodels:
    """Tests for model.submodels and model.walk() (GRAPH-03)."""

    def test_submodels_returns_list(self):
        class _SMWing(Model):
            def setup(self):
                S = Variable("S")
                self.cost = S
                return [S >= 10]

        class _SMAircraft(Model):
            wing: "_SMWing"

            def setup(self):
                W = Variable("W")
                self.wing = _SMWing()
                self.cost = W
                return [W >= self.wing.cost * 1.2, self.wing]

        a = _SMAircraft()
        assert a.submodels == [a.wing]

    def test_submodels_returns_direct_children_only(self):
        """submodels does not include grandchildren."""

        class _SMSpar(Model):
            def setup(self):
                t = Variable("t")
                self.cost = t
                return [t >= 0.01]

        class _SMWingWithSpar(Model):
            spar: "_SMSpar"

            def setup(self):
                S = Variable("S")
                self.spar = _SMSpar()
                self.cost = S
                return [S >= 10, self.spar]

        class _SMAircraftNested(Model):
            wing: "_SMWingWithSpar"

            def setup(self):
                W = Variable("W")
                self.wing = _SMWingWithSpar()
                self.cost = W
                return [W >= 1.2 * self.wing.cost, self.wing]

        a = _SMAircraftNested()
        assert len(a.submodels) == 1  # only wing, not spar
        assert a.submodels[0] is a.wing

    def test_walk_yields_the_whole_subtree_depth_first(self):
        class _WalkSpar(Model):
            def setup(self):
                t = Variable("t")
                self.cost = t
                return [t >= 0.01]

        class _WalkWing(Model):
            spar: "_WalkSpar"

            def setup(self):
                S = Variable("S")
                self.spar = _WalkSpar()
                self.cost = S
                return [S >= 10, self.spar]

        class _WalkAircraft(Model):
            wing: "_WalkWing"

            def setup(self):
                W = Variable("W")
                self.wing = _WalkWing()
                self.cost = W
                return [W >= 1.2 * self.wing.cost, self.wing]

        a = _WalkAircraft()
        walked = list(a.walk())
        assert walked[0] is a
        assert walked[1] is a.wing
        assert walked[2] is a.wing.spar
        assert len(walked) == 3

    def test_budget_rollup_pattern(self):
        """sum(child.W for child in model.submodels) works without helper."""

        class _BudgetComp(Model):
            def setup(self, w_min):
                self.W = Variable("W")
                self.cost = self.W
                return [self.W >= w_min]

        class _BudgetSystem(Model):
            comp1: "_BudgetComp"
            comp2: "_BudgetComp"

            def setup(self):
                W_total = Variable("W_total")
                self.comp1 = _BudgetComp(1.0)
                self.comp2 = _BudgetComp(2.0)
                self.cost = W_total
                return [
                    W_total >= self.comp1.W + self.comp2.W,
                    self.comp1,
                    self.comp2,
                ]

        s = _BudgetSystem()
        # Verify submodels gives direct children
        assert len(s.submodels) == 2
        # Budget rollup via submodels outside setup() - core GRAPH-03 pattern
        W_rollup = sum(child.W for child in s.submodels)
        assert W_rollup is not None
        sol = s.solve(verbosity=0)
        assert sol.cost == pytest.approx(3.0, rel=1e-3)


class _Part(Model):
    m = Var("-", "mass")

    def setup(self):
        return [self.m >= 1]


class _User(Model):
    "Uses a part's variables without including the part."

    def setup(self, part):
        m = Variable("m")
        return [m >= part.m]


class _Includer(Model):
    "Includes a part it was handed."

    def setup(self, part):
        return [part]


class TestPartsAreIncludedByTheirCreator:
    """A model includes only the models it creates; others use their variables."""

    def test_returning_a_siblings_part_raises(self):
        class _Leg(Model):
            def setup(self):
                self.part = _Part()
                return [self.part, _Includer(self.part)]

        with pytest.raises(ValueError, match="_Includer includes _Part"):
            _Leg()

    def test_returning_a_part_built_outside_raises(self):
        with pytest.raises(ValueError, match="_Includer includes _Part"):
            _Includer(_Part())

    def test_using_a_part_built_outside_is_fine(self):
        part = _Part()
        m = Model(part.m, [part, _User(part)])
        assert m.submodels == [part, m.submodels[1]]

    def test_bare_model_is_transparent(self):
        class _Holder(Model):
            def setup(self):
                self.part = _Part()
                return [Model(None, [self.part])]

        holder = _Holder()
        assert holder.part in list(holder.walk())

    def test_uav_tree_matches_lineage(self):
        def check(node, parent):
            if parent:
                assert node["instance_id"].rsplit(".", 1)[0] == parent
            for child in node["children"]:
                check(child, node["instance_id"])

        check(_uav().to_ir()["model_tree"], None)


class TestGetVar:
    """Tests for Model.get_var() dotted-path resolver (GRAPH-02)."""

    @pytest.fixture
    def aircraft(self):
        """Simple two-level aircraft model for get_var() tests."""

        class _GVWing(Model):
            def setup(self):
                S = Variable("S")
                self.cost = S
                return [S >= 10]

        class _GVAircraft(Model):
            wing: "_GVWing"

            def setup(self):
                W = Variable("W")
                self.wing = _GVWing()
                self.cost = W
                return [W >= self.wing.cost * 1.2, self.wing]

        return _GVAircraft()

    def test_get_var_one_level(self, aircraft):
        """model.get_var('wing.S') returns the Wing's S Variable."""
        S = aircraft.get_var("wing.S")
        assert S.key.name == "S"

    def test_get_var_own_variable(self, aircraft):
        """model.get_var('W') returns Aircraft's own W."""
        W = aircraft.get_var("W")
        assert W.key.name == "W"

    def test_get_var_not_found_leaf(self, aircraft):
        """Raises VariableNotFound for missing variable name."""
        with pytest.raises(VariableNotFound, match="nonexistent"):
            aircraft.get_var("nonexistent")

    def test_get_var_not_found_child(self, aircraft):
        """Raises VariableNotFound for missing child attribute."""
        with pytest.raises(VariableNotFound, match="fuselage"):
            aircraft.get_var("fuselage.W")

    def test_get_var_ambiguous(self):
        """AmbiguousVariable is importable and is a LookupError subclass."""
        assert issubclass(AmbiguousVariable, LookupError)

    def test_get_var_two_levels(self):
        """model.get_var('wing.spar.t') traverses two levels."""

        class _GVSpar(Model):
            def setup(self):
                t = Variable("t")
                self.cost = t
                return [t >= 0.01]

        class _GVWingWithSpar(Model):
            spar: "_GVSpar"

            def setup(self):
                S = Variable("S")
                self.spar = _GVSpar()
                self.cost = S
                return [S >= 10, self.spar]

        class _GVAircraftDeep(Model):
            wing: "_GVWingWithSpar"

            def setup(self):
                W = Variable("W")
                self.wing = _GVWingWithSpar()
                self.cost = W
                return [W >= 1.2 * self.wing.cost, self.wing]

        a = _GVAircraftDeep()
        t = a.get_var("wing.spar.t")
        assert t.key.name == "t"

    def test_get_var_works_before_solve(self, aircraft):
        """get_var() works on an unsolved model."""
        S = aircraft.get_var("wing.S")
        assert S is not None  # no solve needed

    def test_get_var_two_children_same_class(self):
        """get_var distinguishes sub1 vs sub2 of same class."""

        class _GVSub(Model):
            def setup(self):
                x = Variable("x")
                self.cost = x
                return [x >= 1]

        class _GVTop(Model):
            sub1: "_GVSub"
            sub2: "_GVSub"

            def setup(self):
                W = Variable("W")
                self.sub1 = _GVSub()
                self.sub2 = _GVSub()
                self.cost = W
                return [W >= self.sub1.cost + self.sub2.cost, self.sub1, self.sub2]

        t = _GVTop()
        x1 = t.get_var("sub1.x")
        x2 = t.get_var("sub2.x")
        assert x1.key != x2.key  # different VarKeys from different lineage contexts


class _WrappedSub(Model):
    "A submodel whose constraints sit inside wrappers."

    def setup(self):
        a, b = Variable("a"), Variable("b")
        return [Tight([a >= b]), Bounded([b >= 0.1]), a <= 100]


class _WrappedTop(Model):
    "Wrappers and a submodel at the same level, to mix both walk branches."

    sub: "_WrappedSub"

    def setup(self):
        x, y = Variable("x"), Variable("y")
        z = Variable("z", value=2)
        self.sub = _WrappedSub()
        self.cost = x
        with SignomialsEnabled():
            return [
                self.sub,
                Loose([y >= 0.5]),
                SignomialEquality(x + y, z),
                y <= 4,
            ]


def _shown(model):
    "The written constraints model's own report section shows."
    return [c for cg in model_view(model).constraint_groups for c in cg.constraints]


class TestConstraintWalk:
    """One walk answers what the model tree, the IR and the report each ask."""

    def test_wrapped_constraints_reach_the_report(self):
        """Every constraint in the model is a constraint in its report.

        Tight, Loose, Bounded and SignomialEquality are containers, but the
        constraints inside them belong to the model that holds them -- they go
        to the solver and carry sensitivities like any other.
        """
        x, y = Variable("x"), Variable("y")
        z = Variable("z", value=2)
        with SignomialsEnabled():
            m = Model(
                x,
                [
                    Tight([x >= y]),
                    Loose([y >= 0.5]),
                    SignomialEquality(x + y, z),
                    y <= 4,
                ],
            )
        shown = _shown(m)
        assert len(shown) == len(list(m.flat()))
        assert all(any(c is s for s in shown) for c in m.flat())

    @pytest.mark.parametrize("build", [_uav, _WrappedTop, _pipeline])
    def test_report_and_model_tree_name_the_same_constraints(self, build):
        """A node's report constraints are the ones its model_tree node lists.

        Both come from one walk, so node by node they must name the same
        constraints, by the same refs, in the same written order. A vector
        constraint with no written form is reported as its elements, so the
        report's rows are compared by the constraint each belongs to.
        """
        m = build()
        tree = build_model_tree(m)

        def check(node, model):
            groups = model_view(model).constraint_groups
            rows = [k.veckey or k for cg in groups for k in cg.keys]
            assert [k.ref for k in dict.fromkeys(rows)] == node["constraints"]
            for child_node, child in zip(node["children"], model.submodels):
                check(child_node, child)

        check(tree, m)

    @pytest.mark.parametrize("build", [_uav, _WrappedTop, _pipeline])
    def test_every_constraint_is_owned_exactly_once(self, build):
        "The walk partitions the written constraints across the model tree."
        m = build()
        tree = build_model_tree(m)
        seen = []

        def collect(node):
            seen.extend(node["constraints"])
            for child in node["children"]:
                collect(child)

        collect(tree)
        written = [key.ref for _, key, _ in written_keyed_constraints(m)]
        assert sorted(seen) == sorted(written)
        assert len(seen) == len(set(seen))

    @pytest.mark.parametrize("build", [_uav, _WrappedTop, _pipeline])
    def test_flat_and_walk_owned_stay_in_step(self, build):
        """.flat() and walk_owned reach the same relations in the same order.

        They are separate recursions answering different questions -- .flat()
        is what the solver gets, walk_owned what each model wrote, a vector
        constraint as one -- so expanding the walk's vector constraints into
        their elements has to give .flat() back exactly.
        """
        m = build()
        expanded = [s for _, c in walk_owned(m) for _, s in solver_constraints(c)]
        flat = list(m.flat())
        assert len(expanded) == len(flat)
        assert all(a is b for a, b in zip(expanded, flat))
        assert not any(hasattr(c, "__iter__") for c in expanded)
