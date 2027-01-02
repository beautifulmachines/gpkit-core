"""Test KeyDict class"""

import numpy as np
import pytest

from gpkit import Model, Variable, VectorVariable, units, ureg
from gpkit.display.naming import display_names
from gpkit.units import DimensionalityError
from gpkit.varkey import VarKey
from gpkit.varmap import Substitutions, VarMap, VarSet


@pytest.fixture(name="vm")
def fixture_vm():
    """Fresh VarMap for each test."""
    return VarMap()


@pytest.fixture(name="x")
def fixture_x():
    """VarKey named 'x'."""
    return VarKey("x")


@pytest.fixture(name="y")
def fixture_y():
    """VarKey named 'y'."""
    return VarKey("y")


class TestSubstitutions:
    """Prescribed values: finite numbers in each key's units, or functions computing them."""

    def test_a_constant_monomial_is_stored_as_its_coefficient(self):
        "3*units('day') is a Monomial, so this is the everyday spelling."
        t = Variable("t", "hr")
        subs = Substitutions()
        subs[t.key] = 3 * units("day")
        assert subs[t.key] == pytest.approx(72.0)  # in the key's units

    def test_a_monomial_carrying_variables_is_refused(self):
        x, y = Variable("x", "m"), Variable("y", "m")
        subs = Substitutions()
        with pytest.raises(ValueError, match="y must be fixed to a finite number"):
            subs[y.key] = 2 * x

    @pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan, "2"])
    def test_a_value_that_is_not_a_finite_number_is_refused(self, value):
        t = Variable("t", "hr")
        subs = Substitutions()
        with pytest.raises(ValueError, match="t must be fixed to a finite number"):
            subs[t.key] = value

    def test_a_vector_is_refused_by_its_element(self):
        q = VectorVariable(2, "q", "m")
        subs = Substitutions()
        subs.register_keys(VarSet([e.key for e in q]))
        with pytest.raises(ValueError, match=r"q\[1\] must be fixed"):
            subs[q.key] = [1.0, np.inf]

    def test_incompatible_units_name_the_variable(self):
        t = Variable("t", "hr")
        subs = Substitutions()
        with pytest.raises(DimensionalityError, match="while fixing t$"):
            subs[t.key] = 3 * units("m")

    def test_a_function_over_a_vector_becomes_one_per_element(self):
        q, a = VectorVariable(3, "q", "m"), Variable("a", "-")
        subs = Substitutions()
        subs.register_keys(VarSet([e.key for e in q] + [a.key]))
        subs[q.key] = lambda c: np.array([1.0, 2.0, 3.0]) * c[a.key]
        for i, element in enumerate(q):
            assert subs[element.key]({a.key: 2.0}) == 2.0 * (i + 1)

    def test_a_plain_varmap_converts_a_constant_monomial(self):
        "Every map stores a value in its key's units, however it was written."
        t = Variable("t", "hr")
        vm = VarMap()
        vm[t.key] = 3 * units("day")
        assert vm[t.key] == pytest.approx(72.0)

    def test_a_quantity_is_the_containers_business(self):
        "quantity() rebuilds from the key's units, so storing must match."
        t = Variable("t", "hr")
        vm = VarMap()
        vm[t.key] = ureg.Quantity(3, "day")
        assert vm[t.key] == pytest.approx(72.0)
        assert vm.quantity(t.key).to("day").magnitude == pytest.approx(3.0)

    def test_a_list_on_one_element_is_refused_before_solving(self):
        "It used to solve with the list's last value, silently (#386)"
        y, x = VectorVariable(2, "y"), Variable("x")
        m = Model(x, [x >= y.prod()])
        with pytest.raises(ValueError, match="shape"):
            m.substitutions.update({y[0]: 2, y[1]: [3, 5]})

    def test_a_0d_array_is_a_scalar(self):
        "numpy's convention: ndim 0 is a scalar, so it is stored as its number"
        x, y = Variable("x"), Variable("y")
        m = Model(y, [y >= x])
        m.substitutions[x] = np.array(3.0)
        assert m.substitutions[x] == 3.0
        assert not isinstance(m.substitutions[x], np.ndarray)
        assert m.solve(verbosity=0).cost == pytest.approx(3)

    def test_a_computing_function_must_return_a_scalar(self):
        "Its output is stored like any other fixed value, so the same rule holds"
        a, b, y = Variable("a", value=2), Variable("b"), Variable("y")
        m = Model(y, [y >= b, y >= a])
        m.substitutions[b] = lambda c: np.array(3 * c[a.key])
        assert m.solve(verbosity=0).cost == pytest.approx(6)
        m.substitutions[b] = lambda c: np.array([3 * c[a.key]])
        with pytest.raises(ValueError, match="b, a scalar.*shape"):
            m.solve(verbosity=0)

    def test_a_models_substitutions_are_substitutions(self):
        x = Variable("x", "m")
        m = Model(x, [x >= 1 * units("m")])
        assert isinstance(m.substitutions, Substitutions)

    def test_a_sweep_keeps_them_substitutions(self):
        "Mid-sweep they were rebuilt as a plain dict, bypassing the type."
        seen = []

        class Recorder(Model):
            def setup(self):
                self.x = Variable("x", "m")
                self.c = Variable("c", "m", value=1.0)
                self.cost = self.x
                return [self.x >= self.c]

            def solve(self, *args, **kwargs):
                seen.append(type(self.substitutions))
                return super().solve(*args, **kwargs)

        m = Recorder()
        m.sweep({m.c: [1.0, 2.0]}, verbosity=0)
        assert seen == [Substitutions, Substitutions]


@pytest.fixture(name="q")
def fixture_q(vm):
    "A 3-vector registered in vm, with no values yet."
    q = VectorVariable(3, "q", "m")
    vm.register_keys(VarSet([e.key for e in q]))
    return q


class TestPartlyValuedVectors:
    """A vector is here on the same terms as a scalar: when it holds a value (#55).

    A VarMap's varset is its namespace while _data holds only what has a value,
    and the two are deliberately different sizes.
    """

    def test_a_partly_valued_vector_reads_with_nan_in_the_gap(self, vm, q):
        "nan is already how an unregistered element reads, so a gap reads alike."
        vm[q[0].key], vm[q[2].key] = 1.0, 3.0
        value = vm[q.key]
        assert [value[0], value[2]] == [1.0, 3.0]
        assert np.isnan(value[1])

    def test_a_partly_valued_vector_is_in_the_map(self, vm, q):
        "Its values are here, so claiming otherwise would be a lie."
        vm[q[0].key] = 1.0
        assert q.key in vm

    def test_a_vector_with_no_values_is_absent(self, vm, q):
        "Registered names alone are not items -- the reported bug, on a vector."
        assert q.key not in vm
        with pytest.raises(KeyError):
            _ = vm[q.key]


class TestVarMap:
    "TestCase for the VarMap class"

    def test_set_and_get(self, vm, x, y):
        vm[x] = 1
        vm[y] = 2
        assert vm[x] == 1
        assert vm[y] == 2
        # get by string -- TBD if this should be allowed
        assert vm["x"] == 1
        assert vm["y"] == 2

    def test_contains(self, vm, x, y):
        vm[x] = 1
        assert x in vm
        assert "x" in vm
        assert y not in vm
        assert "y" not in vm

    def test_getitem(self, vm):
        x = Variable("x", lineage=[("Motor", 0)])
        vm[x] = 52
        assert vm[x] == 52
        assert vm[x.key] == 52
        assert vm["x"] == 52
        assert vm["Motor.x"] == 52
        assert "Someothermodelname.x" not in vm

    def test_failed_getitem(self, vm):
        with pytest.raises(KeyError):
            _ = vm["waldo"]
            # issue 893: failed __getitem__ caused state change
        assert "waldo" not in vm
        vm.update({Variable("waldo"): 5})
        assert vm["waldo"] == 5
        assert "waldo" in vm

    def test_keys_by_name(self, vm, x):
        x2 = VarKey(name="x", lineage=(("Wing", 0),))
        vm[x] = 1
        vm[x2] = 3
        vks = vm.varset.by_name("x")
        assert x in vks
        assert x2 in vks
        assert len(vks) == 2

    def test_multiple_varkeys_same_name(self, vm, x):
        x_wing = VarKey(name="x", lineage=(("Wing", 0),))
        vm[x] = 1
        vm[x_wing] = 3
        # Exact ref lookup is always unambiguous
        assert vm["x"] == 1  # ref "x" resolves to the root's x
        assert vm["Wing.x"] == 3
        # Neither at the root: "x" matches no ref, name lookup is ambiguous
        x_tail = VarKey(name="x", lineage=(("Tail", 0),))
        vm2 = VarMap({x_wing: 5, x_tail: 7})
        with pytest.raises(KeyError):
            _ = vm2["x"]  # "x" not in _by_ref; by_name("x") returns both

    def test_delitem(self, vm, x):
        vm[x] = 1
        del vm[x]
        assert x not in vm
        assert "x" not in vm
        # Add two, delete one
        x2 = VarKey(name="x", lineage=(("Wing", 0),))
        vm[x] = 1
        vm[x2] = 2
        del vm[x]
        assert x2 in vm
        assert "x" not in vm  # still the root's x, which has no value now
        vm["x"] = 3
        assert (vm[x], vm[x2]) == (3, 2)
        with pytest.raises(KeyError):
            del vm["waldo"]

    def test_deleting_a_value_keeps_a_name_ambiguous(self):
        a, b = (VarKey("m", lineage=((name, 0),)) for name in "AB")
        vm = VarMap({a: 1, b: 2})
        with pytest.raises(KeyError, match="multiple"):
            del vm["m"]
        del vm[a]
        with pytest.raises(KeyError, match="multiple"):
            vm["m"] = 9
        assert dict(vm) == {b: 2}

    def test_deleting_a_vector_deletes_its_values(self, vm, q):
        vm[q[0].key], vm[q[2].key] = 1.0, 3.0
        del vm[q]
        assert not vm
        with pytest.raises(KeyError):
            del vm[q]
        vm[q] = 2.0
        assert vm[q] == [2.0, 2.0, 2.0]

    def test_maps_sharing_a_varset_share_its_names(self):
        a, b = (VarKey("m", lineage=((name, 0),)) for name in "AB")
        free = VarMap({a: 1})
        fixed = VarMap({b: 2}, varset=free.varset)
        for vm in (free, fixed):
            with pytest.raises(KeyError, match="multiple"):
                _ = vm["m"]
        assert (dict(free), dict(fixed)) == ({a: 1}, {b: 2})

    def test_vector(self, vm):
        x = VectorVariable(3, "x", "ft")
        vks = [v.key for v in x]
        vals = [4, 5, 6]
        for vk, val in zip(vks, vals):
            vm[vk] = val
        for vk, expected in zip(vks, vals):
            assert vm[vk] == expected
        assert vm[x] == [4, 5, 6]
        assert vm["x"] == [4, 5, 6]

    @pytest.mark.parametrize("registered", [0, 2])
    def test_setting_by_veckey_needs_every_element_registered(self, vm, registered):
        """Broadcasting needs the element keys themselves, which it can't invent.

        Two of three used to escape the count check and die on resolve(None):
        _by_vec pads with None, so the None made the length match.
        """
        v = VectorVariable(3, "v")
        if registered:
            vm.register_keys(VarSet([v[i].key for i in range(registered)]))
        with pytest.raises(ValueError, match=f"{registered} of 3"):
            vm[v] = np.array([2, 3, 4])

    def test_setting_by_veckey_rejects_a_mismatched_shape(self, vm):
        v = VectorVariable(3, "v")
        vm.register_keys(VarSet([e.key for e in v]))
        with pytest.raises(ValueError, match="shape"):
            vm[v] = np.array([1, 2])

    def test_setting_a_scalar_rejects_an_array(self, vm, x):
        with pytest.raises(ValueError, match=r"x, a scalar.*shape \(2,\)"):
            vm[x] = [1, 2]
        with pytest.raises(ValueError):  # ragged: numpy's own error
            vm[x] = ("sweep", [1, 2])

    def test_a_variable_with_a_list_value_says_so(self):
        with pytest.raises(TypeError, match="one number"):
            Variable("x", value=[1, 2, 3])

    def test_setting_a_vector_element_rejects_an_array(self, vm):
        "An element is a scalar; a list on it used to solve with its last value (#386)"
        v = VectorVariable(2, "v")
        vm[v[0]] = 2
        vm[v[0]] = ureg.Quantity(3, "dimensionless")
        with pytest.raises(ValueError, match="shape"):
            vm[v[1]] = [3, 5]
        assert v[1].key not in vm

    def test_vector_partial(self, vm):
        v = VectorVariable(3, "v")
        assert v[0].key.idx == (0,)  # legacy; belongs elsewhere
        vm[v[0]] = 6
        assert vm[v][0] == vm[v[0]]
        assert vm[v][0] == 6
        assert np.isnan(vm[v][1])
        del vm[v[0]]
        with pytest.raises(KeyError):
            _ = vm[v]

    def test_vector_delitem(self, vm):
        x = VectorVariable(3, "x", "ft")
        vm[x[0].key] = 1
        vm[x[1].key] = 2
        vm[x[2].key] = 3
        y = Variable("y", "kg")
        vm[y.key] = 5
        assert vm[x] == [1, 2, 3]
        nan = float("nan")
        del vm[x[1].key]
        np.testing.assert_equal(vm[x], [1, nan, 3])
        del vm[x[0].key]
        np.testing.assert_equal(vm[x], [nan, nan, 3])
        del vm[x[2].key]
        assert x not in vm
        assert y in vm

    def test_register_keys(self, vm, x, y):
        vm[x] = 1
        vm.register_keys({y})
        # registered but no value: __contains__ must return False
        assert y not in vm
        assert "y" not in vm
        with pytest.raises(KeyError):
            _ = vm[y]
        with pytest.raises(KeyError):
            _ = vm["y"]
        # after setting a value, both __contains__ and __getitem__ work
        vm["y"] = 6
        assert vm["y"] == 6
        assert vm[y] == 6
        assert "y" in vm
        assert y in vm

    def test_contains_registered_no_value(self, vm):
        """__contains__ must be False for every key type registered without a value.

        Covers all key types: VarKey, str, veckey, Variable.  (issue #50)
        """
        # scalar VarKey
        y = VarKey("y_reg")
        vm.register_keys({y})
        assert y not in vm  # VarKey path
        assert "y_reg" not in vm  # str path
        # Variable wrapping a registered-but-valueless key
        v = Variable("z_reg")
        vm.register_keys({v.key})
        assert v not in vm  # Variable path (getattr .key)

    def test_contains_veckey_no_value(self):
        """veckey in VarMap must be False when no element has a value.  (issue #50)"""
        v = VectorVariable(3, "v_novalue")
        vm = VarMap()
        vks = [v[i].key for i in range(3)]
        vm.register_keys(set(vks))
        veckey = vks[0].veckey
        # all elements registered, none have values
        assert veckey not in vm
        assert "v_novalue" not in vm
        # set one element — the veckey is now in, since the map holds a value
        # for it; the elements without one read as nan
        vm[vks[0]] = 10
        assert vks[0] in vm
        assert veckey in vm
        assert vm[veckey][0] == 10 and np.isnan(vm[veckey][1:]).all()
        # set all elements
        vm[vks[1]] = 20
        vm[vks[2]] = 30
        assert veckey in vm
        assert vm[veckey] == [10, 20, 30]

    def test_setitem_variable(self, vm):
        x = Variable("x")
        vm[x] = 6
        assert x in vm
        assert x.key in vm
        assert vm[x] == 6
        assert vm[x.key] == 6

    def test_setitem_unit(self, vm):
        x = Variable("h", "inch")
        vm[x] = 8.0
        assert vm[x] == 8.0
        assert str(vm.quantity(x)) == "8.0 inch"
        vm[x] = 6 * ureg.ft
        assert vm[x] == 72
        assert str(vm.quantity(x)) == "72.0 inch"

    def test_nonnumeric(self, vm):
        x = VectorVariable(2, "x")
        vm[x[1]] = "2"
        assert np.isnan(vm[x][0])
        assert vm[x[1]] == "2"
        assert x[0] not in vm
        assert x[1] in vm

    def test_setitem_lineage(self, vm):
        x = Variable("x", lineage=(("test", 0),))
        vm[x] = 1
        assert x in vm
        assert set(vm) == {x.key}


class TestRefLookup:
    """Tests for VarMap/VarSet full-ref string lookups."""

    def test_varmap_lookup_by_full_ref(self):
        x = Variable("x", lineage=[("Motor", 0)])
        vm = VarMap({x: 52})
        assert vm[x.key.ref] == 52

    def test_varmap_contains_full_ref(self):
        x = Variable("x", lineage=[("Motor", 0)])
        vm = VarMap({x: 52})
        assert x.key.ref in vm

    def test_varset_contains_full_ref(self):
        vk = VarKey("x", lineage=(("Motor", 0),))
        vs = VarSet([vk])
        assert vk.ref in vs

    def test_varset_resolve_full_ref(self):
        vk = VarKey("x", lineage=(("Motor", 0),))
        vs = VarSet([vk])
        assert vs.resolve(vk.ref) is vk

    def test_a_vectors_ref_reads_the_vector(self):
        x = VectorVariable(2, "x", lineage=[("Motor", 0)])
        vm = VarMap({x[0]: 1, x[1]: 2})
        assert list(vm[x.key.ref]) == [1, 2]
        assert vm.varset.keys(x.key.ref) == {x[0].key, x[1].key}

    def test_full_ref_beats_name_ambiguity(self):
        """Full ref lookup succeeds even when short name is ambiguous."""
        vk1 = VarKey("x", lineage=(("MotorA", 0),))
        vk2 = VarKey("x", lineage=(("MotorB", 0),))
        vm = VarMap({vk1: 1, vk2: 2})
        assert vm[vk1.ref] == 1
        assert vm[vk2.ref] == 2
        with pytest.raises(KeyError):
            _ = vm["x"]  # still ambiguous by short name


class TestDisplayNames:
    """Tests for display_names in varmap.py."""

    def test_no_collision(self):
        vk_s = VarKey("S", lineage=(("Wing", 0),))
        vk_w = VarKey("W", lineage=(("Wing", 0),))
        names = display_names([vk_s, vk_w])
        assert names[vk_s] == "S"
        assert names[vk_w] == "W"

    def test_name_collision(self):
        vk_a = VarKey("S", lineage=(("WingA", 0),))
        vk_b = VarKey("S", lineage=(("WingB", 0),))
        names = display_names([vk_a, vk_b])
        assert names[vk_a] != names[vk_b], "colliding names must be disambiguated"
        assert "WingA" in names[vk_a]
        assert "WingB" in names[vk_b]
        assert names[vk_a].endswith(".S")
        assert names[vk_b].endswith(".S")

    def test_vector_no_false_collision(self):
        x = VectorVariable(3, "x")
        vks = [v.key for v in x]
        names = display_names(vks)
        for vk in vks:
            assert "." not in names[vk], (
                "vector elements with the same parent are not a collision"
            )

    def test_vector_veckey_display_name(self):
        x = VectorVariable(3, "x")
        veckey = x[0].key.veckey
        names = display_names([veckey])
        assert names[veckey] == "x[:]"


class TestShortestNames:
    """display_names: each key's shortest name that is unique among those given."""

    def test_colliding_names_widen_by_one_model(self):
        vk_a = VarKey("m", lineage=(("SubA", 0),))
        vk_b = VarKey("m", lineage=(("SubB", 0),))
        assert display_names([vk_a, vk_b]) == {vk_a: "SubA.m", vk_b: "SubB.m"}

    def test_asymmetric_lineage(self):
        """Regression: IndexError when one key's lineage is a suffix of another's.

        The same model class in two parent contexts each gets num=0, so a
        standalone Inner and Outer's Inner both end in "Inner"; widening the
        standalone one past its single segment must stop at its full path.
        """
        vk_short = VarKey("x", lineage=(("Inner", 0),))
        vk_long = VarKey("x", lineage=(("Outer", 0), ("Inner", 0)))
        names = display_names([vk_short, vk_long])
        assert names[vk_short] != names[vk_long]

    def test_every_key_is_named(self):
        "A unique name stays bare; colliding ones each gain a distinct path."
        vk_unique = VarKey("F_tip", lineage=(("Wing", 0), ("Structure", 0)))
        vk_a = VarKey("eta", lineage=(("Motor", 0),))
        vk_b = VarKey("eta", lineage=(("Actuator", 0),))
        names = display_names([vk_unique, vk_a, vk_b])
        assert names[vk_unique] == "F_tip"
        assert names[vk_a] != names[vk_b]
        assert "eta" in names[vk_a] and "eta" in names[vk_b]

    def test_variable_is_not_its_varkey(self):
        """A Variable and its own .key VarKey do not hash/compare equal.

        Looking up a VarKey-keyed dict with the Variable wrapper instead of
        variable.key silently misses, rather than raising.
        """
        x = Variable("x")
        assert hash(x) != hash(x.key)
        d = {x.key: 0}
        assert x.key in d
        assert x not in d
