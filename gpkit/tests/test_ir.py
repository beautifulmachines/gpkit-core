"""Tests for the IR (Intermediate Representation) infrastructure."""

import dataclasses
import json
import tomllib

import numpy as np
import pytest

import gpkit
from gpkit import (
    Model,
    NomialArray,
    SignomialEquality,
    SignomialsEnabled,
    Var,
    Variable,
    VarKey,
    Vectorize,
    VectorVariable,
    exp_guess,
    guess,
)
from gpkit.ast_nodes import (
    ConstNode,
    ExprNode,
    PiNode,
    UnitsNode,
    VarNode,
    ast_from_ir,
    to_ast,
)
from gpkit.constraints import ArrayConstraint
from gpkit.constraints.bounded import Bounded
from gpkit.constraints.relax import ConstantsRelaxed
from gpkit.constraints.set import build_model_tree
from gpkit.constraints.tight import Tight
from gpkit.display.render import LATEX, TEXT, render_ast
from gpkit.exceptions import IRVersionError
from gpkit.ir import IR_VERSION, check_ir_version
from gpkit.nomials.map import NomialMap
from gpkit.nomials.math import (
    MonomialEquality,
    PosynomialInequality,
    Signomial,
    SignomialInequality,
    SingleSignomialEquality,
)
from gpkit.tests.test_margin_objective import SimpleMarginModel
from gpkit.tests.test_printing import Opaque


def _text(node, fmt=TEXT):
    "node rendered with each variable named by its ref, which here is its name."
    return render_ast(node, fmt, str)


from gpkit.toml import to_toml
from gpkit.units import qty, units, ureg
from gpkit.util.small_classes import EMPTY_HV, HashVector

# ── Shared test model definitions ────────────────────────────────────


class Wing(Model):
    """simple wing with weight proportional to area"""

    def setup(self):
        S = Variable("S", label="wing area", value=100)
        W = Variable("W", label="wing weight")
        self.cost = W
        return [W >= S * 0.1]


class Aircraft(Model):
    """Single-wing aircraft for IR nesting tests."""

    def setup(self):
        W = Variable("W", label="total weight")
        wing = Wing()
        self.cost = W
        return [W >= wing.cost * 1.2, wing]


class Sub(Model):
    """Minimal sub-model with one free variable."""

    def setup(self):
        m = Variable("m")
        self.cost = m
        return [m >= 1]


class Widget(Model):
    """Model composing two Sub instances."""

    def setup(self):
        s1 = Sub()
        s2 = Sub()
        self.cost = s1.cost + s2.cost
        return [s1, s2]


class Spar(Model):
    """Simple spar with a thickness variable."""

    def setup(self):
        t = Variable("t", label="spar thickness")
        self.cost = t
        return [t >= 0.01]


class SparredWing(Model):
    """Wing sub-model containing a Spar child."""

    def setup(self):
        S = Variable("S", label="wing area")
        spar = Spar()
        self.cost = S + spar.cost
        return [S >= 1, spar]


class SparredAircraft(Model):
    """Aircraft with two-level nesting (wing + spar)."""

    def setup(self):
        W = Variable("W", label="total weight")
        wing = SparredWing()
        self.cost = W
        return [W >= wing.cost * 1.2, wing]


class Condition(Model):
    """One operating condition, declaring only scalars."""

    P = Var("-", "power at this condition")
    Q = Var("-", "flow at this condition", value=2)

    def setup(self):
        return [self.P >= self.Q**2]


class Duty(Model):
    """One component exercised at several conditions, as pipeline's Vectorize does.

    Vectorize turns the submodel's scalars into vector elements, so the vector
    parent keys belong to a model whose setup() never declared them.
    """

    P_rated = Var("-", "rating, set by the peak condition")

    def setup(self, n=3):
        with Vectorize(n):
            self.cond = Condition()
        self.cost = self.P_rated
        return [self.cond, self.P_rated >= self.cond.P]


class MultiComponent(Model):
    """Model with sum() over sub-model variables (triggers Monomial AST child)."""

    def setup(self):
        W = Variable("W", label="total weight")
        sub1 = Sub()
        sub2 = Sub()
        components = [sub1, sub2]
        self.cost = W
        return [W >= sum(c.cost for c in components), sub1, sub2]


class TestASTNodes:
    """Tests for AST node dataclass hierarchy."""

    def test_varnode_from_variable(self):
        x = Variable("x")
        node = to_ast(x)
        assert node == VarNode(x.key.ref)

    def test_varnode_renders_its_name(self):
        x = Variable("x")
        assert _text(VarNode(x.key.ref)) == "x"

    def test_constnode(self):
        node = ConstNode(3.14)
        assert node.value == 3.14
        assert _text(node) == "3.14"

    def test_exprnode_add(self):
        x = Variable("x")
        y = Variable("y")
        result = x + y
        assert isinstance(result.ast, ExprNode)
        assert result.ast.op == "add"
        assert len(result.ast.children) == 2

    def test_exprnode_mul(self):
        x = Variable("x")
        y = Variable("y")
        result = x * y
        assert isinstance(result.ast, ExprNode)
        assert result.ast.op == "mul"

    def test_exprnode_div(self):
        x = Variable("x")
        result = x / 2
        assert isinstance(result.ast, ExprNode)
        assert result.ast.op == "div"

    def test_exprnode_pow(self):
        x = Variable("x")
        result = x**3
        assert isinstance(result.ast, ExprNode)
        assert result.ast.op == "pow"
        assert result.ast.children[1] == 3

    def test_exprnode_neg(self):
        x = Variable("x")
        with SignomialsEnabled():
            result = -x
        assert isinstance(result.ast, ExprNode)
        assert result.ast.op == "neg"
        assert len(result.ast.children) == 1

    def test_signomial_pow_records_correct_exponent(self):
        """Regression: Signomial.__pow__ used to record expo=0 (bug fix)."""
        x = Variable("x")
        p = x**3 + x + 5
        p2 = p**2
        assert isinstance(p2.ast, ExprNode)
        assert p2.ast.op == "pow"
        assert p2.ast.children[1] == 2

    def test_to_ast_passthrough_for_numbers(self):
        assert to_ast(42) == 42
        assert to_ast(3.14) == 3.14

    def test_to_ast_returns_existing_ast(self):
        x = Variable("x")
        y = Variable("y")
        s = x + y
        assert to_ast(s) is s.ast

    def test_to_ast_idempotent(self):
        x = Variable("x")
        node = VarNode(x.key.ref)
        assert to_ast(node) is node

    def test_to_ast_unit_monomial_becomes_units_node(self):
        """units("lbf") is variable-free with magnitude 1;
        to_ast should return UnitsNode, not raw Monomial."""
        unit_mono = units("lbf")
        node = to_ast(unit_mono)
        assert isinstance(node, UnitsNode)
        assert "lbf" in str(node.units) or "force_pound" in str(node.units)

    def test_nested_ast(self):
        """Compound expressions produce nested ExprNode trees."""
        x = Variable("x")
        y = Variable("y")
        result = (x + y) * x
        assert isinstance(result.ast, ExprNode)
        assert result.ast.op == "mul"
        left = result.ast.children[0]
        assert isinstance(left, ExprNode)
        assert left.op == "add"

    def test_frozen(self):
        """AST nodes are immutable."""
        node = ExprNode("add", (ConstNode(1), ConstNode(2)))
        with pytest.raises(AttributeError):
            node.op = "mul"


class TestVarKeyIR:
    """Tests for VarKey.to_ir()."""

    def test_plain(self):
        vk = VarKey("x")
        ir = vk.to_ir()
        assert ir["name"] == "x"
        assert "lineage" not in ir
        assert "units" not in ir

    def test_with_units(self):
        "Units are reported as declared -- to_toml() writes this back out."
        vk = VarKey("S", units="m^2")
        assert vk.to_ir()["units"] == "m^2"

    @pytest.mark.parametrize("declared", ["USD", "USD/kg", "N*m", "ohm", "lbf", "m^2"])
    def test_ir_units_can_always_be_read_back(self, declared):
        """A unit the IR writes has to be one a registry can parse.

        Two spellings of one unit are fine, since nothing compares them as
        strings -- but an unparseable one is not. The symbol form fails that:
        USD's symbol is "$", which pint cannot read back.
        """
        vk = VarKey("q", units=declared)
        assert ureg(vk.to_ir()["units"]).units == vk.units.units

    def test_units_given_as_a_quantity_are_still_readable(self):
        "Nothing was declared as a string here, so a spelling has to be derived."
        vk = VarKey("q", units=qty("USD"))
        assert ureg(vk.to_ir()["units"]).units == vk.units.units

    def test_with_lineage(self):
        vk = VarKey("S", lineage=(("Aircraft", 0), ("Wing", 0)))
        assert vk.to_ir()["lineage"] == [["Aircraft", 0], ["Wing", 0]]

    def test_with_idx(self):
        vk = VarKey("c_l", idx=(1,), shape=(3,))
        ir = vk.to_ir()
        assert ir["idx"] == [1]
        assert ir["shape"] == [3]

    def test_with_label(self):
        vk = VarKey("W", label="total weight")
        assert vk.to_ir()["label"] == "total weight"

    def test_json_serializable(self):
        vk = VarKey("S", lineage=(("Wing", 0),), units="m^2", label="area")
        ir = vk.to_ir()
        assert json.loads(json.dumps(ir)) == ir

    def test_dimensionless_omits_units(self):
        vk = VarKey("x")
        ir = vk.to_ir()
        assert "units" not in ir


class TestASTNodeIR:
    """Tests for AST node to_ir() / ast_from_ir() round-trip.

    A tree holds refs, not objects, so reading one back gives an equal tree.
    """

    def test_varnode(self):
        x = Variable("x")
        node = VarNode(x.key.ref)
        ir = node.to_ir()
        assert ir == {"node": "var", "ref": "x"}
        assert ast_from_ir(ir) == node

    def test_constnode(self):
        node = ConstNode(3.14)
        ir = node.to_ir()
        assert ir == {"node": "const", "value": 3.14}
        assert ast_from_ir(ir) == node

    def test_pinode_is_constnode(self):
        node = PiNode()
        assert isinstance(node, ConstNode)
        assert node.value == pytest.approx(np.pi)

    def test_pinode_str(self):
        assert _text(PiNode()) in ("π", "PI")

    def test_pinode_latex(self):
        assert _text(PiNode(), LATEX) == r"\pi"

    def test_pinode_ir_roundtrip(self):
        node = PiNode()
        ir = node.to_ir()
        assert ir == {"node": "pi"}
        node2 = ast_from_ir(ir)
        assert isinstance(node2, PiNode)

    def test_unitsnode_ir_roundtrip(self):
        node = UnitsNode(units("W").hmap.units)
        ir = node.to_ir()
        assert ir == {"node": "units", "units": "1 watt"}
        node2 = ast_from_ir(ir)
        assert isinstance(node2, UnitsNode)
        assert node2.units == node.units

    def test_to_ast_gpkit_pi(self):
        result = to_ast(gpkit.pi)
        assert isinstance(result, PiNode)

    def test_exprnode_add(self):
        x = Variable("x")
        y = Variable("y")
        result = x + y
        ir = result.ast.to_ir()
        assert ir["node"] == "expr"
        assert ir["op"] == "add"
        assert len(ir["children"]) == 2
        assert ast_from_ir(ir) == result.ast

    def test_exprnode_pow_preserves_exponent(self):
        x = Variable("x")
        result = x**3
        ir = result.ast.to_ir()
        assert ir["op"] == "pow"
        # exponent is a raw number, not a const node
        assert ir["children"][1] == 3
        assert ast_from_ir(ir).children[1] == 3

    def test_nested_ast_roundtrip(self):
        x = Variable("x")
        y = Variable("y")
        result = (x + y) * x
        assert ast_from_ir(result.ast.to_ir()) == result.ast

    def test_json_roundtrip(self):
        x = Variable("x")
        y = Variable("y")
        result = x * y + x**2
        ir2 = json.loads(json.dumps(result.ast.to_ir()))
        assert ast_from_ir(ir2) == result.ast


class TestNomialMapIR:
    """Tests for NomialMap.to_ir()."""

    def test_monomial(self):
        """Single-term NomialMap (monomial)."""
        x = Variable("x")
        hmap = NomialMap({HashVector({x.key: 2}): 3.0})
        ir = hmap.to_ir()
        assert len(ir["terms"]) == 1
        assert ir["terms"][0]["coeff"] == 3.0
        assert ir["terms"][0]["exps"]["x"] == 2

    def test_posynomial(self):
        """Multi-term NomialMap (posynomial)."""
        x = Variable("x")
        y = Variable("y")
        hmap = NomialMap(
            {
                HashVector({x.key: 1}): 2.0,
                HashVector({y.key: 1}): 3.0,
            }
        )
        assert len(hmap.to_ir()["terms"]) == 2

    def test_constant_term(self):
        """Constant term uses EMPTY_HV, no exps key."""
        hmap = NomialMap({EMPTY_HV: 5.0})
        ir = hmap.to_ir()
        assert len(ir["terms"]) == 1
        assert "exps" not in ir["terms"][0]
        assert ir["terms"][0]["coeff"] == 5.0

    def test_with_units(self):
        x = Variable("x", "m")
        hmap = NomialMap({HashVector({x.key: 1}): 1.0})
        hmap.units = qty("m")
        assert "units" in hmap.to_ir()

    def test_json_serializable(self):
        """NomialMap IR is JSON-serializable."""
        x = Variable("x")
        ir = NomialMap({HashVector({x.key: 1}): 2.5}).to_ir()
        assert json.loads(json.dumps(ir)) == ir


class TestNomialIR:
    """Tests for Signomial.to_ir()."""

    def test_monomial(self):
        x = Variable("x")
        ir = (2 * x**3).to_ir()
        assert ir["type"] == "Monomial"
        assert ir["terms"] == [{"coeff": 2.0, "exps": {"x": 3}}]

    def test_posynomial(self):
        x = Variable("x")
        y = Variable("y")
        ir = (x + 2 * y).to_ir()
        assert ir["type"] == "Posynomial"
        assert len(ir["terms"]) == 2

    def test_signomial(self):
        x = Variable("x")
        y = Variable("y")
        with SignomialsEnabled():
            s = x - y
        assert s.to_ir()["type"] == "Signomial"

    def test_ast_is_serialized(self):
        x = Variable("x")
        y = Variable("y")
        assert "ast" in (x + 2 * y).to_ir()

    def test_units_are_serialized(self):
        x = Variable("x", "m")
        y = Variable("y", "m")
        assert "units" in (x + y).to_ir()

    def test_json_serializable(self):
        x = Variable("x")
        y = Variable("y")
        ir = (x + 2 * y).to_ir()
        assert json.loads(json.dumps(ir)) == ir

    def test_constant_nomial(self):
        """A nomial with only a constant term."""
        assert Signomial(5.0).to_ir()["type"] == "Monomial"


class TestConstraintIR:
    """Tests for constraint to_ir()."""

    def test_a_constraint_with_no_written_form_states_its_type(self):
        "The model IR has an entry for every constraint, if only to name its type."
        x, y = Variable("x"), Variable("y")
        ir = Model(y, [Opaque(x, y), x >= 1]).to_ir()
        (ref,) = [r for r, c in ir["constraints"].items() if c["type"] == "Opaque"]
        assert "oper" not in ir["constraints"][ref]
        assert ref in ir["model_tree"]["constraints"]

    def test_posy_inequality(self):
        """PosynomialInequality: x >= y + 1"""
        x = Variable("x")
        y = Variable("y")
        c = x >= y + 1
        assert isinstance(c, PosynomialInequality)

        ir = c.to_ir()
        assert ir["type"] == "PosynomialInequality"
        assert ir["oper"] == ">="
        assert "left" in ir
        assert "right" in ir

    def test_posy_inequality_leq(self):
        """PosynomialInequality with <= operator.

        Note: x + y <= 2*x*y triggers Monomial.__ge__ (subclass reflected
        method) so the stored oper is '>=' with swapped left/right.
        """
        x = Variable("x")
        y = Variable("y")
        c = x + y <= 2 * x * y
        assert isinstance(c, PosynomialInequality)
        assert c.to_ir()["oper"] in ("<=", ">=")

    def test_monomial_equality(self):
        """MonomialEquality: x == y"""
        x = Variable("x")
        y = Variable("y")
        c = x == y
        assert isinstance(c, MonomialEquality)

        ir = c.to_ir()
        assert ir["type"] == "MonomialEquality"
        assert ir["oper"] == "="

    def test_signomial_inequality(self):
        """SignomialInequality: x >= 1 - y (requires SignomialsEnabled).

        Note: Monomial >= Signomial triggers Signomial.__le__ (subclass
        reflected method) so the stored oper may be '<=' with swapped sides.
        """
        x = Variable("x")
        y = Variable("y")
        with SignomialsEnabled():
            c = x >= 1 - y
        assert isinstance(c, SignomialInequality)

        ir = c.to_ir()
        assert ir["type"] == "SignomialInequality"
        assert ir["oper"] in ("<=", ">=")
        assert all("guess" not in term for term in ir["right"]["terms"])

    @pytest.mark.parametrize("written_left", [True, False])
    def test_guessed_terms_carry_their_shares(self, written_left):
        "Normalized, zeros written out, whichever side the guess was written on"
        x, y, z = Variable("x"), Variable("y", "m"), Variable("z", "m")
        shares = guess({z: 3, 2 * x * y: 0})
        c = shares >= y + x * z if written_left else y + x * z <= shares
        guesses = {
            tuple(term["exps"]): term["guess"] for term in c.to_ir()["right"]["terms"]
        }
        assert guesses == {(z.key.ref,): 1.0, (x.key.ref, y.key.ref): 0.0}

    def test_guess_reaches_the_model_ir(self):
        x, y = Variable("x"), Variable("y")
        m = Model(1 / (x * y), [guess({x: 1, y: 3}) >= 1, x <= 2, y <= 2])
        ir = json.loads(json.dumps(m.to_ir()))
        (constraint,) = [
            c for c in ir["constraints"].values() if c["type"] == "SignomialInequality"
        ]
        assert sorted(t["guess"] for t in constraint["right"]["terms"]) == [0.25, 0.75]

    def test_single_signomial_equality(self):
        """SingleSignomialEquality.

        Constructed directly since Posynomial == Signomial doesn't produce
        a constraint via operator overloading.
        """
        x = Variable("x")
        y = Variable("y")
        z = Variable("z")
        with SignomialsEnabled():
            c = SingleSignomialEquality(x + y, 1 - z)
        assert isinstance(c, SingleSignomialEquality)

        ir = c.to_ir()
        assert ir["type"] == "SingleSignomialEquality"
        assert ir["oper"] == "="

    def test_array_constraint_to_ir(self):
        """ArrayConstraint serializes the relation as written, not its elements."""
        x = VectorVariable(3, "x")
        y = VectorVariable(3, "y")
        c = x >= y
        assert isinstance(c, ArrayConstraint)

        ir = c.to_ir()
        assert ir["type"] == "ArrayConstraint"
        assert ir["oper"] == ">="
        assert ir["shape"] == [3]
        assert ir["left"] == {"ast": {"node": "var", "ref": x.key.ref}}

    def test_slice_in_ast_serializes(self):
        """A slice in the AST (e.g. from arr[:j].sum()) serializes.

        This pattern appears in vectorized integration constraints like
        r[j] >= dr[:j].sum() over radial bins.
        """
        with Vectorize(4):
            dr = Variable("dr", "-", "bin width")

        x = Variable("x", "-")
        ir = Model(x, [x >= dr[:2].sum()]).to_ir()
        assert json.loads(json.dumps(ir)) == ir

    def test_tuple_with_integer_index_in_ast_serializes(self):
        """2D array indexed with [int, :] produces a tuple child containing a
        raw integer in the IR, which has to survive JSON."""
        a = VectorVariable((2, 3), "a", "-")
        x = Variable("x", "-")
        ir = Model(x, [x >= a[0, :].sum()]).to_ir()
        assert json.loads(json.dumps(ir)) == ir

    def test_constraint_lineage(self):
        x = Variable("x")
        y = Variable("y")
        c = x >= y + 1
        c.lineage = (("Aircraft", 0), ("Wing", 0))
        assert c.to_ir()["lineage"] == [["Aircraft", 0], ["Wing", 0]]

    def test_constraint_no_lineage(self):
        """Constraint without lineage omits lineage key."""
        x = Variable("x")
        y = Variable("y")
        c = x >= y + 1
        c.lineage = ()

        ir = c.to_ir()
        assert "lineage" not in ir

    def test_constraint_json_serializable(self):
        x = Variable("x")
        y = Variable("y")
        ir = (x >= y + 1).to_ir()
        assert json.loads(json.dumps(ir)) == ir

    def test_signomial_json_serializable(self):
        x = Variable("x")
        y = Variable("y")
        with SignomialsEnabled():
            c = x >= 1 - y
        ir = c.to_ir()
        assert json.loads(json.dumps(ir)) == ir


class TestIRVariableKind:
    """Each variable states its role, so no consumer infers it (#318).

    A vector's substitutions sit on its elements, never on the veckey, so a
    reader deriving free-vs-fixed from `substitutions` alone gets a wholly fixed
    vector wrong. The kind is stated instead.
    """

    @staticmethod
    def _ir():
        class M(Model):
            x = Var("m", "free scalar")
            c = Var("m", "fixed scalar", value=2.0)

            def setup(self):
                self.q = VectorVariable(3, "q", "m", "fixed vec", value=[0.1, 0.2, 0.3])
                self.v = VectorVariable(3, "v", "m", "free vec")
                self.cost = self.x
                return [self.x >= self.q.sum() + self.v.sum() + self.c]

        return M().to_ir()

    @staticmethod
    def _kinds(ir):
        return {
            info["name"]: info["kind"]
            for info in ir["variables"].values()
            if "kind" in info
        }

    def test_vectors_and_scalars_state_their_kind(self):
        assert self._kinds(self._ir()) == {
            "x": "free",
            "c": "fixed",
            "q": "fixed",  # the shipped bug: derived from substitutions, reads free
            "v": "free",
        }

    def test_a_wholly_fixed_vector_is_not_in_substitutions(self):
        "The condition that made the derivation wrong, pinned so it stays visible."
        ir = self._ir()
        veckey_ref = next(
            ref
            for ref, i in ir["variables"].items()
            if i["name"] == "q" and i.get("idx") is None
        )
        assert veckey_ref not in ir["substitutions"]
        assert ir["variables"][veckey_ref]["kind"] == "fixed"

    def test_elements_carry_no_kind(self):
        "An element is part of a variable, not one itself; `idx` already says so."
        for info in self._ir()["variables"].values():
            assert ("kind" in info) is (info.get("idx") is None)

    def test_a_computed_variable_is_computed(self):
        x, y = Variable("x", "m"), Variable("y", "m")
        z = Variable("z", "m", value=2.0)
        m = Model(x, [x >= y], substitutions={y: lambda c: 2 * c[z]})
        assert self._kinds(m.to_ir())["y"] == "computed"

    def test_the_document_is_still_json_serializable(self):
        ir = self._ir()
        assert json.loads(json.dumps(ir)) == ir


class TestIRVersion:
    """The stamped version says what a reader may assume (#290)."""

    @staticmethod
    def _doc(version):
        return {"gpkit_ir_version": version}

    def test_accepts_what_gpkit_writes(self):
        m = Model(Variable("x"), [Variable("x") >= 1])
        check_ir_version(m.to_ir())
        check_ir_version(m.solve(verbosity=0).to_ir())

    def test_accepts_a_newer_minor(self):
        "A minor bump is additive, so every field this reader needs is present."
        check_ir_version(self._doc(f"{IR_VERSION.partition('.')[0]}.99"))

    @pytest.mark.parametrize("offset", [-1, 1])
    def test_rejects_another_major(self, offset):
        "Older or newer alike: a major bump means a field moved or changed meaning."
        major = int(IR_VERSION.partition(".")[0]) + offset
        with pytest.raises(IRVersionError, match="gpkit_ir_version"):
            check_ir_version(self._doc(f"{major}.0"))

    @pytest.mark.parametrize("version", [None, "", "two", "2", 2.0])
    def test_rejects_an_unreadable_version(self, version):
        with pytest.raises(IRVersionError, match="gpkit_ir_version"):
            check_ir_version({} if version is None else self._doc(version))

    def test_to_toml_refuses_a_document_it_cannot_read(self):
        "to_toml is the one in-repo IR reader, so it is where the check has teeth."
        ir = Model(Variable("x"), [Variable("x") >= 1]).to_ir()
        ir["gpkit_ir_version"] = "99.0"
        with pytest.raises(IRVersionError, match="gpkit_ir_version"):
            to_toml(ir)


class TestModelIR:
    """Tests for Model.to_ir()."""

    def test_ir_document_structure(self):
        """IR document has required top-level keys."""
        x = Variable("x")
        y = Variable("y")
        m = Model(x + 2 * y, [x * y >= 1, y >= 0.5])
        ir = m.to_ir()
        check_ir_version(ir)  # what gpkit writes is what gpkit accepts
        assert "variables" in ir
        assert "cost" in ir
        assert "constraints" in ir
        assert len(ir["variables"]) == 2
        assert len(ir["constraints"]) == 2

    def test_substitutions(self):
        x = Variable("x")
        y = Variable("y")
        m = Model(x, [x >= y], substitutions={y: 3})
        assert m.to_ir()["substitutions"]["y"] == 3.0

    def test_no_substitutions(self):
        """Model without substitutions omits substitutions key."""
        x = Variable("x")
        y = Variable("y")
        m = Model(x + y, [x * y >= 1])
        ir = m.to_ir()
        assert "substitutions" not in ir

    def test_substituted_variable_is_declared(self):
        """A substitution names a variable the document declares (#214).

        A constant no constraint references is still a parameter of the model,
        so dropping its declaration while keeping its value would leave the
        document asserting a value for a variable it never introduces.
        """
        x = Variable("x", "m")
        rho = Variable("rho", "kg/m^3", "declared, referenced by nothing")
        m = Model(x, [x >= Variable("L", "m", value=2)], substitutions={rho: 1600})
        ir = m.to_ir()
        assert set(ir["substitutions"]) <= set(ir["variables"])
        assert rho.key.ref in ir["variables"]

    def test_units_pow_fractional_to_ir(self):
        "Regression for #159: units(...)**<float> must not raise IRSerializationError."
        W = Variable("W", "lbf")
        W_eng = Variable("W_eng", "lbf")
        mfac = Variable("mfac", "-")
        m = Model(W, [W / mfac >= 2.572 * W_eng**0.922 * units("lbf") ** 0.078])
        ir = m.to_ir()  # must not raise
        assert "constraints" in ir

    def test_nested_model(self):
        """Nested model: lineage appears in IR variables."""
        ir = Aircraft().to_ir()

        # Verify lineage in variable refs
        assert "Aircraft.W" in ir["variables"]
        assert "Aircraft.Wing.W" in ir["variables"]
        assert "Aircraft.Wing.S" in ir["variables"]

        # Verify lineage metadata
        wing_s = ir["variables"]["Aircraft.Wing.S"]
        assert wing_s["lineage"] == [["Aircraft", 0], ["Wing", 0]]

    def test_reused_submodel(self):
        """Reused sub-model: both instances appear with distinct refs."""
        ir = Widget().to_ir()
        assert "Widget.Sub.m" in ir["variables"]
        assert "Widget.Sub1.m" in ir["variables"]

    def test_vector_variable(self):
        """Vector elements appear individually, ref including #shape."""
        x = VectorVariable(3, "x")
        ir = Model(x.prod(), [x >= 1]).to_ir()
        assert "x[0]#3" in ir["variables"]
        assert "x[1]#3" in ir["variables"]
        assert "x[2]#3" in ir["variables"]

    def test_json_serialization(self):
        """json.dumps(model.to_ir()) succeeds."""
        x = Variable("x")
        y = Variable("y")
        ir = Model(x + 2 * y, [x * y >= 1, y >= 0.5]).to_ir()
        assert json.loads(json.dumps(ir)) == ir


class _VecIR(Model):
    "a scalar constraint, one vector constraint written once, then another scalar"

    def setup(self):
        self.W = Variable("W", "m")
        self.q = VectorVariable(3, "q", "m")
        self.c = VectorVariable(3, "c", "m", value=[1, 2, 3])
        W_max = Variable("W_max", "m", value=100)
        return [self.W >= self.q.sum(), self.q >= self.c, self.W <= W_max]


class TestVectorConstraintIR:
    """Constraints in the IR are keyed by ref, on two levels, as variables are.

    A GP is a bag of variables and constraints; ordering them is gpkit's job,
    so neither is identified by position. A vector constraint's entry holds
    what was written, and its elements hold what the solver gets.
    """

    PARENT = "_VecIR[1]#3"

    @pytest.fixture(name="ir")
    def fixture_ir(self):
        return _VecIR().to_ir()

    def test_constraints_are_keyed_by_ref(self, ir):
        elements = {f"_VecIR[1][{i}]#3" for i in range(3)}
        assert set(ir["constraints"]) == {"_VecIR[0]", self.PARENT, "_VecIR[2]"} | (
            elements
        )

    def test_the_tree_lists_written_constraints_in_written_order(self, ir):
        tree = ir["model_tree"]
        assert tree["constraints"] == ["_VecIR[0]", self.PARENT, "_VecIR[2]"]
        assert "constraint_indices" not in tree

    def test_a_vector_constraint_holds_its_written_form(self, ir):
        parent = ir["constraints"][self.PARENT]
        assert parent["type"] == "ArrayConstraint"
        assert parent["oper"] == ">="
        assert parent["shape"] == [3]
        for side in ("left", "right"):
            assert "ast" in parent[side]
            assert "terms" not in parent[side]  # the math is its elements'

    def test_its_elements_hold_the_solver_relations(self, ir):
        for i in range(3):
            element = ir["constraints"][f"_VecIR[1][{i}]#3"]
            assert element["type"] == "PosynomialInequality"
            assert element["idx"] == [i]
            assert element["shape"] == [3]
            assert element["veckey_ref"] == self.PARENT
            assert "terms" in element["left"]

    def test_a_broadcast_scalar_keeps_its_written_form(self):
        "2*q >= x wraps x to broadcast it; the written side is still just x."
        q = VectorVariable(3, "q")
        x = Variable("x", value=1)
        ir = Model(q.sum(), [2 * q >= x]).to_ir()
        (parent,) = [c for c in ir["constraints"].values() if "veckey_ref" not in c]
        assert parent["right"]["ast"] == {"node": "var", "ref": x.key.ref}

    def test_a_side_only_partly_written_has_no_written_form(self):
        """An array assembled element by element, used inside an expression.

        The expression has an AST, but part of it was never written as one, so
        only the elements' math is known -- as gassolar's gust loads have it.
        """
        q, x, y = VectorVariable(2, "q"), Variable("x"), Variable("y")
        assembled = NomialArray([x**0.5, y**0.5])
        m = Model(q.sum(), [q >= 2 * assembled, x >= 1, y >= 1])
        (parent,) = [
            c
            for c in m.to_ir()["constraints"].values()
            if "shape" in c and "idx" not in c
        ]
        assert parent["left"] == {"ast": {"node": "var", "ref": q.key.ref}}
        assert parent["right"] == {}
        toml_doc = tomllib.loads(to_toml(m))
        assert toml_doc["model"]["constraints"][:2] == [
            "q[0] >= 2*x**0.5",
            "q[1] >= 2*y**0.5",
        ]

    def test_a_scalar_variable_times_a_vector_is_written_as_itself(self):
        "rho*V promotes rho to an array to multiply; the written form is still rho."
        rho, V = Variable("rho"), VectorVariable(3, "V")
        product = rho * V
        assert product.ast.children[0] == VarNode(rho.key.ref)

    def test_the_solution_names_only_solver_relations(self, ir):
        "Like primal, its sensitivities are per element; the model IR groups them."
        sol = _VecIR().solve(verbosity=0).to_ir()
        for section in ("constraints", "terms"):
            for ref in sol["sensitivities"][section]:
                assert ir["constraints"][ref]["type"] != "ArrayConstraint", ref

    def test_json_serialization(self, ir):
        assert json.loads(json.dumps(ir)) == ir


class TestModelTree:
    """Tests for model_tree structural metadata in the IR."""

    def test_flat_model(self):
        """Flat model with no sub-models: model_tree has no children."""
        x = Variable("x")
        y = Variable("y")
        m = Model(x + 2 * y, [x * y >= 1, y >= 0.5])
        ir = m.to_ir()
        tree = ir["model_tree"]

        assert tree["class"] == "Model"
        assert tree["children"] == []
        assert tree["constraints"] == ["[0]", "[1]"]
        # All variables should appear in the root node
        assert sorted(tree["variables"]) == sorted(ir["variables"].keys())

    def test_one_level_nesting(self):
        """Aircraft > Wing: tree has one child."""
        ac = Aircraft()
        ir = ac.to_ir()
        tree = ir["model_tree"]

        assert tree["class"] == "Aircraft"
        assert tree["instance_id"].startswith("Aircraft")
        assert len(tree["children"]) == 1

        wing = tree["children"][0]
        assert wing["class"] == "Wing"
        assert "Wing" in wing["instance_id"]
        assert wing["children"] == []

        # Aircraft owns its W variable
        ac_w_vars = [v for v in tree["variables"] if v.endswith(".W")]
        assert len(ac_w_vars) == 1
        # Wing owns S and W
        wing_vars = wing["variables"]
        assert any(v.endswith(".S") for v in wing_vars)
        assert any(v.endswith(".W") for v in wing_vars)

    def test_two_level_nesting(self):
        """Aircraft > Wing > Spar: tree has nested children."""
        ac = SparredAircraft()
        ir = ac.to_ir()
        tree = ir["model_tree"]

        assert tree["class"] == "SparredAircraft"
        assert len(tree["children"]) == 1

        wing = tree["children"][0]
        assert wing["class"] == "SparredWing"
        assert len(wing["children"]) == 1

        spar = wing["children"][0]
        assert spar["class"] == "Spar"
        assert spar["children"] == []
        assert any(v.endswith(".t") for v in spar["variables"])

    def test_reused_submodel(self):
        """Widget with two Sub instances: same class, different instance_id."""
        w = Widget()
        ir = w.to_ir()
        tree = ir["model_tree"]

        assert tree["class"] == "Widget"
        assert len(tree["children"]) == 2

        sub0, sub1 = tree["children"]
        assert sub0["class"] == "Sub"
        assert sub1["class"] == "Sub"
        assert sub0["instance_id"] != sub1["instance_id"]
        # Each Sub owns its own m variable
        assert len(sub0["variables"]) == 1
        assert len(sub1["variables"]) == 1
        assert sub0["variables"][0] != sub1["variables"][0]
        assert sub0["variables"][0].endswith(".m")
        assert sub1["variables"][0].endswith(".m")

    def test_constraint_ownership(self):
        """Each node lists the constraints it wrote, by the ref the IR keys them by."""

        class Top(Model):
            """Top-level model for constraint ownership tests."""

            def setup(self):
                y = Variable("y")
                sub = Sub()
                self.cost = y + sub.cost
                return [y >= 2, sub]

        m = Top()
        ir = m.to_ir()
        tree = ir["model_tree"]

        # Top owns y >= 2, Sub owns m >= 1; each numbers its own from 0
        (top_ref,) = tree["constraints"]
        (sub_ref,) = tree["children"][0]["constraints"]
        assert top_ref.startswith("Top") and top_ref.endswith("[0]")
        assert sub_ref.startswith("Top.Sub") and sub_ref.endswith("[0]")
        assert {top_ref, sub_ref} == set(ir["constraints"])

    @pytest.mark.parametrize("build", [Aircraft, Duty])
    def test_variable_ownership(self, build):
        """Each variable in the IR appears in exactly one tree node.

        Duty covers the vector case, where the parent key is declared by no
        setup() and so reaches the IR only through its elements (#295).
        """
        ir = build().to_ir()
        tree = ir["model_tree"]

        # Collect all variables from all tree nodes
        def collect_vars(node):
            result = list(node["variables"])
            for child in node["children"]:
                result.extend(collect_vars(child))
            return result

        tree_vars = collect_vars(tree)
        ir_vars = set(ir["variables"].keys())

        # Every IR variable appears in some tree node
        assert set(tree_vars) == ir_vars
        # No variable appears in more than one node
        assert len(tree_vars) == len(set(tree_vars))

    def test_model_tree_json_serializable(self):
        """model_tree survives JSON round-trip."""
        ac = Aircraft()
        ir = ac.to_ir()
        json_str = json.dumps(ir)
        ir2 = json.loads(json_str)
        assert "model_tree" in ir2
        assert ir2["model_tree"]["class"] == "Aircraft"
        assert len(ir2["model_tree"]["children"]) == 1

    def test_model_tree_uses_children_not_lineage(self):
        """build_model_tree() reflects _children, not just lineage."""

        class _Wing(Model):
            def setup(self):
                S = Variable("S")
                self.cost = S
                return [S >= 10]

        class _Aircraft(Model):
            wing: "_Wing"

            def setup(self):
                W = Variable("W")
                self.wing = _Wing()
                self.cost = W
                return [W >= self.wing.cost * 1.2, self.wing]

        a = _Aircraft()
        tree = build_model_tree(a)
        # The children list from _children has exactly one entry: _Wing
        assert len(tree["children"]) == 1
        assert tree["children"][0]["class"] == "_Wing"
        # Also verify submodels and tree children agree
        assert len(a.submodels) == 1


class TestMultiComponentIR:
    """Tests for models using sum() over sub-model variables."""

    def test_sum_over_submodel_costs(self):
        """sum(c.cost for c in components) produces serializable AST."""
        ir = MultiComponent().to_ir()
        assert ir["constraints"]
        assert json.loads(json.dumps(ir)) == ir


# ── Monomial substitution serialization ───────────────────────────────


def test_to_ir_monomial_substitution():
    """to_ir() must not crash when a substitution value is a Monomial (e.g.
    created by multiplying a scalar by a units() expression).  Regression
    test for the bug where float(Monomial) raised TypeError."""
    C3 = Variable("C3", "km^2/s^2")
    C3min = Variable("C3min", "km^2/s^2")
    m = Model(C3, [C3 >= C3min], {C3min: 9.0 * units("km^2/s^2")})
    ir = m.to_ir()
    assert ir["substitutions"][C3min.key.ref] == pytest.approx(9.0)


# ── Solution IR ───────────────────────────────────────────────────────


class _IRChild(Model):
    "A child, so sensitivities span more than one model."

    def setup(self):
        self.t = Variable("t", "mm", "thickness")
        self.t_min = Variable("t_min", "mm", "min thickness", value=2.0)
        return [self.t >= self.t_min]


def _solved():
    "Two variables, two units, one child, one fixed value."

    class _IRTop(Model):
        def setup(self):
            self.D = Variable("D", "m", "diameter")
            self.child = _IRChild()
            self.cost = self.D
            return [self.D >= 1000 * self.child.t, self.child]

    m = _IRTop()
    return m, m.solve(verbosity=0)


def _shielded():
    "A function on the greater side: 1e4/r^2 <= exp(mu*t), with r and t traded"
    r, t = Variable("r", "m"), Variable("t", "m")
    mu = Variable("mu", "1/m", value=10)
    m = Model(r + 5 * t, [1e4 * units("m^2") / r**2 <= exp_guess(mu * t, 5)])
    return m, m.localsolve(verbosity=0, reltol=1e-10)


def _guessed():
    "A signomial: 2 <= x + y, with y capped and x the cost"
    x, y = Variable("x"), Variable("y")
    y_max = Variable("y_max", value=1)
    m = Model(x, [guess({x: 0.5, y: 0.5}) >= 2, y <= y_max])
    return m, m.localsolve(verbosity=0, reltol=1e-10)


def _unguessed():
    "The same signomial with no guess, so solved with PCCP's slack"
    x, y = Variable("x"), Variable("y")
    y_max = Variable("y_max", value=1)
    with SignomialsEnabled():
        m = Model(x, [x + y >= 2, y <= y_max])
    return m, m.localsolve(verbosity=0, reltol=1e-10)


def _negative():
    "A negative term written on a side: 1 - y <= x"
    x, y = Variable("x"), Variable("y")
    with SignomialsEnabled():
        m = Model(x, [1 - y <= x, y <= 0.1])
    return m, m.localsolve(verbosity=0, reltol=1e-10)


def _equated():
    "A signomial equality: x + y = 2, with y capped"
    x, y = Variable("x"), Variable("y")
    with SignomialsEnabled():
        m = Model(x, [SignomialEquality(x + y, 2), y <= 1.5])
    return m, m.localsolve(verbosity=0, reltol=1e-10)


def _vectored():
    "A vector constraint, solved per element"
    x = VectorVariable(2, "x")
    a = VectorVariable(2, "a", value=[2, 3])
    m = Model(x.prod(), [x >= a + 1])
    return m, m.solve(verbosity=0)


SOLVED = [_solved, _shielded, _guessed, _unguessed, _negative, _equated, _vectored]


class TestSolutionIR:
    """A solution serializes to refs and numbers, and joins the model IR.

    Structure lives in Model.to_ir(); this carries results only, so the two
    documents are a pair and nothing is encoded twice.
    """

    def test_cost_carries_value_and_units(self):
        """A cost expression declares no units, so full names are derived.

        Symbols would read better but need not parse back, and a money objective
        is an ordinary thing to minimize.
        """
        _, sol = _solved()
        assert sol.to_ir()["cost"] == {
            "value": pytest.approx(2.0, rel=1e-6),
            "units": "meter",
        }

    def test_cost_units_are_the_solutions_own(self):
        "The cost's units are held by the solution, not read off the cost expression."
        _, sol = _solved()
        meta = {k: v for k, v in sol.meta.items() if k != "cost function"}
        sol = dataclasses.replace(sol, meta=meta)
        assert sol.to_ir()["cost"]["units"] == "meter"

    def test_a_money_objective_has_readable_cost_units(self):
        price = Variable("price_ir", "USD")
        floor = Variable("price_min_ir", "USD", value=40.0)
        sol = Model(price, [price >= floor]).solve(verbosity=0)
        assert ureg(sol.to_ir()["cost"]["units"]).units == ureg("USD").units

    def test_values_are_in_declared_units(self):
        "t is 2 mm, not 0.002 m -- the declared unit is the one reported."
        m, sol = _solved()
        ir = sol.to_ir()
        assert ir["primal"][m.child.t.key.ref] == {
            "value": pytest.approx(2.0, rel=1e-6),
            "units": "mm",
        }
        assert ir["constants"][m.child.t_min.key.ref] == {
            "value": pytest.approx(2.0),
            "units": "mm",
        }

    def test_dimensionless_omits_units(self):
        x = Variable("x_dimless")
        sol = Model(x, [x >= 1]).solve(verbosity=0)
        assert sol.to_ir()["primal"][x.key.ref] == {"value": pytest.approx(1.0)}
        assert "units" not in sol.to_ir()["cost"]

    def test_units_are_spelled_as_the_model_ir_spells_them(self):
        """One spelling of a unit across both documents, and pint can read it.

        The display form substitutes a middle dot for products ('m⋅N'), which no
        unit registry parses -- so it cannot be what a joinable IR carries.
        """
        torque = Variable("tau_ir", "N*m", "torque")
        f_min = Variable("tau_min_ir", "N*m", value=2.0)
        m = Model(torque, [torque >= f_min])
        sol = m.solve(verbosity=0)
        declared = m.to_ir()["variables"][torque.key.ref]["units"]
        assert sol.to_ir()["primal"][torque.key.ref]["units"] == declared
        assert ureg(declared).units == torque.key.units.units

    def test_meta_is_status_soltime_warnings_only(self):
        "Not wholesale: models write into meta (bounded.py adds boundedness)."
        _, sol = _solved()
        assert set(sol.to_ir()["meta"]) == {"status", "soltime", "warnings"}

    def test_sensitivities_are_keyed_by_ref(self):
        m, sol = _solved()
        ir = sol.to_ir()
        model_ir = m.to_ir()
        # a sensitivity per relation the solver got, so every entry but the
        # vector constraints as written, whose relations are their elements
        assert set(ir["sensitivities"]["constraints"]) == {
            ref
            for ref, c in model_ir["constraints"].items()
            if c["type"] != "ArrayConstraint"
        }
        assert set(ir["sensitivities"]["variables"]) <= set(model_ir["variables"])

    @pytest.mark.parametrize("make", SOLVED)
    def test_a_free_variables_sensitivity_is_zero(self, make):
        "Stationarity: what pushes a free variable up is what pushes it down"
        _, sol = make()
        ir = sol.to_ir()
        for ref in ir["primal"]:
            assert ir["sensitivities"]["variables"][ref] == pytest.approx(0, abs=1e-6)

    @pytest.mark.parametrize("make", SOLVED)
    def test_terms_rebuild_the_variable_sensitivities(self, make):
        """Each constraint's term duals index its sides' monomials as
        serialized, left then right; a function's is its argument. Summing
        dual times exponents over them, and the cost's, gives each variable's."""
        m, sol = make()
        model_ir, sens = m.to_ir(), sol.to_ir()["sensitivities"]
        column = dict.fromkeys(sens["variables"], 0.0)
        written = [(sens["cost_terms"], model_ir["cost"]["terms"])]
        for ref, duals in sens["terms"].items():
            c = model_ir["constraints"][ref]
            sides = [c[s].get("argument", c[s])["terms"] for s in ("left", "right")]
            written.append((duals, sides[0] + sides[1]))
        for duals, terms in written:
            assert len(duals) == len(terms)
            for dual, term in zip(duals, terms):
                for vref, x in term.get("exps", {}).items():
                    column[vref] += dual * x
        assert column == pytest.approx(sens["variables"], abs=1e-9)

    @pytest.mark.parametrize("make", SOLVED)
    def test_a_less_sides_terms_sum_to_its_sensitivity(self, make):
        "Its elasticities sum to 1, so lambda and its terms cannot drift apart."
        m, sol = make()
        model_ir, sens = m.to_ir(), sol.to_ir()["sensitivities"]
        for ref, duals in sens["terms"].items():
            c = model_ir["constraints"][ref]
            n_left = len(c["left"].get("argument", c["left"])["terms"])
            less = duals[n_left:] if c["oper"] == ">=" else duals[:n_left]
            assert sum(less) == pytest.approx(sens["constraints"][ref], abs=1e-9)

    def test_cost_terms_are_a_distribution(self):
        _, sol = _solved()
        cost_terms = sol.to_ir()["sensitivities"]["cost_terms"]
        assert sum(cost_terms) == pytest.approx(1.0)

    def test_a_computed_value_carries_its_log_derivatives(self):
        "z's sensitivity is its own part, 1, plus y's, 1, times dlog y / dlog z = 2."
        x, y = Variable("x"), Variable("y")
        z = Variable("z", value=3.0)
        m = Model(x, [x >= y * z], substitutions={y: lambda c: c[z] ** 2})
        sens = m.solve(verbosity=0).to_ir()["sensitivities"]
        y_sens = sens["computed"]["y"]
        assert y_sens["sensitivity"] == pytest.approx(1.0)
        assert y_sens["derivatives"] == {"z": pytest.approx(2.0)}
        assert sens["variables"]["z"] == pytest.approx(
            1 + y_sens["sensitivity"] * y_sens["derivatives"]["z"]
        )
        assert "y" not in sens["variables"]

    def test_a_solution_without_computed_values_omits_them(self):
        _, sol = _solved()
        assert "computed" not in sol.to_ir()["sensitivities"]

    def test_the_solution_ir_is_json_serializable_with_terms(self):
        _, sol = _solved()
        ir = sol.to_ir()
        assert json.loads(json.dumps(ir)) == ir

    def test_variables_join_the_model_ir(self):
        "Every solution key names a variable the model IR declares."
        m, sol = _solved()
        declared = set(m.to_ir()["variables"])
        ir = sol.to_ir()
        assert set(ir["primal"]) | set(ir["constants"]) <= declared

    def test_is_json_serializable(self):
        _, sol = _solved()
        assert json.loads(json.dumps(sol.to_ir())) == sol.to_ir()

    def test_vectors_are_elements_only(self):
        "Model.to_ir() already carries the parent entry with its shape."
        xv = VectorVariable(3, "xv", "m")
        sol = Model(sum(xv), [xv >= 2 * Variable("u_v", "m", value=1)]).solve(
            verbosity=0
        )
        refs = set(sol.to_ir()["primal"])
        assert len(refs) == 3
        assert all("[" in r for r in refs)  # elements, never the bare parent

    def test_derived_is_omitted_when_there_is_no_margin(self):
        _, sol = _solved()
        assert "derived" not in sol.to_ir()

    def test_derived_carries_the_margin_and_ref_keyed_sensitivities(self):
        m = SimpleMarginModel()
        sol = m.solve(verbosity=0)
        derived = sol.to_ir()["derived"]
        assert derived["name"] == "mass margin"
        assert derived["units"] == "kg"
        assert set(derived["sensitivities"]) <= set(m.to_ir()["variables"])


class TestWarningSubjectsBecomeRefs:
    "A warning's subject is a live object in process and a ref in the IR."

    def test_a_constraint_subject_becomes_its_constraint_key(self):
        x = Variable("x_w")
        x_min = Variable("x_min_w", value=2)
        m = Model(x, [Tight([x >= 1]), x >= x_min])
        sol = m.solve(verbosity=0)
        (warn,) = sol.to_ir()["meta"]["warnings"]["Unexpectedly Loose Constraints"]
        keys = {k.ref for k in sol.sens.constraints_by_key}
        assert warn["subject"] in keys
        assert warn["value"] == pytest.approx(1, abs=1e-3)

    def test_a_variable_subject_becomes_its_varkey_ref(self):
        x = Variable("x_r")
        x_min = Variable("x_min_r", value=2)
        x_max = Variable("x_max_r", value=1)
        inner = Model(x, [x <= x_max, x >= x_min])
        relaxed = ConstantsRelaxed(inner)
        sol = Model(relaxed.relaxvars.prod(), relaxed).solve(verbosity=0)
        ir = sol.to_ir()
        warns = ir["meta"]["warnings"]["Relaxed Constants"]
        known = set(ir["primal"]) | set(ir["constants"])
        assert warns and all(w["subject"] in known for w in warns)

    def test_a_subjectless_warning_omits_the_field(self):
        x = Variable("x_b")
        sol = Model(1 / x, Bounded([x >= 1])).solve(verbosity=0)
        (warn,) = sol.to_ir()["meta"]["warnings"]["Arbitrarily Bounded Variables"][:1]
        assert "subject" not in warn
        assert "value" not in warn
