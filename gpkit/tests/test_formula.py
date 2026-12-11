"Tests for Formula: a computed value written as an expression tree."

import numpy as np
import pytest

from gpkit import Model, Variable, VectorVariable, ureg
from gpkit.ast_nodes import (
    ConstNode,
    ExprNode,
    Formula,
    VarNode,
    ast_from_ir,
    evaluate,
)
from gpkit.display.render import LATEX, TEXT, TOML, render_ast


def var(v):
    return VarNode(v.key.ref)


def op(name, *children):
    return ExprNode(name, children)


class Heater(Model):
    "dT = T_hot - T_cold, and g = sqrt(dT*T_hot) computed from it"

    def setup(self):
        self.T_hot = T_hot = Variable("T_hot", "K", value=300)
        T_cold = Variable("T_cold", "K", value=290)
        dT = Variable("dT", "K", value=Formula(op("sub", var(T_hot), var(T_cold))))
        g = Variable(
            "g", "K", value=Formula(op("sqrt", op("mul", var(dT), var(T_hot))))
        )
        h, P = Variable("h", "W/K", value=2), Variable("P", "W")
        self.cost = P
        return [P >= h * dT, P >= 0.1 * h * g]


class TestEvaluate:
    "Every op, on numbers and quantities alike"

    @pytest.mark.parametrize(
        "tree, value",
        [
            (op("sub", ConstNode(5), ConstNode(2)), 3),
            (op("pow", ConstNode(2), 3), 8),
            (op("sqrt", ConstNode(16)), 4),
            (op("exp", op("log", ConstNode(3))), 3),
            (op("cos", ConstNode(0)), 1),
            (op("sin", ConstNode(0)), 0),
            (op("sum", op("diff", VarNode("v"))), 5),
            (op("index", VarNode("v"), 1), 2),
            (op("prod", VarNode("v")), 12),
        ],
    )
    def test_op(self, tree, value):
        assert evaluate(tree, {"v": np.array([1, 2, 6])}.get) == pytest.approx(value)

    def test_units_carry_through(self):
        tree = op("sub", VarNode("a"), VarNode("b"))
        read = {"a": 1 * ureg.m, "b": 20 * ureg.cm}.get
        assert evaluate(tree, read) == 0.8 * ureg.m


class TestSolve:
    def test_chained_values_and_exact_sensitivities(self):
        sol = Heater().solve(verbosity=0)
        assert sol.cost.magnitude == pytest.approx(20)
        sens = {vk.name: s for vk, s in sol.sens.variables.items()}
        # P = h*(T_hot - T_cold): dlog P/dlog T_hot = 300/10, T_cold -290/10
        assert sens["T_hot"] == pytest.approx(30, rel=1e-6)
        assert sens["T_cold"] == pytest.approx(-29, rel=1e-6)

    def test_a_vector_value_is_one_formula(self):
        class Rod(Model):
            "segment lengths L between stations x"

            def setup(self):
                x = VectorVariable(3, "x", "m", value=[1, 2, 4])
                L = VectorVariable(2, "L", "m", value=Formula(op("diff", var(x))))
                self.cost = y = Variable("y", "m")
                return [y >= L.sum()]

        assert Rod().solve(verbosity=0).cost.magnitude == pytest.approx(3)

    @pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt")  # g first
    @pytest.mark.parametrize("T_cold", [310, 300])
    def test_a_value_must_be_positive(self, T_cold):
        m = Heater()
        m.substitutions["T_cold"] = T_cold
        with pytest.raises(ValueError, match="kelvin, which isn't positive"):
            m.solve(verbosity=0)


class TestShown:
    def test_ir_carries_the_formula(self):
        g = Heater().to_ir()["variables"]["Heater.g"]
        assert g["kind"] == "computed"
        tree = ast_from_ir(g["formula"])
        assert (
            render_ast(tree, TEXT, lambda ref: ref.split(".")[-1]) == "sqrt(dT⋅T_hot)"
        )

    @pytest.mark.parametrize(
        "fmt, text",
        [
            (TEXT, "exp(a - (b + c))⋅sqrt(b)"),
            (LATEX, r"\exp\left(a - \left(b + c\right)\right) \sqrt{b}"),
            (TOML, "exp(a - (b + c))*sqrt(b)"),
        ],
    )
    def test_render(self, fmt, text):
        a, b, c = VarNode("a"), VarNode("b"), VarNode("c")
        tree = op("mul", op("exp", op("sub", a, op("add", b, c))), op("sqrt", b))
        assert render_ast(tree, fmt, str) == text
