"""Tests for the model view, its report renderers, and model.report()"""

import json
from typing import ClassVar

import pytest

import gpkit
from gpkit import (
    Model,
    NomialArray,
    SignomialEquality,
    SignomialsEnabled,
    Var,
    Variable,
    VectorVariable,
)
from gpkit.constraintkey import ConstraintKey
from gpkit.constraints.tight import Tight
from gpkit.display.render import LATEX, render
from gpkit.display.report import (
    _fmt_value,
    _md_var_table,
    render_markdown,
    render_text,
)
from gpkit.display.spelling import unitstr
from gpkit.display.tables import _md_escape
from gpkit.model_view import (
    CGroup,
    ModelView,
    VarEntry,
    _build_constraint_groups,
    _serialize_value,
    model_view,
)
from gpkit.util.small_classes import Quantity
from gpkit.varkey import VarKey


def _all_vars(ir):
    """All VarEntry objects in an IR section (free + fixed)."""
    return ir.free_variables + ir.fixed_variables


def _sections(d):
    "A report dict and every section below it."
    yield d
    for child in d["children"]:
        yield from _sections(child)


def _constraints(d):
    "Every constraint entry in a report dict, root first."
    return [
        c
        for s in _sections(d)
        for g in s["constraint_groups"]
        for c in g["constraints"]
    ]


class _IdChild(Model):
    y_id = Var("-")

    def setup(self):
        return [self.y_id >= 2]


class _IdParent(Model):
    def setup(self):
        x = Variable("x_id")
        self.child = _IdChild()
        return {
            "Sizing": [x >= self.child.y_id],
            "Limits": [x <= 10],
            "Components": [self.child],
        }


class _BareGroupParent(Model):
    "A group whose whole value is one child model, not a list holding it."

    def setup(self):
        self.child = _IdChild()
        return {"Components": self.child}


# ── Dataclass structure ───────────────────────────────────────────────────────


class TestVariableRowsAreJoinable:
    """A report row names its variable the way the IR does (#318).

    A report is naturally built once per model and cached while solves are
    separate; without a key on the row there is nothing to join values back to,
    which is what forced a consumer to rebuild the table from the IR.
    """

    class Mixed(gpkit.Model):
        "A fixed vector, a free vector, and scalars of each kind."

        x = gpkit.Var("m", "free scalar")
        c = gpkit.Var("m", "fixed scalar", value=2.0)

        def setup(self):
            self.q = gpkit.VectorVariable(
                3, "q", "m", "fixed vec", value=[0.1, 0.2, 0.3]
            )
            self.v = gpkit.VectorVariable(3, "v", "m", "free vec")
            self.cost = self.x
            return [self.x >= self.q.sum() + self.v.sum() + self.c]

    def test_entries_carry_their_varkey(self):
        ir = model_view(self.Mixed())
        for entry in _all_vars(ir):
            assert isinstance(entry.key, VarKey)

    def test_a_vector_row_carries_the_veckey(self):
        "Only elements hold solved values, so the row has to say which vector."
        ir = model_view(self.Mixed())
        q = next(e for e in _all_vars(ir) if e.key.name == "q")
        assert q.key.shape == (3,) and q.key.idx is None

    def test_every_row_ref_resolves_in_the_model_ir(self):
        "The join the row exists for: report ref -> to_ir()['variables']."
        model = self.Mixed()
        variables = model.to_ir()["variables"]
        for section in _sections(model.report(fmt="dict")):
            for entry in section["free_variables"] + section["fixed_variables"]:
                assert entry["ref"] in variables

    def test_a_wholly_fixed_vector_is_reported_fixed(self):
        "No substitution sits on the veckey; the kind has to come from elements."
        ir = model_view(self.Mixed())
        assert {e.key.name for e in ir.fixed_variables} == {"c", "q"}
        assert {e.key.name for e in ir.free_variables} == {"x", "v"}

    class PartlyFixed(gpkit.Model):
        "A vector with its last element fixed and the others free."

        def setup(self):
            self.v = gpkit.VectorVariable(3, "v", "N", "load", value={-1: 1})
            self.cost = self.v.sum()
            return [self.v >= gpkit.Variable("c", "N", value=0.5)]

    def test_a_partly_fixed_vector_is_free_with_its_fixed_elements_listed(self):
        "Its free elements are solved, so a fixed row would read their ~0 as data"
        model = self.PartlyFixed()
        view = model_view(model, model.solve(verbosity=0))
        (free,) = [e for e in view.free_variables if e.key.name == "v"]
        assert free.value.tolist() == pytest.approx([0.5, 0.5, 1])
        assert free.sensitivity is None
        (fixed,) = [e for e in view.fixed_variables if e.key.name == "v"]
        assert fixed.key == model.v[2].key
        assert fixed.value == 1
        assert fixed.sensitivity == pytest.approx(0.5, rel=1e-3)  # v[2]/cost

    def test_a_fixed_elements_row_joins_the_model_ir(self):
        model = self.PartlyFixed()
        variables = model.to_ir()["variables"]
        rows = model.report(fmt="dict")["fixed_variables"]
        assert model.v[2].key.ref in [r["ref"] for r in rows]
        assert all(r["ref"] in variables for r in rows)


class TestReportDataclasses:
    """Tests for VarEntry, CGroup, and ModelView dataclasses."""

    def test_var_entry_in_report(self):
        """VarEntry holds name, latex, value, sensitivity, units, label fields."""
        ve = VarEntry(
            key=VarKey(name="x", units="m"),
            name="x",
            latex="x",
            value=3.14,
            sensitivity=0.5,
            units="m",
            label="chord length",
        )
        assert ve.name == "x"
        assert ve.latex == "x"
        assert ve.value == pytest.approx(3.14)
        assert ve.sensitivity == pytest.approx(0.5)
        assert ve.units == "m"
        assert ve.label == "chord length"

    def test_cgroup_in_report(self):
        """CGroup holds raw constraint objects, not pre-rendered strings."""
        x = Variable("x_cg_test_raw")
        c = x >= 1
        cg = CGroup(label="Drag", constraints=[c], keys=[ConstraintKey(name=0)])
        assert cg.label == "Drag"
        assert len(cg.constraints) == 1
        assert not isinstance(cg.constraints[0], str)

    def test_report_section_dataclass(self):
        """ModelView has all required fields."""
        ve = VarEntry(
            key=VarKey(name="x"),
            name="x",
            latex="x",
            value=1.0,
            sensitivity=None,
            units="-",
            label="",
        )
        cg = CGroup(label="", constraints=[], keys=[])
        rs = ModelView(
            title="Wing",
            description="Wing structural model",
            assumptions=["thin airfoil"],
            free_variables=[ve],
            fixed_variables=[],
            constraint_groups=[cg],
            children=[],
        )
        assert rs.title == "Wing"
        assert rs.description == "Wing structural model"
        assert rs.assumptions == ["thin airfoil"]
        assert len(rs.free_variables) == 1
        assert len(rs.fixed_variables) == 0
        assert len(rs.constraint_groups) == 1
        assert not rs.children

    def test_report_section_to_dict(self):
        """ModelView.to_dict() returns a JSON-serializable dict."""
        ve = VarEntry(
            key=VarKey(name="x", units="m"),
            name="x",
            latex="x",
            value=2.0,
            sensitivity=0.1,
            units="m",
            label="span",
        )
        x_test = Variable("x_to_dict_test")
        cg = CGroup(
            label="Aero", constraints=[x_test >= 1], keys=[ConstraintKey(name=0)]
        )
        rs = ModelView(
            title="Fuselage",
            description="fuselage drag model",
            assumptions=[],
            free_variables=[ve],
            fixed_variables=[],
            constraint_groups=[cg],
            children=[],
        )
        d = rs.to_dict()
        assert isinstance(d, dict)
        assert d["title"] == "Fuselage"
        # JSON round-trip
        json_str = json.dumps(d)
        assert isinstance(json_str, str)
        restored = json.loads(json_str)
        assert restored["free_variables"][0]["name"] == "x"
        assert restored["constraint_groups"][0]["label"] == "Aero"

    def test_to_dict_non_constraint_object_in_cgroup(self):
        """to_dict() shows an object render() does not know as its str()."""
        cg = CGroup(
            label="Raw", constraints=[("x", ">=", "1")], keys=[ConstraintKey(name=0)]
        )
        rs = ModelView(
            title="T",
            description="",
            assumptions=[],
            free_variables=[],
            fixed_variables=[],
            constraint_groups=[cg],
            children=[],
        )
        d = rs.to_dict()
        entry = d["constraint_groups"][0]["constraints"][0]
        assert entry["str"] == "('x', '>=', '1')"

    def test_to_dict_constraint_names_abbreviated_by_lineage(self):
        """to_dict() names variables via the section's scope, like the text renderer."""

        class _AbbrParent(Model):
            def setup(self):
                child = _AbbrChild()
                return [child]

        class _AbbrChild(Model):
            def setup(self):
                x = Variable("x_abbr")
                return {"group": [x >= 1]}

        m = _AbbrParent()
        ir = model_view(m)
        child_ir = ir.children[0]
        d = child_ir.to_dict()
        cg = d["constraint_groups"][0]
        # Variable name should not carry the child's own prefix
        assert all("_AbbrChild" not in c["str"] for c in cg["constraints"])


class TestConstraintEntries:
    """A constraint in the report dict is an object: print it, typeset it, join it."""

    def test_constraint_entry_fields(self):
        "Each constraint carries its text, its math, its key, and what it is."
        d = _IdParent().report(fmt="dict")
        entry = d["constraint_groups"][0]["constraints"][0]
        assert set(entry) == {"str", "latex", "expanded", "key", "type"}
        # nothing here has a local name, so the two forms agree
        assert entry["expanded"] == {k: entry[k] for k in ("str", "latex")}
        assert entry["str"] and entry["latex"]
        assert entry["key"] == "_IdParent.Sizing[0]"
        assert entry["type"] == "PosynomialInequality"
        json.dumps(d)

    def test_keys_name_every_constraint_once(self):
        "Every constraint in the model is named, and no name is used twice."
        m = _IdParent()
        refs = [e["key"] for e in _constraints(m.report(fmt="dict"))]
        assert len(refs) == len(list(m.flat()))
        assert len(refs) == len(set(refs))

    def test_keys_join_against_constraint_sensitivities(self):
        "The key a consumer reads is the key that solve's sensitivities use."
        m = _IdParent()
        sol = m.solve(verbosity=0)
        by_key = sol.sens.constraints_by_key
        for entry in _constraints(m.report(sol, fmt="dict")):
            assert entry["key"] in {k.ref for k in by_key}

    def test_latex_names_variables_like_str(self):
        "Both forms come from the section's scope, so they name variables alike."
        m = _IdParent()
        child_ir = model_view(m).children[0]
        raw = [
            render(c, LATEX)
            for cg in child_ir.constraint_groups
            for c in cg.constraints
        ]
        entries = _constraints(m.report(fmt="dict")["children"][0])
        for entry, unscoped in zip(entries, raw, strict=True):
            assert "\\geq" in entry["latex"]  # the LaTeX form, not the text one
            assert "idchild" in unscoped  # unscoped, the name carries its lineage
            assert "idchild" not in entry["latex"]  # scoped, it does not
            assert "IdChild" not in entry["str"]

    def test_type_is_the_one_the_ir_records(self):
        "A constraint's type names its class, the vocabulary to_ir() already uses."
        x, y = Variable("x_sig"), Variable("y_sig")
        z = Variable("z_sig", value=2)
        with SignomialsEnabled():
            m = Model(x, [SignomialEquality(x + y, z), x * y >= 1])
        entries = _constraints(m.report(fmt="dict"))
        assert [e["type"] for e in entries] == [
            "SingleSignomialEquality",
            "PosynomialInequality",
        ]
        constraints = m.to_ir()["constraints"]
        for entry in entries:
            assert entry["type"] == constraints[entry["key"]]["type"]

    def test_a_bare_child_model_in_a_group_stays_the_childs(self):
        """A child model is one item in a group, not a container to walk into.

        Model subclasses list, so a child handed to a group unwrapped used to be
        iterated as a bunch of constraints and counted as the parent's own --
        once here and again in the child's own section.
        """
        m = _BareGroupParent()
        own = [c for cg in _build_constraint_groups(m) for c in cg.constraints]
        assert own == []
        entries = _constraints(m.report(fmt="dict"))
        assert len(entries) == len(list(m.flat()))
        assert len({e["key"] for e in entries}) == len(entries)


# ── model_view() ────────────────────────────────────────────────────────


class TestBuildReportIR:
    """Tests for model_view() tree traversal."""

    def test_model_view_simple(self):
        """model_view(simple_model) returns ModelView with title=class name."""

        class _RSSimple(Model):
            """A simple test model."""

            def setup(self):
                x = Variable("x_rs_simple")
                return [x >= 1]

        m = _RSSimple()
        ir = model_view(m)
        assert isinstance(ir, ModelView)
        assert ir.title == "_RSSimple"
        assert len(_all_vars(ir)) >= 1
        assert not ir.children

    def test_model_view_nested(self):
        """model_view(nested_model) returns ModelView with children."""

        class _RSChild(Model):
            def setup(self):
                x = Variable("x_rs_child")
                return [x >= 1]

        class _RSParent(Model):
            def setup(self):
                child = _RSChild()
                y = Variable("y_rs_parent")
                return [y >= 1, child]

        m = _RSParent()
        ir = model_view(m)
        assert isinstance(ir, ModelView)
        assert ir.title == "_RSParent"
        assert len(ir.children) == 1
        assert ir.children[0].title == "_RSChild"

    def test_model_view_dict_cgroups(self):
        """model_view produces named CGroups when setup() returns a dict."""

        class _RSDict(Model):
            def setup(self):
                x = Variable("x_rsd1")
                y = Variable("y_rsd1")
                return {"Drag": [x >= 1], "Lift": [y >= 1]}

        m = _RSDict()
        ir = model_view(m)
        group_labels = [cg.label for cg in ir.constraint_groups]
        assert "Drag" in group_labels
        assert "Lift" in group_labels

    def test_model_view_dict_cgroups_with_tight(self):
        """dict cgroups with Tight-wrapped list produce leaf CGroup constraints."""

        class _RSDictTight(Model):
            def setup(self):
                x = Variable("x_rsdt")
                y = Variable("y_rsdt")
                return {"Structural": [Tight([x >= 1, y >= x])]}

        m = _RSDictTight()
        ir = model_view(m)
        assert ir.constraint_groups[0].label == "Structural"
        # Tight should be unwrapped: two leaf constraints, not a Tight object
        for c in ir.constraint_groups[0].constraints:
            assert not isinstance(c, Tight), (
                "Tight should be unwrapped into leaf constraints"
            )

    def test_report_md_dict_cgroups_with_tight(self):
        """model.report(fmt='md') with Tight in dict cgroups must not raise."""

        class _MDDictTight(Model):
            def setup(self):
                x = Variable("x_mddt")
                y = Variable("y_mddt")
                return {"Structural": [Tight([x >= 1, y >= x])]}

        m = _MDDictTight()
        # previously raised TypeError: unexpected keyword argument 'aligned'
        result = m.report(fmt="md")
        assert "Structural" in result
        # variable names appear in LaTeX form, e.g. x_{\text{mddt}}
        assert "mddt" in result

    def test_var_entry_uses_pretty_unit_format(self):
        """model_view uses platform-appropriate pretty format in VarEntry.units."""

        class _RSPrettyUnits(Model):
            def setup(self):
                area = Variable("S_pu", "m^2")
                area_min = Variable("S_min_pu", "m^2", value=1)
                return [area >= area_min]

        m = _RSPrettyUnits()
        ir = model_view(m)
        ve = _all_vars(ir)[0]
        area_vk = next(vk for vk in m.own_varkeys if vk.name == "S_pu")
        assert ve.units == unitstr(area_vk)


# ── model.report() entry point ───────────────────────────────────────────────


class TestModelReport:
    """Tests for model.report() entry point."""

    def test_report_dict_json_serializable(self):
        """model.report(fmt='dict') returns a JSON-serializable dict."""

        class _RSReport(Model):
            """Test model for report()."""

            def setup(self):
                x = Variable("x_rsrep")
                return [x >= 1]

        m = _RSReport()
        result = m.report(fmt="dict")
        assert isinstance(result, dict)
        json_str = json.dumps(result)
        assert isinstance(json_str, str)
        assert "title" in result
        assert "free_variables" in result
        assert "fixed_variables" in result
        assert "children" in result

    def test_anonymous_model_skips_model_header(self):
        """Bare Model wrapper: no 'Model' header; children at top heading level."""

        class _AnonChild(Model):
            def setup(self):
                return [Variable("span_anon") >= 1]

        child = _AnonChild()
        m = Model(child.cost, [child])
        # text: no "Model" header line; child class at indent=0
        txt = m.report(fmt="text")
        assert "Model" not in txt
        lines = txt.splitlines()
        child_line = next(ln for ln in lines if "_AnonChild" in ln)
        assert not child_line.startswith(" ")

        # markdown: no "# Model" heading; child at # (level 1)
        md = m.report(fmt="md")
        assert "# Model" not in md
        assert "# _AnonChild" in md

    def test_report_unknown_format_raises(self):
        """model.report(fmt='unknown') raises ValueError."""

        class _RSFmt(Model):
            def setup(self):
                x = Variable("x_rsfmt")
                return [x >= 1]

        m = _RSFmt()
        with pytest.raises(ValueError, match="not yet implemented"):
            m.report(fmt="unknown_format_xyz")


# ── Value / unit contract ─────────────────────────────────────────────────────


class TestValueUnitsContract:
    """_fmt_value and _serialize_value must never emit units; VarEntry.value
    must always be a plain numeric, not a pint Quantity."""

    def test_fmt_value_raises_for_quantity(self):
        """`_fmt_value` must raise TypeError if given a pint Quantity."""
        qty = gpkit.ureg.Quantity(3.0, "day")
        with pytest.raises(TypeError):
            _fmt_value(qty)

    def test_serialize_value_raises_for_quantity(self):
        """`_serialize_value` raises if given a pint Quantity."""
        qty = gpkit.ureg.Quantity(3.0, "day")
        with pytest.raises(TypeError):
            _serialize_value(qty)

    def test_var_entry_value_is_plain_float_after_solve(self):
        """model_view stores plain floats in VarEntry.value, never Quantities."""
        x = Variable("x_plain", "m")
        c = Variable("c_plain", "m", value=2.0)
        m = Model(x, [x >= c])
        sol = m.solve(verbosity=0)
        ir = model_view(m, solution=sol)
        all_ves = _all_vars(ir) + [ve for ch in ir.children for ve in _all_vars(ch)]
        for ve in all_ves:
            assert not isinstance(ve.value, Quantity), (
                f"VarEntry.value for {ve.name!r} is a Quantity; expected plain float"
            )


# ── Text format renderer ─────────────────────────────────────────────────────


class TestRenderText:
    """Tests for render_text() plain-text renderer."""

    def _simple_model_class(self):
        class _TxtSimple(Model):
            """A simple model for text rendering tests."""

            def setup(self):
                x = Variable("x_txt")
                y = Variable("y_txt")
                return [x >= 1, y >= x]

        return _TxtSimple

    def test_report_text_returns_string(self):
        """model.report(fmt='text') returns a non-empty string."""
        m = self._simple_model_class()()
        result = m.report(fmt="text")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_report_text_contains_class_name(self):
        """model.report(fmt='text') contains model class name as section header."""
        m = self._simple_model_class()()
        result = m.report(fmt="text")
        assert "_TxtSimple" in result

    def test_report_text_nested_indentation(self):
        """Nested submodel sections have 2-space indentation."""

        class _TxtChild(Model):
            def setup(self):
                c = Variable("c_txt_nested")
                return [c >= 1]

        class _TxtParent(Model):
            def setup(self):
                child = _TxtChild()
                p = Variable("p_txt_nested")
                return [p >= 1, child]

        m = _TxtParent()
        result = m.report(fmt="text")
        # Child section header should appear indented
        assert "_TxtChild" in result
        # Child section should be indented relative to parent
        split_lines = result.splitlines()
        parent_line = next((ln for ln in split_lines if "_TxtParent" in ln), None)
        child_line = next((ln for ln in split_lines if "_TxtChild" in ln), None)
        assert parent_line is not None
        assert child_line is not None
        assert len(child_line) - len(child_line.lstrip()) >= 2

    def test_report_text_constraint_operator_alignment(self):
        """Constraint block appears in text output."""

        class _TxtConstraints(Model):
            def setup(self):
                x = Variable("x_ca")
                y = Variable("y_ca")
                return [x >= 1, y >= x]

        m = _TxtConstraints()
        result = m.report(fmt="text")
        # Should contain constraint section header
        assert "Constraints" in result
        # Should contain variable names from constraints
        assert "x_ca" in result

    def test_report_section_order_text(self):
        """Constraints appear before Optimized/Fixed Variables in text output."""

        class _OrderM(Model):
            def setup(self):
                x = Variable("x_ord_t")
                x_max = Variable("x_ord_max", value=10)
                return [x >= 2, x <= x_max]

        m = _OrderM()
        sol = m.solve(verbosity=0)
        result = m.report(solution=sol, fmt="text")
        assert result.index("Constraints") < result.index("Optimized Variables")
        assert result.index("Optimized Variables") < result.index("Fixed Variables")

    def test_report_section_order_markdown(self):
        """Constraints appear before Optimized/Fixed Variables in markdown output."""

        class _OrderMd(Model):
            def setup(self):
                x = Variable("x_ord_md")
                x_max = Variable("x_ord_md_max", value=10)
                return [x >= 2, x <= x_max]

        m = _OrderMd()
        sol = m.solve(verbosity=0)
        result = m.report(solution=sol, fmt="md")
        assert result.index("Constraints") < result.index("Optimized Variables")
        assert result.index("Optimized Variables") < result.index("Fixed Variables")

    def test_report_text_with_solution(self):
        """model.report(solution=sol, fmt='text') includes variable values."""

        class _TxtSolM(Model):
            def setup(self):
                x = Variable("x_tsol_t1")
                x_max = Variable("x_tsol_max", value=10)
                return [x >= 2, x <= x_max]

        m = _TxtSolM()
        sol = m.solve(verbosity=0)
        result = m.report(solution=sol, fmt="text")
        assert isinstance(result, str)
        assert "x_tsol" in result

    def test_render_text_direct(self):
        """render_text(ir) returns hierarchical text from a ModelView IR."""
        ve = VarEntry(
            key=VarKey(name="x", units="m"),
            name="x",
            latex="x",
            value=1.0,
            sensitivity=None,
            units="m",
            label="span",
        )
        cg = CGroup(label="Load", constraints=[], keys=[])
        ir = ModelView(
            title="Wing",
            description="Wing model",
            assumptions=["thin airfoil"],
            free_variables=[ve],
            fixed_variables=[],
            constraint_groups=[cg],
            children=[],
        )
        out = render_text(ir)
        assert isinstance(out, str)
        assert "Wing" in out
        assert "thin airfoil" in out
        assert "x" in out

    def test_render_text_assumptions_present(self):
        """render_text includes assumptions section when present."""
        ir = ModelView(
            title="Aircraft",
            description="",
            assumptions=["steady level flight", "rigid structure"],
            free_variables=[],
            fixed_variables=[],
            constraint_groups=[],
            children=[],
        )
        out = render_text(ir)
        assert "steady level flight" in out
        assert "rigid structure" in out


# ── Markdown format renderer ──────────────────────────────────────────────────


class TestRenderMarkdown:
    """Tests for render_markdown() markdown renderer."""

    def _simple_model_class(self):
        class _MdSimple(Model):
            """A simple model for markdown rendering tests."""

            def setup(self):
                x = Variable("x_md")
                y = Variable("y_md")
                return [x >= 1, y >= x]

        return _MdSimple

    def test_report_md_returns_string(self):
        """model.report(fmt='md') returns a non-empty string."""
        m = self._simple_model_class()()
        result = m.report(fmt="md")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_report_md_contains_h1_header(self):
        """model.report(fmt='md') contains '# ' header for top-level model."""
        m = self._simple_model_class()()
        result = m.report(fmt="md")
        assert "# _MdSimple" in result

    def test_report_md_variable_latex(self):
        """Markdown report contains $ delimiters around variable LaTeX."""
        m = self._simple_model_class()()
        result = m.report(fmt="md")
        # Should contain at least one $...$ for a variable
        assert "$" in result

    def test_report_md_pipe_table_header(self):
        """Markdown variable section contains pipe-table headers."""
        m = self._simple_model_class()()
        result = m.report(fmt="md")
        assert "| Variable" in result
        assert "Value" in result
        assert "Units" in result

    def test_report_md_nested_h2_header(self):
        """Nested submodels use ## header in markdown output."""

        class _MdChild(Model):
            def setup(self):
                c = Variable("c_md_nested")
                return [c >= 1]

        class _MdParent(Model):
            def setup(self):
                child = _MdChild()
                p = Variable("p_md_nested")
                return [p >= 1, child]

        m = _MdParent()
        result = m.report(fmt="md")
        assert "# _MdParent" in result
        assert "## _MdParent._MdChild" in result

    def test_report_md_with_solution(self):
        """model.report(solution=sol, fmt='md') puts variable values in pipe table."""

        class _MdSolM(Model):
            def setup(self):
                x = Variable("x_mdsol_t1")
                x_max = Variable("x_mdsol_max", value=10)
                return [x >= 3, x <= x_max]

        m = _MdSolM()
        sol = m.solve(verbosity=0)
        result = m.report(solution=sol, fmt="md")
        assert isinstance(result, str)
        assert "|" in result  # pipe table from variable table

    def test_render_markdown_direct(self):
        """render_markdown(ir) returns markdown from a ModelView IR."""
        ve = VarEntry(
            key=VarKey(name="x", units="m"),
            name="x",
            latex="x",
            value=2.0,
            sensitivity=0.5,
            units="m",
            label="span",
        )
        cg = CGroup(label="Aero", constraints=[], keys=[])
        ir = ModelView(
            title="Fuselage",
            description="Fuselage drag model",
            assumptions=[],
            free_variables=[ve],
            fixed_variables=[],
            constraint_groups=[cg],
            children=[],
        )
        out = render_markdown(ir)
        assert isinstance(out, str)
        assert "# Fuselage" in out
        assert "|" in out  # pipe table

    def test_render_markdown_description(self):
        """render_markdown includes description text when present."""
        ir = ModelView(
            title="Propulsion",
            description="Turbofan engine sizing",
            assumptions=[],
            free_variables=[],
            fixed_variables=[],
            constraint_groups=[],
            children=[],
        )
        out = render_markdown(ir)
        assert "Turbofan engine sizing" in out

    def test_render_markdown_assumptions(self):
        """render_markdown formats assumptions as bold assumption block."""
        ir = ModelView(
            title="Structural",
            description="",
            assumptions=["beam theory", "isotropic material"],
            free_variables=[],
            fixed_variables=[],
            constraint_groups=[],
            children=[],
        )
        out = render_markdown(ir)
        assert "beam theory" in out
        assert "isotropic material" in out

    def test_md_escape_special_characters(self):
        """_md_escape backslash-escapes markdown-special characters."""
        assert _md_escape("C_L") == r"C\_L"
        assert _md_escape("a*b") == r"a\*b"
        assert _md_escape("col|sep") == r"col\|sep"
        assert _md_escape("no specials") == "no specials"
        assert _md_escape("a_b*c|d") == r"a\_b\*c\|d"
        assert _md_escape("~95% TD") == r"\~95\% TD"

    def test_md_var_table_unit_caret_escaped(self):
        """Units with ASCII ^ are escaped so pandoc does not treat them as superscript.

        pandoc's superscript extension turns ^text^ into <sup>text</sup>, so a
        unit string like 'km^2/s^2' in a pipe-table cell renders as
        km<sup>2/s</sup>2 in HTML.  The fix escapes ^ to \\^ so it is literal.
        """
        ve = VarEntry(
            key=VarKey(name="v", units="km^2/s^2"),
            name="v",
            latex="v",
            value=1.0,
            sensitivity=None,
            units="km^2/s^2",
            label="specific energy",
        )
        lines = _md_var_table([ve])
        table_str = "\n".join(lines)
        assert r"km\^2/s\^2" in table_str  # caret must be escaped
        assert "km^2/s^2" not in table_str  # raw unescaped caret must not appear


# ── Tests moved from test_model.py (cgroups + description) ──────────────────


class TestCGroups:
    """Tests for cgroups populated from dict-returning setup() methods."""

    def test_cgroups_from_dict_setup(self):
        """setup() returning a dict populates cgroups with the same mapping."""

        class _CGDictModel(Model):
            def setup(self):
                x = Variable("x_cgd")
                y = Variable("y_cgd")
                c1 = x >= 1
                c2 = y >= 1
                c3 = x * y >= 2
                return {"Drag": [c1, c2], "Lift": [c3]}

        m = _CGDictModel()
        assert m.cgroups is not None
        assert set(m.cgroups.keys()) == {"Drag", "Lift"}
        assert len(m.cgroups["Drag"]) == 2
        assert len(m.cgroups["Lift"]) == 1

    def test_cgroups_none_for_list_setup(self):
        """setup() returning a list leaves cgroups as None (not an empty dict)."""

        class _CGListModel(Model):
            def setup(self):
                x = Variable("x_cgl")
                return [x >= 1]

        m = _CGListModel()
        assert m.cgroups is None

    def test_scan_for_children_dict(self):
        """setup() returning a dict with child Models registers them in _children."""

        class _CGChild(Model):
            def setup(self):
                x = Variable("x_cgchild")
                return [x >= 1]

        class _CGParent(Model):
            def setup(self):
                child = _CGChild()
                y = Variable("y_cgpar")
                return {"Group": [child, y >= 1]}

        m = _CGParent()
        assert len(m.submodels) == 1
        assert isinstance(m.submodels[0], _CGChild)


class TestModelDescription:
    """Tests for Model.description() classmethod."""

    def test_model_description_explicit(self):
        """Model with explicit description() classmethod returns that dict."""

        class _DescExplicit(Model):
            def setup(self):
                x = Variable("x_desc_exp")
                return [x >= 1]

            @classmethod
            def description(cls):
                return {
                    "summary": "A test model with drag and lift.",
                    "assumptions": ["incompressible flow", "steady state"],
                    "references": ["Anderson 2001"],
                }

        d = _DescExplicit.description()
        assert d["summary"] == "A test model with drag and lift."
        assert "incompressible flow" in d["assumptions"]
        assert len(d["references"]) == 1

    def test_model_description_docstring_fallback(self):
        """Model with a docstring returns it as the description summary."""

        class _DescDocstring(Model):
            """Wing structural model with spar and skin."""

            def setup(self):
                x = Variable("x_desc_doc")
                return [x >= 1]

        d = _DescDocstring.description()
        assert d["summary"] == "Wing structural model with spar and skin."
        assert not d["assumptions"]
        assert not d["references"]

    def test_model_description_none(self):
        """Model without a docstring returns an empty summary."""

        class _DescNone(Model):
            def setup(self):
                x = Variable("x_desc_none")
                return [x >= 1]

        d = _DescNone.description()
        # May pick up Model base class docstring; just check required keys exist
        assert "summary" in d
        assert "assumptions" in d
        assert "references" in d
        assert isinstance(d["assumptions"], list)
        assert isinstance(d["references"], list)

    def test_model_description_class_attrs(self):
        """Class-attr assumptions/references are included via description()."""

        class _DescAttrs(Model):
            """Aerodynamics model."""

            assumptions: ClassVar = ["incompressible flow", "steady state"]
            references: ClassVar = ["Anderson 2001"]

            def setup(self):
                x = Variable("x_desc_attrs")
                return [x >= 1]

        d = _DescAttrs.description()
        assert d["summary"] == "Aerodynamics model."
        assert d["assumptions"] == ["incompressible flow", "steady state"]
        assert d["references"] == ["Anderson 2001"]


class TestDisplayOrderStability:
    "Variable ordering in a report must not depend on set iteration order."

    def test_same_named_foreign_vars_sort_by_ref(self):
        """Foreign variables sharing a short name get a deterministic order.

        Sorting by v.name alone left ties to be broken by the iteration order
        of the extra_vks set, which varies between interpreter runs, so
        report output was not reproducible.
        """

        class Leg(Model):
            def setup(self):
                self.W = Variable("W", "N")
                return [self.W >= 1 * gpkit.ureg.N]

        class Rig(Model):
            def setup(self):
                self.left = Leg()
                self.right = Leg()
                total = Variable("total", "N")
                self.cost = total
                return [self.left, self.right, total >= self.left.W + self.right.W]

        ir = model_view(Rig())
        foreign = [v.name for v in ir.free_variables if "." in v.name]
        assert foreign == sorted(foreign, key=lambda n: n), (
            f"foreign vars not in a stable order: {foreign}"
        )
        assert len(foreign) == 2, f"expected two same-named foreign vars, got {foreign}"


class TestVectorRendering:
    """Vector variables in constraints, across text and latex."""

    @staticmethod
    def _model():
        class Spar(Model):
            def setup(self):
                self.c = VectorVariable(3, "c", "m", "chord")
                self.t = Variable("t", "m")
                return [self.t >= 0.1 * self.c[0], self.c[1] >= self.c[2]]

        return Spar()

    def test_text_indexes_with_brackets(self):
        text = self._model().report(fmt="text")
        assert "t ≥ 0.1⋅c[0]" in text
        assert "c[1] ≥ c[2]" in text

    def test_whole_vector_shows_a_slice_in_its_table_row(self):
        entries = model_view(self._model()).free_variables
        assert [v.name for v in entries if v.name.startswith("c")] == ["c[:]"]

    def test_latex_element_index_ends_the_subscript(self):
        """An element sets as {c}_{1}, not as a bracketed index in math mode."""
        md = self._model().report(fmt="md")
        assert r"{c}_{1} &\geq {c}_{2}" in md
        assert "c[1]" not in md, "raw brackets leaked into latex"

    def test_latex_whole_vector_is_bold(self):
        md = self._model().report(fmt="md")
        assert r"$\boldsymbol{c}$" in md


class TestVectorConstraintRows:
    """A vector constraint is one row, naming the elements the solution keys by.

    The solution IR carries a sensitivity per element, as it carries a value per
    element of a vector variable, so the row says which keys are its own.
    """

    @pytest.fixture(name="m")
    def fixture_m(self):
        q = VectorVariable(3, "q", "m")
        c = VectorVariable(3, "c", "m", value=[1, 2, 3])
        W = Variable("W", "m")
        return Model(W, [W >= q.sum(), q >= c])

    def test_is_one_row(self, m):
        entries = _constraints(m.report(fmt="dict"))
        assert [e["key"] for e in entries] == ["[0]", "[1]#3"]
        assert entries[1]["type"] == "ArrayConstraint"

    def test_names_its_elements_in_idx_order(self, m):
        scalar, vector = _constraints(m.report(fmt="dict"))
        assert vector["element_keys"] == ["[1][0]#3", "[1][1]#3", "[1][2]#3"]
        assert "element_keys" not in scalar

    def test_its_element_keys_join_the_solution(self, m):
        (_, vector) = _constraints(m.report(fmt="dict"))
        senss = m.solve(verbosity=0).to_ir()["sensitivities"]["constraints"]
        assert all(key in senss for key in vector["element_keys"])

    def test_its_latex_is_the_relation_as_written(self):
        "Typeset from the written expression, as str is, not from each element."
        q, x = VectorVariable(3, "q"), VectorVariable(3, "x")
        m = Model(q.sum(), [q >= x + x**2 / 2, x >= 1])
        (vector, _) = _constraints(m.report(fmt="dict"))
        assert vector["latex"] == (
            r"\boldsymbol{q} \geq \boldsymbol{x} + \frac{\boldsymbol{x}^{2}}{2}"
        )

    def test_one_never_written_as_a_vector_is_its_elements(self):
        "An array assembled element by element has no vector form to show."
        q, x, y = VectorVariable(2, "q"), Variable("x"), Variable("y")
        m = Model(q.sum(), [q >= 2 * NomialArray([x**0.5, y**0.5]), x >= 1, y >= 1])
        rows = _constraints(m.report(fmt="dict"))[:2]
        assert [r["str"] for r in rows] == ["q[0] ≥ 2⋅x^0.5", "q[1] ≥ 2⋅y^0.5"]
        assert [r["key"] for r in rows] == ["[0][0]#2", "[0][1]#2"]
        assert all("element_keys" not in r for r in rows)
