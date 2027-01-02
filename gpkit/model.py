"Implements Model"

import json
from time import time

import numpy as np

from .breakdowns import Breakdowns
from .budgets import build_budget
from .constraints.costed import CostedConstraintSet
from .constraints.set import (
    build_model_tree,
    constraint_keys,
    fixed_values,
    solver_constraints,
    written_keyed_constraints,
)
from .display import tables
from .display.report import render_report
from .exceptions import (
    AmbiguousVariable,
    Infeasible,
    InvalidGPConstraint,
    VariableNotFound,
)
from .ir import IR_VERSION
from .model_view import model_view
from .nomials import Monomial, NomialArray, Variable
from .nomials.substitution import is_computed
from .programs.gp import GeometricProgram
from .programs.prog_factories import progify, solvify
from .programs.sgp import SequentialGeometricProgram, local_gp
from .solutions import Sweep
from .tools.autosweep import autosweep_1d
from .util.globals import NamedVariables, Vectorize
from .var import Var
from .varinfo import classify_variables
from .varmap import FrozenVarSet, Substitutions


class Model(CostedConstraintSet):
    # Model carries GP state (cost, lineage, own_varkeys, computed),
    # tree state (_children, _child_attrs), and report state (cgroups,
    # vectorized_block). Tracked in github.com/beautifulmachines/gpkit-core/issues/172.
    """Symbolic representation of an optimization problem.

    The Model class is used both directly to create models with constants and
    sweeps, and indirectly inherited to create custom model classes.

    Arguments
    ---------
    cost : Posynomial (optional)
        Defaults to `Monomial(1)`.

    constraints : ConstraintSet or list of constraints (optional)
        Defaults to an empty list.

    substitutions : dict (optional)
        This dictionary will be substituted into the problem before solving.
        A value may be a function computing it from the other fixed values.

    Attributes with side effects
    ----------------------------
    `program` is set during a solve
    `solution` is set at the end of a solve
    """

    program = None
    solution = None
    computed = None  # dict of {VarKey: fn(solution) -> value} for post-solve
    # A root built from GPM: its IR's gpm section and each tree node's additions,
    # as JSON text, so the stored form can't be edited and is valid JSON
    _gpm_source = None
    _gpm_files = None  # a root built from GPM: where each file was read, by its name
    # What a GPM node's report section shows of its source, as _Scope.write gives it
    _local, _written, _formulas = (), None, {}
    _is_model_subclass = False  # True for any subclass; False for bare Model

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._is_model_subclass = True
        cls._own_var_fields = tuple(
            v for v in cls.__dict__.values() if isinstance(v, Var)
        )

    @classmethod
    def default(cls):
        """Return a ready-to-solve instance (assumes cost set; all Vars bounded)."""
        return cls()

    def is_gp(self):
        """Return True if the model contains no signomial constraints."""
        return not any(hasattr(cs, "as_gpconstr") for cs in self.flat())

    def __init__(self, cost=None, constraints=None, *args, **kwargs):
        setup_vars = None
        substitutions = kwargs.pop("substitutions", None)  # reserved keyword
        # True if created inside a Vectorize context — report uses this to
        # collapse N same-type sibling sections into one labeled section.
        self.vectorized_block = bool(Vectorize.vectorization)
        # Initialize _children and _child_attrs unconditionally so that flat
        # Model(cost, constraints) calls also have the attribute (empty list).
        self._children = []
        self._child_attrs = {}

        # Collect direct child Model instances from a constraints structure.
        # Recurse into lists and dicts but NOT into arbitrary ConstraintSet
        # instances — only direct Model instances count.
        def _scan_for_children(items):
            if isinstance(items, Model):
                if not any(items is child for child in self._children):
                    self._children.append(items)
            elif isinstance(items, dict):
                for item in items.values():
                    _scan_for_children(item)
            elif isinstance(items, (list, tuple)):
                for item in items:
                    _scan_for_children(item)

        if self._is_model_subclass:
            self.cost = None
            # lineage holds the (name, num) environment a model was created in,
            # including its own (name, num), and those of models above it
            with NamedVariables(self.__class__.__name__) as (self.lineage, setup_vars):
                self._instantiate_var_descriptors()
                constraints, setup_subs = self._run_setup(
                    cost, constraints, args, kwargs
                )
                if setup_subs is not None:
                    substitutions = setup_subs
            cost = self.cost
            # Named constraint groups from dict setup(); None for list setup().
            # Use `is None` checks — empty dict is a valid groups map.
            # Values are normalized to lists. Exact type, not isinstance: a
            # Model is a list subclass, but one handed to a group is one item.
            if isinstance(constraints, dict):
                self.cgroups = {
                    label: list(items) if type(items) in (list, tuple) else [items]
                    for label, items in constraints.items()
                }
            else:
                self.cgroups = None
            _scan_for_children(constraints)
            # Map attribute names to child models (for get_var() path resolution)
            for attr_name, val in list(self.__dict__.items()):
                if isinstance(val, Model) and any(
                    val is child for child in self._children
                ):
                    self._child_attrs[attr_name] = val
        else:
            if args and not substitutions:
                # backwards compatibility: substitutions as third argument
                (substitutions,) = args
            self.cgroups = None
            _scan_for_children(constraints or [])

        self._check_tree()
        cost = cost or Monomial(1)
        constraints = constraints or []
        if setup_vars:
            # add all the vars created in .setup to the Model's varkeys
            # even if they aren't used in any constraints
            self.own_varkeys = FrozenVarSet(v.key for v in setup_vars)
        CostedConstraintSet.__init__(self, cost, constraints, substitutions)
        self.computed = {}  # {VarKey: fn(solution)} for post-solve computation

    @classmethod
    def _node(cls, lineage, groups, children, own_varkeys, *, cost=None):
        """A model node built from explicit parts, without setup().

        groups maps each group's label ("" for none) to {name: constraint};
        children maps each child's name to its node.  What a model language
        lowers to; cls carries the node's class name and description.
        """
        node = cls.__new__(cls)
        node.lineage, node.cgroups = lineage, groups
        node._child_attrs = dict(children)
        node._children = list(children.values())
        node.own_varkeys = FrozenVarSet(own_varkeys)
        node.vectorized_block, node.computed = False, {}
        constraints = [c for group in groups.values() for c in group.values()]
        CostedConstraintSet.__init__(
            node, cost or Monomial(1), [*constraints, *node._children]
        )
        return node

    def process_result(self, result):
        "Evaluate computed variables and add to result.primal"
        super().process_result(result)
        for var, fn in self.computed.items():
            key = getattr(var, "key", var)
            result.primal[key] = fn(result)

    def _run_setup(self, cost, constraints, args, kwargs):
        "Pass the constructor's arguments to setup(); return its constraints and subs."
        args = tuple(a for a in [cost, constraints] if a is not None) + args
        if not hasattr(self, "setup"):
            if args or kwargs:
                raise TypeError(
                    f"{self.__class__.__name__} has no setup() to take"
                    " arguments; build Model(cost, constraints) instead"
                )
            return [], None
        cs = self.setup(*args, **kwargs)
        if isinstance(cs, tuple) and len(cs) == 2 and isinstance(cs[1], dict):
            return cs
        return cs or [], None

    def _instantiate_var_descriptors(self):
        """Create Var descriptor fields on self before setup() runs."""
        seen = set()
        for klass in type(self).__mro__:
            for var in getattr(klass, "_own_var_fields", ()):
                if var.name not in seen:
                    seen.add(var.name)
                    var.create(self)

    @property
    def submodels(self):
        """Direct child models in setup() definition order."""
        return list(self._children)

    @property
    def is_anonymous(self):
        "Whether this is a bare Model(cost, constraints), not a named subclass."
        return type(self) is Model

    def walk(self):
        """Yield this model and all its descendants, depth-first."""
        yield self
        for child in self._children:
            yield from child.walk()

    def _check_tree(self):
        """Raise if a Model includes one it didn't create, or two share a lineage.

        A part's lineage is its creator's plus one entry. A bare Model() has no
        lineage, so its parts are checked against its nearest named ancestor.
        Runs only for the outermost model, whose walk covers the whole tree.
        """
        if NamedVariables.lineage:
            return
        seen = {}

        def visit(model, owner):
            lineage = getattr(model, "lineage", None)
            if lineage:
                if lineage[:-1] != getattr(owner, "lineage", ()):
                    includer = (
                        "The top level" if owner is None else type(owner).__name__
                    )
                    raise ValueError(
                        f"{includer} includes {type(model).__name__}, which it "
                        "didn't create. Include a model only where it's "
                        "created, and elsewhere use its variables."
                    )
                prior = seen.get(lineage)
                if prior is not None and prior is not model:
                    raise ValueError(
                        f"{type(prior).__name__} and {type(model).__name__} "
                        f"are distinct instances with the same lineage {lineage!r}. "
                        "Build differing instances as siblings inside one parent's "
                        "setup() instead, e.g. self.left = Wing(...); "
                        "self.right = Wing(...)."
                    )
                seen[lineage] = model
            for child in model._children:
                visit(child, model if lineage else owner)

        visit(self, None)

    @classmethod
    def description(cls):
        """Return model description metadata.

        Returns a dict with keys: summary (str), assumptions (list[str]),
        references (list[str]).  Override in subclasses to provide structured
        descriptions.  The base implementation falls back to the class docstring
        for the summary field.
        """
        return {
            "summary": (cls.__doc__ or "").strip(),
            "assumptions": list(getattr(cls, "assumptions", [])),
            "references": list(getattr(cls, "references", [])),
        }

    def get_var(self, path: str):
        """Resolve a dotted path to a Variable, or to an array of them if it passes
        through an array of submodels: points.pump.P is P in each of points.

        Parameters
        ----------
        path : str
            Dotted path using setup() attribute names, e.g. "wing.S" or "S".
            The first segment is an attribute name set via self.wing = Wing()
            in setup(). The last segment is a variable name.

        Returns
        -------
        Variable or NomialArray
            The Variable at the resolved path. Across an array, the variables in index
            order, the array's axis first.

        Raises
        ------
        VariableNotFound
            If no child matches the first segment, or no variable matches the leaf.
        AmbiguousVariable
            If multiple variables match the leaf name in this model's own_varkeys.
        """
        parts = path.split(".")
        if len(parts) == 1:
            # Leaf: resolve in this model's own own_varkeys only
            name = parts[0]
            matches = self.varkeys.by_name(name) & self.own_varkeys
            if not matches:
                # VectorVariable fallback: varkeys.by_name(name) returns the
                # veckey (not element keys), so the intersection with
                # own_varkeys (which contains only element keys) is empty.
                # Collect all element VarKeys whose veckey shares the name.
                vec_element_matches = {
                    vk
                    for vk in self.own_varkeys
                    if getattr(getattr(vk, "veckey", None), "name", None) == name
                }
                if vec_element_matches:
                    # Delegate to _choosevar which handles NomialArray assembly.
                    # Use vec_element_matches (scoped to own_varkeys) rather
                    # than varkeys.keys(name) which would include child models.
                    return self._choosevar(name, list(vec_element_matches))
            if not matches:
                cls = self.__class__.__name__
                raise VariableNotFound(
                    f"No variable '{name}' in {cls}. "
                    f"Variables: {sorted(vk.name for vk in self.own_varkeys)}"
                )
            if len(matches) > 1:
                cls = self.__class__.__name__
                raise AmbiguousVariable(
                    f"'{name}' is ambiguous in {cls}: "
                    f"{sorted(str(vk) for vk in matches)}"
                )
            return Variable(next(iter(matches)))
        # Dotted path: first segment is child attribute name
        head, rest = parts[0], ".".join(parts[1:])
        elements = []
        while (element := f"{head}[{len(elements)}]") in self._child_attrs:
            elements.append(self._child_attrs[element].get_var(rest))
        if elements:
            if len({np.shape(v) for v in elements}) > 1:
                raise ValueError(
                    f"{rest} has a different shape in each of {head}: "
                    f"read one at a time, as in {head}[0].{rest}"
                )
            return NomialArray(elements)
        if head not in self._child_attrs:
            cls = self.__class__.__name__
            available = sorted(self._child_attrs.keys())
            raise VariableNotFound(
                f"No child attribute '{head}' in {cls}. Available children: {available}"
            )
        return self._child_attrs[head].get_var(rest)

    def to_ir(self):
        """Serialize this Model to a complete IR document dict.

        Each variable states its `kind`; a reader should not infer free-vs-fixed
        from `substitutions`, because a vector's substitutions sit on its elements
        and never on its veckey, so a wholly fixed vector has no entry of its own.
        """
        fixed = fixed_values(self)
        variables = self.vks.to_ir()
        for info in classify_variables(self.vks, fixed):
            variables[info.key.ref]["kind"] = info.kind.value

        # Serialize cost
        cost_ir = self.cost.to_ir()

        constraints_ir = {}
        for _, key, c in written_keyed_constraints(self):
            # one gpkit cannot write down (a user's class with only as_gpconstr,
            # say) still has an entry, naming its type
            written = c.to_ir() if hasattr(c, "to_ir") else {"type": type(c).__name__}
            constraints_ir[key.ref] = {**written, **key.to_ir()}
            for idx, element in solver_constraints(c):
                if idx is None:
                    continue
                # a vector constraint's elements: the relations the solver gets
                element_key = key.element(idx)
                constraints_ir[element_key.ref] = {
                    **element.to_ir(),
                    **element_key.to_ir(),
                }

        # Serialize what's fixed; computed values get null
        subs_ir = {}
        for vk, val in fixed.items():
            if is_computed(val):
                subs_ir[vk.ref] = None
                continue
            subs_ir[vk.ref] = float(val)

        ir = {
            "gpkit_ir_version": IR_VERSION,
            "variables": variables,
            "cost": cost_ir,
            "constraints": constraints_ir,
        }
        if subs_ir:
            ir["substitutions"] = subs_ir

        # Phase 5: structural metadata for nested/composable models
        additions = {}
        if self._gpm_source is not None:  # read anew: each document its own
            ir["gpm"], additions = json.loads(self._gpm_source)
        ir["model_tree"] = build_model_tree(self, additions)

        if self.margin_objective is not None:
            mo = self.margin_objective  # its minus is the cost above
            ir["margin_objective"] = {"name": mo.name, "plus_var": mo.plus_var.ref}

        return ir

    @classmethod
    def report_preamble(cls) -> str:
        """Return optional markdown prose prepended before this model's report section.

        Override in Model subclasses to attach section-specific context to a
        specific part of a hierarchical report.  The returned string is placed
        before the section heading (and before the model's description/variables
        tables).

        Example::

            class Wing(Model):
                @classmethod
                def report_preamble(cls):
                    return "This section covers aerodynamic and structural wing sizing."

        """
        return ""

    def report(self, solution=None, fmt="text", front_matter="", toc=False):
        """Build a hierarchical report for this model.

        Parameters
        ----------
        solution : Solution, optional
            If provided, variable tables include solved values and sensitivities.
        fmt : str
            Output format: "dict", "text", "md", or "latex".
        front_matter : str, optional
            Raw text/markdown prepended before the entire report (before the
            root model's heading).
        toc : bool, optional
            If True, a table-of-contents marker is inserted (Markdown only).
        """
        view = model_view(self, solution=solution)
        return render_report(view, fmt=fmt, front_matter=front_matter, toc=toc)

    def table(self, solution, fmt="text", **kwargs):
        """A table of solution, with what only this model can say about it.

        A solution holds values and sensitivities; the cost expression and the
        constraints those sensitivities belong to are this model's.  Takes a
        Solution or a Sweep.  As markdown (fmt="md") it is the sections only:
        the breakdowns are text art, kept only until budgets replace them.
        """
        if fmt != "text" or "tables" in kwargs or isinstance(solution, Sweep):
            return tables.table(solution, model=self, fmt=fmt, **kwargs)
        bds = Breakdowns(self, solution)
        lines = bds.lines("cost") + bds.lines("model sensitivities") + [""]
        if solution.derived is not None:
            lines.append(solution.derived.table())
        table = tables.table(solution, model=self, **kwargs)
        return "\n".join(lines) + table

    def diff(self, solution, baseline, **kwargs):
        """A text table of how solution differs from baseline, naming the cost.

        Takes a Solution or a Sweep; sol.diff(baseline) is the same table, with
        the cost named only "cost", since a solution holds no expression for it.
        """
        return tables.diff(solution, baseline, model=self, **kwargs)

    def budget(self, solution, var, display_units=None, depth=float("inf")):
        """The Budget breaking var down, read from this model's constraints.

        Parameters
        ----------
        solution : Solution
            A solution of this model.
        var : Variable or VarKey
            The top-level budget variable (e.g. ``aircraft.m_total``).
        display_units : str, optional
            Units for all displayed values.  Defaults to the variable's units.
        depth : int or float, optional
            Maximum expansion depth. ``depth=0`` returns only the top variable
            with no children. ``depth=1`` expands one level of submodels.
            Defaults to ``float('inf')`` (fully recursive).
        """
        return build_budget(self, solution, var, display_units, depth=depth)

    gp = progify(GeometricProgram)
    solve = solvify(progify(GeometricProgram, "solve"))

    sp = progify(SequentialGeometricProgram)
    local_gp = progify(local_gp)
    localsolve = solvify(progify(SequentialGeometricProgram, "localsolve"))

    def sweep(self, sweepvals, skipfailures=False, **solveargs):
        "Sweeps {var: values} in-sync across one dim. Returns a Sweep"
        return self._sweep(self.solve, sweepvals, skipfailures, **solveargs)

    def localsweep(self, sweepvals, skipfailures=False, **solveargs):
        "Sweeps {var: values} in-sync across one dim. Returns a Sweep"
        return self._sweep(self.localsolve, sweepvals, skipfailures, **solveargs)

    def _sweep(self, solvefn, sweepvals, skipfailures, **solveargs):
        "Runs sweep using solvefn (either self.solve or self.localsolve)"
        sols = []
        lengths = {len(vals) for vals in sweepvals.values()}
        if len(lengths) != 1:
            raise ValueError(f"sweepvals has mismatched lengths {lengths}")
        oldsubs = self.substitutions
        tic = time()
        try:
            for i in range(lengths.pop()):
                sweepsubs = {var: vals[i] for var, vals in sweepvals.items()}
                self.substitutions = Substitutions()
                self.substitutions.register_keys(self.varkeys)
                self.substitutions.merge(oldsubs)
                self.substitutions.update(sweepsubs)
                try:
                    sols.append(solvefn(**solveargs))
                except Infeasible as err:
                    if not skipfailures:
                        raise RuntimeWarning(
                            f"Solve {i} was infeasible. To continue sweeping after "
                            "failures, pass skipfailures=True to Model.sweep."
                        ) from err
        finally:
            self.substitutions = oldsubs
        if not sols:
            raise RuntimeWarning("All solves were infeasible.")

        if solveargs.get("verbosity", 1) > 0:
            print(f"Sweeping took {time() - tic:.3g} seconds.")

        swept = {vk for var in sweepvals for vk in self.varkeys.keys(var)}
        return Sweep(sols, sorted(swept, key=lambda vk: vk.ref))

    def autosweep(self, sweeps, tol=0.01, samplepoints=100, **solveargs):
        """Autosweeps {var: (start, end)} pairs in sweeps to tol.

        Returns swept and sampled solutions.
        The original simplex tree can be accessed at sol.bst
        """
        sols = []
        for sweepvar, sweepvals in sweeps.items():
            if isinstance(sweepvar, str):
                var = self.get_var(sweepvar)
                if isinstance(var, NomialArray):
                    raise TypeError(f"autosweep sweeps one variable, but {sweepvar} names an array")
                sweepvar = var.key
            elif hasattr(sweepvar, "key"):
                sweepvar = sweepvar.key
            # else: sweepvar is already a VarKey
            start, end = sweepvals
            bst = autosweep_1d(self, tol, sweepvar, [start, end], **solveargs)
            sols.append(bst.sample_at(np.linspace(start, end, samplepoints)))
        return sols if len(sols) > 1 else sols[0]

    def debug(self, solver=None, verbosity=1, **solveargs):
        "Attempts to diagnose infeasible models."
        from .constraints.bounded import Bounded  # noqa: PLC0415
        from .constraints.relax import (  # noqa: PLC0415
            ConstantsRelaxed,
            ConstraintsRelaxed,
        )

        sol = None
        solveargs["solver"] = solver
        solveargs["verbosity"] = verbosity - 1
        solveargs["process_result"] = False

        bounded = Bounded(self)
        tants = ConstantsRelaxed(bounded)
        if tants.relaxvars.size:
            feas = Model(tants.relaxvars.prod() ** 30 * self.cost, tants)
        else:
            feas = Model(self.cost, bounded)

        try:
            try:
                sol = feas.solve(**solveargs)
            except InvalidGPConstraint:
                sol = feas.sp(use_pccp=False).localsolve(**solveargs)
            # limited results processing
            bounded.check_boundaries(sol, constraint_keys(feas))
            tants.check_relaxed(sol)
        except Infeasible:
            if verbosity:
                print(
                    "<DEBUG> Model is not feasible with relaxed constants"
                    " and bounded variables."
                )
            traints = ConstraintsRelaxed(self)
            feas = Model(traints.relaxvars.prod() ** 30 * self.cost, traints)
            try:
                try:
                    sol = feas.solve(**solveargs)
                except InvalidGPConstraint:
                    sol = feas.sp(use_pccp=False).localsolve(**solveargs)
                # limited results processing
                traints.check_relaxed(sol, constraint_keys(feas))
            except Infeasible:
                print("<DEBUG> Model is not feasible with bounded constraints.")
        if sol and verbosity:
            warnings = sol.table(tables=["warnings"]).split("\n")[2:]
            if warnings and warnings != ["(none)"]:
                print("<DEBUG> Model is feasible with these modifications:")
                print("\n" + "\n".join(warnings) + "\n")
            else:
                print(
                    "<DEBUG> Model seems feasible without modification,"
                    " or only needs relaxations of less than 1%."
                    " Check the returned solution for details."
                )
        return sol
