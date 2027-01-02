# GPM: the gpkit model language

GPM ("gpkit model") is a text language for writing gpkit models. A GPM program compiles to an
ordinary gpkit `Model`, so solvers, solutions, sensitivities and sweeps work as they do for any
other model.

This page specifies the language. GPM is new in gpkit 0.11. Until #447 removes `setup()`, models
can also be written with `Model.setup()`.

A GPM model declares variables with units, the constraints between them, and the submodels it is
built from. Every variable has a path through the submodels that contain it, such as
`plant.pump.motor.m`, so any constraint may use any variable in the model. Constraints are gpkit
expressions, and gpkit decides whether each is GP or SP. A model can be reused from a library,
swapped for another model that has the same paths, and solved on its own.

GPM has no `if`, `for` or `def`. Repeated submodels and choices between models have their own
declarations, described below. Fitting data, and anything else that needs general computation,
stays in Python, which writes its result as GPM text.

## A first look

```text
import "materials.gpm" as mat

model SphericalTank "A spherical pressure vessel."
  uses V: volume "volume to hold"
  uses p: pressure "internal pressure"
  r [m] "inner radius"
  t [m] "wall thickness"
  r_m [m] "mean radius"
  m [kg] "mass"
  SF = 1.5 "safety factor on yield"
  t_min = 1 [mm] "minimum gauge"
  wall = mat::Aluminum()

  volume: V <= 4/3*pi*r^3
  stress: p*r/(2*t*wall.sigma/SF) + 0.1*p*SF/wall.sigma <= 1
  loose asme_range:
    t <= 0.356*r
    p <= 0.665*wall.sigma/SF
  gauge: t >= t_min
  tight mean_radius: r_m >= r + t/2
  mass: m >= wall.rho*(4*pi*r_m^2*t + pi*t^3/3)

model AirStore "Compressed air and the tank that holds it."
  minimize m
  param Tank: SphericalTank = SphericalTank
  m_air = 10 [kg] "mass of air to store"
  p = 2 [MPa] "storage pressure"
  T = 290 [K] "storage temperature"
  R_air = 287 [J/(kg*K)] "gas constant of air"
  rho [kg/m^3] = p/(R_air*T)
  V [m^3] = m_air/rho
  tank = Tank(V = V, p = p)
  m [kg] "total mass"

  mass: m >= m_air + tank.m
```

## Files

A GPM file is UTF-8 text. It holds `import`, `const`, `model` and `interface` blocks. Comments
start with `#`. Indentation marks a block's body and a constraint group's members. To continue a
line, put the expression in parentheses: a line goes on while a bracket is open. Declarations
inside a block are order-independent.

- `import "path/tank.gpm"` makes that file's own models, interfaces and consts available as `tank::Name`, and
  never what it imports. `as name` renames it. Paths are relative to the importing file, a file
  reached twice is loaded once, and files may import each other. If a file is missing, the error
  points to the line that imports it.
- `from partslib/tanks import sphere` imports `sphere.gpm` from the folder `tanks` of an installed
  library, and `as name` renames it too. Folder and file names must be valid GPM names.
- A library is a folder holding a file named `library.gpm`, which holds only comments: say there
  what the library is. It is installed as a Python package of the same name, in the environment gpkit
  runs in, and needs no Python files.
- A file in a library is named from the library's name on, `partslib/tanks/sphere`, wherever the
  library is installed and whichever file is loaded first. Any other file is named by its path from
  the loaded file's folder.
- An import by path can't lead into a library or out of one. A library's own files import each
  other either way.
- `::` looks up a definition in a file, and `.` follows a path through submodels. So
  `tank = tank::Tank()` is unambiguous, and a library that adds a definition can't break a file
  that imports it.
- Two imports with one name are an error, and so is a file whose name isn't a valid GPM name.
- `const g = 9.81 [m/s^2]` is a fixed variable that belongs to its file, not to a model. Every
  model that reads it reads the same one, and it is reported with its sensitivity. Another file
  reads it as `physics::g`. No line in a model and no setting changes it, though a solved model
  can substitute or sweep it. `pi` is built in, as gpkit's `pi`, and is only a number.
- Use a const for a standard value that is the same in every use of the file. Put an environment
  you might vary in a model.

## Declarations

Every declaration may end with a description in quotes. A variable's description is its gpkit
`label`, as in `Variable("r", "m", "radius")`. Units are always in brackets (`5 [m/s]`, `x [m]`),
so they never collide with names such as `N`, `W` or `m`. `[-]` means dimensionless, and so do
no brackets. Units may use symbols, as in `[m²]`, `[°C]` or `[%]`. A description is in double quotes,
on one line. Numbers are decimal, such as `1000`, `0.05` or `1e-3`.

Brackets give the units a value is shown in, and a colon gives a type. A value's type is its
dimensions, so a use, which has no units of its own, states a type: `uses V: volume`. Writing a
unit there is an error. A type is made of these names, and `1`, combined with `*`, `/`,
parentheses and `^` a number, as in `mass/energy` or `1/time`:

- `dimensionless`, `length`, `mass`, `time`, `temperature`, `current`, `substance`, `money`,
  `luminosity`
- `area`, `volume`, `speed`, `acceleration`, `frequency`
- `force`, `torque`, `energy`, `power`, `pressure`, `density`, `viscosity`,
  `kinematic_viscosity`, `entropy`
- `charge`, `voltage`, `resistance`, `capacitance`, `inductance`, `magnetic_flux`,
  `magnetic_field`

Only what a type works out to is compared: `charge/time` is `current`, and `torque` is `energy`.

A submodel's type is a model: `uses pipe: Pipe`, or `uses pipe: pipes::Pipe`. A model can't have the
name of a dimension. Anything else can, since only a type follows the colon: `uses power: power`.

In an expression, units attach to the number, list of numbers or parenthesized numeric expression
just before them. If that comes right after `/` or `^`, with or without a minus sign, the line could
be read two ways, so it's an error. Parentheses say which is meant: `h/(1000 [ft])` is `h` over a
thousand feet, `(1/2) [m]` is half a metre, and `(10^-3) [m]` is a millimetre.

An expression is worked out in this order:

1. parentheses, lists, function calls and indexes
2. units
3. `^`
4. a minus sign in front, as in `-x`
5. `*` and `/`, left to right
6. `+` and `-`, left to right
7. the comparison, `<=`, `>=` or `==`

A bracket written straight after a name, `T[1]`, is always an index, so declaring `x[m]`, with no
space, is an error. A slice from `i` in steps of `n` is `x[i: :n]`, since `i::n` is a name in file
`i`. A parenthesis written straight after a name being declared, `x(N)` or `points(3)`, is a size.

| form | what it is |
|---|---|
| `r [m] "radius"` | a variable this model owns, free |
| `m [kg] growth 0.10` | a free variable with a growth allowance (see below) |
| `rho = 800 [kg/m^3]` | data: a variable this model owns, with a default value |
| `x(N) [m]` | a vector variable; its length is param arithmetic |
| `V [m^3] = m_air/rho` | a named expression: a monomial or posynomial, with no variable of its own |
| `computed dT [K] = T_hot - T_cold` | a variable computed from fixed inputs before each solve |
| `uses p: pressure` | a variable this model uses and another model owns |
| `uses q(N): pressure` | a vector use, given whole |
| `uses pipe: Pipe "the pipe this flow runs through"` | a given submodel: a `Pipe`, or a model that extends it |
| `param N: integer = 5` | a number param, without units, fixed before building |
| `param Tank: SphericalTank = WeldedTank` | a model param: a choice of model, with a default |
| `tank = Tank(V = V, p = p)` | a submodel: a scope built from a model |
| `points(3) = Point(Q = [2, 5, 8] [L/s])` | an array of submodels, with a value for each |
| `mass: m >= ...` | a labeled constraint |
| `tight power: P >= Q*dp/eta` | a constraint that should be active at the solution |
| `loose stress: sigma <= sigma_max` | a constraint that shouldn't be active at the solution |
| `geometry:` and indented constraints | a group of constraints, labeled or not |
| `tank.SF = 2` | a value set on a variable inside a submodel |
| `M[-1] = 0 [N*m]` | a value set on one element of a vector |

### Names and paths

- **Each model has one namespace.** Its variables, uses, expressions, submodels, params and
  constraint labels share it, and no name appears twice.
- **Names are NFKC-normalized**, as in Python, so `ϵ` and `ε` are one name. Quoted file paths
  aren't.
- **Reserved words aren't names.** They are `pi`, GPM's own words, and the words Python reserves:
  - `import`, `from`, `const`, `model`, `extends`, `uses`, `param`, `computed`, `override`, `tight`,
    `loose`, `minimize`, `maximize`, `margin`, `growth`, `interface`, `implements`
  - `False`, `None`, `True`, `and`, `as`, `assert`, `async`, `await`, `break`, `class`, `continue`,
    `def`, `del`, `elif`, `else`, `except`, `finally`, `for`, `global`, `if`, `in`, `is`, `lambda`,
    `nonlocal`, `not`, `or`, `pass`, `raise`, `return`, `try`, `while`, `with`, `yield`
- **A path addresses anything below the scope that writes it:** `tank.wall.rho`,
  `points[2].pump.P`, `tank.stress`.
- **A ref is a path from the root.** Units are an attribute, not part of the ref, so a
  ref survives a change of units. A vector's length is part of its elements' refs: element 2 of 3
  and element 2 of 4 are different points.
- **A const's ref is its file and name,** `physics::g`, where the file is named as in
  [Files](#files), without `.gpm`: `parts/materials::rho`, or `partslib/materials::rho` in a
  library. Renaming an import never changes it. Moving a const to another file does, and so does
  loading from another folder, unless the const is in a library.
  Tables and reports show just `g`, unless something else shown has that name.
- **Across an array,** `points.pump.P` in a constraint is the vector of that variable over the
  array's elements. Such a path can be read but not set: set each element by index, as in
  `points[0].pump.eta = 0.6`, or pass the value where the array is placed. From Python,
  `model.get_var("points.pump.P")` is the same vector, and `sol[...]` gives its values.
- **Setting a value on a path that doesn't exist is an error.** Setting never creates anything.
- **A model sets values and choices only inside what it places,** at any depth, and never through a
  use. Given `drag = Drag(wing = wing)`, write `wing.S = 5 [m^2]`, not `drag.wing.S = 5 [m^2]`.
- **A model sets each thing at most once,** an argument included: `Tank(SF = 1.2)` and
  `tank.SF = 1.4` in one model is an error, and so is setting a vector whole and one of its elements.
- **A child's setting replaces its parent's, and a placing model's replaces any below it,** element
  by element. With `x = [5, 5, 5]` set below, `x[0] = 1` above gives `[1, 5, 5]`.
- **A value set on a variable must have the variable's dimensions.** A length takes `5 [m]` or
  `5 [ft]`, but not `5 [kg]` or a plain `5`. Zero is no exception: `0 [m]`, not `0` or `0 [kg]`.
  Only a dimensionless variable takes a plain number. As in data, a list's units follow it,
  `[1, 2] [m]`, and the value is made of numbers and params: it reads no variable.

### Arguments to a submodel

`Model(k = v, ...)` has one syntax for three things, and the model's declaration of `k` decides
which. In `pipe = Pipe(Q = 2*Q_in, eps = 0.05 [mm], N = 10)`, where `Pipe` declares
`uses Q: volume/time`, a roughness `eps` and `param N: integer = 5`:

- `Q` is a **use**, bound to the expression `2*Q_in`. No new variable is made.
- `eps` is an **owned variable**, set to 0.05 mm in this submodel.
- `N` is a **param**, fixed at 10 in this submodel.

Every use must be bound. A use takes a
variable, or an expression of them, and never a bare number: declare `V = 20 [m/s]` and pass it,
`Leg(V = V)`. Nor does it take a `guess` or `exp_guess`: write the guess in a constraint on a
variable, and pass the variable.

What a use is given must have its dimensions and shape, in any units: `uses W: force` takes a `W`
owned in newtons or in pounds, and it stays in its owner's units.

### Arrays and vectors

`name(N) = Model(...)` places an array of N submodels, `name[0]` to `name[N-1]`, sized as a
vector is. An argument
broadcasts over the array as numpy does, the array's axis first: one shaped as its declaration is
the same for every element, and one with an extra leading axis of length N has a value per
element. A vector across an array has the array's axis first too: `points.x[i]` is
`points[i].x`.

Vectors are variables along a dimension, such as stations along a beam or steps in time, sliced
and summed in constraints. Arrays are submodels repeated with different data, such as operating
points or stages. Both become the same scalar constraints.

Neighboring elements couple through a vector owned above, bound per element:
`segments(N) = Segment(T_in = T[:-1], T_out = T[1:])`. A parent can size a vector from its
submodels' params, `E(charge.N + discharge.N + 1) [J]`, and an array's length may be another
submodel's param, `cells(pack.Ns)`. Params are fixed when the model is built, before any solve,
so a free variable can't size a vector or an array.

`linspace(start, stop, N)` makes a vector of numbers when the model is built, as param arithmetic
does: `eta = linspace(0, 1, N)` is data, and `x [m] = L*linspace(0, 1, N)` is a vector of named
expressions.

### Owned and given submodels

A model gets a submodel in one of two ways:

- **It owns the submodel.** It places it, `pump = Pump()`, and may name anything inside,
  `pump.motor.m`.
- **It is given the submodel.** It declares `uses pipe: Pipe`, and the model that places it binds
  a submodel to it, `Flow(pipe = plant.pipe)`, which is a `Pipe` or a model that extends it. A
  model param is the same case: the owner places a submodel whose model is chosen elsewhere.

Either way, a model reads and sets only what the submodel's stated type declares. If only
`LinedPipe extends Pipe` has a thickness `t`, a model that reads `pipe.t` says
`uses pipe: LinedPipe`.

So every model is checked on its own, before anything is built and whether or not anything places
it. Each name and path it reads is declared, and each submodel it places is given every use it has,
of its type. A model never places itself, directly or through its submodels. The build then checks
the models chosen: each fits what it's given, since a choice may need a narrower type than its
param's type does, and none makes a model place itself.

A model that needs one value and not the whole part takes it as a value, `uses D: length`, which
lets it read from any kind of submodel.

A model given a submodel should read few paths, and shallow ones. Reading a dozen paths into
another submodel is a sign that the knowledge belongs there: let it name its own performance
model as a model param (`param Perf: PumpPerf = PumpPerf`), place `pump.Perf(...)`, and read only
its outputs.

A variable lives in the lowest scope that contains every constraint that must see the same value,
and everything below takes it as a use.

## Constraints

- **Constraints are gpkit expressions,** parsed by gpkit's expression parser. gpkit decides after
  substitution whether each is GP or SP.
- **A constraint that can be GP is written in GP form:** `x + a*y <= b*z`, not
  `x <= b*z - a*y`.
- **A signomial constraint is written with a term-share guess,**
  `guess({term: share, ...}) >= posynomial`. The shares are numbers or params that sum to
  1, so a third is `1/3`, not `0.333`. They state the expected design regime, so the first GP
  solved is a conservative design.
- **Exp of a monomial may be a greater-than side, with a guess:**
  `p <= exp_guess(m, guess)`, for a dimensionless monomial `m`. Each GP replaces `exp(m)` with
  its tangent monomial at the last solution, which lies below exp, so each design is conservative.
  `guess` is the value of `m` the first GP uses, best near the answer: about `log` of what `p`
  must reach.
- **Signomial equalities aren't supported.** Write the inequality the objective makes tight, and
  mark it `tight`.
- **Functions don't appear in constraints,** except `exp_guess` as above. Constraints may use
  `sum`, slicing, `^` with an exponent that is a number or a param, and `guess`. Data is a variable, so an exponent
  that needs a name is a param: `param n: number = 2/3`. One that isn't a plain number needs a
  dimensionless base, since its value would change the units: `(rho/rho_0)^n`, not `rho^n`.

Every constraint has a name: its label, or `group.label` for a member of a group. A label is a
name, like a variable's, so prose belongs in a description. A member of a group may go
unlabeled, and is then named by its position among the group's unlabeled members,
`geometry[0]`; outside a group, an unlabeled constraint is an error. A constraint's ref is its
scope's path plus its name, and sensitivities and checks are reported by that ref.

## Growth allowances

A growth allowance is a fraction a variable's total must exceed its estimate by: margin for
mass that the estimate leaves out, or a knockdown on a capability. It's part of the variable's
declaration, after its units:

    m [kg] growth 0.10 "mass, with an allowance for fittings and welds"

    mass: m >= m_shell + m_heads

- **Grown:** a constraint where the variable stands alone on the greater side, by itself, to the
  first power, with coefficient 1. `mass` becomes `m >= (m_shell + m_heads)*(1 + f_growth_m)`.
- **Refused:** the variable on a greater side in any other form (`2*m`, `m^2`, `m*k`), or in an
  equality.
- **Plain:** every other use, where `m` means the total.

`f_growth_m` is a fixed variable owned with `m`, so it can be set and swept like any other: `f_growth_m = 0`
turns the allowance off, and the model still solves. A vector's elements share one fraction. When
`m` has several lower bounds, each is grown. A budget of `m` splits its value into nominal and
growth columns: growth is the terms holding `f_growth_m`, so it is exactly `f_growth_m` times
the nominal.

`f_growth_m` is one of the model's names, so no other declaration may take it. An override keeps
the growth it replaces, as it keeps units; a different allowance is a different `f_growth_m`.

A knockdown is growth on the capability: `I_geom [m^4] growth 0.03` with `I_geom >= I_req`
makes the geometry provide 3% more than required.

## Computed values

`name [units] = expression` declares one of three things:

- **data**, if the expression is made only of numbers, `pi` and number params, e.g. `SF = 1.5`,
  `k = 3/2` or `L = 2*400 [m]`. Its units follow its number, or its list, `[1, 2] [m]`, and never its
  name. It is a variable with a default value, which can be set from above;
- a **named expression**, if it is a monomial or posynomial that reads a variable or a const, e.g.
  `V [m^3] = m_air/rho`. It adds no variable: each use of the name is replaced by the expression.
- a **computed value**, if the line starts with `computed`, e.g.
  `computed dT [K] = T_hot - T_cold`.
  It is a variable whose value is evaluated before each solve, so every input must be fixed:
  data, constants, params, other computed values, or variables given a value.

A named expression or computed value states its units: its dimensions must match them, and its
value is converted to them. No brackets means dimensionless.

Computed values are the only place `sqrt`, `exp`, `log`, `cos`, `sin`, `diff` and subtraction
are allowed; anywhere else they aren't GP-compatible.

- **It is re-evaluated before every solve,** so changing `T_hot` changes `dT`, including at each
  point of a sweep. One that isn't positive is an error.
- **It appears in the solution** with its value.
- **Use it only when it's needed:** when the formula isn't GP-compatible, or to show a value of
  fixed inputs that no constraint uses. Otherwise make the quantity a variable with a constraint
  the optimizer pushes tight.
- **Sensitivities chain through it exactly.** An input's sensitivity is its own plus, for each
  computed value `f` it feeds, the sensitivity of `f` times `∂log f/∂log x`. That log-derivative
  is computed by the complex step, `Im f(x(1 + ih)) / (h·Re f)` with `h = 1e-30`, which is exact
  to machine precision for the analytic functions above.
- **A computed value or a named expression can't be set from above.** Set its inputs instead.

## Model params and inheritance

Every param states its type after a colon, and its default. The type says what the param takes:

- `integer` takes a whole number: `5` or `2*3`, but not `4/2`, since division gives a `number`.
- `number` takes any number, an integer included.
- A model, `Tank` or `tanks::Tank`, takes that model and every model that extends it, at any depth.
- An interface takes every model that implements it, or extends one that does. See
  "Interfaces" below.

`param Tank: SphericalTank = SphericalTank` declares a model param. Like any param, it is set as an
argument or by path from anywhere above: `store.Tank = WeldedTank`. The default, and whatever is
set in its place, must be of the type. Types and defaults are checked in every file loaded, whether
or not a model is used.

A choice of the right type may still not build: it may narrow a use, and be given a submodel that
doesn't fit. The build names the use and what it was given.

A choice that builds can still leave a variable unbounded, as a family's top that only declares does; the solve
says which.

Name a model param by its role: two pumps chosen separately are two params, `FeedPump` and
`ReturnPump`. A param can't have the name of a model in its own file, where the name could mean
either. Another file's model is no conflict: `param Wing: wing::Wing = wing::Wing`.

```text
model WeldedTank extends SphericalTank "A spherical tank whose welds are weaker than its wall."
  e_weld = 0.8 "weld efficiency"

  override stress: p*r/(2*t*e_weld*wall.sigma/SF) + 0.1*p*SF/(e_weld*wall.sigma) <= 1
```

A model that `extends` another inherits every declaration and constraint, merged by name before
names are resolved, so the parent's constraints see the child's declarations.

- A child changes a parent's declaration or constraint only with `override`.
- `override` with no matching parent name is an error, and so is reusing a parent's name without
  `override`.
- A value keeps its dimensions, shape and growth allowance, and may change its form: a free variable,
  data, a named expression and a computed value may replace one another. So `override A [m^2] = D^2`
  may replace a free `A [m^2]`.
- A variable or a monomial stays a monomial, so every line that reads it stays a GP. To put a sum
  there, declare the variable and write a `tight` constraint on it. A sum may replace a sum.
- A param, a submodel's use and a placed submodel keep their type or narrow it:
  `override param Tank: WeldedTank = WeldedTank`, `override uses wing: RectangularWing`, or
  `override wall = SteelWall()` where `SteelWall` extends the wall it replaces.
- A child takes its parent's uses and adds none, so whatever places the parent can place the child.
  A family's top declares every use any member needs.
- An override replaces one line and nothing else. A value only the replaced line read stays in the
  child, fixed and unused, as any model's unread value does.
- One member of a group is overridden by its label: `override geometry.volume: ...`.

Two ways of declaring variants swap well:

- If one variant is a simpler version of the others, make it the top of the family and let detail
  extend it, so every choice builds and solves. `WeldedTank` refines `SphericalTank` this way.
- If the variants are peers, such as a gas and a solar aircraft, let each implement an
  interface that lists only what they share: the uses they need, and the names the owner reads.

Either way, read few, shallow paths through a given submodel, as "Owned and given submodels" says.

## Interfaces

Models that fill one role often share no lines. An `interface` says what the role needs, and each
model that `implements` it can fill the role:

```text
interface PowerSystem "What powers the vehicle."
  W: mass "installed mass"
  P_max: power "greatest shaft power"

model Battery implements PowerSystem "Cells and a motor."
  W [kg] "cells, motor and wiring"
  P_max = 400 [W] "greatest shaft power, the motor's rating"
  cells = Cells()

  mass: W >= 1.2*cells.W

model Vehicle "Carries a payload on a power system of its choice."
  param Power: PowerSystem = Battery
  power = Power()
  minimize power.W
```

- **An interface only lists names, by type:** variables, `W: mass` or `t(N): time`; uses,
  `uses state: FlightState`; and params, `param N: integer`, with no default. A size, as in `t(N)`,
  is made of numbers and names the interface lists. It has no values, constraints or submodels,
  and it is never placed, chosen, extended or solved.
- **A model that implements it has every name it lists,** declared or inherited. A use or param has
  the type listed, or a narrower one. A variable has the dimensions and shape listed, and may be
  free, data, zero included, a computed value, or a named expression that is a monomial.
- **A model gets nothing from an interface.** `extends` gives lines, and `implements` only checks.
- **To give a sum where an interface lists a variable,** declare the variable and write a `tight`
  constraint on it. Whether an expression is a monomial is checked when its model is built.
- **`+` joins interfaces.** `model Wing implements LiftingSurface + FuelVolume` implements both,
  after any `extends`. `uses wing: LiftingSurface + FuelVolume` takes a model that implements both,
  and may read what either lists. A name that several list must have one type and shape.
- **A model fits only by writing `implements`,** or extending a model that does. Having the right
  names isn't enough, since filling a role is a claim about what the names mean.

An interface lists what its role needs, not what one member needs. If a member must declare a use it
never reads, ask whether the use belongs in the interface, or whether a coupling belongs in the model
that places both. Sometimes it's right: a simple member may ignore what a detailed one needs.

A line can't read or set a use through a part typed by an interface, `case.N`. It reads what it
bound to it.

A model may have uses that its interface doesn't list, but where it is chosen through the interface,
nothing binds them, and the build says so.

## Objectives, roots and values

```text
model Fleet "Two stores, at least their total mass."
  minimize big.m + small.m
  big = AirStore(m_air = 20 [kg])
  small = AirStore()
  small.Tank = WeldedTank
```

A model may state one objective, its default: what to solve for when it is the root. It says what
to solve, not how: sweeping a value is done on the compiled model, as for any gpkit model.

- **The objective** is a posynomial to minimize or a monomial to maximize. Write it first, after
  the model's line, so the model reads as the problem it poses.
- **Only the root's objective counts.** `AirStore` minimizes its own `m`, but placed in `Fleet`
  its objective is ignored, as a param's default is when another choice is made.
- **A child inherits its parent's objective,** or states its own in its place.
- **`maximize margin A - B`** maximizes what B leaves of a fixed variable A, where B is any
  posynomial. `A - C - D` and `A - (C + D)` are the same margin: A is the first term, and
  everything subtracted after it is B. The solver minimizes B, and the solution reports A − B
  and its sensitivity to each constant, taken from B's. The margin may be negative.
- **Loading names the root:** `load("store.gpm", "Fleet")`, or `parts/tank::Tank` for another file's
  model, named as a setting names it.
  With no name, the root is the file's one model with an objective. A model with uses runs alone
  once each is given a value: `load(path, "Tank", settings={"V": "2 [m^3]", "p": "3 [MPa]"})`. If
  a use names a submodel, the model runs only where something places it.
- **Settings are lines of the root, given from outside:**
  `load(path, settings={"tank.SF": "2", "Tank": "WeldedTank", "minimize": "tank.m"})`. Each
  replaces what the files set on the same path, and an objective replaces the root's, so trying
  another objective needs no new model.
- **A setting names another file's model as refs name consts:** `{"Tank": "parts/tanks::Sphere"}`,
  or `{"Tank": "partslib/tanks::Sphere"}` in a library. It can be any file the load reads, whether
  or not the root's own file imports it.
- **Name a model for what it is, never for its objective,** which is the easiest thing to change.
- **Values work like gpkit substitutions.** Any variable can be given a value by a model that places
  its owner, or by a setting. That fixes a free variable, or replaces a default. Computed
  values and named expressions can't be set. A value of zero drops the terms it multiplies, as
  at a boundary.
- **Neither side of a constraint may be zero.** A zero in the files or the settings, data or param,
  may drop some of a side's terms, never all of them: with `k = 0`, `D >= D_0 + k*V` is fine and
  `D >= k*V` is an error. A sweep or substitution made after the load may still pass through zero.
  A computed value is never zero: it must be positive.
- **A value used in a constraint or the objective can't be negative,** for the reason subtraction
  isn't allowed there: put the term on the other side, where it adds. A value that only computed
  values read, such as the angle in `cos(theta)`, can be negative. A sweep or substitution made
  after the load keeps to this too.

## Checks

Checks report on the solution and never change what the solver gets. Their results appear in the
solution by constraint ref.

- **`tight`**, written before a constraint's label (`tight power: ...`), warns if the constraint
  isn't active at the solution.
- **`loose`** warns if it is active: if its sensitivity isn't zero.
- **Either can mark a group's label,** applying to every member. A fitted model's data range is
  a loose group, so the solution stays where the fit is valid, and a bound that binds says what
  more data would be worth:

  ```text
  loose fit_range:
    Re >= 1e4
    Re <= 1e6
  ```

- **On an equality, either checks nothing,** and is an error.

## Errors

Every file read is checked whole, whether or not the root uses all of it: its units must
read as units, each model's `extends` and `override`s must hold, and each model must read only what
its submodels' types declare. An error anywhere stops the load, naming the file and line.

Building a model is an error, with a message that names the file, line and path, when:

- a name is claimed twice in one scope, or is a reserved word;
- a line reads a name that is both its model's and a const, model or interface in the line's file;
- units are missing their brackets, don't follow a number, or don't balance;
- a use's type names a unit, or an expression's dimensions don't match its stated units;
- an exponent that isn't a plain number has a base with dimensions;
- a signomial constraint has no guess, or is an equality;
- a constraint outside a group has no label;
- a child reuses a parent's name without `override`, or `override` matches nothing, or changes a
  type or shape, or puts a sum where a monomial was;
- a use states no type, or a child adds one;
- a use is left unbound, or is given a number, a guess, a value of other dimensions or shape, or a
  submodel that isn't of its type;
- a value is set on a path that doesn't exist, or on a computed value or named expression;
- a constraint or the objective uses a negative value;
- a computed value has an input that isn't fixed;
- subtraction or a function appears outside a computed value, where it isn't GP-compatible;
- a param has no type, or its default or a value set for it isn't of its type;
- a param has the name of a model or interface in its file;
- a model lacks a name its interface lists, or has it with another kind, type or shape, or as a sum;
- an interface is placed, chosen, extended or solved;
- a line reads or sets a path that a submodel's stated type doesn't declare;
- a model places itself, directly or through its submodels, or has the name of a dimension;
- a constraint marked `tight` or `loose` is an equality, or is marked both;
- a free variable reaches no constraint and not the objective, so it would have no value. A
  variable reaches a constraint by appearing in it, or in a named expression or argument that
  does. A value nothing uses, such as a material property a model doesn't need, is fine.

A computed value that isn't positive is an error when it is evaluated, at solve time.
