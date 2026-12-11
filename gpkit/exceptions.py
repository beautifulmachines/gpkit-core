"GPkit-specific Exception classes"


class MathematicallyInvalid(TypeError):
    "Raised whenever something violates a mathematical definition."


class InvalidPosynomial(MathematicallyInvalid):
    "Raised if a Posynomial would be created with a negative coefficient"


class InvalidGPConstraint(MathematicallyInvalid):
    "Raised if a non-GP-compatible constraint is used in a GP"


class InvalidSGPConstraint(MathematicallyInvalid):
    "Raised if a non-SGP-compatible constraint is used in an SGP"


class UnnecessarySGP(ValueError):
    "Raised if an SGP is fully GP-compatible"


class DuplicatePath(ValueError):
    "Raised when two different variables are declared at the same path."


class UnboundedGP(ValueError):
    "Raise if a GP is not fully bounded"


class InvalidLicense(RuntimeWarning):
    "Raised if a solver's license is missing, invalid, or expired."


class Infeasible(RuntimeWarning):
    "Raised if a model does not solve"


class UnknownInfeasible(Infeasible):
    "Raised if a model does not solve for unknown reasons"


class PrimalInfeasible(Infeasible):
    "Raised if a model returns a certificate of primal infeasibility"


class DualInfeasible(Infeasible):
    "Raised if a model returns a certificate of dual infeasibility"


class IRSerializationError(RuntimeError):
    "Raised by to_ir() when a model or constraint cannot be serialized to IR"


class IRVersionError(ValueError):
    "Raised when reading an IR document whose gpkit_ir_version this gpkit cannot read"


class VariableNotFound(LookupError):
    "Raised by get_var() when no variable matches the given dotted path"


class AmbiguousVariable(LookupError):
    "Raised by get_var() when multiple variables match the given dotted path"
