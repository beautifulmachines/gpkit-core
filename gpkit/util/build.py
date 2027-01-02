"Finds solvers, sets gpkit settings, and builds gpkit"

import json
import os
import shutil
import sys
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _pkg_version

LOGSTR = ""
settings = {}


def log(*args):
    "Print a line to stderr and append it to the log string."
    global LOGSTR  # noqa: PLW0603
    # stderr so that an auto-build triggered inside a stdout capture (e.g.
    # example output regeneration) doesn't pollute the captured stdout.
    print(*args, file=sys.stderr)
    LOGSTR += " ".join(args) + "\n"


def pathjoin(*args):
    "Join paths, collating multiple arguments."
    return os.sep.join(args)


def replacedir(path):
    "Replaces directory at $path. Logs."
    log("#     Replacing directory", path)
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path)
    return path


class SolverBackend:
    "Inheritable class for finding solvers. Logs."

    name = look = None

    def __init__(self):
        log(f"\n# Looking for `{self.name}`")
        found_in = self.look()
        if found_in:
            log(f"\nFound {self.name} {found_in}")
            self.installed = True
        else:
            log("# Did not find\n#", self.name)
            self.installed = False


class CVXopt(SolverBackend):
    "CVXopt finder."

    name = "cvxopt"

    def look(self):
        "Attempts to import cvxopt."
        try:
            log("#   Trying to import cvxopt...")
            import cvxopt  # noqa: F401, PLC0415

            return "in the default PYTHONPATH"
        except ImportError:
            return ""


class MosekConif(SolverBackend):
    "MOSEK exponential cone solver finder."

    name = "mosek_conif"

    def look(self):
        "Attempts to import a mosek supporting exponential cones."
        try:
            log("#   Trying to import mosek...")
            import mosek  # noqa: PLC0415

            if hasattr(mosek.conetype, "pexp"):
                return "in the default PYTHONPATH"
            return ""
        except ImportError:
            return ""


def build():
    "Builds GPkit"
    # Compute the gpkit package directory from util/build.py -> gpkit/
    gpkit_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        version = _pkg_version("gpkit-core")
    except _PackageNotFoundError:
        version = "unknown"

    log(f"# Building GPkit version {version}")
    log("# Moving to the directory from which GPkit was imported.")
    start_dir = os.getcwd()
    os.chdir(gpkit_dir)

    log("\nAttempting to find and build solvers:")
    solvers = [MosekConif(), CVXopt()]
    installed_solvers = [solver.name for solver in solvers if solver.installed]
    if not installed_solvers:
        log("Can't find any solvers!\n")
    if "GPKITSOLVERS" in os.environ:
        log(
            f"Replaced found solvers ({installed_solvers}) with environment "
            f"var GPKITSOLVERS ({os.environ['GPKITSOLVERS']})"
        )
        gpkitsolvers = os.environ["GPKITSOLVERS"]
        settings["installed_solvers"] = gpkitsolvers.split(", ") if gpkitsolvers else []
    else:
        settings["installed_solvers"] = installed_solvers
    log("\nFound the following solvers: " + ", ".join(settings["installed_solvers"]))

    # Write settings (JSON-encoded values are valid TOML for strings/arrays)
    envpath = "env"
    replacedir(envpath)
    with open(pathjoin(envpath, "settings.toml"), "w", encoding="utf-8") as f:
        f.writelines(
            f"{setting} = {json.dumps(value)}\n"
            for setting, value in sorted(settings.items())
        )
    with open(pathjoin(envpath, "build.log"), "w", encoding="utf-8") as f:
        f.write(LOGSTR)

    os.chdir(start_dir)


if __name__ == "__main__":
    build()
