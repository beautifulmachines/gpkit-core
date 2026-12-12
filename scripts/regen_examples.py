"""Regenerate output files for catalog-eligible examples.

Reads catalog.toml to discover which gpkit.examples.* scripts and GPM files to
run (no hardcoded list). Captures each one's stdout to
docs/source/examples/{name}_output.txt.

Non-catalog examples (autosweep, simpleflight, etc.) still have top-level
execution code; their output is captured by the conftest _import_example
fixture during pytest — no separate script needed for them.

Usage:
    uv run python scripts/regen_examples.py
"""

import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
EXAMPLES_DIR = REPO_ROOT / "gpkit" / "examples"
OUTPUT_DIR = REPO_ROOT / "docs" / "source" / "examples"
CATALOG_PATH = REPO_ROOT / "catalog.toml"

_EXAMPLES_PREFIX = "gpkit.examples."


def _catalog_examples():
    """Deduplicated example stems in catalog.toml, each with the command to run.

    A script runs as itself; a GPM file is loaded, solved and its table printed.
    An entry naming one of its file's problems is named after it too, as
    {stem}_{problem}, so two problems in one file don't share an output.
    """
    with open(CATALOG_PATH, "rb") as f:
        data = tomllib.load(f)
    examples: dict[str, list[str]] = {}
    for entry in data.get("models", []):
        if "gpm" in entry:
            path = REPO_ROOT / entry["gpm"]
            problem = entry.get("problem", "")
            name = f"{path.stem}_{problem}" if problem else path.stem
            examples[name] = [sys.executable, "-c", _GPM_RUN, problem, str(path)]
        elif entry.get("module", "").startswith(_EXAMPLES_PREFIX):
            stem = entry["module"][len(_EXAMPLES_PREFIX) :]
            examples[stem] = [sys.executable, str(EXAMPLES_DIR / f"{stem}.py")]
    return examples


_GPM_RUN = """\
import sys
from gpkit.gpm import load
m = load(sys.argv[2], problem=sys.argv[1] or None)
print(m.table(m.solve(verbosity=0)))
"""


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scripts = _catalog_examples()
    failed = []
    for name, command in scripts.items():
        if not Path(command[-1]).exists():
            print(f"  SKIP {name} (file not found)")
            continue
        out_file = OUTPUT_DIR / f"{name}_output.txt"
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            print(f"  FAIL {name}:\n{result.stderr}")
            failed.append(name)
        elif not result.stdout:
            print(f"  WARN {name}: produced no output, skipping write")
            failed.append(name)
        else:
            out_file.write_text(result.stdout)
            lines = result.stdout.count("\n")
            print(f"  OK   {name} → {out_file.relative_to(REPO_ROOT)} ({lines} lines)")

    if failed:
        print(
            f"\n{len(failed)} example(s) failed: {', '.join(failed)}", file=sys.stderr
        )
        sys.exit(1)
    print(f"\n{len(scripts) - len(failed)} catalog example(s) regenerated.")


if __name__ == "__main__":
    main()
