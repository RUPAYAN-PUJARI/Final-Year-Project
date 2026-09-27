"""Run CI's checks — here, before pushing, exactly as CI will see the code.

    python -m scripts.ci_check              # isolated: fresh copy, fresh venv
    python -m scripts.ci_check --in-place   # the checks alone (what CI runs)

**Why the isolated mode exists.** A test suite that passes on this machine can
still fail on a fresh checkout, because this machine has things CI never will:
gitignored build artefacts (`data/`, `models/`) and the optional `full`
dependencies. Both have broken CI on this project — an undeclared `lxml`, and a
test that only reached its assertion when the gitignored reference corpus was
on disk. Each passed every local run and failed only on push.

The isolated mode copies exactly the files git would push (tracked, plus new
files that are not ignored) into a temporary folder, installs the core
dependencies only into a new virtual environment, and runs the checks there.
If it passes here it passes in CI, bar a Linux-versus-Windows difference.

`.github/workflows/ci.yml` calls `--in-place`, so the checks are defined once:
this file is the definition, and the workflow and the pre-push run cannot
drift apart.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: BUILD_SPEC §2: at least 70% line coverage on these two packages.
COVERAGE_FLOOR = 0.70
COVERED = ("src/features", "src/aggregation")

CATALOGUE_CHECK = """
from src.config import get_config
from src.datasets.registry import registry_for, resolve_adapter_class
registry = registry_for(get_config())
for entry in registry.entries():
    resolve_adapter_class(entry.adapter)
print(f"{len(registry.picker())} datasets in the picker, {len(registry.withheld())} withheld")
"""


def step(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def run(cmd: list[str], cwd: Path) -> None:
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        sys.exit(f"\nFAILED: {' '.join(cmd[:4])} … (exit {result.returncode})")


def checks(python: str, cwd: Path) -> None:
    """The checks themselves. CI runs these; so does the isolated mode."""
    step("Capabilities")
    run([python, "-m", "src.cli", "doctor"], cwd)

    step("Catalogue parses and every adapter resolves")
    run([python, "-c", CATALOGUE_CHECK], cwd)

    step("Tests with coverage")
    run(
        # No -q here: pyproject's addopts already has one, and a second
        # suppresses the "N passed" summary this output exists to show.
        [python, "-m", "pytest", "-p", "no:cacheprovider",
         *[f"--cov={p}" for p in COVERED], "--cov-report=term-missing:skip-covered",
         "--cov-report=xml"],
        cwd,
    )

    step("Coverage floor")
    rate = float(ET.parse(cwd / "coverage.xml").getroot().get("line-rate"))
    print(f"coverage on {' + '.join(COVERED)}: {rate:.1%}")
    if rate < COVERAGE_FLOOR:
        sys.exit(f"BUILD_SPEC §2 requires at least {COVERAGE_FLOOR:.0%} coverage on these packages")


def pushable_files() -> list[str]:
    """Tracked files plus new ones git would add: never anything ignored."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return [line for line in out.splitlines() if line and (ROOT / line).is_file()]


def isolated(keep: bool) -> None:
    workdir = Path(tempfile.mkdtemp(prefix="trustlens-ci-"))
    try:
        step(f"Copying what git would push into {workdir}")
        files = pushable_files()
        for name in files:
            target = workdir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        print(f"{len(files)} files; data/, models/ and other ignored paths left behind")

        step("Fresh virtual environment, core dependencies only")
        run([sys.executable, "-m", "venv", str(workdir / ".venv")], workdir)
        bindir = "Scripts" if sys.platform == "win32" else "bin"
        python = str(workdir / ".venv" / bindir / "python")
        run([python, "-m", "pip", "install", "-q", "--upgrade", "pip"], workdir)
        run([python, "-m", "pip", "install", "-q", "-e", ".[dev]"], workdir)

        checks(python, workdir)
        print("\nAll CI checks passed on a clean copy.")
    finally:
        if keep:
            print(f"\nkept {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--in-place", action="store_true",
                        help="run the checks with this interpreter, in this folder (what CI does)")
    parser.add_argument("--keep", action="store_true", help="keep the temporary copy for inspection")
    args = parser.parse_args()
    if args.in_place:
        checks(sys.executable, ROOT)
    else:
        isolated(args.keep)


if __name__ == "__main__":
    main()
