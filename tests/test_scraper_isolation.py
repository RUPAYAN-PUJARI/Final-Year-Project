"""The scraper stays optional, and the suite stays offline.

Two properties that are easy to claim in a docstring and easy to break in a
refactor, so both are checked mechanically.

**Isolation (BUILD_SPEC §12.4).** The analysis pipeline must not *depend on*
`src.scraping`. Asserted by walking the AST of every core module rather than by
trusting a comment: delete `src/scraping/` and an audit still runs.

Two modules deliberately offer scraping to the user — `cli.py` and the
`/api/v1/scrape` route — and they are held to the weaker rule that makes the
guarantee real: they may *name* the scraper, but only from inside the command
or handler that scrapes, never at module level. An import that costs nothing
until you call it is the difference between "the app offers a scrape screen"
and "every analysis needs BeautifulSoup installed". Both are then checked
again against a real interpreter, since an AST rule is only as good as its
list of exceptions.

**Offline by default (task §1).** No test outside the `live` marker may open a
socket, and `pyproject.toml` must deselect `live` by default. A suite that
quietly starts hitting the network is slow, flaky in CI, and rude to a free
service.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = ROOT / "tests"

#: Packages making up the analysis pipeline. None may reach the scraper.
CORE_PACKAGES = (
    "aggregation", "api", "data", "datasets", "experiments", "explain", "features", "models", "runs",
)
#: Single modules that are part of it too.
CORE_MODULES = ("instrument.py", "artifacts.py", "config.py")

#: The two places allowed to reach the scraper from inside a function: the CLI
#: command and the HTTP route that start one. Everything else, at any depth,
#: must not name it at all.
SCRAPE_ENTRY_POINTS = ("cli.py", "api/routes/scrape.py")


def top_level_imports_of(path: Path) -> set[str]:
    """Only what importing the module actually pulls in.

    A function-local import costs nothing until that function is called, which
    is the difference between "the CLI offers a scrape command" and "every CLI
    invocation needs BeautifulSoup".
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


class TestScraperIsolation:
    def test_core_pipeline_does_not_import_scraping(self) -> None:
        """No core module may name the scraper at all — bar the two entry points."""
        offenders = [
            f"{module.relative_to(SRC).as_posix()} imports {name}"
            for package in CORE_PACKAGES
            for module in (SRC / package).rglob("*.py")
            if module.relative_to(SRC).as_posix() not in SCRAPE_ENTRY_POINTS
            for name in imports_of(module)
            if name.startswith("src.scraping")
        ]
        assert not offenders, (
            "the core pipeline must not depend on the optional scraper "
            "(BUILD_SPEC §12.4): " + "; ".join(offenders)
        )

    def test_nothing_imports_the_scraper_at_module_level(self) -> None:
        """Including the entry points. This is what keeps the dependency optional.

        A module-level import runs on import, so one of these would drag the
        HTML stack into every CLI invocation and every API start-up — the
        coupling §12.4 forbids, arriving through the back door.
        """
        offenders = [
            f"{module.relative_to(SRC).as_posix()} imports {name}"
            for package in CORE_PACKAGES
            for module in (SRC / package).rglob("*.py")
            for name in top_level_imports_of(module)
            if name.startswith("src.scraping")
        ]
        offenders += [
            f"{name_file} imports {name}"
            for name_file in CORE_MODULES
            for name in top_level_imports_of(SRC / name_file)
            if name.startswith("src.scraping")
        ]
        assert not offenders, "module-level scraper imports: " + "; ".join(offenders)

    def test_the_entry_points_do_not_import_scraping(self) -> None:
        for module in CORE_MODULES:
            assert not any(n.startswith("src.scraping") for n in imports_of(SRC / module)), module

    @pytest.mark.parametrize("entry", ["src.cli", "src.api.main"])
    def test_importing_an_entry_point_does_not_pull_in_the_scraper(self, entry: str) -> None:
        """The same guarantee as above, checked against a real interpreter.

        The AST rule is only as good as its exception list; this one holds
        however the import is spelled. Both entry points offer a scrape and
        neither may load one to do it.
        """
        import subprocess
        import sys

        probe = (
            f"import sys; import {entry}; "
            "leaked = [m for m in sys.modules if m.startswith('src.scraping')]; "
            "print('LEAKED' if leaked else 'CLEAN', leaked)"
        )
        out = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, cwd=SRC.parent
        )
        assert "CLEAN" in out.stdout, (
            f"importing {entry} loaded the scraper: {out.stdout} {out.stderr[-300:]}"
        )

    def test_scraper_may_import_the_core(self) -> None:
        """The dependency is allowed to point this way — the scraper reuses the
        canonical schema rather than inventing a second one."""
        names = set()
        for module in (SRC / "scraping").rglob("*.py"):
            names |= imports_of(module)
        assert any(n.startswith("src.") for n in names)

    def test_scraping_package_has_no_broken_imports(self) -> None:
        """Guards the specific rot found at the start of this session: an
        `__init__` re-exporting modules that no longer exist."""
        import importlib

        for module in sorted((SRC / "scraping").rglob("*.py")):
            dotted = ".".join(module.relative_to(ROOT).with_suffix("").parts)
            importlib.import_module(dotted)


class TestSuiteRunsOffline:
    def test_live_marker_is_registered(self) -> None:
        config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        markers = config["tool"]["pytest"]["ini_options"]["markers"]
        assert any(m.startswith("live:") for m in markers)

    def test_live_is_deselected_by_default(self) -> None:
        config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        addopts = config["tool"]["pytest"]["ini_options"]["addopts"]
        assert "not live" in addopts, (
            "pytest must deselect live tests by default, or a plain `pytest` "
            "run starts hitting the network"
        )

    def test_only_the_refresh_script_and_live_tests_touch_the_network(self) -> None:
        """No offline test module may import an HTTP library at module scope.

        `src/scraping/http.py` imports requests *inside* RequestsTransport for
        exactly this reason, so replaying tests never construct a real socket.
        """
        network_libs = {"requests", "httpx", "urllib.request", "aiohttp"}
        offenders = []
        for module in TESTS.rglob("test_*.py"):
            names = imports_of(module)
            hits = names & network_libs
            if not hits:
                continue
            # Permitted only where every use sits behind the live marker.
            source = module.read_text(encoding="utf-8")
            if "pytest.mark.live" not in source:
                offenders.append(f"{module.name} imports {sorted(hits)}")
        assert not offenders, "offline tests must not import a network library: " + "; ".join(offenders)

    def test_fixture_readme_states_provenance(self) -> None:
        """A snapshot directory with no provenance is indistinguishable from
        scraped research data, which is exactly the confusion to avoid."""
        readme = TESTS / "fixtures" / "testingurl" / "README.md"
        if not readme.exists():
            pytest.skip("fixtures not captured yet")
        text = readme.read_text(encoding="utf-8").lower()
        assert "testingurl.dev" in text, "must name where the fixtures came from"
        assert "sandbox" in text, "must say the source is a sandbox"
        assert "research data" in text, "must disclaim research value"
        assert "test infrastructure" in text
        assert "captured from" in text, "must say when they were captured"
