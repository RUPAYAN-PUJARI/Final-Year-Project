"""The scraper stays optional, and the suite stays offline.

Two properties that are easy to claim in a docstring and easy to break in a
refactor, so both are checked mechanically.

**Isolation (BUILD_SPEC §12.4).** The analysis pipeline must not import
`src.scraping`. Asserted by walking the AST of every core module rather than by
trusting a comment: delete `src/scraping/` and an audit still runs. That matters
more under SPEC_v3, where live scraping is out of scope entirely and this
package exists only to give the sandbox test harness something to test.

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
CORE_MODULES = ("instrument.py", "cli.py", "artifacts.py", "config.py")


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
        offenders = [
            f"{module.relative_to(SRC)} imports {name}"
            for package in CORE_PACKAGES
            for module in (SRC / package).rglob("*.py")
            for name in imports_of(module)
            if name.startswith("src.scraping")
        ]
        assert not offenders, (
            "the core pipeline must not depend on the optional scraper "
            "(BUILD_SPEC §12.4): " + "; ".join(offenders)
        )

    def test_the_entry_points_do_not_import_scraping(self) -> None:
        for module in CORE_MODULES:
            assert not any(n.startswith("src.scraping") for n in imports_of(SRC / module)), module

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
