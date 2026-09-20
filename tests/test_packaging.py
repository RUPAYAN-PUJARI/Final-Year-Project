"""The dependency lists must agree.

`pyproject.toml` is what CI and `pip install -e .` read; `requirements.txt` is
what a person reads, and it carries the note on what each optional wheel falls
back to. Two lists of the same packages drift silently — one gets a new pin, the
other does not, and the environment that reproduces the thesis stops being the
environment that is documented. These tests make that drift a test failure.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _split(spec: str) -> tuple[str, str]:
    """`uvicorn[standard]>=0.27` -> ('uvicorn', '[standard]>=0.27')."""
    match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(.*)$", spec.strip())
    assert match, f"unparseable requirement {spec!r}"
    return _normalise(match.group(1)), match.group(2).strip()


def _requirements() -> dict[str, str]:
    out = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, spec = _split(line)
        out[name] = spec
    return out


def _pyproject() -> dict[str, str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    specs = list(project["dependencies"])
    for extra in project.get("optional-dependencies", {}).values():
        specs.extend(extra)
    return dict(_split(s) for s in specs)


def test_every_requirement_is_declared_in_pyproject():
    missing = sorted(set(_requirements()) - set(_pyproject()))
    assert not missing, f"in requirements.txt but not pyproject.toml: {missing}"


def test_every_pyproject_dependency_is_in_requirements():
    missing = sorted(set(_pyproject()) - set(_requirements()))
    assert not missing, f"in pyproject.toml but not requirements.txt: {missing}"


def test_version_specifiers_match():
    req, proj = _requirements(), _pyproject()
    differing = {name: (req[name], proj[name]) for name in req.keys() & proj.keys()
                 if req[name] != proj[name]}
    assert not differing, f"same package pinned differently: {differing}"


def test_declared_dependencies_are_actually_imported():
    """A package nothing imports is one more thing to install for no reason.

    Packages that are imported indirectly rather than by name are listed here
    with the reason, so adding one is a deliberate act.
    """
    import_name = {
        "scikit-learn": "sklearn",
        "pyyaml": "yaml",
        "beautifulsoup4": "bs4",
        "faiss-cpu": "faiss",
        "sentence-transformers": "sentence_transformers",
        "vadersentiment": "vaderSentiment",
        "pydantic-settings": "pydantic_settings",
    }
    indirect = {
        "pyarrow": "pandas reads and writes parquet through it",
        "httpx": "fastapi's TestClient transport",
        "python-multipart": "fastapi parses uploaded files with it",
        "huggingface-hub": "pinned <1.0 so transformers and datasets coexist",
        "pytest-cov": "a pytest plugin, loaded by name",
        "uvicorn": "run as a server process, not imported",
        "nltk": "vaderSentiment's fallback lexicon backend",
        "lxml": "BeautifulSoup selects it by name in src/scraping/extract.py",
    }
    source = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for directory in ("src", "tests", "scripts")
        for p in (ROOT / directory).rglob("*.py")
    )
    unused = []
    for name in _pyproject():
        if name in indirect:
            continue
        module = import_name.get(name, name.replace("-", "_"))
        if not re.search(rf"^\s*(?:import|from)\s+{re.escape(module)}\b", source, re.M | re.I):
            unused.append(name)
    assert not unused, f"declared but never imported (add to `indirect` with a reason): {unused}"
