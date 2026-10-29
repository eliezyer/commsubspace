"""Packaging tests for the ``commsubspace`` distribution (PyPI name == import name).

These tests check that the package is importable under its final name, that the
``pyproject.toml`` metadata is correct, that no leftover names from earlier
versions of the repository remain, and that build artifacts are not tracked by git.
"""
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Directories that never contain project source (and the tests, which name the forbidden strings).
EXCLUDED_DIRS = {".git", "tests", "__pycache__", "build", "dist", ".pytest_cache"}
SCANNED_SUFFIXES = {".py", ".toml", ".md", ".txt", ".cfg", ".yml", ".yaml", ".xml", ".iml", ".json"}

# Names that must not appear anywhere in the project files.
FORBIDDEN_LITERALS = ["gcCCA", "gccca", "generalized_contrastive"]
# The old import name. A match preceded by '.' is the (kept) inner module name, e.g.
# ``from .communication_subspace import ...`` or ``commsubspace.communication_subspace``.
OLD_PACKAGE_NAME = re.compile(r"(?<![.\w])communication_subspace\b")


def _project_text_files():
    """Yield (relative_path, text) for every project text file outside excluded directories."""
    for path in REPO_ROOT.rglob("*"):
        relative = path.relative_to(REPO_ROOT)
        if not path.is_file() or path.suffix not in SCANNED_SUFFIXES:
            continue
        if set(relative.parts) & EXCLUDED_DIRS or any(p.endswith(".egg-info") for p in relative.parts):
            continue
        yield relative, path.read_text(encoding="utf-8", errors="replace")


def test_public_api_and_version():
    """``import commsubspace`` exposes the three public classes and version 0.1.0."""
    import commsubspace

    assert commsubspace.__version__ == "0.1.0"
    for class_name in ("cCS", "CrossDecomposition", "ReducedRankRegress"):
        assert hasattr(commsubspace, class_name)


def test_ccs_metadata_uses_new_package_name():
    """The ``generated_by`` metadata of a fitted cCS names ``commsubspace.cCS``."""
    from commsubspace import cCS

    rng = np.random.default_rng(0)
    region1_A, region1_B = rng.standard_normal((200, 6)), rng.standard_normal((200, 6))
    region2_A, region2_B = rng.standard_normal((200, 5)), rng.standard_normal((200, 5))
    model = cCS().fit(region1_A, region2_A, region1_B, region2_B)
    assert model.meta_["generated_by"] == "commsubspace.cCS"


def test_pyproject_metadata():
    """pyproject.toml carries the agreed PyPI metadata."""
    tomllib = pytest.importorskip("tomllib")  # standard library from Python 3.11
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]

    assert project["name"] == "commsubspace"
    assert project["version"] == "0.1.0"
    assert project["license"] == "MIT"
    assert project["readme"] == "README.md"
    assert "requires-python" in project
    assert {"name": "Eliezyer de Oliveira", "email": "eliezyer.deoliveira@gmail.com"} in project["authors"]
    assert project["urls"]["Homepage"] == "https://github.com/eliezyer/commsubspace"
    assert set(project["dependencies"]) >= {"numpy", "scipy", "scikit-learn"}


def test_license_is_mit_and_readme_exists():
    """LICENSE is the MIT text, README.md is present and is not empty."""
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("MIT License")
    assert "Eliezyer de Oliveira" in license_text
    assert (REPO_ROOT / "README.md").read_text(encoding="utf-8").strip()


def test_no_leftover_old_names():
    """No project file mentions the earlier repository or import names."""
    offenders = []
    for relative, text in _project_text_files():
        if any(literal in text for literal in FORBIDDEN_LITERALS) or OLD_PACKAGE_NAME.search(text):
            offenders.append(str(relative))
    assert not offenders, f"old names still present in: {offenders}"


def test_no_stale_package_folder_or_scratch_files():
    """The old package folder, setup.py and the scratch script are gone from the working tree."""
    for stale in ("communication_subspace", "setup.py", "temp_tests.py"):
        assert not (REPO_ROOT / stale).exists(), f"{stale} should have been removed"


def test_gitignore_covers_build_artifacts():
    """.gitignore lists the artifacts that must never be committed."""
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("__pycache__/", "*.egg-info/", "build/", "dist/", ".idea/"):
        assert pattern in gitignore


@pytest.mark.skipif(shutil.which("git") is None or not (REPO_ROOT / ".git").exists(),
                    reason="needs a git checkout")
def test_git_does_not_track_build_artifacts():
    """git tracks no build output, bytecode, IDE settings or egg-info."""
    tracked = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True,
                             check=True).stdout.splitlines()
    forbidden_dirs = {"build", "dist", "__pycache__", ".idea", ".vscode"}
    bad = [name for name in tracked
           if set(Path(name).parts) & forbidden_dirs or any(p.endswith(".egg-info") for p in Path(name).parts)]
    assert not bad, f"tracked build artifacts: {bad}"
