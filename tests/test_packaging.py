"""The optional engines must be installable: right package names, right Python version."""

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

PROJECT = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text("utf-8"))["project"]

# Names on PyPI and the oldest Python their current releases accept (checked 2026-12-28)
ENGINES = {"sundic": ("sun-dic", "3.12"), "pyvale": ("pyvale", "3.11")}


@pytest.mark.parametrize("extra", ENGINES)
def test_engine_extra_names_the_right_package(extra):
    name, _ = ENGINES[extra]
    reqs = [Requirement(r) for r in PROJECT["optional-dependencies"][extra]]
    assert [canonicalize_name(r.name) for r in reqs] == [name]


@pytest.mark.parametrize("extra", ENGINES)
def test_every_supported_python_can_install_the_engine(extra):
    _, oldest = ENGINES[extra]
    supported = SpecifierSet(PROJECT["requires-python"])
    too_old = [f"3.{m}" for m in range(8, int(oldest.split(".")[1]))]
    assert not [v for v in too_old if supported.contains(v)]
