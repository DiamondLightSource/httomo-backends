"""Check the installed core wheel without CUDA or processing-library imports."""

from importlib import resources
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys

import httomo_backends
from httomo_backends.methods_database.query import MethodsDatabaseQuery, Pattern
import yaml


def test_package_is_loaded_outside_the_checkout(installed_wheel_environment):
    checkout = Path(__file__).resolve().parents[1]
    assert (
        not Path(httomo_backends.__file__)
        .resolve()
        .is_relative_to(checkout / "httomo_backends")
    )


def test_processing_libraries_are_absent_from_wheel_environment(
    installed_wheel_environment,
):
    for package in ("cupy", "tomobar", "httomolib", "httomolibgpu", "tomopy"):
        assert find_spec(package) is None


def test_processing_libraries_are_not_needed_for_core_tests(tmp_path):
    # Installed processing libraries are valid in a developer environment.
    # Prove independence by blocking their imports in a fresh interpreter,
    # including attempted optional imports which a library might catch.
    package_parent = str(Path(httomo_backends.__file__).resolve().parent.parent)
    script = """
import importlib.abc
import sys
sys.path.insert(0, sys.argv[1])
blocked = {'cupy', 'tomobar', 'httomolib', 'httomolibgpu', 'tomopy'}
attempted = []
class NoProcessingImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            attempted.append(fullname)
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, NoProcessingImports())
import httomo_backends
from httomo_backends.methods_database.query import MethodsDatabaseQuery, Pattern
from httomo_backends.scripts.validate_database import main
query = MethodsDatabaseQuery('httomolib.prep.normalize', 'dark_flat_field_correction')
assert query.get_pattern() == Pattern.projection
assert query.get_implementation() == 'cpu'
assert main([]) == 0
assert not attempted, attempted
assert not blocked.intersection(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, package_parent],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_database_and_module_lists_are_packaged():
    package = resources.files("httomo_backends")
    for backend in ("tomopy", "httomolib", "httomolibgpu"):
        base = package / "methods_database" / "packages" / "backends" / backend
        database = yaml.safe_load((base / f"{backend}.yaml").read_text())
        modules = yaml.safe_load((base / f"{backend}_modules.yaml").read_text())
        registered = {
            f"{backend}.{category}.{module}"
            for category, group in database.items()
            for module in group
        }
        assert set(modules) == registered


def test_builtin_templates_are_packaged():
    templates = resources.files("httomo_backends") / "yaml_templates" / "httomo"
    for module, method in (
        ("httomo.methods", "calculate_stats"),
        ("httomo.methods", "save_intermediate_data"),
        ("httomo.data.hdf.loaders", "standard_tomo"),
    ):
        data = yaml.safe_load((templates / module / f"{method}.yaml").read_text())
        assert data[0]["module_path"] == module
        assert data[0]["method"] == method


def test_installed_method_query_reads_packaged_database():
    query = MethodsDatabaseQuery(
        "httomolib.prep.normalize", "dark_flat_field_correction"
    )
    assert query.get_pattern() == Pattern.projection
    assert query.get_implementation() == "cpu"
