"""Optional libraries must not become implicit requirements of the core."""

from importlib.metadata import metadata, requires

from packaging.requirements import Requirement
import pytest

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomo_backends.scripts import yaml_templates_generator as templates


def test_wheel_dependency_groups(installed_wheel_environment):
    requirements = [Requirement(value) for value in requires("httomo-backends")]

    def active(extra):
        return {
            requirement.name.lower()
            for requirement in requirements
            if requirement.marker is None
            or requirement.marker.evaluate({"extra": extra})
        }

    core = {"numpy", "pyyaml", "ruamel.yaml"}
    assert active("") == core
    assert set(metadata("httomo-backends").get_all("Provides-Extra")) == {
        "gpu",
        "cpu-backends",
        "dev",
        "docs",
    }
    assert active("gpu") - core == {
        "cupy",
        "nvtx",
        "astra-toolbox",
        "tomobar",
        "httomolibgpu",
    }
    assert active("cpu-backends") - core == {"httomolib"}
    for extra in ("dev", "docs"):
        assert not active(extra) & {"cupy", "tomobar", "httomolibgpu", "tomopy"}


@pytest.mark.parametrize(
    "module, missing, advice",
    [
        ("httomolibgpu.prep.phase", "httomolibgpu", "httomo-backends[gpu]"),
        ("httomolibgpu.recon.algorithm", "tomobar.reconstruction", "compatibility"),
        ("httomolib.misc.morph", "httomolib", "httomo-backends[cpu-backends]"),
        ("tomopy.prep.stripe", "tomopy", "conda install -c conda-forge tomopy"),
    ],
)
def test_support_import_explains_missing_optional_dependencies(
    monkeypatch, module, missing, advice
):
    failure = ModuleNotFoundError("missing dependency", name=missing)

    def missing_import(name):
        raise failure

    monkeypatch.setattr(
        "httomo_backends.methods_database.query.import_module", missing_import
    )
    with pytest.raises(ModuleNotFoundError, match="Cannot load support") as caught:
        MethodsDatabaseQuery(module, "example")._import_supporting_funcs_module()
    assert advice in str(caught.value)
    assert caught.value.name == missing
    assert caught.value.__cause__ is failure


@pytest.mark.parametrize(
    "failure",
    [
        ModuleNotFoundError("missing helper", name="httomo_backends.missing"),
        ImportError("broken implementation"),
        RuntimeError("broken implementation"),
    ],
)
def test_support_import_preserves_internal_failures(monkeypatch, failure):
    def broken_import(name):
        raise failure

    monkeypatch.setattr(
        "httomo_backends.methods_database.query.import_module", broken_import
    )
    with pytest.raises(type(failure)) as caught:
        MethodsDatabaseQuery(
            "httomolibgpu.prep.phase", "example"
        )._import_supporting_funcs_module()
    assert caught.value is failure


def test_generator_explains_missing_backend_without_writing(monkeypatch, tmp_path):
    modules = tmp_path / "modules.yaml"
    modules.write_text("- httomolibgpu.prep.phase\n")

    def missing_import(name):
        raise ModuleNotFoundError("missing backend", name="httomolibgpu")

    monkeypatch.setattr(templates.importlib, "import_module", missing_import)
    output = tmp_path / "templates"
    with pytest.raises(ModuleNotFoundError, match=r"httomo-backends\[gpu\]"):
        templates.yaml_generator(str(modules), str(output))
    assert not output.exists()
