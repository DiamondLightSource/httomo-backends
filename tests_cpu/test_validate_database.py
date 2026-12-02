"""Database validation must catch malformed metadata without backend imports."""

from copy import deepcopy
from pathlib import Path
import os
import subprocess
import sys

import pytest
import yaml

from httomo_backends.scripts import validate_database as checks

INFO = {
    "pattern": "projection",
    "implementation": "cpu",
    "output_dims_change": False,
    "save_result_default": False,
    "padding": False,
    "memory_gpu": None,
}


@pytest.fixture
def database(tmp_path):
    root = tmp_path / "packages"
    root.mkdir()
    (root / "httomo.yaml").write_text(
        yaml.safe_dump(
            {"methods": {"run": INFO}, "data": {"hdf": {"loaders": {"load": INFO}}}}
        )
    )
    for backend in checks.BACKENDS:
        base = root / "backends" / backend
        base.mkdir(parents=True)
        (base / f"{backend}.yaml").write_text(
            yaml.safe_dump({"prep": {"example": {"run": INFO}}})
        )
        (base / f"{backend}_modules.yaml").write_text(
            yaml.safe_dump([f"{backend}.prep.example"])
        )
    return root


def write_info(root, **changes):
    info = deepcopy(INFO)
    info.update(changes)
    path = root / "backends/tomopy/tomopy.yaml"
    path.write_text(yaml.safe_dump({"prep": {"example": {"run": info}}}))
    return path


def test_valid_database_includes_variable_depth_internal_methods(database):
    result = checks.validate_database(database)
    assert result.methods == 5
    assert result.errors == result.warnings == []


@pytest.mark.parametrize("field", sorted(checks.FIELDS))
def test_every_required_field_is_checked(database, field):
    path = write_info(database)
    data = yaml.safe_load(path.read_text())
    del data["prep"]["example"]["run"][field]
    path.write_text(yaml.safe_dump(data))
    assert (
        f"tomopy.prep.example.run: missing required field {field}"
        in checks.validate_database(database).errors
    )


@pytest.mark.parametrize("field", sorted(checks.FLAGS))
@pytest.mark.parametrize("value", ["False", 0, 1, None, [], {}])
def test_flags_require_actual_booleans(database, field, value):
    write_info(database, **{field: value})
    assert (
        f"tomopy.prep.example.run: {field} must be a YAML boolean"
        in checks.validate_database(database).errors
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("pattern", "invalid"),
        ("pattern", []),
        ("implementation", "cuda"),
        ("implementation", {}),
    ],
)
def test_invalid_enums_are_reported(database, field, value):
    write_info(database, **{field: value})
    assert any(
        f"{field} must be one of" in message
        for message in checks.validate_database(database).errors
    )


def test_unknown_metadata_field_is_rejected(database):
    write_info(database, paddding=False)
    assert (
        "tomopy.prep.example.run: unknown field paddding"
        in checks.validate_database(database).errors
    )


@pytest.mark.parametrize(
    "value",
    [
        None,
        "None",
        {"method": "direct", "multiplier": 0},
        {"method": "direct", "multiplier": 2.5},
        {"method": "module", "multiplier": None},
        {"method": "module", "multiplier": "None"},
        {"method": "iterative", "multiplier": "None"},
        [{"method": "direct"}, {"multiplier": 2}],
        [{"method": "module"}, {"multiplier": None}],
        [{"method": "iterative"}, {"multiplier": "None"}],
    ],
)
def test_existing_memory_formats_are_accepted(database, value):
    write_info(database, memory_gpu=value)
    path = database / "backends/tomopy/supporting_funcs/prep/example.py"
    path.parent.mkdir(parents=True)
    path.write_text(
        "def _calc_memory_bytes_run(shape, dtype, **kwargs): pass\n"
        "def _calc_memory_bytes_for_slices_run(shape, dtype, **kwargs): pass\n"
    )
    assert checks.validate_database(database).errors == []


@pytest.mark.parametrize(
    "value,expected",
    [
        ([], "missing required field"),
        (3, "expected null"),
        ({"method": "direct"}, "missing required field multiplier"),
        ({"multiplier": 1}, "missing required field method"),
        ({"method": "unknown", "multiplier": None}, "method must be"),
        ({"method": "direct", "multiplier": True}, "finite nonnegative"),
        ({"method": "direct", "multiplier": -1}, "finite nonnegative"),
        ({"method": "direct", "multiplier": float("inf")}, "finite nonnegative"),
        ({"method": "direct", "multiplier": float("nan")}, "finite nonnegative"),
        ({"method": "direct", "multiplier": "2"}, "finite nonnegative"),
        ({"method": "module", "multiplier": 1}, "must be null"),
        ({"method": "direct", "multiplier": 1, "other": 0}, "unknown field other"),
        ([{"method": "direct"}, {"method": "module"}], "duplicate memory fields"),
        (["direct"], "nonempty list of memory field mappings"),
    ],
)
def test_malformed_memory_configuration_is_rejected(database, value, expected):
    write_info(database, memory_gpu=value)
    assert any(
        expected in message for message in checks.validate_database(database).errors
    )


@pytest.mark.parametrize(
    "content",
    [
        "prep: {}\nprep: {}\n",
        "prep:\n  example:\n    run:\n      padding: true\n      padding: false\n",
        "prep:\n  example:\n    run:\n      memory_gpu:\n        method: direct\n        method: module\n",
    ],
)
def test_duplicate_yaml_keys_at_all_levels_are_rejected(database, content):
    (database / "backends/tomopy/tomopy.yaml").write_text(content)
    assert any(
        "duplicate key" in message
        for message in checks.validate_database(database).errors
    )


@pytest.mark.parametrize(
    "content",
    [
        "",
        "null",
        "[]",
        "prep: []",
        "prep:\n  example: []",
        "prep:\n  example:\n    run: []",
        "1: {}",
        "!!python/object:example {}",
    ],
)
def test_invalid_yaml_structure_is_reported(database, content):
    (database / "backends/tomopy/tomopy.yaml").write_text(content)
    assert checks.validate_database(database).errors


def test_recursive_internal_namespace_is_reported(database):
    (database / "httomo.yaml").write_text("methods: &recursive\n  other: *recursive\n")
    assert any(
        "recursive YAML namespace" in message
        for message in checks.validate_database(database).errors
    )


@pytest.mark.parametrize(
    "content,expected",
    [
        ("- tomopy.prep.other\n", "registered module missing"),
        (
            "- tomopy.prep.example\n- tomopy.prep.example\n",
            "duplicate module list entry",
        ),
        ("- httomolib.prep.example\n", "invalid module list entry"),
        (
            "- tomopy.prep.example\n- tomopy.prep.extra\n",
            "listed module has no registered methods",
        ),
        ("{}", "module list must be a nonempty list"),
    ],
)
def test_module_lists_must_match_registrations(database, content, expected):
    (database / "backends/tomopy/tomopy_modules.yaml").write_text(content)
    assert any(
        expected in message for message in checks.validate_database(database).errors
    )


def test_missing_database_is_an_error(database):
    (database / "backends/tomopy/tomopy.yaml").unlink()
    assert any(
        "tomopy.yaml" in message
        for message in checks.validate_database(database).errors
    )


def test_missing_support_warns_and_can_be_made_blocking(database, capsys):
    write_info(database, padding=True, output_dims_change=True)
    result = checks.validate_database(database)
    assert result.errors == []
    assert len(result.warnings) == 2
    assert checks.main(["--root", str(database)]) == 0
    assert checks.main(["--root", str(database), "--strict-support"]) == 1
    assert "WARNING: tomopy.prep.example.run" in capsys.readouterr().out


def test_support_is_inspected_without_importing_or_executing_it(database):
    write_info(database, padding=True, output_dims_change=True)
    path = database / "backends/tomopy/supporting_funcs/prep/example.py"
    path.parent.mkdir(parents=True)
    path.write_text(
        "raise AssertionError('must not execute')\nimport unavailable_gpu_backend\n"
        "def _calc_padding_run(**kwargs): pass\n"
        "def _calc_output_dim_run(shape, **kwargs): pass\n"
    )
    result = checks.validate_database(database)
    assert result.errors == result.warnings == []


def test_internal_method_support_is_checked_too(database):
    path = database / "httomo.yaml"
    data = yaml.safe_load(path.read_text())
    data["data"]["hdf"]["loaders"]["load"]["padding"] = True
    path.write_text(yaml.safe_dump(data))
    result = checks.validate_database(database)
    assert result.errors == []
    assert any(
        "httomo.data.hdf.loaders.load" in message and "_calc_padding_load" in message
        for message in result.warnings
    )


def test_cli_fails_on_structural_errors(database, capsys):
    write_info(database, pattern="invalid")
    assert checks.main(["--root", str(database)]) == 1
    assert "ERROR: tomopy.prep.example.run: pattern" in capsys.readouterr().out


def test_database_passes_without_loading_processing_libraries(tmp_path):
    # A fresh interpreter also checks the documented module entry point and imports.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, sys.argv.pop()); from httomo_backends.scripts.validate_database import main; code = main([]); assert not {'numpy', 'cupy', 'tomopy', 'httomolib', 'httomolibgpu', 'tomobar'} & sys.modules.keys(); sys.exit(code)",
            str(Path(checks.__file__).resolve().parents[2]),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "0 metadata errors" in result.stdout


@pytest.mark.parametrize(
    "strategy,prefix",
    [
        ("module", "_calc_memory_bytes_"),
        ("iterative", "_calc_memory_bytes_for_slices_"),
    ],
)
@pytest.mark.parametrize("legacy", [False, True])
def test_missing_memory_estimator_fails_without_strict_support(
    database, capsys, strategy, prefix, legacy
):
    memory = {"method": strategy, "multiplier": None}
    if legacy:
        memory = [{key: value} for key, value in memory.items()]
    write_info(database, memory_gpu=memory)
    result = checks.validate_database(database)
    assert result.warnings == []
    assert len(result.errors) == 1
    assert f"memory_gpu.method={strategy}" in result.errors[0]
    assert prefix + "run" in result.errors[0]
    assert "supporting module is missing" in result.errors[0]
    assert checks.main(["--root", str(database)]) == 1
    assert "ERROR: tomopy.prep.example.run" in capsys.readouterr().out


@pytest.mark.parametrize(
    "strategy,prefix",
    [
        ("module", "_calc_memory_bytes_"),
        ("iterative", "_calc_memory_bytes_for_slices_"),
    ],
)
@pytest.mark.parametrize(
    "source",
    [
        "def {prefix}other(*args): pass\n",
        "def outer():\n    def {prefix}run(*args): pass\n",
        "def broken(:\n",
    ],
)
def test_memory_estimator_requires_matching_top_level_function(
    database, strategy, prefix, source
):
    write_info(database, memory_gpu={"method": strategy, "multiplier": None})
    path = database / "backends/tomopy/supporting_funcs/prep/example.py"
    path.parent.mkdir(parents=True)
    path.write_text(source.format(prefix=prefix))
    result = checks.validate_database(database)
    assert len(result.errors) == 1
    assert prefix + "run" in result.errors[0]
    assert result.warnings == []


@pytest.mark.parametrize(
    "strategy,prefix",
    [
        ("module", "_calc_memory_bytes_"),
        ("iterative", "_calc_memory_bytes_for_slices_"),
    ],
)
def test_memory_support_never_imports_or_executes_processing_code(
    database, strategy, prefix
):
    write_info(database, memory_gpu={"method": strategy, "multiplier": None})
    path = database / "backends/tomopy/supporting_funcs/prep/example.py"
    path.parent.mkdir(parents=True)
    path.write_text(
        "import unavailable_gpu_backend\n"
        "raise AssertionError('must not execute')\n"
        f"def {prefix}run(shape, dtype, **kwargs):\n"
        "    raise AssertionError('must not call')\n"
    )
    result = checks.validate_database(database)
    assert result.errors == result.warnings == []


@pytest.mark.parametrize(
    "memory", [None, "None", {"method": "direct", "multiplier": 2}]
)
def test_non_callable_memory_modes_do_not_require_support_source(database, memory):
    write_info(database, memory_gpu=memory)
    result = checks.validate_database(database)
    assert result.errors == result.warnings == []
