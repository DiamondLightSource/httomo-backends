"""Protect the release gate against incomplete template archives and wrong tags."""

import importlib.util
import io
from pathlib import Path
import tarfile
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "distribution_checks", ROOT / "ci/check_distributions.py"
)
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)


@pytest.fixture
def distribution(tmp_path):
    root = tmp_path / "checkout"
    package = root / "httomo_backends"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    for backend in ("tomopy", "httomolib", "httomolibgpu"):
        base = package / f"methods_database/packages/backends/{backend}"
        base.mkdir(parents=True)
        (base / f"{backend}.yaml").write_text("prep:\n  example:\n    run: {}\n")
    return root, tmp_path / "dist"


def archives(root, directory, *, omitted=None, version="1.2.3", source_version=None):
    directory.mkdir(exist_ok=True)
    required = checks.required_resources(root, True)
    metadata = f"Metadata-Version: 2.4\nName: httomo-backends\nVersion: {version}\n"
    with ZipFile(directory / "httomo_backends-1.2.3-py3-none-any.whl", "w") as archive:
        for name in required - {omitted}:
            archive.writestr(name, "placeholder resource")
        archive.writestr("httomo_backends-1.2.3.dist-info/METADATA", metadata)
    metadata = metadata.replace(
        f"Version: {version}", f"Version: {source_version or version}"
    )
    with tarfile.open(directory / "httomo_backends-1.2.3.tar.gz", "w:gz") as archive:
        content = {name: b"placeholder resource" for name in required - {omitted}}
        content.update(
            {"PKG-INFO": metadata.encode(), "pyproject.toml": b"", "README.rst": b""}
        )
        for name, data in content.items():
            entry = tarfile.TarInfo(f"httomo_backends-1.2.3/{name}")
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))


def test_release_gate_accepts_complete_archives(distribution):
    root, directory = distribution
    archives(root, directory)
    assert (
        checks.check_distributions(
            directory,
            root=root,
            require_backend_templates=True,
            expected_version="v1.2.3",
        )
        == "1.2.3"
    )


def test_release_gate_rejects_missing_backend_template(distribution):
    root, directory = distribution
    archives(
        root,
        directory,
        omitted="httomo_backends/yaml_templates/httomolibgpu/httomolibgpu.prep.example/run.yaml",
    )
    with pytest.raises(ValueError, match="Wheel missing resources"):
        checks.check_distributions(directory, root=root, require_backend_templates=True)


def test_release_gate_rejects_tag_version_mismatch(distribution):
    root, directory = distribution
    archives(root, directory)
    with pytest.raises(ValueError, match="does not match tag"):
        checks.check_distributions(directory, root=root, expected_version="1.2.4")


def test_release_gate_rejects_different_archive_versions(distribution):
    root, directory = distribution
    archives(root, directory, source_version="1.2.4")
    with pytest.raises(ValueError, match="versions disagree"):
        checks.check_distributions(directory, root=root)
