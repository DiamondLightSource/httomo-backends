"""Check package resources and release versions in both wheel and source archive."""

from __future__ import annotations

import argparse
from email.parser import BytesParser
from pathlib import Path
import tarfile
from zipfile import ZipFile

from packaging.version import Version
import yaml

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "httomo_backends"


def required_resources(root: Path, require_backend_templates: bool) -> set[str]:
    """Include code, database files, pipelines and every required method template."""
    package = root / PACKAGE
    resources = {path.relative_to(root).as_posix() for path in package.rglob("*.py")}
    for directory in ("methods_database/packages", "pipelines_full"):
        resources.update(
            path.relative_to(root).as_posix()
            for path in (package / directory).rglob("*.yaml")
        )
    resources.update(
        path.relative_to(root).as_posix()
        for path in (package / "yaml_templates/httomo").rglob("*.yaml")
    )
    if require_backend_templates:
        for backend in ("tomopy", "httomolib", "httomolibgpu"):
            database = (
                package / f"methods_database/packages/backends/{backend}/{backend}.yaml"
            )
            for category, modules in yaml.safe_load(
                database.read_text(encoding="utf-8")
            ).items():
                for module, methods in modules.items():
                    for method in methods:
                        resources.add(
                            f"{PACKAGE}/yaml_templates/{backend}/"
                            f"{backend}.{category}.{module}/{method}.yaml"
                        )
    return resources


def check_distributions(
    directory: Path,
    *,
    root: Path = ROOT,
    require_backend_templates: bool = False,
    expected_version: str | None = None,
) -> str:
    """Reject incomplete or inconsistent release artifacts before publication."""
    wheels = sorted(directory.glob("*.whl"))
    sources = sorted(directory.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        raise ValueError("Expected exactly one wheel and one source distribution")
    required = required_resources(root, require_backend_templates)
    versions = []
    with ZipFile(wheels[0]) as archive:
        names = set(archive.namelist())
        missing = required - names
        if missing:
            raise ValueError(f"Wheel missing resources: {sorted(missing)}")
        metadata = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata) != 1:
            raise ValueError("Wheel must contain exactly one METADATA file")
        message = BytesParser().parsebytes(archive.read(metadata[0]))
        if message["Name"] != "httomo-backends":
            raise ValueError(f"Unexpected distribution: {message['Name']}")
        versions.append(Version(message["Version"]))
    with tarfile.open(sources[0], "r:gz") as archive:
        members = {
            member.name.partition("/")[2]: member
            for member in archive.getmembers()
            if member.isfile()
        }
        missing = (
            required | {"PKG-INFO", "pyproject.toml", "README.rst"}
        ) - members.keys()
        if missing:
            raise ValueError(
                f"Source distribution missing resources: {sorted(missing)}"
            )
        stream = archive.extractfile(members["PKG-INFO"])
        if stream is None:
            raise ValueError("Cannot read source distribution metadata")
        message = BytesParser().parsebytes(stream.read())
        versions.append(Version(message["Version"]))
    if versions[0] != versions[1]:
        raise ValueError(f"Wheel and source distribution versions disagree: {versions}")
    if expected_version is not None and versions[0] != Version(expected_version):
        raise ValueError(
            f"Package version {versions[0]} does not match tag {expected_version}"
        )
    return str(versions[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--require-backend-templates", action="store_true")
    parser.add_argument("--expected-version")
    args = parser.parse_args()
    try:
        version = check_distributions(
            args.directory,
            require_backend_templates=args.require_backend_templates,
            expected_version=args.expected_version,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Distribution validation failed: {exc}\n")
    print(f"Validated wheel and source distribution, version {version}.")


if __name__ == "__main__":
    main()
