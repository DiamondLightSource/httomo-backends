"""Validate method metadata without importing processing libraries.

Run ``python -m httomo_backends.scripts.validate_database`` before packaging.
Registered module/iterative memory estimators must exist in supporting source.
Missing padding/shape support is reported as warnings until that integration is
complete; ``--strict-support`` makes those warnings fail the command too.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1] / "methods_database/packages"
BACKENDS = ("tomopy", "httomolib", "httomolibgpu")
FLAGS = {"output_dims_change", "save_result_default", "padding"}
FIELDS = FLAGS | {"pattern", "implementation", "memory_gpu"}


class UniqueKeyLoader(yaml.SafeLoader):
    """Keep SafeLoader's protections and reject overwritten mapping entries."""

    def construct_mapping(self, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise yaml.constructor.ConstructorError(
                    None, None, "mapping keys must be strings", key_node.start_mark
                )
            if key in mapping:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key {key!r}", key_node.start_mark
                )
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


@dataclass
class ValidationResult:
    methods: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _load(path, result):
    try:
        value = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
        if value is None:
            result.errors.append(f"{path}: expected a nonempty YAML document")
        return value
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        result.errors.append(f"{path}: {exc}")
        return None


def _null(value):
    # Older database entries use the string "None", including multipliers.
    return value is None or value == "None"


def _memory_errors(value):
    if _null(value):
        return []
    if isinstance(value, list):
        # The query API also accepts [{multiplier: ...}, {method: ...}].
        merged = {}
        for part in value:
            if not isinstance(part, dict) or not part:
                return ["expected a nonempty list of memory field mappings"]
            if merged.keys() & part.keys():
                return ["duplicate memory fields in legacy list"]
            merged.update(part)
        value = merged
    if not isinstance(value, dict):
        return ["expected null, 'None', a mapping or a legacy list of mappings"]
    errors = []
    for key in sorted({"method", "multiplier"} - value.keys()):
        errors.append(f"missing required field {key}")
    for key in sorted(value.keys() - {"method", "multiplier"}):
        errors.append(f"unknown field {key}")
    method = value.get("method")
    if "method" in value and method not in ("direct", "module", "iterative"):
        errors.append("method must be direct, module or iterative")
    if "multiplier" in value:
        multiplier = value["multiplier"]
        numeric = type(multiplier) in (int, float)
        if method == "direct":
            if (
                not numeric
                or (type(multiplier) is float and not math.isfinite(multiplier))
                or multiplier < 0
            ):
                errors.append("direct multiplier must be a finite nonnegative number")
        elif method in ("module", "iterative") and not _null(multiplier):
            errors.append("module/iterative multiplier must be null or 'None'")
    return errors


def _metadata(info, method, result):
    result.methods += 1
    if not isinstance(info, dict):
        result.errors.append(f"{method}: expected a method metadata mapping")
        return
    for key in sorted(FIELDS - info.keys()):
        result.errors.append(f"{method}: missing required field {key}")
    for key in sorted(info.keys() - FIELDS):
        result.errors.append(f"{method}: unknown field {key}")
    for key in sorted(FLAGS & info.keys()):
        if type(info[key]) is not bool:
            result.errors.append(f"{method}: {key} must be a YAML boolean")
    for key, allowed in (
        ("pattern", ("projection", "sinogram", "all")),
        ("implementation", ("cpu", "gpu", "gpu_cupy")),
    ):
        if key in info and info[key] not in allowed:
            result.errors.append(f"{method}: {key} must be one of {allowed}")
    if "memory_gpu" in info:
        for error in _memory_errors(info["memory_gpu"]):
            result.errors.append(f"{method}: memory_gpu: {error}")


def _methods(data, prefix, result, depth=None, ancestors=frozenset()):
    """Walk fixed-depth backend trees and the variable-depth HTTomo namespace."""
    if id(data) in ancestors:
        result.errors.append(f"{prefix}: recursive YAML namespace")
        return {}
    if depth == 0 or (
        depth is None
        and isinstance(data, dict)
        and (
            not data
            or FIELDS & data.keys()
            or any(not isinstance(v, dict) for v in data.values())
        )
    ):
        if depth is None and prefix.count(".") < 2:
            result.errors.append(f"{prefix}: expected module and method namespaces")
            return {}
        _metadata(data, prefix, result)
        return {prefix: data}
    if not isinstance(data, dict) or not data:
        result.errors.append(f"{prefix}: expected a nonempty namespace mapping")
        return {}
    methods = {}
    for name, child in data.items():
        if not name.isidentifier():
            result.errors.append(f"{prefix}: invalid Python name {name!r}")
            continue
        methods.update(
            _methods(
                child,
                f"{prefix}.{name}",
                result,
                None if depth is None else depth - 1,
                ancestors | {id(data)},
            )
        )
    return methods


def _module_list(data, package, methods, result):
    if not isinstance(data, list) or not data:
        result.errors.append(f"{package}: module list must be a nonempty list")
        return
    modules = set()
    for module in data:
        if (
            not isinstance(module, str)
            or not module.startswith(package + ".")
            or len(module.split(".")) != 3
            or not all(part.isidentifier() for part in module.split("."))
        ):
            result.errors.append(f"{package}: invalid module list entry {module!r}")
        elif module in modules:
            result.errors.append(f"{package}: duplicate module list entry {module}")
        else:
            modules.add(module)
    registered = {name.rsplit(".", 1)[0] for name in methods}
    for module in sorted(registered - modules):
        result.errors.append(f"{module}: registered module missing from module list")
    for module in sorted(modules - registered):
        result.errors.append(f"{module}: listed module has no registered methods")


def _support(root, methods, result):
    cache = {}
    for method, info in sorted(methods.items()):
        if not isinstance(info, dict):
            continue
        package, *modules, name = method.split(".")
        path = (
            (root / "backends" / package / "supporting_funcs")
            .joinpath(*modules)
            .with_suffix(".py")
        )
        requirements = [
            (f"{flag}=true", prefix, result.warnings)
            for flag, prefix in (
                ("padding", "_calc_padding_"),
                ("output_dims_change", "_calc_output_dim_"),
            )
            if info.get(flag) is True
        ]
        memory = info.get("memory_gpu")
        # Invalid metadata has already been reported. Only valid callable
        # strategies require source support; direct/null entries need none.
        if not _null(memory) and not _memory_errors(memory):
            if isinstance(memory, list):
                memory = {key: value for part in memory for key, value in part.items()}
            strategy = memory["method"]
            prefix = {
                "module": "_calc_memory_bytes_",
                "iterative": "_calc_memory_bytes_for_slices_",
            }.get(strategy)
            if prefix is not None:
                requirements.append(
                    (f"memory_gpu.method={strategy}", prefix, result.errors)
                )
        for declaration, prefix, messages in requirements:
            if path not in cache:
                try:
                    tree = ast.parse(path.read_text(encoding="utf-8"))
                    cache[path] = {
                        n.name for n in tree.body if isinstance(n, ast.FunctionDef)
                    }
                except FileNotFoundError:
                    cache[path] = "supporting module is missing"
                except (OSError, UnicodeError, SyntaxError) as exc:
                    cache[path] = str(exc)
            functions = cache[path]
            function = prefix + name
            if isinstance(functions, str):
                messages.append(
                    f"{method}: {declaration}; cannot verify {function} in {path.relative_to(root)}: {functions}"
                )
            elif function not in functions:
                messages.append(
                    f"{method}: {declaration}; missing {function} in {path.relative_to(root)}"
                )


def validate_database(root: Path = ROOT) -> ValidationResult:
    """Check metadata, module lists and declared memory/padding/shape support."""
    root = Path(root)
    result = ValidationResult()
    internal = _load(root / "httomo.yaml", result)
    if internal is not None:
        methods = _methods(internal, "httomo", result)
        _support(root, methods, result)
    directories = root / "backends"
    packages = set(BACKENDS)
    if directories.is_dir():
        packages.update(
            path.name
            for path in directories.iterdir()
            if path.is_dir() and path.name != "__pycache__"
        )
    for package in sorted(packages):
        if not package.isidentifier():
            result.errors.append(f"Invalid backend directory name {package!r}")
            continue
        base = directories / package
        database = _load(base / f"{package}.yaml", result)
        modules = _load(base / f"{package}_modules.yaml", result)
        if database is None:
            continue
        methods = _methods(database, package, result, depth=3)
        _module_list(modules, package, methods, result)
        _support(root, methods, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="Method database packages directory"
    )
    parser.add_argument(
        "--strict-support",
        action="store_true",
        help="Fail on missing padding/output-dimension support too",
    )
    args = parser.parse_args(argv)
    result = validate_database(args.root)
    for message in result.errors:
        print(f"ERROR: {message}")
    for message in result.warnings:
        print(f"WARNING: {message}")
    print(
        f"Checked {result.methods} methods: {len(result.errors)} metadata errors, {len(result.warnings)} support warnings."
    )
    return int(bool(result.errors or (args.strict_support and result.warnings)))


if __name__ == "__main__":
    raise SystemExit(main())
