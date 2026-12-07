"""Generate the YAML catalogue and build Sphinx documentation on any platform."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from source.yaml_doc_generator import generate_yaml_docs

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", nargs="?", type=Path, default=DOCS / "build")
    parser.add_argument(
        "--templates-dir",
        type=Path,
        help="Render an existing catalogue without importing processing libraries.",
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    templates = (
        args.templates_dir.resolve()
        if args.templates_dir
        else output / "yaml_templates"
    )
    if args.templates_dir is None:
        sys.path.insert(0, str(ROOT))
        from httomo_backends.scripts.yaml_templates_generator import yaml_generator

        database = ROOT / "httomo_backends/methods_database/packages/backends"
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".templates-", dir=output) as temporary:
            stage = Path(temporary)
            for backend in ("tomopy", "httomolib", "httomolibgpu"):
                yaml_generator(
                    str(database / backend / f"{backend}_modules.yaml"),
                    str(stage / backend),
                    supported_only=True,
                )
            # Replace generated YAML only after every backend has succeeded.
            current = {path.relative_to(stage) for path in stage.rglob("*.yaml")}
            for path in templates.rglob("*.yaml"):
                if path.relative_to(templates) not in current:
                    path.unlink()
            shutil.copytree(stage, templates, dirs_exist_ok=True)
    count, modules = generate_yaml_docs(templates, DOCS / "source", output)
    print(
        f"Building documentation for {count} templates in {modules} modules.",
        flush=True,
    )
    # Match the companion libraries' source-page cache refresh.
    cache = output / "_modules"
    if cache.is_dir():
        if not cache.resolve().is_relative_to(output):
            raise ValueError(
                f"Source-page cache points outside the output directory: {cache}"
            )
        shutil.rmtree(cache)
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "sphinx",
            "-W",
            "--keep-going",
            "-E",
            "-a",
            "-b",
            "html",
            str(DOCS / "source"),
            str(output),
        ]
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ImportError, OSError, ValueError) as exc:
        print(f"Documentation build failed: {exc}", file=sys.stderr)
        print(
            "To render an existing catalogue without backend imports, pass "
            "--templates-dir PATH. See development/documentation in the docs.",
            file=sys.stderr,
        )
        raise SystemExit(1)
