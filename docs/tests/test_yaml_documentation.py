"""Regression checks for catalogue downloads and repeated documentation builds."""

import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock
from zipfile import ZipFile

DOCS = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "yaml_documentation", DOCS / "source/yaml_doc_generator.py"
)
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)
sys.path.insert(0, str(DOCS))
builder_spec = importlib.util.spec_from_file_location(
    "documentation_builder", DOCS / "build_docs.py"
)
builder = importlib.util.module_from_spec(builder_spec)
builder_spec.loader.exec_module(builder)


class CatalogueTests(unittest.TestCase):
    def setUp(self):
        (DOCS / "build").mkdir(exist_ok=True)
        self.temporary = TemporaryDirectory(
            prefix="catalogue test ", dir=DOCS / "build"
        )
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.templates = self.root / "templates with spaces"
        self.source = self.root / "source"
        self.output = self.root / "output"

    def template(self, method="run", module="httomolib.misc.example", extra=""):
        path = self.templates / "httomolib" / module / f"{method}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"- module_path: {module}\n  method: {method}\n"
            + "  parameters:\n    strength: 1.0\n"
            + extra,
            encoding="utf-8",
        )
        return path

    def generate(self):
        return generator.generate_yaml_docs(self.templates, self.source, self.output)

    def test_downloads_preserve_sources_and_repeated_builds(self):
        first = self.template()
        second = self.template("other")
        originals = {p: p.read_bytes() for p in (first, second)}
        self.assertEqual(self.generate(), (2, 1))
        page = self.source / "api/httomolib.misc.example.rst"
        before = page.read_bytes()
        self.generate()
        self.assertEqual(page.read_bytes(), before)
        self.assertEqual(page.read_text().count(".. dropdown:: run.yaml"), 1)
        self.assertNotIn("\\", page.read_text())
        with ZipFile(self.output / "yaml_templates.zip") as archive:
            for path, content in originals.items():
                self.assertEqual(
                    archive.read(f"{path.parent.name}/{path.name}"), content
                )
                self.assertEqual(path.read_bytes(), content)
            combined = archive.read("httomolib.misc.example/download_all.yaml").decode()
            self.assertIn("method: run", combined)
            self.assertIn("method: other", combined)

    def test_legacy_tags_are_preserved_without_constructing_values(self):
        path = self.template(extra="    pad: !!python/tuple [1, 2]\n")
        original = path.read_bytes()
        self.generate()
        with ZipFile(self.output / "yaml_templates.zip") as archive:
            self.assertEqual(archive.read(f"{path.parent.name}/{path.name}"), original)

    def test_stale_generated_pages_are_removed_and_other_pages_are_kept(self):
        path = self.template()
        self.generate()
        manual = self.source / "api/manual.rst"
        manual.write_text("Manually maintained documentation", encoding="utf-8")
        path.unlink()
        self.template(module="httomolib.misc.replacement")
        self.generate()
        self.assertFalse((self.source / "api/httomolib.misc.example.rst").exists())
        self.assertEqual(manual.read_text(), "Manually maintained documentation")

    def test_invalid_catalogue_leaves_existing_pages_and_archive_intact(self):
        path = self.template()
        self.generate()
        archive = self.output / "yaml_templates.zip"
        original = archive.read_bytes()
        page = self.source / "api/httomolib.misc.example.rst"
        original_page = page.read_bytes()
        path.write_text("- module_path: httomolib.misc.example\n  method: wrong\n")
        with self.assertRaisesRegex(ValueError, "identity"):
            self.generate()
        self.assertEqual(archive.read_bytes(), original)
        self.assertEqual(page.read_bytes(), original_page)

    def test_empty_catalogue_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "No method templates"):
            self.generate()
        self.assertFalse(self.output.exists())

    def test_command_line_works_from_another_directory(self):
        self.template()
        result = subprocess.run(
            [
                sys.executable,
                str(DOCS / "source/yaml_doc_generator.py"),
                "--templates-dir",
                str(self.templates),
                "--source-dir",
                str(self.source),
                "--output-dir",
                str(self.output),
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.source / "api/httomolib.misc.example.rst").exists())

    def test_builder_preserves_sphinx_exit_code(self):
        self.template()
        with (
            mock.patch.object(builder, "DOCS", self.root / "docs"),
            mock.patch.object(
                sys,
                "argv",
                [
                    "build_docs.py",
                    str(self.output),
                    "--templates-dir",
                    str(self.templates),
                ],
            ),
            mock.patch.object(builder.subprocess, "call", return_value=7) as sphinx,
        ):
            self.assertEqual(builder.main(), 7)
        self.assertIn("-W", sphinx.call_args.args[0])

    def test_backend_import_failure_keeps_existing_templates(self):
        existing = self.output / "yaml_templates/httomolib.misc.example/run.yaml"
        existing.parent.mkdir(parents=True)
        existing.write_text("existing template", encoding="utf-8")

        def refresh(modules, output, supported_only):
            self.assertTrue(supported_only)
            if Path(modules).parent.name == "httomolib":
                raise ImportError("backend unavailable")
            path = Path(output) / "tomopy.misc.example/run.yaml"
            path.parent.mkdir(parents=True)
            path.write_text("new template", encoding="utf-8")

        with (
            mock.patch.object(builder, "DOCS", self.root / "docs"),
            mock.patch.object(sys, "argv", ["build_docs.py", str(self.output)]),
            mock.patch.dict(
                sys.modules,
                {
                    "httomo_backends.scripts.yaml_templates_generator": SimpleNamespace(
                        yaml_generator=refresh
                    )
                },
            ),
            mock.patch.object(builder.subprocess, "call") as sphinx,
        ):
            with self.assertRaisesRegex(ImportError, "backend unavailable"):
                builder.main()
        self.assertEqual(existing.read_text(), "existing template")
        sphinx.assert_not_called()


if __name__ == "__main__":
    unittest.main()
