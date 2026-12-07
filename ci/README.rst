Continuous integration
======================

Hosted CPU checks
-----------------

``cpu_tests.yml`` builds and validates an sdist and wheel on Python 3.12 and 3.14.
Before building, it runs ``python -m httomo_backends.scripts.validate_database``.
This checks all backend and built-in HTTomo metadata, including required fields,
exact boolean types, allowed values, memory configuration structure, duplicate
YAML keys and agreement with module lists. Structural errors fail CI.

Memory-estimator, padding and output-dimension support is inspected from Python
source without importing processing libraries. A ``module`` strategy must define
``_calc_memory_bytes_<method>``; an ``iterative`` strategy must define
``_calc_memory_bytes_for_slices_<method>``. Missing or unreadable memory support
fails validation, including legacy list-format registrations. Direct multipliers
and null memory entries require no memory-support function. Missing padding or
output-dimension functions currently produce visible, nonblocking warnings
while the remaining support is implemented. Locally, add
``--strict-support`` to fail on these warnings too. The validator accepts existing
legacy memory formats, including string ``None``, lists of field mappings and
the ``iterative`` strategy; it does not change estimator formulas.

The CPU job installs the wheel normally, resolves its core dependencies and runs
``pip check``. It then runs the core database,
TomoPy padding, generator and API-contract tests outside the checkout. The
``tests_cpu`` suite checks packaged resources and release-validation failures.
Tests that inspect real companion libraries are covered by the integration jobs.
Tests marked ``backend_templates`` run after template generation in the hosted
backend job; CPU checks use synthetic fixtures without processing dependencies.

``code_quality.yml`` checks workflow syntax with actionlint, YAML/TOML syntax,
Ruff for the package and CI/documentation/installed-package tooling, Black for
CI/documentation/installed-package tooling, and Python syntax
throughout the package and existing tests. Enable the same local hooks with::

    python -m pip install pre-commit==4.5.1
    pre-commit install

Backend integration
-------------------

The shared ``setup-backends`` action provisions Python 3.12, NumPy 2.4, CuPy 14.2
and CUDA 12.6. It installs ToMoBAR from ``master`` and HTTomolib/HTTomolibGPU from
``main``; the resolved companion commit IDs are printed in each run. These
checkouts provide the APIs used by the current backend wrappers.

The reusable ``backend_templates.yml`` workflow also validates the database
before generation, so documentation and tag-triggered release jobs receive the
same metadata checks. It generates only registered
templates and runs ``validate_api`` before uploading them. Documentation and
release builds consume this same validated artifact, including built-in HTTomo
templates. API drift fails generation rather than silently publishing stale
template defaults.

Release validation
------------------

A ``v*`` tag runs template generation, builds both distributions, checks them
with Twine, and verifies that code, database files, pipelines and every registered
backend template are present. The distribution version must match the tag.
Versions come from Git tags via setuptools-git-versioning, as in HTTomolibGPU.

Only validated distributions reach the separate PyPI publishing job. The existing
workflow filename and ``pypi`` environment are retained for Trusted Publishing;
OIDC permission is confined to that job. This workflow does not publish when
invoked by a pull request.

Useful local checks
-------------------

Run core tests from a development checkout, including a GPU-enabled environment::

    python -m pytest tests_cpu

Core import tests block processing-library imports in a fresh interpreter, so
having CuPy or ToMoBAR installed does not cause a failure. Two environment
checks are skipped unless ``--installed-core`` is selected. That option is
reserved for testing an installed wheel from outside the checkout in a clean
CPU environment; the hosted CPU job always enables it. It additionally checks
that the imported package is outside the source tree and that processing
libraries are absent. Do not use it in a GPU development environment.

In a CPU environment, build and validate the core package::

    python -m pip install build twine -r tests_cpu/requirements.txt
    python -m httomo_backends.scripts.validate_database
    python -m build
    python -m twine check --strict dist/*
    python ci/check_distributions.py dist

After generating templates in a compatible backend environment, release checks
can additionally require complete backend resources::

    python ci/check_distributions.py dist --require-backend-templates

See ``docs/source/development/documentation.rst`` for documentation builds.
