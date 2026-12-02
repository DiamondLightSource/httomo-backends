HTTomo-backends release how-to
=============================

Prepare and validate
--------------------

* Select compatible companion versions in the shared backend setup action,
  ``.github/actions/setup-backends/action.yml``. CUDA, NumPy, CuPy and TomoPy
  dependencies are specified in ``docs/source/template-conda-requirements.yml``;
  ``doc-conda-requirements.yml`` contains only documentation tools.
* Run the database, API and template checks described in ``ci/README.rst`` in
  the corresponding core and backend environments. Confirm numerical GPU tests
  separately; template generation does not execute processing algorithms.
* Confirm the CPU, code-quality and backend-template workflows pass for the
  intended release commit. Ensure the companion revisions used by CI include
  the APIs required by the estimators.

Version and publish
-------------------

The version is derived from Git tags by ``setuptools-git-versioning``; it is not
edited in ``pyproject.toml``. Choose a patch version for compatible corrections,
a minor version for added functionality, and a major version for incompatible
changes.

Tag the validated release commit on ``main`` with ``v<version>`` and push that
tag when ready to publish. A ``v*`` tag triggers
``.github/workflows/httomo_backends_pypi_publish.yml``, which:

* Generates backend templates using the shared backend workflow.
* Includes the generated template artifact in the wheel and source distribution.
* Checks package resources and verifies that the built version matches the tag.
* Publishes the validated distributions through the ``pypi`` environment using
  PyPI trusted publishing, subject to that environment's protection rules.

Generated backend templates are ignored by Git. They must be generated before
building locally if they are to be included in the package. The release workflow
performs this step automatically. Compatible backend dependencies must be chosen
explicitly; the latest published companions are not necessarily compatible with
development changes in this repository.
