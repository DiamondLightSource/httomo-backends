Build the documentation
=======================

The documentation uses the same Sphinx Book Theme, colours, cards and responsive
layout as the companion libraries, with the HTTomo Backends chain-link logo.

Documentation environment
-------------------------

From the repository root::

    conda env create -f docs/source/doc-conda-requirements.yml
    conda activate httomo-backends-docs

Update an existing environment with::

    conda env update -f docs/source/doc-conda-requirements.yml

Alternatively, in an existing Python environment, install the documentation
extra from the repository root::

    python -m pip install -e '.[docs]'

The ranges target Sphinx 9, Sphinx Book Theme 1.4 and Sphinx Design 0.8.
Rendering existing templates requires no processing libraries or GPU. There
are no notebooks in this documentation, so Pandoc and nbsphinx are not required.

Render an existing catalogue
----------------------------

Use a directory containing module folders such as
``httomolibgpu.prep.normalize`` with individual method YAML files. A surrounding
backend directory is also supported. For example, use the template directory
from an installed package or the ``yaml_templates`` artifact from CI::

    python docs/build_docs.py --templates-dir path/to/yaml_templates

On Linux or macOS the equivalent wrapper is::

    bash docs/sphinx-build.sh --templates-dir path/to/yaml_templates

In a Windows PowerShell terminal, including VS Code::

    .\docs\build_sphinx_docs.bat --templates-dir C:\path\to\yaml_templates

The output is ``docs/build/index.html``. An optional first positional argument
selects a different HTML output directory. Both wrappers work from any working
directory; resolve relative command-line paths against that working directory.

Generate templates from installed libraries
-------------------------------------------

In a compatible backend environment, add the documentation tools and run::

    bash docs/sphinx-build.sh

or on Windows::

    .\docs\build_sphinx_docs.bat

This imports the installed TomoPy, HTTomolib and HTTomolibGPU versions and
generates templates for registered methods before building the pages.
The Linux CI environment is described by
``docs/source/template-conda-requirements.yml``. The shared CI setup installs
ToMoBAR from ``master`` and HTTomolib/HTTomolibGPU from ``main`` before generation.
The resolved companion commit IDs are recorded in the job logs. Check their installation requirements when
preparing your own environment; template generation inspects signatures and
does not run processing algorithms.

See :doc:`../utilities/yaml_generator` for direct generator commands and API
compatibility checks. Template defaults reflect the inspected library versions;
confirm them against the environment used to run your pipelines.

Build checks and downloads
--------------------------

The shared Python build entry point stops on failures and treats Sphinx warnings
as errors. Generated pages replace earlier versions rather than appending
duplicate dropdowns. Downloads include individual YAML files, combined module
templates and a ZIP catalogue. Template source files are read only.

CI validates generated templates against the installed library APIs and saves
the HTML and template artifacts for pull requests. Release builds use the same
template-generation workflow. A separate job publishes successful documentation
builds from ``main``. See ``ci/README.rst`` for the CPU, GPU and package-release
checks.

Windows troubleshooting
-----------------------

If Conda is not recognised, initialise PowerShell from a Miniforge or Anaconda
prompt with ``conda init powershell``, then open a new terminal. If script
execution is disabled, a session-scoped setting can allow Conda's module::

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned

Organisation policies take precedence. Use your organisation's approved Conda
terminal if the policy prevents that change.

For a missing Sphinx extension, update the documentation environment from its
dependency file and check ``python -m sphinx --version`` in the same terminal.
