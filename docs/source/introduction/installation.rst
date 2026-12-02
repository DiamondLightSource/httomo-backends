Installation
============

Core installation
-----------------

The core provides the method database, YAML tools and estimators that need only
NumPy. It requires NumPy >=2.4,<3, PyYAML and ruamel.yaml, without processing libraries
or CUDA::

    python -m pip install httomo-backends

Metadata queries and documentation from an existing catalogue work in this
CPU-only environment. Helpers that use processing-library implementations or
cuFFT require the corresponding optional dependencies when called.

Optional processing libraries
-----------------------------

Install HTTomolib for CPU processing support::

    python -m pip install 'httomo-backends[cpu-backends]'

TomoPy is not included in this pip extra; install it separately through Conda::

    conda install -c conda-forge tomopy

For GPU support, prepare a compatible NVIDIA driver and CUDA environment before
installing the GPU extra. For example, in a Conda environment::

    conda install -c conda-forge 'cupy==14.2.*' 'cuda-version=12.6' 'astra-toolbox>=2.5'
    python -m pip install 'httomo-backends[gpu]'

The GPU extra includes CuPy, NVTX, ASTRA, ToMoBAR and HTTomolibGPU. Conda supplies
the binary CuPy package and CUDA runtime in this example. Without it, pip may
attempt to compile the ``cupy`` source distribution. Packages such as
``cupy-cuda12x`` have a different distribution name and do not satisfy a
``cupy`` requirement. Follow the
`HTTomolibGPU installation instructions
<https://diamondlightsource.github.io/httomolibgpu/introduction/installation.html>`_
for supported CUDA and driver combinations. Some memory estimators also need
cuFFT available to the system library loader.

Companion API compatibility
---------------------------

Extras declare dependencies, but do not validate their processing APIs. This
development checkout uses the updated ``tomobar.reconstruction.memory`` API and
HTTomolibGPU methods and padding behaviour developed alongside it. Until those
changes are released together, use the matching development checkouts from this
work rather than assuming published packages or upstream branch tips include
them. Once compatible versions are published, minimum release constraints can
be added to the GPU extra.

For sibling checkouts with compatible changes, install them in the prepared
backend environment before installing this repository::

    python -m pip install -e ../ToMoBAR -e ../httomolibgpu -e ../httomolib
    python -m pip install -e '.[dev,docs]'
    python -m httomo_backends.scripts.validate_api

The API validator checks registrations, templates and parameters against the
installed companions; it does not execute reconstruction kernels. Generate
current templates first as described in :doc:`../utilities/yaml_generator`.
The CUDA environment used for CI template generation is described by
``docs/source/template-conda-requirements.yml``.

Development and documentation
-----------------------------

From a source checkout, install test and formatting tools with::

    python -m pip install -e '.[dev]'

For documentation tools, including Sphinx and its theme and extensions::

    python -m pip install -e '.[docs]'

These extras do not install processing libraries. Combine extras when needed,
for example ``.[gpu,dev,docs]`` in a compatible GPU environment. Browse
:doc:`../backends/templates` for configurations and
:doc:`../development/documentation` for building from an existing catalogue.
