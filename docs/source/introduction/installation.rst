Installation
============

Install HTTomo Backends in the environment used to run HTTomo. That environment
must contain compatible versions of the processing libraries required by your
pipeline. Follow the `HTTomo documentation
<https://diamondlightsource.github.io/httomo/>`_ to prepare that environment.

Install the published package::

    python -m pip install httomo-backends

For development, run from a source checkout in that compatible environment::

    python -m pip install -e '.[dev]'

GPU methods require a compatible NVIDIA driver and CUDA environment. Use the
installation checks in the
`HTTomolibGPU documentation <https://diamondlightsource.github.io/httomolibgpu/introduction/installation.html>`_.

Browse :doc:`../backends/templates` for configuration examples, or see
:doc:`../utilities/yaml_generator` to generate templates from installed libraries.
To render the documentation from pre-generated templates, use the separate
environment described in :doc:`../development/documentation`.
