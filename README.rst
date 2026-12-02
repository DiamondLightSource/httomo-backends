HTTomo-backends
---------------

Purpose of HTTomo-backends
==========================

**HTTomo-backends** is a package to support `HTTomo <https://diamondlightsource.github.io/httomo/>`_ software and it contains the following elements:

* YAML templates for `backends <https://diamondlightsource.github.io/httomo/backends/list.html>`_. Those include methods from those libraries. The YAML templates can be accessed directly in the environment where `httomo-backends` is installed. 
* Scripts that automatically generate YAML templates during documentation build.
* Supporting scripts to calculate memory, size and padding estimators of the methods


Installation
============

A normal install provides the method database, estimators that need only NumPy,
and YAML tools without installing processing libraries or CUDA::

   python -m pip install httomo-backends

Optional dependencies are selected explicitly::

   python -m pip install 'httomo-backends[cpu-backends]'
   python -m pip install 'httomo-backends[gpu]'
   python -m pip install 'httomo-backends[dev,docs]'

``cpu-backends`` installs HTTomolib. Install TomoPy separately with Conda::

   conda install -c conda-forge tomopy

For GPU work, first prepare a compatible NVIDIA driver and CUDA environment.
Installing CuPy through Conda avoids building the ``cupy`` source distribution::

   conda install -c conda-forge 'cupy==14.2.*' 'cuda-version=12.6' 'astra-toolbox>=2.5'
   python -m pip install 'httomo-backends[gpu]'

The GPU extra declares Python dependencies; it does not install the NVIDIA driver
or guarantee companion API compatibility. This development checkout uses updated
HTTomolibGPU and ToMoBAR APIs that require matching development checkouts until
compatible releases are available. See the `installation guide
<https://diamondlightsource.github.io/httomo-backends/introduction/installation.html>`_
for details. Documentation builds from an existing catalogue need only ``docs``;
``dev`` provides test and formatting tools, without processing libraries.

Documentation
=============

Browse the `documentation <https://diamondlightsource.github.io/httomo-backends/>`_
for YAML templates, method execution requirements and pipeline-generation tools.
To build locally, follow ``docs/source/development/documentation.rst``. The
documentation can render an existing YAML catalogue without processing libraries
or a GPU; refreshing templates uses the libraries installed in your environment.
