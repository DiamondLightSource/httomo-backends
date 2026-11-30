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

HTTomo-backends is available on PyPI, so it can be installed into either a virtual environment
or a conda environment.

Virtual environment
~~~~~~~~~~~~~~~~~~~
.. code-block:: console

   $ python -m venv httomo-backends
   $ source httomo-backends/bin/activate
   $ pip install httomo-backends

Conda environment
~~~~~~~~~~~~~~~~~

.. code-block:: console

   $ conda create --name httomo-backends
   $ conda activate httomo-backends
   $ conda install -c conda-forge cupy==14.2.*
   $ pip install httomo-backends

Documentation
=============

Browse the `documentation <https://diamondlightsource.github.io/httomo-backends/>`_
for YAML templates, method execution requirements and pipeline-generation tools.
To build locally, follow ``docs/source/development/documentation.rst``. The
documentation can render an existing YAML catalogue without processing libraries
or a GPU; refreshing templates uses the libraries installed in your environment.
