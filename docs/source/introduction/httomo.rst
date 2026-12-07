Run with HTTomo
===============

`HTTomo <https://diamondlightsource.github.io/httomo/>`_ manages tomography data
loading, processing blocks, data movement, parallel execution and saving results.
HTTomo Backends supplies the templates and method information used to connect
those workflows to processing libraries.

#. Choose methods from :doc:`../backends/templates`.
#. Replace ``REQUIRED`` values and adjust parameters for the acquisition.
#. Combine the configured methods in an HTTomo pipeline.
#. Follow the HTTomo documentation to select input data and run the pipeline.

For algorithm descriptions, parameters and scientific examples, consult:

* `HTTomolib <https://diamondlightsource.github.io/httomolib/>`_
* `HTTomolibGPU <https://diamondlightsource.github.io/httomolibgpu/>`_
* `TomoPy <https://tomopy.readthedocs.io/en/stable/>`_

:doc:`../utilities/yaml_generator` explains template generation, API compatibility
checks and pipeline directives. :doc:`../backends/method_info` describes the
execution requirements used by HTTomo.
