About HTTomo Backends
=====================

HTTomo Backends connects the processing libraries to
`HTTomo <https://diamondlightsource.github.io/httomo/>`_. It provides:

* YAML method templates used to assemble processing pipelines.
* A method database describing processing patterns and CPU/GPU implementations.
* Supporting functions for memory, padding and output-size estimates.
* Tools to generate templates, expand pipeline directives and check API compatibility.

Processing algorithms and their scientific descriptions live in the backend
libraries. This documentation explains how their methods are configured and
described for use by HTTomo.

Next steps
----------

* :doc:`installation`: prepare the processing environment.
* :doc:`../backends/templates`: find a method template.
* :doc:`../backends/method_info`: inspect execution requirements.
* :doc:`../utilities/yaml_generator`: generate templates and pipelines.
