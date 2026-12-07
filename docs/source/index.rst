HTTomo Backends
===============

Connect HTTomo pipelines to tomography processing libraries. Find method YAML
templates, inspect execution requirements, and generate reusable pipelines.

.. grid:: 1 2 2 2
    :gutter: 3

    .. grid-item-card:: Get started
        :link: introduction/installation
        :link-type: doc

        Install the package in your HTTomo processing environment.

    .. grid-item-card:: YAML templates
        :link: backends/templates
        :link-type: doc

        Browse modules, copy method settings, and download templates.

    .. grid-item-card:: Method information
        :link: backends/method_info
        :link-type: doc

        Understand processing patterns, memory estimates, padding and output sizes.

    .. grid-item-card:: Generate templates and pipelines
        :link: utilities/yaml_generator
        :link-type: doc

        Generate templates from installed libraries and expand pipeline directives.

    .. grid-item-card:: Run with HTTomo
        :link: introduction/httomo
        :link-type: doc

        Use the templates in pipelines managed by HTTomo.

    .. grid-item-card:: Build the documentation
        :link: development/documentation
        :link-type: doc

        Set up the documentation tools and build on Linux or Windows.

.. toctree::
    :hidden:
    :caption: Introduction
    :maxdepth: 2

    introduction/about
    introduction/installation
    introduction/httomo

.. _backends_content:

.. toctree::
    :hidden:
    :caption: Reference guides
    :maxdepth: 2

    backends/templates
    backends/method_info

.. _utilities_content:

.. toctree::
    :hidden:
    :caption: Utilities
    :maxdepth: 2

    utilities/yaml_generator

.. toctree::
    :hidden:
    :caption: Development
    :maxdepth: 1

    development/documentation
