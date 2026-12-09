.. _utilities_yamlgenerator:

Templates generator
*******************
:ref:`backends_content` can be generated automatically using the YAML generator tool `provided <https://github.com/DiamondLightSource/httomo-backends/blob/main/httomo_backends/scripts/yaml_templates_generator.py>`_ in the Github repo.

The script does the following:

* Generates a list of YAML files for all accessible on import methods in a chosen software package, e.g., TomoPy.
* Modifies and/or removes some extracted parameters in YAML templates to make the templates compatible with HTTomo.

How does it work:

* The user would need to provide a YAML file with the listed *modules* you would like to inspect and extract the methods from. For instance, for the TomoPy package this would be:

.. code-block:: yaml

    - tomopy.misc.corr
    - tomopy.misc.morph

* The generator can be applied using the following command:

.. code-block:: console

   $ python -m httomo_backends.scripts.yaml_templates_generator -i /path/to/modules.yaml -o /path/to/outputfolder/

Please note that the package from which the modules are extracted, must be installed into your conda environment.

Use ``--supported-only`` to generate only methods registered in this package,
including TomoPy methods. This avoids a separate filtering step. The legacy
``yaml_unsupported_tomopy_remove`` command remains available for existing
catalogues.

From a checkout, the shell helper generates all three backend catalogues with
the active Python environment::

    bash httomo_backends/scripts/templates_pipelines_gen.sh

Choose a destination and one or more backends explicitly::

    bash httomo_backends/scripts/templates_pipelines_gen.sh /path/to/templates httomolibgpu

The default destination is ``httomo_backends/yaml_templates`` inside the
checkout. The helper works from any directory, stops on errors and does not
write to another environment's installed package. Its historical name includes
``pipelines``; build pipelines separately using the directive generator below.

Keeping templates compatible
----------------------------

For registered HTTomolib and HTTomolibGPU methods, generate templates from the
versions installed in the current environment. Run from the repository root::

    python -m httomo_backends.scripts.yaml_templates_generator --supported-only \
        -i httomo_backends/methods_database/packages/backends/httomolib/httomolib_modules.yaml \
        -o httomo_backends/yaml_templates/httomolib
    python -m httomo_backends.scripts.yaml_templates_generator --supported-only \
        -i httomo_backends/methods_database/packages/backends/httomolibgpu/httomolibgpu_modules.yaml \
        -o httomo_backends/yaml_templates/httomolibgpu

``--supported-only`` excludes methods without a database registration. The
parameter defaults follow each API, with HTTomo conventions for automatic axes,
centre-finding side outputs and asynchronous image saving. Runtime-supplied data,
calibration frames and internal memory-estimation controls are omitted.

Templates are starting points. Replace ``REQUIRED`` values and experiment-specific
parameters before running a pipeline. For distortion correction, provide either
a calibration ``metadata_path`` or ``xcenter``, ``ycenter`` and ``list_fact``.
Paganin pixel size is in microns, distance in metres and energy in keV; use
``ratio_delta_beta`` to set material contrast.

Check API compatibility
-----------------------

Install the library versions you intend to use, including ToMoBAR for the GPU
reconstruction wrappers, and run::

    python -m httomo_backends.scripts.validate_api
    python -m pytest tests/test_api_compatibility.py tests/test_method_query.py

The command requires both libraries. Use ``--package httomolib`` or
``--package httomolibgpu`` to inspect one library. It checks registrations,
module lists, template parameters and defaults, and pipeline directive parameter
names, including sweep parameters. It discovers newly exported processing methods
and reports methods without a registration or an explicit deferral. The pytest
checks skip a library only when it is not installed; the command fails if a
requested library is missing. Neither check runs reconstruction or GPU kernels.

Split Bregman TV, Fast Gradient Projection TV, Total Generalised Variation and
nonlinear diffusion are available as ``httomolibgpu.misc.denoise.total_variation_SB``,
``httomolibgpu.misc.denoise.total_variation_FGP``,
``httomolibgpu.misc.denoise.total_generalised_variation`` and
``httomolibgpu.misc.denoise.nonlinear_diffusion``.
Their module memory estimates account for a possible non-C-contiguous input
copy and, for the TV methods, half precision. Nonlinear diffusion requires
``half_precision: false``. They follow the existing TV five-slice overlap
policy for slab processing. This overlap is an approximation: it does not
guarantee the same result as processing the whole volume at once.

``httomolibgpu.recon.algorithm.iterative_alignment`` is registered as a GPU
reconstruction method. Use the matching HTTomo reconstruction wrapper, which
takes the returned volume and discards detector shifts and optional diagnostics.
No alignment side outputs are propagated. For example::

    - module_path: httomolibgpu.recon.algorithm
      method: iterative_alignment
      parameters:
        center: null
        reconstruction_method: SIRT
        alignment_cycles: 10
        reconstruction_iterations: 1
        return_diagnostics: false

Each sinogram block is aligned independently. Detector shifts are not shared
across blocks or MPI ranks or applied to subsequent methods. Each block needs
at least three detector rows and columns, including the final block. A single
complete detector-row block gives alignment over the whole selected field.

Memory planning uses a deliberately coarse allowance based on the selected
inner solver (Landweber, SIRT, CGLS, FISTA, ADMM or OSEM), the padded working grid
and additional projection/registration buffers. It includes 50 percent headroom
and 64 MiB fixed workspace; regularisation receives an additional volume reserve.
Iteration counts affect runtime rather than the peak-memory estimate. This is a
heuristic, not an allocation bound; unusual solver options, large registration
upsampling, CUDA contexts and cached allocations can need more memory.

Future deferrals can be recorded in ``httomo_backends.scripts.validate_api``;
the checker reports stale deferrals.
Numerical correctness, memory estimates and pipeline execution require separate
validation.

Building a pipeline from directives
-----------------------------------

Validate the method database independently of the processing libraries with::

    python -m httomo_backends.scripts.validate_database

This CPU-only check validates required fields, types, allowed values, memory
configuration structure, duplicate YAML keys and module lists. Metadata errors
fail CI before packaging and template generation. Missing padding or
output-dimension supporting functions are reported as warnings; add
``--strict-support`` to make those warnings fail the command as well. Supporting
functions are inspected without importing or executing their modules.

Memory estimator registrations are also checked without importing processing
libraries. ``module`` entries require ``_calc_memory_bytes_<method>`` and
``iterative`` entries require ``_calc_memory_bytes_for_slices_<method>`` in the
corresponding supporting module. Missing functions, missing modules or invalid
Python source are validation errors. Direct multipliers and null entries do not
require estimator functions. Existing padding/output-support warnings retain
their separate ``--strict-support`` behaviour.

Expand a directive file into a pipeline with an explicit output file::

    python -m httomo_backends.scripts.yaml_pipelines_generator \
        -i directives.yaml -o output/pipeline.yaml

Each directive requires ``module_path`` and ``method``. Optional ``parameters``
override the corresponding template values; parameter names must appear in that
template. ``id``, ``side_outputs`` and ``save_result`` can also override template
metadata. For example:

.. code-block:: yaml

    - module_path: httomolib.prep.phase
      method: paganin_filter
      parameters:
        pixel_size: 1.28
        distance: 1.0
        ratio_delta_beta: 150

A sweep requires ``sweep_parameter`` and either a nonempty ``sweep_values`` list
or all three of ``sweep_start``, ``sweep_stop`` and ``sweep_step``. Range stops
are exclusive. Steps must be nonzero and point towards the stop value.
The named parameter must exist in the template. Each sweep applies only to its
own method.

Both generators validate and serialise their inputs before replacing existing
outputs. Invalid directives, missing templates or unsupported parameter defaults
therefore leave existing output files intact. Required command-line paths and
invalid input structures are reported as errors.
