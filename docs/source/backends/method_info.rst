Properties and execution requirements
=====================================

In order for HTTomo to execute a method it requires certain information about the method, such
as its pattern, and (if it's a GPU method) the amount of GPU memory required per-slice.

Some of this information is simple (such as the pattern of a method), and other information may
be more complex and thus could require a function to describe it (such as the GPU memory usage
of a GPU method).

The simple information describes properties of a method (its pattern, whether it's a CPU or GPU
method, etc), and the complex information describes requirements for executing the method (how
much GPU memory is needed per-slice, how much padding is needed per-slice, etc).

In :code:`httomo-backends`, the properties of methods are stored in YAML files (which are often
referred to as "library files"), and the execution requirements are stored in python functions
(which are often referred to as "supporting functions").

Library files
-------------

Each supported backend has modules which contain methods, and the library files are organised
similarly:

- each backend has a library file
- a library file has a section for each of the modules within the associated backend
- for a given method, the simple information for that method is stored in the library file for
  the backend the method is in

For example, ``httomolibgpu.prep.normalize.dark_flat_field_correction`` has its
properties stored in the HTTomolibGPU library file.

Backend library files
---------------------

Below is a list of library files for the currently supported backends.

.. dropdown:: TomoPy

    .. literalinclude:: ../../../httomo_backends/methods_database/packages/backends/tomopy/tomopy.yaml

.. dropdown:: HTTomolibGPU

    .. literalinclude:: ../../../httomo_backends/methods_database/packages/backends/httomolibgpu/httomolibgpu.yaml

.. dropdown:: HTTomolib

    .. literalinclude:: ../../../httomo_backends/methods_database/packages/backends/httomolib/httomolib.yaml


FBP3d memory estimate
---------------------

The ``FBP3d_tomobar`` module estimator returns per-slice bytes and fixed
workspace. For a slab of ``rows`` detector rows, the estimate is
``rows * per_slice + fixed``.

It reserves the original input, float32 conversion/packing and detector padding,
then uses the largest live-buffer requirement across preparation, filtering,
backprojection, masking and final output packing. Both FFT workspaces remain
conservatively included in the estimate; the wrapper releases FFT caches before
ASTRA backprojection. The default reconstruction width is the original detector
width; ``recon_size`` overrides it. Mask workspace is omitted when
``recon_mask_radius`` is ``None``.

The estimator includes allocation rounding and a conservative ASTRA workspace
allowance. CuPy allocation-hook tests cover array and FFT workspace allocations;
ASTRA's internal allocations are checked separately by the opt-in large-volume
tests, which sample total driver memory on an 8 GiB budget capped by the currently
free GPU memory::

    python -m pytest tests/httomolibgpu/test_fbp_large_memory.py --full

These include the 2501-view, 2560-column case with explicit 100-pixel padding.
The same detector padding must reach the estimator and reconstruction unchanged.
cuFFT workspace uses a representative 200-slice batch, so the estimate remains
an approximation. CUDA context, compilation and unused memory-pool blocks from
other operations are outside this model.

SIRT3d memory estimate
----------------------

The ``SIRT3d_tomobar`` estimator returns per-slice bytes and fixed overhead.
For ``rows`` detector rows, use ``rows * per_slice + fixed``. Only the original
input uses its storage dtype; prepared projections, the reconstruction,
normalisation arrays and reusable scratch buffers use float32.

Detector padding enlarges both projection storage and the working volume.
The working width is ``max(requested width, padded detector width)`` when
padding is enabled. ``recon_size`` sets the central output crop and defaults
to the unpadded detector width. The estimate bounds preparation, normalisation
setup, iterations, masking, output cropping and final packing. Iterations reuse scratch storage rather than allocating one workspace
per iteration. Circular-mask workspace is shared by detector rows and included
in the fixed term; ``recon_mask_radius=None`` omits that workspace.

Projector calls reserve an additional projection and volume as a conservative
ASTRA workspace allowance. This is a heuristic, not a profiled upper bound on
ASTRA internals. CuPy allocation-hook tests verify a lower bound on total GPU
usage because they cannot observe ASTRA's internal allocations. CUDA context,
compilation and unused memory-pool blocks are outside this model.

CGLS3d memory estimate
----------------------

The ``CGLS3d_tomobar`` estimator uses ``rows * per_slice + fixed``. The original
input retains its storage dtype; prepared projections and all solver arrays
use float32. Detector padding enlarges projections and the working grid;
``recon_size`` controls the central output crop.

The estimate bounds input preparation, residual and search-direction setup,
projector calls, squared-norm reductions, masking and final output packing.
Iterations reuse projection and volume scratch. Squaring the projected direction
or backprojected residual temporarily requires another projection or volume.
Circular-mask storage is fixed overhead shared by detector rows and is omitted
when ``recon_mask_radius=None``.

As for SIRT, projector stages reserve one additional projection and volume as
an ASTRA workspace allowance. This heuristic is not a profiled bound on ASTRA
internals. CuPy allocation-hook tests cannot observe those internal allocations.
CUDA context, compilation and unused memory-pool blocks are outside the model.

Titarenko stripe-removal memory estimate
----------------------------------------

``remove_stripe_ti`` uses ``rows * per_slice + fixed``. Even detector widths
are updated in place. Odd widths require an even-width padded slab, and the
returned unpadded view retains that allocation. The estimator reserves both
the caller's original input and padded storage, including CuPy's boundary-plane
copy during edge padding.

The mean is float32 for float32 input and float64 for uint16. Gamma uses
float64, its FFT is complex128, and the spectral product/inverse use complex128
and float64 before conversion back to the input dtype. Mean subtraction,
FFT input packing, multiplication, inverse-transform copies and dtype conversion
are bounded by their peak live buffers. Gamma construction and its spectrum
are shared across detector rows and counted in the fixed term.

Cached forward and inverse FFT workspaces remain reserved. Per-row workspace
uses the larger normalized cuFFT estimate for batches of 1 and 200, while the
single gamma-transform workspace is fixed overhead. This remains an
approximation to batch-dependent cuFFT planning. Allocation rounding is included;
CUDA context, compilation and unused memory-pool blocks are outside the model.
This method does not call ``remove_all_stripe`` or share its sorting workspace.

Sorting-based stripe-removal memory estimate
--------------------------------------------

``remove_stripe_based_sorting`` uses ``rows * per_slice + fixed``. The per-slice
term counts one input slab, updated in place. The shared sorting-workspace
helper reserves scratch for one sinogram, reused as detector rows are processed:
int64 sorting/inverse-permutation indices, packed keys, sort-backend temporaries,
sorted values, median-filter output and corrected values. Coordinate vectors,
the filter footprint and allocation rounding are included too. The same helper
is used by ``remove_all_stripe`` for large-stripe filtering and final sorting.

The filter window follows ``size`` and ``dim``. With ``size=None``, detector
widths above 2000 use 21; otherwise the window is
``max(5, int(0.01 * width))``, matching the processing method. Two-dimensional
filtering uses a square window.

Estimation requires the active CUDA device. A fixed local-memory allowance
charges the full median window per resident thread using the GPU's maximum
thread capacity, with frame/page rounding. This is deliberately conservative:
CuPy's generated median kernels may use registers or partial selection instead
of storing the full window in local memory. No private compiled-kernel cache
interfaces are used, and estimation does not launch the median kernel.

Sort-backend scratch and CUDA local backing remain heuristic bounds. CuPy hooks
test array allocations, while fresh-process driver tests check retained device
memory growth. Context, compilation, other kernels' retained backing and unused
pool blocks are outside the model; already-reserved local backing can make the
fixed allowance conservative on repeated calls.

Normalization memory estimates
-------------------------------

``dark_flat_field_correction`` reserves the projection input in its storage
dtype (float32 or uint16) and a float32 output. The fixed term contains both
float32 calibration means, a shared temporary reduction/layout plane, and
allocation rounding. Calibration images are treated as single-frame stack
views; non-contiguous calibration reductions may need the temporary plane.
Original calibration arrays must already be resident and accounted for by the
caller; they are not included a second time in this method's estimate.

Clipping bounds and intensity multipliers run in the fused normalization kernel.
With ``clipping_warning=True``, the estimate additionally reserves one boolean
slab mask, partial int64 count storage, and scalar/reduction overhead. Upper and
lower masks are counted sequentially. Partial-count workspace is a conservative
backend-dependent allowance, validated separately on larger projection blocks.

``minus_log`` uses a module estimator for its input, logarithm temporary and
separate negated output, plus rounding for three allocations. Logarithm-loop
promotion is resolved without GPU allocation and checked against CuPy execution:
for example uint16 produces float32, while int32 produces float64. Floating and
complex inputs retain their corresponding supported dtype. Both normalization
methods support strided input without packing a second projection slab.
CUDA context, compilation and unused memory-pool blocks are outside these
array-memory estimates. Use ``rows * per_slice + fixed`` for the selected
slicing dimension.

Combined stripe-removal memory estimate
---------------------------------------

``remove_all_stripe`` uses ``rows * per_slice + fixed`` and accepts float32.
The input slab is updated in place. Fixed scratch is reused while processing
one sinogram at a time; it is the largest stage requirement rather than the
sum of separate pipeline stages.

Dead-stripe detection reserves its mutable and smoothed sinograms, missing-column
gathers, differences and float64 interpolation products/sums. Column fitting,
masks, anchors, search results and weights have separate vector allowances.
The estimate allows all columns to require interpolation instead of predicting
which artifacts the input will trigger.

Large-stripe correction uses the shared sorting helper with ``la_size`` and a
one-dimensional median window. With ``normalize=True``, its bound also retains
the previous sinogram, normalized copy, old permutations, sorted/smoothed data
and tiled factors while computing the replacement permutation. The final sorting
stage uses the same helper with ``sm_size`` and ``dim``. Copying and finite-value
masks in ``nan_to_num`` are included separately.

Median windows and the ten-sample uniform filter contribute conservative
device-local workspace allowances, shared across detector rows. Array hooks
check transient allocations; fresh-process tests check retained driver growth.
Sort-backend and driver allowances remain heuristics. Context, compilation,
other kernels' retained backing and unused memory-pool blocks are outside this
model; already-reserved device-local backing can make the estimate conservative.

ADMM3d memory estimate
----------------------

The ``ADMM3d_tomobar`` estimator uses ``rows * per_slice + fixed``. CG is the
default data solver; it reserves a data-image copy, residual, search direction
and norm/arithmetic temporaries. The linearised path uses reusable gradient
storage and includes the power method only when no Lipschitz constant is given.
Solver arrays use float32, independently of the original input storage dtype.

PWLS and SWLS reserve owned float32 weights. Original GPU weights remain live
and are counted using their own dtype; NumPy weights require no original device
reservation. Weight validation and SWLS detector-column reductions are included.
Regulariser workspace follows the shared denoiser estimates, including auxiliary
precision. PD-TV duals retained between iterations are also reserved during data
solves. Zero regularisation strength omits that proximal workspace.

FBP, SIRT and CGLS warm starts are estimated separately, and their initial volume
remains live on the full working grid during ADMM. Cached FBP FFT workspace
is retained too. With nonzero detector padding, the working width is the
larger of the requested output and padded detector widths, independently of
initialisation. The output-dimension estimator always reports the requested
central crop; a warm start no longer changes the returned dimensions.

Mask storage is fixed overhead shared by detector rows. Projector stages reserve
an additional projection and volume as a heuristic ASTRA workspace allowance;
CuPy allocation-hook tests cannot observe ASTRA's internal allocations. CUDA
context, compilation and unused memory-pool blocks are outside this model.

OSEM3d and MLEM memory estimate
-------------------------------

The ``OSEM3d_tomobar`` estimator uses ``rows * per_slice + fixed``. Only the
original input uses its storage dtype; owned projections and solver buffers
use float32. Volumes use the padded working grid, while ``recon_size`` sets
the central output crop.
Full prepared projections remain resident, while subsets borrow views and
projection scratch follows the largest subset, including uneven view counts.

Sensitivity is one volume: MLEM (``subsets_number=1``) retains it between
iterations and during regularisation. Ordered-subset OSEM recomputes it for
each subset and releases it before that subset's proximal update. Predicted
projections become ratios in place; a separate ratio buffer is not reserved.

The estimate bounds preparation, sensitivity construction, projector updates,
regularisation, masking and output packing. It uses the shared denoiser
workspace estimates and auxiliary precision settings; zero regularisation
strength omits that workspace. Mask storage is fixed overhead shared by rows.
OSEM requires neither a power-method calculation nor FISTA momentum storage.

Projector stages reserve an extra largest-subset projection and volume as a
heuristic ASTRA workspace allowance. CuPy allocation-hook tests cannot observe
ASTRA's internal allocations. CUDA context, compilation and unused memory-pool
blocks are outside this model.

Median and outlier-filter memory estimates
------------------------------------------

``median_filter`` and ``remove_outlier`` use module estimators with
``rows * per_slice + fixed``. Both methods use the same CUDA median kernel.
The per-slice term reserves the original input, a possible contiguous copy,
and output, all in the input dtype (float32 or uint16). This deliberately
reserves packing for contiguous inputs too, because strides are unknown when
planning the slab. The fixed term includes allocation rounding.

Estimation requires the active CUDA device: the estimator loads the selected
kernel without launching it and reads its reported
`local memory per thread <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html>`_.
An additional fixed allowance reserves local backing for the GPU's maximum
resident thread capacity. Frames are rounded to 512 bytes, and the total is
rounded to 2 MiB plus one extra 2 MiB page. Register-only kernels require no
local-memory allowance. Queries are cached by device, dtype and kernel size.

The driver allowance is a conservative heuristic, not a specified CUDA
allocation formula. CUDA may retain local backing in the context, so it can
already be reflected in the reported free memory. Fresh-process tests compare
the estimate with observed driver reservations; CuPy hooks separately check
array allocations, including strided inputs and all supported kernel sizes.
Context, compilation, other kernels' retained backing and unused pool blocks
are outside this estimate. Existing overlap padding remains unchanged; the
caller includes overlap rows in its slab planning.

360-to-180-degree stitching memory estimate
-------------------------------------------

``sino_360_to_180`` uses ``rows * per_slice + fixed``. The shape and memory
calculators follow the method's overlap conversion: round to the nearest
integer with NumPy's tie-to-even rule, then increase an odd integer to the
next even integer. For example, ``1`` becomes ``2`` and ``-3`` becomes ``-2``.
The normalized absolute overlap must be smaller than detector width minus one.

Positive overlap blends two halves and edge-pads the result back to twice the
input detector width. Zero overlap only joins the halves. Negative overlap
creates a gap and returns a wider output: ``2 * width - normalized_overlap``.
All branches return half the projection count, rounded down; the discarded odd
projection remains part of the caller's input storage.

The estimator bounds each branch's peak live buffers. Positive blending uses
float32 multiplication/sum temporaries even for uint16 input; those temporaries
are released before final padding. Negative overlap instead needs a padded
half-sinogram alongside the wider stitched output. Slices and reversed views
need no input packing allocation. Edge padding reserves a copied boundary plane
for CuPy's aliased assignment. Both sides have the same storage requirement.
The fixed term includes weight-vector construction and allocation rounding.
CUDA context, compilation and unused memory-pool blocks are outside the model.

FISTA3d memory estimate
-----------------------

The ``FISTA3d_tomobar`` estimator uses ``rows * per_slice + fixed``. Only the
original input uses its storage dtype; solver arrays use float32. The full
prepared projections remain resident, and subsets borrow views of that array.
Projection scratch is sized for the largest subset, including uneven view
counts. Detector padding enlarges projections and the working grid;
``recon_size`` sets the central output crop.

The estimate bounds input preparation, the wrapper's power-method calculation,
gradient updates, regularisation, masking and output packing. It reserves the
image, momentum, gradient and older image references held during subset updates.
Iterations reuse storage rather than multiplying it by iteration count.

Regularisation workspace comes from the corresponding denoiser estimator for
ROF-TV, PD-TV, SB-TV, FGP-TV, TGV or NDF. The existing extrapolated image is
counted once, and auxiliary precision follows ``regularisation_half_precision``.
NDF requires full precision. Zero regularisation strength omits proximal
workspace while allowing for nonnegative clipping. Circular-mask storage is
fixed overhead shared by detector rows; ``recon_mask_radius=None`` omits it.
The wrapper supports LS data fidelity only.

Projector stages include an extra largest-subset projection and volume as an
ASTRA workspace allowance. This remains a heuristic, not a profiled bound on
ASTRA internals. CuPy allocation-hook tests cannot observe those allocations.
CUDA context, compilation and unused memory-pool blocks are outside the model.

Projection distortion correction memory estimate
------------------------------------------------

``distortion_correction_proj_discorpy`` uses ``frames * per_slice + fixed``.
The correction overwrites its input, preserving uint16 or float32 storage.
Only this input storage scales with frame count; the interpolation result is
one image at a time, with the previous image result retained during the next
call. A 2D input becomes a one-frame view.

The shared workspace bounds polynomial construction, coordinate-map creation
and interpolation separately. Coordinate arithmetic can use float64 even for
uint16 images. Polynomial workspace depends on the coefficient count, taken
from ``metadata_path`` when supplied or otherwise from ``list_fact``. The
metadata file takes precedence, matching the correction method. Pass the same
coefficient source and interpolation options to the estimator and method.

Interpolation includes uint16-to-float32 conversion, contiguous copies and
spline filtering. Orders 2--5 with ``nearest`` or ``grid-constant`` reserve
12 pixels of padding on every edge. Allocation rounding and small spline
metadata are included. CUDA context, compilation and unused memory-pool blocks
are outside this array-memory estimate.

Paganin filter memory estimate
------------------------------

``paganin_filter`` uses an iterative estimate for the complete chunk shape.
Input and edge-padded storage follow the supplied uint16 or float32 dtype;
the FFT arrays are complex64 and the returned attenuation data are float32.
Unlike an in-place correction, Paganin filtering produces a separate output.

The estimate bounds padding, complex conversion, FFT workspace, filter
construction and normalisation, cropping and the final negative logarithm.
Coordinate vectors, old/new filter planes, the maximum scalar, small scratch
buffers and allocation rounding are included. All three padding modes use the
same dimensions as the filtering implementation.

The estimator constructs a batched cuFFT plan directly from the padded shape,
without allocating a padded image stack. Planning still allocates the actual
cuFFT workspace on the GPU. Forward and inverse transforms reuse the same
layout and run sequentially, so their workspace is counted once at peak.
The native shape-only API accepts ``dtype`` with ``calc_peak_gpu_mem=True``;
its default remains float32. CUDA context, compilation and unused memory-pool
blocks are outside this array-memory estimate.


Iterative reconstruction padding and output crops
-------------------------------------------------

SIRT, CGLS, FISTA, ADMM and OSEM separate working-grid memory from output
storage. With detector padding enabled, their working width is the larger of
``recon_size`` (or original detector width when omitted) and the padded detector
width. Without padding, the working and requested output grids coincide.
Returned dimensions always follow the requested output size.

Solver images, gradients, normalisation, cached duals, proximal workspace and
circular masks are sized on the full working grid. The final central crop can
coexist with the solver state; final layout packing uses only the cropped size.
ADMM warm starts retain full working-grid images and do not override output
size. Circular masks are applied on the working grid before cropping. As
before, projector allowances for ASTRA remain heuristic and are not observed
by CuPy allocation hooks.

Resampling, averaging, rescaling and blending memory estimates
--------------------------------------------------------------

``data_resampler`` separates input/output stack storage from interpolation
workspace shared by successive images. The per-slice term contains input in
its original uint16 or float32 dtype and output in float32. The fixed term
includes float32 query coordinates, float64 coordinate conversion, masks,
indices, distances, promoted input values and a retained previous result.
The two dimensions supplied to the estimator are the resampled dimensions;
processing slices follow the method's unchanged ``axis``.

Nearest and linear interpolation have separate workspace models. PCHIP also
reserves the first interpolation pass's ``(query points, input height)`` array
and Hermite coefficient/derivative temporaries. Slinear, cubic and quintic
include degree-dependent sparse collocation matrices, coefficient construction
and evaluation buffers. Their cuSOLVER QR workspace uses a conservative
stencil/band-fill allowance: internal factorisation allocations cannot be
measured by CuPy allocation hooks, and this allowance is not a certified bound
for every backend/grid. Higher-order spline estimates can consequently be
substantially larger than the visible array allocations.

``average_projection_frames`` preserves input/output dtype. The estimate
uses the averaging factor, grouped prefix and remainder sizes. It reserves
conversion/packing and reduction output together; uint16 means use float64
accumulation. A factor of one returns the input without an output allocation.
Its output-size helper also resolves the method's default factor of two.

``rescale_to_int`` always returns a separate integer output. Without global
statistics, it reserves finite checking, a cleaned float32 copy and a possible
reduction packing copy for strided data. These precede integer output creation,
so their peak is compared with output storage rather than summed with it.
Supplied global statistics omit the checking/cleanup stage. The estimate must
reserve the possible nonfinite path even when actual input is finite.

``seam_blend_stitched_data`` retains the input, the narrower same-dtype output
and both overlap products alongside their sum. The ramp and these products
use float64, including for integer or float32 input. Ramp storage is shared
by all projections. Overlap size therefore directly affects memory usage.

``data_checker`` corrects in place but its raw kernel needs contiguous data.
Its estimate reserves a packing copy for arbitrary strides, the int32 status
flag and allocation rounding. Disabling ``infsnans_correct`` omits this scratch.
All five models exclude CUDA context, compilation and unused pool blocks.
