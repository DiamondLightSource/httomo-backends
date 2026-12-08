#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Copyright 2022 Diamond Light Source Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ---------------------------------------------------------------------------
# Created By  : Tomography Team at DLS <scientificsoftware@diamond.ac.uk>
# Created Date: 21 September 2023
# ---------------------------------------------------------------------------
"""Modules for memory estimation for reconstruction algorithms"""

import math
from typing import Tuple
import numpy as np
from httomo_backends.cufft import CufftType, cufft_estimate_1d
from httomo_backends.methods_database.packages.backends.httomolibgpu.supporting_funcs.misc import (
    denoise,
)
from httomolibgpu.recon.algorithm import LPRec3d_tomobar
from tomobar.reconstruction.memory import DeviceMemStack
from tomobar._filters.ramlak import ramlak_fft_length
from ._iterative_alignment import alignment_output_dims, estimate_alignment_memory

__all__ = [
    "_calc_memory_bytes_iterative_alignment",
    "_calc_output_dim_iterative_alignment",
    "_calc_memory_bytes_FBP3d_tomobar",
    "_calc_memory_bytes_for_slices_LPRec3d_tomobar",
    "_calc_memory_bytes_SIRT3d_tomobar",
    "_calc_memory_bytes_CGLS3d_tomobar",
    "_calc_memory_bytes_FISTA3d_tomobar",
    "_calc_memory_bytes_ADMM3d_tomobar",
    "_calc_memory_bytes_OSEM3d_tomobar",
    "_calc_output_dim_FBP2d_astra",
    "_calc_output_dim_FBP3d_tomobar",
    "_calc_output_dim_LPRec3d_tomobar",
    "_calc_output_dim_SIRT3d_tomobar",
    "_calc_output_dim_CGLS3d_tomobar",
    "_calc_output_dim_FISTA3d_tomobar",
    "_calc_output_dim_ADMM3d_tomobar",
    "_calc_output_dim_OSEM3d_tomobar",
    "_calc_padding_FISTA3d_tomobar",
    "_calc_padding_ADMM3d_tomobar",
    "_calc_padding_OSEM3d_tomobar",
]


def _calc_memory_bytes_iterative_alignment(non_slice_dims_shape, dtype, **kwargs):
    """Use a coarse solver-based allowance plus alignment workspace/headroom."""
    return estimate_alignment_memory(non_slice_dims_shape, dtype, **kwargs)


def _calc_output_dim_iterative_alignment(non_slice_dims_shape, **kwargs):
    return alignment_output_dims(non_slice_dims_shape, **kwargs)


def _calc_padding_FISTA3d_tomobar(**kwargs) -> Tuple[int, int]:
    return (5, 5)


def _calc_padding_ADMM3d_tomobar(**kwargs) -> Tuple[int, int]:
    return (5, 5)


def _calc_padding_OSEM3d_tomobar(**kwargs) -> Tuple[int, int]:
    return (5, 5)


def __calc_output_dim_recon(non_slice_dims_shape, **kwargs):
    """Function to calculate output dimensions for all reconstructors.
    The change of the dimension depends either on the user-provided "recon_size"
    parameter or taken as the size of the horizontal detector (default).

    """
    DetectorsLengthH = non_slice_dims_shape[1]
    recon_size = kwargs.get("recon_size", None)
    if recon_size is None:
        recon_size = DetectorsLengthH
    output_dims = (recon_size, recon_size)
    return output_dims


def _calc_output_dim_FBP2d_astra(non_slice_dims_shape, **kwargs):
    return __calc_output_dim_recon(non_slice_dims_shape, **kwargs)


def _calc_output_dim_FBP3d_tomobar(non_slice_dims_shape, **kwargs):
    return __calc_output_dim_recon(non_slice_dims_shape, **kwargs)


def _calc_output_dim_LPRec3d_tomobar(non_slice_dims_shape, **kwargs):
    return __calc_output_dim_recon(non_slice_dims_shape, **kwargs)


def _calc_output_dim_SIRT3d_tomobar(non_slice_dims_shape, **kwargs):
    return __calc_output_dim_recon(non_slice_dims_shape, **kwargs)


def _calc_output_dim_CGLS3d_tomobar(non_slice_dims_shape, **kwargs):
    return __calc_output_dim_recon(non_slice_dims_shape, **kwargs)


def _calc_output_dim_FISTA3d_tomobar(non_slice_dims_shape, **kwargs):
    return __calc_output_dim_recon(non_slice_dims_shape, **kwargs)


def _calc_output_dim_ADMM3d_tomobar(non_slice_dims_shape, **kwargs):
    return __calc_output_dim_recon(non_slice_dims_shape, **kwargs)


def _calc_output_dim_OSEM3d_tomobar(non_slice_dims_shape, **kwargs):
    return __calc_output_dim_recon(non_slice_dims_shape, **kwargs)


def _calc_memory_bytes_FBP3d_tomobar(
    non_slice_dims_shape: Tuple[int, int],
    dtype: np.dtype,
    **kwargs,
) -> Tuple[int, int]:
    """Estimate FBP's peak live buffers as per-slice bytes and fixed overhead.

    Reserve float32 packing even for C-contiguous input, since its layout is
    unknown here. Both FFT workspaces are conservatively reserved, even though
    the HTTomolibGPU wrapper releases FFT caches before ASTRA backprojection.
    ASTRA workspace retains a conservative one-projection/one-volume allowance;
    it is not measured by CuPy allocation hooks. cuFFT workspace is normalised
    from a representative 200-slice batch, as in the other FFT estimates.
    CUDA context, kernel compilation and unused pool blocks are not modelled.
    """
    angles, width = (int(size) for size in non_slice_dims_shape)
    detector_pad = kwargs.get("detector_pad", False)
    if detector_pad is True:
        detector_pad = __estimate_detectorHoriz_padding(width)
    elif detector_pad is False:
        detector_pad = 0
    padded_width = width + 2 * detector_pad
    fft_length = ramlak_fft_length(padded_width)
    float_bytes = np.dtype(np.float32).itemsize

    # Original input stays live in the wrapper throughout the call. Preparation
    # may convert/pack it and then edge-pad it in a separate float32 allocation.
    input_bytes = angles * width * dtype.itemsize
    packed_input = angles * width * float_bytes
    projection = angles * padded_width * float_bytes
    preparation = packed_input + (projection if detector_pad else 0)

    slices = 200
    fft_workspace = (
        sum(
            cufft_estimate_1d(nx=fft_length, fft_type=kind, batch=angles * slices)
            for kind in (CufftType.CUFFT_R2C, CufftType.CUFFT_C2R)
        )
        / slices
    )
    spectrum = angles * (fft_length // 2 + 1) * np.dtype(np.complex64).itemsize
    real_fft = angles * fft_length * float_bytes
    response = (fft_length // 2 + 1) * float_bytes

    # The prepared input, spectrum, padded inverse result and cropped result
    # coexist. This also bounds the forward FFT's zero-padded real input.
    filtering = projection + spectrum + real_fft + projection
    # Packing (angles, rows, columns) into (rows, angles, columns) happens
    # before the prepared input is released.
    projection_layout = 3 * projection

    output_dims = _calc_output_dim_FBP3d_tomobar(non_slice_dims_shape, **kwargs)
    output_pixels = math.prod(int(size) for size in output_dims)
    volume = output_pixels * float_bytes
    astra_workspace = projection + volume
    backprojection = projection + volume + astra_workspace
    masking = projection + volume
    # The wrapper packs the final (Y, detector rows, X) transpose while the
    # original reconstruction and cached FFT plans still exist.
    output_layout = 2 * volume

    mask_workspace = 0
    if kwargs.get("recon_mask_radius", 2.0) is not None:
        # sqrt holds an int64 distance plane and a float64 result together.
        # Reserve coordinate vectors/temporaries too; masking itself is in-place.
        mask_workspace = (
            2 * output_pixels + 3 * sum(int(size) for size in output_dims)
        ) * np.dtype(np.int64).itemsize

    per_slice = math.ceil(
        input_bytes
        + fft_workspace
        + max(
            preparation,
            filtering,
            projection_layout,
            backprojection,
            masking,
            output_layout,
        )
    )
    # Fixed masks and filter responses belong to separate stages. Combining
    # the largest per-slice and fixed terms is a conservative linear bound.
    fixed = max(response, mask_workspace) + 32 * 512
    return per_slice, int(fixed)


def _calc_memory_bytes_for_slices_LPRec3d_tomobar(
    dims_shape: Tuple[int, int, int],
    dtype: np.dtype,
    **kwargs,
) -> int:
    with DeviceMemStack():
        kwargs["data_dtype"] = dtype
        return LPRec3d_tomobar(dims_shape, **kwargs)


def _iterative_working_dims(non_slice_dims_shape, **kwargs):
    """Match the wrappers' padded working grid, independently of output crop."""
    width = int(non_slice_dims_shape[1])
    output = __calc_output_dim_recon(non_slice_dims_shape, **kwargs)
    padding = kwargs.get("detector_pad", False)
    if padding is True:
        padding = __estimate_detectorHoriz_padding(width)
    elif padding is False:
        padding = 0
    working = max(output[0], width + 2 * padding) if padding else output[0]
    return (working, working)


def _calc_memory_bytes_SIRT3d_tomobar(
    non_slice_dims_shape: Tuple[int, int],
    dtype: np.dtype,
    **kwargs,
) -> Tuple[int, int]:
    """Bound live SIRT buffers as per-slice bytes plus fixed mask overhead.

    Only the caller's input uses its storage dtype. Solver data, normalisation,
    image and reusable scratch are float32. Padding enlarges the working grid;
    recon_size controls the central output crop. Reserve packing
    because input strides are unavailable to this estimator.

    ASTRA's internal allocations are outside CuPy hooks. Retain a conservative
    one-projection/one-volume workspace allowance during projector calls; this
    is a heuristic, not a profiled upper bound on ASTRA internals. CUDA context,
    compilation and unused memory-pool blocks are outside this model.
    """
    angles, width = (int(size) for size in non_slice_dims_shape)
    detector_pad = kwargs.get("detector_pad", False)
    if detector_pad is True:
        detector_pad = __estimate_detectorHoriz_padding(width)
    elif detector_pad is False:
        detector_pad = 0
    float_bytes = np.dtype(np.float32).itemsize
    input_bytes = angles * width * np.dtype(dtype).itemsize
    packed_input = angles * width * float_bytes
    projection = angles * (width + 2 * detector_pad) * float_bytes
    output_dims = _iterative_working_dims(non_slice_dims_shape, **kwargs)
    returned_volume = (
        math.prod(__calc_output_dim_recon(non_slice_dims_shape, **kwargs)) * 4
    )
    output_pixels = math.prod(int(size) for size in output_dims)
    volume = output_pixels * float_bytes

    # Own the prepared projections. Conversion, padding and final layout packing
    # can coexist before preparation releases its intermediate allocations.
    preparation = packed_input + 2 * projection if detector_pad else packed_input
    astra_workspace = projection + volume
    # R = 1 / A(ones_like(image)); C = 1 / AT(ones_like(projections)).
    # Projection/volume outputs also coexist with reciprocal results in setup.
    setup = max(
        2 * projection + 2 * volume + astra_workspace,
        3 * projection + volume,
        3 * projection + 2 * volume + astra_workspace,
        2 * projection + 3 * volume,
    )
    # Owned projections, image, R, C and one reusable projection/volume scratch
    # survive every iteration. Updates operate in place; iteration count does
    # not multiply storage. Masking retains the state until _solve returns.
    solver_buffers = 3 * projection + 3 * volume
    iteration = solver_buffers + astra_workspace
    masking = solver_buffers + returned_volume
    # The solver state has been released before the wrapper packs its output.
    output_layout = 2 * returned_volume
    per_slice = input_bytes + max(preparation, setup, iteration, masking, output_layout)
    mask_workspace = 0
    if kwargs.get("recon_mask_radius", 2.0) is not None:
        # The int64 squared-distance plane and float64 square-root result
        # coexist, along with coordinate vectors. This plane is shared by rows.
        mask_workspace = (
            2 * output_pixels + 3 * sum(int(size) for size in output_dims)
        ) * np.dtype(np.int64).itemsize
    # Combining separate stage maxima gives a conservative linear bound. Allow
    # for CuPy's 512-byte allocation rounding and small scalar temporaries.
    return int(per_slice), int(mask_workspace + 32 * 512)


def _calc_memory_bytes_CGLS3d_tomobar(
    non_slice_dims_shape: Tuple[int, int],
    dtype: np.dtype,
    **kwargs,
) -> Tuple[int, int]:
    """Bound current CGLS storage as per-slice bytes plus fixed overhead.

    Only the original input uses its storage dtype. Owned projections, residual,
    image, search direction, scratch and norm temporaries use float32. Volume
    storage follows the padded working grid; recon_size controls the output crop.

    Projector stages reserve one extra projection and volume for ASTRA internals.
    This is a conservative heuristic, not a profiled bound; CuPy allocation hooks
    cannot observe those allocations. CUDA context, compilation and unused pool
    blocks are outside this model.
    """
    angles, width = (int(size) for size in non_slice_dims_shape)
    detector_pad = kwargs.get("detector_pad", False)
    if detector_pad is True:
        detector_pad = __estimate_detectorHoriz_padding(width)
    elif detector_pad is False:
        detector_pad = 0
    float_bytes = np.dtype(np.float32).itemsize
    input_bytes = angles * width * np.dtype(dtype).itemsize
    packed_input = angles * width * float_bytes
    projection = angles * (width + 2 * detector_pad) * float_bytes
    output_dims = _iterative_working_dims(non_slice_dims_shape, **kwargs)
    returned_volume = (
        math.prod(__calc_output_dim_recon(non_slice_dims_shape, **kwargs)) * 4
    )
    output_pixels = math.prod(int(size) for size in output_dims)
    volume = output_pixels * float_bytes

    # Conversion, padding and layout packing can coexist while preparing an
    # owned projection buffer; the caller retains the original input.
    preparation = packed_input + 2 * projection if detector_pad else packed_input
    astra_workspace = projection + volume
    # r = data - A(image); d = AT(r); normr2 = sum(d * d).
    setup = max(
        projection + volume + projection + astra_workspace,
        3 * projection + volume,
        2 * projection + 2 * volume + astra_workspace,
        2 * projection + 3 * volume,
    )
    # Retain data, residual, image and search direction, plus one reusable
    # projection and volume scratch. Norm reductions materialise an additional
    # squared projection or volume; the search-direction update is in place.
    solver_buffers = 3 * projection + 3 * volume
    iteration = max(
        solver_buffers + astra_workspace,
        solver_buffers + projection,
        solver_buffers + volume,
    )
    masking = solver_buffers + returned_volume
    # The one-shot solver releases its state before the wrapper's contiguous
    # output transpose, leaving only the reconstruction and its packed copy.
    output_layout = 2 * returned_volume
    per_slice = input_bytes + max(preparation, setup, iteration, masking, output_layout)
    mask_workspace = 0
    if kwargs.get("recon_mask_radius", 2.0) is not None:
        # int64 squared-distance and float64 sqrt planes coexist. Coordinates
        # and their temporaries are vectors; the mask is shared by detector rows.
        mask_workspace = (
            2 * output_pixels + 3 * sum(int(size) for size in output_dims)
        ) * np.dtype(np.int64).itemsize
    # Independent stage maxima form a conservative linear bound. Small scalar
    # reductions and 512-byte allocation rounding belong in the fixed reserve.
    return int(per_slice), int(mask_workspace + 32 * 512)


def _regularisation_workspace(output_dims, **kwargs):
    """Return a denoiser's input-inclusive estimate; zero strength omits it."""
    estimators = {
        "ROF_TV": denoise._calc_memory_bytes_total_variation_ROF,
        "PD_TV": denoise._calc_memory_bytes_total_variation_PD,
        "SB_TV": denoise._calc_memory_bytes_total_variation_SB,
        "FGP_TV": denoise._calc_memory_bytes_total_variation_FGP,
        "TGV": denoise._calc_memory_bytes_total_generalised_variation,
        "NDF": denoise._calc_memory_bytes_nonlinear_diffusion,
    }
    method = kwargs.get("regularisation_type", "PD_TV")
    if method not in estimators:
        raise ValueError(f"Unsupported regularisation_type: {method}")
    if kwargs.get("regularisation_parameter", 0.000001) == 0:
        return 0, 0
    return estimators[method](
        output_dims,
        np.dtype(np.float32),
        half_precision=kwargs.get("regularisation_half_precision", True),
    )


def _calc_memory_bytes_FISTA3d_tomobar(
    non_slice_dims_shape: Tuple[int, int],
    dtype: np.dtype,
    **kwargs,
) -> Tuple[int, int]:
    """Bound FISTA stages, including subset scratch and native regularisation.

    Working storage is float32, independently of the original input dtype.
    Subsets borrow the full prepared projections; scratch and ASTRA allowances
    use the largest subset. Volumes use the padded working grid, before cropping.
    ASTRA's extra projection/volume allowance is a heuristic, not a profiled
    bound. CUDA context, compilation and unused pool blocks are not modelled.
    """
    angles, width = (int(size) for size in non_slice_dims_shape)
    subsets = kwargs.get("subsets_number", 6)
    if not isinstance(subsets, (int, np.integer)) or isinstance(subsets, bool):
        raise ValueError("subsets_number must be an integer between 1 and view count")
    if not 1 <= subsets <= angles:
        raise ValueError("subsets_number must be between 1 and view count")
    if kwargs.get("data_fidelity", "LS") != "LS":
        raise ValueError("FISTA3d_tomobar supports only LS data fidelity")
    detector_pad = kwargs.get("detector_pad", False)
    if detector_pad is True:
        detector_pad = __estimate_detectorHoriz_padding(width)
    elif detector_pad is False:
        detector_pad = 0
    float_dtype = np.dtype(np.float32)
    input_bytes = angles * width * np.dtype(dtype).itemsize
    packed_input = angles * width * float_dtype.itemsize
    projection = angles * (width + 2 * detector_pad) * float_dtype.itemsize
    subset_projection = (
        math.ceil(angles / subsets) * (width + 2 * detector_pad) * float_dtype.itemsize
    )
    output_dims = _iterative_working_dims(non_slice_dims_shape, **kwargs)
    returned_volume = (
        math.prod(__calc_output_dim_recon(non_slice_dims_shape, **kwargs)) * 4
    )
    volume = math.prod(int(size) for size in output_dims) * float_dtype.itemsize
    preparation = packed_input + 2 * projection if detector_pad else packed_input

    # powermethod runs before solver setup and retains its initial volume,
    # previous iterates and old projection while projector results are created.
    # Include one subset projection/volume for ASTRA during projector calls.
    power_method = max(
        4 * volume + 2 * subset_projection, 3 * volume + 3 * subset_projection
    )
    # Retain prepared projections, subset scratch and gradient, plus the image,
    # momentum and an older image still referenced by the state within a step.
    solver_buffers = projection + subset_projection + 4 * volume
    gradient = solver_buffers + subset_projection + volume

    regularisation_bytes, regularisation_fixed = _regularisation_workspace(
        output_dims, **kwargs
    )
    if regularisation_bytes:
        # The denoiser's input is the existing extrapolated image, already in
        # solver_buffers. Keep its conservative packing/finite-check reserves.
        regularisation = solver_buffers + regularisation_bytes - volume
    else:
        # A disabled proximal map can still allocate a clipped image.
        regularisation = solver_buffers + (
            volume if kwargs.get("nonnegativity", True) else 0
        )
    output_layout = 2 * returned_volume
    per_slice = input_bytes + max(
        preparation,
        power_method,
        gradient,
        regularisation,
        solver_buffers + returned_volume,
        output_layout,
    )
    mask_workspace = 0
    if kwargs.get("recon_mask_radius", 2.0) is not None:
        mask_workspace = (
            2 * math.prod(int(size) for size in output_dims)
            + 3 * sum(int(size) for size in output_dims)
        ) * np.dtype(np.int64).itemsize
    # Independent fixed/per-slice maxima form a conservative linear bound.
    return int(per_slice), int(max(mask_workspace, regularisation_fixed) + 32 * 512)


def _calc_memory_bytes_OSEM3d_tomobar(
    non_slice_dims_shape: Tuple[int, int],
    dtype: np.dtype,
    **kwargs,
) -> Tuple[int, int]:
    """Bound OSEM/MLEM stages using float32 solver and regulariser storage.

    Keep the full owned projection array; subsets borrow views and scratch is
    sized for the largest subset. Sensitivity is cached for MLEM but released
    before each proximal call in ordered-subset OSEM. ASTRA's extra projection
    and volume allowance is a heuristic, not a profiled bound. Context,
    compilation and unused pool blocks are outside this model.
    """
    angles, width = (int(size) for size in non_slice_dims_shape)
    subsets = kwargs.get("subsets_number", 12)
    if not isinstance(subsets, (int, np.integer)) or isinstance(subsets, bool):
        raise ValueError("subsets_number must be an integer between 1 and view count")
    if not 1 <= subsets <= angles:
        raise ValueError("subsets_number must be between 1 and view count")
    padding = kwargs.get("detector_pad", False)
    if padding is True:
        padding = __estimate_detectorHoriz_padding(width)
    elif padding is False:
        padding = 0
    float_dtype = np.dtype(np.float32)
    input_bytes = angles * width * np.dtype(dtype).itemsize
    packed_input = angles * width * float_dtype.itemsize
    projection = angles * (width + 2 * padding) * float_dtype.itemsize
    subset_projection = (
        math.ceil(angles / subsets) * (width + 2 * padding) * float_dtype.itemsize
    )
    output_dims = _iterative_working_dims(non_slice_dims_shape, **kwargs)
    returned_volume = (
        math.prod(__calc_output_dim_recon(non_slice_dims_shape, **kwargs)) * 4
    )
    volume = math.prod(int(size) for size in output_dims) * float_dtype.itemsize
    preparation = packed_input + 2 * projection if padding else packed_input
    # Current image, older image held by the state until a subset sweep returns,
    # and reusable backprojection scratch. The prediction buffer becomes the
    # ratio in place, so there is no independent full-data ratio allocation.
    solver_buffers = projection + subset_projection + 3 * volume
    astra_workspace = subset_projection + volume
    # Sensitivity = AT(ones_like(subset)); previous scratch can remain live
    # during recomputation. Sensitivity is one volume, never one per subset.
    sensitivity = solver_buffers + subset_projection + volume + astra_workspace
    projection_update = solver_buffers + volume + astra_workspace
    retained_sensitivity = volume if subsets == 1 else 0
    regularisation_bytes, regularisation_fixed = _regularisation_workspace(
        output_dims, **kwargs
    )
    if regularisation_bytes:
        # Reuse the current image as denoiser input; its input reservation is
        # already counted in solver_buffers. Retain packing/finite-check bounds.
        proximal = solver_buffers + retained_sensitivity + regularisation_bytes - volume
    else:
        proximal = (
            solver_buffers
            + retained_sensitivity
            + (volume if kwargs.get("nonnegativity", True) else 0)
        )
    masking = solver_buffers + retained_sensitivity + returned_volume
    output_layout = 2 * returned_volume
    per_slice = input_bytes + max(
        preparation, sensitivity, projection_update, proximal, masking, output_layout
    )
    mask_workspace = 0
    if kwargs.get("recon_mask_radius", 2.0) is not None:
        mask_workspace = (
            2 * math.prod(int(size) for size in output_dims)
            + 3 * sum(int(size) for size in output_dims)
        ) * np.dtype(np.int64).itemsize
    return int(per_slice), int(max(mask_workspace, regularisation_fixed) + 32 * 512)


def _calc_memory_bytes_ADMM3d_tomobar(
    non_slice_dims_shape: Tuple[int, int],
    dtype: np.dtype,
    **kwargs,
) -> Tuple[int, int]:
    """Bound ADMM's warm start, preparation, data solve and proximal stages.

    CG is the wrapper default. Float32 solver storage follows the effective
    padded working grid, independently of initialisation and output crop.
    Original GPU weights retain their own dtype; owned weights are float32.
    ASTRA workspace is a heuristic projection/volume allowance, not a profiled
    upper bound. Context, compilation and unused pool blocks are not modelled.
    """
    angles, width = (int(size) for size in non_slice_dims_shape)
    padding = kwargs.get("detector_pad", False)
    if padding is True:
        padding = __estimate_detectorHoriz_padding(width)
    elif padding is False:
        padding = 0
    float_dtype = np.dtype(np.float32)
    packed_input = angles * width * float_dtype.itemsize
    input_bytes = angles * width * np.dtype(dtype).itemsize
    projection = angles * (width + 2 * padding) * float_dtype.itemsize
    output_dims = _iterative_working_dims(non_slice_dims_shape, **kwargs)
    returned_volume = (
        math.prod(__calc_output_dim_recon(non_slice_dims_shape, **kwargs)) * 4
    )
    volume = math.prod(int(size) for size in output_dims) * float_dtype.itemsize
    fidelity = kwargs.get("data_fidelity", "LS")
    solver = kwargs.get("data_solver", "cg")
    initialisation = kwargs.get("initialisation")
    if fidelity not in ("LS", "PWLS", "SWLS"):
        raise ValueError(f"Unsupported data_fidelity: {fidelity}")
    if solver not in ("cg", "linearised"):
        raise ValueError(f"Unsupported data_solver: {solver}")
    if initialisation not in (None, "FBP", "CGLS", "SIRT"):
        raise ValueError(f"Unsupported initialisation: {initialisation}")
    weights = kwargs.get("weights")
    if fidelity == "LS" and weights is not None:
        raise ValueError("weights are only supported for PWLS and SWLS")
    if fidelity != "LS" and weights is None:
        raise ValueError("weights are required for PWLS and SWLS")
    original_weights = 0
    owned_weights = 0
    preparation = packed_input + 2 * projection if padding else packed_input
    if weights is not None:
        if not isinstance(weights, np.ndarray):
            # NumPy weights are uploaded; only GPU originals consume device
            # storage throughout the call. Read metadata without transferring.
            original_weights = angles * width * np.dtype(weights.dtype).itemsize
        owned_weights = projection
        preparation = max(
            preparation,
            projection + packed_input + 2 * projection + projection // 4,
        )
    # Cached SWLS sums and transient weighted reductions have (rows, columns)
    # shape, so their size is per slice rather than fixed across detector rows.
    swls_workspace = (
        4 * (width + 2 * padding) * float_dtype.itemsize if fidelity == "SWLS" else 0
    )
    astra_workspace = projection + volume
    # Owned data/weights, projection scratch, image, data image z, scaled dual u,
    # next-image buffer and reusable gradient. CG does not store another RHS.
    solver_buffers = 2 * projection + owned_weights + 5 * volume
    regularisation_bytes, regularisation_fixed = _regularisation_workspace(
        output_dims, **kwargs
    )
    # PD-TV retains one dual per spatial axis between ADMM proximal calls. The
    # denoiser estimate already includes those duals during the proximal stage.
    cached_duals = 0
    if regularisation_bytes and kwargs.get("regularisation_type", "PD_TV") == "PD_TV":
        dual_dtype = (
            np.float16
            if kwargs.get("regularisation_half_precision", True)
            else np.float32
        )
        cached_duals = (
            math.prod(int(size) for size in output_dims)
            * 3
            * np.dtype(dual_dtype).itemsize
        )
    if solver == "cg":
        # Copy of z, residual and direction, plus a multiplication/reduction
        # temporary or projector workspace. These are reused for CG iterations.
        data_solve = (
            solver_buffers + cached_duals + 3 * volume + max(volume, astra_workspace)
        )
    else:
        data_solve = solver_buffers + cached_duals + astra_workspace
    # The returned CG image and proximal output coexist with the retired data
    # and image buffers until the iteration commits its new bindings.
    extra_data_image = volume if solver == "cg" else 0
    if regularisation_bytes:
        proximal = solver_buffers + extra_data_image + regularisation_bytes - volume
    else:
        proximal = (
            solver_buffers
            + extra_data_image
            + (volume if kwargs.get("nonnegativity", False) else 0)
        )
    refresh_gradient = (
        solver_buffers + extra_data_image + volume + cached_duals + astra_workspace
    )
    masking = solver_buffers + cached_duals + returned_volume
    power_method = 0
    if solver == "linearised" and kwargs.get("lipschitz_constant") is None:
        power_method = (
            projection
            + owned_weights
            + volume
            + max(4 * volume + 2 * projection, 3 * volume + 3 * projection)
        )
    stage = max(
        preparation,
        power_method,
        data_solve,
        proximal,
        refresh_gradient,
        masking,
        2 * returned_volume,
    )

    warm_per_slice = warm_fixed = retained_fft = 0
    retained_initial = volume if initialisation is not None else 0
    if initialisation is not None:
        warm_kwargs = {**kwargs, "recon_size": output_dims[0]}
        estimator = {
            "FBP": _calc_memory_bytes_FBP3d_tomobar,
            "SIRT": _calc_memory_bytes_SIRT3d_tomobar,
            "CGLS": _calc_memory_bytes_CGLS3d_tomobar,
        }[initialisation]
        warm_per_slice, warm_fixed = estimator(
            non_slice_dims_shape, dtype, **warm_kwargs
        )
        if initialisation == "FBP":
            # FBP's cached FFT plans survive while ADMM uses the warm image.
            length = ramlak_fft_length(width + 2 * padding)
            retained_fft = (
                sum(
                    cufft_estimate_1d(nx=length, fft_type=kind, batch=angles * 200)
                    for kind in (CufftType.CUFFT_R2C, CufftType.CUFFT_C2R)
                )
                / 200
            )
    per_slice = original_weights + max(
        warm_per_slice,
        input_bytes + retained_initial + retained_fft + swls_workspace + stage,
    )
    mask_workspace = 0
    if kwargs.get("recon_mask_radius", 2.0) is not None:
        mask_workspace = (
            2 * math.prod(int(size) for size in output_dims)
            + 3 * sum(int(size) for size in output_dims)
        ) * np.dtype(np.int64).itemsize
    return math.ceil(per_slice), int(
        max(mask_workspace, regularisation_fixed, warm_fixed) + 32 * 512
    )


def __estimate_detectorHoriz_padding(detX_size: int) -> int:
    """Pad each side to the square diagonal, with a 50% padding margin.

    Round upwards only after applying the margin to preserve it for odd and
    small detector widths. This is a width-based heuristic for reducing
    boundary artefacts, not a guarantee for arbitrary reconstruction geometry.
    """
    return math.ceil(1.5 * (math.sqrt(2.0) - 1.0) * detX_size / 2.0)
