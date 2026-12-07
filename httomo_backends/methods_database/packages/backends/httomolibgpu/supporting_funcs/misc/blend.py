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
"""Modules supporting blend functions"""

from typing import Tuple
import numpy as np

__all__ = [
    "_calc_output_dim_seam_blend_stitched_data",
    "_calc_memory_bytes_seam_blend_stitched_data",
]


def _calc_output_dim_seam_blend_stitched_data(
    non_slice_dims_shape: Tuple[int, int],
    **kwargs,
) -> Tuple[int, int]:
    overlap: int = kwargs["overlap"]

    return non_slice_dims_shape[0], non_slice_dims_shape[1] - overlap


def _calc_memory_bytes_seam_blend_stitched_data(non_slice_dims_shape, dtype, **kwargs):
    """Reserve input, reduced-width output and three float64 overlap slabs.

    The NumPy ramp is float64; multiplying by it promotes integer and float32
    inputs. Both products coexist with their sum before assignment to output.
    The ramp is shared by all projections, and input/output preserve dtype.
    """
    dtype = np.dtype(dtype)
    if dtype not in tuple(
        np.dtype(t) for t in (np.float32, np.float64, np.uint8, np.uint16, np.uint32)
    ):
        raise ValueError("unsupported seam blend dtype")
    height, width = (int(size) for size in non_slice_dims_shape)
    overlap = kwargs["overlap"]
    if (
        isinstance(overlap, (bool, np.bool_))
        or not isinstance(overlap, (int, np.integer))
        or not 0 <= overlap < width
    ):
        raise ValueError(
            "overlap must be a nonnegative integer smaller than detector width"
        )
    original = height * width * dtype.itemsize
    output = height * (width - overlap) * dtype.itemsize
    products = 3 * height * overlap * 8
    return int(original + output + products), int(overlap * 8 + 8 * 511)
