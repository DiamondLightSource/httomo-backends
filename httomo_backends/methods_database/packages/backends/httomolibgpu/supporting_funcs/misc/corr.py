import inspect
import math
from functools import lru_cache
from typing import Tuple

import numpy as np

from httomolibgpu import cupywrapper
from httomolibgpu.cuda_kernels import load_cuda_module
from httomolibgpu.misc.corr import median_filter, remove_outlier

__all__ = [
    "_calc_padding_remove_outlier",
    "_calc_padding_median_filter",
    "_calc_memory_bytes_median_filter",
    "_calc_memory_bytes_remove_outlier",
]


def _median_local_memory_reserve(local_bytes, multiprocessors, threads_per_sm):
    """Reserve local backing for full thread capacity, with allocation margins.

    CUDA reports function-local bytes per thread. Round each frame to 512 bytes,
    then round the device-wide allowance to 2 MiB and add one extra 2 MiB page.
    This is a conservative heuristic: the driver can retain context-wide local
    storage, and its allocation policy is not specified by this attribute.
    """
    if local_bytes == 0:
        return 0
    frame = (int(local_bytes) + 511) // 512 * 512
    total = frame * int(multiprocessors) * int(threads_per_sm)
    page = 2 * 1024 * 1024
    return (total + page - 1) // page * page + page


@lru_cache(maxsize=128)
def _median_device_workspace(device_id, dtype_name, kernel_size):
    """Query the actual kernel on the selected GPU without launching it."""
    cp = cupywrapper.cp
    with cp.cuda.Device(device_id):
        kind = "float" if dtype_name == "float32" else "unsigned_short"
        kernel = load_cuda_module("median_kernel").get_function(
            f"median_general_kernel3d_{kind}_{kernel_size}"
        )
        local_bytes = kernel.attributes["local_size_bytes"]
        properties = cp.cuda.runtime.getDeviceProperties(device_id)
        return _median_local_memory_reserve(
            local_bytes,
            properties["multiProcessorCount"],
            properties["maxThreadsPerMultiProcessor"],
        )


def _median_kernel_workspace(dtype, kernel_size):
    cupywrapper.require_gpu("median filter memory estimation")
    device_id = cupywrapper.cp.cuda.runtime.getDevice()
    return _median_device_workspace(device_id, dtype.name, kernel_size)


def _calc_memory_bytes_median_filter(non_slice_dims_shape, dtype, **kwargs):
    """Reserve three arrays per slice plus kernel/device-specific local memory.

    Input strides are unknown here, so reserve the original input, a contiguous
    copy and output in the input dtype. CUDA kernel local memory is outside
    CuPy allocation hooks and is included as a fixed device-wide allowance.
    Context, compilation, other kernels' retained backing and unused CuPy pool
    blocks are outside this estimate. Padding rows are supplied by the caller.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.uint16)):
        raise ValueError("median_filter/remove_outlier require float32 or uint16")
    default = inspect.signature(median_filter).parameters["kernel_size"].default
    kernel_size = kwargs.get("kernel_size", default)
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, (int, np.integer)):
        raise ValueError("kernel_size must be one of 3, 5, 7, 9, 11, 13")
    if kernel_size not in (3, 5, 7, 9, 11, 13):
        raise ValueError("kernel_size must be one of 3, 5, 7, 9, 11, 13")
    per_slice = (
        3 * math.prod(int(size) for size in non_slice_dims_shape) * dtype.itemsize
    )
    fixed = _median_kernel_workspace(dtype, int(kernel_size)) + 3 * 511
    return int(per_slice), int(fixed)


def _calc_memory_bytes_remove_outlier(non_slice_dims_shape, dtype, **kwargs):
    # remove_outlier delegates to the same median kernel; dif changes no storage.
    return _calc_memory_bytes_median_filter(non_slice_dims_shape, dtype, **kwargs)


def _calc_padding_remove_outlier(**kwargs) -> Tuple[int, int]:
    if "kernel_size" not in kwargs:
        params = inspect.signature(remove_outlier).parameters
        kwargs["kernel_size"] = params["kernel_size"].default

    kernel_size = kwargs["kernel_size"]
    return (kernel_size // 2, kernel_size // 2)


def _calc_padding_median_filter(**kwargs) -> Tuple[int, int]:
    if "kernel_size" not in kwargs:
        params = inspect.signature(median_filter).parameters
        kwargs["kernel_size"] = params["kernel_size"].default

    kernel_size = kwargs["kernel_size"]
    return (kernel_size // 2, kernel_size // 2)
