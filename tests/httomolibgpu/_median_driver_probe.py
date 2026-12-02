"""Fresh CUDA context probe for median-kernel driver memory regression tests."""

import json
import sys

import cupy as cp
import numpy as np

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.cuda_kernels import load_cuda_module
from httomolibgpu.misc.corr import median_filter


def main():
    dtype = np.dtype(sys.argv[1])
    size, device = int(sys.argv[2]), int(sys.argv[3])
    with cp.cuda.Device(device):
        host = np.ones((3, 32, 128), dtype=dtype)
        # Warm the copy kernels and register-only median before the baseline.
        argument = cp.array(host, order="F")
        warm = median_filter(argument, kernel_size=3)
        cp.cuda.Device().synchronize()
        del warm, argument
        cp.get_default_memory_pool().free_all_blocks()
        query = MethodsDatabaseQuery("httomolibgpu.misc.corr", "median_filter")
        per_slice, fixed = query.calculate_memory_bytes(
            host.shape[1:], dtype, kernel_size=size
        )
        kind = "float" if dtype == np.dtype(np.float32) else "unsigned_short"
        local = (
            load_cuda_module("median_kernel")
            .get_function(f"median_general_kernel3d_{kind}_{size}")
            .attributes["local_size_bytes"]
        )
        cp.cuda.Device().synchronize()
        before = cp.cuda.runtime.memGetInfo()[0]
        # Avoid pool reuse hiding fresh driver allocations. Local backing may
        # stay reserved after the kernel; this observes that retained usage,
        # not every transient allocation during kernel execution.
        with cp.cuda.using_allocator(None):
            argument = cp.array(host, order="F")
            output = median_filter(argument, kernel_size=size)
            cp.cuda.Device().synchronize()
            after = cp.cuda.runtime.memGetInfo()[0]
            assert output.shape == host.shape
        print(
            json.dumps(
                dict(
                    local_bytes=local,
                    driver_drop=max(0, before - after),
                    estimate=host.shape[0] * per_slice + fixed,
                    fixed=fixed,
                )
            )
        )


if __name__ == "__main__":
    main()
