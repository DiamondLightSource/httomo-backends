"""Fresh-context retained-driver-memory probe for sorting stripe removal."""

import json
import sys

import cupy as cp
import numpy as np
from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.prep.stripe import remove_stripe_based_sorting


def main():
    dtype = np.dtype(sys.argv[1])
    size, dim, device = (int(value) for value in sys.argv[2:])
    with cp.cuda.Device(device):
        host = (
            np.random.default_rng(42).integers(1, 4096, size=(64, 1, 64)).astype(dtype)
        )
        # Warm sorting, copies and singleton filtering without a rank-selection
        # window, so this context has not run the target median kernel yet.
        argument = cp.asarray(host)
        warm = remove_stripe_based_sorting(argument, size=1)
        cp.cuda.Device().synchronize()
        del warm, argument
        cp.get_default_memory_pool().free_all_blocks()
        q = MethodsDatabaseQuery(
            "httomolibgpu.prep.stripe", "remove_stripe_based_sorting"
        )
        per, fixed = q.calculate_memory_bytes((64, 64), dtype, size=size, dim=dim)
        before = cp.cuda.runtime.memGetInfo()[0]
        with cp.cuda.using_allocator(None):
            argument = cp.asarray(host)
            output = remove_stripe_based_sorting(argument, size=size, dim=dim)
            cp.cuda.Device().synchronize()
            after = cp.cuda.runtime.memGetInfo()[0]
            assert output is argument
        print(
            json.dumps(dict(estimate=per + fixed, driver_drop=max(0, before - after)))
        )


if __name__ == "__main__":
    main()
