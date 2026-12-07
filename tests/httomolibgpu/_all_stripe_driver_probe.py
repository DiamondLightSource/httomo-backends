"""Fresh-context retained-driver-memory check for the combined stripe pipeline."""

import json
import sys

import cupy as cp
import numpy as np
from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.prep.stripe import remove_all_stripe


def main():
    large, small, dim, normalize, device = (int(value) for value in sys.argv[1:])
    options = dict(la_size=large, sm_size=small, dim=dim, normalize=bool(normalize))
    with cp.cuda.Device(device):
        host = 1 + np.random.default_rng(42).random((64, 1, 64), dtype=np.float32)
        argument = cp.asarray(host)
        warm = remove_all_stripe(
            argument, la_size=1, sm_size=1, normalize=bool(normalize)
        )
        cp.cuda.Device().synchronize()
        del warm, argument
        cp.get_default_memory_pool().free_all_blocks()
        q = MethodsDatabaseQuery("httomolibgpu.prep.stripe", "remove_all_stripe")
        per, fixed = q.calculate_memory_bytes((64, 64), np.dtype(np.float32), **options)
        before = cp.cuda.runtime.memGetInfo()[0]
        with cp.cuda.using_allocator(None):
            argument = cp.asarray(host)
            output = remove_all_stripe(argument, **options)
            cp.cuda.Device().synchronize()
            after = cp.cuda.runtime.memGetInfo()[0]
            assert output is argument
        print(
            json.dumps(dict(estimate=per + fixed, driver_drop=max(0, before - after)))
        )


if __name__ == "__main__":
    main()
