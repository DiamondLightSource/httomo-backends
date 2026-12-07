"""Isolated, opt-in FBP probe including ASTRA allocations outside CuPy's pool."""

import json
import sys
import threading

import astra
from astra import experimental
import cupy as cp
import numpy as np

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.recon.algorithm import FBP3d_tomobar


def main():
    views, width, padding = json.loads(sys.argv[1])
    angles = np.linspace(0, np.pi, views, endpoint=False)
    # Initialise kernels/context with a small reconstruction before measuring.
    result = FBP3d_tomobar(
        cp.ones((65, 1, 64), cp.float32), np.linspace(0, np.pi, 65, endpoint=False)
    )
    del result
    cp.fft.config.get_plan_cache().clear()
    cp.get_default_memory_pool().free_all_blocks()
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "FBP3d_tomobar")
    per_slice, fixed = query.calculate_memory_bytes(
        (views, width), np.dtype("float32"), detector_pad=padding, recon_size=width
    )
    free, total = cp.cuda.runtime.memGetInfo()
    # An 8 GiB logical ceiling, also respecting other users of a shared GPU.
    budget = min(8 * 2**30, int(free * 0.85))
    rows = (budget - fixed) // per_slice
    if rows < 2:
        print(
            json.dumps({"skip": "Insufficient free GPU memory for the large FBP probe"})
        )
        return
    lowest_free = [free]
    stages = []
    original_link = astra.data3d.link
    original_bp = experimental.do_composite_BP

    def record_link(kind, geometry, data):
        if kind == "-sino":
            stages.append({"padded_width": astra.geom_size(geometry)[2]})
        return original_link(kind, geometry, data)

    def record_bp(*args):
        pool = cp.get_default_memory_pool()
        stages[-1]["unused_pool_before_bp"] = pool.total_bytes() - pool.used_bytes()
        lowest_free[0] = min(lowest_free[0], cp.cuda.runtime.memGetInfo()[0])
        return original_bp(*args)

    astra.data3d.link = record_link
    experimental.do_composite_BP = record_bp
    done = threading.Event()

    def monitor():
        with cp.cuda.Device(0):
            while not done.wait(0.002):
                lowest_free[0] = min(lowest_free[0], cp.cuda.runtime.memGetInfo()[0])

    thread = threading.Thread(target=monitor)
    thread.start()
    try:
        data = cp.ones((views, rows, width), dtype=cp.float32)
        result = FBP3d_tomobar(data, angles, detector_pad=padding, recon_size=width)
        cp.cuda.Device().synchronize()
        lowest_free[0] = min(lowest_free[0], cp.cuda.runtime.memGetInfo()[0])
        print(
            json.dumps(
                {
                    "shape": list(data.shape),
                    "padding": padding,
                    "estimate": rows * per_slice + fixed,
                    "next_row_estimate": (rows + 1) * per_slice + fixed,
                    "budget": budget,
                    "driver_peak": free - lowest_free[0],
                    "output_shape": list(result.shape),
                    "finite": bool(cp.isfinite(result).all()),
                    "nonzero": bool(cp.any(result)),
                    "stages": stages,
                }
            )
        )
    finally:
        done.set()
        thread.join()


if __name__ == "__main__":
    main()
