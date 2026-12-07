"""Registered TI memory estimates against cold-plan GPU allocation peaks."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.prep.stripe import remove_stripe_ti
from .memory import MaxMemoryHook


def check(shape, dtype, layout, beta):
    host = np.ones(shape, dtype=dtype)
    warm = remove_stripe_ti(cp.asarray(host), beta=beta)
    cp.cuda.Device().synchronize()
    del warm
    # Include cold FFT plan work areas even after warming computational kernels.
    cp.fft.config.get_plan_cache().clear()
    cp.get_default_memory_pool().free_all_blocks()
    hook = MaxMemoryHook()
    with hook:
        argument = cp.array(host, order="F" if layout == "F" else "C")
        if layout == "reversed":
            argument = argument[..., ::-1]
        output = remove_stripe_ti(argument, beta=beta)
        cp.cuda.Device().synchronize()
    q = MethodsDatabaseQuery("httomolibgpu.prep.stripe", "remove_stripe_ti")
    per_slice, fixed = q.calculate_memory_bytes(
        (shape[0], shape[2]), np.dtype(dtype), beta=beta
    )
    assert shape[1] * per_slice + fixed >= hook.max_mem
    assert output.shape == shape
    assert output.dtype == dtype
    # Even widths update caller storage; odd widths return a view of the
    # padded allocation. No independent full-sized return copy is created.
    assert cp.shares_memory(output, argument) == (shape[2] % 2 == 0)


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("width", [1, 2, 3, 64, 65, 127, 128, 255, 256, 257, 513])
@pytest.mark.parametrize("rows", [1, 3, 17])
@pytest.mark.parametrize("layout", ["C", "F", "reversed"])
def test_ti_memory_covers_padding_and_fft_peaks(
    dtype, width, rows, layout, ensure_clean_memory
):
    check((64, rows, width), dtype, layout, 0.1)


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("beta", [0.01, 0.1, 0.5])
@pytest.mark.parametrize("width", [64, 65])
def test_ti_beta_and_single_projection(dtype, beta, width, ensure_clean_memory):
    check((1, 3, width), dtype, "C", beta)
