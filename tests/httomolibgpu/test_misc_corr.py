"""Memory and sizing checks for httomolibgpu.misc.corr."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.packages.backends.httomolibgpu.supporting_funcs.misc.corr import (
    _calc_padding_median_filter,
    _calc_padding_remove_outlier,
)
from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.misc.corr import median_filter, remove_outlier
from .memory import MaxMemoryHook


@pytest.mark.parametrize("dtype", ["uint16"])
@pytest.mark.parametrize("slices", [10, 20])
@pytest.mark.cupy
def test_remove_outlier_memoryhook(ensure_clean_memory, dtype, slices):
    hook = MaxMemoryHook()
    data = cp.random.random_sample((slices, 2560, 2560), dtype=np.float32)
    if dtype == "uint16":
        data = data.astype(np.uint16)
    with hook:
        remove_outlier(cp.copy(data))

    query = MethodsDatabaseQuery("httomolibgpu.misc.corr", "remove_outlier")
    per_slice, fixed = query.calculate_memory_bytes(data.shape[1:], data.dtype)
    # Reserve packing even for this contiguous input. CUDA local memory is
    # included separately and cannot be validated by the CuPy allocation hook.
    assert slices * per_slice + fixed >= hook.max_mem


def test_remove_outlier_padding_calculator_fetches_default_param_value():
    try:
        _calc_padding_remove_outlier(**{})
    except KeyError as e:
        pytest.fail(f"Failed to get default value for {e} parameter")


def test_median_filter_padding_calculator_fetches_default_param_value():
    try:
        _calc_padding_median_filter(**{})
    except KeyError as e:
        pytest.fail(f"Failed to get default value for {e} parameter")


@pytest.mark.cupy
@pytest.mark.parametrize("method", [median_filter, remove_outlier])
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("layout", ["C", "F", "transpose", "reversed"])
@pytest.mark.parametrize("kernel_size", [3, 5, 7, 9, 11, 13])
def test_filter_estimate_covers_array_allocations(
    method, dtype, layout, kernel_size, ensure_clean_memory
):
    host = np.ones((1, 8, 16), dtype=dtype)
    warm = method(cp.asarray(host), kernel_size=kernel_size)
    del warm
    cp.get_default_memory_pool().free_all_blocks()
    hook = MaxMemoryHook()
    with hook:
        argument = cp.array(host, order="F" if layout == "F" else "C")
        if layout == "transpose":
            argument = argument.swapaxes(1, 2)
        elif layout == "reversed":
            argument = argument[..., ::-1]
        result = method(argument, kernel_size=kernel_size)
        cp.cuda.Device().synchronize()
    query = MethodsDatabaseQuery("httomolibgpu.misc.corr", method.__name__)
    per_slice, fixed = query.calculate_memory_bytes(
        argument.shape[1:], argument.dtype, kernel_size=kernel_size
    )
    assert argument.shape[0] * per_slice + fixed >= hook.max_mem
    assert result.shape == argument.shape
    assert result.dtype == argument.dtype
    assert result.flags.c_contiguous


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", ["float32", "uint16"])
@pytest.mark.parametrize("kernel_size", [7, 13])
def test_local_workspace_covers_fresh_driver_reservation(
    dtype, kernel_size, ensure_clean_memory
):
    import json
    from pathlib import Path
    import subprocess
    import sys

    # A previous large kernel can leave local backing in this context and hide
    # future growth. Each probe therefore runs in its own CUDA context/process.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.httomolibgpu._median_driver_probe",
            dtype,
            str(kernel_size),
            str(cp.cuda.runtime.getDevice()),
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.splitlines()[-1])
    if report["local_bytes"] == 0:
        pytest.skip("This compiler/GPU keeps the selected kernel out of local memory")
    assert report["fixed"] > 3 * 511
    assert report["estimate"] >= report["driver_drop"]
