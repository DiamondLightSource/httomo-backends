"""Registered sorting-stripe memory bounds across slab depths and filters."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.prep.stripe import remove_stripe_based_sorting
from .memory import MaxMemoryHook


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("rows", [1, 3, 17])
@pytest.mark.parametrize("layout", ["C", "F", "reversed"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"size": None},
        {"size": 1},
        {"size": 4},
        {"size": 5, "dim": 2},
        {"size": 21, "dim": 2},
    ],
)
def test_registered_sorting_memory_covers_peak(
    dtype, rows, layout, options, ensure_clean_memory
):
    shape = (129, rows, 127)
    host = np.random.default_rng(42).integers(1, 4096, size=shape).astype(dtype)
    warm = remove_stripe_based_sorting(cp.asarray(host), **options)
    del warm
    cp.get_default_memory_pool().free_all_blocks()
    hook = MaxMemoryHook()
    with hook:
        argument = cp.array(host, order="F" if layout == "F" else "C")
        if layout == "reversed":
            argument = argument[..., ::-1]
        result = remove_stripe_based_sorting(argument, **options)
        cp.cuda.Device().synchronize()
    q = MethodsDatabaseQuery("httomolibgpu.prep.stripe", "remove_stripe_based_sorting")
    per, fixed = q.calculate_memory_bytes(
        (shape[0], shape[2]), np.dtype(dtype), **options
    )
    assert rows * per + fixed >= hook.max_mem
    assert result is argument
    assert result.shape == shape
    assert result.dtype == dtype


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", ["float32", "uint16"])
@pytest.mark.parametrize("size,dim", [(11, 1), (21, 2)])
def test_workspace_covers_fresh_driver_reservation(
    dtype, size, dim, ensure_clean_memory
):
    import json
    from pathlib import Path
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.httomolibgpu._sorting_driver_probe",
            dtype,
            str(size),
            str(dim),
            str(cp.cuda.runtime.getDevice()),
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.splitlines()[-1])
    # Retained driver usage is a lower bound on launch-time peak, separate from
    # the CuPy allocation-hook checks. Use fresh contexts to avoid hidden reuse.
    assert report["estimate"] >= report["driver_drop"]


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("shape", [(901, 1, 1280), (1801, 3, 2160)])
def test_sort_backend_workspace_on_tomography_sized_sinograms(
    dtype, shape, ensure_clean_memory
):
    host = np.random.default_rng(42).integers(1, 4096, size=shape).astype(dtype)
    warm = remove_stripe_based_sorting(cp.asarray(host))
    del warm
    cp.get_default_memory_pool().free_all_blocks()
    hook = MaxMemoryHook()
    with hook:
        argument = cp.asarray(host)
        output = remove_stripe_based_sorting(argument)
        cp.cuda.Device().synchronize()
    q = MethodsDatabaseQuery("httomolibgpu.prep.stripe", "remove_stripe_based_sorting")
    per, fixed = q.calculate_memory_bytes((shape[0], shape[2]), np.dtype(dtype))
    assert shape[1] * per + fixed >= hook.max_mem
    assert output is argument
