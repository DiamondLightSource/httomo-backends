"""Registered all-stripe memory checks across detection and normalization paths."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.prep import stripe as native
from .memory import MaxMemoryHook


def data_with_stripes(shape, artifact):
    host = 1 + np.random.default_rng(42).random(shape, dtype=np.float32)
    if artifact in ("dead", "mixed"):
        host[:, :, shape[2] // 3 - 1 : shape[2] // 3 + 2] = 0
    if artifact == "mixed":
        host[:, :, shape[2] // 2] *= 10
        host[::2, :, shape[2] // 4] *= 100
    return host


def check_peak(shape, layout, options, artifact):
    host = data_with_stripes(shape, artifact)
    warm = native.remove_all_stripe(cp.asarray(host), **options)
    del warm
    cp.get_default_memory_pool().free_all_blocks()
    hook = MaxMemoryHook()
    with hook:
        argument = cp.array(host, order="F" if layout == "F" else "C")
        if layout == "reversed":
            argument = argument[..., ::-1]
        result = native.remove_all_stripe(argument, **options)
        cp.cuda.Device().synchronize()
    q = MethodsDatabaseQuery("httomolibgpu.prep.stripe", "remove_all_stripe")
    per, fixed = q.calculate_memory_bytes(
        (shape[0], shape[2]), np.dtype(np.float32), **options
    )
    assert shape[1] * per + fixed >= hook.max_mem
    assert result is argument
    assert result.shape == shape
    assert result.dtype == cp.float32


@pytest.mark.cupy
@pytest.mark.parametrize("rows", [1, 3, 8])
@pytest.mark.parametrize("layout", ["C", "F", "reversed"])
@pytest.mark.parametrize("artifact", ["random", "dead", "mixed"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"normalize": True},
        {"dim": 2},
        {"la_size": 21, "sm_size": 7, "normalize": True},
        {"la_size": 1, "sm_size": 1},
        {"dim": 2, "normalize": True},
    ],
)
def test_pipeline_stages_fit_registered_estimate(
    rows, layout, artifact, options, ensure_clean_memory
):
    check_peak((65, rows, 64), layout, options, artifact)


@pytest.mark.cupy
def test_dead_column_case_exercises_float64_interpolation(mocker, ensure_clean_memory):
    search = mocker.spy(native.cp, "searchsorted")
    check_peak(
        (129, 3, 127), "C", dict(snr=2, la_size=21, sm_size=7, normalize=True), "dead"
    )
    assert search.call_count > 0


@pytest.mark.cupy
@pytest.mark.parametrize(
    "options", [{}, {"normalize": True}, {"dim": 2, "la_size": 21, "sm_size": 7}]
)
def test_larger_sinograms(options, ensure_clean_memory):
    check_peak((901, 3, 1280), "C", options, "mixed")


@pytest.mark.cupy
@pytest.mark.parametrize(
    "large,small,dim,normalize",
    [(61, 21, 1, False), (61, 21, 2, True), (21, 7, 2, False)],
)
def test_workspace_covers_fresh_driver_reservation(
    large, small, dim, normalize, ensure_clean_memory
):
    import json
    from pathlib import Path
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.httomolibgpu._all_stripe_driver_probe",
            str(large),
            str(small),
            str(dim),
            str(int(normalize)),
            str(cp.cuda.runtime.getDevice()),
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.splitlines()[-1])
    # Context-local reuse can hide growth in an already-warmed parent process.
    # This checks retained usage; CuPy hooks separately cover transient arrays.
    assert report["estimate"] >= report["driver_drop"]
