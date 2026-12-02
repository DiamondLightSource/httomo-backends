"""Memory and sizing checks for httomolibgpu.misc.rescale."""

from typing import Literal

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.packages.backends.httomolibgpu.supporting_funcs.misc.rescale import (
    _calc_memory_bytes_rescale_to_int,
)
from httomolibgpu.misc.rescale import rescale_to_int
from .memory import MaxMemoryHook


@pytest.mark.cupy
@pytest.mark.parametrize("bits", [8, 16, 32])
@pytest.mark.parametrize("slices", [3, 5, 8])
@pytest.mark.parametrize("glob_stats", [False, True])
def test_rescale_to_int_memoryhook(
    data, ensure_clean_memory, slices: int, bits: Literal[8, 16, 32], glob_stats: bool
):
    data = cp.random.random_sample((1801, slices, 600), dtype=np.float32)
    kwargs: dict = {}
    kwargs["bits"] = bits
    if glob_stats:
        kwargs["glob_stats"] = (0.0, 10.0, 120.0, data.size)
    hook = MaxMemoryHook()
    with hook:
        rescale_to_int(cp.copy(data), **kwargs).get()

    per, fixed = _calc_memory_bytes_rescale_to_int(
        (data.shape[0], data.shape[2]), data.dtype, **kwargs
    )
    # Unknown statistics must reserve cleanup even when this sample is finite.
    assert slices * per + fixed >= hook.max_mem


def test_rescale_to_int_memory_estimator_fetches_default_param_value():
    try:
        _calc_memory_bytes_rescale_to_int((1, 1), np.float32(), **{})
    except KeyError as e:
        pytest.fail(f"Failed to get default value for {e} parameter")
