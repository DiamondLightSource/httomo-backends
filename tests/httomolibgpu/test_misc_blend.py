"""Memory and sizing checks for httomolibgpu.misc.blend."""

import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.misc.blend import seam_blend_stitched_data
from .memory import MaxMemoryHook


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [1, 3, 10])
@pytest.mark.parametrize("angles", [100, 500, 1000])
@pytest.mark.parametrize("detX", [221, 567, 1280])
def test_seam_blend_memoryhook(slices, angles, detX, ensure_clean_memory):
    data = cp.random.random_sample((angles, slices, detX), dtype=cp.float32)
    kwargs = {}
    kwargs["overlap"] = 20
    kwargs["seam_index"] = detX // 2

    hook = MaxMemoryHook()
    with hook:
        blended = seam_blend_stitched_data(cp.copy(data), **kwargs)
    assert blended.shape == (angles, slices, detX - kwargs["overlap"])

    query = MethodsDatabaseQuery("httomolibgpu.misc.blend", "seam_blend_stitched_data")
    per, fixed = query.calculate_memory_bytes(data.shape[1:], data.dtype, **kwargs)
    assert angles * per + fixed >= hook.max_mem
