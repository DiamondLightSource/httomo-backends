"""Exercise HTTomo's registered LPRec estimator against GPU allocation peaks."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.recon.algorithm import LPRec3d_tomobar
from .memory import MaxMemoryHook


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize(
    "shape, options",
    [
        pytest.param((256, 8, 256), {}, id="defaults"),
        pytest.param((257, 7, 255), {}, id="odd-dimensions"),
        pytest.param(
            (256, 8, 256),
            dict(center_size=0, recon_size=128, recon_mask_radius=None),
            id="cropped-without-centre-or-mask",
        ),
        pytest.param(
            (256, 8, 256),
            dict(
                detector_pad=16,
                min_mem_usage_filter=False,
                min_mem_usage_ifft2=False,
                filter_vol_chunk_count=2,
                filter_proj_chunk_count=3,
                chunk_count=2,
            ),
            id="padded-custom-chunks",
        ),
        pytest.param(
            (257, 7, 255),
            dict(
                power_of_2_oversampling=False,
                oversampling_level=3,
                power_of_2_cropping=True,
                legacy_scaling=False,
            ),
            id="custom-oversampling-and-scaling",
        ),
    ],
)
def test_lprec_registered_estimator_covers_peak(
    shape, dtype, options, ensure_clean_memory
):
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "LPRec3d_tomobar")
    assert query.get_memory_gpu_params().method == "iterative"
    data = cp.ones(shape, dtype=dtype)
    kwargs = dict(angles=np.linspace(0, np.pi, shape[0], endpoint=False), **options)

    # Compile kernels before measuring, then discard FFT plans so their work
    # areas are included in the measured reconstruction rather than cached.
    warm = LPRec3d_tomobar(data, **kwargs)
    del warm
    cp.fft.config.get_plan_cache().clear()
    cp.get_default_memory_pool().free_all_blocks()

    hook = MaxMemoryHook()
    with hook:
        result = LPRec3d_tomobar(cp.copy(data), **kwargs)
        cp.cuda.Device().synchronize()

    estimated = query.calculate_memory_bytes_for_slices(
        shape, np.dtype(dtype), **kwargs
    )
    assert result.flags.c_contiguous
    assert estimated >= hook.max_mem
    # Allow conservative layout/mask reservations, but catch gross overestimates.
    assert estimated <= hook.max_mem * 1.3
