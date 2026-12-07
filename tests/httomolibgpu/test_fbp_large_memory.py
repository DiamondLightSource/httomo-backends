"""Opt-in large-volume checks use driver memory, including native ASTRA textures."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.full
@pytest.mark.cupy
@pytest.mark.parametrize(
    "views,width,padding", [(2501, 2560, 100), (2501, 2560, True), (1801, 2048, False)]
)
def test_fbp_near_eight_gib_budget(views, width, padding):
    pytest.importorskip("cupy")
    probe = Path(__file__).with_name("_fbp_driver_probe.py")
    result = subprocess.run(
        [sys.executable, str(probe), json.dumps([views, width, padding])],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    measured = json.loads(result.stdout.splitlines()[-1])
    if "skip" in measured:
        pytest.skip(measured["skip"])
    assert measured["budget"] <= 8 * 2**30
    assert measured["estimate"] <= measured["budget"] < measured["next_row_estimate"]
    # Include a small tolerance for concurrent display/driver activity. This is
    # total device memory, not merely allocations seen by CuPy's MemoryHook.
    assert measured["driver_peak"] <= measured["estimate"] + 64 * 2**20
    assert measured["output_shape"] == [width, measured["shape"][1], width]
    assert measured["finite"] and measured["nonzero"]
    if padding == 100:
        assert measured["stages"][0]["padded_width"] == 2760
    assert measured["stages"][0]["unused_pool_before_bp"] == 0
