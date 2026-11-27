import math

import torch
import pytest

from src.bandwidth import measure_bandwidth


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_bandwidth_is_positive_and_finite():
    gbps = measure_bandwidth(1 << 20, repeats=3)   # 1 MiB, veloce
    assert gbps > 0 and math.isfinite(gbps)