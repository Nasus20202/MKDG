import numpy as np
import pytest

from edgebench.methods import METHODS, register_teed
from edgebench.teed import WEIGHTS_PATH


@pytest.mark.skipif(not WEIGHTS_PATH.exists(), reason="TEED weights not downloaded")
def test_teed_output_shape_and_range():
    register_teed()
    image = np.random.default_rng(0).random((64, 64, 3)).astype(np.float32)
    out = METHODS["teed"](image)
    assert out.shape == (64, 64)
    assert out.min() >= 0 and out.max() <= 1
