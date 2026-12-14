import sys
from pathlib import Path
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch.set_num_threads(1)


@pytest.fixture
def raw_particles():
    def make(count, shift=0.):
        pt = np.linspace(10., 40., count)
        phi = np.linspace(-.2, .2, count) + shift
        eta = np.linspace(-.1, .1, count)
        p4 = np.column_stack((pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), pt * np.cosh(eta) + .1))
        a = np.zeros((count, 14))
        a[:, :4] = p4
        a[:, 4] = 1
        a[:, 5] = 1
        a[:, 10:14] = [.01, .02, .003, .004]
        return a
    return make
