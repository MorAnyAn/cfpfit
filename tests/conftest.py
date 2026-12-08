import numpy as np
import pytest

from cfpfit import Dataset, Surface, Symmetry


@pytest.fixture(scope="session")
def toy():
    """Six-atom C3 molecule: two triangles related by atom permutation; 18 coordinates."""
    permutation = [1, 2, 0, 4, 5, 3]
    sym = Symmetry.c3(permutation, j=3.5)
    n = len(sym.rotation)
    rng = np.random.default_rng(0)
    g = rng.normal(size=(27, n))
    h = rng.normal(size=(27, n, n))
    h = (h + h.transpose(0, 2, 1)) / 2
    g, h = sym.project(g, h)
    i, j = np.triu_indices(n)
    b = rng.normal(size=27)
    b = sum(np.linalg.matrix_power(sym.action, k) @ b for k in range(3)) / 3  # covariant intercept
    truth = Surface(b, g, h[:, i, j])
    return sym, truth, rng


def make_data(truth, rng, rows, scale=0.05, noise=0.0):
    n = truth.gradient.shape[1]
    u = rng.uniform(-scale, scale, size=(rows, n))
    y = truth.predict(u)
    return Dataset(u, y + noise * rng.normal(size=y.shape))
