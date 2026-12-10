"""Cyclic groups C_n, n = 2 .. 6, on a synthetic molecule: one atom on the axis and two rings of n atoms."""
import numpy as np
import pytest

from cfpfit import Surface, Symmetry, fit, hessian_distance
from cfpfit.fit import coefficient_counts
from cfpfit.symmetry import adapted_basis, irreps

from conftest import make_data

ORDERS = [2, 3, 4, 5, 6]


def molecule(order, seed=0):
    """Symmetry and a random covariant quadratic surface for 1 + 2 n atoms (3 + 6 n coordinates)."""
    ring = np.roll(np.arange(order), -1)                 # atom a -> a + 1 within a ring
    permutation = np.r_[0, 1 + ring, 1 + order + ring]
    sym = Symmetry.cn(order, permutation, j=3.5)
    n = len(sym.rotation)
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(27, n))
    h = rng.normal(size=(27, n, n))
    g, h = sym.project(g, (h + h.transpose(0, 2, 1)) / 2)
    b = rng.normal(size=27)
    b = sum(np.linalg.matrix_power(sym.action, k) @ b for k in range(order)) / order
    i, j = np.triu_indices(n)
    return sym, Surface(b, g, h[:, i, j]), rng


@pytest.mark.parametrize("order", ORDERS)
def test_actions_have_the_group_order(order):
    sym, _, _ = molecule(order)
    for matrix in (sym.rotation, sym.weighted_action):
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(len(matrix)), atol=1e-12)
        np.testing.assert_allclose(np.linalg.matrix_power(matrix, order), np.eye(len(matrix)), atol=1e-12)
        if order > 2:   # for a lower power to be the identity the group would be smaller
            assert abs(np.linalg.matrix_power(matrix, order - 1) - np.eye(len(matrix))).max() > .1


def test_c3_constructor_is_cn_with_order_three():
    a, b = Symmetry.c3([1, 2, 0, 4, 5, 3]), Symmetry.cn(3, [1, 2, 0, 4, 5, 3])
    np.testing.assert_array_equal(a.rotation, b.rotation)
    np.testing.assert_array_equal(a.action, b.action)
    assert a.order == b.order == 3


def test_permutation_must_match_the_order():
    with pytest.raises(ValueError):
        Symmetry.cn(4, [1, 2, 0, 4, 5, 3])     # three-cycles under a fourfold axis
    with pytest.raises(ValueError):
        Symmetry.cn(1, [0, 1, 2])


@pytest.mark.parametrize("order", ORDERS)
def test_adapted_basis_counts_follow_the_characters(order):
    """Multiplicity of irrep m = (1/n) sum_s chi(g^s) exp(-2 pi i m s / n), from the traces of the action."""
    sym, _, _ = molecule(order)
    n = len(sym.rotation)
    i, j = np.triu_indices(n)
    action = sym.quadratic_action(i, j)
    _, counts = adapted_basis(action, order)
    dense = action.toarray()
    traces = [np.trace(np.linalg.matrix_power(dense, s)) for s in range(order)]
    for (m, pair), count in zip(irreps(order), counts):
        expected = sum(t * np.cos(2 * np.pi * m * s / order) for s, t in enumerate(traces)) / order
        assert count == round(expected) and abs(expected - round(expected)) < 1e-9
    assert sum(c * (2 if pair else 1) for (_, pair), c in zip(irreps(order), counts)) == n + len(i)


@pytest.mark.parametrize("order", ORDERS)
def test_constrained_fit_has_about_one_nth_of_the_coefficients(order):
    sym, _, _ = molecule(order)
    constrained, free = coefficient_counts(sym)
    assert abs(constrained / free - 1 / order) < 0.02


@pytest.mark.parametrize("order", ORDERS)
def test_constrained_fit_recovers_noiseless_surface_below_the_free_count(order):
    sym, truth, rng = molecule(order)
    n = len(sym.rotation)
    total = n + n * (n + 1) // 2
    rows = total // order + 60                      # above the constrained count per CFP, below the free count
    assert rows < total
    data = make_data(truth, rng, rows=rows)
    con = fit(data, sym, penalty=1e-12, constrain=True)
    np.testing.assert_allclose(con.predict(data.displacement), data.cfp, atol=1e-7)
    assert hessian_distance(con, truth, sym.weights) < 1e-6
    np.testing.assert_allclose(con.gradient, truth.gradient, atol=1e-6)
    free = fit(data, sym, penalty=1e-12, constrain=False)
    assert hessian_distance(free, truth, sym.weights) > 1.0


@pytest.mark.parametrize("order", ORDERS)
def test_free_fit_recovers_with_enough_rows(order):
    sym, truth, rng = molecule(order)
    n = len(sym.rotation)
    data = make_data(truth, rng, rows=3 * (n + n * (n + 1) // 2))
    free = fit(data, sym, penalty=1e-12, constrain=False)
    assert hessian_distance(free, truth, sym.weights) < 1e-5
    assert hessian_distance(free.project(sym), truth, sym.weights) < 1e-5


@pytest.mark.parametrize("method", ["ridge", "lasso"])
@pytest.mark.parametrize("order", ORDERS)
def test_constrained_fit_to_noisy_data_is_covariant(order, method):
    """B(R u) - b = D (B(u) - b), D b = b, and the fit equals its own group average."""
    sym, truth, rng = molecule(order)
    data = make_data(truth, rng, rows=150, noise=1e-2)
    s = fit(data, sym, method=method, penalty=1e-5, constrain=True, lasso_tol=1e-8, lasso_max_iter=20000)
    u = rng.uniform(-.05, .05, size=(5, len(sym.rotation)))
    np.testing.assert_allclose(s.predict(u @ sym.rotation.T), s.predict(u) @ sym.action.T, atol=1e-9)
    np.testing.assert_allclose(sym.action @ s.intercept, s.intercept, atol=1e-10)
    p = s.project(sym)
    np.testing.assert_allclose(p.gradient, s.gradient, atol=1e-9)
    np.testing.assert_allclose(p.hessian_tri, s.hessian_tri, atol=1e-8)


@pytest.mark.parametrize("order", ORDERS)
def test_constrained_fit_ignores_a_forbidden_part_of_the_data(order):
    """A symmetry-forbidden addition to noiseless data on a group-closed sample leaves the fit unchanged."""
    sym, truth, rng = molecule(order)
    n = len(sym.rotation)
    base = rng.uniform(-.05, .05, size=(40 + (n + n * (n + 1) // 2) // order, n))
    u = np.vstack([base @ np.linalg.matrix_power(sym.rotation, s).T for s in range(order)])
    g = rng.normal(size=(27, n))
    forbidden = g - sym.project(g, np.zeros((27, n, n)))[0]
    assert np.linalg.norm(forbidden) > 1
    from cfpfit import Dataset
    clean = fit(Dataset(u, truth.predict(u)), sym, penalty=1e-12, constrain=True)
    dirty = fit(Dataset(u, truth.predict(u) + u @ forbidden.T), sym, penalty=1e-12, constrain=True)
    np.testing.assert_allclose(dirty.gradient, clean.gradient, atol=1e-6)
    np.testing.assert_allclose(dirty.hessian_tri, clean.hessian_tri, atol=1e-5)


@pytest.mark.parametrize("constrain", [True, False])
@pytest.mark.parametrize("order", [2, 4, 5])
def test_chunked_ridge_matches_in_memory(order, constrain):
    sym, truth, rng = molecule(order)
    data = make_data(truth, rng, 300, noise=1e-3)
    a = fit(data, sym, penalty=1e-4, constrain=constrain)
    b = fit(data, sym, penalty=1e-4, constrain=constrain, chunk_rows=37)
    np.testing.assert_allclose(b.intercept, a.intercept, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(b.gradient, a.gradient, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(b.hessian_tri, a.hessian_tri, rtol=1e-6, atol=1e-8)
