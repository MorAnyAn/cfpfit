import numpy as np
import pytest

from cfpfit import fit, hessian_distance
from cfpfit.symmetry import adapted_basis
from cfpfit.stevens import stevens_operators

from conftest import make_data


def test_stevens_action_is_orthogonal_and_order_three():
    _, d, w = stevens_operators(3.5)
    dw = w[:, None] * d / w
    np.testing.assert_allclose(dw.T @ dw, np.eye(27), atol=1e-12)
    np.testing.assert_allclose(np.linalg.matrix_power(dw, 3), np.eye(27), atol=1e-12)


def test_projector_is_idempotent_and_covariant(toy):
    sym, truth, rng = toy
    g, h = truth.gradient, truth.hessian()
    g2, h2 = sym.project(g, h)
    np.testing.assert_allclose(g2, g, atol=1e-12)
    np.testing.assert_allclose(h2, h, atol=1e-12)
    # H[Rv, Rw] = D H[v, w]
    r, d = sym.rotation, sym.action
    v, w = rng.normal(size=(2, len(r)))
    lhs = np.einsum("a,cab,b->c", r @ v, h, r @ w)
    rhs = d @ np.einsum("a,cab,b->c", v, h, w)
    np.testing.assert_allclose(lhs, rhs, atol=1e-10)


def test_feature_counts_for_toy_molecule(toy):
    sym, _, _ = toy
    n = len(sym.rotation)
    i, j = np.triu_indices(n)
    _, nf, pf = adapted_basis(sym.quadratic_action(i, j))
    total = n + len(i)
    assert nf + 2 * pf == total
    # C3 acts with trace 0 on displacements and quadratic features: invariants = total/3
    assert nf == total // 3 and pf == total // 3


@pytest.mark.parametrize("method,penalty", [("ridge", 1e-12)])
def test_constrained_fit_recovers_noiseless_surface(toy, method, penalty):
    sym, truth, rng = toy
    n = len(sym.rotation)
    total = n + n * (n + 1) // 2
    data = make_data(truth, rng, rows=total // 3 + 40)   # just above the constrained count
    s = fit(data, sym, method=method, penalty=penalty, constrain=True)
    np.testing.assert_allclose(s.predict(data.displacement), data.cfp, atol=1e-7)
    assert hessian_distance(s, truth, sym.weights) < 1e-6


def test_free_fit_needs_more_rows_than_constrained(toy):
    sym, truth, rng = toy
    n = len(sym.rotation)
    total = n + n * (n + 1) // 2
    rows = total // 3 + 40
    data = make_data(truth, rng, rows=rows)
    free = fit(data, sym, penalty=1e-12, constrain=False)
    con = fit(data, sym, penalty=1e-12, constrain=True)
    assert hessian_distance(con, truth, sym.weights) < 1e-6
    assert hessian_distance(free, truth, sym.weights) > 1.0


def test_free_fit_recovers_with_enough_rows_and_projection_keeps_it(toy):
    sym, truth, rng = toy
    n = len(sym.rotation)
    total = n + n * (n + 1) // 2
    data = make_data(truth, rng, rows=3 * total)
    free = fit(data, sym, penalty=1e-12, constrain=False)
    assert hessian_distance(free, truth, sym.weights) < 1e-5
    assert hessian_distance(free.project(sym), truth, sym.weights) < 1e-5


def test_constrained_predictions_are_covariant(toy):
    sym, truth, rng = toy
    data = make_data(truth, rng, rows=120, noise=1e-3)
    s = fit(data, sym, penalty=1e-6, constrain=True)
    u = rng.uniform(-.05, .05, size=(5, len(sym.rotation)))
    lhs = s.predict(u @ sym.rotation.T) - s.intercept
    rhs = (s.predict(u) - s.intercept) @ sym.action.T
    np.testing.assert_allclose(lhs, rhs, atol=1e-9)


def test_lasso_constrained_runs_and_is_close(toy):
    sym, truth, rng = toy
    data = make_data(truth, rng, rows=150)
    s = fit(data, sym, method="lasso", penalty=1e-6, constrain=True, lasso_tol=1e-9, lasso_max_iter=50000)
    assert hessian_distance(s, truth, sym.weights) < 5.0


def test_other_groups_not_implemented(toy):
    sym, _, rng = toy
    sym.order = 2
    with pytest.raises(NotImplementedError):
        fit(make_data(toy[1], rng, 10), sym)
    sym.order = 3


def test_fit_is_stable_to_roundoff_in_the_symmetry_matrix(toy):
    """The adapted basis must not depend on arbitrary eigenvector choices."""
    import copy
    sym, truth, rng = toy
    data = make_data(truth, rng, rows=60, noise=1e-3)   # fewer rows than features: basis-sensitive
    a = fit(data, sym, penalty=1e-4, constrain=True)
    sym2 = copy.deepcopy(sym)
    sym2.rotation = sym.rotation + 1e-16 * np.random.default_rng(1).normal(size=sym.rotation.shape)
    b = fit(data, sym2, penalty=1e-4, constrain=True)
    np.testing.assert_allclose(a.hessian_tri, b.hessian_tri, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("constrain", [True, False])
@pytest.mark.parametrize("rows", [400, 120])   # more rows than features, and fewer (dual solve in memory)
def test_chunked_ridge_matches_in_memory(toy, constrain, rows):
    sym, truth, rng = toy
    data = make_data(truth, rng, rows, noise=1e-3)
    a = fit(data, sym, penalty=1e-4, constrain=constrain)
    b = fit(data, sym, penalty=1e-4, constrain=constrain, chunk_rows=37)  # chunk does not divide rows
    np.testing.assert_allclose(b.intercept, a.intercept, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(b.gradient, a.gradient, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(b.hessian_tri, a.hessian_tri, rtol=1e-6, atol=1e-8)


def test_chunked_fit_rejects_lasso(toy):
    sym, truth, rng = toy
    with pytest.raises(NotImplementedError):
        fit(make_data(truth, rng, 50), sym, method="lasso", chunk_rows=16)
