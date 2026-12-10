"""Ridge and LASSO quadratic fits in a C3-adapted polynomial dictionary.

Conventions (kept identical to the original ml-cfp-mace study so archived
results can be replayed): invariant features are centred on the training
sample and divided by their RMS; the two members of a rotating pair share one
scale; targets are Stevens-weighted CFPs divided by a single training scale;
ridge uses a mean-loss penalty (n * lambda added to the normal equations);
LASSO uses the scikit-learn objective with alpha = penalty.
"""
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, solve

from .surface import Dataset, Surface
from .symmetry import Symmetry, adapted_basis


def _ridge(x, y, factor, penalty):
    primal = len(x) >= x.shape[1]
    gram = x.conj().T @ x if primal else x @ x.conj().T
    rhs = x.conj().T @ y if primal else y
    gram = gram + factor * penalty * np.eye(len(gram))
    sol = solve(gram, rhs, assume_a="pos")
    return sol if primal else x.conj().T @ sol


def _lasso(x, y, penalty, tol, max_iter, workers):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import Lasso
    x = np.asfortranarray(x)

    def one(c):
        m = Lasso(alpha=penalty, fit_intercept=False, max_iter=max_iter, tol=tol, copy_X=False)
        return m.fit(x, y[:, c])

    with ThreadPoolExecutor(max_workers=workers) as pool, warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fits = list(pool.map(one, range(y.shape[1])))
    capped = sum(f.n_iter_ >= f.max_iter for f in fits)
    return np.column_stack([f.coef_ for f in fits]), capped


def fit(data, symmetry, method="ridge", penalty=1e-6, constrain=True,
        lasso_tol=3e-4, lasso_max_iter=1500, workers=1, chunk_rows=None):
    """Fit ``data`` and return a :class:`Surface`.

    ``constrain=True`` fits only symmetry-allowed coefficients (C3-constrained).
    ``constrain=False`` fits all coefficients; call ``Surface.project`` for the
    post-fit group average. ``Surface.fit_info`` is not stored; LASSO solver
    iteration-cap counts are returned as ``surface.capped`` when applicable.

    ``chunk_rows`` (ridge only) accumulates the normal equations over chunks of that many
    rows instead of holding the n x 17,577 feature matrix, so memory is set by the
    (features x features) Gram matrix and not by the number of rows. The result agrees with
    the in-memory fit to rounding error (see tests); LASSO needs the full matrix.
    """
    if not isinstance(data, Dataset) or not isinstance(symmetry, Symmetry):
        raise TypeError("data must be a Dataset and symmetry a Symmetry")
    symmetry._require_c3()
    if method not in ("ridge", "lasso"):
        raise ValueError("method must be 'ridge' or 'lasso'")
    u = data.displacement
    rows, n = u.shape
    if n != len(symmetry.rotation):
        raise ValueError("displacement width does not match the symmetry")
    w = symmetry.weights
    i, j = np.triu_indices(n)
    qscale = np.where(i == j, 1., np.sqrt(2))
    basis, nf, pf = adapted_basis(symmetry.quadratic_action(i, j))
    wa = symmetry.weighted_action
    out_basis, ny, py = adapted_basis(sparse.csr_matrix(np.where(abs(wa) > 1e-13, wa, 0)))
    q = out_basis.toarray()

    def raw(v):
        return np.column_stack((v, v[:, i] * v[:, j] * qscale)) @ basis

    t = (data.cfp * w) @ q
    b = t.mean(axis=0)
    ts = np.sqrt(np.mean((t - b) ** 2))
    capped = 0
    if chunk_rows is not None:
        if method != "ridge":
            raise NotImplementedError("chunked fitting is implemented for ridge only")
        timings = {}
        coef, intercept, offset, scale = _fit_chunked(u, t, b, ts, raw, nf, pf, ny, py,
                                                      rows, penalty, constrain, int(chunk_rows), timings)
        surface = _surface(coef, intercept, offset, scale, basis, q, w, ts, n, qscale, nf, 0)
        surface.timings = timings   # seconds: statistics pass, normal-equation pass, solve
        return surface

    z = np.empty((rows, basis.shape[1]))
    for s in range(0, rows, 128):
        z[s:s + 128] = raw(u[s:s + 128])
    offset = z[:, :nf].mean(axis=0)
    z[:, :nf] -= offset
    var = np.einsum("ij,ij->j", z, z) / rows
    var[nf:nf + pf] = var[nf + pf:] = (var[nf:nf + pf] + var[nf + pf:]) / 2
    scale = np.sqrt(var)
    scale[scale < 1e-15] = 1
    z /= scale

    if constrain:
        pb = np.r_[b[:ny], np.zeros(2 * py)] / ts
        y = t / ts - pb
        a, c = z[:, nf:nf + pf], z[:, nf + pf:]
        uu, vv = y[:, ny:ny + py], y[:, ny + py:]
        inv_y = y[:, :ny]
        if method == "ridge":
            inv = _ridge(z[:, :nf], inv_y, rows, penalty)
            pair = _ridge(a + 1j * c, uu + 1j * vv, 2 * rows, penalty)
            cr, ci = pair.real, pair.imag
        else:
            inv, k1 = _lasso(z[:, :nf], inv_y, penalty, lasso_tol, lasso_max_iter, workers)
            design = np.empty((2 * rows, 2 * pf), order="F")
            design[:rows, :pf], design[:rows, pf:] = a, -c
            design[rows:, :pf], design[rows:, pf:] = c, a
            pair, k2 = _lasso(design, np.vstack((uu, vv)), penalty, lasso_tol, lasso_max_iter, workers)
            cr, ci = np.split(pair, 2)
            capped = k1 + k2
        coef = np.zeros((z.shape[1], 27))
        coef[:nf, :ny] = inv
        coef[nf:nf + pf, ny:ny + py] = coef[nf + pf:, ny + py:] = cr
        coef[nf:nf + pf, ny + py:] = ci
        coef[nf + pf:, ny:ny + py] = -ci
        intercept = pb
    else:
        mean = z.mean(axis=0)
        x = z - mean
        y = (t - b) / ts
        if method == "ridge":
            coef = _ridge(x, y, rows, penalty)
        else:
            coef, capped = _lasso(x, y, penalty, lasso_tol, lasso_max_iter, workers)
        intercept = b / ts - mean @ coef
    return _surface(coef, intercept, offset, scale, basis, q, w, ts, n, qscale, nf, capped)


def _surface(coef, intercept, offset, scale, basis, q, w, ts, n, qscale, nf, capped):
    """Map adapted, standardised coefficients back to the physical gradient and Hessian."""
    full_offset = np.r_[offset, np.zeros(len(scale) - nf)]
    intercept = intercept - (full_offset / scale) @ coef
    physical = np.asarray(basis @ (coef / scale[:, None])) @ q.T * ts / w
    surface = Surface(intercept=(intercept * ts) @ q.T / w, gradient=physical[:n].T.copy(),
                      hessian_tri=(physical[n:] * (2 / qscale)[:, None]).T.copy())
    surface.capped = capped
    return surface


def _fit_chunked(u, t, b, ts, raw, nf, pf, ny, py, rows, penalty, constrain, chunk, timings=None):
    """Ridge in the adapted basis with normal equations accumulated over row chunks."""
    timings = {} if timings is None else timings
    clock = time.perf_counter()
    ncol = nf + 2 * pf
    s1 = np.zeros(ncol)
    s2 = np.zeros(ncol)
    for a in range(0, rows, chunk):
        z = raw(u[a:a + chunk])
        s1 += z.sum(0)
        s2 += (z * z).sum(0)
    offset = s1[:nf] / rows
    var = s2 / rows
    var[:nf] -= offset ** 2
    var[nf:nf + pf] = var[nf + pf:] = (var[nf:nf + pf] + var[nf + pf:]) / 2
    scale = np.sqrt(var)
    scale[scale < 1e-15] = 1
    off = np.r_[offset, np.zeros(2 * pf)]

    def std(v):
        return (raw(v) - off) / scale

    timings["statistics"] = time.perf_counter() - clock
    clock = time.perf_counter()

    if constrain:
        pb = np.r_[b[:ny], np.zeros(2 * py)] / ts
        y = t / ts - pb
        gram_i = np.zeros((nf, nf)); rhs_i = np.zeros((nf, ny))
        gaa = np.zeros((pf, pf)); gcc = np.zeros((pf, pf)); gac = np.zeros((pf, pf))
        rhs_p = np.zeros((pf, py), complex)
        for a in range(0, rows, chunk):
            z = std(u[a:a + chunk]); yy = y[a:a + chunk]
            zi, za, zc = z[:, :nf], z[:, nf:nf + pf], z[:, nf + pf:]
            gram_i += zi.T @ zi; rhs_i += zi.T @ yy[:, :ny]
            gaa += za.T @ za; gcc += zc.T @ zc; gac += za.T @ zc
            uu, vv = yy[:, ny:ny + py], yy[:, ny + py:]
            rhs_p += (za.T @ uu + zc.T @ vv) + 1j * (za.T @ vv - zc.T @ uu)
        timings["normal_equations"] = time.perf_counter() - clock
        clock = time.perf_counter()
        gram_i[np.diag_indices(nf)] += rows * penalty
        inv = solve(gram_i, rhs_i, assume_a="pos", overwrite_a=True)
        gram_p = (gaa + gcc) + 1j * (gac - gac.T)
        gram_p[np.diag_indices(pf)] += 2 * rows * penalty
        pair = solve(gram_p, rhs_p, assume_a="pos", overwrite_a=True)
        coef = np.zeros((ncol, 27))
        coef[:nf, :ny] = inv
        coef[nf:nf + pf, ny:ny + py] = coef[nf + pf:, ny + py:] = pair.real
        coef[nf:nf + pf, ny + py:] = pair.imag
        coef[nf + pf:, ny:ny + py] = -pair.imag
        timings["solve"] = time.perf_counter() - clock
        return coef, pb, offset, scale
    yf = (t - b) / ts
    gram = np.zeros((ncol, ncol)); rhs = np.zeros((ncol, 27)); sz = np.zeros(ncol)
    for a in range(0, rows, chunk):
        z = std(u[a:a + chunk])
        gram += z.T @ z; rhs += z.T @ yf[a:a + chunk]; sz += z.sum(0)
    timings["normal_equations"] = time.perf_counter() - clock
    clock = time.perf_counter()
    mean = sz / rows
    gram -= rows * np.outer(mean, mean)
    gram[np.diag_indices(ncol)] += rows * penalty
    factor = cho_factor(gram, overwrite_a=True, check_finite=False)
    coef = cho_solve(factor, rhs, check_finite=False)
    timings["solve"] = time.perf_counter() - clock
    return coef, b / ts - mean @ coef, offset, scale
