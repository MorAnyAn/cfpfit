"""Ridge and LASSO quadratic fits in a C_n-adapted polynomial dictionary.

Conventions (kept identical to the original ml-cfp-mace study so archived
results can be replayed): invariant features are centred on the training
sample and divided by their RMS; the two members of a rotating pair share one
scale, and features that change sign under the generator (even n) are scaled
without centring; targets are Stevens-weighted CFPs divided by a single training scale;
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
from .symmetry import Symmetry, adapted_basis, layout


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

    ``constrain=True`` fits only symmetry-allowed coefficients (C_n-constrained): the CFPs
    of each irrep of the group are fitted with the features of the same irrep, with real
    coefficients for the one-dimensional irreps and one complex coefficient per pair.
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
    if method not in ("ridge", "lasso"):
        raise ValueError("method must be 'ridge' or 'lasso'")
    u = data.displacement
    rows, n = u.shape
    if n != len(symmetry.rotation):
        raise ValueError("displacement width does not match the symmetry")
    w = symmetry.weights
    i, j = np.triu_indices(n)
    qscale = np.where(i == j, 1., np.sqrt(2))
    order = symmetry.order
    basis, counts = adapted_basis(symmetry.quadratic_action(i, j), order)
    wa = symmetry.weighted_action
    out_basis, out_counts = adapted_basis(sparse.csr_matrix(np.where(abs(wa) > 1e-13, wa, 0)), order)
    q = out_basis.toarray()
    fb, ob = layout(counts, order), layout(out_counts, order)   # feature and CFP columns per irrep
    nf, ny = counts[0], out_counts[0]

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
        coef, intercept, offset, scale = _fit_chunked(u, t, b, ts, raw, fb, ob, basis.shape[1],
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
    _share_pair_scale(var, fb)
    scale = np.sqrt(var)
    scale[scale < 1e-15] = 1
    z /= scale

    if constrain:
        pb = np.r_[b[:ny], np.zeros(27 - ny)] / ts
        y = t / ts - pb
        coef = np.zeros((z.shape[1], 27))
        for (fa, fc), (oa, oc) in zip(fb, ob):
            if fa.start == fa.stop or oa.start == oa.stop:
                continue                       # no features or no CFPs of this irrep
            if fc is None:                     # one-dimensional irrep: real coefficients
                if method == "ridge":
                    coef[fa, oa] = _ridge(z[:, fa], y[:, oa], rows, penalty)
                else:
                    coef[fa, oa], k = _lasso(z[:, fa], y[:, oa], penalty, lasso_tol, lasso_max_iter, workers)
                    capped += k
                continue
            a, c = z[:, fa], z[:, fc]          # pair irrep: one complex coefficient per pair
            uu, vv = y[:, oa], y[:, oc]
            if method == "ridge":
                pair = _ridge(a + 1j * c, uu + 1j * vv, 2 * rows, penalty)
                cr, ci = pair.real, pair.imag
            else:
                pf = a.shape[1]
                design = np.empty((2 * rows, 2 * pf), order="F")
                design[:rows, :pf], design[:rows, pf:] = a, -c
                design[rows:, :pf], design[rows:, pf:] = c, a
                pair, k = _lasso(design, np.vstack((uu, vv)), penalty, lasso_tol, lasso_max_iter, workers)
                cr, ci = np.split(pair, 2)
                capped += k
            _store_pair(coef, fa, fc, oa, oc, cr, ci)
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


def _share_pair_scale(var, fb):
    """Give the two members of every rotating pair the mean of their variances (in place)."""
    for fa, fc in fb:
        if fc is not None:
            var[fa] = var[fc] = (var[fa] + var[fc]) / 2


def _store_pair(coef, fa, fc, oa, oc, cr, ci):
    """Write the complex coefficient cr + i ci of (a + i c) -> (u + i v) as real blocks."""
    coef[fa, oa] = coef[fc, oc] = cr
    coef[fa, oc] = ci
    coef[fc, oa] = -ci


def coefficient_counts(symmetry):
    """Independent real coefficients ``(constrained, unconstrained)`` of the 27 quadratic surfaces.

    Both counts include the intercepts: one per invariant CFP in the constrained fit and
    one per CFP in the unconstrained fit.
    """
    n = len(symmetry.rotation)
    i, j = np.triu_indices(n)
    order = symmetry.order
    _, counts = adapted_basis(symmetry.quadratic_action(i, j), order)
    wa = symmetry.weighted_action
    _, out_counts = adapted_basis(sparse.csr_matrix(np.where(abs(wa) > 1e-13, wa, 0)), order)
    constrained = out_counts[0]
    for (fa, fc), (oa, _) in zip(layout(counts, order), layout(out_counts, order)):
        constrained += (1 if fc is None else 2) * (fa.stop - fa.start) * (oa.stop - oa.start)
    return constrained, 27 * (n + len(i) + 1)


def _surface(coef, intercept, offset, scale, basis, q, w, ts, n, qscale, nf, capped):
    """Map adapted, standardised coefficients back to the physical gradient and Hessian."""
    full_offset = np.r_[offset, np.zeros(len(scale) - nf)]
    intercept = intercept - (full_offset / scale) @ coef
    physical = np.asarray(basis @ (coef / scale[:, None])) @ q.T * ts / w
    surface = Surface(intercept=(intercept * ts) @ q.T / w, gradient=physical[:n].T.copy(),
                      hessian_tri=(physical[n:] * (2 / qscale)[:, None]).T.copy())
    surface.capped = capped
    return surface


def _fit_chunked(u, t, b, ts, raw, fb, ob, ncol, rows, penalty, constrain, chunk, timings=None):
    """Ridge in the adapted basis with normal equations accumulated over row chunks."""
    timings = {} if timings is None else timings
    clock = time.perf_counter()
    nf, ny = fb[0][0].stop, ob[0][0].stop
    s1 = np.zeros(ncol)
    s2 = np.zeros(ncol)
    for a in range(0, rows, chunk):
        z = raw(u[a:a + chunk])
        s1 += z.sum(0)
        s2 += (z * z).sum(0)
    offset = s1[:nf] / rows
    var = s2 / rows
    var[:nf] -= offset ** 2
    _share_pair_scale(var, fb)
    scale = np.sqrt(var)
    scale[scale < 1e-15] = 1
    off = np.r_[offset, np.zeros(ncol - nf)]

    def std(v):
        return (raw(v) - off) / scale

    timings["statistics"] = time.perf_counter() - clock
    clock = time.perf_counter()

    if constrain:
        pb = np.r_[b[:ny], np.zeros(27 - ny)] / ts
        y = t / ts - pb
        size = lambda x: x.stop - x.start
        active = [(fa, fc, oa, oc) for (fa, fc), (oa, oc) in zip(fb, ob) if size(fa) and size(oa)]
        acc = []                               # per irrep: Gram matrices and right-hand side
        for fa, fc, oa, oc in active:
            k, p = size(fa), size(oa)
            if fc is None:
                acc.append([np.zeros((k, k)), np.zeros((k, p))])
            else:
                acc.append([np.zeros((k, k)), np.zeros((k, k)), np.zeros((k, k)), np.zeros((k, p), complex)])
        for a in range(0, rows, chunk):
            z = std(u[a:a + chunk]); yy = y[a:a + chunk]
            for (fa, fc, oa, oc), m in zip(active, acc):
                if fc is None:
                    zi = z[:, fa]
                    m[0] += zi.T @ zi; m[1] += zi.T @ yy[:, oa]
                else:
                    za, zc, uu, vv = z[:, fa], z[:, fc], yy[:, oa], yy[:, oc]
                    m[0] += za.T @ za; m[1] += zc.T @ zc; m[2] += za.T @ zc
                    m[3] += (za.T @ uu + zc.T @ vv) + 1j * (za.T @ vv - zc.T @ uu)
        timings["normal_equations"] = time.perf_counter() - clock
        clock = time.perf_counter()
        coef = np.zeros((ncol, 27))
        for (fa, fc, oa, oc), m in zip(active, acc):
            if fc is None:
                m[0][np.diag_indices(len(m[0]))] += rows * penalty
                coef[fa, oa] = solve(m[0], m[1], assume_a="pos", overwrite_a=True)
            else:
                gram_p = (m[0] + m[1]) + 1j * (m[2] - m[2].T)
                gram_p[np.diag_indices(len(gram_p))] += 2 * rows * penalty
                pair = solve(gram_p, m[3], assume_a="pos", overwrite_a=True)
                _store_pair(coef, fa, fc, oa, oc, pair.real, pair.imag)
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
