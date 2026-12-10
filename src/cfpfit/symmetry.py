"""Point-group action on Cartesian displacements and on the CFP vector.

Cyclic groups C_n about z are implemented. The class stores the displacement
action R, the CFP action D (physical and Stevens-weighted) and the group
order, so that other groups can be added behind the same interface.

The irreducible representations of C_n are labelled by m = 0 .. n // 2: the
generator multiplies a vector of irrep m by exp(+-2 pi i m / n). m = 0 is
invariant, m = n / 2 (even n) changes sign, and every other m is a pair of
real vectors that the generator rotates by 2 pi m / n.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .stevens import stevens_operators


@dataclass
class Symmetry:
    """Generator of a cyclic group acting on displacements (R) and CFPs (D).

    Covariance means B(R u) = D B(u) for the fixed-frame CFP vector B.
    """
    rotation: np.ndarray      # (3N, 3N) generator R on displacements
    action: np.ndarray        # (27, 27) generator D on CFPs
    weights: np.ndarray       # (27,) Stevens operator norms
    order: int = 3

    @classmethod
    def cn(cls, order, permutation, j=3.5):
        """C_n about z; ``permutation[a]`` is the atom that atom a maps to under +360/n deg."""
        order = int(order)
        if order < 2:
            raise ValueError("order must be at least 2")
        permutation = np.asarray(permutation)
        if sorted(permutation) != list(range(len(permutation))):
            raise ValueError("permutation must contain every atom once")
        cycle = np.arange(len(permutation))
        for _ in range(order):
            cycle = permutation[cycle]
        if not np.array_equal(cycle, np.arange(len(permutation))):
            raise ValueError(f"permutation applied {order} times must return every atom to itself")
        a = 2 * np.pi / order
        spatial = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        rotation = np.kron(np.eye(len(permutation))[permutation].T, spatial)
        np.testing.assert_allclose(np.linalg.matrix_power(rotation, order), np.eye(len(rotation)), atol=1e-13)
        _, action, weights = stevens_operators(j, order)
        return cls(rotation, action, weights, order)

    @classmethod
    def c3(cls, permutation, j=3.5):
        """C3 about z; ``permutation[a]`` is the atom that atom a maps to under +120 deg."""
        return cls.cn(3, permutation, j)

    @property
    def weighted_action(self):
        return self.weights[:, None] * self.action / self.weights

    def symmetrize(self, coordinates, origin_atom=0):
        """Group-average a structure (N, 3) or (3N,) about the axis through ``origin_atom``.

        Returns the flat symmetrized coordinates (3N,) in the input units.
        """
        x = np.asarray(coordinates, float).ravel()
        origin = np.tile(x[3 * origin_atom:3 * origin_atom + 3], len(x) // 3)
        d = x - origin
        mean = sum(np.linalg.matrix_power(self.rotation, s) @ d for s in range(self.order)) / self.order
        return origin + mean

    def project(self, gradient, hessian):
        """Group-average gradient (27, 3N) and Hessian (27, 3N, 3N) of the CFPs."""
        g = np.zeros_like(gradient)
        h = np.zeros_like(hessian)
        for s in range(self.order):
            r = np.linalg.matrix_power(self.rotation, s)
            d = np.linalg.matrix_power(self.action, -s)
            g += d @ gradient @ r / self.order
            h += np.einsum("ab,bij->aij", d, r.T @ hessian @ r, optimize=True) / self.order
        return g, h

    def quadratic_action(self, i, j):
        """Action on [u, u_i^2, sqrt(2) u_i u_j] in upper-triangular order (i <= j)."""
        rotation = self.rotation
        n = len(rotation)
        lookup = np.zeros((n, n), dtype=int)
        lookup[i, j] = lookup[j, i] = np.arange(len(i))
        nonzero = [np.flatnonzero(abs(row) > 1e-13) for row in rotation]
        factors = np.where(i == j, 1., np.sqrt(2))
        rows, cols, values = [], [], []
        for row, (a, b) in enumerate(zip(i, j)):
            for c in nonzero[a]:
                for d in nonzero[b]:
                    col = lookup[c, d]
                    rows.append(row)
                    cols.append(col)
                    values.append(rotation[a, c] * rotation[b, d] * factors[row] / factors[col])
        quad = sparse.coo_matrix((values, (rows, cols)), shape=(len(i), len(i))).tocsr()
        return sparse.block_diag((sparse.csr_matrix(rotation), quad), format="csr")


def irreps(order):
    """``[(m, is_pair), ...]`` for m = 0 .. order // 2; pairs are the two-dimensional real irreps."""
    return [(m, m != 0 and 2 * m != order) for m in range(order // 2 + 1)]


def _gram_schmidt(projector, generator=None):
    """Deterministic orthonormal basis of the range of ``projector``, taken from its columns.

    An eigendecomposition would return an arbitrary basis of this degenerate eigenspace, and
    the standardized fit depends on the basis through per-column scaling. With ``generator``
    (the complex structure of a pair irrep) each vector v is followed by its partner
    ``generator @ v`` and both lists are returned.
    """
    first, second = [], []
    remaining = projector.copy()
    for column in range(len(projector)):
        v = remaining[:, column]
        norm = np.linalg.norm(v)
        if norm > 1e-9:
            v = v / norm
            first.append(v)
            remaining -= np.outer(v, v)
            if generator is not None:
                w = generator @ v
                second.append(w)
                remaining -= np.outer(w, w)
    return first, second


def adapted_basis(action, order=3):
    """Orthonormal C_n-adapted columns of an orthogonal ``action`` with ``action**order == 1``.

    Columns are ordered by irrep m = 0 .. order // 2; a pair irrep contributes the first
    members of all its pairs, then the second members. Returns ``(basis, counts)`` where
    ``counts[m]`` is the number of vectors (pairs, for a pair irrep) of irrep m, and
    ``action @ basis == basis @ canonical``: identity for m = 0, minus identity for
    m = order / 2, and a rotation by 2 pi m / order in each pair.
    """
    kinds = irreps(order)
    count, labels = connected_components(action, directed=False)
    groups = [([], []) for _ in kinds]
    for component in np.split(np.argsort(labels, kind="stable"),
                              np.cumsum(np.bincount(labels, minlength=count))[:-1]):
        block = action[component][:, component].toarray()
        powers = [np.eye(len(block))]
        for _ in range(order - 1):
            powers.append(powers[-1] @ block)
        for (m, pair), (first, second) in zip(kinds, groups):
            phase = 2 * np.pi * m * np.arange(order) / order
            projector = sum(c * p for c, p in zip(np.cos(phase), powers)) * ((2 if pair else 1) / order)
            generator = sum(c * p for c, p in zip(np.sin(phase), powers)) * (2 / order) if pair else None
            v, w = _gram_schmidt(projector, generator)
            first.extend((component, x) for x in v)
            second.extend((component, x) for x in w)
    columns = [c for first, second in groups for c in first + second]
    counts = [len(first) for first, _ in groups]
    indices = np.concatenate([ix for ix, _ in columns])
    values = np.concatenate([v for _, v in columns])
    positions = np.r_[0, np.cumsum([len(v) for _, v in columns])]
    basis = sparse.csc_matrix((values, indices, positions), shape=action.shape)
    assert len(columns) == action.shape[0], "the action does not decompose into C_n irreps"
    assert sparse.linalg.norm(basis.T @ basis - sparse.eye(len(columns))) < 1e-9
    blocks = []
    for (m, pair), k in zip(kinds, counts):
        if k == 0:
            continue
        if pair:
            c, sn = np.cos(2 * np.pi * m / order), np.sin(2 * np.pi * m / order)
            blocks.append(sparse.bmat([[c * sparse.eye(k), -sn * sparse.eye(k)],
                                       [sn * sparse.eye(k), c * sparse.eye(k)]]))
        else:
            blocks.append((1 if m == 0 else -1) * sparse.eye(k))
    canonical = sparse.block_diag(blocks, format="csr")
    assert sparse.linalg.norm(action @ basis - basis @ canonical) < 1e-9
    return basis, counts


def layout(counts, order):
    """Column slices ``[(first, second_or_None), ...]`` per irrep for ``adapted_basis`` columns."""
    slices, start = [], 0
    for (m, pair), k in zip(irreps(order), counts):
        first = slice(start, start + k)
        start += k
        second = None
        if pair:
            second = slice(start, start + k)
            start += k
        slices.append((first, second))
    return slices
