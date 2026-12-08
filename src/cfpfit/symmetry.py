"""Point-group action on Cartesian displacements and on the CFP vector.

Only the cyclic group C3 about z is implemented. The class stores the
displacement action R, the CFP action D (physical and Stevens-weighted) and
the group order, so that other groups can be added behind the same interface.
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
    def c3(cls, permutation, j=3.5):
        """C3 about z; ``permutation[a]`` is the atom that atom a maps to under +120 deg."""
        permutation = np.asarray(permutation)
        if sorted(permutation) != list(range(len(permutation))):
            raise ValueError("permutation must contain every atom once")
        a = 2 * np.pi / 3
        spatial = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        rotation = np.kron(np.eye(len(permutation))[permutation].T, spatial)
        np.testing.assert_allclose(np.linalg.matrix_power(rotation, 3), np.eye(len(rotation)), atol=1e-14)
        _, action, weights = stevens_operators(j, 3)
        return cls(rotation, action, weights, 3)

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

    def _require_c3(self):
        if self.order != 3:
            raise NotImplementedError("only C3 is implemented")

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


def adapted_basis(action):
    """Orthonormal C3-adapted columns ordered invariant, first of each pair, second.

    Returns ``(basis, n_invariant, n_pairs)`` with
    ``action @ basis == basis @ canonical`` (rotation by 120 degrees in each pair).
    """
    count, labels = connected_components(action, directed=False)
    blocks = [[], [], []]
    for component in np.split(np.argsort(labels, kind="stable"),
                              np.cumsum(np.bincount(labels, minlength=count))[:-1]):
        block = action[component][:, component].toarray()
        invariant = (np.eye(len(block)) + block + block.T) / 3
        # Deterministic Gram-Schmidt over projector columns. An eigendecomposition would
        # return an arbitrary basis of this degenerate eigenspace, and the standardized
        # fit depends on the basis through per-column scaling.
        fixed = []
        remaining = invariant.copy()
        for column in range(len(block)):
            v = remaining[:, column]
            norm = np.linalg.norm(v)
            if norm > 1e-9:
                v = v / norm
                fixed.append(v)
                remaining -= np.outer(v, v)
        residual = np.eye(len(block)) - invariant
        first, second = [], []
        generator = (block - block.T) / np.sqrt(3)
        for column in range(len(block)):
            v = residual[:, column]
            norm = np.linalg.norm(v)
            if norm > 1e-9:
                v = v / norm
                w = generator @ v
                first.append(v)
                second.append(w)
                residual -= np.outer(v, v) + np.outer(w, w)
        for group, vecs in zip(blocks, [fixed, first, second]):
            group.extend((component, v) for v in vecs)
    columns = sum(blocks, [])
    indices = np.concatenate([ix for ix, _ in columns])
    values = np.concatenate([v for _, v in columns])
    positions = np.r_[0, np.cumsum([len(v) for _, v in columns])]
    basis = sparse.csc_matrix((values, indices, positions), shape=action.shape)
    fixed, paired = map(len, blocks[:2])
    assert fixed + 2 * paired == len(columns) == action.shape[0]
    assert sparse.linalg.norm(basis.T @ basis - sparse.eye(len(columns))) < 1e-9
    canonical = sparse.block_diag((sparse.eye(fixed), sparse.bmat(
        [[-.5 * sparse.eye(paired), -np.sqrt(3) / 2 * sparse.eye(paired)],
         [np.sqrt(3) / 2 * sparse.eye(paired), -.5 * sparse.eye(paired)]])), format="csr")
    assert sparse.linalg.norm(action @ basis - basis @ canonical) < 1e-9
    return basis, fixed, paired
