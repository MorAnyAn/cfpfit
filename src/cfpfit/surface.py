"""Data container and fitted quadratic surface."""
from dataclasses import dataclass

import numpy as np

BOHR = 0.529177210903  # angstrom per bohr


@dataclass
class Dataset:
    """Displacements (n, 3N) in angstrom from the symmetrized centre, CFPs (n, 27) in cm^-1."""
    displacement: np.ndarray
    cfp: np.ndarray

    def __post_init__(self):
        self.displacement = np.asarray(self.displacement, float)
        self.cfp = np.asarray(self.cfp, float)
        if self.displacement.ndim != 2 or self.cfp.shape != (len(self.displacement), 27):
            raise ValueError("expected displacement (n, 3N) and cfp (n, 27)")


@dataclass
class Surface:
    """B(u) = b + g u + 1/2 u^T H u for each of the 27 CFPs (angstrom, cm^-1)."""
    intercept: np.ndarray    # (27,)
    gradient: np.ndarray     # (27, 3N)  cm^-1 / angstrom
    hessian_tri: np.ndarray  # (27, T) upper-triangular entries i <= j, cm^-1 / angstrom^2

    @property
    def n(self):
        return self.gradient.shape[1]

    @property
    def pairs(self):
        return np.triu_indices(self.n)

    def hessian(self):
        """Dense symmetric Hessians (27, 3N, 3N)."""
        i, j = self.pairs
        h = np.zeros((27, self.n, self.n))
        h[:, i, j] = self.hessian_tri
        h[:, j, i] = self.hessian_tri
        return h

    def hessian_bohr(self):
        """Upper-triangular Hessians in cm^-1 bohr^-2."""
        return self.hessian_tri * BOHR ** 2

    def predict(self, displacement):
        u = np.atleast_2d(displacement)
        i, j = self.pairs
        weight = np.where(i == j, .5, 1.)
        quad = (u[:, i] * u[:, j]) @ (self.hessian_tri * weight).T
        return self.intercept + u @ self.gradient.T + quad

    def project(self, symmetry):
        """Post-fit group average of the gradient and Hessian (intercept unchanged)."""
        g, h = symmetry.project(self.gradient, self.hessian())
        i, j = self.pairs
        return Surface(self.intercept.copy(), g, h[:, i, j])

    def save(self, path):
        np.savez_compressed(path, intercept=self.intercept, gradient=self.gradient,
                            hessian_tri=self.hessian_tri)

    @classmethod
    def load(cls, path):
        with np.load(path) as a:
            return cls(a["intercept"], a["gradient"], a["hessian_tri"])
