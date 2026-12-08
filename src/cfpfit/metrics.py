"""Raw error arrays first, summaries second."""
import numpy as np


def errors(surface, reference, weights):
    """Stevens-weighted Hessian error array (27, T), upper-triangular pairs, one entry per pair."""
    return (surface.hessian_tri - reference.hessian_tri) * weights[:, None]


def hessian_distance(surface, reference, weights):
    """Percent unique-pair operator distance to the reference Hessian."""
    ref = reference.hessian_tri * weights[:, None]
    return 100 * np.linalg.norm(errors(surface, reference, weights)) / np.linalg.norm(ref)
