# cfpfit

Symmetry-constrained quadratic fits of crystal-field parameters (CFPs) over displaced geometries.

Given a set of molecular geometries (Cartesian displacements from an equilibrium structure) and the
CFPs $`B_k^q`$ ($`k=2,4,6`$; $`q=-k,\dots,k`$; real Stevens operators, fixed frame) computed at each of them,
`cfpfit` fits a second-order surface

```math
B(u) = b + \phi(u)\,C, \qquad
\phi(u) = \bigl(\,u_i \;;\; \kappa_{ij}\,u_i u_j \ (i \le j)\,\bigr), \qquad
\kappa_{ii} = 1, \quad \kappa_{i \lt j} = \sqrt{2}
```

and returns the CFP **gradient** and **Hessian** (the second Cartesian derivative of each CFP).
Ridge and LASSO are available, either unconstrained, with a post-fit group average, or
**constrained** to the covariant surfaces of the molecular point group.

Status: early development (0.0.1). The cyclic groups $`C_n`$ about $`z`$ are implemented, behind an interface
that other groups can be added to. $`C_3`$ is tested on synthetic and on ab initio data; the other orders
($`n = 2, 4, 5, 6`$) are tested on synthetic molecules only. There is no command-line interface yet.

## What the constraint does

For a symmetry operation with displacement action $`R`$ and CFP action $`D`$, a covariant surface satisfies

```math
B(Ru) = D\,B(u).
```

`cfpfit` builds a basis of the feature space adapted to the operation and fits only the coefficients that a
covariant surface may have. The features and the CFPs are sorted by the irreducible representations of
$`C_n`$: invariant ones, ones that change sign (even $`n`$), and pairs that the operation rotates by
$`2\pi m/n`$. CFPs of one representation are fitted with the features of the same representation, with real
coefficients for the first two kinds and one complex number per pair of pairs. This leaves about $`1/n`$ of
the coefficients; `cfpfit.fit.coefficient_counts(sym)` returns both counts. For $`C_3`$ and 62 atoms this is
158,202 parameters instead of 474,606. The theory, the block
structure and the fitting workflow are written out in the development note of the accompanying study
(`constrained-fit-theory.pdf`, to be added here).

## Install

    pip install -e .          # numpy, scipy, scikit-learn
    pip install -e .[test] && pytest

## Minimal example

    import numpy as np
    from cfpfit import Dataset, Symmetry, fit, hessian_distance

    # permutation[a] = atom that atom a moves to under a rotation by +360/n degrees about z
    sym = Symmetry.cn(3, permutation, j=3.5)     # Symmetry.c3(permutation) is the same

    data = Dataset(displacement, cfp)        # (n, 3N) in angstrom; (n, 27) in cm^-1
    surf = fit(data, sym, method="ridge", penalty=1e-6, constrain=True)

    surf.gradient                            # (27, 3N)  cm^-1 / angstrom
    surf.hessian()                           # (27, 3N, 3N)  cm^-1 / angstrom^2
    surf.predict(new_displacement)           # (m, 27)
    free = fit(data, sym, constrain=False).project(sym)   # unconstrained fit, then group average

    # distance between two fitted surfaces, Stevens-weighted, one term per distinct Cartesian pair
    hessian_distance(surf, free, sym.weights)

For large numbers of rows pass `chunk_rows=N` (ridge only): the normal equations are accumulated over
chunks, so memory is set by the features-by-features Gram matrix instead of the whole feature matrix.

## Conventions

- Displacements in angstrom from the symmetrised equilibrium geometry; Hessian reported by
  `Surface.hessian_bohr()` in $`\mathrm{cm^{-1}\,bohr^{-2}}`$.
- CFP order: $`k = 2, 4, 6`$ with $`q`$ ascending; real Stevens (extended Stevens) operators in a fixed frame.
- Ridge uses the mean-loss penalty ($`n\lambda`$ is added to the normal equations); LASSO uses the
  scikit-learn objective with `alpha = penalty`. Features are standardised on the training sample,
  with the two members of a rotating pair sharing one scale; targets are Stevens-weighted.
- The invariant and pair bases are built deterministically (Gram-Schmidt on projector columns), so
  penalised fits are reproducible.
- Covariance is a statement about the declared group only. A constrained fit cannot represent any part of
  the labels that violates the symmetry; scores against raw labels in the channels where the labels do
  violate it (for $`C_3`$ and a CFP vector at equilibrium: $`q = \pm 3, \pm 6`$) therefore have an error floor equal to
  that violation.

## Tests

`pytest` runs synthetic recovery of a covariant quadratic surface, the symmetry and orthogonality checks of
the adapted bases, the feature counts, chunked-versus-in-memory agreement, and a parser test on an excerpt of
a SINGLE_ANISO output. Replay of the archived regression results on the real data set is not yet included.

## Licence

MIT, see `LICENSE`.
