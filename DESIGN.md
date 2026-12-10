# cfpfit — design draft (2026-12-08)

Purpose: fit symmetry-constrained quadratic surfaces to calculated crystal-field
parameters (CFPs) over displaced geometries, and return their analytic
gradients and Hessians. Working name; license and name still to be decided.

Scope: regression core only. No neural networks, plotting, scheduler tools or
study-specific audits. Source material is in ml-cfp-mace (see "Port map").

## Layout

    cfpfit/
      pyproject.toml
      src/cfpfit/
        stevens.py     real Stevens operators O_k^q, norms, Gram weights (from rank.operators)
        symmetry.py    point-group action: Cartesian R (rotation + atom permutation),
                       CFP action D, projector P, adapted bases (from pilot.adapted/quadratic_action)
        features.py    centred linear+quadratic features, standardization that commutes with the group
        fit.py         ridge / LASSO, free / constrained / post-projected; returns Surface
        surface.py     Surface: intercept, gradient, Hessian (dense or upper-triangular), predict()
        io.py          read SINGLE_ANISO CFP tables + geometries -> Dataset; save/load Surface (npz)
        metrics.py     raw error arrays first, summaries second (see below)
        cli.py         `cfpfit fit`, `cfpfit score`, `cfpfit project`
      tests/
      examples/        small synthetic C3 molecule; optional 1,000-row real slice
      docs/

## Public API (draft)

    ds   = cfpfit.read_dataset(geometries, cfps, reference=..., group="C3", axis=(0,0,1))
    surf = cfpfit.fit(ds, method="ridge", penalty=1e-6, constrain=True)   # or "lasso", constrain=False
    surf.hessian[k, q]      # (3N, 3N) per CFP;  surf.gradient, surf.intercept
    surf = surf.project()   # post-fit group average
    err  = cfpfit.errors(surf, ref)          # per-channel, per-Cartesian-pair arrays (weighted)
    cfpfit.summaries.pooled_distance(err)    # current unique-pair distance
    cfpfit.summaries.channel_r2(err)         # per-channel parity R^2
    # new summaries (e.g. physically anchored) are added in summaries.py only

CLI: `cfpfit fit --geometries g.xyz --cfps cfp.h5 --group C3 --method ridge --penalty 1e-6 -o fit.npz`;
`cfpfit score fit.npz --reference ref.npz`.

## Conventions the package must state and check

Units: displacement in angstrom in files, Hessian reported in cm^-1 bohr^-2 (BOHR = 0.529177210903).
CFP order: k = 2,4,6, q ascending, real Stevens, fixed frame (QUAX identity). Hessian norm:
unique upper-triangular Cartesian pairs, Stevens-weighted. Invariance only for the
declared group; every input is checked for atom-order permutation consistency.

## Tests

1. Synthetic: random C3-covariant quadratic surface on a small molecule, noiseless. Constrained
   fit recovers it to 1e-10 with n just above the constrained parameter count; free fit needs more.
2. Symmetry: projector idempotent; P(H) satisfies H[Rv,Rw] = D H[v,w] to 1e-14; R^3 = I.
3. Counts: invariant features 5,859 and rotating pairs 5,859 for the 62-atom Yb geometry (full 17,577).
4. Archived regression (slice of real pool, needs data): replay selected fits from
   `analysis/openmolcas-j-fixed-reference-scores.csv` (156 rows) within 1e-9 percentage points;
   raw-reference projection change 0.8899 % (J).
5. Penalty conventions: ridge mean-loss lambda, LASSO alpha scaling reproduce the archived
   `selected.csv` choices.

## Port map (source -> target)

rank.operators/project -> stevens.py, symmetry.py; pilot.quadratic_action/adapted -> symmetry.py;
pilot.ridge_path/lasso_path/constrained_path -> fit.py; rescore_j_reference + parity metrics -> metrics.py.
Remove sys.path imports and absolute paths; every path becomes an argument.

## Open decisions

Package name and licence; supported groups beyond C3 (start with C3 only, general-group API);
whether to bundle the Yb[trensal] pool (deposit separately, Zenodo, with checksums);
physically anchored summary metric (see manuscript discussion).

## Status (2026-12-08)

Ported: `stevens`, `symmetry` (C3 only, generic `Symmetry` container), `surface`, `fit`
(ridge/LASSO, free or constrained, `Surface.project`), `metrics` (unique-pair distance).
10 synthetic tests pass (recovery above/below the parameter count, covariance, projector
idempotence, round-off stability). Not yet ported: SINGLE_ANISO reader, CLI, archived-number tests.

Finding from the real-data replay (J pool, seed 11, 768 geometries, ridge 1e-6): the standardized
fit depends on the choice of adapted basis, because per-column scaling is not invariant to
rotations inside degenerate eigenspaces. The original code took arbitrary `eigh` vectors, so
archived results depend on BLAS round-off. cfpfit uses a deterministic Gram-Schmidt basis.
Against the archive: test RMSE within 1.5e-4 relative (constrained 23.0136 vs 23.0170,
free 24.3690 vs 24.3710), and a pure basis-choice Hessian difference of 0.15% of the reference norm
(768 geometries, where fit errors are tens to thousands of percent). Archived-number tests must
therefore use tolerances of about 1e-3 relative, not 1e-9; the 1e-9 target in "Tests" above is withdrawn.

### Chunked ridge (2026-12-08)

`fit(..., chunk_rows=N)` accumulates the normal equations over chunks of N rows (ridge only), so memory is set by the
features x features Gram matrix (about 2.5 GB for the free fit, 0.3 GB per block for the constrained fit) instead of
the n x 17,577 feature matrix. Tests compare it with the in-memory fit for the free and constrained models, with more
and with fewer rows than features, and with a chunk size that does not divide the number of rows (agreement to about
1e-7 relative). On the real pool (3,000 rows) an earlier standalone version of the same algorithm agreed with
`fit` to 5e-9 (constrained) and 1.5e-7 (free) on predictions. Spot-check on the 62-atom pool (compute host, `chunk_rows=2048`, penalty 1e-6, 1,000 held-out rows): predictions of
`cfpfit.fit` agree with the standalone sweep of the error-floor study to 3e-12 (constrained) and 1e-8 (free) at 6,000
and 12,000 rows. A chunk of 2,048 rows was several times faster than 256 (the rank update of the Gram matrix is
memory-bound), so a larger `chunk_rows` is the better default for large feature counts.

### Cyclic groups C_n (2026-12-10)

`Symmetry.cn(order, permutation)` builds the generator of C_n about z; `Symmetry.c3` calls it. `adapted_basis(action, order)`
sorts the columns by irrep m = 0 .. n // 2, using the projectors (1/n) sum_s cos(2 pi m s / n) A^s (times 2 for a pair) and,
for a pair, the complex structure (2/n) sum_s sin(2 pi m s / n) A^s that fixes the sense of rotation. It returns
`(basis, counts)` in place of `(basis, n_invariant, n_pairs)`. The constrained fit loops over the irreps: real ridge/LASSO
for m = 0 and m = n / 2, one complex coefficient per pair otherwise. Features of m = n / 2 are scaled without centring,
like the pairs; only the invariant CFPs have an intercept. `coefficient_counts(symmetry)` returns the constrained and
unconstrained numbers of coefficients.

Checks: the toy C3 fits (ridge constrained and free, in memory and chunked, LASSO constrained; 60, 120 and 400 rows) agree
with the C3-only code to 1e-10 relative. `tests/test_cn.py` covers n = 2 .. 6 on a molecule with one atom on the axis and
two rings of n atoms: group order of both actions, irrep counts against the character formula, coefficient ratio near 1/n,
noiseless recovery below the unconstrained count, covariance of noisy constrained fits (ridge and LASSO), insensitivity to
a forbidden addition on a group-closed sample, and chunked against in-memory ridge. Reversing the sense of rotation of the
pairs, or the sign of the imaginary part of the pair coefficient, makes these tests fail. Not done: a fit to ab initio data
of a molecule with n other than 3; axes other than z; groups with more than one generator.
