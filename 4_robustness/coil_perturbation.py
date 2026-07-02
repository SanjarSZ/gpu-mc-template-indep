"""
Coil-perturbation builders shared by the tracing and validation scripts.

This module is deliberately FREE of any firm3d / firm3dpp / GPU imports — it uses
only simsopt, so it is safe to import on a login node (e.g. for validation).
Both 1_trace_perturbed_independent.py (production tracing) and
validate_perturbation.py (benchmark) call build_perturbed_coils() so that the
validation exercises exactly the same coil construction as the real runs.

Perturbation modes
------------------
  'baseline'     exact coils, no perturbation.

  'independent'  Task 1.  Stellarator symmetry replicates the UNPERTURBED
                 geometry into the full coil set; then EVERY coil in that full
                 set receives its own independent Gaussian sample.  No
                 displacement is shared across symmetric copies, so the
                 perturbed coil set is NOT stellarator-symmetric.

  'dependent'    "Forcing them to be the same on coils", reading (A): each of
                 the ncoils base curves gets ONE sample, applied BEFORE
                 coils_via_symmetries, so every symmetric copy of a base coil
                 carries the symmetry-transformed copy of that one displacement.
                 The perturbed set IS stellarator-symmetric.  This is the pure
                 "systematic" / symmetry-respecting perturbation.

  'original'     "Forcing them to be the same on coils", reading (B): the exact
                 two-layer scheme of the original 1_trace_perturbed.py — a
                 systematic layer (perturb base curves, then symmetrize) PLUS an
                 independent statistical layer applied per final coil.  Provided
                 so the new framework can be benchmarked bit-for-bit against the
                 original script at a matched seed.

The 'dependent' and 'original' modes are the two interpretations of the
benchmark target; 'independent' is the new physics being validated against them.
"""

import numpy as np
from numpy.random import PCG64DXSM, Generator

from simsopt.field import Coil, Current, coils_via_symmetries
from simsopt.geo import GaussianSampler, CurvePerturbed, PerturbationSample


VALID_MODES = ("baseline", "independent", "dependent", "original")


def default_field_stellsym(mode):
    """Whether the interpolated field may assume stellarator symmetry.

    Independent per-coil errors break the symmetry, so the exact treatment is
    stellsym=False (full-period grid).  The symmetric/dependent/original modes
    keep (at least approximately) stellarator symmetry, matching the original
    script's stellsym=True.
    """
    return False if mode == "independent" else True


def _make_currents(current, ncoils):
    return [Current(current) for _ in range(ncoils)]


def build_perturbed_coils(base_curves, current, nfp, sigma, length, seed, mode):
    """Build the full list of Coil objects for the requested perturbation mode.

    Parameters
    ----------
    base_curves : list of simsopt Curve
        The unique base coil shapes (length = ncoils).
    current : float
        Coil current [A], applied to every base coil.
    nfp : int
        Number of field periods.
    sigma, length : float
        GaussianSampler displacement std-dev [m] and correlation length [m].
    seed : int
        RNG seed (the perturbation_id).  Ignored for mode 'baseline'.
    mode : str
        One of VALID_MODES.

    Returns
    -------
    list of simsopt Coil
        The full coil set (ncoils * nfp * 2 coils for stellsym=True).
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")

    ncoils        = len(base_curves)
    base_currents = _make_currents(current, ncoils)

    if mode == "baseline":
        return coils_via_symmetries(base_curves, base_currents, nfp, stellsym=True)

    # One RNG and one sampler, reused for every draw (matches the original
    # script's construction so seeds map identically).
    rg      = Generator(PCG64DXSM(seed))
    sampler = GaussianSampler(base_curves[0].quadpoints, sigma, length, n_derivs=1)

    if mode == "independent":
        # Replicate UNPERTURBED geometry, then perturb each coil independently.
        coils_full = coils_via_symmetries(base_curves, base_currents, nfp, stellsym=True)
        return [
            Coil(CurvePerturbed(c.curve, PerturbationSample(sampler, randomgen=rg)),
                 c.current)
            for c in coils_full
        ]

    if mode == "dependent":
        # Perturb the base curves, THEN symmetrize: symmetric copies share the
        # (symmetry-transformed) displacement -> set stays stellarator-symmetric.
        base_pert = [
            CurvePerturbed(c, PerturbationSample(sampler, randomgen=rg))
            for c in base_curves
        ]
        return coils_via_symmetries(base_pert, base_currents, nfp, stellsym=True)

    # mode == "original": exact two-layer reproduction of 1_trace_perturbed.py.
    base_pert = [
        CurvePerturbed(c, PerturbationSample(sampler, randomgen=rg))
        for c in base_curves
    ]
    coils_sym = coils_via_symmetries(base_pert, base_currents, nfp, stellsym=True)
    return [
        Coil(CurvePerturbed(c.curve, PerturbationSample(sampler, randomgen=rg)),
             c.current)
        for c in coils_sym
    ]


def field_grid_ranges(surface, mode, n_r, n_phi, n_z, nfp):
    """Grid ranges and symmetry flags for building the InterpolatedField.

    Returns (rrange, phirange, zrange, nfp_field, stellsym_field), where each
    *range is the (min, max, n) tuple simsopt expects.

    The symmetry assumption is the whole point of the project:

      mode 'independent'  -> assume NO symmetry.  The full coil set is neither
            stellarator-symmetric nor nfp-periodic, so the field MUST be built
            over the full torus with no symmetry exploited:
              nfp_field      = 1            (no field-period periodicity)
              stellsym_field = False        (no stellarator reflection)
              phirange       = [0, 2*pi]    with n_phi*nfp points (full resolution)
              zrange         = [-z_max, z_max]  with 2*n_z-1 points (full height)
            Passing nfp=nfp here would force simsopt to evaluate only one period
            [0, 2*pi/nfp] and assume the rest repeat (it even warns about this) —
            which silently corrupts a symmetry-broken field.  Using zrange=(0,
            z_max) with stellsym=False would leave z<0 uncovered and extrapolate
            to garbage.  Both are avoided here.

      every other mode ('baseline', 'dependent', 'original') -> the set is (at
            least to the systematic layer) stellarator-symmetric, so the cheaper
            symmetric build is exact / valid, matching the original script:
              nfp_field      = nfp
              stellsym_field = True
              phirange       = [0, 2*pi/nfp]  with n_phi points (one field period)
              zrange         = [0, z_max]     with n_z points (upper half)

    Consequence: on a symmetric coil set the no-symmetry build reproduces the
    symmetric build (validate_consistency.py checks this); only the operation
    that differs is the symmetry assumption, not the underlying field.
    """
    g     = surface.gamma()
    rs    = np.linalg.norm(g[:, :, 0:2], axis=2)
    z_max = float(np.max(np.abs(g[:, :, 2])))
    rrange = (float(rs.min()), float(rs.max()), n_r)

    if mode in ("independent", "nosymmetry"):
        phirange = (0.0, 2.0 * np.pi, n_phi * nfp)
        zrange   = (-z_max, z_max, 2 * n_z - 1)
        return rrange, phirange, zrange, 1, False

    phirange = (0.0, 2.0 * np.pi / nfp, n_phi)
    zrange   = (0.0, z_max, n_z)
    return rrange, phirange, zrange, nfp, True


def build_coils_no_symmetry(full_curves, current, seed, sigma, length, force_symmetric=False, nfp=None, ncoils=None):
    """Build coils using NO symmetry operation at all.

    The curves are used exactly as given (e.g. the 20 coils stored in the
    makegrid file), and each is perturbed independently.  coils_via_symmetries
    is never called, so this makes zero symmetry assumption of any kind — it is
    the "everything false" construction.  It models whatever coil set the file
    actually contains (here, 20 coils = 5 base shapes x nfp field periods, with
    no stellarator reflection).

    Parameters
    ----------
    full_curves : list of simsopt Curve
        Every coil to use, exactly as loaded (not just the base shapes).
    current : float
        Coil current [A].
    seed : int
        RNG seed / perturbation_id.  seed == 0 -> unperturbed baseline.
    sigma, length : float
        Gaussian displacement std-dev [m] and correlation length [m].
    force_symmetric : bool
        If True, draw ONE sample per base shape and share it across that shape's
        rotational copies, so the perturbed set keeps the file's rotational
        symmetry.  This is the "when it happens to be symmetric" case used to
        confirm the no-symmetry construction reduces to the symmetric result.
        Requires nfp and ncoils (the file is ordered as ncoils base shapes
        repeated across nfp field periods).
    nfp, ncoils : int
        Needed only when force_symmetric=True.

    Returns
    -------
    list of simsopt Coil (one per input curve; no symmetry copies added).
    """
    n_total  = len(full_curves)
    currents = [Current(current) for _ in range(n_total)]

    # Unperturbed baseline: the coils exactly as they are in the file.
    if seed == 0:
        return [Coil(c, cur) for c, cur in zip(full_curves, currents)]

    rg      = Generator(PCG64DXSM(seed))
    sampler = GaussianSampler(full_curves[0].quadpoints, sigma, length, n_derivs=1)

    if not force_symmetric:
        # Fully independent: a fresh sample for every coil in the file.
        return [
            Coil(CurvePerturbed(c, PerturbationSample(sampler, randomgen=rg)), cur)
            for c, cur in zip(full_curves, currents)
        ]

    # Forced-symmetric: one sample per base shape, shared across its rotational
    # copies.  Assumes the file lists ncoils base shapes then their copies per
    # field period, i.e. coil i and coil i+ncoils, i+2*ncoils, ... are copies of
    # the same base shape.
    if nfp is None or ncoils is None:
        raise ValueError("force_symmetric=True requires nfp and ncoils")
    base_samples = [PerturbationSample(sampler, randomgen=rg) for _ in range(ncoils)]
    coils = []
    for j, (c, cur) in enumerate(zip(full_curves, currents)):
        sample = base_samples[j % ncoils]     # share the base shape's sample
        coils.append(Coil(CurvePerturbed(c, sample), cur))
    return coils
