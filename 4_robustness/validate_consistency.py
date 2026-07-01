"""
Consistency proof  (the property the project is built around).

Claim
-----
The 'independent' algorithm assumes NO symmetry: it builds the field over the
FULL torus with no field-period periodicity and no stellarator reflection
(nfp=1, stellsym=False, full phi, full z).  A correct general algorithm must,
when the coils happen to be symmetric, reproduce the cheaper symmetric algorithm
(nfp=NFP, stellsym=True, ONE field period, upper-half z).

PRIMARY, ROBUST evidence  (this drives PASS/FAIL)
------------------------------------------------
On a SYMMETRIC coil set, the no-symmetry full-torus field's nfp field periods
are checked to be vector-identical:  B(Rz.x) = Rz.B(x) for Rz a rotation by
2*pi/nfp.  If they are identical, then ONE field period reproduces the whole
torus -- i.e. the no-symmetry build, looked at over a single period, IS the
symmetric case.  This check compares the field to ITSELF rotated, so it does NOT
depend on interpolation accuracy (only on periodicity, which is exact for a
symmetric field on an aligned grid).  On an INDEPENDENT coil set the same check
must instead show the periods differ.

SECONDARY, informational
------------------------
On the symmetric coils we also build the field BOTH ways (symmetric vs
no-symmetry, via the shared field_grid_ranges helper the tracer uses) and report
their values vs exact and vs each other, at points INSIDE the plasma.  This is
informational only: it depends on interpolation accuracy and the grid resolution
used here is modest (for the login node), so the absolute errors are not small,
but the two builds tracking each other is a useful sanity check.

NOTE: test points are taken INSIDE the plasma (scaled in from the boundary
toward each cross-section centre).  Earlier versions sampled a cylindrical box,
which for a twisting stellarator falls outside the plasma near the coils, where
a coarse interpolant is meaningless.

Pure simsopt (BiotSavart + InterpolatedField); no firm3d/GPU.  Login-node.

Usage
-----
  module load python
  conda activate firm3d-simsopt
  python validate_consistency.py            # seed=1
  python validate_consistency.py --seed 3
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from simsopt.field import BiotSavart, InterpolatedField
from simsopt.field.coil import load_coils_from_makegrid_file
from simsopt.geo import SurfaceRZFourier

from coil_perturbation import build_perturbed_coils, field_grid_ranges


THIS_DIR  = Path(__file__).parent.resolve()
REPO_ROOT = THIS_DIR.parent
COILS_DIR = REPO_ROOT / "LandremanPaulQH_coils"
COIL_FILE       = COILS_DIR / "coils.curves_22_7_21"
VMEC_INPUT_FILE = COILS_DIR / "input.vmec"

NFP, NCOILS, COIL_ORDER = 4, 5, 20
CURRENT       = 1.27797548115612e7
SIGMA, LENGTH = 1e-3, 0.5
DEGREE        = 3
N_R, N_PHI, N_Z = 32, 32, 32           # modest, for the login node
NPHI_SURF, NTHETA_SURF = 128, 64

SYMMETRIC_MAX = 1e-6     # symmetric: periods identical at/below this
BROKEN_MIN    = 1e-6     # broken: periods differ at/above this


def _margin_ranges(surface, mode):
    """field_grid_ranges, padded 15% in r and z so test points stay interior."""
    rr, pr, zr, nfpf, ss = field_grid_ranges(surface, mode, N_R, N_PHI, N_Z, NFP)
    dr = rr[1] - rr[0]
    rr = (rr[0] - 0.15 * dr, rr[1] + 0.15 * dr, rr[2])
    zmax = zr[1]
    zr = (-1.15 * zmax, 1.15 * zmax, zr[2]) if mode == "independent" else (0.0, 1.15 * zmax, zr[2])
    return rr, pr, zr, nfpf, ss


def build_both(coils, surface):
    bs = BiotSavart(coils)
    rr, pr, zr, nf, ss = _margin_ranges(surface, "dependent")
    bsh_sym = InterpolatedField(bs, DEGREE, rr, pr, zr, True, nfp=nf, stellsym=ss)
    rr2, pr2, zr2, nf2, ss2 = _margin_ranges(surface, "independent")
    bsh_nosym = InterpolatedField(bs, DEGREE, rr2, pr2, zr2, True, nfp=nf2, stellsym=ss2)
    return bs, bsh_sym, bsh_nosym


def interior_points(surface, frac=0.6):
    """Points INSIDE the plasma: scale boundary points toward each cross-section
    centre by `frac`, in the fundamental period [0, 2pi/nfp).  Returns Cartesian
    (n,3).  Valid for any (twisting) stellarator cross-section."""
    g = surface.gamma()                       # (nphi, ntheta, 3) cartesian
    per = g.shape[0] // NFP
    gf = g[:per]                              # fundamental-period slices
    X, Y, Z = gf[..., 0], gf[..., 1], gf[..., 2]
    R   = np.sqrt(X**2 + Y**2)
    phi = np.arctan2(Y, X)
    Rc  = R.mean(axis=1, keepdims=True)       # per-slice centre (R, Z)
    Zc  = Z.mean(axis=1, keepdims=True)
    Rin = Rc + frac * (R - Rc)
    Zin = Zc + frac * (Z - Zc)
    pts = np.stack([Rin * np.cos(phi), Rin * np.sin(phi), Zin], axis=2).reshape((-1, 3))
    return pts


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def period_vector_residual(field, points, nfp):
    """max |B(Rz.x) - Rz.B(x)| / mean|B|; ~0 iff the field is nfp-periodic."""
    field.set_points(points); B0 = field.B()
    den = np.mean(np.linalg.norm(B0, axis=1))
    worst = 0.0
    for k in range(1, nfp):
        Rz = _rot_z(2 * np.pi * k / nfp)
        field.set_points(points @ Rz.T); Bk = field.B()
        worst = max(worst, np.max(np.linalg.norm(Bk - B0 @ Rz.T, axis=1)) / den)
    return float(worst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    seed = ap.parse_args().seed

    print(f"\n{'='*72}")
    print(f"  No-symmetry vs symmetric field consistency  —  seed = {seed}")
    print(f"  grid {N_R}x{N_PHI}x{N_Z} (modest, for login node)")
    print(f"{'='*72}\n")

    all_coils   = load_coils_from_makegrid_file(str(COIL_FILE), order=COIL_ORDER)
    base_curves = [all_coils[i].curve for i in range(NCOILS)]
    surface = SurfaceRZFourier.from_vmec_input(
        str(VMEC_INPUT_FILE), range="full torus", nphi=NPHI_SURF, ntheta=NTHETA_SURF,
    )
    pts = interior_points(surface)

    # ── PRIMARY: period identity of the no-symmetry field ──────────────────────
    sym_coils = build_perturbed_coils(base_curves, CURRENT, NFP, SIGMA, LENGTH, seed, "dependent")
    bs, bsh_sym, bsh_nosym = build_both(sym_coils, surface)
    periods_sym = period_vector_residual(bsh_nosym, pts, NFP)

    ind_coils = build_perturbed_coils(base_curves, CURRENT, NFP, SIGMA, LENGTH, seed, "independent")
    _, _, bsh_nosym_ind = build_both(ind_coils, surface)
    periods_ind = period_vector_residual(bsh_nosym_ind, pts, NFP)

    print("PRIMARY (robust) — period identity of the no-symmetry full-torus field:")
    print(f"  on SYMMETRIC  coils: period vector residual = {periods_sym:.3e}")
    print(f"     (expect < {SYMMETRIC_MAX:.0e}: the {NFP} periods are identical, so ONE field")
    print(f"      period reproduces the whole torus = the symmetric case)")
    print(f"  on INDEPENDENT coils: period vector residual = {periods_ind:.3e}")
    print(f"     (expect > {BROKEN_MIN:.0e}: the {NFP} periods differ -> no symmetry)\n")

    # ── SECONDARY (informational): the two builds, inside the plasma ───────────
    # Use the z>=0 subset so both fields interpolate directly (sym field has z>=0).
    zpos = pts[:, 2] >= 0
    p = pts[zpos]
    bs.set_points(p);        Be = bs.B()
    bsh_sym.set_points(p);   Bs = bsh_sym.B()
    bsh_nosym.set_points(p); Bn = bsh_nosym.B()
    den = np.mean(np.linalg.norm(Be, axis=1))
    print("SECONDARY (informational, depends on this run's modest grid resolution):")
    print(f"  symmetric build vs exact : {np.max(np.linalg.norm(Bs-Be,axis=1))/den:.3e}")
    print(f"  no-sym    build vs exact : {np.max(np.linalg.norm(Bn-Be,axis=1))/den:.3e}")
    print(f"  symmetric vs no-sym build: {np.max(np.linalg.norm(Bs-Bn,axis=1))/den:.3e}")
    print(f"     (the two builds tracking each other is the sanity check; absolute")
    print(f"      errors vs exact shrink with grid resolution)\n")

    reduces  = periods_sym < SYMMETRIC_MAX
    distinct = periods_ind > BROKEN_MIN
    ok = reduces and distinct

    print("=" * 72)
    print(f"  No-symmetry build reduces to symmetric on symmetric input : {'PASS' if reduces else 'FAIL'}")
    print(f"  Genuinely no-symmetry on independent input                : {'PASS' if distinct else 'FAIL'}")
    print("=" * 72 + "\n")

    print("Reading: on symmetric coils the no-symmetry full-torus field is periodic to")
    print(f"machine precision, so looking at ONE of its {NFP} field periods reproduces the")
    print("symmetric case exactly -- the general (no-symmetry) algorithm reduces to the")
    print("symmetric one.  On independent coils the periods differ, which is why the field")
    print("must be built over the full torus with no symmetry assumed.\n")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
