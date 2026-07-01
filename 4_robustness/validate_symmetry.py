"""
Symmetry validation — robust, foolproof version (EXACT field, full vector).

Why this replaces validate_consistency.py
------------------------------------------
validate_consistency.py compared two InterpolatedField objects by querying them
at the LCFS points.  Those points lie ON the outer edge of the interpolation
grid and span z<0, which is OUTSIDE the symmetric field's (z>=0) domain — so the
query extrapolated and returned garbage (the ~1.0 "differences" were a test
artifact, not a physics problem).  The interpolated field is only a numerical
approximation of the exact BiotSavart field anyway, so the right place to prove
"the no-symmetry algorithm reduces to the symmetric one" is the EXACT field,
where there is no grid and therefore no domain/boundary issue.

Foolproof test  (answers: "is a difference in |B| a reliable symmetry test?")
-----------------------------------------------------------------------------
A stellarator-symmetric field satisfies, for a rotation Rz by 2*pi/nfp about the
vertical axis,
        B(Rz . x) = Rz . B(x)
i.e. the field rotates *as a vector* with the configuration.  We check the full
VECTOR residual  |B(Rz.x) - Rz.B(x)|  over all three components — not just |B|.
Magnitude alone is rotation-invariant and could miss a direction-only asymmetry;
the vector residual cannot.  (The magnitude-only residual is printed too, for
comparison.)

Interpretation of the residual per mode
---------------------------------------
   baseline, dependent  -> ~machine precision: the field is stellarator-
                           symmetric, so its nfp field periods are identical and
                           looking at ONE field period reproduces the whole
                           torus (the symmetric case).
   original             -> small but non-zero: the original two-layer scheme's
                           statistical layer slightly breaks symmetry.
   independent          -> large: symmetry genuinely broken, which is exactly
                           why the field interpolation for independent runs must
                           assume NO symmetry (full torus, stellsym=False).

Pure simsopt BiotSavart.  Runs on a login node in seconds; no GPU, no big grids.

Usage
-----
  module load python
  conda activate firm3d-simsopt
  python validate_symmetry.py            # seed=1
  python validate_symmetry.py --seed 3
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from simsopt.field import BiotSavart
from simsopt.field.coil import load_coils_from_makegrid_file
from simsopt.geo import SurfaceRZFourier

from coil_perturbation import build_perturbed_coils


# ── Paths / parameters (match the tracing scripts) ─────────────────────────────
THIS_DIR  = Path(__file__).parent.resolve()
REPO_ROOT = THIS_DIR.parent
COILS_DIR = REPO_ROOT / "LandremanPaulQH_coils"

COIL_FILE       = COILS_DIR / "coils.curves_22_7_21"
VMEC_INPUT_FILE = COILS_DIR / "input.vmec"

NFP, NCOILS, COIL_ORDER = 4, 5, 20
CURRENT       = 1.27797548115612e7
SIGMA, LENGTH = 1e-3, 0.5
NPHI_SURF, NTHETA_SURF = 128, 64

SYMMETRIC_MAX = 1e-8     # symmetric set: at/below this
BROKEN_MIN    = 1e-6     # genuinely broken set: at/above this


def _rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def symmetry_residuals(coils, fund_points, nfp):
    """Return (vector_residual, magnitude_residual) for an nfp-fold rotation.

    fund_points : (n, 3) Cartesian points in the fundamental period [0, 2pi/nfp).
    For each rotation Rz by 2*pi*k/nfp:
        vector   : max |B(Rz.x) - Rz.B(x)| / mean|B(x)|
        magnitude: max | |B(Rz.x)| - |B(x)| | / mean|B(x)|
    Both ~0 for a symmetric configuration; vector is the rigorous test.
    """
    bs = BiotSavart(coils)
    bs.set_points(fund_points)
    B0 = bs.B()
    modB0 = np.linalg.norm(B0, axis=1)
    den = np.mean(modB0)

    vec_worst = 0.0
    mag_worst = 0.0
    for k in range(1, nfp):
        Rz = _rot_z(2.0 * np.pi * k / nfp)
        Pk = fund_points @ Rz.T                  # rotate the evaluation points
        bs.set_points(Pk)
        Bk = bs.B()
        # vector: the field should rotate with the configuration
        B0_rot = B0 @ Rz.T
        vec = np.max(np.linalg.norm(Bk - B0_rot, axis=1)) / den
        # magnitude only (what the old check used)
        mag = np.max(np.abs(np.linalg.norm(Bk, axis=1) - modB0)) / den
        vec_worst = max(vec_worst, vec)
        mag_worst = max(mag_worst, mag)
    return float(vec_worst), float(mag_worst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    seed = ap.parse_args().seed

    print(f"\n{'='*72}")
    print(f"  Exact-field symmetry validation (full vector)  —  seed = {seed}")
    print(f"  nfp = {NFP},  ncoils = {NCOILS},  sigma = {SIGMA:.1e} m,  L = {LENGTH:.2f} m")
    print(f"{'='*72}\n")

    all_coils   = load_coils_from_makegrid_file(str(COIL_FILE), order=COIL_ORDER)
    base_curves = [all_coils[i].curve for i in range(NCOILS)]

    surface = SurfaceRZFourier.from_vmec_input(
        str(VMEC_INPUT_FILE), range="full torus", nphi=NPHI_SURF, ntheta=NTHETA_SURF,
    )

    # Evaluation points: the LCFS points in ONE field period [0, 2pi/nfp).
    # (Exact BiotSavart has no grid, so boundary/extrapolation cannot occur.)
    g = surface.gamma()                       # (nphi, ntheta, 3), full torus
    nphi = g.shape[0]
    if nphi % NFP != 0:
        raise ValueError(f"nphi ({nphi}) must be a multiple of nfp ({NFP})")
    per = nphi // NFP
    fund_points = g[:per].reshape((-1, 3))    # phi in [0, 2pi/nfp)

    modes = ["baseline", "dependent", "original", "independent"]
    vec = {}
    mag = {}
    for mode in modes:
        coils = build_perturbed_coils(base_curves, CURRENT, NFP, SIGMA, LENGTH, seed, mode)
        vec[mode], mag[mode] = symmetry_residuals(coils, fund_points, NFP)

    print("Mode          vector residual    |B|-only residual")
    print("-" * 52)
    for mode in modes:
        print(f"{mode:<12s}  {vec[mode]:>14.3e}    {mag[mode]:>14.3e}")
    print()

    sym_ok = (vec["dependent"] < SYMMETRIC_MAX) and (vec["baseline"] < SYMMETRIC_MAX)
    brk_ok = (vec["independent"] > BROKEN_MIN)
    ok = sym_ok and brk_ok

    print("CHECK (full-vector test):")
    print(f"   baseline    vector residual = {vec['baseline']:.3e}   (expect < {SYMMETRIC_MAX:.0e})")
    print(f"   dependent   vector residual = {vec['dependent']:.3e}   (expect < {SYMMETRIC_MAX:.0e})")
    print(f"   independent vector residual = {vec['independent']:.3e}   (expect > {BROKEN_MIN:.0e})")
    print(f"\n   --> {'PASS' if ok else 'FAIL'}: on a symmetric (dependent) coil set the field is")
    print(f"       stellarator-symmetric to machine precision in the full vector sense, so one")
    print(f"       field period reproduces the symmetric case; independent perturbations break it,")
    print(f"       which is why their field interpolation must assume no symmetry.\n")

    print("Note on the foolproof question: the vector residual checks all three field")
    print("components (B rotates as a vector under the symmetry), so unlike a |B|-only test")
    print("it cannot be fooled by a direction-only asymmetry that preserves magnitude.\n")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
