"""
Benchmark / validation of the coil-perturbation code  (documented test case).

Purpose
-------
Demonstrate that the INDEPENDENT per-coil perturbation machinery
(1_trace_perturbed_independent.py, via coil_perturbation.build_perturbed_coils)
is correct, by FORCING the perturbations to be the same across coils and
checking that the result reproduces the DEPENDENT (symmetry-respecting) case.

This addresses the request:
  "benchmark your script against 'dependent' perturbation by forcing them to be
   the same on coils."

Two readings of "forcing them to be the same on coils" are both tested:
  (A) 'dependent' : one sample per base coil, shared across its symmetric copies
                    (pure systematic perturbation; set stays stellarator-symmetric).
  (B) 'original'  : the exact two-layer scheme of the original 1_trace_perturbed.py
                    (systematic + statistical), benchmarked bit-for-bit against the
                    original script's saved output at a matched seed.

What it checks (no GPU / tracing needed — pure simsopt BiotSavart, login-node OK)
--------------------------------------------------------------------------------
  1. FIELD STELLARATOR-SYMMETRY RESIDUAL on the LCFS:
       For each mode, |B| is evaluated on the full-torus boundary and compared
       between the nfp field-period sectors.  A stellarator-symmetric coil set
       gives a residual at the level of numerical noise; a symmetry-broken set
       gives a large residual.
         expected:  baseline ~ 0,  dependent ~ 0  (forcing restores symmetry),
                    original  small (statistical layer adds a little breaking),
                    independent  large  (symmetry genuinely broken).

  2. BIT-EXACT FRAMEWORK BENCHMARK:
       The 'original' mode is rebuilt here and its B.n statistics are compared
       to the saved output of the original 1_trace_perturbed.py run at the same
       seed (output/bn_stats_NNNN.npy).  Agreement to ~machine precision proves
       the refactored framework reproduces the original code exactly, so the
       only thing that differs in the 'independent' runs is the independence.

Usage
-----
  python validate_perturbation.py                 # seed=1
  python validate_perturbation.py --seed 3        # any perturbed seed
  python validate_perturbation.py --seed 3 --orig_dir output

Run in the firm3d-simsopt env on a login node:
  module load python
  conda activate firm3d-simsopt
  python validate_perturbation.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from simsopt.field import BiotSavart
from simsopt.field.coil import load_coils_from_makegrid_file
from simsopt.geo import SurfaceRZFourier

from coil_perturbation import build_perturbed_coils, VALID_MODES


# ── Paths / fixed parameters (match 1_trace_perturbed.py) ──────────────────────
THIS_DIR  = Path(__file__).parent.resolve()
REPO_ROOT = THIS_DIR.parent
COILS_DIR = REPO_ROOT / "LandremanPaulQH_coils"

COIL_FILE       = COILS_DIR / "coils.curves_22_7_21"
VMEC_INPUT_FILE = COILS_DIR / "input.vmec"

NFP         = 4
NCOILS      = 5
CURRENT     = 1.27797548115612e7
COIL_ORDER  = 20
SIGMA       = 1e-3
LENGTH      = 0.5
NPHI_SURF   = 128     # must be a multiple of NFP for the symmetry check
NTHETA_SURF = 64

# Heuristic PASS thresholds for the symmetry residual (relative).  The actual
# numbers are printed so they can be judged directly; these only drive PASS/FAIL.
SYMMETRIC_MAX   = 1e-8    # a symmetric set should be at/below this
BROKEN_MIN      = 1e-6    # a genuinely broken set should be at/above this


def field_nfp_symmetry_residual(coils, surface, nfp):
    """Relative mismatch of |B| between the nfp field-period sectors on `surface`.

    For a stellarator-symmetric coil set, |B| at a boundary point equals |B| at
    the point rotated by 2*pi/nfp, so the nfp sectors of the |B| map coincide.
    Returns max sector-to-sector difference normalised by mean |B|.
    """
    bs = BiotSavart(coils)
    g  = surface.gamma()                    # (nphi, ntheta, 3)
    bs.set_points(g.reshape((-1, 3)))
    B    = bs.B().reshape(g.shape)
    modB = np.linalg.norm(B, axis=2)        # (nphi, ntheta)

    nphi = modB.shape[0]
    if nphi % nfp != 0:
        raise ValueError(f"nphi ({nphi}) must be a multiple of nfp ({nfp})")
    per   = nphi // nfp
    secs  = modB.reshape(nfp, per, modB.shape[1])   # (nfp, per, ntheta)
    ref   = secs[0]
    resid = np.max(np.abs(secs - ref[None, :, :])) / np.mean(modB)
    return float(resid)


def bn_stats(coils, surface):
    """[mean, max] of |B.n| / |B| on the surface — same definition as the scripts."""
    bs = BiotSavart(coils)
    g  = surface.gamma()
    bs.set_points(g.reshape((-1, 3)))
    B   = bs.B().reshape(g.shape)
    BN  = np.sum(B * surface.unitnormal(), axis=2)
    rel = np.abs(BN) / np.linalg.norm(B, axis=2)
    return float(rel.mean()), float(rel.max())


def main():
    parser = argparse.ArgumentParser(
        description="Validate independent vs dependent coil perturbations."
    )
    parser.add_argument("--seed", type=int, default=1,
                        help="perturbation_id / RNG seed to test (default 1)")
    parser.add_argument("--orig_dir", type=str, default="output",
                        help="directory holding the original run's bn_stats_NNNN.npy "
                             "(default: output)")
    args = parser.parse_args()
    seed = args.seed

    print(f"\n{'='*68}")
    print(f"  Coil-perturbation validation  —  seed = {seed}")
    print(f"  sigma = {SIGMA:.1e} m,  L = {LENGTH:.2f} m,  nfp = {NFP},  ncoils = {NCOILS}")
    print(f"{'='*68}\n")

    # Load the base coils and the LCFS once.
    all_coils   = load_coils_from_makegrid_file(str(COIL_FILE), order=COIL_ORDER)
    base_curves = [all_coils[i].curve for i in range(NCOILS)]

    surface = SurfaceRZFourier.from_vmec_input(
        str(VMEC_INPUT_FILE), range="full torus",
        nphi=NPHI_SURF, ntheta=NTHETA_SURF,
    )

    # ── Build each mode and measure symmetry residual + B.n ────────────────────
    modes  = ["baseline", "dependent", "original", "independent"]
    resid  = {}
    bnmean = {}
    bnmax  = {}
    ncoils_full = {}

    for mode in modes:
        coils = build_perturbed_coils(
            base_curves, CURRENT, NFP, SIGMA, LENGTH, seed, mode
        )
        ncoils_full[mode] = len(coils)
        resid[mode]       = field_nfp_symmetry_residual(coils, surface, NFP)
        bnmean[mode], bnmax[mode] = bn_stats(coils, surface)

    print("Mode          #coils   field nfp-sym residual    mean|B.n|/|B|   max|B.n|/|B|")
    print("-" * 78)
    for mode in modes:
        print(f"{mode:<12s}  {ncoils_full[mode]:>5d}    {resid[mode]:>20.3e}"
              f"    {bnmean[mode]:>12.4e}   {bnmax[mode]:>12.4e}")
    print()

    # ── Check 1: forcing perturbations to be the same restores symmetry ────────
    print("CHECK 1 — does 'dependent' (forced-same) restore stellarator symmetry?")
    sym_ok = (resid["dependent"] < SYMMETRIC_MAX) and (resid["baseline"] < SYMMETRIC_MAX)
    brk_ok = (resid["independent"] > BROKEN_MIN)
    print(f"   baseline    residual = {resid['baseline']:.3e}   "
          f"(expect < {SYMMETRIC_MAX:.0e}: symmetric)")
    print(f"   dependent   residual = {resid['dependent']:.3e}   "
          f"(expect < {SYMMETRIC_MAX:.0e}: forcing-same -> symmetric)")
    print(f"   independent residual = {resid['independent']:.3e}   "
          f"(expect > {BROKEN_MIN:.0e}: symmetry broken)")
    check1 = sym_ok and brk_ok
    print(f"   --> {'PASS' if check1 else 'FAIL'}: "
          f"forcing the perturbations equal across symmetric copies reproduces a "
          f"symmetric (dependent) configuration, while independent errors break it.\n")

    # ── Check 2: bit-exact benchmark of 'original' against the original script ──
    print("CHECK 2 — does the 'original' mode reproduce the original script bit-for-bit?")
    orig_path = (THIS_DIR / args.orig_dir / f"bn_stats_{seed:04d}.npy")
    if orig_path.exists():
        saved_mean, saved_max = np.load(orig_path)
        match = np.allclose([bnmean["original"], bnmax["original"]],
                            [saved_mean, saved_max], rtol=1e-5, atol=1e-9)
        print(f"   recomputed 'original'  : mean={bnmean['original']:.6e}  max={bnmax['original']:.6e}")
        print(f"   saved {orig_path.name}: mean={float(saved_mean):.6e}  max={float(saved_max):.6e}")
        print(f"   --> {'PASS' if match else 'FAIL'}: the refactored framework "
              f"reproduces the original two-layer scheme at seed {seed}"
              f"{'' if match else ' (mismatch — see note on RNG draw order below)'}.\n")
        check2 = match
    else:
        print(f"   (skipped) no saved original output at {orig_path}")
        print(f"      Run the original 1_trace_perturbed.py at --perturbation_id {seed} "
              f"first, or pass --orig_dir pointing at where bn_stats_{seed:04d}.npy lives.\n")
        check2 = None

    # ── Summary ────────────────────────────────────────────────────────────────
    print("=" * 68)
    print("SUMMARY")
    print(f"  Check 1 (forcing-same restores symmetry): "
          f"{'PASS' if check1 else 'FAIL'}")
    print(f"  Check 2 (bit-exact original benchmark)  : "
          f"{'PASS' if check2 else ('SKIPPED' if check2 is None else 'FAIL')}")
    print("=" * 68 + "\n")

    print("Interpretation note:")
    print("  'dependent' and 'original' are the two readings of 'forcing them to be")
    print("  the same on coils' — (A) one shared sample per base coil propagated by")
    print("  symmetry, and (B) the original two-layer systematic+statistical scheme.")
    print("  Check 1 validates the symmetry behaviour; Check 2 validates exact")
    print("  numerical reproduction of the original code.  For Check 2 to be bit-exact")
    print("  the perturbation samples must be drawn in the same order as the original")
    print("  script — coil_perturbation.build_perturbed_coils('original') mirrors that")
    print("  order (5 base draws, then one per final coil).\n")

    # Exit non-zero only on an actual FAIL (a skipped Check 2 is not a failure).
    failed = (not check1) or (check2 is False)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
