"""
GPU guiding-centre tracing of fusion-born alpha particles through
*perturbed* coil configurations — robustness study (INDEPENDENT per-coil errors).

This is a variant of 1_trace_perturbed.py.  The difference is in how the
coil perturbation is applied:

  ORIGINAL (1_trace_perturbed.py): two layers — a *systematic* error applied to
    the base curves before stellarator symmetry is expanded (so every symmetric
    copy of a base coil shares the same displacement), plus a *statistical*
    error applied independently to each coil afterward.

  THIS SCRIPT: a single layer of *fully independent* per-coil errors.  Symmetry
    is used only to replicate the unperturbed geometry into the full coil set;
    then every physical coil in that full set receives its own independent
    Gaussian displacement.  No error pattern is shared across symmetric copies,
    so the perturbed coil set has NO stellarator symmetry.  This models purely
    uncorrelated per-coil assembly scatter.

Usage
-----
  python 1_trace_perturbed_independent.py --perturbation_id 0   # unperturbed baseline
  python 1_trace_perturbed_independent.py --perturbation_id 3   # perturbed run, seed=3

On Perlmutter, submit the full ensemble with run_perlmutter.sh (array job),
pointing it at this script.

Output
------
Written to a SEPARATE directory, output_indep/, so this study is fully isolated
from the symmetric-perturbation results in output/.  Files also carry an
"_indep" suffix so they remain self-identifying even if copied elsewhere:
  loss_summary_indep_NNNN.npy    — [pert_id, nparticles, n_lost, loss_fraction, sigma]
  lost_initial_boozer_indep_NNNN.npy — (s, theta, zeta) of lost particles at birth
  initial_boozer_indep_NNNN.npy  — (s, theta, zeta) of all traced particles at birth
  final_time_indep_NNNN.npy      — integration stop-time per particle
  bn_stats_indep_NNNN.npy        — [mean, max] of |B·n|/|B| on LCFS
"""

import argparse
import os
import time
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np

from simsopt.field import (
    BiotSavart,
    InterpolatedField,
    SurfaceClassifier,
)
from simsopt.field.coil import load_coils_from_makegrid_file
from simsopt.geo import SurfaceRZFourier
from simsopt.util.constants import (
    ALPHA_PARTICLE_CHARGE          as CHARGE,
    ALPHA_PARTICLE_MASS            as MASS,
    FUSION_ALPHA_PARTICLE_ENERGY   as ENERGY,
)

from firm3d.util.gpu_utils import cartesian_interpolant
from firm3dpp import cartesian_gpu_tracing

# Coil construction (all perturbation modes) lives in a shared, GPU-free module
# so the validation script exercises exactly the same code.
from coil_perturbation import build_perturbed_coils, build_coils_no_symmetry, field_grid_ranges

# ── Paths ──────────────────────────────────────────────────────────────────────
THIS_DIR  = Path(__file__).parent.resolve()
REPO_ROOT = THIS_DIR.parent
COILS_DIR = REPO_ROOT / "LandremanPaulQH_coils"
IC_DIR    = REPO_ROOT / "1_IC_sample_1e6_points" / "outputs"


# ── Input parameters ───────────────────────────────────────────────────────────

@dataclass
class Inputs:
    # Files
    coil_file:       Path = COILS_DIR / "coils.curves_22_7_21"
    vmec_input_file: Path = COILS_DIR / "input.vmec"
    ic_file_cyl:     Path = IC_DIR / "initial_conditions_cylindrical.txt"
    ic_file_boozer:  Path = IC_DIR / "initial_conditions_boozer.txt"
    nparticles:      int  = 50_000   # particles per ensemble member (~4 min/run)

    # Equilibrium
    nfp:        int   = 4
    ncoils:     int   = 5                   # unique base coil shapes per half field period
    current:    float = 1.27797548115612e7  # coil current [A]
    coil_order: int   = 20

    # Coil perturbation
    # sigma = 1 mm is a realistic tight manufacturing tolerance;
    # try sigma = 3 mm or 5 mm to probe the sensitivity more aggressively.
    sigma:  float = 1e-3   # Gaussian std dev of coil displacement [m]
    length: float = 0.5    # spatial correlation length [m] (smoothness)

    # Interpolation grid (same as 2_tracing_gpu)
    n_r:    int = 64
    n_phi:  int = 128
    n_z:    int = 64
    degree: int = 3        # must be 3 for the GPU CUDA kernel
    nphi_surf:   int = 128
    ntheta_surf: int = 64

    # SurfaceClassifier (loss criterion)
    sc_h: float = 0.05
    sc_p: int   = 2

    # Tracing
    tmax: float = 1e-2     # max integration time [s]
    tol:  float = 1e-9


inp = Inputs()

# ── Command-line arguments ─────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="Trace alpha particles through coils with per-coil perturbations."
)
parser.add_argument(
    "--perturbation_id", type=int, default=0,
    help="0 = exact (baseline) coils; >0 = random seed for Gaussian perturbation",
)
parser.add_argument(
    "--perturbation_mode", type=str, default="independent",
    choices=["independent", "dependent", "original", "nosymmetry"],
    help="independent = per-coil independent errors on the full 40-coil set built "
         "from 5 base shapes (Task 1, default); "
         "dependent = one shared sample per base coil propagated by symmetry; "
         "original = exact two-layer reproduction of 1_trace_perturbed.py; "
         "nosymmetry = ZERO symmetry: use the coils exactly as stored in the file "
         "(20 coils) and perturb each independently, no coils_via_symmetries.",
)
args    = parser.parse_args()
pert_id = args.perturbation_id
mode    = args.perturbation_mode

# Per-mode output dir + filename suffix so the studies never collide.
SUFFIX = {"independent": "indep", "dependent": "dep", "original": "orig",
          "nosymmetry": "nosym"}[mode]

OUT_DIR = str(THIS_DIR / f"output_{SUFFIX}") + "/"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"\n{'='*62}")
if pert_id == 0:
    print(f"  Perturbation ID: {pert_id}  —  BASELINE (exact coils)  [{mode} mode]")
else:
    print(f"  Perturbation ID: {pert_id}  —  mode={mode}, "
          f"sigma={inp.sigma:.1e} m, L={inp.length:.2f} m, seed={pert_id}")
print(f"{'='*62}\n")


# ── 1. Load and (optionally) perturb coils ────────────────────────────────────
# Base coils are loaded here; the full perturbed coil set is built by the shared
# coil_perturbation module so the validation script uses identical construction.
#   mode 'independent' : each coil in the full set perturbed independently (Task 1)
#   mode 'dependent'   : one shared sample per base coil, propagated by symmetry
#   mode 'original'    : exact two-layer reproduction of 1_trace_perturbed.py
# pert_id == 0 always means the exact, unperturbed baseline.

all_coils   = load_coils_from_makegrid_file(str(inp.coil_file), order=inp.coil_order)

if mode == "nosymmetry":
    # ZERO symmetry: use every coil in the file exactly as stored (20 coils) and
    # perturb each independently — coils_via_symmetries is never called.
    full_curves = [c.curve for c in all_coils]
    coils = build_coils_no_symmetry(
        full_curves, inp.current, pert_id, inp.sigma, inp.length,
    )
    if pert_id == 0:
        print(f"Using the {len(coils)} coils from the file, unperturbed (no symmetry op).")
    else:
        print(f"Independent perturbation on all {len(coils)} coils from the file "
              f"(no coils_via_symmetries): sigma={inp.sigma:.1e} m, seed={pert_id}")
else:
    # Symmetric / independent-from-base modes: 5 base shapes -> full 40-coil set.
    base_curves = [all_coils[i].curve for i in range(inp.ncoils)]
    build_mode = "baseline" if pert_id == 0 else mode
    coils = build_perturbed_coils(
        base_curves, inp.current, inp.nfp, inp.sigma, inp.length, pert_id, build_mode
    )
    if pert_id == 0:
        print(f"Using exact (unperturbed) coils — {len(coils)} total.")
    else:
        print(f"Perturbation ({mode}) applied to {len(coils)} coils: "
              f"sigma={inp.sigma:.1e} m, L={inp.length:.2f} m, seed={pert_id}")

# For the field-grid helper, 'nosymmetry' and 'independent' both mean no symmetry.
# Baseline (pert_id 0) of a symmetric mode uses the symmetric field; baseline of
# nosymmetry still uses the no-symmetry field (the 20-coil set lacks the reflection).
field_mode = mode if (pert_id > 0 or mode == "nosymmetry") else "baseline"

curves = [c.curve for c in coils]
bs     = BiotSavart(coils)


# ── 2. Load plasma boundary from VMEC input ───────────────────────────────────
# The VMEC LCFS is treated as the first wall.

s_input = SurfaceRZFourier.from_vmec_input(
    str(inp.vmec_input_file), range="full torus",
    nphi=inp.nphi_surf, ntheta=inp.ntheta_surf,
)


# ── 3. B·n check ──────────────────────────────────────────────────────────────
# |B·n̂|/|B| measures how well the (perturbed) coils reproduce the target LCFS.
# Independent per-coil errors break stellarator symmetry, so expect this to be
# somewhat larger / noisier than the symmetric-perturbation case.

bs.set_points(s_input.gamma().reshape((-1, 3)))
B   = bs.B().reshape((inp.nphi_surf, inp.ntheta_surf, 3))
BN  = np.sum(B * s_input.unitnormal(), axis=2)
rel = np.abs(BN) / np.linalg.norm(B, axis=2)
print(f"B·n check:  mean |B·n|/|B| = {rel.mean():.4e},  max = {rel.max():.4e}")

# Mode-specific suffix keeps results separate across perturbation modes.
tag = f"_{SUFFIX}_{pert_id:04d}"
np.save(OUT_DIR + f"bn_stats{tag}.npy", np.array([rel.mean(), rel.max()]))


# ── 4. Build interpolated field on a cylindrical grid ─────────────────────────

sc_particle = SurfaceClassifier(s_input, h=inp.sc_h, p=inp.sc_p)

# Grid ranges + symmetry flags come from the shared helper, so the field is set
# up consistently with the validation.  For 'independent' this assumes NO
# symmetry (nfp_field=1, stellsym=False, full torus in phi, full range in z);
# for the symmetric modes it uses one field period with stellsym=True.
rrange, phirange, zrange, nfp_field, stellsym_field = field_grid_ranges(
    s_input, field_mode, inp.n_r, inp.n_phi, inp.n_z, inp.nfp
)

bsh = InterpolatedField(
    bs, inp.degree, rrange, phirange, zrange, True,
    nfp=nfp_field, stellsym=stellsym_field,
)
print(f"Interpolation grid: {rrange[2]}(R) × {phirange[2]}(φ) × {zrange[2]}(Z)  "
      f"[nfp_field={nfp_field}, stellsym={stellsym_field}]")
print("  error in B:       ", bsh.estimate_error_B(1000))
print("  error in GradAbsB:", bsh.estimate_error_GradAbsB(1000))


# ── 5. Build the GPU interpolant ───────────────────────────────────────────────
# nfp_field must match the field's periodicity: 1 for the no-symmetry
# ('independent') build, nfp for the symmetric builds.
t0 = time.time()
r_range, phi_range, z_range, cell_quad_pts = cartesian_interpolant(
    field=bsh,
    sc_particle=sc_particle,
    nfp=nfp_field,
    n_metagrid_pts=inp.n_r,
)
print(f"GPU interpolant built in {time.time()-t0:.1f}s")


# ── 6. Load initial conditions ─────────────────────────────────────────────────
# Use the same first-N particles for every run so differences in loss fraction
# come purely from the coil perturbation, not from IC sampling variance.

ic_cyl    = np.loadtxt(inp.ic_file_cyl,    comments="#")
ic_boozer = np.loadtxt(inp.ic_file_boozer, comments="#")

if inp.nparticles > 0 and inp.nparticles < len(ic_cyl):
    ic_cyl    = ic_cyl[:inp.nparticles]
    ic_boozer = ic_boozer[:inp.nparticles]

ic_index    = np.arange(len(ic_cyl))
R_init      = ic_cyl[:, 0]
phi_init    = ic_cyl[:, 1]
Z_init      = ic_cyl[:, 2]
vtang       = np.ascontiguousarray(ic_cyl[:, 3], dtype=np.float64)
boozer_init = ic_boozer[:, :3]   # s, theta, zeta
nparticles  = len(R_init)
print(f"Loaded {nparticles} particles from {inp.ic_file_cyl.name}")

# Remove any particles that are outside the LCFS (coordinate conversion artefact)
sd     = sc_particle.evaluate_rphiz(np.column_stack([R_init, phi_init, Z_init])).ravel()
inside = sd >= 0
n_out  = int(np.sum(~inside))
print(f"Signed-distance check: {n_out}/{nparticles} particles outside LCFS "
      f"(sd min={sd.min():.3f}  mean={sd.mean():.3f})")

if n_out > 0:
    R_init      = R_init[inside]
    phi_init    = phi_init[inside]
    Z_init      = Z_init[inside]
    vtang       = vtang[inside]
    boozer_init = boozer_init[inside]
    ic_index    = ic_index[inside]
    nparticles  = int(inside.sum())
    print(f"  Removed {n_out} outside particles; tracing {nparticles}.")

# Convert cylindrical → Cartesian for the GPU kernel: [X0, Y0, Z0, X1, ...]
stz_init = np.empty(3 * nparticles, dtype=np.float64)
stz_init[0::3] = R_init * np.cos(phi_init)
stz_init[1::3] = R_init * np.sin(phi_init)
stz_init[2::3] = Z_init


# ── 7. GPU particle tracing ────────────────────────────────────────────────────
# Integrates the guiding-centre equations on the GPU until tmax or until a
# particle crosses the LCFS (signed distance < 0).
# Returns [t_final, X, Y, Z, v_par] per particle.

t0 = time.time()
results = cartesian_gpu_tracing(
    quad_pts=cell_quad_pts,
    srange=np.ascontiguousarray(r_range,    dtype=np.float64),
    trange=np.ascontiguousarray(phi_range,  dtype=np.float64),
    zrange=np.ascontiguousarray(z_range,    dtype=np.float64),
    stz_init=np.ascontiguousarray(stz_init, dtype=np.float64),
    m=MASS,
    q=CHARGE,
    vtotal=sqrt(2 * ENERGY / MASS),
    vtang=vtang,
    tmax=inp.tmax,
    tol=inp.tol,
    nparticles=nparticles,
)
print(f"GPU tracing done in {time.time()-t0:.2f}s")


# ── 8. Compute loss fraction ───────────────────────────────────────────────────
# Particles that stopped before 99% of tmax hit the wall.

results       = np.array(results, dtype=np.float64).reshape(nparticles, 5)
t_final       = results[:, 0]
lost_mask     = t_final < 0.99 * inp.tmax
loss_fraction = lost_mask.mean()

print(f"\nPerturbation {pert_id:4d} (independent) — Lost: {lost_mask.sum()}/{nparticles} "
      f"({100 * loss_fraction:.3f}%)")


# ── 9. Save results ────────────────────────────────────────────────────────────
# Files are tagged _indep_NNNN so all ensemble members can share the output/ dir
# without overwriting the symmetric-perturbation results.

np.save(OUT_DIR + f"initial_boozer{tag}.npy",      boozer_init)
np.save(OUT_DIR + f"final_time{tag}.npy",          t_final)
np.save(OUT_DIR + f"lost_initial_boozer{tag}.npy", boozer_init[lost_mask])

# Compact one-row summary for the plotting script:
#   [pert_id, nparticles, n_lost, loss_fraction, sigma]
np.save(
    OUT_DIR + f"loss_summary{tag}.npy",
    np.array([
        float(pert_id),
        float(nparticles),
        float(lost_mask.sum()),
        loss_fraction,
        inp.sigma if pert_id > 0 else 0.0,
    ]),
)
print(f"Results saved to {OUT_DIR}")
