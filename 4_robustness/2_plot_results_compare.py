"""
Comparison plotting script for the coil-perturbation robustness study.

Reads BOTH ensembles and overlays them so you can compare the two perturbation
models directly:

  symmetric    — output/loss_summary_NNNN.npy        (from 1_trace_perturbed.py;
                 systematic + statistical two-layer scheme, symmetry-respecting)
  independent  — output_indep/loss_summary_indep_NNNN.npy
                 (from 1_trace_perturbed_independent.py; every coil perturbed
                 independently, symmetry broken)

Comparison figures are written to output/.

Produces four comparison figures in output/:
  compare_loss_fraction_ensemble.png — per-run loss fraction, both ensembles,
                                        baseline highlighted.
  compare_loss_rate_distribution.png — overlaid histograms of perturbed loss
                                        fractions (symmetric vs independent).
  compare_loss_vs_s.png              — ensemble-mean birth-s of lost particles
                                        for each model, plus baseline.
  compare_bn_stats.png               — mean |B·n|/|B| per run, both models.

Run after collecting results from BOTH variants:
  python 2_plot_results_compare.py

If only one ensemble is present, the script still runs and plots whatever it
finds (the missing model is simply skipped).
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

THIS_DIR = Path(__file__).parent.resolve()
SYM_DIR  = THIS_DIR / "output"         # symmetric-perturbation results
IND_DIR  = THIS_DIR / "output_indep"   # independent-perturbation results
OUT_DIR  = THIS_DIR / "output"         # where comparison figures are written

# Colours per model — kept consistent across all four figures.
COL = {
    "symmetric":   "steelblue",
    "independent": "darkorange",
    "baseline":    "crimson",
}


# ── Loader ─────────────────────────────────────────────────────────────────────
def load_ensemble(directory, glob_pattern):
    """Load all loss_summary files matching a glob in `directory`.

    Returns None if the directory is missing or no files match.
    Columns of each summary: pert_id, nparticles, n_lost, loss_fraction, sigma
    """
    if not directory.is_dir():
        return None
    files = sorted(directory.glob(glob_pattern))
    if not files:
        return None
    summaries = np.array([np.load(f) for f in files])
    pert_ids       = summaries[:, 0].astype(int)
    loss_fractions = summaries[:, 3]
    sigmas         = summaries[:, 4]
    n_particles    = summaries[:, 1].astype(int)

    baseline_mask  = pert_ids == 0
    perturbed_mask = ~baseline_mask
    return {
        "pert_ids":        pert_ids,
        "loss_fractions":  loss_fractions,
        "sigmas":          sigmas,
        "n_particles":     n_particles,
        "baseline_mask":   baseline_mask,
        "perturbed_mask":  perturbed_mask,
        "baseline_lf":     loss_fractions[baseline_mask][0] if baseline_mask.any() else None,
        "perturbed_lfs":   loss_fractions[perturbed_mask],
        "perturbed_ids":   pert_ids[perturbed_mask],
        "n_runs":          len(summaries),
    }


# Symmetric results live in output/ as loss_summary_NNNN.npy
# Independent results live in output_indep/ as loss_summary_indep_NNNN.npy
symmetric   = load_ensemble(SYM_DIR, "loss_summary_[0-9]*.npy")
independent = load_ensemble(IND_DIR, "loss_summary_indep_*.npy")

if symmetric is None and independent is None:
    raise FileNotFoundError(
        f"No loss_summary files found in {SYM_DIR} or {IND_DIR}\n"
        "Run 1_trace_perturbed.py and/or 1_trace_perturbed_independent.py first."
    )

# Reference baseline (exact coils): identical for both models, so take whichever
# is available.
baseline_lf = None
for ens in (symmetric, independent):
    if ens is not None and ens["baseline_lf"] is not None:
        baseline_lf = ens["baseline_lf"]
        break


# ── Console summary ────────────────────────────────────────────────────────────
def summarize(name, ens):
    if ens is None:
        print(f"  {name:<12s}: (no files found)")
        return
    lfs = ens["perturbed_lfs"]
    if len(lfs) > 0:
        print(f"  {name:<12s}: {ens['n_runs']} runs  "
              f"mean={lfs.mean()*100:.3f}%  std={lfs.std()*100:.3f}%  "
              f"min={lfs.min()*100:.3f}%  max={lfs.max()*100:.3f}%")
    else:
        print(f"  {name:<12s}: {ens['n_runs']} runs (baseline only)")

print("Loaded ensembles:")
if baseline_lf is not None:
    print(f"  baseline    : {baseline_lf*100:.3f}%")
summarize("symmetric", symmetric)
summarize("independent", independent)


# ── Figure 1: loss fraction per ensemble member (grouped bars) ─────────────────
fig, ax = plt.subplots(figsize=(11, 4))

bar_w = 0.4
if symmetric is not None:
    ax.bar(symmetric["perturbed_ids"] - bar_w/2, symmetric["perturbed_lfs"] * 100,
           width=bar_w, color=COL["symmetric"], label="Symmetric", zorder=2)
if independent is not None:
    ax.bar(independent["perturbed_ids"] + bar_w/2, independent["perturbed_lfs"] * 100,
           width=bar_w, color=COL["independent"], label="Independent", zorder=2)

if baseline_lf is not None:
    ax.axhline(baseline_lf * 100, color=COL["baseline"], lw=2, ls="--",
               label=f"Baseline ({baseline_lf * 100:.3f}%)")

ax.set_xlabel("Perturbation ID (RNG seed)")
ax.set_ylabel("Loss fraction [%]")
# pull a representative npart / sigma for the title
ref = symmetric if symmetric is not None else independent
npart    = int(ref["n_particles"][0])
sig_mask = ref["perturbed_mask"]
sigma_mm = ref["sigmas"][sig_mask][0] * 1e3 if sig_mask.any() else 0.0
ax.set_title(
    f"Alpha-particle loss: symmetric vs independent coil perturbations\n"
    f"({npart:,} particles per run,  σ = {sigma_mm:.1f} mm)"
)
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "compare_loss_fraction_ensemble.png", dpi=150)
plt.close(fig)
print("Saved  compare_loss_fraction_ensemble.png")


# ── Figure 2: overlaid histograms of loss fractions ────────────────────────────
have_hist = [e for e in (("Symmetric", symmetric, COL["symmetric"]),
                         ("Independent", independent, COL["independent"]))
             if e[1] is not None and len(e[1]["perturbed_lfs"]) > 1]

if have_hist:
    fig, ax = plt.subplots(figsize=(7, 4))
    # shared bins across both models for a fair comparison
    all_lfs = np.concatenate([e[1]["perturbed_lfs"] for e in have_hist]) * 100
    bins = np.histogram_bin_edges(all_lfs, bins="auto")
    for label, ens, colour in have_hist:
        ax.hist(ens["perturbed_lfs"] * 100, bins=bins, alpha=0.55,
                color=colour, edgecolor="white", label=label)
    if baseline_lf is not None:
        ax.axvline(baseline_lf * 100, color=COL["baseline"], lw=2, ls="--",
                   label=f"Baseline ({baseline_lf * 100:.3f}%)")
    ax.set_xlabel("Loss fraction [%]")
    ax.set_ylabel("Count")
    ax.set_title("Loss-fraction distribution: symmetric vs independent")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "compare_loss_rate_distribution.png", dpi=150)
    plt.close(fig)
    print("Saved  compare_loss_rate_distribution.png")


# ── Figure 3: ensemble-mean birth-s of lost particles ──────────────────────────
# For each model, average the per-run histogram of lost-particle birth-s.
s_bins    = np.linspace(0, 1, 21)
s_centers = 0.5 * (s_bins[:-1] + s_bins[1:])

def mean_lost_s_hist(directory, perturbed_ids, suffix):
    """Mean over runs of the birth-s histogram of lost particles."""
    hists = []
    for pid in perturbed_ids:
        fpath = directory / f"lost_initial_boozer{suffix}_{pid:04d}.npy"
        if not fpath.exists():
            continue
        lost_b = np.load(fpath)
        if len(lost_b) == 0:
            hists.append(np.zeros(len(s_centers)))
            continue
        counts, _ = np.histogram(lost_b[:, 0], bins=s_bins)
        hists.append(counts)
    if not hists:
        return None
    return np.mean(hists, axis=0)

fig, ax = plt.subplots(figsize=(8, 5))

if symmetric is not None:
    m = mean_lost_s_hist(SYM_DIR, symmetric["perturbed_ids"], "")
    if m is not None:
        ax.plot(s_centers, m, color=COL["symmetric"], lw=2, label="Symmetric (mean)")
if independent is not None:
    m = mean_lost_s_hist(IND_DIR, independent["perturbed_ids"], "_indep")
    if m is not None:
        ax.plot(s_centers, m, color=COL["independent"], lw=2, label="Independent (mean)")

# Baseline lost-s (exact coils) — lives in the symmetric output/ dir, no suffix.
base_fpath = SYM_DIR / "lost_initial_boozer_0000.npy"
if base_fpath.exists():
    lost_b = np.load(base_fpath)
    if len(lost_b) > 0:
        counts, _ = np.histogram(lost_b[:, 0], bins=s_bins)
        ax.plot(s_centers, counts, color=COL["baseline"], lw=2.5, label="Baseline")

ax.set_xlabel("Boozer s (particle birth location)")
ax.set_ylabel("Number of lost particles (ensemble mean)")
ax.set_title("Birth location of lost particles: symmetric vs independent")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "compare_loss_vs_s.png", dpi=150)
plt.close(fig)
print("Saved  compare_loss_vs_s.png")


# ── Figure 4: mean |B·n|/|B| per run ───────────────────────────────────────────
def load_bn(directory, suffix):
    """Return (ids, means) for bn_stats files with the given suffix in `directory`."""
    if not directory.is_dir():
        return None, None
    pat = f"bn_stats{suffix}_*.npy" if suffix else "bn_stats_[0-9]*.npy"
    files = sorted(directory.glob(pat))
    ids, means = [], []
    for f in files:
        pid = int(f.stem.split("_")[-1])
        arr = np.load(f)
        ids.append(pid)
        means.append(arr[0])
    if not ids:
        return None, None
    return np.array(ids), np.array(means)

fig, ax = plt.subplots(figsize=(11, 4))
bar_w = 0.4

sym_ids, sym_bn = load_bn(SYM_DIR, "")
ind_ids, ind_bn = load_bn(IND_DIR, "_indep")

if sym_ids is not None:
    pert = sym_ids > 0
    ax.bar(sym_ids[pert] - bar_w/2, sym_bn[pert], width=bar_w,
           color=COL["symmetric"], label="Symmetric")
    if (sym_ids == 0).any():
        ax.axhline(sym_bn[sym_ids == 0][0], color=COL["baseline"], lw=2, ls="--",
                   label=f"Baseline ({sym_bn[sym_ids == 0][0]:.2e})")
if ind_ids is not None:
    pert = ind_ids > 0
    ax.bar(ind_ids[pert] + bar_w/2, ind_bn[pert], width=bar_w,
           color=COL["independent"], label="Independent")

ax.set_xlabel("Perturbation ID (RNG seed)")
ax.set_ylabel("mean |B·n|/|B|")
ax.set_yscale("log")
ax.set_title("Coil-to-surface flux quality: symmetric vs independent\n"
             "(larger value = coils deviate more from target LCFS)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "compare_bn_stats.png", dpi=150)
plt.close(fig)
print("Saved  compare_bn_stats.png")

print(f"\nAll comparison figures written to {OUT_DIR}/")
