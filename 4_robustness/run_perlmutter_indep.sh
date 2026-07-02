#!/bin/bash
#SBATCH --job-name=robust_indep
#SBATCH --account=m4680
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4          # one task per GPU
#SBATCH --gpus-per-task=1
#SBATCH --gpu-bind=none
#SBATCH --qos=regular
#SBATCH --time=01:00:00
#SBATCH --output=output_indep/slurm_indep_%A_%a.log
#SBATCH --array=0-11
# ^^^ Each array job uses all 4 GPUs on the node to run 4 perturbation IDs
#     in parallel.  Layout:
#
#   Array job  GPU 0        GPU 1        GPU 2        GPU 3
#   ---------  -----------  -----------  -----------  -----------
#       0      ID  0 (base) ID  1        ID  2        ID  3
#       1      ID  4        ID  5        ID  6        ID  7
#       2      ID  8        ID  9        ID  10       ID  11
#       3      ID  12       ID  13       ID  14       ID  15
#       4      ID  16       ID  17       ID  18       ID  19
#       5      ID  20       ID  21       ID  22       ID  23
#
#   6 nodes × 4 GPUs = 24 runs total (1 baseline + 23 perturbations).
#   Adjust --array=0-N to change ensemble size (covers 4*(N+1) runs).
#
# NOTE: this runs the INDEPENDENT per-coil perturbation variant (Version A):
#       the 40-coil set is built from 5 base shapes, each coil is perturbed
#       independently, and the field is built with NO symmetry (nfp=1,
#       stellsym=False, full torus in phi, full range in z).  Outputs go to a
#       SEPARATE directory, output_indep/, isolated from the symmetric results.
#
#       The no-symmetry field is ~8x larger than the symmetric one (full torus
#       + full z), so each run takes ~11 min (interpolant build ~5 min + trace
#       ~6 min) and uses more memory.  With 4 runs sharing a node the interpolant
#       builds compete for CPU, so --time is set to 01:00:00 for margin; watch
#       the first array task for out-of-memory and raise resources if needed.
#
#       Default mode is 'independent' (Version A).  The failed zero-symmetry
#       20-coil experiment ('nosymmetry') is NOT used here.
#
# Submit with:
#   mkdir -p output_indep
#   sbatch run_perlmutter_indep.sh

module load python
conda activate firm3d-simsopt

BASE=$(( SLURM_ARRAY_TASK_ID * 2 ))

for i in 0 1; do
    PID=$(( BASE + i ))
    CUDA_VISIBLE_DEVICES=$i python 1_trace_perturbed_independent.py --perturbation_id "$PID" &
done

# Wait for all 4 GPU jobs on this node to finish before SLURM releases it
wait
