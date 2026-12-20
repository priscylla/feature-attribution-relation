#!/bin/bash
# TEMPLATE (M7, ADR-015): one Slurm array job per stage, sharded with `--shard i/n`.
# Not executed by the project: the full benchmark needs separate authorisation.
# Generate the dependent submission chain (printed, never submitted) with
#   configs/slurm/submit-pipeline.sh
#
# Required environment (sbatch --export=...):
#   CONFIG  experiment YAML          STAGE  one planner stage (farel pipeline run --help)
#   N       array size (shards)      STORE  artifact store on a SHARED filesystem (default
#                                           artifacts); atomic rename requires that every
#                                           artifact directory of a stage is on one filesystem
# Optional: UV_CACHE_DIR (shared, writable), FAREL_THREADS (default 1).
#
# Exit codes (also the shard's Slurm state): 0 the shard's assigned work is complete or the
# shard is empty; 1 an assigned task failed or is blocked, or selected work cannot resolve
# (an upstream stage is incomplete); 3 waiting on work outside the shard (does not occur
# when stages are submitted in order with afterok); 130 interrupted. `afterok` therefore
# releases the next stage only when every shard of this stage exited 0. N may exceed the
# number of tasks: surplus shards are empty and exit 0. A failed array can be resubmitted
# as is: complete artifacts are reused, interrupted ones rebuilt.
#
# Job name and log names are set by the submitter: sbatch --job-name=farel-$STAGE ...
# Create the log directory first: mkdir -p logs
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G            # per-stage hint from `farel pipeline plan` (est_peak_mem_gb)
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
: "${CONFIG:?set CONFIG (experiment YAML)}" "${STAGE:?set STAGE}" "${N:?set N (array size)}"
: "${SLURM_ARRAY_TASK_ID:?submit as an array job (sbatch --array=0-$((N-1)))}"
STORE=${STORE:-artifacts}
THREADS=${FAREL_THREADS:-1}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
       VECLIB_MAXIMUM_THREADS=$THREADS NUMEXPR_NUM_THREADS=$THREADS

uv run farel pipeline run --config "$CONFIG" --store "$STORE" --stages "$STAGE" \
    --shard "${SLURM_ARRAY_TASK_ID}/${N}" --workers 0 --threads "$THREADS" --keep-going
