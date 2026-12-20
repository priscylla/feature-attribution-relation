#!/bin/bash
# TEMPLATE (M7, ADR-015): one Slurm array job per stage, sharded with `--shard i/n`.
# Not executed by the project yet; the full benchmark needs separate authorisation.
#
# Submit the stages in order, each depending on the previous array, e.g.:
#   jid=$(sbatch --parsable --array=0-15 --export=STAGE=attribute,N=16 configs/slurm/pipeline-stage-array.sbatch)
#   sbatch --dependency=afterok:$jid --array=0-3 --export=STAGE=vector_diagnostics,N=4 ...
# Re-submitting a stage resumes it: complete artifacts are reused, interrupted ones rebuilt.
# Check progress (dry run, no execution): uv run farel pipeline plan --config "$CONFIG"
#
#SBATCH --job-name=farel-%x
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G            # KernelSHAP at d = 500: about 3.5 GB (see `farel pipeline plan`)
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
: "${CONFIG:?set CONFIG (experiment YAML)}" "${STAGE:?set STAGE}" "${N:?set N (array size)}"
STORE=${STORE:-artifacts}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run farel pipeline run --config "$CONFIG" --store "$STORE" --stages "$STAGE" \
    --shard "${SLURM_ARRAY_TASK_ID}/${N}" --workers 0 --threads 1 --keep-going
