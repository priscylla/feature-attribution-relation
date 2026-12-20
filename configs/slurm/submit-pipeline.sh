#!/bin/bash
# PRINTS (never submits) the Slurm submission chain of an experiment: one array per stage,
# each released by `afterok` on the previous one (ADR-015). Review, then run the printed
# commands yourself once the benchmark is authorised.
#   configs/slurm/submit-pipeline.sh CONFIG [STORE]
# Array sizes and memory are suggestions; check `uv run farel pipeline plan --config CONFIG`.
set -euo pipefail
CONFIG=${1:?usage: submit-pipeline.sh CONFIG [STORE]}
STORE=${2:-artifacts}
T=configs/slurm/pipeline-stage-array.sbatch
# stage:array size:memory
STAGES="data:4:8G train:64:2G select:8:1G evaluate:32:4G background:4:1G attribute:256:4G
vector_diagnostics:32:2G agreements:64:4G analysis_runs:32:4G analysis:1:8G"
echo "mkdir -p logs"
prev=""
for s in $STAGES; do
  IFS=: read -r stage n mem <<<"$s"
  dep=${prev:+--dependency=afterok:\$$prev}
  var=jid_${stage}
  echo "$var=\$(sbatch --parsable --job-name=farel-$stage --array=0-$((n-1)) --mem=$mem $dep \\"
  echo "    --export=ALL,CONFIG=$CONFIG,STORE=$STORE,STAGE=$stage,N=$n $T)"
  prev=$var
done
