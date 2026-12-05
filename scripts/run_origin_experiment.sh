#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
modality="$1"
port="$2"
run_root="$3"
protocol="$4"
python_bin="$5"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NCCL_DEBUG=WARN
mkdir -p "$run_root"
for phase in 1 2; do
  extra=()
  if [[ "$phase" == 2 ]]; then
    extra=(--init-checkpoint "$(cat "$run_root/stage1/latest_checkpoint.txt")")
  fi
  "$python_bin" -m torch.distributed.run --nnodes=1 --nproc_per_node=4 \
    --master_addr=127.0.0.1 --master_port="$port" --module train.train_origin \
    --modality "$modality" --stage "$phase" \
    --manifest "$protocol/stage${phase}_train.parquet" \
    --val-manifest "$protocol/stage${phase}_val.parquet" \
    --output "$run_root/stage$phase" "${extra[@]}"
done
printf 'Both phases complete\n' > "$run_root/EXPERIMENT_COMPLETE"
