#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run_root="$1"
protocol="$2"
python_bin="$3"
ddp=("$python_bin" -m torch.distributed.run --standalone --nproc-per-node=8 --module)
shared=(--modality vpt --manifest "$protocol/train.parquet" --val-manifest "$protocol/val.parquet"
        --global-batch-size 512 --workers 2 --eval-every 100)
"${ddp[@]}" train.train_origin --stage 1 "${shared[@]}" --batch-size 4 --output "$run_root/stage1"
"${ddp[@]}" train.train_origin --stage 2 "${shared[@]}" --batch-size 2 --max-hours 18 \
    --init-checkpoint "$(cat "$run_root/stage1/best_checkpoint.txt")" --output "$run_root/stage2"
"${ddp[@]}" eval.mixed_ablation --checkpoint "$(cat "$run_root/stage2/best_checkpoint.txt")" \
    --manifest "$protocol/test.parquet" --output "$run_root/test_ablation"
touch "$run_root/EXPERIMENT_COMPLETE"
