#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$project_root"
job_dir="${1:?usage: validate_downloaded_robobrain.sh DOWNLOAD_JOB_DIR [OUTPUT_DIR]}"
default_output="$(python3 -c 'import json; from pathlib import Path; c=json.load(open("configs/paths.local.json")); print(Path(c["experiment_root"])/"model-validation")')"
output_dir="${2:-$default_output}"
mkdir -p "$output_dir"
exec 8>"$output_dir/validation.lock"
flock -n 8 || exit 2
trap 'printf "%s\n" failed > "$output_dir/validation.status"' ERR
printf '%s\n' waiting_for_download > "$output_dir/validation.status"
while true; do
    download_status=$(cat "$job_dir/status")
    if [ "$download_status" = completed ]; then
        break
    fi
    if [ "$download_status" = failed ]; then
        printf '%s\n' download_failed > "$output_dir/validation.status"
        exit 1
    fi
    sleep 15
done
python_bin="${TACTILE_GRM_PYTHON:-$(python3 -c 'import json; print(json.load(open("configs/paths.local.json"))["python"])')}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0
printf '%s\n' verifying_weights > "$output_dir/validation.status"
"$python_bin" -m scripts.validation.verify_download --sha256 --report "$output_dir/download_report.json"
printf '%s\n' testing_3b_forward_backward > "$output_dir/validation.status"
"$python_bin" -m scripts.validation.smoke_test --fixture-dir tests/synthetic_fixture --report "$output_dir/smoke_report.json"
printf '%s\n' testing_checkpoint_reload > "$output_dir/validation.status"
"$python_bin" -m eval.predict_pairs --checkpoint tests/synthetic_fixture/stage2-checkpoint \
    --data tests/synthetic_fixture/pairs.jsonl --data-root tests/synthetic_fixture \
    --output tests/synthetic_fixture/reloaded_predictions.jsonl
"$python_bin" - "$output_dir/smoke_report.json" <<'PY'
import json
import sys
from pathlib import Path

report_path = Path(sys.argv[1])
report = json.loads(report_path.read_text())
predictions = [json.loads(line)["generated_text"] for line in Path(
    "tests/synthetic_fixture/reloaded_predictions.jsonl").read_text().splitlines()]
assert predictions == report["generated_text"], (predictions, report["generated_text"])
report["checkpoint_reload"] = "passed"
report_path.write_text(json.dumps(report, indent=2) + "\n")
print("RoboBrain 3B generation checkpoint reload verified")
PY
printf '%s\n' completed > "$output_dir/validation.status"
