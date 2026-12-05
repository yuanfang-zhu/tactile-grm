"""Launch one eight-GPU VPT run on the shared mixed-pair manifests."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

from dataset.prepare_mixed import PERCENT, PROTOCOL_NAME, SIZES
from tactile_grm.config import PROJECT_ROOT, load_project_paths


def main():
    paths = load_project_paths()
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "smoke1", "smoke2"))
    parser.add_argument("--output", type=Path,
                        default=paths.experiment_root / "mixed_monocular_100k_8gpu")
    args = parser.parse_args()
    protocol = paths.origin_dataset / PROTOCOL_NAME
    report = json.loads((protocol / "protocol.json").read_text())
    for split, size in SIZES.items():
        info = report["splits"][split]
        digest = hashlib.sha256((protocol / f"{split}.parquet").read_bytes()).hexdigest()
        expected = {k: p*size//100 for k, p in PERCENT.items() if p}
        if info["counts"] != expected or info["sha256"] != digest:
            raise ValueError(f"Manifest failed verification: {split}")
    if args.mode == "train":
        output = args.output
        command = ["bash", str(PROJECT_ROOT / "scripts/run_origin_experiment.sh"),
                   str(output), str(protocol), str(paths.python)]
    else:
        stage = int(args.mode[-1])
        output = args.output / "smoke" / f"stage{stage}"
        command = [str(paths.python), "-m", "torch.distributed.run", "--standalone",
                   "--nproc-per-node=8", "--module", "train.train_origin", "--stage", str(stage),
                   "--modality", "vpt", "--manifest", str(protocol / "train.parquet"),
                   "--val-manifest", str(protocol / "val.parquet"), "--output", str(output),
                   "--limit", "32", "--workers", "0", "--global-batch-size", "16",
                   "--batch-size", "2", "--max-steps", "1", "--min-steps", "1",
                   "--eval-every", "1", "--val-loss-samples", "8", "--generation-eval-samples", "8"]
        if stage == 2:
            command += ["--init-checkpoint", (output.parent / "stage1/best_checkpoint.txt").read_text().strip()]
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7", TOKENIZERS_PARALLELISM="false",
               HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (output / "console.log").open("x") as stream:
        proc = subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    record = dict(pid=proc.pid, command=command, gpu_ids=list(range(8)), protocol=str(protocol),
                  started_utc=datetime.now(timezone.utc).isoformat())
    (output / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
