"""Evaluate V, VP and VPT on identical held-out pairs and one VPT checkpoint."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from tactile_grm.inference import GRMPairPredictor
from tactile_grm.origin_data import OriginPairs
from tactile_grm.processing import GRMCollator, parse_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    predictor = GRMPairPredictor.from_checkpoint(args.checkpoint, device=str(device))
    model = predictor.model
    data = OriginPairs(args.manifest, args.split, limit=args.limit)
    indices = range(rank, len(data), world)
    loader = DataLoader(Subset(data, indices), batch_size=args.batch_size, collate_fn=list)
    args.output.mkdir(parents=True, exist_ok=True)
    collators = {mode: GRMCollator(predictor.processor, **model.preprocessing_config,
                                 use_pose=mode != "v", use_tactile=mode == "vpt", mode="inference")
                 for mode in ("v", "vp", "vpt")}
    with (args.output / f"rank-{rank}.jsonl").open("w") as stream, torch.inference_mode():
        offset = 0
        for records in loader:
            ids = indices[offset:offset+len(records)]
            offset += len(records)
            for mode, collator in collators.items():
                model.use_pose, model.use_tactile = mode != "v", mode == "vpt"
                inputs = {k: v.to(device) for k, v in collator(records).items()}
                texts = predictor.processor.tokenizer.batch_decode(model.generate(**inputs), skip_special_tokens=True)
                for idx, rec, text in zip(ids, records, texts):
                    try:
                        predicted = parse_score(text)
                    except ValueError:
                        predicted = None
                    row = dict(mode=mode, index=idx, kind=data.table["kind"][idx].as_py(),
                               pair_id=data.table["pair_id"][idx].as_py(), target=rec["hop"],
                               prediction=predicted, text=text)
                    stream.write(json.dumps(row) + "\n")
    if world > 1:
        dist.barrier()
    if rank == 0:
        groups = defaultdict(lambda: [0, 0, 0., 0.])
        for shard in range(world):
            with (args.output / f"rank-{shard}.jsonl").open() as stream:
                for line in stream:
                    row = json.loads(line)
                    for scope in (row["kind"], "all"):
                        stats = groups[row["mode"], scope]
                        stats[0] += 1
                        if row["prediction"] is not None:
                            error = row["prediction"] - row["target"]
                            stats[1] += 1
                            stats[2] += abs(error)
                            stats[3] += error**2
        summary = {mode: {} for mode in collators}
        for (mode, kind), (total, valid, absolute, squared) in groups.items():
            summary[mode][kind] = dict(pairs=total, valid_rate=valid/total,
                                       mae=absolute/valid if valid else None,
                                       mse=squared/valid if valid else None)
        if any(summary[mode]["all"]["pairs"] != len(data) for mode in collators):
            raise RuntimeError("Incomplete evaluation")
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
