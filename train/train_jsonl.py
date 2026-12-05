"""Single-device architecture training entry point; no automatic long training jobs."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoProcessor, set_seed
from tactile_grm import TactileGRM, GRMCollator
from tactile_grm.config import load_project_paths
from tactile_grm.jsonl_data import JsonlPairs


def main():
    paths = load_project_paths()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(paths.model))
    parser.add_argument("--data", required=True)
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--init-checkpoint", help="Warm start model weights; optimizer/step start fresh")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--max-pixels", type=int, default=256 * 32 * 32)
    parser.add_argument("--pose-scale-m", type=float, default=0.5)
    parser.add_argument("--force-scale-mn", type=float, default=1000.0)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.grad_accum, args.save_every) < 1:
        parser.error("steps, batch-size, grad-accum and save-every must be positive")
    if args.stage == 2 and not args.init_checkpoint:
        parser.error("Stage 2 requires --init-checkpoint from Stage 1")
    set_seed(args.seed)
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True,
                                             max_pixels=args.max_pixels)
    model = TactileGRM.from_pretrained(args.model, processor, dtype=dtype,
                                     attn_implementation="sdpa", local_files_only=True)
    if args.init_checkpoint:
        model.load_checkpoint(args.init_checkpoint)
        requested = {"pose_scale_m": args.pose_scale_m, "force_scale_mn": args.force_scale_mn}
        if requested != model.preprocessing_config:
            raise ValueError("Sensor scales differ from the warm-start checkpoint")
    model.preprocessing_config = {"pose_scale_m": args.pose_scale_m, "force_scale_mn": args.force_scale_mn}
    model.configure_stage(args.stage, args.lora_rank)
    model.to(args.device)
    # Non-reentrant checkpointing preserves encoder gradients through a frozen decoder.
    model.backbone.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    loader = DataLoader(JsonlPairs(args.data), batch_size=args.batch_size, shuffle=True,
                        collate_fn=GRMCollator(processor, args.data_root, args.pose_scale_m,
                                               args.force_scale_mn), num_workers=0)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr or (1e-4 if args.stage == 1 else 2e-5))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "training_config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    print(json.dumps({"trainable_parameters": sum(p.numel() for p in parameters),
                      "stage": args.stage}), flush=True)
    model.train()
    iterator = iter(loader)
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        mean_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            batch = {key: value.to(args.device) for key, value in batch.items()}
            if "labels" not in batch:
                raise ValueError("Training records require hop or both phi_p and phi_q")
            result = model(**batch)
            if not torch.isfinite(result.loss):
                raise RuntimeError("Nonfinite training loss")
            (result.loss / args.grad_accum).backward()
            mean_loss += result.loss.item() / args.grad_accum
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        print(json.dumps({"step": step, "loss": mean_loss, "grad_norm": float(grad_norm)}), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            model.save_checkpoint(output / f"step-{step}", processor)


if __name__ == "__main__":
    main()
