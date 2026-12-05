"""Single-device architecture training entry point; no automatic long training jobs."""
import argparse
import json
import math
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
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--global-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--vision-lr", type=float, default=5e-6)
    parser.add_argument("--language-lr", type=float, default=1e-5)
    parser.add_argument("--sensor-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-pixels", type=int, default=256 * 32 * 32)
    parser.add_argument("--pose-scale-m", type=float, default=0.5)
    parser.add_argument("--force-scale-mn", type=float, default=1000.0)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.steps = args.steps or (1000 if args.stage == 1 else 3000)
    if args.grad_accum is None:
        if args.global_batch_size % args.batch_size:
            parser.error("--batch-size must divide --global-batch-size")
        args.grad_accum = args.global_batch_size // args.batch_size
    if min(args.steps, args.batch_size, args.grad_accum, args.global_batch_size) < 1:
        parser.error("steps and batch sizes must be positive")
    if args.batch_size * args.grad_accum != args.global_batch_size:
        parser.error("--grad-accum must produce the requested global batch size")
    if args.save_every < 0 or not 0 <= args.warmup_ratio < 1:
        parser.error("--save-every must be nonnegative and --warmup-ratio must be in [0,1)")
    if args.stage == 2 and not args.init_checkpoint:
        parser.error("Stage 2 requires --init-checkpoint from Stage 1")
    set_seed(args.seed)
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False,
                                             max_pixels=args.max_pixels)
    model = TactileGRM.from_pretrained(args.model, processor, dtype=dtype,
                                     attn_implementation="sdpa", local_files_only=True)
    if args.init_checkpoint:
        metadata = model.load_checkpoint(args.init_checkpoint, sensors_only=args.stage == 2)
        if args.stage == 2 and metadata["stage"] != 1:
            raise ValueError("Stage 2 must initialize from a Stage 1 checkpoint")
        requested = {"pose_scale_m": args.pose_scale_m, "force_scale_mn": args.force_scale_mn}
        if requested != model.preprocessing_config:
            raise ValueError("Sensor scales differ from the warm-start checkpoint")
    model.preprocessing_config = {"pose_scale_m": args.pose_scale_m, "force_scale_mn": args.force_scale_mn}
    model.configure_stage(args.stage)
    model.to(args.device)
    # Non-reentrant checkpointing preserves encoder gradients through a frozen decoder.
    model.backbone.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    loader = DataLoader(JsonlPairs(args.data), batch_size=args.batch_size, shuffle=True,
                        collate_fn=GRMCollator(processor, args.data_root, args.pose_scale_m,
                                               args.force_scale_mn), num_workers=0)
    seen = set()
    def collect(*modules):
        values = []
        for module in modules:
            for parameter in module.parameters():
                if parameter.requires_grad and id(parameter) not in seen:
                    seen.add(id(parameter))
                    values.append(parameter)
        return values
    groups = []
    if args.stage == 1:
        stage1_lr = args.lr or 1e-5
        definitions = [
            ("text_embedding", collect(model.backbone.get_input_embeddings(), model.lm_head), stage1_lr),
            ("sensors", collect(model.pose_encoder, model.tactile_encoder), stage1_lr),
        ]
    else:
        definitions = [
            ("vision", collect(model.backbone.visual), args.vision_lr),
            ("language", collect(model.backbone.language_model, model.lm_head), args.language_lr),
            ("sensors", collect(model.pose_encoder, model.tactile_encoder), args.sensor_lr),
        ]
    for name, parameters, learning_rate in definitions:
        if parameters:
            groups.append({"params": parameters, "lr": learning_rate, "name": name})
    parameters = [parameter for group in groups for parameter in group["params"]]
    if {id(p) for p in parameters} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError("Optimizer parameter groups do not cover trainable parameters exactly once")
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    default_warmup = 50 if args.stage == 1 else math.ceil(args.warmup_ratio * args.steps)
    warmup = (args.warmup_steps if args.warmup_steps is not None else
              min(default_warmup, max(0, args.steps - 1)))
    if not 0 <= warmup < args.steps:
        parser.error("Warmup must be in [0, steps)")
    def lr_factor(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        if args.stage == 1:
            return 1.0
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) /
                                    max(1, args.steps - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "training_config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    print(json.dumps({"trainable_parameters": sum(p.numel() for p in parameters),
                      "stage": args.stage,
                      "parameter_groups": {group["name"]: lr for group, lr in
                                           zip(groups, scheduler.base_lrs)},
                      "warmup_steps": warmup}), flush=True)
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
        scheduler.step()
        print(json.dumps({"step": step, "loss": mean_loss, "grad_norm": float(grad_norm),
                          "learning_rates": {group["name"]: lr for group, lr in
                                             zip(groups, scheduler.get_last_lr())}}), flush=True)
        if (args.save_every and step % args.save_every == 0) or step == args.steps:
            model.save_checkpoint(output / f"step-{step}", processor)


if __name__ == "__main__":
    main()
