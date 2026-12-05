"""Integration check with the RoboBrain processor and optional actual 3B weights.

Synthetic inputs test software wiring, NOT tactile usefulness or reward accuracy.
"""
import argparse
import json
import tempfile
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, set_seed
from tactile_grm import TactileGRM, GRMCollator
from tactile_grm.config import load_project_paths
from tactile_grm.model import SENSOR_TOKENS


def make_fixture(root):
    for state in ("p", "q"):
        image = Image.new("RGB", (96, 64), (120, 130, 140))
        draw = ImageDraw.Draw(image)
        offset = 0 if state == "p" else 16
        draw.rectangle((10 + offset, 15, 30 + offset, 40), fill=(220, 50, 30))
        image.save(root / f"{state}_left.png")
    joints = torch.randn(2, 21, 3) * 0.04
    def state(key, force):
        return {"image": f"{key}_left.png",
                "joints_3d": joints.tolist(), "detected": [True, True],
                "wrist_rotation_matrix": torch.eye(3).repeat(2, 1, 1).tolist(),
                "force_values": (torch.ones(7, 2, 5) * force).tolist(),
                "force_valid": torch.ones(7, 2, dtype=torch.bool).tolist()}
    records = [{"task": "Pick up the red block and place it in the tray.",
                "s0_image": "p_left.png", "sm_image": "q_left.png",
                "p": state("p", 100), "q": state("q", 500), "phi_p": 0.2, "phi_q": 0.6}]
    (root / "pairs.jsonl").write_text(json.dumps(records[0]) + "\n")
    return records


def grad_summary(model):
    result = {}
    for name in ("pose_encoder", "tactile_encoder"):
        params = list(getattr(model, name).parameters())
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in params):
            raise RuntimeError(f"Missing or nonfinite gradient in {name}")
        norm = sum(p.grad.float().square().sum().item() for p in params) ** 0.5
        if norm == 0:
            raise RuntimeError(f"Zero gradient in {name}")
        result[name] = norm
    return result


def main():
    paths = load_project_paths()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(paths.model))
    parser.add_argument("--processor-only", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--report", default="smoke_report.json")
    parser.add_argument("--fixture-dir", help="Retain synthetic fixture and JSONL for CLI tests")
    args = parser.parse_args()
    set_seed(7)
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False,
                                             min_pixels=32 * 32, max_pixels=64 * 64)
    processor.tokenizer.add_special_tokens({"additional_special_tokens": SENSOR_TOKENS},
                                           replace_additional_special_tokens=False)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(args.fixture_dir or temporary)
        root.mkdir(parents=True, exist_ok=True)
        records = make_fixture(root)
        collator = GRMCollator(processor, root)
        batch = collator(records)
        ids = processor.tokenizer.convert_tokens_to_ids(SENSOR_TOKENS)
        assert all(batch["input_ids"].eq(token).sum().item() == 2 for token in ids)
        answer = processor.tokenizer.decode(batch['labels'][batch['labels'].ne(-100)])
        assert answer == '<score>+50.0%</score><|im_end|>', answer
        # Exercise variable lengths, padding, image order with the actual processor.
        second = dict(records[0], task="Move the block.")
        combined = collator(records + [second])
        assert combined["pose"].shape == (2, 2, 138)
        assert combined["image_grid_thw"].shape == (8, 3)
        inference = GRMCollator(processor,root,mode='inference')(records)
        assert 'labels' not in inference
        assert '<score>+50.0%</score>' not in processor.tokenizer.decode(inference['input_ids'][0])
        report = {"processor": "passed", "synthetic_inputs": True,
                  "batch_shapes": {k: list(v.shape) for k, v in batch.items()},
                  "sensor_token_ids": ids}
        if not args.processor_only:
            dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
            model = TactileGRM.from_pretrained(args.model, processor, dtype=dtype,
                                             local_files_only=True, attn_implementation="sdpa")
            from safetensors import safe_open
            weight_index = json.loads((Path(args.model) / "model.safetensors.index.json").read_text())["weight_map"]
            names = [("model.norm.weight", "language_model.norm.weight"),
                     ("visual.patch_embed.proj.weight", "visual.patch_embed.proj.weight"),
                     ("model.layers.0.self_attn.q_proj.weight",
                      "language_model.layers.0.self_attn.q_proj.weight")]
            for saved_name, loaded_name in names:
                with safe_open(Path(args.model) / weight_index[saved_name], framework="pt", device="cpu") as weights:
                    saved = weights.get_slice(saved_name)[:16]
                loaded = model.backbone.get_parameter(loaded_name)[:16].detach().cpu()
                torch.testing.assert_close(loaded, saved.to(loaded.dtype), rtol=0, atol=0)
            report["pretrained_weights_verified"] = [saved for saved, _ in names]
            model.to(args.device).train()
            model.backbone.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            batch = {key: value.to(args.device) for key, value in batch.items()}
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                          lr=1e-5, weight_decay=0.1)
            result = model(**batch)
            result.loss.backward()
            embedding = model.backbone.get_input_embeddings().weight
            assert embedding.grad is not None and embedding.grad.abs().sum() > 0
            assert all(p.grad is None for p in model.backbone.visual.parameters())
            assert all(p.grad is None for p in model.backbone.language_model.parameters()
                       if p is not embedding)
            report["stage1"] = {"loss": result.loss.item(),
                                "gradient_norms": grad_summary(model),
                                "text_embedding_gradient_norm": embedding.grad.float().norm().item(),
                                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            del optimizer
            model.save_checkpoint(root / "stage1-checkpoint", processor)
            model.configure_stage(2)
            model.train()
            result = model(**batch)
            result.loss.backward()
            vision_grads = [p.grad for p in model.backbone.visual.parameters()]
            language_grads = [p.grad for p in model.backbone.language_model.parameters()]
            assert all(g is not None and torch.isfinite(g).all() for g in vision_grads + language_grads)
            assert sum(g.abs().sum() for g in vision_grads) > 0
            assert sum(g.abs().sum() for g in language_grads) > 0
            report["stage2"] = {"loss": result.loss.item(), "gradient_norms": grad_summary(model),
                                "vision_gradient_norm": sum(g.float().square().sum() for g in vision_grads).sqrt().item(),
                                "language_gradient_norm": sum(g.float().square().sum() for g in language_grads).sqrt().item(),
                                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
            optimizer = torch.optim.AdamW([
                {"params": model.backbone.visual.parameters(), "lr": 5e-6},
                {"params": model.backbone.language_model.parameters(), "lr": 1e-5},
                {"params": list(model.pose_encoder.parameters()) + list(model.tactile_encoder.parameters()),
                 "lr": 1e-5},
            ], weight_decay=0.1)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            model.eval()
            with torch.no_grad():
                inference = {k:v.to(args.device) for k,v in inference.items()}
                report["generated_text"] = processor.tokenizer.batch_decode(
                    model.generate(**inference),skip_special_tokens=True)
            model.save_checkpoint(root / "stage2-checkpoint", processor)
            if args.device.startswith("cuda"):
                report["peak_gpu_allocated_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
