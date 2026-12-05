"""Generate score text and parse hop; invalid generations are explicit nulls."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoProcessor
from tactile_grm import TactileGRM, GRMCollator
from tactile_grm.jsonl_data import JsonlPairs
from tactile_grm.processing import parse_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", help="Optional relocated base model directory")
    parser.add_argument("--data", required=True)
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    metadata = json.loads((checkpoint / "grm_config.json").read_text())
    if (metadata.get("format_version") != 4
            or metadata.get("backbone_model_type") != "qwen2_5_vl"
            or metadata.get("camera_view") != "head_left"):
        raise ValueError("Use a v4 monocular RoboBrain full-fine-tuning checkpoint")
    processor = AutoProcessor.from_pretrained(checkpoint / "processor", local_files_only=True,
                                             use_fast=False)
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = TactileGRM.from_pretrained(args.model or metadata["base_model_path"], processor,
                                     use_tactile=metadata.get("use_tactile", True),
                                     dtype=dtype, local_files_only=True, attn_implementation="sdpa")
    model.load_checkpoint(checkpoint)
    model.to(args.device).eval()
    loader = DataLoader(JsonlPairs(args.data), batch_size=args.batch_size, shuffle=False,
                        collate_fn=GRMCollator(processor, args.data_root, **model.preprocessing_config,
                                              use_tactile=model.use_tactile, mode="inference"))
    index = 0
    with Path(args.output).open("w") as output, torch.no_grad():
        for batch in loader:
            batch = {key: value.to(args.device) for key, value in batch.items()}
            tokens = model.generate(**batch, max_new_tokens=args.max_new_tokens)
            for text in processor.tokenizer.batch_decode(tokens, skip_special_tokens=True):
                try:
                    score, error = parse_score(text), None
                except ValueError as exc:
                    score, error = None, str(exc)
                output.write(json.dumps({"pair_index": index, "generated_text": text,
                                         "hop": score, "valid_score": error is None, "error": error}) + "\n")
                index += 1


if __name__ == "__main__":
    main()
