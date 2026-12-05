"""Reusable score-text checkpoint inference for pair and trajectory callers."""
import json
from pathlib import Path

import torch
from transformers import AutoProcessor

from .model import TactileGRM
from .processing import GRMCollator, parse_score


class GRMPairPredictor:
    def __init__(self, model, processor, *, data_root=".", device="cuda:0",
                 batch_size=1, max_new_tokens=32):
        if batch_size < 1 or max_new_tokens < 1:
            raise ValueError("batch_size and max_new_tokens must be positive")
        self.model = model.to(device).eval()
        self.processor = processor
        self.device = device
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.collator = GRMCollator(processor, data_root, **model.preprocessing_config,
                                    use_tactile=model.use_tactile, mode="inference")

    @classmethod
    def from_checkpoint(cls, checkpoint, *, model_path=None, **kwargs):
        checkpoint = Path(checkpoint)
        metadata = json.loads((checkpoint / "grm_config.json").read_text())
        if (metadata.get("format_version") != 4
                or metadata.get("backbone_model_type") != "qwen2_5_vl"
                or metadata.get("camera_view") != "head_left"):
            raise ValueError("Use a v4 monocular RoboBrain full-fine-tuning checkpoint")
        processor = AutoProcessor.from_pretrained(checkpoint / "processor", local_files_only=True,
                                                 use_fast=False)
        dtype = torch.bfloat16 if str(kwargs.get("device", "cuda:0")).startswith("cuda") else torch.float32
        model = TactileGRM.from_pretrained(model_path or metadata["base_model_path"], processor,
                                         use_tactile=metadata.get("use_tactile", True),
                                         dtype=dtype, local_files_only=True,
                                         attn_implementation="sdpa")
        model.load_checkpoint(checkpoint)
        return cls(model, processor, **kwargs)

    @torch.inference_mode()
    def __call__(self, records):
        results = []
        for offset in range(0, len(records), self.batch_size):
            group = records[offset:offset + self.batch_size]
            batch = {key: value.to(self.device) for key, value in self.collator(group).items()}
            tokens = self.model.generate(**batch, max_new_tokens=self.max_new_tokens)
            texts = self.processor.tokenizer.batch_decode(tokens, skip_special_tokens=True)
            if len(texts) != len(group):
                raise ValueError("Generated batch size differs from input batch size")
            for text in texts:
                try:
                    hop, error = parse_score(text), None
                except ValueError as exc:
                    hop, error = None, str(exc)
                results.append(dict(generated_text=text, hop=hop,
                                    valid_score=error is None, error=error))
        return results
