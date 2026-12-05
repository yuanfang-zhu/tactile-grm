"""Anchored Qwen3-VL reward model with the pretrained vocabulary output head."""
from dataclasses import dataclass
from pathlib import Path
import json

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3VLForConditionalGeneration
from transformers.utils import ModelOutput

SENSOR_TOKENS = ["<|pose_0|>", "<|pose_1|>", "<|tactile|>"]


class PoseEncoder(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(138), nn.Linear(138, 512), nn.GELU(),
                                 nn.Linear(512, 2 * hidden_size))
        self.hidden_size = hidden_size

    def forward(self, x):
        return self.net(x).reshape(*x.shape[:-1], 2, self.hidden_size)


class TactileEncoder(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(10, 32, 3, padding=1), nn.GELU(),
                                  nn.Conv1d(32, 64, 3, padding=1), nn.GELU())
        self.proj = nn.Linear(7 * 64, hidden_size)

    def forward(self, x):
        prefix = x.shape[:-2]
        x = x.reshape(-1, 7, 10).transpose(1, 2)
        return self.proj(self.conv(x).flatten(1)).reshape(*prefix, 1, -1)


@dataclass
class GRMOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None


class TactileGRM(nn.Module):
    def __init__(self, full_model, sensor_token_ids, base_model_path=None, use_tactile=True):
        super().__init__()
        if len(sensor_token_ids) != 3 or len(set(sensor_token_ids)) != 3:
            raise ValueError("Three distinct sensor token IDs are required")
        self.backbone = full_model.model
        self.lm_head = full_model.lm_head
        self.eos_token_id = full_model.generation_config.eos_token_id
        self.use_tactile = use_tactile
        self.sensor_token_ids = list(sensor_token_ids)
        self.base_model_path = str(base_model_path) if base_model_path else None
        self.preprocessing_config = {"pose_scale_m": 0.5, "force_scale_mn": 1000.0}
        hidden = self.backbone.config.text_config.hidden_size
        self.pose_encoder = PoseEncoder(hidden)
        self.tactile_encoder = TactileEncoder(hidden)
        self.stage = 1
        self.lora_rank = None
        self.configure_stage(1)

    @classmethod
    def from_pretrained(cls, model_path, processor, use_tactile=True, **kwargs):
        processor.tokenizer.add_special_tokens({"additional_special_tokens": SENSOR_TOKENS},
                                               replace_additional_special_tokens=False)
        # The published checkpoint has `model.*` keys. In Transformers 4.57,
        # Qwen3VLModel has an empty base_model_prefix and cannot strip these.
        # Keep the original pretrained vocabulary head for score-text generation.
        full_model, info = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, output_loading_info=True, **kwargs)
        if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Pretrained checkpoint did not load exactly: {info}")
        if len(processor.tokenizer) > full_model.get_input_embeddings().num_embeddings:
            # Reproducible frozen extra rows across compact checkpoint reloads.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                full_model.resize_token_embeddings(len(processor.tokenizer), mean_resizing=False)
        ids = processor.tokenizer.convert_tokens_to_ids(SENSOR_TOKENS)
        return cls(full_model, ids, model_path, use_tactile=use_tactile)

    def configure_stage(self, stage, lora_rank=16):
        if stage not in (1, 2):
            raise ValueError("stage must be 1 or 2")
        if stage == 1 and self.lora_rank is not None:
            raise ValueError("Create a fresh model to return to stage 1 after adding LoRA")
        self.backbone.requires_grad_(False)
        self.lm_head.requires_grad_(False)
        if stage == 2:
            from peft import LoraConfig, get_peft_model
            if self.lora_rank is None:
                # Only the text decoder gets adapters; vision and embeddings stay frozen.
                self.backbone.language_model = get_peft_model(
                    self.backbone.language_model,
                    LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank,
                               lora_dropout=0.05, bias="none",
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
                )
                self.lora_rank = lora_rank
            elif self.lora_rank != lora_rank:
                raise ValueError("Cannot change rank of an existing adapter")
            for name, param in self.backbone.language_model.named_parameters():
                param.requires_grad_("lora_" in name)
        for module in (self.pose_encoder, self.tactile_encoder):
            module.requires_grad_(True)
        self.tactile_encoder.requires_grad_(self.use_tactile)
        self.stage = stage
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.visual.eval()
        if self.stage == 1:
            self.backbone.eval()
            # Frozen parameters still permit training mode for checkpointed autograd.
            # Qwen3-VL's pretrained text attention dropout is zero.
            self.backbone.language_model.train(mode)
        return self

    def _encode(self, input_ids, attention_mask, pose, tactile,
                pixel_values=None, image_grid_thw=None):
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("Expected input_ids and attention_mask [B,L]")
        batch = input_ids.shape[0]
        if pose.shape != (batch, 2, 138) or tactile.shape != (batch, 2, 7, 10):
            raise ValueError("Expected pose [B,2,138], tactile [B,2,7,10]; state order p,q")
        if not attention_mask.any(dim=1).all():
            raise ValueError("Every sample must contain at least one visible token")
        if not torch.isfinite(pose).all() or not torch.isfinite(tactile).all():
            raise ValueError("Nonfinite preprocessed sensor input")
        embeddings = self.backbone.get_input_embeddings()(input_ids)
        sensor_dtype = next(self.pose_encoder.parameters()).dtype
        sensor_device = next(self.pose_encoder.parameters()).device
        poses = self.pose_encoder(pose.to(device=sensor_device, dtype=sensor_dtype))
        touches = (self.tactile_encoder(tactile.to(device=sensor_device, dtype=sensor_dtype))
                   if self.use_tactile else None)
        # Each placeholder occurs once per state, in p then q order.
        for index, token_id in enumerate(self.sensor_token_ids):
            mask = input_ids.eq(token_id) & attention_mask.bool()
            if index == 2 and not self.use_tactile:
                if mask.any():
                    raise ValueError("Baseline input must not contain tactile placeholders")
                continue
            if not mask.sum(1).eq(2).all():
                raise ValueError(f"Sensor token {token_id} must appear exactly twice per sample")
            values = poses[:, :, index] if index < 2 else touches[:, :, 0]
            embeddings = embeddings.masked_scatter(
                mask.unsqueeze(-1).expand_as(embeddings),
                values.to(device=embeddings.device, dtype=embeddings.dtype).reshape(-1),
            )

        visual_mask, deepstack = None, None
        if pixel_values is not None:
            if image_grid_thw is None:
                raise ValueError("Images require image_grid_thw")
            # Visual encoder is frozen in BOTH stages; no gradient into pixels needed.
            with torch.no_grad():
                features, deepstack = self.backbone.get_image_features(pixel_values, image_grid_thw)
            features = torch.cat(features, dim=0).to(embeddings.device, embeddings.dtype)
            image_mask, _ = self.backbone.get_placeholder_mask(
                input_ids, inputs_embeds=embeddings, image_features=features)
            embeddings = embeddings.masked_scatter(image_mask, features)
            visual_mask = image_mask[..., 0]
            deepstack = [x.to(embeddings.device, embeddings.dtype) for x in deepstack]
        elif input_ids.eq(self.backbone.config.image_token_id).any():
            raise ValueError("Image placeholders supplied without pixel_values")

        # Compute MRoPE from ORIGINAL IDs, including inserted sensor placeholders.
        positions, rope_deltas = self.backbone.get_rope_index(
            input_ids, image_grid_thw=image_grid_thw, attention_mask=attention_mask)
        return embeddings, positions, rope_deltas, visual_mask, deepstack

    def forward(self, input_ids, attention_mask, pose, tactile,
                pixel_values=None, image_grid_thw=None, labels=None, return_logits=False):
        embeddings, positions, _, visual_mask, deepstack = self._encode(
            input_ids, attention_mask, pose, tactile, pixel_values, image_grid_thw)
        # Do NOT put the frozen decoder in no_grad: gradients must reach sensor encoders.
        output = self.backbone.language_model(
            inputs_embeds=embeddings, attention_mask=attention_mask,
            position_ids=positions, visual_pos_masks=visual_mask,
            deepstack_visual_embeds=deepstack, use_cache=False, return_dict=True,
        )
        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape or labels.dtype != torch.long:
                raise ValueError("Expected assistant token labels [B,L], with -100 outside the answer")
            targets = labels[:, 1:].to(output.last_hidden_state.device)
            selected = targets.ne(-100)
            if not selected.any() or (labels.ne(-100) & ~attention_mask.bool()).any():
                raise ValueError("Labels must supervise answer tokens and never padding")
            # Only answer positions need vocabulary logits during SFT.
            logits = self.lm_head(output.last_hidden_state[:, :-1][selected])
            loss = F.cross_entropy(logits.float(), targets[selected])
        logits = self.lm_head(output.last_hidden_state) if return_logits or labels is None else None
        return GRMOutput(loss=loss, logits=logits)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, pose, tactile, pixel_values=None,
                 image_grid_thw=None, max_new_tokens=32, eos_token_id=None):
        """Greedy continuation IDs only; prefill sensors/DeepStack once, then use KV cache.

        Accepts either padding side. Targets are deliberately not accepted here.
        """
        if self.training:
            raise ValueError("Call model.eval() before generation")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        # Canonical left padding makes the last prefill position valid for every row.
        packed_ids = torch.zeros_like(input_ids)
        packed_mask = torch.zeros_like(attention_mask)
        for row in range(input_ids.shape[0]):
            visible = input_ids[row, attention_mask[row].bool()]
            if not visible.numel():
                raise ValueError("Empty generation prompt")
            packed_ids[row, -visible.numel():] = visible
            packed_mask[row, -visible.numel():] = 1
        input_ids, attention_mask = packed_ids, packed_mask
        embeddings, positions, deltas, visual_mask, deepstack = self._encode(
            input_ids, attention_mask, pose, tactile, pixel_values, image_grid_thw)
        output = self.backbone.language_model(
            inputs_embeds=embeddings, attention_mask=attention_mask, position_ids=positions,
            visual_pos_masks=visual_mask, deepstack_visual_embeds=deepstack,
            use_cache=True, return_dict=True)
        eos = self.eos_token_id if eos_token_id is None else eos_token_id
        eos = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        generated = []
        for step in range(max_new_tokens):
            token = self.lm_head(output.last_hidden_state[:, -1]).argmax(-1)
            token = torch.where(finished, torch.full_like(token, eos[0] if eos else 0), token)
            generated.append(token)
            if eos:
                finished |= torch.isin(token, torch.tensor(eos, device=token.device))
            if finished.all() or step + 1 == max_new_tokens:
                break
            attention_mask = torch.cat((attention_mask, (~finished).long()[:, None]), dim=1)
            position = input_ids.shape[1] + step + deltas
            position = position.unsqueeze(0).expand(3, -1, -1)
            output = self.backbone.language_model(
                inputs_embeds=self.backbone.get_input_embeddings()(token[:, None]),
                attention_mask=attention_mask, position_ids=position,
                past_key_values=output.past_key_values, use_cache=True, return_dict=True)
        return torch.stack(generated, dim=1)

    def save_checkpoint(self, directory, processor=None):
        """Small checkpoint: sensors + optional LoRA; pretrained LM head stays in base."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        state = {name: module.state_dict() for name, module in (
            ("pose_encoder", self.pose_encoder), ("tactile_encoder", self.tactile_encoder))}
        torch.save(state, path / "sensors.pt")
        meta = {"base_model_path": self.base_model_path, "sensor_token_ids": self.sensor_token_ids,
                "stage": self.stage, "lora_rank": self.lora_rank, "format_version": 2,
                "output_mode": "score_text", "prompt_version": "anchored_head_left_v1",
                "preprocessing": self.preprocessing_config, "use_tactile": self.use_tactile}
        (path / "grm_config.json").write_text(json.dumps(meta, indent=2) + "\n")
        if self.lora_rank is not None:
            self.backbone.language_model.save_pretrained(path / "lora")
        if processor is not None:
            processor.save_pretrained(path / "processor")

    def load_checkpoint(self, directory):
        path = Path(directory)
        meta = json.loads((path / "grm_config.json").read_text())
        if meta.get("format_version") != 2 or meta.get("output_mode") != "score_text":
            raise ValueError("Legacy regression checkpoint is incompatible; train a new anchored score-text model")
        if meta.get("use_tactile", True) != self.use_tactile:
            raise ValueError("Checkpoint modality differs from model")
        if meta["sensor_token_ids"] != self.sensor_token_ids:
            raise ValueError("Checkpoint tokenizer sensor IDs differ")
        self.preprocessing_config = meta.get("preprocessing", self.preprocessing_config)
        state = torch.load(path / "sensors.pt", map_location="cpu", weights_only=True)
        for name, values in state.items():
            getattr(self, name).load_state_dict(values)
        if meta["lora_rank"] is not None:
            from peft import PeftModel
            if self.lora_rank is not None:
                raise ValueError("Load LoRA checkpoint into a fresh stage-1 model")
            self.backbone.language_model = PeftModel.from_pretrained(
                self.backbone.language_model, path / "lora", is_trainable=True)
            self.lora_rank = meta["lora_rank"]
            self.configure_stage(2, self.lora_rank)
        return meta
