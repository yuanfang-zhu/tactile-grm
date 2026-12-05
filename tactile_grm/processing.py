"""Explicit sensor conventions and multimodal batch construction."""
from pathlib import Path
import math
import re

import torch
from PIL import Image
from .model import SENSOR_TOKENS


def rotation_matrix_to_6d(rotation):
    """Concatenate the first two COLUMNS of R (camera <- wrist)."""
    rotation = torch.as_tensor(rotation, dtype=torch.float32)
    if rotation.shape[-2:] != (3, 3):
        raise ValueError("Expected rotation matrices [...,3,3]")
    return rotation[..., :, :2].transpose(-1, -2).flatten(-2)


def prepare_pose(joints, rotation_6d, detected, scale_m=0.5):
    joints = torch.as_tensor(joints, dtype=torch.float32)
    rotation = torch.as_tensor(rotation_6d, dtype=torch.float32)
    detected = torch.as_tensor(detected, dtype=torch.bool)
    if joints.shape[-3:] != (2, 21, 3) or rotation.shape != (*joints.shape[:-3], 2, 6):
        raise ValueError("Expected joints [...,2,21,3] and rotations [...,2,6]")
    if detected.shape != joints.shape[:-2] or scale_m <= 0:
        raise ValueError("Expected detected [...,2] and positive scale_m")
    relative = (joints - joints[..., :1, :]) / scale_m
    pose = torch.cat((relative.flatten(-2), rotation), dim=-1)
    pose = torch.where(detected[..., None], pose, torch.zeros_like(pose))
    if not torch.isfinite(pose).all():
        raise ValueError("Nonfinite pose for a detected hand")
    return pose.flatten(-2)  # left 69, right 69


def prepare_tactile(force, force_valid, force_scale_mn=1000.0):
    force = torch.as_tensor(force, dtype=torch.float32)
    valid = torch.as_tensor(force_valid, dtype=torch.bool)
    if force.shape[-3:] != (7, 2, 5) or valid.shape != force.shape[:-1]:
        raise ValueError("Expected force [...,7,2,5], validity [...,7,2]")
    if force_scale_mn <= 0:
        raise ValueError("force_scale_mn must be positive")
    force = torch.where(valid[..., None], force, torch.zeros_like(force))
    if not torch.isfinite(force).all():
        raise ValueError("Nonfinite force with force_valid=True")
    return (force / force_scale_mn).flatten(-2)  # [...,7,10], left then right


def tactile_window(force, valid, frame):
    """Offline centered +/-3 frames, repeat nearest boundary frame (and mask)."""
    force, valid = torch.as_tensor(force), torch.as_tensor(valid)
    if force.shape[0] == 0 or not 0 <= frame < force.shape[0] or valid.shape[0] != force.shape[0]:
        raise ValueError("Invalid frame/window source")
    indices = torch.arange(frame - 3, frame + 4).clamp(0, force.shape[0] - 1)
    return force[indices], valid[indices]


def hop_label(phi_p, phi_q):
    """Finite boundary definition: equal progress -> 0, including both endpoints."""
    p, q = torch.broadcast_tensors(torch.as_tensor(phi_p, dtype=torch.float32),
                                    torch.as_tensor(phi_q, dtype=torch.float32))
    if not torch.isfinite(p).all() or not torch.isfinite(q).all() or ((p < 0) | (p > 1) | (q < 0) | (q > 1)).any():
        raise ValueError("Progress must be finite in [0,1]")
    denominator = torch.where(q >= p, 1 - p, p)
    return torch.where(p == q, torch.zeros_like(p), (q - p) / denominator.clamp_min(1e-8))


def format_score(hop):
    hop = float(hop)
    if not math.isfinite(hop) or abs(hop) > 1:
        raise ValueError("hop must be finite in [-1,1]")
    percent = round(hop * 100, 1)
    return f"<score>{0.0 if percent == 0 else percent:+.1f}%</score>"


def parse_score(text):
    match = re.fullmatch(r"\s*<score>([+-]?(?:\d+(?:\.\d+)?))%</score>\s*", text)
    if not match:
        raise ValueError(f"Invalid generated score format: {text!r}")
    hop = float(match.group(1)) / 100
    if not math.isfinite(hop) or abs(hop) > 1:
        raise ValueError(f"Generated score outside [-100%,100%]: {text!r}")
    # Robo-Dopamine permits unsigned zero; nonzero scores still need a sign.
    if not match.group(1).startswith(("+", "-")) and hop != 0:
        raise ValueError(f"Nonzero generated score requires an explicit sign: {text!r}")
    return hop


class GRMCollator:
    """Pair format documented in README. No episode/frame index reaches the VLM."""
    def __init__(self, processor, data_root=".", pose_scale_m=0.5, force_scale_mn=1000.0,
                 use_tactile=True, mode="train"):
        self.processor = processor
        self.root = Path(data_root)
        self.pose_scale_m = pose_scale_m
        self.force_scale_mn = force_scale_mn
        self.use_tactile = use_tactile
        if mode not in ("train", "inference", "evaluation"):
            raise ValueError("mode must be train, inference, or evaluation")
        self.mode = mode

    def _image(self, value):
        if isinstance(value, Image.Image):
            return value.convert("RGB")
        with Image.open(self.root / value) as image:
            return image.convert("RGB")

    def _state(self, state):
        rotation = state.get("wrist_rotation_6d")
        if rotation is None:
            rotation = rotation_matrix_to_6d(state["wrist_rotation_matrix"])
        pose = prepare_pose(state["joints_3d"], rotation, state["detected"], self.pose_scale_m)
        tactile = prepare_tactile(state["force_values"], state["force_valid"], self.force_scale_mn)
        paths = state["images"]
        if len(paths) != 2:
            raise ValueError("Each state must supply head_left and head_right image paths")
        images = []
        for path in paths:
            if isinstance(path, Image.Image):
                images.append(path.convert("RGB"))
            else:
                with Image.open(self.root / path) as image:
                    images.append(image.convert("RGB"))
        return pose, tactile, images

    def __call__(self, records):
        texts, images, poses, touches, targets, answers = [], [], [], [], [], []
        for record in records:
            task = record["task"]
            if not isinstance(task, str) or not task.strip() or "<|" in task:
                raise ValueError("Task must be nonempty plain text without reserved token syntax")
            content = [{"type": "text", "text": "Task description: " + task + "\n"
                       "REFERENCE EXAMPLES (for visual anchoring only; not necessarily this run's actual START/END):"}]
            record_poses, record_touches = [], []
            for key, title in (("s0_image", "REFERENCE START — head_left image (task just starting)"),
                               ("sm_image", "REFERENCE END — head_left image (task fully completed)")):
                if key not in record:
                    raise ValueError(f"Missing required reference image: {key}")
                img = self._image(record[key])
                content.extend([{"type": "text", "text": title + ":"}, {"type": "image", "image": img}])
                images.append(img)
            for key, title in (("p", "BEFORE"), ("q", "AFTER")):
                pose, touch, state_images = self._state(record[key])
                record_poses.append(pose)
                record_touches.append(touch)
                content.append({"type": "text", "text": title + " (left view, right view):"})
                for img in state_images:
                    content.append({"type": "image", "image": img})
                images.extend(state_images)
                tokens = SENSOR_TOKENS if self.use_tactile else SENSOR_TOKENS[:2]
                content.append({"type": "text", "text": "".join(tokens)})
            content.append({"type": "text", "text":
                "Compare AFTER with BEFORE using the reference start/end images, pose and available tactile signals. "
                "Estimate the normalized task progress change (hop). For positive change, divide by progress "
                "remaining at BEFORE; for negative change, divide by progress already achieved at BEFORE. "
                "No change is 0%. Output ONLY <score>+NN.N%</score> or <score>-NN.N%</score>, "
                "with one decimal place, an explicit sign, and a value between -100.0% and +100.0%."})
            messages = [{"role": "user", "content": content}]
            target = record.get("hop")
            if target is None and "phi_p" in record and "phi_q" in record:
                target = hop_label(record["phi_p"], record["phi_q"]).item()
            if self.mode != "inference" and target is None:
                raise ValueError("Training/evaluation records require hop or phi_p and phi_q")
            if self.mode == "train":
                answer = format_score(target)
                messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
                answers.append(self.processor.tokenizer.encode(answer, add_special_tokens=False)
                               + [self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")])
            text = self.processor.apply_chat_template(messages, tokenize=False,
                                                     add_generation_prompt=self.mode != "train")
            texts.append(text)
            poses.append(torch.stack(record_poses))
            touches.append(torch.stack(record_touches))
            targets.append(target)
        batch = dict(self.processor(text=texts, images=images, padding=True, return_tensors="pt"))
        # Keep only model inputs; unsupported metadata should not be forwarded to decoder.
        batch = {key: value for key, value in batch.items()
                 if key in {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}}
        batch.update(pose=torch.stack(poses), tactile=torch.stack(touches))
        if self.mode == "train":
            labels = torch.full_like(batch["input_ids"], -100)
            # Locate the exact assistant suffix AFTER processor image-token expansion.
            # This avoids offsets based on unexpanded image placeholders or pad IDs.
            for row, answer_ids in enumerate(answers):
                visible = batch["attention_mask"][row].nonzero().flatten()
                ids = batch["input_ids"][row, visible].tolist()
                end_id = self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
                end = max(i for i, token in enumerate(ids) if token == end_id) + 1
                start = end - len(answer_ids)
                if start < 1 or ids[start:end] != answer_ids:
                    raise ValueError("Chat template answer boundary mismatch")
                indices = visible[start:end]
                labels[row, indices] = batch["input_ids"][row, indices]
            batch["labels"] = labels
        elif self.mode == "evaluation":
            for target in targets:
                format_score(target)
            batch["target_hop"] = torch.tensor(targets, dtype=torch.float32)
        return batch
