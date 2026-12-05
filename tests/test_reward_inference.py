"""Real RoboBrain processor + scripted generation tests; no claim of accuracy."""
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoProcessor

from scripts.validation.smoke_test import make_fixture
from tactile_grm.config import load_project_paths
from tactile_grm.inference import GRMPairPredictor
from tactile_grm.model import SENSOR_TOKENS
from tactile_grm.reward import GRMReward


class ScriptedModel(torch.nn.Module):
    preprocessing_config = {}
    use_tactile = True

    def __init__(self, tokenizer, texts):
        super().__init__()
        self.tokenizer = tokenizer
        self.texts = iter(texts)
        self.batches = []

    def generate(self, **batch):
        self.batches.append(batch)
        self.assert_inference(batch)
        texts = [next(self.texts) for _ in batch["input_ids"]]
        return self.tokenizer(texts, padding=True, return_tensors="pt")["input_ids"]

    @staticmethod
    def assert_inference(batch):
        assert "labels" not in batch and "target_hop" not in batch


class RewardInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            base = load_project_paths().model
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        if not base.exists():
            raise unittest.SkipTest("Integration requires the installed RoboBrain processor")
        cls.processor = AutoProcessor.from_pretrained(base, local_files_only=True, use_fast=False,
                                                      min_pixels=1024, max_pixels=4096)
        cls.processor.tokenizer.add_special_tokens({"additional_special_tokens": SENSOR_TOKENS},
                                                   replace_additional_special_tokens=False)

    def test_three_pairs_keep_modalities_order_across_batch_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            record, = make_fixture(Path(directory))
            for batch_size in (1, 2, 3):
                model = ScriptedModel(self.processor.tokenizer,
                                      ["<score>+50.0%</score>"] * 2 + ["<score>-50.0%</score>"])
                predictor = GRMPairPredictor(model, self.processor, data_root=directory,
                                             device="cpu", batch_size=batch_size)
                reward = GRMReward(predictor)
                reward.reset(task=record["task"], start=record["p"], goal=record["q"])
                result = reward.step(record["q"])
                self.assertAlmostEqual(result["progress"], .5)
                self.assertEqual(sum(len(b["image_grid_thw"]) for b in model.batches), 12)
                touches = torch.cat([b["tactile"] for b in model.batches])
                torch.testing.assert_close(touches[:, 0, 0, 0], torch.tensor([.1, .1, .5]))
                torch.testing.assert_close(touches[:, 1, 0, 0], torch.tensor([.5, .5, .5]))
                self.assertFalse(model.training)

    def test_malformed_generated_text_remains_invalid_and_blocks_reward(self):
        with tempfile.TemporaryDirectory() as directory:
            record, = make_fixture(Path(directory))
            texts = ["<score>+50.0%</score>", "oops", "<score>-50.0%</score>"]
            model = ScriptedModel(self.processor.tokenizer, texts)
            predictor = GRMPairPredictor(model, self.processor, data_root=directory,
                                         device="cpu", batch_size=3)
            reward = GRMReward(predictor)
            reward.reset(task=record["task"], start=record["p"], goal=record["q"])
            with self.assertRaisesRegex(ValueError, "Invalid forward"):
                reward.step(record["q"])
            self.assertEqual(reward.step_index, 0)


if __name__ == "__main__":
    unittest.main()
