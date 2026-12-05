import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from tactile_grm.model import TactileGRM
from tactile_grm.processing import prepare_pose, prepare_tactile, rotation_matrix_to_6d, hop_label, tactile_window


def tiny_model():
    config = Qwen2_5_VLConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
        rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]},
        vision_config={"depth": 3, "hidden_size": 32, "intermediate_size": 64,
                       "num_heads": 4, "out_hidden_size": 64, "patch_size": 2,
                       "temporal_patch_size": 1, "spatial_merge_size": 2,
                       "window_size": 8, "fullatt_block_indexes": [0, 1, 2],
                       "tokens_per_second": 2},
        image_token_id=90, video_token_id=91, vision_start_token_id=88, vision_end_token_id=89,
    )
    config._attn_implementation = "eager"
    return TactileGRM(Qwen2_5_VLForConditionalGeneration(config), [101, 102, 103])


def fixture():
    image = [88, 90, 90, 90, 90, 89]
    state = image + [101, 102, 103]
    ids = torch.tensor([[5] + image + image + state + [6] + state + [20, 21, 80]])
    labels = torch.full_like(ids, -100)
    labels[:, -3:] = ids[:, -3:]
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
            "pose": torch.randn(1, 2, 138), "tactile": torch.randn(1, 2, 7, 10),
            "pixel_values": torch.randn(4 * 16, 12),
            "image_grid_thw": torch.tensor([[1, 4, 4]] * 4), "labels": labels}


def last_logits(model, batch):
    result = model(**batch, return_logits=True).logits
    last = torch.arange(batch['input_ids'].shape[1])[None].expand_as(batch['input_ids'])
    last = last.masked_fill(~batch['attention_mask'].bool(), -1).max(1).values
    return result[torch.arange(len(last)), last]


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_published_conditional_checkpoint_loads_exact_pretrained_weights(self):
        native = Qwen2_5_VLForConditionalGeneration(tiny_model().backbone.config)
        class Tokenizer:
            def add_special_tokens(self, *args, **kwargs):
                return 0
            def convert_tokens_to_ids(self, tokens):
                return [101, 102, 103]
            def __len__(self):
                return 128
        with tempfile.TemporaryDirectory() as directory:
            native.save_pretrained(directory)
            loaded = TactileGRM.from_pretrained(
                directory, SimpleNamespace(tokenizer=Tokenizer()), local_files_only=True)
            expected = native.model.state_dict()
            self.assertEqual(set(expected), set(loaded.backbone.state_dict()))
            for key, tensor in loaded.backbone.state_dict().items():
                torch.testing.assert_close(tensor, expected[key], rtol=0, atol=0, msg=key)
            torch.testing.assert_close(loaded.lm_head.weight, native.lm_head.weight, rtol=0, atol=0)

    def test_stage1_trains_text_embedding_and_sensors_only(self):
        model, batch = tiny_model(), fixture()
        model.train()
        self.assertFalse(model.backbone.training)
        output = model(**batch)
        self.assertIsNone(output.logits)
        self.assertTrue(torch.isfinite(output.loss))
        self.assertFalse(hasattr(model, 'regression_head'))
        output.loss.backward()
        for module in (model.pose_encoder, model.tactile_encoder):
            grads = [p.grad for p in module.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0)
        embedding = model.backbone.get_input_embeddings().weight
        self.assertIsNotNone(embedding.grad)
        self.assertGreater(embedding.grad.abs().sum(), 0)
        self.assertTrue(all(p.grad is None for p in model.backbone.visual.parameters()))
        self.assertTrue(all(p.grad is None for p in model.backbone.language_model.parameters()
                            if p is not embedding))

    def test_left_and_right_padding_and_batch(self):
        model, batch = tiny_model().eval(), fixture()
        with torch.no_grad():
            expected = last_logits(model, batch)
            for side in ("left", "right"):
                padded = {k: v.clone() for k, v in batch.items()}
                padding = (4, 0) if side == "left" else (0, 4)
                for key in ("input_ids", "attention_mask"):
                    padded[key] = torch.nn.functional.pad(padded[key], padding)
                padded['labels'] = torch.nn.functional.pad(padded['labels'], padding, value=-100)
                torch.testing.assert_close(last_logits(model,padded), expected, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(model(**padded).loss, model(**batch).loss)
            combined = {k: v.repeat((2,) + (1,) * (v.ndim - 1)) for k, v in batch.items()}
            torch.testing.assert_close(last_logits(model,combined), expected.repeat(2,1), atol=1e-6, rtol=1e-5)

    def test_sensor_and_vision_effect(self):
        model, batch = tiny_model().eval(), fixture()
        with torch.no_grad():
            base = last_logits(model,batch)
            for key in ("pose", "tactile", "pixel_values"):
                changed = dict(batch)
                changed[key] = batch[key] + 3
                self.assertGreater((last_logits(model,changed) - base).abs().max().item(), 1e-8)

    def test_stage2_full_finetuning_and_checkpoint_roundtrip(self):
        model, batch = tiny_model(), fixture()
        model.configure_stage(2)
        model.train()
        self.assertTrue(model.backbone.visual.training)
        self.assertTrue(model.backbone.language_model.training)
        model(**batch).loss.backward()
        trained = [(n, p) for n, p in model.backbone.named_parameters() if p.requires_grad]
        self.assertTrue(trained)
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for _, p in trained))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in model.backbone.visual.parameters()))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        optimizer.step()
        model.eval()
        with tempfile.TemporaryDirectory() as directory:
            model.save_checkpoint(directory)
            self.assertTrue((Path(directory) / "full_model" / "config.json").exists())
            restored = tiny_model()
            restored.load_checkpoint(directory)
            self.assertEqual(restored.stage, 2)
            restored.eval()
            with torch.no_grad():
                torch.testing.assert_close(last_logits(restored,batch), last_logits(model,batch))

    def test_stage1_checkpoint_restores_text_embedding_and_sensors(self):
        model, batch = tiny_model(), fixture()
        model(**batch).loss.backward()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        optimizer.step()
        expected_embedding = model.backbone.get_input_embeddings().weight.detach().clone()
        expected_pose = copy.deepcopy(model.pose_encoder.state_dict())
        with tempfile.TemporaryDirectory() as directory:
            model.save_checkpoint(directory)
            restored = tiny_model()
            metadata = restored.load_checkpoint(directory)
            self.assertEqual(metadata["stage"], 1)
            torch.testing.assert_close(restored.backbone.get_input_embeddings().weight,
                                       expected_embedding)
            for key, value in restored.pose_encoder.state_dict().items():
                torch.testing.assert_close(value, expected_pose[key])

    def test_checkpointing_preserves_sensor_gradients(self):
        model, batch = tiny_model(), fixture()
        model.backbone.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        model(**batch).loss.backward()
        self.assertGreater(model.tactile_encoder.proj.weight.grad.abs().sum(), 0)

    def test_validation(self):
        model, batch = tiny_model(), fixture()
        index = batch['input_ids'][0].eq(101).nonzero()[0,0]
        batch["input_ids"][0, index] = 1  # remove one pose placeholder
        with self.assertRaises(ValueError):
            model(**batch)

    def test_stage2_sensor_warm_start_keeps_original_word_weights(self):
        model = tiny_model()
        with tempfile.TemporaryDirectory() as directory:
            model.save_checkpoint(directory)
            fresh = tiny_model()
            initial = fresh.backbone.get_input_embeddings().weight.detach().clone()
            fresh.load_checkpoint(directory, sensors_only=True)
            torch.testing.assert_close(initial, fresh.backbone.get_input_embeddings().weight)
            for old, new in zip(model.tactile_encoder.parameters(), fresh.tactile_encoder.parameters()):
                torch.testing.assert_close(old, new)

    def test_visual_only_generation_ignores_both_sensor_streams(self):
        model, batch = tiny_model().eval(), fixture()
        model.use_pose = model.use_tactile = False
        keep = ~torch.isin(batch['input_ids'][0], torch.tensor(model.sensor_token_ids))
        batch.pop('labels')
        for key in ('input_ids', 'attention_mask'):
            batch[key] = batch[key][:, keep]
        expected = model.generate(**batch, max_new_tokens=2)
        batch['pose'] += 100
        batch['tactile'] -= 100
        torch.testing.assert_close(expected, model.generate(**batch, max_new_tokens=2))

    def test_baseline_has_no_tactile_token_or_gradient_or_output_effect(self):
        model,batch=tiny_model(),fixture()
        model.use_tactile=False
        model.configure_stage(1)
        keep=batch['input_ids'][0].ne(103)
        batch['input_ids']=batch['input_ids'][:,keep]
        batch['attention_mask']=batch['attention_mask'][:,keep]
        batch['labels']=batch['labels'][:,keep]
        original=model(**batch)
        original.loss.backward()
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.tactile_encoder.parameters()))
        self.assertGreater(model.pose_encoder.net[1].weight.grad.abs().sum(),0)
        with torch.no_grad():
            changed=dict(batch,tactile=batch['tactile']+100)
            torch.testing.assert_close(last_logits(model,batch),last_logits(model,changed),rtol=0,atol=0)
        with tempfile.TemporaryDirectory() as directory:
            model.save_checkpoint(directory)
            with self.assertRaisesRegex(ValueError,'modality'):
                tiny_model().load_checkpoint(directory)

    def test_cached_generation_matches_full_recomputation_with_padding(self):
        model, batch = tiny_model().eval(), fixture()
        batch.pop('labels')
        expected = []
        recomputed = copy.deepcopy(batch)
        with torch.no_grad():
            for _ in range(4):
                token = last_logits(model, recomputed).argmax(-1)
                expected.append(token)
                recomputed['input_ids'] = torch.cat((recomputed['input_ids'],token[:,None]),1)
                recomputed['attention_mask'] = torch.cat((recomputed['attention_mask'],torch.ones_like(token[:,None])),1)
        expected = torch.stack(expected,1)
        for padding in ((0,0),(4,0),(0,4)):
            padded = dict(batch)
            for key in ('input_ids','attention_mask'):
                padded[key] = torch.nn.functional.pad(batch[key],padding)
            torch.testing.assert_close(model.generate(**padded,max_new_tokens=4,eos_token_id=[]),expected)
        eos = int(expected[0,0])
        self.assertEqual(model.generate(**batch,max_new_tokens=4,eos_token_id=eos).shape[1],1)
        # Unequal prompt lengths in one batch must match individual decoding.
        short = dict(batch)
        short['input_ids'] = short['input_ids'][:, :-2]
        short['attention_mask'] = short['attention_mask'][:, :-2]
        combined = {}
        for key,value in batch.items():
            second = short[key]
            if key in ('input_ids','attention_mask'):
                second = torch.nn.functional.pad(second,(0,2))
            combined[key] = torch.cat((value,second),0)
        actual=model.generate(**combined,max_new_tokens=4,eos_token_id=[])
        torch.testing.assert_close(actual[0],expected[0])
        torch.testing.assert_close(actual[1],model.generate(**short,max_new_tokens=4,eos_token_id=[])[0])

    def test_assistant_only_shifted_cross_entropy(self):
        model,batch=tiny_model(),fixture()
        result=model(**batch,return_logits=True)
        expected=torch.nn.functional.cross_entropy(result.logits[:,:-1].flatten(0,1),
                                                   batch['labels'][:,1:].flatten(),ignore_index=-100)
        torch.testing.assert_close(result.loss,expected)

    def test_legacy_checkpoint_rejected(self):
        import json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'grm_config.json').write_text(json.dumps({'format_version':1}))
            with self.assertRaisesRegex(ValueError,'Legacy or non-RoboBrain'):
                tiny_model().load_checkpoint(directory)


class SensorTests(unittest.TestCase):
    def test_pose_translation_invariance_and_missing_hand(self):
        joints = torch.randn(2, 21, 3)
        rotation = rotation_matrix_to_6d(torch.eye(3).repeat(2, 1, 1))
        pose = prepare_pose(joints, rotation, [True, True])
        shifted = prepare_pose(joints + torch.tensor([2.0, -1.0, 3.0]), rotation, [True, True])
        torch.testing.assert_close(pose, shifted)
        joints[1] = float("nan")
        masked = prepare_pose(joints, rotation, [True, False])
        self.assertTrue(masked[69:].eq(0).all())
        torch.testing.assert_close(rotation[0], torch.tensor([1., 0., 0., 0., 1., 0.]))

    def test_per_hand_force_valid_and_boundaries(self):
        force = torch.ones(7, 2, 5) * 1000
        valid = torch.ones(7, 2, dtype=torch.bool)
        valid[3, 0] = False
        force[3, 0] = float("nan")
        touch = prepare_tactile(force, valid)
        self.assertTrue(touch[3, :5].eq(0).all())
        self.assertTrue(touch[3, 5:].eq(1).all())
        window, masks = tactile_window(torch.arange(2), torch.tensor([True, False]), 0)
        torch.testing.assert_close(window, torch.tensor([0, 0, 0, 0, 1, 1, 1]))
        self.assertEqual(masks.tolist(), [True, True, True, True, False, False, False])

    def test_hop_endpoint_conventions(self):
        torch.testing.assert_close(hop_label([0., 1., 0., 1., .2, .8], [0., 1., 1., 0., .6, .4]),
                                   torch.tensor([0., 0., 1., -1., .5, -.5]))


if __name__ == "__main__":
    unittest.main()
