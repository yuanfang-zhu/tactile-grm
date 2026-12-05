import tempfile
import unittest
from pathlib import Path
import torch
from transformers import AutoProcessor
from scripts.validation.smoke_test import make_fixture
from tactile_grm.config import load_project_paths
from tactile_grm.model import SENSOR_TOKENS
from tactile_grm.processing import GRMCollator, format_score, parse_score


class ScoreTests(unittest.TestCase):
    def test_roundtrip_and_invalid_outputs(self):
        for hop in (-1, -.123, 0, .456, 1):
            self.assertAlmostEqual(parse_score(format_score(hop)), hop)
        for text in ('<score>0%</score>', '<score>0.0%</score>', '<score>+0.0%</score>', '<score>-0.0%</score>'):
            self.assertEqual(parse_score(text), 0)
        for text in ('', '0.5', '<score>50%</score>', '<score>+101%</score>',
                     '<score>0.1%</score>', 'Explanation <score>+50.0%</score>', '<score>+nan%</score>'):
            with self.assertRaises(ValueError):
                parse_score(text)
        for hop in (float('nan'), float('inf'), 1.01):
            with self.assertRaises(ValueError):
                format_score(hop)


class ProcessorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            base = load_project_paths().model
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        if not base.exists():
            raise unittest.SkipTest('Integration tests require the installed RoboBrain processor')
        cls.processor = AutoProcessor.from_pretrained(base,local_files_only=True,use_fast=False,
                                                     min_pixels=1024,max_pixels=4096)
        cls.processor.tokenizer.add_special_tokens({'additional_special_tokens':SENSOR_TOKENS},
                                                   replace_additional_special_tokens=False)

    def test_four_images_assistant_mask_padding_and_no_target_leak(self):
        with tempfile.TemporaryDirectory() as directory:
            records = make_fixture(Path(directory))
            records.append(dict(records[0],task='Move it.',hop=-.25))
            for side in ('left','right'):
                self.processor.tokenizer.padding_side=side
                batch=GRMCollator(self.processor,directory)(records)
                self.assertEqual(batch['image_grid_thw'].shape,(8,3))
                for i,score in enumerate(('+50.0%','-25.0%')):
                    text=self.processor.tokenizer.decode(batch['labels'][i][batch['labels'][i].ne(-100)])
                    self.assertEqual(text,f'<score>{score}</score><|im_end|>')
                self.assertTrue(batch['labels'][batch['attention_mask'].eq(0)].eq(-100).all())
            self.processor.tokenizer.padding_side='right'
            collator=GRMCollator(self.processor,directory,mode='inference')
            a=collator([records[0]])
            b=collator([dict(records[0],hop=-1,phi_p=1,phi_q=0)])
            torch.testing.assert_close(a['input_ids'],b['input_ids'])
            self.assertNotIn('labels',a)
            text=self.processor.tokenizer.decode(a['input_ids'][0])
            self.assertLess(text.index('REFERENCE START'),text.index('REFERENCE END'))
            self.assertLess(text.index('REFERENCE END'),text.index('BEFORE ('))
            self.assertTrue(text.endswith('<|im_start|>assistant\n'))
            evaluation=GRMCollator(self.processor,directory,mode='evaluation')([records[0]])
            torch.testing.assert_close(evaluation['input_ids'],a['input_ids'])
            self.assertAlmostEqual(evaluation['target_hop'].item(),.5,places=5)
            vp=GRMCollator(self.processor,directory,use_tactile=False)(records[:1])
            self.assertFalse(vp['input_ids'].eq(self.processor.tokenizer.convert_tokens_to_ids(SENSOR_TOKENS[2])).any())
            del records[0]['s0_image']
            with self.assertRaisesRegex(ValueError,'reference image'):
                collator(records[:1])


if __name__ == '__main__':
    unittest.main()
