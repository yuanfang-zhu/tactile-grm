import copy
import math
import unittest

from eval.predict_trajectory import episode_steps
from tactile_grm.reward import GRMReward


def state(name):
    return dict(images=[name + "_left.png", name + "_right.png"],
                joints_3d=[[[0.0] * 3 for _ in range(21)] for _ in range(2)],
                wrist_rotation_6d=[[1, 0, 0, 0, 1, 0]] * 2, detected=[True, True],
                force_values=[[[100.0] * 5 for _ in range(2)] for _ in range(7)],
                force_valid=[[True, True]] * 7)


def predictions(*hops):
    return [dict(hop=h, valid_score=True, error=None,
                 generated_text=f"<score>{h * 100:+.1f}%</score>") for h in hops]


class ScriptedPredictor:
    def __init__(self, batches):
        self.batches = iter(batches)
        self.calls = []

    def __call__(self, records):
        self.calls.append(copy.deepcopy(records))
        return next(self.batches)


class RewardTests(unittest.TestCase):
    def wrapper(self, batches, **kwargs):
        predictor = ScriptedPredictor(batches)
        wrapper = GRMReward(predictor, **kwargs)
        wrapper.reset(task="Place the block", start=state("start"), goal=state("goal"))
        return wrapper, predictor

    def test_pair_direction_full_sensors_and_fixed_prompt_references(self):
        wrapper, predictor = self.wrapper([predictions(.4, .4, -.6), predictions(.5, .7, -.3)])
        wrapper.step(state("one"))
        wrapper.step(state("two"))
        second = predictor.calls[1]
        self.assertEqual([x["p"]["images"][0] for x in second],
                         ["one_left.png", "start_left.png", "goal_left.png"])
        for pair in second:
            self.assertEqual(pair["q"], state("two"))
            self.assertEqual(pair["s0_image"], "start_left.png")
            self.assertEqual(pair["sm_image"], "goal_left.png")
            self.assertIn("force_values", pair["p"])
            self.assertNotIn("hop", pair)
        with self.assertRaises(ValueError):
            wrapper.reset(task="Task", start=state("start"), goal={"images": ["goal.png"]})

    def test_exact_progress_reconstruction_with_regression_and_boundaries(self):
        # Ground-truth global progress sequence: 0 -> .4 -> .7 -> .2 -> 0 -> 1 -> 1.
        sequence = [(0.4, .4), (.5, .7), (-5/7, .2), (-1, 0), (1, 1), (0, 1)]
        wrapper, _ = self.wrapper([predictions(h, p, p-1) for h, p in sequence])
        for index, (_, progress) in enumerate(sequence):
            row = wrapper.step(state(str(index)))
            for key in ("phi_incremental", "phi_forward", "phi_backward", "progress"):
                self.assertAlmostEqual(row[key], progress)

    def test_independent_incremental_track_matches_reference_script(self):
        wrapper, _ = self.wrapper([predictions(.4, .8, -.1), predictions(.5, .2, -.8)])
        first = wrapper.step(state("one"))
        self.assertAlmostEqual(first["progress"], .7)
        second = wrapper.step(state("two"))
        self.assertAlmostEqual(second["phi_incremental"], .7)
        self.assertAlmostEqual(second["progress"], 1.1 / 3)

    def test_consistency_uses_previous_fused_progress(self):
        wrapper, _ = self.wrapper([predictions(.4, .8, -.2), predictions(.5, .8, -.2)],
                                  fusion="consistency")
        first = wrapper.step(state("one"))
        self.assertAlmostEqual(first["progress"], .6)
        second = wrapper.step(state("two"))
        self.assertAlmostEqual(second["consistency_incremental_delta"], .2)
        self.assertAlmostEqual(second["progress"], .8)
        self.assertAlmostEqual(second["phi_incremental"], .7)

    def test_consistency_disagreement_suppresses_update_and_zero_is_finite(self):
        wrapper, _ = self.wrapper([predictions(.6, .2, -.2)], fusion="consistency")
        row = wrapper.step(state("one"))
        expected_weight = math.exp(-20 * (.6 / (.5 + 1e-8))**2)
        self.assertAlmostEqual(row["consistency_weight"], expected_weight)
        self.assertLess(row["progress"], 1e-10)
        zero, _ = self.wrapper([predictions(0, 0, -1)], fusion="consistency")
        self.assertEqual(zero.step(state("one"))["progress"], 0)
        no_weight, _ = self.wrapper([predictions(.6, .2, -.2)], fusion="consistency", alpha=0)
        self.assertAlmostEqual(no_weight.step(state("one"))["progress"], .55)

    def test_invalid_prediction_does_not_advance_any_state(self):
        bad = predictions(.4, .4, -.6)
        bad[1] = dict(hop=None, valid_score=False, error="bad output", generated_text="oops")
        wrapper, predictor = self.wrapper([bad, predictions(.4, .4, -.6)])
        with self.assertRaisesRegex(ValueError, "Invalid forward"):
            wrapper.step(state("one"))
        self.assertEqual(wrapper.progress, 0)
        self.assertEqual(wrapper.step_index, 0)
        self.assertEqual(wrapper.previous, state("start"))
        self.assertAlmostEqual(wrapper.step(state("one"))["progress"], .4)
        self.assertEqual(predictor.calls[0], predictor.calls[1])

    def test_terminal_pbrs_telescopes_and_reset_is_required(self):
        wrapper, _ = self.wrapper([predictions(.4, .4, -.6), predictions(1, 1, 0)], gamma=.9)
        first = wrapper.step(state("one"))
        last = wrapper.step(state("two"), task_reward=1, terminated=True)
        self.assertAlmostEqual(first["shaping_reward"], .36)
        self.assertAlmostEqual(last["shaping_reward"], -.4)
        self.assertAlmostEqual(first["shaping_reward"] + .9 * last["shaping_reward"], 0)
        self.assertAlmostEqual(last["reward"], .6)
        self.assertEqual(last["progress"], 1)
        self.assertEqual(last["reward_potential"], 0)
        with self.assertRaises(RuntimeError):
            wrapper.step(state("three"))
        wrapper.reset(task="New task", start=state("new"), goal=state("goal"))
        self.assertEqual(wrapper.progress, 0)
        self.assertEqual(wrapper.incremental_progress, 0)

    def test_truncation_retains_bootstrap_potential(self):
        wrapper, _ = self.wrapper([predictions(.4, .4, -.6)], gamma=.9)
        row = wrapper.step(state("one"), truncated=True)
        self.assertAlmostEqual(row["reward_potential"], .4)
        self.assertAlmostEqual(row["reward"], .36)
        self.assertFalse(wrapper.ready)

    def test_no_silent_clipping_or_invalid_hop_acceptance(self):
        wrapper, _ = self.wrapper([predictions(0, -.2, .2)])
        row = wrapper.step(state("one"))
        self.assertEqual(row["phi_forward"], -.2)
        self.assertEqual(row["phi_backward"], 1.2)
        for value in (float("nan"), float("inf"), 1.01):
            wrapper, _ = self.wrapper([predictions(value, 0, -1)])
            with self.assertRaises(ValueError):
                wrapper.step(state("one"))
            self.assertEqual(wrapper.step_index, 0)

    def test_episodes_reset_and_invalid_transition_metadata_is_rejected(self):
        wrapper = GRMReward(ScriptedPredictor([predictions(.4, .4, -.6)] * 2))
        episode = dict(episode_id="a", task="Place", goal=state("goal"),
                       states=[state("start"), state("one")], task_rewards=[1])
        for episode_id in ("a", "b"):
            episode["episode_id"] = episode_id
            row, = list(episode_steps(episode, wrapper))
            self.assertEqual(row["episode_id"], episode_id)
            self.assertEqual(row["previous_progress"], 0)
            self.assertEqual(row["step_index"], 1)
        for change in (dict(task_rewards=[]), dict(terminated=[1]), dict(task_rewards=[float("nan")])):
            with self.assertRaises(ValueError):
                list(episode_steps(dict(episode, **change), wrapper))
        with self.assertRaises(KeyError):
            list(episode_steps({k: v for k, v in episode.items() if k != "goal"}, wrapper))

    def test_configuration_validation(self):
        for kwargs in (dict(gamma=1.1), dict(alpha=-1), dict(epsilon=0),
                       dict(alpha=float("nan")), dict(fusion="unknown")):
            with self.assertRaises(ValueError):
                GRMReward(None, **kwargs)


if __name__ == "__main__":
    unittest.main()
