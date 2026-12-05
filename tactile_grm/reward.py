"""Trajectory inference following Robo-Dopamine's three state-pair modes.

Pair construction / independent incremental integration follow
Robo-Dopamine/examples/inference.py and eval/humantouch_x008_grm_ab.py.
Consistency checking and potential-based reward shaping are paper extensions,
not functionality present in that released inference example.
"""
import copy
import math


MODES = ("incremental", "forward", "backward")


def finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def incremental_delta(progress, hop):
    return (1.0 - progress) * hop if hop >= 0 else progress * hop


def validate_state(state):
    """Anchors used as BEFORE observations must include real sensor data."""
    required = {"images", "joints_3d", "detected", "force_values", "force_valid"}
    if not isinstance(state, dict) or not required <= state.keys():
        raise ValueError(f"A complete state requires {sorted(required)}")
    if "wrist_rotation_6d" not in state and "wrist_rotation_matrix" not in state:
        raise ValueError("State requires wrist rotation")
    if len(state["images"]) != 2:
        raise ValueError("State requires [head_left, head_right] images")


class GRMReward:
    """One fixed pair predictor, three queries per transition, reset per episode.

    predictor(records) returns dictionaries containing hop, generated_text,
    valid_score, error (see GRMPairPredictor). Invalid scores fail atomically:
    previous observation and progress are not advanced; callers can retry.
    """
    def __init__(self, predictor, *, fusion="mean", alpha=20.0, epsilon=1e-8,
                 gamma=0.99):
        if fusion not in ("mean", "consistency"):
            raise ValueError("fusion must be mean or consistency")
        self.predictor = predictor
        self.fusion = fusion
        self.alpha = finite(alpha, "alpha")
        self.epsilon = finite(epsilon, "epsilon")
        self.gamma = finite(gamma, "gamma")
        if self.alpha < 0 or self.epsilon <= 0 or not 0 <= self.gamma <= 1:
            raise ValueError("Require alpha >= 0, epsilon > 0, gamma in [0,1]")
        self.ready = False

    def reset(self, *, task, start, goal, s0_image=None, sm_image=None):
        validate_state(start)
        validate_state(goal)
        if not isinstance(task, str) or not task.strip() or "<|" in task:
            raise ValueError("task must be nonempty plain text")
        self.task = task
        self.start = copy.deepcopy(start)
        self.goal = copy.deepcopy(goal)
        self.previous = self.start
        self.s0_image = copy.deepcopy(start["images"][0] if s0_image is None else s0_image)
        self.sm_image = copy.deepcopy(goal["images"][0] if sm_image is None else sm_image)
        self.incremental_progress = 0.0
        self.progress = 0.0
        self.step_index = 0
        self.ready = True

    def step(self, current, *, task_reward=0.0, terminated=False, truncated=False):
        if not self.ready:
            raise RuntimeError("Call reset before starting a new episode")
        validate_state(current)
        task_reward = finite(task_reward, "task_reward")
        if not isinstance(terminated, bool) or not isinstance(truncated, bool):
            raise ValueError("terminated and truncated must be bools")
        current = copy.deepcopy(current)
        records = [dict(task=self.task, s0_image=self.s0_image, sm_image=self.sm_image,
                        p=before, q=current)
                   for before in (self.previous, self.start, self.goal)]
        predictions = self.predictor(records)
        if len(predictions) != 3:
            raise ValueError("Predictor must return exactly three ordered predictions")
        hops = []
        for mode, prediction in zip(MODES, predictions):
            if not prediction.get("valid_score", False) or prediction.get("hop") is None:
                raise ValueError(f"Invalid {mode} prediction: {prediction}")
            hop = finite(prediction["hop"], f"{mode} hop")
            if abs(hop) > 1:
                raise ValueError(f"{mode} hop outside [-1,1]")
            hops.append(hop)
        h_i, h_f, h_b = hops
        # Maintain an independent incremental trajectory, as in the reference
        # evaluation script. Do not feed the arithmetic mean back into this track.
        delta_i = incremental_delta(self.incremental_progress, h_i)
        phi_i = self.incremental_progress + delta_i
        phi_f, phi_b = h_f, 1.0 + h_b
        mean_progress = (phi_i + phi_f + phi_b) / 3.0
        bar = (phi_f + phi_b) / 2.0
        delta_norm = weight = consistency_delta = None
        if self.fusion == "consistency":
            denominator = bar + self.epsilon
            # Degenerate denominator is treated as maximal disagreement, rather
            # than crashing or emitting a nonfinite JSON number.
            delta_norm = abs(phi_b - phi_f) / abs(denominator) if denominator else None
            weight = (1.0 if self.alpha == 0 else
                      0.0 if delta_norm is None else
                      math.exp(-self.alpha * delta_norm * delta_norm))
            consistency_delta = incremental_delta(self.progress, h_i)
            progress = self.progress + weight / 2.0 * (bar - self.progress + consistency_delta)
        else:
            progress = mean_progress
        # True absorbing terminals have zero shaping potential. Time-limit
        # truncation retains its potential for algorithms that bootstrap.
        potential = 0.0 if terminated else progress
        shaping = self.gamma * potential - self.progress
        result = dict(step_index=self.step_index + 1, fusion=self.fusion,
                      predictions=dict(zip(MODES, predictions)),
                      phi_incremental=phi_i, phi_forward=phi_f, phi_backward=phi_b,
                      incremental_delta=delta_i, mean_progress=mean_progress,
                      anchor_mean=bar, delta_norm=delta_norm, consistency_weight=weight,
                      consistency_incremental_delta=consistency_delta,
                      previous_progress=self.progress, progress=progress,
                      progress_delta=progress - self.progress,
                      task_reward=task_reward, gamma=self.gamma,
                      reward_potential=potential, shaping_reward=shaping,
                      reward=task_reward + shaping, terminated=terminated, truncated=truncated)
        # Commit only after every prediction and calculation succeeds.
        self.previous = current
        self.incremental_progress = phi_i
        self.progress = progress
        self.step_index += 1
        self.ready = not (terminated or truncated)
        return result
