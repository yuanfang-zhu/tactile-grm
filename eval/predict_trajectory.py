"""Generate three-way GRM progress and potential-based rewards for JSONL episodes."""
import argparse
import json
from pathlib import Path

from tactile_grm.inference import GRMPairPredictor
from tactile_grm.reward import GRMReward, finite, validate_state


def episode_steps(episode, reward_model):
    episode_id = episode["episode_id"]
    states = episode["states"]
    if len(states) < 2:
        raise ValueError("Episode requires at least two ordered states")
    for state in states:
        validate_state(state)
    count = len(states) - 1
    rewards = episode.get("task_rewards", [0.0] * count)
    terminated = episode.get("terminated", [False] * count)
    truncated = episode.get("truncated", [False] * count)
    if any(len(values) != count for values in (rewards, terminated, truncated)):
        raise ValueError("task_rewards/terminated/truncated require one value per transition")
    for value in rewards:
        finite(value, "task_reward")
    if any(not isinstance(flag, bool) for flag in terminated + truncated):
        raise ValueError("Termination flags must be JSON booleans")
    if any(terminated[:-1]) or any(truncated[:-1]):
        raise ValueError("Episode cannot contain transitions after termination/truncation")
    # An explicit successful reference is mandatory: never infer a goal from
    # the last observation of a rollout, which may itself have failed.
    reward_model.reset(task=episode["task"], start=states[0], goal=episode["goal"],
                       s0_image=episode.get("s0_image"), sm_image=episode.get("sm_image"))
    for i, current in enumerate(states[1:]):
        result = reward_model.step(current, task_reward=rewards[i],
                                   terminated=terminated[i], truncated=truncated[i])
        result["episode_id"] = episode_id
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", help="Optional relocated base model directory")
    parser.add_argument("--data", required=True, help="JSONL: one full trajectory per line")
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1, help="Pair queries per GPU batch")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--fusion", choices=("mean", "consistency"), default="mean")
    parser.add_argument("--alpha", type=float, default=20.0, help="Consistency sensitivity only")
    parser.add_argument("--gamma", type=float, default=0.99, help="Match the policy discount")
    args = parser.parse_args()
    if Path(args.data).resolve() == Path(args.output).resolve():
        parser.error("Input and output must be different files")
    # Validate numerical configuration before loading the large model.
    reward_model = GRMReward(None, fusion=args.fusion, alpha=args.alpha, gamma=args.gamma)
    reward_model.predictor = GRMPairPredictor.from_checkpoint(
        args.checkpoint, model_path=args.model, data_root=args.data_root, device=args.device,
        batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
    with Path(args.data).open() as source, Path(args.output).open("w") as output:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                episode = json.loads(line)
                for row in episode_steps(episode, reward_model):
                    output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    output.flush()
            except (ValueError, KeyError, RuntimeError) as exc:
                raise RuntimeError(f"Trajectory input line {line_number}: {exc}") from exc


if __name__ == "__main__":
    main()
