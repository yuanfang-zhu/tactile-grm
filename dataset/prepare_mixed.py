"""Sample one shared two-stage curriculum from the existing split pair tables."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from tactile_grm.config import load_project_paths
from tactile_grm.origin_data import BAD_ZERO, OriginPairs


PERCENT = dict(standard=20, cross_easy=25, cross_hard=10, mismatch_replace=15,
               mismatch_zero=15, mismatch_noise=0, hard_visual=15)
SIZES = dict(train=100_000, val=20_000, test=20_000)
PROTOCOL_NAME = "mixed_monocular_100k_v1"


def sample_rows(table, count, rng, cover_tasks=False):
    if len(table) < count:
        raise ValueError(f"Only {len(table)} eligible pairs for quota {count}")
    chosen = rng.choice(len(table), count, replace=False)
    if cover_tasks:
        tasks = table["task_index"].to_numpy()
        remaining = Counter(tasks[chosen])
        for missing in sorted(set(np.unique(tasks)) - set(remaining)):
            slot = next(i for i in rng.permutation(count) if remaining[tasks[chosen[i]]] > 1)
            remaining[tasks[chosen[slot]]] -= 1
            chosen[slot] = rng.choice(np.flatnonzero(tasks == missing))
            remaining[missing] += 1
    return table.take(pa.array(chosen))


def build(paths, output, seed):
    rng = np.random.default_rng(seed)
    assignments = json.loads((paths.origin_dataset / "split_definition.json").read_text())
    episodes = json.loads((paths.origin_dataset / "episodes.json").read_text())
    by_id = {e["episode_index"]: e for e in episodes}
    tasks = {e["task_index"] for e in episodes}
    used_recordings = set()
    for split in SIZES:
        recordings = {rid for eid in assignments[split] for rid in by_id[eid]["recording_ids"]}
        if used_recordings & recordings:
            raise ValueError("A recording is assigned to multiple splits")
        used_recordings.update(recordings)
    schema_chunks = {s: [] for s in SIZES}
    report = dict(seed=seed, percentages=PERCENT, model=str(paths.model), splits={})
    for kind, percent in PERCENT.items():
        if not percent:
            continue
        root = paths.origin_dataset if kind in ("standard", "cross_easy", "cross_hard") else paths.tactile_dataset
        source = ds.dataset(root / f"pairs_{kind}_split", format="parquet")
        for split, size in SIZES.items():
            eligible = ds.field("split") == split
            if kind == "cross_hard":
                eligible &= ds.field("before_stage") == ds.field("after_stage")
            if kind == "mismatch_zero":
                eligible &= ~ds.field("pair_id").isin(sorted(BAD_ZERO))
            table = source.to_table(filter=eligible)
            selected = sample_rows(table, size * percent // 100, rng, kind == "cross_easy")
            if set(selected["pair_type"].unique().to_pylist()) != {kind}:
                raise ValueError(f"Inconsistent pair type in {kind}")
            if len(selected["pair_id"].unique()) != len(selected):
                raise ValueError(f"Duplicate pair IDs in {split}/{kind}")
            if kind in ("mismatch_replace", "mismatch_zero"):
                for row in selected.select(["before_synthetic", "after_synthetic", "target_episode_id",
                        "target_frame", "before_episode_id", "before_frame", "after_episode_id",
                        "after_frame", "donor_episode_id", "donor_frame"]).to_pylist():
                    side = "before" if row["before_synthetic"] else "after"
                    if (row["before_synthetic"] == row["after_synthetic"] or
                            row["target_episode_id"] != row[f"{side}_episode_id"] or
                            row["target_frame"] != row[f"{side}_frame"]):
                        raise ValueError("Synthetic endpoint disagrees with target")
                    if kind == "mismatch_replace" and not 0 <= row["donor_frame"] < by_id[row["donor_episode_id"]]["n_frames"]:
                        raise ValueError("Invalid donor frame")
            schema_chunks[split].append(selected.append_column("kind", selected["pair_type"]))
            print(split, kind, len(selected), flush=True)
    all_keys = set()
    for split, chunks in schema_chunks.items():
        table = pa.concat_tables(chunks, promote_options="default")
        table = table.take(pa.array(rng.permutation(len(table))))
        keys = set(zip(table["kind"].to_pylist(), table["pair_id"].to_pylist()))
        if all_keys & keys or len(keys) != SIZES[split]:
            raise ValueError(f"Overlapping or duplicate pairs in {split}")
        all_keys.update(keys)
        file = output / f"{split}.parquet"
        pq.write_table(table, file, compression="zstd")
        OriginPairs(file, split, dataset_root=paths.origin_dataset)
        easy = next(chunk for chunk in chunks if chunk["kind"][0].as_py() == "cross_easy")
        easy_tasks = set(easy["task_index"].unique().to_pylist())
        report["splits"][split] = dict(rows=len(table), counts=dict(Counter(table["kind"].to_pylist())),
            tasks=len(table["task_index"].unique()), easy_tasks=len(easy_tasks),
            missing_easy_tasks=sorted(tasks - easy_tasks), sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    (output / "protocol.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    paths = load_project_paths()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=paths.origin_dataset / PROTOCOL_NAME)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / "manifest"
        staging.mkdir()
        build(paths, staging, args.seed)
        staging.rename(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
