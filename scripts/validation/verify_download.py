"""Check full safetensors shard structure against the published weight index."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
from tactile_grm.config import load_project_paths


def main():
    paths = load_project_paths()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(paths.model))
    parser.add_argument("--report", default="download_report.json")
    parser.add_argument("--sha256", action="store_true")
    args = parser.parse_args()
    root = Path(args.model)
    if list(root.glob("*.incomplete")):
        raise RuntimeError("Download still contains incomplete files")
    index = json.loads((root / "model.safetensors.index.json").read_text())
    config = json.loads((root / "config.json").read_text())
    assert config["model_type"] == "qwen2_5_vl"
    assert config["architectures"] == ["Qwen2_5_VLForConditionalGeneration"]
    assert config["hidden_size"] == 2048
    assert config["vision_config"]["out_hidden_size"] == 2048
    found, shards = set(), []
    for filename in sorted(set(index["weight_map"].values())):
        path = root / filename
        with path.open("rb") as stream:
            header_bytes = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < header_bytes < 100_000_000:
                raise RuntimeError(f"Invalid header length: {filename}")
            header = json.loads(stream.read(header_bytes))
        tensors = {name: value for name, value in header.items() if name != "__metadata__"}
        ranges = sorted(value["data_offsets"] for value in tensors.values())
        previous = 0
        for start, end in ranges:
            assert start == previous and end >= start, filename
            previous = end
        assert previous + 8 + header_bytes == path.stat().st_size, filename
        for name in tensors:
            assert name not in found and index["weight_map"][name] == filename, name
            found.add(name)
        record = {"name": filename, "size_bytes": path.stat().st_size, "tensor_count": len(tensors)}
        if args.sha256:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
                    digest.update(block)
            record["sha256"] = digest.hexdigest()
        shards.append(record)
    assert found == set(index["weight_map"])
    for filename in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.json"):
        assert (root / filename).is_file(), filename
    report = {"status": "verified", "model": str(root), "model_type": config["model_type"],
              "text_hidden_size": 2048, "shards": shards, "total_tensors": len(found),
              "total_weight_file_bytes": sum(item["size_bytes"] for item in shards)}
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
