"""Small reusable datasets for JSONL pair training and evaluation."""
import json
from pathlib import Path

from torch.utils.data import Dataset


class JsonlPairs(Dataset):
    def __init__(self, path):
        self.path = Path(path)
        self.offsets = []
        with self.path.open("rb") as stream:
            while True:
                position = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(position)
        if not self.offsets:
            raise ValueError("Pair JSONL is empty")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())
