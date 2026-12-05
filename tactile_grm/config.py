"""Project paths loaded from a local JSON file and environment overrides."""
from dataclasses import dataclass
import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "paths.local.json"


@dataclass(frozen=True)
class ProjectPaths:
    model: Path
    origin_dataset: Path
    tactile_dataset: Path
    experiment_root: Path
    python: Path

    @property
    def protocol(self):
        return self.origin_dataset / "training_protocol_20261116"


def load_project_paths(config_path=None):
    """Load machine paths without baking server-specific locations into code."""
    selected = Path(config_path or os.environ.get("TACTILE_GRM_CONFIG", DEFAULT_CONFIG))
    values = {}
    if selected.is_file():
        values = json.loads(selected.read_text())

    def resolve(key, env_name):
        value = os.environ.get(env_name, values.get(key))
        if not value:
            raise RuntimeError(
                f"Missing {key!r}. Create {DEFAULT_CONFIG} from paths.example.json "
                f"or set {env_name}."
            )
        return Path(value).expanduser()

    return ProjectPaths(
        model=resolve("model", "TACTILE_GRM_MODEL"),
        origin_dataset=resolve("origin_dataset", "TACTILE_GRM_ORIGIN_DATASET"),
        tactile_dataset=resolve("tactile_dataset", "TACTILE_GRM_TACTILE_DATASET"),
        experiment_root=resolve("experiment_root", "TACTILE_GRM_EXPERIMENT_ROOT"),
        python=resolve("python", "TACTILE_GRM_PYTHON"),
    )
