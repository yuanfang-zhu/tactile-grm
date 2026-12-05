# Project layout

```text
tactile-grm/
├── configs/        machine paths and reproducible experiment recipes
├── dataset/        dataset preparation and validation commands
├── train/          training commands
├── eval/           pair and trajectory evaluation commands
├── scripts/        launch, status, and validation operations
├── tactile_grm/    reusable model, processing, inference, and reward library
├── tests/          unit and integration tests
└── docs/           architecture and workflow documentation
```

Only reusable source, small fixtures, configuration examples, and documentation
belong in Git. Machine-local paths use `configs/paths.local.json`, which is ignored.
Copy it from `configs/paths.example.json` on a new machine.

Large state has separate ownership:

```text
/data4tb/yuanfang/datasets/                 master and derived datasets
/data4tb/yuanfang/models/                   downloaded base models
/data4tb/yuanfang/experiments/tactile-grm/ checkpoints, logs, metrics, predictions
```

Run commands from the repository root using module syntax, for example:

```bash
python -m train.train_jsonl --help
python -m train.train_origin --help
python -m eval.predict_pairs --help
python -m eval.predict_trajectory --help
python -m scripts.launch_origin --help
```

This avoids depending on a command file's physical directory being on
`PYTHONPATH`.
