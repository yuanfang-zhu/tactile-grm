# Dataset pipeline

This directory contains dataset-building code and small schemas only. Raw videos,
decoded frames, sensor arrays, generated pairs, and sampled manifests live under
`/data4tb/yuanfang/datasets`, outside the Git repository.

## Recommended storage layout

```text
/data4tb/yuanfang/datasets/<dataset-name>/<version>/
├── raw/                 immutable source recordings and annotations
├── processed/           deterministic decoded/normalized representations
├── index/               one row per episode/frame plus provenance
├── splits/              immutable train/validation/test assignments
├── pairs/               reusable candidate pairs, partitioned by pair type
├── manifests/           lightweight sampled row lists for individual experiments
└── metadata/
    ├── dataset.json
    ├── checksums.json
    └── processing.json
```

The repository should store configuration and code, not the contents of these
directories. An experiment consumes a manifest; it does not copy images or videos
into the experiment directory.

## Split before sampling

1. Version and freeze the master dataset.
2. Split by the strongest leakage unit, such as original recording group or
   contributor episode, not by individual pair.
3. Keep test assignments immutable.
4. Build candidate pairs inside each split.
5. Sample training manifests from the train candidates with an explicit recipe,
   seed, counts, and without-replacement policy.
6. Use validation only for model selection and test only for final reports.

For GRM records, every contributor must remain in one split: reference, BEFORE,
AFTER, target, and donor episodes. A one-shot adaptation demonstration must also be
isolated from held-out evaluation episodes.

## What a manifest records

Every generated manifest should be accompanied by JSON metadata containing:

- master dataset name and immutable version;
- source index and split-definition hashes;
- split and sampling seeds;
- sampling strategy and requested counts;
- per-task, pair-type, gap, and label distributions;
- generation code Git commit;
- creation timestamp and validation result.

`configs/datasets/master.example.json` is the starting point for a future dataset
recipe. The current OriginData commands are:

```bash
python -m dataset.prepare_origin
python -m dataset.validate_protocol
```
