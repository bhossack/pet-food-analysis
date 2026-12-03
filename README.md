# pet-food-analysis

Fine-tune an open-weights LLM (via Thinking Machines' Tinker API) to extract structured nutritional and dietary decision signals from noisy pet food labels, with a rigorous, reproducible evaluation harness.

## Phase 1: Dataset Construction & Leakage Prevention (local, $0)

1. Pull 800–1,200 real pet food records (dog + cat foods) from [Open Pet Food Facts](https://world.openpetfoodfacts.org).
2. Brand-grouped split (70/15/15) so no brand appears across splits; enforced by `tests/test_data_leakage.py`.
3. Silver labels from a teacher model, then 100% manual audit of val/test before they count as gold ground truth.

### Quickstart

```bash
pip install -r requirements.txt
python data/scripts/build_dataset.py --target-count 1000   # streams the OFF JSONL dump (use --source api for the paginated API)
python data/scripts/validate_labels.py data/processed/train.jsonl data/processed/val.jsonl data/processed/test.jsonl
pytest tests/ -v
```

Current pull: 835 records (595 train / 125 val / 115 test, 324 brands), seed 42 — see `data/processed/manifest.json`.

### Layout

```text
├── requirements.txt
├── .env.example                  # TINKER_API_KEY, HF_TOKEN (later phases)
├── src/schema.py                 # canonical Pydantic schema + evidence-span verifiers
├── data/
│   ├── raw/                      # cached OFF API responses (gitignored)
│   ├── processed/                # train.jsonl / val.jsonl / test.jsonl + manifest.json
│   ├── scripts/build_dataset.py  # fetch, clean, dedup, brand-grouped split
│   ├── scripts/validate_labels.py
│   └── datasheet.md
└── tests/test_data_leakage.py
```

Later phases (baselines, Tinker LoRA SFT, verifiable-reward RL, full eval suite) build on this data pipeline.
