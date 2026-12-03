import json
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = Path(os.environ.get("PETFOOD_DATA_DIR", REPO_ROOT / "data" / "processed"))
SPLITS = ("train", "val", "test")


def load_split(name: str) -> list[dict]:
    path = PROCESSED_DIR / f"{name}.jsonl"
    if not path.exists():
        pytest.skip(f"{path} not found; run data/scripts/build_dataset.py first")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@pytest.fixture(scope="module")
def splits() -> dict[str, list[dict]]:
    return {name: load_split(name) for name in SPLITS}


def test_brands_do_not_overlap_across_splits(splits):
    brand_sets = {name: {r["brand"] for r in records} for name, records in splits.items()}
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                overlap = brand_sets[a] & brand_sets[b]
                assert not overlap, f"brand leakage between {a} and {b}: {sorted(overlap)[:10]}"


def test_product_ids_do_not_overlap_across_splits(splits):
    id_sets = {name: {r["id"] for r in records} for name, records in splits.items()}
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                overlap = id_sets[a] & id_sets[b]
                assert not overlap, f"product id leakage between {a} and {b}: {sorted(overlap)[:10]}"


def test_split_fractions_are_70_15_15(splits):
    total = sum(len(records) for records in splits.values())
    assert total > 0
    fractions = {name: len(records) / total for name, records in splits.items()}
    assert 0.65 <= fractions["train"] <= 0.75, fractions
    assert 0.10 <= fractions["val"] <= 0.20, fractions
    assert 0.10 <= fractions["test"] <= 0.20, fractions


def test_records_have_required_fields(splits):
    for name, records in splits.items():
        for record in records:
            assert record.get("id"), f"{name}: missing id"
            assert record.get("brand"), f"{name}: missing brand"
            assert record.get("label_text"), f"{name}: missing label_text"
