import argparse
import json
import re
from collections import Counter
from pathlib import Path

import requests
from sklearn.model_selection import GroupShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

API_URL = "https://world.openpetfoodfacts.org/api/v2/search"
CATEGORIES = ["dog-foods", "cat-foods"]
FIELDS = [
    "code",
    "product_name",
    "brands",
    "categories_tags",
    "ingredients_text",
    "nutriments",
    "quantity",
]
PAGE_SIZE = 100
USER_AGENT = "pet-food-analysis-phase1/1.0 (https://github.com/bhossack/pet-food-analysis)"


def fetch_category(category: str, target_count: int, session: requests.Session) -> list[dict]:
    records = []
    page = 1
    while len(records) < target_count:
        params = {
            "categories_tags_en": category,
            "fields": ",".join(FIELDS),
            "page_size": PAGE_SIZE,
            "page": page,
            "json": 1,
        }
        response = session.get(API_URL, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        products = payload.get("products", [])
        if not products:
            break
        records.extend(products)
        if len(records) >= payload.get("count", len(records)) or page >= payload.get("page_count", page):
            break
        page += 1
    return records[:target_count]


def normalize_brand(brands_field: str) -> str:
    first = brands_field.split(",")[0]
    return re.sub(r"\s+", " ", first).strip().casefold()


def normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def clean_record(product: dict) -> dict | None:
    code = str(product.get("code") or "").strip()
    product_name = (product.get("product_name") or "").strip()
    ingredients_text = re.sub(r"\s+", " ", (product.get("ingredients_text") or "")).strip()
    if not code or not product_name or len(ingredients_text) < 20:
        return None
    brands_field = (product.get("brands") or "").strip()
    brand = normalize_brand(brands_field) if brands_field else "unknown"
    nutriments = product.get("nutriments") or {}
    analysis = {
        key: nutriments.get(key)
        for key in ("proteins_100g", "fat_100g", "fiber_100g")
        if nutriments.get(key) is not None
    }
    label_text = f"{product_name}\n{ingredients_text}"
    if analysis:
        parts = ", ".join(f"{k}: {v}g per 100g" for k, v in analysis.items())
        label_text += f"\nGuaranteed analysis (approx.): {parts}"
    return {
        "id": code,
        "brand": brand,
        "brand_raw": brands_field,
        "product_name": product_name,
        "ingredients_text": ingredients_text,
        "categories": [c for c in (product.get("categories_tags") or []) if c.endswith(("dog-foods", "cat-foods"))],
        "guaranteed_analysis": analysis,
        "quantity": product.get("quantity"),
        "label_text": label_text,
        "source": "openpetfoodfacts",
        "source_url": f"https://world.openpetfoodfacts.org/product/{code}",
    }


def deduplicate(records: list[dict]) -> list[dict]:
    seen_codes = set()
    seen_keys = set()
    unique = []
    for record in records:
        key = (record["brand"], normalize_key(record["product_name"]))
        if record["id"] in seen_codes or key in seen_keys:
            continue
        seen_codes.add(record["id"])
        seen_keys.add(key)
        unique.append(record)
    return unique


def brand_grouped_split(records: list[dict], seed: int) -> dict[str, list[dict]]:
    groups = [r["brand"] for r in records]
    train_idx, rest_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed).split(records, groups=groups)
    )
    train = [records[i] for i in train_idx]
    rest = [records[i] for i in rest_idx]
    rest_groups = [r["brand"] for r in rest]
    val_idx, test_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed).split(rest, groups=rest_groups)
    )
    return {
        "train": train,
        "val": [rest[i] for i in val_idx],
        "test": [rest[i] for i in test_idx],
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in sorted(records, key=lambda r: r["id"]):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build brand-grouped train/val/test splits from Open Pet Food Facts.")
    parser.add_argument("--target-count", type=int, default=1000, help="Total records to pull (target 800-1200).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    args = parser.parse_args()

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    per_category = max(args.target_count // len(CATEGORIES), 1)
    all_products = []
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    for category in CATEGORIES:
        products = fetch_category(category, per_category, session)
        with (args.raw_dir / f"openpetfoodfacts_{category}.json").open("w", encoding="utf-8") as handle:
            json.dump(products, handle, ensure_ascii=False, indent=2)
        all_products.extend(products)
        print(f"fetched {len(products)} raw products for {category}")

    records = [clean_record(p) for p in all_products]
    records = [r for r in records if r is not None]
    records = deduplicate(records)
    print(f"{len(records)} clean unique records after cleaning/dedup")

    if len(records) < 30:
        raise SystemExit("too few records to split; check network/API access")

    splits = brand_grouped_split(records, args.seed)
    for name, split in splits.items():
        if not split:
            raise SystemExit(f"split '{name}' is empty; reduce target count or check data")
        write_jsonl(args.out_dir / f"{name}.jsonl", split)

    manifest = {
        "seed": args.seed,
        "target_count": args.target_count,
        "total_records": len(records),
        "split_sizes": {name: len(split) for name, split in splits.items()},
        "split_fractions": {name: len(split) / len(records) for name, split in splits.items()},
        "brand_count": len({r["brand"] for r in records}),
        "categories": CATEGORIES,
        "source": "https://world.openpetfoodfacts.org (Open Pet Food Facts, ODbL)",
    }
    with (args.out_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest["split_sizes"]))
    top_brands = Counter(r["brand"] for r in records).most_common(10)
    print("top brands:", top_brands)


if __name__ == "__main__":
    main()
