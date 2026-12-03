import argparse
import gzip
import io
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import requests
from sklearn.model_selection import GroupShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

API_URL = "https://world.openpetfoodfacts.org/api/v2/search"
BRANDS_URL = "https://world.openpetfoodfacts.org/brands.json"
DUMP_URL = "https://static.openpetfoodfacts.org/data/openpetfoodfacts-products.jsonl.gz"
CATEGORIES = ["dog-foods", "cat-foods"]
CATEGORY_SUFFIXES = ("dog-food", "dog-foods", "cat-food", "cat-foods")
FIELDS = [
    "code",
    "product_name",
    "brands",
    "brands_tags",
    "categories_tags",
    "ingredients_text",
    "nutriments",
    "quantity",
]
PAGE_SIZE = 100
MAX_PAGES = 10
USER_AGENT = "pet-food-analysis-phase1/1.0 (https://github.com/bhossack/pet-food-analysis)"


def search(session: requests.Session, params: dict) -> dict | None:
    params = {**params, "fields": ",".join(FIELDS), "page_size": PAGE_SIZE, "json": 1}
    for retry in range(4):
        response = session.get(API_URL, params=params, timeout=30)
        if response.status_code in (401, 429):
            time.sleep(10 * (retry + 1))
            continue
        response.raise_for_status()
        return response.json()
    return None


def fetch_brands(session: requests.Session) -> list[dict]:
    response = session.get(BRANDS_URL, timeout=30)
    response.raise_for_status()
    tags = response.json()["tags"]
    return sorted(tags, key=lambda t: t.get("products", 0), reverse=True)


def load_cache(cache_path: Path) -> tuple[dict[str, dict], set[str]]:
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as handle:
            cache = json.load(handle)
        return {str(p["code"]): p for p in cache.get("products", [])}, set(cache.get("brands_done", []))
    return {}, set()


def save_cache(cache_path: Path, products: dict[str, dict], brands_done: set[str]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as handle:
        json.dump({"products": list(products.values()), "brands_done": sorted(brands_done)}, handle, ensure_ascii=False)


def fetch_from_dump(raw_cap: int, session: requests.Session, cache_path: Path) -> list[dict]:
    products, _ = load_cache(cache_path)
    if len(products) >= raw_cap:
        print(f"using cached {len(products)} raw products")
        return list(products.values())
    dump_path = cache_path.parent / "openpetfoodfacts-products.jsonl.gz"
    if not dump_path.exists():
        print(f"downloading dump from {DUMP_URL}")
        response = session.get(DUMP_URL, timeout=120, stream=True)
        response.raise_for_status()
        with dump_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                handle.write(chunk)
    print("streaming dump and filtering dog/cat foods")
    seen = set(products)
    with gzip.open(dump_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if len(products) >= raw_cap:
                break
            try:
                product = json.loads(line)
            except json.JSONDecodeError:
                continue
            categories = product.get("categories_tags") or []
            if not any(c.endswith(CATEGORY_SUFFIXES) for c in categories):
                continue
            code = str(product.get("code") or "")
            if code and code not in seen:
                seen.add(code)
                products[code] = product
    save_cache(cache_path, products, set())
    return list(products.values())


def fetch_products(raw_cap: int, session: requests.Session, cache_path: Path, source: str) -> list[dict]:
    if source == "dump":
        return fetch_from_dump(raw_cap, session, cache_path)
    products, brands_done = load_cache(cache_path)
    if products:
        print(f"resuming from cached {len(products)} raw products, {len(brands_done)} brands done")
    for brand in fetch_brands(session):
        name = brand.get("name") or ""
        if not name or name in brands_done:
            continue
        for category in CATEGORIES:
            page = 1
            while page <= MAX_PAGES and len(products) < raw_cap:
                payload = search(
                    session,
                    {"categories_tags_en": category, "brands_tags_en": name, "page": page},
                )
                if payload is None:
                    print(f"rate limited on brand '{name}' {category} page {page}; stopping fetch")
                    return list(products.values())
                time.sleep(0.5)
                page_products = payload.get("products", [])
                if not page_products:
                    break
                for product in page_products:
                    code = str(product.get("code"))
                    if code and code not in products:
                        products[code] = product
                if page >= payload.get("page_count", page):
                    break
                page += 1
        brands_done.add(name)
        if len(products) % 500 < 100:
            save_cache(cache_path, products, brands_done)
        if len(products) >= raw_cap:
            break
    save_cache(cache_path, products, brands_done)
    return list(products.values())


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
        "categories": [c for c in (product.get("categories_tags") or []) if c.endswith(CATEGORY_SUFFIXES)],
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


def brand_grouped_split(records: list[dict], seed: int, attempts: int = 50) -> dict[str, list[dict]]:
    target = {"train": 0.70, "val": 0.15, "test": 0.15}
    groups = [r["brand"] for r in records]
    total = len(records)
    best = None
    best_error = float("inf")
    for attempt in range(attempts):
        train_idx, rest_idx = next(
            GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed + attempt).split(records, groups=groups)
        )
        train = [records[i] for i in train_idx]
        rest = [records[i] for i in rest_idx]
        rest_groups = [r["brand"] for r in rest]
        val_idx, test_idx = next(
            GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + attempt).split(rest, groups=rest_groups)
        )
        candidate = {
            "train": train,
            "val": [rest[i] for i in val_idx],
            "test": [rest[i] for i in test_idx],
        }
        error = sum(abs(len(candidate[name]) / total - target[name]) for name in target)
        if error < best_error:
            best, best_error = candidate, error
    return best


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in sorted(records, key=lambda r: r["id"]):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build brand-grouped train/val/test splits from Open Pet Food Facts.")
    parser.add_argument("--target-count", type=int, default=1000, help="Total records to keep (target 800-1200).")
    parser.add_argument("--source", choices=["dump", "api"], default="dump", help="Data source: full JSONL dump (default) or paginated API.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    args = parser.parse_args()

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    raw_cap = max(args.target_count * 4, 4000)
    cache_path = args.raw_dir / "openpetfoodfacts_raw_cache.json"
    all_products = fetch_products(raw_cap, session, cache_path, args.source)
    print(f"fetched {len(all_products)} raw products")

    records = [clean_record(p) for p in all_products]
    records = [r for r in records if r is not None]
    records = deduplicate(records)
    print(f"{len(records)} clean unique records after cleaning/dedup")

    if len(records) < 30:
        raise SystemExit("too few records to split; check network/API access")
    if len(records) > args.target_count:
        random.Random(args.seed).shuffle(records)
        records = records[: args.target_count]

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
