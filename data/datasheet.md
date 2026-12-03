# Datasheet: Pet Food Label Extraction Dataset (Phase 1)

## Sources

- **Open Pet Food Facts** (`https://world.openpetfoodfacts.org`), categories `en:dog-food` / `en:cat-food`, pulled from the full JSONL dump (`openpetfoodfacts-products.jsonl.gz`) by `data/scripts/build_dataset.py` (default `--source dump`; `--source api` uses the paginated v2 search API, which anonymous clients can only page 1,000 results per query).
- License: Open Database License (ODbL) 1.0. Raw API responses are cached under `data/raw/` (gitignored); each processed record carries a `source_url` back to its product page.

## Record fields

| Field | Description |
| :--- | :--- |
| `id` | Open Pet Food Facts product code |
| `brand` | Normalized primary brand (first entry of the `brands` field, casefolded) |
| `brand_raw` | Original `brands` string |
| `product_name` | Product title (front-of-pack text) |
| `ingredients_text` | Full ingredient list (AAFCO-style panel) |
| `categories` | OFF category tags (dog-foods / cat-foods) |
| `guaranteed_analysis` | Approximate guaranteed analysis from `nutriments` per-100g values (proteins, fat, fiber) |
| `quantity` | Package size string, when present |
| `label_text` | Deterministic model input: product name + ingredient list + analysis summary |
| `label` | Structured ground truth (added by the labeling step; validated by `data/scripts/validate_labels.py`) |

## Label taxonomy

Labels follow the canonical Pydantic schema in `src/schema.py`: species, life stage, primary proteins, protein quality tier, dietary flags, red flags, guaranteed-analysis estimates, and verbatim `evidence_spans` (claim + quote) that must appear in the source text.

## Splits

Brand-grouped (`GroupShuffleSplit` on `brand`, seed 42): 70% train / 15% val / 15% test. No brand or product id appears in more than one split; enforced by `tests/test_data_leakage.py`.

## Known biases and limitations

- Front-of-pack marketing text and dense ingredient panels have very different registers; expect slice-level performance gaps.
- "Grain-free" products frequently contain legumes/peas — a known adversarial slice.
- Guaranteed analysis is approximated from per-100g nutriment values and is missing for many products.
- Crowdsourced data: ingredient lists can be incomplete or stale.
- Phase 1 target is 800–1,200 records; silver labels from a teacher model must be human-audited (100% of val/test) before use as gold ground truth.

## Intended use

Training and evaluating structured extraction models for pet-food decision support. Not for veterinary advice.
