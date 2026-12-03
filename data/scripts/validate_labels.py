import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.schema import ExtractionResult, parse_extraction, quote_grounded


def record_text(record: dict) -> str:
    return " ".join(
        str(record.get(field) or "")
        for field in ("product_name", "ingredients_text", "label_text")
    )


def validate_record(record: dict) -> list[str]:
    errors = []
    label = record.get("label")
    if label is None:
        errors.append(f"{record.get('id')}: missing 'label'")
        return errors
    raw = label if isinstance(label, str) else json.dumps(label, ensure_ascii=False)
    try:
        parsed = parse_extraction(raw)
    except (ValueError, json.JSONDecodeError, ValidationError) as exc:
        errors.append(f"{record.get('id')}: schema violation: {exc}")
        return errors
    source = record_text(record)
    for span in parsed.evidence_spans:
        if not quote_grounded(span.quote, source):
            errors.append(f"{record.get('id')}: ungrounded quote for claim '{span.claim}': {span.quote!r}")
    return errors


def validate_file(path: Path) -> tuple[int, list[str]]:
    errors = []
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            count += 1
            errors.extend(validate_record(json.loads(line)))
    return count, errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate ground-truth labels against the canonical schema and evidence grounding.")
    parser.add_argument("paths", nargs="+", type=Path, help="JSONL files containing records with a 'label' field.")
    args = parser.parse_args()

    total = 0
    all_errors = []
    for path in args.paths:
        count, errors = validate_file(path)
        total += count
        all_errors.extend(errors)
        print(f"{path}: {count} records, {len(errors)} errors")
    if all_errors:
        for error in all_errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)
    print(f"OK: {total} records validated")


if __name__ == "__main__":
    main()
