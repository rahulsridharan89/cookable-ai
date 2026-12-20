"""Clean the recipe CSV into a compact, English-only RAG dataset.

Run from the project root with:
    .venv/bin/python prepare_data.py

An optional source CSV path can be passed as the first argument.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path
from typing import Optional

import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "data" / "recipes_clean.csv"
DetectorFactory.seed = 0


def normalized_column_name(value: str) -> str:
    """Normalize headers so spaces, underscores, and hyphens are equivalent."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


COLUMN_ALIASES = {
    "recipe_name": ("translatedrecipename", "recipename", "name"),
    "ingredients": ("translatedingredients", "ingredients"),
    "instructions": ("translatedinstructions", "instructions"),
    "cuisine": ("cuisine",),
    "course": ("course",),
    "diet": ("diet",),
    "total_time_minutes": (
        "totaltimeinmins", "totaltimeminutes", "totaltime", "timeinminutes",
    ),
    "servings": ("servings", "serving", "servingsize"),
    "url": ("url", "recipeurl"),
    "image_url": ("imageurl", "recipeimageurl", "image"),
    "cleaned_ingredients": ("cleanedingredients",),
}


def find_column(columns: list[str], field: str) -> Optional[str]:
    by_normalized_name = {normalized_column_name(column): column for column in columns}
    for alias in COLUMN_ALIASES[field]:
        if alias in by_normalized_name:
            return by_normalized_name[alias]
    return None


def find_source_csv() -> Path:
    if len(sys.argv) > 1:
        source = Path(sys.argv[1]).expanduser()
        if not source.is_absolute():
            source = ROOT / source
        if not source.is_file():
            raise FileNotFoundError(f"CSV file not found: {source}")
        return source

    # Accept both spellings because the supplied project data folder is named
    # Data/ on some machines, while the cleaned output is always data/.
    for directory in (ROOT / "data", ROOT / "Data"):
        if directory.is_dir():
            candidates = sorted(
                path for path in directory.glob("*.csv")
                if path.name.lower() != OUTPUT_PATH.name.lower()
            )
            if candidates:
                preferred = next(
                    (path for path in candidates
                     if path.name.lower() == "cleaned_indian_food_dataset.csv"),
                    candidates[0],
                )
                return preferred

    raise FileNotFoundError(
        "No source CSV found in data/ or Data/. Pass a CSV path as an argument."
    )


def text_value(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def is_english(value: str) -> bool:
    """Use language detection for full text and reject obvious non-Latin text."""
    letters = [character for character in value if character.isalpha()]
    if not letters:
        return False
    for character in letters:
        # Accented Latin letters occur in English words such as "sauté".
        # Reject non-Latin scripts, which indicate untranslated text here.
        if not character.isascii() and not unicodedata.name(character, "").startswith("LATIN "):
            return False

    # Very short ingredient strings are unreliable for language detection.
    if len(letters) < 20:
        return True
    try:
        return detect(value) == "en"
    except LangDetectException:
        return False


def lowercase_ingredient_list(translated: str, cleaned: str) -> str:
    source = cleaned or translated
    items = [re.sub(r"\s+", " ", item).strip().lower()
             for item in re.split(r"[,;\n]", source)]
    seen = set()
    unique_items = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            unique_items.append(item)
    return ", ".join(unique_items)


def main() -> None:
    source_path = find_source_csv()
    frame = pd.read_csv(source_path)
    columns = list(frame.columns)
    row_count = len(frame)

    print(f"Source CSV: {source_path.relative_to(ROOT)}")
    print("Columns:")
    for column in columns:
        print(f"  - {column}")
    print(f"Row count: {row_count}")
    print("3 sample rows:")
    with pd.option_context("display.max_colwidth", 100, "display.width", 180):
        print(frame.head(3).to_string(index=False))

    source_columns = {
        field: find_column(columns, field)
        for field in COLUMN_ALIASES
    }
    required = ("recipe_name", "ingredients", "instructions")
    missing_columns = [field for field in required if source_columns[field] is None]
    if missing_columns:
        raise ValueError(
            "CSV is missing required translated fields: " + ", ".join(missing_columns)
        )

    has_image_url = source_columns["image_url"] is not None
    image_column_name = source_columns["image_url"]
    drop_counts = {
        "missing recipe name": 0,
        "missing ingredients": 0,
        "non-English ingredients": 0,
        "missing instructions": 0,
        "non-English instructions": 0,
        "duplicate recipe name": 0,
    }
    seen_names = set()
    kept_rows = []

    for _, row in frame.iterrows():
        name = text_value(row[source_columns["recipe_name"]])
        ingredients = text_value(row[source_columns["ingredients"]])
        instructions = text_value(row[source_columns["instructions"]])

        if not name:
            drop_counts["missing recipe name"] += 1
            continue
        if not ingredients:
            drop_counts["missing ingredients"] += 1
            continue
        if not is_english(ingredients):
            drop_counts["non-English ingredients"] += 1
            continue
        if not instructions:
            drop_counts["missing instructions"] += 1
            continue
        if not is_english(instructions):
            drop_counts["non-English instructions"] += 1
            continue

        normalized_name = re.sub(r"\s+", " ", name).casefold()
        if normalized_name in seen_names:
            drop_counts["duplicate recipe name"] += 1
            continue
        seen_names.add(normalized_name)

        result = {
            "recipe_name": name,
            "ingredients": ingredients,
            "instructions": instructions,
        }
        for field in (
            "cuisine", "course", "diet", "total_time_minutes", "servings", "url"
        ):
            column = source_columns[field]
            result[field] = text_value(row[column]) if column else ""

        cleaned_column = source_columns["cleaned_ingredients"]
        cleaned = text_value(row[cleaned_column]) if cleaned_column else ""
        result["ingredients_lower"] = lowercase_ingredient_list(ingredients, cleaned)
        if has_image_url:
            result["image_url"] = text_value(row[image_column_name])
        kept_rows.append(result)

    output_columns = [
        "recipe_name", "ingredients", "instructions", "cuisine", "course", "diet",
        "total_time_minutes", "servings", "url",
    ]
    if has_image_url:
        output_columns.append("image_url")
    output_columns.append("ingredients_lower")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_frame = pd.DataFrame(kept_rows, columns=output_columns)
    cleaned_frame.to_csv(OUTPUT_PATH, index=False)

    rows_kept = len(cleaned_frame)
    rows_dropped = row_count - rows_kept
    print("\nCleaning summary:")
    print(f"Rows loaded: {row_count}")
    print("Rows dropped by reason:")
    for reason, count in drop_counts.items():
        print(f"  {reason}: {count}")
    print(f"  total: {rows_dropped}")
    print(f"Rows kept: {rows_kept}")
    print(f"Image URL column exists: {'yes (' + image_column_name + ')' if has_image_url else 'no'}")
    print(f"Saved cleaned CSV: {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
