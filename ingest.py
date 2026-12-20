"""Embed and upsert one search-focused vector for each cleaned recipe.

Run from the project root with:
    .venv/bin/python ingest.py
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from config import (
    EMBED_DIM,
    EMBED_MODEL,
    METRIC,
    PINECONE_CLOUD,
    PINECONE_INDEX,
    PINECONE_REGION,
)
from synonyms import matching_synonyms


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "recipes_clean.csv"
BATCH_SIZE = 100
MAX_EMBED_TOKENS = 256


def clean(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def stable_recipe_id(name: str, url: str) -> str:
    identity = url.strip().lower() or re.sub(r"\s+", " ", name).strip().casefold()
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
    return f"recipe-{digest}"


def numeric_value(value: str) -> int | float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() else number


def recipe_text(row: pd.Series) -> tuple[str, str, dict[str, str]]:
    fields = {
        "name": clean(row.get("recipe_name")),
        "cuisine": clean(row.get("cuisine")),
        "course": clean(row.get("course")),
        "diet": clean(row.get("diet")),
        "ingredients": clean(row.get("ingredients")),
        "instructions": clean(row.get("instructions")),
        "total_time": clean(row.get("total_time_minutes")),
        "servings": clean(row.get("servings")),
        "url": clean(row.get("url")),
        "image_url": clean(row.get("image_url")),
    }

    # Keep this document compact and focused on the terms users search for.
    aliases = matching_synonyms(f"{fields['name']} {fields['ingredients']}")
    name_text = f"Name: {fields['name']}"
    if aliases:
        name_text += f" | also: {', '.join(aliases)}"

    embedded = "\n".join(
        (
            name_text,
            f"Cuisine: {fields['cuisine']}",
            f"Course: {fields['course']}",
            f"Diet: {fields['diet']}",
            f"Ingredients: {fields['ingredients']}",
        )
    )

    # Instructions stay out of the embedding input and are stored in metadata.
    full_text = "\n".join(
        (
            f"Name: {fields['name']}",
            f"Cuisine: {fields['cuisine']}",
            f"Course: {fields['course']}",
            f"Diet: {fields['diet']}",
            f"Total time (minutes): {fields['total_time']}",
            f"Servings: {fields['servings']}",
            f"Ingredients: {fields['ingredients']}",
            f"Instructions: {fields['instructions']}",
            f"URL: {fields['url']}",
            f"Image URL: {fields['image_url']}",
        )
    )
    return embedded, full_text, fields


def value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def create_or_get_index(pc: Any) -> Any:
    indexes = pc.list_indexes()
    names = indexes.names() if hasattr(indexes, "names") else [item.name for item in indexes]

    if PINECONE_INDEX not in names:
        print(
            f"Creating Pinecone index {PINECONE_INDEX!r} "
            f"(serverless {PINECONE_CLOUD}/{PINECONE_REGION}, "
            f"dimension={EMBED_DIM}, metric={METRIC})..."
        )
        from pinecone import ServerlessSpec

        pc.create_index(
            name=PINECONE_INDEX,
            dimension=EMBED_DIM,
            metric=METRIC,
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
    else:
        print(f"Using existing Pinecone index {PINECONE_INDEX!r}.")

    deadline = time.monotonic() + 300
    while True:
        description = pc.describe_index(PINECONE_INDEX)
        status = value(description, "status", {})
        if value(status, "ready", False):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Pinecone index {PINECONE_INDEX!r} did not become ready.")
        time.sleep(2)

    dimension = value(description, "dimension")
    metric = value(description, "metric")
    if dimension != EMBED_DIM or metric != METRIC:
        raise ValueError(
            f"Index settings mismatch: expected dimension={EMBED_DIM}, metric={METRIC}; "
            f"found dimension={dimension}, metric={metric}."
        )

    spec = value(description, "spec", {})
    serverless = value(spec, "serverless", {})
    cloud = value(serverless, "cloud")
    region = value(serverless, "region")
    if cloud and (cloud != PINECONE_CLOUD or region != PINECONE_REGION):
        raise ValueError(
            f"Index region mismatch: expected {PINECONE_CLOUD}/{PINECONE_REGION}; "
            f"found {cloud}/{region}."
        )
    return pc.Index(PINECONE_INDEX)


def main() -> int:
    started = time.monotonic()
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("PINECONE_API_KEY", "").strip()
    if not api_key or api_key.lower().startswith("your_"):
        print("PINECONE_API_KEY is missing. Add it to the project .env file.", file=sys.stderr)
        return 2
    if not CSV_PATH.is_file():
        print(f"Cleaned recipe CSV not found: {CSV_PATH}", file=sys.stderr)
        print("Run prepare_data.py first.", file=sys.stderr)
        return 2

    from langchain_huggingface import HuggingFaceEmbeddings
    from pinecone import Pinecone
    from transformers import AutoTokenizer

    frame = pd.read_csv(CSV_PATH).fillna("")
    required = {"recipe_name", "ingredients", "instructions"}
    missing = sorted(required - set(frame.columns))
    if missing:
        print("Cleaned CSV is missing required columns: " + ", ".join(missing), file=sys.stderr)
        return 2

    embeddings = HuggingFaceEmbeddings(
        model=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
        show_progress=False,
    )
    tokenizer_model = (
        EMBED_MODEL if "/" in EMBED_MODEL
        else f"sentence-transformers/{EMBED_MODEL}"
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_model)
    recipes = []
    over_limit = 0
    max_raw_token_count = 0
    max_embedded_token_count = 0
    special_token_count = tokenizer.num_special_tokens_to_add(pair=False)
    content_token_budget = MAX_EMBED_TOKENS - special_token_count
    for _, row in frame.iterrows():
        embedded_text, full_text, fields = recipe_text(row)
        token_ids = tokenizer.encode(embedded_text, add_special_tokens=False)
        raw_token_count = len(token_ids) + special_token_count
        max_raw_token_count = max(max_raw_token_count, raw_token_count)
        if raw_token_count > MAX_EMBED_TOKENS:
            over_limit += 1
            keep_tokens = content_token_budget
            embedded_text = tokenizer.decode(token_ids[:keep_tokens], skip_special_tokens=True)
            embedded_token_count = len(tokenizer.encode(embedded_text, add_special_tokens=True))
            while embedded_token_count > MAX_EMBED_TOKENS and keep_tokens > 0:
                keep_tokens -= 1
                embedded_text = tokenizer.decode(token_ids[:keep_tokens], skip_special_tokens=True)
                embedded_token_count = len(tokenizer.encode(embedded_text, add_special_tokens=True))
        else:
            embedded_token_count = raw_token_count
        max_embedded_token_count = max(max_embedded_token_count, embedded_token_count)
        recipe_id = stable_recipe_id(fields["name"], fields["url"])
        metadata = {
            "recipe_id": recipe_id,
            "name": fields["name"],
            "cuisine": fields["cuisine"],
            "course": fields["course"],
            "diet": fields["diet"].casefold(),
            "servings": fields["servings"],
            "url": fields["url"],
            "image_url": fields["image_url"],
            "full_text": full_text,
        }
        total_time = numeric_value(fields["total_time"])
        if total_time is not None:
            metadata["total_time"] = total_time
        recipes.append((recipe_id, embedded_text, metadata))

    print(f"Recipes loaded: {len(recipes)}")
    print(f"Embedded texts over {MAX_EMBED_TOKENS} tokens before shortening: {over_limit}")
    print(f"Longest raw embedded text: {max_raw_token_count} tokens")
    print(f"Longest embedded text after shortening: {max_embedded_token_count} tokens")

    os.environ["PINECONE_API_KEY"] = api_key
    pc = Pinecone(api_key=api_key)
    try:
        index = create_or_get_index(pc)
        upserted = 0
        for offset in range(0, len(recipes), BATCH_SIZE):
            batch = recipes[offset:offset + BATCH_SIZE]
            vectors = embeddings.embed_documents([entry[1] for entry in batch])
            payload = [
                {"id": recipe_id, "values": vector, "metadata": metadata}
                for (recipe_id, _, metadata), vector in zip(batch, vectors)
            ]
            index.upsert(vectors=payload)
            upserted += len(payload)
            print(f"Upserted batch: {upserted}/{len(recipes)}")

        stats = index.describe_index_stats()
        vector_count = value(stats, "total_vector_count", value(stats, "totalVectorCount", 0))
        print(f"Vectors upserted: {upserted}")
        print(f"Index vector count: {vector_count}")
        print(f"Time taken: {time.monotonic() - started:.1f} seconds")
    except Exception as exc:
        # Never print the API key if an SDK error echoes request headers.
        detail = str(exc).replace(api_key, "[redacted]")
        print(
            f"Ingestion failed ({type(exc).__name__}): {detail[:500]}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
