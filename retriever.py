"""Filtered BM25, Pinecone vector, and LangChain ensemble recipe retrieval."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd
from dotenv import load_dotenv

from config import (
    BM25_K,
    EMBED_MODEL,
    FINAL_TOP_K_FORM,
    HYBRID_WEIGHTS,
    MIN_SCORE,
    PINECONE_INDEX,
    VECTOR_K,
)
from ingest import recipe_text, stable_recipe_id
from synonyms import expand_query, matching_synonyms


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "recipes_clean.csv"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def _canonical_search_text(text: str) -> str:
    """Normalize ingredient words enough to compare singular/plural forms."""
    words = tokenize(text)
    normalized = []
    for word in words:
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("oes") and len(word) > 4:
            word = word[:-2]
        elif word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
            word = word[:-1]
        normalized.append(word)
    return " ".join(normalized)


def _ingredient_coverage(result: dict[str, Any], ingredients: Sequence[str]) -> int:
    """Count how many requested fridge ingredients occur in a recipe source."""
    source = _canonical_search_text(
        f"{result.get('name', '')} {result.get('full_text', '')}"
    )
    padded_source = f" {source} "
    matched = 0
    for ingredient in ingredients:
        aliases = [ingredient, *matching_synonyms(ingredient)]
        variants = {_canonical_search_text(alias) for alias in aliases if alias.strip()}
        if any(f" {variant} " in padded_source for variant in variants if variant):
            matched += 1
    return matched


def _diet_values(diet: Optional[str | Sequence[str]]) -> tuple[str, ...]:
    if diet is None:
        return ()
    values = (diet,) if isinstance(diet, str) else tuple(diet)
    return tuple(sorted({str(value).strip().casefold() for value in values if str(value).strip()}))


def pinecone_metadata_filter(
    diet: Optional[str | Sequence[str]] = None,
    max_total_time: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Build a Pinecone metadata filter for the requested diet and time."""
    clauses: list[dict[str, Any]] = []
    # The current source CSV has an empty diet column, so Pinecone metadata
    # filters for diet would discard every recipe. Diet is checked locally.
    if max_total_time is not None:
        clauses.append({"total_time": {"$lte": float(max_total_time)}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


@lru_cache(maxsize=1)
def _records() -> tuple[dict[str, Any], ...]:
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"Cleaned recipe data not found: {CSV_PATH}")
    frame = pd.read_csv(CSV_PATH).fillna("")
    records = []
    for _, row in frame.iterrows():
        _, full_text, fields = recipe_text(row)
        search_text = f"Name: {fields['name']}\nIngredients: {fields['ingredients']}"
        aliases = matching_synonyms(f"{fields['name']} {fields['ingredients']}")
        if aliases:
            search_text += f" | also: {', '.join(aliases)}"
        records.append(
            {
                "recipe_id": stable_recipe_id(fields["name"], fields["url"]),
                "name": fields["name"],
                "url": fields["url"],
                "image_url": fields["image_url"],
                "full_text": full_text,
                "search_text": search_text,
                "ingredients": fields["ingredients"],
                "diet": fields["diet"],
                "total_time": fields["total_time"],
            }
        )
    return tuple(records)


def _matches_filters(
    record: dict[str, Any], diets: tuple[str, ...], max_total_time: Optional[float]
) -> bool:
    if diets:
        declared_diet = str(record.get("diet", "")).strip().casefold()
        if declared_diet:
            declared = {part.strip() for part in re.split(r"[,;/|]", declared_diet)}
            if not set(diets).issubset(declared):
                return False
        elif not _ingredients_fit_diets(record.get("ingredients", ""), diets):
            return False
    if max_total_time is not None:
        try:
            if float(record.get("total_time", "")) > float(max_total_time):
                return False
        except (TypeError, ValueError):
            return False
    return True


_NON_VEGETARIAN_TERMS = re.compile(
    r"\b(?:chicken|mutton|lamb|beef|pork|bacon|ham|turkey|duck|fish|seafood|"
    r"shrimp|prawn|crab|lobster|anchov(?:y|ies)|sardine|tuna|salmon|oyster|"
    r"clam|mussel|fish sauce|chicken stock|chicken broth|meat stock)\b",
    re.IGNORECASE,
)
_NON_VEGAN_TERMS = re.compile(
    r"\b(?:milk|cream|butter|ghee|cheese|paneer|yogurt|curd|buttermilk|"
    r"whey|casein|egg|eggs|honey)\b",
    re.IGNORECASE,
)
_EGG_TERMS = re.compile(r"\b(?:egg|eggs|egg white|egg yolk)\b", re.IGNORECASE)
_DAIRY_TERMS = re.compile(
    r"\b(?:milk|cream|butter|ghee|cheese|paneer|yogurt|curd|buttermilk|whey|casein)\b",
    re.IGNORECASE,
)
_GLUTEN_TERMS = re.compile(
    r"\b(?:wheat|atta|maida|flour|bread|pasta|semolina|sooji|rava|barley|rye|bulgur|couscous)\b",
    re.IGNORECASE,
)
_NUT_TERMS = re.compile(
    r"\b(?:peanut|groundnut|almond|cashew|pistachio|walnut|pecan|hazelnut|"
    r"macadamia|pine nut|brazil nut|nut paste)\b",
    re.IGNORECASE,
)
_HIGH_CARB_TERMS = re.compile(
    r"\b(?:rice|bread|wheat|atta|maida|flour|pasta|noodle|potato|sugar|jaggery|"
    r"honey|corn|semolina|sooji|rava)\b",
    re.IGNORECASE,
)
_PROTEIN_TERMS = re.compile(
    r"\b(?:paneer|cheese|tofu|tempeh|egg|eggs|dal|lentil|chickpea|chana|bean|"
    r"rajma|pea|matar|soy|peanut|almond|cashew|seed|chicken|fish|meat|yogurt|curd)\b",
    re.IGNORECASE,
)


def _ingredients_fit_diets(ingredients: str, diets: tuple[str, ...]) -> bool:
    """Infer common diet compatibility from ingredients if source labels are blank."""
    text = str(ingredients or "")
    supported = {"vegetarian", "vegan", "eggetarian", "gluten-free", "dairy-free", "nut-free", "low-carb", "high-protein"}
    if any(diet not in supported for diet in diets):
        return False
    if any(diet in {"vegetarian", "vegan", "eggetarian"} for diet in diets):
        if _NON_VEGETARIAN_TERMS.search(text):
            return False
    if "vegetarian" in diets and _EGG_TERMS.search(text):
        return False
    if "vegan" in diets and _NON_VEGAN_TERMS.search(text):
        return False
    if "dairy-free" in diets and _DAIRY_TERMS.search(text):
        return False
    if "gluten-free" in diets and _GLUTEN_TERMS.search(text):
        return False
    if "nut-free" in diets and _NUT_TERMS.search(text):
        return False
    if "low-carb" in diets and _HIGH_CARB_TERMS.search(text):
        return False
    if "high-protein" in diets and not _PROTEIN_TERMS.search(text):
        return False
    return True


@lru_cache(maxsize=32)
def _bm25_retriever(
    diets: tuple[str, ...], max_total_time: Optional[float], k: int
):
    from langchain_community.retrievers import BM25Retriever
    from langchain_core.documents import Document

    documents = [
        Document(
            page_content=record["search_text"],
            metadata=record,
        )
        for record in _records()
        if _matches_filters(record, diets, max_total_time)
    ]
    if not documents:
        return None
    return BM25Retriever.from_documents(documents, k=k, preprocess_func=tokenize)


@lru_cache(maxsize=1)
def _vector_store():
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("PINECONE_API_KEY", "").strip()
    if not api_key or api_key.lower().startswith("your_"):
        raise RuntimeError("PINECONE_API_KEY is missing from the project .env file.")
    os.environ["PINECONE_API_KEY"] = api_key

    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_pinecone import PineconeVectorStore

    embeddings = HuggingFaceEmbeddings(
        model=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
        show_progress=False,
    )
    return PineconeVectorStore.from_existing_index(
        index_name=PINECONE_INDEX,
        embedding=embeddings,
        text_key="full_text",
    )


def vector_search(
    query: str,
    k: int = VECTOR_K,
    diet: Optional[str | Sequence[str]] = None,
    max_total_time: Optional[float] = None,
    use_synonyms: bool = True,
    min_score: Optional[float] = MIN_SCORE,
) -> list[tuple[Any, float]]:
    """Search Pinecone and return documents with cosine similarity scores."""
    search_query = expand_query(query) if use_synonyms else query
    matches = _vector_store().similarity_search_with_score(
        search_query,
        k=k,
        filter=pinecone_metadata_filter(diet=diet, max_total_time=max_total_time),
    )
    if min_score is None:
        return [(document, float(score)) for document, score in matches]
    return [
        (document, float(score))
        for document, score in matches
        if float(score) >= min_score
    ]


def bm25_search(
    query: str,
    k: int = BM25_K,
    diet: Optional[str | Sequence[str]] = None,
    max_total_time: Optional[float] = None,
) -> list[Any]:
    """Run local BM25 over name, ingredients, and their synonyms."""
    search_query = expand_query(query)
    diets = _diet_values(diet)
    retriever = _bm25_retriever(diets, max_total_time, k)
    if retriever is None:
        return []
    search_documents = retriever.invoke(search_query)
    from langchain_core.documents import Document

    return [
        Document(
            page_content=document.metadata.get("full_text", document.page_content),
            metadata=document.metadata,
        )
        for document in search_documents
    ]


def _static_retriever(documents: list[Any]):
    """Adapt a scored search result list for EnsembleRetriever without rerunning it."""
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
    from pydantic import PrivateAttr

    class StaticResultRetriever(BaseRetriever):
        _documents: list[Document] = PrivateAttr(default_factory=list)

        def __init__(self, results: list[Document]):
            super().__init__()
            self._documents = list(results)

        def _get_relevant_documents(
            self,
            query: str,
            *,
            run_manager: CallbackManagerForRetrieverRun,
        ) -> list[Document]:
            return self._documents

    return StaticResultRetriever(documents)


def hybrid_search(
    query: str,
    k: int = FINAL_TOP_K_FORM,
    bm25_k: int = BM25_K,
    vector_k: int = VECTOR_K,
    diet: Optional[str | Sequence[str]] = None,
    max_total_time: Optional[float] = None,
    preferred_ingredients: Optional[Sequence[str]] = None,
) -> list[dict[str, Any]]:
    """Fuse BM25 and synonym-expanded Pinecone results with LangChain RRF."""
    from langchain.retrievers import EnsembleRetriever
    from langchain_core.documents import Document

    search_query = expand_query(query)
    bm25_documents = bm25_search(
        search_query, k=bm25_k, diet=diet, max_total_time=max_total_time
    )
    diets = _diet_values(diet)
    local_records = {record["recipe_id"]: record for record in _records()}
    vector_matches = vector_search(
        search_query,
        k=vector_k * 3 if diets else vector_k,
        diet=None,
        max_total_time=max_total_time,
        use_synonyms=False,
    )
    if diets:
        vector_matches = [
            (document, score)
            for document, score in vector_matches
            if _matches_filters(
                local_records.get((document.metadata or {}).get("recipe_id"), {}),
                diets,
                max_total_time,
            )
        ]
    vector_documents = [document for document, _ in vector_matches]

    bm25_ranks = {
        document.metadata["recipe_id"]: rank
        for rank, document in enumerate(bm25_documents, start=1)
        if document.metadata.get("recipe_id")
    }
    vector_ranks = {
        document.metadata["recipe_id"]: rank
        for rank, document in enumerate(vector_documents, start=1)
        if document.metadata.get("recipe_id")
    }
    vector_scores = {
        document.metadata["recipe_id"]: score
        for document, score in vector_matches
        if document.metadata.get("recipe_id")
    }

    bm25_weight, vector_weight = HYBRID_WEIGHTS
    ensemble = EnsembleRetriever(
        retrievers=[_static_retriever(bm25_documents), _static_retriever(vector_documents)],
        weights=[bm25_weight, vector_weight],
        id_key="recipe_id",
        c=60,
    )
    fused_documents = ensemble.invoke(search_query)

    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for document in fused_documents:
        metadata = document.metadata or {}
        if diets and not _matches_filters(
            local_records.get(metadata.get("recipe_id"), {}), diets, max_total_time
        ):
            continue
        recipe_id = metadata.get("recipe_id")
        if not recipe_id or recipe_id in seen_ids:
            continue
        seen_ids.add(recipe_id)
        bm25_rank = bm25_ranks.get(recipe_id)
        vector_rank = vector_ranks.get(recipe_id)
        score = 0.0
        if bm25_rank is not None:
            score += bm25_weight / (60 + bm25_rank)
        if vector_rank is not None:
            score += vector_weight / (60 + vector_rank)
        results.append(
            {
                "recipe_id": recipe_id,
                "name": metadata.get("name", ""),
                "url": metadata.get("url", ""),
                "image_url": metadata.get("image_url", ""),
                "score": score,
                "vector_score": vector_scores.get(recipe_id),
                "ingredient_coverage": _ingredient_coverage(
                    {"name": metadata.get("name", ""), "full_text": metadata.get("full_text") or document.page_content},
                    preferred_ingredients or (),
                ),
                "full_text": metadata.get("full_text") or document.page_content,
            }
        )
    if preferred_ingredients:
        results.sort(
            key=lambda result: (
                _ingredient_coverage(result, preferred_ingredients),
                float(result.get("score", 0.0)),
            ),
            reverse=True,
        )
    return results[:k]
