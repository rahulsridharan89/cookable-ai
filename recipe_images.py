"""Generate and persist recipe-specific fallback images via OpenRouter."""

from __future__ import annotations

import base64
import hashlib
import logging
from pathlib import Path
from typing import Optional

import httpx

from config import OPENROUTER_BASE_URL, get_llm_api_key, get_openrouter_image_model


logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
IMAGE_CACHE_DIR = ROOT / "data" / "generated_recipe_images"
IMAGE_API_URL = f"{OPENROUTER_BASE_URL.rstrip('/')}/images"


def _recipe_identity(recipe) -> str:
    """Return stable source identity with a title fallback for AI suggestions."""
    return str(
        getattr(recipe, "source_url", "")
        or getattr(recipe, "source_name", "")
        or getattr(recipe, "name", "recipe")
    ).strip()


def _cache_key(recipe, model: str) -> str:
    ingredients = ", ".join(
        str(getattr(item, "name", item)) for item in getattr(recipe, "ingredients", [])
    )
    identity = "|".join(
        (
            "recipe-photo-v1",
            model,
            _recipe_identity(recipe),
            str(getattr(recipe, "name", "")),
            str(getattr(recipe, "cuisine", "")),
            ingredients,
        )
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def build_recipe_image_prompt(recipe) -> str:
    """Describe a distinct, plausible food photo from the displayed recipe."""
    ingredient_names = [
        str(getattr(item, "name", item)).strip()
        for item in getattr(recipe, "ingredients", [])
        if str(getattr(item, "name", item)).strip()
    ]
    ingredient_list = ", ".join(ingredient_names[:14]) or "the dish's defining ingredients"
    name = str(getattr(recipe, "name", "home-cooked dish")).strip()
    cuisine = str(getattr(recipe, "cuisine", "home cooking")).strip()
    return (
        f"Create a photorealistic editorial food photograph of {name}, a {cuisine} dish. "
        f"Use these recipe ingredients as visual guidance: {ingredient_list}. "
        "Show the cooked dish itself, plated naturally in a simple ceramic plate or bowl, "
        "with warm window light and a clean, softly blurred kitchen background. "
        "Landscape 4:3 composition suitable for a recipe card. Make this dish visually "
        "distinct from generic curry or salad photography. Do not add ingredients that "
        "would change the named dish. No people, hands, labels, text, logos, collage, "
        "or decorative props covering the food. This is an illustrative generated image, "
        "not a documentary photograph of the exact cooked recipe."
    )


def _mime_and_extension(media_type: str) -> tuple[str, str]:
    media_type = (media_type or "").split(";", 1)[0].strip().lower()
    known = {
        "image/jpeg": ("image/jpeg", ".jpg"),
        "image/png": ("image/png", ".png"),
        "image/webp": ("image/webp", ".webp"),
    }
    return known.get(media_type, ("image/jpeg", ".jpg"))


def _cached_file(cache_key: str) -> Optional[tuple[bytes, str]]:
    for extension, mime in ((".jpg", "image/jpeg"), (".png", "image/png"), (".webp", "image/webp")):
        path = IMAGE_CACHE_DIR / f"{cache_key}{extension}"
        if path.is_file() and path.stat().st_size:
            return path.read_bytes(), mime
    return None


def get_or_generate_recipe_image(recipe) -> Optional[tuple[bytes, str]]:
    """Reuse a local image or generate it once and persist it under data/."""
    api_key = get_llm_api_key("openrouter")
    if not api_key:
        return None

    model = get_openrouter_image_model()
    cache_key = _cache_key(recipe, model)
    cached = _cached_file(cache_key)
    if cached:
        return cached

    try:
        response = httpx.post(
            IMAGE_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "prompt": build_recipe_image_prompt(recipe),
                "size": "1536x1152",
                "quality": "medium",
                "output_format": "jpeg",
            },
            timeout=120.0,
        )
        response.raise_for_status()
        item = (response.json().get("data") or [])[0]
        if item.get("b64_json"):
            image_bytes = base64.b64decode(item["b64_json"])
            media_type = item.get("media_type") or item.get("mime_type") or "image/jpeg"
        elif item.get("url"):
            image_response = httpx.get(item["url"], timeout=30.0, follow_redirects=True)
            image_response.raise_for_status()
            image_bytes = image_response.content
            media_type = image_response.headers.get("content-type", "image/jpeg")
        else:
            raise ValueError("OpenRouter image response contained no image data.")

        media_type, extension = _mime_and_extension(media_type)
        if not image_bytes:
            raise ValueError("OpenRouter returned an empty image.")
        IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = IMAGE_CACHE_DIR / f"{cache_key}{extension}"
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        temporary_path.write_bytes(image_bytes)
        temporary_path.replace(path)
        return image_bytes, media_type
    except Exception as exc:
        # Never fail recipe rendering because the optional image endpoint failed.
        logger.warning(
            "recipe_image_generation_failed model=%s error_type=%s",
            model,
            type(exc).__name__,
        )
        return None
