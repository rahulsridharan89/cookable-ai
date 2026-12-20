"""Provider-aware LLM calls for recipe generation and RAG prompts."""

import logging
import os
import random
import time
from pathlib import Path
from typing import Optional

import httpx
from google import genai
from google.genai.errors import APIError
from google.genai import types
from dotenv import load_dotenv
from pydantic import ValidationError
import re

from config import MODEL_NAME
from prompts import build_chat_prompt, build_fallback_prompt, build_prompt, build_rag_prompt
from schemas import Recipe, RecipeSuggestions


logger = logging.getLogger(__name__)
if not logger.handlers:
    _log_handler = logging.StreamHandler()
    _log_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(_log_handler)
logger.setLevel(logging.INFO)
logger.propagate = False
RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
RETRY_BASE_SECONDS = 1.0
RETRY_MAX_SECONDS = 8.0


class RecipeGenerationError(Exception):
    """Raised when Gemini cannot provide a valid recipe response."""


class RequestConflictError(Exception):
    """Raised when a custom required ingredient conflicts with a hard diet restriction."""


def _retryable_error(error: Exception) -> bool:
    if isinstance(error, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    if isinstance(error, APIError):
        code = getattr(error, "code", None) or getattr(error, "status_code", None)
        try:
            return int(code) in RETRYABLE_STATUS_CODES
        except (TypeError, ValueError):
            return str(code).upper() in {"RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED"}
    return False


def _gemini_generate(
    prompt: str,
    *,
    api_key: Optional[str] = None,
    config: Optional[types.GenerateContentConfig] = None,
    operation: str = "text_generation",
    max_retries: int = 2,
) -> str:
    """Call Gemini, retry temporary failures, and log each attempt latency."""
    load_dotenv(Path(__file__).resolve().parent / ".env")
    resolved_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
    if not resolved_key:
        raise RuntimeError("GEMINI_API_KEY is missing from the project .env file.")
    client = genai.Client(
        api_key=resolved_key,
        http_options=types.HttpOptions(timeout=30_000),
    )
    max_retries = max(0, int(max_retries))

    for attempt in range(max_retries + 1):
        started = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=config,
            )
            response_text = response.text
            if not response_text:
                raise ValueError("Gemini returned an empty response.")
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            retry = _retryable_error(exc) and attempt < max_retries
            logger.info(
                "llm_call provider=gemini model=%s operation=%s attempt=%d "
                "latency_ms=%.1f status=%s error_type=%s",
                MODEL_NAME,
                operation,
                attempt + 1,
                latency_ms,
                "retrying" if retry else "error",
                type(exc).__name__,
            )
            if not retry:
                raise
            delay = min(RETRY_BASE_SECONDS * (2 ** attempt), RETRY_MAX_SECONDS)
            delay += random.uniform(0, min(0.25 * delay, 0.5))
            logger.warning(
                "Gemini temporary failure; retrying attempt %d/%d in %.1f seconds.",
                attempt + 2,
                max_retries + 1,
                delay,
            )
            time.sleep(delay)
        else:
            latency_ms = (time.perf_counter() - started) * 1000
            logger.info(
                "llm_call provider=gemini model=%s operation=%s attempt=%d "
                "latency_ms=%.1f status=success",
                MODEL_NAME,
                operation,
                attempt + 1,
                latency_ms,
            )
            return response_text
    raise RuntimeError("Gemini request exhausted its retry attempts.")


def generate_text(
    prompt: str,
    *,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    system_instruction: Optional[str] = None,
    temperature: float = 0.2,
    max_retries: int = 2,
) -> str:
    """Generate free-form text for RAG or chat using ``LLM_PROVIDER``.

    Gemini is the active provider. The dispatch point is intentionally kept
    separate so another provider can be added later without changing callers.
    """
    load_dotenv(Path(__file__).resolve().parent / ".env")
    selected_provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
    if selected_provider != "gemini":
        raise NotImplementedError(
            f"LLM_PROVIDER={selected_provider!r} is not implemented yet."
        )

    config_args = {"temperature": temperature}
    if system_instruction:
        config_args["system_instruction"] = system_instruction
    config = types.GenerateContentConfig(**config_args)
    return _gemini_generate(
        prompt,
        api_key=api_key,
        config=config,
        operation="rag_text_generation",
        max_retries=max_retries,
    )


NO_CHAT_ANSWER = "I couldn't find that in my recipe collection"


def generate_chat_answer(
    question: str,
    retrieved_recipes: list[dict],
    diet_restrictions: list[str],
    history: Optional[list[dict]] = None,
) -> str:
    """Answer from retrieved recipes only, requiring a citation to a source."""
    if not retrieved_recipes:
        return NO_CHAT_ANSWER
    response = generate_text(
        build_chat_prompt(question, retrieved_recipes, diet_restrictions, history),
        temperature=0.1,
    ).strip()
    if response.casefold() == NO_CHAT_ANSWER.casefold():
        return NO_CHAT_ANSWER

    valid_citations = [
        recipe.get("name", "")
        for recipe in retrieved_recipes
        if recipe.get("name")
        and f"(Source: {recipe['name']})".casefold() in response.casefold()
    ]
    return response if valid_citations else NO_CHAT_ANSWER


RESTRICTED_TERMS = {
    "vegetarian": r"\b(beef|pork|chicken|turkey|lamb|mutton|bacon|ham|fish|salmon|tuna|shrimp|prawn|seafood|gelatin)\b",
    "eggetarian": r"\b(beef|pork|chicken|turkey|lamb|mutton|bacon|ham|fish|salmon|tuna|shrimp|prawn|seafood|gelatin)\b",
    "vegan": r"\b(beef|pork|chicken|turkey|lamb|mutton|bacon|ham|fish|salmon|tuna|shrimp|prawn|seafood|gelatin|egg|eggs|milk|cream|butter|ghee|yogurt|curd|cheese|paneer|honey)\b",
    "gluten-free": r"\b(wheat|atta|flour|barley|rye|semolina|seitan|regular soy sauce)\b",
    "dairy-free": r"\b(milk|cream|butter|ghee|yogurt|curd|cheese|paneer|whey)\b",
    "nut-free": r"\b(peanut|almond|cashew|walnut|pistachio|hazelnut|pecan|macadamia|pine nut|nut butter)\b",
}


def validate_recipe_diet(recipe: Recipe, restrictions: list[str]) -> None:
    """Reject obvious diet violations even when the model returns valid JSON."""
    patterns = [RESTRICTED_TERMS[item] for item in restrictions if item in RESTRICTED_TERMS]
    if not patterns:
        return
    recipe_text = " ".join(
        [recipe.name, recipe.why_this_fits,
         *(item.name for item in recipe.ingredients), *recipe.steps]
    ).lower()
    if any(re.search(pattern, recipe_text, flags=re.IGNORECASE) for pattern in patterns):
        raise ValueError(f"Recipe '{recipe.name}' appears to violate a selected diet restriction")


def validate_known_diet_restrictions(suggestions: RecipeSuggestions, restrictions: list[str]) -> None:
    for recipe in suggestions.recipes:
        validate_recipe_diet(recipe, restrictions)


def _validate_recipe_limits(recipe: Recipe, inputs: dict) -> None:
    requested_servings = int(inputs.get("servings", 1))
    if recipe.servings != requested_servings:
        raise ValueError("Recipe servings do not match the requested serving count")
    time_limit = inputs.get("time_available_minutes")
    if time_limit != "60+" and recipe.total_time_minutes > int(time_limit):
        raise ValueError(f"A recipe exceeds the {time_limit}-minute time limit")
    validate_recipe_diet(recipe, inputs.get("diet_restrictions", []))


def validate_request_conflicts(inputs: dict) -> None:
    restrictions = inputs.get("diet_restrictions", [])
    active = [item for item in restrictions if item in RESTRICTED_TERMS]
    custom = [item.lower() for item in restrictions if item not in RESTRICTED_TERMS]
    directives = re.compile(r"\b(must|include|contain|use|required|requires|needs?)\b")
    negation = re.compile(r"\b(no|not|never|avoid|exclude|without|free of)\b")
    for diet in active:
        blocked = RESTRICTED_TERMS[diet]
        for text in custom:
            if directives.search(text) and not negation.search(text) and re.search(blocked, text):
                raise RequestConflictError(
                    f"The requirement '{text}' conflicts with the {diet} restriction. "
                    "Remove one of these requirements to get safe recipe suggestions."
                )


def generate_recipes(inputs: dict, api_key: str, variation: int = 0) -> RecipeSuggestions:
    validate_request_conflicts(inputs)
    prompt = build_prompt(inputs, variation)
    last_error: Optional[Exception] = None

    for attempt in range(2):
        try:
            response_text = _gemini_generate(
                prompt,
                api_key=api_key,
                operation="recipe_generation",
                max_retries=2,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RecipeSuggestions,
                    temperature=0.8 if variation else 0.5,
                ),
            )
            suggestions = RecipeSuggestions.model_validate_json(response_text)
            validate_known_diet_restrictions(
                suggestions,
                inputs.get("diet_restrictions", []),
            )
            requested_servings = int(inputs.get("servings", 1))
            if any(recipe.servings != requested_servings for recipe in suggestions.recipes):
                raise ValueError("Recipe servings do not match the requested serving count")
            time_limit = inputs.get("time_available_minutes")
            if time_limit != "60+":
                limit = int(time_limit)
                if any(recipe.total_time_minutes > limit for recipe in suggestions.recipes):
                    raise ValueError(f"A recipe exceeds the {limit}-minute time limit")
            return suggestions
        except ValidationError as exc:
            last_error = exc
            prompt += (
                "\n\nYour previous response failed schema validation. Return a corrected "
                "complete JSON object with exactly three recipes, at most two missing "
                "ingredients per recipe, and a substitute for each missing ingredient."
            )
        except (ValueError, TypeError) as exc:
            last_error = exc
            if attempt == 0:
                prompt += (
                    "\n\nReturn a corrected complete JSON object matching the schema. "
                    "Review every ingredient and step and strictly obey all selected diet restrictions. "
                    "Ensure all three recipes meet the time limit and match the requested servings."
                )

    raise RecipeGenerationError("Gemini returned invalid recipe data after one retry.") from last_error


def generate_rag_recipes(
    inputs: dict,
    retrieved_recipes: list[dict],
    api_key: str,
    variation: int = 0,
) -> RecipeSuggestions:
    """Pick and adapt three recipes using only the supplied retrieved records."""
    validate_request_conflicts(inputs)
    if not retrieved_recipes:
        raise RecipeGenerationError("No retrieved recipes were supplied.")

    prompt = build_rag_prompt(inputs, retrieved_recipes, variation)
    by_url = {recipe.get("url", ""): recipe for recipe in retrieved_recipes if recipe.get("url")}
    by_name = {recipe.get("name", ""): recipe for recipe in retrieved_recipes if recipe.get("name")}
    last_error: Optional[Exception] = None

    for attempt in range(2):
        try:
            response_text = _gemini_generate(
                prompt,
                api_key=api_key,
                operation="rag_recipe_adaptation",
                max_retries=2,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RecipeSuggestions,
                    temperature=0.6 if variation else 0.3,
                ),
            )
            suggestions = RecipeSuggestions.model_validate_json(response_text)
            validate_known_diet_restrictions(
                suggestions, inputs.get("diet_restrictions", [])
            )

            grounded_recipes = []
            for recipe in suggestions.recipes:
                source = by_url.get(recipe.source_url) or by_name.get(recipe.source_name)
                if source is None:
                    raise ValueError(
                        f"Recipe '{recipe.name}' does not cite one of the retrieved sources."
                    )
                _validate_recipe_limits(recipe, inputs)
                grounded_recipes.append(
                    recipe.model_copy(
                        update={
                            "source_name": source.get("name", ""),
                            "source_url": source.get("url", ""),
                            "image_url": source.get("image_url", ""),
                        }
                    )
                )
            return suggestions.model_copy(update={"recipes": grounded_recipes})
        except ValidationError as exc:
            last_error = exc
        except (ValueError, TypeError) as exc:
            last_error = exc

        if attempt == 0:
            prompt += (
                "\n\nCorrect the previous JSON. Return exactly three recipes, use only the "
                "retrieved sources, copy each source URL/name, obey every diet and time "
                "restriction, and set the requested serving count exactly."
            )

    raise RecipeGenerationError(
        "Gemini could not return valid recipe adaptations grounded in the retrieved sources."
    ) from last_error


def generate_fallback_recipe(inputs: dict, api_key: str) -> Recipe:
    """Generate one explicitly ungrounded idea when retrieval finds no close match."""
    validate_request_conflicts(inputs)
    prompt = build_fallback_prompt(inputs)
    last_error: Optional[Exception] = None

    for attempt in range(2):
        try:
            response_text = _gemini_generate(
                prompt,
                api_key=api_key,
                operation="rag_fallback_suggestion",
                max_retries=2,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=Recipe,
                    temperature=0.5,
                ),
            )
            recipe = Recipe.model_validate_json(response_text)
            _validate_recipe_limits(recipe, inputs)
            return recipe.model_copy(
                update={"source_name": "", "source_url": "", "image_url": ""}
            )
        except ValidationError as exc:
            last_error = exc
        except (ValueError, TypeError) as exc:
            last_error = exc

        if attempt == 0:
            prompt += (
                "\n\nReturn one corrected Recipe JSON object, obey the exact serving and "
                "time limits, satisfy the diet restrictions, and leave all source fields empty."
            )

    raise RecipeGenerationError("Gemini could not create a valid fallback idea.") from last_error
