"""Provider-aware LLM calls for recipe generation and RAG prompts."""

import hashlib
import json
import logging
import os
import random
import re
import time
from pathlib import Path
from typing import Optional

import httpx
import streamlit as st
from openai import APIConnectionError, APIError as OpenAIAPIError, APITimeoutError, OpenAI
from google import genai
from google.genai.errors import APIError
from google.genai import types
from dotenv import load_dotenv
from pydantic import ValidationError

from config import OPENROUTER_BASE_URL, get_llm_model, get_llm_provider
from prompts import build_chat_prompt, build_fallback_prompt, build_prompt, build_rag_prompt
from schemas import Recipe, RecipeSuggestions
from synonyms import matching_synonyms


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
OPENROUTER_MAX_COMPLETION_TOKENS = 12000


class RecipeGenerationError(Exception):
    """Raised when the configured LLM cannot provide valid recipe data."""


class RequestConflictError(Exception):
    """Raised when a custom required ingredient conflicts with a hard diet restriction."""


def _retryable_error(error: Exception) -> bool:
    if isinstance(error, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    if isinstance(error, (APIConnectionError, APITimeoutError)):
        return True
    if isinstance(error, OpenAIAPIError):
        code = getattr(error, "status_code", None)
        try:
            return int(code) in RETRYABLE_STATUS_CODES
        except (TypeError, ValueError):
            return False
    if isinstance(error, APIError):
        code = getattr(error, "code", None) or getattr(error, "status_code", None)
        try:
            return int(code) in RETRYABLE_STATUS_CODES
        except (TypeError, ValueError):
            return str(code).upper() in {"RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED"}
    return False


def _strict_json_schema(model: type) -> dict:
    """Convert a Pydantic schema to the strict subset accepted by OpenRouter."""
    schema = model.model_json_schema()

    def normalize(node):
        if isinstance(node, list):
            return [normalize(item) for item in node]
        if not isinstance(node, dict):
            return node
        cleaned = {
            key: normalize(value)
            for key, value in node.items()
            if key not in {"minimum", "maximum", "minItems", "maxItems", "minLength", "maxLength"}
        }
        if cleaned.get("type") == "object":
            properties = cleaned.get("properties", {})
            cleaned["required"] = list(properties)
            cleaned["additionalProperties"] = False
        return cleaned

    return normalize(schema)


def _gemini_generate(
    prompt: str,
    *,
    api_key: Optional[str] = None,
    config: Optional[types.GenerateContentConfig] = None,
    operation: str = "text_generation",
    max_retries: int = 2,
    model: Optional[str] = None,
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
    selected_model = model or get_llm_model("gemini")
    max_retries = max(0, int(max_retries))

    for attempt in range(max_retries + 1):
        started = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=selected_model,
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
                selected_model,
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
                selected_model,
                operation,
                attempt + 1,
                latency_ms,
            )
            return response_text
    raise RuntimeError("Gemini request exhausted its retry attempts.")


def _openrouter_generate(
    prompt: str,
    *,
    api_key: str,
    model: str,
    temperature: float,
    system_instruction: Optional[str],
    json_mode: bool,
    schema_name: Optional[str],
    operation: str,
    max_retries: int,
) -> str:
    """Call OpenRouter and expose only the final message content."""
    client = OpenAI(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        max_retries=0,
        timeout=30.0,
    )
    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})
    request = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        # Keep recipe JSON responses bounded so a retry cannot leave the UI
        # waiting on an unexpectedly long completion.
        "max_tokens": OPENROUTER_MAX_COMPLETION_TOKENS,
        "extra_body": {
            "reasoning": {"effort": "low"},
            "provider": {"require_parameters": True},
        },
    }
    if json_mode:
        schema_models = {"Recipe": Recipe, "RecipeSuggestions": RecipeSuggestions}
        request["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name.casefold(),
                "strict": True,
                "schema": _strict_json_schema(schema_models[schema_name]),
            },
        }

    for attempt in range(max(0, max_retries) + 1):
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(**request)
            message = response.choices[0].message
            # OpenRouter may return reasoning in a separate field. It is
            # intentionally ignored; only final message content is consumed.
            content = message.content
            if isinstance(content, list):
                response_text = "".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            else:
                response_text = content or ""
            if not response_text.strip():
                raise ValueError("OpenRouter returned an empty final answer.")
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            retry = _retryable_error(exc) and attempt < max_retries
            logger.info(
                "llm_call provider=openrouter model=%s operation=%s attempt=%d "
                "latency_ms=%.1f status=%s error_type=%s",
                model,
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
            time.sleep(delay)
        else:
            latency_ms = (time.perf_counter() - started) * 1000
            logger.info(
                "llm_call provider=openrouter model=%s operation=%s attempt=%d "
                "latency_ms=%.1f status=success",
                model,
                operation,
                attempt + 1,
                latency_ms,
            )
            return response_text
    raise RuntimeError("OpenRouter request exhausted its retry attempts.")


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def _cached_provider_generation(
    prompt: str,
    provider: str,
    model: str,
    temperature: float,
    system_instruction: Optional[str],
    schema_name: Optional[str],
    max_retries: int,
    api_key_fingerprint: str,
    _api_key: str,
) -> str:
    """Cache identical provider requests without caching on raw secrets."""
    _ = api_key_fingerprint  # Included in Streamlit's cache key, never displayed.
    if provider == "openrouter":
        return _openrouter_generate(
            prompt,
            api_key=_api_key,
            model=model,
            temperature=temperature,
            system_instruction=system_instruction,
            json_mode=schema_name is not None,
            schema_name=schema_name,
            operation="structured_generation" if schema_name else "text_generation",
            max_retries=max_retries,
        )
    if provider == "gemini":
        schema_types = {"Recipe": Recipe, "RecipeSuggestions": RecipeSuggestions}
        config_args = {"temperature": temperature}
        if system_instruction:
            config_args["system_instruction"] = system_instruction
        if schema_name:
            config_args["response_mime_type"] = "application/json"
            config_args["response_schema"] = schema_types[schema_name]
        return _gemini_generate(
            prompt,
            api_key=_api_key,
            model=model,
            operation="structured_generation" if schema_name else "text_generation",
            max_retries=max_retries,
            config=types.GenerateContentConfig(**config_args),
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")


def _provider_generate(
    prompt: str,
    *,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    system_instruction: Optional[str] = None,
    temperature: float = 0.2,
    schema_name: Optional[str] = None,
    max_retries: int = 2,
    use_cache: bool = True,
) -> str:
    selected_provider = (provider or get_llm_provider()).strip().lower()
    model = get_llm_model(selected_provider)
    if selected_provider == "openrouter" and schema_name:
        schema_models = {"Recipe": Recipe, "RecipeSuggestions": RecipeSuggestions}
        schema = schema_models[schema_name].model_json_schema()
        prompt += (
            "\n\nReturn exactly one JSON object matching this JSON Schema. "
            "Use the schema's exact property names and required fields:\n"
            + json.dumps(schema, ensure_ascii=False)
        )
    env_key_name = "OPENROUTER_API_KEY" if selected_provider == "openrouter" else "GEMINI_API_KEY"
    load_dotenv(Path(__file__).resolve().parent / ".env")
    resolved_key = (api_key or os.getenv(env_key_name, "")).strip()
    if not resolved_key or "your_" in resolved_key.casefold():
        raise RuntimeError(f"{env_key_name} is missing from the project .env file.")
    key_fingerprint = hashlib.sha256(resolved_key.encode("utf-8")).hexdigest()
    generate = (
        _cached_provider_generation
        if use_cache
        else _cached_provider_generation.__wrapped__
    )
    return generate(
        prompt,
        selected_provider,
        model,
        float(temperature),
        system_instruction,
        schema_name,
        int(max_retries),
        key_fingerprint,
        resolved_key,
    )


def generate_text(
    prompt: str,
    *,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    system_instruction: Optional[str] = None,
    temperature: float = 0.2,
    max_retries: int = 2,
    use_cache: bool = True,
) -> str:
    """Generate free-form text for RAG or chat using ``LLM_PROVIDER``.

    The selected provider is configured through ``LLM_PROVIDER``.
    """
    return _provider_generate(
        prompt,
        provider=provider,
        api_key=api_key,
        system_instruction=system_instruction,
        temperature=temperature,
        max_retries=max_retries,
        use_cache=use_cache,
    )


NO_CHAT_ANSWER = "I couldn't find that in my recipe collection"


def generate_chat_answer(
    question: str,
    retrieved_recipes: list[dict],
    diet_restrictions: list[str],
    history: Optional[list[dict]] = None,
    use_cache: bool = True,
) -> str:
    """Answer from retrieved recipes only, requiring a citation to a source."""
    if not retrieved_recipes:
        return NO_CHAT_ANSWER
    response = generate_text(
        build_chat_prompt(question, retrieved_recipes, diet_restrictions, history),
        temperature=0.1,
        use_cache=use_cache,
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


def _normalize_ingredient_name(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", value.casefold())
    normalized = re.sub(r"\bchilli\b", "chili", normalized)
    words = [word[:-1] if word.endswith("s") and len(word) > 3 else word for word in normalized.split()]
    return " ".join(words)


def _is_user_ingredient(ingredient_name: str, available_items: list[str]) -> bool:
    ingredient_names = [ingredient_name] + matching_synonyms(ingredient_name)
    for item in available_items:
        item_names = [item] + matching_synonyms(item)
        for ingredient in ingredient_names:
            left = _normalize_ingredient_name(ingredient)
            if not left:
                continue
            for available in item_names:
                right = _normalize_ingredient_name(available)
                if left == right:
                    return True
                shorter, longer = sorted((left, right), key=len)
                if shorter in longer and (
                    len(shorter.split()) > 1
                    or shorter in {"oil", "rice", "salt", "ghee", "cumin"}
                ):
                    return True
    return False


def _correct_available_flags(payload: dict, inputs: dict) -> dict:
    """Correct model flags and count an available pantry substitute as available."""
    available_items = [
        str(value).strip()
        for value in inputs.get("fridge_items", []) + inputs.get("pantry_staples", [])
        if str(value).strip()
    ]
    recipes = payload.get("recipes", []) if isinstance(payload, dict) else []
    if not recipes and isinstance(payload, dict) and "ingredients" in payload:
        recipes = [payload]
    for recipe in recipes:
        for ingredient in recipe.get("ingredients", []):
            if _is_user_ingredient(str(ingredient.get("name", "")), available_items):
                ingredient["available"] = True
                ingredient["substitute"] = None
                continue
            substitute = str(ingredient.get("substitute") or "").strip()
            pantry_match = next(
                (item for item in available_items if _is_user_ingredient(substitute, [item])),
                None,
            ) if substitute else None
            if pantry_match:
                # The returned recipe should name the ingredient actually used,
                # so its availability and missing count stay consistent.
                ingredient["name"] = pantry_match
                ingredient["available"] = True
                ingredient["substitute"] = None
    return payload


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


def generate_recipes(inputs: dict, api_key: Optional[str] = None, variation: int = 0) -> RecipeSuggestions:
    validate_request_conflicts(inputs)
    prompt = build_prompt(inputs, variation)
    last_error: Optional[Exception] = None

    for attempt in range(2):
        try:
            response_text = _provider_generate(
                prompt,
                provider=get_llm_provider(),
                api_key=api_key,
                temperature=0.8 if variation else 0.5,
                schema_name="RecipeSuggestions",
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

    raise RecipeGenerationError("The LLM provider returned invalid recipe data after one retry.") from last_error


def generate_rag_recipes(
    inputs: dict,
    retrieved_recipes: list[dict],
    api_key: Optional[str] = None,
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
            response_text = _provider_generate(
                prompt,
                provider=get_llm_provider(),
                api_key=api_key,
                temperature=0.2 if variation else 0.0,
                schema_name="RecipeSuggestions",
            )
            payload = json.loads(response_text)
            payload = _correct_available_flags(payload, inputs)
            suggestions = RecipeSuggestions.model_validate(payload)
            validate_known_diet_restrictions(
                suggestions, inputs.get("diet_restrictions", [])
            )

            grounded_recipes = []
            used_recipe_ids = set()
            for recipe in suggestions.recipes:
                source = by_url.get(recipe.source_url) or by_name.get(recipe.source_name)
                if source is None:
                    raise ValueError(
                        f"Recipe '{recipe.name}' does not cite one of the retrieved sources."
                    )
                source_id = source.get("recipe_id") or source.get("url") or source.get("name")
                if source_id in used_recipe_ids:
                    raise ValueError("Each suggestion must use a different retrieved source recipe")
                used_recipe_ids.add(source_id)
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
            logger.warning(
                "rag_validation_failed attempt=%d error=%s",
                attempt + 1,
                str(exc)[:1200],
            )
        except (ValueError, TypeError) as exc:
            last_error = exc
            logger.warning(
                "rag_validation_failed attempt=%d error=%s",
                attempt + 1,
                str(exc)[:1200],
            )

        if attempt == 0:
            prompt += (
                "\n\nRETRY: Return one compact, valid JSON object only. Do not repeat the "
                "invalid response. Return exactly three recipes, one distinct retrieved "
                "source per recipe, and copy each source name and URL exactly. Mark an "
                "ingredient available=true if it or its listed substitute is in the "
                "available ingredients. Otherwise include at most two missing ingredients "
                "per recipe. Keep each recipe within the requested time and servings. "
                "Validation issue to fix:\n"
                f"{last_error}"
            )

    raise RecipeGenerationError(
        "The LLM provider could not return valid recipe adaptations grounded in the retrieved sources."
    ) from last_error


def generate_fallback_recipe(inputs: dict, api_key: Optional[str] = None) -> Recipe:
    """Generate one explicitly ungrounded idea when retrieval finds no close match."""
    validate_request_conflicts(inputs)
    prompt = build_fallback_prompt(inputs)
    last_error: Optional[Exception] = None

    for attempt in range(2):
        try:
            response_text = _provider_generate(
                prompt,
                provider=get_llm_provider(),
                api_key=api_key,
                temperature=0.5,
                schema_name="Recipe",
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

    raise RecipeGenerationError("The LLM provider could not create a valid fallback idea.") from last_error
