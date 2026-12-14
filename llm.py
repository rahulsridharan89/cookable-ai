"""Gemini integration. Kept separate so recipe retrieval can be added later."""

from google import genai
from google.genai.errors import APIError
from google.genai import types
from pydantic import ValidationError
import re
import time
from typing import Optional
import httpx

from config import MODEL_NAME
from prompts import build_prompt
from schemas import RecipeSuggestions


class RecipeGenerationError(Exception):
    """Raised when Gemini cannot provide a valid recipe response."""


class RequestConflictError(Exception):
    """Raised when a custom required ingredient conflicts with a hard diet restriction."""


RESTRICTED_TERMS = {
    "vegetarian": r"\b(beef|pork|chicken|turkey|lamb|mutton|bacon|ham|fish|salmon|tuna|shrimp|prawn|seafood|gelatin)\b",
    "eggetarian": r"\b(beef|pork|chicken|turkey|lamb|mutton|bacon|ham|fish|salmon|tuna|shrimp|prawn|seafood|gelatin)\b",
    "vegan": r"\b(beef|pork|chicken|turkey|lamb|mutton|bacon|ham|fish|salmon|tuna|shrimp|prawn|seafood|gelatin|egg|eggs|milk|cream|butter|ghee|yogurt|curd|cheese|paneer|honey)\b",
    "gluten-free": r"\b(wheat|atta|flour|barley|rye|semolina|seitan|regular soy sauce)\b",
    "dairy-free": r"\b(milk|cream|butter|ghee|yogurt|curd|cheese|paneer|whey)\b",
    "nut-free": r"\b(peanut|almond|cashew|walnut|pistachio|hazelnut|pecan|macadamia|pine nut|nut butter)\b",
}


def validate_known_diet_restrictions(suggestions: RecipeSuggestions, restrictions: list[str]) -> None:
    """Reject obvious diet violations even when the model returns valid JSON."""
    patterns = [RESTRICTED_TERMS[item] for item in restrictions if item in RESTRICTED_TERMS]
    if not patterns:
        return
    for recipe in suggestions.recipes:
        recipe_text = " ".join(
            [recipe.name, recipe.why_this_fits,
             *(item.name for item in recipe.ingredients), *recipe.steps]
        ).lower()
        if any(re.search(pattern, recipe_text, flags=re.IGNORECASE) for pattern in patterns):
            raise ValueError(f"Recipe '{recipe.name}' appears to violate a selected diet restriction")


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
    client = genai.Client(api_key=api_key)
    prompt = build_prompt(inputs, variation)
    last_error: Optional[Exception] = None

    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RecipeSuggestions,
                    temperature=0.8 if variation else 0.5,
                ),
            )
            if not response.text:
                raise ValueError("The model returned an empty response")
            suggestions = RecipeSuggestions.model_validate_json(response.text)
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
        except APIError as exc:
            last_error = exc
            if attempt == 0 and exc.code in {429, 500, 502, 503, 504}:
                time.sleep(2)
                continue
            raise
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(2)
                continue
            raise
        except (ValueError, TypeError) as exc:
            last_error = exc
            if attempt == 0:
                prompt += (
                    "\n\nReturn a corrected complete JSON object matching the schema. "
                    "Review every ingredient and step and strictly obey all selected diet restrictions. "
                    "Ensure all three recipes meet the time limit and match the requested servings."
                )

    raise RecipeGenerationError("Gemini returned invalid recipe data after one retry.") from last_error
