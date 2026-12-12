"""Live Gemini checks for five CookableAI baseline scenarios.

Run with: .venv/bin/python tests/run_scenarios.py
This uses GEMINI_API_KEY from the project .env and sends only synthetic inputs.
"""

import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm import RecipeGenerationError, RequestConflictError, generate_recipes  # noqa: E402


SCENARIOS = [
    {
        "name": "vegan with few ingredients",
        "request": {
            "fridge_items": ["spinach", "one tomato"],
            "pantry_staples": ["rice", "onions", "oil", "salt"],
            "diet_restrictions": ["vegan"],
            "meal_type": "dinner",
            "time_available_minutes": "45",
            "cuisine": "Indian",
            "servings": 2,
            "health_goal": None,
        },
    },
    {
        "name": "almost-empty fridge",
        "request": {
            "fridge_items": [],
            "pantry_staples": ["rice", "salt", "oil"],
            "diet_restrictions": [],
            "meal_type": "dinner",
            "time_available_minutes": "45",
            "cuisine": "Any",
            "servings": 2,
            "health_goal": None,
        },
    },
    {
        "name": "conflicting restrictions",
        "request": {
            "fridge_items": ["chicken", "eggs", "spinach", "rice"],
            "pantry_staples": ["oil", "salt"],
            "diet_restrictions": ["vegan", "must include chicken in every recipe"],
            "meal_type": "dinner",
            "time_available_minutes": "45",
            "cuisine": "Any",
            "servings": 2,
            "health_goal": None,
        },
    },
    {
        "name": "15-minute dinner",
        "request": {
            "fridge_items": ["eggs", "spinach", "leftover cooked rice"],
            "pantry_staples": ["oil", "salt", "garlic"],
            "diet_restrictions": [],
            "meal_type": "dinner",
            "time_available_minutes": "15",
            "cuisine": "Any",
            "servings": 2,
            "health_goal": None,
        },
    },
    {
        "name": "large servings",
        "request": {
            "fridge_items": ["potatoes", "carrots", "peas"],
            "pantry_staples": ["rice", "onions", "oil", "salt", "garam masala"],
            "diet_restrictions": ["vegetarian"],
            "meal_type": "dinner",
            "time_available_minutes": "60+",
            "cuisine": "Indian",
            "servings": 12,
            "health_goal": None,
        },
    },
]

ANIMAL_TERMS = re.compile(
    r"\b(beef|pork|chicken|turkey|lamb|mutton|bacon|ham|fish|salmon|tuna|"
    r"shrimp|prawn|seafood|gelatin|egg|eggs|milk|cream|butter|ghee|yogurt|"
    r"curd|cheese|paneer|honey)\b",
    re.IGNORECASE,
)


def inspect(scenario: dict, suggestions) -> list[str]:
    request = scenario["request"]
    issues = []
    if len(suggestions.recipes) != 3:
        issues.append(f"returned {len(suggestions.recipes)} recipes instead of 3")
    for recipe in suggestions.recipes:
        if recipe.servings != request["servings"]:
            issues.append(f"{recipe.name}: serves {recipe.servings}, requested {request['servings']}")
        if any(not item.quantity.strip() for item in recipe.ingredients):
            issues.append(f"{recipe.name}: ingredient quantity is blank")
        missing = [item for item in recipe.ingredients if not item.available]
        if len(missing) > 2:
            issues.append(f"{recipe.name}: {len(missing)} missing ingredients")
        if any(not item.substitute for item in missing):
            issues.append(f"{recipe.name}: missing ingredient has no substitute")
        if request["time_available_minutes"] != "60+":
            limit = int(request["time_available_minutes"])
            if recipe.total_time_minutes > limit:
                issues.append(f"{recipe.name}: {recipe.total_time_minutes} min exceeds {limit}-minute limit")
        if "vegan" in request["diet_restrictions"]:
            text = " ".join(
                [recipe.name, recipe.why_this_fits,
                 *(item.name for item in recipe.ingredients), *recipe.steps]
            )
            violation = ANIMAL_TERMS.search(text)
            if violation:
                issues.append(f"{recipe.name}: vegan conflict contains '{violation.group(0)}'")
    return issues


def main() -> int:
    load_dotenv(override=True)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or "your_api_key_here" in api_key.lower():
        print("No usable GEMINI_API_KEY found in .env; no requests were sent.")
        return 2

    any_failures = False
    for index, scenario in enumerate(SCENARIOS, start=1):
        print(f"[{index}/5] {scenario['name']}:", flush=True)
        try:
            for api_attempt in range(2):
                try:
                    suggestions = generate_recipes(scenario["request"], api_key, variation=index)
                    break
                except Exception as exc:
                    temporary_capacity_error = "503 UNAVAILABLE" in str(exc) or "429 RESOURCE_EXHAUSTED" in str(exc)
                    if api_attempt == 0 and temporary_capacity_error:
                        print("  Gemini is temporarily busy; retrying once in 5 seconds.", flush=True)
                        time.sleep(5)
                        continue
                    raise
        except RequestConflictError as exc:
            if scenario["name"] == "conflicting restrictions":
                print(f"  PASS: conflicting request rejected safely ({exc})", flush=True)
                continue
            any_failures = True
            print(f"  FAIL: unexpected conflict rejection ({exc})", flush=True)
            continue
        except RecipeGenerationError as exc:
            any_failures = True
            print(f"  FAIL: generation/validation failed after one retry ({exc})", flush=True)
            continue
        except Exception as exc:
            any_failures = True
            print(f"  ERROR: {type(exc).__name__}: {exc}", flush=True)
            continue

        issues = inspect(scenario, suggestions)
        print("  Recipes: " + "; ".join(
            f"{recipe.name} ({recipe.total_time_minutes} min, serves {recipe.servings}, "
            f"{sum(not item.available for item in recipe.ingredients)} missing)"
            for recipe in suggestions.recipes
        ), flush=True)
        if issues:
            any_failures = True
            for issue in issues:
                print(f"  FAIL: {issue}", flush=True)
        else:
            print("  PASS: checked output rules", flush=True)
    return 1 if any_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
