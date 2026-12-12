"""CookableAI Streamlit application."""

import streamlit as st
from dotenv import load_dotenv

from config import APP_TITLE
from llm import RecipeGenerationError, RequestConflictError, generate_recipes

# Reread .env on Streamlit reruns so a newly added key takes effect without restart.
load_dotenv(override=True)

PANTRY_DEFAULTS = [
    "rice", "atta/wheat flour", "toor dal", "moong dal", "onions", "garlic",
    "ginger", "oil", "ghee", "salt", "turmeric", "chili powder", "cumin",
    "mustard seeds", "garam masala", "pasta", "bread",
]
DIET_OPTIONS = [
    "vegetarian", "eggetarian", "vegan", "gluten-free", "dairy-free",
    "nut-free", "low-carb", "high-protein",
]

st.set_page_config(page_title=APP_TITLE, page_icon="🥘", layout="wide")


def parse_items(text: str) -> list[str]:
    return [part.strip() for line in text.splitlines() for part in line.split(",") if part.strip()]


def render_recipe(recipe, rank: int) -> None:
    with st.container(border=True):
        st.subheader(f"{rank}. {recipe.name}")
        st.caption(f"{recipe.cuisine} · {recipe.total_time_minutes} min · Serves {recipe.servings} · Match: {recipe.match_score}%")
        available = [item for item in recipe.ingredients if item.available]
        missing = [item for item in recipe.ingredients if not item.available]
        st.markdown("**You have**")
        st.write(", ".join(f"{item.quantity} {item.name}" for item in available) or "No listed ingredients")
        st.markdown("**Missing**")
        if missing:
            for item in missing:
                st.write(f"• {item.quantity} {item.name} — substitute: {item.substitute}")
        else:
            st.write("Nothing — this recipe uses what you have.")
        st.info(recipe.why_this_fits)
        with st.expander("Full recipe"):
            st.markdown("**Ingredients**")
            for item in recipe.ingredients:
                label = "available" if item.available else f"missing; substitute: {item.substitute}"
                st.write(f"• {item.quantity} {item.name} ({label})")
            st.markdown("**Steps**")
            for index, step in enumerate(recipe.steps, start=1):
                st.write(f"{index}. {step}")


st.title("🥘 CookableAI")
st.write("Turn the ingredients you have into something good to eat.")

with st.form("recipe_request"):
    fridge_text = st.text_area(
        "What’s in your fridge?",
        placeholder="For example: spinach, 2 eggs, leftover rice",
        help="Separate ingredients with commas or put each one on a new line.",
    )
    pantry = st.multiselect("Pantry staples", PANTRY_DEFAULTS, default=PANTRY_DEFAULTS)
    extra_pantry_text = st.text_input("Add pantry items", placeholder="For example: coconut milk, chickpeas")
    diets = st.multiselect("Diet restrictions", DIET_OPTIONS)
    other_diet = st.text_input("Other diet restriction", placeholder="Optional")
    col1, col2 = st.columns(2)
    with col1:
        meal = st.selectbox("Meal type", ["breakfast", "lunch", "dinner", "snack"])
        cuisine = st.selectbox("Cuisine", ["Indian", "Indo-Chinese", "Italian", "Mexican", "Any"])
    with col2:
        time_available = st.selectbox("Time available", ["15", "30", "45", "60+"], format_func=lambda value: f"{value} minutes")
        servings = st.number_input("Number of servings", min_value=1, max_value=20, value=2, step=1)
    health_goal = st.text_input("Health goal (optional)", placeholder="For example: more protein")
    submitted = st.form_submit_button("Suggest recipes", type="primary", use_container_width=True)

if submitted:
    fridge_items = parse_items(fridge_text)
    extra_pantry = parse_items(extra_pantry_text)
    if not fridge_items and not pantry and not extra_pantry:
        st.warning("Add at least one fridge item or pantry staple first.")
    else:
        st.session_state.request_data = {
            "fridge_items": fridge_items,
            "pantry_staples": pantry + extra_pantry,
            "diet_restrictions": diets + ([other_diet.strip()] if other_diet.strip() else []),
            "meal_type": meal,
            "time_available_minutes": time_available,
            "cuisine": cuisine,
            "servings": servings,
            "health_goal": health_goal.strip() or None,
        }
        st.session_state.variation = 0
        st.session_state.generate = True

if st.session_state.get("generate"):
    api_key = __import__("os").environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or "your_api_key_here" in api_key.lower():
        st.session_state.generate = False
        st.error("Gemini API key is not set yet. Open the .env file, replace your_api_key_here on the GEMINI_API_KEY= line with your key from Google AI Studio, save, then click Suggest recipes again.")
    else:
        try:
            with st.spinner("Finding recipes that fit what you have…"):
                suggestions = generate_recipes(
                    st.session_state.request_data,
                    api_key,
                    st.session_state.variation,
                )
            st.session_state.recipes = suggestions.recipes
            st.session_state.generate = False
            st.rerun()
        except RequestConflictError as exc:
            st.session_state.generate = False
            st.error(str(exc))
        except RecipeGenerationError:
            st.session_state.generate = False
            st.error("I couldn’t create valid recipes this time. Please try again in a moment.")
        except Exception as exc:
            st.session_state.generate = False
            st.error("CookableAI couldn’t reach Gemini. Check your API key and internet connection, then try again.")
            with st.expander("Technical details"):
                st.code(str(exc))

if st.session_state.get("recipes"):
    st.subheader("Your recipe ideas")
    for number, recipe in enumerate(st.session_state.recipes, start=1):
        render_recipe(recipe, number)
    if st.button("Regenerate for different ideas", use_container_width=True):
        st.session_state.variation += 1
        st.session_state.generate = True
        st.rerun()
