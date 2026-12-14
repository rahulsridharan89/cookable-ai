"""Cookable Streamlit application."""

import base64
import html
import streamlit as st
from dotenv import load_dotenv
from google.genai.errors import APIError
from pathlib import Path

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
HEADER_LOGO_PATH = Path(__file__).parent / "assets" / "logo-mark.svg"
HEADER_LOGO_DATA = base64.b64encode(HEADER_LOGO_PATH.read_bytes()).decode("ascii")
HEADER_LOGO_DATA_URI = f"data:image/svg+xml;base64,{HEADER_LOGO_DATA}"

st.set_page_config(page_title=APP_TITLE, page_icon="🥘", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] .main .block-container {
        padding-top: 1.25rem;
    }
    h1 {
        margin-top: 0.25rem !important;
        padding-top: 0 !important;
    }
    .cookable-brand {
        align-items: center;
        display: flex;
        gap: 0.8rem;
        margin-bottom: 0;
    }
    .cookable-brand-logo {
        display: block;
        height: 3.35rem;
        width: 3.35rem;
    }
    .cookable-brand h1 {
        color: #2d2a26;
        font-size: 2.5rem;
        font-weight: 700;
        line-height: 1.1;
        margin: 0 !important;
        padding: 0 !important;
    }
    .cookable-brand-orange { color: #e8833a; }
    .cookable-tagline {
        color: #827970;
        margin-left: 4.15rem;
        margin-top: 0.2rem;
        margin-bottom: 1.25rem;
    }
    div[class*="st-key-theme-toggle"] button {
        align-items: center;
        background: transparent !important;
        border: 1px solid #ded4c7 !important;
        border-radius: 50% !important;
        color: #2d2a26 !important;
        display: flex;
        font-size: 1.45rem !important;
        height: 2.7rem;
        justify-content: center;
        line-height: 1 !important;
        min-height: 2.7rem;
        padding: 0 !important;
        width: 2.7rem;
    }
    div[class*="st-key-theme-toggle"] button svg {
        fill: currentColor !important;
        color: currentColor !important;
    }
    #MainMenu,
    [data-testid="stDeployButton"] {
        display: none !important;
    }
    [data-testid="stToolbar"] {
        visibility: hidden !important;
        height: 0 !important;
    }
    div[class*="st-key-recipe-card-"] {
        background: #ffffff;
        border: 1px solid #f0e7dc;
        border-radius: 18px;
        box-shadow: 0 5px 18px rgba(73, 53, 36, 0.08);
        padding: 1.15rem 1.25rem;
        margin: 0.5rem 0 1.1rem;
    }
    .recipe-card-heading {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 0.75rem;
    }
    .recipe-card-heading h3 {
        color: #2d2a26;
        font-size: 1.25rem;
        line-height: 1.3;
        margin: 0.1rem 0 0.6rem;
    }
    .recipe-score {
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        padding: 0.32rem 0.65rem;
        white-space: nowrap;
    }
    .recipe-score-green { background: #e5f4e9; color: #23643a; }
    .recipe-score-amber { background: #fff0d0; color: #83520a; }
    .recipe-score-muted { background: #eeeae5; color: #5b554f; }
    .recipe-meta { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-bottom: 0.9rem; }
    .recipe-meta-pill {
        background: #f5ede3;
        border-radius: 999px;
        color: #62564b;
        font-size: 0.78rem;
        padding: 0.22rem 0.62rem;
    }
    .recipe-missing-note {
        background: #fff5df;
        border: 1px solid #f3dfb5;
        border-radius: 10px;
        color: #5d4928;
        margin: 0.65rem 0;
        padding: 0.7rem 0.85rem;
    }
    .recipe-missing-note ul { margin: 0.3rem 0 0; padding-left: 1.2rem; }
    .recipe-available-note {
        background: #edf6ee;
        border-radius: 10px;
        color: #35613d;
        margin: 0.65rem 0;
        padding: 0.65rem 0.85rem;
    }
    .recipe-fit-note { color: #746b62; font-size: 0.92rem; margin: 0.75rem 0 0.2rem; }
    div[class*="st-key-getting-started-panel"] {
        background: #ffffff;
        border: 1px solid #f0e7dc;
        border-radius: 20px;
        box-shadow: 0 5px 18px rgba(73, 53, 36, 0.08);
        padding: 1.35rem 1.45rem;
    }
    .getting-started-copy { color: #827970; margin-top: -0.2rem; }
    .getting-started-steps { margin: 1.5rem 0 1.2rem; }
    .getting-started-step { min-height: 8.5rem; }
    .getting-started-icon {
        align-items: center;
        background: #fff0df;
        border-radius: 50%;
        display: flex;
        font-size: 1.1rem;
        height: 2.5rem;
        justify-content: center;
        margin-bottom: 0.65rem;
        width: 2.5rem;
    }
    .getting-started-step-title { color: #2d2a26; font-size: 0.92rem; font-weight: 650; margin: 0 0 0.3rem; }
    .getting-started-step-copy { color: #827970; font-size: 0.8rem; line-height: 1.4; margin: 0; }
    .sample-prompt-label { color: #827970; font-size: 0.86rem; margin: 0.4rem 0 0.55rem; }
    div[class*="st-key-sample-ingredients-"] button {
        background: #fff0df !important;
        border: 1px solid #f0d4b7 !important;
        border-radius: 999px !important;
        color: #704c2b !important;
        height: auto !important;
        min-height: 2.8rem;
        padding: 0.35rem 0.65rem !important;
        white-space: normal !important;
    }
    div[class*="st-key-sample-ingredients-"] button:hover {
        background: #ffe5c9 !important;
        border-color: #e9bf96 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

dark_mode = bool(st.session_state.get("dark_mode", False))
if dark_mode:
    st.markdown(
        """
        <style>
        :root { color-scheme: dark; }
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        [data-testid="stAppViewContainer"] .main {
            background-color: #211e1b !important;
            color: #ffffff;
        }
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp label, .stApp [data-testid="stWidgetLabel"] p,
        .stApp [data-testid="stMarkdownContainer"] h1,
        .stApp [data-testid="stMarkdownContainer"] h2,
        .stApp [data-testid="stMarkdownContainer"] h3,
        .cookable-brand h1, .recipe-card-heading h3,
        .getting-started-step-title {
            color: #ffffff !important;
        }
        .cookable-brand .cookable-brand-orange { color: #e8833a !important; }
        div[class*="st-key-theme-toggle"] button {
            border-color: #71675e !important;
            color: #ffffff !important;
        }
        div[class*="st-key-recipe-card-"],
        div[class*="st-key-getting-started-panel"] {
            background: #2d2925 !important;
            border-color: #48413a !important;
            box-shadow: 0 5px 18px rgba(0, 0, 0, 0.24) !important;
        }
        [data-testid="stExpander"] {
            background: #302b27 !important;
            border-color: #48413a !important;
        }
        [data-baseweb="input"] input,
        [data-baseweb="textarea"] textarea,
        [data-testid="stNumberInput"] input,
        [data-baseweb="select"] > div {
            background-color: #302b27 !important;
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            border-color: #5a5149 !important;
        }
        [data-baseweb="input"] input::placeholder,
        [data-baseweb="textarea"] textarea::placeholder {
            color: #b8afa6 !important;
            -webkit-text-fill-color: #b8afa6 !important;
        }
        [data-testid="stSelectbox"] [data-baseweb="select"] *,
        [data-baseweb="popover"] [role="option"],
        [data-baseweb="menu"] [role="option"] {
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
        }
        [data-testid="stSelectbox"] [data-baseweb="select"] svg {
            fill: #ffffff !important;
        }
        [data-baseweb="popover"] [role="listbox"],
        [data-baseweb="menu"] {
            background-color: #302b27 !important;
        }
        [data-baseweb="popover"] [role="option"]:hover,
        [data-baseweb="menu"] [role="option"]:hover {
            background-color: #48413a !important;
        }
        [data-baseweb="tag"] {
            background-color: #48413a !important;
            color: #ffffff !important;
        }
        .stApp [data-testid="stPills"] button,
        .stApp [role="radiogroup"] button,
        .stApp button[data-testid*="pills"],
        .stApp button[data-testid*="Pills"] {
            background: transparent !important;
            border-color: #71675e !important;
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
        }
        .stApp [data-testid="stPills"] button[aria-pressed="true"],
        .stApp [role="radiogroup"] button[aria-pressed="true"],
        .stApp button[data-testid*="pillsActive"],
        .stApp button[data-testid*="PillsActive"] {
            background: rgba(232, 131, 58, 0.18) !important;
            border-color: #e8833a !important;
            color: #ffbd8a !important;
            -webkit-text-fill-color: #ffbd8a !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def parse_items(text: str) -> list[str]:
    return [part.strip() for line in text.splitlines() for part in line.split(",") if part.strip()]


def use_sample_ingredients(items: str, meal: str, available_time: str, cuisine: str) -> None:
    st.session_state["fridge_text"] = items
    st.session_state["meal_type"] = meal
    st.session_state["time_available"] = available_time
    st.session_state["cuisine"] = cuisine
    st.session_state["sample_fridge_request"] = True


def toggle_theme() -> None:
    st.session_state["dark_mode"] = not st.session_state.get("dark_mode", False)


def render_recipe(recipe, rank: int, generation: int) -> None:
    score_class = (
        "recipe-score-green" if recipe.match_score >= 80
        else "recipe-score-amber" if recipe.match_score >= 50
        else "recipe-score-muted"
    )
    safe_name = html.escape(recipe.name)
    safe_cuisine = html.escape(recipe.cuisine)
    missing = [item for item in recipe.ingredients if not item.available]

    with st.container(key=f"recipe-card-{generation}-{rank}"):
        st.markdown(
            f"""
            <div class="recipe-card-heading">
                <h3>{rank}. {safe_name}</h3>
                <span class="recipe-score {score_class}">{recipe.match_score}% match</span>
            </div>
            <div class="recipe-meta">
                <span class="recipe-meta-pill">⏱ {recipe.total_time_minutes} min</span>
                <span class="recipe-meta-pill">{safe_cuisine}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if missing:
            missing_items = "".join(
                "<li>"
                f"{html.escape(item.quantity)} {html.escape(item.name)}"
                f" — substitute: {html.escape(item.substitute or 'none suggested')}"
                "</li>"
                for item in missing
            )
            st.markdown(
                f'<div class="recipe-missing-note"><strong>Missing ingredients</strong><ul>{missing_items}</ul></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="recipe-available-note">No missing ingredients — this uses what you have.</div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            f'<p class="recipe-fit-note"><strong>Why it fits:</strong> {html.escape(recipe.why_this_fits)}</p>',
            unsafe_allow_html=True,
        )
        with st.expander("Full recipe"):
            st.markdown("**Ingredients**")
            for ingredient_index, item in enumerate(recipe.ingredients):
                st.checkbox(
                    f"{item.quantity} {item.name}",
                    key=f"recipe-check-{generation}-{rank}-{ingredient_index}",
                )
                if not item.available:
                    st.caption(f"Missing · substitute: {item.substitute}")
            st.markdown("**Steps**")
            numbered_steps = "\n".join(
                f"{index}. {step}" for index, step in enumerate(recipe.steps, start=1)
            )
            st.markdown(numbered_steps)


brand_column, mode_column = st.columns([0.82, 0.18])
with brand_column:
    st.markdown(
        f'<div class="cookable-brand"><img class="cookable-brand-logo" src="{HEADER_LOGO_DATA_URI}" alt="Cookable logo"><h1><span>Cook</span><span class="cookable-brand-orange">able</span></h1></div><p class="cookable-tagline">Turn the ingredients you have into something good to eat.</p>',
        unsafe_allow_html=True,
    )
with mode_column:
    st.button(
        "☼" if dark_mode else "☾",
        key="theme-toggle",
        type="tertiary",
        help="Switch to light mode" if dark_mode else "Switch to dark mode",
        on_click=toggle_theme,
    )
inputs_column, results_column = st.columns([0.35, 0.65], gap="large")

# Keep the pantry checkboxes selected by default across Streamlit reruns.
for index in range(len(PANTRY_DEFAULTS)):
    st.session_state.setdefault(f"pantry_staple_{index}", True)
selected_pantry_count = sum(
    bool(st.session_state.get(f"pantry_staple_{index}", True))
    for index in range(len(PANTRY_DEFAULTS))
)
st.session_state.setdefault("recipe_generation", 0)

with inputs_column:
    fridge_text = st.text_area(
        "What’s in your fridge?",
        placeholder="For example: spinach, 2 eggs, leftover rice",
        help="Separate ingredients with commas or put each one on a new line.",
        key="fridge_text",
    )
    with st.expander(f"Pantry staples ({selected_pantry_count} selected) — edit"):
        pantry_columns = st.columns(3)
        pantry = []
        for index, staple in enumerate(PANTRY_DEFAULTS):
            with pantry_columns[index % 3]:
                if st.checkbox(staple, key=f"pantry_staple_{index}"):
                    pantry.append(staple)
        extra_pantry_text = st.text_input(
            "Add pantry items",
            placeholder="For example: coconut milk, chickpeas",
            key="extra_pantry_text",
        )
    st.markdown("#### Your preferences")
    diets = st.multiselect(
        "Diet restrictions",
        DIET_OPTIONS,
        accept_new_options=True,
        placeholder="Choose restrictions or type your own",
        help="Select a suggestion or type a custom restriction and press Enter.",
        key="diet_restrictions",
    )
    health_goal = st.text_input(
        "Health goal (optional)",
        placeholder="For example: more protein",
        key="health_goal",
    )

    st.markdown("#### This meal")
    meal_row_left, meal_row_right = st.columns(2)
    with meal_row_left:
        selected_meal = st.pills(
            "Meal type",
            ["Breakfast", "Lunch", "Dinner", "Snack"],
            default="Dinner",
            selection_mode="single",
            key="meal_type",
        )
    with meal_row_right:
        selected_time = st.pills(
            "Time available",
            ["15 min", "30 min", "45 min", "60+ min"],
            default="30 min",
            selection_mode="single",
            key="time_available",
        )

    meal = selected_meal.lower()
    time_available = selected_time.replace(" min", "")
    cuisine_row_left, cuisine_row_right = st.columns(2)
    with cuisine_row_left:
        cuisine = st.selectbox(
            "Cuisine",
            ["Indian", "Indo-Chinese", "Italian", "Mexican", "Any"],
            key="cuisine",
        )
    with cuisine_row_right:
        servings = st.number_input(
            "Servings", min_value=1, max_value=20, value=2, step=1, key="servings"
        )
    submitted = st.button(
        "🍳 Suggest recipes",
        type="primary",
        use_container_width=True,
        key="suggest-recipes",
    )

with results_column:
    if not st.session_state.get("request_data") and not st.session_state.get("recipes"):
        with st.container(key="getting-started-panel"):
            st.markdown("### What’s cooking tonight?")
            st.markdown(
                '<p class="getting-started-copy">Tell me what\'s in your fridge and I\'ll suggest 3 dishes you can make.</p>',
                unsafe_allow_html=True,
            )
            step_columns = st.columns(3)
            steps = [
                ("🧊", "1. Add ingredients", "List fresh, frozen, or leftover items."),
                ("🎚️", "2. Set preferences", "Choose a diet, time, and cuisine."),
                ("👩‍🍳", "3. Get 3 dishes", "Pick an idea and get cooking."),
            ]
            for column, (icon, title, copy) in zip(step_columns, steps):
                with column:
                    st.markdown(
                        f'<div class="getting-started-step"><div class="getting-started-icon">{icon}</div><p class="getting-started-step-title">{title}</p><p class="getting-started-step-copy">{copy}</p></div>',
                        unsafe_allow_html=True,
                    )
            st.markdown('<p class="sample-prompt-label">Not sure where to start? Try one:</p>', unsafe_allow_html=True)
            sample_columns = st.columns(3)
            samples = [
                ("Spinach, paneer, tomatoes", "spinach, paneer, tomatoes", "Dinner", "30 min", "Indian"),
                ("Eggs, onions, bread", "eggs, onions, bread", "Breakfast", "15 min", "Any"),
                ("Leftover rice, peas, carrots", "leftover rice, peas, carrots", "Lunch", "30 min", "Indo-Chinese"),
            ]
            for index, (label, items, meal_type, available_time, cuisine) in enumerate(samples):
                with sample_columns[index]:
                    st.button(
                        label,
                        key=f"sample-ingredients-{index}",
                        use_container_width=True,
                        on_click=use_sample_ingredients,
                        args=(items, meal_type, available_time, cuisine),
                    )

sample_submitted = st.session_state.pop("sample_fridge_request", False)
empty_submission = False
if submitted or sample_submitted:
    st.session_state.pop("recipes", None)
    st.session_state.pop("request_data", None)
    fridge_items = parse_items(fridge_text)
    extra_pantry = parse_items(extra_pantry_text)
    if not fridge_items and not pantry and not extra_pantry:
        empty_submission = True
    else:
        st.session_state.recipe_generation += 1
        st.session_state.request_data = {
            "fridge_items": fridge_items,
            "pantry_staples": pantry + extra_pantry,
            "diet_restrictions": diets,
            "meal_type": meal,
            "time_available_minutes": time_available,
            "cuisine": cuisine,
            "servings": servings,
            "health_goal": health_goal.strip() or None,
        }
        st.session_state.variation = 0
        st.session_state.generate = True

if empty_submission:
    with inputs_column:
        st.warning("Add at least one fridge item or pantry staple first.")

with results_column:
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
            except APIError as exc:
                st.session_state.generate = False
                status = (exc.status or "").upper()
                detail = (exc.message or "").lower()
                if exc.code == 429 or status == "RESOURCE_EXHAUSTED":
                    st.error("Gemini is rate-limiting requests or the free-tier quota is temporarily exhausted. Wait a little, then try again.")
                elif exc.code in {401, 403} or "api_key_invalid" in detail or "api key not valid" in detail:
                    st.error("Gemini rejected the API key. Check that the key in .env is active and belongs to a Gemini API project.")
                elif exc.code >= 500:
                    st.error("Gemini is temporarily unavailable. Please wait a moment and try again.")
                else:
                    st.error("Gemini returned an API error. Review the technical details below, then try again.")
                with st.expander("Technical details"):
                    st.code(f"HTTP {exc.code} · {exc.status or 'API error'}: {exc.message or 'No further details'}")
            except Exception as exc:
                st.session_state.generate = False
                st.error("Cookable couldn’t connect to Gemini. Check your internet connection, then try again.")
                with st.expander("Technical details"):
                    st.code(str(exc))

    if st.session_state.get("recipes"):
        st.subheader("Your recipe ideas")
        for number, recipe in enumerate(st.session_state.recipes, start=1):
            render_recipe(recipe, number, st.session_state.recipe_generation)
        if st.button("Regenerate for different ideas", use_container_width=True):
            st.session_state.variation += 1
            st.session_state.recipe_generation += 1
            st.session_state.generate = True
            st.rerun()
