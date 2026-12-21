"""Cookable Streamlit application."""

import base64
import html
import re
import streamlit as st
from dotenv import load_dotenv
from google.genai.errors import APIError
import httpx
from pathlib import Path
from typing import Optional
from urllib.parse import quote_plus

from config import (
    APP_TITLE,
    FINAL_TOP_K_CHAT,
    FINAL_TOP_K_FORM,
    MIN_SCORE,
    RAG_SETTINGS,
    USE_AGENT,
    get_openrouter_image_model,
    get_llm_api_key,
    get_llm_model,
    get_llm_provider,
)
from chef_agent import ChefAgentError, run_chef_agent
from llm import (
    NO_CHAT_ANSWER,
    RecipeGenerationError,
    RequestConflictError,
    generate_fallback_recipe,
    generate_chat_answer,
    generate_rag_recipes,
)
from retriever import hybrid_search
from recipe_images import get_or_generate_recipe_image
from styles import get_stylesheet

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
HERO_IMAGE_PATH = Path(__file__).parent / "assets" / "hero.jpg"
HERO_IMAGE_DATA = base64.b64encode(HERO_IMAGE_PATH.read_bytes()).decode("ascii")
HERO_IMAGE_DATA_URI = f"data:image/jpeg;base64,{HERO_IMAGE_DATA}"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=str(HEADER_LOGO_PATH),
    layout="wide",
)


@st.cache_resource
def print_rag_settings() -> bool:
    """Print configuration once per Streamlit server process."""
    provider = get_llm_provider()
    print(f"Cookable LLM provider={provider} model={get_llm_model(provider)}")
    print(f"Cookable image model={get_openrouter_image_model()}")
    print("Cookable RAG settings:")
    for setting, value in RAG_SETTINGS.items():
        print(f"  {setting}={value}")
    return True


print_rag_settings()

st.markdown(get_stylesheet(), unsafe_allow_html=True)


def parse_items(text: str) -> list[str]:
    return [part.strip() for line in text.splitlines() for part in line.split(",") if part.strip()]


def build_recipe_query(request_data: dict) -> str:
    """Prioritize fridge ingredients; use pantry staples when the fridge is empty."""
    ingredients = request_data.get("fridge_items", []) or request_data.get("pantry_staples", [])
    preferences = list(ingredients)
    preferences.extend(request_data.get("diet_restrictions", []))
    preferences.append(request_data.get("meal_type", ""))
    cuisine = request_data.get("cuisine", "Any")
    if cuisine and cuisine != "Any":
        preferences.append(cuisine)
    health_goal = request_data.get("health_goal")
    if health_goal:
        preferences.append(health_goal)
    return " ".join(str(value).strip() for value in preferences if str(value).strip())


CHAT_QUERY_FILLER = {
    "a", "about", "an", "are", "can", "could", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "long", "make", "me", "my", "need", "of",
    "should", "the", "to", "what", "when", "where", "which", "who", "why",
    "with", "would", "you",
}


def build_chat_search_query(question: str, diet_restrictions: list[str]) -> str:
    """Keep the question's cooking terms and drop conversational filler for retrieval."""
    terms = re.findall(r"[a-z0-9]+", question.casefold())
    focused_terms = [term for term in terms if term not in CHAT_QUERY_FILLER]
    return " ".join(focused_terms + diet_restrictions)


def use_sample_ingredients(items: str, meal: str, available_time: str, cuisine: str) -> None:
    st.session_state["fridge_text"] = items
    st.session_state["meal_type"] = meal
    st.session_state["time_available"] = available_time
    st.session_state["cuisine"] = cuisine
    st.session_state["sample_fridge_request"] = True


def toggle_theme() -> None:
    st.session_state["dark_mode"] = not st.session_state.get("dark_mode", False)


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def fetch_recipe_image(image_url: str) -> Optional[bytes]:
    """Return image bytes or None when a recipe image is absent or unavailable."""
    if not image_url:
        return None
    try:
        response = httpx.get(image_url, timeout=4.0, follow_redirects=True)
        content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
        if response.status_code == 200 and content_type.startswith("image/"):
            return response.content
    except httpx.HTTPError:
        return None
    return None


@st.dialog("Recipe", width="large")
def show_recipe_dialog(recipe) -> None:
    """Show recipe details in a roomy dialog instead of inside a narrow card."""
    st.markdown(f"## {recipe.name}")
    st.caption(f"{recipe.cuisine} · {recipe.total_time_minutes} min · Serves {recipe.servings}")
    ingredients_column, steps_column = st.columns([0.9, 1.1], gap="large")
    with ingredients_column:
        st.subheader("Ingredients")
        for ingredient_index, item in enumerate(recipe.ingredients):
            st.checkbox(
                f"{item.quantity} {item.name}",
                key=f"dialog-recipe-check-{recipe.name}-{ingredient_index}",
            )
            if not item.available:
                st.caption(f"Missing · substitute: {item.substitute or 'none suggested'}")
    with steps_column:
        st.subheader("Steps")
        for index, step in enumerate(recipe.steps, start=1):
            st.markdown(f"**{index}.** {step}")
    if recipe.source_name and recipe.source_url:
        st.markdown(f"[Source: {recipe.source_name}]({recipe.source_url})")


def render_recipe(recipe, rank: int, generation: int, ai_suggestion: bool = False) -> None:
    score_class = (
        "recipe-score-green" if recipe.match_score >= 80
        else "recipe-score-amber" if recipe.match_score >= 50
        else "recipe-score-muted"
    )
    safe_name = html.escape(recipe.name)
    safe_cuisine = html.escape(recipe.cuisine)
    missing = [item for item in recipe.ingredients if not item.available]

    with st.container(key=f"recipe-card-{generation}-{rank}"):
        image_bytes = fetch_recipe_image(recipe.image_url)
        generated_image = False
        image_type = "image/png" if ".png" in (recipe.image_url or "").lower() else "image/jpeg"
        if not image_bytes and get_llm_api_key("openrouter"):
            with st.spinner("Creating a recipe illustration…"):
                generated_photo = get_or_generate_recipe_image(recipe)
            if generated_photo:
                image_bytes, image_type = generated_photo
                generated_image = True
        if image_bytes:
            image_data = base64.b64encode(image_bytes).decode("ascii")
            photo_markup = (
                f'<img class="recipe-photo" src="data:{image_type};base64,{image_data}" '
                f'alt="{safe_name}" />'
            )
        else:
            photo_markup = (
                '<div class="recipe-photo recipe-photo-placeholder" '
                f'style="background-image:linear-gradient(rgba(35,23,15,.22),rgba(35,23,15,.36)),url(data:image/jpeg;base64,{HERO_IMAGE_DATA})">'
                '<span>Recipe photo unavailable</span>'
                "</div>"
            )
        st.markdown(
            f"""
            <div class="recipe-photo-wrap">
                {photo_markup}
                {'<span class="recipe-generated-label">AI-generated illustration</span>' if generated_image else ''}
                <span class="recipe-score {score_class}">{recipe.match_score}% match</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.container(key=f"recipe-card-body-{generation}-{rank}"):
            if ai_suggestion:
                st.caption("AI suggestion (not from the recipe database)")
            st.markdown(
                f"""
            <div class="recipe-card-heading">
                <h3>{rank}. {safe_name}</h3>
            </div>
            <div class="recipe-meta">
                <span class="recipe-meta-pill">⏱ {recipe.total_time_minutes} min</span>
                <span class="recipe-meta-pill">{safe_cuisine}</span>
            </div>
            """,
            unsafe_allow_html=True,
            )
            if recipe.source_name and recipe.source_url:
                st.markdown(
                    f'<p class="recipe-source"><a href="{html.escape(recipe.source_url, quote=True)}" '
                    f'target="_blank" rel="noopener noreferrer">Source: '
                    f'{html.escape(recipe.source_name)}</a></p>',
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
                f'<p class="recipe-fit-note">{html.escape(recipe.why_this_fits)}</p>',
                unsafe_allow_html=True,
            )
            youtube_url = (
                "https://www.youtube.com/results?search_query="
                + quote_plus(f"{recipe.name} recipe")
            )
            with st.container(key=f"recipe-actions-{generation}-{rank}"):
                recipe_action, youtube_action = st.columns([0.72, 1.28], gap="small")
                with recipe_action:
                    if st.button("Recipe", key=f"open-recipe-{generation}-{rank}", use_container_width=True):
                        show_recipe_dialog(recipe)
                with youtube_action:
                    st.link_button("Watch on YouTube", youtube_url, use_container_width=True)


def set_app_view(view: str) -> None:
    st.session_state.current_view = view


def select_chat_prompt(question: str) -> None:
    st.session_state.pending_chat_prompt = question


st.session_state.setdefault("current_view", "cook")
st.session_state.setdefault("recipe_generation", 0)
st.session_state.setdefault("chef_chat_history", [])
for index in range(len(PANTRY_DEFAULTS)):
    st.session_state.setdefault(f"pantry_staple_{index}", True)

with st.container(key="topbar"):
    brand_column, nav_spacer, cook_nav_column, chef_nav_column = st.columns(
        [2.4, 1.0, 1.65, 1.12], vertical_alignment="center", gap="small"
    )
    with brand_column:
        st.markdown(
            f'<div class="cookable-brand"><img class="cookable-brand-logo" src="{HEADER_LOGO_DATA_URI}" alt="Cookable logo"><div class="cookable-wordmark"><span class="cook-word">Cook</span><span class="able-word">able</span></div></div>',
            unsafe_allow_html=True,
        )
    with cook_nav_column:
        active = st.session_state.current_view == "cook"
        with st.container(key="nav-cook-active" if active else "nav-cook-inactive"):
            st.button(
                "Cook from my fridge",
                key="nav-cook",
                use_container_width=True,
                on_click=set_app_view,
                args=("cook",),
            )
    with chef_nav_column:
        active = st.session_state.current_view == "chef"
        with st.container(key="nav-chef-active" if active else "nav-chef-inactive"):
            st.button(
                "Ask the chef",
                key="nav-chef",
                use_container_width=True,
                on_click=set_app_view,
                args=("chef",),
            )

submitted = False
sample_submitted = False
empty_submission = False
if st.session_state.current_view == "cook":
    st.markdown(
        f'<section class="hero-banner" style="--hero-image:url(data:image/jpeg;base64,{HERO_IMAGE_DATA})"><div><h1 class="hero-title">What\'s cooking tonight?</h1><p class="hero-subtitle">Real recipes from what\'s already in your kitchen.</p></div></section>',
        unsafe_allow_html=True,
    )

    inputs_column, results_column = st.columns([1, 2.6], gap="large")
    with inputs_column:
        with st.container(key="input-card"):
            st.markdown('<div class="input-card-title">What\'s in your fridge?</div>', unsafe_allow_html=True)
            fridge_text = st.text_area(
                "Fridge ingredients",
                placeholder="For example: spinach, 2 eggs, leftover rice",
                help="Separate ingredients with commas or put each one on a new line.",
                label_visibility="collapsed",
                key="fridge_text",
            )

            selected_pantry = [
                item for index, item in enumerate(PANTRY_DEFAULTS)
                if st.session_state.get(f"pantry_staple_{index}", True)
            ]
            preview_items = selected_pantry[:3]
            if len(selected_pantry) > 3:
                preview_items.append("spices")
            chips = "".join(f'<span class="pantry-chip">{html.escape(item)}</span>' for item in preview_items)
            hidden_count = max(0, len(selected_pantry) - len(preview_items))
            count_chip = f'<span class="pantry-count">+{hidden_count}</span>' if hidden_count else ""
            st.markdown(
                f'<div class="section-kicker">Pantry staples ({len(selected_pantry)})</div><div class="pantry-preview">{chips}{count_chip}</div>',
                unsafe_allow_html=True,
            )
            with st.expander("Edit pantry staples"):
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

            st.markdown('<div class="section-kicker">Your preferences</div>', unsafe_allow_html=True)
            prior_diets = list(st.session_state.get("diet_restrictions", []))
            diet_defaults = [item for item in prior_diets if item in DIET_OPTIONS]
            st.session_state.setdefault(
                "custom_diet_restrictions",
                ", ".join(item for item in prior_diets if item not in DIET_OPTIONS),
            )
            selected_diets = st.pills(
                "Diet restrictions",
                DIET_OPTIONS,
                format_func=lambda item: item.replace("-", " ").title(),
                default=diet_defaults,
                selection_mode="multi",
                label_visibility="collapsed",
                key="diet-pills",
            ) or []
            custom_diets = parse_items(st.text_input(
                "Custom diet restrictions",
                placeholder="Add another restriction",
                label_visibility="collapsed",
                key="custom_diet_restrictions",
            ))
            diets = list(dict.fromkeys([*selected_diets, *custom_diets]))
            st.session_state.diet_restrictions = diets
            health_goal = st.text_input(
                "Health goal (optional)",
                placeholder="Optional health goal",
                key="health_goal",
            )

            st.markdown('<div class="section-kicker">This meal</div>', unsafe_allow_html=True)
            meal_row_left, meal_row_right = st.columns(2, gap="small")
            with meal_row_left:
                selected_meal = st.pills(
                    "Meal",
                    ["Breakfast", "Lunch", "Dinner", "Snack"],
                    default=st.session_state.get("meal_type", "Dinner"),
                    selection_mode="single",
                    key="meal_type",
                ) or "Dinner"
            with meal_row_right:
                selected_time = st.pills(
                    "Time",
                    ["15 min", "30 min", "45 min", "60+ min"],
                    default=st.session_state.get("time_available", "30 min"),
                    selection_mode="single",
                    key="time_available",
                ) or "30 min"
            meal = selected_meal.lower()
            time_available = selected_time.replace(" min", "")

            cuisine_columns = st.columns(2, gap="small")
            with cuisine_columns[0]:
                cuisine = st.selectbox(
                    "Cuisine",
                    ["Indian", "Indo-Chinese", "Italian", "Mexican", "Any"],
                    key="cuisine",
                )
            with cuisine_columns[1]:
                servings = st.number_input(
                    "Servings", min_value=1, max_value=20, value=2, step=1, key="servings"
                )
            submitted = st.button(
                "Suggest 3 dishes",
                type="primary",
                use_container_width=True,
                key="suggest-recipes",
            )

    with results_column:
        st.markdown('<h2 class="results-heading">3 dishes you can make now</h2>', unsafe_allow_html=True)
        if not st.session_state.get("request_data") and not st.session_state.get("recipes"):
            with st.container(key="getting-started-panel"):
                st.markdown('<h3 class="getting-started-panel-title">What\'s cooking tonight?</h3>', unsafe_allow_html=True)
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
                sample_columns = st.columns(3, gap="small")
                samples = [
                    ("Spinach, paneer, tomatoes", "spinach, paneer, tomatoes", "Dinner", "30 min", "Indian"),
                    ("Eggs, onions, bread", "eggs, onions, bread", "Breakfast", "15 min", "Any"),
                    ("Leftover rice, peas, carrots", "leftover rice, peas, carrots", "Lunch", "30 min", "Indo-Chinese"),
                ]
                for index, (label, items, meal_type, available_time, sample_cuisine) in enumerate(samples):
                    with sample_columns[index]:
                        st.button(
                            label,
                            key=f"sample-ingredients-{index}",
                            use_container_width=True,
                            on_click=use_sample_ingredients,
                            args=(items, meal_type, available_time, sample_cuisine),
                        )
        sample_submitted = st.session_state.pop("sample_fridge_request", False)

    if submitted or sample_submitted:
        st.session_state.pop("recipes", None)
        st.session_state.pop("retrieval_fallback", None)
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
            provider = get_llm_provider()
            api_key = get_llm_api_key(provider)
            key_name = "OPENROUTER_API_KEY" if provider == "openrouter" else "GEMINI_API_KEY"
            if not api_key or "your_" in api_key.casefold():
                st.session_state.generate = False
                st.error(f"{key_name} is not set. Add your {key_name} value to the project .env file, save it, then try again.")
            else:
                try:
                    with st.spinner("Finding recipes that fit what you have…"):
                        request_data = st.session_state.request_data
                        time_limit = request_data["time_available_minutes"]
                        max_total_time = None if time_limit == "60+" else float(time_limit)
                        retrieved = hybrid_search(
                            build_recipe_query(request_data),
                            k=FINAL_TOP_K_FORM,
                            diet=request_data.get("diet_restrictions") or None,
                            max_total_time=max_total_time,
                            preferred_ingredients=request_data.get("fridge_items") or None,
                        )
                        vector_scores = [
                            float(recipe["vector_score"])
                            for recipe in retrieved
                            if recipe.get("vector_score") is not None
                        ]
                        best_score = max(vector_scores, default=0.0)
                        requested_ingredients = request_data.get("fridge_items", []) or request_data.get("pantry_staples", [])
                        coverage_floor = max(1, (2 * len(requested_ingredients) + 2) // 3)
                        ingredient_match = any(
                            recipe.get("ingredient_coverage", 0) >= coverage_floor
                            for recipe in retrieved
                        )
                        if retrieved and (best_score >= MIN_SCORE or ingredient_match):
                            suggestions = generate_rag_recipes(
                                request_data,
                                retrieved,
                                api_key,
                                st.session_state.variation,
                            )
                            st.session_state.recipes = suggestions.recipes
                            st.session_state.retrieval_fallback = False
                        else:
                            fallback = generate_fallback_recipe(request_data, api_key)
                            st.session_state.recipes = [fallback]
                            st.session_state.retrieval_fallback = True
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
                    provider_label = get_llm_provider().title()
                    status = (exc.status or "").upper()
                    detail = (exc.message or "").lower()
                    if exc.code == 429 or status == "RESOURCE_EXHAUSTED":
                        st.error(f"{provider_label} is rate-limiting requests or the quota is temporarily exhausted. Wait a little, then try again.")
                    elif exc.code in {401, 403} or "api_key_invalid" in detail or "api key not valid" in detail:
                        st.error(f"{provider_label} rejected the API key. Check the provider key in .env.")
                    elif exc.code >= 500:
                        st.error(f"{provider_label} is temporarily unavailable. Please wait a moment and try again.")
                    else:
                        st.error("Gemini returned an API error. Review the technical details below, then try again.")
                    with st.expander("Technical details"):
                        st.code(f"HTTP {exc.code} · {exc.status or 'API error'}: {exc.message or 'No further details'}")
                except Exception as exc:
                    st.session_state.generate = False
                    st.error(f"Cookable couldn’t connect to {get_llm_provider().title()}. Check your internet connection, then try again.")
                    with st.expander("Technical details"):
                        st.code(str(exc))

        if st.session_state.get("recipes"):
            if st.session_state.get("retrieval_fallback"):
                st.info("I couldn't find a close match in my recipe collection")
            st.markdown('<h2 class="results-heading">Your recipe ideas</h2>', unsafe_allow_html=True)
            recipe_columns = st.columns(3, gap="medium")
            for number, recipe in enumerate(st.session_state.recipes, start=1):
                with recipe_columns[(number - 1) % 3]:
                    render_recipe(
                        recipe,
                        number,
                        st.session_state.recipe_generation,
                        ai_suggestion=st.session_state.get("retrieval_fallback", False),
                    )
            if st.button("Regenerate for different ideas", use_container_width=True):
                st.session_state.variation += 1
                st.session_state.recipe_generation += 1
                st.session_state.generate = True
                st.rerun()

else:
    with st.container(key="chef-chat-panel"):
        st.markdown('<h2 class="results-heading">Ask the chef</h2>', unsafe_allow_html=True)
        st.markdown('<p class="chat-intro">Ask about recipes, ingredients, cooking methods, or substitutions.</p>', unsafe_allow_html=True)
        st.session_state.setdefault("chef_chat_history", [])
        if st.button("Clear chat", key="clear-chef-chat"):
            st.session_state.chef_chat_history = []
            st.rerun()

        suggested_questions = [
            "How long should I soak chana for chole?",
            "Can I make palak paneer with spinach?",
            "What can I use instead of cream?",
        ]
        st.markdown('<p class="chat-suggestion-label">Try asking</p>', unsafe_allow_html=True)
        suggestion_columns = st.columns(3, gap="small")
        for index, suggestion in enumerate(suggested_questions):
            with suggestion_columns[index]:
                st.button(
                    suggestion,
                    key=f"chat-suggest-{index}",
                    use_container_width=True,
                    on_click=select_chat_prompt,
                    args=(suggestion,),
                )

        for message in st.session_state.chef_chat_history:
            avatar = str(HEADER_LOGO_PATH) if message["role"] == "assistant" else "user"
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])
                if message.get("tool_calls"):
                    with st.expander("How I found this"):
                        for call_number, call in enumerate(message["tool_calls"], start=1):
                            st.markdown(f"**{call_number}. `{call['tool']}`**")
                            st.json(call.get("inputs", {}))
                if message.get("sources"):
                    with st.expander("Sources"):
                        for source in message["sources"]:
                            source_name = html.escape(source.get("name", "Recipe"))
                            source_url = html.escape(source.get("url", ""), quote=True)
                            if source_url:
                                st.markdown(
                                    f'<a href="{source_url}" target="_blank" '
                                    f'rel="noopener noreferrer">{source_name}</a>',
                                    unsafe_allow_html=True,
                                )
                            else:
                                st.markdown(source_name)

    question = st.chat_input("Ask the chef…", key="chef-chat-input")
    suggested_question = st.session_state.pop("pending_chat_prompt", None)
    question = question or suggested_question
    if question:
        chat_history = st.session_state.chef_chat_history
        st.session_state.chef_chat_history = chat_history + [
            {"role": "user", "content": question}
        ]
        selected_diets = list(st.session_state.get("diet_restrictions", []))
        query = build_chat_search_query(question, selected_diets)
        try:
            with st.spinner("Searching your recipe collection…"):
                if USE_AGENT:
                    agent_result = run_chef_agent(
                        question,
                        st.session_state.chef_chat_history[:-1],
                        selected_diets,
                        get_llm_api_key(),
                    )
                    answer = agent_result["answer"]
                    sources = agent_result["sources"]
                    tool_calls = agent_result["tool_calls"]
                else:
                    sources = hybrid_search(
                        query,
                        k=FINAL_TOP_K_CHAT,
                        diet=selected_diets or None,
                    )
                    best_score = max(
                        (float(source["vector_score"]) for source in sources
                         if source.get("vector_score") is not None),
                        default=0.0,
                    )
                    answer = (
                        NO_CHAT_ANSWER
                        if not sources or best_score < MIN_SCORE
                        else generate_chat_answer(
                            question,
                            sources,
                            selected_diets,
                            history=chat_history[-6:],
                        )
                    )
                    tool_calls = [
                        {
                            "tool": "search_recipes",
                            "inputs": {
                                "query": query,
                                "diet": selected_diets or None,
                                "max_time": None,
                            },
                        }
                    ]
            st.session_state.chef_chat_history.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "tool_calls": tool_calls,
                }
            )
            st.rerun()
        except Exception as exc:
            st.session_state.chef_chat_history.append(
                {
                    "role": "assistant",
                    "content": "I couldn't reach the recipe assistant just now. Please try again.",
                    "sources": [],
                }
            )
            st.error(f"Chat request failed: {exc}")
