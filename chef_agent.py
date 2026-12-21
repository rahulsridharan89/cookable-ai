"""LangGraph chef agent and its recipe collection tools."""

from __future__ import annotations

import json
import hashlib
import re
from pathlib import Path
from typing import Annotated, Any, Optional, TypedDict
from urllib.parse import quote_plus

from dotenv import load_dotenv
import streamlit as st
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from config import (
    FINAL_TOP_K_CHAT,
    MIN_SCORE,
    OPENROUTER_BASE_URL,
    get_llm_api_key,
    get_llm_model,
    get_llm_provider,
)
from llm import NO_CHAT_ANSWER, RESTRICTED_TERMS
from retriever import hybrid_search

MAX_TOOL_CALLS = 5


class ChefAgentState(TypedDict):
    """Per-question graph state with chat messages and tool-call budget."""

    messages: Annotated[list[AnyMessage], add_messages]
    tool_calls_used: int


class ChefAgentError(RuntimeError):
    """Raised when the chef agent cannot complete its graph run."""


def _diet_ok(recipe: dict[str, Any], restrictions: list[str]) -> bool:
    text = str(recipe.get("full_text", "")).casefold()
    for restriction in restrictions:
        pattern = RESTRICTED_TERMS.get(restriction.casefold())
        if pattern and re.search(pattern, text, flags=re.IGNORECASE):
            return False
    return True


def _make_tools(
    sidebar_diets: list[str],
    recipe_cache: dict[str, dict[str, Any]],
    call_log: list[dict[str, Any]],
):
    """Create per-question tools with diet scope and source cache bound in."""

    @tool
    def search_recipes(
        query: str,
        diet: Optional[str] = None,
        max_time: Optional[int] = None,
    ) -> str:
        """Search the recipe collection for up to four relevant recipes.

        Use this first for recipe questions. Include the user's ingredients,
        dish, cuisine, and useful technique terms in query. Pass a diet such as
        vegan or vegetarian when the user requests one, and max_time in minutes
        when they give a time limit. Results contain recipe_id, name, score,
        url, and a short summary. Sidebar restrictions are always enforced.
        """
        args = {"query": query, "diet": diet, "max_time": max_time}
        call_log.append({"tool": "search_recipes", "inputs": args})
        effective_diets = list(sidebar_diets)
        if diet:
            for selected in re.split(r"[,;]", diet):
                selected = selected.strip().casefold()
                if selected and selected not in [item.casefold() for item in effective_diets]:
                    effective_diets.append(selected)

        candidates = hybrid_search(
            query,
            k=max(FINAL_TOP_K_CHAT * 3, 12),
            diet=effective_diets or None,
            max_total_time=float(max_time) if max_time is not None else None,
        )
        if effective_diets and len(candidates) < FINAL_TOP_K_CHAT:
            # Recipe diet labels are sparse in this collection. Search broadly,
            # then remove records that explicitly conflict with a restriction.
            candidates += hybrid_search(
                query,
                k=max(FINAL_TOP_K_CHAT * 3, 12),
                diet=None,
                max_total_time=float(max_time) if max_time is not None else None,
            )

        results = []
        seen = set()
        for recipe in candidates:
            recipe_id = recipe.get("recipe_id", "")
            if not recipe_id or recipe_id in seen:
                continue
            seen.add(recipe_id)
            if effective_diets and not _diet_ok(recipe, effective_diets):
                continue
            recipe_cache[recipe_id] = recipe
            results.append(
                {
                    "recipe_id": recipe_id,
                    "name": recipe.get("name", ""),
                    "score": recipe.get("vector_score")
                    if recipe.get("vector_score") is not None
                    else recipe.get("score", 0.0),
                    "url": recipe.get("url", ""),
                    "summary": str(recipe.get("full_text", ""))[:700],
                }
            )
            if len(results) >= FINAL_TOP_K_CHAT:
                break
        return json.dumps(results, ensure_ascii=False)

    @tool
    def get_recipe_details(recipe_id: str) -> str:
        """Get the full ingredients and preparation steps for a search result.

        Call this with a recipe_id returned by search_recipes before giving
        detailed cooking instructions. It returns the source name, ingredients,
        and full instruction text from the recipe collection.
        """
        call_log.append({"tool": "get_recipe_details", "inputs": {"recipe_id": recipe_id}})
        recipe = recipe_cache.get(recipe_id)
        if recipe is None:
            return "Recipe ID was not returned by search_recipes. Search first."
        lines = str(recipe.get("full_text", "")).splitlines()
        ingredients = next((line for line in lines if line.startswith("Ingredients:")), "")
        instructions = next((line for line in lines if line.startswith("Instructions:")), "")
        return json.dumps(
            {
                "recipe_id": recipe_id,
                "name": recipe.get("name", ""),
                "url": recipe.get("url", ""),
                "ingredients": ingredients.removeprefix("Ingredients:").strip(),
                "steps": instructions.removeprefix("Instructions:").strip(),
            },
            ensure_ascii=False,
        )

    @tool
    def find_substitute(ingredient: str) -> str:
        """Find common ingredient substitutes while respecting diet restrictions.

        Use when the user asks for a replacement for a named ingredient.
        The results come from Cookable's built-in substitution list and are
        filtered to avoid conflicts with the selected diet restrictions.
        """
        call_log.append({"tool": "find_substitute", "inputs": {"ingredient": ingredient}})
        substitutions = {
            "cream": ["plain yogurt", "cashew paste", "coconut cream", "silken tofu"],
            "milk": ["soy milk", "oat milk"],
            "butter": ["ghee", "olive oil", "vegan butter"],
            "paneer": ["firm tofu"],
            "yogurt": ["plant-based yogurt", "sour cream"],
            "egg": ["flax egg", "mashed banana"],
            "cheese": ["nutritional yeast", "plant-based cheese"],
        }
        key = ingredient.strip().casefold()
        options = substitutions.get(key, [])
        blocked = []
        active_diets = {item.casefold() for item in sidebar_diets}
        if "vegan" in active_diets or "dairy-free" in active_diets:
            blocked.extend(["plain yogurt", "sour cream", "ghee"])
        if "vegan" in active_diets:
            blocked.append("butter")
        if "nut-free" in active_diets:
            blocked.append("cashew")
        safe_options = [item for item in options if not any(word in item.casefold() for word in blocked)]
        return json.dumps({"ingredient": ingredient, "substitutes": safe_options}, ensure_ascii=False)

    @tool
    def youtube_link(recipe_name: str) -> str:
        """Return a YouTube recipe search URL for a retrieved recipe name.

        Use this when the user asks for a video. Prefer a recipe name returned
        by search_recipes so the video search matches a source from the collection.
        """
        call_log.append({"tool": "youtube_link", "inputs": {"recipe_name": recipe_name}})
        return "https://www.youtube.com/results?search_query=" + quote_plus(
            f"{recipe_name} recipe"
        )

    return [search_recipes, get_recipe_details, find_substitute, youtube_link]


SYSTEM_PROMPT = """You are Cookable's chef, using a recipe collection through tools.
Answer only from tool results. Search the collection before answering any
cooking or recipe question. Never rely on general knowledge or invent facts.
Before recommending a recipe, call get_recipe_details to verify its full
ingredients and steps against the user's request and restrictions. Use
youtube_link for that same recipe when the user asks for a video. Cite each recipe-based claim
inline exactly as (Source: Recipe Name). Respect every selected sidebar diet
restriction, even if a tool argument or recipe suggests otherwise. If the
tools return no recipe that answers the question, or the question is unrelated
to cooking, respond exactly with `I couldn't find that in my recipe collection`.
Do not answer off-topic questions. Keep answers concise and use only retrieved
recipe evidence and outputs from the other tools."""


def _run_chef_agent_uncached(
    question: str,
    history: list[dict[str, str]],
    diet_restrictions: list[str],
    provider: str,
    model_name: str,
    api_key: str,
) -> dict[str, Any]:
    """Run one uncached LangGraph tool-calling turn."""
    recipe_cache: dict[str, dict[str, Any]] = {}
    call_log: list[dict[str, Any]] = []
    tools = _make_tools(diet_restrictions, recipe_cache, call_log)
    if provider == "openrouter":
        model = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=OPENROUTER_BASE_URL,
            temperature=0.1,
            max_retries=2,
            timeout=30.0,
            extra_body={"reasoning": {"effort": "low"}},
        ).bind_tools(tools)
    elif provider == "gemini":
        model = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.1,
            retries=2,
            request_timeout=30,
        ).bind_tools(tools)
    else:
        raise ChefAgentError(f"Unsupported LLM_PROVIDER: {provider}")

    restrictions = ", ".join(diet_restrictions) if diet_restrictions else "none selected"
    system_prompt = f"{SYSTEM_PROMPT}\nSidebar diet restrictions: {restrictions}."

    def agent_node(state: ChefAgentState) -> dict[str, Any]:
        response = model.invoke([SystemMessage(content=system_prompt)] + state["messages"])
        requested_calls = len(getattr(response, "tool_calls", []) or [])
        used = state.get("tool_calls_used", 0)
        if used + requested_calls > MAX_TOOL_CALLS:
            response = AIMessage(content=NO_CHAT_ANSWER)
            return {"messages": [response]}
        return {"messages": [response], "tool_calls_used": used + requested_calls}

    def route_after_agent(state: ChefAgentState) -> str:
        last_message = state["messages"][-1]
        return "tools" if isinstance(last_message, AIMessage) and last_message.tool_calls else END

    graph = StateGraph(ChefAgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    compiled = graph.compile()

    messages: list[AnyMessage] = []
    for item in history[-12:]:
        if item.get("role") == "user":
            messages.append(HumanMessage(content=item.get("content", "")))
        elif item.get("role") == "assistant":
            messages.append(AIMessage(content=item.get("content", "")))
    messages.append(HumanMessage(content=question))

    try:
        result = compiled.invoke(
            {"messages": messages, "tool_calls_used": 0},
            config={"recursion_limit": 20},
        )
    except Exception as exc:
        raise ChefAgentError(f"Chef agent failed: {exc}") from exc

    final_message = result["messages"][-1]
    answer = final_message.content if isinstance(final_message.content, str) else str(final_message.content)
    if not answer or "tool_calls" in getattr(final_message, "additional_kwargs", {}):
        answer = NO_CHAT_ANSWER

    sources = list(recipe_cache.values())
    is_refusal = answer.strip().casefold().rstrip(".") == NO_CHAT_ANSWER.casefold()
    has_search = any(call["tool"] == "search_recipes" for call in call_log)
    relevant_sources = [
        recipe for recipe in sources
        if recipe.get("vector_score") is not None
        and float(recipe["vector_score"]) >= MIN_SCORE
    ]
    has_citation = any(
        f"(Source: {recipe.get('name', '')})".casefold() in answer.casefold()
        for recipe in sources if recipe.get("name")
    )
    if not is_refusal and (
        (has_search and not relevant_sources)
        or (sources and not has_citation)
        or (not sources and not any(call["tool"] == "find_substitute" for call in call_log))
    ):
        answer = NO_CHAT_ANSWER
    return {"answer": answer, "sources": sources, "tool_calls": call_log}


@st.cache_data(ttl=1800, max_entries=128, show_spinner=False)
def _cached_chef_agent_turn(
    question: str,
    history: list[dict[str, str]],
    diet_restrictions: tuple[str, ...],
    provider: str,
    model_name: str,
    api_key_fingerprint: str,
    _api_key: str,
) -> dict[str, Any]:
    """Cache repeat chat turns without including the raw key in cache identity."""
    _ = api_key_fingerprint
    return _run_chef_agent_uncached(
        question,
        history,
        list(diet_restrictions),
        provider,
        model_name,
        _api_key,
    )


def run_chef_agent(
    question: str,
    history: list[dict[str, str]],
    diet_restrictions: list[str],
    api_key: Optional[str] = None,
) -> dict[str, Any]:
    """Run a cached LangGraph turn using the configured LLM provider."""
    load_dotenv(Path(__file__).resolve().parent / ".env")
    provider = get_llm_provider()
    model_name = get_llm_model(provider)
    resolved_api_key = (api_key or get_llm_api_key(provider)).strip()
    if not resolved_api_key or "your_" in resolved_api_key.casefold():
        key_name = "OPENROUTER_API_KEY" if provider == "openrouter" else "GEMINI_API_KEY"
        raise ChefAgentError(f"{key_name} is missing from the project .env file.")
    fingerprint = hashlib.sha256(resolved_api_key.encode("utf-8")).hexdigest()
    return _cached_chef_agent_turn(
        question,
        history,
        tuple(diet_restrictions),
        provider,
        model_name,
        fingerprint,
        resolved_api_key,
    )
