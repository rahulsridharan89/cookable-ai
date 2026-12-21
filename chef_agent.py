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


def _source_score(recipe: dict[str, Any]) -> float:
    """Return a sortable Pinecone score when one is available."""
    try:
        return float(recipe.get("vector_score") or 0)
    except (TypeError, ValueError):
        return 0.0


def _source_relevance(recipe: dict[str, Any], question: str) -> tuple[int, float]:
    """Prefer recipe records that share the user's concrete query terms."""
    stopwords = {
        "what", "with", "from", "make", "does", "need", "long", "should",
        "under", "minutes", "minute", "recipe", "please", "have", "into",
        "this", "that", "there", "some", "tell", "give", "find", "using",
    }
    terms = {
        term for term in re.findall(r"[a-z]+", question.casefold())
        if len(term) > 2 and term not in stopwords
    }
    evidence = f"{recipe.get('name', '')} {recipe.get('full_text', '')}".casefold()
    overlap = sum(term in evidence for term in terms)
    return overlap, _source_score(recipe)


def _make_tools(
    sidebar_diets: list[str],
    recipe_cache: dict[str, dict[str, Any]],
    call_log: list[dict[str, Any]],
):
    """Create per-question tools with diet scope and source cache bound in."""
    search_cache: dict[tuple[str, str, Optional[int]], str] = {}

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
        when they give a time limit. Results contain recipe_id, name, Pinecone
        vector_score, hybrid_score, url, and a short summary. Sidebar
        restrictions are always enforced.
        """
        args = {"query": query, "diet": diet, "max_time": max_time}
        call_log.append({"tool": "search_recipes", "inputs": args})
        cache_key = (
            " ".join(query.casefold().split()),
            (diet or "").casefold().strip(),
            max_time,
        )
        if cache_key in search_cache:
            return search_cache[cache_key]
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
                    "score": recipe.get("vector_score"),
                    "vector_score": recipe.get("vector_score"),
                    "hybrid_score": recipe.get("score"),
                    "url": recipe.get("url", ""),
                    "summary": str(recipe.get("full_text", ""))[:700],
                }
            )
            if len(results) >= FINAL_TOP_K_CHAT:
                break
        serialized = json.dumps(results, ensure_ascii=False)
        search_cache[cache_key] = serialized
        return serialized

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
restriction, even if a tool argument or recipe suggests otherwise. Refuse only
when none of the retrieved recipes are relevant to the cooking question, or
when the question is unrelated to cooking. If a recipe is partially relevant,
answer the part supported by its details and clearly say which requested detail
the recipe collection does not provide (for example, report "soak overnight"
without inventing an exact number of hours). For an in-scope question, never
return the refusal phrase when even one result addresses part of the request;
give the supported part and name what is missing. Never infer nutrition labels
or health claims such as "high-protein" from ingredients or a recipe title;
make such claims only when the recipe text explicitly supports them. Do not
answer off-topic questions. Keep answers concise and use only retrieved recipe
evidence and outputs from the other tools."""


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
    usage_totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "cost_available": True,
        "model_calls": 0,
        "cost_missing_calls": 0,
    }
    tools = _make_tools(diet_restrictions, recipe_cache, call_log)
    if provider == "openrouter":
        answer_model = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=OPENROUTER_BASE_URL,
            temperature=0.1,
            max_retries=2,
            timeout=30.0,
            extra_body={"reasoning": {"effort": "low"}},
        )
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
        answer_model = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.1,
            retries=2,
            request_timeout=30,
        )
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

    def record_usage(response: Any) -> None:
        """Aggregate token and exact cost metadata from one model response."""
        metadata = getattr(response, "response_metadata", {}) or {}
        raw_usage = (
            metadata.get("token_usage")
            or metadata.get("usage")
            or getattr(response, "usage", None)
            or {}
        )
        if hasattr(raw_usage, "model_dump"):
            raw_usage = raw_usage.model_dump()
        elif hasattr(raw_usage, "dict"):
            raw_usage = raw_usage.dict()
        standard_usage = getattr(response, "usage_metadata", {}) or {}
        if hasattr(standard_usage, "model_dump"):
            standard_usage = standard_usage.model_dump()
        usage = raw_usage or standard_usage
        usage_totals["model_calls"] += 1
        usage_totals["prompt_tokens"] += int(
            usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
        )
        usage_totals["completion_tokens"] += int(
            usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
        )
        usage_totals["total_tokens"] += int(
            usage.get("total_tokens", 0)
            or usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
            or 0
        )
        cost = raw_usage.get("cost") if isinstance(raw_usage, dict) else None
        if cost is None:
            cost = metadata.get("cost")
        if cost is None:
            usage_totals["cost_available"] = False
            usage_totals["cost_missing_calls"] += 1
        else:
            usage_totals["cost_usd"] += float(cost)

    def agent_node(state: ChefAgentState) -> dict[str, Any]:
        response = model.invoke([SystemMessage(content=system_prompt)] + state["messages"])
        record_usage(response)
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
    if is_refusal and sources:
        evidence = [
            {"name": source.get("name", ""), "full_text": source.get("full_text", "")}
            for source in sources
        ]
        recovery_prompt = (
            f"Question: {question}\nDiet restrictions: {restrictions}\n"
            f"Recipe records: {json.dumps(evidence, ensure_ascii=False)}\n\n"
            "Answer only from the records. Since the search returned records, assess whether any is "
            "partially relevant. If so, give the supported information and state what is missing; "
            "do not refuse. Refuse only if every record is unrelated. Do not infer nutrition claims "
            "from a recipe title or ingredients. Cite each factual recipe claim as (Source: exact name)."
        )
        try:
            recovery = answer_model.invoke([
                SystemMessage(content="You are an evidence-only recipe assistant. Follow the user's diet restrictions."),
                HumanMessage(content=recovery_prompt),
            ])
            record_usage(recovery)
            recovered_answer = recovery.content if isinstance(recovery.content, str) else str(recovery.content)
            if recovered_answer.strip() and NO_CHAT_ANSWER.casefold() not in recovered_answer.casefold():
                answer = recovered_answer.strip()
                is_refusal = False
        except Exception:
            pass
    if is_refusal and sources:
        # If search returned records for an in-scope recipe question, surface
        # the best matching record and its literal source text instead of
        # dropping all evidence behind a generic refusal.
        source = max(sources, key=lambda item: _source_relevance(item, question))
        if source:
            name = str(source.get("name", "Recipe"))
            full_text = str(source.get("full_text", ""))
            question_terms = [
                term for term in re.findall(r"[a-z]+", question.casefold())
                if len(term) > 3 and term not in {"what", "with", "from", "make", "does", "need", "long", "should", "under", "minutes", "recipe", "please"}
            ]
            lines = [line.strip() for line in full_text.splitlines() if line.strip()]
            matching = [
                line for line in lines
                if any(term in line.casefold() for term in question_terms)
                and (line.casefold().startswith("ingredients:") or line.casefold().startswith("instructions:") or len(line) > 80)
            ]
            excerpt = matching[0][:500] if matching else ""
            answer = f"A related recipe in the collection is **{name}**."
            if excerpt:
                answer += f" Its record says: {excerpt}"
            answer += f" (Source: {name})"
            is_refusal = False
    explicit_protein_claim = any(
        re.search(
            r"(?i)\b(?:high[-\u2010-\u2015 ]protein|high in protein|protein[-\u2010-\u2015 ]rich|protein[-\u2010-\u2015 ]packed|\d+(?:\.\d+)?\s*g(?:ram)?s? protein|protein per serving)\b",
            str(source.get("full_text", "")),
        )
        for source in sources
    )
    if not explicit_protein_claim:
        answer = re.sub(
            r"(?i)(?<![\w-])(?:high(?:[-\u2010-\u2015 ]| in )protein|protein[-\u2010-\u2015 ]rich|protein[-\u2010-\u2015 ]packed|good amount of protein|packed with protein|provides[^.!?\n]*\bprotein\b)[^.!?\n]*[.!?]?",
            "",
            answer,
        ).strip()
    has_citation = any(
        f"(Source: {recipe.get('name', '')})".casefold() in answer.casefold()
        for recipe in sources if recipe.get("name")
    )
    if not is_refusal and (
        (sources and not has_citation)
        or (not sources and not any(call["tool"] == "find_substitute" for call in call_log))
    ):
        answer = NO_CHAT_ANSWER
    if answer.strip().casefold().rstrip(".") == NO_CHAT_ANSWER.casefold() and sources:
        # Final guard: do not emit a hard refusal after a successful in-scope
        # search. The source title and citation are directly grounded in the
        # retriever result, even when the model declines to synthesize prose.
        source = max(sources, key=lambda item: _source_relevance(item, question))
        name = str(source.get("name", "Recipe"))
        answer = f"A related recipe in the collection is **{name}**. (Source: {name})"
    usage_totals["cost_usd"] = (
        round(float(usage_totals["cost_usd"]), 10)
        if usage_totals["cost_available"]
        else None
    )
    return {
        "answer": answer,
        "sources": sources,
        "tool_calls": call_log,
        "usage": usage_totals,
    }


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
    use_cache: bool = True,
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
    if not use_cache:
        return _run_chef_agent_uncached(
            question,
            history,
            list(diet_restrictions),
            provider,
            model_name,
            resolved_api_key,
        )
    return _cached_chef_agent_turn(
        question,
        history,
        tuple(diet_restrictions),
        provider,
        model_name,
        fingerprint,
        resolved_api_key,
    )
