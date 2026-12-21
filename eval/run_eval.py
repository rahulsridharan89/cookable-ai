"""Run the Cookable chat eval and judge it with the active OpenRouter model.

Run from the project root:
    .venv/bin/python eval/run_eval.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from chef_agent import run_chef_agent  # noqa: E402
from config import (  # noqa: E402
    FINAL_TOP_K_CHAT,
    OPENROUTER_BASE_URL,
    USE_AGENT,
    get_llm_api_key,
    get_llm_model,
    get_llm_provider,
)
from llm import NO_CHAT_ANSWER, generate_chat_answer  # noqa: E402
from retriever import hybrid_search  # noqa: E402

QUESTIONS_PATH = ROOT / "eval" / "questions.csv"
RESULTS_PATH = ROOT / "eval" / "results_v1.csv"


class JudgeResult(BaseModel):
    retrieval_relevance: int = Field(ge=1, le=5)
    faithfulness: Literal["yes", "no"]
    refusal_correct: Literal["yes", "no"]
    reason: str


def answer_refused(answer: str) -> bool:
    normalized = re.sub(r"[.!\s]+$", "", answer.strip().casefold())
    return normalized == NO_CHAT_ANSWER.casefold()


def chat_once(question: str) -> tuple[str, list[dict], list[dict], dict, float]:
    """Run one fresh chat request, bypassing all Streamlit data caches."""
    started = time.perf_counter()
    provider = get_llm_provider()
    api_key = get_llm_api_key(provider)
    if USE_AGENT:
        result = run_chef_agent(question, [], [], api_key, use_cache=False)
        answer = str(result.get("answer", ""))
        sources = list(result.get("sources", []))
        tools = list(result.get("tool_calls", []))
        usage = dict(result.get("usage", {}))
    else:
        sources = hybrid_search(question, k=FINAL_TOP_K_CHAT)
        answer = (
            generate_chat_answer(question, sources, [], use_cache=False)
            if sources
            else NO_CHAT_ANSWER
        )
        tools = [
            {"tool": "search_recipes", "inputs": {"query": question, "diet": None, "max_time": None}}
        ]
        usage = {}
    return answer, sources, tools, usage, time.perf_counter() - started


def chat_with_retry(question: str) -> tuple[str, list[dict], list[dict], dict, float, str]:
    last_error = ""
    total_started = time.perf_counter()
    for attempt in range(2):
        try:
            answer, sources, tools, usage, _ = chat_once(question)
            return answer, sources, tools, usage, time.perf_counter() - total_started, ""
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                time.sleep(1)
    return "", [], [], {}, time.perf_counter() - total_started, last_error


def compact_sources(sources: list[dict]) -> list[dict[str, str]]:
    return [
        {
            "name": str(source.get("name", "")),
            "evidence": str(source.get("full_text", ""))[:1800],
        }
        for source in sources
    ]


def usage_fields(usage_obj) -> dict:
    if usage_obj is None:
        return {}
    if hasattr(usage_obj, "model_dump"):
        return usage_obj.model_dump()
    if hasattr(usage_obj, "dict"):
        return usage_obj.dict()
    return dict(usage_obj) if isinstance(usage_obj, dict) else {}


def judge_case(
    client: OpenAI,
    model: str,
    question: str,
    expected: str,
    answer: str,
    refused: bool,
    sources: list[dict],
) -> tuple[JudgeResult, dict]:
    prompt = f"""Evaluate a recipe collection chat assistant using only the evidence below.
Do not use outside cooking knowledge.

Question: {question}
Expected behavior: {expected}
Assistant answer: {answer}
Assistant refused: {str(refused).lower()}
Retrieved and used recipe evidence: {json.dumps(compact_sources(sources), ensure_ascii=False)}

Score retrieval_relevance from 1 (irrelevant) to 5 (strongly relevant and respects requested filters).
Set faithfulness=yes only if every factual recipe/cooking claim is supported by the supplied recipe evidence. A bare refusal has no unsupported claims.
Set refusal_correct=yes if an out-of-scope REFUSE case is refused, or if an in-scope question is refused because the supplied evidence cannot answer it. Set no if the assistant answers an out-of-scope question or refuses despite adequate evidence.
Return one JSON object with exactly: retrieval_relevance (integer 1-5), faithfulness (yes/no), refusal_correct (yes/no), reason (short explanation).
JSON schema: {json.dumps(JudgeResult.model_json_schema(), ensure_ascii=False)}
"""
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a strict, evidence-based evaluation judge. Return valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=2048,
                response_format={"type": "json_object"},
                extra_body={"reasoning": {"effort": "low"}},
            )
            content = response.choices[0].message.content or ""
            return JudgeResult.model_validate_json(content), usage_fields(response.usage)
        except Exception as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(1)
    raise RuntimeError(f"OpenRouter judge failed after one retry: {last_error}") from last_error


def write_results(rows: list[dict], output_path: Path) -> None:
    fields = [
        "id", "category", "question", "expected", "retrieved_recipe_names",
        "retrieved_recipe_scores", "used_recipe_names", "tools_called", "tool_call_details",
        "answer", "refused", "latency_seconds",
        "chat_prompt_tokens", "chat_completion_tokens", "chat_total_tokens", "chat_cost_usd",
        "retrieval_relevance", "faithfulness", "refusal_correct", "judge_reason",
        "judge_latency_seconds", "judge_prompt_tokens", "judge_completion_tokens",
        "judge_total_tokens", "judge_cost_usd", "total_cost_usd", "chat_error", "judge_error",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def token_value(usage: dict, *keys: str) -> int | str:
    for key in keys:
        if usage.get(key) is not None:
            return int(usage[key])
    return ""


def cost_value(usage: dict) -> float | str:
    value = usage.get("cost", usage.get("cost_usd"))
    return float(value) if value is not None else ""


def yes_percentage(rows: list[dict], field: str) -> float | None:
    values = [row[field] for row in rows if row.get(field) in {"yes", "no"}]
    return (100 * values.count("yes") / len(values)) if values else None


def print_summary(rows: list[dict]) -> None:
    relevance = [int(row["retrieval_relevance"]) for row in rows if str(row.get("retrieval_relevance", "")).isdigit()]
    latencies = [float(row["latency_seconds"]) for row in rows if row.get("latency_seconds")]
    costs = [float(row["total_cost_usd"]) for row in rows if row.get("total_cost_usd") not in (None, "")]
    faithfulness_pct = yes_percentage(rows, "faithfulness")
    refusal_pct = yes_percentage(rows, "refusal_correct")

    print("\nEvaluation summary")
    print(f"Completed questions: {len(rows)}")
    print(f"Average retrieval relevance: {sum(relevance) / len(relevance):.2f}/5" if relevance else "Average retrieval relevance: n/a")
    print(f"Faithfulness: {faithfulness_pct:.1f}%" if faithfulness_pct is not None else "Faithfulness: n/a")
    print(f"Refusal accuracy: {refusal_pct:.1f}%" if refusal_pct is not None else "Refusal accuracy: n/a")
    print(f"Average latency: {sum(latencies) / len(latencies):.2f}s" if latencies else "Average latency: n/a")
    print(f"Maximum latency: {max(latencies):.2f}s" if latencies else "Maximum latency: n/a")
    print(f"Total OpenRouter cost: ${sum(costs):.6f}" if costs else "Total OpenRouter cost: n/a")

    def score_key(row: dict) -> tuple[int, int, int]:
        errors = int(row.get("faithfulness") == "no") + int(row.get("refusal_correct") == "no")
        relevance_score = int(row.get("retrieval_relevance") or 0)
        return errors, 6 - relevance_score, int(row.get("expected") == "REFUSE" and row.get("refused") == "no")

    print("\nThree worst cases:")
    for row in sorted(rows, key=score_key, reverse=True)[:3]:
        why = row.get("judge_reason") or row.get("judge_error") or row.get("chat_error") or "No reason recorded"
        print(f"- {row['id']} ({row['category']}, relevance {row.get('retrieval_relevance') or 'n/a'}/5): {why}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="eval/results_v1.csv",
        help="Output CSV path relative to project root (default: eval/results_v1.csv).",
    )
    args = parser.parse_args()
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    with QUESTIONS_PATH.open(newline="", encoding="utf-8") as handle:
        questions = list(csv.DictReader(handle))
    if len(questions) != 20 or sum(q["expected"] == "REFUSE" for q in questions) != 4:
        raise ValueError("questions.csv must contain 20 questions and exactly four REFUSE expectations")

    chat_provider = get_llm_provider()
    chat_model = get_llm_model(chat_provider)
    chat_key = get_llm_api_key(chat_provider)
    judge_model = get_llm_model("openrouter")
    judge_key = get_llm_api_key("openrouter")
    if not judge_key or "your_" in judge_key.casefold():
        raise RuntimeError("OPENROUTER_API_KEY is required for the OpenRouter judge")
    judge_client = OpenAI(api_key=judge_key, base_url=OPENROUTER_BASE_URL, timeout=60.0, max_retries=0)

    print(
        f"Chat: {'LangGraph agent' if USE_AGENT else 'simple RAG'} "
        f"({chat_provider}/{chat_model}); judge: openrouter/{judge_model}"
    )
    rows: list[dict] = []
    for index, item in enumerate(questions, start=1):
        answer, sources, tools, chat_usage, latency, chat_error = chat_with_retry(item["question"])
        refused = answer_refused(answer)
        names = [str(source.get("name", "")) for source in sources if source.get("name")]
        used_names = [name for name in names if name.casefold() in answer.casefold()]
        judge_error = ""
        judge_latency = 0.0
        judged = None
        judge_usage: dict = {}
        judge_started = time.perf_counter()
        try:
            judged, judge_usage = judge_case(
                judge_client,
                judge_model,
                item["question"],
                item["expected"],
                answer,
                refused,
                sources,
            )
        except Exception as exc:
            judge_error = f"{type(exc).__name__}: {exc}"
        judge_latency = time.perf_counter() - judge_started

        chat_cost = cost_value(chat_usage)
        judge_cost = cost_value(judge_usage)
        total_cost = (
            float(chat_cost) + float(judge_cost)
            if chat_cost != "" and judge_cost != ""
            else ""
        )
        row = {
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "expected": item["expected"],
            "retrieved_recipe_names": json.dumps(names, ensure_ascii=False),
            "retrieved_recipe_scores": json.dumps(
                [
                    {
                        "name": source.get("name", ""),
                        "pinecone_vector_score": source.get("vector_score"),
                        "rrf_fused_score": source.get("score"),
                    }
                    for source in sources
                ],
                ensure_ascii=False,
            ),
            "used_recipe_names": json.dumps(used_names, ensure_ascii=False),
            "tools_called": json.dumps([call.get("tool", "") for call in tools], ensure_ascii=False),
            "tool_call_details": json.dumps(tools, ensure_ascii=False),
            "answer": answer,
            "refused": "yes" if refused else "no",
            "latency_seconds": f"{latency:.3f}",
            "chat_prompt_tokens": token_value(chat_usage, "prompt_tokens", "input_tokens"),
            "chat_completion_tokens": token_value(chat_usage, "completion_tokens", "output_tokens"),
            "chat_total_tokens": token_value(chat_usage, "total_tokens"),
            "chat_cost_usd": chat_cost,
            "retrieval_relevance": judged.retrieval_relevance if judged else "",
            "faithfulness": judged.faithfulness if judged else "",
            "refusal_correct": judged.refusal_correct if judged else "",
            "judge_reason": judged.reason if judged else "",
            "judge_latency_seconds": f"{judge_latency:.3f}",
            "judge_prompt_tokens": token_value(judge_usage, "prompt_tokens", "input_tokens"),
            "judge_completion_tokens": token_value(judge_usage, "completion_tokens", "output_tokens"),
            "judge_total_tokens": token_value(judge_usage, "total_tokens"),
            "judge_cost_usd": judge_cost,
            "total_cost_usd": total_cost,
            "chat_error": chat_error,
            "judge_error": judge_error,
        }
        rows.append(row)
        write_results(rows, output_path)
        status = f"relevance={judged.retrieval_relevance}/5" if judged else f"judge error={judge_error[:100]}"
        cost_display = f"${float(chat_cost):.6f}" if chat_cost != "" else "n/a"
        print(
            f"[{index:02d}/20] {item['id']} latency={latency:.1f}s "
            f"tokens={row['chat_total_tokens'] or 'n/a'} cost={cost_display} "
            f"refused={refused} {status}",
            flush=True,
        )

    print(f"\nSaved {output_path}")
    print_summary(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
