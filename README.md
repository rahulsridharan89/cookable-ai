# Cookable

Cookable suggests recipes from ingredients at home. Week 1 used a Streamlit form and Gemini to generate recipe ideas. Week 2 adds a recipe collection, hybrid retrieval, grounded answers, and an agentic chat.

## What changed from Week 1

- Added `prepare_data.py` to clean the recipe CSV into an English-only RAG dataset.
- Added `synonyms.py` and `ingest.py` to add Indian/English ingredient aliases and index recipes in Pinecone using local MiniLM embeddings.
- Added `retriever.py` for BM25 plus Pinecone hybrid search, filtering, and recipe metadata.
- Connected the fridge form to retrieved recipes. Gemini/OpenRouter adapts the best three retrieved records; Pydantic validates the output and each suggestion cites its source.
- Added the “Ask the chef” chat using a LangGraph tool-calling agent. It can search recipes, fetch recipe details, find substitutions, and make YouTube search links. Answers cite recipe names and refuse unrelated questions.
- Added an OpenRouter provider while keeping Gemini as a fallback, plus an evaluation harness in `eval/`.

## Architecture

```text
Recipe CSV (downloaded locally; not tracked by Git)
  -> prepare_data.py
  -> data/recipes_clean.csv
  -> ingest.py: one recipe per vector, MiniLM embeddings + ingredient synonyms
  -> Pinecone (recipe metadata contains the full ingredients and instructions)

Fridge form -> hybrid retrieval (BM25 + Pinecone) -> RAG chain -> 3 cited suggestions
Ask the chef -> LangGraph tool-calling agent -> hybrid retrieval / recipe details
Both paths -> OpenRouter: openai/gpt-oss-120b -> grounded answer, citation, or refusal
```

The form retrieves up to five recipes and asks the LLM to choose and adapt three, using only those records. The chat retrieves up to four recipes and can call tools for more detail. The app aims to refuse when the collection cannot answer or the question is outside cooking; partial evidence should produce a limited answer that names what is missing.

## Why OpenRouter

We switched the default provider from Gemini to OpenRouter because the Gemini free tier allowed 20 requests per day at the time of the switch. That was not enough for agent development and repeated evaluation runs. The default is `openai/gpt-oss-120b`; Gemini remains available by setting `LLM_PROVIDER=gemini` and supplying `GEMINI_API_KEY`.

## RAG settings

Settings live in `config.py` and are printed by the app at startup.

| Setting | Value | Meaning |
|---|---:|---|
| Chunking | One recipe per chunk | No splitting across recipes; the full recipe is kept in Pinecone metadata. |
| Embedded text | Name, cuisine, course, diet, ingredients, matching synonyms | Search-focused text; instructions are excluded from embedding input. Text is shortened if it exceeds the model’s approximate 256-token input window. |
| Embedding model | `all-MiniLM-L6-v2` | Local sentence-transformers model; 384 dimensions. |
| Pinecone index | `cookable-recipes` | Serverless, AWS `us-east-1`, cosine metric. |
| BM25 top-k | 10 | Keyword candidates. |
| Pinecone vector top-k | 10 | Vector candidates. |
| Form final top-k | 5 | Recipes sent to the form RAG chain. |
| Chat final top-k | 4 | Recipes returned to chat tools. |
| Hybrid weights | `(0.5, 0.5)` | Equal BM25 and vector weights in the ensemble retriever. |
| `MIN_SCORE` | `0.45` | Provisional Pinecone cosine threshold applied to vector results. It is not an RRF fused-score threshold. |

## Dataset

Cookable uses the **6000+ Indian Food Recipes Dataset** by Kanishka Jain, available from [Kaggle](https://www.kaggle.com/datasets/kanishk307/6000-indian-food-recipes-dataset). The source data is not included in this repository; `data/` is ignored by Git.

1. Download the cleaned CSV from Kaggle and extract it if it arrives as a ZIP.
2. Place `Cleaned_Indian_Food_Dataset.csv` in the project’s `data/` folder. `prepare_data.py` also checks `Data/` and accepts a CSV path as an argument.
3. Run `prepare_data.py` to create `data/recipes_clean.csv`.

The script prints source columns, row count and sample rows, then reports dropped rows and the cleaned row count.

## Setup

From the project root on macOS:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `OPENROUTER_API_KEY` and `PINECONE_API_KEY`. Keep `LLM_PROVIDER=openrouter` and `OPENROUTER_MODEL=openai/gpt-oss-120b` for the default setup. The same OpenRouter key is used for recipe images; `OPENROUTER_IMAGE_MODEL` defaults to `openai/gpt-image-2.6-flare`. Add `GEMINI_API_KEY` only if you plan to use the Gemini fallback. Never commit `.env` or real keys.

Recipe photos first use the dataset's image URL. If that URL is unavailable, Cookable generates a recipe-specific illustration from the displayed title, cuisine, and ingredients. Generated images are stored under `data/generated_recipe_images/`, which is ignored by Git, and reused for later searches. Each new recipe image uses OpenRouter image credits; generation is optional and the app keeps its local placeholder if the image request fails.

## Run the data pipeline and app

```sh
source .venv/bin/activate
python prepare_data.py
python ingest.py
streamlit run app.py
```

`ingest.py` downloads the sentence-transformers model on first use, creates the Pinecone index if needed, then upserts stable recipe IDs in batches. Stop Streamlit with Control+C.

## Run the evaluation

The eval uses `eval/questions.csv`, calls the configured chat pipeline without the Streamlit response cache, and asks the configured OpenRouter model to judge relevance, faithfulness, and refusal correctness. OpenRouter usage and cost are recorded when available.

```sh
source .venv/bin/activate
python eval/run_eval.py --output eval/results_v2.csv
```

Use a new output filename for a fresh run so earlier results remain available. The eval needs the OpenRouter key and a working Pinecone index. It sends each chat question and a judge request to OpenRouter, so each run uses API credits.

## Iterations and evaluation

### Retrieval

The initial vector-only retrieval ranked the best Palak Paneer recipe 11th for “spinach paneer tomatoes.” Adding Indian/English ingredient synonyms improved matching, and combining BM25 with Pinecone made keyword matches available alongside vector results.

### Eval v1 to v2

Eval v1 found over-refusal: four in-scope questions were refused even though relevant records had been retrieved. The refusal path had a hard relevance gate and the agent prompt did not consistently encourage partial answers. The gate used Pinecone cosine scores (not the RRF fused score); the fix removed the final hard refusal gate, clarified partial-answer behavior, and added a source-grounded fallback. Repeated identical searches are cached within an agent turn. The full eval bypasses response caches.

| Metric | v1 | v2 |
|---|---:|---:|
| Average retrieval relevance | 3.55/5 | 3.55/5 |
| Faithfulness | 95% | 100% |
| Refusal accuracy | 75% | 80% |
| Average chat latency | 3.05s | 4.20s |
| Maximum chat latency | 22.79s | 31.16s |
| Total OpenRouter cost | $0.010779 | $0.012377 |

Refusal accuracy improved by five percentage points and faithfulness reached 100% in v2. Average latency and cost increased because recovery responses can make an additional LLM call. See `eval/results_v1.csv` and `eval/results_v2.csv` for per-question results.

## Roadmap

- Redesign the UI around a clearer recipe discovery flow.
- Accept a fridge photo and identify ingredients with vision.
- Add user memory for preferences and previous meals.
- Add agent tools for meal planning, pantry tracking, and nutrition data.
- Explore GraphRAG for connected recipes, ingredients, and substitutions.

## Project structure

- `app.py`: Streamlit UI, fridge form, and chat tab
- `config.py`: provider, model, and RAG settings
- `prepare_data.py`: recipe dataset cleaning
- `ingest.py`: embedding and Pinecone upsert
- `synonyms.py`: Indian and English ingredient names
- `retriever.py`: BM25, Pinecone, and hybrid retrieval
- `prompts.py`, `llm.py`: grounded prompts and provider-aware LLM calls
- `chef_agent.py`: LangGraph chat agent and tools
- `eval/`: questions and saved evaluation results

`.env` and `data/` are excluded by `.gitignore`; download and prepare the dataset locally.
