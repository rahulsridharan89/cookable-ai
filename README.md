# Cookable

A beginner-friendly Streamlit app that suggests recipes from ingredients at home using hybrid retrieval and an LLM provider selected in `.env`.

## Requirements

- macOS with Python 3 installed
- An API key from [OpenRouter](https://openrouter.ai/keys) (default) or [Google AI Studio](https://aistudio.google.com/app/apikey) (Gemini fallback)

## Setup on macOS

Open Terminal, go to this project folder, then run:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` in a text editor, set `OPENROUTER_API_KEY` to your OpenRouter key, and keep `LLM_PROVIDER=openrouter`. Keep real keys private; `.env` is excluded from Git. To use Gemini instead, set `LLM_PROVIDER=gemini` and provide `GEMINI_API_KEY`.

## Run

```sh
source .venv/bin/activate
streamlit run app.py
```

Streamlit prints a local address (usually `http://localhost:8501`) to open in your browser. Stop the app with Control+C in Terminal.

## Change the model

Set `OPENROUTER_MODEL` in `.env` to change the OpenRouter model. The default is `openai/gpt-oss-120b`. Gemini fallback uses `MODEL_NAME` in `config.py`.

## Project structure

- `app.py`: Streamlit inputs and recipe cards
- `config.py`: model and app settings
- `prompts.py`: prompts for grounded recipe generation and chat
- `llm.py`: provider-aware generation, JSON/Pydantic validation, retries, and response caching
- `chef_agent.py`: LangGraph agent tools and provider-backed tool calling
- `schemas.py`: Pydantic response validation

The LangGraph chef can be disabled with `USE_AGENT=False` in `config.py` to use the earlier RAG chat path.
