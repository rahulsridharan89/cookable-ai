# CookableAI

A beginner-friendly Streamlit app that suggests recipes from ingredients at home using the Google Gemini API.

## Requirements

- macOS with Python 3 installed
- An API key from [Google AI Studio](https://aistudio.google.com/app/apikey)

## Setup on macOS

Open Terminal, go to this project folder, then run:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` in a text editor and replace `your_api_key_here` with your Gemini API key. Keep the key private; `.env` is excluded from Git.

## Run

```sh
source .venv/bin/activate
streamlit run app.py
```

Streamlit prints a local address (usually `http://localhost:8501`) to open in your browser. Stop the app with Control+C in Terminal.

## Change the model

Edit `MODEL_NAME` in `config.py`. The default is `gemini-3.8-flash`.

## Project structure

- `app.py`: Streamlit inputs and recipe cards
- `config.py`: model and app settings
- `prompts.py`: recipe instructions sent to Gemini
- `llm.py`: Gemini API call and one retry for invalid structured output
- `schemas.py`: Pydantic response validation

The LLM integration is isolated so a recipe retrieval step can be added later.
