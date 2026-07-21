# aihrms — Policy RAG chatbot (Azure OpenAI + Azure AI Search + LangChain)

Standalone FastAPI practice project: a RAG chatbot answering HR policy questions,
grounded in `data/policies_questions.json` (leave, wages, POSH, grievance, maternity,
working hours, remote work — including the statutory notes/warnings baked into the
question set).

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # then fill in your Azure OpenAI + Azure AI Search values
```

You need:
- An Azure OpenAI resource with a **chat** deployment (e.g. gpt-4o-mini) and an
  **embedding** deployment (e.g. text-embedding-3-small).
- An Azure AI Search resource (the index is created automatically on first write).

## Build the index

```
python scripts/build_index.py
```

## Chat — CLI

```
python scripts/chat.py
```

## Chat — HTTP API

```
uvicorn app.main:app --reload
```

- `GET /health`
- `POST /index/build` — same as the script, callable over HTTP
- `POST /chat` — `{"question": "How many days of maternity leave does the law require?"}`

## Layout

```
app/
  config.py   # env-driven settings (pydantic-settings)
  rag.py      # document loading, embeddings, vector store, QA chain
  main.py     # FastAPI app
scripts/
  build_index.py
  chat.py
data/
  policies_questions.json
```
