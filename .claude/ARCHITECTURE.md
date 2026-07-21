# aihrms — Architecture Document

## ⚠️ Naming note

The project folder is named `aihrms` and lives under a `django/` parent directory,
which suggests a full Django-based AI HR Management System. **That is not what
currently exists in this repo.** The codebase is a small, standalone **FastAPI**
service — no Django, no database, no employee/payroll/attendance/recruitment
modules. This document describes what is actually here today. If the intent is
to grow this into a full HRMS, see [Future Direction](#future-direction) below.

## 1. Purpose

**aihrms is a Policy RAG (Retrieval-Augmented Generation) chatbot** that answers
employee questions about HR policy, grounded strictly in a curated dataset of
policy Q&A content. It was built as a practice/prototype project to explore
Azure OpenAI + Azure AI Search + LangChain for a grounded, guardrailed
question-answering use case.

Given a question like *"How many days of maternity leave does the law
require?"*, the system:
1. Embeds the question and retrieves the most relevant policy Q&A entries from
   a vector index.
2. Passes those entries as context to an LLM with a prompt that forces the
   answer to come **only** from the retrieved context (reducing hallucination).
3. Returns the answer plus the source question codes it was grounded in.

### Why this matters
Organizations have large, unwieldy policy documents (leave, wages, POSH,
grievance, maternity, working hours, remote work, anti-bribery, gratuity,
health & safety, IP, social media). Employees often can't find quick, accurate
answers. This project demonstrates a grounded chatbot pattern to solve that,
using a small hand-curated policy dataset rather than raw unstructured PDFs.

## 2. High-level architecture

```
                       ┌─────────────────────────┐
                       │  data/policies_questions │
                       │  .json (245 Q&A entries, │
                       │  12 policy categories)   │
                       └────────────┬─────────────┘
                                    │ load + parse
                                    ▼
                       ┌─────────────────────────┐
                       │   app/rag.py             │
                       │   - load_policy_documents│
                       │   - get_embeddings       │
                       │   - get_vector_store     │
                       │   - get_llm              │
                       │   - get_qa_chain / ask   │
                       └───┬─────────────────┬────┘
                           │                 │
              embeddings   │                 │  chat completion
                           ▼                 ▼
              ┌───────────────────┐   ┌─────────────────────┐
              │ Azure OpenAI       │   │ Azure OpenAI         │
              │ Embeddings         │   │ Chat (e.g. gpt-4o-   │
              │ (text-embedding-*) │   │ mini), temperature=0 │
              └─────────┬──────────┘   └──────────┬───────────┘
                        │                          │
                        ▼                          │
              ┌───────────────────┐                │
              │ Azure AI Search    │◄───────────────┘ (retrieval, k=4)
              │ "policy-rag-index" │
              │ (vector store)     │
              └─────────┬──────────┘
                        │
                        ▼
              ┌─────────────────────────┐
              │  app/main.py (FastAPI)   │
              │  GET  /health             │
              │  POST /index/build        │
              │  POST /chat                │
              └────────────┬─────────────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
      HTTP clients / Swagger    scripts/chat.py (CLI)
```

## 3. Project layout

```
aihrms/
├── .env.example              # template for Azure config (no secrets committed)
├── README.md
├── requirements.txt
├── app/
│   ├── config.py              # pydantic-settings, env-driven config
│   ├── rag.py                 # RAG pipeline: docs → embeddings → vector store → QA chain
│   └── main.py                 # FastAPI app and HTTP routes
├── data/
│   └── policies_questions.json  # source-of-truth policy Q&A dataset
└── scripts/
    ├── build_index.py          # CLI to (re)build the Azure AI Search index
    └── chat.py                  # CLI interactive chatbot
```

## 4. Components

### 4.1 Configuration — `app/config.py`
Uses `pydantic-settings.BaseSettings` to load config from `.env`:
- `azure_openai_endpoint`, `azure_openai_api_key`, `azure_openai_api_version`
  (default `2024-08-01-preview`)
- `azure_openai_chat_deployment`, `azure_openai_embedding_deployment`
- `azure_search_endpoint`, `azure_search_api_key`,
  `azure_search_index_name` (default `policy-rag-index`)
- `policies_json_path` (default `data/policies_questions.json`)

No secrets are hardcoded; `.env` is git-ignored and `.env.example` documents
the required keys.

### 4.2 Data — `data/policies_questions.json`
A static, hand-curated dataset: an array of policy blocks, each with a
`policy_type`, `policy_name`, and a list of `questions`. Covers 12 policy
categories (leave, wages, POSH, grievance, maternity, working hours, remote
work, anti-bribery, gratuity, health & safety, IP, social media) totaling
~245 questions. Each question carries `question_code`, `question_text`,
`field_type`, `is_required`, `help_text`, `order`, `is_active`,
`conditional_questions`/`skip_if` logic, and sometimes HTML `warning_text`
(statutory notes).

This is the single source of truth for what the chatbot can answer — it is
not (yet) generated from real policy PDFs/documents.

### 4.3 RAG pipeline — `app/rag.py`
- `load_policy_documents()` — parses the JSON dataset into LangChain
  `Document` objects (one per question), concatenating question text, help
  text, and HTML-stripped (via BeautifulSoup) warning text into
  `page_content`, tagged with `policy_type` / `policy_name` /
  `question_code` metadata.
- `get_embeddings()` — `AzureOpenAIEmbeddings` client.
- `get_llm()` — `AzureChatOpenAI` client, `temperature=0` for deterministic,
  grounded answers.
- `get_vector_store()` — `AzureSearch` (LangChain community) vector store
  wrapper over the Azure AI Search index.
- `get_qa_chain()` — LangChain `RetrievalQA` ("stuff" chain), retriever
  `k=4`, custom prompt template that restricts the LLM to answering only
  from retrieved context, `return_source_documents=True`.
- `ask(question)` — runs the chain, returns `(answer_text, source_documents)`.

### 4.4 API — `app/main.py`
A single FastAPI app exposing:
| Method | Path           | Purpose                                              |
|--------|----------------|-------------------------------------------------------|
| GET    | `/health`       | Liveness check → `{"status": "ok"}`                   |
| POST   | `/index/build`  | Loads policy docs and pushes them into the vector store |
| POST   | `/chat`          | `{"question": str}` → `{"answer": str, "sources": [...]}` |

### 4.5 CLI scripts
- `scripts/build_index.py` — same indexing logic as `/index/build`, run
  offline/manually.
- `scripts/chat.py` — interactive terminal chat loop against `ask()`.

## 5. Technology stack

| Concern              | Choice                                            |
|-----------------------|----------------------------------------------------|
| Web framework          | FastAPI 0.115 + Uvicorn                            |
| LLM / embeddings        | Azure OpenAI (via `langchain-openai`)               |
| Orchestration            | LangChain 0.3 (`RetrievalQA` chain)                 |
| Vector store              | Azure AI Search (`langchain-community`'s `AzureSearch`) |
| Config                      | `pydantic-settings` + `.env`                          |
| HTML cleanup                 | BeautifulSoup4                                          |
| Persistence (relational)      | **None** — no database in this project                  |

## 6. What is explicitly out of scope today

- No Django (no `manage.py`, `settings.py`, `models.py`, ORM, migrations).
- No relational database of any kind.
- No authentication/authorization.
- No background job processing (no Celery/Redis/queues).
- No frontend (no templates, no SPA) — API + CLI only.
- No Docker/CI/CD/deployment manifests.
- No employee, payroll, attendance, recruitment, or performance modules —
  i.e. this is **not** a full HRMS; it only covers the "policy knowledge
  assistant" slice.

## 7. Future direction

If the goal is to evolve `aihrms` into a genuine AI-powered HR Management
System, this RAG chatbot is a good candidate to become one microservice
(the "policy assistant") within a larger system rather than the system
itself. A fuller HRMS would need, at minimum:
- A Django (or other) backend with real domain models: employees, leave
  requests, attendance, payroll, recruitment/onboarding.
- Authentication and role-based access control.
- A relational database.
- An API layer (DRF or similar) for a real frontend.
- This RAG service reused as an internal AI microservice for policy Q&A,
  called from the main HRMS backend rather than standing alone.

---
*Generated from a full codebase audit on 2026-07-11. Update this document as
the project evolves — especially the "Future Direction" section once real
HRMS modules exist.*
