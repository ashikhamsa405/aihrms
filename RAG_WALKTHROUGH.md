# RAG Walkthrough — What Actually Happens, Step by Step

This doc is for someone new to **RAG** (Retrieval-Augmented Generation) and
**LangChain**. It walks through this project's code in the exact order it
executes, explaining each RAG concept as it comes up. For a bird's-eye
architecture diagram, see [`.claude/ARCHITECTURE.md`](.claude/ARCHITECTURE.md)
instead — this doc is the "how do I read the code line by line" companion.

## What is RAG, in one paragraph?

An LLM (like GPT-4o-mini) only knows what it was trained on — it doesn't know
your company's leave policy. RAG fixes this by **retrieving** relevant text
from your own data at question time, and **stuffing** that text into the
prompt so the LLM can **generate** an answer grounded in it, instead of
guessing. That's the whole idea: Retrieval + Augmented (prompt) + Generation.

This project is a minimal RAG chatbot that answers HR policy questions
(leave, maternity, POSH, wages, etc.) using a small, hand-written Q&A dataset
as its knowledge base.

## The two phases

Every RAG system has two distinct phases that run at different times:

1. **Ingestion (offline, run once / whenever data changes)** — turn your raw
   data into searchable vectors and store them.
2. **Query time (runs on every user question)** — embed the question,
   retrieve similar vectors, generate an answer.

Below, each phase is walked through in the order the code actually runs.

---

## Phase A — Ingestion: building the searchable index

Triggered by running `python scripts/build_index.py`, or hitting
`POST /index/build` on the FastAPI app.

### Step 1 — Load the raw data

File: [`app/rag.py`](app/rag.py) → `load_policy_documents()`

```python
with open(settings.policies_json_path, 'r', encoding='utf-8') as f:
    policies = json.load(f)
```

This reads [`data/policies_questions.json`](data/policies_questions.json),
which is a hand-curated array of ~245 policy Q&A entries across 12
categories (leave, wages, POSH, maternity, remote work, etc.).

### Step 2 — Turn each Q&A entry into a LangChain `Document`

Still in `load_policy_documents()`:

```python
content = f"[{policy_name}] " + "\n".join(parts)
documents.append(Document(
    page_content=content,
    metadata={
        'policy_type': policy_type,
        'policy_name': policy_name,
        'question_code': question['question_code'],
    },
))
```

**Key LangChain concept: `Document`.** It's just a small container —
`page_content` (the text) plus `metadata` (a dict of extra tags you can
filter/display later, e.g. to cite the source). Almost every LangChain
pipeline moves `Document` objects around.

**Beginner note — no chunking here.** Most RAG tutorials include a
"text splitter" step (e.g. `RecursiveCharacterTextSplitter`) to break long
PDFs into ~500-token chunks, because embedding models and LLM context
windows have size limits. This project skips that step entirely, because
each *source unit* (one policy question) is already short — one JSON
question becomes exactly one `Document`. If you later ingest raw policy
PDFs instead of this curated JSON, you would add a splitter here.

### Step 3 — Turn text into vectors ("embeddings")

File: [`app/rag.py`](app/rag.py) → `get_embeddings()`

```python
def get_embeddings():
    return AzureOpenAIEmbeddings(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        azure_deployment=settings.azure_openai_embedding_deployment,
    )
```

**Key RAG concept: embeddings.** An embedding model turns text into a list
of numbers (a vector), positioned in space so that *semantically similar*
text ends up *numerically close*. "How many days of maternity leave?" and
"maternity leave duration" would land near each other, even without sharing
words. This is what makes semantic search possible (as opposed to plain
keyword search). This project uses an Azure OpenAI embedding deployment
(e.g. `text-embedding-3-small`) via LangChain's `AzureOpenAIEmbeddings`.

### Step 4 — Connect to the vector store

File: [`app/rag.py`](app/rag.py) → `get_vector_store()`

```python
def get_vector_store():
    return AzureSearch(
        azure_search_endpoint=settings.azure_search_endpoint,
        azure_search_key=settings.azure_search_api_key,
        index_name=settings.azure_search_index_name,
        embedding_function=get_embeddings().embed_query,
    )
```

**Key RAG concept: vector store.** A database specialized for storing
vectors and doing fast "nearest neighbor" similarity search. This project
uses **Azure AI Search** (via LangChain's `AzureSearch` wrapper) as the
vector store, with the index name `policy-rag-index`. Note it's handed
`get_embeddings().embed_query` — the vector store will call this function
itself whenever it needs to embed something.

### Step 5 — Embed and store every document

File: [`app/main.py`](app/main.py) (`POST /index/build`) or
[`scripts/build_index.py`](scripts/build_index.py):

```python
documents = load_policy_documents()
vector_store = get_vector_store()
vector_store.add_documents(documents)
```

`add_documents()` is doing the real work under the hood: for every
`Document`, it calls the embedding function on `page_content` to get a
vector, then writes `{vector, text, metadata}` into the Azure AI Search
index. If the index doesn't exist yet, Azure AI Search creates it
automatically on first write.

**After this step, ingestion is done.** The knowledge base now lives in
Azure AI Search as ~245 searchable vectors. You only re-run this phase when
the policy data changes.

---

## Phase B — Query time: answering a question

Triggered by `POST /chat` with `{"question": "..."}`, or the interactive
loop in [`scripts/chat.py`](scripts/chat.py).

### Step 1 — Build the LLM client

File: [`app/rag.py`](app/rag.py) → `get_llm()`

```python
def get_llm():
    return AzureChatOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        azure_deployment=settings.azure_openai_chat_deployment,
        temperature=1,
    )
```

This is a plain chat LLM client (e.g. `gpt-4o-mini` deployment on Azure).
On its own it knows nothing about your policies — that's what retrieval is
for.

> **Discrepancy to be aware of:** the architecture doc says
> `temperature=0` "for deterministic, grounded answers," but the code
> currently sets `temperature=1`, which makes answers less deterministic
> and more prone to wording drift/hallucination. For a strictly-grounded
> Q&A bot, `temperature=0` is usually the better choice — worth fixing if
> you want consistent, repeatable answers.

### Step 2 — Wrap the vector store as a "retriever"

File: [`app/rag.py`](app/rag.py) → `get_qa_chain()`

```python
vector_store = get_vector_store()
retriever = vector_store.as_retriever(k=4)
```

**Key LangChain concept: retriever.** A thin wrapper around the vector
store whose only job is: given a text query, return the top-`k` most
similar `Document`s. Here `k=4` — every question retrieves the 4 closest
policy Q&A entries.

### Step 3 — Define the prompt template

File: [`app/rag.py`](app/rag.py) → `PROMPT_TEMPLATE`

```python
PROMPT_TEMPLATE = """You are an HR policy assistant. Answer the employee's question using ONLY the policy context below.
If the context doesn't contain the answer, say you don't have that information instead of guessing.

Context:
{context}

Question: {question}

Answer:"""
```

**Key RAG concept: grounding / prompt engineering.** This is the
"augmented" part of RAG. The `{context}` slot will be filled with the
retrieved documents' text, and `{question}` with the user's question. The
explicit instruction "using ONLY the policy context below... say you don't
have that information instead of guessing" is what reduces hallucination —
without it, the LLM might confidently make up a policy that doesn't exist.

### Step 4 — Assemble the RetrievalQA chain

Still in `get_qa_chain()`:

```python
return RetrievalQA.from_chain_type(
    llm=get_llm(),
    chain_type='stuff',
    retriever=vector_store.as_retriever(k=4),
    chain_type_kwargs={'prompt': prompt},
    return_source_documents=True,
)
```

**Key LangChain concept: chain.** A chain wires multiple steps (retrieve →
format prompt → call LLM) into one callable object. `RetrievalQA` is a
prebuilt LangChain chain specifically for this retrieve-then-answer
pattern. `chain_type='stuff'` means "stuff" (concatenate) all retrieved
documents directly into the `{context}` slot in one LLM call — the
simplest strategy, fine when, like here, you only retrieve a handful of
short documents. (Alternatives like `map_reduce` or `refine` exist for
when retrieved context is too large to fit in one prompt.)

### Step 5 — Run the chain

File: [`app/rag.py`](app/rag.py) → `ask()`

```python
def ask(question: str):
    result = get_qa_chain().invoke({'query': question})
    return result['result'], result.get('source_documents', [])
```

`.invoke({'query': question})` runs the full pipeline in one call:

1. Embed the question using the same embedding function from Phase A.
2. Similarity-search Azure AI Search for the top 4 closest `Document`s.
3. Fill the prompt template's `{context}` with those 4 documents' text and
   `{question}` with the user's question.
4. Send the filled prompt to the Azure OpenAI chat deployment.
5. Return `result['result']` (the answer text) and
   `result['source_documents']` (the 4 `Document`s actually used, so you
   can show citations).

### Step 6 — Return the answer with sources

File: [`app/main.py`](app/main.py), `POST /chat`:

```python
answer, sources = ask(question)
# sources' metadata (question_code) is deduped/sorted and returned
# alongside the answer, e.g. {"answer": "...", "sources": ["MAT-003", "MAT-007"]}
```

The `question_code`s from each retrieved document's `metadata` are shown
back to the caller — this is how the bot can say "here's what I based this
answer on" instead of just asserting an answer with no backing.

---

## Full request lifecycle, end to end

```
1.  (offline)  data/policies_questions.json
2.  (offline)  load_policy_documents()      → 245 LangChain Document objects
3.  (offline)  get_embeddings()             → AzureOpenAIEmbeddings client
4.  (offline)  get_vector_store()           → AzureSearch client (wired to embeddings)
5.  (offline)  vector_store.add_documents() → embeds + writes all 245 docs into Azure AI Search

────────────────────────── index is now built ──────────────────────────

6.  (per request) user asks a question via POST /chat or scripts/chat.py
7.  (per request) ask(question) → get_qa_chain()
8.  (per request)   get_vector_store().as_retriever(k=4)   → retriever
9.  (per request)   PromptTemplate(PROMPT_TEMPLATE)         → prompt
10. (per request)   get_llm()                                → AzureChatOpenAI client
11. (per request)   RetrievalQA.from_chain_type(...)          → assembled chain
12. (per request) chain.invoke({'query': question})
       → embed question → search top-4 in Azure AI Search
       → stuff into prompt → call LLM → parse response
13. (per request) return (answer_text, source_documents)
14. (per request) API/CLI extracts question_codes from sources, returns
       {"answer": "...", "sources": [...]}
```

## Where things live (quick map)

| File | Role |
|---|---|
| [`data/policies_questions.json`](data/policies_questions.json) | The knowledge base (raw source of truth) |
| [`app/config.py`](app/config.py) | Reads Azure endpoints/keys/deployment names from `.env` |
| [`app/rag.py`](app/rag.py) | The entire RAG pipeline: load → embed → store → retrieve → prompt → generate |
| [`app/main.py`](app/main.py) | FastAPI routes: `/health`, `POST /index/build` (Phase A), `POST /chat` (Phase B) |
| [`scripts/build_index.py`](scripts/build_index.py) | CLI equivalent of `/index/build` |
| [`scripts/chat.py`](scripts/chat.py) | CLI equivalent of `/chat`, interactive loop |

## Glossary, quick reference

| Term | Meaning here |
|---|---|
| **Document** | LangChain object: `{page_content, metadata}` — one per policy question |
| **Embedding** | Text → vector of numbers, via `AzureOpenAIEmbeddings` |
| **Vector store** | Database for storing/searching vectors — Azure AI Search here |
| **Retriever** | Wraps a vector store as "give me top-k similar docs for this query" |
| **Chunking / text splitting** | Breaking long text into smaller pieces before embedding — **not used** in this project since source docs are already short |
| **Chain** | LangChain object wiring multiple steps together — `RetrievalQA` here |
| **`stuff` chain type** | Concatenate all retrieved docs into one prompt (simplest strategy) |
| **Grounding** | Prompting the LLM to answer only from retrieved context, to reduce hallucination |
| **`k`** | Number of documents retrieved per query (`k=4` here) |

## Things worth knowing if you extend this project

- **No caching**: `get_vector_store()` and `get_qa_chain()` create brand-new
  Azure clients on every single call — fine for a learning project, but
  you'd want to build these once and reuse them in anything higher-traffic.
- **No chunking**: if you ever swap the JSON dataset for raw policy PDFs,
  you'll need to add a text splitter (e.g.
  `langchain.text_splitter.RecursiveCharacterTextSplitter`) between "load"
  and "turn into `Document`s".
- **`temperature=1`**: see the note under Phase B, Step 1 above — likely
  worth lowering for a grounded Q&A use case.
