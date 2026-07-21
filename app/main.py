from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.rag import ask, get_vector_store, load_policy_documents

app = FastAPI(title="aihrms policy RAG chatbot")


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/index/build")
def build_index():
    documents = load_policy_documents()
    vector_store = get_vector_store()
    vector_store.add_documents(documents)
    return {"indexed": len(documents)}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question must not be empty")

    answer, sources = ask(question)
    codes = sorted({s.metadata.get("question_code", "?") for s in sources})
    return ChatResponse(answer=answer, sources=codes)
