"""Run: python scripts/chat.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag import ask

if __name__ == "__main__":
    print("Policy RAG chatbot. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            break

        answer, sources = ask(question)
        print(f"Bot: {answer}\n")
        if sources:
            codes = ", ".join(sorted({s.metadata.get("question_code", "?") for s in sources}))
            print(f"  (sources: {codes})\n")
