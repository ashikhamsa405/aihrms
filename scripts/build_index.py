"""Run: python scripts/build_index.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag import get_vector_store, load_policy_documents

if __name__ == "__main__":
    documents = load_policy_documents()
    print(f"Loaded {len(documents)} policy question documents.")

    vector_store = get_vector_store()
    vector_store.add_documents(documents)

    print(f"Indexed {len(documents)} documents into Azure AI Search.")
