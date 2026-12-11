"""
Lightweight retrieval-augmented generation (RAG) layer.

Instead of a heavyweight vector database, this uses TF-IDF + cosine
similarity (scikit-learn) over a small local strategy knowledge base.
It's the same RAG *pattern* your professor is asking for -- retrieve
the most relevant background text for a given query, then hand it to
the LLM as context -- just without extra infrastructure that isn't
needed at this data size. (If you want to upgrade to real embeddings
later, Ollama can serve an embedding model the same way it serves the
chat model -- see the README.)
"""

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NOTES_PATH = Path(__file__).parent / "strategy_notes.txt"


def load_notes() -> list:
    text = NOTES_PATH.read_text(encoding="utf-8")
    return [n.strip() for n in text.split("\n\n") if n.strip()]


_notes = load_notes()
_vectorizer = TfidfVectorizer(stop_words="english")
_note_vectors = _vectorizer.fit_transform(_notes)


def retrieve(query: str, k: int = 3) -> list:
    """Return the k most relevant strategy notes for a query string."""
    query_vec = _vectorizer.transform([query])
    sims = cosine_similarity(query_vec, _note_vectors).flatten()
    top_idx = sims.argsort()[::-1][:k]
    return [_notes[i] for i in top_idx]
