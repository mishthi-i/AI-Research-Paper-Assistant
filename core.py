"""Data loading, embeddings, FAISS stores, PDF processing."""
from __future__ import annotations
import json
import numpy as np
import faiss
from functools import lru_cache
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import config


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(config.EMBED_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    v = get_embedder().encode(texts, batch_size=64, normalize_embeddings=True,
                              show_progress_bar=False)
    return np.asarray(v, dtype="float32")


# ---------- Dataset ----------
def load_papers(size: int | None = None) -> list[dict]:
    from datasets import load_dataset
    size = size or config.DATASET_SIZE
    ds = load_dataset(config.DATASET_NAME, split="train")
    ds = ds.select(range(min(size, len(ds))))
    return [{"id": i, "title": (r.get("title") or "").strip(),
             "abstract": (r.get("abstract") or "").strip()} for i, r in enumerate(ds)]


# ---------- Vector store ----------
class VectorStore:
    """Cosine-similarity FAISS index (inner product on normalised vectors)."""

    def __init__(self):
        self.index: faiss.Index | None = None
        self.items: list[dict] = []

    def build(self, items: list[dict], texts: list[str]):
        vecs = embed(texts)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self.items = items
        return self

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not self.index or not self.items:
            return []
        scores, ids = self.index.search(embed([query]), min(k, len(self.items)))
        return [{**self.items[i], "score": float(s)}
                for s, i in zip(scores[0], ids[0]) if i >= 0]

    def save(self, name: str):
        faiss.write_index(self.index, str(config.CACHE_DIR / f"{name}.faiss"))
        (config.CACHE_DIR / f"{name}.json").write_text(json.dumps(self.items))

    @classmethod
    def load(cls, name: str):
        f, j = config.CACHE_DIR / f"{name}.faiss", config.CACHE_DIR / f"{name}.json"
        if not (f.exists() and j.exists()):
            return None
        s = cls()
        s.index = faiss.read_index(str(f))
        s.items = json.loads(j.read_text())
        return s


def get_paper_store(size: int | None = None) -> VectorStore:
    """Cached FAISS index for the HF dataset (rebuilt only if size changes)."""
    size = size or config.DATASET_SIZE
    name = f"papers_{size}"
    store = VectorStore.load(name)
    if store:
        return store
    papers = load_papers(size)
    store = VectorStore().build(papers, [f"{p['title']}. {p['abstract']}" for p in papers])
    store.save(name)
    return store


# ---------- PDF ----------
def extract_pdf_text(file) -> str:
    reader = PdfReader(file)
    return "\n".join((p.extract_text() or "") for p in reader.pages).strip()


def chunk_text(text: str, size: int = config.CHUNK_SIZE,
               overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    text = " ".join(text.split())
    step = max(1, size - overlap)
    return [text[i:i + size] for i in range(0, len(text), step) if text[i:i + size].strip()]


def build_pdf_store(text: str, name: str = "uploaded") -> VectorStore:
    """Separate vector DB for uploaded PDFs (in-memory + cached on disk)."""
    chunks = chunk_text(text)
    store = VectorStore().build([{"id": i, "text": c} for i, c in enumerate(chunks)], chunks)
    store.save(f"pdf_{name}")
    return store
