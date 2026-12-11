"""Vector store: Chroma (a real vector database) holding chunk embeddings, searched by cosine similarity."""
from __future__ import annotations

import re
from dataclasses import dataclass

import chromadb

from .embed import Embedder
from .ingest import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, 1 = identical direction


class ChunkStore:
    def __init__(self, name: str, embedder: Embedder, persist_dir: str | None = None):
        self.embedder = embedder
        client = chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.EphemeralClient()
        safe = re.sub(r"[^a-zA-Z0-9._-]", "-", name).strip("-._") or "tenant"
        safe = (safe + "-kb")[:63]
        try:
            client.delete_collection(safe)  # always rebuild: documents change between onboarding runs
        except Exception:
            pass
        self._col = client.create_collection(safe, embedding_function=None, metadata={"hnsw:space": "cosine"})
        self._chunks: dict[str, Chunk] = {}

    def add(self, chunks: list[Chunk]) -> None:
        self.embedder.fit([c.embed_text for c in chunks])
        self._col.add(
            ids=[c.id for c in chunks], embeddings=self.embedder.embed([c.embed_text for c in chunks]),
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "heading": c.heading} for c in chunks],
        )
        self._chunks.update({c.id: c for c in chunks})

    def search(self, query: str, k: int = 3) -> list[Hit]:
        res = self._col.query(query_embeddings=self.embedder.embed([query]), n_results=min(k, len(self._chunks)))
        return [Hit(self._chunks[i], round(1 - d, 4)) for i, d in zip(res["ids"][0], res["distances"][0])]

    def __len__(self) -> int:
        return len(self._chunks)
