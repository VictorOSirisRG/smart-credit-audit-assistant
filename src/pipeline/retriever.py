"""Búsqueda híbrida: Qdrant Dense + BM25 + FlashRank Reranker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from flashrank import Ranker, RerankRequest
from rank_bm25 import BM25Okapi

from src.config import config
from src.connection import infra


@dataclass
class RetrievedChunk:
    """Fragmento normativo recuperado con puntuación."""

    text: str
    source: str
    score: float
    metadata: dict[str, Any]


class HybridRetriever:
    """
    Recuperación combinada:
    1. Búsqueda vectorial densa (Qdrant).
    2. Búsqueda léxica esparsa (BM25Okapi) sobre el corpus indexado.
    3. Re-ranking con FlashRank → top TOP_K_RERANK.
    """

    def __init__(self) -> None:
        self.collection_name = config.COLLECTION_NAME
        self.top_k_retrieval = config.TOP_K_RETRIEVAL
        self.top_k_rerank = config.TOP_K_RERANK
        self.client = infra.get_qdrant_client()
        self.embeddings = infra.get_embeddings()
        self._bm25: Optional[BM25Okapi] = None
        self._corpus: list[dict[str, Any]] = []
        self._ranker: Optional[Ranker] = None

    def _get_ranker(self) -> Ranker:
        if self._ranker is None:
            self._ranker = Ranker(max_length=512)
        return self._ranker

    def _scroll_all_payloads(self) -> list[dict[str, Any]]:
        """Recupera todos los payloads de la colección para construir BM25."""
        if self.collection_name not in {
            c.name for c in self.client.get_collections().collections
        }:
            return []

        corpus: list[dict[str, Any]] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=128,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                text = payload.get("text", "")
                if text:
                    corpus.append(
                        {
                            "id": str(point.id),
                            "text": text,
                            "source": payload.get("source", "unknown"),
                            "metadata": payload,
                        }
                    )
            if offset is None:
                break
        return corpus

    def build_bm25_index(self, force: bool = False) -> int:
        """Construye (o reconstruye) el índice BM25 sobre el corpus Qdrant."""
        if self._bm25 is not None and not force and self._corpus:
            return len(self._corpus)

        self._corpus = self._scroll_all_payloads()
        if not self._corpus:
            self._bm25 = None
            return 0

        tokenized = [doc["text"].lower().split() for doc in self._corpus]
        self._bm25 = BM25Okapi(tokenized)
        return len(self._corpus)

    def dense_search(self, query: str, top_k: Optional[int] = None) -> list[RetrievedChunk]:
        """Búsqueda vectorial densa en Qdrant."""
        k = top_k or self.top_k_retrieval
        if self.collection_name not in {
            c.name for c in self.client.get_collections().collections
        }:
            return []

        vector = self.embeddings.embed_query(query)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=k,
            with_payload=True,
        )
        chunks: list[RetrievedChunk] = []
        for hit in response.points:
            payload = hit.payload or {}
            chunks.append(
                RetrievedChunk(
                    text=payload.get("text", ""),
                    source=payload.get("source", "unknown"),
                    score=float(hit.score),
                    metadata=payload,
                )
            )
        return chunks

    def sparse_search(self, query: str, top_k: Optional[int] = None) -> list[RetrievedChunk]:
        """Búsqueda léxica BM25 sobre el corpus indexado."""
        k = top_k or self.top_k_retrieval
        self.build_bm25_index()
        if self._bm25 is None or not self._corpus:
            return []

        scores = self._bm25.get_scores(query.lower().split())
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        chunks: list[RetrievedChunk] = []
        for idx in ranked_idx:
            if scores[idx] <= 0:
                continue
            doc = self._corpus[idx]
            chunks.append(
                RetrievedChunk(
                    text=doc["text"],
                    source=doc["source"],
                    score=float(scores[idx]),
                    metadata=doc["metadata"],
                )
            )
        return chunks

    @staticmethod
    def _deduplicate(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        seen: set[str] = set()
        unique: list[RetrievedChunk] = []
        for chunk in chunks:
            key = chunk.text.strip()[:200]
            if key in seen:
                continue
            seen.add(key)
            unique.append(chunk)
        return unique

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Reordena candidatos con FlashRank y devuelve TOP_K_RERANK."""
        if not candidates:
            return []

        passages = [
            {"id": i, "text": c.text, "meta": {"source": c.source, **c.metadata}}
            for i, c in enumerate(candidates)
        ]
        request = RerankRequest(query=query, passages=passages)
        ranked = self._get_ranker().rerank(request)

        results: list[RetrievedChunk] = []
        for item in ranked[: self.top_k_rerank]:
            idx = int(item["id"])
            original = candidates[idx]
            results.append(
                RetrievedChunk(
                    text=original.text,
                    source=original.source,
                    score=float(item.get("score", original.score)),
                    metadata=original.metadata,
                )
            )
        return results

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Pipeline híbrido completo: dense + sparse → fusión → FlashRank."""
        dense = self.dense_search(query)
        sparse = self.sparse_search(query)
        combined = self._deduplicate(dense + sparse)
        return self.rerank(query, combined)

    def retrieve_as_dicts(self, query: str) -> list[dict[str, Any]]:
        """Variante serializable para MCP / APIs."""
        return [
            {
                "text": c.text,
                "source": c.source,
                "score": c.score,
                "metadata": {
                    k: v
                    for k, v in c.metadata.items()
                    if k != "text" and not isinstance(v, (bytes, bytearray))
                },
            }
            for c in self.retrieve(query)
        ]


if __name__ == "__main__":
    print("=== HybridRetriever ===")
    try:
        retriever = HybridRetriever()
        n = retriever.build_bm25_index()
        print(f"Corpus BM25: {n} documentos")
        if n == 0:
            print("Colección vacía. Ejecuta primero la ingestión de normativas.")
        else:
            hits = retriever.retrieve("política de endeudamiento máximo del cliente")
            for i, h in enumerate(hits, 1):
                print(f"\n[{i}] score={h.score:.4f} source={h.source}")
                print(h.text[:300], "...")
    except ValueError as exc:
        print(f"Configuración incompleta: {exc}")
    except Exception as exc:
        print(f"Error en recuperación: {exc}")
