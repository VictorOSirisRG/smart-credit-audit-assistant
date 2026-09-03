"""
Experimento 1 — Calidad de la recuperación (reproduce la Tabla 5 de la memoria).

Compara 4 estrategias de recuperación sobre las 60 consultas normativas
etiquetadas de data/eval/consultas_etiquetadas.json:

  1. Densa (Qdrant, coseno)
  2. Léxica dispersa (BM25)
  3. Híbrida sin re-ranking (dense + BM25 fusionados, top-k por score original)
  4. Híbrida + FlashRank (la configuración propuesta en el TFM)

Métricas: hit rate@3, hit rate@5, MRR.

Requisitos previos:
  - Haber ejecutado la ingesta: PYTHONPATH=. python -m src.pipeline.ingestion
  - OPENAI_API_KEY configurada en .env (embeddings)
  - Acceso a internet para que FlashRank descargue su modelo la primera vez

Uso:
  PYTHONPATH=. python tests/experimento1_recuperacion.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.pipeline.retriever import HybridRetriever, RetrievedChunk

QUERIES_PATH = _ROOT / "data" / "eval" / "consultas_etiquetadas.json"
RESULTADOS_DIR = _ROOT / "data" / "resultados"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load_queries() -> list[dict[str, Any]]:
    return json.loads(QUERIES_PATH.read_text(encoding="utf-8"))


def is_relevant(chunk: RetrievedChunk, marcador: str) -> bool:
    """Un fragmento se considera relevante si contiene el marcador esperado."""
    return _norm(marcador) in _norm(chunk.text)


def hybrid_no_rerank(retriever: HybridRetriever, query: str) -> list[RetrievedChunk]:
    """Híbrida sin re-ranking: fusiona dense+BM25 y ordena por score normalizado."""
    dense = retriever.dense_search(query)
    sparse = retriever.sparse_search(query)
    combined = retriever._deduplicate(dense + sparse)  # noqa: SLF001 (reutilización intencional)

    def norm_scores(chunks: list[RetrievedChunk]) -> dict[int, float]:
        if not chunks:
            return {}
        vals = [c.score for c in chunks]
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0
        return {id(c): (c.score - lo) / span for c in chunks}

    dense_n = norm_scores(dense)
    sparse_n = norm_scores(sparse)
    fused: list[tuple[float, RetrievedChunk]] = []
    for c in combined:
        score = dense_n.get(id(c), 0.0) + sparse_n.get(id(c), 0.0)
        fused.append((score, c))
    fused.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in fused[: retriever.top_k_rerank]]


def evaluate_strategy(
    name: str,
    retrieve_fn,
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    hits_at_3 = 0
    hits_at_5 = 0
    reciprocal_ranks: list[float] = []

    for q in queries:
        results = retrieve_fn(q["query"])
        marcador = q["marcador_relevante"]

        rank = None
        for i, chunk in enumerate(results, start=1):
            if is_relevant(chunk, marcador):
                rank = i
                break

        if rank is not None and rank <= 3:
            hits_at_3 += 1
        if rank is not None and rank <= 5:
            hits_at_5 += 1
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

    n = len(queries)
    return {
        "estrategia": name,
        "hit_rate_at_3": hits_at_3 / n,
        "hit_rate_at_5": hits_at_5 / n,
        "mrr": sum(reciprocal_ranks) / n,
    }


def main() -> int:
    print("=== Experimento 1: calidad de la recuperación ===")
    queries = load_queries()
    print(f"Consultas etiquetadas cargadas: {len(queries)}")

    retriever = HybridRetriever()
    n_corpus = retriever.build_bm25_index()
    print(f"Corpus indexado (BM25): {n_corpus} fragmentos")
    if n_corpus == 0:
        print(
            "ERROR: la colección está vacía. Ejecuta primero:\n"
            "  PYTHONPATH=. python -m src.pipeline.ingestion"
        )
        return 1

    # Para las estrategias densa/BM25 puras se pide top-5 directamente
    # (equivalente al TOP_K_RERANK del pipeline, pero permitiendo hit@5).
    top_k = 5

    strategies = {
        "Densa (Qdrant, coseno)": lambda q: retriever.dense_search(q, top_k=top_k),
        "Léxica dispersa (BM25)": lambda q: retriever.sparse_search(q, top_k=top_k),
        "Híbrida sin re-ranking": lambda q: hybrid_no_rerank(retriever, q),
        "Híbrida + FlashRank (propuesta)": lambda q: retriever.retrieve(q),
    }

    rows = []
    for name, fn in strategies.items():
        print(f"\nEvaluando: {name} ...")
        result = evaluate_strategy(name, fn, queries)
        rows.append(result)
        print(
            f"  hit_rate@3={result['hit_rate_at_3']:.3f}  "
            f"hit_rate@5={result['hit_rate_at_5']:.3f}  "
            f"MRR={result['mrr']:.3f}"
        )

    print("\n=== Tabla 5. Resultados del Experimento 1 ===")
    print(f"{'Estrategia':35s} {'Hit@3':>8s} {'Hit@5':>8s} {'MRR':>8s}")
    for r in rows:
        print(
            f"{r['estrategia']:35s} {r['hit_rate_at_3']:8.3f} "
            f"{r['hit_rate_at_5']:8.3f} {r['mrr']:8.3f}"
        )

    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTADOS_DIR / "experimento1_recuperacion.json"
    out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResultados guardados en: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
