"""Sanity test de componentes e infraestructura."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import config
from src.connection import infra


def check_qdrant() -> bool:
    print("[1/3] Probando Qdrant embebido...")
    client = infra.get_qdrant_client()
    collections = client.get_collections()
    names = [c.name for c in collections.collections]
    print(f"    OK — colecciones: {names or '(vacío)'}")
    if config.COLLECTION_NAME in names:
        info = client.get_collection(config.COLLECTION_NAME)
        print(f"    Colección '{config.COLLECTION_NAME}': {info.points_count} puntos")
    return True


def check_embeddings() -> bool:
    print("[2/3] Probando OpenAI Embeddings...")
    config.validate()
    emb = infra.get_embeddings()
    vector = emb.embed_query("prueba de conectividad embeddings")
    print(f"    OK — dimensión={len(vector)}")
    return True


def check_llm() -> bool:
    print("[3/3] Probando LLM (ChatOpenAI)...")
    config.validate()
    llm = infra.get_llm()
    response = llm.invoke("Responde exactamente: PONG")
    content = getattr(response, "content", str(response))
    print(f"    OK — respuesta: {content!r}")
    return True


def main() -> int:
    print("=== check_infra: Asistente de Auditoría Preventiva ===")
    print(f"QDRANT_PATH     = {config.QDRANT_PATH}")
    print(f"NORMATIVAS_DIR  = {config.NORMATIVAS_DIR}")
    print(f"COLLECTION_NAME = {config.COLLECTION_NAME}")
    print()

    ok = True
    try:
        check_qdrant()
    except Exception as exc:
        print(f"    FAIL Qdrant: {exc}")
        ok = False

    try:
        check_embeddings()
    except Exception as exc:
        print(f"    FAIL Embeddings: {exc}")
        ok = False

    try:
        check_llm()
    except Exception as exc:
        print(f"    FAIL LLM: {exc}")
        ok = False

    print()
    if ok:
        print("RESULTADO: infraestructura OK")
        return 0
    print("RESULTADO: hay componentes fallidos (revisa OPENAI_API_KEY / rutas)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
