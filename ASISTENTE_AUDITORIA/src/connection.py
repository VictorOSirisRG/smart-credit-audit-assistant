"""Gestor Singleton de conexiones a Qdrant, LLM y Embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from src.config import config

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from qdrant_client import QdrantClient


class InfrastructureManager:
    """Singleton que centraliza clientes de infraestructura."""

    _instance: Optional["InfrastructureManager"] = None
    _qdrant_client: Any = None
    _llm: Any = None
    _embeddings: Any = None

    def __new__(cls) -> "InfrastructureManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def get_qdrant_client(self) -> "QdrantClient":
        """Retorna un QdrantClient embebido en la ruta configurada."""
        if self._qdrant_client is None:
            from pathlib import Path

            from qdrant_client import QdrantClient

            qdrant_path = config.QDRANT_PATH
            Path(qdrant_path).parent.mkdir(parents=True, exist_ok=True)
            self._qdrant_client = QdrantClient(path=qdrant_path)
        return self._qdrant_client

    def get_llm(
        self,
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.0,
    ) -> "ChatOpenAI":
        """Retorna un ChatOpenAI con temperatura determinista por defecto."""
        from langchain_openai import ChatOpenAI

        current_model = None
        if self._llm is not None:
            current_model = getattr(self._llm, "model_name", None) or getattr(
                self._llm, "model", None
            )
        if self._llm is None or current_model != model_name:
            config.validate()
            self._llm = ChatOpenAI(
                model=model_name,
                temperature=temperature,
                api_key=config.OPENAI_API_KEY,
            )
        return self._llm

    def get_embeddings(self) -> "OpenAIEmbeddings":
        """Retorna OpenAIEmbeddings con text-embedding-3-small."""
        from langchain_openai import OpenAIEmbeddings

        if self._embeddings is None:
            config.validate()
            self._embeddings = OpenAIEmbeddings(
                model="text-embedding-3-small",
                api_key=config.OPENAI_API_KEY,
            )
        return self._embeddings

    def reset(self) -> None:
        """Cierra y limpia clientes (útil en tests)."""
        if self._qdrant_client is not None:
            try:
                self._qdrant_client.close()
            except Exception:
                pass
        self._qdrant_client = None
        self._llm = None
        self._embeddings = None


infra = InfrastructureManager()


if __name__ == "__main__":
    print("=== InfrastructureManager (Singleton) ===")
    m1 = InfrastructureManager()
    m2 = InfrastructureManager()
    print(f"Misma instancia: {m1 is m2 is infra}")
    try:
        client = infra.get_qdrant_client()
        print(f"Qdrant OK: {type(client).__name__}")
        collections = client.get_collections()
        print(f"Colecciones: {[c.name for c in collections.collections]}")
    except Exception as exc:
        print(f"Qdrant error: {exc}")
    try:
        config.validate()
        emb = infra.get_embeddings()
        print(f"Embeddings OK: {type(emb).__name__}")
        llm = infra.get_llm()
        print(f"LLM OK: {getattr(llm, 'model_name', getattr(llm, 'model', '?'))}")
    except ValueError as exc:
        print(f"API Key pendiente: {exc}")
    except Exception as exc:
        print(f"OpenAI deps/error: {exc}")
