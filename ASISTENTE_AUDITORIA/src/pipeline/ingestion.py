"""Semantic chunking e indexación de normativas en Qdrant."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client.http import models as qmodels

from src.config import config
from src.connection import infra

# Separadores orientados a textos legales / normativos bancarios
LEGAL_SEPARATORS: list[str] = [
    "\n\nArtículo ",
    "\n\nArt. ",
    "\n\nARTÍCULO ",
    "\n\nCapítulo ",
    "\n\nCAPÍTULO ",
    "\n\nSección ",
    "\n\nSECCIÓN ",
    "\n\nCláusula ",
    "\n\n",
    "\n",
    ". ",
    " ",
    "",
]

EMBEDDING_DIM = 1536  # text-embedding-3-small


class DocumentIngestor:
    """Carga, fragmenta e indexa normativas bancarias en Qdrant."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

    def __init__(self) -> None:
        self.normativas_dir = Path(config.NORMATIVAS_DIR)
        self.collection_name = config.COLLECTION_NAME
        self.client = infra.get_qdrant_client()
        self.embeddings = infra.get_embeddings()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=LEGAL_SEPARATORS,
            length_function=len,
        )

    def ensure_collection(self) -> None:
        """Crea la colección en Qdrant si no existe."""
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name in existing:
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=qmodels.VectorParams(
                size=EMBEDDING_DIM,
                distance=qmodels.Distance.COSINE,
            ),
        )

    def load_documents(self) -> list[Document]:
        """Carga archivos .pdf, .txt y .md desde NORMATIVAS_DIR."""
        if not self.normativas_dir.exists():
            self.normativas_dir.mkdir(parents=True, exist_ok=True)
            return []

        documents: list[Document] = []
        for path in sorted(self.normativas_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                continue
            try:
                loaded = self._load_file(path)
                for doc in loaded:
                    doc.metadata.setdefault("source", str(path.name))
                    doc.metadata.setdefault("filepath", str(path))
                documents.extend(loaded)
            except Exception as exc:
                print(f"[WARN] No se pudo cargar {path}: {exc}")
        return documents

    def _load_file(self, path: Path) -> list[Document]:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return PyPDFLoader(str(path)).load()
        # TXT y MD
        return TextLoader(str(path), encoding="utf-8").load()

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """Aplica RecursiveCharacterTextSplitter con separadores legales."""
        if not documents:
            return []
        return self.splitter.split_documents(documents)

    @staticmethod
    def _point_id(text: str, source: str, index: int) -> str:
        raw = f"{source}::{index}::{text[:64]}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return str(uuid.UUID(digest[:32]))

    def index_chunks(self, chunks: list[Document]) -> int:
        """Embebe e indexa fragmentos en Qdrant con metadatos."""
        if not chunks:
            return 0

        self.ensure_collection()
        texts = [c.page_content for c in chunks]
        vectors = self.embeddings.embed_documents(texts)

        points: list[qmodels.PointStruct] = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            source = str(chunk.metadata.get("source", "unknown"))
            payload: dict[str, Any] = {
                "text": chunk.page_content,
                "source": source,
                "filepath": chunk.metadata.get("filepath", ""),
                "page": chunk.metadata.get("page"),
                "chunk_index": i,
            }
            points.append(
                qmodels.PointStruct(
                    id=self._point_id(chunk.page_content, source, i),
                    vector=vector,
                    payload=payload,
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def ingest(self) -> dict[str, Any]:
        """Pipeline completo: carga → chunking → indexación."""
        documents = self.load_documents()
        chunks = self.chunk_documents(documents)
        indexed = self.index_chunks(chunks)
        return {
            "documentos_cargados": len(documents),
            "fragmentos_generados": len(chunks),
            "puntos_indexados": indexed,
            "coleccion": self.collection_name,
        }


if __name__ == "__main__":
    print("=== DocumentIngestor ===")
    try:
        ingestor = DocumentIngestor()
        result = ingestor.ingest()
        print(result)
    except ValueError as exc:
        print(f"Configuración incompleta: {exc}")
    except Exception as exc:
        print(f"Error en ingestión: {exc}")
