"""Centralización de configuración y variables de entorno."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Carga .env desde la raíz del proyecto (ASISTENTE_AUDITORIA/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


def _resolve_path(raw: str | None, default: Path) -> str:
    """Resuelve rutas relativas respecto a la raíz del proyecto."""
    if not raw:
        return str(default)
    path = Path(raw)
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    return str(path.resolve())


class Config:
    """Parámetros de infraestructura y del pipeline RAG."""

    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

    QDRANT_PATH: str = _resolve_path(
        os.getenv("QDRANT_PATH"),
        _PROJECT_ROOT / "data" / "indices" / "qdrant_db",
    )
    NORMATIVAS_DIR: str = _resolve_path(
        os.getenv("NORMATIVAS_DIR"),
        _PROJECT_ROOT / "data" / "normativas",
    )
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "normativas_bancarias")

    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "10"))
    TOP_K_RERANK: int = int(os.getenv("TOP_K_RERANK", "3"))

    PROJECT_ROOT: Path = _PROJECT_ROOT

    @classmethod
    def validate(cls) -> None:
        """Valida que la API key esté presente antes de usar servicios externos."""
        if not cls.OPENAI_API_KEY or cls.OPENAI_API_KEY.startswith("sk-your-"):
            raise ValueError(
                "OPENAI_API_KEY no configurada. "
                "Copia .env.example a .env y define una clave válida."
            )


config = Config()


if __name__ == "__main__":
    print("=== Configuración del Asistente de Auditoría ===")
    print(f"PROJECT_ROOT     : {config.PROJECT_ROOT}")
    print(f"QDRANT_PATH      : {config.QDRANT_PATH}")
    print(f"NORMATIVAS_DIR   : {config.NORMATIVAS_DIR}")
    print(f"COLLECTION_NAME  : {config.COLLECTION_NAME}")
    print(f"CHUNK_SIZE       : {config.CHUNK_SIZE}")
    print(f"CHUNK_OVERLAP    : {config.CHUNK_OVERLAP}")
    print(f"TOP_K_RETRIEVAL  : {config.TOP_K_RETRIEVAL}")
    print(f"TOP_K_RERANK     : {config.TOP_K_RERANK}")
    key_set = bool(config.OPENAI_API_KEY) and not config.OPENAI_API_KEY.startswith(
        "sk-your-"
    )
    print(f"OPENAI_API_KEY   : {'***configurada***' if key_set else 'NO configurada'}")
