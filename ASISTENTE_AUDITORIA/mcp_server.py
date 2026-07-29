"""Servidor FastMCP del Asistente Inteligente de Auditoría Preventiva."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Garantiza imports desde la raíz del proyecto
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastmcp import FastMCP

from src.pipeline.auditor import AuditEngine
from src.pipeline.extractor import ClientInfoExtractor
from src.pipeline.ingestion import DocumentIngestor
from src.pipeline.retriever import HybridRetriever

mcp = FastMCP("AsistenteAuditoriaBancaria")


@mcp.tool()
def auditar_expediente(texto_cliente: str) -> dict[str, Any]:
    """
    Procesa el texto del cliente, extrae el perfil crediticio, busca normativas
    relevantes y devuelve el dictamen final de auditoría preventiva.
    """
    extractor = ClientInfoExtractor()
    perfil = extractor.extract(texto_cliente)
    engine = AuditEngine()
    trace = engine.audit_with_trace(perfil)
    return {
        "perfil": perfil.model_dump(),
        "dictamen": trace["dictamen"],
        "fuentes_consultadas": trace["fuentes"],
        "query_normativa": trace["query"],
    }


@mcp.tool()
def ingestar_normativas() -> str:
    """Ejecuta el pipeline de ingesta de la carpeta data/normativas/."""
    ingestor = DocumentIngestor()
    result = ingestor.ingest()
    return (
        f"Ingesta completada. Documentos={result['documentos_cargados']}, "
        f"Fragmentos={result['fragmentos_generados']}, "
        f"Indexados={result['puntos_indexados']} "
        f"en colección '{result['coleccion']}'."
    )


@mcp.tool()
def consultar_normativa(consulta: str) -> list[dict[str, Any]]:
    """Ejecuta únicamente la búsqueda híbrida sobre la base de conocimiento."""
    retriever = HybridRetriever()
    return retriever.retrieve_as_dicts(consulta)


if __name__ == "__main__":
    print("Iniciando FastMCP: AsistenteAuditoriaBancaria")
    print("Tools: auditar_expediente | ingestar_normativas | consultar_normativa")
    mcp.run()
