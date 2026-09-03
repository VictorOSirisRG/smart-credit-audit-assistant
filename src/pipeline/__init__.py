"""Pipeline RAG: ingestión, recuperación híbrida, extracción y auditoría."""

__all__ = [
    "DocumentIngestor",
    "HybridRetriever",
    "ClientInfoExtractor",
    "PerfilCliente",
    "AuditEngine",
    "DictamenAuditoria",
]


def __getattr__(name: str):
    mapping = {
        "DocumentIngestor": ("src.pipeline.ingestion", "DocumentIngestor"),
        "HybridRetriever": ("src.pipeline.retriever", "HybridRetriever"),
        "ClientInfoExtractor": ("src.pipeline.extractor", "ClientInfoExtractor"),
        "PerfilCliente": ("src.pipeline.extractor", "PerfilCliente"),
        "AuditEngine": ("src.pipeline.auditor", "AuditEngine"),
        "DictamenAuditoria": ("src.pipeline.auditor", "DictamenAuditoria"),
    }
    if name not in mapping:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = mapping[name]
    import importlib

    module = importlib.import_module(module_name)
    return getattr(module, attr)
