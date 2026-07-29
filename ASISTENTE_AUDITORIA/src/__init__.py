"""Paquete raíz del Asistente de Auditoría Preventiva."""

__all__ = ["config", "InfrastructureManager", "infra"]


def __getattr__(name: str):
    if name == "config":
        from src.config import config

        return config
    if name in {"InfrastructureManager", "infra"}:
        from src import connection

        return getattr(connection, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
