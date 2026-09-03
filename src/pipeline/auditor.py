"""Motor de auditoría lógica con explicabilidad y rastro de citas."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from src.pipeline.extractor import PerfilCliente

if TYPE_CHECKING:
    from src.pipeline.retriever import HybridRetriever, RetrievedChunk


class DictamenAuditoria(BaseModel):
    """Dictamen estructurado de la auditoría preventiva de crédito."""

    resultado: Literal["APROBADO", "RECHAZADO", "PENDIENTE_REVISION_MANUAL"] = Field(
        ..., description="Decisión final de la auditoría"
    )
    resumen_evaluacion: str = Field(
        ..., description="Explicación clara y justificada de la decisión"
    )
    politicas_aplicadas: list[str] = Field(
        default_factory=list,
        description="Políticas o artículos normativos citados textualmente",
    )
    rastro_auditoria: list[str] = Field(
        default_factory=list,
        description="Citas textuales de la normativa que respaldan el dictamen",
    )
    nivel_riesgo: Literal["BAJO", "MEDIO", "ALTO"] = Field(
        ..., description="Nivel de riesgo crediticio estimado"
    )


AUDIT_SYSTEM_PROMPT = """Eres un auditor preventivo de riesgo y políticas de crédito bancario.
Debes evaluar el perfil del cliente EXCLUSIVAMENTE contra el texto normativo
proporcionado en el contexto. Reglas estrictas anti-alucinación:

1. NO inventes políticas, umbrales ni artículos que no aparezcan en el contexto.
2. Toda afirmación material debe respaldarse con una cita textual del contexto.
3. Si la normativa es insuficiente o contradictoria, el resultado DEBE ser
   PENDIENTE_REVISION_MANUAL.
4. Incluye en politicas_aplicadas los títulos/artículos usados.
5. Incluye en rastro_auditoria citas literales (entrecomilladas) del contexto.
6. Estima nivel_riesgo (BAJO / MEDIO / ALTO) de forma coherente con la decisión.
7. Sé preciso, formal y audit-ready: un revisor humano debe poder verificar cada cita.
"""


class AuditEngine:
    """Motor de decisión: perfil + normativas → DictamenAuditoria."""

    def __init__(
        self,
        retriever: "HybridRetriever | None" = None,
        model_name: str = "gpt-4o-mini",
    ) -> None:
        from src.connection import infra
        from src.pipeline.retriever import HybridRetriever

        self.retriever = retriever or HybridRetriever()
        self.llm = infra.get_llm(model_name=model_name, temperature=0.0)
        self.structured_llm = self.llm.with_structured_output(DictamenAuditoria)

    def _build_query(self, perfil: PerfilCliente) -> str:
        return (
            "Políticas de crédito, límites de endeudamiento, scoring mínimo, "
            "antigüedad laboral, historial de mora y criterios de aprobación o "
            f"rechazo para un cliente de {perfil.edad} años, "
            f"ingresos {perfil.ingresos_mensuales}, "
            f"ratio endeudamiento {perfil.ratio_endeudamiento():.2%}, "
            f"monto solicitado {perfil.monto_solicitado}, "
            f"scoring {perfil.scoring_crediticio}, "
            f"mora={'sí' if perfil.historial_mora else 'no'}."
        )

    @staticmethod
    def _format_context(chunks: list["RetrievedChunk"]) -> str:
        if not chunks:
            return (
                "[SIN CONTEXTO NORMATIVO] No se recuperaron fragmentos. "
                "Debes emitir PENDIENTE_REVISION_MANUAL."
            )
        blocks: list[str] = []
        for i, chunk in enumerate(chunks, 1):
            blocks.append(
                f"--- Fragmento {i} | Fuente: {chunk.source} | score={chunk.score:.4f} ---\n"
                f"{chunk.text.strip()}"
            )
        return "\n\n".join(blocks)

    def audit(
        self,
        perfil: PerfilCliente,
        query: str | None = None,
    ) -> DictamenAuditoria:
        """Evalúa el perfil contra normativas recuperadas por HybridRetriever."""
        from langchain_core.messages import HumanMessage, SystemMessage

        search_query = query or self._build_query(perfil)
        chunks = self.retriever.retrieve(search_query)
        context = self._format_context(chunks)

        user_prompt = (
            "## Perfil del cliente\n"
            f"{perfil.to_prompt_block()}\n\n"
            "## Contexto normativo recuperado\n"
            f"{context}\n\n"
            "## Tarea\n"
            "Emite el DictamenAuditoria evaluando el perfil SOLO contra el contexto."
        )

        messages = [
            SystemMessage(content=AUDIT_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        result = self.structured_llm.invoke(messages)
        if isinstance(result, DictamenAuditoria):
            return result
        return DictamenAuditoria.model_validate(result)

    def audit_with_trace(
        self,
        perfil: PerfilCliente,
        query: str | None = None,
    ) -> dict[str, Any]:
        """Dictamen + fragmentos usados (útil para MCP y evaluación RAGAS)."""
        from langchain_core.messages import HumanMessage, SystemMessage

        search_query = query or self._build_query(perfil)
        chunks = self.retriever.retrieve(search_query)
        context = self._format_context(chunks)

        user_prompt = (
            "## Perfil del cliente\n"
            f"{perfil.to_prompt_block()}\n\n"
            "## Contexto normativo recuperado\n"
            f"{context}\n\n"
            "## Tarea\n"
            "Emite el DictamenAuditoria evaluando el perfil SOLO contra el contexto."
        )
        messages = [
            SystemMessage(content=AUDIT_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        result = self.structured_llm.invoke(messages)
        dictamen = (
            result
            if isinstance(result, DictamenAuditoria)
            else DictamenAuditoria.model_validate(result)
        )
        return {
            "dictamen": dictamen.model_dump(),
            "contextos": [c.text for c in chunks],
            "fuentes": [c.source for c in chunks],
            "query": search_query,
        }


if __name__ == "__main__":
    demo = PerfilCliente(
        nombre="María López García",
        edad=42,
        ingresos_mensuales=2800.0,
        deudas_actuales=650.0,
        antiguedad_laboral_meses=60,
        monto_solicitado=15000.0,
        scoring_crediticio=720,
        historial_mora=False,
    )
    print("=== AuditEngine ===")
    try:
        engine = AuditEngine()
        dictamen = engine.audit(demo)
        print(dictamen.model_dump_json(indent=2))
    except ValueError as exc:
        print(f"Configuración incompleta: {exc}")
    except Exception as exc:
        print(f"Error en auditoría: {exc}")
