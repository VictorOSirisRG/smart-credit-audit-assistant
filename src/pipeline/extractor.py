"""Extracción estructurada del perfil de cliente con Pydantic v2."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class PerfilCliente(BaseModel):
    """Perfil crediticio estructurado del solicitante."""

    nombre: str = Field(..., description="Nombre completo del cliente")
    edad: int = Field(..., ge=18, le=120, description="Edad en años")
    ingresos_mensuales: float = Field(
        ..., ge=0, description="Ingresos netos mensuales en moneda local"
    )
    deudas_actuales: float = Field(
        ..., ge=0, description="Suma de cuotas/deudas mensuales vigentes"
    )
    antiguedad_laboral_meses: int = Field(
        ..., ge=0, description="Antigüedad laboral en meses"
    )
    monto_solicitado: float = Field(
        ..., gt=0, description="Monto del crédito solicitado"
    )
    scoring_crediticio: int = Field(
        ..., ge=0, le=1000, description="Score crediticio (0-1000)"
    )
    historial_mora: bool = Field(
        ..., description="True si el cliente tiene historial de mora"
    )

    @field_validator("nombre")
    @classmethod
    def nombre_no_vacio(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("El nombre del cliente no puede estar vacío")
        return cleaned

    def ratio_endeudamiento(self) -> float:
        """Ratio de endeudamiento mensual (deudas / ingresos)."""
        if self.ingresos_mensuales <= 0:
            return 1.0
        return self.deudas_actuales / self.ingresos_mensuales

    def to_prompt_block(self) -> str:
        """Representación legible para prompts de auditoría."""
        return (
            f"- Nombre: {self.nombre}\n"
            f"- Edad: {self.edad} años\n"
            f"- Ingresos mensuales: {self.ingresos_mensuales:,.2f}\n"
            f"- Deudas actuales (cuotas): {self.deudas_actuales:,.2f}\n"
            f"- Ratio de endeudamiento: {self.ratio_endeudamiento():.2%}\n"
            f"- Antigüedad laboral: {self.antiguedad_laboral_meses} meses\n"
            f"- Monto solicitado: {self.monto_solicitado:,.2f}\n"
            f"- Scoring crediticio: {self.scoring_crediticio}\n"
            f"- Historial de mora: {'Sí' if self.historial_mora else 'No'}"
        )


EXTRACTION_SYSTEM_PROMPT = """Eres un extractor de datos crediticios bancarios.
A partir del texto libre o expediente no estructurado, extrae ÚNICAMENTE los
campos del perfil del cliente. No inventes valores: si un dato no aparece de
forma explícita o inequívoca, usa el valor más conservador razonable solo cuando
el esquema lo exija; en caso de ambigüedad grave, prioriza cifras explícitas.
Responde siempre con la estructura solicitada."""


class ClientInfoExtractor:
    """Convierte texto libre / expedientes en un PerfilCliente validado."""

    def __init__(self, model_name: str = "gpt-4o-mini") -> None:
        from src.connection import infra

        self.llm = infra.get_llm(model_name=model_name, temperature=0.0)
        self.structured_llm = self.llm.with_structured_output(PerfilCliente)

    def extract(self, texto_cliente: str) -> PerfilCliente:
        """Extrae y valida el perfil a partir de texto no estructurado."""
        from langchain_core.messages import HumanMessage, SystemMessage

        if not texto_cliente or not texto_cliente.strip():
            raise ValueError("El texto del cliente no puede estar vacío")

        messages = [
            SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    "Extrae el perfil crediticio del siguiente expediente:\n\n"
                    f"{texto_cliente.strip()}"
                )
            ),
        ]
        result = self.structured_llm.invoke(messages)
        if isinstance(result, PerfilCliente):
            return result
        return PerfilCliente.model_validate(result)

    def extract_or_none(self, texto_cliente: str) -> Optional[PerfilCliente]:
        """Variante tolerante a fallos de extracción."""
        try:
            return self.extract(texto_cliente)
        except Exception as exc:
            print(f"[WARN] Extracción fallida: {exc}")
            return None


if __name__ == "__main__":
    sample = """
    Expediente: María López García, 42 años.
    Ingresos netos: 2.800 EUR/mes. Cuotas actuales: 650 EUR/mes.
    Lleva 60 meses en su empleo actual. Solicita un préstamo personal de 15.000 EUR.
    Scoring interno: 720. Sin historial de mora.
    """
    print("=== ClientInfoExtractor ===")
    try:
        extractor = ClientInfoExtractor()
        perfil = extractor.extract(sample)
        print(perfil.model_dump_json(indent=2))
    except ValueError as exc:
        print(f"Configuración incompleta: {exc}")
    except Exception as exc:
        print(f"Error en extracción: {exc}")
