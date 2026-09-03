"""Evaluaciones automatizadas con RAGAS (Faithfulness, Relevance, Precision)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.pipeline.auditor import AuditEngine
from src.pipeline.extractor import PerfilCliente


# Dataset sintético de perfiles crediticios para evaluación
SYNTHETIC_CASES: list[dict[str, Any]] = [
    {
        "id": "aprobar_bajo_riesgo",
        "perfil": PerfilCliente(
            nombre="Ana Ruiz",
            edad=35,
            ingresos_mensuales=3200.0,
            deudas_actuales=400.0,
            antiguedad_laboral_meses=48,
            monto_solicitado=10000.0,
            scoring_crediticio=780,
            historial_mora=False,
        ),
        "pregunta": (
            "¿Procede aprobar un préstamo personal de 10.000 EUR a un cliente "
            "con scoring 780, sin mora y ratio de endeudamiento bajo?"
        ),
        "ground_truth": (
            "El perfil presenta buen scoring, sin mora y endeudamiento contenido; "
            "suele resultar APROBADO o BAJO riesgo según política interna."
        ),
    },
    {
        "id": "rechazar_mora",
        "perfil": PerfilCliente(
            nombre="Carlos Méndez",
            edad=29,
            ingresos_mensuales=1500.0,
            deudas_actuales=900.0,
            antiguedad_laboral_meses=6,
            monto_solicitado=20000.0,
            scoring_crediticio=480,
            historial_mora=True,
        ),
        "pregunta": (
            "¿Se debe rechazar un crédito de 20.000 EUR a un cliente con mora, "
            "scoring bajo y alta carga de deuda?"
        ),
        "ground_truth": (
            "Historial de mora, scoring insuficiente y endeudamiento elevado "
            "justifican RECHAZADO o ALTO riesgo."
        ),
    },
    {
        "id": "revision_manual",
        "perfil": PerfilCliente(
            nombre="Lucía Fernández",
            edad=51,
            ingresos_mensuales=2400.0,
            deudas_actuales=700.0,
            antiguedad_laboral_meses=24,
            monto_solicitado=18000.0,
            scoring_crediticio=620,
            historial_mora=False,
        ),
        "pregunta": (
            "¿Qué dictamen corresponde a un cliente borderline con scoring 620 "
            "y monto elevado relativo a ingresos?"
        ),
        "ground_truth": (
            "Perfil intermedio: puede requerir PENDIENTE_REVISION_MANUAL o "
            "evaluación condicionada según umbrales de la normativa."
        ),
    },
]


def build_ragas_dataset(engine: AuditEngine) -> list[dict[str, Any]]:
    """Ejecuta AuditEngine sobre el dataset sintético y prepara filas RAGAS."""
    rows: list[dict[str, Any]] = []
    for case in SYNTHETIC_CASES:
        trace = engine.audit_with_trace(case["perfil"])
        dictamen = trace["dictamen"]
        answer = (
            f"Resultado: {dictamen['resultado']}. "
            f"Riesgo: {dictamen['nivel_riesgo']}. "
            f"{dictamen['resumen_evaluacion']}"
        )
        rows.append(
            {
                "question": case["pregunta"],
                "answer": answer,
                "contexts": trace["contextos"] or ["[sin contexto normativo]"],
                "ground_truth": case["ground_truth"],
                "case_id": case["id"],
                "dictamen": dictamen,
            }
        )
    return rows


def evaluate_with_ragas(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Evalúa faithfulness, answer_relevance y context_precision con RAGAS.
    Requiere OPENAI_API_KEY y dependencias de ragas instaladas.
    """
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, faithfulness
    except ImportError as exc:
        raise ImportError(
            "Faltan dependencias de evaluación. Instala: pip install ragas datasets"
        ) from exc

    dataset = Dataset.from_dict(
        {
            "question": [r["question"] for r in rows],
            "answer": [r["answer"] for r in rows],
            "contexts": [r["contexts"] for r in rows],
            "ground_truth": [r["ground_truth"] for r in rows],
        }
    )

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
    )
    # ragas puede devolver EvaluationResult o dict-like
    if hasattr(result, "to_pandas"):
        df = result.to_pandas()
        summary = {
            col: float(df[col].mean())
            for col in df.columns
            if col
            in {"faithfulness", "answer_relevancy", "context_precision", "answer_relevance"}
        }
        return {"summary": summary, "details": df.to_dict(orient="records")}
    if isinstance(result, dict):
        return {"summary": result, "details": rows}
    return {"summary": dict(result), "details": rows}


def main() -> int:
    print("=== test_ragas: evaluación AuditEngine ===")
    try:
        engine = AuditEngine()
        rows = build_ragas_dataset(engine)
        print(f"Casos evaluados por el motor: {len(rows)}")
        for row in rows:
            d = row["dictamen"]
            print(
                f"  - {row['case_id']}: {d['resultado']} "
                f"(riesgo={d['nivel_riesgo']}, contextos={len(row['contexts'])})"
            )

        print("\nEjecutando métricas RAGAS...")
        report = evaluate_with_ragas(rows)
        print("Resumen métricas:")
        for metric, value in report.get("summary", {}).items():
            print(f"  {metric}: {value:.4f}" if isinstance(value, float) else f"  {metric}: {value}")
        return 0
    except ValueError as exc:
        print(f"Configuración incompleta: {exc}")
        return 1
    except ImportError as exc:
        print(f"Dependencia faltante: {exc}")
        return 1
    except Exception as exc:
        print(f"Error en evaluación RAGAS: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
