"""
Experimento 2 — Calidad del dictamen de auditoría (reproduce Tablas 6, 7 y 8).

Ejecuta el pipeline completo (extracción + auditoría) sobre los 25 expedientes
de data/expedientes/expedientes.json y calcula:

  - Tabla 6: métricas RAGAS (faithfulness, answer_relevancy, context_precision)
    para la configuración híbrida+FlashRank, con análisis de sensibilidad
    frente a recuperación puramente densa.
  - Tabla 7: exactitud del extractor estructurado, campo a campo.
  - Tabla 8: exactitud del dictamen final por estrato de dificultad.
  - Verificación literal de las citas del rastro de auditoría contra el corpus.

Requisitos previos:
  - Ingesta ejecutada y OPENAI_API_KEY configurada en .env
  - pip install ragas datasets (ya incluido en requirements.txt)

Uso:
  PYTHONPATH=. python tests/experimento2_dictamen.py
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.pipeline.auditor import AuditEngine, DictamenAuditoria
from src.pipeline.extractor import ClientInfoExtractor, PerfilCliente
from src.pipeline.retriever import HybridRetriever

EXPEDIENTES_PATH = _ROOT / "data" / "expedientes" / "expedientes.json"
NORMATIVAS_DIR = _ROOT / "data" / "normativas"
RESULTADOS_DIR = _ROOT / "data" / "resultados"

PERFIL_FIELDS = [
    "nombre",
    "edad",
    "ingresos_mensuales",
    "deudas_actuales",
    "antiguedad_laboral_meses",
    "monto_solicitado",
    "scoring_crediticio",
    "historial_mora",
]


class DenseOnlyRetriever(HybridRetriever):
    """Variante del recuperador que omite BM25 y FlashRank (análisis de sensibilidad)."""

    def retrieve(self, query: str):  # type: ignore[override]
        return self.dense_search(query, top_k=self.top_k_rerank)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def load_expedientes() -> list[dict[str, Any]]:
    return json.loads(EXPEDIENTES_PATH.read_text(encoding="utf-8"))


def load_corpus_text() -> str:
    parts = []
    for path in sorted(NORMATIVAS_DIR.glob("*.md")):
        parts.append(path.read_text(encoding="utf-8"))
    return "\n".join(parts)


def campos_correctos(extraido: PerfilCliente, esperado: dict[str, Any]) -> dict[str, bool]:
    resultado = {}
    for field in PERFIL_FIELDS:
        valor_extraido = getattr(extraido, field)
        valor_esperado = esperado[field]
        if isinstance(valor_esperado, float):
            ok = abs(float(valor_extraido) - valor_esperado) < 1e-6
        elif isinstance(valor_esperado, bool):
            ok = bool(valor_extraido) == valor_esperado
        elif field == "nombre":
            ok = _norm(valor_extraido) == _norm(valor_esperado)
        else:
            ok = valor_extraido == valor_esperado
        resultado[field] = ok
    return resultado


def verificar_citas(citas: list[str], corpus_text: str) -> tuple[int, int, list[str]]:
    corpus_norm = _norm(corpus_text)
    exactas = 0
    no_exactas: list[str] = []
    for cita in citas:
        cita_limpia = cita.strip().strip('"').strip("«»")
        if _norm(cita_limpia) and _norm(cita_limpia) in corpus_norm:
            exactas += 1
        else:
            no_exactas.append(cita)
    return exactas, len(citas), no_exactas


def run_pipeline_over_expedientes(
    engine: AuditEngine, extractor: ClientInfoExtractor, expedientes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    corpus_text = load_corpus_text()
    filas: list[dict[str, Any]] = []

    for caso in expedientes:
        print(f"  Procesando {caso['id']} ({caso['estrato']}) ...")
        registro: dict[str, Any] = {
            "id": caso["id"],
            "estrato": caso["estrato"],
            "extraccion_ok": False,
            "dictamen_ok": False,
        }
        try:
            perfil = extractor.extract(caso["texto"])
            registro["extraccion_ok"] = True
            registro["campos_correctos"] = campos_correctos(perfil, caso["perfil_esperado"])
        except Exception as exc:  # incluye ValidationError de Pydantic
            print(f"    [WARN] Extracción fallida en {caso['id']}: {exc}")
            registro["campos_correctos"] = {f: False for f in PERFIL_FIELDS}
            filas.append(registro)
            continue

        try:
            trace = engine.audit_with_trace(perfil)
            dictamen = trace["dictamen"]
            registro["dictamen_ok"] = True
            registro["resultado_obtenido"] = dictamen["resultado"]
            registro["resultado_esperado"] = caso["dictamen_esperado"]["resultado"]
            registro["coincide"] = (
                dictamen["resultado"] == caso["dictamen_esperado"]["resultado"]
            )
            registro["contextos"] = trace["contextos"]
            registro["query"] = trace["query"]
            registro["respuesta"] = (
                f"Resultado: {dictamen['resultado']}. Riesgo: {dictamen['nivel_riesgo']}. "
                f"{dictamen['resumen_evaluacion']}"
            )
            exactas, total, no_exactas = verificar_citas(
                dictamen.get("rastro_auditoria", []), corpus_text
            )
            registro["citas_exactas"] = exactas
            registro["citas_total"] = total
            registro["citas_no_exactas"] = no_exactas
        except Exception as exc:
            print(f"    [WARN] Auditoría fallida en {caso['id']}: {exc}")

        filas.append(registro)

    return filas


def tabla_7_exactitud_extractor(filas: list[dict[str, Any]]) -> None:
    print("\n=== Tabla 7. Exactitud del extractor estructurado por campo ===")
    total_casos = len(filas)
    aciertos_totales = 0
    campos_totales = 0
    for field in PERFIL_FIELDS:
        aciertos = sum(1 for f in filas if f["campos_correctos"].get(field))
        aciertos_totales += aciertos
        campos_totales += total_casos
        print(f"  {field:28s} {aciertos:3d}/{total_casos:<3d}  {aciertos/total_casos:6.1%}")
    print(
        f"  {'TOTAL':28s} {aciertos_totales:3d}/{campos_totales:<3d}  "
        f"{aciertos_totales/campos_totales:6.1%}"
    )


def tabla_8_exactitud_dictamen(filas: list[dict[str, Any]]) -> None:
    print("\n=== Tabla 8. Exactitud del dictamen final por estrato de dificultad ===")
    estratos = [
        "cumplimiento_claro",
        "incumplimiento_claro",
        "incumplimiento_multiple",
        "limitrofe",
        "incompleto_ambiguo",
    ]
    total_correctos = 0
    total_casos = 0
    for estrato in estratos:
        casos_estrato = [f for f in filas if f["estrato"] == estrato]
        correctos = sum(1 for f in casos_estrato if f.get("coincide"))
        n = len(casos_estrato)
        total_correctos += correctos
        total_casos += n
        pct = (correctos / n) if n else 0.0
        print(f"  {estrato:26s} {correctos:2d}/{n:<2d}  {pct:6.1%}")
    pct_total = (total_correctos / total_casos) if total_casos else 0.0
    print(f"  {'TOTAL':26s} {total_correctos:2d}/{total_casos:<2d}  {pct_total:6.1%}")

    fallos = [f for f in filas if f.get("dictamen_ok") and not f.get("coincide")]
    if fallos:
        print("\n  Casos con discrepancia (revisar manualmente):")
        for f in fallos:
            print(
                f"    - {f['id']} ({f['estrato']}): esperado={f['resultado_esperado']} "
                f"obtenido={f['resultado_obtenido']}"
            )


def tabla_citas(filas: list[dict[str, Any]]) -> None:
    exactas = sum(f.get("citas_exactas", 0) for f in filas)
    total = sum(f.get("citas_total", 0) for f in filas)
    print(f"\n=== Verificación literal de citas ===")
    if total:
        print(f"  Citas literalmente exactas: {exactas}/{total} ({exactas/total:.1%})")
    else:
        print("  No se emitieron citas evaluables.")


def run_ragas(filas: list[dict[str, Any]], label: str) -> dict[str, float]:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, faithfulness
    except ImportError:
        print("  [AVISO] ragas/datasets no instalados; omito métricas RAGAS.")
        return {}

    usable = [f for f in filas if f.get("dictamen_ok")]
    if not usable:
        print("  [AVISO] No hay dictámenes válidos para evaluar con RAGAS.")
        return {}

    dataset = Dataset.from_dict(
        {
            "question": [f["query"] for f in usable],
            "answer": [f["respuesta"] for f in usable],
            "contexts": [f["contextos"] or ["[sin contexto normativo]"] for f in usable],
            "ground_truth": [
                f"Resultado esperado: {f['resultado_esperado']}" for f in usable
            ],
        }
    )
    print(f"  Ejecutando RAGAS ({label}) sobre {len(usable)} expedientes...")
    result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision])
    df = result.to_pandas()
    summary = {
        col: float(df[col].mean())
        for col in df.columns
        if col in {"faithfulness", "answer_relevancy", "context_precision"}
    }
    return summary


def main() -> int:
    print("=== Experimento 2: calidad del dictamen de auditoría ===")
    expedientes = load_expedientes()
    print(f"Expedientes cargados: {len(expedientes)}")

    extractor = ClientInfoExtractor()

    print("\n[1/2] Configuración propuesta: híbrida + FlashRank")
    engine_hibrido = AuditEngine(retriever=HybridRetriever())
    t0 = time.time()
    filas_hibrido = run_pipeline_over_expedientes(engine_hibrido, extractor, expedientes)
    print(f"  Completado en {time.time() - t0:.1f} s")

    tabla_7_exactitud_extractor(filas_hibrido)
    tabla_8_exactitud_dictamen(filas_hibrido)
    tabla_citas(filas_hibrido)

    print("\n[2/2] Análisis de sensibilidad: recuperación puramente densa")
    engine_denso = AuditEngine(retriever=DenseOnlyRetriever())
    filas_denso = run_pipeline_over_expedientes(engine_denso, extractor, expedientes)

    print("\n=== Tabla 6. Métricas RAGAS por configuración de recuperación ===")
    resumen_hibrido = run_ragas(filas_hibrido, "híbrida + FlashRank")
    resumen_denso = run_ragas(filas_denso, "solo densa")

    if resumen_hibrido and resumen_denso:
        print(f"\n  {'Métrica':22s} {'Híbrida+FlashRank':>18s} {'Solo densa':>12s} {'Δ':>8s}")
        for metric in ["faithfulness", "answer_relevancy", "context_precision"]:
            h = resumen_hibrido.get(metric, float('nan'))
            d = resumen_denso.get(metric, float('nan'))
            print(f"  {metric:22s} {h:18.3f} {d:12.3f} {h - d:8.3f}")

    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "filas_hibrido": filas_hibrido,
        "filas_denso": filas_denso,
        "ragas_hibrido": resumen_hibrido,
        "ragas_denso": resumen_denso,
    }
    out_path = RESULTADOS_DIR / "experimento2_dictamen.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nResultados guardados en: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
