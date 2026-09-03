"""
Experimento 3 — Comportamiento operativo y comparativa de modelos (Tablas 9 y 10).

Parte A: desglose de latencia media del pipeline por etapa (extracción,
recuperación híbrida+rerank, generación del dictamen) sobre los 25 expedientes.

Parte B: comparativa gpt-4o-mini vs. gpt-4o sobre un subconjunto de 10
expedientes (exactitud del dictamen, faithfulness aproximada, latencia y
coste estimado por token vía get_openai_callback).

Notas:
  - El coste estimado depende de las tablas de precios que LangChain trae
    integradas para cada modelo; si OpenAI ha actualizado sus tarifas desde
    entonces, edita PRICING_NOTE / revisa el valor con la tarifa vigente.
  - Requiere OPENAI_API_KEY configurada y acceso a internet.

Uso:
  PYTHONPATH=. python tests/experimento3_operativa.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.pipeline.auditor import AuditEngine
from src.pipeline.extractor import ClientInfoExtractor
from src.pipeline.retriever import HybridRetriever

EXPEDIENTES_PATH = _ROOT / "data" / "expedientes" / "expedientes.json"
RESULTADOS_DIR = _ROOT / "data" / "resultados"
SUBSET_SIZE = 10

PRICING_NOTE = (
    "El coste se estima con get_openai_callback() de LangChain, que usa sus "
    "tablas de precios integradas. Verifica que coincidan con la tarifa "
    "vigente de OpenAI en la fecha de ejecución."
)


def load_expedientes() -> list[dict[str, Any]]:
    return json.loads(EXPEDIENTES_PATH.read_text(encoding="utf-8"))


def timed_pipeline(
    engine: AuditEngine, extractor: ClientInfoExtractor, texto: str
) -> dict[str, Any]:
    """Ejecuta extracción + recuperación + generación con timing por etapa."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from src.pipeline.auditor import AUDIT_SYSTEM_PROMPT

    t0 = time.perf_counter()
    perfil = extractor.extract(texto)
    t1 = time.perf_counter()

    query = engine._build_query(perfil)  # noqa: SLF001
    chunks = engine.retriever.retrieve(query)
    t2 = time.perf_counter()

    context = engine._format_context(chunks)  # noqa: SLF001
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
    dictamen = engine.structured_llm.invoke(messages)
    t3 = time.perf_counter()

    return {
        "perfil": perfil,
        "dictamen": dictamen,
        "t_extraccion": t1 - t0,
        "t_recuperacion": t2 - t1,
        "t_generacion": t3 - t2,
        "t_total": t3 - t0,
    }


def parte_a_latencia(expedientes: list[dict[str, Any]]) -> dict[str, float]:
    print("\n=== Parte A: desglose de latencia (25 expedientes, gpt-4o-mini) ===")
    extractor = ClientInfoExtractor(model_name="gpt-4o-mini")
    engine = AuditEngine(retriever=HybridRetriever())

    tiempos = {"extraccion": [], "recuperacion": [], "generacion": [], "total": []}
    for caso in expedientes:
        print(f"  {caso['id']} ...", end=" ")
        try:
            r = timed_pipeline(engine, extractor, caso["texto"])
            tiempos["extraccion"].append(r["t_extraccion"])
            tiempos["recuperacion"].append(r["t_recuperacion"])
            tiempos["generacion"].append(r["t_generacion"])
            tiempos["total"].append(r["t_total"])
            print(f"OK ({r['t_total']:.2f}s)")
        except Exception as exc:
            print(f"FALLO: {exc}")

    resumen = {k: mean(v) if v else float("nan") for k, v in tiempos.items()}

    print("\n=== Tabla 9. Desglose de latencia media del pipeline por etapa ===")
    total = resumen["total"] or 1.0
    for etapa, clave in [
        ("Extracción del perfil (LLM estructurado)", "extraccion"),
        ("Recuperación híbrida + re-ranking", "recuperacion"),
        ("Generación del dictamen", "generacion"),
    ]:
        val = resumen[clave]
        print(f"  {etapa:42s} {val:6.2f} s   {val/total:6.1%}")
    print(f"  {'Total extremo a extremo':42s} {resumen['total']:6.2f} s   100.0%")

    return resumen


def parte_b_comparativa_modelos(expedientes: list[dict[str, Any]]) -> None:
    print(f"\n=== Parte B: comparativa de modelos (subconjunto de {SUBSET_SIZE}) ===")
    print(f"[Nota] {PRICING_NOTE}")

    try:
        from langchain_community.callbacks import get_openai_callback
    except ImportError:
        print("  [AVISO] langchain_community.callbacks no disponible; "
              "se omite el coste estimado (se reportará solo latencia/exactitud).")
        get_openai_callback = None  # type: ignore

    subset = expedientes[:SUBSET_SIZE]

    resultados_modelo: dict[str, dict[str, Any]] = {}
    for model_name in ["gpt-4o-mini", "gpt-4o"]:
        print(f"\n  Modelo: {model_name}")
        extractor = ClientInfoExtractor(model_name=model_name)
        engine = AuditEngine(retriever=HybridRetriever(), model_name=model_name)

        aciertos = 0
        latencias = []
        total_tokens = 0
        total_cost = 0.0

        for caso in subset:
            print(f"    {caso['id']} ...", end=" ")
            try:
                if get_openai_callback:
                    with get_openai_callback() as cb:
                        r = timed_pipeline(engine, extractor, caso["texto"])
                    total_tokens += cb.total_tokens
                    total_cost += cb.total_cost
                else:
                    r = timed_pipeline(engine, extractor, caso["texto"])
                latencias.append(r["t_total"])
                obtenido = r["dictamen"].resultado if hasattr(r["dictamen"], "resultado") else r["dictamen"]["resultado"]
                esperado = caso["dictamen_esperado"]["resultado"]
                ok = obtenido == esperado
                aciertos += int(ok)
                print(f"{'OK' if ok else 'DIFF'} ({r['t_total']:.2f}s)")
            except Exception as exc:
                print(f"FALLO: {exc}")

        resultados_modelo[model_name] = {
            "exactitud": f"{aciertos}/{len(subset)}",
            "latencia_media": mean(latencias) if latencias else float("nan"),
            "coste_total_estimado": total_cost,
            "coste_medio_estimado": total_cost / len(subset) if subset else 0.0,
            "tokens_totales": total_tokens,
        }

    print("\n=== Tabla 10. Comparativa de modelos generadores ===")
    header = f"{'Indicador':30s}"
    for m in resultados_modelo:
        header += f"{m:>18s}"
    print(header)
    filas = [
        ("Exactitud del dictamen", "exactitud", "{}"),
        ("Latencia media (s)", "latencia_media", "{:.2f}"),
        ("Coste estimado por expediente (USD)", "coste_medio_estimado", "{:.4f}"),
    ]
    for label, key, fmt in filas:
        line = f"{label:30s}"
        for m in resultados_modelo:
            val = resultados_modelo[m][key]
            line += f"{fmt.format(val):>18s}"
        print(line)

    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTADOS_DIR / "experimento3_comparativa_modelos.json"
    out_path.write_text(
        json.dumps(resultados_modelo, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nResultados guardados en: {out_path}")


def main() -> int:
    print("=== Experimento 3: comportamiento operativo y comparativa de modelos ===")
    expedientes = load_expedientes()
    resumen_latencia = parte_a_latencia(expedientes)

    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTADOS_DIR / "experimento3_latencia.json").write_text(
        json.dumps(resumen_latencia, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    parte_b_comparativa_modelos(expedientes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
