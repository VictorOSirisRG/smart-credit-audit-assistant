# Asistente Inteligente de Auditoría Preventiva

**Validación de Riesgo y Políticas de Crédito Bancario** — Backend Python para TFM

Sistema de auditoría preventiva basado en **RAG Híbrido** (Qdrant + BM25 + FlashRank), extracción estructurada con **Pydantic**, motor de decisión con **explicabilidad / rastro de citas**, servidor **FastMCP** y evaluación con **RAGAS**.

---

## Arquitectura

```
Expediente (texto libre)
        │
        ▼
┌───────────────────┐
│ ClientInfoExtractor│ ── LLM + with_structured_output(PerfilCliente)
└─────────┬─────────┘
          │ PerfilCliente
          ▼
┌───────────────────┐     ┌──────────────────────────────────────┐
│    AuditEngine    │────▶│ HybridRetriever                      │
│  (dictamen +      │     │  1. Dense search (Qdrant)             │
│   citas)          │     │  2. Sparse search (BM25Okapi)         │
└─────────┬─────────┘     │  3. Rerank (FlashRank → TOP_K_RERANK) │
          │               └──────────────────▲───────────────────┘
          ▼                                  │
┌───────────────────┐                        │
│ DictamenAuditoria │              DocumentIngestor
│ APROBADO /        │              (PDF/TXT/MD → chunks → Qdrant)
│ RECHAZADO /       │
│ PENDIENTE_...     │
└───────────────────┘
          ▲
          │
     mcp_server.py (FastMCP tools)
```

### Componentes clave

| Módulo | Responsabilidad |
|--------|-----------------|
| `src/config.py` | Variables de entorno y parámetros RAG |
| `src/connection.py` | Singleton `InfrastructureManager` (Qdrant, LLM, Embeddings) |
| `src/pipeline/ingestion.py` | Carga, chunking legal e indexación |
| `src/pipeline/retriever.py` | Recuperación híbrida + rerank |
| `src/pipeline/extractor.py` | Extracción `PerfilCliente` |
| `src/pipeline/auditor.py` | Motor de dictamen con anti-alucinación |
| `mcp_server.py` | Tools MCP para auditoría, ingesta y consulta |
| `tests/` | Sanity de infra + evaluación RAGAS |

---

## Estructura del proyecto

```
ASISTENTE_AUDITORIA/
├── data/
│   ├── indices/              # Qdrant embebido local
│   └── normativas/           # Manuales PDF/TXT/MD
├── src/
│   ├── pipeline/
│   │   ├── ingestion.py
│   │   ├── retriever.py
│   │   ├── extractor.py
│   │   └── auditor.py
│   ├── config.py
│   └── connection.py
├── tests/
│   ├── check_infra.py
│   └── test_ragas.py
├── .env.example
├── .env
├── .gitignore
├── README.md
├── requirements.txt
└── mcp_server.py
```

---

## Requisitos

- Python 3.10+
- Clave de API de OpenAI (`OPENAI_API_KEY`)

---

## Instalación

```bash
cd ASISTENTE_AUDITORIA
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edita .env y define OPENAI_API_KEY
```

---

## Uso rápido

### 1. Ingestar normativas

Coloca PDF/TXT/MD en `data/normativas/` (ya hay un manual sintético de ejemplo) y ejecuta:

```bash
# Desde ASISTENTE_AUDITORIA/
PYTHONPATH=. python -m src.pipeline.ingestion
```

### 2. Comprobar infraestructura

```bash
PYTHONPATH=. python tests/check_infra.py
```

### 3. Extraer perfil / auditar (módulos independientes)

```bash
PYTHONPATH=. python -m src.pipeline.extractor
PYTHONPATH=. python -m src.pipeline.retriever
PYTHONPATH=. python -m src.pipeline.auditor
```

### 4. Servidor FastMCP

```bash
PYTHONPATH=. python mcp_server.py
```

Tools expuestas:

| Tool | Descripción |
|------|-------------|
| `auditar_expediente(texto_cliente)` | Extrae perfil + dictamen completo |
| `ingestar_normativas()` | Indexa `data/normativas/` en Qdrant |
| `consultar_normativa(consulta)` | Solo búsqueda híbrida |

### 5. Evaluación RAGAS

```bash
PYTHONPATH=. python tests/test_ragas.py
```

Métricas: **faithfulness**, **answer_relevancy**, **context_precision**.

---

## Esquemas Pydantic

### `PerfilCliente`

- `nombre`, `edad`, `ingresos_mensuales`, `deudas_actuales`
- `antiguedad_laboral_meses`, `monto_solicitado`
- `scoring_crediticio`, `historial_mora`

### `DictamenAuditoria`

- `resultado`: `APROBADO` | `RECHAZADO` | `PENDIENTE_REVISION_MANUAL`
- `resumen_evaluacion`
- `politicas_aplicadas` (citas de políticas/artículos)
- `rastro_auditoria` (citas textuales de la normativa)
- `nivel_riesgo`: `BAJO` | `MEDIO` | `ALTO`

---

## Parámetros RAG (por defecto)

| Parámetro | Valor |
|-----------|-------|
| `CHUNK_SIZE` | 800 |
| `CHUNK_OVERLAP` | 150 |
| `TOP_K_RETRIEVAL` | 10 |
| `TOP_K_RERANK` | 3 |
| Embeddings | `text-embedding-3-small` |
| LLM | `gpt-4o-mini` (temperature 0) |
| Colección Qdrant | `normativas_bancarias` |

---

## Notas de diseño (TFM)

1. **RAG híbrido**: combina semántica (dense) y léxico (BM25) antes del rerank, mejorando recall en textos legales con terminología específica.
2. **Explicabilidad**: el prompt del auditor obliga a citar fragmentos recuperados; sin contexto suficiente → `PENDIENTE_REVISION_MANUAL`.
3. **MCP**: permite integrar el asistente en clientes compatibles (Cursor, Claude Desktop, etc.) como herramientas invocables.
4. **RAGAS**: aporta evidencia cuantitativa de fidelidad y relevancia sobre un dataset sintético controlado.

---

## Licencia / Aviso

El manual incluido en `data/normativas/` es **sintético y didáctico**. No constituye normativa bancaria real ni asesoramiento financiero o legal.
