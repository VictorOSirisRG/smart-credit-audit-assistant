# Manual Interno de Políticas de Crédito Bancario (muestra sintética para TFM)
# Documento de referencia para ingestión RAG — NO constituye normativa real.

## Artículo 1. Objeto y alcance
El presente Manual establece los criterios de riesgo y políticas de crédito aplicables
a la concesión de préstamos personales a personas físicas. Toda solicitud debe
someterse a auditoría preventiva antes de su formalización.

## Artículo 2. Scoring crediticio mínimo
Para la aprobación automática de un préstamo personal, el scoring crediticio del
solicitante deberá ser igual o superior a 650 puntos en la escala interna 0-1000.
Las solicitudes con scoring entre 550 y 649 puntos requerirán revisión manual
obligatoria por un analista de riesgos. Las solicitudes con scoring inferior a 550
puntos serán rechazadas.

## Artículo 3. Ratio máximo de endeudamiento
El ratio de endeudamiento mensual del cliente, calculado como la suma de cuotas
vigentes más la cuota estimada del nuevo crédito dividida entre los ingresos netos
mensuales, no podrá superar el 40%. Si el ratio supera el 40% y es inferior o igual
al 50%, la operación quedará pendiente de revisión manual. Ratios superiores al 50%
implican rechazo automático.

## Artículo 4. Historial de mora
La existencia de historial de mora en los últimos 24 meses es causa de rechazo
automático, salvo que el comité de crédito autorice expresamente una excepción
documentada. En ausencia de dicha autorización, el dictamen será RECHAZADO.

## Artículo 5. Antigüedad laboral
Se exige una antigüedad laboral mínima de 12 meses en el empleo actual o, en su
defecto, 24 meses de trayectoria laboral demostrable en los últimos tres años.
Solicitudes con antigüedad inferior a 6 meses serán rechazadas. Entre 6 y 11 meses
requerirán revisión manual.

## Artículo 6. Relación monto solicitado / ingresos anuales
El monto solicitado no podrá exceder 8 veces los ingresos netos mensuales del
cliente (equivalente aproximado a dos tercios de la renta anual neta). Montos entre
6 y 8 veces los ingresos mensuales requerirán justificación adicional y revisión
manual. Montos superiores a 8 veces serán rechazados.

## Artículo 7. Edad del solicitante
El solicitante deberá tener entre 18 y 70 años cumplidos a la fecha de la solicitud.
Para edades entre 65 y 70 años, se exigirá plan de amortización que finalice como
máximo a los 75 años del titular y revisión manual del expediente.

## Artículo 8. Nivel de riesgo
El nivel de riesgo se clasifica como:
- BAJO: scoring ≥ 700, sin mora, ratio ≤ 30%, antigüedad ≥ 24 meses.
- MEDIO: no cumple todos los criterios de BAJO pero tampoco los de ALTO.
- ALTO: scoring < 600, o historial de mora, o ratio > 40%, o antigüedad < 12 meses.

## Artículo 9. Dictamen de auditoría preventiva
El auditor preventivo emitirá uno de los siguientes resultados:
- APROBADO: se cumplen todos los umbrales de aprobación automática.
- RECHAZADO: se incumple al menos una causa de rechazo automático.
- PENDIENTE_REVISION_MANUAL: el expediente no es claramente aprobable ni
  rechazable, o la evidencia normativa es insuficiente.

## Artículo 10. Explicabilidad y rastro de citas
Toda decisión de auditoría deberá citar textualmente los artículos aplicados y
conservar un rastro de auditoría verificable por un revisor humano.
