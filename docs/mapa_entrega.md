# Mapa de la entrega

> Borrador para decidir en grupo qué entra en el informe, qué va a un anexo y qué queda afuera. Armado el 4/12/2026 sobre la rama `entrega` a partir de lo que hay en el repo. Las columnas **Entra** están vacías a propósito: se completan cuando lo decidamos. Lo marcado como *a confirmar* lo deduje de los archivos y hay que revisarlo con quien corrió el experimento.

**Qué pide la consigna:** informe (máximo 8 páginas A4, formato IEEE sugerido: introducción, método, datos, resultados y discusión), código fuente, enlaces a los datasets y póster. Si no entra en el campus, se sube el informe con un enlace a Drive con todo.

## 1. Experimentos

| ID | Pregunta | Notebook | Ejecutado | Resultados | Estado | Resultado principal | Entra |
|---|---|---|---|---|---|---|---|
| EDA | Qué datos hay y qué riesgos tienen | `01_eda_datasets_rewear_ai` | — (el propio 01) | `reports/eda_*`, `reports/dataset_audit.md`, `reports/*/eda_*.md` | Terminado | Defectos de mediana 25 px (agujeros) y 18 px (manchas) en la foto original; a 640 px quedan en 4,2 y 3,0 px | |
| E1 | ¿Foto reducida, más resolución o tiles? (CISUTAC, YOLO) | `02_baseline_supervisado_cisutac` | `02_ejecutado_holes`, `02_ejecutado_spots` | `reports/cisutac/predicciones_bloque_a/` | Terminado con YOLO11n; elige A3 (tiles 640) en valid | Holes A3 valid 0,131 de mAP@0.5 (YOLO11n) | |
| E1 · 02b | ¿La A3 mejora con más épocas? (Holes) | `02b_a3_presupuesto_extendido_holes` | `02b_ejecutado_a3_extendida_holes` | Sólo en el notebook ejecutado | Terminado, sólo valid | No: 0,107 con hasta 100 épocas contra 0,131 con 26 | |
| E1 · 02c | ¿La ventaja de A3 se sostiene con 3 semillas? (YOLO26n) | `02c_semillas_cisutac` | `02c_semillas_cisutac_ejecutado_holes`, `..._spots` | `reports/cisutac/semillas/` | Terminado, **valid y test**. Las conclusiones del notebook están sin escribir | A3 gana en las 3 semillas. Test, media ± desvío: Holes A3 0,135 ± 0,016 (A1 0,083; A0 0,043); Spots A3 0,109 ± 0,002 (A1 0,060; A0 0,027) | |
| Errores | ¿Por qué el mAP de la A3 es bajo? (issue #5) | — (scripts) | — | `reports/cisutac/errores/` | Terminado, sólo valid | El modelo ve el 87 % de los agujeros entre sus 100 candidatas; el problema son las alucinaciones y las cajas mal encuadradas | |
| E1 · 02d | ¿Negativos difíciles (por tile) mejoran la A3? (Holes) | `02d_mejora_a3_cisutac` | `02d_mejora_a3_cisutac_ejecutado_holes` | Sólo en el notebook ejecutado | Terminado, sólo valid. Conclusiones sin escribir | No: A3 0,226; 100 % difíciles 0,134; 50 % difíciles 0,163 | |
| E1 · 02f | ¿Negativos difíciles desde falsas alarmas por foto? (Holes) | `02f_mineria_falsas_alarmas_holes` | **Falta** | — | Pendiente: requiere revisión manual de candidatos en Kaggle | — | |
| Checkpoint | Elegir checkpoint por mAP por foto en valid | `scripts/select_checkpoint.py` (sólo en la rama `seleccion-checkpoint`) | — | — | *A confirmar* si sigue en uso; el 02d lo menciona como paso siguiente | — | |
| E2 | Anomalías en RAW-FABRID (clásico, PaDiM, PatchCore) | `03_anomalias_raw_fabrid` | `03_anomalias_raw_fabrid_resultados` | `reports/raw_fabrid/` | Terminado, valid y test | AUROC por patch en test: PatchCore 0,902; PaDiM 0,864; clásico 0,596 | |
| E3 | YOLO11n-seg vs. PatchCore en FabriD | `04_comparacion_fabrid`, `04b_test_fabrid` | `04_ejecutado_validacion_fabrid.ipynb.ipynb`, `04b_ejecutado_test_fabrid` | `reports/fabrid/04_validacion_v3.json` | Terminado, valid y test | AUROC por imagen en test: YOLO-seg 0,874; PatchCore 0,643 (diferencia +0,231, IC 0,148–0,308) | |
| E3 · 05 | ¿Por qué PatchCore rinde peor en FabriD? | `05_diagnostico_patchcore_fabrid` | **Falta** (*a confirmar*) | — | *A confirmar* | — | |
| E4 | Transferencia FabriD → CISUTAC sin ajuste | `04_transferencia_fabrid_cisutac` (sólo en la rama `e4-transferencia`) | — | `reports/integracion/` (factibilidad) | *A confirmar* si sigue en el plan; no está integrado en `entrega` | — | |
| E5 | PatchCore vs. YOLO por tiles en CISUTAC (propuesta del tutor) | `06_patchcore_cisutac` | `06_ejecutado_patchcore_spots`, `06_ejecutado_patchcore_holes` | `reports/cisutac/patchcore_vs_yolo/` | Spots: terminado, valid y test. Holes: sólo valid (test espera al issue #7) | Negativo para PatchCore. Spots test, AUROC por tile: PatchCore 0,490; YOLO A3 0,752 | |
| E6 | Verificador de segunda etapa sobre la A3 | `02e_verificador_cisutac` | `02e_verificador_cisutac_ejecutado_holes` | `reports/cisutac/verificador/` | Terminado en Holes, sólo valid; no cumple el criterio; Spots no se corre | 0,226 → 0,241 de mAP@0.5, diferencia +0,015 (IC −0,033 a +0,067) | |
| E7 | Alerta «posible defecto: revisar imagen» por imagen | `scripts/alerta_por_imagen.py` | — | `reports/cisutac/alerta_por_imagen/` | CISUTAC hecho (Holes valid, Spots valid y test, YOLO11n); FabriD pendiente de exportar puntajes del 04b | Alerta sobre el defecto: Holes valid 47 %, Spots test 55 % con la A3; 28 % y 18 % con la A0 | |

## 2. Cosas abiertas que afectan la entrega

- **Issue #7 (YOLO final de Holes):** define checkpoint, YOLO11n o YOLO26n y umbral. Bloquea el test de E5 Holes. Hay que decidir si se cierra antes de la entrega o si E5 Holes queda sólo en valid.
- **YOLO11n vs. YOLO26n:** el 02 eligió las variantes con YOLO11n; 02c, 02d, 02e y 02f usan YOLO26n. El informe tiene que decir qué número sale de qué modelo.
- **Conclusiones sin escribir** en los notebooks ejecutados 02c y 02d.
- **Tabla comparativa** (`reports/tabla_comparativa.md`): es del 26/11; hay que regenerarla con `scripts/generate_comparison_table.py` para incluir semillas, E5 y E6.
- **Faltantes del bloque A:** las predicciones de la 02b no están en `reports/cisutac/predicciones_bloque_a/` (lo indica su README).
- **Ramas sin integrar:** `seleccion-checkpoint` y `e4-transferencia` (consultar a sus autoras). `Beresten` no se usa.

## 3. Orden y limpieza pendientes del repo

- `README.md` desactualizado: dice que sólo está el EDA y que `results/` está vacío.
- La consigna en PDF está dos veces (`Trabajo Práctico Final.pdf` con el acento codificado de dos formas distintas; los archivos son idénticos).
- `notebooks/ejecutados/04_ejecutado_validacion_fabrid.ipynb.ipynb` tiene la extensión duplicada.
- Lo que no entre en el informe puede ir a un anexo; el tag `antes-de-ordenar` guarda el estado previo.

## 4. Material para el informe y el póster

- `reports/resultados_preliminares.md`: resultados preliminares para el tutor, con la estructura del informe.

- `reports/cisutac/borrador_informe_cisutac.md`: borrador de la sección de datos y resultados de CISUTAC.
- `docs/guia_conceptual.md`: explicaciones de YOLO, tiles, métricas, anomalías y preguntas probables del oral.
- `reports/protocolo_experimental.md`: diseño de cada experimento (E1–E6) fijado antes de correrlos.
- `docs/DATASETS.md`: enlaces, licencias y estructura de los datasets (cubre el entregable «enlaces a los datasets»).
