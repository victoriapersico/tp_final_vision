# E5 · PatchCore contra YOLO en CISUTAC Holes (sólo valid)

**Test sin abrir.** El E5 de Holes se reporta sólo en validación: el modelo final de Holes quedó como la A3 con YOLO26n (media de tres semillas, E1).
- **PatchCore:** su parte de la configuración quedó elegida en valid y congelada en [`configuracion_congelada.json`](configuracion_congelada.json).
- **YOLO:** su parte está marcada como pendiente (`yolo_pendiente`). Mientras esa marca exista, el notebook se niega a evaluar test.

Mismo diseño, código y criterios que Spots; ver [`../spots/README.md`](../spots/README.md) y el E5 del [protocolo](../../../protocolo_experimental.md). Ejecución: [`notebooks/ejecutados/06_ejecutado_patchcore_holes.ipynb`](../../../../notebooks/ejecutados/06_ejecutado_patchcore_holes.ipynb).

- **YOLO A3** es tiles640 **neg1**, la variante elegida en valid en el notebook 02 para Holes; en Spots era neg0.
- **Escala:** gana **×1**. Supera a ×0,5 a 3 decimales (0,592 contra 0,575).
- **τ:** el percentil 99,9 del mapa.
- **Umbral de puntaje:** 0.

## Valid

43 fotos y 71 agujeros. Se evalúan 2.886 tiles sanos y 77 con defecto.

| Modelo | AUROC por tile (IC 95 %) | AUROC dentro de cada foto (IC 95 %) | Fotos | PatchCore ×1 − modelo (IC 95 %) |
|---|---:|---:|---:|---:|
| **PatchCore ×1** | 0,592 (0,528–0,662) | 0,626 (0,557–0,695) | 43 | — |
| PatchCore ×0,5 | 0,575 (0,516–0,636) | 0,612 (0,547–0,680) | 43 | +0,017 (−0,022 a +0,059) |
| YOLO A3 | 0,876 (0,824–0,924) | 0,879 (0,818–0,931) | 43 | −0,285 (−0,350 a −0,207) |
| YOLO A0 | 0,730 (0,640–0,811) | 0,723 (0,635–0,802) | 43 | −0,138 (−0,251 a −0,015) |

**Por defecto**

| Modelo | mAP@0.5 | AP_small | Umbral | Recall a IoU 0,5 (IC 95 %) | Recall a IoU 0,1 | Cajas |
|---|---:|---:|---:|---:|---:|---:|
| PatchCore ×1 | 0,000 | 0,000 | 0,00 | 0,000 (0,000–0,000) | 0,000 | 106 |
| YOLO A3 | 0,131 | 0,077 | 0,18 | 0,225 (0,143–0,319) | 0,296 | 19.673 |
| YOLO A0 | 0,042 | 0,000 | 0,05 | 0,085 (0,029–0,167) | 0,169 | 4.917 |
| YOLO A3 + filtro de fondo | 0,131 | 0,077 | 0,18 | 0,225 (0,143–0,319) | 0,296 | 19.514 |

El recall por tamaño a IoU 0,1, 0,3 y 0,5 está en [`resultados_valid.json`](resultados_valid.json) y en el notebook.

- **YOLO A3**, de 19 agujeros de menos de 16 px, encuentra el 10,5 % a IoU 0,5 y el 21,1 % a IoU 0,1.
- **PatchCore** no encuentra ninguno en ningún tamaño ni IoU.
- **Recálculo de YOLO:** el mAP@0.5 coincide con el `metricas.json` del bloque A.

**τ y el umbral no significan nada**, igual que en Spots. Con todos los candidatos el mAP@0.5 en valid es 0,0002 o menos.
- Con los τ más bajos (percentiles 90 a 99) alguna caja coincide con un agujero, pero entre 1.000 y 6.000 cajas sobre la estructura de las prendas.
- El criterio de empate eligió el τ más alto, que deja 106 cajas y ninguna sobre un agujero.

## Controles

Están en [`controles_valid.json`](controles_valid.json) y en el notebook.

| Control | PatchCore ×1 | PatchCore ×0,5 |
|---|---:|---:|
| AUROC por tile según la tela del tile: 25–60 % / 60–90 % / 90–100 % | 0,545 / 0,626 / 0,602 | 0,614 / 0,619 / 0,568 |
| Disco oscuro de 20 px en 60 tiles sanos: AUROC con disco contra sin disco | 0,992 | 0,878 |
| Percentil del mapa dentro de las cajas reales (mediana): < 16 / 16–32 / 32–64 / ≥ 64 px | 89 / 96 / 94 / 99 | 92 / 95 / 92 / 96 |
| Mediana del máximo por tile: banco / sanos de train fuera del banco / sanos de valid / con defecto de valid | 2,35 / 2,53 / 2,56 / 2,67 | 2,37 / 2,46 / 2,59 / 2,64 |

En el rango de 25–60 % de tela hay sólo 3 tiles con defecto, así que ese AUROC no es confiable.

**Espacio latente (ilustrativo; sólo valid, ×1; sección 6 bis del notebook).**

![Espacio latente de PatchCore en valid](espacio_latente_valid.png)

El mismo gráfico que en Spots. La proyección es sólo ilustrativa; el respaldo es el histograma de la distancia real al banco.
- **Los agujeros se alejan más que las manchas.** El parche más lejano de cada agujero tiene una mediana de 2,56, contra 2,11 de un parche sano al azar, y queda en el percentil 96 de los sanos. En Spots, las manchas quedaban en el 79.
- **No alcanza para separarlos.** Sólo 6 de 71 agujeros pasan el corte del 1 % de sanos más lejanos, y ninguno de menos de 16 px. Ese 1 % queda todavía más lejos (mediana 3,16) y aparece en otra zona del espacio.
- **Es coherente con los resultados de valid:** un AUROC por tile sobre el azar, pero ningún agujero encontrado por defecto.

**Mosaico: qué son los parches sanos más lejanos del banco (sección 6 bis del notebook).**

![Mosaico de parches en valid](mosaico_outliers_valid.png)

A la izquierda, 24 parches al azar del 1 % de sanos más lejanos del banco; a la derecha, 24 parches de agujeros reales. Se toman como mucho 2 por foto. Contados a ojo, los de la izquierda son:
- **unos 8 estampados de alto contraste:** rayas, lunares, un logo, dibujos geométricos y bloques de color;
- **6 de la percha:** el gancho de metal, la barra rosa y una pinza;
- **6 cierres o herrajes metálicos;**
- **3 costuras, puños o dobladillos;**
- **1 tela acanalada.**

Cuellos, casi ninguno.
- **El tope de 2 por foto subestima el estampado.** El 66 % del 1 % más lejano sale de una sola prenda, un pantalón con rayas finas rojas y blancas (image_id 11). Otro 10 % sale de un pantalón a lunares (image_id 4).
- **No es un efecto del relleno de la CNN.** Sólo el 1,6 % del 1 % cae en el borde del tile, contra el 12 % de las posiciones.
- **Los agujeros quedan por debajo.** A la derecha, el parche cae en el borde roto o deshilachado del agujero, con distancias de 2,3 a 2,8. Sólo 2 de 24 pasan el corte, y los dos están sobre tela estampada.

## Comparación con Spots (valid)

| | Spots | Holes |
|---|---:|---:|
| PatchCore, AUROC por tile (escala elegida) | 0,437 | 0,592 |
| YOLO A3, AUROC por tile | 0,713 | 0,876 |
| Diferencia PatchCore − YOLO A3 | −0,276 | −0,285 |
| Percentil mediano del mapa en las cajas reales (×1), defectos < 16 px / ≥ 64 px | 61 / 93 | 89 / 99 |
| Puntaje mediano: tiles con defecto contra sanos (×1) | 2,42 < 2,50 | 2,67 > 2,56 |
| Recall por defecto de PatchCore (cualquier IoU) | 0 | 0 |

- **Los agujeros contrastan más que las manchas tenues.** Incluso los de menos de 16 px quedan, en mediana, en el percentil 89 del mapa de su prenda; las manchas de ese tamaño quedaban en el 61. Por eso, en Holes, los tiles con defecto puntúan más que los sanos y PatchCore queda **por encima del azar**: 0,592, con el IC entero sobre 0,5.
- **Sigue lejos de YOLO**, con una brecha del mismo tamaño que en Spots (−0,285). Los agujeros contrastan, pero los tiles sanos tienen cosas que se alejan todavía más del banco. Según el mosaico, son sobre todo estampados (rayas y lunares), la percha y los cierres; costuras y cuellos, pocos.
- **Por defecto sigue sin encontrar ninguno.** El mapa es alto sobre los agujeros, pero no lo bastante como para separarlos en cajas de la estructura de la prenda con un mismo τ para todas las fotos.

Son resultados de valid, con 43 fotos y 77 tiles con defecto: los intervalos son anchos. El número que vale es el de test, cuando se cierre el #7.

## Sugerencias del tutor (exploratorio, sólo valid)

Son las mismas tres variantes y el mismo presupuesto que en Spots ([sección de Spots](../spots/README.md#sugerencias-del-tutor-exploratorio-sólo-valid)), ahora partiendo de la congelada de Holes (×1): **gris**, **HSV** (banco con 2 copias aumentadas por tile) y **banco de 3.000 tiles**. Se usó sólo valid; test sigue sin abrir y la configuración congelada no cambió.

| Variante | AUROC por tile (IC 95 %) | Variante − congelada (IC 95 %) | AUROC dentro de cada foto (IC 95 %) | Disco sintético (AUROC) | Percentil mediano en las cajas: < 16 / 16–32 / 32–64 / ≥ 64 px |
|---|---:|---:|---:|---:|---:|
| **Congelada (×1)** | 0,592 (0,528–0,662) | — | 0,626 (0,557–0,695) | 0,992 | 89 / 96 / 94 / 99 |
| Gris | 0,602 (0,536–0,673) | +0,011 (−0,006 a +0,027) | 0,627 (0,561–0,699) | 0,929 | 92 / 97 / 94 / 98 |
| HSV | 0,584 (0,523–0,653) | −0,008 (−0,020 a +0,004) | 0,621 (0,560–0,689) | 0,991 | 90 / 97 / 95 / 99 |
| Banco de 3.000 tiles | 0,582 (0,518–0,656) | −0,009 (−0,023 a +0,004) | 0,607 (0,541–0,682) | 0,998 | 88 / 95 / 95 / 99 |

El **mAP no se calculó**, porque ninguna variante mejora de forma clara (IC de la diferencia entero sobre 0, criterio fijado antes de correr).

- **Ninguna mueve el AUROC por tile.** Las diferencias son de ±0,01 y todos los IC cruzan el 0. Gris es la única positiva (+0,011), dentro del ruido, y a cambio detecta peor el disco sintético (0,93 contra 0,99).
- **Los agujeros ya quedaban altos en el mapa de su prenda** (percentil 88 a 92 los de menos de 16 px) y siguen igual en las cuatro filas. Lo que impide separarlos es la estructura sana que queda todavía más alta (estampados, la percha, los cierres), y ni el color ni la cantidad de tiles la cambian.

**¿Quedan más cerca los normales? ¿Se siguen distinguiendo los defectos?** La tabla da el puntaje mediano por tile en valid (distancia al banco), como en Spots. Los datos están en [`puntaje_mediano.json`](sugerencias_tutor/puntaje_mediano.json).

| Variante | Tiles sanos | Tiles con defecto | Con defecto − sanos | Disco: con − sin |
|---|---:|---:|---:|---:|
| Congelada (×1) | 2,56 | 2,67 | +0,10 | 1,19 |
| Gris | 2,46 | 2,56 | +0,11 | 0,87 |
| HSV | 2,60 | 2,67 | +0,08 | 1,10 |
| Banco de 3.000 tiles | 2,62 | 2,71 | +0,09 | 1,04 |

- **Pasa lo mismo que en Spots.** En gris, los sanos quedan más cerca del banco (−0,10), pero los agujeros también, y la diferencia no cambia.
- **HSV y el banco de 3.000 alejan un poco a los sanos (+0,04 y +0,05).** Es el mismo efecto del presupuesto: la misma memoria cubre más variedad.

## Archivos

Los mismos que en Spots, sin los de test: configuración (con la parte de YOLO pendiente), resultados y controles de valid, figuras de control (`control_tiles.png`, `control_banco.png`, `control_tiles_con_defecto.png`), `roc_tiles_valid.png`, `ejemplos_valid.png`, `espacio_latente_valid.png` y `mosaico_outliers_valid.png`. Las sugerencias del tutor están en `sugerencias_tutor/`: un JSON por variante, `puntaje_mediano.json` y `entradas_gris_hsv.png`. Se regeneran con `python scripts/e5_sugerencias_tutor.py holes gris` (o `hsv`, `banco3000`) y después `holes medianas`. Los bancos y mapas quedan en `results/cisutac/patchcore/holes/`, sin versionar.
