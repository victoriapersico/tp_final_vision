# Minería de falsas alarmas por foto — Holes (02f)

Resultados enviados por Vicky de `notebooks/02f_mineria_falsas_alarmas_holes.ipynb`. Experimento exploratorio en CISUTAC Holes, semilla 0 y sólo en **valid**; no se evaluó test. Se comparó A3 (YOLO26n, tiles de 640 px y 20 % de solapamiento) con una variante que mantiene el número de negativos, pero elige 50 % según falsas alarmas de A3 sobre fotos completas de train y sortea el resto.

Antes de entrenar, se revisaron visualmente las cajas candidatas. Los siguientes 67 ID se marcaron como posibles agujeros sin anotar o casos dudosos y se excluyeron del conjunto de negativos de esta variante:

```text
7, 12, 22, 32, 41, 43, 47, 49, 50, 51, 54, 59, 60, 62, 63, 67, 68, 86, 97, 99, 103, 115, 127, 135, 147, 149, 164, 172, 173, 174, 180, 184, 190, 191, 195, 196, 197, 198, 199, 202, 211, 242, 258, 271, 273, 279, 280, 284, 286, 288, 291, 293, 307, 312, 317, 326, 330, 336, 338, 341, 359, 364, 368, 387, 395, 398, 400
```

| Métrica en valid | A3 | 50 % falsas alarmas por foto |
|---|---:|---:|
| mAP@0.5 | 0,226 | 0,186 |
| AP_small | 0,065 | 0,050 |
| Precisión | 0,465 | 0,467 |
| Recall | 0,282 | 0,197 |

La variante **no mejoró**: redujo mAP@0.5 en 0,040 y recall en 0,085, con precisión casi igual. En `delta_map_valid.csv`, `delta_*` mide la mejora hipotética de mAP al corregir cada clase de error por separado; no es un recuento de errores. El margen atribuible a corregir alucinaciones disminuyó (0,158 → 0,109), mientras que el de localización aumentó (0,095 → 0,179).

Estos archivos registran una sola semilla y los dos CSV compartidos por la persona que corrió Kaggle. Los ID por sí solos no permiten reconstruir los recortes: para auditar la revisión visual se necesitan también `candidatos_train.csv`, las hojas `contacto_*.png` o el notebook ejecutado, que no se recibieron con estos resultados. No se incluyen pesos ni ZIP de la corrida.
