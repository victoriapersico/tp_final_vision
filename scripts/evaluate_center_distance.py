"""AP por distancia entre centros en las corridas de tres semillas del notebook 02c (YOLO26n, A0, A1 y A3).

No reentrena ni vuelve a inferir: lee los predicciones.json guardados. Las corridas salen de
reports/cisutac/semillas/<dataset>_por_semilla.csv y sus carpetas, de --evaluaciones (por defecto
results/cisutac/bloque_a/evaluaciones/, donde quedan al descomprimir results_semillas_<dataset>.zip).

Para cada dataset, split (valid y test), variante y semilla, con las funciones de src/detection_eval.py:
- AP por distancia entre centros con k = 0,25, 0,5 y 1 (acierto si el centro predicho está a ≤ k·l del centro
  del defecto, l = sqrt(ancho·alto) de la caja real). El criterio principal es k = 0,5, fijado antes de mirar
  resultados;
- AP con el criterio secundario "centro + tamaño" (k = 0,5 y lado de la predicción entre 0,5 y 2 veces el del
  defecto), fijado antes de mirar test;
- mAP@0.5 por IoU recalculado con el mismo código. Tiene que coincidir con el de <dataset>_por_semilla.csv
  (calculado con pycocotools); si no coincide, el script se detiene;
- media y desvío (n − 1) entre las tres semillas;
- diferencias pareadas A3 − A0 y A3 − A1 de cada semilla, con IC del 95 % por bootstrap agrupado por foto
  (`paired_bootstrap_ap`: mismo procedimiento que verificador.paired_bootstrap_map, 1000 remuestreos,
  semilla 0), y su media y desvío entre semillas.

Escribe <dataset>_distancia_centro.csv en --salida (por defecto reports/cisutac/semillas/), en formato largo:
una fila por split, variante (o comparación), semilla (o media/desvío) y criterio.

Ejemplo:
  python scripts/evaluate_center_distance.py
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cisutac_baseline import RESULTS, load_ground_truth
from detection_eval import average_precision, match_by_criterion, paired_bootstrap_ap

# (nombre, criterio de match_by_criterion, umbral). k = 0,5 sólo por distancia es el principal.
CRITERIA = (("centro k=0.25", "centro", 0.25), ("centro k=0.5", "centro", 0.5), ("centro k=1", "centro", 1.0),
            ("centro+tamaño k=0.5", "centro_tamano", 0.5), ("IoU 0.5", "iou", 0.5))
COMPARISONS = (("A3", "A0"), ("A3", "A1"))
SPLITS = ("valid", "test")
N_BOOTSTRAP = 1000
TOLERANCE = 1e-9


def load(folder, dataset, split):
    """Cajas reales (recortadas como en la evaluación) y predicciones de una corrida; controla los conteos."""
    metrics = json.loads((folder / "metricas.json").read_text())
    if (metrics["dataset"], metrics["split"]) != (dataset, split):
        sys.exit(f"{folder.name}: metricas.json dice {metrics['dataset']}/{metrics['split']}")
    gt = load_ground_truth(dataset, split)
    gt["images"] = gt["images"][:metrics["imagenes"]]
    kept = {im["id"] for im in gt["images"]}
    gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in kept]
    if len(gt["annotations"]) != metrics["cajas_reales"]:
        sys.exit(f"{folder.name}: {len(gt['annotations'])} cajas reales, metricas.json dice {metrics['cajas_reales']}")
    return gt, json.loads((folder / "predicciones.json").read_text()), metrics


def evaluate_dataset(dataset, evaluations, seeds_dir):
    with (seeds_dir / f"{dataset}_por_semilla.csv").open() as handle:
        runs = list(csv.DictReader(handle))
    if len(runs) != 18:
        sys.exit(f"{dataset}_por_semilla.csv tiene {len(runs)} corridas, se esperaban 18")
    rows, matched, gts = [], {}, {}
    for run in runs:
        split, variant, seed = run["split"], run["variante"], int(run["semilla"])
        folder = evaluations / run["corrida"]
        if not (folder / "predicciones.json").exists():
            sys.exit(f"Falta {folder / 'predicciones.json'}")
        gt, predictions, metrics = load(folder, dataset, split)
        gts.setdefault(split, gt)
        if gt != gts[split]:
            sys.exit(f"{run['corrida']}: cajas reales distintas de las de otras corridas de {split}")
        for name, criterion, threshold in CRITERIA:
            m = match_by_criterion(gt, predictions, criterion, threshold)
            matched[split, variant, seed, name] = m
            row = {"split": split, "variante": variant, "semilla": seed, "criterio": name,
                   "valor": average_precision(m)}
            if name == "IoU 0.5":
                stored = float(run["mAP@0.5"])
                if abs(row["valor"] - stored) > TOLERANCE or abs(stored - metrics["mAP@0.5"]) > TOLERANCE:
                    sys.exit(f"{run['corrida']}: mAP@0.5 recalculado {row['valor']} y en por_semilla.csv {stored}")
                row["mAP@0.5_por_semilla_csv"] = stored
            rows.append(row)
        print(f"  {run['corrida']}: {len(predictions)} predicciones, mAP@0.5 coincide")
    seeds = sorted({int(r["semilla"]) for r in runs})

    # Diferencias pareadas por semilla, con bootstrap por foto.
    for split in SPLITS:
        for better, base in COMPARISONS:
            for seed in seeds:
                for name, _, _ in CRITERIA:
                    result = paired_bootstrap_ap(matched[split, base, seed, name], matched[split, better, seed, name],
                                                 n=N_BOOTSTRAP, seed=0)
                    rows.append({"split": split, "variante": f"{better} − {base}", "semilla": seed, "criterio": name,
                                 "valor": result["diferencia"], "ic95_inf": result["ic95"][0],
                                 "ic95_sup": result["ic95"][1], "fraccion_mayor_a_0": result["fraccion_mayor_a_0"]})

    # Media y desvío entre semillas, de cada variante y de cada diferencia.
    groups = defaultdict(list)
    for r in rows:
        groups[r["split"], r["variante"], r["criterio"]].append(r["valor"])
    for (split, variant, name), values in groups.items():
        rows.append({"split": split, "variante": variant, "semilla": "media", "criterio": name, "valor": mean(values)})
        rows.append({"split": split, "variante": variant, "semilla": "desvío", "criterio": name, "valor": stdev(values)})
    return rows


def write_csv(path, rows):
    fields = ["split", "variante", "semilla", "criterio", "valor", "ic95_inf", "ic95_sup", "fraccion_mayor_a_0",
              "mAP@0.5_por_semilla_csv"]
    order = {"A0": 0, "A1": 1, "A3": 2, "A3 − A0": 3, "A3 − A1": 4}
    seed_order = {"media": 10, "desvío": 11}
    rows = sorted(rows, key=lambda r: (SPLITS.index(r["split"]), order[r["variante"]],
                                       seed_order.get(r["semilla"], r["semilla"]),
                                       [c for c, _, _ in CRITERIA].index(r["criterio"])))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def print_summary(dataset, rows):
    value = {(r["split"], r["variante"], r["semilla"], r["criterio"]): r for r in rows}
    names = [c for c, _, _ in CRITERIA]
    for split in SPLITS:
        print(f"\n{dataset} · {split} · media ± desvío entre semillas")
        print(f"  {'':<10}" + "".join(f"{n:>22}" for n in names))
        for variant in ("A0", "A1", "A3", "A3 − A0", "A3 − A1"):
            cells = [f"{value[split, variant, 'media', n]['valor']:.3f} ± {value[split, variant, 'desvío', n]['valor']:.3f}"
                     for n in names]
            print(f"  {variant:<10}" + "".join(f"{c:>22}" for c in cells))
        print(f"  IC 95 % por semilla, centro k=0.5:")
        for better, base in COMPARISONS:
            cells = [f"s{s}: {value[split, f'{better} − {base}', s, 'centro k=0.5']['valor']:+.3f} "
                     f"[{value[split, f'{better} − {base}', s, 'centro k=0.5']['ic95_inf']:+.3f}, "
                     f"{value[split, f'{better} − {base}', s, 'centro k=0.5']['ic95_sup']:+.3f}]" for s in (0, 1, 2)]
            print(f"    {better} − {base}: " + "   ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evaluaciones", type=Path, default=RESULTS / "evaluaciones")
    parser.add_argument("--semillas", type=Path, default=ROOT / "reports" / "cisutac" / "semillas",
                        help="carpeta con <dataset>_por_semilla.csv")
    parser.add_argument("--salida", type=Path, default=ROOT / "reports" / "cisutac" / "semillas")
    parser.add_argument("--datasets", nargs="+", default=["holes", "spots"])
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        print(f"== {dataset}")
        rows = evaluate_dataset(dataset, args.evaluaciones, args.semillas)
        write_csv(args.salida / f"{dataset}_distancia_centro.csv", rows)
        print_summary(dataset, rows)
        print(f"\nEscrito {args.salida / f'{dataset}_distancia_centro.csv'}")


if __name__ == "__main__":
    main()
