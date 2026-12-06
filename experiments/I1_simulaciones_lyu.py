"""I1. Las simulaciones de Rieth que usa Lyu et al. (2026), reconstruidas sin leer datos.

Para que sirve
--------------
El Conv-AE del OE3 (autoencoder.arquitectura = conv_lyu) usa los hiperparametros
que Lyu et al. (2026) eligieron maximizando la F1 sobre la mitad de su prueba
binaria (cuadernos 15 y 16), que son simulaciones de los ficheros de prueba de
Rieth. Esta tabla dice cuales son, para declarar el solapamiento con la prueba
confirmatoria y para el analisis de sensibilidad de H2 (sin esas simulaciones).
No lee ningun Parquet: reproduce el azar de sus cuadernos.

Procedimiento (repositorio KitchinHUB/tep-manuscript, commit 3294bc4)
----------------------------------------------------------------------
- Cuaderno 01, celdas 1, 13, 14, 15 y 19: np.random.seed(42) y, en este orden,
  np.random.shuffle sobre simulationRun.unique() (las 500, en orden creciente):
  normales de entrenamiento (100 de entrenamiento y 50 de validacion); los 17
  fallos de entrenamiento (100 y 50 cada uno); normales de prueba (200 para la
  multiclase; las 120 primeras, para la binaria); los 17 fallos de prueba de la
  multiclase (200 cada uno); los 17 de la binaria (50 cada uno). Sin los
  fallos 3, 9 y 15.
- Cuadernos 15 y 16, celda 3: sample_by_runs(prueba binaria, 0.5, 42, 5): por
  clase, DataFrame.sample(n=int(n * 0.5), random_state=42) sobre sus corridas
  ordenadas; 485 de 970.
- Supuesto que no se puede comprobar sin los datos: simulationRun.unique()
  devuelve 1..500 en orden creciente en cada fichero RData de Rieth (que
  vienen ordenados por faultNumber, simulationRun y sample; la celda 8 del
  cuaderno 01 imprime r1 como primera corrida de los cuatro). Si no fuera
  asi, la tabla seria otra.
- Los conteos (1800, 900, 3600, 970 y 485) salen del propio troceado y no
  comprueban los ids. Las 190 gemelas de la prueba binaria coinciden con la
  reconstruccion de Cesar (04/12), que tambien parte de la semilla: confirma
  el calculo, no el supuesto.

Uso
---
    python experiments/I1_simulaciones_lyu.py              # escribe la tabla
    python experiments/I1_simulaciones_lyu.py --comprobar  # la compara con la del repositorio
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "configs" / "referencias" / "lyu_simulaciones_3294bc4.csv"
FALLOS_LYU = tuple(f for f in range(1, 21) if f not in (3, 9, 15))
USO_AJUSTE = "lyu_ajuste_autoencoders"
COLUMNAS = ["split", "faultNumber", "simulationRun", "uso"]


def reconstruir() -> pd.DataFrame:
    runs = np.arange(1, 501, dtype=float)
    estado = np.random.get_state()
    try:
        np.random.seed(42)
        normal_tr = runs.copy()
        np.random.shuffle(normal_tr)
        filas = [("train", 0, int(r), "lyu_entrenamiento") for r in normal_tr[:100]]
        filas += [("train", 0, int(r), "lyu_validacion") for r in normal_tr[100:150]]
        for f in FALLOS_LYU:
            x = runs.copy()
            np.random.shuffle(x)
            filas += [("train", f, int(r), "lyu_entrenamiento") for r in x[:100]]
            filas += [("train", f, int(r), "lyu_validacion") for r in x[100:150]]
        normal_te = runs.copy()
        np.random.shuffle(normal_te)
        filas += [("test", 0, int(r), "lyu_prueba_multiclase") for r in normal_te[:200]]
        for f in FALLOS_LYU:
            x = runs.copy()
            np.random.shuffle(x)
            filas += [("test", f, int(r), "lyu_prueba_multiclase") for r in x[:200]]
        binaria = [(0, int(r)) for r in normal_te[:120]]
        for f in FALLOS_LYU:
            x = runs.copy()
            np.random.shuffle(x)
            binaria += [(f, int(r)) for r in x[:50]]
    finally:
        np.random.set_state(estado)
    filas += [("test", f, r, "lyu_prueba_binaria") for f, r in binaria]
    corridas = (pd.DataFrame(binaria, columns=["faultNumber", "simulationRun"])
                .sort_values(["faultNumber", "simulationRun"]).reset_index(drop=True))
    ajuste = pd.concat([g.sample(n=min(len(g), max(5, int(len(g) * 0.5))), random_state=42)
                        for _, g in corridas.groupby("faultNumber", sort=True)])
    filas += [("test", int(f), int(r), USO_AJUSTE) for f, r in ajuste.itertuples(index=False)]
    tabla = pd.DataFrame(filas, columns=COLUMNAS)
    return tabla.sort_values(COLUMNAS).reset_index(drop=True)


def comprobar_conteos(t: pd.DataFrame) -> list[str]:
    """Los conteos que imprimen sus cuadernos y las gemelas de la reconstruccion de Cesar."""
    esperado = {("train", "lyu_entrenamiento"): 1800, ("train", "lyu_validacion"): 900,
                ("test", "lyu_prueba_multiclase"): 3600, ("test", "lyu_prueba_binaria"): 970,
                ("test", USO_AJUSTE): 485}
    problemas = [f"{k}: {n} filas, se esperaban {v}" for k, v in esperado.items()
                 if (n := int(((t["split"] == k[0]) & (t["uso"] == k[1])).sum())) != v]
    b = t[t["uso"] == "lyu_prueba_binaria"]
    normales = set(b.loc[b["faultNumber"] == 0, "simulationRun"])
    gemelas = int(((b["faultNumber"] > 0) & b["simulationRun"].isin(normales)).sum())
    if gemelas != 190:
        problemas.append(f"{gemelas} gemelas en la prueba binaria, se esperaban 190")
    return problemas


def pares_ajuste(ruta: Path = SALIDA) -> set[tuple[int, int]]:
    """(faultNumber, simulationRun) de los ficheros de prueba con que Lyu eligio los hiperparametros."""
    t = pd.read_csv(ruta)
    a = t[(t["split"] == "test") & (t["uso"] == USO_AJUSTE)]
    return set(zip(a["faultNumber"].astype(int), a["simulationRun"].astype(int)))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comprobar", action="store_true", help="compara con la tabla del repositorio")
    args = p.parse_args(argv)
    t = reconstruir()
    problemas = comprobar_conteos(t)
    if problemas:
        print("I1: la reconstruccion no cuadra con los cuadernos:\n  - " + "\n  - ".join(problemas), file=sys.stderr)
        return 2
    if args.comprobar:
        guardada = pd.read_csv(SALIDA)
        if not guardada.equals(t):
            print(f"I1: {SALIDA} no coincide con la reconstruccion.", file=sys.stderr)
            return 2
        print(f"I1: {SALIDA.name} coincide con la reconstruccion ({len(t)} filas).")
        return 0
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(SALIDA, index=False, lineterminator="\n")
    print(f"I1: {len(t)} filas en {SALIDA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
