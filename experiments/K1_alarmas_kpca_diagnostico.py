"""K1 - Alarmas por muestra del KPCA para el brazo de dos etapas del diagnostico.

Adenda del diagnostico (docs/decisiones.md, 2026-12-16, fila 2, apartado I;
configs/baseline.yaml, diagnostico.dos_etapas y diagnostico.formato_salida.alarmas_kpca).
Para cada replica r del diagnostico (1 a 8):

1. Reajusta el KPCA de la replica r de la deteccion confirmatoria (de las 12; sus
   normales salen de configs/referencias/rieth_ids_prerregistro.csv) con
   H1.ajustar_kpca: la configuracion registrada (kpca.*) y el brazo limpio (limite
   del SPE calibrado con las normales reservadas).
2. Comprueba que ese limite coincide con el de results/raw/H1/H1_modelos.csv
   (method = kpca, arm = limpio, misma replica). Si alguno no coincide, no exporta
   ninguna alarma y sale con codigo 2: la discrepancia se declara en el registro
   antes de usar el detector, y despues se vuelve a correr con --declarado.
3. Calcula el SPE de las 12 simulaciones de prueba de su grupo
   (configs/referencias/Grupos_prueba_diagnostico_8x12_12dic.csv; grupo r = replica
   r) en las 21 clases, con sus 960 muestras, y exporta, solo de las muestras 161 a
   960 (diagnostico.particion_rieth.muestras_evaluadas):
     alarma         SPE > limite en esa muestra (calibrado al 1 % por muestra)
     alarma_racha3  alarma en t, t-1 y t-2 (racha causal de 3; en la muestra 161
                    usa la 159 y la 160 como contexto)

No calcula ninguna metrica ni lee las predicciones de los clasificadores: el cruce
va aparte, con la clave (replica, simulationRun, faultNumber, sample), sample
contado desde 1.

Salidas (results/raw/K1 por defecto):
    K1_alarmas_kpca.csv.gz   replica, simulationRun, faultNumber, sample, alarma, alarma_racha3
    K1_limites_kpca.csv      replica, spe_limit, spe_limit_h1, dif_relativa, coincide
    K1_procedencia.json      commit, etiquetas, argumentos y SHA-256 de las entradas

La ejecucion que cuenta va con el repositorio limpio y con HEAD etiquetado (como
H1). --ensayo es solo para las pruebas: exige una carpeta de datos sintetica (con
SINTETICO_NO_CONFIRMATORIO.txt), un CSV de ids, unos grupos y un H1_modelos.csv
propios y una --out explicita, y no mira git.

Uso (PowerShell, desde la raiz del repositorio):
    python experiments/K1_alarmas_kpca_diagnostico.py --root C:\\ruta\\rieth
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tfmfdd import config, data, provenance

RAIZ = Path(__file__).resolve().parents[1]
YAML_PROTOCOLO = RAIZ / "configs" / "baseline.yaml"
SALIDA_DEFECTO = RAIZ / "results" / "raw" / "K1"
MODELOS_H1 = RAIZ / "results" / "raw" / "H1" / "H1_modelos.csv"
SALIDA_ALARMAS = "K1_alarmas_kpca.csv.gz"
SALIDA_LIMITES = "K1_limites_kpca.csv"
SALIDA_PROCEDENCIA = "K1_procedencia.json"
COLUMNAS = ["replica", "simulationRun", "faultNumber", "sample", "alarma", "alarma_racha3"]
RACHA = 3                     # diagnostico.dos_etapas.alarma_variante = racha_causal_3
FALLOS = list(range(21))      # la normal y los 20 fallos de Rieth


class NoSeEjecuta(RuntimeError):
    """Una comprobacion previa impide correr; el mensaje dice cual."""


def _modulo(nombre: str):
    ruta = RAIZ / "experiments" / f"{nombre}.py"
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------ funciones puras

def leer_grupos(ruta: Path) -> dict[int, list[int]]:
    """{r: ids de prueba de la replica r} del CSV de grupos (columnas replica y simulationRun)."""
    tabla = pd.read_csv(ruta, comment="#")
    if list(tabla.columns) != ["replica", "simulationRun"]:
        raise NoSeEjecuta(f"{ruta}: se esperaban las columnas replica y simulationRun, hay {list(tabla.columns)}")
    if tabla["simulationRun"].duplicated().any():
        raise NoSeEjecuta(f"{ruta}: hay ids de prueba en mas de un grupo")
    grupos = {int(r): sorted(int(i) for i in g["simulationRun"]) for r, g in tabla.groupby("replica", sort=True)}
    if sorted(grupos) != list(range(1, len(grupos) + 1)):
        raise NoSeEjecuta(f"{ruta}: las replicas no son 1..R: {sorted(grupos)}")
    if len({len(v) for v in grupos.values()}) != 1:
        raise NoSeEjecuta(f"{ruta}: los grupos no tienen el mismo tamano")
    return grupos


def racha_causal(alarma, k: int = RACHA) -> np.ndarray:
    """True en t si hay alarma en t, t-1, ..., t-k+1 (las k-1 primeras muestras, False)."""
    a = np.asarray(alarma, dtype=bool)
    salida = a.copy()
    for d in range(1, k):
        previa = np.zeros_like(a)
        previa[d:] = a[:-d]
        salida &= previa
    return salida


def limites_h1(ruta: Path) -> dict[int, float]:
    """{replica: limite del SPE del KPCA, brazo limpio} de H1_modelos.csv."""
    tabla = pd.read_csv(ruta)
    sel = tabla[(tabla["method"] == "kpca") & (tabla["arm"] == "limpio")]
    if sel["replica"].duplicated().any():
        raise NoSeEjecuta(f"{ruta}: mas de una fila kpca/limpio por replica")
    return {int(r): float(v) for r, v in zip(sel["replica"], sel["spe_limit"])}


def comparar_limites(propios: dict[int, float], h1: dict[int, float], rtol: float) -> pd.DataFrame:
    """Una fila por replica con el limite reajustado, el de H1 y si coinciden (|dif relativa| <= rtol)."""
    filas = []
    for r in sorted(propios):
        if r not in h1:
            raise NoSeEjecuta(f"H1_modelos.csv no tiene el KPCA (brazo limpio) de la replica {r}")
        dif = (propios[r] - h1[r]) / h1[r]
        filas.append({"replica": r, "spe_limit": propios[r], "spe_limit_h1": h1[r],
                      "dif_relativa": dif, "coincide": bool(abs(dif) <= rtol)})
    return pd.DataFrame(filas)


def alarmas_de_simulacion(spe, limite: float, samples, desde: int, hasta: int) -> pd.DataFrame:
    """Alarma y racha de una simulacion completa, recortadas a las muestras desde..hasta."""
    samples = np.asarray(samples, dtype=np.int64)
    if not np.array_equal(samples, np.arange(1, len(samples) + 1)):
        raise NoSeEjecuta("una simulacion no trae sus muestras 1..N completas y en orden")
    alarma = np.asarray(spe, dtype=float) > float(limite)       # metrics.alarms
    racha = racha_causal(alarma)
    tramo = (samples >= desde) & (samples <= hasta)
    return pd.DataFrame({"sample": samples[tramo], "alarma": alarma[tramo].astype(np.int8),
                         "alarma_racha3": racha[tramo].astype(np.int8)})


def comprobar_modelos_h1(ruta: Path) -> dict:
    """H1_modelos.csv es el de la ejecucion confirmatoria de H1: su .provenance.json lo describe.

    El fichero esta en results/raw (fuera de git, como todo lo pesado), asi que no se puede
    exigir que este confirmado: se exige que su SHA-256 (texto con LF) sea la que guarda su
    procedencia y que esa procedencia no sea de un ensayo.
    """
    try:
        prov = provenance.read_provenance(ruta)
    except (OSError, ValueError) as exc:
        raise NoSeEjecuta(f"no se puede leer la procedencia de {ruta}: {exc}") from None
    if prov.get("csv_sha256") != provenance.file_sha256(ruta, text=True):
        raise NoSeEjecuta(f"{ruta} no es el CSV que describe su .provenance.json (SHA-256 distinta)")
    if (prov.get("extra") or {}).get("ensayo"):
        raise NoSeEjecuta(f"{ruta} es de un ensayo de H1, no de la ejecucion confirmatoria")
    git = prov.get("git") or {}
    return {"csv_sha256": prov["csv_sha256"], "commit_h1": git.get("commit"), "etiquetas_h1": git.get("tags")}


def _sha256(ruta: Path) -> str:
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


# ------------------------------------------------------------ ejecucion

def _argumentos(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="carpeta de los Parquet de Rieth (o TFM_RIETH_DIR)")
    p.add_argument("--out", default=None, help=f"carpeta de salida (por defecto {SALIDA_DEFECTO.as_posix()})")
    p.add_argument("--rtol", type=float, default=1e-6,
                   help="tolerancia relativa con que el limite reajustado debe coincidir con el de H1")
    p.add_argument("--declarado", action="store_true",
                   help="exporta aunque algun limite no coincida (solo despues de declararlo en el registro)")
    p.add_argument("--ensayo", action="store_true", help="solo pruebas, con Parquet sinteticos (ver arriba)")
    p.add_argument("--ids-csv", default=None, help="(solo --ensayo) CSV de ids con el formato del de I0")
    p.add_argument("--grupos", default=None, help="(solo --ensayo) CSV de grupos de prueba")
    p.add_argument("--modelos-h1", default=None, help="(solo --ensayo) H1_modelos.csv")
    p.add_argument("--fallos", type=int, nargs="+", default=None, help="(solo --ensayo) clases que se evaluan")
    return p.parse_args(argv)


def preparar(args, cfg: dict, H1) -> dict:
    """Comprobaciones previas; no abre ningun Parquet."""
    solo_ensayo = [n for n, v in (("--ids-csv", args.ids_csv), ("--grupos", args.grupos),
                                  ("--modelos-h1", args.modelos_h1), ("--fallos", args.fallos)) if v is not None]
    if solo_ensayo and not args.ensayo:
        raise NoSeEjecuta(f"{', '.join(solo_ensayo)} solo valen con --ensayo")
    root = Path(args.root) if args.root else None
    carpeta = data._carpeta_rieth(root)[0]
    sintetico = (carpeta / H1.MARCA_SINTETICO).is_file()
    ruta_grupos = RAIZ / config.require(cfg, "diagnostico.particion_rieth.prueba_independiente")
    if args.ensayo:
        if not sintetico:
            raise NoSeEjecuta(f"--ensayo exige {H1.MARCA_SINTETICO} en {carpeta}")
        if None in (args.ids_csv, args.grupos, args.modelos_h1):
            raise NoSeEjecuta("un ensayo necesita --ids-csv, --grupos y --modelos-h1 propios")
        if args.out is None or Path(args.out).resolve() == SALIDA_DEFECTO.resolve():
            raise NoSeEjecuta(f"un ensayo necesita --out, distinta de {SALIDA_DEFECTO}")
        ids_csv, ruta_grupos, modelos = Path(args.ids_csv), Path(args.grupos), Path(args.modelos_h1)
        fallos = args.fallos or FALLOS
        git = None
    else:
        if sintetico:
            raise NoSeEjecuta(f"{carpeta} es una carpeta sintetica ({H1.MARCA_SINTETICO}): usa --ensayo")
        H1.comprobar_paquete()
        ids_csv, modelos, fallos = H1.IDS_CSV, MODELOS_H1, FALLOS
        # H1_modelos.csv no entra: esta en results/raw, fuera de git; lo garantiza su procedencia
        rutas = [YAML_PROTOCOLO, RAIZ / "docs" / "decisiones.md", ids_csv, ruta_grupos,
                 Path(__file__).resolve(), RAIZ / "experiments" / "H1_deteccion_confirmatoria.py", RAIZ / "tfmfdd"]
        git = H1.comprobar_git(rutas)
        git = {**git, "modelos_h1": comprobar_modelos_h1(modelos)}
    for k, v in (("diagnostico.dos_etapas.detector", "kpca_replica_r"),
                 ("diagnostico.dos_etapas.alarma_principal", "por_muestra"),
                 ("diagnostico.dos_etapas.alarma_variante", "racha_causal_3")):
        if config.require(cfg, k) != v:
            raise NoSeEjecuta(f"{k} = {config.get(cfg, k)!r}: este script solo conoce {v!r}")
    desde, hasta = config.require(cfg, "diagnostico.particion_rieth.muestras_evaluadas")
    grupos = leer_grupos(ruta_grupos)
    R = len(grupos) if args.ensayo else config.require(cfg, "diagnostico.particion_rieth.replicas")
    if len(grupos) != R:
        raise NoSeEjecuta(f"{ruta_grupos} tiene {len(grupos)} grupos y el yaml dice {R} replicas")
    normales = H1.normales_por_replica(H1.leer_ids(ids_csv), None if args.ensayo else cfg)
    if R > len(normales):
        raise NoSeEjecuta(f"hay {R} replicas de diagnostico y solo {len(normales)} de deteccion")
    salida = Path(args.out) if args.out else SALIDA_DEFECTO
    if not args.ensayo and any((salida / n).exists() for n in (SALIDA_ALARMAS, SALIDA_LIMITES)):
        raise NoSeEjecuta(f"{salida} ya tiene salidas de K1: no se sobrescriben")
    return {"root": root, "grupos": grupos, "ruta_grupos": ruta_grupos, "normales": normales,
            "ids_csv": ids_csv, "modelos": modelos, "fallos": fallos, "desde": int(desde),
            "hasta": int(hasta), "salida": salida, "git": git, "R": R}


def ejecutar(argv=None) -> int:
    args = _argumentos(argv)
    cfg = config.load_yaml(YAML_PROTOCOLO)
    H1 = _modulo("H1_deteccion_confirmatoria")
    try:
        try:
            p = preparar(args, cfg, H1)
        except H1.NoSeEjecuta as exc:              # las comprobaciones de H1 (git, paquete)
            raise NoSeEjecuta(str(exc)) from None
        h1 = limites_h1(p["modelos"])
        # 1 y 2: reajuste de los KPCA y comprobacion de los limites, antes de abrir ninguna prueba
        kpcas = {}
        for r in range(1, p["R"] + 1):
            ids = p["normales"][r]
            normales = data.load_rieth(0, "train", runs=ids["ajuste"] + ids["cal"], root=p["root"])
            kpcas[r] = H1.ajustar_kpca(cfg, normales, ids, [], args.ensayo)
            print(f"replica {r}: KPCA reajustado, limite {kpcas[r]['limites'][H1.BRAZO_LIMPIO]:.10g}", flush=True)
        comparacion = comparar_limites({r: k["limites"][H1.BRAZO_LIMPIO] for r, k in kpcas.items()}, h1, args.rtol)
        p["salida"].mkdir(parents=True, exist_ok=True)
        comparacion.to_csv(p["salida"] / SALIDA_LIMITES, index=False)
        if not comparacion["coincide"].all() and not args.declarado:
            malas = comparacion.loc[~comparacion["coincide"], "replica"].tolist()
            raise NoSeEjecuta(f"el limite reajustado no coincide con H1_modelos.csv en las replicas {malas} "
                              f"(ver {SALIDA_LIMITES}): se declara en el registro antes de usarlo y se vuelve "
                              "a correr con --declarado")
    except NoSeEjecuta as exc:
        print(f"K1 no se ejecuta: {exc}", file=sys.stderr)
        return 2

    # 3: alarmas por muestra en la prueba independiente de cada replica
    partes = []
    for r, kp in kpcas.items():
        limite = kp["limites"][H1.BRAZO_LIMPIO]
        grupo = p["grupos"][r]
        for fallo in p["fallos"]:
            d = data.load_rieth(fallo, "test", runs=grupo, root=p["root"])
            for sim, g in d.groupby("simulationRun", sort=True):
                g = g.sort_values("sample")
                spe = kp["principal"].score(data.values(g))[1]
                a = alarmas_de_simulacion(spe, limite, g["sample"].to_numpy(), p["desde"], p["hasta"])
                a.insert(0, "faultNumber", int(fallo))
                a.insert(0, "simulationRun", int(sim))
                a.insert(0, "replica", int(r))
                partes.append(a)
        print(f"replica {r}: alarmas de {len(grupo)} simulaciones x {len(p['fallos'])} clases", flush=True)
    alarmas = pd.concat(partes, ignore_index=True)[COLUMNAS]
    alarmas.to_csv(p["salida"] / SALIDA_ALARMAS, index=False, compression="gzip")
    procedencia = {
        "script": "experiments/K1_alarmas_kpca_diagnostico.py", "ensayo": bool(args.ensayo),
        "declarado": bool(args.declarado), "rtol": args.rtol, "git": p["git"],
        "entradas": {str(k): _sha256(v) for k, v in (("yaml", YAML_PROTOCOLO), ("ids", p["ids_csv"]),
                                                     ("grupos", p["ruta_grupos"]), ("modelos_h1", p["modelos"]))},
        "filas": int(len(alarmas)), "muestras": [p["desde"], p["hasta"]],
    }
    (p["salida"] / SALIDA_PROCEDENCIA).write_text(json.dumps(procedencia, indent=2, default=str), encoding="utf-8")
    print(f"K1: {len(alarmas)} filas en {p['salida'] / SALIDA_ALARMAS}")
    return 0


def main(argv=None) -> None:
    sys.exit(ejecutar(argv))


if __name__ == "__main__":
    main()
