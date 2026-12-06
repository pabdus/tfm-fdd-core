"""H1 - Ejecucion confirmatoria de deteccion en Rieth: las replicas, sus detectores y sus metricas.

Por que existe. La hipotesis (doce comparaciones con sus controles), el factor
1 de las ablaciones y el criterio de mejor compromiso de deteccion se
calculan con las MISMAS ejecuciones: las replicas de ajuste de
particion.rieth.reparto, cada una evaluada sobre su grupo de simulaciones de
prueba (hipotesis.unidad_replica, ablaciones.unidad_replica). Este script
hace esas ejecuciones y guarda, simulacion a simulacion, lo que mide
`metrics.evaluate_run` para cada detector y cada brazo. No contrasta nada:
los contrastes los hace experiments/H2_veredicto_deteccion.py a partir del
CSV que deja este. Separarlos permite repetir el analisis sin volver a leer
ninguna simulacion confirmatoria.

Que hace, todo desde configs/baseline.yaml y sin ningun valor tecleado:

1. n, de datos.regla_n: sigma_ref es el maximo de sigma_upper en las doce
   celdas de los dos CSV del P1 (P1_piloto_varianza.csv, del autoencoder, y
   P1_piloto_varianza_kpca.csv), y n el primer peldano que la cumple, con el
   tope de los ids libres. La regla la aplica este script; --n es la cifra de
   la fila del registro, y si no coinciden no se ejecuta. Sin los dos CSV del
   P1 (o si alguno es provisional) no se ejecuta.
2. Ids (configs/referencias/rieth_ids_prerregistro.csv, de I0_ids_rieth.py,
   que se recalcula y tiene que coincidir): las normales de cada replica, con
   su rol (entrenar_ae, parar_ae, calibrar), y los n ids de prueba de orden
   1..n (los mas altos de los libres). Los grupos de prueba:
   ablation.subsample_runs(ids en orden creciente, n // R, R,
   protocolo.semilla, disjoint=True); la replica r va con la fila r, y los
   n mod R que sobran no entran.
3. En cada replica, con sus normales y ninguna otra:
   - PCA y DPCA (hipotesis.baselines y baselines_secundarios.baselines), como
     el P1: PCAMonitor con limites_protocolo.*, el escalado de
     orden_escalado_dpca y el nivel de nivel_por_estadistico; ajuste con las
     14 de ajuste (entrenar + parar) y limite con las 20 de calibracion.
   - El KPCA del bloque kpca (KPCAMonitor.from_config) y su brazo de
     sensibilidad (kpca.ancho_sensibilidad), con las mismas normales.
   - El autoencoder del OE3 (autoencoder.arquitectura: el convolucional de Lyu
     et al., 2026, o el denso del C00; P1.hp_autoencoder): entrena con las 10,
     para con las 4 y su umbral sale de las 20. Sus brazos del factor 1
     (ablaciones.brazos_factor1_ae), sobre el mismo modelo: en_muestra (familia
     propia), reservada_14 (exploratorio) y lyu_p98_65 (el umbral de Lyu,
     descriptivo), evaluados en los 20 fallos como los demas.
   - Los brazos del factor 1 (ablaciones.brazos_factor1 y
     brazos_factor1_kpca): el limpio es el de arriba; el sucio principal, el
     mismo estimador calibrado con las normales del ajuste
     (calibration="in_sample"); los secundarios, t2_f, t2_beta y spe_jackson
     (limites parametricos de Yin et al., 2012) y reservada_14 (cuantil
     empirico con las 14 de menor id de las 20 de calibracion). Un brazo solo
     cambia el limite: el estadistico es el mismo y se comprueba (mismas
     cargas y componentes en PCA y DPCA; en el KPCA, el limite se calcula
     sobre el mismo modelo con la misma funcion que usa KPCAMonitor.fit). Los
     brazos del autoencoder esperan las claves del OE3.
4. Evalua cada detector y brazo en test_fault00 (ventana
   deteccion.ventana_far_normal) y en los 20 ficheros de fallo, en las
   simulaciones del grupo de la replica, con evaluate_run (protocolo.k_alarmas,
   min_fdr, retardo_convencion). Anade far_gemela (la FAR de la misma
   simulacion en test_fault00, mismo detector y brazo) y exceso_far_gemela
   (fdr - far_gemela), copied_after_onset de data.effective_onset
   (datos.tramo_copiado: no se descarta ninguna fila; solo se guarda) y la
   PR-AUC de deteccion.pr_auc_conjunto (por_simulacion_con_gemela: la ventana
   del fichero con fallo frente a la misma de su gemela, prevalencia del 50 %;
   por brazo, porque la regla T2 o SPE depende de los limites) y la FDR a FAR
   igualada (descriptiva, fila del 2026-10-15): por replica, detector y brazo,
   el umbral es el cuantil protocolo.alpha (0,99; FAR nominal 1 - alpha) del
   estadistico en la ventana de las simulaciones de test_fault00 de su grupo,
   con limites_protocolo.quantile_method, y fdr_far_igualada es la fraccion de
   muestras de la ventana por encima de el (sin regla de rachas).
   Asi H2 no tiene que volver a leer ninguna simulacion confirmatoria.
5. Lo que falla no aborta la ejecucion si el registro lo trata como dato: si
   en una simulacion no se puede medir el tramo copiado (faltan muestras), sale
   NaN y copiado_error dice por que (si no es gemela de su normal, se detiene);
   si el KPCA, su brazo de sensibilidad o el
   autoencoder fallan al ajustarse en una replica, ese candidato sale de la
   replica y se reporta como desviacion (compromiso.deteccion), en
   H1_modelos.csv (columna fallo) y en la procedencia. PCA y DPCA no: sin
   baselines no hay replica, y la ejecucion se detiene.
6. El KPCA esta en la hipotesis y en el factor 1 si esta en hipotesis.metodos
   (adenda del 2026-11-19); si una adenda lo saca, sigue como candidato del
   compromiso, solo con su brazo limpio (papel = candidato).

Salidas, en --out (por defecto results/raw/H1, que git no versiona: el CSV
por simulacion pesa del orden de 100 MB con n = 400):
  H1_deteccion_runs.csv   una fila por (replica, detector, brazo, fallo,
                          simulacion), con las columnas de evaluate_run
  H1_tramo_copiado.csv    copied_after_onset por (fallo, simulacion)
  H1_modelos.csv          por replica, detector y brazo: limites, componentes,
                          ancho del KPCA, epocas del autoencoder
cada uno con su .provenance.json. Lo que se versiona son las tablas de H2.
Mientras corre, cada replica terminada queda en --out/parciales; con
--reanudar, una ejecucion cortada sigue desde la primera replica que falte
(si la configuracion, el codigo y el commit son los mismos; si no, se niega).

Negativas (codigo 2, sin abrir ningun Parquet):
  - claves del yaml que necesita en null o fuera de lo que entiende;
  - la configuracion no es configs/baseline.yaml del repositorio (por --config
    o por la variable TFMFDD_CONFIG);
  - tfmfdd no se importa del repositorio (hace falta pip install -e .);
  - el CSV de ids no coincide con lo que calcula I0_ids_rieth.py;
  - el yaml, docs/decisiones.md, el CSV de ids, los CSV del P1 (el del KPCA
    si esta en hipotesis.metodos) y el de C1 (en results/summary, con su
    .provenance.json), la tabla de Lyu (configs/referencias/
    lyu_simulaciones_3294bc4.csv, de I1), tfmfdd y los scripts H1, H2, P1, I0
    e I1 no estan confirmados en git tal cual (provenance.committed_status, el
    de V1), o HEAD no tiene etiqueta. Como los CSV del P1 y la fila de n se
    confirman despues de la etiqueta del prerregistro, la secuencia es:
    etiqueta del prerregistro, P1, commit del P1 y de la fila de n, otra
    etiqueta, H1;
  - falta un CSV del P1, es provisional o --n no es la n de la regla;
  - el P1 del autoencoder (su hp_ae) o el C1 (su ae_arquitectura) no se
    hicieron con el autoencoder del yaml (autoencoder.*): cambiar
    autoencoder.arquitectura obliga a repetir el P1 del autoencoder, el D1 y
    el C1;
  - los bytes de algun Parquet no son los del manifiesto SHA256SUMS.txt, o el
    manifiesto no es el que uso el P1 (su SHA-256 en la procedencia del P1);
  - ya hay un H1_deteccion_runs.csv en --out (la primera ejecucion
    confirmatoria es una sola: si hay que repetirla, se mueve la anterior y
    se dice por que en el registro).

Modo --ensayo (solo pruebas). Exige en --root el fichero
SINTETICO_NO_CONFIRMATORIO.txt y que no este SHA256SUMS.txt (el manifiesto de
los Parquet reales), un --ids-csv propio (no el del prerregistro) y un --out
explicito (ni results/raw/H1 ni results/summary); acepta --n sin el P1,
--fallos y --epocas-max, y no mira git ni el manifiesto.

Uso (PowerShell, desde la raiz del repositorio):
    python experiments/H1_deteccion_confirmatoria.py --solo-n          # la n para la fila del registro
    python experiments/H1_deteccion_confirmatoria.py --n 400 --root C:\\ruta\\rieth
    python experiments/H1_deteccion_confirmatoria.py --n 400 --root C:\\ruta\\rieth --reanudar
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import tfmfdd
from tfmfdd import ablation, config, data, limits, metrics, provenance
from tfmfdd.kpca import KPCAMonitor
from tfmfdd.pca import PCAMonitor
from tfmfdd.preprocessing import Scaler

RAIZ = Path(__file__).resolve().parents[1]
SALIDA_DEFECTO = RAIZ / "results" / "raw" / "H1"
P1_DEFECTO = RAIZ / "results" / "summary"
YAML_PROTOCOLO = RAIZ / "configs" / "baseline.yaml"
SALIDA_RUNS = "H1_deteccion_runs.csv"
SALIDA_COPIADO = "H1_tramo_copiado.csv"
SALIDA_MODELOS = "H1_modelos.csv"
PARCIALES = "parciales"
MARCA_SINTETICO = "SINTETICO_NO_CONFIRMATORIO.txt"
P1_AE = "P1_piloto_varianza.csv"
P1_KPCA = "P1_piloto_varianza_kpca.csv"
IDS_CSV = RAIZ / "configs" / "referencias" / "rieth_ids_prerregistro.csv"

#: rol del CSV de ids -> bloque del reparto del P1 (repartir_normales)
ROLES = {"entrenar_ae": "tr", "parar_ae": "es", "calibrar": "cal"}

BRAZO_LIMPIO = "limpio"
BRAZO_EN_MUESTRA = "en_muestra"
#: los nombres del yaml (ablaciones.brazos_factor1) que este script sabe ejecutar
LIMPIO_YAML = "limites_protocolo"
SUCIO_YAML = "en_muestra_mismo_estimador"
#: secundario -> estadisticos a los que se aplica (los parametricos son de un estadistico)
SECUNDARIOS = {"t2_f": ("t2",), "t2_beta": ("t2",), "spe_jackson": ("spe",),
               "reservada_14": ("t2", "spe", "t2_o_spe")}
#: brazos exploratorios de la regla T2 o SPE (fuera de Holm; ablaciones.brazos_factor1.estadisticos)
BRAZOS_T2_O_SPE = (BRAZO_EN_MUESTRA, "reservada_14")

METODO_AE = "ae"
METODO_KPCA = "kpca"
METODO_KPCA_SENS = "kpca_sensibilidad"

#: papel de cada detector en el analisis (columna `papel`)
PAPEL_HIPOTESIS = "hipotesis"          # hipotesis.baselines y hipotesis.metodos
PAPEL_SECUNDARIO = "secundario"        # hipotesis.baselines_secundarios
PAPEL_SENSIBILIDAD = "sensibilidad"    # kpca.ancho_sensibilidad, descriptivo
PAPEL_CANDIDATO = "candidato"          # el KPCA si no esta en hipotesis.metodos: solo compromiso.deteccion
C1_CSV = RAIZ / "results" / "summary" / "C1_coste_detectores.csv"
BRAZOS_AE_CONOCIDOS = ("reservada_14", "lyu_p98_65")
RUTA_LYU = RAIZ / "configs" / "referencias" / "lyu_simulaciones_3294bc4.csv"


class NoSeEjecuta(RuntimeError):
    """Una condicion previa no se cumple: se explica y se sale con codigo 2."""


def _cargar(nombre: str):
    """Un script de experiments como modulo (P1 e I0): se reutilizan, no se copian."""
    ruta = Path(__file__).resolve().parent / f"{nombre}.py"
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


# ------------------------------------------------------------------ n e ids

def n_por_regla(cfg: dict, celdas: pd.DataFrame, n_libres: int) -> dict:
    """n de datos.regla_n con las celdas del P1 (las del autoencoder y las del KPCA juntas).

    sigma_ref = max_sigma_upper_95: el maximo de sigma_upper en las celdas
    (metodo, baseline, fallo) de hipotesis.metodos x hipotesis.baselines x
    fallos_dificiles; tienen que estar todas, una vez cada una, con un
    sigma_upper finito, y ninguna provisional. n es el primer peldano cuyo
    umbral cumple sigma_ref (el ultimo no tiene umbral), y nunca pasa de los
    ids libres (tope: ids_libres).
    """
    regla = config.require(cfg, "datos.regla_n")
    if regla.get("sigma_ref") != "max_sigma_upper_95":
        raise NoSeEjecuta(f"datos.regla_n.sigma_ref = {regla.get('sigma_ref')!r}: solo se conoce max_sigma_upper_95")
    if regla.get("tope") != "ids_libres":
        raise NoSeEjecuta(f"datos.regla_n.tope = {regla.get('tope')!r}: solo se conoce ids_libres")
    metodos = list(config.require(cfg, "hipotesis.metodos"))
    baselines = [b["nombre"] for b in config.require(cfg, "hipotesis.baselines")]
    fallos = list(config.require(cfg, "fallos_dificiles"))
    for col in ("method", "baseline", "faultNumber", "sigma_upper"):
        if col not in celdas:
            raise NoSeEjecuta(f"las celdas del P1 no traen la columna {col!r}")
    if "provisional" in celdas and celdas["provisional"].astype(bool).any():
        raise NoSeEjecuta("alguna celda del P1 es de una ejecucion provisional: no vale para la regla de n")
    faltan, repetidas = [], []
    for m in metodos:
        for b in baselines:
            for f in fallos:
                k = int(((celdas["method"] == m) & (celdas["baseline"] == b) & (celdas["faultNumber"] == f)).sum())
                (faltan if k == 0 else repetidas if k > 1 else []).append((m, b, f))
    if faltan or repetidas:
        raise NoSeEjecuta(f"celdas del P1: faltan {faltan}, repetidas {repetidas} (hacen falta las "
                          f"{len(metodos) * len(baselines) * len(fallos)} de la familia, una vez cada una)")
    familia = celdas[celdas["method"].isin(metodos) & celdas["baseline"].isin(baselines)
                     & celdas["faultNumber"].isin(fallos)]
    sigma = familia["sigma_upper"].astype(float)
    if not np.isfinite(sigma).all():
        raise NoSeEjecuta("alguna celda del P1 tiene sigma_upper no finito")
    sigma_ref = float(sigma.max())
    peldanos = regla["peldanos"]
    n = None
    for i, p in enumerate(peldanos):
        umbral = p.get("si_sigma_ref_menor_o_igual")
        if umbral is None:
            if i != len(peldanos) - 1:
                raise NoSeEjecuta("datos.regla_n.peldanos: solo el ultimo peldano va sin umbral")
            n, peldano = int(p["n"]), i
            break
        if sigma_ref <= float(umbral):
            n, peldano = int(p["n"]), i
            break
    if n is None:
        raise NoSeEjecuta("datos.regla_n.peldanos: ningun peldano se aplica (falta el ultimo, sin umbral)")
    fila_max = familia.loc[sigma.idxmax()]
    return {"n": min(n, int(n_libres)), "n_peldano": n, "peldano": peldano, "sigma_ref": sigma_ref,
            "celda_max": f"{fila_max['method']} frente a {fila_max['baseline']}, fallo {int(fila_max['faultNumber'])}",
            "tope": int(n_libres), "recortada_por_tope": n > int(n_libres)}


def nombres_p1(cfg: dict) -> list[str]:
    """Los CSV del P1 que la regla de n necesita: el del autoencoder y, si el KPCA esta en
    hipotesis.metodos, el del KPCA."""
    return [P1_AE] + ([P1_KPCA] if kpca_en_hipotesis(cfg) else [])


def leer_p1(carpeta: Path, nombres=(P1_AE, P1_KPCA)) -> pd.DataFrame:
    """Las celdas de los CSV del P1 (por defecto, el del autoencoder y el del KPCA), juntas."""
    tablas = []
    for nombre in nombres:
        ruta = Path(carpeta) / nombre
        if not ruta.is_file():
            raise NoSeEjecuta(f"no esta {ruta}: la regla de n necesita {', '.join(nombres)} (el del KPCA se "
                              "ejecuta con --metodo kpca)")
        tablas.append(pd.read_csv(ruta, float_precision="round_trip"))
    return pd.concat(tablas, ignore_index=True)


def leer_ids(ruta: Path) -> pd.DataFrame:
    tabla = pd.read_csv(ruta, comment="#")
    tabla["replica"] = tabla["replica"].astype("Int64")
    return tabla


def ids_prueba(tabla: pd.DataFrame, n: int) -> np.ndarray:
    """Los ids de prueba de orden 1..n, en orden creciente (como los da data.unseen_runs)."""
    prueba = tabla[tabla["conjunto"] == "prueba"]
    orden = prueba["orden"].to_numpy()
    if sorted(orden.tolist()) != list(range(1, len(orden) + 1)):
        raise NoSeEjecuta("los ids de prueba del CSV no tienen orden 1..N sin huecos")
    if not 1 <= n <= len(prueba):
        raise NoSeEjecuta(f"n = {n} fuera de 1..{len(prueba)} (los ids de prueba del CSV)")
    elegidos = prueba.loc[prueba["orden"] <= n, "simulationRun"].to_numpy(np.int64)
    if np.unique(elegidos).size != elegidos.size:
        raise NoSeEjecuta("hay ids de prueba repetidos en el CSV")
    return np.sort(elegidos)


def grupos_prueba(cfg: dict, ids: np.ndarray, R: int) -> np.ndarray:
    """Los R grupos de ablaciones.unidad_replica.grupos_prueba (fila r = replica r + 1)."""
    clave = config.require(cfg, "hipotesis.unidad_replica.grupos_prueba")
    if config.require(cfg, clave) != "subsample_runs_disjunto":
        raise NoSeEjecuta(f"{clave} = {config.get(cfg, clave)!r}: solo se conoce subsample_runs_disjunto")
    for k, v in (("hipotesis.unidad_replica.diseno", "anidado"), ("hipotesis.unidad_replica.unidad", "replicate"),
                 ("ablaciones.unidad_replica.diseno", "anidado"), ("ablaciones.unidad_replica.unidad", "replicate")):
        if config.require(cfg, k) != v:
            raise NoSeEjecuta(f"{k} = {config.get(cfg, k)!r}: este script solo conoce {v!r}")
    if len(ids) // R < 1:
        raise NoSeEjecuta(f"n = {len(ids)} no llega a una simulacion por replica (R = {R})")
    return ablation.subsample_runs(np.sort(ids), len(ids) // R, R,
                                   config.require(cfg, "protocolo.semilla"), disjoint=True)


def normales_por_replica(tabla: pd.DataFrame, cfg: dict | None) -> dict:
    """{r: {"tr", "es", "cal", "ajuste"}} del CSV de ids. Con cfg, comprueba los tamanos del yaml."""
    normales = tabla[tabla["conjunto"] == "normales_train_fault00"]
    if normales["simulationRun"].duplicated().any():
        raise NoSeEjecuta("hay normales repetidas entre replicas en el CSV de ids")
    desconocidos = sorted(set(normales["rol"]) - set(ROLES))
    if desconocidos:
        raise NoSeEjecuta(f"roles desconocidos en el CSV de ids: {desconocidos}")
    reparto = {}
    for r, g in normales.groupby("replica", sort=True):
        bloque = {ROLES[rol]: sorted(g.loc[g["rol"] == rol, "simulationRun"].astype(int).tolist()) for rol in ROLES}
        bloque["ajuste"] = sorted(bloque["tr"] + bloque["es"])
        if min(len(bloque["tr"]), len(bloque["es"]), len(bloque["cal"])) < 1:
            raise NoSeEjecuta(f"la replica {r} no tiene normales en algun rol")
        reparto[int(r)] = bloque
    if sorted(reparto) != list(range(1, len(reparto) + 1)):
        raise NoSeEjecuta(f"las replicas del CSV de ids no son 1..R: {sorted(reparto)}")
    if cfg is not None:
        esperado = {"ajuste": config.require(cfg, "particion.rieth.normales_ajuste"),
                    "es": config.require(cfg, "particion.rieth.normales_parada"),
                    "cal": config.require(cfg, "particion.rieth.normales_calibracion")}
        R = config.require(cfg, "particion.rieth.replicas_ajuste")
        if len(reparto) != R:
            raise NoSeEjecuta(f"el CSV de ids tiene {len(reparto)} replicas y particion.rieth.replicas_ajuste es {R}")
        for r, b in reparto.items():
            for k, v in esperado.items():
                if len(b[k]) != v:
                    raise NoSeEjecuta(f"replica {r}: {len(b[k])} normales en {k}, el yaml dice {v}")
    return reparto


# ------------------------------------------------------------ detectores

def detectores_lineales(cfg: dict) -> list[dict]:
    """PCA y DPCA de la hipotesis y del analisis secundario, con su papel."""
    principales = [{**b, "papel": PAPEL_HIPOTESIS} for b in config.require(cfg, "hipotesis.baselines")]
    secundarios = [{**b, "papel": PAPEL_SECUNDARIO}
                   for b in config.require(cfg, "hipotesis.baselines_secundarios.baselines")]
    todos = principales + secundarios
    nombres = [d["nombre"] for d in todos]
    if len(set(nombres)) != len(nombres) or {METODO_AE, METODO_KPCA, METODO_KPCA_SENS} & set(nombres):
        raise NoSeEjecuta(f"nombres de baseline repetidos o reservados: {nombres}")
    for d in todos:
        if d["estadistico"] not in ("t2", "spe", "t2_o_spe"):
            raise NoSeEjecuta(f"baseline {d['nombre']}: estadistico {d['estadistico']!r} desconocido")
    return [{"nombre": str(d["nombre"]), "estadistico": d["estadistico"], "lags": int(d["lags"]),
             "papel": d["papel"]} for d in todos]


def kpca_en_hipotesis(cfg: dict) -> bool:
    """El KPCA esta en la familia de la hipotesis y en el factor 1 (adenda del 2026-11-19) si y solo si
    esta en hipotesis.metodos. Si una adenda lo saca, sigue como candidato de compromiso.deteccion,
    solo con su brazo limpio."""
    return METODO_KPCA in tuple(config.require(cfg, "hipotesis.metodos"))


def brazos(cfg: dict) -> dict:
    """{estadistico: [brazos]} de PCA y DPCA, y "kpca": [brazos], de ablaciones.brazos_factor1*."""
    b1 = config.require(cfg, "ablaciones.brazos_factor1")
    if b1.get("limpio") != LIMPIO_YAML or b1.get("sucio_principal") != SUCIO_YAML:
        raise NoSeEjecuta(f"ablaciones.brazos_factor1: limpio {b1.get('limpio')!r} y sucio_principal "
                          f"{b1.get('sucio_principal')!r}; este script ejecuta {LIMPIO_YAML} y {SUCIO_YAML}")
    if config.require(cfg, "kpca.estadistico") != "spe":
        raise NoSeEjecuta("el KPCA se monitoriza con su SPE (kpca.estadistico)")
    desconocidos = sorted(set(b1["secundarios"]) - set(SECUNDARIOS))
    brazos_kpca = [BRAZO_LIMPIO]
    if kpca_en_hipotesis(cfg):
        bk = config.require(cfg, "ablaciones.brazos_factor1_kpca")
        desconocidos += sorted(set(bk["secundarios"]) - {"reservada_14"})
        if list(bk["estadisticos"]) != ["spe"]:
            raise NoSeEjecuta("el KPCA del factor 1 es solo con su SPE (brazos_factor1_kpca)")
        brazos_kpca = [BRAZO_LIMPIO, BRAZO_EN_MUESTRA] + list(bk["secundarios"])
    if desconocidos:
        raise NoSeEjecuta(f"brazos secundarios que este script no sabe ejecutar: {desconocidos}")
    por_estadistico = {}
    for s in ("t2", "spe"):
        por_estadistico[s] = [BRAZO_LIMPIO, BRAZO_EN_MUESTRA] + [a for a in b1["secundarios"] if s in SECUNDARIOS[a]]
    por_estadistico["t2_o_spe"] = [BRAZO_LIMPIO] + [a for a in BRAZOS_T2_O_SPE
                                                    if a == BRAZO_EN_MUESTRA or a in b1["secundarios"]]
    bae = config.require(cfg, "ablaciones.brazos_factor1_ae")
    extra_ae = list(bae.get("secundarios") or []) + list(bae.get("descriptivos") or [])
    if set(extra_ae) - set(BRAZOS_AE_CONOCIDOS):
        raise NoSeEjecuta(f"brazos del autoencoder que este script no sabe ejecutar: "
                          f"{sorted(set(extra_ae) - set(BRAZOS_AE_CONOCIDOS))}")
    return {**por_estadistico, METODO_KPCA: brazos_kpca, METODO_AE: [BRAZO_LIMPIO, BRAZO_EN_MUESTRA] + extra_ae}


def n_reservada(nombre: str) -> int:
    """reservada_14 -> 14."""
    m = re.fullmatch(r"reservada_(\d+)", nombre)
    if not m:
        raise NoSeEjecuta(f"brazo {nombre!r}: se esperaba reservada_<k>")
    return int(m.group(1))


def _bloque(normales: pd.DataFrame, ids) -> pd.DataFrame:
    return normales[normales["simulationRun"].isin(list(ids))]


def _trayectoria(df: pd.DataFrame):
    return df[["faultNumber", "simulationRun"]].to_numpy(), df["sample"].to_numpy()


def ids_reservada(ids_cal, k: int, ensayo: bool) -> list[int]:
    """Las k normales de menor id de las de calibracion (en un ensayo, como mucho todas menos una)."""
    cal = sorted(ids_cal)
    if k >= len(cal):
        if not ensayo:
            raise NoSeEjecuta(f"reservada_{k}: solo hay {len(cal)} normales de calibracion")
        k = max(1, len(cal) - 1)
    return cal[:k]


def ajustar_lineales(cfg: dict, lim: dict, normales: pd.DataFrame, ids: dict, dets: list[dict],
                     brazos_por_est: dict, ensayo: bool, P1) -> dict:
    """PCAMonitor por (detector, brazo), con un comprobante de que el estadistico es el del limpio.

    Devuelve {"monitores": {(detector, brazo): PCAMonitor}, "base": {lags: PCAMonitor limpio al
    nivel protocolo.alpha}, "limites": {(detector, brazo): (limite_t2, limite_spe)}}.
    """
    calibration = config.require(cfg, "pca.calibration")
    if calibration != "holdout":
        raise NoSeEjecuta(f"pca.calibration = {calibration!r}: el protocolo calibra con reservadas")
    ajuste, cal = _bloque(normales, ids["ajuste"]), _bloque(normales, ids["cal"])
    X_fit, X_cal = data.values(ajuste), data.values(cal)
    runs_fit, samples_fit = _trayectoria(ajuste)
    runs_cal, samples_cal = _trayectoria(cal)
    alpha = config.require(cfg, "protocolo.alpha")
    escalador = Scaler().fit(X_fit) if lim["orden_escalado_dpca"] == "escalar_y_retardar" else None
    monitores, base, limites = {}, {}, {}
    for d in dets:
        a = P1.alpha_por_estadistico(alpha, d["estadistico"], lim["nivel_por_estadistico"])
        for brazo in brazos_por_est[d["estadistico"]]:
            t2m, spem = lim["t2_method"], lim["spe_method"]
            kw = {"X_cal": X_cal, "runs_cal": runs_cal, "samples_cal": samples_cal, "calibration": "holdout"}
            if brazo == BRAZO_EN_MUESTRA:
                kw = {"calibration": "in_sample"}
            elif brazo == "t2_f":
                t2m = "f"
            elif brazo == "t2_beta":
                t2m = "beta"
            elif brazo == "spe_jackson":
                spem = "jackson"
            elif brazo.startswith("reservada_"):
                res = _bloque(normales, ids_reservada(ids["cal"], n_reservada(brazo), ensayo))
                r_res, s_res = _trayectoria(res)
                kw = {"X_cal": data.values(res), "runs_cal": r_res, "samples_cal": s_res, "calibration": "holdout"}
            m = PCAMonitor(variance=config.require(cfg, "pca.variance"), alpha=a, lags=d["lags"],
                           spe_method=spem, t2_method=t2m, quantile_method=lim["quantile_method"])
            with warnings.catch_warnings():
                if brazo != BRAZO_LIMPIO:                        # los avisos de los brazos sucios, a proposito
                    warnings.simplefilter("ignore", UserWarning)
                m.fit(X_fit, runs=runs_fit, samples=samples_fit, scaler=escalador, **kw)
            monitores[(d["nombre"], brazo)] = m
            limites[(d["nombre"], brazo)] = (float(m.t2_limit_), float(m.spe_limit_))
            if d["lags"] not in base and brazo == BRAZO_LIMPIO and a == alpha:
                base[d["lags"]] = m
    for d in dets:                                       # hace falta un limpio al nivel alpha por lags
        if d["lags"] not in base:
            m = PCAMonitor(variance=config.require(cfg, "pca.variance"), alpha=alpha, lags=d["lags"],
                           spe_method=lim["spe_method"], t2_method=lim["t2_method"],
                           quantile_method=lim["quantile_method"])
            m.fit(X_fit, runs=runs_fit, samples=samples_fit, scaler=escalador, X_cal=X_cal, runs_cal=runs_cal,
                  samples_cal=samples_cal, calibration="holdout")
            base[d["lags"]] = m
    for (nombre, brazo), m in monitores.items():         # un brazo solo cambia el limite
        ref = base[m.lags]
        if m.n_components_ != ref.n_components_ or not np.array_equal(m.loadings_, ref.loadings_):
            raise RuntimeError(f"{nombre}, brazo {brazo}: el modelo no es el del limpio (cargas distintas)")
    return {"monitores": monitores, "base": base, "limites": limites}


def limite_kpca(kpca: KPCAMonitor, X) -> float:
    """El limite del SPE del KPCA calibrado con X, con la funcion y los parametros de KPCAMonitor.fit."""
    return float(limits.limit_empirical(kpca.score(X)[1], kpca.alpha, method=kpca.quantile_method))


def ajustar_kpca(cfg: dict, normales: pd.DataFrame, ids: dict, brazos_kpca, ensayo: bool) -> dict:
    """KPCA principal con sus brazos del factor 1 (los de brazos_kpca)."""
    X_fit = data.values(_bloque(normales, ids["ajuste"]))
    X_cal = data.values(_bloque(normales, ids["cal"]))
    principal = KPCAMonitor.from_config(cfg).fit(X_fit, X_cal, calibration="holdout")
    limites = {BRAZO_LIMPIO: float(principal.spe_limit_)}
    for brazo in brazos_kpca:
        if brazo == BRAZO_EN_MUESTRA:
            limites[brazo] = limite_kpca(principal, X_fit)
        elif brazo.startswith("reservada_"):
            limites[brazo] = limite_kpca(principal, data.values(_bloque(
                normales, ids_reservada(ids["cal"], n_reservada(brazo), ensayo))))
    return {"principal": principal, "limites": limites}


def ajustar_kpca_sensibilidad(cfg: dict, normales: pd.DataFrame, ids: dict) -> KPCAMonitor:
    """El brazo de sensibilidad del ancho (kpca.ancho_sensibilidad), con las mismas normales."""
    X_fit = data.values(_bloque(normales, ids["ajuste"]))
    X_cal = data.values(_bloque(normales, ids["cal"]))
    return KPCAMonitor.from_config(cfg, arm="sensibilidad").fit(X_fit, X_cal, calibration="holdout")


# --------------------------------------------------------------- evaluacion

def _parametros_deteccion(cfg: dict) -> dict:
    return {"k": config.require(cfg, "protocolo.k_alarmas"),
            "sample_minutes": config.require(cfg, "protocolo.sample_minutes"),
            "min_fdr": config.require(cfg, "protocolo.min_fdr"),
            "delay_convention": config.require(cfg, "protocolo.retardo_convencion")}


def detectores_de_la_replica(dets: list[dict], lineales: dict, kp: dict | None, sens: KPCAMonitor | None,
                             ae: dict | None, brazos_por_est: dict, papel_kpca: str = PAPEL_HIPOTESIS):
    """Lista de (metodo, brazo, papel, estadistico, modelo, funcion de los estadisticos -> (s, limite)).

    `modelo` dice que estadisticos hacen falta: ("lineal", lags), "kpca", "kpca_sens" o "ae".
    """
    salida = []
    for d in dets:
        for brazo in brazos_por_est[d["estadistico"]]:
            lt2, lspe = lineales["limites"][(d["nombre"], brazo)]
            if d["estadistico"] == "t2":
                f = (lambda st, lt2=lt2: (st[0], lt2))
            elif d["estadistico"] == "spe":
                f = (lambda st, lspe=lspe: (st[1], lspe))
            else:                                        # PCAMonitor.combined_index, con los limites del brazo
                f = (lambda st, lt2=lt2, lspe=lspe: (np.maximum(st[0] / lt2, st[1] / lspe), 1.0))
            salida.append((d["nombre"], brazo, d["papel"], d["estadistico"], ("lineal", d["lags"]), f))
    if kp is not None:
        for brazo, l in kp["limites"].items():
            salida.append((METODO_KPCA, brazo, papel_kpca, "spe", "kpca", (lambda st, l=l: (st[1], l))))
    if sens is not None:
        ls = float(sens.spe_limit_)
        salida.append((METODO_KPCA_SENS, BRAZO_LIMPIO, PAPEL_SENSIBILIDAD, "spe", "kpca_sens",
                       (lambda st, l=ls: (st[1], l))))
    if ae is not None:
        for brazo, u in ae.get("limites_brazos", {BRAZO_LIMPIO: float(ae["umbral"])}).items():
            salida.append((METODO_AE, brazo, PAPEL_HIPOTESIS, "error_reconstruccion", "ae",
                           (lambda st, u=float(u): (st, u))))
    return salida


def estadisticos(modelos: dict, X, runs, samples, P1) -> dict:
    """Los estadisticos de una simulacion con cada modelo (una vez por modelo, no por brazo)."""
    st = {}
    for lags, m in modelos["lineales"]["base"].items():
        st[("lineal", lags)] = m.score(X, runs=runs, samples=samples)
    if modelos["kpca"] is not None:
        st["kpca"] = modelos["kpca"]["principal"].score(X)
    if modelos["kpca_sens"] is not None:
        st["kpca_sens"] = modelos["kpca_sens"].score(X)
    if modelos["ae"] is not None:
        ae = modelos["ae"]
        st["ae"] = P1.estadistico_ae(ae, X)
    return st


def pr_auc_con_gemela(fallo, gemela) -> dict:
    """deteccion.pr_auc_conjunto = por_simulacion_con_gemela: las muestras de la ventana del fichero
    con fallo (positivas) frente a las mismas de su gemela de test_fault00 (negativas)."""
    fallo, gemela = np.asarray(fallo, dtype=float), np.asarray(gemela, dtype=float)
    puntos = np.concatenate([fallo, gemela])
    etiquetas = np.concatenate([np.ones(fallo.size, dtype=int), np.zeros(gemela.size, dtype=int)])
    validas = ~np.isnan(puntos)
    return {"pr_auc": float(metrics.pr_auc(puntos, etiquetas)),
            "pr_auc_prevalence": float(etiquetas[validas].mean())}


#: los errores de data.effective_onset que solo impiden medir el tramo (faltan muestras posteriores
#: al inicio o no estan seguidas). Los demas (no es copia exacta de su gemela antes del inicio, faltan
#: muestras de la gemela) dicen que la pareja fallo-gemela no es la que se cree, y de esa pareja salen
#: far_gemela, exceso_far_gemela y la PR-AUC: esos detienen la ejecucion.
TRAMO_TOLERADO = ("no trae muestras posteriores", "no trae seguidas")


def tramo_copiado(d: pd.DataFrame, normal: pd.DataFrame, onset: int) -> pd.DataFrame:
    """data.effective_onset, sin abortar la ejecucion si solo falla la medida del tramo.

    datos.tramo_copiado solo guarda el tramo. Si en una simulacion no se puede medir (TRAMO_TOLERADO),
    su copied_after_onset sale NaN y `copiado_error` dice por que; las demas se miden igual. Si la
    simulacion no es gemela de su normal, se detiene (ValueError).
    """
    try:
        return data.effective_onset(d, normal, onset).assign(copiado_error="")
    except ValueError:
        pass
    filas = []
    for sim, g in d.groupby("simulationRun", sort=True):
        try:
            filas.append(data.effective_onset(g, normal[normal["simulationRun"] == sim], onset)
                         .assign(copiado_error=""))
        except ValueError as exc:
            if not any(t in str(exc) for t in TRAMO_TOLERADO):
                raise
            filas.append(pd.DataFrame([{"faultNumber": int(g["faultNumber"].iloc[0]), "simulationRun": int(sim),
                                        "onset": int(onset), "effective_onset": np.nan,
                                        "copied_after_onset": np.nan, "separates": np.nan,
                                        "copiado_error": str(exc)[:300]}]))
            print(f"  AVISO: tramo copiado no medible en fallo {int(g['faultNumber'].iloc[0])}, simulacion "
                  f"{int(sim)}: {str(exc)[:160]}", file=sys.stderr)
    return pd.concat(filas, ignore_index=True)


def umbral_far_igualada(valores, alpha: float, quantile_method: str) -> float:
    """El umbral de la FDR a FAR igualada (descriptiva; fila del 2026-10-15): el cuantil alpha
    (protocolo.alpha = 0,99: FAR nominal 1 - alpha) del estadistico en la ventana de las simulaciones
    de test_fault00 del grupo de la replica, con limits.limit_empirical.

    En la regla T2 o SPE, el estadistico es max(T2 / lt2, SPE / lspe) con los limites de cada brazo:
    su FDR a FAR igualada es la de la regla combinada con ese peso relativo, y cambia con el brazo.
    """
    if not len(valores):
        return np.nan
    v = np.concatenate([np.asarray(x, dtype=float) for x in valores])
    v = v[~np.isnan(v)]
    return float(limits.limit_empirical(v, alpha, method=quantile_method)) if v.size else np.nan


def evaluar_replica(r: int, modelos: dict, grupo, fallos, root, cfg: dict, P1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filas por (detector, brazo, fallo, simulacion) de la replica r en su grupo, y el tramo copiado."""
    det = _parametros_deteccion(cfg)
    ventana = P1._ventana(config.require(cfg, "deteccion.ventana_far_normal"), "deteccion.ventana_far_normal")
    onset = data.fault_onset("test", "rieth")
    lista = modelos["lista"]
    grupo = sorted(int(i) for i in grupo)
    normal = data.load_rieth(0, "test", runs=grupo, root=root)
    filas, copiado = [], []
    gemelas = {}                     # (metodo, brazo, simulacion) -> estadistico de test_fault00 en la ventana
    umbrales = None                  # (metodo, brazo) -> umbral de la FDR a FAR igualada
    alpha = config.require(cfg, "protocolo.alpha")
    quantile_method = config.require(cfg, "limites_protocolo.quantile_method")   # el de los limites
    for fallo in [0, *fallos]:
        d = normal if fallo == 0 else data.load_rieth(fallo, "test", runs=grupo, root=root)
        if fallo:
            copiado.append(tramo_copiado(d, normal, onset).assign(replica=r))
            if umbrales is None:
                umbrales = {(m, b): umbral_far_igualada([v for (m2, b2, _), v in gemelas.items()
                                                         if (m2, b2) == (m, b)], alpha, quantile_method)
                            for m, b, *_ in lista}
        for sim, g in d.groupby("simulationRun", sort=True):
            g = g.sort_values("sample")
            X = data.values(g)
            runs, samples = _trayectoria(g)
            st = estadisticos(modelos, X, runs, samples, P1)
            for metodo, brazo, papel, est, modelo, f in lista:
                s, limite = f(st[modelo])
                res = metrics.evaluate_run(s, limite, None if fallo == 0 else onset,
                                           far_window=ventana if fallo == 0 else None, **det)
                tramo = np.asarray(s, dtype=float)[ventana[0]:ventana[1]]
                if fallo == 0:
                    gemelas[(metodo, brazo, int(sim))] = tramo
                    auc = {"pr_auc": np.nan, "pr_auc_prevalence": np.nan, "fdr_far_igualada": np.nan,
                           "umbral_far_igualada": np.nan}
                else:
                    u = umbrales[(metodo, brazo)]
                    validos = tramo[~np.isnan(tramo)]
                    auc = {**pr_auc_con_gemela(tramo, gemelas[(metodo, brazo, int(sim))]),
                           "fdr_far_igualada": float(np.mean(validos > u)) if validos.size and np.isfinite(u)
                           else np.nan, "umbral_far_igualada": u}
                filas.append({"replica": r, "method": metodo, "arm": brazo, "papel": papel, "statistic": est,
                              "faultNumber": int(fallo), "simulationRun": int(sim), **res, **auc,
                              "limit": float(limite)})
    tabla = pd.DataFrame(filas)
    gem = tabla[tabla["faultNumber"] == 0].set_index(["method", "arm", "simulationRun"])["far"]
    clave = pd.MultiIndex.from_frame(tabla[["method", "arm", "simulationRun"]])
    tabla["far_gemela"] = gem.reindex(clave).to_numpy()
    tabla["exceso_far_gemela"] = tabla["fdr"] - tabla["far_gemela"]
    cop = pd.concat(copiado, ignore_index=True) if copiado else pd.DataFrame(
        columns=["faultNumber", "simulationRun", "onset", "effective_onset", "copied_after_onset", "separates",
                 "copiado_error", "replica"])
    tabla = tabla.merge(cop[["faultNumber", "simulationRun", "copied_after_onset"]],
                        on=["faultNumber", "simulationRun"], how="left")
    return tabla, cop


def filas_modelos(r: int, modelos: dict) -> list[dict]:
    """Lo que se sabe de cada modelo de la replica (para H1_modelos.csv)."""
    filas = []
    for (nombre, brazo), m in modelos["lineales"]["monitores"].items():
        filas.append({"replica": r, "method": nombre, "arm": brazo, "lags": int(m.lags),
                      "n_components": int(m.n_components_), "alpha": float(m.alpha),
                      "t2_limit": float(m.t2_limit_), "spe_limit": float(m.spe_limit_),
                      "t2_source": m.limit_source_["t2"], "spe_source": m.limit_source_["spe"]})
    kp = modelos["kpca"]
    if kp is not None:
        for brazo, l in kp["limites"].items():
            filas.append({"replica": r, "method": METODO_KPCA, "arm": brazo,
                          "n_components": int(kp["principal"].n_components_), "alpha": float(kp["principal"].alpha),
                          "spe_limit": l, "kpca_width": float(kp["principal"].width_),
                          "n_fit": int(kp["principal"].n_fit_)})
    s = modelos["kpca_sens"]
    if s is not None:
        filas.append({"replica": r, "method": METODO_KPCA_SENS, "arm": BRAZO_LIMPIO,
                      "n_components": int(s.n_components_), "alpha": float(s.alpha),
                      "spe_limit": float(s.spe_limit_), "kpca_width": float(s.width_), "n_fit": int(s.n_fit_)})
    for metodo, mensaje in modelos["fallos"]:
        filas.append({"replica": r, "method": metodo, "arm": BRAZO_LIMPIO, "fallo": mensaje})
    ae = modelos["ae"]
    if ae is not None:
        for brazo, u in ae.get("limites_brazos", {BRAZO_LIMPIO: float(ae["umbral"])}).items():
            filas.append({"replica": r, "method": METODO_AE, "arm": brazo, "ae_limit": float(u),
                          "ae_architecture": ae.get("arquitectura"), "ae_epochs": int(ae["epocas"]),
                          "ae_best_epoch": int(ae["mejor_epoca"]), "n_fit": int(ae["n_tr"]),
                          "ae_n_es": int(ae["n_es"]), "ae_n_cal": int(ae["n_cal"])})
    return filas


def _candidato(nombre: str, fallos: list, funcion, *args):
    """Ajusta un candidato no lineal; si falla, sale de la replica y se reporta como desviacion
    (compromiso.deteccion: "porque no se ejecuto o porque fallo"). PCA y DPCA no pasan por aqui:
    sin baselines no hay replica."""
    try:
        return funcion(*args)
    except (NoSeEjecuta, KeyError):                     # configuracion: igual en todas las replicas, se detiene
        raise
    except Exception as exc:                            # el fallo se registra; nunca se calla
        if type(exc).__name__ == "DecisionPendiente":   # la de P1: una clave por decidir, no un fallo
            raise
        mensaje = f"{type(exc).__name__}: {str(exc)[:280]}"
        fallos.append((nombre, mensaje))
        print(f"  AVISO: {nombre} fallo en esta replica y sale de ella (desviacion): {mensaje}", file=sys.stderr)
        return None


def ajustar_ae(cfg: dict, normales: pd.DataFrame, ids: dict, hp: dict, quantile_method: str, brazos_ae,
               ensayo: bool, P1) -> dict:
    """El autoencoder y los limites de sus brazos del factor 1, sobre el mismo modelo."""
    ae = P1.ajustar_autoencoder(cfg, normales, ids, hp, quantile_method)
    ids_ae = {**ids}
    for brazo in brazos_ae:
        if brazo.startswith("reservada_"):
            ids_ae[brazo] = ids_reservada(ids["cal"], n_reservada(brazo), ensayo)
    try:
        ae["limites_brazos"] = P1.brazos_factor1_ae(cfg, normales, ids_ae, ae, quantile_method, brazos_ae)
    except (NoSeEjecuta, KeyError):
        raise
    except Exception as exc:          # sin brazos del factor 1, el autoencoder sigue con su limite limpio
        if type(exc).__name__ == "DecisionPendiente":
            raise
        ae["limites_brazos"] = {BRAZO_LIMPIO: float(ae["umbral"])}
        ae["fallo_brazos"] = f"{type(exc).__name__}: {str(exc)[:280]}"
    return ae


def ajustar_replica(cfg: dict, lim: dict, normales: pd.DataFrame, ids: dict, dets, brazos_por_est, hp,
                    ensayo: bool, P1, con_ae: bool = True) -> dict:
    lineales = ajustar_lineales(cfg, lim, normales, ids, dets, brazos_por_est, ensayo, P1)
    fallos = []
    kp = _candidato(METODO_KPCA, fallos, ajustar_kpca, cfg, normales, ids, brazos_por_est[METODO_KPCA], ensayo)
    sens = _candidato(METODO_KPCA_SENS, fallos, ajustar_kpca_sensibilidad, cfg, normales, ids)
    ae = (_candidato(METODO_AE, fallos, ajustar_ae, cfg, normales, ids, hp, lim["quantile_method"],
                     brazos_por_est[METODO_AE], ensayo, P1) if con_ae else None)
    if ae is not None and ae.get("fallo_brazos"):
        fallos.append(("ae_brazos_factor1", ae["fallo_brazos"]))
        print(f"  AVISO: los brazos del factor 1 del autoencoder fallaron en esta replica (desviacion); el "
              f"autoencoder sigue con su limite limpio: {ae['fallo_brazos']}", file=sys.stderr)
    if ae is not None and ae["mejor_epoca"] == hp["epocas_max"]:
        print(f"  AVISO: la mejor epoca del autoencoder es la ultima permitida ({hp['epocas_max']}).", file=sys.stderr)
    modelos = {"lineales": lineales, "kpca": kp, "kpca_sens": sens, "ae": ae, "fallos": fallos}
    papel = PAPEL_HIPOTESIS if kpca_en_hipotesis(cfg) else PAPEL_CANDIDATO
    modelos["lista"] = detectores_de_la_replica(dets, lineales, kp, sens, ae, brazos_por_est, papel)
    return modelos


# ------------------------------------------------------------------ CLI

def _argumentos(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="baseline.yaml (por defecto, el de tfmfdd.config)")
    p.add_argument("--root", default=None, help="carpeta de los Parquet de Rieth (o TFM_RIETH_DIR)")
    p.add_argument("--out", default=None, help=f"carpeta de salida (por defecto {SALIDA_DEFECTO.as_posix()})")
    p.add_argument("--n", type=int, default=None,
                   help="la n de la fila del registro; tiene que ser la que da datos.regla_n con el P1")
    p.add_argument("--solo-n", action="store_true",
                   help="solo imprime la n de datos.regla_n con los CSV del P1 (para la fila); no abre ningun Parquet")
    p.add_argument("--reanudar", action="store_true", help="sigue una ejecucion cortada desde --out/parciales")
    p.add_argument("--hilos-torch", type=int, default=None, help="hilos de PyTorch (por defecto, min(4, nucleos))")
    p.add_argument("--ensayo", action="store_true", help="solo pruebas, con Parquet sinteticos (ver arriba)")
    p.add_argument("--ids-csv", default=None, help="(solo --ensayo) CSV de ids con el formato del de I0")
    p.add_argument("--fallos", type=int, nargs="+", default=None, help="(solo --ensayo) fallos que se evaluan")
    p.add_argument("--epocas-max", type=int, default=None, help="(solo --ensayo) epocas maximas del autoencoder")
    return p.parse_args(argv)


def huella_codigo() -> str:
    """SHA-256 del codigo que se ejecuta (tfmfdd, H1, P1 e I0): una replica parcial de otro codigo no se
    reutiliza al reanudar, y H2 se niega si cambio despues. H2 tiene su propia huella (huella_h2), que
    se toma al empezar y no entra en la firma de reanudar."""
    h = hashlib.sha256()
    exp = RAIZ / "experiments"
    for ruta in sorted((RAIZ / "tfmfdd").rglob("*.py")) + [exp / "H1_deteccion_confirmatoria.py",
                                                         exp / "P1_piloto_varianza.py", exp / "I0_ids_rieth.py"]:
        h.update(ruta.relative_to(RAIZ).as_posix().encode("utf-8"))
        h.update(provenance.file_sha256(ruta, text=True).encode("ascii"))
    return h.hexdigest()


def _normalizar_hp(hp: dict) -> dict:
    """Los hiperparametros como los guarda un JSON (tuplas a listas); sin arquitectura, el denso del C00."""
    h = json.loads(json.dumps(hp, default=list))
    h.setdefault("arquitectura", "denso_c00")
    return h


def comprobar_autoencoder(hp: dict, carpeta_p1: Path, ruta_c1: Path, hp_denso_c00: dict) -> None:
    """El P1 del autoencoder y el C1 se hicieron con el autoencoder del yaml (autoencoder.*).

    Cambiar autoencoder.* obliga a repetir el P1 del autoencoder (la regla de n sale de sus celdas)
    y el C1 (el coste entra en compromiso.deteccion), que guardan los hiperparametros con que se
    hicieron. El D1 tambien se repite, pero es descriptivo (el umbral de la FDR del retardo ya esta
    fijado) y H1 no lo comprueba.
    """
    try:
        prov = provenance.read_provenance(Path(carpeta_p1) / P1_AE)
    except (OSError, ValueError) as exc:
        raise NoSeEjecuta(f"no se puede leer la procedencia de {P1_AE}: {exc}") from None
    usado = (prov.get("config") or {}).get("hp_ae")
    if usado is None or _normalizar_hp(usado) != _normalizar_hp(hp):
        raise NoSeEjecuta(f"el P1 del autoencoder ({P1_AE}) no se hizo con el autoencoder del yaml: "
                          f"{usado} frente a {hp}. Repite el P1 del autoencoder, el D1 y el C1")
    try:
        c1 = pd.read_csv(ruta_c1)
    except OSError as exc:
        raise NoSeEjecuta(f"no se puede leer {ruta_c1}: {exc}") from None
    fila = c1[c1["method"] == METODO_AE]
    if len(fila) != 1:
        raise NoSeEjecuta(f"{ruta_c1} no tiene una fila del autoencoder")
    if "hp_ae" in fila and isinstance(fila["hp_ae"].iloc[0], str):
        medido = _normalizar_hp(json.loads(fila["hp_ae"].iloc[0]))
    else:                                                   # un C1 de antes del 2026-12-06: el denso
        medido = _normalizar_hp(hp_denso_c00) if "ae_arquitectura" not in fila else {"arquitectura": None}
    if medido != _normalizar_hp(hp):
        raise NoSeEjecuta(f"el C1 no midio el autoencoder del yaml ({medido} frente a {hp}): repite el C1")


def huella_h2() -> str:
    """SHA-256 de experiments/H2_veredicto_deteccion.py, tomada al empezar H1: el analisis queda
    congelado antes de ver ninguna replica (H2 se niega si no coincide)."""
    return provenance.file_sha256(RAIZ / "experiments" / "H2_veredicto_deteccion.py", text=True)


def _firma(configuracion: dict) -> str:
    texto = json.dumps(configuracion, sort_keys=True, default=str)
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def _prohibida(destino: Path) -> bool:
    resuelto = destino.resolve()
    for p in {(Path.cwd() / "results" / "summary").resolve(), (RAIZ / "results" / "summary").resolve()}:
        if resuelto == p or p in resuelto.parents:
            return True
    return False


#: las claves del yaml que deciden H1 y H2. H2 compara su huella con la de H1: una adenda de otro
#: bloque (diagnostico, robustez, factores 2 a 4, delta.macro_f1) no impide repetir el analisis.
CLAVES_REGLAS = ("protocolo", "datos", "particion", "pca", "limites_protocolo", "kpca", "fallos_dificiles",
                 "hipotesis", "deteccion", "contrastes.alpha_contrastes", "contrastes.delta.fdr",
                 "contrastes.delta.far", "contrastes.delta.retardo_muestras", "contrastes.lateralidad",
                 "contrastes.no_contrastables", "ablaciones.unidad_replica", "ablaciones.familia_holm",
                 "ablaciones.regla_equivalencia", "ablaciones.metrica_principal.factor1",
                 "ablaciones.brazos_factor1", "ablaciones.brazos_factor1_kpca", "ablaciones.brazos_factor1_ae",
                 "autoencoder", "compromiso.deteccion", "coste")


def huella_reglas(cfg: dict) -> str:
    """SHA-256 de los valores de CLAVES_REGLAS (no de los comentarios del yaml)."""
    valores = {k: config.require(cfg, k) for k in CLAVES_REGLAS}
    return hashlib.sha256(json.dumps(valores, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def comprobar_paquete() -> None:
    """El tfmfdd que se importa es el del repositorio (pip install -e .), no otra copia instalada."""
    importado = Path(tfmfdd.__file__).resolve().parent
    if importado != (RAIZ / "tfmfdd").resolve():
        raise NoSeEjecuta(f"se importa tfmfdd de {importado}, no de {RAIZ / 'tfmfdd'}: instala el repositorio "
                          "con pip install -e . (docs/entorno.md)")


#: lo que tiene que estar confirmado en git, tal cual, antes de la ejecucion que cuenta
def rutas_confirmadas(carpeta_p1: Path, nombres=(P1_AE, P1_KPCA)) -> list[Path]:
    exp = RAIZ / "experiments"
    p1 = Path(carpeta_p1)
    return [YAML_PROTOCOLO, RAIZ / "docs" / "decisiones.md", IDS_CSV,
            *[p1 / n for n in nombres], *[provenance.provenance_path(p1 / n) for n in nombres],
            C1_CSV, provenance.provenance_path(C1_CSV), RUTA_LYU, exp / "I1_simulaciones_lyu.py",
            RAIZ / "tfmfdd", exp / "H1_deteccion_confirmatoria.py", exp / "H2_veredicto_deteccion.py",
            exp / "P1_piloto_varianza.py", exp / "I0_ids_rieth.py"]


def comprobar_git(rutas) -> dict:
    """Todo confirmado en un solo repositorio (provenance.committed_status) y HEAD con etiqueta."""
    try:
        estado = provenance.committed_status(rutas)
    except provenance.GitCheckError as exc:
        raise NoSeEjecuta(f"no se puede comprobar en git lo que se ejecuta: {exc}") from None
    if len(estado["roots"]) != 1 or estado["problems"]:
        raise NoSeEjecuta("la ejecucion confirmatoria va con el yaml, el registro, los ids, el P1 y el codigo "
                          "confirmados en git en un solo repositorio:\n  - " + "\n  - ".join(
                              estado["problems"] or [f"{len(estado['roots'])} repositorios"]))
    git = provenance.git_info(RAIZ)
    if not git["repository"] or git["dirty"] is not False or not git["tags"]:
        raise NoSeEjecuta("la ejecucion confirmatoria va con el repositorio limpio y con HEAD etiquetado "
                          f"(git: repositorio {git['repository']}, cambios {git['dirty']}, etiquetas {git['tags']})")
    return git


def comprobar_n(cfg: dict, carpeta_p1: Path, n: int, libres: int) -> dict:
    """La n de datos.regla_n con el P1; --n tiene que ser esa."""
    regla = n_por_regla(cfg, leer_p1(carpeta_p1, nombres_p1(cfg)), libres)
    if n != regla["n"]:
        raise NoSeEjecuta(f"--n {n} no es la n de datos.regla_n con el P1 ({regla['n']}: sigma_ref = "
                          f"{regla['sigma_ref']:.4f}, en {regla['celda_max']})")
    return regla


def preparar(args, cfg: dict, info_cfg: dict, P1, I0) -> dict:
    """Todas las comprobaciones previas; no abre ningun Parquet. Devuelve lo que hace falta para correr."""
    solo_ensayo = [n for n, v in (("--ids-csv", args.ids_csv), ("--fallos", args.fallos),
                                  ("--epocas-max", args.epocas_max)) if v is not None]
    if solo_ensayo and not args.ensayo:
        raise NoSeEjecuta(f"{', '.join(solo_ensayo)} solo valen con --ensayo")
    root = Path(args.root) if args.root else None
    carpeta_datos = data._carpeta_rieth(root)[0]
    sintetico = (carpeta_datos / MARCA_SINTETICO).is_file()
    if args.ensayo:
        if not sintetico:
            raise NoSeEjecuta(f"--ensayo exige {MARCA_SINTETICO} en {carpeta_datos}: con los Parquet reales no hay "
                              "ensayo")
        if (carpeta_datos / P1.MANIFIESTO).exists():
            raise NoSeEjecuta(f"{carpeta_datos} tiene {P1.MANIFIESTO}, el manifiesto de los Parquet reales: un "
                              "ensayo no corre ahi aunque tenga la marca")
        if args.ids_csv is None or Path(args.ids_csv).resolve() == IDS_CSV.resolve():
            raise NoSeEjecuta("un ensayo necesita --ids-csv con un reparto propio, no el del prerregistro")
        if args.out is None or Path(args.out).resolve() == SALIDA_DEFECTO.resolve():
            raise NoSeEjecuta(f"un ensayo necesita --out, distinta de {SALIDA_DEFECTO}")
    elif sintetico:
        raise NoSeEjecuta(f"{carpeta_datos} es una carpeta sintetica ({MARCA_SINTETICO}): usa --ensayo")
    if not args.ensayo:
        comprobar_paquete()
    if not args.ensayo and Path(info_cfg["path"]).resolve() != YAML_PROTOCOLO.resolve():
        raise NoSeEjecuta(f"la configuracion es {info_cfg['path']} ({info_cfg.get('source')}), no {YAML_PROTOCOLO}: "
                          "la ejecucion que cuenta usa el yaml versionado (quita --config y TFMFDD_CONFIG)")

    decisiones = P1.validar_decisiones(cfg)
    lim = P1.parametros_limites(cfg, provisional=False)
    P1.resolver_normales_parada(cfg, decisiones["normales_ajuste"], decisiones["normales_calibracion"], False)
    if config.require(cfg, "datos.tramo_copiado") != "inicio_nominal_medido":
        raise NoSeEjecuta("datos.tramo_copiado: este script solo conoce inicio_nominal_medido")
    if config.require(cfg, "deteccion.suelo.far_emparejada") != "gemela_normal":
        raise NoSeEjecuta("deteccion.suelo.far_emparejada: este script solo conoce gemela_normal")
    dets = detectores_lineales(cfg)
    brazos_por_est = brazos(cfg)
    KPCAMonitor.from_config(cfg)
    KPCAMonitor.from_config(cfg, arm="sensibilidad")
    metodos = tuple(config.require(cfg, "hipotesis.metodos"))
    if METODO_AE not in metodos or not set(metodos) <= {METODO_AE, METODO_KPCA}:
        raise NoSeEjecuta(f"hipotesis.metodos = {metodos}: este script ejecuta ae, con o sin kpca")

    if args.ensayo:
        tabla_ids = leer_ids(Path(args.ids_csv))
        reparto = normales_por_replica(tabla_ids, None)
        regla = {"n": args.n, "ensayo": True}
        fallos = list(range(1, 21)) if args.fallos is None else list(args.fallos)
        if any(f not in range(1, 21) for f in fallos) or len(set(fallos)) != len(fallos):
            raise NoSeEjecuta(f"--fallos tienen que ser fallos 1 a 20 sin repetir; llego {fallos}")
        git = None
        huellas = None
    else:
        tabla_ids = leer_ids(IDS_CSV)
        calculada = I0.calcular(cfg)
        if not tabla_ids.equals(calculada):
            raise NoSeEjecuta(f"{IDS_CSV} no coincide con lo que calcula experiments/I0_ids_rieth.py")
        reparto = normales_por_replica(tabla_ids, cfg)
        git = comprobar_git(rutas_confirmadas(P1_DEFECTO, nombres_p1(cfg)))
        libres = int((tabla_ids["conjunto"] == "prueba").sum())
        regla = comprobar_n(cfg, P1_DEFECTO, args.n, libres)
        fallos = list(range(1, 21))
        ficheros = ["test_fault00.parquet", "train_fault00.parquet"] + [f"test_fault{f:02d}.parquet" for f in fallos]
        huellas = P1.huellas_manifiesto(carpeta_datos, ficheros)
        if huellas["manifiesto"] is None:
            raise NoSeEjecuta(f"no hay {P1.MANIFIESTO} en {carpeta_datos}: la ejecucion confirmatoria lo exige")
        sin = [n for n, h in huellas["ficheros"].items() if h is None]
        if huellas["discrepancias"] or sin:
            raise NoSeEjecuta(f"Parquet que no coinciden con el manifiesto: {huellas['discrepancias']}; sin entrada: {sin}")
        # El manifiesto, el mismo que usaron los dos P1 (su procedencia esta confirmada en git).
        for nombre in nombres_p1(cfg):
            try:
                p1_prov = provenance.read_provenance(P1_DEFECTO / nombre)
            except (OSError, ValueError) as exc:
                raise NoSeEjecuta(f"no se puede leer la procedencia de {nombre}: {exc}") from None
            esperado = ((p1_prov.get("extra") or {}).get("rieth") or {}).get("manifiesto_sha256")
            if esperado != huellas["manifiesto_sha256"]:
                raise NoSeEjecuta(f"{P1.MANIFIESTO} de {carpeta_datos} no es el que uso {nombre} (SHA-256 "
                                  f"{huellas['manifiesto_sha256']} frente a {esperado})")

    R = len(reparto)
    ids = ids_prueba(tabla_ids, args.n)
    grupos = grupos_prueba(cfg, ids, R)
    if not args.ensayo:                                   # los confirmatorios no estan mirados
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            libres = set(data.unseen_runs("test").tolist())
            libres_train = set(data.unseen_runs("train", 0).tolist())
        if not set(ids.tolist()) <= libres:
            raise NoSeEjecuta("algun id de prueba esta registrado como mirado (data.RIETH_SEEN_RUNS)")
        todas = {i for b in reparto.values() for i in b["tr"] + b["es"] + b["cal"]}
        if not todas <= libres_train:
            raise NoSeEjecuta("alguna normal de las replicas esta registrada como mirada")

    out = Path(args.out) if args.out else SALIDA_DEFECTO
    if args.ensayo and _prohibida(out):
        raise NoSeEjecuta("un ensayo no escribe en results/summary")
    if (out / SALIDA_RUNS).exists():
        raise NoSeEjecuta(f"ya existe {out / SALIDA_RUNS}: la ejecucion confirmatoria es una sola. Si hay que "
                          "repetirla, mueve la carpeta entera (con parciales) y dilo en el registro de decisiones")
    hp = P1.hp_autoencoder(cfg)
    if (RAIZ / config.require(cfg, "autoencoder.simulaciones_lyu")).resolve() != RUTA_LYU.resolve():
        raise NoSeEjecuta(f"autoencoder.simulaciones_lyu no es {RUTA_LYU.relative_to(RAIZ)}")
    if not args.ensayo:
        comprobar_autoencoder(hp, P1_DEFECTO, C1_CSV, P1.HP_AE)
    if args.epocas_max is not None:
        if args.epocas_max < 1:
            raise NoSeEjecuta("--epocas-max tiene que ser >= 1")
        hp["epocas_max"] = args.epocas_max
    return {"root": root, "carpeta_datos": carpeta_datos, "decisiones": decisiones, "lim": lim, "dets": dets,
            "brazos": brazos_por_est, "tabla_ids": tabla_ids, "reparto": reparto, "regla": regla, "fallos": fallos,
            "ids": ids, "grupos": grupos, "R": R, "out": out, "hp": hp, "git": git, "huellas": huellas}


def ejecutar(argv=None) -> int:
    args = _argumentos(argv)
    P1, I0 = _cargar("P1_piloto_varianza"), _cargar("I0_ids_rieth")
    cfg, info_cfg = config.load_baseline(args.config, with_info=True)
    if args.solo_n:
        try:
            libres = int((leer_ids(IDS_CSV)["conjunto"] == "prueba").sum())
            regla = n_por_regla(cfg, leer_p1(P1_DEFECTO, nombres_p1(cfg)), libres)
        except (NoSeEjecuta, KeyError, ValueError, OSError) as exc:
            print(f"H1 no calcula n: {exc}", file=sys.stderr)
            return 2
        print(f"n = {regla['n']} (datos.regla_n: sigma_ref = {regla['sigma_ref']:.6f}, el maximo en "
              f"{regla['celda_max']}; peldano {regla['peldano'] + 1}, n = {regla['n_peldano']}; tope de ids libres "
              f"{regla['tope']}{', recortada' if regla['recortada_por_tope'] else ''})")
        return 0
    if args.n is None:
        print("H1 no se ejecuta: falta --n (la de la fila del registro; --solo-n la calcula)", file=sys.stderr)
        return 2
    try:
        prep = preparar(args, cfg, info_cfg, P1, I0)
        codigo_h2 = huella_h2()                           # al empezar: el analisis, congelado antes de mirar
    except (NoSeEjecuta, P1.DecisionPendiente, KeyError, ValueError, OSError) as exc:
        print(f"H1 no se ejecuta: {exc}", file=sys.stderr)
        return 2
    try:
        import torch
    except ImportError as exc:
        print(f"H1 no se ejecuta: hace falta PyTorch para el autoencoder ({exc}).", file=sys.stderr)
        return 2
    hilos = args.hilos_torch if args.hilos_torch else min(4, os.cpu_count() or 1)
    torch.set_num_threads(hilos)

    out, grupos, reparto = prep["out"], prep["grupos"], prep["reparto"]
    configuracion = {
        "ensayo": bool(args.ensayo), "n": int(args.n), "R": prep["R"], "por_replica": int(grupos.shape[1]),
        "sobran": sorted(set(prep["ids"].tolist()) - set(grupos.ravel().tolist())),
        "fallos": prep["fallos"], "limites": prep["lim"], "detectores_lineales": prep["dets"],
        "brazos": prep["brazos"], "hp_ae": prep["hp"], "torch_threads": hilos,
        "torch_version": torch.__version__, "regla_n": prep["regla"],
        "deteccion": _parametros_deteccion(cfg), "alpha": config.require(cfg, "protocolo.alpha"),
        "variance": config.require(cfg, "pca.variance"), "kpca": config.require(cfg, "kpca"),
        "ventana_far_normal": config.require(cfg, "deteccion.ventana_far_normal"),
        "semilla": config.require(cfg, "protocolo.semilla"),
        "grupos": grupos.tolist(), "normales": {str(r): b for r, b in reparto.items()},
        "config_sha256": info_cfg.get("sha256"),
        "reglas_sha256": huella_reglas(cfg),
        "codigo_sha256": huella_codigo(),
        "c1_sha256": None if args.ensayo else provenance.file_sha256(C1_CSV, text=True),
        "lyu_sha256": provenance.file_sha256(RUTA_LYU, text=True),
        "commit": prep["git"]["commit"] if prep["git"] else None,
    }
    firma = _firma(configuracion)
    parciales = out / PARCIALES
    if parciales.exists() and any(parciales.iterdir()) and not args.reanudar:
        print(f"H1 no se ejecuta: {parciales} ya tiene replicas; usa --reanudar o muevela.", file=sys.stderr)
        return 2
    parciales.mkdir(parents=True, exist_ok=True)
    contexto = provenance.run_context(__file__)
    print(f"H1: n = {args.n}, R = {prep['R']} replicas de {grupos.shape[1]} simulaciones de prueba "
          f"({len(configuracion['sobran'])} sobran); {len(prep['fallos'])} fallos; torch con {hilos} hilos"
          + (" [ENSAYO con datos sinteticos]" if args.ensayo else ""))
    if not args.ensayo:
        print(f"regla de n: sigma_ref = {prep['regla']['sigma_ref']:.4f} ({prep['regla']['celda_max']}), "
              f"peldano {prep['regla']['peldano'] + 1}; git {contexto['git']['commit']} {contexto['git']['tags']}")

    todas_normales = sorted({i for b in reparto.values() for i in b["tr"] + b["es"] + b["cal"]})
    normales = None
    for r in range(1, prep["R"] + 1):
        destino = parciales / f"replica_{r:02d}.csv"
        meta = parciales / f"replica_{r:02d}.json"
        if destino.exists() and meta.exists():
            guardada = json.loads(meta.read_text(encoding="utf-8"))
            if guardada.get("firma") != firma:
                print(f"H1 no sigue: la replica {r} de {parciales} es de otra configuracion.", file=sys.stderr)
                return 2
            if guardada.get("codigo_h2_sha256", codigo_h2) != codigo_h2:
                print(f"H1 no sigue: H2 cambio desde que empezo la ejecucion (replica {r}); el analisis se "
                      "congela antes de mirar ninguna replica.", file=sys.stderr)
                return 2
            print(f"replica {r}: ya estaba ({destino.name})")
            continue
        if normales is None:
            normales = data.load_rieth(0, "train", runs=todas_normales, root=prep["root"])
        t0 = time.time()
        ids_r = reparto[r]
        modelos = ajustar_replica(cfg, prep["lim"], _bloque(normales, ids_r["ajuste"] + ids_r["cal"]), ids_r,
                                  prep["dets"], prep["brazos"], prep["hp"], args.ensayo, P1)
        t_ajuste = time.time() - t0
        tabla, cop = evaluar_replica(r, modelos, grupos[r - 1], prep["fallos"], prep["root"], cfg, P1)
        tabla.to_csv(destino, index=False)
        cop.to_csv(parciales / f"replica_{r:02d}_copiado.csv", index=False)
        pd.DataFrame(filas_modelos(r, modelos)).to_csv(parciales / f"replica_{r:02d}_modelos.csv", index=False)
        meta.write_text(json.dumps({"firma": firma, "codigo_h2_sha256": codigo_h2, "segundos_ajuste": t_ajuste,
                                    "segundos_total": time.time() - t0}), encoding="utf-8")
        kp = modelos["kpca"]["principal"] if modelos["kpca"] is not None else None
        ae = modelos["ae"]
        print(f"replica {r}: ajuste {t_ajuste:.0f} s, total {time.time() - t0:.0f} s; "
              + (f"KPCA c = {kp.width_:.2f}, {kp.n_components_} componentes; " if kp is not None else "KPCA FALLO; ")
              + (f"autoencoder {ae['epocas']} epocas" if ae is not None else "autoencoder FALLO")
              + (f" [desviaciones: {', '.join(m for m, _ in modelos['fallos'])}]" if modelos["fallos"] else ""))

    runs = pd.concat([pd.read_csv(parciales / f"replica_{r:02d}.csv", float_precision="round_trip")
                      for r in range(1, prep["R"] + 1)], ignore_index=True)
    cop = pd.concat([pd.read_csv(parciales / f"replica_{r:02d}_copiado.csv") for r in range(1, prep["R"] + 1)],
                    ignore_index=True)
    mod = pd.concat([pd.read_csv(parciales / f"replica_{r:02d}_modelos.csv", float_precision="round_trip") for r in range(1, prep["R"] + 1)],
                    ignore_index=True)
    runs["ensayo"] = bool(args.ensayo)
    procedencia = dict(
        config=configuracion, config_files=[info_cfg], script=__file__, **contexto,
        ids={"fuente": "rieth", "csv_ids": str(IDS_CSV if not args.ids_csv else args.ids_csv),
             "csv_ids_sha256": provenance.file_sha256(Path(args.ids_csv) if args.ids_csv else IDS_CSV, text=True),
             "prueba": prep["ids"].tolist(), "grupos": grupos.tolist(),
             "normales": {str(r): b for r, b in reparto.items()}},
        extra={"firma": firma, "rieth": prep["huellas"], "ensayo": bool(args.ensayo),
               "codigo_h2_sha256": codigo_h2,
               "desviaciones": ([] if "fallo" not in mod else
                                mod.loc[mod["fallo"].notna(), ["replica", "method", "fallo"]].to_dict("records")),
               "tramo_copiado_no_medible": int((cop.get("copiado_error", pd.Series(dtype=str)).fillna("") != "")
                                               .sum())},
    )
    for tabla, nombre in ((cop, SALIDA_COPIADO), (mod, SALIDA_MODELOS), (runs, SALIDA_RUNS)):
        tabla.to_csv(out / nombre, index=False)
        provenance.write_provenance(out / nombre, **procedencia)
    print(f"Guardado en {out / SALIDA_RUNS} ({len(runs)} filas), {SALIDA_COPIADO} y {SALIDA_MODELOS}, con su "
          ".provenance.json. El analisis: experiments/H2_veredicto_deteccion.py")
    return 0


def main(argv=None) -> None:
    codigo = ejecutar(argv)
    if codigo:
        sys.exit(codigo)


if __name__ == "__main__":
    main()
