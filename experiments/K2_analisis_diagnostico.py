"""K2 - Analisis confirmatorio del diagnostico: contrastes del OE2, compromiso, dos etapas y robustez.

Aplica, sin ningun valor tecleado, lo que registra la adenda del diagnostico
(docs/decisiones.md, las dos filas del 2026-12-16; configs/baseline.yaml,
diagnostico.*, contrastes.delta.macro_f1, compromiso.diagnostico y robustez). Se
congela en git (con etiqueta) ANTES de abrir ninguna salida confirmatoria.

Entradas (las salidas de cada bloque en el formato comun, fila 2, apartado K):
    --confusion     CSV de la matriz de confusion en formato largo (uno o varios: los de
                    RF, kNN y SVM y el de la LSTM). Columnas: replica, metodo, submuestreo,
                    particion, conjunto, eta, clase_real, clase_predicha y n.
    --predicciones  .csv.gz de la prediccion por muestra de RF, kNN y SVM (analisis
                    principal, eta = 1.0): replica, metodo, simulationRun, faultNumber,
                    sample y clase_predicha.
    --alarmas       results/raw/K1/K1_alarmas_kpca.csv.gz (experiments/K1_alarmas_kpca_diagnostico.py).
    --coste         CSV con method y log10_inferencia_s de los cuatro candidatos, medido en la
                    maquina de referencia (coste.*). Sin el, el compromiso no se aplica.
    --tramo-copiado results/raw/H1/H1_tramo_copiado.csv (opcional): copied_after_onset por fallo.

Lo que hace, en orden:

0. Valida las entradas y se niega a analizar si algo no es lo registrado: las 441
   celdas de cada matriz, eta con un decimal, las matrices esperadas (2 particiones x
   estimacion y prueba con eta = 1.0, y los 91 niveles de la particion por simulacion
   en la prueba), n = 9.600 por clase en la prueba (12 simulaciones x 800 muestras), n
   en la estimacion por simulacion (clasificadores: 1.000 en la normal y 960 en cada
   fallo; LSTM: 924 en cada clase, muestras 39 a 500), las predicciones por muestra
   (201.600 por replica y metodo, muestras 161 a 960, la misma matriz que su CSV de
   confusion) y la clave del cruce con las alarmas, sin huerfanos. --solo-validar
   termina aqui (para que cada bloque compruebe sus ficheros antes de enviarlos).
1. Optimismo por replica: macro-F1 de la estimacion - macro-F1 de la prueba
   independiente (eta = 1.0), con la macro-F1 de los 20 fallos sin la normal
   (diagnostico.incluir_normal = false). Contrastes con stats.compare_arms y
   effect_test frente a contrastes.delta.macro_f1, la replica como unidad y Holm
   en cada familia: principal (RF, kNN y SVM con submuestreo 10 x 2 particiones,
   6 filas) y LSTM (2 filas). Descriptivos (Hodges-Lehmann y su intervalo, sin
   contraste): los parciales (17 fallos sin 3, 9 y 15; solo 3, 9 y 15) y el
   analisis secundario (RF y kNN con todas las filas).
2. Compromiso del diagnostico (compromiso.diagnostico, con H2.criterio_compromiso):
   macro-F1 de los 17 fallos en la prueba (particion por simulacion) por replica y
   el coste. Junto a la eleccion, la F1 por clase y la F1 y la FAR de la clase
   normal de todos los candidatos (fila 2, H).
3. Brazo de dos etapas (fila 2, I), descriptivo: KPCA + clasificador con
   cancelacion, con la alarma por muestra y con la racha causal de 3. La variante
   de la FAR del sistema con las 960 muestras no se puede calcular: la prediccion
   por muestra registrada (fila 2, K) solo trae las muestras 161 a 960. Se declara.
4. Robustez (fila 2, J), descriptiva: curva del error medio con su intervalo t
   (confianza robustez.confianza) y J_RIL con I_yy, D_p y Delta_I, con E de la
   ec. 3 (21 clases) y la variante 1 - macro-F1 (20 fallos).
5. Matrices de confusion sumadas en las 8 replicas (prueba, eta = 1.0).

Las entradas se dejan en results/raw/K2_entradas/ (ignorada por git), para que el
repositorio siga limpio. Salidas: results/summary/K2/K2_*.csv, cada una con su
.provenance.json. La
ejecucion que cuenta va con el repositorio limpio y HEAD etiquetado; --ensayo
(solo pruebas) acepta otras rutas, no mira git y exige una --out fuera de
results/summary.

Uso (PowerShell, desde la raiz del repositorio):
    python experiments/K2_analisis_diagnostico.py --solo-validar --confusion C:\\ruta\\oe2.csv C:\\ruta\\lstm.csv
    python experiments/K2_analisis_diagnostico.py --confusion ... --predicciones ... --coste C:\\ruta\\coste.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from tfmfdd import config, provenance, robustness, stats

RAIZ = Path(__file__).resolve().parents[1]
YAML_PROTOCOLO = RAIZ / "configs" / "baseline.yaml"
SALIDA_DEFECTO = RAIZ / "results" / "summary" / "K2"
ALARMAS_DEFECTO = RAIZ / "results" / "raw" / "K1" / "K1_alarmas_kpca.csv.gz"
COPIADO_DEFECTO = RAIZ / "results" / "raw" / "H1" / "H1_tramo_copiado.csv"

K = 21                                    # la normal y los 20 fallos de Rieth
CLASES = list(range(K))
COLUMNAS_CONFUSION = ["replica", "metodo", "submuestreo", "particion", "conjunto", "eta",
                      "clase_real", "clase_predicha", "n"]
COLUMNAS_PREDICCION = ["replica", "metodo", "simulationRun", "faultNumber", "sample", "clase_predicha"]
COLUMNAS_ALARMAS = ["replica", "simulationRun", "faultNumber", "sample", "alarma", "alarma_racha3"]
CLAVE = ["replica", "simulationRun", "faultNumber", "sample"]
ETA_SIN_RUIDO = "1.0"
SIM, MUE = "simulacion", "muestra"
EST, PRU = "estimacion", "prueba"
SINONIMOS = {
    "particion": {SIM: SIM, "por_simulacion": SIM, "b_por_simulacion": SIM, "sim": SIM, "simulation": SIM,
                  "run": SIM, "por_run": SIM,
                  MUE: MUE, "por_muestra": MUE, "a_por_muestra": MUE, "sample": MUE, "aleatoria": MUE,
                  "random": MUE},     # a_por_muestra y b_por_simulacion: los nombres del bloque de Jonathan
    "conjunto": {EST: EST, "est": EST, "estimation": EST, PRU: PRU, "test": PRU, "prueba_independiente": PRU},
}


class NoSeAnaliza(RuntimeError):
    """Una comprobacion impide analizar; el mensaje dice cual."""


def _modulo(nombre: str):
    ruta = RAIZ / "experiments" / f"{nombre}.py"
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _plano(texto) -> str:
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode("ascii")
    return t.strip().lower()


# ------------------------------------------------------------------ lo registrado

def parametros(cfg: dict) -> dict:
    """Todo lo que K2 lee del yaml, en un solo sitio."""
    rep = config.require(cfg, "diagnostico.particion_rieth")
    rob = config.require(cfg, "robustez")
    n = rob["niveles_diagnostico"]
    niveles = np.round(np.linspace(n["inicio"], n["fin"], n["n"]), 1)
    if not np.allclose(np.diff(niveles), n["paso"]):
        raise NoSeAnaliza("robustez.niveles_diagnostico: el paso no cuadra con inicio, fin y n")
    candidatos = config.require(cfg, "compromiso.diagnostico.candidatos")
    familias = config.require(cfg, "diagnostico.contrastes_oe2.familias")
    if config.require(cfg, "diagnostico.contrastes_oe2.funcion") != "stats.compare_arms":
        raise NoSeAnaliza("diagnostico.contrastes_oe2.funcion: K2 solo conoce stats.compare_arms")
    if config.require(cfg, "robustez.metrica_diagnostico") != "eq3":
        raise NoSeAnaliza("robustez.metrica_diagnostico: K2 solo conoce eq3 (con 1 - macro-F1 de variante)")
    desde, hasta = rep["muestras_evaluadas"]
    return {
        "R": int(rep["replicas"]), "desde": int(desde), "hasta": int(hasta),
        "n_por_sim_prueba": int(hasta) - int(desde) + 1,
        "sub_principal": int(rep["submuestreo_principal"]),
        "sub_secundario": int(rep["submuestreo_secundario"]),
        "estimar": int(rep["reparto"]["estimar"]),
        "lstm_desde": int(rep["estimacion_lstm_desde"]),
        "grupos": RAIZ / rep["prueba_independiente"],
        "candidatos": [c["nombre"] for c in candidatos],
        "familias": familias,
        "delta": float(config.require(cfg, config.require(cfg, "diagnostico.contrastes_oe2.delta"))),
        "alpha": float(config.require(cfg, "contrastes.alpha_contrastes")),
        "incluir_normal": bool(config.require(cfg, "diagnostico.incluir_normal")),
        "dificiles": [int(f) for f in config.require(cfg, "fallos_dificiles")],
        "niveles": niveles, "confianza": float(rob["confianza"]),
        "modelos_robustez": list(rob["modelos_diagnostico"]),
        "dos_etapas": list(config.require(cfg, "diagnostico.dos_etapas.clasificadores")),
        "onset_train": 20,
    }


def submuestreo_de(metodo: str, P: dict) -> int:
    """El submuestreo del analisis principal de cada metodo (la LSTM, 1: su paso de ventana)."""
    return P["sub_secundario"] if metodo == "lstm" else P["sub_principal"]


def matrices_esperadas(P: dict, metodos) -> list[tuple]:
    """(metodo, submuestreo, particion, conjunto, eta) que tienen que estar en cada replica."""
    esperadas = []
    for m in metodos:
        s = submuestreo_de(m, P)
        for part in (SIM, MUE):
            for conj in (EST, PRU):
                esperadas.append((m, s, part, conj, ETA_SIN_RUIDO))
        if m in P["modelos_robustez"]:
            esperadas += [(m, s, SIM, PRU, f"{e:.1f}") for e in P["niveles"][1:]]
    return esperadas


def n_estimacion_por_clase(metodo: str, clase: int, P: dict) -> int:
    """n por clase en la estimacion por simulacion (fila 1, D): 2 simulaciones por clase."""
    if metodo == "lstm":
        return P["estimar"] * (500 - P["lstm_desde"] + 1)
    return P["estimar"] * (500 if clase == 0 else 500 - P["onset_train"])


# ------------------------------------------------------------------ lectura

def leer_confusion(rutas) -> pd.DataFrame:
    partes = []
    for ruta in rutas:
        d = pd.read_csv(ruta, dtype={"eta": str})
        if sorted(d.columns) != sorted(COLUMNAS_CONFUSION):
            raise NoSeAnaliza(f"{ruta}: columnas {list(d.columns)}; se esperaban {COLUMNAS_CONFUSION}")
        d["fichero"] = Path(ruta).name
        partes.append(d)
    d = pd.concat(partes, ignore_index=True)
    d["metodo"] = d["metodo"].map(_plano)
    for col, mapa in SINONIMOS.items():
        plano = d[col].map(_plano)
        desconocidos = sorted(set(plano) - set(mapa))
        if desconocidos:
            raise NoSeAnaliza(f"valores de {col} desconocidos: {desconocidos} (se esperan {sorted(set(mapa.values()))})")
        d[col] = plano.map(mapa)
    d["eta"] = d["eta"].astype(str).str.strip()
    for col in ("replica", "submuestreo", "clase_real", "clase_predicha", "n"):
        if not pd.api.types.is_integer_dtype(d[col]):
            raise NoSeAnaliza(f"la columna {col} de la matriz de confusion no es entera")
    return d


def leer_csv(ruta, columnas, que: str) -> pd.DataFrame:
    d = pd.read_csv(ruta)
    if list(d.columns) != columnas:
        raise NoSeAnaliza(f"{ruta} ({que}): columnas {list(d.columns)}; se esperaban {columnas}")
    return d


# ------------------------------------------------------------------ validacion

def validar_confusion(d: pd.DataFrame, P: dict) -> tuple[list[str], list[str]]:
    """(errores, avisos) de las matrices de confusion frente a lo registrado."""
    errores, avisos = [], []
    malos = sorted(set(d.loc[~d["eta"].str.fullmatch(r"\d+\.\d"), "eta"]))
    if malos:
        errores.append(f"eta sin un decimal y punto decimal: {malos[:5]}")
    if (d["n"] < 0).any():
        errores.append("hay celdas con n negativo")
    fuera = d[~d["clase_real"].isin(CLASES) | ~d["clase_predicha"].isin(CLASES)]
    if len(fuera):
        errores.append(f"{len(fuera)} celdas con clases fuera de 0..20")
    clave = ["replica", "metodo", "submuestreo", "particion", "conjunto", "eta"]
    if d.duplicated(clave + ["clase_real", "clase_predicha"]).any():
        errores.append("hay celdas repetidas")
    celdas = d.groupby(clave).size()
    incompletas = celdas[celdas != K * K]
    if len(incompletas):
        errores.append(f"{len(incompletas)} matrices sin sus 441 celdas, p. ej. {incompletas.index[0]}")
    replicas = sorted(d["replica"].unique())
    if replicas != list(range(1, P["R"] + 1)):
        errores.append(f"replicas {replicas}; se esperan 1..{P['R']}")
    hay = set(map(tuple, d[clave].drop_duplicates().itertuples(index=False, name=None)))
    metodos = sorted(set(d["metodo"]))
    for m in [c for c in P["candidatos"] if c not in metodos]:
        avisos.append(f"no hay matrices de {m}: sale del compromiso como desviacion")
    for m in [m for m in metodos if m in P["candidatos"]]:
        faltan = [(r, *e[1:]) for e in matrices_esperadas(P, [m]) for r in range(1, P["R"] + 1)
                  if (r, *e) not in hay]
        if faltan:
            errores.append(f"{m}: faltan {len(faltan)} matrices, p. ej. replica, submuestreo, particion, "
                           f"conjunto, eta = {faltan[0]}")
    for m in ("rf", "knn"):                                   # analisis secundario, descriptivo
        if m in metodos and not any(k[1] == m and k[2] == P["sub_secundario"] for k in hay):
            avisos.append(f"no esta el analisis secundario de {m} (submuestreo {P['sub_secundario']})")
    # n por clase real
    por_clase = d.groupby(clave + ["clase_real"])["n"].sum().reset_index()
    pru = por_clase[por_clase["conjunto"] == PRU]
    esperado = len(_grupo_de_ejemplo(P)) * P["n_por_sim_prueba"]
    mal = pru[pru["n"] != esperado]
    if len(mal):
        errores.append(f"prueba: {len(mal)} clases con n distinto de {esperado} (12 simulaciones x "
                       f"{P['n_por_sim_prueba']} muestras), p. ej. {tuple(mal.iloc[0])}")
    est = por_clase[(por_clase["conjunto"] == EST) & (por_clase["particion"] == SIM)]
    if len(est):
        esperado_est = [n_estimacion_por_clase(m, int(c), P) for m, c in zip(est["metodo"], est["clase_real"])]
        mal = est[est["n"].to_numpy() != np.asarray(esperado_est)]
        if len(mal):
            errores.append(f"estimacion por simulacion: {len(mal)} clases con n distinto del registrado "
                           f"(fila 1, D), p. ej. {tuple(mal.iloc[0])}")
    estm = por_clase[(por_clase["conjunto"] == EST) & (por_clase["particion"] == MUE)]
    if (estm["n"] <= 0).any():
        avisos.append("estimacion por muestra: hay clases sin ninguna muestra")
    return errores, avisos


def _grupo_de_ejemplo(P: dict) -> list[int]:
    grupos = pd.read_csv(P["grupos"], comment="#")
    return grupos.loc[grupos["replica"] == 1, "simulationRun"].tolist()


def validar_predicciones(pred: pd.DataFrame, alarmas: pd.DataFrame | None, conf: pd.DataFrame,
                         P: dict) -> list[str]:
    errores = []
    grupos = pd.read_csv(P["grupos"], comment="#")
    esperado = len(_grupo_de_ejemplo(P)) * K * P["n_por_sim_prueba"]
    if pred.duplicated(["metodo"] + CLAVE).any():
        errores.append("predicciones por muestra repetidas")
    if not pred["sample"].between(P["desde"], P["hasta"]).all():
        errores.append(f"predicciones fuera de las muestras {P['desde']} a {P['hasta']}")
    for (r, m), g in pred.groupby(["replica", "metodo"]):
        if len(g) != esperado:
            errores.append(f"replica {r}, {m}: {len(g)} predicciones; se esperan {esperado}")
        ids = set(grupos.loc[grupos["replica"] == r, "simulationRun"])
        if set(g["simulationRun"]) != ids:
            errores.append(f"replica {r}, {m}: las simulaciones no son las de su grupo de prueba")
        # la misma matriz que su CSV de confusion (prueba, particion por simulacion, eta = 1.0)
        c = conf[(conf["replica"] == r) & (conf["metodo"] == m) & (conf["conjunto"] == PRU)
                 & (conf["particion"] == SIM) & (conf["eta"] == ETA_SIN_RUIDO)
                 & (conf["submuestreo"] == submuestreo_de(m, P))]
        if c.empty:
            errores.append(f"replica {r}, {m}: no hay su matriz de prueba para comparar")
            continue
        desde_pred = np.zeros((K, K), dtype=np.int64)
        np.add.at(desde_pred, (g["faultNumber"].to_numpy(), g["clase_predicha"].to_numpy()), 1)
        if not np.array_equal(desde_pred, matriz(c)):
            errores.append(f"replica {r}, {m}: las predicciones no dan su matriz de confusion")
    if alarmas is not None:
        if alarmas.duplicated(CLAVE).any():
            errores.append("alarmas repetidas")
        claves_a = pd.MultiIndex.from_frame(alarmas[CLAVE])
        for m, g in pred.groupby("metodo"):
            claves_p = pd.MultiIndex.from_frame(g[CLAVE])
            if len(claves_p.difference(claves_a)) or len(claves_a.difference(claves_p)):
                errores.append(f"{m}: la clave del cruce con las alarmas deja filas sin pareja")
    return errores


# ------------------------------------------------------------------ metricas de una matriz

def matriz(celdas: pd.DataFrame) -> np.ndarray:
    M = np.zeros((K, K), dtype=np.int64)
    np.add.at(M, (celdas["clase_real"].to_numpy(), celdas["clase_predicha"].to_numpy()), celdas["n"].to_numpy())
    return M


def f1_por_clase(M: np.ndarray) -> np.ndarray:
    """F1 de cada clase sobre toda la prueba (metrics.diagnosis_metrics): 2tp / (2tp + fp + fn)."""
    tp = np.diag(M).astype(float)
    fp = M.sum(axis=0) - tp
    fn = M.sum(axis=1) - tp
    den = 2 * tp + fp + fn
    return np.divide(2 * tp, den, out=np.full(K, np.nan), where=den > 0)


def metricas_matriz(M: np.ndarray, P: dict) -> dict:
    f1 = f1_por_clase(M)
    clases = [c for c in CLASES if P["incluir_normal"] or c != 0]
    resto = [c for c in clases if c not in P["dificiles"]]
    soporte = M.sum(axis=1)
    recall = np.divide(np.diag(M), soporte, out=np.full(K, np.nan), where=soporte > 0)
    return {"macro_f1": float(np.mean(f1[clases])), "macro_f1_rest": float(np.mean(f1[resto])),
            "macro_f1_hard": float(np.mean(f1[P["dificiles"]])),
            "error_eq3": float(1.0 - np.mean(recall)),            # ec. 3, k = 21
            "f1_normal": float(f1[0]), "far_normal": float(1.0 - recall[0]),
            "f1": f1, "recall": recall}


def tabla_metricas(conf: pd.DataFrame, P: dict) -> pd.DataFrame:
    """Una fila por matriz con sus metricas."""
    clave = ["replica", "metodo", "submuestreo", "particion", "conjunto", "eta"]
    filas = []
    for k, g in conf.groupby(clave, sort=True):
        m = metricas_matriz(matriz(g), P)
        filas.append({**dict(zip(clave, k)), **{c: m[c] for c in (
            "macro_f1", "macro_f1_rest", "macro_f1_hard", "error_eq3", "f1_normal", "far_normal")}})
    return pd.DataFrame(filas)


def _resumen(valores, alpha: float) -> dict:
    v = np.asarray(valores, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return {"n": 0, "hl": np.nan, "ci_low": np.nan, "ci_high": np.nan, "minimo": np.nan, "maximo": np.nan}
    hl = stats.hodges_lehmann(v, ci_level=1.0 - alpha)
    return {"n": int(v.size), "hl": hl["hl_estimate"], "ci_low": hl["ci_low"], "ci_high": hl["ci_high"],
            "minimo": float(v.min()), "maximo": float(v.max())}


# ------------------------------------------------------------------ 1. optimismo y contrastes

def optimismo(met: pd.DataFrame) -> pd.DataFrame:
    base = met[met["eta"] == ETA_SIN_RUIDO]
    clave = ["metodo", "submuestreo", "particion", "replica"]
    est = base[base["conjunto"] == EST].set_index(clave)
    pru = base[base["conjunto"] == PRU].set_index(clave)
    comun = est.index.intersection(pru.index)
    salida = pd.DataFrame(index=comun)
    for c in ("macro_f1", "macro_f1_rest", "macro_f1_hard"):
        salida[f"{c}_estimacion"] = est.loc[comun, c]
        salida[f"{c}_prueba"] = pru.loc[comun, c]
        salida[f"optimismo_{c}"] = salida[f"{c}_estimacion"] - salida[f"{c}_prueba"]
    return salida.reset_index().sort_values(clave).reset_index(drop=True)


def contrastes(met: pd.DataFrame, P: dict) -> pd.DataFrame:
    base = met[(met["eta"] == ETA_SIN_RUIDO)]
    tablas = []
    for nombre, fam in P["familias"].items():
        filas = base[base["metodo"].isin(fam["metodos"]) & base["particion"].isin(fam["particiones"])]
        filas = filas[[s == submuestreo_de(m, P) for m, s in zip(filas["metodo"], filas["submuestreo"])]]
        if filas.empty:
            continue
        t = stats.compare_arms(filas, "macro_f1", "conjunto", PRU, margin=P["delta"], family=(),
                               by=["metodo", "particion"], run_col="replica", alpha=P["alpha"])
        t.insert(0, "familia", nombre)
        t["filas_registradas"] = int(fam["filas"])
        tablas.append(t)
    if not tablas:
        return pd.DataFrame()
    t = pd.concat(tablas, ignore_index=True)
    t["desenlace"] = t["outcome"].map({stats.EFFECT_RELEVANT: "relevante", stats.EFFECT_EQUIVALENT: "equivalente",
                                       stats.EFFECT_INCONCLUSIVE: "inconcluso"}).fillna("no_contrastable")
    return t


def descriptivos_optimismo(opt: pd.DataFrame, P: dict) -> pd.DataFrame:
    filas = []
    for (m, s, part), g in opt.groupby(["metodo", "submuestreo", "particion"]):
        principal = s == submuestreo_de(m, P)
        for metrica, que in (("optimismo_macro_f1", "20 fallos"),
                             ("optimismo_macro_f1_rest", "17 fallos, sin 3, 9 y 15"),
                             ("optimismo_macro_f1_hard", "solo 3, 9 y 15")):
            papel = ("contraste" if principal and metrica == "optimismo_macro_f1" else
                     "parcial, descriptivo" if principal else "analisis secundario, descriptivo")
            filas.append({"metodo": m, "submuestreo": s, "particion": part, "metrica": metrica, "fallos": que,
                          "papel": papel, **_resumen(g[metrica], P["alpha"])})
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ 2. compromiso y clase normal

def compromiso(met: pd.DataFrame, coste: pd.DataFrame | None, cfg: dict, P: dict) -> dict:
    H2 = _modulo("H2_veredicto_deteccion")
    base = met[(met["eta"] == ETA_SIN_RUIDO) & (met["conjunto"] == PRU) & (met["particion"] == SIM)]
    replicas = list(range(1, P["R"] + 1))
    por_unidad = {}
    for m in P["candidatos"]:
        g = base[(base["metodo"] == m) & (base["submuestreo"] == submuestreo_de(m, P))]
        if g.empty:
            continue
        c = np.nan
        if coste is not None and (coste["method"].map(_plano) == m).any():
            c = float(coste.loc[coste["method"].map(_plano) == m, "log10_inferencia_s"].iloc[0])
        por_unidad[m] = {"macro_f1_rest": g.set_index("replica")["macro_f1_rest"].reindex(replicas).to_numpy(float),
                         "log10_inferencia_s": c}
    out = H2.criterio_compromiso(cfg, "diagnostico", por_unidad)
    familia = {c["nombre"]: c["familia"] for c in config.require(cfg, "compromiso.diagnostico.candidatos")}
    filas = []
    for m in P["candidatos"]:
        v = por_unidad.get(m)
        g = base[(base["metodo"] == m) & (base["submuestreo"] == submuestreo_de(m, P))]
        filas.append({"metodo": m, "familia": familia[m],
                      "macro_f1_rest_media": float(np.nanmean(v["macro_f1_rest"])) if v else np.nan,
                      "log10_inferencia_s": v["log10_inferencia_s"] if v else np.nan,
                      "macro_f1_media": float(g["macro_f1"].mean()) if len(g) else np.nan,
                      "f1_normal_media": float(g["f1_normal"].mean()) if len(g) else np.nan,
                      "far_normal_media": float(g["far_normal"].mean()) if len(g) else np.nan,
                      "elegido": m in out["seleccion"], "desviacion": m in out["desviaciones"],
                      "resultado": out["resultado"], "familias_elegidas": ";".join(map(str, out["familias"]))})
    pasos = []
    for p in out["pasos"]:
        b = {"paso": p["paso"], "siguen": ";".join(p["siguen"]), "salen": ";".join(p["salen"]),
             "todos_salian": p["todos_salian"]}
        if not p["pares"]:
            pasos.append({**b, "par": None})
        for par in p["pares"]:
            pasos.append({**b, "par": " - ".join(par["par"]), "n": par["n"], "p": par["p"], "mejor": par["mejor"],
                          "peor": par["peor"], "contrastable": par["contrastable"], "elimina": par.get("elimina")})
    return {"K2_compromiso_diagnostico.csv": pd.DataFrame(filas), "K2_compromiso_pasos.csv": pd.DataFrame(pasos)}


def por_clase(conf: pd.DataFrame, P: dict) -> pd.DataFrame:
    """F1, sensibilidad y precision por clase, por replica, de la prueba (eta = 1.0) de cada metodo y particion."""
    sel = conf[(conf["conjunto"] == PRU) & (conf["eta"] == ETA_SIN_RUIDO)]
    filas = []
    for (r, m, s, part), g in sel.groupby(["replica", "metodo", "submuestreo", "particion"]):
        M = matriz(g)
        f1 = f1_por_clase(M)
        pred = M.sum(axis=0)
        prec = np.divide(np.diag(M), pred, out=np.full(K, np.nan), where=pred > 0)
        rec = np.diag(M) / M.sum(axis=1)
        for c in CLASES:
            filas.append({"replica": r, "metodo": m, "submuestreo": s, "particion": part, "clase": c,
                          "f1": f1[c], "sensibilidad": rec[c], "precision": prec[c]})
    return pd.DataFrame(filas)


def matrices_sumadas(conf: pd.DataFrame) -> pd.DataFrame:
    sel = conf[(conf["conjunto"] == PRU) & (conf["eta"] == ETA_SIN_RUIDO)]
    return (sel.groupby(["metodo", "submuestreo", "particion", "clase_real", "clase_predicha"], as_index=False)["n"]
            .sum())


# ------------------------------------------------------------------ 3. dos etapas

def dos_etapas(pred: pd.DataFrame, alarmas: pd.DataFrame, P: dict) -> dict:
    d = pred.merge(alarmas, on=CLAVE, how="inner", validate="many_to_one")
    filas, por_fallo = [], []
    for variante, col in (("por_muestra", "alarma"), ("racha_causal_3", "alarma_racha3")):
        a = d[col].astype(bool).to_numpy()
        y, p = d["faultNumber"].to_numpy(), d["clase_predicha"].to_numpy()
        final = np.where(a & (p != 0), p, 0)
        t = d[["replica", "metodo", "simulationRun", "faultNumber"]].copy()
        t["alarma"] = a
        t["correcta"] = final == y
        t["cancelada"] = a & (p == 0)
        t["final_no_normal"] = final != 0
        for (r, m), g in t.groupby(["replica", "metodo"]):
            norm, fal = g[g["faultNumber"] == 0], g[g["faultNumber"] != 0]
            fila = {"variante": variante, "replica": r, "metodo": m,
                    "far_sistema": float(norm["final_no_normal"].mean()),
                    "cancelaciones_correctas": int(norm["cancelada"].sum()),
                    "cancelaciones_erroneas": int(fal["cancelada"].sum())}
            tasas, nunca, e2e = [], [], []
            for f, gf in fal.groupby("faultNumber"):
                con_alarma = gf[gf["alarma"]]
                tasa = float(con_alarma["correcta"].mean()) if len(con_alarma) else np.nan
                sims = gf.groupby("simulationRun")["correcta"]
                n_nunca = int((~sims.any()).sum())
                acierto = float(sims.mean().mean())
                tasas.append(tasa)
                e2e.append(acierto)
                nunca.append(n_nunca)
                por_fallo.append({"variante": variante, "replica": r, "metodo": m, "faultNumber": int(f),
                                  "tasa_diagnostico_tras_alarma": tasa, "muestras_con_alarma": int(len(con_alarma)),
                                  "simulaciones_nunca_diagnosticadas": n_nunca,
                                  "simulaciones": int(sims.ngroups),
                                  "fraccion_nunca_diagnosticada": n_nunca / sims.ngroups,
                                  "acierto_extremo_a_extremo": acierto})
            fila["tasa_diagnostico_tras_alarma_macro"] = float(np.nanmean(tasas))
            fila["acierto_extremo_a_extremo_macro"] = float(np.mean(e2e))
            fila["fraccion_nunca_diagnosticada"] = float(np.sum(nunca) / (len(nunca) * fal["simulationRun"].nunique()))
            filas.append(fila)
    rep = pd.DataFrame(filas)
    resumen = []
    for (v, m), g in rep.groupby(["variante", "metodo"]):
        for c in ("far_sistema", "tasa_diagnostico_tras_alarma_macro", "acierto_extremo_a_extremo_macro",
                  "fraccion_nunca_diagnosticada", "cancelaciones_correctas", "cancelaciones_erroneas"):
            resumen.append({"variante": v, "metodo": m, "metrica": c, **_resumen(g[c], P["alpha"])})
    pf = pd.DataFrame(por_fallo)
    pf["dificil"] = pf["faultNumber"].isin(P["dificiles"])
    resumen_f = []
    for (v, m, f), g in pf.groupby(["variante", "metodo", "faultNumber"]):
        for c in ("tasa_diagnostico_tras_alarma", "fraccion_nunca_diagnosticada", "acierto_extremo_a_extremo"):
            resumen_f.append({"variante": v, "metodo": m, "faultNumber": f, "dificil": f in P["dificiles"],
                              "metrica": c, **_resumen(g[c], P["alpha"])})
    return {"K2_dos_etapas_por_replica.csv": rep, "K2_dos_etapas_resumen.csv": pd.DataFrame(resumen),
            "K2_dos_etapas_por_fallo_replica.csv": pf, "K2_dos_etapas_por_fallo.csv": pd.DataFrame(resumen_f)}


def tramo_copiado(ruta: Path | None, P: dict) -> pd.DataFrame | None:
    """copied_after_onset por fallo en las simulaciones de la prueba independiente (descriptivo)."""
    if ruta is None or not Path(ruta).is_file():
        return None
    c = pd.read_csv(ruta)
    ids = set(pd.read_csv(P["grupos"], comment="#")["simulationRun"])
    c = c[c["simulationRun"].isin(ids) & (c["faultNumber"] > 0)]
    return (c.groupby("faultNumber")["copied_after_onset"].agg(["count", "median", "min", "max"])
            .reset_index().rename(columns={"count": "simulaciones"}))


# ------------------------------------------------------------------ 4. robustez

def robustez(met: pd.DataFrame, P: dict) -> dict:
    niveles = P["niveles"]
    etas = [f"{e:.1f}" for e in niveles]
    curvas, indices = [], []
    for m in P["modelos_robustez"]:
        g = met[(met["metodo"] == m) & (met["submuestreo"] == submuestreo_de(m, P)) & (met["particion"] == SIM)
                & (met["conjunto"] == PRU)]
        if g.empty:
            continue
        for nombre, col in (("eq3", "error_eq3"), ("one_minus_macro_f1", None)):
            errores = []
            for e in etas:
                h = g[g["eta"] == e].sort_values("replica")
                errores.append((h[col] if col else 1.0 - h["macro_f1"]).to_numpy(float))
            curva = robustness.robustness_curve(niveles, errores, confidence=P["confianza"])
            curva.insert(0, "metrica", nombre)
            curva.insert(0, "metodo", m)
            curvas.append(curva)
            ind = robustness.robustness_index(niveles, errores, confidence=P["confianza"])
            indices.append({"metodo": m, "metrica": nombre,
                            "papel": "principal" if nombre == "eq3" else "variante declarada", **ind})
    return {"K2_robustez_curvas.csv": pd.concat(curvas, ignore_index=True) if curvas else pd.DataFrame(),
            "K2_robustez_indice.csv": pd.DataFrame(indices)}


# ------------------------------------------------------------------ ejecucion

def analizar(conf, pred, alarmas, coste, cfg, P, ruta_copiado=None) -> dict:
    met = tabla_metricas(conf, P)
    opt = optimismo(met)
    tablas = {"K2_metricas_por_matriz.csv": met, "K2_optimismo_por_replica.csv": opt,
              "K2_contrastes_oe2.csv": contrastes(met, P), "K2_optimismo_descriptivo.csv": descriptivos_optimismo(opt, P),
              "K2_por_clase.csv": por_clase(conf, P), "K2_matrices_sumadas.csv": matrices_sumadas(conf)}
    if coste is not None:
        tablas.update(compromiso(met, coste, cfg, P))
    if pred is not None and alarmas is not None:
        tablas.update(dos_etapas(pred, alarmas, P))
    cop = tramo_copiado(ruta_copiado, P)
    if cop is not None:
        tablas["K2_tramo_copiado_por_fallo.csv"] = cop
    tablas.update(robustez(met, P))
    return tablas


def _argumentos(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--confusion", nargs="+", required=True, help="CSV de matrices de confusion en formato largo")
    p.add_argument("--predicciones", nargs="+", default=None, help=".csv.gz de prediccion por muestra")
    p.add_argument("--alarmas", default=None, help=f"alarmas de K1 (por defecto {ALARMAS_DEFECTO.as_posix()})")
    p.add_argument("--coste", default=None, help="CSV con method y log10_inferencia_s (maquina de referencia)")
    p.add_argument("--tramo-copiado", default=None, help=f"por defecto {COPIADO_DEFECTO.as_posix()}")
    p.add_argument("--out", default=None, help=f"carpeta de salida (por defecto {SALIDA_DEFECTO.as_posix()})")
    p.add_argument("--solo-validar", action="store_true", help="solo valida las entradas (no escribe nada)")
    p.add_argument("--ensayo", action="store_true", help="solo pruebas: no mira git y no escribe en results/summary")
    return p.parse_args(argv)


def ejecutar(argv=None) -> int:
    args = _argumentos(argv)
    cfg, info_cfg = config.load_baseline(str(YAML_PROTOCOLO), with_info=True)
    out = Path(args.out) if args.out else SALIDA_DEFECTO
    try:
        P = parametros(cfg)
        conf = leer_confusion(args.confusion)
        errores, avisos = validar_confusion(conf, P)
        pred = alarmas = None
        if args.predicciones:
            pred = pd.concat([leer_csv(r, COLUMNAS_PREDICCION, "prediccion por muestra") for r in args.predicciones],
                             ignore_index=True)
            pred["metodo"] = pred["metodo"].map(_plano)
            ruta_al = Path(args.alarmas) if args.alarmas else ALARMAS_DEFECTO
            if ruta_al.is_file():
                alarmas = leer_csv(ruta_al, COLUMNAS_ALARMAS, "alarmas de K1")
            else:
                avisos.append(f"no esta {ruta_al}: sin el brazo de dos etapas")
            errores += validar_predicciones(pred, alarmas, conf, P)
        for a in avisos:
            print(f"AVISO: {a}", file=sys.stderr)
        if errores:
            raise NoSeAnaliza("las entradas no son lo registrado:\n  - " + "\n  - ".join(errores))
        if args.solo_validar:
            print(f"K2: entradas validas ({conf.groupby(['replica', 'metodo', 'submuestreo', 'particion', 'conjunto', 'eta']).ngroups} matrices"
                  + (f", {len(pred)} predicciones" if pred is not None else "") + ")")
            return 0
        if args.ensayo:
            destino = out.resolve()
            if destino == SALIDA_DEFECTO.resolve() or SALIDA_DEFECTO.resolve() in destino.parents:
                raise NoSeAnaliza("un ensayo no escribe en results/summary/K2")
        else:
            H1 = _modulo("H1_deteccion_confirmatoria")
            H1.comprobar_paquete()
            try:
                H1.comprobar_git([YAML_PROTOCOLO, RAIZ / "docs" / "decisiones.md", Path(__file__).resolve(),
                                  RAIZ / "experiments" / "H2_veredicto_deteccion.py", RAIZ / "tfmfdd", P["grupos"]])
            except H1.NoSeEjecuta as exc:
                raise NoSeAnaliza(str(exc)) from None
            if out.exists() and any(out.glob("K2_*.csv")):
                raise NoSeAnaliza(f"{out} ya tiene salidas de K2: no se sobrescriben")
        coste = pd.read_csv(args.coste) if args.coste else None
        if coste is None:
            print("AVISO: sin --coste no se aplica el compromiso del diagnostico (falta el paso del coste).",
                  file=sys.stderr)
        contexto = provenance.run_context(__file__)
        ruta_cop = Path(args.tramo_copiado) if args.tramo_copiado else COPIADO_DEFECTO
        tablas = analizar(conf, pred, alarmas, coste, cfg, P, ruta_cop)
    except (NoSeAnaliza, KeyError, OSError) as exc:
        print(f"K2 no analiza: {exc}", file=sys.stderr)
        return 2
    entradas = {f"confusion_{i}": {"path": str(r), "sha256": provenance.file_sha256(r, text=True)}
                for i, r in enumerate(args.confusion)}
    for i, r in enumerate(args.predicciones or []):
        entradas[f"predicciones_{i}"] = {"path": str(r), "sha256": provenance.file_sha256(r)}
    for nombre, ruta in (("alarmas", args.alarmas or (ALARMAS_DEFECTO if alarmas is not None else None)),
                         ("coste", args.coste)):
        if ruta:
            entradas[nombre] = {"path": str(ruta), "sha256": provenance.file_sha256(ruta)}
    out.mkdir(parents=True, exist_ok=True)
    for nombre, tabla in tablas.items():
        tabla.to_csv(out / nombre, index=False)
        provenance.write_provenance(out / nombre, config=cfg, config_files=[info_cfg], script=__file__,
                                    **contexto, extra={"entradas": entradas, "ensayo": bool(args.ensayo)})
    c = tablas["K2_contrastes_oe2.csv"]
    if not c.empty:
        print("Contrastes del OE2 (optimismo = estimacion - prueba, delta = "
              f"{P['delta']}): " + "; ".join(f"{r.familia}/{r.metodo}/{r.particion}: {r.desenlace}"
                                              for r in c.itertuples()))
    if "K2_compromiso_diagnostico.csv" in tablas:
        comp = tablas["K2_compromiso_diagnostico.csv"]
        print(f"Compromiso del diagnostico: {comp['resultado'].iloc[0]}; elegidos: "
              f"{', '.join(comp.loc[comp['elegido'], 'metodo']) or 'ninguno'}")
    print(f"Guardado en {out} ({len(tablas)} tablas, con su .provenance.json)" + (" [ENSAYO]" if args.ensayo else ""))
    return 0


def main(argv=None) -> None:
    sys.exit(ejecutar(argv))


if __name__ == "__main__":
    main()
