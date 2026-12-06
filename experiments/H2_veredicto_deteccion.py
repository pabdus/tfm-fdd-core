"""H2 - Analisis confirmatorio de deteccion: hipotesis, factor 1 y mejor compromiso.

Lee el CSV por simulacion de experiments/H1_deteccion_confirmatoria.py y saca,
con las reglas del prerregistro (configs/baseline.yaml) y sin ningun valor
tecleado, las tres cosas que se deciden con esas ejecuciones:

1. La hipotesis (memoria, parrafos 349 y 368; hipotesis.*). La unidad es la
   replica (hipotesis.unidad_replica): en cada replica, la ventaja por
   simulacion de stats.paired_advantage dentro de su grupo, en
   hipotesis.metrica_ventaja (exceso_far_gemela) y con hipotesis.mayor_es_mejor,
   y su media; non_superiority_test sobre las R medias frente a
   contrastes.delta.fdr. El suelo (deteccion.suelo): detects_above_far sobre
   las R medias de fdr y de far_gemela, con deteccion.suelo.margen. Familia:
   hipotesis.metodos frente a hipotesis.baselines en fallos_dificiles (doce),
   con los controles de hipotesis.fallos_control (dieciseis), y el veredicto
   de stats.hypothesis_verdict(..., methods=stats.declared_methods(cfg)). La
   condicion de la ventaja publicada (fila comparadora de
   hipotesis.tabla_ventajas_publicadas), con published_advantage_test sobre
   las medias de replica, solo como informacion. Ademas, el veredicto con los
   margenes de deteccion.suelo.margen_sensibilidad (tabla aparte, fuera del
   veredicto) y el analisis secundario de baselines_secundarios (los mismos
   contrastes, Holm por estadistico, solo para leer).
2. El factor 1 (ablaciones.*): la FAR realizada en test_fault00 del brazo en
   muestra frente al limpio, con stats.compare_arms(..., replicate_col="replica",
   unit="replicate", family=()), margen contrastes.delta.far: cinco contrastes
   (PCA y DPCA con T2 y SPE, y el KPCA con su SPE si esta en
   hipotesis.metodos; si una adenda lo saca, cuatro). Los brazos secundarios, la
   regla T2 o SPE y la FDR y el exceso, exploratorios: cada uno su propia
   familia (sin Holm entre ellos), en la misma tabla con familia =
   "exploratoria".
3. El mejor compromiso de deteccion (compromiso.deteccion), con la regla
   "frente a cualquiera con Holm" que hasta ahora aplicaba
   tests/test_decisiones_26_29oct.py (la prueba comprueba que esta funcion y
   aquella dan lo mismo). Por replica: la FAR media en test_fault00; el
   exceso medio en los 17 fallos sin fallos_dificiles; la mediana en esos 17
   de la mediana censurada del retardo de cada fallo
   (deteccion.mediana_retardo; 800 muestras si no se alcanza); y, por metodo,
   log10_inferencia_s de C1_coste_detectores.csv. El brazo de sensibilidad del
   KPCA, el T2 y la regla T2 o SPE de PCA y DPCA (solo en la figura) y los
   fallos 3, 9 y 15 van aparte, descriptivos, con la FDR a FAR igualada de H1.
4. Descriptivo, fuera de toda decision: la prueba de signo sobre las ventajas
   de replica menos delta (sensibilidad a la simetria que supone el Wilcoxon)
   y la dispersion entre replicas (media, desviacion, minimo y maximo de las
   medias de replica, y la varianza entre replicas por ANOVA de un factor
   aleatorio) de cada ventaja de la familia y los controles y del exceso de
   cada metodo en cada fallo.

Salidas, en --out (por defecto results/summary), cada una con su
.provenance.json (que guarda la SHA-256 del CSV de H1):
  H2_hipotesis.csv              tabla de hypothesis_verdict, una fila por
                                comparacion y control, por margen del suelo
  H2_hipotesis_veredicto.csv    el veredicto con cada margen (principal = el
                                de deteccion.suelo.margen) y su explicacion
  H2_hipotesis_publicada.csv    published_advantage_test, fila comparadora
  H2_hipotesis_secundaria.csv   el analisis secundario
  H2_replicas.csv               las medias por replica (dispersion entre replicas)
  H2_factor1.csv                compare_arms, principal y exploratorio
  H2_compromiso_deteccion.csv   medias por candidato, seleccion, desviaciones
  H2_compromiso_pasos.csv       cada paso y cada par del criterio
  H2_compromiso_por_replica.csv las metricas del criterio por replica (tambien
                                el brazo de sensibilidad del KPCA y 3, 9 y 15)
  H2_sensibilidad_min_fdr.csv   protocolo.min_fdr_sensibilidad: mediana del
                                retardo por fallo con cada umbral
  H2_sensibilidad_min_fdr_compromiso.csv  el orden del compromiso con cada umbral
  H2_descriptiva.csv            metrics.aggregate por detector, brazo y fallo
                                (con la PR-AUC de deteccion.pr_auc_conjunto)
  H2_tramo_copiado.csv          copied_after_onset por fallo
  H2_hipotesis_signo.csv        la prueba de signo, por comparacion de la familia
  H2_dispersion_replicas.csv    la dispersion entre replicas

Las comparaciones sin fila comparadora (las del KPCA y las del autoencoder
frente a DPCA) salen en H2_hipotesis_publicada.csv como "sin fila
comparadora". En el factor 1, el retardo exploratorio usa la metrica por
replica del compromiso con contrastes.delta.retardo_muestras como margen.

El analisis que cuenta (sin --ensayo) se niega si la configuracion no es
configs/baseline.yaml del repositorio, si sus reglas (las claves de
CLAVES_REGLAS de H1, no el yaml entero: una adenda de otro bloque no lo
impide) no son las mismas con que corrio H1, si el codigo (tfmfdd, H1, P1 e
I0) no es el mismo con que corrio H1 (codigo_sha256), si este script no es el
que habia cuando empezo H1 (codigo_h2_sha256), si tfmfdd no se importa del
repositorio, si el coste no es results/summary/C1_coste_detectores.csv con la
misma SHA-256 que guardo H1, o si el yaml, la tabla de ventajas, C1, tfmfdd, H1
o este script no estan confirmados en git. Si un candidato no lineal fallo en
todas las replicas, sus contrastes salen "no contrastable" y cuentan en Holm
con p = 1.

Uso (PowerShell):
    python experiments/H2_veredicto_deteccion.py
    python experiments/H2_veredicto_deteccion.py --runs results/raw/H1/H1_deteccion_runs.csv
"""

from __future__ import annotations

import argparse
import itertools
import operator
import sys
import warnings
from pathlib import Path

import importlib.util

import numpy as np
import pandas as pd

from tfmfdd import config, data, metrics, provenance, stats

RAIZ = Path(__file__).resolve().parents[1]
RUNS_DEFECTO = RAIZ / "results" / "raw" / "H1" / "H1_deteccion_runs.csv"
COSTE_DEFECTO = RAIZ / "results" / "summary" / "C1_coste_detectores.csv"
SALIDA_DEFECTO = RAIZ / "results" / "summary"
YAML_PROTOCOLO = RAIZ / "configs" / "baseline.yaml"
LIMPIO = "limpio"
EN_MUESTRA = "en_muestra"
#: los nombres de H1 para los detectores fuera de hipotesis.baselines
METODO_KPCA = "kpca"
METODO_AE = "ae"
METODO_KPCA_SENS = "kpca_sensibilidad"
#: la fila comparadora (Diallo et al., 2025: AE frente a PCA con SPE) es la del autoencoder
#: frente al baseline "pca" (hipotesis.baselines, el SPE). Se comprueba en el texto de la fila.
COMPARADORA = ("ae", "pca")
OPERADORES = {"<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt}
AGREGADOS = {"media": "mean"}

SALIDAS = ("H2_hipotesis.csv", "H2_hipotesis_veredicto.csv", "H2_hipotesis_publicada.csv",
           "H2_hipotesis_secundaria.csv", "H2_replicas.csv", "H2_factor1.csv", "H2_compromiso_deteccion.csv",
           "H2_compromiso_pasos.csv", "H2_compromiso_por_replica.csv", "H2_sensibilidad_min_fdr.csv",
           "H2_sensibilidad_min_fdr_compromiso.csv", "H2_descriptiva.csv", "H2_tramo_copiado.csv",
           "H2_hipotesis_signo.csv", "H2_dispersion_replicas.csv", "H2_sensibilidad_lyu.csv")
SIN_COMPARADORA = "sin fila comparadora"


class NoSeAnaliza(RuntimeError):
    pass


def _h1():
    """H1 como modulo: H2 usa su huella de las reglas (CLAVES_REGLAS) y su comprobacion del paquete."""
    ruta = Path(__file__).resolve().parent / "H1_deteccion_confirmatoria.py"
    spec = importlib.util.spec_from_file_location("H1_deteccion_confirmatoria", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


# ---------------------------------------------------------------- hipotesis

def _agregado(cfg) -> str:
    a = config.require(cfg, "hipotesis.unidad_replica.agregado")
    if a not in AGREGADOS:
        raise NoSeAnaliza(f"hipotesis.unidad_replica.agregado = {a!r}: solo se conoce {sorted(AGREGADOS)}")
    return AGREGADOS[a]


def ventaja_por_replica(limpio: pd.DataFrame, cfg, metodo: str, baseline: str, fallo: int) -> np.ndarray:
    """paired_advantage dentro del grupo de cada replica y su agregado: R valores, en orden de replica.

    Una replica en la que el metodo no se ejecuto (fallo al ajustarse: desviacion de H1) da NaN, que
    los contrastes cuentan como unidad no valida.
    """
    metrica = config.require(cfg, "hipotesis.metrica_ventaja")
    mayor = config.require(cfg, "hipotesis.mayor_es_mejor")
    agr = _agregado(cfg)
    valores = []
    for _, g in limpio[limpio["faultNumber"] == fallo].groupby("replica", sort=True):
        if not {metodo, baseline} <= set(g["method"]):
            valores.append(np.nan)
            continue
        valores.append(stats.paired_advantage(g, metrica, metodo, baseline, higher_is_better=mayor,
                                              fault=fallo).agg(agr))
    return np.asarray(valores, dtype=float)


def medias_replica(limpio: pd.DataFrame, cfg, metodo: str, fallo: int) -> pd.DataFrame:
    """Medias por replica de fdr y far_gemela (las simulaciones con las dos), en orden de replica."""
    celda = limpio[(limpio["method"] == metodo) & (limpio["faultNumber"] == fallo)].dropna(
        subset=["fdr", "far_gemela"])
    return celda.groupby("replica", sort=True)[["fdr", "far_gemela"]].agg(_agregado(cfg))


def detecta(limpio, cfg, metodo, fallo, margen) -> dict:
    m = medias_replica(limpio, cfg, metodo, fallo)
    return stats.detects_above_far(m["fdr"].to_numpy(), m["far_gemela"].to_numpy(), margin=margen,
                                   alpha=config.require(cfg, "deteccion.suelo.alpha"))


def familia_y_controles(limpio: pd.DataFrame, cfg, margen: float, baselines=None):
    metodos = stats.declared_methods(cfg)
    baselines = baselines or [b["nombre"] for b in config.require(cfg, "hipotesis.baselines")]
    fallos = list(config.require(cfg, "fallos_dificiles"))
    controles = list(config.require(cfg, "hipotesis.fallos_control.fallos"))
    familia, ctrl = [], []
    for lista, destino in ((fallos, familia), (controles, ctrl)):
        for f in lista:
            for m in metodos:
                for b in baselines:
                    destino.append({"fault": f, "method": m, "baseline": b,
                                    "advantage": ventaja_por_replica(limpio, cfg, m, b, f),
                                    "detects_method": detecta(limpio, cfg, m, f, margen),
                                    "detects_baseline": detecta(limpio, cfg, b, f, margen)})
    return familia, ctrl


def componente_varianza(valores, grupos) -> dict:
    """La varianza entre replicas por el ANOVA de un factor aleatorio (momentos, desequilibrado).

    sd_entre^2 = max(0, (CM_entre - CM_dentro) / n0), con n0 = (N - sum(n_r^2) / N) / (R - 1).
    Descriptivo: dice cuanto del ruido de una media de replica viene de la replica (sus normales
    de ajuste y su grupo) y cuanto de las simulaciones dentro de ella.
    """
    v = pd.DataFrame({"v": np.asarray(valores, dtype=float), "g": np.asarray(grupos)}).dropna()
    n_r = v.groupby("g")["v"].size()
    R, N = int(n_r.size), int(n_r.sum())
    if R < 2 or N <= R:
        return {"sd_entre_replicas": np.nan, "sd_dentro_replicas": np.nan, "fraccion_entre": np.nan}
    medias = v.groupby("g")["v"].mean()
    gran = float(v["v"].mean())
    cm_entre = float((n_r * (medias - gran) ** 2).sum()) / (R - 1)
    cm_dentro = float(((v["v"] - v["g"].map(medias)) ** 2).sum()) / (N - R)
    n0 = (N - float((n_r ** 2).sum()) / N) / (R - 1)
    s2 = max(0.0, (cm_entre - cm_dentro) / n0)
    total = s2 + cm_dentro
    return {"sd_entre_replicas": float(np.sqrt(s2)), "sd_dentro_replicas": float(np.sqrt(cm_dentro)),
            "fraccion_entre": float(s2 / total) if total > 0 else np.nan}


def _resumen_replicas(medias) -> dict:
    m = np.asarray(medias, dtype=float)
    m = m[~np.isnan(m)]
    return {"n_replicas": int(m.size), "media": float(m.mean()) if m.size else np.nan,
            "sd_medias_replica": float(m.std(ddof=1)) if m.size > 1 else np.nan,
            "min": float(m.min()) if m.size else np.nan, "max": float(m.max()) if m.size else np.nan}


def dispersion_replicas(limpio: pd.DataFrame, cfg) -> pd.DataFrame:
    """Lo que varia de una replica a otra (descriptivo): la ventaja de cada comparacion de la familia
    y de los controles, y el exceso sobre la FAR de cada metodo en cada fallo."""
    metrica = config.require(cfg, "hipotesis.metrica_ventaja")
    mayor = config.require(cfg, "hipotesis.mayor_es_mejor")
    agr = _agregado(cfg)
    baselines = [b["nombre"] for b in config.require(cfg, "hipotesis.baselines")]
    fallos = list(config.require(cfg, "fallos_dificiles"))
    controles = list(config.require(cfg, "hipotesis.fallos_control.fallos"))
    filas = []
    for papel, lista in (("familia", fallos), ("control", controles)):
        for f in lista:
            for m in stats.declared_methods(cfg):
                for b in baselines:
                    por_sim, grupos, medias = [], [], []
                    for r, g in limpio[limpio["faultNumber"] == f].groupby("replica", sort=True):
                        if not {m, b} <= set(g["method"]):
                            medias.append(np.nan)
                            continue
                        v = stats.paired_advantage(g, metrica, m, b, higher_is_better=mayor, fault=f)
                        por_sim.extend(v.to_numpy(float))
                        grupos.extend([r] * len(v))
                        medias.append(v.agg(agr))
                    filas.append({"que": "ventaja", "papel": papel, "faultNumber": f, "method": m, "baseline": b,
                                  "metric": metrica, **_resumen_replicas(medias),
                                  **componente_varianza(por_sim, grupos)})
    con_fallo = limpio[limpio["faultNumber"] > 0].dropna(subset=["exceso_far_gemela"])
    for (m, f), g in con_fallo.groupby(["method", "faultNumber"], sort=True):
        medias = g.groupby("replica", sort=True)["exceso_far_gemela"].agg(agr)
        filas.append({"que": "exceso_far_gemela", "papel": "descriptivo", "faultNumber": int(f), "method": m,
                      "baseline": None, "metric": "exceso_far_gemela", **_resumen_replicas(medias),
                      **componente_varianza(g["exceso_far_gemela"], g["replica"])})
    return pd.DataFrame(filas)


def prueba_signo(limpio: pd.DataFrame, cfg) -> pd.DataFrame:
    """La sensibilidad declarada a la simetria del Wilcoxon (fila del viernes): la prueba de signo
    sobre las R ventajas de replica menos delta. p_signo_apoya (alternativa "less": la ventaja esta
    por debajo de delta) y p_signo_relevante ("greater"), con Holm en la familia para la segunda,
    como en el veredicto. Los ceros (ventaja igual a delta) no cuentan. Descriptivo: el veredicto es
    el de H2_hipotesis_veredicto.csv."""
    from scipy.stats import binomtest
    alpha = config.require(cfg, "contrastes.alpha_contrastes")
    delta = float(config.require(cfg, "contrastes.delta.fdr"))
    familia, _ = familia_y_controles(limpio, cfg, config.require(cfg, "deteccion.suelo.margen"))
    filas = []
    for c in familia:
        d = np.round(np.asarray(c["advantage"], dtype=float) - delta, 10)
        d = d[~np.isnan(d) & (d != 0)]
        k, n = int((d > 0).sum()), int(d.size)
        apoya = binomtest(k, n, 0.5, alternative="less").pvalue if n else 1.0
        relevante = binomtest(k, n, 0.5, alternative="greater").pvalue if n else 1.0
        filas.append({"fault": c["fault"], "method": c["method"], "baseline": c["baseline"], "n": n,
                      "por_encima_de_delta": k, "p_signo_apoya": float(apoya),
                      "p_signo_relevante": float(relevante),
                      "detects_method": c["detects_method"]["detects_above_far"],
                      "detects_baseline": c["detects_baseline"]["detects_above_far"]})
    t = pd.DataFrame(filas)
    holm = stats.holm_correction(t["p_signo_relevante"].tolist(), alpha=alpha)
    t["p_signo_relevante_holm"] = holm["p_adjusted"]
    t["relevante_tras_holm"] = holm["significant"]
    t["por_debajo_de_delta"] = t["p_signo_apoya"] <= alpha
    t["familia_m"] = len(t)
    t["todas_por_debajo_de_delta"] = bool(t["por_debajo_de_delta"].all())
    t["alguna_relevante"] = bool(t["relevante_tras_holm"].any())
    t["nota"] = ("prueba de signo, descriptiva: sin el suelo, los controles ni la condicion publicada; "
                 "el veredicto es el de H2_hipotesis_veredicto.csv")
    return t


def publicadas(limpio: pd.DataFrame, cfg) -> list[dict]:
    """published_advantage_test de la fila comparadora en cada fallo, sobre las medias de replica."""
    ruta = RAIZ / config.require(cfg, "hipotesis.tabla_ventajas_publicadas")
    tabla = pd.read_csv(ruta, comment="#")
    comp = tabla[tabla["papel_349"] == "comparadora"]
    if comp.empty:
        raise NoSeAnaliza(f"{ruta} no tiene fila comparadora (papel_349)")
    metrica = config.require(cfg, "hipotesis.metrica_ventaja")
    salida = []
    for _, fila in comp.iterrows():
        if not (str(fila["method"]).upper().startswith("AE") and str(fila["baseline"]).upper().startswith("PCA")):
            raise NoSeAnaliza(f"la fila comparadora no es AE frente a PCA: {fila['method']} / {fila['baseline']}")
        ventaja = ventaja_por_replica(limpio, cfg, *COMPARADORA, int(fila["fault"]))
        r = stats.published_advantage_test(ventaja, fila, metric=metrica,
                                           alpha=config.require(cfg, "contrastes.alpha_contrastes"))
        salida.append({"fault": int(fila["fault"]), "method_ours": COMPARADORA[0], "baseline_ours": COMPARADORA[1],
                       "verified": fila.get("verified"), **r})
    return salida


def sin_comparadora(cfg, pub: list[dict]) -> list[dict]:
    """Las comparaciones de la familia sin fila comparadora (las seis del KPCA, adenda del 2026-11-19, y
    las del autoencoder frente a DPCA): se reportan asi, sin contraste, como pide el yaml."""
    con = {(p["fault"], p["method_ours"], p["baseline_ours"]) for p in pub}
    filas = []
    for f in config.require(cfg, "fallos_dificiles"):
        for m in stats.declared_methods(cfg):
            for b in [x["nombre"] for x in config.require(cfg, "hipotesis.baselines")]:
                if (f, m, b) not in con:
                    filas.append({"fault": f, "method_ours": m, "baseline_ours": b, "outcome": SIN_COMPARADORA,
                                  "note": "hipotesis.tabla_ventajas_publicadas no tiene fila comparadora para esta "
                                          "comparacion: se reporta sin ella (adenda del 2026-11-19)"})
    return filas


def hipotesis(limpio: pd.DataFrame, cfg) -> dict:
    """El veredicto con el margen del suelo y con los de sensibilidad, la publicada y la secundaria."""
    alpha = config.require(cfg, "contrastes.alpha_contrastes")
    delta = config.require(cfg, "contrastes.delta.fdr")
    metodos = stats.declared_methods(cfg)
    margen = config.require(cfg, "deteccion.suelo.margen")
    pub = publicadas(limpio, cfg)
    tablas, veredictos = [], []
    for mg, principal in [(margen, True)] + [(float(x), False)
                                              for x in config.require(cfg, "deteccion.suelo.margen_sensibilidad")]:
        familia, ctrl = familia_y_controles(limpio, cfg, mg)
        out = stats.hypothesis_verdict(familia, delta=delta, alpha=alpha, controls=ctrl,
                                       published=pub if principal else None, methods=metodos)
        t = out["table"].copy()
        t.insert(0, "margen_suelo", mg)
        t.insert(1, "principal", principal)
        tablas.append(t)
        veredictos.append({"margen_suelo": mg, "principal": principal, "verdict": out["verdict"], "m": out["m"],
                           "declared_family": out["declared_family"],
                           "published_condition": out["published_condition"],
                           "n_min_refute": out["n_min_refute"], "n_min_support": out["n_min_support"],
                           "delta": delta, "alpha": alpha, "explanation": out["explanation"]})
    # Analisis secundario: los mismos contrastes con los baselines de otro estadistico, Holm por bloque.
    sec = config.require(cfg, "hipotesis.baselines_secundarios")
    if sec.get("holm") != "por_estadistico":
        raise NoSeAnaliza(f"baselines_secundarios.holm = {sec.get('holm')!r}: solo se conoce por_estadistico")
    filas_sec = []
    for est in sorted({b["estadistico"] for b in sec["baselines"]}):
        bases = [b["nombre"] for b in sec["baselines"] if b["estadistico"] == est]
        familia, _ = familia_y_controles(limpio, cfg, margen, baselines=bases)
        bloque = []
        for c in familia:
            t = stats.non_superiority_test(c["advantage"], delta, alpha)
            bloque.append({"statistic": est, "fault": c["fault"], "method": c["method"], "baseline": c["baseline"],
                           **{k: t[k] for k in ("n", "hl_estimate", "ci_low", "ci_high", "ci_level", "p_below_delta",
                                                "p_above_delta", "outcome")},
                           "detects_method": c["detects_method"]["detects_above_far"],
                           "detects_baseline": c["detects_baseline"]["detects_above_far"]})
        holm = stats.holm_correction([1.0 if not np.isfinite(b["p_above_delta"]) else b["p_above_delta"]
                                      for b in bloque], alpha=alpha)
        for b, padj, sig in zip(bloque, holm["p_adjusted"], holm["significant"]):
            b.update({"p_above_delta_holm": float(padj), "relevante_tras_holm": bool(sig), "familia_m": len(bloque)})
        filas_sec.extend(bloque)
    return {"tabla": pd.concat(tablas, ignore_index=True), "veredictos": pd.DataFrame(veredictos),
            "publicada": pd.DataFrame(pub + sin_comparadora(cfg, pub)), "secundaria": pd.DataFrame(filas_sec)}


def tabla_replicas(limpio: pd.DataFrame, cfg) -> pd.DataFrame:
    cols = ["fdr", "far_gemela", "exceso_far_gemela", "fdr_far_igualada", "pr_auc"]
    con_fallo = limpio[limpio["faultNumber"] > 0]
    t = con_fallo.groupby(["method", "faultNumber", "replica"], sort=True)[cols].agg(_agregado(cfg))
    t["n_sims"] = con_fallo.groupby(["method", "faultNumber", "replica"], sort=True).size()
    return t.reset_index()


# ------------------------------------------------------------------ factor 1

def factor1(runs: pd.DataFrame, cfg) -> pd.DataFrame:
    """compare_arms del brazo en muestra frente al limpio en la FAR (cinco, Holm) y lo exploratorio."""
    if config.require(cfg, "ablaciones.metrica_principal.factor1") != "far":
        raise NoSeAnaliza("ablaciones.metrica_principal.factor1: este script solo conoce far")
    if config.require(cfg, "ablaciones.regla_equivalencia") != "effect_test":
        raise NoSeAnaliza("ablaciones.regla_equivalencia: este script solo conoce effect_test")
    alpha = config.require(cfg, "contrastes.alpha_contrastes")
    margen_far = config.require(cfg, "contrastes.delta.far")
    estadisticos = list(config.require(cfg, "ablaciones.brazos_factor1.estadisticos"))
    lineales = (config.require(cfg, "hipotesis.baselines")
                + config.require(cfg, "hipotesis.baselines_secundarios.baselines"))
    principales = [b["nombre"] for b in lineales if b["estadistico"] in estadisticos]
    if METODO_KPCA in stats.declared_methods(cfg):       # adenda del 2026-11-19: el KPCA, si esta en la hipotesis
        principales.append(METODO_KPCA)
    exploratorios = [b["nombre"] for b in lineales if b["estadistico"] not in estadisticos]
    normales = runs[(runs["faultNumber"] == 0) & runs["method"].isin(principales + exploratorios)]
    comun = dict(arm_col="arm", clean=LIMPIO, run_col="simulationRun", replicate_col="replica",
                 unit="replicate", alpha=alpha)
    principal = normales[normales["method"].isin(principales) & normales["arm"].isin([LIMPIO, EN_MUESTRA])]
    ausentes = sorted(set(principales) - set(principal["method"]))
    lineales_presentes = [m for m in principales if m != METODO_KPCA]
    if set(ausentes) & set(lineales_presentes):
        raise NoSeAnaliza(f"faltan detectores lineales del factor 1 en el CSV de H1: {ausentes}")
    if ausentes:
        # Un candidato que fallo en todas las replicas (desviacion de H1) sigue en la familia declarada:
        # sus filas con FAR NaN salen "no contrastable" y cuentan en Holm con p = 1 (m sigue siendo el
        # declarado).
        plantilla = principal[principal["method"] == lineales_presentes[0]]
        principal = pd.concat([principal] + [plantilla.assign(method=m, far=np.nan) for m in ausentes],
                              ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", stats.LowPowerWarning)
        t1 = stats.compare_arms(principal, "far", margin=margen_far, family=(), by=("method",), **comun)
        t1.insert(0, "familia", "principal")
        # Todo menos el brazo principal de los cinco: sus secundarios frente a su limpio, y la regla
        # T2 o SPE con todos sus brazos.
        expl = normales[~(normales["method"].isin(principales) & (normales["arm"] == EN_MUESTRA))]
        t2 =stats.compare_arms(expl, "far", margin=margen_far, family=("method", "arm"), by=("method",), **comun)
        t2.insert(0, "familia", "exploratoria")
        delta_fdr = config.require(cfg, "contrastes.delta.fdr")
        con_fallo = runs[(runs["faultNumber"] > 0) & runs["method"].isin(principales + exploratorios)]
        t3 = stats.compare_arms(con_fallo, ["fdr", "exceso_far_gemela"], margin={"fdr": delta_fdr,
                                "exceso_far_gemela": delta_fdr}, family=("method", "faultNumber", "metric", "arm"),
                                by=("method", "faultNumber"), **comun)
        t3.insert(0, "familia", "exploratoria")
        # El retardo, exploratorio, con la metrica por replica del compromiso (mediana en los 17 fallos
        # de la mediana censurada de cada fallo) y su delta como margen.
        filas = []
        for (m, brazo), g in con_fallo.groupby(["method", "arm"]):
            for rep_, v in retardo_por_replica(g, cfg, _fallos_orden(cfg)).items():
                filas.append({"method": m, "arm": brazo, "replica": rep_, "retardo": v})
        t4 = stats.compare_arms(pd.DataFrame(filas), "retardo", arm_col="arm", clean=LIMPIO, run_col="replica",
                                margin=config.require(cfg, "contrastes.delta.retardo_muestras"),
                                family=("method", "arm"), by=("method",), alpha=alpha)
        t4.insert(0, "familia", "exploratoria")
        t_ae = factor1_autoencoder(runs, cfg, comun, margen_far, delta_fdr, alpha)
    return pd.concat([t1, t2, t3, t4, t_ae], ignore_index=True)


def factor1_autoencoder(runs: pd.DataFrame, cfg, comun: dict, margen_far: float, delta_fdr: float,
                        alpha: float) -> pd.DataFrame:
    """El autoencoder en el factor 1 (ablaciones.brazos_factor1_ae, fila del 2026-12-06): en_muestra frente
    a limpio en la FAR, en una familia propia (m = 1); sus secundarios, exploratorios; el umbral de Lyu
    (lyu_p98_65), descriptivo. Si el autoencoder no se ejecuto en ninguna replica, su contraste sale
    "no contrastable" (p = 1)."""
    bae = config.require(cfg, "ablaciones.brazos_factor1_ae")
    descriptivos = list(bae.get("descriptivos") or [])
    ae = runs[runs["method"] == METODO_AE]
    normales = ae[ae["faultNumber"] == 0]
    principal = normales[normales["arm"].isin([LIMPIO, EN_MUESTRA])]
    if principal.empty:
        base = runs[(runs["faultNumber"] == 0) & runs["arm"].isin([LIMPIO, EN_MUESTRA])]
        principal = base[base["method"] == base["method"].iloc[0]].assign(method=METODO_AE, far=np.nan)
    t1 = stats.compare_arms(principal, "far", margin=margen_far, family=(), by=("method",), **comun)
    t1.insert(0, "familia", "principal_autoencoder")
    partes = [t1]
    if not ae.empty:
        expl = normales[normales["arm"] != EN_MUESTRA]
        if expl["arm"].nunique() > 1:
            t2 = stats.compare_arms(expl, "far", margin=margen_far, family=("method", "arm"), by=("method",),
                                    **comun)
            t2.insert(0, "familia", "exploratoria")
            partes.append(t2)
        con_fallo = ae[ae["faultNumber"] > 0]
        t3 = stats.compare_arms(con_fallo, ["fdr", "exceso_far_gemela"], margin={"fdr": delta_fdr,
                                "exceso_far_gemela": delta_fdr}, family=("method", "faultNumber", "metric", "arm"),
                                by=("method", "faultNumber"), **comun)
        t3.insert(0, "familia", "exploratoria")
        partes.append(t3)
        filas = [{"method": METODO_AE, "arm": brazo, "replica": rep_, "retardo": v}
                 for brazo, g in con_fallo.groupby("arm")
                 for rep_, v in retardo_por_replica(g, cfg, _fallos_orden(cfg)).items()]
        t4 = stats.compare_arms(pd.DataFrame(filas), "retardo", arm_col="arm", clean=LIMPIO, run_col="replica",
                                margin=config.require(cfg, "contrastes.delta.retardo_muestras"),
                                family=("method", "arm"), by=("method",), alpha=alpha)
        t4.insert(0, "familia", "exploratoria")
        partes.append(t4)
    t = pd.concat(partes, ignore_index=True)
    t.loc[t["arm"].isin(descriptivos), "familia"] = "descriptiva"
    return t


def sensibilidad_lyu(runs: pd.DataFrame, cfg, pares: set) -> pd.DataFrame:
    """La hipotesis y el factor 1 sin las simulaciones con que Lyu et al. (2026) eligieron los
    hiperparametros del Conv-AE (autoencoder.simulaciones_lyu, uso lyu_ajuste_autoencoders).

    Descriptivo (fila del 2026-12-06): fuera, las filas (fallo, simulacion) de su ajuste y todas las de
    una simulacion cuya normal de prueba (test_fault00) esta en su ajuste, porque de ella salen la FAR
    emparejada, el exceso y la FAR del factor 1. Los fallos 3, 9 y 15 no estan en su ajuste.
    """
    normales_lyu = {r for f, r in pares if f == 0}
    clave = list(zip(runs["faultNumber"].astype(int), runs["simulationRun"].astype(int)))
    fuera = np.array([(f, r) in pares or r in normales_lyu for f, r in clave])
    resto = runs[~fuera]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            h = hipotesis(resto[resto["arm"] == LIMPIO], cfg)
            f1 = factor1(resto, cfg)
    except Exception as exc:                              # descriptivo: no detiene el analisis principal
        return pd.DataFrame({"tabla": ["error"], "nota": [f"no se pudo calcular: {exc}"],
                             "filas_fuera": [int(fuera.sum())]})
    v = h["veredictos"].copy()
    v.insert(0, "tabla", "veredicto")
    f = f1[f1["familia"].isin(["principal", "principal_autoencoder"])].copy()
    f.insert(0, "tabla", "factor1")
    t = pd.concat([v, f], ignore_index=True)
    t["filas_fuera"] = int(fuera.sum())
    t["simulaciones_fuera_por_normal"] = len(normales_lyu & set(runs["simulationRun"].astype(int)))
    t["nota"] = "sensibilidad descriptiva: sin las simulaciones del ajuste de Lyu et al. (2026)"
    return t


# ----------------------------------------------------------- compromiso

def _contraste_par(x, y, vx, vy, delta, mayor_es_mejor, alpha):
    """Un par en un paso con delta (ver compromiso.*): el de tests/test_decisiones_26_29oct.py."""
    d = np.asarray(vy, dtype=float) - np.asarray(vx, dtype=float)
    if not mayor_es_mejor:
        d = -d
    d = np.round(d[~np.isnan(d)], 10)
    par = {"par": (x, y), "n": int(d.size), "p": 1.0, "mejor": None, "peor": None,
           "contrastable": d.size >= stats.MIN_PAIRS}
    if not par["contrastable"]:
        return par
    hl = stats.hodges_lehmann(d)["hl_estimate"]
    if hl == 0:
        return par
    mejor, peor, ventaja = (y, x, d) if hl > 0 else (x, y, -d)
    t = stats.non_superiority_test(ventaja, delta, alpha)
    return {**par, "p": float(t["p_above_delta"]), "mejor": mejor, "peor": peor}


def _paso_con_delta(siguen, valores, metrica, delta, mayor_es_mejor, alpha):
    pares = [_contraste_par(x, y, valores[x][metrica], valores[y][metrica], delta, mayor_es_mejor, alpha)
             for x, y in itertools.combinations(siguen, 2)]
    if pares:
        holm = stats.holm_correction([p["p"] for p in pares], alpha=alpha)
        for p, significativo in zip(pares, holm["significant"]):
            p["elimina"] = bool(significativo)
    return pares, {p["peor"] for p in pares if p["elimina"]}


def criterio_compromiso(cfg, tarea: str, por_unidad: dict) -> dict:
    """El criterio de compromiso.<tarea>, paso a paso (filas del 2026-11-03 y del 2026-11-04).

    Es la regla que aplicaba tests/test_decisiones_26_29oct.py (`_criterio`), sin los valores de
    prueba: aqui todas las claves tienen que estar fijadas. por_unidad: {candidato: {metrica:
    valores por unidad, NaN donde la unidad no es valida}}; el coste, un valor por metodo.
    """
    spec = config.require(cfg, f"compromiso.{tarea}")
    if spec["eliminacion"] != "frente_a_cualquiera_con_holm":
        raise NoSeAnaliza(f"compromiso.{tarea}.eliminacion = {spec['eliminacion']!r}")
    if spec["candidatos"] is None:
        raise NoSeAnaliza(f"compromiso.{tarea}.candidatos sigue en null")
    alpha = config.require(cfg, "contrastes.alpha_contrastes")
    familia = {c["nombre"]: c["familia"] for c in spec["candidatos"]}
    fuera = sorted(set(por_unidad) - set(familia))
    if fuera:
        raise ValueError(f"fuera de la lista cerrada de compromiso.{tarea}: {fuera}")
    metricas = [r["metrica"] for r in spec["restricciones"]] + [o["metrica"] for o in spec["orden"]]
    valores = {c: {m: np.atleast_1d(np.asarray(v[m], dtype=float)) for m in metricas}
               for c, v in por_unidad.items()}

    def evaluable(c):
        if c not in valores:
            return False
        por_unidad_c = [valores[c][m] for m in metricas if valores[c][m].size > 1]
        un_valor = [valores[c][m] for m in metricas if valores[c][m].size == 1]
        validas = (np.all([~np.isnan(a) for a in por_unidad_c], axis=0) if por_unidad_c
                   else np.zeros(0, dtype=bool))
        return int(validas.sum()) >= stats.MIN_PAIRS and not any(np.isnan(a).any() for a in un_valor)

    desviaciones = [c for c in familia if not evaluable(c)]
    siguen = [c for c in familia if c not in desviaciones]
    sin_datos = {m: np.array([np.nan]) for m in metricas}
    en_pasos = {**valores, **{c: sin_datos for c in desviaciones}}
    tabla = pd.DataFrame({c: {m: float(np.nanmean(valores[c][m])) for m in metricas} for c in siguen},
                         index=metricas).T
    pasos = []
    for r in spec["restricciones"]:
        cumple, tope = OPERADORES[r["operador"]], round(float(r["valor"]), 6)
        salen = {c for c in siguen if not cumple(round(tabla.loc[c, r["metrica"]], 6), tope)}
        pasos.append({"paso": r["metrica"], "siguen": list(siguen), "pares": [],
                      "salen": [c for c in siguen if c in salen], "todos_salian": False})
        siguen = [c for c in siguen if c not in salen]
    for o in spec["orden"]:
        m, mayor = o["metrica"], o["direccion"] == "max"
        if isinstance(o["empate"], str):
            delta = config.require(cfg, o["empate"])
            carrera = [c for c in familia if c in siguen or c in desviaciones]
            pares, salen = _paso_con_delta(carrera, en_pasos, m, delta, mayor, alpha)
            salen &= set(siguen)
        else:
            pares, salen = [], set()
            if siguen:
                mejor = (max if mayor else min)(tabla.loc[c, m] for c in siguen)
                salen = {c for c in siguen if round(abs(tabla.loc[c, m] - mejor), 10) > float(o["empate"])}
        todos_salian = bool(siguen) and salen == set(siguen)
        if todos_salian:
            salen = set()
        pasos.append({"paso": m, "siguen": list(siguen), "pares": pares,
                      "salen": [c for c in siguen if c in salen], "todos_salian": todos_salian})
        siguen = [c for c in siguen if c not in salen]
    familias = sorted({familia[c] for c in siguen})
    resultado = ("sin_compromiso" if not siguen else "metodo" if len(siguen) == 1
                 else "familia" if len(familias) == 1 else "compartido")
    return {"seleccion": siguen, "resultado": resultado, "familias": familias,
            "desviaciones": desviaciones, "tabla": tabla, "pasos": pasos}


def _fallos_orden(cfg) -> list[int]:
    """Los 17 fallos del orden del compromiso: los 20 sin fallos_dificiles."""
    dificiles = set(config.require(cfg, "fallos_dificiles"))
    return [f for f in range(1, 21) if f not in dificiles]


def retardo_por_replica(d: pd.DataFrame, cfg, fallos) -> pd.Series:
    """Por replica, la mediana en `fallos` de la mediana censurada del retardo de cada fallo
    (deteccion.mediana_retardo), con 800 muestras si no se alcanza o no existe."""
    if config.require(cfg, "deteccion.mediana_retardo") != "censurada":
        raise NoSeAnaliza("deteccion.mediana_retardo: este script solo conoce censurada")
    ventana = data.N_SAMPLES_RIETH["test"] - data.fault_onset("test", "rieth")      # 800 muestras
    con = d[d["faultNumber"].isin(fallos)]
    if con.empty:
        return pd.Series(dtype=float)
    agg = metrics.aggregate(con, by=["replica", "faultNumber"])
    med = agg["delay_samples_median_censored"].astype(float)
    med = med.where(np.isfinite(med), float(ventana))
    return agg.assign(r=med).groupby("replica")["r"].median()


def metricas_compromiso(limpio: pd.DataFrame, cfg, metodos, coste: pd.DataFrame | None, fallos=None) -> dict:
    """{metodo: {far, exceso_far_gemela, retardo: por replica; log10_inferencia_s: un valor}}.

    fallos: los del orden (por defecto, los 20 sin fallos_dificiles; los 17).
    """
    if fallos is None:
        fallos = _fallos_orden(cfg)
    replicas = sorted(limpio["replica"].unique())
    salida = {}
    for m in metodos:
        d = limpio[limpio["method"] == m]
        far = d[d["faultNumber"] == 0].groupby("replica")["far"].mean().reindex(replicas)
        con = d[d["faultNumber"].isin(fallos)]
        exceso = (con.dropna(subset=["exceso_far_gemela"]).groupby(["replica", "faultNumber"])["exceso_far_gemela"]
                  .mean().groupby("replica").mean().reindex(replicas))
        retardo = retardo_por_replica(d, cfg, fallos).reindex(replicas)
        igualada = (con.dropna(subset=["fdr_far_igualada"]).groupby(["replica", "faultNumber"])["fdr_far_igualada"]
                    .mean().groupby("replica").mean().reindex(replicas)) if "fdr_far_igualada" in con else \
            pd.Series(np.nan, index=replicas)
        c = np.nan
        if coste is not None and "method" in coste and (coste["method"] == m).any():
            c = float(coste.loc[coste["method"] == m, "log10_inferencia_s"].iloc[0])
        salida[m] = {"far": far.to_numpy(float), "exceso_far_gemela": exceso.to_numpy(float),
                     "retardo": retardo.to_numpy(float), "log10_inferencia_s": c,
                     "fdr_far_igualada": igualada.to_numpy(float)}
    return salida


def compromiso(limpio: pd.DataFrame, cfg, coste) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    spec = config.require(cfg, "compromiso.deteccion")
    candidatos = [c["nombre"] for c in spec["candidatos"]]
    por_unidad = metricas_compromiso(limpio, cfg, [c for c in candidatos if c in set(limpio["method"])], coste)
    out = criterio_compromiso(cfg, "deteccion", por_unidad)
    filas = []
    descriptivos = {METODO_KPCA_SENS: "sensibilidad del KPCA, fuera del criterio"}
    for b in config.require(cfg, "hipotesis.baselines_secundarios.baselines"):   # solo en la figura (yaml)
        descriptivos[b["nombre"]] = f"{b['estadistico']} de {'DPCA' if b['lags'] else 'PCA'}, solo en la figura"
    extra = metricas_compromiso(limpio, cfg, [m for m in descriptivos if m in set(limpio["method"])], coste)
    dificiles = list(config.require(cfg, "fallos_dificiles"))
    en_dificiles = metricas_compromiso(limpio, cfg, candidatos + list(extra), coste, fallos=dificiles)
    familia = {c["nombre"]: c["familia"] for c in spec["candidatos"]}
    for m in candidatos + list(extra):
        v = por_unidad.get(m) or extra.get(m)
        filas.append({"method": m, "familia": familia.get(m), "papel": "criterio" if m in familia else descriptivos[m],
                      "far_media": float(np.nanmean(v["far"])) if v else np.nan,
                      "exceso_17_media": float(np.nanmean(v["exceso_far_gemela"])) if v else np.nan,
                      "retardo_17_media": float(np.nanmean(v["retardo"])) if v else np.nan,
                      "log10_inferencia_s": v["log10_inferencia_s"] if v else np.nan,
                      "fdr_far_igualada_17_media": float(np.nanmean(v["fdr_far_igualada"])) if v else np.nan,
                      "exceso_3_9_15_media": float(np.nanmean(en_dificiles[m]["exceso_far_gemela"]))
                      if m in en_dificiles else np.nan,
                      "retardo_3_9_15_media": float(np.nanmean(en_dificiles[m]["retardo"]))
                      if m in en_dificiles else np.nan,
                      "n_replicas": int(np.sum(~np.isnan(v["far"]))) if v else 0,
                      "elegido": m in out["seleccion"], "desviacion": m in out["desviaciones"],
                      "resultado": out["resultado"], "familias_elegidas": ";".join(map(str, out["familias"]))})
    pasos = []
    for p in out["pasos"]:
        base = {"paso": p["paso"], "siguen": ";".join(p["siguen"]), "salen": ";".join(p["salen"]),
                "todos_salian": p["todos_salian"]}
        if not p["pares"]:
            pasos.append({**base, "par": None})
        for par in p["pares"]:
            pasos.append({**base, "par": " - ".join(par["par"]), "n": par["n"], "p": par["p"],
                          "mejor": par["mejor"], "peor": par["peor"], "contrastable": par["contrastable"],
                          "elimina": par.get("elimina")})
    tabla = pd.DataFrame(filas)
    tabla["familia"] = tabla["familia"].astype("Int64")
    replicas = sorted(limpio["replica"].unique())
    por_replica = []
    for m in candidatos + list(extra):
        v = por_unidad.get(m) or extra.get(m)
        if not v:
            continue
        for i, r in enumerate(replicas):
            por_replica.append({"method": m, "replica": r, "far": v["far"][i],
                                "exceso_far_gemela": v["exceso_far_gemela"][i], "retardo": v["retardo"][i],
                                "fdr_far_igualada": v["fdr_far_igualada"][i],
                                "exceso_3_9_15": en_dificiles[m]["exceso_far_gemela"][i],
                                "retardo_3_9_15": en_dificiles[m]["retardo"][i],
                                "papel": "criterio" if m in familia else descriptivos[m]})
    return tabla, pd.DataFrame(pasos), pd.DataFrame(por_replica)


def sensibilidad_min_fdr(limpio: pd.DataFrame, cfg, coste) -> tuple[pd.DataFrame, pd.DataFrame]:
    """protocolo.min_fdr_sensibilidad: la mediana del retardo y el orden del compromiso con otros umbrales
    de la racha al azar (detected_at_chance = detected y fdr < umbral), descriptivo y fuera de las
    decisiones; el de protocolo.min_fdr va al lado como referencia."""
    principal = float(config.require(cfg, "protocolo.min_fdr"))
    candidatos = [c["nombre"] for c in config.require(cfg, "compromiso.deteccion.candidatos")]
    metodos = [m for m in candidatos + [METODO_KPCA_SENS] if m in set(limpio["method"])]
    por_fallo, por_metodo = [], []
    for u in [principal] + [float(x) for x in config.require(cfg, "protocolo.min_fdr_sensibilidad")]:
        d = limpio.copy()
        d["detected_at_chance"] = d["detected"].astype(bool) & (d["fdr"] < u)
        agg = metrics.aggregate(d[(d["faultNumber"] > 0) & d["method"].isin(metodos)], by=["method", "faultNumber"])
        agg = agg[["method", "faultNumber", "delay_samples_median_censored", "delay_samples_median",
                   "valid_detection_ratio"]].copy()
        agg.insert(0, "min_fdr", u)
        agg.insert(1, "referencia", u == principal)
        por_fallo.append(agg)
        unidades = metricas_compromiso(d, cfg, [m for m in candidatos if m in metodos], coste)
        out = criterio_compromiso(cfg, "deteccion", unidades)
        for m in candidatos:
            v = unidades.get(m)
            por_metodo.append({"min_fdr": u, "referencia": u == principal, "method": m,
                               "retardo_17_media": float(np.nanmean(v["retardo"])) if v else np.nan,
                               "elegido": m in out["seleccion"], "desviacion": m in out["desviaciones"],
                               "resultado": out["resultado"]})
    return pd.concat(por_fallo, ignore_index=True), pd.DataFrame(por_metodo)


# ----------------------------------------------------------------- CLI

def _argumentos(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--runs", default=None, help=f"CSV de H1 (por defecto {RUNS_DEFECTO.as_posix()})")
    p.add_argument("--coste", default=None, help=f"CSV de C1 (por defecto {COSTE_DEFECTO.as_posix()})")
    p.add_argument("--out", default=None, help=f"carpeta de salida (por defecto {SALIDA_DEFECTO.as_posix()})")
    p.add_argument("--ensayo", action="store_true", help="acepta un CSV de H1 de ensayo (no a results/summary)")
    return p.parse_args(argv)


def analizar(runs: pd.DataFrame, cfg, coste, pares_lyu: set | None = None) -> dict:
    limpio = runs[runs["arm"] == LIMPIO]
    h = hipotesis(limpio, cfg)
    comp, pasos, comp_rep = compromiso(limpio, cfg, coste)
    sens_fallo, sens_comp = sensibilidad_min_fdr(limpio, cfg, coste)
    desc = metrics.aggregate(runs, by=["method", "arm", "faultNumber"])
    extra = runs.groupby(["method", "arm", "faultNumber"])[["pr_auc_prevalence", "fdr_far_igualada"]].mean()
    desc = desc.merge(extra.reset_index(), on=["method", "arm", "faultNumber"], how="left")
    cop = runs[(runs["faultNumber"] > 0)].drop_duplicates(["faultNumber", "simulationRun"])
    tramo = cop.groupby("faultNumber")["copied_after_onset"].agg(
        n="size", n_no_medible=lambda s: int(s.isna().sum()), mediana="median", maximo="max",
        fraccion_mayor_que_0=lambda s: float((s.dropna() > 0).mean()) if s.notna().any() else np.nan).reset_index()
    return {"H2_hipotesis.csv": h["tabla"], "H2_hipotesis_veredicto.csv": h["veredictos"],
            "H2_hipotesis_publicada.csv": h["publicada"], "H2_hipotesis_secundaria.csv": h["secundaria"],
            "H2_replicas.csv": tabla_replicas(limpio, cfg), "H2_factor1.csv": factor1(runs, cfg),
            "H2_compromiso_deteccion.csv": comp, "H2_compromiso_pasos.csv": pasos,
            "H2_compromiso_por_replica.csv": comp_rep, "H2_sensibilidad_min_fdr.csv": sens_fallo,
            "H2_sensibilidad_min_fdr_compromiso.csv": sens_comp,
            "H2_descriptiva.csv": desc, "H2_tramo_copiado.csv": tramo,
            "H2_hipotesis_signo.csv": prueba_signo(limpio, cfg),
            "H2_dispersion_replicas.csv": dispersion_replicas(limpio, cfg),
            "H2_sensibilidad_lyu.csv": (sensibilidad_lyu(runs, cfg, pares_lyu) if pares_lyu is not None
                                        else pd.DataFrame({"nota": ["sin la tabla de Lyu"]}))}


def comprobar_configuracion(cfg: dict, info_cfg: dict, prov: dict, ruta_coste: Path) -> None:
    """El analisis que cuenta usa el yaml versionado, con las mismas reglas con que corrio H1, el tfmfdd del
    repositorio y codigo y entradas confirmados en git."""
    H1 = _h1()
    try:
        H1.comprobar_paquete()
    except H1.NoSeEjecuta as exc:
        raise NoSeAnaliza(str(exc)) from None
    if Path(info_cfg["path"]).resolve() != YAML_PROTOCOLO.resolve():
        raise NoSeAnaliza(f"la configuracion es {info_cfg['path']}, no {YAML_PROTOCOLO} (quita --config y "
                          "TFMFDD_CONFIG)")
    if prov.get("config", {}).get("reglas_sha256") != H1.huella_reglas(cfg):
        raise NoSeAnaliza("las reglas del yaml no son las mismas con que corrio H1 (reglas_sha256 distinto): "
                          "el analisis no cambia despues de ver las ejecuciones")
    if prov.get("config", {}).get("codigo_sha256") != H1.huella_codigo():
        raise NoSeAnaliza("el codigo (tfmfdd, H1, P1 o I0) no es el mismo con que corrio H1 (codigo_sha256 "
                          "distinto): el analisis se congela con la ejecucion")
    if (prov.get("extra") or {}).get("codigo_h2_sha256") != H1.huella_h2():
        raise NoSeAnaliza("H2 no es el mismo que habia cuando empezo H1 (codigo_h2_sha256 distinto): el analisis "
                          "se congela antes de mirar ninguna replica")
    if ruta_coste.resolve() != COSTE_DEFECTO.resolve():
        raise NoSeAnaliza(f"el coste tiene que ser {COSTE_DEFECTO} (el confirmado antes de H1), no {ruta_coste}")
    if not ruta_coste.is_file():
        raise NoSeAnaliza(f"no esta {ruta_coste}: el coste (C1) entra en compromiso.deteccion y tiene que estar "
                          "confirmado antes de H1")
    if provenance.file_sha256(ruta_coste, text=True) != prov.get("config", {}).get("c1_sha256"):
        raise NoSeAnaliza(f"{ruta_coste} no es el C1 que habia cuando corrio H1 (c1_sha256 distinto)")
    rutas = [YAML_PROTOCOLO, RAIZ / config.require(cfg, "hipotesis.tabla_ventajas_publicadas"), RAIZ / "tfmfdd",
             Path(__file__).resolve(), Path(__file__).resolve().parent / "H1_deteccion_confirmatoria.py",
             ruta_coste, provenance.provenance_path(ruta_coste),
             RAIZ / config.require(cfg, "autoencoder.simulaciones_lyu")]
    try:
        estado = provenance.committed_status(rutas)
    except provenance.GitCheckError as exc:
        raise NoSeAnaliza(f"no se puede comprobar en git el analisis: {exc}") from None
    if estado["problems"]:
        raise NoSeAnaliza("el yaml, la tabla de ventajas publicadas, tfmfdd, H1, H2 y C1 tienen que estar "
                          "confirmados en git:\n  - " + "\n  - ".join(estado["problems"]))


def ejecutar(argv=None) -> int:
    args = _argumentos(argv)
    cfg, info_cfg = config.load_baseline(args.config, with_info=True)
    ruta = Path(args.runs) if args.runs else RUNS_DEFECTO
    out = Path(args.out) if args.out else SALIDA_DEFECTO
    try:
        if not ruta.is_file():
            raise NoSeAnaliza(f"no esta {ruta}: corre antes experiments/H1_deteccion_confirmatoria.py")
        prov = provenance.read_provenance(ruta)
        if prov.get("csv_sha256") != provenance.file_sha256(ruta, text=True):
            raise NoSeAnaliza(f"{ruta} no es el CSV que describe su .provenance.json (SHA-256 distinta)")
        ensayo = bool(prov.get("extra", {}).get("ensayo"))
        if ensayo and not args.ensayo:
            raise NoSeAnaliza("el CSV de H1 es de un ensayo: solo se analiza con --ensayo")
        ruta_coste = Path(args.coste) if args.coste else COSTE_DEFECTO
        if not ensayo:
            comprobar_configuracion(cfg, info_cfg, prov, ruta_coste)
        if args.ensayo:
            destino = out.resolve()
            for p in {(Path.cwd() / SALIDA_DEFECTO).resolve(), (RAIZ / SALIDA_DEFECTO).resolve()}:
                if destino == p or p in destino.parents:
                    raise NoSeAnaliza("un ensayo no escribe en results/summary")
        runs = pd.read_csv(ruta, float_precision="round_trip")
        coste = pd.read_csv(ruta_coste) if ruta_coste.is_file() else None
        if coste is None:
            print(f"AVISO [ensayo]: no esta {ruta_coste}: sin coste, los candidatos salen como desviacion del "
                  "criterio de compromiso (compromiso.deteccion).", file=sys.stderr)
        ruta_lyu = RAIZ / config.require(cfg, "autoencoder.simulaciones_lyu")
        if not ensayo and provenance.file_sha256(ruta_lyu, text=True) != prov.get("config", {}).get("lyu_sha256"):
            raise NoSeAnaliza(f"{ruta_lyu} no es la tabla de Lyu que habia cuando corrio H1 (lyu_sha256 distinto)")
        tabla_lyu = pd.read_csv(ruta_lyu)
        aj = tabla_lyu[(tabla_lyu["split"] == "test") & (tabla_lyu["uso"] == "lyu_ajuste_autoencoders")]
        pares_lyu = set(zip(aj["faultNumber"].astype(int), aj["simulationRun"].astype(int)))
        tablas = analizar(runs, cfg, coste, pares_lyu)
    except (NoSeAnaliza, KeyError, OSError) as exc:
        print(f"H2 no analiza: {exc}", file=sys.stderr)
        return 2
    contexto = provenance.run_context(__file__)
    h1_extra = prov.get("extra") or {}
    entradas = {"h1_runs": {"path": str(ruta), "sha256": prov["csv_sha256"]}}
    entradas["simulaciones_lyu"] = {"path": str(ruta_lyu), "sha256": provenance.file_sha256(ruta_lyu, text=True)}
    if coste is not None:
        entradas["c1_coste"] = {"path": str(ruta_coste), "sha256": provenance.file_sha256(ruta_coste, text=True)}
    out.mkdir(parents=True, exist_ok=True)
    for nombre, tabla in tablas.items():
        tabla.to_csv(out / nombre, index=False)
        provenance.write_provenance(out / nombre, config=cfg, config_files=[info_cfg], script=__file__,
                                    **contexto, extra={"entradas": entradas, "ensayo": ensayo,
                                                       "h1_config": prov.get("config"),
                                                       "h1_desviaciones": h1_extra.get("desviaciones", []),
                                                       "h1_tramo_copiado_no_medible":
                                                           h1_extra.get("tramo_copiado_no_medible", 0)})
    v = tablas["H2_hipotesis_veredicto.csv"]
    principal = v[v["principal"]].iloc[0]
    print(f"Hipotesis (margen del suelo {principal['margen_suelo']}): {principal['verdict'].upper()}")
    print(principal["explanation"])
    print("Con los margenes de sensibilidad: " + "; ".join(
        f"{r.margen_suelo}: {r.verdict}" for r in v[~v["principal"]].itertuples()))
    sg = tablas["H2_hipotesis_signo.csv"]
    print(f"Prueba de signo (sensibilidad, descriptiva): {int(sg['por_debajo_de_delta'].sum())} de {len(sg)} "
          f"comparaciones por debajo de delta; {int(sg['relevante_tras_holm'].sum())} relevantes tras Holm")
    comp = tablas["H2_compromiso_deteccion.csv"]
    print(f"Compromiso de deteccion: {comp['resultado'].iloc[0]}; elegidos: "
          f"{', '.join(comp.loc[comp['elegido'], 'method']) or 'ninguno'}; desviaciones: "
          f"{', '.join(comp.loc[comp['desviacion'], 'method']) or 'ninguna'}")
    if h1_extra.get("desviaciones"):
        print("Desviaciones de H1 (candidato fuera de una replica): " + "; ".join(
            f"replica {d['replica']}, {d['method']}" for d in h1_extra["desviaciones"]))
    if h1_extra.get("tramo_copiado_no_medible"):
        print(f"Tramo copiado no medible en {h1_extra['tramo_copiado_no_medible']} simulaciones (H2_tramo_copiado.csv)")
    f1 = tablas["H2_factor1.csv"]
    print("Factor 1 (FAR, en muestra frente a limpio): " + "; ".join(
        f"{r.method}: {r.outcome}" for r in f1[f1["familia"] == "principal"].itertuples()))
    print(f"Guardado en {out} ({len(tablas)} tablas, con su .provenance.json)" + (" [ENSAYO]" if ensayo else ""))
    return 0


def main(argv=None) -> None:
    codigo = ejecutar(argv)
    if codigo:
        sys.exit(codigo)


if __name__ == "__main__":
    main()
