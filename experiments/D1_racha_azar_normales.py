"""D1: con que frecuencia aparece por azar una racha de k alarmas en datos normales.

Calibracion empirica de deteccion.racha_azar_normales (fila del 2026-12-02 de
docs/decisiones.md). El umbral protocolo.min_fdr (0,10) dice por debajo de que
FDR una racha de k alarmas seguidas no se interpreta como deteccion. Con
alarmas independientes, la probabilidad de una racha al azar en 800 muestras se
calcula de forma exacta (Revisiones_E2/Umbral_FDR_02dic/); con la
autocorrelacion real del TEP es mayor. Este script la mide sin modelo:

1. Ajusta PCA y DPCA (hipotesis.baselines), y si se piden el KPCA y el
   autoencoder, exactamente como el P1: las normales de ajuste y de calibracion
   de train_fault00 (ids 1 a 40, ya usadas), con el mismo reparto y la misma
   semilla.
2. Puntua las normales 1 a datos.runs_desarrollo de test_fault00 (ya usadas) en
   la ventana de la FAR (deteccion.ventana_far_normal: muestras 161 a 960, las
   800 del tramo de la FDR).
3. Para cada metodo y cada tasa objetivo f, fija el umbral en el cuantil 1 - f
   del estadistico de todas esas muestras juntas, de modo que la proporcion de
   alarmas sea f, y cuenta en que fraccion de las simulaciones aparece al menos
   una racha de k alarmas seguidas.

Al lado da la correlacion entre muestras seguidas de la indicadora de alarma
y las probabilidades del modelo independiente y del de Markov con esa
correlacion, para comparar.

4. Con el limite real del protocolo de cada metodo (cuantil empirico de las
   normales de calibracion), mide la fraccion de alarmas de cada simulacion
   normal y en que fraccion de las simulaciones llega a protocolo.min_fdr y a
   los de protocolo.min_fdr_sensibilidad: es la probabilidad de que un detector
   que no ve el fallo pase el umbral solo con sus falsas alarmas, con la
   autocorrelacion real y la FAR realizada (no la nominal). No lee ningun fichero con fallo ni ninguna
simulacion confirmatoria: es un resultado de desarrollo, descriptivo, para el
anexo de la memoria. Con 20 simulaciones, la fraccion empirica va de 0,05 en
0,05.

Uso (en el PC, con los Parquet de Rieth):

    python experiments/D1_racha_azar_normales.py --root C:\\Users\\pabdu\\datos_tfm\\tep_rieth

Salida: results/summary/D1_racha_azar_normales.csv (puntos 1 a 3) y
D1_racha_azar_normales_limite.csv (punto 4), cada uno con su .provenance.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tfmfdd import config, data, provenance

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = "D1_racha_azar_normales.csv"
SALIDA_LIMITE = "D1_racha_azar_normales_limite.csv"
METODOS_VALIDOS = ("pca", "dpca", "kpca", "ae")


def _cargar_p1():
    """El P1 como modulo: D1 reutiliza su reparto, su carga y sus ajustes, sin copiarlos."""
    ruta = Path(__file__).resolve().parent / "P1_piloto_varianza.py"
    spec = importlib.util.spec_from_file_location("P1_piloto_varianza", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


# --------------------------------------------------------------- nucleo
def hay_racha(alarmas: np.ndarray, k: int) -> bool:
    """True si hay al menos k True seguidos (un NaN del estadistico ya llega como False)."""
    seguidas = 0
    for a in np.asarray(alarmas, dtype=bool):
        seguidas = seguidas + 1 if a else 0
        if seguidas >= k:
            return True
    return False


def correlacion_lag1(indicadoras: list[np.ndarray]) -> float:
    """Correlacion de Pearson entre (a_t, a_t+1) juntando los pares de todas las simulaciones.

    Los pares no cruzan de una simulacion a otra. NaN si la indicadora es constante.
    """
    x = np.concatenate([np.asarray(a[:-1], dtype=float) for a in indicadoras if len(a) > 1])
    y = np.concatenate([np.asarray(a[1:], dtype=float) for a in indicadoras if len(a) > 1])
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def p_racha_markov(p: float, rho: float, n: int, k: int) -> float:
    """P(al menos una racha de k) en n muestras de una cadena de Markov de dos estados.

    Proporcion estacionaria p y correlacion rho entre muestras seguidas; rho = 0
    es el caso independiente. Programacion dinamica exacta.
    """
    if k < 1 or n < 1:
        raise ValueError("k y n tienen que ser >= 1")
    if not 0 < p < 1:
        return float(p >= 1 and n >= k)
    rho = max(0.0, min(float(rho), 1.0)) if np.isfinite(rho) else 0.0
    if k == 1:
        return float(1.0 - (1 - p) * (1 - p * (1 - rho)) ** (n - 1))
    p11 = p + rho * (1 - p)          # P(alarma | alarma anterior)
    p10 = p * (1 - rho)              # P(alarma | sin alarma anterior)
    v = np.zeros(k)                  # v[j]: sin racha de k todavia y con j alarmas seguidas al final
    v[0], v[1] = 1 - p, p            # primera muestra, con la proporcion estacionaria
    for _ in range(n - 1):
        w = np.zeros(k)
        w[0] = v[0] * (1 - p10) + v[1:].sum() * (1 - p11)
        w[1] = v[0] * p10
        for j in range(1, k - 1):
            w[j + 1] = v[j] * p11
        v = w
    return float(1.0 - v.sum())


def tabla_rachas(estadisticos: dict, tasas, k: int) -> pd.DataFrame:
    """Una fila por metodo y tasa objetivo.

    `estadisticos` es {metodo: [array por simulacion, ya recortado a la ventana]}.
    El umbral es el cuantil 1 - f de todas las muestras finitas juntas; un NaN no
    alarma y corta la racha.
    """
    filas = []
    for metodo, series in estadisticos.items():
        juntas = np.concatenate([np.asarray(s, dtype=float) for s in series])
        juntas = juntas[np.isfinite(juntas)]
        for f in tasas:
            umbral = float(np.quantile(juntas, 1 - f))
            indicadoras = [np.nan_to_num(np.asarray(s, dtype=float), nan=-np.inf) > umbral for s in series]
            fracciones = [a.mean() for a in indicadoras]
            rachas = [hay_racha(a, k) for a in indicadoras]
            n_muestras = int(np.median([len(a) for a in indicadoras]))
            p_media = float(np.mean(fracciones))
            rho = correlacion_lag1(indicadoras)
            filas.append({
                "method": metodo, "tasa_objetivo": float(f), "umbral": umbral,
                "fraccion_alarmas_media": p_media, "n_sims": len(series),
                "n_muestras_por_sim": n_muestras, "k": int(k),
                "sims_con_racha": int(np.sum(rachas)), "p_racha_empirica": float(np.mean(rachas)),
                "rho_indicadora_lag1": rho,
                "p_racha_independiente": p_racha_markov(p_media, 0.0, n_muestras, k),
                "p_racha_markov_rho": p_racha_markov(p_media, rho, n_muestras, k),
            })
    return pd.DataFrame(filas)


def tabla_limite(estadisticos: dict, limites: dict, umbrales_fdr, k: int) -> pd.DataFrame:
    """Una fila por metodo con su limite del protocolo.

    La fraccion de alarmas de cada simulacion normal (la FAR realizada en la
    ventana), su media y su maximo, la fraccion de simulaciones con una racha de
    k y, para cada umbral u de umbrales_fdr, la fraccion de simulaciones cuya
    fraccion de alarmas es >= u (columna p_fraccion_ge_<u>).
    """
    filas = []
    for metodo, series in estadisticos.items():
        lim = float(limites[metodo])
        indicadoras = [np.nan_to_num(np.asarray(s, dtype=float), nan=-np.inf) > lim for s in series]
        fracciones = np.array([a.mean() for a in indicadoras])
        fila = {"method": metodo, "limite": lim, "n_sims": len(series), "k": int(k),
                "far_media": float(fracciones.mean()), "far_maxima": float(fracciones.max()),
                "sims_con_racha": int(sum(hay_racha(a, k) for a in indicadoras)),
                "rho_indicadora_lag1": correlacion_lag1(indicadoras)}
        fila["p_racha_empirica"] = fila["sims_con_racha"] / len(series)
        for u in umbrales_fdr:
            fila[f"p_fraccion_ge_{u:g}"] = float(np.mean(fracciones >= u))
        filas.append(fila)
    return pd.DataFrame(filas)


# --------------------------------------------------------------- ejecucion
def _argumentos(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="baseline.yaml (por defecto, el de tfmfdd.config)")
    p.add_argument("--root", default=None, help="carpeta de los Parquet de Rieth (o TFM_RIETH_DIR)")
    p.add_argument("--out", default=None, help="carpeta de salida (por defecto results/summary)")
    p.add_argument("--metodos", nargs="+", default=None,
                   help="subconjunto de deteccion.racha_azar_normales.metodos (por defecto, todos)")
    return p.parse_args(argv)


def ejecutar(argv=None) -> int:
    args = _argumentos(argv)
    contexto = provenance.run_context(__file__)          # git y maquina, antes de escribir nada
    P1 = _cargar_p1()
    cfg, info_cfg = config.load_baseline(args.config, with_info=True)
    try:
        bloque = config.require(cfg, "deteccion.racha_azar_normales")
        tasas = [float(t) for t in bloque["tasas"]]
        declarados = list(bloque["metodos"])
        metodos = declarados if args.metodos is None else list(args.metodos)
        if not set(metodos) <= set(declarados) or not set(metodos) <= set(METODOS_VALIDOS):
            raise P1.DecisionPendiente(f"--metodos {metodos}: tienen que estar en {declarados}")
        decisiones = P1.validar_decisiones(cfg)
        lim = P1.parametros_limites(cfg, provisional=False)
        n_parada, _ = P1.resolver_normales_parada(cfg, decisiones["normales_ajuste"],
                                                  decisiones["normales_calibracion"], False)
        ids_normales = P1.repartir_normales(decisiones["normales_ajuste"], decisiones["normales_calibracion"],
                                            n_parada, config.require(cfg, "protocolo.semilla"),
                                            P1.MAXIMO_NORMALES)
    except (KeyError, TypeError, P1.DecisionPendiente) as exc:
        print(f"D1 no se ejecuta: {exc}", file=sys.stderr)
        return 2
    if "ae" in metodos and importlib.util.find_spec("torch") is None:
        print("D1 no se ejecuta: el autoencoder necesita PyTorch; instalalo o quita ae de --metodos.",
              file=sys.stderr)
        return 2

    root = Path(args.root) if args.root else None
    ficheros = ["train_fault00.parquet", "test_fault00.parquet"]
    huellas = P1.huellas_manifiesto(data._carpeta_rieth(root)[0], ficheros)
    if huellas["discrepancias"]:
        print(f"D1 no se ejecuta: {huellas['discrepancias']} no coinciden con el manifiesto; no se abre nada.",
              file=sys.stderr)
        return 2

    maximo = config.require(cfg, "datos.runs_desarrollo")
    ids_prueba = list(range(1, maximo + 1))
    k = int(config.require(cfg, "protocolo.k_alarmas"))
    ini, fin = decisiones["ventana_far_normal"]

    normales = P1.cargar_mirados(0, "train", ids_normales["ajuste"] + ids_normales["cal"], root,
                                 P1.MAXIMO_NORMALES)
    modelos = P1.ajustar_baselines(decisiones, cfg, normales, ids_normales, lim)
    puntuadores = {}
    for b in decisiones["baselines"]:
        if b["nombre"] in metodos:
            modelo, estadistico = modelos[b["nombre"]], b["estadistico"]
            puntuadores[b["nombre"]] = (lambda X, r, s, m=modelo, e=estadistico:
                                        P1._puntuar_baseline(m, e, X, r, s))
    if "kpca" in metodos:
        kpca = P1.ajustar_kpca(cfg, normales, ids_normales)
        puntuadores["kpca"] = lambda X, r, s: (kpca.score(X)[1], kpca.spe_limit_)
    if "ae" in metodos:
        ae = P1.ajustar_autoencoder(cfg, normales, ids_normales, dict(P1.HP_AE), lim["quantile_method"])
        puntuadores["ae"] = lambda X, r, s: (P1.error_reconstruccion(ae["red"], ae["escalador"].transform(X)),
                                             ae["umbral"])

    prueba = P1.cargar_mirados(0, "test", ids_prueba, root, maximo)
    estadisticos = {m: [] for m in puntuadores}
    limites = {}
    for _, g in prueba.groupby("simulationRun", sort=True):
        g = g.sort_values("sample")
        X = data.values(g)
        runs, samples = P1._trayectoria(g)
        for m, puntuar in puntuadores.items():
            s, lim_m = puntuar(X, runs, samples)
            estadisticos[m].append(np.asarray(s, dtype=float)[ini:fin])
            limites[m] = float(lim_m)

    ventana = f"[{ini}, {'null' if fin is None else fin}]"
    umbrales_fdr = sorted({float(config.require(cfg, "protocolo.min_fdr")),
                           *[float(u) for u in config.require(cfg, "protocolo.min_fdr_sensibilidad")]})
    tabla = tabla_rachas(estadisticos, tasas, k)
    tabla["ventana"] = ventana
    tabla_lim = tabla_limite(estadisticos, limites, umbrales_fdr, k)
    tabla_lim["ventana"] = ventana
    out = Path(args.out) if args.out else RAIZ / "results" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    for t, nombre in ((tabla, SALIDA), (tabla_lim, SALIDA_LIMITE)):
        t.to_csv(out / nombre, index=False)
        provenance.write_provenance(out / nombre, config=cfg, config_files=[info_cfg],
                                    ids={"train_fault00": ids_normales, "test_fault00": ids_prueba},
                                    extra={"manifiesto_rieth": huellas, "tasas": tasas, "metodos": metodos,
                                           "umbrales_fdr": umbrales_fdr},
                                    script=__file__, argv=sys.argv[1:] if argv is None else argv, **contexto)
    print(f"Guardado en {out / SALIDA} y {out / SALIDA_LIMITE} (con su .provenance.json)")
    return 0


def main(argv=None) -> None:
    sys.exit(ejecutar(argv))


if __name__ == "__main__":
    main()
