"""G1: rejilla descriptiva del ancho del nucleo del KPCA, solo con datos normales.

Pieza G de la hoja Revisiones_E2/Decision_KPCA_Hipotesis_17nov/ (fila del
2026-11-19 de docs/decisiones.md, clave sensibilidad_ancho_kpca). Responde a la
observacion del director sobre el 5.1.3: como afecta el ancho a la dimension, a
las alarmas y al coste. Es descriptiva y no puede cambiar kpca.ancho:

- Datos: los del P1, ya usados. Ajuste con las normales de ajuste del reparto del
  P1 (train_fault00), limite con sus normales reservadas y evaluacion en las
  normales 1 a datos.runs_desarrollo de test_fault00, en la ventana de la FAR
  (deteccion.ventana_far_normal). Ningun fichero con fallo: sin FDR.
- Anchos: c = m x (mediana de las distancias al cuadrado entre los pares de
  ajuste) para cada m de sensibilidad_ancho_kpca.multiplos_mediana, y cada c de
  sensibilidad_ancho_kpca.anchos_fijos (520, el brazo de Lee et al., 2004).

Por ancho (una fila): el ancho c y su multiplo de la mediana; los componentes
para pca.variance (la dimension); el regimen del nucleo (Bernal-de-Lazaro et
al., 2022, pp. 265 y 266), con el valor del nucleo en el par mediano, la
mediana del nucleo al vecino de ajuste mas proximo de cada muestra normal de
evaluacion, y la diagonal del nucleo centrado, k~(x, x) = ||phi(x) - centro||^2,
en las muestras de ajuste y en las de evaluacion (cerca de 0: todo se parece al
centro; cerca de 1: cada muestra se parece solo a si misma); la FAR con el
limite reservado (el del protocolo) y con el limite en muestra (el mismo
estimador sobre el SPE de las normales de ajuste), media y maxima por
simulacion; y el coste: tiempo de ajuste y tiempo de inferencia por muestra
(tfmfdd.cost.measure, una pasada, descriptivo; el coste del criterio lo mide C1).

Uso (en el PC, despues de la etiqueta v0.5):

    python experiments/G1_rejilla_ancho_kpca.py --root C:\\Users\\pabdu\\datos_tfm\\tep_rieth

Salida: results/summary/G1_rejilla_ancho_kpca.csv con su .provenance.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tfmfdd import config, cost, data, limits, provenance
from tfmfdd.kpca import KPCAMonitor, median_sq_distance

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = "G1_rejilla_ancho_kpca.csv"
BLOQUE = 1000


def _cargar_p1():
    ruta = Path(__file__).resolve().parent / "P1_piloto_varianza.py"
    spec = importlib.util.spec_from_file_location("P1_piloto_varianza", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def regimen_nucleo(modelo: KPCAMonitor, X_eval: np.ndarray) -> dict:
    """Valores del nucleo que describen su regimen (ver el docstring del modulo).

    Usa el estado del modelo ajustado: las muestras de ajuste estandarizadas, sus
    medias de columna del nucleo y la media total (las mismas cantidades con las
    que puntua score).
    """
    Z_fit, c = modelo._Z_fit, modelo.width_
    diag_ajuste = 1.0 - 2.0 * modelo._col_mean + modelo._mean
    Z = modelo.scaler_.transform(np.asarray(X_eval, dtype=float))
    vecino, diag_eval = [], []
    for a in range(0, len(Z), BLOQUE):
        b = Z[a:a + BLOQUE]
        d2 = (b ** 2).sum(1)[:, None] + (Z_fit ** 2).sum(1)[None, :] - 2.0 * b @ Z_fit.T
        np.maximum(d2, 0.0, out=d2)
        k = np.exp(-d2 / c)
        vecino.append(k.max(axis=1))
        diag_eval.append(1.0 - 2.0 * k.mean(axis=1) + modelo._mean)
    return {
        "k_par_mediano": float(np.exp(-median_sq_distance(Z_fit) / c)),
        "k_vecino_mediana": float(np.median(np.concatenate(vecino))),
        "diag_centrada_ajuste_mediana": float(np.median(diag_ajuste)),
        "diag_centrada_eval_mediana": float(np.median(np.concatenate(diag_eval))),
    }


def far_por_sim(spe_por_sim, limite: float) -> np.ndarray:
    """Proporcion de muestras sobre el limite en cada simulacion (un NaN no alarma)."""
    return np.array([float(np.mean(np.nan_to_num(s, nan=-np.inf) > limite)) for s in spe_por_sim])


def anchos_declarados(cfg: dict) -> list[tuple[str, float]]:
    """[(tipo, valor)]: ('multiplo', m) por cada multiplo de la mediana y ('fijo', c) por cada fijo."""
    bloque = config.require(cfg, "sensibilidad_ancho_kpca")
    if bloque.get("fdr") != "ninguna":
        raise ValueError("sensibilidad_ancho_kpca.fdr tiene que ser 'ninguna': la rejilla no mira fallos")
    return ([("multiplo", float(m)) for m in bloque["multiplos_mediana"]]
            + [("fijo", float(c)) for c in bloque["anchos_fijos"]])


def _argumentos(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="baseline.yaml (por defecto, el de tfmfdd.config)")
    p.add_argument("--root", default=None, help="carpeta de los Parquet de Rieth (o TFM_RIETH_DIR)")
    p.add_argument("--out", default=None, help="carpeta de salida (por defecto results/summary)")
    return p.parse_args(argv)


def ejecutar(argv=None) -> int:
    args = _argumentos(argv)
    contexto = provenance.run_context(__file__)
    P1 = _cargar_p1()
    cfg, info_cfg = config.load_baseline(args.config, with_info=True)
    try:
        anchos = anchos_declarados(cfg)
        KPCAMonitor.from_config(cfg)                    # el bloque kpca se puede aplicar
        decisiones = P1.validar_decisiones(cfg)
        n_parada, _ = P1.resolver_normales_parada(cfg, decisiones["normales_ajuste"],
                                                  decisiones["normales_calibracion"], False)
        ids_normales = P1.repartir_normales(decisiones["normales_ajuste"], decisiones["normales_calibracion"],
                                            n_parada, config.require(cfg, "protocolo.semilla"),
                                            P1.MAXIMO_NORMALES)
    except (KeyError, TypeError, ValueError, P1.DecisionPendiente) as exc:
        print(f"G1 no se ejecuta: {exc}", file=sys.stderr)
        return 2

    root = Path(args.root) if args.root else None
    huellas = P1.huellas_manifiesto(data._carpeta_rieth(root)[0], ["train_fault00.parquet",
                                                                  "test_fault00.parquet"])
    if huellas["discrepancias"]:
        print(f"G1 no se ejecuta: {huellas['discrepancias']} no coinciden con el manifiesto; no se abre nada.",
              file=sys.stderr)
        return 2

    maximo = config.require(cfg, "datos.runs_desarrollo")
    ids_prueba = list(range(1, maximo + 1))
    ini, fin = decisiones["ventana_far_normal"]
    alpha = float(config.require(cfg, "protocolo.alpha"))

    normales = P1.cargar_mirados(0, "train", ids_normales["ajuste"] + ids_normales["cal"], root,
                                 P1.MAXIMO_NORMALES)
    X_fit = data.values(normales[normales["simulationRun"].isin(ids_normales["ajuste"])])
    X_cal = data.values(normales[normales["simulationRun"].isin(ids_normales["cal"])])
    prueba = P1.cargar_mirados(0, "test", ids_prueba, root, maximo)
    sims = [data.values(g.sort_values("sample"))[ini:fin] for _, g in prueba.groupby("simulationRun", sort=True)]
    X_eval = np.vstack(sims)

    filas = []
    for tipo, valor in anchos:
        if tipo == "multiplo":
            modelo = KPCAMonitor.from_config(cfg)
            modelo.width_scale = valor
        else:
            modelo = KPCAMonitor.from_config(cfg, arm="sensibilidad")
            if float(modelo.width) != valor:
                raise ValueError(f"el ancho fijo {valor} no es kpca.ancho_sensibilidad ({modelo.width})")
        with cost.measure() as m_fit:
            modelo.fit(X_fit, X_cal, calibration="holdout")
        _, spe_fit = modelo.score(X_fit)
        lim_muestra = float(limits.limit_empirical(spe_fit, alpha, method=modelo.quantile_method))
        with cost.measure() as m_inf:
            spe = [modelo.score(s)[1] for s in sims]
        far_res, far_mue = far_por_sim(spe, modelo.spe_limit_), far_por_sim(spe, lim_muestra)
        mediana = median_sq_distance(modelo._Z_fit)
        filas.append({
            "ancho_tipo": tipo, "ancho_declarado": valor, "ancho_c": float(modelo.width_),
            "multiplo_de_la_mediana": float(modelo.width_) / mediana, "mediana_d2": mediana,
            "n_components": int(modelo.n_components_), "variance": float(modelo.variance),
            **regimen_nucleo(modelo, X_eval),
            "limite_reservado": float(modelo.spe_limit_), "limite_en_muestra": lim_muestra,
            "far_reservado_media": float(far_res.mean()), "far_reservado_maxima": float(far_res.max()),
            "far_en_muestra_media": float(far_mue.mean()), "far_en_muestra_maxima": float(far_mue.max()),
            "n_sims": len(sims), "n_fit": int(modelo.n_fit_), "n_cal": int(modelo.n_cal_),
            "fit_wall_s": float(m_fit["wall_s"]), "peak_fit_bytes": m_fit.get("peak_process_bytes"),
            "infer_wall_s_por_muestra": float(m_inf["wall_s"]) / len(X_eval),
            "alpha": alpha, "ventana": f"[{ini}, {'null' if fin is None else fin}]",
        })
        print(f"ancho {tipo} {valor:g}: c = {modelo.width_:.3f}, {modelo.n_components_} componentes, "
              f"FAR reservada {far_res.mean():.4f}, en muestra {far_mue.mean():.4f}")

    tabla = pd.DataFrame(filas)
    out = Path(args.out) if args.out else RAIZ / "results" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(out / SALIDA, index=False)
    provenance.write_provenance(out / SALIDA, config=cfg, config_files=[info_cfg],
                                ids={"train_fault00": ids_normales, "test_fault00": ids_prueba},
                                extra={"manifiesto_rieth": huellas, "anchos": anchos,
                                       "nota": "descriptiva; no cambia kpca.ancho (pieza G, fila del 2026-11-19)"},
                                script=__file__, argv=sys.argv[1:] if argv is None else argv, **contexto)
    print(f"Guardado en {out / SALIDA} (con su .provenance.json)")
    return 0


def main(argv=None) -> None:
    sys.exit(ejecutar(argv))


if __name__ == "__main__":
    main()
