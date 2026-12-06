"""C1: coste de los cuatro detectores con el procedimiento comun (bloque coste del yaml).

Fila del 2026-12-02 (pieza C de Revisiones_E2/Decision_Retardo_Coste_02dic/). El
tiempo de inferencia por muestra en linea es el tercer paso de
compromiso.deteccion; el resto de columnas va a la tabla de coste de la memoria.

Procedimiento, el del yaml:
- Los candidatos de compromiso.deteccion (PCA, DPCA, KPCA y el autoencoder), en
  CPU, cada uno en un PROCESO NUEVO que solo carga sus datos (este script se
  llama a si mismo con --un-metodo).
- Hilos: coste.hilos_blas (threadpoolctl) y coste.hilos_torch.
- Ajuste: el de los demas experimentos, con el reparto del P1 (normales de
  ajuste y de calibracion de train_fault00, ya usadas): ajuste y calibracion del
  limite (coste.ajuste_incluye); en el autoencoder, con la parada temprana.
- Inferencia: la simulacion 1 de test_fault00 (desarrollo), en linea
  (coste.batch_size = 1). En el DPCA, cada muestra llega con sus retardos: la
  entrada es la ventana de las ultimas lags + 1 muestras, como en planta.
- cost.measure_cost con coste.n_warmup_fit, n_repeats_fit, n_warmup_infer y
  n_repeats_infer; la memoria de la inferencia en un proceso aparte
  (infer_memory = "subprocess"), por coste.memoria_reportada.

No lee ninguna simulacion confirmatoria. Necesita psutil y cloudpickle (o joblib),
y PyTorch para el autoencoder; sin el, --metodos pca dpca kpca.

Uso (en el PC, despues de la etiqueta v0.5):

    python experiments/C1_coste_detectores.py --root C:\\Users\\pabdu\\datos_tfm\\tep_rieth

Salida: results/summary/C1_coste_detectores.csv con su .provenance.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from tfmfdd import config, cost, data, provenance

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = "C1_coste_detectores.csv"
METODOS = ("pca", "dpca", "kpca", "ae")
MEMORIA = {"ajuste_e_inferencia": "subprocess"}
ID_INFERENCIA = 1                      # la simulacion 1 de test_fault00, de desarrollo


def _cargar_p1():
    ruta = Path(__file__).resolve().parent / "P1_piloto_varianza.py"
    spec = importlib.util.spec_from_file_location("P1_piloto_varianza", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def parametros_coste(cfg: dict) -> dict:
    """El bloque coste del yaml, validado; se niega si algo sigue en null o no se implementa."""
    c = {k: config.require(cfg, f"coste.{k}") for k in (
        "maquina_referencia", "hilos_blas", "hilos_torch", "ajuste_incluye", "batch_size",
        "n_repeats_fit", "n_warmup_fit", "n_repeats_infer", "n_warmup_infer", "memoria_reportada")}
    if c["ajuste_incluye"] != "ajuste_y_calibracion":
        raise ValueError(f"coste.ajuste_incluye = {c['ajuste_incluye']!r}: C1 solo implementa ajuste_y_calibracion")
    if c["memoria_reportada"] not in MEMORIA:
        raise ValueError(f"coste.memoria_reportada = {c['memoria_reportada']!r}: C1 implementa {list(MEMORIA)}")
    for k in ("hilos_blas", "hilos_torch", "batch_size", "n_repeats_fit", "n_repeats_infer"):
        if isinstance(c[k], bool) or not isinstance(c[k], int) or c[k] < 1:
            raise ValueError(f"coste.{k} tiene que ser un entero >= 1; llego {c[k]!r}")
    for k in ("n_warmup_fit", "n_warmup_infer"):
        if isinstance(c[k], bool) or not isinstance(c[k], int) or c[k] < 0:
            raise ValueError(f"coste.{k} tiene que ser un entero >= 0; llego {c[k]!r}")
    return c


def ventanas(X: np.ndarray, lags: int) -> np.ndarray:
    """(n - lags, lags + 1, variables): cada muestra con sus lags anteriores, para el DPCA en linea."""
    n = len(X)
    return np.stack([X[i - lags:i + 1] for i in range(lags, n)])


# Las funciones de prediccion viven en este modulo (no en el P1) para que cloudpickle las
# pueda llevar al proceso aparte de la memoria de la inferencia.
def predecir_pca(modelo, xb):
    return modelo.score(xb)[1]


def predecir_dpca(modelo, xb):
    w = xb[0]
    runs = np.zeros((len(w), 2), dtype=int)
    return modelo.score(w, runs=runs, samples=np.arange(1, len(w) + 1))[1][-1:]


def predecir_kpca(modelo, xb):
    return modelo.score(xb)[1]


def predecir_ae(modelo, xb):
    import torch

    red = modelo["red"]
    red.eval()
    with torch.no_grad():
        T = torch.tensor(modelo["escalador"].transform(np.asarray(xb)), dtype=torch.float32)
        return ((red(T) - T) ** 2).sum(dim=1).numpy()


def predecir_convae(modelo, xb):
    """El Conv-AE en linea: xb es (1, w, 52), la ventana que termina en la muestra nueva."""
    import torch

    red = modelo["red"]
    red.eval()
    v = np.asarray(xb[0])
    with torch.no_grad():
        T = torch.from_numpy(np.ascontiguousarray(modelo["escalador"].transform(v), dtype=np.float32))[None]
        return ((red(T) - T) ** 2).mean(dim=(1, 2)).numpy()


def medir_un_metodo(metodo: str, cfg: dict, root, P1) -> dict:
    """Lo que corre cada proceso nuevo: carga solo sus datos, fija los hilos y mide."""
    from threadpoolctl import threadpool_limits

    c = parametros_coste(cfg)
    decisiones = P1.validar_decisiones(cfg)
    lim = P1.parametros_limites(cfg, provisional=False)
    n_parada, _ = P1.resolver_normales_parada(cfg, decisiones["normales_ajuste"],
                                              decisiones["normales_calibracion"], False)
    ids = P1.repartir_normales(decisiones["normales_ajuste"], decisiones["normales_calibracion"],
                               n_parada, config.require(cfg, "protocolo.semilla"), P1.MAXIMO_NORMALES)
    maximo = config.require(cfg, "datos.runs_desarrollo")
    normales = P1.cargar_mirados(0, "train", ids["ajuste"] + ids["cal"], root, P1.MAXIMO_NORMALES)
    prueba = P1.cargar_mirados(0, "test", [ID_INFERENCIA], root, maximo)
    X_inf = data.values(prueba.sort_values("sample"))

    baselines = {b["nombre"]: b for b in decisiones["baselines"]}
    if metodo in ("pca", "dpca"):
        dec_uno = {**decisiones, "baselines": [baselines[metodo]]}
        fit = lambda: P1.ajustar_baselines(dec_uno, cfg, normales, ids, lim)[metodo]   # noqa: E731
        if metodo == "dpca":
            X_infer, predict = ventanas(X_inf, baselines[metodo]["lags"]), predecir_dpca
        else:
            X_infer, predict = X_inf, predecir_pca
    elif metodo == "kpca":
        fit = lambda: P1.ajustar_kpca(cfg, normales, ids)                                # noqa: E731
        X_infer, predict = X_inf, predecir_kpca
    elif metodo == "ae":
        import torch

        torch.set_num_threads(c["hilos_torch"])
        hp = P1.hp_autoencoder(cfg)
        fit = lambda: P1.ajustar_autoencoder(cfg, normales, ids, hp, lim["quantile_method"])  # noqa: E731
        if hp["arquitectura"] == "conv_lyu":                 # una ventana de w muestras por muestra nueva
            X_infer, predict = ventanas(X_inf, int(hp["ventana"]) - 1), predecir_convae
        else:
            X_infer, predict = X_inf, predecir_ae
    else:
        raise ValueError(f"metodo {metodo!r} no es uno de {METODOS}")

    with threadpool_limits(limits=c["hilos_blas"]):
        fila = cost.measure_cost(fit, predict, X_infer, method=metodo, batch_size=c["batch_size"],
                                 n_repeats_fit=c["n_repeats_fit"], n_warmup_fit=c["n_warmup_fit"],
                                 n_repeats_infer=c["n_repeats_infer"], n_warmup_infer=c["n_warmup_infer"],
                                 infer_memory=MEMORIA[c["memoria_reportada"]])
    fila.update({"maquina_referencia": c["maquina_referencia"], "hilos_blas_declarados": c["hilos_blas"],
                 "hilos_torch_declarados": c["hilos_torch"], "ajuste_incluye": c["ajuste_incluye"],
                 "inferencia_simulacion": ID_INFERENCIA, "inferencia_entradas": len(X_infer),
                 "n_normales_ajuste": len(ids["ajuste"]), "n_normales_calibracion": len(ids["cal"]),
                 "ae_arquitectura": P1.hp_autoencoder(cfg)["arquitectura"] if metodo == "ae" else None,
                 "hp_ae": json.dumps(P1.hp_autoencoder(cfg), default=list, sort_keys=True) if metodo == "ae" else None})
    return fila


def _argumentos(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="baseline.yaml (por defecto, el de tfmfdd.config)")
    p.add_argument("--root", default=None, help="carpeta de los Parquet de Rieth (o TFM_RIETH_DIR)")
    p.add_argument("--out", default=None, help="carpeta de salida (por defecto results/summary)")
    p.add_argument("--metodos", nargs="+", default=None, help=f"subconjunto de {METODOS} (por defecto, todos)")
    p.add_argument("--un-metodo", default=None, help=argparse.SUPPRESS)       # uso interno: el proceso hijo
    p.add_argument("--fila", default=None, help=argparse.SUPPRESS)            # donde el hijo deja su fila
    return p.parse_args(argv)


def ejecutar(argv=None) -> int:
    args = _argumentos(argv)
    P1 = _cargar_p1()
    cfg, info_cfg = config.load_baseline(args.config, with_info=True)
    root = Path(args.root) if args.root else None

    if args.un_metodo:                                                 # proceso hijo
        fila = medir_un_metodo(args.un_metodo, cfg, root, P1)
        Path(args.fila).write_text(json.dumps(provenance._serializable(fila)), encoding="utf-8")
        return 0

    contexto = provenance.run_context(__file__)
    try:
        c = parametros_coste(cfg)
        declarados = [x["nombre"] for x in config.require(cfg, "compromiso.deteccion.candidatos")]
        metodos = declarados if args.metodos is None else list(args.metodos)
        if not set(metodos) <= set(declarados) or not set(metodos) <= set(METODOS):
            raise ValueError(f"--metodos {metodos}: tienen que estar en {declarados}")
    except (KeyError, TypeError, ValueError) as exc:
        print(f"C1 no se ejecuta: {exc}", file=sys.stderr)
        return 2
    if "ae" in metodos and importlib.util.find_spec("torch") is None:
        print("C1 no se ejecuta: el autoencoder necesita PyTorch; instalalo o quita ae de --metodos.",
              file=sys.stderr)
        return 2
    huellas = P1.huellas_manifiesto(data._carpeta_rieth(root)[0], ["train_fault00.parquet",
                                                                  "test_fault00.parquet"])
    if huellas["discrepancias"]:
        print(f"C1 no se ejecuta: {huellas['discrepancias']} no coinciden con el manifiesto; no se abre nada.",
              file=sys.stderr)
        return 2

    filas = []
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(RAIZ), os.environ.get("PYTHONPATH")]))}
    with tempfile.TemporaryDirectory() as tmp:
        for m in metodos:
            destino = Path(tmp) / f"{m}.json"
            orden = [sys.executable, str(Path(__file__).resolve()), "--un-metodo", m, "--fila", str(destino)]
            if args.config:
                orden += ["--config", str(args.config)]
            if args.root:
                orden += ["--root", str(args.root)]
            print(f"Midiendo {m} en un proceso nuevo...")
            r = subprocess.run(orden, env=env, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"C1: fallo al medir {m}:\n{r.stdout}\n{r.stderr}", file=sys.stderr)
                return 1
            filas.append(json.loads(destino.read_text(encoding="utf-8")))

    tabla = pd.DataFrame(filas)
    if "infer_time_per_sample_s_median" in tabla:
        tabla["log10_inferencia_s"] = np.log10(tabla["infer_time_per_sample_s_median"])
    out = Path(args.out) if args.out else RAIZ / "results" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(out / SALIDA, index=False)
    provenance.write_provenance(out / SALIDA, config=cfg, config_files=[info_cfg],
                                ids={"inferencia": {"fichero": "test_fault00", "simulationRun": [ID_INFERENCIA]}},
                                extra={"manifiesto_rieth": huellas, "coste": c, "metodos": metodos},
                                script=__file__, argv=sys.argv[1:] if argv is None else argv, **contexto)
    print(f"Guardado en {out / SALIDA} (con su .provenance.json)")
    return 0


def main(argv=None) -> None:
    sys.exit(ejecutar(argv))


if __name__ == "__main__":
    main()
