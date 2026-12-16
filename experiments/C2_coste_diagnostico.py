"""C2: coste de los clasificadores del diagnostico con el procedimiento comun (coste.* del yaml).

Adenda del diagnostico (docs/decisiones.md, 2026-12-16, fila 1, G): el tiempo de inferencia
por muestra de los cuatro candidatos se mide como en deteccion (C1): lote 1, coste.hilos_blas
y coste.hilos_torch, en la maquina de referencia (coste.maquina_referencia), con datos de
desarrollo y ninguna simulacion confirmatoria. Es el segundo paso de compromiso.diagnostico
(log10_inferencia_s), y el resto de columnas va a la tabla de coste de la memoria.

Lo que hace, para RF, kNN y SVM (diagnostico.clasificadores), cada uno en un PROCESO NUEVO que
solo carga sus datos (este script se llama a si mismo con --un-metodo), como C1:

- Ajuste: el del analisis principal con el tamano del confirmatorio, sobre simulaciones de
  desarrollo: las simulaciones 1 a 9 de los ficheros train de las 21 clases (ya miradas), con
  data.split_runs(9, fractions=(0.6, 0.2, 0.2), seed=42) (diagnostico.particion_rieth): las 5
  de entrenamiento; en las clases con fallo, sin las muestras 1 a 20 (etiqueta_prefallo =
  descartar); submuestreo 10 dentro de cada clase y simulacion; el escalador del protocolo
  (preprocessing.Scaler con las normales del entrenamiento) y el clasificador con la
  configuracion registrada y random_state = 42 + 1 (la replica 1). 5.050 filas.
- Inferencia: la simulacion 1 de test_fault00 (desarrollo), una muestra cada vez (lote 1).
- cost.measure_cost con coste.n_warmup_fit, n_repeats_fit, n_warmup_infer y n_repeats_infer;
  la memoria de la inferencia en un proceso aparte (coste.memoria_reportada).

La LSTM no se mide aqui (su codigo es del repositorio de Cesar): su fila, medida en esta misma
maquina con cost.measure_cost y los mismos parametros, se anade con --anadir (un CSV con la
columna method = lstm y las de cost.measure_cost). El resultado tiene la columna
log10_inferencia_s que lee experiments/K2_analisis_diagnostico.py con --coste.

Uso (en el PC de referencia):

    python experiments/C2_coste_diagnostico.py --root C:\\Users\\pabdu\\datos_tfm\\tep_rieth
    python experiments/C2_coste_diagnostico.py --root ... --anadir C:\\ruta\\coste_lstm.csv

Salida: results/summary/C2_coste_diagnostico.csv con su .provenance.json.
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
SALIDA = "C2_coste_diagnostico.csv"
METODOS = ("rf", "knn", "svm")
ID_INFERENCIA = 1                      # la simulacion 1 de test_fault00, de desarrollo
REPLICA_DE_REFERENCIA = 1              # la semilla del modelo es la de la replica 1: 42 + 1


def _modulo(nombre: str):
    ruta = Path(__file__).resolve().parent / f"{nombre}.py"
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def parametros(cfg: dict) -> dict:
    rep = config.require(cfg, "diagnostico.particion_rieth")
    funcion = rep["reparto_funcion"]
    if funcion != "data.split_runs(9, fractions=(0.6, 0.2, 0.2), seed=42)":
        raise ValueError(f"diagnostico.particion_rieth.reparto_funcion = {funcion!r}: C2 solo conoce la registrada")
    if config.require(cfg, "diagnostico.etiqueta_prefallo") != "descartar":
        raise ValueError("diagnostico.etiqueta_prefallo: C2 solo conoce descartar")
    return {"n_sim": int(rep["simulaciones_por_clase"]), "reparto": rep["reparto"],
            "submuestreo": int(rep["submuestreo_principal"]),
            "semilla_modelo": int(rep["semilla_modelos_base"]) + REPLICA_DE_REFERENCIA,
            "clasificadores": config.require(cfg, "diagnostico.clasificadores"),
            "maximo": int(config.require(cfg, "datos.runs_desarrollo"))}


def fabrica(metodo: str, P: dict):
    """El Pipeline del OE2 (escalador del protocolo + clasificador) con la configuracion registrada."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.svm import SVC

    from tfmfdd.preprocessing import Scaler

    h = P["clasificadores"][metodo]
    if metodo == "rf":
        clf = RandomForestClassifier(n_estimators=int(h["n_estimators"]), random_state=P["semilla_modelo"], n_jobs=1)
    elif metodo == "knn":
        clf = KNeighborsClassifier(n_neighbors=int(h["n_neighbors"]), n_jobs=1)
    elif metodo == "svm":
        clf = SVC(kernel=h["kernel"], C=float(h["C"]), gamma=h["gamma"], random_state=P["semilla_modelo"])
    else:
        raise ValueError(f"metodo {metodo!r} no es uno de {METODOS}")
    return Pipeline([("escalado", Scaler(normal_label=0)), ("clf", clf)])


def entrenamiento(P: dict, root, P1) -> tuple[np.ndarray, np.ndarray]:
    """Las filas de ajuste: 5 de las simulaciones 1 a 9 de cada clase, sin el prefallo, submuestreo 10."""
    tr, _va, _es = data.split_runs(P["n_sim"], fractions=(0.6, 0.2, 0.2), seed=42)
    ids = sorted(int(i) for i in tr)
    if len(ids) != P["reparto"]["entrenar"]:
        raise ValueError(f"split_runs da {len(ids)} simulaciones de entrenamiento y el yaml dice {P['reparto']['entrenar']}")
    onset = data.fault_onset("train", "rieth")
    partes = []
    for k in range(21):
        d = P1.cargar_mirados(k, "train", ids, root, P["maximo"])
        if k > 0:
            d = d[d["sample"] > onset]
        d = d.sort_values(["simulationRun", "sample"])
        d = d[d.groupby("simulationRun").cumcount().to_numpy() % P["submuestreo"] == 0]
        partes.append(d)
    pool = pd.concat(partes, ignore_index=True)
    return data.values(pool), pool["faultNumber"].to_numpy()


def predecir(modelo, xb):
    return modelo.predict(xb)


def medir_un_metodo(metodo: str, cfg: dict, root) -> dict:
    from threadpoolctl import threadpool_limits

    C1, P1 = _modulo("C1_coste_detectores"), _modulo("P1_piloto_varianza")
    c = C1.parametros_coste(cfg)
    P = parametros(cfg)
    X, y = entrenamiento(P, root, P1)
    prueba = P1.cargar_mirados(0, "test", [ID_INFERENCIA], root, P["maximo"])
    X_inf = data.values(prueba.sort_values("sample"))
    fit = lambda: fabrica(metodo, P).fit(X, y)                                       # noqa: E731
    with threadpool_limits(limits=c["hilos_blas"]):
        fila = cost.measure_cost(fit, predecir, X_inf, method=metodo, batch_size=c["batch_size"],
                                 n_repeats_fit=c["n_repeats_fit"], n_warmup_fit=c["n_warmup_fit"],
                                 n_repeats_infer=c["n_repeats_infer"], n_warmup_infer=c["n_warmup_infer"],
                                 infer_memory=C1.MEMORIA[c["memoria_reportada"]])
    fila.update({"maquina_referencia": c["maquina_referencia"], "hilos_blas_declarados": c["hilos_blas"],
                 "hilos_torch_declarados": c["hilos_torch"], "ajuste_incluye": "escalador_y_clasificador",
                 "filas_ajuste": int(len(y)), "inferencia_simulacion": ID_INFERENCIA,
                 "inferencia_entradas": int(len(X_inf)), "semilla_modelo": P["semilla_modelo"],
                 "configuracion": json.dumps(P["clasificadores"][metodo], sort_keys=True)})
    return fila


def anadir_externas(tabla: pd.DataFrame, rutas) -> tuple[pd.DataFrame, dict]:
    """Filas medidas fuera (la LSTM), con log10_inferencia_s calculado igual."""
    huellas = {}
    for ruta in rutas or []:
        ext = pd.read_csv(ruta)
        if "method" not in ext or "infer_time_per_sample_s_median" not in ext:
            raise ValueError(f"{ruta}: necesita las columnas method e infer_time_per_sample_s_median "
                             "(las de cost.measure_cost)")
        repetidos = sorted(set(ext["method"]) & set(tabla["method"]))
        if repetidos:
            raise ValueError(f"{ruta}: {repetidos} ya estan medidos por C2")
        huellas[str(ruta)] = provenance.file_sha256(ruta, text=True)
        tabla = pd.concat([tabla, ext.assign(origen=Path(ruta).name)], ignore_index=True)
    return tabla, huellas


def _argumentos(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="carpeta de los Parquet de Rieth (o TFM_RIETH_DIR)")
    p.add_argument("--out", default=None, help="carpeta de salida (por defecto results/summary)")
    p.add_argument("--metodos", nargs="+", default=list(METODOS), help=f"subconjunto de {METODOS}")
    p.add_argument("--anadir", nargs="+", default=None, help="CSV con filas medidas fuera (la LSTM)")
    p.add_argument("--un-metodo", default=None, help=argparse.SUPPRESS)       # uso interno: el proceso hijo
    p.add_argument("--fila", default=None, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def ejecutar(argv=None) -> int:
    args = _argumentos(argv)
    cfg, info_cfg = config.load_baseline(None, with_info=True)
    root = Path(args.root) if args.root else None
    if args.un_metodo:                                                 # proceso hijo
        fila = medir_un_metodo(args.un_metodo, cfg, root)
        Path(args.fila).write_text(json.dumps(provenance._serializable(fila)), encoding="utf-8")
        return 0
    contexto = provenance.run_context(__file__)
    try:
        C1 = _modulo("C1_coste_detectores")
        c = C1.parametros_coste(cfg)
        P = parametros(cfg)
        if not set(args.metodos) <= set(METODOS):
            raise ValueError(f"--metodos {args.metodos}: tienen que estar en {METODOS}")
    except (KeyError, TypeError, ValueError) as exc:
        print(f"C2 no se ejecuta: {exc}", file=sys.stderr)
        return 2
    P1 = _modulo("P1_piloto_varianza")
    nombres = [f"train_fault{k:02d}.parquet" for k in range(21)] + ["test_fault00.parquet"]
    huellas_rieth = P1.huellas_manifiesto(data._carpeta_rieth(root)[0], nombres)
    if huellas_rieth["discrepancias"]:
        print(f"C2 no se ejecuta: {huellas_rieth['discrepancias']} no coinciden con el manifiesto; no se abre nada.",
              file=sys.stderr)
        return 2
    filas = []
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(RAIZ), os.environ.get("PYTHONPATH")]))}
    with tempfile.TemporaryDirectory() as tmp:
        for m in args.metodos:
            destino = Path(tmp) / f"{m}.json"
            orden = [sys.executable, str(Path(__file__).resolve()), "--un-metodo", m, "--fila", str(destino)]
            if args.root:
                orden += ["--root", str(args.root)]
            print(f"Midiendo {m} en un proceso nuevo...", flush=True)
            r = subprocess.run(orden, env=env, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"C2: fallo al medir {m}:\n{r.stdout}\n{r.stderr}", file=sys.stderr)
                return 1
            filas.append(json.loads(destino.read_text(encoding="utf-8")))
    tabla = pd.DataFrame(filas).assign(origen="C2")
    try:
        tabla, huellas = anadir_externas(tabla, args.anadir)
    except (OSError, ValueError) as exc:
        print(f"C2 no se ejecuta: {exc}", file=sys.stderr)
        return 2
    tabla["log10_inferencia_s"] = np.log10(tabla["infer_time_per_sample_s_median"].astype(float))
    out = Path(args.out) if args.out else RAIZ / "results" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(out / SALIDA, index=False)
    provenance.write_provenance(out / SALIDA, config=cfg, config_files=[info_cfg],
                                ids={"inferencia": {"fichero": "test_fault00", "simulationRun": [ID_INFERENCIA]},
                                     "ajuste": "simulaciones 1 a 9 de los ficheros train (desarrollo)"},
                                extra={"coste": c, "metodos": list(args.metodos), "externas": huellas,
                                       "manifiesto_rieth": huellas_rieth},
                                script=__file__, argv=sys.argv[1:] if argv is None else argv, **contexto)
    print(tabla[["method", "infer_time_per_sample_s_median", "log10_inferencia_s"]].to_string(index=False))
    print(f"Guardado en {out / SALIDA} (con su .provenance.json)")
    return 0


def main(argv=None) -> None:
    sys.exit(ejecutar(argv))


if __name__ == "__main__":
    main()
