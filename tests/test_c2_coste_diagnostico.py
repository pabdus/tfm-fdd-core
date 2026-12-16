"""Pruebas de experiments/C2_coste_diagnostico.py con Parquet sinteticos (ninguna simulacion real)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfmfdd import config, data

RAIZ = Path(__file__).resolve().parents[1]


def _modulo(ruta: Path, nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C2 = _modulo(RAIZ / "experiments" / "C2_coste_diagnostico.py", "C2_coste_diagnostico")
P1 = _modulo(RAIZ / "experiments" / "P1_piloto_varianza.py", "P1_para_c2")
CFG = config.load_yaml(RAIZ / "configs" / "baseline.yaml")


@pytest.fixture(scope="module")
def rieth(tmp_path_factory):
    pytest.importorskip("pyarrow")
    carpeta = tmp_path_factory.mktemp("rieth_c2")
    rng = np.random.default_rng(5)

    def df(n, fault, sim):
        X = rng.normal(size=(n, 52)) + (fault * 0.3 if fault else 0.0)
        d = pd.DataFrame(X.astype(np.float32), columns=data.VAR_NAMES)
        d.insert(0, "sample", np.arange(1, n + 1, dtype=np.int16))
        d.insert(0, "simulationRun", np.full(n, sim, dtype=np.int16))
        d.insert(0, "faultNumber", np.full(n, fault, dtype=np.int16))
        return d
    for k in range(21):
        pd.concat([df(500, k, s) for s in range(1, 10)], ignore_index=True).to_parquet(
            carpeta / f"train_fault{k:02d}.parquet", index=False)
    df(960, 0, 1).to_parquet(carpeta / "test_fault00.parquet", index=False)
    return carpeta


def test_parametros_y_fabricas():
    P = C2.parametros(CFG)
    assert P["n_sim"] == 9 and P["submuestreo"] == 10 and P["semilla_modelo"] == 43
    rf, knn, svm = (C2.fabrica(m, P) for m in ("rf", "knn", "svm"))
    assert rf.named_steps["clf"].n_estimators == 100 and rf.named_steps["clf"].random_state == 43
    assert knn.named_steps["clf"].n_neighbors == 5
    s = svm.named_steps["clf"]
    assert (s.kernel, s.C, s.gamma, s.random_state) == ("rbf", 1.0, "scale", 43)
    assert rf.named_steps["escalado"].normal_label == 0


def test_entrenamiento_tiene_el_tamano_del_confirmatorio(rieth):
    X, y = C2.entrenamiento(C2.parametros(CFG), rieth, P1)
    # 5 simulaciones; normal 500 -> 50 filas; fallo 480 -> 48 filas; 5 x 50 + 20 x 5 x 48 = 5.050
    assert X.shape == (5050, 52)
    assert (np.bincount(y) == [250] + [240] * 20).all()


def test_de_punta_a_punta_con_knn_y_una_fila_externa(rieth, tmp_path):
    lstm = tmp_path / "coste_lstm.csv"
    pd.DataFrame({"method": ["lstm"], "infer_time_per_sample_s_median": [0.00073]}).to_csv(lstm, index=False)
    out = tmp_path / "out"
    assert C2.ejecutar(["--root", str(rieth), "--metodos", "knn", "--anadir", str(lstm), "--out", str(out)]) == 0
    t = pd.read_csv(out / C2.SALIDA)
    assert t["method"].tolist() == ["knn", "lstm"]
    assert t.loc[0, "filas_ajuste"] == 5050 and t.loc[0, "inferencia_entradas"] == 960
    assert np.allclose(t["log10_inferencia_s"], np.log10(t["infer_time_per_sample_s_median"]))
    assert (out / "C2_coste_diagnostico.provenance.json").is_file()


def test_fila_externa_repetida_o_sin_columnas(tmp_path):
    base = pd.DataFrame({"method": ["rf"], "infer_time_per_sample_s_median": [1e-3]})
    mala = tmp_path / "mala.csv"
    pd.DataFrame({"method": ["lstm"]}).to_csv(mala, index=False)
    with pytest.raises(ValueError, match="columnas"):
        C2.anadir_externas(base, [mala])
    rep = tmp_path / "rep.csv"
    base.to_csv(rep, index=False)
    with pytest.raises(ValueError, match="ya estan"):
        C2.anadir_externas(base, [rep])
