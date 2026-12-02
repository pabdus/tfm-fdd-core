"""Pruebas de experiments/G1_rejilla_ancho_kpca.py (pieza G) y de
experiments/C1_coste_detectores.py (pieza C del 02/12), sobre Parquet SINTETICOS.

G1: los anchos declarados, el regimen del nucleo en los dos extremos, la FAR con
el limite reservado y en muestra, y la ejecucion de punta a punta. C1: el bloque
coste del yaml, las ventanas del DPCA en linea (la ultima muestra de cada ventana
puntua igual que en la trayectoria entera) y la ejecucion de punta a punta con PCA
y DPCA, cada uno en su proceso.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tfmfdd import config, data, provenance
from tfmfdd.kpca import KPCAMonitor
from tfmfdd.pca import PCAMonitor

RAIZ = Path(__file__).resolve().parents[1]
BASELINE = RAIZ / "configs" / "baseline.yaml"


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / "experiments" / f"{nombre}.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


G1 = _cargar("G1_rejilla_ancho_kpca")
C1 = _cargar("C1_coste_detectores")


def _rieth_sintetico(carpeta: Path, n_sims: int = 8) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    carpeta.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    cargas = rng.normal(size=(52, 5))
    for split in ("train", "test"):
        n = data.N_SAMPLES_RIETH[split]
        bloques = []
        for sim in range(1, n_sims + 1):
            X = rng.normal(size=(n, 5)) @ cargas.T + 0.5 * rng.normal(size=(n, 52))
            df = pd.DataFrame(X.astype(np.float32), columns=data.VAR_NAMES)
            df.insert(0, "sample", np.arange(1, n + 1, dtype=np.int16))
            df.insert(0, "simulationRun", np.full(n, sim, dtype=np.int16))
            df.insert(0, "faultNumber", np.zeros(n, dtype=np.int16))
            bloques.append(df)
        pq.write_table(pa.Table.from_pandas(pd.concat(bloques, ignore_index=True), preserve_index=False),
                       carpeta / f"{split}_fault00.parquet")
    lineas = ["manifiesto sintetico"]
    for p in sorted(carpeta.glob("*.parquet")):
        lineas.append(f"{p.name} {p.stat().st_size} {provenance.file_sha256(p)}")
    (carpeta / "SHA256SUMS.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return carpeta


def _cfg_pequeno(tmp_path: Path, **coste) -> Path:
    cfg = config.load_yaml(BASELINE)
    cfg["particion"]["rieth"].update(normales_ajuste=3, normales_calibracion=2, normales_parada=1)
    cfg["datos"]["runs_desarrollo"] = 8
    cfg["coste"].update(coste)
    ruta = tmp_path / "baseline.yaml"
    ruta.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return ruta


@pytest.fixture(scope="module")
def rieth(tmp_path_factory):
    return _rieth_sintetico(tmp_path_factory.mktemp("rieth"))


# ------------------------------------------------------------------ G1

def test_g1_anchos_declarados():
    cfg = config.load_yaml(BASELINE)
    anchos = G1.anchos_declarados(cfg)
    assert anchos == [("multiplo", 0.25), ("multiplo", 0.5), ("multiplo", 1.0), ("multiplo", 2.0),
                      ("multiplo", 4.0), ("fijo", 520.0)]
    cfg["sensibilidad_ancho_kpca"]["fdr"] = "con_fallos"
    with pytest.raises(ValueError, match="no mira fallos"):
        G1.anchos_declarados(cfg)


def test_g1_regimen_del_nucleo_en_los_extremos():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 6))
    E = rng.normal(size=(100, 6))
    estrecho = KPCAMonitor(width_scale=0.01).fit(X, calibration="in_sample")
    ancho = KPCAMonitor(width_scale=100.0).fit(X, calibration="in_sample")
    r_e, r_a = G1.regimen_nucleo(estrecho, E), G1.regimen_nucleo(ancho, E)
    assert r_e["k_par_mediano"] < 1e-6 and r_a["k_par_mediano"] > 0.99     # exp(-1/m)
    assert r_e["diag_centrada_ajuste_mediana"] > 0.9                        # cada muestra, sola
    assert r_a["diag_centrada_ajuste_mediana"] < 0.05                       # todo cerca del centro
    assert r_e["k_vecino_mediana"] < r_a["k_vecino_mediana"]
    assert r_e["diag_centrada_eval_mediana"] > r_a["diag_centrada_eval_mediana"]


def test_g1_far_por_simulacion():
    s = [np.array([0.0, 2.0, 3.0, np.nan]), np.array([5.0, 5.0, 5.0, 5.0])]
    assert list(G1.far_por_sim(s, 1.0)) == [0.5, 1.0]


def test_g1_de_punta_a_punta(tmp_path, rieth):
    # En un subproceso, como desde PowerShell: el KPCA retiene memoria en el proceso de pytest
    # y las pruebas de cost.measure que vienen despues la miden entera (lo mismo que el P1 kpca).
    import os
    import subprocess
    import sys

    out = tmp_path / "out"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(RAIZ), os.environ.get("PYTHONPATH")]))}
    r = subprocess.run([sys.executable, str(RAIZ / "experiments" / "G1_rejilla_ancho_kpca.py"),
                        "--config", str(_cfg_pequeno(tmp_path)), "--root", str(rieth), "--out", str(out)],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t = pd.read_csv(out / G1.SALIDA)
    assert len(t) == 6 and list(t["ancho_tipo"]) == ["multiplo"] * 5 + ["fijo"]
    assert np.allclose(t["multiplo_de_la_mediana"].iloc[:5], [0.25, 0.5, 1, 2, 4])
    assert t["ancho_c"].iloc[5] == 520.0
    assert (t["n_components"].iloc[:5].diff().dropna() <= 0).all()   # mas ancho, menos componentes
    for c in ("far_reservado_media", "far_en_muestra_media", "fit_wall_s", "infer_wall_s_por_muestra",
              "k_par_mediano", "diag_centrada_eval_mediana", "limite_reservado", "limite_en_muestra"):
        assert c in t and t[c].notna().all(), c
    assert (t["n_sims"] == 8).all() and (t["ventana"] == "[160, null]").all()
    assert provenance.read_provenance(out / G1.SALIDA)["csv"] == G1.SALIDA


# ------------------------------------------------------------------ C1

def test_c1_parametros_del_yaml():
    cfg = config.load_yaml(BASELINE)
    c = C1.parametros_coste(cfg)
    assert c["batch_size"] == 1 and c["hilos_blas"] == 1 and c["memoria_reportada"] == "ajuste_e_inferencia"
    cfg["coste"]["batch_size"] = None
    with pytest.raises(ValueError):
        C1.parametros_coste(cfg)


def test_c1_ventana_del_dpca_puntua_como_la_trayectoria():
    rng = np.random.default_rng(4)
    X_fit, X_cal, X = rng.normal(size=(400, 6)), rng.normal(size=(200, 6)), rng.normal(size=(50, 6))
    m = PCAMonitor(variance=0.85, lags=2, spe_method="empirical", t2_method="empirical")
    m.fit(X_fit, runs=np.zeros((400, 2), dtype=int), X_cal=X_cal, runs_cal=np.ones((200, 2), dtype=int),
          calibration="holdout")
    _, spe = m.score(X, runs=np.zeros((50, 2), dtype=int), samples=np.arange(1, 51))
    W = C1.ventanas(X, 2)
    assert W.shape == (48, 3, 6)
    online = np.concatenate([C1.predecir_dpca(m, W[i:i + 1]) for i in range(len(W))])
    assert np.allclose(online, spe[2:])


def test_c1_de_punta_a_punta_con_pca_y_dpca(tmp_path, rieth):
    from tfmfdd import cost

    cost._importar_cloudpickle()       # el suelto o el de joblib, como measure_cost; si no, falla
    import threadpoolctl               # noqa: F401  (llega con scikit-learn)
    out = tmp_path / "out"
    cfg = _cfg_pequeno(tmp_path, n_repeats_fit=1, n_warmup_fit=0, n_repeats_infer=1, n_warmup_infer=1)
    codigo = C1.ejecutar(["--config", str(cfg), "--root", str(rieth), "--out", str(out),
                          "--metodos", "pca", "dpca"])
    assert codigo == 0
    t = pd.read_csv(out / C1.SALIDA)
    assert list(t["method"]) == ["pca", "dpca"]
    assert (t["batch_size"] == 1).all()
    assert list(t["inferencia_entradas"]) == [960, 958]
    assert (t["infer_memory_where"] == "subprocess").all()
    assert np.allclose(t["log10_inferencia_s"], np.log10(t["infer_time_per_sample_s_median"]))
    assert provenance.read_provenance(out / C1.SALIDA)["csv"] == C1.SALIDA
