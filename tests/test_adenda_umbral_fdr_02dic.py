"""Pruebas de la adenda del 02/12/2026: el umbral de la racha al azar del retardo.

Fijan las claves nuevas en los dos yaml y la fila del registro; comprueban que
la sensibilidad de min_fdr se puede recalcular con las columnas de
metrics.evaluate_run (sin otra ejecucion), que las columnas de persistencia
existen, y el nucleo de experiments/D1_racha_azar_normales.py: la probabilidad
exacta de la racha (independiente y de Markov) frente a una simulacion, y la
tabla con alarmas independientes y agrupadas, y la del limite del protocolo.
Al final, D1 de punta a punta
sobre Parquet SINTETICOS con PCA y DPCA.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tfmfdd import config, data, metrics, provenance

RAIZ = Path(__file__).resolve().parents[1]
YAMLS = (RAIZ / "configs" / "baseline.yaml", RAIZ / "tfmfdd" / "configs" / "baseline.yaml")


def _cargar(nombre):
    ruta = RAIZ / "experiments" / f"{nombre}.py"
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


D1 = _cargar("D1_racha_azar_normales")


# ------------------------------------------------------------------ el yaml y el registro

def test_claves_nuevas_en_los_dos_yaml():
    for ruta in YAMLS:
        cfg = config.load_yaml(ruta)
        assert config.get(cfg, "protocolo.min_fdr") == 0.10                      # no cambia
        sens = config.get(cfg, "protocolo.min_fdr_sensibilidad")
        assert sens == [0.05, 0.15] and min(sens) < 0.10 < max(sens)
        assert config.get(cfg, "deteccion.persistencia_retardo") == ["fdr_h1", "fdr_h2", "persistence_gap"]
        bloque = config.get(cfg, "deteccion.racha_azar_normales")
        alpha = config.get(cfg, "protocolo.alpha")
        assert sorted(bloque["tasas"]) == pytest.approx(sorted([1 - alpha, 0.10, *sens]))
        candidatos = [c["nombre"] for c in config.get(cfg, "compromiso.deteccion.candidatos")]
        assert sorted(bloque["metodos"]) == sorted(candidatos)
        assert len(config.pending(cfg)) == 8       # con valor; 19 desde la segunda fila del 2026-12-02, 8 desde el 2026-12-16


def test_fila_del_registro():
    registro = (RAIZ / "docs" / "decisiones.md").read_bytes().decode("ascii")
    filas = [l for l in registro.splitlines()
             if l.startswith("| 2026-12-02 |") and "protocolo.min_fdr_sensibilidad" in l]
    assert len(filas) == 1 and filas[0].count("|") == 5
    for clave in ("protocolo.min_fdr_sensibilidad", "deteccion.persistencia_retardo",
                  "deteccion.racha_azar_normales"):
        assert clave in filas[0]
    fechas = [l[2:12] for l in registro.splitlines() if l.startswith("| 20")]
    assert fechas == sorted(fechas)


# ------------------------------------------------------------------ evaluate_run

def test_la_sensibilidad_se_recalcula_con_las_columnas_de_evaluate_run():
    rng = np.random.default_rng(3)
    for _ in range(40):
        s = rng.normal(size=960)
        s[160:] += rng.uniform(0, 1.5)
        lim = 2.3
        filas = {m: metrics.evaluate_run(s, lim, 160, k=3, min_fdr=m) for m in (0.05, 0.10, 0.15)}
        base = filas[0.10]
        for m, r in filas.items():
            assert r["detected_at_chance"] == bool(base["detected"] and base["fdr"] < m)
        for c in ("fdr_h1", "fdr_h2", "persistence_gap"):
            assert c in base


# ------------------------------------------------------------------ nucleo de D1

def test_hay_racha():
    assert D1.hay_racha(np.array([1, 1, 0, 1, 1, 1, 0], bool), 3)
    assert not D1.hay_racha(np.array([1, 1, 0, 1, 1, 0, 1], bool), 3)


@pytest.mark.parametrize("p, esperado", [(0.01, 0.0008), (0.05, 0.0905), (0.10, 0.5135), (0.15, 0.9010)])
def test_p_racha_independiente_coincide_con_racha_azar_csv(p, esperado):
    assert D1.p_racha_markov(p, 0.0, 800, 3) == pytest.approx(esperado, abs=5e-5)


@pytest.mark.parametrize("p, rho", [(0.05, 0.0), (0.05, 0.3), (0.10, 0.5), (0.02, 0.8)])
def test_p_racha_markov_frente_a_simulacion(p, rho):
    rng = np.random.default_rng(11)
    p11, p10 = p + rho * (1 - p), p * (1 - rho)
    n, reps, hits = 200, 4000, 0
    for _ in range(reps):
        a = np.empty(n, bool)
        a[0] = rng.random() < p
        u = rng.random(n)
        for t in range(1, n):
            a[t] = u[t] < (p11 if a[t - 1] else p10)
        hits += D1.hay_racha(a, 3)
    exacta = D1.p_racha_markov(p, rho, n, 3)
    assert abs(hits / reps - exacta) < 4 * np.sqrt(exacta * (1 - exacta) / reps) + 0.005


def test_tabla_rachas_independiente_y_agrupada():
    rng = np.random.default_rng(5)
    independientes = [rng.normal(size=800) for _ in range(300)]
    agrupadas = []
    for _ in range(300):
        e = rng.normal(size=800)
        x = np.empty(800)
        x[0] = e[0]
        for t in range(1, 800):
            x[t] = 0.9 * x[t - 1] + np.sqrt(1 - 0.81) * e[t]
        agrupadas.append(x)
    t = D1.tabla_rachas({"ind": independientes, "ar": agrupadas}, [0.05, 0.10], 3).set_index(
        ["method", "tasa_objetivo"])
    for f in (0.05, 0.10):
        ind, ar = t.loc[("ind", f)], t.loc[("ar", f)]
        assert ind["fraccion_alarmas_media"] == pytest.approx(f, abs=0.002)
        assert abs(ind["rho_indicadora_lag1"]) < 0.02
        assert abs(ind["p_racha_empirica"] - ind["p_racha_independiente"]) < 0.08
        assert ar["rho_indicadora_lag1"] > 0.5
        assert ar["p_racha_empirica"] > ind["p_racha_empirica"] + 0.1        # agrupadas: mas rachas
    assert (t["n_sims"] == 300).all() and (t["n_muestras_por_sim"] == 800).all()


def test_tabla_limite_far_realizada_y_fraccion_que_pasa_el_umbral():
    rng = np.random.default_rng(8)
    series = [rng.normal(size=800) for _ in range(19)]
    alta = rng.normal(size=800)
    alta[100:300] += 6.0                                 # una simulacion con 200 alarmas seguidas
    series.append(alta)
    lim = 2.326                                          # cuantil 0,99 de la normal
    t = D1.tabla_limite({"m": series}, {"m": lim}, [0.05, 0.10, 0.15], 3).iloc[0]
    assert t["n_sims"] == 20 and t["limite"] == lim
    assert t["far_maxima"] >= 0.25
    assert t["p_fraccion_ge_0.1"] == pytest.approx(1 / 20)          # solo la simulacion alta
    assert t["p_fraccion_ge_0.05"] == pytest.approx(1 / 20)
    assert t["p_fraccion_ge_0.15"] == pytest.approx(1 / 20)
    assert t["sims_con_racha"] >= 1 and t["p_racha_empirica"] == t["sims_con_racha"] / 20


def test_un_nan_no_alarma_y_corta_la_racha():
    s = np.array([5.0, 5.0, np.nan, 5.0, 5.0] + [0.0] * 95)
    t = D1.tabla_rachas({"m": [s]}, [0.04], 3)
    assert t.loc[0, "sims_con_racha"] == 0


# ------------------------------------------------------------------ punta a punta

def _rieth_sintetico(carpeta: Path, n_sims: int = 8) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    carpeta.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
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
        tabla = pa.Table.from_pandas(pd.concat(bloques, ignore_index=True), preserve_index=False)
        pq.write_table(tabla, carpeta / f"{split}_fault00.parquet")
    lineas = ["manifiesto sintetico"]
    for p in sorted(carpeta.glob("*.parquet")):
        lineas.append(f"{p.name} {p.stat().st_size} {provenance.file_sha256(p)}")
    (carpeta / "SHA256SUMS.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return carpeta


def test_d1_de_punta_a_punta_con_pca_y_dpca(tmp_path):
    root = _rieth_sintetico(tmp_path / "rieth")
    cfg = config.load_yaml(YAMLS[0])
    cfg["particion"]["rieth"].update(normales_ajuste=5, normales_calibracion=3, normales_parada=2)
    cfg["datos"]["runs_desarrollo"] = 8
    ruta = tmp_path / "baseline.yaml"
    ruta.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    out = tmp_path / "out"
    codigo = D1.ejecutar(["--config", str(ruta), "--root", str(root), "--out", str(out),
                          "--metodos", "pca", "dpca"])
    assert codigo == 0
    t = pd.read_csv(out / D1.SALIDA)
    assert len(t) == 2 * 4 and set(t["method"]) == {"pca", "dpca"}
    assert (t["n_sims"] == 8).all() and (t["n_muestras_por_sim"] == 800).all()
    assert (t["ventana"] == "[160, null]").all()
    assert np.allclose(t["fraccion_alarmas_media"], t["tasa_objetivo"], atol=0.01)
    assert provenance.read_provenance(out / D1.SALIDA)["csv"] == D1.SALIDA
    lim = pd.read_csv(out / D1.SALIDA_LIMITE)
    assert list(lim["method"]) == ["pca", "dpca"] and (lim["n_sims"] == 8).all()
    for c in ("limite", "far_media", "far_maxima", "p_racha_empirica",
              "p_fraccion_ge_0.05", "p_fraccion_ge_0.1", "p_fraccion_ge_0.15"):
        assert c in lim, c
    assert ((lim["far_media"] >= 0) & (lim["far_media"] <= 1)).all()
    assert provenance.read_provenance(out / D1.SALIDA_LIMITE)["csv"] == D1.SALIDA_LIMITE


def test_d1_metodo_no_declarado_se_niega(tmp_path, capsys):
    assert D1.ejecutar(["--metodos", "svm", "--out", str(tmp_path)]) == 2
    assert "D1 no se ejecuta" in capsys.readouterr().err
