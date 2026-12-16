"""Pruebas de la adenda del diagnostico (docs/decisiones.md, dos filas del 2026-12-16).

Fijan los valores del yaml (las dos copias), el CSV de grupos de la prueba independiente
(la regla de H1 con R = 8), la rejilla y el ruido de la robustez, las dos filas del
registro y el script de alarmas del KPCA (experiments/K1_alarmas_kpca_diagnostico.py),
este con datos sinteticos. Ninguna lee un Parquet real.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfmfdd import config, robustness

RAIZ = Path(__file__).resolve().parents[1]
YAMLS = (RAIZ / "configs" / "baseline.yaml", RAIZ / "tfmfdd" / "configs" / "baseline.yaml")
GRUPOS = RAIZ / "configs" / "referencias" / "Grupos_prueba_diagnostico_8x12_12dic.csv"


def _modulo(ruta: Path, nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


H1 = _modulo(RAIZ / "experiments" / "H1_deteccion_confirmatoria.py", "H1_deteccion_confirmatoria")
K1 = _modulo(RAIZ / "experiments" / "K1_alarmas_kpca_diagnostico.py", "K1_alarmas_kpca_diagnostico")


# ------------------------------------------------------------------ yaml

def test_valores_en_los_dos_yaml():
    assert YAMLS[0].read_bytes() == YAMLS[1].read_bytes()
    cfg = config.load_yaml(YAMLS[0])
    assert config.get(cfg, "diagnostico.etiqueta_prefallo") == "descartar"
    assert config.get(cfg, "diagnostico.unidad_analisis") == "replica"
    assert config.get(cfg, "contrastes.delta.macro_f1") == 0.02
    assert config.get(cfg, "compromiso.diagnostico.candidatos") == [
        {"nombre": "rf", "familia": 2}, {"nombre": "knn", "familia": 2},
        {"nombre": "svm", "familia": 2}, {"nombre": "lstm", "familia": 3}]
    rep = config.get(cfg, "diagnostico.particion_rieth")
    assert rep["replicas"] == 8 and rep["simulaciones_por_clase"] == 9
    assert rep["ids_entrenamiento"] == [421, 492]
    assert 421 + rep["replicas"] * rep["simulaciones_por_clase"] - 1 == 492
    assert rep["reparto"] == {"entrenar": 5, "validar": 2, "estimar": 2}
    assert sum(rep["reparto"].values()) == rep["simulaciones_por_clase"]
    assert rep["semilla_modelos_base"] == 42 and rep["semilla_reparto_muestra"] == "42 + r"
    assert rep["diseno"] == "compartidos"
    assert rep["prueba_independiente_fuera"] == [408, 436, 465, 477]
    assert rep["muestras_evaluadas"] == [161, 960] and rep["estimacion_lstm_desde"] == 39
    assert rep["submuestreo_principal"] == 10 and rep["submuestreo_secundario"] == 1
    assert (RAIZ / rep["prueba_independiente"]) == GRUPOS
    fam = config.get(cfg, "diagnostico.contrastes_oe2.familias")
    assert fam["principal"]["filas"] == 6 and fam["lstm"]["filas"] == 2
    assert config.get(cfg, "diagnostico.contrastes_oe2.delta") == "contrastes.delta.macro_f1"
    lstm = config.get(cfg, "diagnostico.clasificadores.lstm")
    assert lstm["ventana"] == 39 and lstm["paso_ventana"] == 10 and lstm["capas"] == [32, 32, 32]
    assert rep["estimacion_lstm_desde"] == lstm["ventana"]          # primera ventana completa
    assert config.get(cfg, "diagnostico.dos_etapas.clasificadores") == ["rf", "knn", "svm"]
    assert len(config.get(cfg, "diagnostico.formato_salida.confusion_largo")) == 9


def test_robustez_del_diagnostico_y_lo_que_sigue_pendiente():
    cfg = config.load_yaml(YAMLS[0])
    rob = config.get(cfg, "robustez")
    assert rob["niveles_diagnostico"] == {"inicio": 1.0, "fin": 10.0, "paso": 0.1, "n": 91}
    assert rob["tipo_ruido"] == "gaussian" and rob["variables"] == "all"
    assert rob["n_repeticiones"] == 1 and rob["numeros_comunes"] is True
    assert rob["metrica_diagnostico"] == "eq3" and rob["confianza"] == 0.99
    assert rob["agrupacion_ruido"] == ["faultNumber", "simulationRun"]
    assert rob["metrica_diagnostico"] in robustness.ERROR_METRICS
    pendientes = config.pending(cfg)
    assert {"robustez.niveles_deteccion", "robustez.metrica_deteccion", "robustez.limite"} <= set(pendientes)
    assert len(pendientes) == 8                 # 19 hasta esta adenda
    for clave in ("diagnostico.etiqueta_prefallo", "contrastes.delta.macro_f1",
                  "compromiso.diagnostico.candidatos", "robustez.niveles_diagnostico"):
        assert clave not in pendientes


def test_rejilla_de_91_niveles():
    cfg = config.load_yaml(YAMLS[0])
    n = config.get(cfg, "robustez.niveles_diagnostico")
    niveles = np.round(np.linspace(n["inicio"], n["fin"], n["n"]), 1)
    assert len(niveles) == 91 and niveles[0] == 1.0 and niveles[-1] == 10.0
    assert np.allclose(np.diff(niveles), n["paso"])
    assert [f"{e:.1f}" for e in niveles[:3]] == ["1.0", "1.1", "1.2"]     # eta con un decimal (K)
    np.testing.assert_array_equal(robustness._comprobar_niveles(niveles), niveles)


# ------------------------------------------------------------------ ruido

def _ruido(X, groups, eta=2.0, seed=43):
    """La version con ruido de nivel eta, como la genera la fila 2 (J), menos X."""
    for _, e, _, Xr in robustness.noisy_versions(
            X, [1.0, eta], np.ones(X.shape[1]), noise_type="gaussian", seed=seed, n_repeats=1,
            variables="all", common_random_numbers=True, groups=groups):
        if e == eta:
            return Xr - X


def test_ruido_por_simulacion_no_depende_del_orden_ni_de_las_demas():
    """Con groups = (faultNumber, simulationRun), cada simulacion recibe el mismo ruido
    la ordene cada metodo como la ordene y vaya con las simulaciones que vaya."""
    n, p = 960, 52
    X = np.zeros((2 * n, p))
    g = np.vstack([np.column_stack([np.full(n, f), np.full(n, s)]) for f, s in ((0, 7), (3, 9))])
    a = _ruido(X, g)
    orden = np.r_[n:2 * n, 0:n]                                   # la otra simulacion primero
    b = _ruido(X[orden], g[orden])
    np.testing.assert_array_equal(a, b[np.argsort(orden)])
    sola = _ruido(X[n:], g[n:])                                   # sin la otra simulacion
    np.testing.assert_array_equal(a[n:], sola)
    # con numeros comunes, el nivel solo escala la misma realizacion: raiz(eta - 1)
    np.testing.assert_allclose(_ruido(X, g, eta=5.0), 2.0 * a)


def test_el_ruido_se_genera_sobre_las_960_muestras():
    """Si un metodo generara el ruido solo sobre las muestras 161 a 960, no veria el mismo
    ruido que la LSTM: por eso la fila 2 (J) lo genera sobre las 960 y recorta despues."""
    n, p = 960, 52
    g = np.column_stack([np.full(n, 1), np.full(n, 421)])
    completo = _ruido(np.zeros((n, p)), g)[160:]
    recortado = _ruido(np.zeros((n - 160, p)), g[160:])
    assert not np.allclose(completo, recortado)


# ------------------------------------------------------------------ grupos de prueba

def test_grupos_de_prueba_con_la_regla_de_h1():
    cfg = config.load_yaml(YAMLS[0])
    grupos = K1.leer_grupos(GRUPOS)
    R = config.get(cfg, "diagnostico.particion_rieth.replicas")
    ids = H1.ids_prueba(H1.leer_ids(H1.IDS_CSV), 100)
    esperado = H1.grupos_prueba(cfg, ids, R)
    assert sorted(grupos) == list(range(1, R + 1))
    for r in grupos:
        assert grupos[r] == sorted(int(i) for i in esperado[r - 1])
        assert len(grupos[r]) == len(ids) // R == 12
    todos = sorted(i for v in grupos.values() for i in v)
    fuera = sorted(set(ids.tolist()) - set(todos))
    assert fuera == config.get(cfg, "diagnostico.particion_rieth.prueba_independiente_fuera")
    # la regla con R = 12 es la de la deteccion (12 grupos de 8)
    assert H1.grupos_prueba(cfg, ids, 12).shape == (12, 8)


# ------------------------------------------------------------------ registro

def test_filas_del_registro():
    registro = (RAIZ / "docs" / "decisiones.md").read_bytes().decode("ascii")
    filas = [l for l in registro.splitlines() if l.startswith("| 2026-12-16 |")]
    assert len(filas) == 2 and all(f.count("|") == 5 for f in filas)
    uno, dos = filas
    for texto in ("Adenda del diagnostico antes de la primera ejecucion confirmatoria de diagnostico",
                  "SIN haber mirado ninguna simulacion confirmatoria del diagnostico",
                  "R = 8 replicas", "ids 421 a 492", "data.split_runs(9, fractions=(0.6, 0.2, 0.2), seed=42)",
                  "Reparto al azar del brazo por muestra: semilla 42 + r en los cuatro metodos",
                  "Grupos_prueba_diagnostico_8x12_12dic.csv", "408, 436, 465 y 477",
                  "diagnostico.etiqueta_prefallo = descartar",
                  "se puntuan las muestras 39 a 500 en todas las simulaciones",
                  "contrastes.delta.macro_f1 = 0,02", "stats.compare_arms con effect_test"):
        assert texto in uno, texto
    for texto in ("segunda parte", "Brazo descriptivo de dos etapas", "racha causal de 3",
                  "J_RIL = I_yy + D_p + Delta_I", "Delta_eta = 0,1 (91 niveles",
                  "np.round(np.linspace(1.0, 10.0, 91), 1)", "confianza 0,99",
                  "common_random_numbers = True", "groups = (faultNumber, simulationRun)",
                  "antes del escalado de cada metodo", "13,6 h en la SVM", "2,9 h en la LSTM",
                  "Formato comun de salida"):
        assert texto in dos, texto
    fechas = [l[2:12] for l in registro.splitlines() if l.startswith("| 20")]
    assert fechas == sorted(fechas)


# ------------------------------------------------------------------ K1, funciones

def test_racha_causal_de_3():
    a = np.array([1, 1, 1, 0, 1, 1, 1, 1, 0], dtype=bool)
    np.testing.assert_array_equal(K1.racha_causal(a), [0, 0, 1, 0, 0, 0, 1, 1, 0])
    assert not K1.racha_causal(np.ones(2, dtype=bool)).any()


def test_alarmas_de_simulacion_recorta_y_usa_el_contexto():
    spe = np.zeros(960)
    spe[158:161] = 5.0                                  # muestras 159, 160 y 161
    out = K1.alarmas_de_simulacion(spe, 1.0, np.arange(1, 961), 161, 960)
    assert out["sample"].tolist() == list(range(161, 961))
    assert out["alarma"].iloc[0] == 1 and out["alarma"].iloc[1:].sum() == 0
    assert out["alarma_racha3"].iloc[0] == 1            # la racha usa la 159 y la 160
    assert out["alarma_racha3"].sum() == 1
    igual = K1.alarmas_de_simulacion(np.full(960, 1.0), 1.0, np.arange(1, 961), 161, 960)
    assert igual["alarma"].sum() == 0                   # sobre el umbral, estricto (metrics.alarms)
    with pytest.raises(K1.NoSeEjecuta):
        K1.alarmas_de_simulacion(spe[1:], 1.0, np.arange(2, 961), 161, 960)


def test_comparar_limites():
    t = K1.comparar_limites({1: 0.30, 2: 0.31}, {1: 0.30, 2: 0.30}, 1e-6)
    assert t["coincide"].tolist() == [True, False]
    with pytest.raises(K1.NoSeEjecuta):
        K1.comparar_limites({3: 0.3}, {1: 0.3}, 1e-6)


def test_k1_sin_ensayo_no_acepta_entradas_propias(tmp_path):
    assert K1.ejecutar(["--grupos", str(GRUPOS), "--out", str(tmp_path)]) == 2


# ------------------------------------------------------------------ K1, de punta a punta

def test_k1_de_punta_a_punta_con_datos_sinteticos(tmp_path):
    pytest.importorskip("pyarrow")
    T = _modulo(RAIZ / "tests" / "test_h1_h2_confirmatorio_02dic.py", "test_h1_h2_para_k1")
    root = T._rieth_sintetico(tmp_path / "rieth", list(range(1, 13)), list(range(101, 105)))
    ids = tmp_path / "ids.csv"
    filas = []
    for r in (1, 2):
        roles = ["entrenar_ae", "entrenar_ae", "parar_ae", "calibrar", "calibrar", "calibrar"]
        for o, (sim, rol) in enumerate(zip(range(6 * r - 5, 6 * r + 1), roles), start=1):
            filas.append(("normales_train_fault00", r, rol, o, sim))
    for o, sim in enumerate(range(104, 100, -1), start=1):
        filas.append(("prueba", None, "prueba", o, sim))
    pd.DataFrame(filas, columns=["conjunto", "replica", "rol", "orden", "simulationRun"]).to_csv(ids, index=False)
    grupos = tmp_path / "grupos.csv"
    pd.DataFrame({"replica": [1, 1, 2, 2], "simulationRun": [101, 102, 103, 104]}).to_csv(grupos, index=False)
    modelos = tmp_path / "H1_modelos.csv"
    pd.DataFrame({"replica": [1, 2], "method": "kpca", "arm": "limpio", "spe_limit": [123.0, 123.0]}).to_csv(
        modelos, index=False)
    out = tmp_path / "out"
    base = ["--ensayo", "--root", str(root), "--ids-csv", str(ids), "--grupos", str(grupos),
            "--modelos-h1", str(modelos), "--out", str(out), "--fallos", "0", "1", "3"]
    # 1) los limites no coinciden: no exporta alarmas
    assert K1.ejecutar(base) == 2
    lim = pd.read_csv(out / K1.SALIDA_LIMITES)
    assert not lim["coincide"].any() and not (out / K1.SALIDA_ALARMAS).exists()
    # 2) con los limites de "H1" iguales a los reajustados, exporta
    lim.rename(columns={"spe_limit": "x"}).assign(method="kpca", arm="limpio", spe_limit=lim["spe_limit"])[
        ["replica", "method", "arm", "spe_limit"]].to_csv(modelos, index=False)
    assert K1.ejecutar(base) == 0
    al = pd.read_csv(out / K1.SALIDA_ALARMAS)
    assert list(al.columns) == K1.COLUMNAS
    assert len(al) == 2 * 2 * 3 * 800                   # replicas x simulaciones x clases x muestras
    assert al["sample"].min() == 161 and al["sample"].max() == 960
    assert set(al.loc[al["replica"] == 1, "simulationRun"]) == {101, 102}
    assert (al["alarma_racha3"] <= al["alarma"]).all()
    assert not al.duplicated(["replica", "simulationRun", "faultNumber", "sample"]).any()
    # el fallo 1 (efecto grande) alarma mas que la normal; el reajuste es determinista
    tasa = al.groupby("faultNumber")["alarma"].mean()
    assert tasa[1] > tasa[0] and tasa[0] < 0.2
    np.testing.assert_allclose(pd.read_csv(out / K1.SALIDA_LIMITES)["dif_relativa"], 0.0, atol=1e-12)


# ------------------------------------------------------------------ K1, comprobaciones de la ejecucion real

def test_k1_no_pide_a_git_lo_que_esta_en_results_raw(tmp_path, monkeypatch):
    """H1_modelos.csv vive en results/raw (fuera de git): K1 no lo pide confirmado (fallo del
    2026-12-16 con v0.6.1); lo comprueba con su .provenance.json."""
    vistas = {}

    def comprobar_git(rutas):
        vistas["rutas"] = [Path(r).resolve() for r in rutas]
        raise H1.NoSeEjecuta("parada de la prueba")
    monkeypatch.setattr(H1, "comprobar_paquete", lambda: None)
    monkeypatch.setattr(H1, "comprobar_git", comprobar_git)
    monkeypatch.setattr(K1, "_modulo", lambda nombre: H1)
    real = tmp_path / "rieth"
    real.mkdir()
    assert K1.ejecutar(["--root", str(real), "--out", str(tmp_path / "o")]) == 2     # sin traceback
    raw = (RAIZ / "results" / "raw").resolve()
    assert vistas["rutas"] and not any(raw in r.parents for r in vistas["rutas"])


def test_k1_comprueba_h1_modelos_con_su_procedencia(tmp_path):
    from tfmfdd import provenance
    ruta = tmp_path / "H1_modelos.csv"
    pd.DataFrame({"replica": [1], "method": ["kpca"], "arm": ["limpio"], "spe_limit": [0.3]}).to_csv(ruta, index=False)
    with pytest.raises(K1.NoSeEjecuta):
        K1.comprobar_modelos_h1(ruta)                       # sin procedencia
    provenance.write_provenance(ruta, config={}, extra={"ensayo": False}, machine=False, git={})
    assert K1.comprobar_modelos_h1(ruta)["csv_sha256"] == provenance.file_sha256(ruta, text=True)
    ruta.write_text(ruta.read_text() + "2,kpca,limpio,0.4\n")
    with pytest.raises(K1.NoSeEjecuta, match="SHA-256"):
        K1.comprobar_modelos_h1(ruta)
    provenance.write_provenance(ruta, config={}, extra={"ensayo": True}, machine=False, git={})
    with pytest.raises(K1.NoSeEjecuta, match="ensayo"):
        K1.comprobar_modelos_h1(ruta)
