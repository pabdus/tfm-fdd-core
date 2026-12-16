"""Pruebas de experiments/K2_analisis_diagnostico.py con matrices sinteticas.

Ninguna lee una salida confirmatoria: las matrices de confusion, las predicciones y las
alarmas son sinteticas, con los tamanos registrados (8 replicas, 12 simulaciones de prueba
por clase, muestras 161 a 960, 91 niveles de eta).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfmfdd import config

RAIZ = Path(__file__).resolve().parents[1]


def _modulo(ruta: Path, nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


K2 = _modulo(RAIZ / "experiments" / "K2_analisis_diagnostico.py", "K2_analisis_diagnostico")
CFG = config.load_yaml(RAIZ / "configs" / "baseline.yaml")
P = K2.parametros(CFG)
METODOS = {"rf": 0.85, "knn": 0.75, "svm": 0.70, "lstm": 0.80}     # acierto medio por clase en la prueba


def _matriz(rng, totales, acierto) -> np.ndarray:
    """Matriz 21 x 21 con el total de cada fila y un acierto parecido en cada clase."""
    M = np.zeros((21, 21), dtype=np.int64)
    for c, n in enumerate(totales):
        a = float(np.clip(acierto + rng.normal(0, 0.03), 0.05, 0.99))
        M[c, c] = int(round(n * a))
        otros = [j for j in range(21) if j != c]
        M[c, otros] = rng.multinomial(int(n - M[c, c]), np.full(20, 1 / 20))
    return M


def _filas(M, **clave) -> pd.DataFrame:
    r, p = np.meshgrid(range(21), range(21), indexing="ij")
    return pd.DataFrame({**clave, "clase_real": r.ravel(), "clase_predicha": p.ravel(), "n": M.ravel()})


def _confusion(rng, sin_lstm=False) -> pd.DataFrame:
    partes = []
    n_pru = [12 * 800] * 21
    for metodo, acierto in METODOS.items():
        if sin_lstm and metodo == "lstm":
            continue
        s = K2.submuestreo_de(metodo, P)
        for r in range(1, 9):
            for part in ("simulacion", "muestra"):
                est = [K2.n_estimacion_por_clase(metodo, c, P) for c in range(21)] if part == "simulacion" \
                    else [3000] * 21
                sube = 0.0 if part == "simulacion" else 0.12             # el optimismo de la particion por muestra
                partes.append(_filas(_matriz(rng, est, acierto + sube), replica=r, metodo=metodo, submuestreo=s,
                                     particion=part, conjunto="estimacion", eta="1.0"))
                partes.append(_filas(_matriz(rng, n_pru, acierto), replica=r, metodo=metodo, submuestreo=s,
                                     particion=part, conjunto="prueba", eta="1.0"))
            for e in P["niveles"][1:]:
                partes.append(_filas(_matriz(rng, n_pru, acierto - 0.04 * (e - 1)), replica=r, metodo=metodo,
                                     submuestreo=s, particion="simulacion", conjunto="prueba", eta=f"{e:.1f}"))
    return pd.concat(partes, ignore_index=True)


@pytest.fixture(scope="module")
def entradas(tmp_path_factory):
    base = tmp_path_factory.mktemp("k2")
    rng = np.random.default_rng(2026_12_16)
    conf = _confusion(rng)
    clas = base / "oe2.csv"
    conf[conf["metodo"] != "lstm"].to_csv(clas, index=False)
    lstm = base / "lstm.csv"
    conf[conf["metodo"] == "lstm"].to_csv(lstm, index=False)
    coste = base / "coste.csv"
    pd.DataFrame({"method": ["rf", "knn", "svm", "lstm"],
                  "log10_inferencia_s": [-4.0, -3.5, -3.8, -3.0]}).to_csv(coste, index=False)
    return {"base": base, "conf": conf, "clas": clas, "lstm": lstm, "coste": coste}


# ------------------------------------------------------------------ validacion

def test_parametros_registrados():
    assert P["R"] == 8 and P["desde"] == 161 and P["hasta"] == 960 and P["n_por_sim_prueba"] == 800
    assert P["delta"] == 0.02 and P["alpha"] == 0.05 and P["confianza"] == 0.99
    assert len(P["niveles"]) == 91 and P["candidatos"] == ["rf", "knn", "svm", "lstm"]
    assert K2.n_estimacion_por_clase("rf", 0, P) == 1000 and K2.n_estimacion_por_clase("rf", 5, P) == 960
    assert K2.n_estimacion_por_clase("lstm", 0, P) == 924 == K2.n_estimacion_por_clase("lstm", 9, P)
    # 4 de eta = 1.0 y 90 niveles con ruido: 94 matrices por replica y metodo
    assert len(K2.matrices_esperadas(P, ["rf"])) == 94


def test_entradas_sinteticas_validas(entradas):
    errores, avisos = K2.validar_confusion(K2.leer_confusion([entradas["clas"], entradas["lstm"]]), P)
    assert errores == []
    assert any("secundario de rf" in a for a in avisos)


def test_validacion_detecta_lo_que_no_es_lo_registrado(entradas, tmp_path):
    d = entradas["conf"].copy()
    d.loc[d.index[d["conjunto"] == "prueba"][0], "n"] += 1       # una clase de la prueba sin sus 9.600
    d.loc[d.index[d["conjunto"] == "estimacion"][0], "n"] += 1   # y una de la estimacion por simulacion
    d = d[~((d["metodo"] == "svm") & (d["eta"] == "5.0") & (d["replica"] == 3))]      # falta una matriz
    d.loc[d["metodo"] == "lstm", "eta"] = d.loc[d["metodo"] == "lstm", "eta"].replace({"2.0": "2"})
    ruta = tmp_path / "malo.csv"
    d.to_csv(ruta, index=False)
    errores, _ = K2.validar_confusion(K2.leer_confusion([ruta]), P)
    texto = " | ".join(errores)
    for esperado in ("eta sin un decimal", "svm: faltan 1 matrices", "lstm: faltan 8 matrices", "prueba:",
                     "estimacion por simulacion:"):
        assert esperado in texto, esperado
    assert K2.ejecutar(["--ensayo", "--confusion", str(ruta), "--out", str(tmp_path / "o")]) == 2
    assert not (tmp_path / "o").exists()


def test_valores_con_otro_nombre_se_normalizan(entradas, tmp_path):
    d = entradas["conf"].head(441 * 2).copy()
    d["metodo"] = d["metodo"].str.upper()
    d["conjunto"] = d["conjunto"].replace({"estimacion": "Estimación"})
    ruta = tmp_path / "nombres.csv"
    d.to_csv(ruta, index=False)
    leido = K2.leer_confusion([ruta])
    assert set(leido["metodo"]) == {"rf"} and set(leido["conjunto"]) <= {"estimacion", "prueba"}
    d["particion"] = d["particion"].map({"simulacion": "b_por_simulacion", "muestra": "a_por_muestra"})
    d.to_csv(ruta, index=False)
    assert set(K2.leer_confusion([ruta])["particion"]) <= {"simulacion", "muestra"}   # nombres de Jonathan
    d["particion"] = "otra"
    d.to_csv(ruta, index=False)
    with pytest.raises(K2.NoSeAnaliza, match="particion"):
        K2.leer_confusion([ruta])


# ------------------------------------------------------------------ metricas

def test_f1_por_clase_igual_que_diagnosis_metrics():
    from tfmfdd import metrics
    rng = np.random.default_rng(1)
    y = rng.integers(0, 21, 5000)
    p = np.where(rng.random(5000) < 0.7, y, rng.integers(0, 21, 5000))
    M = np.zeros((21, 21), dtype=np.int64)
    np.add.at(M, (y, p), 1)
    ref = metrics.diagnosis_metrics(y, p, include_normal=False)
    m = K2.metricas_matriz(M, P)
    assert m["macro_f1"] == pytest.approx(ref["macro_f1"])
    assert m["macro_f1_rest"] == pytest.approx(ref["macro_f1_rest"])
    assert m["macro_f1_hard"] == pytest.approx(ref["macro_f1_hard"])
    from tfmfdd import robustness
    assert m["error_eq3"] == pytest.approx(robustness.error_rate(y, p, metric="eq3", labels=list(range(21))))


# ------------------------------------------------------------------ de punta a punta (sin dos etapas)

@pytest.fixture(scope="module")
def salida(entradas):
    out = entradas["base"] / "out"
    codigo = K2.ejecutar(["--ensayo", "--confusion", str(entradas["clas"]), str(entradas["lstm"]),
                          "--coste", str(entradas["coste"]), "--out", str(out),
                          "--tramo-copiado", str(entradas["base"] / "no_esta.csv")])
    assert codigo == 0
    return out


def test_contrastes_del_oe2(salida):
    c = pd.read_csv(salida / "K2_contrastes_oe2.csv")
    assert c.groupby("familia").size().to_dict() == {"principal": 6, "lstm": 2}
    assert (c["family_m"] == c["filas_registradas"]).all()
    assert set(c["clean"]) == {"prueba"} and set(c["arm"]) == {"estimacion"} and set(c["unit"]) == {"replica"}
    assert (c["n"] == 8).all() and (c["margin"] == 0.02).all()
    # la particion por muestra infla la estimacion 12 puntos: relevante; la de simulacion no: equivalente
    assert set(c.loc[c["particion"] == "muestra", "desenlace"]) == {"relevante"}
    assert set(c.loc[c["particion"] == "simulacion", "desenlace"]) == {"equivalente"}
    assert (c.loc[c["particion"] == "muestra", "hl_estimate"] > 0.05).all()


def test_optimismo_por_replica_y_descriptivos(salida):
    o = pd.read_csv(salida / "K2_optimismo_por_replica.csv")
    assert len(o) == 4 * 2 * 8
    assert np.allclose(o["optimismo_macro_f1"], o["macro_f1_estimacion"] - o["macro_f1_prueba"])
    d = pd.read_csv(salida / "K2_optimismo_descriptivo.csv")
    assert set(d["papel"]) == {"contraste", "parcial, descriptivo"}
    assert len(d) == 4 * 2 * 3


def test_compromiso_y_clase_normal(salida):
    comp = pd.read_csv(salida / "K2_compromiso_diagnostico.csv")
    assert comp["metodo"].tolist() == ["rf", "knn", "svm", "lstm"]
    assert comp.loc[comp["elegido"], "metodo"].tolist() == ["rf"]       # el de mas macro-F1 y el mas barato
    assert not comp["desviacion"].any()
    assert comp["far_normal_media"].between(0, 1).all()
    pasos = pd.read_csv(salida / "K2_compromiso_pasos.csv")
    assert pasos["paso"].iloc[0] == "macro_f1_rest"
    pc = pd.read_csv(salida / "K2_por_clase.csv")
    assert set(pc["clase"]) == set(range(21)) and pc["f1"].between(0, 1).all()


def test_robustez(salida):
    ind = pd.read_csv(salida / "K2_robustez_indice.csv")
    assert len(ind) == 4 * 2 and (ind["n_levels"] == 91).all() and (ind["delta_eta"].round(10) == 0.1).all()
    assert np.allclose(ind["j_ril"], ind["i_yy"] + ind["d_p"] + ind["delta_i"])
    assert (ind["n_e_min"] == 8).all() and (ind["confidence"] == 0.99).all()
    curvas = pd.read_csv(salida / "K2_robustez_curvas.csv")
    eq3 = curvas[(curvas["metodo"] == "rf") & (curvas["metrica"] == "eq3")]
    assert eq3["mean_error"].iloc[-1] > eq3["mean_error"].iloc[0]       # el error sube con el ruido


def test_matrices_sumadas_y_procedencia(salida):
    s = pd.read_csv(salida / "K2_matrices_sumadas.csv")
    g = s[(s["metodo"] == "svm") & (s["particion"] == "simulacion")].groupby("clase_real")["n"].sum()
    assert (g == 8 * 12 * 800).all()
    assert (salida / "K2_contrastes_oe2.provenance.json").is_file()


def test_sin_coste_no_hay_compromiso(entradas, tmp_path):
    assert K2.ejecutar(["--ensayo", "--confusion", str(entradas["clas"]), str(entradas["lstm"]),
                        "--out", str(tmp_path / "o")]) == 0
    assert not (tmp_path / "o" / "K2_compromiso_diagnostico.csv").exists()


def test_sin_ensayo_se_niega_fuera_de_git(entradas, tmp_path, monkeypatch):
    """La ejecucion que cuenta exige el repositorio limpio y etiquetado (aqui no lo esta)."""
    H1 = _modulo(RAIZ / "experiments" / "H1_deteccion_confirmatoria.py", "H1_para_k2")

    def niega(*a, **k):
        raise H1.NoSeEjecuta("repositorio con cambios")
    monkeypatch.setattr(K2, "_modulo", lambda nombre: H1 if nombre.startswith("H1") else _modulo(
        RAIZ / "experiments" / f"{nombre}.py", nombre))
    monkeypatch.setattr(H1, "comprobar_paquete", lambda: None)
    monkeypatch.setattr(H1, "comprobar_git", niega)
    assert K2.ejecutar(["--confusion", str(entradas["clas"]), "--out", str(tmp_path / "o")]) == 2


def test_solo_validar(entradas, capsys):
    assert K2.ejecutar(["--solo-validar", "--confusion", str(entradas["clas"]), str(entradas["lstm"])]) == 0
    assert "entradas validas" in capsys.readouterr().out


# ------------------------------------------------------------------ dos etapas

def test_dos_etapas_a_mano():
    """Una replica, un metodo, una simulacion normal y una con el fallo 1, 4 muestras cada una."""
    pred = pd.DataFrame({"replica": 1, "metodo": "rf", "simulationRun": [7] * 8,
                         "faultNumber": [0] * 4 + [1] * 4, "sample": [161, 162, 163, 164] * 2,
                         "clase_predicha": [0, 2, 0, 0, 1, 0, 1, 5]})
    al = pred[["replica", "simulationRun", "faultNumber", "sample"]].copy()
    al["alarma"] = [0, 1, 1, 0, 1, 1, 0, 1]
    al["alarma_racha3"] = [0, 0, 0, 0, 0, 0, 0, 1]
    t = K2.dos_etapas(pred, al, P)
    rep = t["K2_dos_etapas_por_replica.csv"].set_index("variante")
    # normal: final = [0, 2, 0, 0] -> FAR 1/4; la muestra 163 alarma y el clasificador dice normal: cancelacion correcta
    assert rep.loc["por_muestra", "far_sistema"] == 0.25
    assert rep.loc["por_muestra", "cancelaciones_correctas"] == 1
    # fallo: alarma en 161, 162 y 164; predicho 1, 0, 5 -> correcta solo la 161; la 162 es cancelacion erronea
    assert rep.loc["por_muestra", "cancelaciones_erroneas"] == 1
    assert rep.loc["por_muestra", "tasa_diagnostico_tras_alarma_macro"] == pytest.approx(1 / 3)
    assert rep.loc["por_muestra", "acierto_extremo_a_extremo_macro"] == pytest.approx(1 / 4)
    assert rep.loc["por_muestra", "fraccion_nunca_diagnosticada"] == 0.0
    # con la racha, solo alarma la 164 (predicha 5): nunca se diagnostica el fallo 1
    assert rep.loc["racha_causal_3", "far_sistema"] == 0.0
    assert rep.loc["racha_causal_3", "fraccion_nunca_diagnosticada"] == 1.0


def test_validar_predicciones_con_la_matriz(entradas):
    """Las predicciones de una replica tienen que dar su matriz de prueba y cruzar con las alarmas."""
    grupos = pd.read_csv(P["grupos"], comment="#")
    ids = grupos.loc[grupos["replica"] == 1, "simulationRun"].to_numpy()
    rng = np.random.default_rng(3)
    f, s, m = np.meshgrid(range(21), ids, range(161, 961), indexing="ij")
    pred = pd.DataFrame({"replica": 1, "metodo": "rf", "simulationRun": s.ravel(), "faultNumber": f.ravel(),
                         "sample": m.ravel()})
    pred["clase_predicha"] = np.where(rng.random(len(pred)) < 0.8, pred["faultNumber"], rng.integers(0, 21, len(pred)))
    M = np.zeros((21, 21), dtype=np.int64)
    np.add.at(M, (pred["faultNumber"], pred["clase_predicha"]), 1)
    conf = _filas(M, replica=1, metodo="rf", submuestreo=10, particion="simulacion", conjunto="prueba", eta="1.0")
    al = pred[["replica", "simulationRun", "faultNumber", "sample"]].assign(alarma=1, alarma_racha3=1)
    assert K2.validar_predicciones(pred, al, conf, P) == []
    otra = pred.copy()
    otra.loc[0, "clase_predicha"] = (otra.loc[0, "clase_predicha"] + 1) % 21
    assert any("no dan su matriz" in e for e in K2.validar_predicciones(otra, al, conf, P))
    assert any("sin pareja" in e for e in K2.validar_predicciones(pred, al.iloc[1:], conf, P))
