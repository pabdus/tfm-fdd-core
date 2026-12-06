"""El Conv-AE de Lyu et al. (2026) como autoencoder del OE3 y las simulaciones de Lyu (fila del 2026-12-06).

Sin datos de Rieth: series sinteticas. Comprueban el estadistico (ventanas dentro de cada simulacion,
NaN en las w - 1 primeras, la Ecuacion 6), los brazos del factor 1 sobre el mismo modelo, que el
denso del C00 sigue igual, la inferencia en linea del C1, las negativas de H1 si el P1 o el C1 no se
hicieron con el autoencoder del yaml, y la tabla de Lyu (I1) con su solapamiento con la prueba.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfmfdd import config, data, limits, provenance

RAIZ = Path(__file__).resolve().parents[1]


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / "experiments" / f"{nombre}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = mod
    spec.loader.exec_module(mod)
    return mod


P1 = _cargar("P1_piloto_varianza")
H1 = _cargar("H1_deteccion_confirmatoria")
I1 = _cargar("I1_simulaciones_lyu")


def _cfg():
    return config.load_baseline(RAIZ / "configs" / "baseline.yaml")


def _normales(ids, n=120, semilla=0):
    rng = np.random.default_rng(semilla)
    filas = []
    for s in ids:
        X = np.cumsum(rng.normal(size=(n, data.N_VARS)), axis=0) * 0.05 + rng.normal(size=(n, data.N_VARS))
        d = pd.DataFrame(X, columns=data.VAR_NAMES)
        d.insert(0, "sample", np.arange(1, n + 1))
        d.insert(0, "simulationRun", s)
        d.insert(0, "faultNumber", 0)
        filas.append(d)
    return pd.concat(filas, ignore_index=True)


IDS = {"tr": [1, 2], "es": [3], "cal": [4, 5, 6], "ajuste": [1, 2, 3]}


def _hp_conv(cfg, epocas=2):
    hp = P1.hp_autoencoder(cfg)
    assert hp["arquitectura"] == "conv_lyu"
    hp["epocas_max"] = epocas
    return hp


def test_yaml_del_autoencoder():
    cfg = _cfg()
    hp = P1.hp_autoencoder(cfg)
    assert hp == {"arquitectura": "conv_lyu", "ventana": 40, "filtros": 64, "nucleo": 3, "filtros_latentes": 128,
                  "lr": 0.00853432554832179, "lote": 128, "epocas_max": 100, "paciencia": 10, "mejora_min": 0.0,
                  "paso_ventanas_entrenamiento": 1}
    otro = copy.deepcopy(cfg)
    otro["autoencoder"]["arquitectura"] = "denso_c00"
    denso = P1.hp_autoencoder(otro)
    assert {k: v for k, v in denso.items() if k != "arquitectura"} == P1.HP_AE   # el del C00, sin cambios
    otro["autoencoder"]["arquitectura"] = "otro"
    with pytest.raises(P1.DecisionPendiente):
        P1.hp_autoencoder(otro)
    # las dos copias del yaml, iguales
    assert (RAIZ / "configs" / "baseline.yaml").read_bytes() == (RAIZ / "tfmfdd" / "configs" / "baseline.yaml").read_bytes()
    # la arquitectura entra en la huella de las reglas
    assert "autoencoder" in H1.CLAVES_REGLAS and "ablaciones.brazos_factor1_ae" in H1.CLAVES_REGLAS
    otro["autoencoder"]["arquitectura"] = "denso_c00"
    assert H1.huella_reglas(otro) != H1.huella_reglas(cfg)


def test_ventanas_y_estadistico_conv():
    torch = pytest.importorskip("torch")
    Z = np.arange(10 * 3, dtype=float).reshape(10, 3)
    V = P1.ventanas_simulacion(Z, 4)
    assert V.shape == (7, 4, 3) and np.array_equal(V[0], Z[0:4]) and np.array_equal(V[-1], Z[6:10])
    assert P1.ventanas_simulacion(Z, 4, paso=3).shape == (3, 4, 3)
    assert P1.ventanas_simulacion(Z[:3], 4).shape == (0, 4, 3)
    hp = {"filtros": 8, "nucleo": 3, "filtros_latentes": 16}
    torch.manual_seed(0)
    red = P1.construir_convae(3, hp)
    s = P1.estadistico_conv(red, Z, 4)
    assert np.isnan(s[:3]).all() and np.isfinite(s[3:]).all()
    # Ecuacion 6: el error cuadratico medio de la ventana que termina en k
    with torch.no_grad():
        T = torch.tensor(Z[2:6], dtype=torch.float32)[None]
        a_mano = float(((red(T) - T) ** 2).mean())
    assert np.isclose(s[5], a_mano, rtol=1e-5)


def test_conv_ajuste_brazos_y_puntuacion():
    pytest.importorskip("torch")
    cfg = _cfg()
    hp = _hp_conv(cfg)
    normales = _normales(range(1, 7))
    ae = P1.ajustar_autoencoder(cfg, normales, IDS, hp, "linear")
    assert ae["arquitectura"] == "conv_lyu" and ae["ventana"] == 40 and ae["epocas"] <= 2
    assert ae["n_tr"] == 2 * (120 - 39) and ae["n_cal"] == 3 * (120 - 39)
    # el umbral: cuantil protocolo.alpha de los errores de las ventanas de calibracion
    e_cal = P1.errores_normales_ae(ae, normales, IDS["cal"])
    assert e_cal.size == ae["n_cal"]
    assert np.isclose(ae["umbral"], limits.limit_empirical(e_cal, alpha=0.99, method="linear"))
    lim = P1.brazos_factor1_ae(cfg, normales, {**IDS, "reservada_14": [4, 5]}, ae, "linear",
                               ["limpio", "en_muestra", "reservada_14", "lyu_p98_65"])
    e_tr = P1.errores_normales_ae(ae, normales, IDS["tr"])
    assert lim["limpio"] == ae["umbral"]
    assert np.isclose(lim["en_muestra"], limits.limit_empirical(e_tr, alpha=0.99, method="linear"))
    assert P1.PERCENTIL_LYU == 98.65427130589171
    assert np.isclose(lim["lyu_p98_65"], np.percentile(e_tr, P1.PERCENTIL_LYU))
    assert np.isclose(lim["reservada_14"], limits.limit_empirical(
        P1.errores_normales_ae(ae, normales, [4, 5]), alpha=0.99, method="linear"))
    # una simulacion: NaN en las 39 primeras; el puntuador del P1 y el de H1, iguales
    X = data.values(normales[normales["simulationRun"] == 6].sort_values("sample"))
    nombre, puntuar = P1.puntuador_ae(ae)
    s, u = puntuar(X)
    assert nombre == "ae" and u == ae["umbral"] and np.isnan(s[:39]).all() and np.isfinite(s[39:]).all()
    assert np.array_equal(s, P1.estadistico_ae(ae, X), equal_nan=True)
    with pytest.raises(P1.DecisionPendiente):
        P1.brazos_factor1_ae(cfg, normales, IDS, ae, "linear", ["otro"])


def test_denso_sigue_igual():
    pytest.importorskip("torch")
    cfg = _cfg()
    normales = _normales(range(1, 7))
    hp = dict(P1.HP_AE, epocas_max=2)
    ae = P1.ajustar_autoencoder(cfg, normales, IDS, hp, "linear")
    assert ae["arquitectura"] == "denso_c00"
    X = data.values(normales[normales["simulationRun"] == 6].sort_values("sample"))
    assert np.array_equal(P1.estadistico_ae(ae, X), P1.error_reconstruccion(ae["red"], ae["escalador"].transform(X)))
    lim = P1.brazos_factor1_ae(cfg, normales, IDS, ae, "linear", ["limpio", "en_muestra"])
    e_tr = P1.error_reconstruccion(ae["red"], ae["escalador"].transform(
        data.values(normales[normales["simulationRun"].isin(IDS["tr"])])))
    assert np.isclose(lim["en_muestra"], limits.limit_empirical(e_tr, alpha=0.99, method="linear"))


def test_c1_inferencia_en_linea_del_conv():
    pytest.importorskip("torch")
    C1 = _cargar("C1_coste_detectores")
    cfg = _cfg()
    normales = _normales(range(1, 7))
    ae = P1.ajustar_autoencoder(cfg, normales, IDS, _hp_conv(cfg), "linear")
    X = data.values(normales[normales["simulationRun"] == 6].sort_values("sample"))
    V = C1.ventanas(X, ae["ventana"] - 1)
    assert V.shape == (120 - 39, 40, data.N_VARS)
    s = P1.estadistico_ae(ae, X)
    en_linea = np.concatenate([C1.predecir_convae(ae, V[i:i + 1]) for i in (0, 10, len(V) - 1)])
    assert np.allclose(en_linea, s[[39, 49, 119]], rtol=1e-5)


def _p1_c1(carpeta: Path, hp_p1, hp_c1):
    """Una procedencia del P1 del autoencoder con hp_ae = hp_p1 y un C1 cuya fila del autoencoder midio
    hp_c1 (None: un C1 de antes del 2026-12-06, sin esas columnas)."""
    carpeta.mkdir(parents=True)
    (carpeta / H1.P1_AE).write_text("a\n1\n", encoding="utf-8")
    provenance.provenance_path(carpeta / H1.P1_AE).write_text(json.dumps({"config": {"hp_ae": hp_p1}}),
                                                              encoding="utf-8")
    c1 = carpeta / "C1_coste_detectores.csv"
    fila = {"method": ["pca", "ae"]}
    if hp_c1 is not None:
        fila["ae_arquitectura"] = [None, hp_c1["arquitectura"]]
        fila["hp_ae"] = [None, json.dumps(hp_c1, default=list, sort_keys=True)]
    pd.DataFrame(fila).to_csv(c1, index=False)
    return carpeta, c1


def test_h1_exige_p1_y_c1_del_mismo_autoencoder(tmp_path, monkeypatch):
    cfg = _cfg()
    hp = P1.hp_autoencoder(cfg)
    monkeypatch.setattr(H1.provenance, "read_provenance", lambda ruta: json.loads(
        provenance.provenance_path(Path(ruta)).read_text(encoding="utf-8")))
    H1.comprobar_autoencoder(hp, *_p1_c1(tmp_path / "a", hp, hp), P1.HP_AE)          # todo cuadra
    with pytest.raises(H1.NoSeEjecuta, match="Repite el P1"):
        H1.comprobar_autoencoder(hp, *_p1_c1(tmp_path / "b", dict(P1.HP_AE), hp), P1.HP_AE)  # P1 con el denso
    with pytest.raises(H1.NoSeEjecuta, match="repite el C1"):
        H1.comprobar_autoencoder(hp, *_p1_c1(tmp_path / "c", hp, None), P1.HP_AE)    # C1 viejo, sin la columna
    otra_ventana = {**hp, "ventana": 30}
    with pytest.raises(H1.NoSeEjecuta, match="repite el C1"):
        H1.comprobar_autoencoder(hp, *_p1_c1(tmp_path / "e", hp, otra_ventana), P1.HP_AE)  # C1 con otro hp
    # la rama del denso acepta el P1 y el C1 de antes (sin la arquitectura escrita)
    otro = copy.deepcopy(cfg)
    otro["autoencoder"]["arquitectura"] = "denso_c00"
    viejo = {k: list(v) if isinstance(v, tuple) else v for k, v in P1.HP_AE.items()}
    H1.comprobar_autoencoder(P1.hp_autoencoder(otro), *_p1_c1(tmp_path / "d", viejo, None), P1.HP_AE)


def test_rutas_confirmadas_incluyen_lyu():
    nombres = {p.name for p in H1.rutas_confirmadas(RAIZ / "results" / "summary")}
    assert {"lyu_simulaciones_3294bc4.csv", "I1_simulaciones_lyu.py"} <= nombres


def test_i1_simulaciones_de_lyu():
    t = I1.reconstruir()
    assert I1.comprobar_conteos(t) == []
    guardada = pd.read_csv(I1.SALIDA)
    assert guardada.equals(t)
    assert I1.main(["--comprobar"]) == 0
    # sin los fallos 3, 9 y 15 en ninguna parte
    assert not set(t["faultNumber"]) & {3, 9, 15}
    # el solapamiento con la prueba confirmatoria (la limitacion que se declara), con n = 100
    pares = I1.pares_ajuste()
    ids = pd.read_csv(RAIZ / "configs" / "referencias" / "rieth_ids_prerregistro.csv", comment="#")
    prueba = set(ids.loc[(ids["conjunto"] == "prueba") & (ids["orden"] <= 100), "simulationRun"])
    tocados = {r for f, r in pares if r in prueba}
    assert len(tocados) == 60
    assert sum(1 for f, r in pares if r in prueba) == 92
    assert len({r for f, r in pares if f == 0} & prueba) == 7
    assert not {f for f, r in pares} & {3, 9, 15}
