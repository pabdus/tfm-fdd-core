"""Pruebas de tfmfdd.kpca.KPCAMonitor (paquete del KPCA, 19/11/2026).

El codigo se compara con las reglas de referencia que escribio la adenda del 04/11
(tests/test_adenda_kpca_04nov.py: _ancho, _componentes y _spe), cargadas desde ese
fichero para que una regla no se escriba dos veces. Despues, la calibracion
(reservada y en muestra, como el factor 1), la lectura del bloque kpca con
config.require y lo que el modelo no debe hacer.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tfmfdd import config, limits
from tfmfdd.kpca import KPCAMonitor, median_sq_distance, n_components_for_variance
from tfmfdd.pca import PCAMonitor
from tfmfdd.preprocessing import Scaler

RAIZ = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("adenda_kpca", Path(__file__).with_name("test_adenda_kpca_04nov.py"))
ADENDA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ADENDA)


def _datos(semilla=20261119, n=240, m=6):
    """Normales con estructura no lineal: dos factores latentes y terminos cuadraticos."""
    rng = np.random.default_rng(semilla)
    f = rng.normal(size=(n, 2))
    X = np.column_stack([f[:, 0], f[:, 1], f[:, 0] ** 2, f[:, 0] * f[:, 1],
                         np.sin(f[:, 1]), f[:, 0] + f[:, 1]])[:, :m]
    return X + 0.05 * rng.normal(size=X.shape)


def _cfg():
    return config.load_yaml(RAIZ / "configs" / "baseline.yaml")


# ------------------------------------------------------- las reglas de la adenda

def test_el_ancho_es_el_de_la_adenda():
    X = _datos()
    mon = KPCAMonitor().fit(X[:160], X[160:])
    assert np.isclose(mon.width_, ADENDA._ancho(X[:160]), rtol=1e-12)
    Z = Scaler().fit(X[:160]).transform(X[:160])
    assert np.isclose(median_sq_distance(Z), mon.width_, rtol=1e-12)


def test_ancho_numerico_y_escala_de_la_rejilla():
    X = _datos()
    assert KPCAMonitor(width=520.0).fit(X[:160], X[160:]).width_ == 520.0
    base = KPCAMonitor().fit(X[:160], X[160:]).width_
    doble = KPCAMonitor(width_scale=2.0).fit(X[:160], X[160:]).width_
    assert np.isclose(doble, 2.0 * base, rtol=1e-12)
    with pytest.raises(ValueError):
        KPCAMonitor(width=520.0, width_scale=2.0).fit(X[:160], X[160:])
    for malo in (0.0, -1.0, np.inf, "silverman", True):
        with pytest.raises(ValueError):
            KPCAMonitor(width=malo).fit(X[:160], X[160:])


def test_los_componentes_son_los_de_la_adenda():
    X = _datos()
    for v in (0.5, 0.85, 0.95):
        mon = KPCAMonitor(variance=v).fit(X[:160], X[160:])
        assert mon.n_components_ == ADENDA._componentes(mon.eigenvalues_, v)
        assert np.all(np.diff(mon.eigenvalues_) <= 1e-12) and mon.eigenvalues_.min() >= 0


def test_la_regla_de_componentes_con_los_casos_de_la_adenda():
    """Los casos de test_los_componentes_son_la_regla_de_pcamonitor (adenda del 04/11), con la
    funcion del codigo: desordenados, la fraccion justa y el autovalor negativo, que cuenta como 0
    (en valor absoluto saldrian 4)."""
    for lam, v in (([5, 3, 1, 1], 0.85), ([4, 4, 1, 1], 0.8), ([1, 5, 1, 3], 0.85),
                   ([5, 3, 1, 1, -2.0], 0.85), ([0.1] * 10, 1.0), ([3, 2, 1, 0, 0], 1.0)):
        assert n_components_for_variance(lam, v) == min(ADENDA._componentes(lam, v),
                                                         sum(x > 0 for x in lam)), (lam, v)
    assert n_components_for_variance([5, 3, 1, 1, -2.0], 0.85) == 3
    assert n_components_for_variance([0.1] * 10 + [0.0, 0.0], 1.0) == 10   # el tope: el redondeo daria 13
    with pytest.raises(ValueError):
        n_components_for_variance([0.0, -1e-15], 0.85)


def test_el_spe_es_el_de_la_adenda_entero():
    """El SPE de muestras nuevas coincide con la referencia _spe de la adenda (calculado entero,
    sobre los datos estandarizados con las normales de ajuste)."""
    X = _datos()
    mon = KPCAMonitor().fit(X[:160], X[160:200])
    esc = Scaler().fit(X[:160])
    ref = ADENDA._spe(esc.transform(X[:160]), esc.transform(X[200:]), c=mon.width_, p=mon.n_components_)
    _, spe = mon.score(X[200:])
    assert np.allclose(spe, ref, rtol=1e-8, atol=1e-10)
    assert spe.min() > -1e-9                               # norma al cuadrado: no negativa


def test_spe_lejano_supera_el_limite_y_se_satura():
    """Con nucleo RBF el SPE esta acotado: lejos de todas las normales, k(x, x_j) -> 0, el nucleo
    centrado de la muestra tiende a media(K) - media_col(K) y el SPE a un valor finito, el mismo para
    cualquier muestra lejana (Tan et al., 2020). Una muestra lejana supera el limite, pero alejarla
    mas no lo sube: la magnitud del SPE no mide la del fallo."""
    X = _datos()
    mon = KPCAMonitor().fit(X[:160], X[160:])
    t_lejos = (mon._mean - mon._col_mean) @ mon._proj
    techo = 1.0 + mon._mean - (t_lejos ** 2).sum()
    lejos = mon.score(X[200:210] + 4.0 * X[:160].std(0))[1]
    mas_lejos = mon.score(X[200:210] + 40.0 * X[:160].std(0))[1]
    assert lejos.min() > mon.spe_limit_
    assert np.allclose(mas_lejos, techo, atol=1e-9)


# ------------------------------------------------------------------ calibracion

def test_limite_reservado_es_el_cuantil_empirico_del_spe_de_x_cal():
    X = _datos()
    mon = KPCAMonitor(alpha=0.9).fit(X[:160], X[160:])
    t2, spe = mon.score(X[160:])
    assert mon.spe_limit_ == limits.limit_empirical(spe, 0.9, method="linear")
    assert mon.t2_limit_ == limits.limit_empirical(t2, 0.9, method="linear")
    assert mon.limit_source_ == {"t2": "holdout", "spe": "holdout"} and mon.calibrated_on_holdout_
    assert mon.n_cal_ == 80 and mon.n_fit_ == 160


def test_en_muestra_es_el_brazo_sucio_del_factor_1():
    """En muestra, el limite sale del SPE de las propias muestras del ajuste. Con un ancho estrecho
    (el modelo se ajusta a sus muestras) queda por debajo del reservado: el mecanismo que mide el
    factor 1 y que describen Tan et al. (2020). El signo no se presupone en el protocolo; aqui solo
    se comprueba que el modo calcula lo que dice."""
    X = _datos()
    sucio = KPCAMonitor(width_scale=0.25).fit(X[:160], calibration="in_sample")
    _, spe_ajuste = sucio.score(X[:160])
    assert sucio.spe_limit_ == limits.limit_empirical(spe_ajuste, 0.99)
    assert sucio.limit_source_["spe"] == "in_sample" and not sucio.calibrated_on_holdout_
    limpio = KPCAMonitor(width_scale=0.25).fit(X[:160], X[160:])
    assert sucio.spe_limit_ < limpio.spe_limit_


def test_quantile_method_conformal_se_aplica():
    """El estimador del cuantil llega al limite (revision independiente: con 'linear', el de por defecto,
    ignorarlo no se notaba)."""
    X = _datos()
    mon = KPCAMonitor(alpha=0.9, quantile_method="conformal").fit(X[:160], X[160:])
    t2, spe = mon.score(X[160:])
    assert mon.spe_limit_ == limits.limit_empirical(spe, 0.9, method="conformal")
    assert mon.t2_limit_ == limits.limit_empirical(t2, 0.9, method="conformal")
    assert mon.spe_limit_ != limits.limit_empirical(spe, 0.9, method="linear")


def test_las_comprobaciones_de_la_calibracion():
    X = _datos()
    with pytest.raises(ValueError, match="Sin X_cal"):
        KPCAMonitor().fit(X[:160])                          # sin limite parametrico: a proposito
    with pytest.raises(ValueError, match="comparte"):
        KPCAMonitor().fit(X[:160], X[150:200])              # reservado con filas del ajuste
    with pytest.raises(ValueError, match="salgan de X"):
        KPCAMonitor().fit(X[:160], X[150:200], calibration="in_sample")
    with pytest.raises(ValueError, match="holdout"):
        KPCAMonitor().fit(X[:160], calibration="holdout")
    mon = KPCAMonitor().fit(X[:160], X[:80], calibration="in_sample")  # subconjunto: igualar n_cal
    assert mon.n_cal_ == 80


# ---------------------------------------------------------------- consistencia

def test_por_bloques_da_lo_mismo_y_es_determinista():
    X = _datos()
    a = KPCAMonitor().fit(X[:160], X[160:])
    b = KPCAMonitor().fit(X[:160], X[160:])
    for x, y in zip(a.score(X, block_rows=7), b.score(X)):
        assert np.allclose(x, y, rtol=1e-10, atol=1e-12)
    assert a.spe_limit_ == b.spe_limit_ and a.n_components_ == b.n_components_


def test_el_t2_es_el_de_choi_con_la_covarianza_del_ajuste():
    """T2 = sum t_i^2 / var(t_i), con var(t_i) la de las puntuaciones del ajuste (ddof = 1)."""
    X = _datos()
    mon = KPCAMonitor().fit(X[:160], X[160:])
    Z = mon.scaler_.transform(X[:160])
    kt = np.exp(-((Z[:, None, :] - Z[None, :, :]) ** 2).sum(2) / mon.width_)
    t = (kt - kt.mean(1, keepdims=True) - kt.mean(0)[None, :] + kt.mean()) @ mon._proj
    assert np.allclose(t.var(0, ddof=1), mon._lam_cov, rtol=1e-6)
    assert np.allclose(mon.score(X[:160])[0], (t ** 2 / t.var(0, ddof=1)).sum(1), rtol=1e-6)


def test_ancho_muy_grande_se_acerca_al_pca_lineal():
    """Con c muy grande, exp(-d^2/c) ~ 1 - d^2/c y el KPCA se reduce al PCA lineal (Tan et al., 2020;
    Bernal de Lazaro et al., 2015): el orden del SPE coincide casi con el del PCA."""
    X = _datos()
    nuevas = X[200:]
    k = KPCAMonitor(width=1e6, variance=0.85).fit(X[:160], X[160:200])
    p = PCAMonitor(variance=0.85, spe_method="empirical").fit(X[:160], X_cal=X[160:200])
    rk = np.argsort(np.argsort(k.score(nuevas)[1]))
    rp = np.argsort(np.argsort(p.score(nuevas)[1]))
    assert np.corrcoef(rk, rp)[0, 1] > 0.9


def test_el_escalador_externo_se_copia_y_score_admite_otro():
    X = _datos()
    esc = Scaler().fit(X[:160])
    mon = KPCAMonitor().fit(X[:160], X[160:], scaler=esc)
    antes = mon.score(X[200:])[1]
    esc.fit(X[160:])                                        # reajustar el original no cambia el modelo
    assert np.allclose(mon.score(X[200:])[1], antes)
    assert mon.scaler_source_ == "external" and mon.scaler_n_samples_fit_ == 160
    otro = Scaler().fit(X[200:])
    assert not np.allclose(mon.score(X[200:], scaler=otro)[1], antes)
    assert np.allclose(mon.score(X[200:])[1], antes)        # solo en esa llamada


def test_entradas_invalidas():
    X = _datos()
    mon = KPCAMonitor()
    with pytest.raises(RuntimeError):
        mon.score(X)
    with pytest.raises(ValueError):
        KPCAMonitor().fit(np.where(np.arange(X.size).reshape(X.shape) == 5, np.nan, X), X[200:])
    mon.fit(X[:160], X[160:])
    with pytest.raises(ValueError, match="variables"):
        mon.score(X[:, :3])
    for malo in ({"alpha": 1.0}, {"variance": 0.0}, {"limit_method": "kde"}, {"quantile_method": "x"}):
        with pytest.raises(ValueError):
            KPCAMonitor(**malo).fit(X[:160], X[160:])


# ------------------------------------------------------------------ desde el yaml

def test_from_config_lee_el_bloque_kpca():
    cfg = _cfg()
    principal = KPCAMonitor.from_config(cfg)
    assert principal.width == "mediana_d2" and principal.width_scale == 1.0
    assert principal.variance == config.get(cfg, "pca.variance") == 0.85
    assert principal.alpha == config.get(cfg, "protocolo.alpha") == 0.99
    assert (principal.limit_method, principal.quantile_method) == ("empirical", "linear")
    brazo = KPCAMonitor.from_config(cfg, "sensibilidad")
    assert brazo.width == 520.0
    assert KPCAMonitor.from_config(cfg, alpha=0.99 ** 0.5).alpha == 0.99 ** 0.5   # Sidak, figura


def test_from_config_se_niega_a_lo_que_no_implementa():
    import copy
    base = _cfg()
    for clave, valor in (("nucleo", "polinomico"), ("estadistico", "t2"), ("submuestreo", "regular"),
                         ("ancho", "validacion_cruzada")):
        cfg = copy.deepcopy(base)
        cfg["kpca"][clave] = valor
        with pytest.raises(ValueError):
            KPCAMonitor.from_config(cfg)
    for ruta, valor in ((("kpca", "componentes"), "protocolo.alpha"), (("kpca", "ancho_sensibilidad"), True),
                        (("kpca", "ancho_sensibilidad"), -1.0), (("kpca", "limite"), "pca"),
                        (("kpca", "extra"), 1), (("limites_protocolo", "t2_method"), "f"),
                        (("limites_protocolo", "quantile_method"), "raro")):
        cfg = copy.deepcopy(base)
        cfg[ruta[0]][ruta[1]] = valor
        with pytest.raises(ValueError):
            KPCAMonitor.from_config(cfg)
    # kpca.limite tiene que ser limites_protocolo aunque otra clave tenga limites empiricos.
    cfg = copy.deepcopy(base)
    cfg["otros_limites"] = copy.deepcopy(cfg["limites_protocolo"])
    cfg["kpca"]["limite"] = "otros_limites"
    with pytest.raises(ValueError, match="limite"):
        KPCAMonitor.from_config(cfg)
    # El quantile_method del yaml llega al monitor.
    cfg = copy.deepcopy(base)
    cfg["limites_protocolo"]["quantile_method"] = "conformal"
    assert KPCAMonitor.from_config(cfg).quantile_method == "conformal"
    cfg = copy.deepcopy(base)
    cfg["kpca"]["ancho"] = None
    with pytest.raises(ValueError, match="null"):
        KPCAMonitor.from_config(cfg)
    with pytest.raises(ValueError):
        KPCAMonitor.from_config(base, "otro")
