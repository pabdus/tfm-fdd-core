"""Pruebas de la adenda del 19/11/2026: el KPCA en la hipotesis y en las ablaciones.

Fijan las claves nuevas en los dos yaml y la fila del registro, y comprueban que
stats.hypothesis_verdict con methods=("ae", "kpca") aplica la familia de doce
comparaciones (Holm sobre las doce, apoyo solo si las doce apoyan) y exige los
controles de cada metodo frente a cada baseline (piezas A y B de la hoja
Revisiones_E2/Decision_KPCA_Hipotesis_17nov/). Sin methods, el veredicto sigue
siendo el de seis, como antes.
"""
from pathlib import Path

import numpy as np

import pytest

from tfmfdd import config, stats

RAIZ = Path(__file__).resolve().parents[1]
YAMLS = (RAIZ / "configs" / "baseline.yaml", RAIZ / "tfmfdd" / "configs" / "baseline.yaml")
METODOS = ("ae", "kpca")
BASES = ("pca", "dpca")


def _familia(rng, metodos=METODOS, ventaja=None):
    comps = []
    for m in metodos:
        for f in (3, 9, 15):
            for b in BASES:
                v = rng.normal(0.0, 0.01, 12) if ventaja is None else ventaja(m, f, b, rng)
                comps.append({"fault": f, "method": m, "baseline": b, "advantage": v,
                              "detects_method": True, "detects_baseline": False})
    return comps


def _controles(metodos=METODOS, falla=None):
    return [{"fault": f, "method": m, "baseline": b,
             "detects_method": (m, f, b) != falla, "detects_baseline": True}
            for m in metodos for b in BASES for f in (5, 10, 16, 20)]


# ------------------------------------------------------------------ el yaml

def test_claves_nuevas_en_los_dos_yaml():
    for ruta in YAMLS:
        cfg = config.load_yaml(ruta)
        assert config.get(cfg, "hipotesis.metodos") == ["ae", "kpca"], ruta
        assert [b["nombre"] for b in config.get(cfg, "hipotesis.baselines")] == ["pca", "dpca"]
        assert config.get(cfg, "ablaciones.brazos_factor1_kpca") == {
            "estadisticos": ["spe"], "secundarios": ["reservada_14"]}
        assert set(config.get(cfg, "ablaciones.brazos_factor1_kpca.secundarios")) <= set(
            config.get(cfg, "ablaciones.brazos_factor1.secundarios"))
        assert config.get(cfg, "sensibilidad_ancho_kpca") == {
            "multiplos_mediana": [0.25, 0.5, 1.0, 2.0, 4.0], "anchos_fijos": [520.0],
            "fdr": "ninguna"}
        assert config.get(cfg, "sensibilidad_ancho_kpca.anchos_fijos") == [
            config.get(cfg, "kpca.ancho_sensibilidad")]
        assert len(config.pending(cfg)) == 8           # claves nuevas con valor; 19 desde el 2026-12-02, 8 desde la adenda del diagnostico (2026-12-16)


def test_fila_del_registro():
    registro = (RAIZ / "docs" / "decisiones.md").read_bytes().decode("ascii")
    filas = [l for l in registro.splitlines() if l.startswith("| 2026-11-19 |")]
    assert len(filas) == 1 and filas[0].count("|") == 5
    for clave in ("hipotesis.metodos", "ablaciones.brazos_factor1_kpca", "sensibilidad_ancho_kpca"):
        assert clave in filas[0]


def test_con_r_12_holm_sobre_doce_puede_refutar():
    """Con 12 replicas, el p minimo del Wilcoxon unilateral (1/2^12) queda por debajo del primer
    paso de Holm sobre doce (0,05/12) y sobre cinco (factor 1)."""
    cfg = config.load_yaml(YAMLS[0])
    r = config.get(cfg, "particion.rieth.replicas_ajuste")
    alpha = config.get(cfg, "contrastes.alpha_contrastes")
    assert 0.5 ** r <= alpha / 12 and 0.5 ** r <= alpha / 5
    assert stats.min_runs_for_significance(alpha, 12, "greater") <= r


# ------------------------------------------------------- el veredicto de doce

def test_doce_que_apoyan_dan_apoya_con_methods():
    rng = np.random.default_rng(20261119)
    out = stats.hypothesis_verdict(_familia(rng), delta=0.05, controls=_controles(),
                                   methods=METODOS)
    assert out["verdict"] == stats.VERDICT_SUPPORTS and out["m"] == 12
    assert out["declared_family"]


def test_doce_sin_methods_no_es_la_familia_declarada():
    """Sin methods, el veredicto espera la familia de seis: con doce no puede apoyar."""
    rng = np.random.default_rng(20261119)
    out = stats.hypothesis_verdict(_familia(rng), delta=0.05, controls=_controles())
    assert out["verdict"] == stats.VERDICT_INCONCLUSIVE and not out["declared_family"]


def test_declared_methods_lee_el_yaml():
    cfg = config.load_yaml(YAMLS[0])
    assert stats.declared_methods(cfg) == ("ae", "kpca")
    import copy
    for malo in ([], ["ae", "ae"], "ae"):
        c = copy.deepcopy(cfg)
        c["hipotesis"]["metodos"] = malo
        with pytest.raises(ValueError):
            stats.declared_methods(c)
    c = copy.deepcopy(cfg)
    c["hipotesis"]["metodos"] = None
    with pytest.raises(ValueError, match="null"):
        stats.declared_methods(c)


def test_con_los_metodos_del_yaml_seis_no_pueden_apoyar():
    """La proteccion de la familia de doce: con methods del yaml, la de seis (solo el autoencoder)
    no puede salir apoya. Sin methods si puede (es la de la v0.4): por eso el calculo
    confirmatorio pasa declared_methods(cfg)."""
    rng = np.random.default_rng(20261119)
    metodos = stats.declared_methods(config.load_yaml(YAMLS[0]))
    out = stats.hypothesis_verdict(_familia(rng, ("ae",)), delta=0.05, controls=_controles(("ae",)),
                                   methods=metodos)
    assert out["verdict"] == stats.VERDICT_INCONCLUSIVE and not out["declared_family"]


def test_controles_de_mas_o_repetidos_no_valen():
    rng = np.random.default_rng(20261119)
    extra = _controles() + [{"fault": 5, "method": "otro", "baseline": "pca",
                             "detects_method": True, "detects_baseline": True}]
    repetido = _controles() + _controles()[:1]
    for ctrl in (extra, repetido):
        out = stats.hypothesis_verdict(_familia(rng), delta=0.05, controls=ctrl, methods=METODOS)
        assert out["verdict"] == stats.VERDICT_INCONCLUSIVE and not out["declared_family"]


def test_una_comparacion_repetida_se_rechaza():
    """Una comparacion repetida ya era un error en la v0.4; con methods sigue siendolo."""
    rng = np.random.default_rng(20261119)
    comps = _familia(rng)
    with pytest.raises(ValueError, match="repetidas"):
        stats.hypothesis_verdict(comps + comps[:1], delta=0.05, controls=_controles(), methods=METODOS)


def test_seis_sin_methods_sigue_como_antes():
    rng = np.random.default_rng(20261119)
    out = stats.hypothesis_verdict(_familia(rng, ("ae",)), delta=0.05,
                                   controls=_controles(("ae",)))
    assert out["verdict"] == stats.VERDICT_SUPPORTS and out["m"] == 6


def test_falta_un_metodo_declarado():
    rng = np.random.default_rng(20261119)
    out = stats.hypothesis_verdict(_familia(rng, ("ae",)), delta=0.05,
                                   controls=_controles(("ae",)), methods=METODOS)
    assert out["verdict"] == stats.VERDICT_INCONCLUSIVE and not out["declared_family"]


def test_sin_los_controles_del_kpca_no_apoya():
    rng = np.random.default_rng(20261119)
    out = stats.hypothesis_verdict(_familia(rng), delta=0.05, controls=_controles(("ae",)),
                                   methods=METODOS)
    assert out["verdict"] == stats.VERDICT_INCONCLUSIVE
    assert any("controles de kpca" in r for r in out["explanation"].split("\n")) or \
        "controles de kpca" in out["explanation"]


def test_un_control_fallido_del_kpca_bloquea_el_apoyo():
    rng = np.random.default_rng(20261119)
    out = stats.hypothesis_verdict(_familia(rng), delta=0.05,
                                   controls=_controles(falla=("kpca", 10, "dpca")), methods=METODOS)
    assert out["verdict"] == stats.VERDICT_INCONCLUSIVE and out["declared_family"]


def test_una_ventaja_relevante_del_kpca_refuta_con_holm_sobre_doce():
    rng = np.random.default_rng(20261119)

    def ventaja(m, f, b, rng):
        if (m, f, b) == ("kpca", 9, "pca"):
            return 0.30 + rng.normal(0.0, 0.01, 12)
        return rng.normal(0.0, 0.01, 12)

    out = stats.hypothesis_verdict(_familia(rng, ventaja=ventaja), delta=0.05,
                                   controls=_controles(), methods=METODOS)
    assert out["verdict"] == stats.VERDICT_REFUTES and out["m"] == 12
    t = out["table"]
    fila = t[(t["method"] == "kpca") & (t["fault"] == 9) & (t["baseline"] == "pca")].iloc[0]
    assert fila["outcome"] == stats.OUTCOME_RELEVANT
    assert np.isclose(fila["p_above_delta_holm"], min(1.0, 12 * fila["p_above_delta"]))


def test_controles_con_fallos_distintos_por_metodo_no_valen():
    """Pieza B: los mismos controles 5, 10, 16 y 20 para todos los pares (metodo, baseline). Si al
    KPCA le faltan controles, no puede apoyar aunque los que tiene se superen."""
    rng = np.random.default_rng(20261119)
    ctrl = [c for c in _controles() if not (c["method"] == "kpca" and c["fault"] == 20)]
    out = stats.hypothesis_verdict(_familia(rng), delta=0.05, controls=ctrl, methods=METODOS)
    assert out["verdict"] == stats.VERDICT_INCONCLUSIVE and not out["declared_family"]
