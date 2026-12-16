"""Pruebas de H1 (ejecucion confirmatoria de deteccion) y H2 (su analisis), con datos sinteticos.

Ninguna lee un Parquet real ni un id confirmatorio: los Parquet son sinteticos, en una
carpeta con SINTETICO_NO_CONFIRMATORIO.txt, y el reparto de ids es pequeno (5 replicas).
"""
from __future__ import annotations

import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfmfdd import config, data, stats
from tfmfdd.kpca import KPCAMonitor

RAIZ = Path(__file__).resolve().parents[1]


def _modulo(ruta: Path, nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


H1 = _modulo(RAIZ / "experiments" / "H1_deteccion_confirmatoria.py", "H1_deteccion_confirmatoria")
H2 = _modulo(RAIZ / "experiments" / "H2_veredicto_deteccion.py", "H2_veredicto_deteccion")
P1 = _modulo(RAIZ / "experiments" / "P1_piloto_varianza.py", "P1_piloto_varianza")
DEC = _modulo(RAIZ / "tests" / "test_decisiones_26_29oct.py", "test_decisiones_26_29oct_oraculo")


def _cfg():
    return config.load_baseline()


# ------------------------------------------------------------------ regla de n

def _celdas(sigmas: dict, provisional=False) -> pd.DataFrame:
    filas = []
    for (m, b, f), s in sigmas.items():
        filas.append({"method": m, "baseline": b, "faultNumber": f, "sigma_upper": s, "provisional": provisional})
    return pd.DataFrame(filas)


def _doce(valor=0.03, cambios=None):
    s = {(m, b, f): valor for m in ("ae", "kpca") for b in ("pca", "dpca") for f in (3, 9, 15)}
    s.update(cambios or {})
    return s


@pytest.mark.parametrize("sigma, n", [(0.03, 100), (0.05, 100), (0.0500001, 200), (0.07, 200), (0.2, 400)])
def test_regla_de_n_por_peldanos(sigma, n):
    out = H1.n_por_regla(_cfg(), _celdas(_doce(0.01, {("kpca", "dpca", 9): sigma})), 400)
    assert out["n"] == n and out["sigma_ref"] == sigma
    assert out["celda_max"] == "kpca frente a dpca, fallo 9"


def test_regla_de_n_con_tope_de_ids_libres():
    out = H1.n_por_regla(_cfg(), _celdas(_doce(0.2)), 300)
    assert out["n"] == 300 and out["n_peldano"] == 400 and out["recortada_por_tope"]


def test_regla_de_n_se_niega_sin_las_doce_o_provisional():
    s = _doce()
    del s[("kpca", "pca", 15)]
    with pytest.raises(H1.NoSeEjecuta, match="faltan"):
        H1.n_por_regla(_cfg(), _celdas(s), 400)
    with pytest.raises(H1.NoSeEjecuta, match="provisional"):
        H1.n_por_regla(_cfg(), _celdas(_doce(), provisional=True), 400)
    dup = pd.concat([_celdas(_doce()), _celdas({("ae", "pca", 3): 0.01})])
    with pytest.raises(H1.NoSeEjecuta, match="repetidas"):
        H1.n_por_regla(_cfg(), dup, 400)


# ------------------------------------------------------------- ids y grupos

def test_ids_y_grupos_son_los_del_prerregistro():
    """Con el CSV versionado y n = 100: los ids del oraculo y GRUPOS_N100."""
    cfg = _cfg()
    tabla = H1.leer_ids(H1.IDS_CSV)
    ids = H1.ids_prueba(tabla, 100)
    assert ids.tolist() == DEC._ids_confirmatorios(100).tolist()
    grupos = H1.grupos_prueba(cfg, ids, config.get(cfg, "particion.rieth.replicas_ajuste"))
    assert grupos.tolist() == DEC.GRUPOS_N100
    reparto = H1.normales_por_replica(tabla, cfg)
    assert len(reparto) == 12 and all(len(b["ajuste"]) == 14 and len(b["cal"]) == 20 and len(b["es"]) == 4
                                      for b in reparto.values())


# --------------------------------------------------- criterio de compromiso

def test_criterio_de_compromiso_igual_al_de_la_prueba():
    """La funcion de H2 da lo mismo que _criterio de test_decisiones_26_29oct.py."""
    cfg = _cfg()
    rng = np.random.default_rng(7)
    for caso in range(30):
        por_unidad = {}
        for c in ("pca", "dpca", "kpca", "ae"):
            far = 0.01 + rng.normal(0, 0.004, 12)
            exceso = rng.uniform(0.2, 0.6) + rng.normal(0, 0.03, 12)
            retardo = rng.uniform(5, 30) + rng.normal(0, 3, 12)
            if rng.random() < 0.1:
                exceso[:9] = np.nan                               # una desviacion
            por_unidad[c] = {"far": far, "exceso_far_gemela": exceso, "retardo": retardo,
                             "log10_inferencia_s": rng.uniform(-6, -3)}
        a = H2.criterio_compromiso(cfg, "deteccion", por_unidad)
        b = DEC._criterio(cfg, "deteccion", por_unidad)
        assert a["seleccion"] == b["seleccion"] and a["resultado"] == b["resultado"], caso
        assert a["desviaciones"] == b["desviaciones"]
        assert [p["salen"] for p in a["pasos"]] == [p["salen"] for p in b["pasos"]]


# ------------------------------------------------------------ brazos

def test_limite_kpca_en_muestra_igual_a_reajustar():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 52))
    Xc = rng.normal(size=(200, 52))
    cfg = _cfg()
    k = KPCAMonitor.from_config(cfg).fit(X, Xc, calibration="holdout")
    k_in = KPCAMonitor.from_config(cfg).fit(X, calibration="in_sample")
    assert H1.limite_kpca(k, X) == k_in.spe_limit_
    assert H1.limite_kpca(k, Xc) == k.spe_limit_


def _rieth_sintetico(carpeta: Path, ids_normales, ids_prueba, semilla=11) -> Path:
    """Parquet con el contrato de Rieth: cada fichero de fallo es copia de su gemela de test_fault00
    hasta la muestra 160 + (fallo mod 3), y se separa despues (copied_after_onset distinto de 0)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    carpeta.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(semilla)
    cargas = rng.normal(size=(52, 5))
    media = rng.normal(size=52) * 5

    def serie(n):
        z = np.zeros((n, 5))
        for t in range(1, n):                    # algo de autocorrelacion, como el TEP
            z[t] = 0.8 * z[t - 1] + rng.normal(size=5)
        return z @ cargas.T + 0.5 * rng.normal(size=(n, 52)) + media

    def escribir(nombre, bloques):
        tabla = pa.Table.from_pandas(pd.concat(bloques, ignore_index=True), preserve_index=False)
        pq.write_table(tabla, carpeta / nombre)

    def df(X, fault, sim):
        n = len(X)
        d = pd.DataFrame(X.astype(np.float32), columns=data.VAR_NAMES)
        d.insert(0, "sample", np.arange(1, n + 1, dtype=np.int16))
        d.insert(0, "simulationRun", np.full(n, sim, dtype=np.int16))
        d.insert(0, "faultNumber", np.full(n, fault, dtype=np.int16))
        return d

    escribir("train_fault00.parquet", [df(serie(500), 0, s) for s in ids_normales])
    normales = {s: serie(960) for s in ids_prueba}
    escribir("test_fault00.parquet", [df(normales[s], 0, s) for s in ids_prueba])
    for f in range(1, 21):
        bloques = []
        for s in ids_prueba:
            X = normales[s].copy()
            desde = 160 + f % 3                               # indice 0-based: muestra desde + 1
            efecto = 0.05 if f in (3, 9, 15) else 6.0
            X[desde:, :6] += efecto + 0.01 * f
            bloques.append(df(X, f, s))
        escribir(f"test_fault{f:02d}.parquet", bloques)
    (carpeta / H1.MARCA_SINTETICO).write_text("datos sinteticos de pruebas\n", encoding="utf-8")
    return carpeta


R_ENSAYO = 5
IDS_NORMALES = list(range(1, 1 + R_ENSAYO * 6))
IDS_PRUEBA = list(range(101, 113))


def _ids_ensayo(ruta: Path) -> Path:
    filas = []
    for r in range(1, R_ENSAYO + 1):
        ids = IDS_NORMALES[(r - 1) * 6: r * 6]
        roles = ["entrenar_ae", "entrenar_ae", "parar_ae", "calibrar", "calibrar", "calibrar"]
        for o, (sim, rol) in enumerate(zip(ids, roles), start=1):
            filas.append(("normales_train_fault00", r, rol, o, sim))
    for o, sim in enumerate(sorted(IDS_PRUEBA, reverse=True), start=1):
        filas.append(("prueba", None, "prueba", o, sim))
    pd.DataFrame(filas, columns=["conjunto", "replica", "rol", "orden", "simulationRun"]).to_csv(ruta, index=False)
    return ruta


@pytest.fixture(scope="module")
def ensayo(tmp_path_factory):
    """Una ejecucion de ensayo de H1 (5 replicas de 2 simulaciones, los 20 fallos) y su H2."""
    pytest.importorskip("torch")
    base = tmp_path_factory.mktemp("h1")
    root = _rieth_sintetico(base / "rieth", IDS_NORMALES, IDS_PRUEBA)
    ids = _ids_ensayo(base / "ids.csv")
    out = base / "out"
    codigo = H1.ejecutar(["--ensayo", "--root", str(root), "--ids-csv", str(ids), "--n", "10",
                          "--out", str(out), "--epocas-max", "2", "--hilos-torch", "1"])
    assert codigo == 0
    coste = base / "coste.csv"
    pd.DataFrame({"method": ["pca", "dpca", "kpca", "ae"],
                  "log10_inferencia_s": [-5.5, -5.3, -3.2, -4.1]}).to_csv(coste, index=False)
    out2 = base / "h2"
    codigo2 = H2.ejecutar(["--ensayo", "--runs", str(out / H1.SALIDA_RUNS), "--coste", str(coste),
                           "--out", str(out2)])
    assert codigo2 == 0
    return {"base": base, "root": root, "ids": ids, "out": out, "h2": out2, "coste": coste}


def test_h1_ensayo_escribe_lo_que_promete(ensayo):
    runs = pd.read_csv(ensayo["out"] / H1.SALIDA_RUNS)
    assert set(runs["replica"]) == set(range(1, R_ENSAYO + 1))
    assert set(runs["faultNumber"]) == set(range(21))
    assert runs.groupby("replica")["simulationRun"].nunique().eq(2).all()      # 10 // 5
    # los grupos son disjuntos: cada simulacion en una sola replica
    assert runs.groupby("simulationRun")["replica"].nunique().eq(1).all()
    metodos = {"pca", "dpca", "pca_t2", "dpca_t2", "pca_t2_o_spe", "dpca_t2_o_spe", "kpca", "kpca_sensibilidad", "ae"}
    assert set(runs["method"]) == metodos
    brazos = runs.groupby("method")["arm"].apply(set).to_dict()
    assert brazos["pca"] == {"limpio", "en_muestra", "spe_jackson", "reservada_14"}
    assert brazos["pca_t2"] == {"limpio", "en_muestra", "t2_f", "t2_beta", "reservada_14"}
    assert brazos["pca_t2_o_spe"] == {"limpio", "en_muestra", "reservada_14"}
    assert brazos["kpca"] == {"limpio", "en_muestra", "reservada_14"}
    assert brazos["ae"] == {"limpio", "en_muestra", "reservada_14", "lyu_p98_65"}
    assert brazos["kpca_sensibilidad"] == {"limpio"}
    con = runs[runs["faultNumber"] > 0]
    assert np.allclose(con["exceso_far_gemela"], con["fdr"] - con["far_gemela"])
    # far_gemela es la far de la misma simulacion, detector y brazo en test_fault00
    gem = runs[runs["faultNumber"] == 0].set_index(["method", "arm", "simulationRun"])["far"]
    fila = con.iloc[123]
    assert fila["far_gemela"] == gem.loc[(fila["method"], fila["arm"], fila["simulationRun"])]
    # copied_after_onset: fallo mod 3 en los datos sinteticos
    assert (con["copied_after_onset"] == con["faultNumber"] % 3).all()
    assert runs.loc[runs["faultNumber"] == 0, "copied_after_onset"].isna().all()
    assert runs["ensayo"].all()


def test_h1_limpio_igual_que_el_p1(ensayo):
    """El brazo limpio de PCA y DPCA es el ajuste del P1 (ajustar_baselines) con las mismas normales."""
    cfg = _cfg()
    tabla = H1.leer_ids(ensayo["ids"])
    reparto = H1.normales_por_replica(tabla, None)
    ids = reparto[1]
    normales = data.load_rieth(0, "train", runs=ids["ajuste"] + ids["cal"], root=ensayo["root"])
    lim = P1.parametros_limites(cfg, provisional=False)
    dets = H1.detectores_lineales(cfg)
    lin = H1.ajustar_lineales(cfg, lim, normales, ids, dets, H1.brazos(cfg), True, P1)
    p1 = P1.ajustar_baselines(P1.validar_decisiones(cfg), cfg, normales, ids, lim)
    for nombre in ("pca", "dpca"):
        assert lin["limites"][(nombre, "limpio")] == (p1[nombre].t2_limit_, p1[nombre].spe_limit_)
    mod = pd.read_csv(ensayo["out"] / H1.SALIDA_MODELOS, float_precision="round_trip")
    fila = mod[(mod["replica"] == 1) & (mod["method"] == "dpca") & (mod["arm"] == "limpio")].iloc[0]
    assert fila["spe_limit"] == p1["dpca"].spe_limit_
    # el brazo en muestra calibra con las del ajuste: su FAR en muestra no es la del limpio
    assert lin["monitores"][("pca", "en_muestra")].limit_source_["spe"] == "in_sample"


def test_h2_ensayo_tablas(ensayo):
    h2 = ensayo["h2"]
    for nombre in H2.SALIDAS:
        assert (h2 / nombre).is_file() and (h2 / (nombre[:-4] + ".provenance.json")).is_file(), nombre
    v = pd.read_csv(h2 / "H2_hipotesis_veredicto.csv")
    assert v["principal"].sum() == 1 and len(v) == 4
    assert set(v["verdict"]) <= {stats.VERDICT_SUPPORTS, stats.VERDICT_REFUTES, "inconclusa"}
    assert (v["m"] == 12).all() and v["declared_family"].all()
    t = pd.read_csv(h2 / "H2_hipotesis.csv")
    principal = t[t["principal"]]
    assert (principal["role"] == "confirmatoria").sum() == 12 and (principal["role"] != "confirmatoria").sum() == 16
    pub = pd.read_csv(h2 / "H2_hipotesis_publicada.csv")
    con = pub[pub["outcome"] != H2.SIN_COMPARADORA]
    assert sorted(con["fault"]) == [3, 9, 15] and (con["n"] == R_ENSAYO).all()
    sec = pd.read_csv(h2 / "H2_hipotesis_secundaria.csv")
    assert sorted(sec["statistic"].unique()) == ["t2", "t2_o_spe"] and (sec["familia_m"] == 12).all()
    f1 = pd.read_csv(h2 / "H2_factor1.csv")
    p = f1[f1["familia"] == "principal"]
    assert sorted(p["method"]) == ["dpca", "dpca_t2", "kpca", "pca", "pca_t2"]
    assert (p["family_m"] == 5).all() and (p["arm"] == "en_muestra").all() and (p["n"] == R_ENSAYO).all()
    comp = pd.read_csv(h2 / "H2_compromiso_deteccion.csv")
    assert set(comp["method"]) == {"pca", "dpca", "kpca", "ae", "kpca_sensibilidad", "pca_t2", "dpca_t2", "pca_t2_o_spe", "dpca_t2_o_spe"}
    assert comp.loc[comp["method"].str.contains("t2"), "papel"].str.contains("solo en la figura").all()
    assert set(comp.loc[comp["papel"] == "criterio", "method"]) == {"pca", "dpca", "kpca", "ae"}
    assert comp.loc[comp["method"] == "kpca_sensibilidad", "papel"].str.contains("fuera").all()
    assert not comp.loc[comp["method"] == "kpca_sensibilidad", "elegido"].any()
    tramo = pd.read_csv(h2 / "H2_tramo_copiado.csv")
    assert tramo.set_index("faultNumber")["maximo"].to_dict() == {f: f % 3 for f in range(1, 21)}
    prov = json.loads((h2 / "H2_hipotesis.provenance.json").read_text(encoding="utf-8"))
    assert prov["extra"]["ensayo"] is True


def test_h2_hipotesis_igual_al_oraculo(ensayo):
    """La familia de H2 con los datos del ensayo es la del oraculo (_familia_anidada): ventaja por
    replica = media de paired_advantage dentro del grupo; suelo sobre las medias de fdr y far_gemela."""
    cfg = _cfg()
    runs = pd.read_csv(ensayo["out"] / H1.SALIDA_RUNS, float_precision="round_trip")
    limpio = runs[runs["arm"] == "limpio"]
    for f in (3, 9, 15):
        g = limpio[limpio["faultNumber"] == f]
        a = g[g["method"] == "ae"].set_index(["replica", "simulationRun"])["exceso_far_gemela"]
        b = g[g["method"] == "pca"].set_index(["replica", "simulationRun"])["exceso_far_gemela"]
        esperada = (a - b).groupby("replica").mean().to_numpy()
        assert np.allclose(H2.ventaja_por_replica(limpio, cfg, "ae", "pca", f), esperada)


def test_h1_negativas(ensayo, tmp_path, capsys):
    root, ids = ensayo["root"], ensayo["ids"]
    # sin --ensayo sobre la carpeta sintetica
    assert H1.ejecutar(["--root", str(root), "--n", "10", "--out", str(tmp_path / "a")]) == 2
    assert "sintetica" in capsys.readouterr().err
    # --ensayo con una carpeta sin la marca
    vacia = tmp_path / "vacia"
    vacia.mkdir()
    assert H1.ejecutar(["--ensayo", "--root", str(vacia), "--ids-csv", str(ids), "--n", "10",
                        "--out", str(tmp_path / "b")]) == 2
    assert "exige" in capsys.readouterr().err
    # opciones de ensayo sin --ensayo
    assert H1.ejecutar(["--root", str(vacia), "--n", "10", "--epocas-max", "2"]) == 2
    assert "solo valen con --ensayo" in capsys.readouterr().err
    # ya hay un CSV de H1 en --out
    assert H1.ejecutar(["--ensayo", "--root", str(root), "--ids-csv", str(ids), "--n", "10",
                        "--out", str(ensayo["out"])]) == 2
    assert "ya existe" in capsys.readouterr().err
    # un ensayo no escribe en results/summary
    assert H1.ejecutar(["--ensayo", "--root", str(root), "--ids-csv", str(ids), "--n", "10",
                        "--out", str(RAIZ / "results" / "summary" / "x")]) == 2
    assert "results/summary" in capsys.readouterr().err


def test_n_de_la_fila_tiene_que_ser_la_de_la_regla(tmp_path):
    p1 = tmp_path / "p1"
    p1.mkdir()
    celdas = _celdas(_doce(0.03))
    celdas[celdas["method"] == "ae"].to_csv(p1 / H1.P1_AE, index=False)
    celdas[celdas["method"] == "kpca"].to_csv(p1 / H1.P1_KPCA, index=False)
    assert H1.comprobar_n(_cfg(), p1, 100, 400)["n"] == 100
    with pytest.raises(H1.NoSeEjecuta, match=r"--n 200 no es la n de datos.regla_n con el P1 \(100"):
        H1.comprobar_n(_cfg(), p1, 200, 400)
    (p1 / H1.P1_KPCA).unlink()
    with pytest.raises(H1.NoSeEjecuta, match="P1_piloto_varianza_kpca.csv"):
        H1.comprobar_n(_cfg(), p1, 100, 400)


def test_h1_solo_n(tmp_path, monkeypatch, capsys):
    p1 = tmp_path / "p1"
    p1.mkdir()
    celdas = _celdas(_doce(0.03, {("ae", "dpca", 15): 0.06}))
    celdas[celdas["method"] == "ae"].to_csv(p1 / H1.P1_AE, index=False)
    celdas[celdas["method"] == "kpca"].to_csv(p1 / H1.P1_KPCA, index=False)
    monkeypatch.setattr(H1, "P1_DEFECTO", p1)
    assert H1.ejecutar(["--solo-n"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("n = 200") and "ae frente a dpca, fallo 15" in out
    assert H1.ejecutar([]) == 2 and "falta --n" in capsys.readouterr().err


def test_h1_real_se_niega_sin_git_o_con_otro_yaml(tmp_path, capsys, monkeypatch):
    """La ejecucion que cuenta: con otro yaml, o sin poder comprobar git, no corre ni crea --out."""
    monkeypatch.setattr(H1, "comprobar_paquete", lambda: None)     # la instalacion la prueba otra funcion
    vacia = tmp_path / "rieth"
    vacia.mkdir()
    otro = tmp_path / "baseline.yaml"
    otro.write_text(H1.YAML_PROTOCOLO.read_text(encoding="utf-8"), encoding="utf-8")
    assert H1.ejecutar(["--config", str(otro), "--root", str(vacia), "--n", "100",
                        "--out", str(tmp_path / "o")]) == 2
    assert "la configuracion es" in capsys.readouterr().err
    if not (RAIZ / ".git").exists():                 # en el contenedor de pruebas no hay repositorio
        assert H1.ejecutar(["--root", str(vacia), "--n", "100", "--out", str(tmp_path / "o")]) == 2
        assert "git" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_h1_ensayo_negativas_nuevas(ensayo, tmp_path, capsys):
    import shutil

    root, ids = ensayo["root"], ensayo["ids"]
    base = ["--ensayo", "--root", str(root), "--n", "10"]
    assert H1.ejecutar(base + ["--out", str(tmp_path / "a")]) == 2                     # sin --ids-csv
    assert "--ids-csv" in capsys.readouterr().err
    assert H1.ejecutar(base + ["--ids-csv", str(H1.IDS_CSV), "--out", str(tmp_path / "a")]) == 2
    assert "prerregistro" in capsys.readouterr().err
    assert H1.ejecutar(base + ["--ids-csv", str(ids)]) == 2                              # sin --out
    assert "--out" in capsys.readouterr().err
    con_manifiesto = tmp_path / "rieth"
    shutil.copytree(root, con_manifiesto)
    (con_manifiesto / P1.MANIFIESTO).write_text("x\n", encoding="utf-8")
    assert H1.ejecutar(["--ensayo", "--root", str(con_manifiesto), "--n", "10", "--ids-csv", str(ids),
                        "--out", str(tmp_path / "b")]) == 2
    assert "manifiesto" in capsys.readouterr().err


def test_h1_pr_auc_por_simulacion_con_gemela(ensayo):
    runs = pd.read_csv(ensayo["out"] / H1.SALIDA_RUNS)
    assert runs.loc[runs["faultNumber"] == 0, "pr_auc"].isna().all()
    con = runs[runs["faultNumber"] > 0]
    assert con["pr_auc"].between(0, 1).all() and (con["pr_auc_prevalence"] == 0.5).all()
    # en los fallos con efecto grande, PCA (SPE) ordena casi perfecto
    assert con[(con["method"] == "pca") & (con["faultNumber"] == 1)]["pr_auc"].min() > 0.9
    # el brazo no cambia la PR-AUC de un estadistico solo (mismo modelo)
    pca = con[con["method"] == "pca"].pivot_table(index=["faultNumber", "simulationRun"], columns="arm",
                                                  values="pr_auc")
    assert np.allclose(pca["limpio"], pca["en_muestra"])


def test_h2_sensibilidad_min_fdr_y_por_replica(ensayo):
    h2 = ensayo["h2"]
    sens = pd.read_csv(h2 / "H2_sensibilidad_min_fdr.csv")
    assert sorted(sens["min_fdr"].unique()) == [0.05, 0.10, 0.15]
    assert sens.loc[sens["referencia"], "min_fdr"].unique().tolist() == [0.10]
    comp = pd.read_csv(h2 / "H2_sensibilidad_min_fdr_compromiso.csv")
    assert len(comp) == 3 * 4
    rep = pd.read_csv(h2 / "H2_compromiso_por_replica.csv")
    assert set(rep["method"]) == {"pca", "dpca", "kpca", "ae", "kpca_sensibilidad", "pca_t2", "dpca_t2", "pca_t2_o_spe", "dpca_t2_o_spe"}
    assert (rep.groupby("method").size() == R_ENSAYO).all()
    pub = pd.read_csv(h2 / "H2_hipotesis_publicada.csv")
    sin = pub[pub["outcome"] == H2.SIN_COMPARADORA]
    assert len(sin) == 9 and set(sin["method_ours"]) == {"kpca", "ae"}
    f1 = pd.read_csv(h2 / "H2_factor1.csv")
    assert (f1["metric"] == "retardo").any()


def test_h2_negativas(ensayo, tmp_path, capsys):
    runs = ensayo["out"] / H1.SALIDA_RUNS
    assert H2.ejecutar(["--runs", str(runs), "--out", str(tmp_path / "x")]) == 2
    assert "ensayo" in capsys.readouterr().err
    copia = tmp_path / H1.SALIDA_RUNS
    copia.write_text(runs.read_text(encoding="utf-8") + "\n", encoding="utf-8")   # otra huella
    (tmp_path / (H1.SALIDA_RUNS[:-4] + ".provenance.json")).write_text(
        (ensayo["out"] / (H1.SALIDA_RUNS[:-4] + ".provenance.json")).read_text(encoding="utf-8"), encoding="utf-8")
    assert H2.ejecutar(["--ensayo", "--runs", str(copia), "--out", str(tmp_path / "y")]) == 2
    assert "SHA-256" in capsys.readouterr().err
    # un CSV "real" (no de ensayo) analizado con otro yaml que el de H1: no
    real = tmp_path / "real"
    real.mkdir()
    (real / H1.SALIDA_RUNS).write_text(runs.read_text(encoding="utf-8"), encoding="utf-8")
    prov = json.loads((ensayo["out"] / (H1.SALIDA_RUNS[:-4] + ".provenance.json")).read_text(encoding="utf-8"))
    prov["extra"]["ensayo"] = False
    prov["config"]["reglas_sha256"] = "otro"
    (real / (H1.SALIDA_RUNS[:-4] + ".provenance.json")).write_text(json.dumps(prov), encoding="utf-8")
    assert H2.ejecutar(["--runs", str(real / H1.SALIDA_RUNS), "--out", str(tmp_path / "z")]) == 2
    assert "no son las mismas con que corrio H1" in capsys.readouterr().err


def test_huella_de_las_reglas_ignora_las_adendas_de_otros_bloques():
    import copy

    cfg = _cfg()
    base = H1.huella_reglas(cfg)
    otro = copy.deepcopy(cfg)
    otro["robustez"]["tipo_ruido"] = "uniform"     # gaussian desde la adenda del diagnostico (2026-12-16)
    otro["contrastes"]["delta"]["macro_f1"] = 0.03
    otro["compromiso"]["diagnostico"]["candidatos"] = [{"nombre": "rf", "familia": 2}]
    assert H1.huella_reglas(otro) == base
    otro["contrastes"]["delta"]["fdr"] = 0.03
    assert H1.huella_reglas(otro) != base


def test_h1_se_niega_si_tfmfdd_no_es_el_del_repositorio(monkeypatch):
    monkeypatch.setattr(H1.tfmfdd, "__file__", "/otra/copia/tfmfdd/__init__.py")
    with pytest.raises(H1.NoSeEjecuta, match="pip install -e"):
        H1.comprobar_paquete()


# ------------------------------------------------- paquete del 3 de diciembre

def _replica_1(ensayo):
    cfg = _cfg()
    reparto = H1.normales_por_replica(H1.leer_ids(ensayo["ids"]), None)
    ids = reparto[1]
    normales = data.load_rieth(0, "train", runs=ids["ajuste"] + ids["cal"], root=ensayo["root"])
    return cfg, ids, normales, P1.parametros_limites(cfg, provisional=False), H1.detectores_lineales(cfg)


def test_h1_fdr_a_far_igualada(ensayo):
    """El umbral es el cuantil 1 - alpha del estadistico en la ventana de las test_fault00 del grupo de
    la replica, y fdr_far_igualada la fraccion de la ventana del fichero con fallo por encima."""
    runs = pd.read_csv(ensayo["out"] / H1.SALIDA_RUNS, float_precision="round_trip")
    assert runs.loc[runs["faultNumber"] == 0, ["fdr_far_igualada", "umbral_far_igualada"]].isna().all().all()
    con = runs[runs["faultNumber"] > 0]
    assert con["fdr_far_igualada"].between(0, 1).all()
    assert (con.groupby(["replica", "method", "arm"])["umbral_far_igualada"].nunique() == 1).all()
    # recalculado a mano para PCA limpio en la replica 1
    cfg, ids, normales, lim, dets = _replica_1(ensayo)
    lin = H1.ajustar_lineales(cfg, lim, normales, ids, dets, H1.brazos(cfg), True, P1)
    m = lin["monitores"][("pca", "limpio")]
    ventana = P1._ventana(config.require(cfg, "deteccion.ventana_far_normal"), "v")
    grupo = sorted(runs.loc[runs["replica"] == 1, "simulationRun"].unique())

    def spe(fallo):
        d = data.load_rieth(fallo, "test", runs=grupo, root=ensayo["root"])
        salida = {}
        for sim, g in d.groupby("simulationRun"):
            g = g.sort_values("sample")
            runs_, samples = H1._trayectoria(g)
            salida[sim] = np.asarray(m.score(data.values(g), runs=runs_, samples=samples)[1])[ventana[0]:ventana[1]]
        return salida

    normal = spe(0)
    # el cuantil 0,99 (protocolo.alpha; FAR nominal 0,01) de todas las muestras de la ventana
    assert config.require(cfg, "protocolo.alpha") == 0.99
    assert config.require(cfg, "limites_protocolo.quantile_method") == "linear"
    u = float(np.quantile(np.concatenate(list(normal.values())), 0.99, method="linear"))
    fila = con[(con["replica"] == 1) & (con["method"] == "pca") & (con["arm"] == "limpio")]
    assert np.isclose(fila["umbral_far_igualada"].iloc[0], u, rtol=1e-12)
    fallo1 = spe(1)
    for sim, v in fallo1.items():
        esperado = float(np.mean(v > u))
        obtenido = fila[(fila["faultNumber"] == 1) & (fila["simulationRun"] == sim)]["fdr_far_igualada"].iloc[0]
        assert np.isclose(obtenido, esperado)
    # con efecto 0.05 (3, 9, 15) se queda en alpha; el SPE de DPCA ve el efecto 6.0 casi entero
    limpio = con[con["arm"] == "limpio"]
    assert limpio[limpio["faultNumber"].isin([3, 9, 15])]["fdr_far_igualada"].mean() < 0.03
    dpca = limpio[(limpio["method"] == "dpca") & limpio["faultNumber"].isin([1, 2, 4])]
    assert dpca["fdr_far_igualada"].mean() > 0.95


def test_h1_tramo_copiado_no_aborta(ensayo, capsys):
    """Si en una simulacion no se puede medir el tramo (faltan muestras tras el inicio), sale NaN con
    su motivo y las demas se miden igual; si no es gemela de su normal, se detiene."""
    normal = data.load_rieth(0, "test", runs=[101, 102], root=ensayo["root"])
    d = data.load_rieth(1, "test", runs=[101, 102], root=ensayo["root"])
    hueco = d[~((d["simulationRun"] == 102) & (d["sample"] == 161))]
    with pytest.raises(ValueError, match="no trae seguidas"):
        data.effective_onset(hueco, normal, 160)
    t = H1.tramo_copiado(hueco, normal, 160).set_index("simulationRun")
    assert t.loc[101, "copied_after_onset"] == 1 and t.loc[101, "copiado_error"] == ""
    assert np.isnan(t.loc[102, "copied_after_onset"]) and "no trae seguidas" in t.loc[102, "copiado_error"]
    assert "no medible" in capsys.readouterr().err
    rota = d.copy()
    rota.loc[(rota["simulationRun"] == 102) & (rota["sample"] == 5), data.VAR_NAMES[0]] += 1.0
    with pytest.raises(ValueError, match="no son copia exacta"):
        H1.tramo_copiado(rota, normal, 160)


def test_h1_candidato_que_falla_sale_de_la_replica(ensayo, monkeypatch, capsys):
    cfg, ids, normales, lim, dets = _replica_1(ensayo)

    def falla(*a, **k):
        raise RuntimeError("se rompe a proposito")

    monkeypatch.setattr(P1, "ajustar_autoencoder", falla)
    monkeypatch.setattr(H1, "ajustar_kpca_sensibilidad", falla)
    modelos = H1.ajustar_replica(cfg, lim, normales, ids, dets, H1.brazos(cfg), None, True, P1)
    assert modelos["ae"] is None and modelos["kpca_sens"] is None and modelos["kpca"] is not None
    assert [m for m, _ in modelos["fallos"]] == [H1.METODO_KPCA_SENS, H1.METODO_AE]
    assert "desviacion" in capsys.readouterr().err
    assert {d[0] for d in modelos["lista"]} >= {"pca", "dpca", "kpca"}
    assert not {d[0] for d in modelos["lista"]} & {H1.METODO_AE, H1.METODO_KPCA_SENS}
    filas = pd.DataFrame(H1.filas_modelos(1, modelos))
    assert set(filas.dropna(subset=["fallo"])["method"]) == {H1.METODO_AE, H1.METODO_KPCA_SENS}
    grupo = [101, 102]
    tabla, _ = H1.evaluar_replica(1, modelos, grupo, [1, 3], ensayo["root"], cfg, P1)
    assert not set(tabla["method"]) & {H1.METODO_AE, H1.METODO_KPCA_SENS}
    # sin KPCA principal tampoco: la replica sigue con PCA y DPCA
    monkeypatch.setattr(H1, "ajustar_kpca", falla)
    sin_kpca = H1.ajustar_replica(cfg, lim, normales, ids, dets, H1.brazos(cfg), None, True, P1)
    assert sin_kpca["kpca"] is None and len(sin_kpca["fallos"]) == 3
    tabla, _ = H1.evaluar_replica(1, sin_kpca, grupo, [1], ensayo["root"], cfg, P1)
    assert not set(tabla["method"]) & {"kpca", H1.METODO_AE, H1.METODO_KPCA_SENS}
    assert {"kpca"} <= set(pd.DataFrame(H1.filas_modelos(1, sin_kpca)).dropna(subset=["fallo"])["method"])
    # un error de configuracion no es un fallo del candidato: se detiene
    def mal_configurado(*a, **k):
        raise H1.NoSeEjecuta("clave mal puesta")

    monkeypatch.setattr(H1, "ajustar_kpca", mal_configurado)
    with pytest.raises(H1.NoSeEjecuta):
        H1.ajustar_replica(cfg, lim, normales, ids, dets, H1.brazos(cfg), None, True, P1)
    # PCA y DPCA son obligatorios: si fallan, la replica no sigue
    monkeypatch.setattr(H1, "ajustar_lineales", falla)
    with pytest.raises(RuntimeError):
        H1.ajustar_replica(cfg, lim, normales, ids, dets, H1.brazos(cfg), None, True, P1)


def test_h2_metodo_ausente_en_una_replica(ensayo):
    """Si el autoencoder fallo en la replica 2, su ventaja en esa replica es NaN y el analisis sigue."""
    cfg = _cfg()
    runs = pd.read_csv(ensayo["out"] / H1.SALIDA_RUNS, float_precision="round_trip")
    runs = runs[~((runs["method"] == "ae") & (runs["replica"] == 2))]
    limpio = runs[runs["arm"] == "limpio"]
    v = H2.ventaja_por_replica(limpio, cfg, "ae", "pca", 3)
    assert v.shape == (R_ENSAYO,) and np.isnan(v[1]) and np.isfinite(np.delete(v, 1)).all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tablas = H2.analizar(runs, cfg, pd.read_csv(ensayo["coste"]))
    comp = tablas["H2_compromiso_deteccion.csv"].set_index("method")
    assert comp.loc["ae", "n_replicas"] == R_ENSAYO - 1
    # el KPCA fallo en todas las replicas: su contraste del factor 1 sale no contrastable y cuenta en Holm
    sin_kpca = runs[runs["method"] != "kpca"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f1 = H2.factor1(sin_kpca, cfg)
    p = f1[f1["familia"] == "principal"].set_index("method")
    assert len(p) == 5 and (p["family_m"] == 5).all()
    assert p.loc["kpca", "outcome"] == stats.OUTCOME_UNTESTABLE and p.loc["kpca", "p_adjusted"] == 1.0


def test_kpca_fuera_de_la_hipotesis(ensayo):
    """Rama del "no" del KPCA (una adenda lo saca de hipotesis.metodos): sin brazos del factor 1, papel
    candidato, familia de seis y factor 1 de cuatro; sigue en el compromiso."""
    import copy

    cfg = _cfg()
    otro = copy.deepcopy(cfg)
    otro["hipotesis"]["metodos"] = ["ae"]
    assert H1.kpca_en_hipotesis(cfg) and not H1.kpca_en_hipotesis(otro)
    assert H1.brazos(otro)[H1.METODO_KPCA] == ["limpio"]
    assert H1.brazos(cfg)[H1.METODO_KPCA] == ["limpio", "en_muestra", "reservada_14"]
    lista = H1.detectores_de_la_replica([], {}, {"limites": {"limpio": 1.0}}, None, None, {}, H1.PAPEL_CANDIDATO)
    assert [(d[0], d[1], d[2]) for d in lista] == [("kpca", "limpio", "candidato")]
    runs = pd.read_csv(ensayo["out"] / H1.SALIDA_RUNS, float_precision="round_trip")
    runs = runs[~((runs["method"] == "kpca") & (runs["arm"] != "limpio"))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tablas = H2.analizar(runs, otro, pd.read_csv(ensayo["coste"]))
    v = tablas["H2_hipotesis_veredicto.csv"]
    assert (v["m"] == 6).all() and v["declared_family"].all()
    f1 = tablas["H2_factor1.csv"]
    p = f1[f1["familia"] == "principal"]
    assert sorted(p["method"]) == ["dpca", "dpca_t2", "pca", "pca_t2"] and (p["family_m"] == 4).all()
    comp = tablas["H2_compromiso_deteccion.csv"]
    assert "kpca" in set(comp.loc[comp["papel"] == "criterio", "method"])
    assert len(tablas["H2_hipotesis_signo.csv"]) == 6


def test_componente_de_varianza_entre_replicas():
    # equilibrado: s2 = (CMentre - CMdentro) / n
    g = np.repeat([1, 2, 3], 4)
    v = np.array([1, 2, 3, 4, 3, 4, 5, 6, 8, 9, 10, 11], dtype=float)
    medias = np.array([2.5, 4.5, 9.5])
    cm_entre = 4 * ((medias - v.mean()) ** 2).sum() / 2
    cm_dentro = sum(((v[g == k] - medias[i]) ** 2).sum() for i, k in enumerate([1, 2, 3])) / 9
    out = H2.componente_varianza(v, g)
    assert np.isclose(out["sd_entre_replicas"] ** 2, (cm_entre - cm_dentro) / 4)
    assert np.isclose(out["sd_dentro_replicas"] ** 2, cm_dentro)
    # desequilibrado: n0 = (N - sum n_r^2 / N) / (R - 1)
    g2 = np.array([1, 1, 2, 2, 2, 3])
    v2 = np.array([0.0, 2.0, 5.0, 6.0, 7.0, 1.0])
    out2 = H2.componente_varianza(v2, g2)
    n0 = (6 - (4 + 9 + 1) / 6) / 2
    cme = (2 * (1 - v2.mean()) ** 2 + 3 * (6 - v2.mean()) ** 2 + 1 * (1 - v2.mean()) ** 2) / 2
    cmd = (1 + 1 + 1 + 0 + 1 + 0) / 3
    assert np.isclose(out2["sd_entre_replicas"] ** 2, (cme - cmd) / n0)
    # sin variacion entre replicas: se recorta a 0
    out3 = H2.componente_varianza([1, 3, 1, 3], [1, 1, 2, 2])
    assert out3["sd_entre_replicas"] == 0.0 and out3["fraccion_entre"] == 0.0


def test_h2_prueba_de_signo_y_dispersion(ensayo):
    from scipy.stats import binomtest

    cfg = _cfg()
    h2 = ensayo["h2"]
    sg = pd.read_csv(h2 / "H2_hipotesis_signo.csv")
    assert len(sg) == 12 and (sg["familia_m"] == 12).all()
    runs = pd.read_csv(ensayo["out"] / H1.SALIDA_RUNS, float_precision="round_trip")
    limpio = runs[runs["arm"] == "limpio"]
    delta = config.require(cfg, "contrastes.delta.fdr")
    d = np.round(H2.ventaja_por_replica(limpio, cfg, "kpca", "dpca", 9) - delta, 10)
    d = d[d != 0]
    fila = sg[(sg["fault"] == 9) & (sg["method"] == "kpca") & (sg["baseline"] == "dpca")].iloc[0]
    assert fila["n"] == d.size and fila["por_encima_de_delta"] == (d > 0).sum()
    assert np.isclose(fila["p_signo_apoya"], binomtest(int((d > 0).sum()), d.size, 0.5, alternative="less").pvalue)
    disp = pd.read_csv(h2 / "H2_dispersion_replicas.csv")
    ven = disp[disp["que"] == "ventaja"]
    assert len(ven) == 12 + 16
    f = ven[(ven["faultNumber"] == 3) & (ven["method"] == "ae") & (ven["baseline"] == "pca")].iloc[0]
    medias = H2.ventaja_por_replica(limpio, cfg, "ae", "pca", 3)
    assert np.isclose(f["media"], medias.mean()) and np.isclose(f["sd_medias_replica"], medias.std(ddof=1))
    assert f["n_replicas"] == R_ENSAYO
    assert (disp.loc[disp["que"] == "exceso_far_gemela", "papel"] == "descriptivo").all()
    rep = pd.read_csv(h2 / "H2_replicas.csv")
    assert {"fdr_far_igualada", "pr_auc"} <= set(rep.columns)
    assert {"por_debajo_de_delta", "todas_por_debajo_de_delta", "nota"} <= set(sg.columns)
    tramo = pd.read_csv(h2 / "H2_tramo_copiado.csv")
    assert (tramo["n_no_medible"] == 0).all()
    comp = pd.read_csv(h2 / "H2_compromiso_deteccion.csv")
    assert comp["fdr_far_igualada_17_media"].notna().all()


def test_h2_codigo_congelado_y_c1_obligatorio(ensayo, tmp_path, capsys):
    import copy

    runs = ensayo["out"] / H1.SALIDA_RUNS
    prov0 = json.loads((ensayo["out"] / (H1.SALIDA_RUNS[:-4] + ".provenance.json")).read_text(encoding="utf-8"))
    assert prov0["config"]["codigo_sha256"] == H1.huella_codigo()

    def real(nombre, cambio):
        carpeta = tmp_path / nombre
        carpeta.mkdir()
        (carpeta / H1.SALIDA_RUNS).write_text(runs.read_text(encoding="utf-8"), encoding="utf-8")
        prov = copy.deepcopy(prov0)
        prov["extra"]["ensayo"] = False
        cambio(prov)
        (carpeta / (H1.SALIDA_RUNS[:-4] + ".provenance.json")).write_text(json.dumps(prov), encoding="utf-8")
        return carpeta / H1.SALIDA_RUNS

    r = real("codigo", lambda p: p["config"].__setitem__("codigo_sha256", "otro"))
    assert H2.ejecutar(["--runs", str(r), "--coste", str(ensayo["coste"]), "--out", str(tmp_path / "x")]) == 2
    assert "codigo_sha256" in capsys.readouterr().err
    r = real("h2", lambda p: p["extra"].__setitem__("codigo_h2_sha256", "otro"))
    assert H2.ejecutar(["--runs", str(r), "--coste", str(ensayo["coste"]), "--out", str(tmp_path / "w")]) == 2
    assert "codigo_h2_sha256" in capsys.readouterr().err
    r = real("c1", lambda p: None)
    assert H2.ejecutar(["--runs", str(r), "--coste", str(ensayo["coste"]), "--out", str(tmp_path / "y")]) == 2
    assert "el coste tiene que ser" in capsys.readouterr().err


def test_huellas_de_codigo_y_rutas_confirmadas(tmp_path, monkeypatch):
    """Cambiar H2 cambia huella_h2 y no huella_codigo (la que decide si se reanuda); cambiar tfmfdd
    cambia huella_codigo. Las rutas que tienen que estar confirmadas incluyen H2 y C1, y el P1 del KPCA
    solo si el KPCA esta en la hipotesis."""
    import copy
    import shutil

    raiz = tmp_path / "repo"
    shutil.copytree(RAIZ / "tfmfdd", raiz / "tfmfdd", ignore=shutil.ignore_patterns("__pycache__"))
    (raiz / "experiments").mkdir()
    for n in ("H1_deteccion_confirmatoria.py", "H2_veredicto_deteccion.py", "P1_piloto_varianza.py",
              "I0_ids_rieth.py"):
        shutil.copy(RAIZ / "experiments" / n, raiz / "experiments" / n)
    monkeypatch.setattr(H1, "RAIZ", raiz)
    codigo, h2 = H1.huella_codigo(), H1.huella_h2()
    ruta_h2 = raiz / "experiments" / "H2_veredicto_deteccion.py"
    ruta_h2.write_text(ruta_h2.read_text(encoding="utf-8") + "\n# otro\n", encoding="utf-8")
    assert H1.huella_codigo() == codigo and H1.huella_h2() != h2
    ruta_stats = raiz / "tfmfdd" / "stats.py"
    ruta_stats.write_text(ruta_stats.read_text(encoding="utf-8") + "\n# otro\n", encoding="utf-8")
    assert H1.huella_codigo() != codigo
    monkeypatch.undo()
    cfg = _cfg()
    rutas = {p.name for p in H1.rutas_confirmadas(RAIZ / "results" / "summary", H1.nombres_p1(cfg))}
    assert {"H2_veredicto_deteccion.py", "C1_coste_detectores.csv", "C1_coste_detectores.provenance.json",
            H1.P1_KPCA} <= rutas
    otro = copy.deepcopy(cfg)
    otro["hipotesis"]["metodos"] = ["ae"]
    assert H1.nombres_p1(otro) == [H1.P1_AE]
    assert H1.P1_KPCA not in {p.name for p in H1.rutas_confirmadas(RAIZ / "results" / "summary",
                                                                     H1.nombres_p1(otro))}


# ------------------------------------------- autoencoder del OE3 (fila del 2026-12-06)

def test_h1_brazos_del_autoencoder(ensayo):
    """Los brazos del factor 1 del autoencoder: el mismo estadistico, solo cambia el limite; los cuatro
    en los 20 fallos, con su limite en H1_modelos.csv."""
    runs = pd.read_csv(ensayo["out"] / H1.SALIDA_RUNS, float_precision="round_trip")
    ae = runs[runs["method"] == "ae"]
    assert set(ae["arm"]) == {"limpio", "en_muestra", "reservada_14", "lyu_p98_65"}
    assert ae.groupby("arm")["faultNumber"].nunique().eq(21).all()
    mod = pd.read_csv(ensayo["out"] / H1.SALIDA_MODELOS)
    lim = mod[mod["method"] == "ae"]
    assert set(lim["arm"]) == {"limpio", "en_muestra", "reservada_14", "lyu_p98_65"}
    assert (lim["ae_architecture"] == "conv_lyu").all()
    # el limite de cada brazo es el que usa la fila (mismo modelo, misma replica)
    m = ae.merge(lim[["replica", "arm", "ae_limit"]], on=["replica", "arm"])
    assert np.allclose(m["limit"], m["ae_limit"])


def test_h2_factor1_del_autoencoder(ensayo):
    f1 = pd.read_csv(ensayo["h2"] / "H2_factor1.csv")
    p = f1[f1["familia"] == "principal_autoencoder"]
    assert len(p) == 1 and p["method"].iloc[0] == "ae" and p["arm"].iloc[0] == "en_muestra"
    assert p["family_m"].iloc[0] == 1
    assert set(f1.loc[f1["arm"] == "lyu_p98_65", "familia"]) == {"descriptiva"}
    assert "reservada_14" in set(f1.loc[(f1["method"] == "ae") & (f1["familia"] == "exploratoria"), "arm"])
    # los cinco de siempre no cambian de familia
    assert (f1.loc[f1["familia"] == "principal", "family_m"] == 5).all()
    # sin autoencoder en ninguna replica: su contraste, no contrastable
    cfg = _cfg()
    runs = pd.read_csv(ensayo["out"] / H1.SALIDA_RUNS, float_precision="round_trip")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sin = H2.factor1(runs[runs["method"] != "ae"], cfg)
    q = sin[sin["familia"] == "principal_autoencoder"]
    assert len(q) == 1 and q["outcome"].iloc[0] == stats.OUTCOME_UNTESTABLE


def test_h2_sensibilidad_sin_las_simulaciones_de_lyu(ensayo):
    cfg = _cfg()
    runs = pd.read_csv(ensayo["out"] / H1.SALIDA_RUNS, float_precision="round_trip")
    pares = {(0, 101), (5, 102), (3, 103)}            # (3, 103) no puede estar en el de Lyu; aqui, para contar
    t = H2.sensibilidad_lyu(runs, cfg, pares)
    fuera = ((runs["simulationRun"] == 101) | ((runs["faultNumber"] == 5) & (runs["simulationRun"] == 102))
             | ((runs["faultNumber"] == 3) & (runs["simulationRun"] == 103)))
    assert (t["filas_fuera"] == int(fuera.sum())).all()
    assert set(t["tabla"]) == {"veredicto", "factor1"}
    assert {"principal", "principal_autoencoder"} <= set(t["familia"].dropna())
    # la que escribe H2 en el ensayo: con la tabla real de Lyu
    guardada = pd.read_csv(ensayo["h2"] / "H2_sensibilidad_lyu.csv")
    assert "veredicto" in set(guardada["tabla"])
