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
    assert brazos["ae"] == brazos["kpca_sensibilidad"] == {"limpio"}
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
    assert set(comp["method"]) == {"pca", "dpca", "kpca", "ae", "kpca_sensibilidad"}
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
    assert set(rep["method"]) == {"pca", "dpca", "kpca", "ae", "kpca_sensibilidad"}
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
    otro["robustez"]["tipo_ruido"] = "gaussian"
    otro["contrastes"]["delta"]["macro_f1"] = 0.03
    otro["compromiso"]["diagnostico"]["candidatos"] = [{"nombre": "rf", "familia": 2}]
    assert H1.huella_reglas(otro) == base
    otro["contrastes"]["delta"]["fdr"] = 0.03
    assert H1.huella_reglas(otro) != base


def test_h1_se_niega_si_tfmfdd_no_es_el_del_repositorio(monkeypatch):
    monkeypatch.setattr(H1.tfmfdd, "__file__", "/otra/copia/tfmfdd/__init__.py")
    with pytest.raises(H1.NoSeEjecuta, match="pip install -e"):
        H1.comprobar_paquete()
