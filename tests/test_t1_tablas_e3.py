"""Pruebas de experiments/T1_tablas_e3.py (tablas de la E3 a partir de H2).

Las de formato no necesitan datos. Las de entradas copian las tablas de H2 de
results/summary a una carpeta temporal y se saltan si no estan.
"""
import importlib.util
import shutil
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("T1", RAIZ / "experiments" / "T1_tablas_e3.py")
T1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T1)

RESUMEN = RAIZ / "results" / "summary"
HAY_H2 = all((RESUMEN / n).is_file() for n in T1.ENTRADAS)


def test_num_coma_decimal_y_menos_tipografico():
    assert T1.num(0.0030469, 4) == "0,0030"
    assert T1.num(-0.034219, 3) == "−0,034"
    assert T1.num(-0.00001, 3) == "0,000"  # sin "menos cero"
    assert T1.num(float("nan"), 3) == ""


def test_intervalo_y_p():
    assert T1.intervalo(0.0009375, 0.006328, 4) == "[0,0009; 0,0063]"
    assert T1.intervalo(float("nan"), 0.1, 3) == ""
    assert T1.pval(0.000244) == "< 0,001"
    assert T1.pval(0.026123) == "0,026"


def test_nivel_exige_un_solo_nivel():
    assert T1.nivel(pd.Series([0.9, 0.9])) == "90 %"
    with pytest.raises(T1.NoSeGenera):
        T1.nivel(pd.Series([0.9, 0.95]))


def _copia(tmp_path):
    for n in T1.ENTRADAS:
        shutil.copy(RESUMEN / n, tmp_path / n)
        shutil.copy(RESUMEN / n.replace(".csv", ".provenance.json"),
                    tmp_path / n.replace(".csv", ".provenance.json"))
    return tmp_path


@pytest.mark.skipif(not HAY_H2, reason="no estan las tablas de H2 en results/summary")
def test_genera_las_tablas_y_conserva_las_cifras(tmp_path):
    entrada = _copia(tmp_path)
    out = tmp_path / "salida"
    assert T1.ejecutar(["--entrada", str(entrada), "--out", str(out)]) == 0
    assert (out / "tablas_e3.html").is_file()
    hip = pd.read_csv(out / "TE3_hipotesis.csv", dtype=str)
    assert len(hip) == 12
    h2 = pd.read_csv(entrada / "H2_hipotesis.csv")
    h2 = h2[(h2["principal"]) & (h2["role"] == "confirmatoria")]
    # la ventaja de cada fila es la de H2, solo con otro formato
    assert list(hip["Ventaja (HL)"]) == [T1.num(v, 4) for v in h2["hl_estimate"]]
    f1 = pd.read_csv(out / "TE3_factor1.csv", dtype=str)
    assert (f1["Familia (m)"] == "Principal (5)").sum() == 5
    assert (f1["Método"] == "Conv-AE").sum() == 3
    um = pd.read_csv(out / "TE3_umbrales_ae.csv", dtype=str)
    d = pd.read_csv(entrada / "H2_descriptiva.csv")
    lyu = d[(d["method"] == "ae") & (d["arm"] == "lyu_p98_65") & (d["faultNumber"] == 0)]["far_mean"].iloc[0]
    assert um.loc[um["Fallo"] == "0", "Conv-AE, umbral de Lyu (p98,65)"].iloc[0] == T1.num(lyu, 3)
    assert len(um) == 21


@pytest.mark.skipif(not HAY_H2, reason="no estan las tablas de H2 en results/summary")
def test_se_niega_si_un_csv_no_es_el_de_su_procedencia(tmp_path):
    entrada = _copia(tmp_path)
    ruta = entrada / "H2_factor1.csv"
    ruta.write_text(ruta.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    out = tmp_path / "salida"
    assert T1.ejecutar(["--entrada", str(entrada), "--out", str(out)]) == 2
    assert not out.exists()
