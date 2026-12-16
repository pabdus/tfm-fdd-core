"""Pruebas de la segunda adenda del 02/12/2026: el delta del retardo, la confirmacion
de min_fdr y de la convencion del retardo, y el coste (hoja
Revisiones_E2/Decision_Retardo_Coste_02dic/). Fijan los valores en los dos yaml y
la fila del registro, con la declaracion de lo visto."""
from pathlib import Path

from tfmfdd import config

RAIZ = Path(__file__).resolve().parents[1]
YAMLS = (RAIZ / "configs" / "baseline.yaml", RAIZ / "tfmfdd" / "configs" / "baseline.yaml")

COSTE = {"maquina_referencia": "ASUS TUF F15, Intel Core i7-13620H, 16 GB, Windows 11, CPU",
         "hilos_blas": 1, "hilos_torch": 1, "ajuste_incluye": "ajuste_y_calibracion",
         "batch_size": 1, "n_repeats_fit": 3, "n_warmup_fit": 1, "n_repeats_infer": 5,
         "n_warmup_infer": 10, "memoria_reportada": "ajuste_e_inferencia"}


def test_valores_en_los_dos_yaml():
    for ruta in YAMLS:
        cfg = config.load_yaml(ruta)
        assert config.get(cfg, "contrastes.delta.retardo_muestras") == 3
        k = config.get(cfg, "protocolo.k_alarmas")
        minutos = config.get(cfg, "protocolo.sample_minutes")
        assert config.get(cfg, "contrastes.delta.retardo_muestras") == k            # el ancla
        assert config.get(cfg, "contrastes.delta.retardo_muestras") * minutos == 9.0
        assert config.get(cfg, "protocolo.min_fdr") == 0.10
        assert config.get(cfg, "protocolo.retardo_convencion") == "appearance"
        assert config.get(cfg, "coste") == COSTE
        assert "CPU" in config.get(cfg, "coste.maquina_referencia")
        assert len(config.pending(cfg)) == 8      # 19 hasta la adenda del diagnostico (2026-12-16)
        assert not [p for p in config.pending(cfg) if p.startswith("coste.")]


def test_el_compromiso_usa_lote_1():
    cfg = config.load_yaml(YAMLS[0])
    assert config.get(cfg, "coste.batch_size") == 1
    orden = config.get(cfg, "compromiso.deteccion.orden")
    assert [o["metrica"] for o in orden] == ["exceso_far_gemela", "retardo", "log10_inferencia_s"]
    assert orden[1]["empate"] == "contrastes.delta.retardo_muestras"


def test_fila_del_registro():
    registro = (RAIZ / "docs" / "decisiones.md").read_bytes().decode("ascii")
    filas = [l for l in registro.splitlines()
             if l.startswith("| 2026-12-02 |") and "contrastes.delta.retardo_muestras" in l
             and "coste" in l and "min_fdr_sensibilidad" not in l]
    assert len(filas) == 1 and filas[0].count("|") == 5
    fila = filas[0]
    for texto in ("3 muestras (9 minutos)", "Russell et al. (2000, p. 91)", "solo los retardos del A1",
                  "no abrio las columnas", "protocolo.min_fdr = 0,10", "appearance", "Windows 11",
                  "sin GPU", "ninguna simulacion confirmatoria"):
        assert texto in fila, texto
    fechas = [l[2:12] for l in registro.splitlines() if l.startswith("| 20")]
    assert fechas == sorted(fechas)
