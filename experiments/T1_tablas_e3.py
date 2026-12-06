"""Tablas de la memoria (E3) con los resultados de la deteccion confirmatoria.

Que hace. Lee las tablas de H2 en results/summary y escribe, sin calcular nada
nuevo, las tablas que entran en la memoria: cada cifra sale de un CSV de H2 y
solo cambia su formato (coma decimal, intervalos entre corchetes, nombres de
metodo legibles). Asi ninguna cifra de la memoria se escribe a mano.

Antes de escribir comprueba que cada CSV de H2 es el que describe su
.provenance.json, que no viene de un ensayo y que todos salen del mismo CSV de
H1. Si algo falla, no escribe nada.

Salida (por defecto, results/summary/tablas_e3/):
  - un CSV por tabla (TE3_*.csv), con su .provenance.json;
  - tablas_e3.html, con todas las tablas, su titulo y su fuente, para abrirlo en
    el navegador y copiar cada tabla a Word.

Uso:
    python experiments/T1_tablas_e3.py
"""
from __future__ import annotations

import argparse
import html
import math
import sys
from pathlib import Path

import pandas as pd

from tfmfdd import config, provenance

RAIZ = Path(__file__).resolve().parents[1]
ENTRADA_DEFECTO = RAIZ / "results" / "summary"
SALIDA_DEFECTO = RAIZ / "results" / "summary" / "tablas_e3"

ENTRADAS = (
    "H2_hipotesis.csv", "H2_hipotesis_veredicto.csv", "H2_hipotesis_signo.csv",
    "H2_hipotesis_secundaria.csv", "H2_hipotesis_publicada.csv", "H2_sensibilidad_lyu.csv",
    "H2_descriptiva.csv", "H2_compromiso_deteccion.csv", "H2_compromiso_pasos.csv",
    "H2_sensibilidad_min_fdr_compromiso.csv", "H2_factor1.csv",
)

METODOS = {
    "pca": "PCA (SPE)", "dpca": "DPCA (SPE)", "kpca": "KPCA (SPE)", "ae": "Conv-AE",
    "pca_t2": "PCA (T²)", "dpca_t2": "DPCA (T²)", "kpca_sensibilidad": "KPCA (ancho de sensibilidad)",
    "pca_t2_o_spe": "PCA (T² o SPE)", "dpca_t2_o_spe": "DPCA (T² o SPE)",
}
BRAZOS = {
    "en_muestra": "En muestra", "limpio": "Limpio", "reservada_14": "Reservada (14)",
    "lyu_p98_65": "Umbral de Lyu (p98,65)", "spe_jackson": "SPE de Jackson", "t2_beta": "T² Beta",
    "t2_f": "T² F",
}
ESTADISTICOS = {"t2": "T²", "spe": "SPE", "t2_o_spe": "T² o SPE"}
CRITERIOS = {
    "far": "FAR (restricción)", "exceso_far_gemela": "Exceso sobre la FAR", "retardo": "Retardo",
    "log10_inferencia_s": "Tiempo de inferencia",
}
FAMILIAS = {
    "principal": "Principal", "principal_autoencoder": "Autoencoder",
    "descriptiva": "Descriptiva", "exploratoria": "Exploratoria",
}


class NoSeGenera(Exception):
    """Una comprobacion previa fallo: no se escribe ninguna tabla."""


# ---------------------------------------------------------------- formato

def num(x, decimales: int) -> str:
    """Numero con coma decimal y signo menos tipografico; vacio si falta."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    texto = f"{float(x):.{decimales}f}"
    if texto.lstrip("-").strip("0").strip(".") == "":
        texto = texto.lstrip("-")
    return texto.replace("-", "−").replace(".", ",")


def intervalo(bajo, alto, decimales: int) -> str:
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (bajo, alto)):
        return ""
    return f"[{num(bajo, decimales)}; {num(alto, decimales)}]"


def pval(p) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return ""
    return "< 0,001" if p < 0.001 else num(p, 3)


def si_no(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return "Sí" if bool(v) else "No"


def metodo(nombre) -> str:
    return METODOS.get(str(nombre), str(nombre))


def brazo(nombre) -> str:
    return BRAZOS.get(str(nombre), str(nombre))


def nivel(serie) -> str:
    """El nivel del intervalo, tal como lo guarda H2 (0.9 -> "90 %")."""
    valores = sorted(set(float(v) for v in serie.dropna()))
    if len(valores) != 1:
        raise NoSeGenera(f"se esperaba un solo nivel de intervalo y hay {valores}")
    return f"{num(100 * valores[0], 0)} %"


# ---------------------------------------------------------------- entradas

def cargar(carpeta: Path) -> tuple[dict, dict]:
    """Lee las tablas de H2 y comprueba su procedencia. Devuelve (tablas, huellas)."""
    tablas, huellas, h1 = {}, {}, set()
    for nombre in ENTRADAS:
        ruta = carpeta / nombre
        if not ruta.is_file():
            raise NoSeGenera(f"no esta {ruta}: corre antes experiments/H2_veredicto_deteccion.py")
        prov = provenance.read_provenance(ruta)
        sha = provenance.file_sha256(ruta, text=True)
        if prov.get("csv_sha256") != sha:
            raise NoSeGenera(f"{nombre} no es el CSV que describe su .provenance.json (SHA-256 distinta)")
        extra = prov.get("extra") or {}
        if extra.get("ensayo"):
            raise NoSeGenera(f"{nombre} viene de un ensayo: no entra en la memoria")
        h1.add(((extra.get("entradas") or {}).get("h1_runs") or {}).get("sha256"))
        tablas[nombre] = pd.read_csv(ruta, float_precision="round_trip")
        huellas[nombre] = sha
    if len(h1) != 1 or None in h1:
        raise NoSeGenera(f"las tablas de H2 no salen todas del mismo CSV de H1: {sorted(map(str, h1))}")
    return tablas, {"h2": huellas, "h1_runs_sha256": h1.pop()}


# ---------------------------------------------------------------- tablas

def t_hipotesis(t: dict, margen: float) -> pd.DataFrame:
    d = t["H2_hipotesis.csv"]
    d = d[(d["margen_suelo"] == margen) & (d["role"] == "confirmatoria")]
    if len(d) != 12:
        raise NoSeGenera(f"la familia de la hipotesis tiene {len(d)} filas y no 12")
    niv = nivel(d["ci_level"])
    filas = []
    for r in d.itertuples():
        resultado = r.outcome + (" (en el suelo)" if bool(r.floor) else "")
        filas.append({
            "Fallo": int(r.fault), "Método": metodo(r.method), "Baseline": metodo(r.baseline),
            "Ventaja (HL)": num(r.hl_estimate, 4), f"IC {niv}": intervalo(r.ci_low, r.ci_high, 4),
            "p (no superioridad)": pval(r.p_below_delta),
            "p (ventaja relevante, Holm)": pval(r.p_above_delta_holm),
            "Detecta el método": si_no(r.detects_method), "Detecta el baseline": si_no(r.detects_baseline),
            "Resultado": resultado, "Cuenta para apoyar": si_no(r.counts_as_support),
        })
    return pd.DataFrame(filas)


def t_controles(t: dict, margen: float) -> pd.DataFrame:
    d = t["H2_hipotesis.csv"]
    d = d[(d["margen_suelo"] == margen) & (d["role"] == "control")]
    niv = nivel(d["ci_level"])
    filas = []
    for r in d.itertuples():
        filas.append({
            "Fallo": int(r.fault), "Método": metodo(r.method), "Baseline": metodo(r.baseline),
            "Ventaja (HL)": num(r.hl_estimate, 3), f"IC {niv}": intervalo(r.ci_low, r.ci_high, 3),
            "Detecta el método": si_no(r.detects_method), "Detecta el baseline": si_no(r.detects_baseline),
            "Control superado": si_no(r.control_ok), "Ventaja (informativa)": r.control_outcome,
        })
    return pd.DataFrame(filas)


def t_veredicto(t: dict) -> pd.DataFrame:
    v = t["H2_hipotesis_veredicto.csv"]
    s = t["H2_sensibilidad_lyu.csv"]
    s = s[s["tabla"] == "veredicto"]
    sin_lyu = {round(float(r.margen_suelo), 6): r.verdict for r in s.itertuples()}
    filas = []
    for r in v.sort_values("margen_suelo").itertuples():
        m = round(float(r.margen_suelo), 6)
        if m not in sin_lyu:
            raise NoSeGenera(f"H2_sensibilidad_lyu.csv no tiene el margen {m}")
        filas.append({
            "Margen del suelo": num(r.margen_suelo, 3),
            "Papel": "Registrado (principal)" if bool(r.principal) else "Sensibilidad (descriptiva)",
            "Veredicto": r.verdict, "Sin las simulaciones del ajuste de Lyu": sin_lyu[m],
        })
    return pd.DataFrame(filas)


def t_signo(t: dict) -> pd.DataFrame:
    d = t["H2_hipotesis_signo.csv"]
    filas = []
    for r in d.itertuples():
        filas.append({
            "Fallo": int(r.fault), "Método": metodo(r.method), "Baseline": metodo(r.baseline),
            "Réplicas": int(r.n), "Réplicas por encima de delta": int(r.por_encima_de_delta),
            "p (relevante, Holm)": pval(r.p_signo_relevante_holm),
            "Por debajo de delta": si_no(r.por_debajo_de_delta),
            "Relevante tras Holm": si_no(r.relevante_tras_holm),
        })
    return pd.DataFrame(filas)


def t_secundaria(t: dict) -> pd.DataFrame:
    d = t["H2_hipotesis_secundaria.csv"]
    niv = nivel(d["ci_level"])
    filas = []
    for r in d.itertuples():
        filas.append({
            "Estadístico": ESTADISTICOS.get(str(r.statistic), str(r.statistic)), "Fallo": int(r.fault),
            "Método": metodo(r.method), "Baseline": metodo(r.baseline),
            "Ventaja (HL)": num(r.hl_estimate, 4), f"IC {niv}": intervalo(r.ci_low, r.ci_high, 4),
            "Detecta el método": si_no(r.detects_method), "Detecta el baseline": si_no(r.detects_baseline),
            "Resultado": r.outcome, "Relevante tras Holm": si_no(r.relevante_tras_holm),
        })
    return pd.DataFrame(filas)


def t_publicadas(t: dict) -> pd.DataFrame:
    d = t["H2_hipotesis_publicada.csv"]
    d = d[d["published"].notna()]  # las comparaciones sin fila publicada no entran
    if d.empty:
        raise NoSeGenera("H2_hipotesis_publicada.csv no tiene ninguna ventaja publicada con la que comparar")
    niv = nivel(d["ci_level"])
    filas = []
    for r in d.itertuples():
        filas.append({
            "Fallo": int(r.fault), "Comparación medida": f"{metodo(r.method_ours)} frente a {metodo(r.baseline_ours)}",
            "Artículo": r.article, "Comparación publicada": f"{r.method} frente a {r.baseline}",
            "Métrica": r.metric, "Ventaja publicada": num(r.published, 4),
            "Ventaja medida (HL)": num(r.hl_estimate, 4), f"IC {niv}": intervalo(r.ci_low, r.ci_high, 4),
            "Resultado (informativo)": r.outcome,
        })
    return pd.DataFrame(filas)


def t_fdr(t: dict, fallos_hipotesis, fallos_control) -> pd.DataFrame:
    d = t["H2_descriptiva.csv"]
    orden = ["pca", "dpca", "kpca", "ae"]
    d = d[(d["arm"] == "limpio") & (d["method"].isin(orden))]
    faltan = set(orden) - set(d["method"])
    if faltan:
        raise NoSeGenera(f"H2_descriptiva.csv no tiene el brazo limpio de {sorted(faltan)}")
    filas = []
    for f in sorted(int(x) for x in d["faultNumber"].unique()):
        sub = d[d["faultNumber"] == f].set_index("method")
        col = "far_mean" if f == 0 else "fdr_mean"
        papel = ("Normal (FAR)" if f == 0 else "Hipótesis" if f in fallos_hipotesis
                 else "Control" if f in fallos_control else "")
        fila = {"Fallo": f, "Papel": papel}
        for m in orden:
            fila[metodo(m)] = num(sub.loc[m, col], 3)
        filas.append(fila)
    return pd.DataFrame(filas)


def t_umbrales_ae(t: dict, fallos_hipotesis, fallos_control) -> pd.DataFrame:
    """El mismo Conv-AE con los cuatro umbrales, y el PCA (SPE) limpio como referencia."""
    d = t["H2_descriptiva.csv"]
    brazos = ["limpio", "reservada_14", "en_muestra", "lyu_p98_65"]
    ae = d[(d["method"] == "ae") & (d["arm"].isin(brazos))]
    pca = d[(d["method"] == "pca") & (d["arm"] == "limpio")]
    faltan = set(brazos) - set(ae["arm"])
    if faltan or pca.empty:
        raise NoSeGenera(f"H2_descriptiva.csv no tiene los brazos del autoencoder {sorted(faltan)} "
                         "o el PCA limpio")
    filas = []
    for f in sorted(int(x) for x in ae["faultNumber"].unique()):
        col = "far_mean" if f == 0 else "fdr_mean"
        papel = ("Normal (FAR)" if f == 0 else "Hipótesis" if f in fallos_hipotesis
                 else "Control" if f in fallos_control else "")
        fila = {"Fallo": f, "Papel": papel}
        sub = ae[ae["faultNumber"] == f].set_index("arm")
        for b in brazos:
            nombre = brazo(b)
            fila[f"Conv-AE, {nombre[0].lower() + nombre[1:]}"] = num(sub.loc[b, col], 3)
        fila["PCA (SPE), limpio"] = num(pca[pca["faultNumber"] == f][col].iloc[0], 3)
        filas.append(fila)
    return pd.DataFrame(filas)


def t_compromiso(t: dict) -> pd.DataFrame:
    d = t["H2_compromiso_deteccion.csv"]
    d = d[d["papel"] == "criterio"]
    filas = []
    for r in d.itertuples():
        filas.append({
            "Candidato": metodo(r.method), "Familia": int(r.familia),
            "FAR": num(r.far_media, 4), "Exceso sobre la FAR (17 fallos)": num(r.exceso_17_media, 3),
            "Retardo (muestras, 17 fallos)": num(r.retardo_17_media, 2),
            "log10 inferencia (s)": num(r.log10_inferencia_s, 2),
            "FDR a FAR igualada (17 fallos, descriptiva)": num(r.fdr_far_igualada_17_media, 3),
            "Elegido": si_no(r.elegido), "Desviación": si_no(r.desviacion),
        })
    return pd.DataFrame(filas)


def t_pasos(t: dict) -> pd.DataFrame:
    d = t["H2_compromiso_pasos.csv"]

    def lista(v):
        if not isinstance(v, str):
            return ""
        return ", ".join(metodo(x) for x in v.split(";"))

    def par(v):
        if not isinstance(v, str):
            return ""
        a, b = (x.strip() for x in v.split(" - "))
        return f"{metodo(a)} frente a {metodo(b)}"

    filas, paso, anterior = [], 0, None
    for r in d.itertuples():
        if r.paso != anterior:  # los pares de un mismo criterio son un solo paso
            paso, anterior = paso + 1, r.paso
        filas.append({
            "Paso": paso, "Criterio": CRITERIOS.get(r.paso, r.paso), "Siguen": lista(r.siguen),
            "Salen": lista(r.salen), "Par contrastado": par(r.par), "p (sin ajustar)": pval(r.p),
            "Mejor del par": metodo(r.mejor) if isinstance(r.mejor, str) else "",
            "Elimina (Holm en el paso)": si_no(r.elimina) if isinstance(r.par, str) else "",
        })
    return pd.DataFrame(filas)


def t_min_fdr(t: dict) -> pd.DataFrame:
    d = t["H2_sensibilidad_min_fdr_compromiso.csv"]
    filas = []
    for m, sub in d.groupby("min_fdr", sort=True):
        elegidos = ", ".join(metodo(x) for x in sub.loc[sub["elegido"], "method"]) or "ninguno"
        filas.append({
            "Umbral mínimo de FDR": num(m, 2),
            "Papel": "Registrado" if bool(sub["referencia"].any()) else "Sensibilidad (descriptiva)",
            "Elegido": elegidos,
        })
    return pd.DataFrame(filas)


def t_factor1(t: dict) -> pd.DataFrame:
    d = t["H2_factor1.csv"]
    d = d[(d["metric"] == "far") & d["faultNumber"].isna()]
    principal = d[d["familia"] == "principal"]
    ae = d[d["method"] == "ae"]
    if len(principal) != 5 or ae.empty:
        raise NoSeGenera(f"el factor 1 tiene {len(principal)} contrastes principales (se esperaban 5) "
                         f"y {len(ae)} filas del autoencoder")
    d = pd.concat([principal, ae])
    niv = nivel(d["ci_level"])
    filas = []
    for r in d.itertuples():
        filas.append({
            "Método": metodo(r.method), "Brazo frente a limpio": brazo(r.arm),
            "Familia (m)": f"{FAMILIAS.get(r.familia, r.familia)} ({int(r.family_m)})",
            "Diferencia de FAR (HL)": num(r.hl_estimate, 4), f"IC {niv}": intervalo(r.ci_low, r.ci_high, 4),
            "p (relevante, Holm)": pval(r.p_relevant_holm), "p (equivalente, Holm)": pval(r.p_equivalent_holm),
            "Resultado": r.outcome,
        })
    return pd.DataFrame(filas)


def construir(t: dict, cfg) -> list[tuple[str, str, str, pd.DataFrame]]:
    """(fichero, titulo, fuente, tabla) de cada tabla de la memoria."""
    margen = float(config.require(cfg, "deteccion.suelo.margen"))
    fallos_h = [int(f) for f in config.require(cfg, "fallos_dificiles")]
    fallos_c = [int(f) for f in config.require(cfg, "hipotesis.fallos_control.fallos")]
    return [
        ("TE3_hipotesis.csv",
         "Comparaciones de la hipótesis (fallos 3, 9 y 15): ventaja en el exceso sobre la FAR de la normal emparejada",
         "H2_hipotesis.csv (familia de 12, margen del suelo registrado)", t_hipotesis(t, margen)),
        ("TE3_veredicto_margen.csv",
         "Veredicto de la hipótesis con el margen del suelo registrado y con los de sensibilidad",
         "H2_hipotesis_veredicto.csv y H2_sensibilidad_lyu.csv", t_veredicto(t)),
        ("TE3_controles.csv",
         "Fallos de control: detección de cada método y ventaja (informativa)",
         "H2_hipotesis.csv (controles, margen del suelo registrado)", t_controles(t, margen)),
        ("TE3_signo.csv",
         "Prueba de signo sobre las ventajas de réplica (sensibilidad a la simetría, descriptiva)",
         "H2_hipotesis_signo.csv", t_signo(t)),
        ("TE3_hipotesis_secundaria.csv",
         "Hipótesis secundaria con el estadístico T² (fallos 3, 9 y 15)",
         "H2_hipotesis_secundaria.csv", t_secundaria(t)),
        ("TE3_publicadas.csv",
         "Ventaja medida frente a la publicada (información, fuera del veredicto)",
         "H2_hipotesis_publicada.csv", t_publicadas(t)),
        ("TE3_fdr_por_fallo.csv",
         "FDR media por fallo de cada detector con el umbral limpio (descriptiva); fila 0: FAR en las normales de prueba",
         "H2_descriptiva.csv (brazo limpio)", t_fdr(t, fallos_h, fallos_c)),
        ("TE3_umbrales_ae.csv",
         "El mismo Conv-AE con cuatro umbrales: FDR media por fallo; fila 0: FAR en las normales de prueba "
         "(descriptiva), con el PCA (SPE) limpio como referencia",
         "H2_descriptiva.csv (brazos del factor 1 del autoencoder)", t_umbrales_ae(t, fallos_h, fallos_c)),
        ("TE3_compromiso.csv",
         "Criterio de mejor compromiso de la detección: métricas de cada candidato",
         "H2_compromiso_deteccion.csv", t_compromiso(t)),
        ("TE3_compromiso_pasos.csv",
         "Criterio de mejor compromiso de la detección: restricción y orden, paso a paso",
         "H2_compromiso_pasos.csv", t_pasos(t)),
        ("TE3_compromiso_min_fdr.csv",
         "Candidato elegido con el umbral mínimo de FDR registrado y con los de sensibilidad",
         "H2_sensibilidad_min_fdr_compromiso.csv", t_min_fdr(t)),
        ("TE3_factor1.csv",
         "Factor 1: diferencia de FAR entre el brazo de cada fila y el limpio",
         "H2_factor1.csv (FAR, todas las réplicas)", t_factor1(t)),
    ]


# ---------------------------------------------------------------- salida

def html_tablas(tablas, huellas) -> str:
    partes = [
        "<!DOCTYPE html>", "<html lang=\"es\"><head><meta charset=\"utf-8\">",
        "<title>Tablas de la E3: detección confirmatoria</title>",
        "<style>body{font-family:'Times New Roman',serif;font-size:11pt;margin:2em}"
        "table{border-collapse:collapse;margin:0.4em 0 0.3em}"
        "th,td{border:1px solid #444;padding:2px 6px;text-align:center}"
        "p.t{font-weight:bold;margin-top:2em}p.f{font-size:9pt;margin-top:0}</style></head><body>",
        "<h1>Tablas de la E3: detección confirmatoria</h1>",
        f"<p>Generadas con experiments/T1_tablas_e3.py a partir de results/summary. H1: "
        f"{html.escape(huellas['h1_runs_sha256'][:16])}.</p>",
    ]
    for fichero, titulo, fuente, tabla in tablas:
        partes.append(f"<p class=\"t\">{html.escape(titulo)}</p>")
        partes.append(tabla.to_html(index=False, escape=True, border=0))
        partes.append(f"<p class=\"f\">Fuente: elaboración propia. Generada con experiments/T1_tablas_e3.py "
                      f"a partir de {html.escape(fuente)} ({html.escape(fichero)}).</p>")
    partes.append("</body></html>")
    return "\n".join(partes) + "\n"


def _argumentos(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--entrada", default=None, help=f"carpeta con las tablas de H2 (por defecto "
                   f"{ENTRADA_DEFECTO.as_posix()})")
    p.add_argument("--out", default=None, help=f"carpeta de salida (por defecto {SALIDA_DEFECTO.as_posix()})")
    return p.parse_args(argv)


def ejecutar(argv=None) -> int:
    args = _argumentos(argv)
    cfg, info_cfg = config.load_baseline(args.config, with_info=True)
    entrada = Path(args.entrada) if args.entrada else ENTRADA_DEFECTO
    out = Path(args.out) if args.out else SALIDA_DEFECTO
    try:
        t, huellas = cargar(entrada)
        tablas = construir(t, cfg)
    except (NoSeGenera, KeyError) as exc:
        print(f"T1 no genera las tablas: {exc}", file=sys.stderr)
        return 2
    contexto = provenance.run_context(__file__)
    out.mkdir(parents=True, exist_ok=True)
    for fichero, titulo, fuente, tabla in tablas:
        tabla.to_csv(out / fichero, index=False, encoding="utf-8")
        provenance.write_provenance(out / fichero, config={"titulo": titulo, "fuente": fuente},
                                    config_files=[info_cfg], script=__file__, **contexto,
                                    extra={"entradas": huellas})
    (out / "tablas_e3.html").write_text(html_tablas(tablas, huellas), encoding="utf-8", newline="\n")
    print(f"T1: {len(tablas)} tablas en {out} (CSV con su .provenance.json) y tablas_e3.html")
    return 0


if __name__ == "__main__":
    sys.exit(ejecutar())
