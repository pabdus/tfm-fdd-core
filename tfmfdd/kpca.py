"""Monitor KPCA (PCA con nucleo) con el SPE del espacio de caracteristicas.

La idea, antes del formalismo. El PCA resume las normales en unas pocas
direcciones rectas; si las variables del proceso se relacionan de forma curva,
una recta las describe mal y el residuo de una muestra sana puede salir grande.
El KPCA lleva cada muestra a un espacio de caracteristicas de mucha mas
dimension, donde esa relacion curva se vuelve aproximadamente lineal, y hace el
PCA alli. No hace falta construir ese espacio: basta con el nucleo, que da el
producto escalar entre dos imagenes, k(x, y) = <Phi(x), Phi(y)> (Scholkopf et
al., 1998; Lee et al., 2004).

Lo que implementa este modulo es la configuracion del bloque `kpca` de
configs/baseline.yaml (adenda del 2026-11-04; acta del 26/10, secciones 17 a 22),
y nada mas:

- Nucleo RBF, k(x, y) = exp(-||x - y||^2 / c), sobre las variables estandarizadas
  con las normales de ajuste (preprocessing.Scaler, regla 2). En la notacion
  exp(-||x - y||^2 / (2 sigma^2)), c = 2 sigma^2.
- Ancho: c = la mediana de ||x_i - x_j||^2 sobre los pares i < j de las muestras de
  ajuste ya estandarizadas, sin factor 2 (kpca.ancho = mediana_d2). Solo usa la
  estructura de las normales de ajuste: ni fallos ni simulaciones de prueba. Un
  ancho fijo (el brazo de sensibilidad, c = 520) se pasa como numero.
- Componentes: el primer p cuya varianza acumulada (autovalores del nucleo
  centrado, de mayor a menor y con los negativos numericos a 0) llega a
  `variance`, como PCAMonitor.
- SPE calculado entero: SPE(x) = k~(x, x) - sum_i t_i^2 en los p componentes, con
  k~(x, x) = 1 - (2/N) sum_j k(x, x_j) + media(K) (el SPE_f de Choi et al., 2005;
  la definicion de Lee et al., 2004, p. 227, sin su aproximacion de la ec. 20).
- Sin submuestreo: se ajusta con todas las muestras que llegan.
- Limite: cuantil empirico (limits.limit_empirical) del estadistico de normales
  reservadas (`X_cal`), o de las del ajuste si se pide calibration='in_sample'
  (el brazo sucio del factor 1).

El SPE de este nucleo esta acotado: lejos de todas las normales, k(x, x_j) -> 0 y el
SPE tiende a un valor finito, el mismo para cualquier muestra lejana (Tan et al.,
2020). Una muestra lejana
supera el limite, pero su SPE deja de crecer: no sirve para medir la magnitud de un
fallo, solo para decidir si hay alarma, que es el uso del protocolo.

El T2 del espacio de caracteristicas se calcula tambien, porque lo dibuja la
figura, pero no entra en ningun contraste (bloque kpca, estadistico: spe).

Coste. La matriz del nucleo tiene N x N valores: con N = 7000, 392 MB en float64,
y la descomposicion completa tarda del orden de un minuto
(Revisiones_E2/Decision_KPCA_Ancho_04nov/tiempo_kpca.py). Puntuar una muestra
nueva exige compararla con las N del ajuste; `score` lo hace por bloques para que
la memoria no crezca con el tamano de la prueba.
"""

from __future__ import annotations

import copy

import numpy as np

from . import config as cfgmod
from . import limits as lim
from .pca import CALIBRATIONS, _rows_in, _scaler_rows
from .preprocessing import Scaler

#: Anchos que acepta KPCAMonitor ademas de un numero positivo.
WIDTH_RULES = ("mediana_d2",)
#: Limites que acepta KPCAMonitor (los del protocolo: cuantil empirico).
LIMIT_METHODS = ("empirical",)
#: Filas por bloque al puntuar (960 x 7000 x 8 bytes, unos 54 MB por bloque).
BLOCK_ROWS = 1000


def _sq_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """||a - b||^2 para cada par de filas, sin valores negativos por redondeo."""
    D = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    np.maximum(D, 0.0, out=D)
    return D


def _mediana_pares(D: np.ndarray) -> float:
    """Mediana de D[i, j] para i < j, sin crear indices ni copias de la matriz entera.

    Copia el triangulo superior, fila a fila, en un solo arreglo de n (n - 1) / 2
    valores y busca la mediana en el sitio (np.partition): da el mismo numero que
    np.median(D[np.triu_indices(n, 1)]), sin los dos arreglos de indices ni la
    copia de np.median (con n = 7000, unos 590 MB temporales mas).
    """
    n = len(D)
    m = n * (n - 1) // 2
    valores = np.empty(m)
    a = 0
    for i in range(n - 1):
        b = a + n - 1 - i
        valores[a:b] = D[i, i + 1:]
        a = b
    k = m // 2
    if m % 2:
        valores.partition(k)
        return float(valores[k])
    valores.partition((k - 1, k))
    return float((valores[k - 1] + valores[k]) / 2.0)


def median_sq_distance(Z: np.ndarray) -> float:
    """Mediana de ||z_i - z_j||^2 sobre los pares i < j (sin la diagonal ni los repetidos).

    Es kpca.ancho = mediana_d2 aplicado a Z, que ya llega estandarizada. Con la
    matriz entera (diagonal en cero y cada par dos veces) la mediana saldria
    otra: la prueba de la adenda lo fija con cuatro puntos.
    """
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2 or len(Z) < 2:
        raise ValueError("median_sq_distance necesita una matriz 2D con al menos 2 filas")
    return _mediana_pares(_sq_dist(Z, Z))


def n_components_for_variance(eigenvalues, variance: float) -> int:
    """kpca.componentes = pca.variance: el primer p cuya varianza acumulada llega a `variance`.

    Los autovalores se ordenan de mayor a menor y los negativos (numericos: el nucleo
    centrado es semidefinido positivo) cuentan como 0, como en PCAMonitor. p no pasa
    del numero de autovalores positivos: un componente con autovalor 0 no tiene
    direccion y su puntuacion dividiria por cero. Con variance < 1 ese tope no
    actua nunca (la fraccion se alcanza antes); solo protege variance = 1.
    """
    lam = np.clip(np.sort(np.asarray(eigenvalues, dtype=float))[::-1], 0.0, None)
    if not lam.sum() > 0:
        raise ValueError("El nucleo centrado no tiene varianza: revisa el ancho y los datos")
    acumulada = np.cumsum(lam) / lam.sum()
    return min(int(np.searchsorted(acumulada, variance) + 1), int((lam > 0).sum()))


class KPCAMonitor:
    """Monitor KPCA con nucleo RBF, SPE del espacio de caracteristicas y limite empirico.

    Parametros
    ----------
    width : 'mediana_d2' o float
        Ancho c del nucleo. 'mediana_d2' (el del protocolo): la mediana de las
        distancias al cuadrado entre los pares de muestras de ajuste ya
        estandarizadas, calculada en cada ajuste. Un numero positivo: c fijo
        (el brazo de sensibilidad, c = 520).
    width_scale : float
        Multiplica a la mediana cuando width = 'mediana_d2' (1 por defecto). Solo
        existe para la rejilla descriptiva de la pieza G (1/4, 1/2, 1, 2 y 4
        veces la mediana); el protocolo usa 1. Con un ancho numerico tiene que
        ser 1.
    variance : float
        Fraccion de varianza acumulada en el nucleo centrado que fija p (la de
        pca.variance).
    alpha : float
        Nivel de confianza de los limites (protocolo.alpha; en la regla T2 o SPE
        de la figura, el de Sidak que pase el llamante).
    limit_method : {'empirical'}
        El del protocolo (limites_protocolo.spe_method y t2_method).
    quantile_method : {'linear', 'conformal'}
        Estimador del cuantil (limites_protocolo.quantile_method).

    Atributos tras fit
    ------------------
    width_ : float
        El c usado.
    n_components_ : int
    eigenvalues_ : array
        Autovalores del nucleo centrado, de mayor a menor, con los negativos a 0.
        Los de la covarianza en el espacio de caracteristicas son estos entre
        n_fit_ - 1.
    spe_limit_, t2_limit_ : float
    limit_source_ : dict
        {"t2": ..., "spe": ...}, "holdout" o "in_sample", como en PCAMonitor.
    calibrated_on_holdout_ : bool
    n_fit_, n_cal_, n_features_in_ : int
    scaler_source_, scaler_n_samples_fit_
        Como en PCAMonitor.
    """

    def __init__(
        self,
        width="mediana_d2",
        width_scale: float = 1.0,
        variance: float = 0.85,
        alpha: float = 0.99,
        limit_method: str = "empirical",
        quantile_method: str = "linear",
    ) -> None:
        self.width = width
        self.width_scale = width_scale
        self.variance = variance
        self.alpha = alpha
        self.limit_method = limit_method
        self.quantile_method = quantile_method

        self.scaler_ = Scaler()
        self.scaler_source_: str | None = None
        self.scaler_n_samples_fit_: int | None = None
        self.width_: float | None = None
        self.n_components_: int | None = None
        self.eigenvalues_: np.ndarray | None = None
        self.spe_limit_: float | None = None
        self.t2_limit_: float | None = None
        self.limit_source_: dict | None = None
        self.calibrated_on_holdout_: bool | None = None
        self.n_fit_: int | None = None
        self.n_cal_: int | None = None
        self.n_features_in_: int | None = None
        self._Z_fit: np.ndarray | None = None
        self._col_mean: np.ndarray | None = None
        self._mean: float | None = None
        self._proj: np.ndarray | None = None
        self._lam_cov: np.ndarray | None = None

    # ------------------------------------------------------------ desde el yaml

    @classmethod
    def from_config(cls, cfg: dict, arm: str = "principal", *, alpha: float | None = None):
        """KPCAMonitor con la configuracion del bloque kpca del yaml (config.require en cada clave).

        arm = 'principal' (kpca.ancho) o 'sensibilidad' (kpca.ancho_sensibilidad,
        el brazo descriptivo con c = 520). alpha None usa protocolo.alpha. Si el
        bloque trae un valor que este codigo no implementa, se niega: un cambio del
        yaml no puede pasar sin cambiar tambien el codigo.
        """
        if arm not in ("principal", "sensibilidad"):
            raise ValueError(f"arm debe ser 'principal' o 'sensibilidad'; llego {arm!r}")
        esperado = {"nucleo": "rbf", "estadistico": "spe", "submuestreo": "ninguno",
                    "limite": "limites_protocolo"}
        for clave, valor in esperado.items():
            leido = cfgmod.require(cfg, f"kpca.{clave}")
            if leido != valor:
                raise ValueError(f"kpca.{clave} = {leido!r}: este codigo solo implementa {valor!r}")
        bloque = cfgmod.require(cfg, "kpca")
        conocidas = {"nucleo", "ancho", "ancho_sensibilidad", "estadistico", "componentes",
                     "submuestreo", "limite"}
        if set(bloque) != conocidas:
            raise ValueError(f"el bloque kpca trae claves {sorted(set(bloque) ^ conocidas)} que este "
                             "codigo no implementa o que faltan")
        if cfgmod.require(cfg, "kpca.componentes") != "pca.variance":
            raise ValueError("kpca.componentes: este codigo solo implementa 'pca.variance'")
        sens = cfgmod.require(cfg, "kpca.ancho_sensibilidad")
        if isinstance(sens, bool) or not isinstance(sens, (int, float)) or not sens > 0:
            raise ValueError(f"kpca.ancho_sensibilidad tiene que ser un numero positivo; llego {sens!r}")
        ancho = cfgmod.require(cfg, "kpca.ancho")
        if ancho not in WIDTH_RULES:
            raise ValueError(f"kpca.ancho = {ancho!r}: este codigo solo implementa {WIDTH_RULES}")
        width = ancho if arm == "principal" else float(sens)
        variance = float(cfgmod.require(cfg, cfgmod.require(cfg, "kpca.componentes")))
        limites = cfgmod.require(cfg, cfgmod.require(cfg, "kpca.limite"))
        for clave in ("spe_method", "t2_method"):
            if limites[clave] not in LIMIT_METHODS:
                raise ValueError(f"{clave} = {limites[clave]!r}: el KPCA solo tiene limite empirico")
        if limites["quantile_method"] not in lim.EMPIRICAL_METHODS:
            raise ValueError(f"quantile_method = {limites['quantile_method']!r} desconocido")
        return cls(width=width, variance=variance,
                   alpha=float(cfgmod.require(cfg, "protocolo.alpha")) if alpha is None else alpha,
                   limit_method=limites["spe_method"], quantile_method=limites["quantile_method"])

    # ------------------------------------------------------------ utilidades

    def _validate_params(self) -> None:
        if not 0.0 < float(self.alpha) < 1.0:
            raise ValueError(f"alpha es el nivel de confianza, entre 0 y 1; llego {self.alpha}")
        if not 0.0 < float(self.variance) <= 1.0:
            raise ValueError(f"variance debe estar en (0, 1]; llego {self.variance}")
        if isinstance(self.width, str):
            if self.width not in WIDTH_RULES:
                raise ValueError(f"width debe ser uno de {WIDTH_RULES} o un numero; llego {self.width!r}")
            if not float(self.width_scale) > 0.0:
                raise ValueError(f"width_scale debe ser positivo; llego {self.width_scale}")
        else:
            if isinstance(self.width, bool) or not np.isfinite(float(self.width)) or float(self.width) <= 0:
                raise ValueError(f"un ancho numerico tiene que ser positivo y finito; llego {self.width!r}")
            if float(self.width_scale) != 1.0:
                raise ValueError("width_scale solo se usa con width = 'mediana_d2'")
        if self.limit_method not in LIMIT_METHODS:
            raise ValueError(f"limit_method debe ser uno de {LIMIT_METHODS}; llego {self.limit_method!r}")
        if self.quantile_method not in lim.EMPIRICAL_METHODS:
            raise ValueError(f"quantile_method desconocido: {self.quantile_method}")

    @staticmethod
    def _matrix(X, que: str, n_cols: int | None = None) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"{que} debe ser una matriz 2D (muestras, variables); llego {X.ndim}D")
        if n_cols is not None and X.shape[1] != n_cols:
            raise ValueError(f"{que} tiene {X.shape[1]} variables y el modelo {n_cols}")
        if not np.isfinite(X).all():
            raise ValueError(f"{que} tiene valores no finitos")
        return X

    def _transform(self, X: np.ndarray, scaler=None) -> np.ndarray:
        esc = self.scaler_ if scaler is None else scaler
        Z = np.asarray(esc.transform(X), dtype=float)
        if Z.shape != X.shape:
            raise ValueError(f"El escalador devolvio {Z.shape} para una entrada {X.shape}")
        return Z

    # ------------------------------------------------------------------- fit

    def fit(self, X, X_cal=None, *, calibration: str | None = None, scaler=None) -> "KPCAMonitor":
        """Ajusta el modelo con X (solo operacion normal) y calibra los limites.

        X_cal son normales RESERVADAS para el limite (el brazo limpio del factor 1
        y la configuracion del protocolo). calibration funciona como en
        PCAMonitor.fit: None (reservado si llega X_cal; si no, error, porque el
        KPCA no tiene limite parametrico y calibrar en muestra se pide a
        proposito), 'holdout' (exige X_cal sin filas de X) o 'in_sample' (el
        brazo sucio del factor 1: el limite sale del estadistico de las mismas
        muestras del ajuste; si llega X_cal, sus filas tienen que salir de X).
        scaler es el gancho del factor 2, como en PCAMonitor (se guarda una
        copia); None ajusta el Scaler con X.
        """
        self._validate_params()
        if calibration not in (None,) + CALIBRATIONS:
            raise ValueError(f"calibration debe ser None, 'holdout' o 'in_sample'; llego {calibration!r}")
        X = self._matrix(X, "X")
        if len(X) < 3:
            raise ValueError(f"Hacen falta al menos 3 filas para ajustar; llegaron {len(X)}")
        if X_cal is not None:
            X_cal = self._matrix(X_cal, "X_cal", n_cols=X.shape[1])
            if len(X_cal) == 0:
                raise ValueError("X_cal no tiene filas")
        modo = calibration or ("holdout" if X_cal is not None else None)
        if modo is None:
            raise ValueError(
                "Sin X_cal no hay limite: el KPCA solo tiene limite empirico. Pasa X_cal con "
                "normales reservadas, o calibration='in_sample' si es a proposito (brazo sucio "
                "del factor 1)."
            )
        if modo == "holdout" and X_cal is None:
            raise ValueError("calibration='holdout' necesita X_cal con datos normales reservados")
        if X_cal is not None:
            compartidas = _rows_in(X_cal, X)
            if modo == "holdout" and compartidas.any():
                raise ValueError(
                    f"X_cal comparte {int(compartidas.sum())} de sus {len(X_cal)} filas con X: "
                    "no es un conjunto reservado."
                )
            if modo == "in_sample" and not compartidas.all():
                raise ValueError(
                    f"calibration='in_sample' con X_cal exige que sus filas salgan de X, y "
                    f"{int((~compartidas).sum())} de {len(X_cal)} no estan en X"
                )

        if scaler is None:
            self.scaler_ = Scaler().fit(X)
            self.scaler_source_ = "fit"
            self.scaler_n_samples_fit_ = self.scaler_.n_samples_fit_
        else:
            if not hasattr(scaler, "transform"):
                raise TypeError("scaler debe ser un escalador ya ajustado, con metodo transform")
            self.scaler_ = copy.deepcopy(scaler)
            self.scaler_source_ = "external"
            self.scaler_n_samples_fit_ = _scaler_rows(self.scaler_)
        Z = self._transform(X)
        n = len(Z)

        # Matriz de distancias una sola vez: de ella salen el ancho y el nucleo.
        K = _sq_dist(Z, Z)
        if isinstance(self.width, str):
            c = _mediana_pares(K) * float(self.width_scale)
        else:
            c = float(self.width)
        if not (np.isfinite(c) and c > 0):
            raise ValueError(f"El ancho sale {c}: las muestras de ajuste son todas iguales?")
        K /= -c
        np.exp(K, out=K)                                  # K = exp(-D / c), en el sitio

        col_mean = K.mean(axis=0)
        mean = float(col_mean.mean())
        K -= col_mean[None, :]
        K -= col_mean[:, None]
        K += mean                                         # nucleo centrado
        K = (K + K.T) / 2.0                               # simetria exacta para eigh
        lam, V = np.linalg.eigh(K)
        del K
        lam, V = lam[::-1], V[:, ::-1]
        p = n_components_for_variance(lam, self.variance)
        lam = np.clip(lam, 0.0, None)

        self.width_ = c
        self.eigenvalues_ = lam
        self.n_components_ = p
        self.n_fit_ = n
        self.n_features_in_ = X.shape[1]
        self._Z_fit = Z
        self._col_mean = col_mean
        self._mean = mean
        self._proj = V[:, :p] / np.sqrt(lam[:p])          # t = k~(x, .) @ proj
        self._lam_cov = lam[:p] / (n - 1)                 # varianza de cada t en el ajuste

        Xc = X if X_cal is None else X_cal
        t2_c, spe_c = self.score(Xc)
        origen = "holdout" if modo == "holdout" else "in_sample"
        self.t2_limit_ = lim.limit_empirical(t2_c, self.alpha, method=self.quantile_method)
        self.spe_limit_ = lim.limit_empirical(spe_c, self.alpha, method=self.quantile_method)
        self.limit_source_ = {"t2": origen, "spe": origen}
        self.calibrated_on_holdout_ = origen == "holdout"
        self.n_cal_ = len(Xc)
        return self

    # ----------------------------------------------------------- estadisticos

    def score(self, X, *, scaler=None, block_rows: int = BLOCK_ROWS):
        """(T2, SPE) del espacio de caracteristicas, una fila por fila de X.

        scaler sustituye al del ajuste solo en esta llamada (brazo S2 del factor 2,
        como en PCAMonitor.score); el modelo no cambia.
        """
        if self._proj is None:
            raise RuntimeError("Llama a fit() antes de score().")
        X = self._matrix(X, "X", n_cols=self.n_features_in_)
        if scaler is not None and not hasattr(scaler, "transform"):
            raise TypeError("scaler debe ser un escalador ya ajustado, con metodo transform")
        Z = self._transform(X, scaler)
        t2 = np.empty(len(Z))
        spe = np.empty(len(Z))
        paso = max(1, int(block_rows))
        for a in range(0, len(Z), paso):
            kt = np.exp(-_sq_dist(Z[a:a + paso], self._Z_fit) / self.width_)
            fila = kt.mean(axis=1)
            t = (kt - fila[:, None] - self._col_mean[None, :] + self._mean) @ self._proj
            spe[a:a + paso] = 1.0 - 2.0 * fila + self._mean - (t ** 2).sum(axis=1)
            t2[a:a + paso] = (t ** 2 / self._lam_cov).sum(axis=1)
        return t2, spe

    def combined_index(self, t2, spe) -> np.ndarray:
        """max(T2 / limite_T2, SPE / limite_SPE), como PCAMonitor.combined_index (solo figura)."""
        if self.spe_limit_ is None:
            raise RuntimeError("Llama a fit() antes de combined_index().")
        t2 = np.asarray(t2, dtype=float)
        spe = np.asarray(spe, dtype=float)
        if t2.shape != spe.shape:
            raise ValueError(f"T2 {t2.shape} y SPE {spe.shape} tienen formas distintas")
        return np.maximum(t2 / self.t2_limit_, spe / self.spe_limit_)
