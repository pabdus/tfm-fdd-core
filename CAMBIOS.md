# Registro de cambios

Cada versión dice qué cambió y **qué resultados quedan afectados**. Es la norma del paquete común: un cambio se anuncia y se dice qué hay que recalcular. Una cifra calculada con una versión anterior no se cita junto a las de esta sin recalcularla, o sin decir con qué versión salió.

## Sin publicar

### Coste del diagnóstico medido en la máquina de referencia (16 y 17 de diciembre de 2026)

Resultados de C2, sin cambios de código ni de reglas. Se confirman antes de abrir ninguna salida confirmatoria del diagnóstico.

- `results/summary/C2_con_lstm/C2_coste_diagnostico.csv`: los cuatro candidatos medidos en la misma sesión (17/12; la LSTM con `oe3_lstm_coste.py` del repositorio tfm-oe3, commit b3a4b56, añadida con `--anadir`). **Es el coste que usa el compromiso del diagnóstico** (K2 con `--coste`), decidido el 17/12 antes de ver ningún resultado. Inferencia por muestra (mediana, lote 1): RF 13,42 ms, kNN 1,52 ms, SVM 2,93 ms, LSTM 1,33 ms.
- `results/summary/C2_coste_diagnostico.csv`: la primera medición de RF, kNN y SVM (16/12). No entra en el compromiso; se conserva como registro.
- Variabilidad que se declara: entre las dos sesiones, RF y kNN repiten (13,49 frente a 13,42 ms; 1,47 frente a 1,52 ms), pero la SVM pasa de 1,33 a 2,93 ms con un rango interno estrecho en cada sesión (1,27–1,40 y 2,89–3,17 ms). Es compatible con que el proceso de la SVM corriera en otro tipo de núcleo (el i7-13620H tiene núcleos de rendimiento y de eficiencia); no se puede comprobar con lo registrado. La regla del coste (empate si el mayor no pasa de 10 veces el menor) deja pares cerca del umbral: RF frente a LSTM, 10,08 en la medición que cuenta (RF frente a SVM era 10,14 en la primera). No se vuelve a medir: se usa la medición fijada y la variabilidad se informa en la memoria.

**Qué resultados quedan afectados:** ninguno de los ya calculados.

### C2: coste de RF, kNN y SVM en la máquina de referencia; K2 lee los nombres de partición del bloque de Jonathan (16 de diciembre de 2026)

Código nuevo y una corrección de lectura; no cambia ninguna regla. Ninguna salida confirmatoria del diagnóstico existe todavía.

- `experiments/C2_coste_diagnostico.py`: el coste registrado del diagnóstico (fila 1, G; `coste.*`), como C1: cada clasificador en un proceso nuevo, lote 1, `coste.hilos_blas`, ajuste con el tamaño del confirmatorio sobre simulaciones de desarrollo (las 1 a 9 de los train, las 5 de entrenamiento de `split_runs`, sin el prefallo, submuestreo 10; 5.050 filas; semilla 43) e inferencia con la simulación 1 de test_fault00. `--anadir` suma la fila de la LSTM medida en la misma máquina. Escribe `log10_inferencia_s`, que lee K2 con `--coste`. No es la medición de Jonathan del 15/12 (`oe2_medir_coste_robustez.py`), que predice por lotes para planificar el tiempo de la robustez.
- `experiments/K2_analisis_diagnostico.py`: acepta `a_por_muestra` y `b_por_simulacion` en la columna `particion`, los nombres que usa el bloque de Jonathan (comprobado con su CSV de ejemplo del formato común, commit 195aad3). Con v0.6.1, K2 se habría negado a leer sus ficheros.
- Pruebas: `tests/test_c2_coste_diagnostico.py` (4) y una comprobación más en `tests/test_k2_analisis_diagnostico.py`.

**Qué resultados quedan afectados:** ninguno.

### K1: H1_modelos.csv se comprueba con su procedencia, no con git (16 de diciembre de 2026)

Corrección de código; no cambia ninguna regla ni ningún resultado (K1 no había exportado nada).

- `experiments/K1_alarmas_kpca_diagnostico.py`: con v0.6.1 se negaba a correr porque pedía a git `results/raw/H1/H1_modelos.csv`, que está en `results/raw/` (ignorada por git, como todo lo pesado). Ahora ese fichero no entra en la comprobación de git; lo garantiza su `.provenance.json` (`comprobar_modelos_h1`: la SHA-256 del texto es la de su procedencia y la procedencia no es de un ensayo), como hace H2 con las salidas de H1. Los errores de las comprobaciones de H1 salen como mensaje y código 2, sin traceback.
- Pruebas: 2 nuevas en `tests/test_adenda_diagnostico_16dic.py` (14 en total).

**Qué resultados quedan afectados:** ninguno.

### Análisis confirmatorio del diagnóstico, congelado antes de las salidas (16 de diciembre de 2026)

Código nuevo; no cambia ninguna regla ni ningún valor del yaml. Se confirma y se etiqueta antes de abrir ninguna salida confirmatoria del diagnóstico.

- `experiments/K2_analisis_diagnostico.py`: valida las salidas en el formato común contra lo registrado (las 441 celdas, eta con un decimal, las 94 matrices por réplica y método, n = 9.600 por clase en la prueba y el n de la estimación por simulación, la predicción por muestra frente a su matriz y el cruce con las alarmas de K1) y se niega a analizar si algo no cuadra (`--solo-validar` para comprobar los ficheros antes de enviarlos). Después: optimismo por réplica y contrastes del OE2 con `stats.compare_arms` y `effect_test` (familia principal de 6 filas y familia de la LSTM de 2, Holm en cada una); descriptivos de los parciales y del análisis secundario; compromiso del diagnóstico con `H2.criterio_compromiso` (necesita `--coste`); F1, sensibilidad y precisión por clase; brazo de dos etapas con las dos alarmas; J_RIL con I_yy, D_p y ΔI y las curvas con su intervalo t (eq3 y 1 − macro-F1); matrices sumadas. La variante de la FAR del sistema con 960 muestras no es calculable con la predicción por muestra registrada (161 a 960): se declara.
- Pruebas: `tests/test_k2_analisis_diagnostico.py` (15, con matrices sintéticas del tamaño registrado).

**Qué resultados quedan afectados:** ninguno.

### Adenda del diagnóstico confirmatorio (16 de diciembre de 2026)

Registro y yaml antes de la primera ejecución confirmatoria de diagnóstico; dos filas del 2026-12-16 en `docs/decisiones.md`. Código nuevo para el brazo de dos etapas; no cambia ningún cálculo de detección.

- `configs/baseline.yaml` (y su copia en `tfmfdd/configs/`): con valor `diagnostico.etiqueta_prefallo` (descartar), `contrastes.delta.macro_f1` (0,02) y `compromiso.diagnostico.candidatos` (rf, knn, svm y lstm); claves nuevas en `diagnostico` (`unidad_analisis`, `particion_rieth`, `contrastes_oe2`, `clasificadores`, `formato_salida` y `dos_etapas`); en `robustez`, las ocho claves del diagnóstico (91 niveles de 1,0 a 10,0, ruido gaussiano con números comunes agrupado por simulación, `eq3`, confianza 0,99). Las tres de la robustez de detección siguen en null: quedan 8 pendientes (19 antes). `particion`, `coste` y el resto de lo que firma `H1.huella_reglas` no cambian.
- `configs/referencias/Grupos_prueba_diagnostico_8x12_12dic.csv`: los 100 ids de prueba en 8 grupos de 12 con la regla de H1 (`H1.grupos_prueba`); fuera, 408, 436, 465 y 477.
- `experiments/K1_alarmas_kpca_diagnostico.py`: reajusta el KPCA (brazo limpio) de las réplicas 1 a 8 de la detección, comprueba su límite contra `results/raw/H1/H1_modelos.csv` y exporta `alarma` y `alarma_racha3` por muestra (161 a 960) en la prueba independiente. Corre solo con el repositorio limpio y etiquetado; si un límite no coincide, no exporta.
- Pruebas: `tests/test_adenda_diagnostico_16dic.py` (12, una de punta a punta con datos sintéticos). Se actualizan las que contaban 19 claves pendientes (ahora 8) y las que esperaban en null las tres del diagnóstico: `test_decisiones_26_29oct.py`, `test_v03_experimentos.py`, `test_adenda_kpca_hipotesis_19nov.py`, `test_adenda_retardo_coste_02dic.py`, `test_adenda_umbral_fdr_02dic.py` y `test_h1_h2_confirmatorio_02dic.py`.

**Qué resultados quedan afectados:** ninguno de los ya calculados. La huella de reglas de H1 no cambia, así que H2 sigue aceptando el H1 de v0.5.1.

### Tablas de la E3 con los resultados de la detección confirmatoria (6 de diciembre de 2026)

Código nuevo; no cambia ningún cálculo ni ninguna regla.

- `experiments/T1_tablas_e3.py`: lee las tablas de H2 en `results/summary` y escribe las de la memoria en `results/summary/tablas_e3/` (un `TE3_*.csv` por tabla, con su `.provenance.json`, y `tablas_e3.html` para copiarlas a Word). No calcula nada: solo cambia el formato (coma decimal, intervalos entre corchetes y nombres legibles), para que ninguna cifra de la memoria se escriba a mano. Se niega sin escribir nada si un CSV de H2 no es el que describe su procedencia, si viene de un ensayo o si no todos salen del mismo CSV de H1. Tablas: la familia de la hipótesis, el veredicto con cada margen del suelo (y sin las simulaciones de Lyu), los controles, la prueba de signo, la hipótesis secundaria, la ventaja publicada, la FDR por fallo, el compromiso (métricas, pasos y sensibilidad al umbral mínimo de FDR) y el factor 1 (los cinco contrastes principales y los tres brazos del autoencoder), y el mismo Conv-AE con sus cuatro umbrales en los 20 fallos (`TE3_umbrales_ae`, de `H2_descriptiva.csv`), con el PCA limpio como referencia: con el umbral de Lyu et al. (2026) su FAR sube al 16 % y su FDR en 3, 9 y 15 a cerca del 19 %, que con el limpio vuelve a la FAR.
- Pruebas: `tests/test_t1_tablas_e3.py` (5).

**Qué resultados quedan afectados:** ninguno.

### El Conv-AE de Lyu et al. (2026) como autoencoder del OE3, y las simulaciones de Lyu (6 de diciembre de 2026)

Código y yaml; la fila del registro del 2026-12-06 decide `autoencoder.arquitectura` antes de la etiqueta. El código es el mismo en las dos ramas: solo cambia ese valor.

- `configs/baseline.yaml` (y su copia en `tfmfdd/configs/`): bloque nuevo `autoencoder` (`arquitectura: conv_lyu | denso_c00`, los hiperparámetros de los dos y `simulaciones_lyu`) y `ablaciones.brazos_factor1_ae` (en_muestra en familia propia, reservada_14 exploratorio, lyu_p98_65 descriptivo). Entran en la huella de las reglas de H1.
- `experiments/P1_piloto_varianza.py`: el Conv-AE del cuaderno 26 de Lyu (commit 3294bc4, `use_transformer=False`), con el código de Cesar (`convae_protocolo.py`, 04/12) sin cambios de cálculo: ventana causal de 40 muestras dentro de cada simulación, NaN en las 39 primeras, error cuadrático medio de la ventana (Ecuación 6), parada temprana con las 4 normales de parada y umbral en las 20 de calibración. `hp_autoencoder(cfg)` lee el yaml; `ajustar_autoencoder` elige la arquitectura; `estadistico_ae` puntúa una simulación; `brazos_factor1_ae` da los límites de los brazos sobre el mismo modelo. El denso del C00 sigue igual (`HP_AE`).
- `experiments/H1_deteccion_confirmatoria.py`: el autoencoder del yaml, con sus cuatro brazos evaluados en los 20 fallos (límites en `H1_modelos.csv`). Se niega si el P1 del autoencoder o el C1 no se hicieron con el autoencoder del yaml, y exige confirmada en git la tabla de Lyu, cuya SHA-256 guarda.
- `experiments/H2_veredicto_deteccion.py`: el factor 1 del autoencoder (familia `principal_autoencoder`, m = 1; reservada_14 exploratorio; lyu_p98_65 descriptivo; "no contrastable" si no se ejecutó en ninguna réplica) y `H2_sensibilidad_lyu.csv`: la hipótesis y el factor 1 sin las simulaciones con que Lyu eligió los hiperparámetros, ni las de una normal de prueba suya (descriptivo). Se niega si la tabla de Lyu cambió desde H1.
- `experiments/C1_coste_detectores.py` y `experiments/D1_racha_azar_normales.py`: el autoencoder del yaml; en el C1, la inferencia en línea del Conv-AE es una ventana de 40 muestras por muestra nueva, y la fila lleva `ae_arquitectura`.
- `experiments/I1_simulaciones_lyu.py` y `configs/referencias/lyu_simulaciones_3294bc4.csv`: las simulaciones de Rieth que usa Lyu, reconstruidas desde la semilla de sus cuadernos 01, 15 y 16 sin leer datos (7755 filas; cuadra con la reconstrucción de Cesar: 190 gemelas en su prueba binaria). Supone que `simulationRun.unique()` sale en orden 1..500 en los RData de Rieth, lo que no se puede comprobar sin los datos. Con n = 100, 60 de los 100 ids de prueba del OE1 aparecen en algún fichero de su ajuste, pero solo 92 de los 2100 pares (fichero, simulación), 7 normales de prueba y ningún fichero de los fallos 3, 9 y 15: por eso no se excluyen y se declaran, con la sensibilidad de H2.
- Diferencias con el entrenamiento de Lyu que hay que declarar (la red y el bucle son los suyos): se entrena con 10 simulaciones normales (4610 ventanas) y no con 100, la parada temprana usa 4 y no 50, y el escalador se ajusta con las 14 de ajuste. Los valores de la tasa de aprendizaje y del percentil del umbral son los exactos de su `conv_autoencoder_best.json` (0,00853432554832179 y 98,65427130589171). P1 y H1 avisan si la mejor época es la última permitida.
- Pruebas: `tests/test_convae_lyu_06dic.py` (8) y 3 nuevas en `tests/test_h1_h2_confirmatorio_02dic.py` (36 en total). Revisado por un agente independiente: sin bloqueantes (la red es idéntica a la del cuaderno 26 y el denso da los mismos números que antes); sus hallazgos, atendidos.

**Qué resultados quedan afectados:** con `conv_lyu`, hay que repetir el P1 del autoencoder (la n puede cambiar), el D1 y el C1 antes de la etiqueta v0.5.1. Ningún resultado confirmatorio.

### H1 y H2 antes de la ejecución confirmatoria: FDR a FAR igualada, tolerancia a fallos y congelación del análisis (3 de diciembre de 2026)

Código; no cambia ninguna regla de decisión del prerregistro. Lo que añade es descriptivo o es una negativa más a correr; la prueba de signo y la definición de la FDR a FAR igualada se declaran en la fila del registro del viernes, antes de la etiqueta.

- `experiments/H1_deteccion_confirmatoria.py`:
  - Calcula la FDR a FAR igualada, que la fila del 2026-10-15 y `hipotesis.metrica_ventaja` declaran como descriptiva y que H1 no guardaba: por réplica, detector y brazo, el umbral es el cuantil `protocolo.alpha` (0,99; FAR nominal 1 - alpha), con `limites_protocolo.quantile_method`, del estadístico en la ventana de las simulaciones de test_fault00 del grupo; `fdr_far_igualada` es la fracción de la ventana del fichero con fallo por encima (columnas `fdr_far_igualada` y `umbral_far_igualada`). En la regla T2 o SPE depende del brazo, porque el índice combinado usa los límites de cada brazo.
  - Si en una simulación no se puede medir el tramo copiado (faltan muestras tras el inicio), ya no aborta: `copied_after_onset` sale NaN y `copiado_error` dice por qué. Si la simulación no es gemela de su normal, sigue deteniéndose: de esa pareja salen `far_gemela`, el exceso y la PR-AUC.
  - Si el KPCA, su brazo de sensibilidad o el autoencoder fallan al ajustarse en una réplica, el candidato sale de esa réplica y se reporta como desviación (`compromiso.deteccion`), en `H1_modelos.csv` (columna `fallo`), en la procedencia y en pantalla. Un error de configuración no cuenta como fallo: detiene la ejecución. PCA y DPCA siguen siendo obligatorios.
  - Rama del "no" del KPCA, por el yaml: si una adenda lo saca de `hipotesis.metodos`, H1 lo sigue ajustando como candidato del compromiso (papel `candidato`), solo con su brazo limpio y sin los brazos del factor 1, y no exige el CSV del P1 del KPCA.
  - Congelación del análisis: H1 guarda la SHA-256 de H2 al empezar (`codigo_h2_sha256`, fuera de la firma de reanudar, y se niega a reanudar si H2 cambió) y la de C1 (`c1_sha256`). Lo que tiene que estar confirmado en git antes de correr incluye H2 y `results/summary/C1_coste_detectores.csv` con su procedencia.
- `experiments/H2_veredicto_deteccion.py`:
  - Se niega (fuera de ensayo) si el código no es el mismo con que corrió H1 (`codigo_sha256`), si H2 no es el que había cuando empezó H1 (`codigo_h2_sha256`), o si el coste no es `results/summary/C1_coste_detectores.csv` con la SHA-256 que guardó H1.
  - El factor 1 incluye el KPCA solo si está en `hipotesis.metodos` (cinco contrastes, o cuatro). Si el KPCA falló en todas las réplicas, su contraste sale "no contrastable" y cuenta en Holm con p = 1, en lugar de impedir todo el análisis.
  - Lleva a su procedencia y a pantalla las desviaciones de H1 y las simulaciones sin tramo copiado medible; `H2_tramo_copiado.csv` cuenta estas aparte (`n_no_medible`).
  - Nuevas salidas descriptivas: `H2_hipotesis_signo.csv` (prueba de signo sobre las ventajas de réplica menos delta, sensibilidad a la simetría del Wilcoxon, con Holm para la relevancia; sin el suelo ni los controles, no es un veredicto) y `H2_dispersion_replicas.csv` (media, desviación, mínimo y máximo de las medias de réplica y varianza entre réplicas por ANOVA de un factor aleatorio, para cada ventaja de la familia y los controles y el exceso de cada método en cada fallo).
  - La FDR a FAR igualada entra en `H2_replicas.csv`, `H2_descriptiva.csv` y las tablas del compromiso; el T2 y la regla T2 o SPE de PCA y DPCA salen en el compromiso como filas descriptivas ("solo en la figura", como dice el yaml), fuera del criterio.
  - Una réplica en la que un método no se ejecutó da NaN en su ventaja (unidad no válida) en lugar de abortar.
- `tfmfdd/stats.py`: solo textos de mensajes y de un docstring (la unidad "réplica" desde la fila del 2026-11-03); no cambia ningún cálculo.
- Pruebas: `tests/test_h1_h2_confirmatorio_02dic.py`, nueve pruebas nuevas, 33 en total (FDR a FAR igualada recalculada a mano, tramo copiado tolerante, candidato que falla, método ausente en una réplica, rama sin KPCA, componente de varianza, prueba de signo y dispersión, código congelado y C1 obligatorio, huellas de código y rutas). Revisado por un agente independiente: sin bloqueantes; sus cuatro hallazgos importantes y los menores, atendidos en dos vueltas.

**Qué resultados quedan afectados:** ninguno (todavía no hay resultados confirmatorios). La huella del código cambia: una ejecución parcial de H1 con el código anterior no se reanuda.

### Ejecución confirmatoria de detección (H1) y su análisis (H2) (2 de diciembre de 2026)

Código de lo ya prerregistrado; no cambia el prerregistro. Revisado por un agente independiente en dos vueltas (catorce hallazgos de la primera, cuatro de la segunda, atendidos).

- `experiments/H1_deteccion_confirmatoria.py`, nuevo: las doce réplicas de `particion.rieth.reparto`, cada una con sus normales (ids de `configs/referencias/rieth_ids_prerregistro.csv`, que recalcula con I0) y su grupo de prueba (`ablaciones.unidad_replica.grupos_prueba`). Ajusta PCA y DPCA (los de la hipótesis y los del análisis secundario), el KPCA y su brazo de sensibilidad, el autoencoder del P1 y los brazos del factor 1, y evalúa los 21 ficheros de prueba con `metrics.evaluate_run`, más `far_gemela`, `exceso_far_gemela`, `copied_after_onset` y la PR-AUC por simulación con gemela. La n sale de `datos.regla_n` con los dos CSV del P1 y `--n` tiene que coincidir. Se niega sin el yaml del repositorio, sin el `tfmfdd` del repositorio, sin todo confirmado en git (`provenance.committed_status`) con HEAD etiquetado, con Parquet o manifiesto distintos de los del P1, o si ya hay una ejecución. Guarda cada réplica y puede reanudar. Modo `--ensayo` solo para datos sintéticos.
- `experiments/H2_veredicto_deteccion.py`, nuevo: el veredicto de la hipótesis (`hypothesis_verdict` con `methods=declared_methods(cfg)`, unidad la réplica, suelo sobre las medias de réplica de fdr y far_gemela) con los márgenes de sensibilidad, la condición publicada como información, el análisis secundario, el factor 1 (`compare_arms`, cinco contrastes con Holm; lo demás, exploratorio), el criterio de compromiso de detección (la regla "frente a cualquiera con Holm" que hasta ahora aplicaba `tests/test_decisiones_26_29oct.py`; una prueba comprueba que dan lo mismo) y la sensibilidad a `protocolo.min_fdr_sensibilidad`. Se niega si las reglas del yaml (no el yaml entero) no son las mismas con que corrió H1.
- Pruebas: `tests/test_h1_h2_confirmatorio_02dic.py`, nuevo (24 pruebas), con Parquet sintéticos; H1 y H2 de punta a punta en modo ensayo y contra los oráculos de `tests/test_decisiones_26_29oct.py`.

**Qué resultados quedan afectados:** ninguno (todavía no hay resultados confirmatorios).

### Rejilla del ancho del KPCA (G1) y coste de los detectores (C1) (2 de diciembre de 2026)

Código de dos experimentos ya decididos; no cambia el prerregistro.

- `experiments/G1_rejilla_ancho_kpca.py`, nuevo: la rejilla descriptiva del ancho (pieza G, fila del 2026-11-19, `sensibilidad_ancho_kpca`), solo con normales ya usadas (el reparto del P1 y las normales de desarrollo de `test_fault00`, sin FDR). Por ancho: el ancho y su múltiplo de la mediana, los componentes, el régimen del núcleo (el valor en el par mediano, el del vecino más próximo y la diagonal del núcleo centrado en ajuste y en evaluación; Bernal-de-Lázaro et al., 2022), la FAR con el límite reservado y con el límite en muestra, y el tiempo de ajuste y de inferencia. No puede cambiar `kpca.ancho`.
- `experiments/C1_coste_detectores.py`, nuevo: el coste de los cuatro candidatos de `compromiso.deteccion` con el bloque `coste` (segunda fila del 2026-12-02), cada uno en un proceso nuevo, con `cost.measure_cost` y la memoria de la inferencia en un proceso aparte. El DPCA en línea recibe cada muestra con sus retardos (la ventana de las últimas `lags + 1`), y su SPE es el mismo que en la trayectoria entera (una prueba lo fija). Datos de desarrollo; ninguna simulación confirmatoria.
- Pruebas: `tests/test_g1_c1_02dic.py`, nuevo (7 pruebas), con Parquet sintéticos; G1 de punta a punta en un subproceso, como el P1 del KPCA.

**Qué resultados quedan afectados:** ninguno.

### Adenda: el δ del retardo, la confirmación del umbral y de la convención, y el coste (2 de diciembre de 2026)

Las piezas A, B y C de la hoja `Revisiones_E2/Decision_Retardo_Coste_02dic/` (segunda fila del 2026-12-02 en `docs/decisiones.md`). Es lo que faltaba antes de la primera ejecución confirmatoria de detección; va en la etiqueta v0.5.

- `configs/baseline.yaml` y su copia: `contrastes.delta.retardo_muestras = 3` (9 minutos; ancla, la ventana de la regla de detección) y las diez claves de `coste` (máquina de referencia en CPU, un hilo de BLAS y uno de torch, lote de 1, 1 y 3 ajustes, 10 y 5 inferencias, el pico del ajuste y el de la inferencia), con el procedimiento en el comentario: datos de desarrollo y ninguna simulación confirmatoria. Los comentarios de `protocolo.min_fdr` y `protocolo.retardo_convencion` dicen que quedan confirmados. Quedan 19 claves en null.
- `docs/decisiones.md`: la fila, con la declaración de lo visto antes de decidir el δ, y el recuento.
- Pruebas: `tests/test_adenda_retardo_coste_02dic.py`, nuevo (3 pruebas). Se actualizan los recuentos de claves en null (30 a 19) de `tests/test_adenda_kpca_hipotesis_19nov.py`, `tests/test_adenda_umbral_fdr_02dic.py`, `tests/test_decisiones_26_29oct.py` y `tests/test_v03_experimentos.py`, y las dos pruebas que usaban `contrastes.delta.retardo_muestras` como ejemplo de clave en null pasan a `contrastes.delta.macro_f1`.

**Qué resultados quedan afectados:** ninguno. Todavía no se ha medido el coste ni se ha ejecutado el criterio de compromiso.

### Adenda: el umbral de la racha al azar del retardo (2 de diciembre de 2026)

Respuesta a la corrección del director de la E2 (4.3.3: justificar `protocolo.min_fdr` con literatura o con un análisis de sensibilidad). Fila del 2026-12-02 en `docs/decisiones.md`; cálculo de partida en `Revisiones_E2/Umbral_FDR_02dic/`. Va en la etiqueta v0.5 con la adenda del KPCA, antes de cualquier ejecución confirmatoria de detección.

- `configs/baseline.yaml` y su copia: claves nuevas con valor `protocolo.min_fdr_sensibilidad` (`[0.05, 0.15]`: la mediana del retardo y el orden de `compromiso.deteccion` también con esos umbrales, en una tabla aparte y descriptiva), `deteccion.persistencia_retardo` (`fdr_h1`, `fdr_h2` y `persistence_gap` junto al retardo, informativas) y `deteccion.racha_azar_normales` (la calibración empírica: tasas 0,01, 0,05, 0,10 y 0,15; métodos PCA, DPCA, KPCA y el autoencoder). `protocolo.min_fdr` sigue en 0,10; siguen 30 claves en null.
- `docs/decisiones.md`: la fila y el recuento.
- `experiments/D1_racha_azar_normales.py`, nuevo: ajusta como el P1 (reutiliza su reparto, su carga y sus ajustes), puntúa las normales de desarrollo de `test_fault00` en la ventana de la FAR, fija el umbral en el cuantil 1 - tasa y cuenta la fracción de simulaciones con una racha de `protocolo.k_alarmas`; al lado, la correlación de la indicadora entre muestras seguidas y las probabilidades exactas del modelo independiente y del de Markov. En un segundo CSV (`D1_racha_azar_normales_limite.csv`), con el límite del protocolo de cada método: la FAR realizada por simulación normal, su máximo y la fracción de simulaciones que llega a `min_fdr` y a los de `min_fdr_sensibilidad` (un detector que no ve el fallo). Solo lee normales ya usadas (comprobado con `data.seen_runs`, como el P1) y escribe `results/summary/D1_racha_azar_normales.csv` con su procedencia. El autoencoder necesita PyTorch; `--metodos` permite dejarlo fuera.
- Pruebas: `tests/test_adenda_umbral_fdr_02dic.py`, nuevo (17 pruebas): las claves y la fila; que la sensibilidad se recalcula con `detected` y `fdr` de `metrics.evaluate_run` sin otra ejecución; la probabilidad exacta frente a `racha_azar.csv` y frente a una simulación de Markov; la tabla con alarmas independientes y agrupadas; la tabla del límite del protocolo; un NaN corta la racha; D1 de punta a punta con Parquet sintéticos.

**Qué resultados quedan afectados:** ninguno. No cambia `metrics`, `stats` ni ningún valor anterior del yaml; el retardo de los resultados de desarrollo no se recalcula.

### Adenda: el KPCA en la hipótesis y en las ablaciones (19 de noviembre de 2026)

Las piezas A a G de la hoja `Revisiones_E2/Decision_KPCA_Hipotesis_17nov/` (fila del 2026-11-19 en `docs/decisiones.md`). Va con el código del KPCA en la etiqueta v0.5, antes del P1 ampliado y de cualquier ejecución confirmatoria.

- `configs/baseline.yaml` y su copia: claves nuevas con valor `hipotesis.metodos` (`[ae, kpca]`: doce comparaciones), `ablaciones.brazos_factor1_kpca` (el KPCA en el factor 1, con su SPE y el brazo secundario `reservada_14`) y `sensibilidad_ancho_kpca` (la rejilla descriptiva del ancho, solo con normales y sin FDR). Cambian los comentarios de `contrastes.lateralidad`, `hipotesis.unidad_replica`, `hipotesis.baselines_secundarios`, `hipotesis.fallos_control` (16 entradas), `datos.regla_n.sigma_ref` (doce celdas), `kpca`, `ablaciones`, `ablaciones.familia_holm` (cinco contrastes), `ablaciones.brazos_factor1` y `compromiso.deteccion.candidatos`. Ninguna clave anterior cambia de valor; siguen 30 en null.
- `docs/decisiones.md`: la fila y el recuento.
- `docs/reglas_de_medida.md`: el párrafo de la hipótesis (doce comparaciones, los mismos controles por par, cuatro métodos por réplica).
- `tfmfdd/stats.py`: `hypothesis_verdict(..., methods=None)`. Sin `methods`, igual que antes (la familia de seis). Con `methods=("ae", "kpca")`, la familia declarada es cada método frente a cada baseline en 3, 9 y 15 (doce), Holm sobre las doce, y cada par (método, baseline) tiene que traer los mismos fallos de control; si no, el veredicto no puede ser "apoya".
- `tfmfdd/stats.py`: `declared_methods(cfg)`, nuevo, lee `hipotesis.metodos` con `config.require`. Es lo que el cálculo confirmatorio pasa como `methods`: sin `methods`, una familia de seis de un solo método todavía puede salir "apoya" (la de la v0.4). Con `methods`, además de los controles que faltan, se rechazan los controles de pares que no están en la familia y los repetidos.
- `KPCAMonitor.from_config` se niega también si el bloque `kpca` trae claves de más o de menos, si `kpca.componentes` no es `pca.variance`, si `kpca.ancho_sensibilidad` no es un número positivo o si `quantile_method` es desconocido (revisión independiente del 19/11).
- `experiments/P1_piloto_varianza.py`: `--metodo kpca` calcula las seis celdas del KPCA con los mismos datos, reparto y baselines, sin torch, en `P1_piloto_varianza_kpca.csv` y su `_runs`. Antes de escribir comprueba que PCA y DPCA salen idénticos, simulación a simulación (fdr, far y far de la gemela), al CSV por simulación del autoencoder de la misma carpeta; si no está, no empieza (código 2), y si no coinciden, no escribe nada (código 3). El modo por defecto (`--metodo ae`) no cambia: con los mismos datos sintéticos da los dos CSV idénticos, byte a byte, a los del P1 de la v0.4.
- Pruebas: `tests/test_adenda_kpca_hipotesis_19nov.py`, nuevo (15 pruebas: las claves, la fila, la potencia de Holm con R = 12, `declared_methods` y el veredicto de doce); `tests/test_p1_piloto_varianza.py`, cinco pruebas más del modo kpca (una de ellas en un subproceso, para no dejar memoria retenida en el proceso de pytest, que las pruebas de `cost.measure` miden entera).

**Qué resultados quedan afectados:** el piloto P1. Su CSV del 9/11 (seis celdas del autoencoder) no cambia y no se recalcula; la n se fija con las doce celdas cuando corra el modo kpca. Ningún resultado de desarrollo ni la verificación frente a Yin et al. (2012).

### Código del KPCA (19 de noviembre de 2026)

`tfmfdd/kpca.py`, nuevo: `KPCAMonitor`, el monitor KPCA con la configuración del bloque `kpca` (adenda del 4 de noviembre de 2026), y `median_sq_distance`. Núcleo RBF, ancho por la mediana de las distancias al cuadrado entre los pares de muestras de ajuste estandarizadas (o un número, para el brazo de c = 520), componentes por la varianza acumulada del núcleo centrado, el SPE del espacio de características calculado entero y el límite empírico, con normales reservadas o en muestra (los dos brazos del factor 1). `KPCAMonitor.from_config` lee el bloque con `config.require` y se niega si trae un valor que el código no implementa. El parámetro `width_scale` solo sirve para la rejilla descriptiva del ancho. No cambia ningún otro módulo ni el yaml.

- Pruebas: `tests/test_kpca.py`, nuevo (17 pruebas): el ancho, la regla de los componentes y el SPE coinciden con las reglas de referencia de `tests/test_adenda_kpca_04nov.py`; los límites y los dos modos de calibración; el SPE acotado lejos de las normales; los bloques al puntuar y el determinismo; el T² de Choi et al. (2005); el acercamiento al PCA lineal con un ancho muy grande; el escalador externo; la lectura del bloque.
- Coste medido (contenedor de 2 núcleos, datos sintéticos de 52 variables): con 7.000 muestras de ajuste y 10.000 de calibración, entre 50,5 y 60,4 s según la carga del contenedor y un pico de 2,15 GB (2,23 GB con la primera versión del cálculo del ancho); puntuar una simulación de prueba (960 muestras), de 0,16 a 0,24 s.

**Qué resultados quedan afectados:** ninguno. El KPCA no se había ejecutado nunca con el paquete; los resultados de desarrollo del ancho (`Revisiones_E2/Decision_KPCA_Ancho_04nov/`) salieron con guiones propios y no se recalculan.

## v0.4 (9 de noviembre de 2026)

Publica en una sola versión, con la etiqueta `v0.4`, las siete entradas que hasta ahora figuraban como "Sin publicar", incluida la adenda de la configuración del KPCA: la etiqueta de esta versión es la del prerregistro y cubre también esa adenda (acta de decisiones del 26/10, secciones 22 y 23). No cambia ningún cálculo respecto a esas entradas: solo el número de versión (`pyproject.toml` y `tfmfdd/__init__.py`), la instalación del `README.md` y la comprobación de `docs/entorno.md`.

**Qué resultados quedan afectados:** ninguno. Los resultados de desarrollo y la verificación frente a Yin et al. (2012) salieron con la 0.3.0 y su procedencia lo dice; no se recalculan.

### Adenda de la configuración del KPCA (4 de noviembre de 2026)

La configuración del KPCA de la lista cerrada de `compromiso.deteccion` (fila del 2026-11-04 de esa configuración en `docs/decisiones.md`; acta de decisiones del 26/10, secciones 17 a 22). Va después del commit de la tercera tanda de decisiones; la etiqueta de la v0.4 la cubre. No cambia ningún cálculo: en `tfmfdd/` solo cambia la copia del yaml.

- `configs/baseline.yaml` y su copia: el bloque nuevo `kpca`, con valor (núcleo `rbf`; ancho `mediana_d2`, la mediana de las distancias al cuadrado entre las 7.000 muestras de ajuste de la réplica; `ancho_sensibilidad` 520, un brazo fuera del criterio; estadístico `spe`, calculado entero; componentes `pca.variance`; submuestreo `ninguno`; límite `limites_protocolo`), y los comentarios de la entrada `kpca` de la lista y de `coste`. Siguen 30 claves en null.
- `docs/decisiones.md`: una fila y el recuento, que ya no da la configuración del KPCA por pendiente.
- `docs/reglas_de_medida.md`: la regla 8 (la configuración del KPCA en el compromiso).
- `configs/baseline.yaml` y su copia, además: el comentario de `particion.rieth.normales_ajuste` nombra el KPCA.
- `docs/reglas_de_medida.md`, regla 13: quedan tres pendientes que no son claves (la unidad del OE2, los brazos del factor 1 en el autoencoder y qué análisis de sensibilidad del Wilcoxon se declara).
- Pruebas: `tests/test_adenda_kpca_04nov.py`, nuevo (el bloque en los dos yaml, las claves a las que remite, las reglas del ancho, de los componentes y del SPE escritas como referencia para el código que venga, y el formato del registro y del yaml).

**Qué resultados quedan afectados:** ninguno, porque no han corrido ejecuciones confirmatorias y el KPCA no tiene código todavía. Ese código tiene que leer el bloque con `config.require` y no copiar sus valores. Antes de la primera ejecución confirmatoria de detección siguen pendientes el δ del retardo, `coste.*` y confirmar `protocolo.min_fdr` y `protocolo.retardo_convencion`.

### Decisiones del 26 de octubre al 4 de noviembre de 2026

Decisiones del prerregistro, tercera tanda (filas del 2026-10-26 al 2026-11-04 en `docs/decisiones.md`; acta de decisiones del 26/10, secciones 4 a 16). Va después del commit de la tabla de ventajas publicadas. No cambia ningún cálculo: en `tfmfdd/` cambian la copia del yaml y seis docstrings.

- `configs/baseline.yaml` y su copia: `datos.tramo_copiado` (`inicio_nominal_medido`), `diagnostico.incluir_normal` (`false`), dos claves de las ablaciones que valen para los cuatro factores, `ablaciones.familia_holm` (`por_factor`) y `regla_equivalencia` (`effect_test`), y el factor 1: `ablaciones.unidad_replica` (diseño anidado, la réplica como unidad y el reparto de las simulaciones de prueba, con los ids en orden creciente), `metrica_principal.factor1` (`far`) y la clave nueva `ablaciones.brazos_factor1` (el brazo de 14 reservadas, con las 14 de menor id). La clave nueva `hipotesis.unidad_replica`: la familia de la hipótesis usa el diseño anidado del factor 1, con la réplica como unidad; con ella cambian los comentarios que hablaban de la unidad (`contrastes.delta`, `contrastes.no_contrastables`, `deteccion.suelo` y, en `hipotesis`, el análisis secundario, los controles y la tabla de ventajas publicadas). El criterio de mejor compromiso, `compromiso.deteccion` y `compromiso.diagnostico`: una lista cerrada de candidatos con su familia (en detección, PCA, DPCA y KPCA, de la familia 1, y el autoencoder, de la 3; la del diagnóstico, `compromiso.diagnostico.candidatos`, queda en null) y la eliminación frente a cualquiera con Holm en cada paso (`eliminacion`), con la familia declarada aunque falte algún candidato, con los comentarios de las claves de las que depende (`contrastes.delta.retardo_muestras` y `macro_f1`, `deteccion.mediana_retardo`, `protocolo.min_fdr` y `retardo_convencion`, `diagnostico.etiqueta_prefallo` y `coste`). Las tres claves del OE3: la mediana del retardo, `deteccion.mediana_retardo` (`censurada`), las falsas alarmas por hora, `deteccion.falsas_alarmas_por_hora` (`episodios`), y el conjunto de la PR-AUC, `deteccion.pr_auc_conjunto` (`por_simulacion_con_gemela`). Quedan 30 claves en null.
- **Ojo con el calendario:** la fila del 2026-11-04 del compromiso define la primera ejecución confirmatoria de detección como la primera que lee las simulaciones de prueba con cualquier detector, también para la hipótesis o las ablaciones. Así, las ejecuciones confirmatorias de la hipótesis y de las ablaciones esperan a la adenda de la configuración del KPCA y a lo que la fila del 2026-11-03 pone antes de esa ejecución (el δ del retardo, `coste.*`, y confirmar `protocolo.min_fdr` y `protocolo.retardo_convencion`).
- `docs/decisiones.md`: catorce filas y el recuento. `configs/referencias/LEEME_ventajas_publicadas.md`: la comprobación de "menor que la publicada", también con la unidad nueva.
- `docs/reglas_de_medida.md`: la regla 5 (la clase normal fuera de la macro-F1), la regla 4 (las tres métricas del OE3: qué mediana del retardo, qué falsas alarmas por hora y qué conjunto de la PR-AUC), la regla 6 (el tramo copiado se mide y se declara; su línea "Evita"), la regla 3 (los brazos del factor 1 en Rieth, con las 14 de menor id en el brazo de 14 reservadas, y la receta del mismo n_cal, que queda para el clásico), la regla 8 (la unidad, el orden de los ids del reparto, lo fijado para los cuatro factores y para el factor 1, la unidad de la familia de la hipótesis y lo que eso cambia en sus limitaciones, y el criterio de mejor compromiso), el ejemplo de la regla 9 y la regla 14 (el coste de inferencia entra en el compromiso). `notebooks/README.md`: `INCLUIR_NORMAL` ya tiene valor.
- `tfmfdd/metrics.py` (`diagnosis_metrics`, `macro_f1_by_replicate`, `false_alarm_samples_per_hour`, `aggregate` y `pr_auc`) y `tfmfdd/data.py` (`effective_onset`), solo docstrings: lo que decían pendiente ya está en el yaml.
- Pruebas: `tests/test_decisiones_26_29oct.py`, nuevo (los valores en los dos yaml, las 30 pendientes, el reparto anidado con la llamada del yaml, sus grupos fijados para n = 100, 200 y 400 con los ids en orden creciente, las 14 reservadas de cada réplica, `compare_arms` con ese diseño y la familia de cuatro, y la familia de la hipótesis con el diseño anidado, con las funciones de hoy: los grupos, la ventaja por réplica, el suelo con su unidad, los controles y el veredicto, también con una cola hacia arriba, y el criterio de mejor compromiso de las dos tareas, con la regla escrita en la prueba porque `best_compromise` compara solo con el mejor, en cinco escenarios y en sus fronteras, también con candidatos que faltan, y las tres claves del OE3 con las funciones de `metrics`); en `tests/test_v03_experimentos.py`, el recuento de claves pendientes.

**Qué resultados quedan afectados:** ninguno confirmatorio, porque no han corrido. En los cuadernos 02, B00 y C00, `INCLUIR_NORMAL` pasa a leerse del yaml (`false`), y dan una sola variante de la macro-F1 en lugar de dos.

### Tabla de ventajas publicadas (26 de octubre de 2026)

La tabla de ventajas publicadas del prerregistro (filas del 2026-10-15 y del 2026-10-26 en `docs/decisiones.md`; acta de decisiones del 26/10, secciones 1 a 3). Va después del commit de las decisiones del 18 al 25 de octubre. No cambia ningún cálculo: en `tfmfdd/` cambian la copia del yaml y, en `stats.py`, tres pasajes de docstrings y una línea de la explicación que escribe `hypothesis_verdict`; `experiments/` no se toca.

- `configs/referencias/ventajas_publicadas.csv`, nuevo: 72 filas (Diallo et al., 2025, y Golyadkin et al., 2023, en los fallos 3, 9 y 15), generadas por `construir_tabla.py` en `Revisiones_E2/Tabla_Ventajas_Publicadas_2026-10-15/`. La columna `metric` lleva los nombres del paquete en las filas de la misma métrica (`fdr`, `far`, `exceso_far_gemela`) y nombres propios en las de Golyadkin, para que `stats.published_advantage_test` no las contraste. La columna `papel_349` marca la fila comparadora (el autoencoder con KDE frente al PCA con SPE, umbral tradicional, en exceso) y las de sensibilidad.
- `configs/referencias/ventajas_citadas_no_contrastables.csv`, nuevo: las tres filas de Lomov et al. (2021) que cita el 4.3, con `metric = tpr_clase_clasificador`.
- `configs/referencias/LEEME_ventajas_publicadas.md`, nuevo: qué filas entran, las columnas, la fila comparadora, las dos FAR del exceso, sin tolerancia, la verificación de Pablo del 15/10 y el texto propuesto para el 4.3.
- `configs/baseline.yaml` y su copia: `hipotesis.tabla_ventajas_publicadas` con la ruta. Quedan 40 claves en null.
- `docs/reglas_de_medida.md`: cómo entra la condición de la ventaja publicada (como información, no en el veredicto), que no hay tolerancia, y la lista del prerregistro ya no dice que todo está en null.
- `tfmfdd/stats.py`, solo textos: el punto 7 del docstring de `hypothesis_verdict`, dos pasajes del de `published_advantage_test` y la línea de la explicación del veredicto sobre el párrafo 349 decían que la regla estaba pendiente; ahora citan las filas del 2026-10-15 y del 2026-10-26.
- Pruebas: `tests/test_ventajas_publicadas.py`, nuevo (columnas y filas sin repetir, regla de `metric`, fila comparadora y de sensibilidad, coherencia con `hipotesis.baselines`, las cifras de la comparadora en `VERIFICAR`, la nota de las dos FAR, que la función contrasta la comparadora sin tolerancia y que se niega con Golyadkin y Lomov); en `tests/test_v03_experimentos.py`, el recuento de claves pendientes.

**Qué resultados quedan afectados:** ninguno. La tabla se usa en los confirmatorios, que no han corrido.

### Decisiones del 18 al 25 de octubre de 2026

Decisiones del prerregistro, segunda tanda (filas del 2026-10-18 al 2026-10-25 en `docs/decisiones.md`; acta de decisiones del 18/10, secciones 1 a 16). Con ellas, el piloto P1 ya puede correr sin `--provisional`.

- `configs/baseline.yaml` y su copia `tfmfdd/configs/baseline.yaml`: quince claves fijadas y seis nuevas con valor.
  - `limites_protocolo`: T² y SPE con el cuantil empírico (`empirical`) en las normales reservadas, percentil `linear`, Sidak en la regla T² o SPE y escalado antes de retardar en el DPCA.
  - `particion.rieth`: 14 normales de ajuste (10 para entrenar el autoencoder y 4 para pararlo, `normales_parada`, clave nueva), 20 de calibración, 12 réplicas y la regla del reparto (`reparto`, clave nueva).
  - `hipotesis.baselines`: PCA y DPCA (2 retardos) con el SPE. `hipotesis.baselines_secundarios` (clave nueva): las mismas comparaciones con el T² y con la regla T² o SPE, fuera del veredicto, con Holm dentro de cada bloque de seis (`holm: por_estadistico`, 25/10).
  - `hipotesis.fallos_control`: 5, 10, 16 y 20, con su regla sobre la Tabla 4 de Yin y qué pasa si fallan.
  - `contrastes.no_contrastables`: cuentan en Holm con p = 1.
  - `deteccion.suelo`: FAR de la gemela, margen de 1 punto (con sensibilidad a 0, 0,5 y 2 puntos, `margen_sensibilidad`, clave nueva), alfa 0,05 sin corrección (`correccion`, clave nueva) y 5 simulaciones como mínimo.
  - Comentarios puestos al día: `datos.regla_n.piloto` (normales 1 a 40) y `datos.ids_confirmatorios.normales_de` (registro cerrado). Quedan 41 claves en null.
- `tfmfdd/data.py`: el registro de simulaciones miradas da por miradas las 30 primeras de cada lista de `split_runs(500, (0.6, 0.2, 0.2), 42)` en los 42 ficheros (los prototipos del C00, regla 3, punto 5) y `RIETH_SEEN_PENDING` queda vacío: las consultas ya no avisan. Quedan 408 normales libres en `train_fault00` y 408 ids libres en la prueba.
- `tfmfdd/stats.py`: solo cambia el docstring de `hypothesis_verdict` (punto 6), que ya cita la decisión de los fallos de control.
- `experiments/P1_piloto_varianza.py` (commit 2b): el piloto puede leer las normales 1 a 40 de `train_fault00` (`MAXIMO_NORMALES`), que el registro ya da por miradas, porque 14 + 20 no caben en 1 a 20; las de prueba siguen en 1 a 20. Enmienda de la fila 29 en `docs/decisiones.md`.
- `experiments/I0_ids_rieth.py`, nuevo, y `configs/referencias/rieth_ids_prerregistro.csv`, nuevo: los ids de las 12 réplicas (34 normales cada una, con su papel) y los 400 ids de prueba libres de mayor a menor, calculados con las reglas del yaml. No lee ningún Parquet.
- `requirements-probado-torch.txt`, nuevo: torch 2.14.0+cpu y sus nueve dependencias sobre `requirements-probado.txt` (decisión D2).
- `docs/reglas_de_medida.md`: el registro de simulaciones miradas, cerrado.
- Pruebas: `tests/test_i0_ids_rieth.py`, nuevo (el CSV es lo que dan las reglas); en `tests/test_v03_experimentos.py`, las claves que siguen en null, las del 18/10 con su valor y los fallos de control recalculados desde el CSV de Yin; en `tests/test_v03_datos.py`, el registro sin pendientes y el prefijo K = 30; en `tests/test_p1_piloto_varianza.py`, el yaml real completo, `MAXIMO_NORMALES` y el reparto 10, 4 y 20.

**Qué resultados quedan afectados:** ninguno todavía. El piloto P1 corre ahora con las decisiones fijadas, después de la etiqueta, y su CSV se cita con su procedencia. A0, A1 y V1 no leen ninguna de estas claves. **Jonathan y Cesar** tienen que instalar la etiqueta nueva, no la v0.3: el yaml que viaja con la v0.3 es el anterior a estas decisiones.

### 16 de octubre de 2026

El piloto de la varianza (P1), que estima con las simulaciones de desarrollo 1 a 20 la sigma de la ventaja del autoencoder frente a PCA y DPCA en los fallos 3, 9 y 15 para la regla de n (fila 29 de `docs/decisiones.md`). No cambia el código de `tfmfdd/`.

- `experiments/P1_piloto_varianza.py`, nuevo. Recoge la revisión del 15/10:
  - la ejecución que cuenta exige, además de sus seis claves, los cinco `limites_protocolo.*` y `particion.rieth.normales_parada` (fila 29: corre con las decisiones ya fijadas). Solo una ejecución provisional sigue sin ellos, con los límites de desarrollo (`pca.*`) y la parada del C00, y lo deja dicho en el CSV;
  - las normales de `train_fault00` se reparten una sola vez en entrenar, parar y calibrar, como en el C00 (con 14 de ajuste, 4 de parada y 6 de calibración salen los mismos ids);
  - lee en `limit_source_` de dónde sale cada límite que usa y avisa cuando no sale de las normales reservadas (un límite paramétrico, como el T² por F);
  - registra en cada fila el nivel de cada límite (el mismo alpha, o Sidak en la regla T² o SPE) y el orden del escalado del DPCA (escalar y retardar, o retardar y escalar). Para el orden usa los nombres que ya tiene `configs/yin2012.yaml` (S5: `escalar_y_retardar` o `retardar_y_escalar`); para el nivel, `mismo_alpha` o `sidak`, una propuesta que se confirma al fijar la clave;
  - el intervalo de Hodges-Lehmann va al 90 %, el nivel del contraste de la fila 27;
  - antes de abrir ningún Parquet compara sus bytes con los de `SHA256SUMS.txt` y se niega si no coinciden. La SHA-256 no se recalcula: se toma del manifiesto y se llama `sha256_segun_manifiesto`;
  - una ejecución provisional escribe por defecto en `results/raw/P1_provisional`, que git no versiona, y se niega a escribir en `results/summary`;
  - `--epocas-max` tiene que ser al menos 1.
- `tests/test_p1_piloto_varianza.py`, nuevo: 25 pruebas con Parquet sintéticos, sin datos reales. Las tres que entrenan el autoencoder se saltan si PyTorch no está instalado.

**Qué resultados quedan afectados:** ninguno. El piloto no ha corrido todavía con las decisiones fijadas: corre después de la etiqueta del prerregistro, y su CSV se cita con su procedencia. La salida provisional del 15/10 no se versiona.

### 15 de octubre de 2026

Decisiones del prerregistro, primera tanda (filas del 2026-10-15 en `docs/decisiones.md`). No cambia el código de `tfmfdd/` ni el de `experiments/`.

- `configs/baseline.yaml` y su copia `tfmfdd/configs/baseline.yaml`: la métrica de la ventaja (exceso de la FDR sobre la FAR de la gemela normal, mayor es mejor), delta de la FDR (0,02) y de la FAR (0,005), la lateralidad (dos unilaterales al 5 %), la ventana de la FAR en Rieth ([160, null]), el procedimiento de los ids confirmatorios y la regla prerregistrada del número de simulaciones (`datos.regla_n`: 100, 200 o 400 según la sigma del piloto, con tope en los ids libres). Los delta del retardo y de la macro-F1 siguen en null: van a una adenda.
- `tests/test_v03_experimentos.py`: las dos pruebas que exigían esas claves en null usan ahora las que siguen en null, y una prueba nueva comprueba que el yaml real las fija. El piloto (`experiments/P1_piloto_varianza.py`) y sus pruebas van en un commit aparte.

**Qué resultados quedan afectados:** ninguno todavía. A0 y A1 (TEP clásico) siguen con la serie entera para la FAR y son de desarrollo. El piloto P1 corre con estas claves en cuanto se fijen `hipotesis.baselines` y `particion.rieth.*`.

### 14 de octubre de 2026

Cierre de la configuración de la verificación frente a Yin et al. (2012). No cambia el código de `tfmfdd/` ni el de `experiments/`.

- `configs/yin2012.yaml`: Pablo fijó las decisiones pendientes (tolerancia A con comparación por conteo, DPCA descriptivo, ventana de la FAR [160, null] y configuración secundaria con DPCA l = 40) y la fecha en que verificó la transcripción. Fila del 2026-10-14 en `docs/decisiones.md`.
- `configs/referencias/`: solo cambian las líneas de comentario que decían "pendiente de la verificacion de Pablo". Ningún valor cambia, pero la huella sí, porque resume el texto entero de los dos CSV: se registra después de este cambio.
- `tests/test_v03_experimentos.py`: las tres pruebas que exigían decisiones pendientes en el yaml real usan ahora una copia con esas claves en null, y la del yaml real comprueba que ya no le queda nada pendiente.
- `docs/verificacion_yin.md` y `docs/reglas_de_medida.md`: la regla de las variantes (no rescatan el veredicto), la primera ejecución, el DPCA descriptivo y el estado de S9, S12 y la configuración secundaria.

**Qué resultados quedan afectados:** ninguno. Jonathan y Cesar siguen con la etiqueta v0.3 y no tienen que hacer nada.

## v0.3 (12 de octubre de 2026)

Sale de la revisión del código del 11 y el 12 de octubre sobre la rama `revision-2026-09` (commit `58a07e2`). Este repositorio se volvió a crear el 13/10 con la v0.3 como primer commit: la historia anterior, `58a07e2` incluido, solo está en la copia de Pablo. La versión del paquete pasa de 0.1.0, la que decían `pyproject.toml` y `tfmfdd/__init__.py`, a 0.3.0. Los identificadores entre paréntesis (B2, M7, DAT-5, H8…) remiten a la revisión del 27/09 (`docs/revision_2026-09-27.md` y `docs/revision_2026-09-27_agentes.md`), a la del 03/10 (informe 07, código) y a los informes de la revisión del 12/10.

### Cómo actualizar

- **Jonathan y Cesar**, cuando Pablo publique la etiqueta: `pip install --upgrade git+https://github.com/pabdus/tfm-fdd-core@v0.3` (y `@v0.3` en su `requirements.txt`). Después, recalcular lo de la lista siguiente que les afecte.
- **Pablo**, antes de publicar la etiqueta:
  1. Ejecutar la suite (`README.md`, "Pruebas").
  2. Después del commit, regenerar `results/summary/` desde la raíz (`python experiments/A1_pca_baseline.py`, `python experiments/A0_calibracion_limites.py` con y sin `--yin-vars`, y `python experiments/V1_verificacion_yin.py --solo-limites`), para que cada `.provenance.json` registre un commit limpio. Hecho el 13/10 con el entorno de la opción 2 de `docs/entorno.md`, sobre el primer commit de este repositorio: los diez CSV salieron idénticos a los confirmados y cada `.provenance.json` registra ese commit sin cambios sin confirmar.
  3. Los cuadernos 01, 02, 03 y B00 ya se volvieron a ejecutar en el repositorio el 12/10, sin errores, con el Python global; no hace falta repetirlos salvo que cambie algo. El C00 sigue sin volver a ejecutarse: desde el 13/10 PyTorch carga en el equipo de Pablo (`docs/entorno.md`), así que se puede ejecutar allí o pedírselo a Cesar.
  4. Publicar la etiqueta `v0.3` y mandar la línea de instalación.

### Qué resultados quedan afectados (resumen)

1. **Retardos agregados.** `metrics.aggregate` y `metrics.summary` ya no promedian los retardos de las rachas al azar (`detected_at_chance`). Cambia cualquier retardo medio calculado con ellos; en un fallo cuya única racha es al azar, el retardo medio queda vacío.
2. **DPCA.** `PCAMonitor.score` devuelve una fila por fila de entrada y deja sin evaluar (NaN) las `lags` primeras de cada trayectoria. El inicio del fallo es el mismo índice que en el PCA. Cambian el retardo y la FDR de cualquier DPCA evaluado con la v0.2 sin la vuelta `onset − lags`, y su FAR, que ya no cuenta esas muestras.
3. **Contrastes.** El p de Wilcoxon es exacto con empates y ceros (antes, scipy daba la aproximación normal con empates o ceros y más de 13 pares, y con más de 50 siempre). `effect_size` es ahora la correlación biserial de rangos, con signo. Holm deja los p NaN fuera de la familia. Cambian los p y los tamaños de efecto de cualquier contraste con empates (los de B00 y C00 entre ellos).
4. **Escalado del diagnóstico.** `Scaler(normal_label=0)` por defecto: con etiquetas (dentro de una `Pipeline`), se ajusta solo con la clase normal (memoria, párrafo 367; decisión del 04/10). Cambian las cifras de los clasificadores sensibles a la escala que se escalaban con todas las clases: en el B00, el kNN y la SVM; el bosque aleatorio cambió muy poco (ejecución del 12/10).
5. **`PCAMonitor()` sin `variance`.** El valor por defecto pasa de 0,90 a 0,85, el de `configs/baseline.yaml` (REP-4). Cambia el número de componentes de quien no lo pasaba.
6. **Claves de `summary`.** `far_medio` y `fallos_nunca_detectados` se retiran: pedirlas da un `KeyError` que dice cuál usar.
7. **Inicio del fallo en el entrenamiento del clásico.** `data.FAULT_ONSET_TRAIN_CLASSIC` (20) era falsa y se retira (B2). Lo que descartaba las 20 primeras filas de los `dXX.dat` estaba mal: el cuaderno 02 y su CSV `results/summary/B1_clasificadores_clasico.csv`, que además usaba un "f1" que era 2r/(1 + r) (D2). El CSV se retira.
8. **Ids de Rieth.** `load_rieth` los devuelve en `int64` (antes `int16`, que desborda cuentas como `simulationRun * 1000 + sample`) y falla con ids inexistentes (antes los ignoraba y devolvía menos simulaciones sin avisar). Cambia cualquier cálculo que dependiera de eso.
9. **Muestras no evaluadas.** Un NaN del estadístico ya no cuenta como "sin alarma" en la FAR ni en la FDR, y un límite NaN o infinito es un error. Cambian las tasas de cualquier serie con NaN.
10. **`X_cal` vacío.** Es un error (M11). Con la v0.2, `A1 --cal-fraction 0` daba un límite NaN y escribía FAR 0 en el CSV: esos CSV no valen.
11. **Límites KDE.** `limits.limit_kde` da ahora el cuantil exacto de la KDE (ronda de correcciones, I5). La v0.2 usaba la misma rejilla que se corrigió: cambia cualquier límite KDE calculado antes, un poco con estadísticos positivos, y del todo con estadísticos negativos, donde el de antes no tenía sentido.

### Ronda de correcciones del 12/10 (antes de publicar)

Dos revisiones independientes del código unido, una del código (hallazgos V-01 a V-17) y otra de la estadística (I1 a I6 y M1 a M11), encontraron fallos que no dan un resultado equivocado por la vía que usará el TFM con Rieth, pero que se corrigieron antes de publicar. Aquí va, por tema, qué cambió y a qué resultados afecta. "Antes" es la v0.3 sin corregir, con la que se ejecutaron el 12/10 los cuadernos 01, 02, 03 y B00; donde el cambio afecta también a lo calculado con la v0.2, se dice.

#### Límites, monitor y preprocesado

- **`limits.limit_kde` da el cuantil exacto de la KDE** (I5): la raíz de su función de distribución, que es una mezcla de normales, en lugar de una rejilla que llegaba hasta 1,5 veces el máximo. Afecta a todo límite KDE (`limit_kde`, `t2_method="kde"`, `spe_method="kde"`), también a los de la v0.2, que usaba la misma rejilla: con estadísticos positivos cambia un poco, sobre todo cerca de 0 (un chi-cuadrado con pocos grados de libertad, una lognormal), y con estadísticos negativos deja de dar un límite absurdo. Ningún resultado versionado usa la KDE; el umbral KDE del autoencoder del C00 (celda `c00-19`, cuya salida guardada es del 27/09) cambiará al volver a ejecutarlo.
- **`limits.spe_limit_jackson` exige los autovalores en orden decreciente** (M6): si no, `ValueError` con el remedio. Antes daba otro límite sin avisar. Afecta solo a quien lo llamara con los autovalores en orden creciente (el de `np.linalg.eigh`); `PCAMonitor` ya los ordenaba, y con él nada cambia.
- **El escalador externo se copia** (V-01): `PCAMonitor.fit(..., scaler=...)` guarda una copia, y el atributo nuevo `scaler_n_samples_fit_` dice con cuántas filas se ajustó. Antes se guardaba el mismo objeto: reajustarlo después (por ejemplo, para el brazo S1) cambiaba en silencio el modelo limpio. Afecta a las comparaciones de brazos que reutilizaran el objeto; las que creaban un escalador nuevo para cada brazo, como V1, dan lo mismo.
- **Aviso de trayectoria demasiado larga** (V-02): `preprocessing.TEP_MAX_RUN_LENGTH = 960`, y `trajectory_starts` avisa cuando una trayectoria lo supera, ya venga de `lag_by_run`, de `PCAMonitor` con retardos o de las funciones de `ablation` que cortan por trayectoria. Delata dos ficheros seguidos con el mismo `simulationRun` (en el clásico vale 1 en todos), que se fundían en una sola trayectoria. Afecta a lo que se calculara juntando ficheros con `runs` de una sola columna (DPCA, ventanas, brazo S2), que estaba mal; A1 y V1 pasan fichero a fichero y no avisan.
- **`samples=`** (V-10): `preprocessing.lag_by_run(..., samples=)`, `PCAMonitor.fit(..., samples=, samples_cal=)` y `PCAMonitor.score(..., samples=)` reciben la columna `sample` y, con retardos, comprueban que las muestras de cada trayectoria son consecutivas (si no, `ValueError`). Es opcional: sin `samples`, todo sigue como antes. Detiene el DPCA construido sobre un reparto por muestra, que antes apilaba muestras no consecutivas sin aviso.
- **`Scaler(normal_label=...)`** (V-09): el docstring dice ahora que la etiqueta es la que llega en `y` (si se recodifican las clases, hay que pasar la nueva) y que las búsquedas van con `error_score="raise"`, porque un pliegue sin la clase normal no debe convertirse en una puntuación NaN. Afecta: nada (solo docstring).

#### Datos

- **Un entero de numpy en `load_rieth(runs=...)` es un `TypeError`** (V-04), con un mensaje que dice qué pasar: `[n]` para esa simulación, `int(n)` para las n primeras. Antes cargaba las n primeras con solo un aviso, así que un id de `split_runs` (que es un entero de numpy) leía cientos de simulaciones, quizá no miradas: si alguien lo hizo, conviene revisar qué leyó. Los cuadernos pasan listas de enteros y no les afecta.
- **`effective_onset` cuenta por el valor de `sample`** (V-07): en cada (fallo, simulación) exige las muestras posteriores al inicio desde `onset + 1` y seguidas hasta la primera distinta de la gemela; si no, `ValueError`. Antes, con filas recortadas o con ventanas, daba un número falso. Con las filas completas el resultado no cambia (el contraste con el informe 11 vuelve a dar 800 de 800), y los cuadernos se las pasan completas.
- **En `split_runs`, una parte con fracción 0 queda vacía** (V-08). Antes, el redondeo podía darle simulaciones, también en la v0.2. Con las tres fracciones positivas el reparto no cambia (comprobado en 2816 combinaciones de tamaño, fracciones y semilla, y con `exclude`). `ablation.split_by_run` llama ahora a `data.split_runs` (el mismo reparto, redondeo incluido) y exige ids enteros desde 1.
- Docstrings: el de `data.py` habla de verificar la implementación, no el protocolo; el de `convert_rieth` y su mensaje final ya no remiten a un script de descarga que no existe ni dicen que la conversión entre en 16 GB (DAT-2, DAT-3). Afecta: nada.

#### Experimentos, configuración y procedencia

- **La regla de orden de V1 cubre el código** (V-05, V-11, V-12). Comprueba ruta por ruta (`provenance.committed_status`) que el yaml, el registro, las referencias, el propio script y la carpeta del paquete `tfmfdd` que se importa están confirmados en un mismo repositorio: versionados, sin cambios, fuera de `.git` y sin marcas skip-worktree ni assume-unchanged. Por eso V1 solo se ejecuta con el paquete del repositorio (instalación editable o `PYTHONPATH`), no con una rueda instalada. La fila del registro tiene que verse (fuera de comentarios `<!-- -->` y de bloques de código) y su fecha tiene que existir. Con un yaml no válido (una variante con un supuesto en null, una tolerancia no finita) se niega sin leer nada, y `--solo-limites` se niega con un supuesto del modelo en null. Afecta: nada calculado (V1 no se ha ejecutado sobre ningún fichero de prueba, y `V1_limites_d00.csv` sale igual); cambia el procedimiento para fijar la verificación (`docs/decisiones.md`).
- **Últimos arreglos de la regla de orden de V1** (W-01 a W-03 de la segunda revisión del código): los bloques de código de `docs/decisiones.md` siguen las reglas de las vallas de CommonMark, así que una fila dentro de un ejemplo no cuenta aunque el ejemplo use una valla de cuatro comillas o tenga dentro una línea ```` ```python ````; la fila tiene que estar en `docs/decisiones.md`, salvo que se pida otro fichero con `--permitir-otro-registro`, y la tabla y el `.provenance.json` dicen qué fichero fue (`decision_file`, `extra.registro.fichero`); y `provenance.committed_status` se niega con bytecode que Python ejecutaría en lugar del fuente confirmado (un `.pyc` "unchecked-hash" en `__pycache__` o un `.pyc` sin su `.py`). Afecta: nada calculado; cambia el procedimiento para fijar la verificación (`docs/decisiones.md`).
- **`provenance`** (V-13, V-14): nuevos `committed_status`, `GitCheckError` y `run_context`, que calcula git y la máquina una vez por ejecución; `write_provenance` y `build_provenance` aceptan `git=` y `machine=` como dict. Las órdenes de git no heredan variables `GIT_*` y toman las rutas tal cual (`--literal-pathspecs`). La carpeta personal se oculta también con otra capitalización o en la forma de Git Bash. A0, A1 y V1 calculan el contexto una vez. Afecta al contenido de los `.provenance.json`, que en una misma ejecución describen ahora todos el mismo estado del repositorio. Los CSV de A0, A1 y V1 `--solo-limites` salen idénticos.
- **`config.load_baseline` avisa** (V-15) si el `configs/baseline.yaml` del directorio de trabajo no es el que viaja con el paquete, salvo con una ruta explícita o `TFMFDD_CONFIG`. Afecta: nada; antes una copia vieja ganaba sin avisar.
- `configs/yin2012.yaml` y el docstring de V1 remiten a `docs/verificacion_yin.md` (solo cambian comentarios: la huella no cambia), y `results/summary/README.md` ya no cita el CSV B1.

#### Coste y robustez

- **`measure_cost(..., infer_memory="same_process" | "subprocess")`** (V-06), con la columna nueva `infer_memory_where`. La memoria de la inferencia se mide justo después del ajuste: en el mismo proceso solo es exacta si supera la del ajuste, aunque el proceso sea nuevo. Con `"subprocess"` se mide en un proceso aparte, con el modelo serializado. Los avisos dicen ahora qué lo arregla y qué no. Afecta: el valor por defecto conserva el comportamiento, la fila tiene una columna más y cambian los textos de los avisos (la salida guardada de la celda 19 del B00 muestra el antiguo hasta que se vuelva a ejecutar).
- Sin psutil, `measure_cost` falla antes de ajustar y su mensaje ya no ofrece un parámetro que no tiene (V-17). En `robustness`, sin la rama muerta (M9) y sin resultados de una ejecución en los docstrings (M10). Afecta: nada.

#### Estadística

- **p exacto según las diferencias no nulas** (I1): la rama exacta se elige por el número de diferencias no nulas (hasta 500) y por el tamaño del cálculo, no por el número de pares. Antes, con más de 500 pares y pocas diferencias no nulas, el p salía de una aproximación normal que no valía y podía cambiar el desenlace. Afecta solo a contrastes con más de 500 pares; con 500 o menos, el p era y sigue siendo exacto.
- **`unit=` obligatorio con `replicate_col`** (I4), en `compare_methods` y en `compare_arms`: `"replicate"` (la media de las simulaciones dentro de cada réplica) o `"simulation"` (la media de las réplicas dentro de cada simulación de prueba); sin él, error. Con `unit="replicate"` sale lo mismo que antes. Cuál se usa es una decisión pendiente (regla 8 de `docs/reglas_de_medida.md`).
- **`hypothesis_verdict`**:
  - "apoya" exige la familia declarada (los fallos 3, 9 y 15, un método frente a dos baselines: seis comparaciones) y fallos de control; si no, el veredicto es "inconclusa" y la explicación dice por qué (M3; clave nueva `declared_family`). "Refuta" sigue siendo posible, con un aviso;
  - una comparación sin ventaja (`advantage=None`) es "no contrastable" y entra en Holm con p = 1; el desenlace de los controles va en la columna nueva `control_outcome`, y `outcome` queda vacío en ellos (M4);
  - el campo `published_condition` vale siempre "no evaluada": el veredicto no evalúa la condición de la ventaja publicada (párrafo 349); con el parámetro opcional `published=` muestra los resultados de `published_advantage_test` sin combinarlos con la regla (I2).
  - Afecta: un "apoya" con otra familia o sin controles pasa a "inconclusa".
- **Holm**: `significant` sale del procedimiento por pasos (M5); antes, `p_adjusted <= alpha` podía fallar por coma flotante con un p justo en un umbral α/k (con los p exactos de Wilcoxon no se da). Con `family` declarada, las comparaciones no contrastables cuentan con p = 1 y `family_m` es el m de Holm (M1): sus p ajustados suben. Y avisa de las simulaciones sin pareja (M2).
- Los infinitos son un error claro (M7) y las escalas diminutas ya no dan NaN (M8). Los docstrings dicen dónde se decide que el Wilcoxon supone una ventaja simétrica alrededor de su pseudomediana y qué análisis de sensibilidad se pueden declarar (I3). `non_superiority_test` y `published_advantage_test` comparten el núcleo, con la misma API. Afecta: nada que antes no fallara.

#### Ablaciones

- **`block_bootstrap_ci` usa bloques circulares** (I6): el centro del bootstrap es exactamente la media de la serie, y con bloques móviles se desplazaba en las series con un retardo. `interval_coverage` admite una referencia por intervalo, y las docstrings dicen qué mezcla su falta de cobertura: el error del propio intervalo, la no estacionariedad y lo que varía entre simulaciones. Afecta a los intervalos de `block_bootstrap_ci` (con L = 1, a nada); ningún resultado versionado los usa.

#### Cuadernos

- Leen el yaml con `tfmfdd.config`, usan sus claves nuevas con valor, citan las reglas con la numeración del documento y sus búsquedas de guía llevan `error_score="raise"` (V-09); el detalle, en la sección "Cuadernos" de abajo. Afecta: nada; las cifras del 01, el 02, el 03 y el B00 salen iguales que en su ejecución anterior (comparadas celda a celda en el informe de los cuadernos). Se volvieron a ejecutar en el repositorio el 12/10, con el paquete final y sin errores.

#### Después de la revisión independiente (12/10, por la tarde)

- **`cost` en Linux:** el pico de memoria sale de `VmHWM` (`/proc/self/status`) y no de `ru_maxrss`, que se hereda a través de exec: un proceso lanzado desde otro arrancaba con el pico del padre, y con `infer_memory="subprocess"` la inferencia nunca salía exacta (la prueba `test_en_un_proceso_aparte_la_inferencia_sale_exacta` fallaba en Linux). Comprobado en WSL2: un hijo de un padre con 161 MiB de pico da `ru_maxrss` 162 MiB y `VmHWM` 10 MiB. Afecta: solo a Linux (WSL2, Colab); en Windows no cambia nada. macOS sigue sin comprobar.
- **`pyreadr` pasa al extra `[rieth]`:** deja de ser dependencia obligatoria; solo lo necesita `convert_rieth`, cuyo error dice ahora cómo instalarlo. Afecta: nada calculado; una dependencia menos para quien usa los Parquet ya convertidos.
- Erratas de este registro: el desglose de las pruebas no contaba las 32 de `test_v03_correcciones_v1_final.py`, y el recuento de "Pruebas" era solo de Windows.

### Por módulo

#### `tfmfdd.data`

- `FAULT_ONSET_TRAIN_CLASSIC` retirada (B2, D1): pedirla da `AttributeError` (y un `FutureWarning`, para que el mensaje no se pierda en un `from ... import`) con el motivo y qué usar: `data.fault_onset("train", "classic")`, que devuelve `None`, y las 480 filas enteras. `fault_onset` valida sus argumentos (`"Rieth"` con mayúscula daba `None` sin avisar).
- `load_rieth` (DAT-4 a DAT-7, M7): ids en `int64`; variables en `float32`, como están en los Parquet; `runs` admite un `int` de Python (las n primeras) o cualquier iterable de ids, y un entero de numpy suelto es un error que dice qué pasar; ids inexistentes, `runs` fuera de rango o vacío y `split` mal escrito son errores; ids repetidos avisan. Lee columna a columna: lo transitorio es una columna, no el fichero. Carpeta: `root`, luego la variable de entorno `TFM_RIETH_DIR`, luego `data/tep_rieth`. Mensajes que dicen qué hacer si falta la carpeta o un fichero, si pyarrow no puede leer Parquet (el bloqueo de Windows, `docs/entorno.md`) o si un fichero está truncado.
- `load_classic`: ids en `int64` de forma explícita.
- `split_runs(..., exclude=)`: saca ids del reparto. Sin `exclude` y con las tres fracciones positivas, el reparto es idéntico al de la v0.2; una parte con fracción 0 queda vacía.
- Nuevo: `ID_COLUMNS`; `values` se niega a devolver columnas de identificación. Registro de simulaciones de Rieth ya miradas (`SeenRuns`, `RIETH_SEEN_RUNS`, `RIETH_SEEN_PENDING`, `seen_runs`, `unseen_runs`). `effective_onset`: hasta qué muestra una simulación con fallo sigue siendo copia de su gemela normal (exige las muestras posteriores al inicio desde `onset + 1` y seguidas).
- Resultados afectados: los puntos 7 y 8 del resumen. Con ids que existen, `load_rieth` devuelve las mismas filas y valores que antes, salvo el tipo de los ids.

#### `tfmfdd.preprocessing`

- `Scaler` hereda de `TransformerMixin` y `BaseEstimator` de scikit-learn: entra en una `Pipeline` y en `GridSearchCV` (M6). `normal_label=0` por defecto: con etiquetas, la media y la desviación salen solo de la clase normal; `normal_label=None` usa todas las clases y hay que pedirlo. Sin etiquetas, `Scaler().fit(X)` hace lo de siempre. Con menos de 2 filas o valores no finitos, error (antes, NaN).
- `lag_by_run` corta por trayectoria contigua y conserva el orden de entrada (MET-2); `runs` puede tener dos columnas (fallo y simulación); `return_index=True` da la posición de cada fila.
- `trajectory_starts` (nueva, pública): la definición de trayectoria que comparten `lag_by_run`, el DPCA y `tfmfdd.ablation`. `_trajectory_starts` queda como alias. Avisa si una trayectoria pasa de `TEP_MAX_RUN_LENGTH` (960) filas.
- `lag_by_run(..., samples=)`: con la columna `sample`, comprueba que cada fila junta muestras consecutivas.
- `import tfmfdd` carga ahora `sklearn.base`.
- Resultados afectados: el punto 4 del resumen; y cualquier matriz con retardos construida con `lag_by_run` sobre varias clases con ids compartidos (antes reordenaba y mezclaba trayectorias).

#### `tfmfdd.limits`

- Nuevos: `t2_limit_beta` (límite de Fase I del T²) y `limit_empirical(..., method="conformal")` (el estadístico de orden de Diallo et al., 2025). `method="linear"`, el de siempre, es el valor por defecto.
- Todas las funciones: `alpha` fuera de (0, 1) es error; los NaN del estadístico no entran (muestra no evaluada); un infinito, un conjunto vacío o un límite no finito es error. `spe_limit_jackson` con h0 ≤ 0 es error (MET-7); `limit_kde` pide al menos 20 valores.
- Resultados afectados: ninguno con los valores por defecto (los CSV de A0 y A1 salían iguales, byte a byte, antes y después de este cambio). Lo que antes daba un límite NaN ahora falla.

#### `tfmfdd.pca`

- `PCAMonitor(variance=0.85, ..., t2_method="f", quantile_method="linear")`: `t2_method` admite `"f"` (Fase II, el de siempre), `"beta"`, `"empirical"` y `"kde"` (I4, DIS-5).
- `fit(X, runs=None, X_cal=None, runs_cal=None, *, calibration=None, scaler=None, samples=None, samples_cal=None)`:
  - sin `X_cal`, si algún límite se calibra con datos, calibra en muestra **y avisa**; `calibration="in_sample"` lo hace a propósito y sin aviso (la verificación frente a Yin); `calibration="holdout"` exige `X_cal`;
  - un `X_cal` "reservado" que comparte filas con `X` es un error, y uno "en muestra" con filas que no están en `X`, también; `X_cal` con 0 filas es un error (M11);
  - `scaler=`: un escalador ya ajustado sustituye al del ajuste (el brazo S1 del factor 2; antes el factor era nulo por construcción, DIS-7). Se guarda una copia, y `scaler_n_samples_fit_` dice con cuántas filas se ajustó;
  - `samples=` y `samples_cal=`: la columna `sample`, para comprobar que los retardos juntan muestras consecutivas.
- Atributos nuevos: `limit_source_` (`"parametric_fit"`, `"holdout"` o `"in_sample"` por estadístico), `n_fit_`, `n_cal_`, `scaler_`, `scaler_source_`. `calibrated_on_holdout_` significa "algún límite calibrado con `X_cal`": con F y Jackson ya no dice `True` (M2).
- `score(X, runs=None, *, scaler=None, samples=None)`: una fila por fila de entrada, con NaN en las `lags` primeras de cada trayectoria (M4, MET-1); sin `runs` y con `lags > 0`, `X` es una sola trayectoria y avisa; `scaler=` puntúa con otro escalador sin tocar el modelo (el brazo S2).
- `combined_index(t2, spe)`: la regla "T² o SPE" de Yin como un índice con límite 1.
- Docstrings: calibrar en muestra es un **sesgo**, no una fuga (memoria, párrafos 283 y 307), y el signo de su efecto no se presupone.
- Resultados afectados: los puntos 2, 5 y 10 del resumen. Con PCA y los valores por defecto, nada (A0 y A1 dieron los mismos CSV).

#### `tfmfdd.metrics`

- Muestras no evaluadas (NaN): no cuentan en la FAR ni en la FDR; si no queda ninguna, la tasa es NaN. `alarms` con un límite NaN o infinito es error (MET-11).
- `evaluate_run`: seis claves nuevas (`n_far`, `n_fdr`, `n_fdr_h1`, `n_fdr_h2`, `false_alarm_samples_per_hour`, `false_alarm_episodes_per_hour`), las mismas en el mismo orden con y sin `onset`; `delay_convention` (`"appearance"`, la de siempre, o `"confirmation"`); `far_window` declara la ventana de la FAR en una simulación normal. Valida `onset` y `k`.
- `aggregate` (I1, MET-4): el retardo, solo con detecciones válidas; `valid_detection_ratio`; `<métrica>_n`; medianas del retardo, condicionada y censurada; intervalos recortados al rango de cada métrica; un NaN en la clave de agrupación es error.
- `summary`: `far_normal` y `far_prefallo_medio` sustituyen a `far_medio`; `fallos_sin_racha` y `fallos_bajo_umbral`, a `fallos_nunca_detectados`; `retardo_medio_muestras` sin rachas al azar y `retardo_mediano_muestras`, con su n; falla con más de una fila por fallo.
- Nuevas: `false_alarm_samples_per_hour`, `false_alarm_episodes_per_hour`, `pr_auc`, `diagnosis_metrics` (F1 por clase sobre todo el conjunto y macro-F1, con `include_normal` obligatorio; B3), `diagnosis_recall_by_run` y `macro_f1_by_replicate`. `detects_above_far` es la misma función que `stats.detects_above_far`.
- El docstring de `evaluate_run` ya no cita una cifra escrita a mano que además estaba mal (H8).
- Resultados afectados: los puntos 1, 6 y 9 del resumen; los intervalos que se salían de [0, 1]; y cualquier F1 por clase calculada solo con las muestras de esa clase.

#### `tfmfdd.stats`

- `paired_test`: p exacto hasta 500 pares (programación dinámica) y aproximación normal con corrección de continuidad por encima; las diferencias se redondean a 10 cifras significativas antes de asignar signos y rangos; `effect_size` es la biserial de rangos, con signo y entre −1 y 1 (M8, MET-9); con todas las diferencias nulas, p = 1 y efecto 0 sin la tolerancia escondida de `np.allclose`. Claves nuevas: `hl_estimate`, `ci_low`, `ci_high`, `ci_level`, `n_nonzero`, `p_method`, `alternative`.
- `holm_correction`: columna `p_adjusted`; los NaN, fuera de la familia (MET-8); `rank` pasa a `Int64`.
- `compare_methods(..., baseline=, alpha=, alternative=, replicate_col=, family=, unit=)`: con `baseline`, k − 1 comparaciones por fallo (I2); con `replicate_col`, las celdas de las réplicas de ajuste, que exigen declarar la unidad (`unit`); con `family`, Holm sobre la familia declarada.
- Nuevas: `hodges_lehmann`, `min_runs_for_significance`, `paired_advantage`, `non_superiority_test` y `hypothesis_verdict` (la regla del párrafo 368), `detects_above_far` (el suelo de detección, con el mismo Wilcoxon exacto), `effect_test` y `compare_arms` (efecto frente a un margen en las ablaciones), `published_advantage_test` (la ventaja publicada), `pareto_front` y `best_compromise` (el mecanismo del mejor compromiso, sin criterio por defecto), y el aviso `LowPowerWarning`.
- Un `alpha` de los contrastes de 0,5 o más es un error que nombra la confusión con el 0,99 del límite. Ninguna función tiene δ por defecto.
- Resultados afectados: el punto 3 del resumen, en todas las funciones que contrastan. Las llamadas de los cuadernos B00 y C00 siguen funcionando y encuentran las columnas que leen.

#### `tfmfdd.ablation` (nuevo)

Los mecanismos de las cuatro ablaciones, iguales para las tres familias: `RowSplit`, `split_by_run` (brazo limpio del factor 3), `split_by_sample` y `block_ids` (brazo sucio, por muestra o por bloques), `standardize_by_run` y `score_standardized_by_run` (brazo S2 del factor 2), `block_bootstrap_ci` (bootstrap de bloques circulares), `interval_coverage`, `contrary_conclusion_rate` y `subsample_runs` (factor 4), y `window_ends`, `stack_windows` y `align_to_samples` (ventanas por trayectoria). No ejecuta ninguna ablación ni fija ids: fracciones, bloques, semillas y estimandas llegan como parámetros sin valor por defecto. Resultados afectados: ninguno (es nuevo).

#### `tfmfdd.cost` y `tfmfdd.robustness` (nuevos)

- `cost`: `measure_cost` (el procedimiento común: tiempo de ajuste, tiempo de inferencia por muestra y pico de memoria del proceso), `measure`, `time_fit`, `time_inference` y `machine_info` (la máquina y las versiones, sin importar torch). La memoria de la inferencia, en el mismo proceso o en uno aparte (`infer_memory`). Necesita psutil.
- `robustness`: el índice de Bernal-de Lázaro et al. (2018) (`robustness_curve`, `robustness_index`), el ruido del lema 1 (`add_noise`, `noisy_versions`), `severity_level` y `error_rate`, con la métrica de la adaptación obligatoria. Reproduce las Tablas 1 a 3 del artículo (prueba).
- Resultados afectados: ninguno. Los cronómetros a mano de B00 y C00 pasan a `cost.measure`.

#### `tfmfdd.config` y `tfmfdd.provenance` (nuevos)

- `config`: dónde está `baseline.yaml` y cómo se lee (`load_baseline`: ruta explícita, `TFMFDD_CONFIG`, `configs/baseline.yaml` del directorio de trabajo y la copia empaquetada `tfmfdd/configs/baseline.yaml`), `get` sin valor por defecto, `require` (null = decisión pendiente) y `pending` (REP-4). Avisa si el yaml del directorio de trabajo no es el del paquete.
- `provenance`: el `.provenance.json` de cada resultado (configuración, ficheros con su SHA-256, ids, commit de git leído sin escribir en el repositorio, máquina y versiones); `run_context` (git y máquina una vez por ejecución) y `committed_status` (si unas rutas están confirmadas en git, que usa la regla de orden de V1).
- Resultados afectados: ninguno.

#### `tfmfdd.plots` y `tfmfdd/__init__.py`

- `plots.fdr_by_fault`: el docstring ya no dice que 3, 9 y 15 sean "la única diferencia real" (presuponía lo contrario de lo que predice la hipótesis; M12).
- `__init__.py`: versión 0.3.0; exporta `ablation`, `config`, `cost`, `provenance` y `robustness` (así, `import tfmfdd` carga también PyYAML, por `config`); el ejemplo calibra con `X_cal` y lee los valores del yaml (antes calibraba en muestra sin decirlo).

### Experimentos y resultados versionados

- `experiments/A1_pca_baseline.py`: ya no pide `fallos_nunca_detectados`; el DPCA pasa `runs`; columna `method` y la configuración en cada fila; `.provenance.json` de cada CSV; opciones `--t2-method`, `--spe-method jackson`, `--quantile-method`, `--calibration holdout|in_sample` y `--config`; los valores por defecto, del yaml (`tfmfdd.config`). El docstring ya no dice que A1 verifique el protocolo (M7): la verificación frente a Yin es V1.
- `experiments/A0_calibracion_limites.py`: el brazo en muestra, con `calibration="in_sample"`; brazos nuevos del SPE (`en_muestra_mismo_ncal`, `jackson`) y del T² (`A0_calibracion_limites_t2*.csv`: `f`, `beta`, empírico reservado y en muestra); columnas `n_cal_used`, `limit_source`, `far_window_*`. Ya no se presenta como una fila de la tabla de ablaciones (M6): es desarrollo sobre el clásico.
- `experiments/V1_verificacion_yin.py` (nuevo): la verificación de la implementación frente a Yin et al. (2012), con la regla de orden (`docs/verificacion_yin.md`). `--solo-limites` y `--huella` no abren ningún fichero de prueba.
- `results/summary/`: A0 y A1 regenerados con su configuración de siempre. Las columnas antiguas salen iguales salvo dos cosas: `delay_samples_mean` y `delay_minutes_mean` de `A1_pca_baseline_T2.csv` y `A1_pca_baseline_SPE.csv` quedan vacías en los fallos cuya única racha es al azar (punto 1 del resumen), y el `spe_limit` de `en_muestra` de `A0_calibracion_limites_yin33.csv` cambia en la última cifra escrita (el entorno numérico; el paquete sin cambios da lo mismo en el entorno nuevo). Nuevo: `V1_limites_d00.csv`. Se retira `B1_clasificadores_clasico.csv` (punto 7).

### Configuración

- `configs/baseline.yaml`: las 17 claves de la v0.2 conservan su valor. 69 claves nuevas: 63 en null, que son decisiones pendientes (los scripts que las necesitan se niegan a ejecutar), y 6 con valor, cada una con su fuente en el comentario: `contrastes.alpha_contrastes` (0,05), `pca.t2_method` (f), `pca.quantile_method` (linear), `pca.calibration` (holdout), `protocolo.min_fdr` (0,10) y `protocolo.retardo_convencion` (appearance). Quedan por confirmar (`docs/decisiones.md`, última sección).
- `tfmfdd/configs/baseline.yaml`: la copia que viaja con el paquete, idéntica (una prueba lo exige).
- `configs/yin2012.yaml` y `configs/referencias/` (nuevos): la configuración de Yin, con los supuestos S1 a S12 y 11 claves pendientes, y la transcripción de sus Tablas 4, 5, 7 y 8 y de los umbrales que dibujan, pendiente de que Pablo la verifique contra el PDF.

### Cuadernos

Resumen del informe de la revisión de los cuadernos (12/10):

- 01, 02, 03 y B00 actualizados a la API de la v0.3 y ejecutados el 12/10; el C00, actualizado sin ejecutar (PyTorch no carga en el PC de Pablo), con un aviso al principio.
- El 02 ya no usa `FAULT_ONSET_TRAIN_CLASSIC` y ya no escribe el CSV B1; su diagnóstico usa `diagnosis_metrics`.
- El escalado del diagnóstico, solo con la clase normal (B00, C00, 02). La macro-F1 sale en las dos variantes (`include_normal` verdadero y falso) mientras no se decida.
- Retardos y resúmenes con `aggregate` y `summary`; contrastes con `baseline=` y Hodges-Lehmann; cronómetros con `cost.measure` y una celda de coste con valores de demostración.
- Las reglas de `docs/reglas_de_medida.md` en el B00 y el C00, con su numeración y sus títulos, de la 1 a la 14 (la 12, no reportar `best_score_`).
- `notebooks/README.md` reescrito.
- En la ronda de correcciones del 12/10, los cinco cuadernos leen el yaml con `tfmfdd.config.load_baseline()` y `config.require`, que se niega con una clave en null. Usan las claves nuevas con valor: el α de los contrastes (antes declarado a mano), y `min_fdr`, la convención del retardo y los métodos de los límites, que pasan a cada llamada con los diccionarios `DETECCION` y `METODOS_PCA` de la primera celda.
- Lo que depende de una clave en null (`INCLUIR_NORMAL`, `COSTE_DEMO`) va en la primera celda como parámetro, y manda el yaml en cuanto la clave tenga valor. `VENTANAS_PRUEBA` (C00) sigue declarado: no tiene clave en el yaml.
- Las búsquedas de guía del B00 y del C00 llevan `error_score="raise"`, con el aviso de `normal_label` si se recodifican las clases.
- 01, 02, 03 y B00 se volvieron a ejecutar tras esas correcciones; el C00 solo se editó. Hay 41 pruebas nuevas en `tests/test_v03_correcciones_cuadernos.py`: leen los cuadernos como JSON, sin ejecutarlos, y comprueban, entre otras cosas, que las reglas que citan existen y tienen los títulos de `docs/reglas_de_medida.md`.
- Resultados afectados: las cifras de kNN y SVM del B00 cambian por el escalado (punto 4); el 03 toma la semilla del yaml (42), así que sus cifras cambian respecto a las del 18/09; los p de B00 y C00 son exactos (punto 3).

### Documentos

- `README.md`: título aprobado, instalación por etiqueta, entorno de Windows, datos, ejemplo con su salida real, pruebas y flujo de la verificación. Sin la cifra anulada de la calibración (`docs/decisiones.md`, 16/09) ni la "verificación" con los fallos 3, 9 y 15.
- `docs/reglas_de_medida.md`: al día con la v0.3; reglas nuevas 12 (selección sin mirar la prueba), 13 (verificación frente a Yin y prerregistro) y 14 (coste y robustez).
- `docs/decisiones.md`: anotadas como superadas tres filas, y anotadas las decisiones 15 y 16 del 04/10; cómo se registra la fila de la huella de V1 y dónde están las decisiones pendientes.
- `docs/entorno.md` y `docs/verificacion_yin.md` (nuevos).

### Empaquetado

- `pyproject.toml`: versión 0.3.0; `license = "MIT"` con `license-files = ["LICENSE"]` (la tabla `{text = "MIT"}` está en desuso y setuptools dejará de construirla a partir del 18/02/2027), con `setuptools>=77`; así un `LICENSE.zip` en la raíz ya no entra en la rueda. `psutil>=5.9` en las dependencias (lo usa `cost`). `package-data` para `tfmfdd/configs/*.yaml`.
- `scikit-learn>=1.6` (antes 1.3): una prueba y la receta del OE2 de `ablation.block_ids` usan `GroupKFold(shuffle=True)`, que existe desde la 1.6. Los demás mínimos se mantienen: nada de lo que usa el código pide más.
- `requirements-probado.txt` (nuevo): las versiones exactas con que pasaron las pruebas, en el Python global de Pablo. El `.venv` del repositorio tiene otras (`docs/entorno.md`).

### Pruebas

Las 31 de la v0.2 y 612 nuevas, en `tests/test_v03_*.py`: datos (70), monitor (38), métricas (52), contrastes (41), coste y robustez (38), experimentos (61), ablaciones (40) y estadística (56), y las de la ronda de correcciones, en `tests/test_v03_correcciones_*.py`: monitor (19), datos (28), experimentos (43), coste y robustez (10), estadística (35), ablaciones (8), cuadernos (41) y los últimos arreglos de V1 (32). De las antiguas se cambiaron cuatro, porque probaban lo que cambió: dos declaran ahora la calibración en muestra que hacían sin decirlo (`.fit(X, calibration="in_sample")`), una añade la columna `detected_at_chance` a su tabla sintética, y la que fijaba `FAULT_ONSET_TRAIN_CLASSIC = 20` (tautológica) comprueba ahora que la constante falla y que `fault_onset("train", "classic")` es `None`. En la ronda de correcciones se ajustaron diez de las `test_v03_*` por la misma razón: una de datos (el entero de numpy ahora es un error), dos de experimentos (el aviso del yaml y los argumentos de git), una de contrastes y cuatro de estadística (el veredicto sin controles y `unit=`) y dos de ablaciones (la definición circular del bootstrap y los mensajes de `split_runs`).

Ejecutadas el 12/10/2026 con el Python global (`requirements-probado.txt`), `python -m pytest -q -p no:cacheprovider` desde la raíz, sobre una copia con todo unido (también la ronda de correcciones de los cuadernos):

- con `TFM_CLASSIC_DIR` y `TFM_RIETH_DIR` definidas: `643 passed`;
- sin ellas: `633 passed, 10 skipped` (las 10 que leen datos reales).

Esas cifras son de Windows. **Segundo entorno: Linux**, comprobado el 12/10 por una revisión independiente (la sesión de chat de Pablo, no reproducida aquí), con Python 3.13.16, numpy 2.5.3, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1, pyarrow 25.0.1, pytest 9.1.1 y psutil 7.2.2, sobre los ficheros del árbol de trabajo: `637 passed, 1 failed, 5 skipped` (4 sin los Parquet de Rieth y 1 porque su copia no era un repositorio git). El fallo era el pico de memoria de `cost` en Linux (ver "Después de la revisión independiente"); con el arreglo, `638 passed`. Esa revisión comprobó además que sus CSV de A0, A1 y V1 `--solo-limites` difieren de los versionados como mucho 5e-14 y 1,6e-12, que los límites de Yin calculados desde cero con numpy y scipy, sin `tfmfdd`, coinciden con `V1_limites_d00.csv`, que el DPCA pone el salto de un escalón sintético en el índice 160 con 0, 1 y 2 retardos, que V1 no abre ningún `_te.dat` sin argumentos, con `--huella` ni con `--solo-limites` (vigilado con un `sys.addaudithook` sobre "open"), y que el Wilcoxon exacto, Hodges-Lehmann y Holm coinciden con cálculos propios.

## 22 de septiembre de 2026 (antes de la v0.3)

Resultado de la revisión celda por celda del cuaderno 01 y del paquete. Todo lo que
sigue está explicado, con su motivo, en la última sección del cuaderno 01
(«Registro de cambios») y en `docs/decisiones.md`. Este fichero dice qué tocar y en
qué orden.

### Cómo aplicar

1. Descomprimir este zip **sobre** la raíz del repositorio, sobrescribiendo. No trae
   `data/`, `.venv/` ni `.git/`.
2. `pip install -e .` (hay una dependencia nueva: `pyyaml`, para que los scripts lean
   `configs/baseline.yaml`).
3. `pytest -q` → deben pasar 31 pruebas (20 anteriores + 11 nuevas en
   `tests/test_correcciones_2026_09.py`).
4. Abrir `notebooks/01_primeros_pasos.ipynb` y ejecutarlo completo (*Run All*). Las
   celdas modificadas o nuevas tienen las salidas borradas a propósito: no se
   fabricaron aquí porque los datos no viajan en el zip. Lo mismo con el `02`, cuyo
   conjunto de entrenamiento cambió. El `03` conserva sus salidas.
5. Leer el diff completo antes de hacer commit. Cada cambio hay que poder
   defenderlo con las propias palabras.
6. `python experiments/A0_calibracion_limites.py` y
   `python experiments/A1_pca_baseline.py` para regenerar los CSV con las columnas
   nuevas. La cifra del experimento de calibración que va a la cuartilla y a la
   memoria es la de `results/summary/A0_calibracion_limites.csv`, no ninguna anterior.
   *(Superado: el A0 del TEP clásico es desarrollo, no resultado; las ablaciones van
   sobre Rieth, memoria, párrafo 367.)*
7. Commit y etiqueta nueva (`v0.3`): los compañeros instalan por etiqueta, y las
   funciones de métricas cambiaron de salida.

### Qué cambió y por qué

#### Paquete `tfmfdd`

- `data.py`: `values(df, columns=None)` permite elegir un subconjunto de variables por
  nombre; `YIN_VARS` son las 33 de Yin et al. (2012), necesarias para que la
  verificación contra sus tablas sea comparable; `FAULT_ONSET_TRAIN_CLASSIC = 20`
  (Russell, Chiang y Braatz, 2000: el fallo entra tras 1 hora en los ficheros de
  entrenamiento; pendiente de contrastar con Chiang et al., 2001). Se corrigió la
  docstring de la transposición: el error no es silencioso, aparece en `score`.
  *(Superado en la v0.3: `FAULT_ONSET_TRAIN_CLASSIC = 20` era falso y se retiró; ver
  arriba.)*
- `pca.py`: la docstring de `fit` ya no cita cifras (12,5 % / 2,3 % con 17
  componentes, desactualizadas y sin configuración); remite al script A0 y aclara que
  el efecto solo existe en los límites del SPE calibrados con datos.
- `metrics.py`: `stratified_fdr` (FDR por mitades, partición fijada a priori),
  `detected_at_chance` en `evaluate_run` (racha con FDR < 0,10), y `aggregate` agrega
  las columnas nuevas. **Cambio de salida**: los CSV antiguos no las tienen.
- `stats.py`: `compare_methods` empareja por fallo y por simulación (antes, con
  varios fallos en la tabla, los índices se duplicaban y los pares se desalineaban
  sin avisar); `paired_test` usa `zero_method="zsplit"` en Wilcoxon porque las
  métricas acotadas producen muchas diferencias nulas.

#### Experimentos

- `experiments/A0_calibracion_limites.py` (nuevo): el experimento de calibración
  **sin confundido**. Los dos modelos se ajustan con `X_fit`; solo cambia de dónde
  sale el límite. Escribe la configuración completa en el CSV. Admite `--yin-vars`.
- `experiments/A1_pca_baseline.py`: lee los valores por defecto de
  `configs/baseline.yaml` (antes usaba 0,90 de varianza mientras el yaml decía
  0,85). Un argumento de línea de comandos sigue sobrescribiendo para sensibilidad.

#### Cuadernos

- `01_primeros_pasos.ipynb`: corrección de la sección 7 (confundido), figura de
  sedimentación con Kaiser y corte al 85 %, lectura de la tabla de 21 fallos en
  cuatro patrones, caso de estudio del fallo 5 (carta, tasas por bloque, FDR
  estratificada, contraste exploratorio con su advertencia), vocabulario de
  excedencia / alarma confirmada / fallo, nota sobre contribuciones (solo SPE,
  aislamiento ≠ diagnóstico), tabla de funciones actualizada y registro de cambios.
- `02_arranque_diagnostico.ipynb`: descarta las 20 primeras muestras de cada
  `dXX.dat` al etiquetar *(superado en la v0.3: no hay que descartarlas; el fallo
  está activo desde la primera fila)* y explica por qué la validación es por simulación y no por
  muestra. Salidas borradas: hay que regenerarlas. El CSV que escribe es una prueba
  de humo de este repositorio, no un resultado del bloque B.
- `03_arranque_deeplearning.ipynb`: solo texto: la sección 5 ya tenía el diseño
  correcto, y se añade el precedente de Lyu et al. (2026) y las columnas nuevas.

#### Documentos

- `docs/decisiones.md`: ocho filas nuevas con fecha 2026-09-22.
- `results/summary/README.md`: descripción de las columnas nuevas.
- `README.md` y cuadernos: español neutro, con ustedes (había formas de vosotros).
- `requirements.txt` y `pyproject.toml`: `pyyaml`.

### Pendiente que no se puede hacer sin los datos

- Ejecutar los cuadernos y los dos scripts y **anotar las cifras** con su
  configuración. La cifra de la cuartilla sale de A0. *(Superado: ver la nota del
  paso 6 de "Cómo aplicar".)*
- Transcribir la tabla de referencia de Yin et al. (2012) y correr la verificación en
  modo Yin (`--yin-vars`, 17 componentes, límite de Jackson, FAR sobre las muestras
  161–960 de `d00_te`): es el 5.1.1 de la primera entrega y hoy no existe.
  *(Superado en la v0.3: la configuración de Yin es la de `configs/yin2012.yaml`, con
  33 variables, 9 componentes en el PCA y 17 en el DPCA y la regla T² o SPE, y la
  verificación es `experiments/V1_verificacion_yin.py`; ver `docs/verificacion_yin.md`.)*
- Validar la brecha de persistencia: debe salir grande en los fallos que la
  literatura describe como compensados por el control y cerca de cero en los
  escalones que persisten (1, 2, 6, 7). Si sale desordenada, la métrica no mide lo que
  dice y hay que decirlo.
- Acordar con el equipo la diferencia mínima relevante para los contrastes (propuesta:
  2 puntos porcentuales en FDR/FAR, 1 muestra en retardo) y dejarla en
  `docs/decisiones.md`.
