# Priorización de revisión de declaraciones de emisiones (RETC)

Gian del Valle · Vasco Ordóñez
Machine Learning y Business Intelligence (4242012) · Universidad de Concepción · 2026-II

> **Estado (v0.4.1, 02-12-2026):** ETL (con reglas en `reglas.yaml`), tabla fuente-año,
> controles, comparación de modelos, autoencoder y prototipo del simulador listos. Capa de
> decisión (mochila) y app final en desarrollo (ver [Historial de versiones](#10-historial-de-versiones)).

---

## 1. Problema y solución

Cada año, los establecimientos industriales declaran sus emisiones al aire por fuente (calderas,
hornos, grupos electrógenos) en el sistema RUEA. El Ministerio del Medio Ambiente (MMA) valida esas
cifras antes de publicarlas en el RETC y, cuando una declaración no es confiable según sus reglas de
detección de *outliers*, la **corrige**: en el 99% de los casos la emisión declarada se omite y
queda en 0 t.

Cerca de **1 de cada 10 fuentes** se corrige cada año, y esas fuentes concentran el **91% del CO₂
declarado** por el sistema RUEA en 2024. Hoy la empresa se entera después de declarar.

**¿Por qué importa para la empresa?** Una corrección no es una multa, pero indica que el dato
declarado no es confiable, y esos mismos datos tienen consecuencias:

- La lista de establecimientos que deben reportar para el impuesto verde se construye con las
  emisiones declaradas bajo el DS 138/2005; la obligación aplica desde 50 t/año de MP o 12.500
  t/año de CO₂ (Res. Ex. SMA N° 2.424/2024).
- La Ley 21.455 (Marco de Cambio Climático) obliga a los establecimientos que declaran en el RETC a
  declarar también sus emisiones de gases de efecto invernadero.
- La Superintendencia del Medio Ambiente (SMA) persigue la información que no refleja la realidad:
  en octubre de 2026 formuló cargos gravísimos a ENAP Refinerías por reportes de SO₂, con multas
  potenciales de hasta 22.000 UTA (Emol, 2026). En enero de 2026 notificó a 60 establecimientos
  por incumplimientos en sus reportes de impuesto verde (Reporte Minero, 2026).
- El RETC es público: un dato corregido queda a la vista.

**Solución propuesta:** una herramienta para que la empresa (o la consultora que la asesora)
revise su declaración **antes de enviarla**: (1) estima la probabilidad de que cada fuente sea
corregida, usando solo información que la empresa ya tiene, (2) explica qué variable empuja el
riesgo y cómo cambia si se corrige un valor, y (3) prioriza qué fuentes revisar con horas de
análisis limitadas.

## 2. Datos

**Fuente:** MMA, RETC, conjunto *Emisiones al aire de fuentes puntuales*, años 2019 a 2025. Un
archivo por año, con formatos y nombres de columnas distintos.

| Año | Archivo | Formato | Versión MMA | Filas |
|---|---|---|---|---|
| 2019 | `ruea-efp-2019-ckan.csv` | CSV (`;`, coma decimal) | — | 183.819 |
| 2020 | `ruea-efp-2020-ckan.csv` | CSV (`;`, coma decimal, `-` como nulo) | — | 217.609 |
| 2021 | `ruea-efp-2021-ckan.xlsx` | XLSX | — | 219.513 |
| 2022 | `ckan_ruea_2022_v2026 (2).xlsx` | XLSX | — | 258.901 |
| 2023 | `ckan_fp_2023_da.xlsx` | XLSX, hojas `Resumen` y `Data` | 4.0 (20-08-2026) | 339.543 |
| 2024 | `ckan_fp_2024_da.xlsx` | XLSX, hojas `Resumen` y `Data` | 2.0 (20-08-2026) | 348.274 |
| 2025 | `ckan_fp_2025_da.xlsx` | XLSX, hojas `Resumen` y `Data` | 1.0 (01-10-2026) | 340.799 |

El detalle (tamaño y *hash* SHA-256 de cada archivo) está en [`data/manifest.csv`](data/manifest.csv).

**Unidad de análisis:** una fila del archivo es establecimiento × fuente × contaminante. El modelo
trabaja a nivel **fuente-año**, porque el 97% de las filas de una fuente corregida cambian juntas.

**Etiqueta** (solo 2023 a 2025, los años con emisión validada `emision_retc`):

- Una fila está corregida si su origen es RUEA y `emision_retc < emision_total · (1 − 10⁻⁶)`.
- Una fuente-año está corregida si alguna de sus filas lo está.
- Las filas de origen normativo (DS N°63 de impuestos verdes, DS N°13/2011 de termoeléctricas y
  DS N°28/2013) no cuentan: son reemplazos por mediciones, no correcciones.

| Año | Fuentes | Corregidas | Tasa |
|---|---|---|---|
| 2023 | 30.519 | 3.174 | 10,4% |
| 2024 | 31.340 | 2.965 | 9,5% |
| 2025 | 30.813 | 2.805 | 9,1% |

Según el diccionario de los archivos, el MMA corrige por tres reglas: inconsistencia entre materia
procesada y combustible (*outlier* de procesos), consumo mayor al posible operando 24/7/365
(*outlier* de consumos) y desvío de la tendencia histórica o *outlier* en un DBSCAN (*outlier* de
tendencias).

## 3. Pipeline y decisiones

```
python pipeline.py            # ETL -> tabla fuente-año -> controles (≈ 3,5 min)
```

| Paso | Script | Qué hace | Salida |
|---|---|---|---|
| ETL | `src/etl.py` + `reglas.yaml` | Lee cada archivo, detecta su esquema con las reglas de `reglas.yaml`, lo lleva al esquema común y registra cada limpieza | `data/processed/emisiones_<año>.parquet`, `data/manifest.csv`, `reports/etl_log.csv` |
| Variables | `src/features.py` | Construye la etiqueta y las variables por fuente-año, sin información futura | `data/processed/fuente_anio.parquet` |
| Controles | `src/checks.py` | Verifica esquema, llaves únicas, rango de la tasa de corrección y ausencia de fuga | mensaje OK o error |

### Decisiones técnicas y metodológicas

| # | Decisión | Justificación |
|---|---|---|
| D1 | Unidad de predicción: fuente-año | El 97% de las filas de una fuente corregida cambian juntas; la revisión se hace por fuente o establecimiento, no por contaminante. |
| D2 | Etiqueta: origen RUEA y emisión RETC menor que la declarada | Es lo que el MMA cambia; se usa tolerancia relativa 10⁻⁶ para no contar diferencias de redondeo. |
| D3 | Excluir filas de origen normativo de la etiqueta | Son reemplazos por mediciones (impuestos verdes, termoeléctricas), no correcciones a la declaración. |
| D4 | Esquema común con detección automática del formato | Los 7 archivos tienen 4 esquemas distintos; detectar por columnas permite agregar un año sin tocar el código. |
| D5 | Contaminantes con nombre canónico en inglés | 2019–2021 vienen en español y desde 2022 en inglés; se mapean las 16 grafías en español (15 contaminantes). |
| D6 | Unificar categorías renombradas | Regiones con nombre distinto entre años, subtipos de grupo electrógeno que solo existen en 2022 y un error de tipeo ("Horno Rotarorio"); además, grafías que solo difieren en tildes se unen en la más frecuente. |
| D7 | Descartar de la tabla fuente-año las filas de 2022 sin código de fuente (52.386, 20% del año) | Sin código no se pueden enlazar con otros años. Se conservan en el parquet del ETL. |
| D8 | Coordenadas fuera de Chile se dejan nulas | 28 a 97 filas por año; no afectan la etiqueta. |
| D9 | Variables solo con información disponible al declarar | Declaración del año y años anteriores. Nunca la emisión validada del mismo año (`src/checks.py` lo verifica). |
| D10 | Separación temporal: entrenar con 2024, probar con 2025 | La variable "corregida el año anterior" necesita un año previo con etiqueta, que 2023 no tiene. 2023 se usa como historial y como chequeo sin esa variable. *Por validar con el profesor.* |
| D11 | No versionar los archivos crudos; sí el manifiesto y los parquet procesados | Los crudos pesan hasta 118 MB (GitHub acepta máximo 100 MB por archivo). El SHA-256 del manifiesto permite verificar que se usó la misma versión. |
| D12 | El archivo 2025 estaba duplicado en la carpeta; se usa uno | Ambas copias tienen el mismo SHA-256. |
| D13 | Usuario principal: la empresa que declara (o su consultora), no el MMA | El modelo aprende las reglas del MMA; al MMA, que ya las aplica, le aporta poco, pero a la empresa le permite anticiparse (sección 1). Todas las variables son información que la empresa ya tiene. |
| D14 | Elegir el mejor modelo por la validación cruzada de 2024, no por la prueba de 2025 | Usar la prueba para elegir sería ajustar a los datos de prueba. |
| D15 | Métrica principal: precisión promedio (AP), no exactitud | Solo ~9% de las fuentes se corrige; un modelo que nunca predice corrección acierta 91% y no sirve. |
| D16 | Un solo modelo (boosting) para todas las fuentes, en vez de MLP para establecimientos nuevos | La ventaja del MLP apareció en la prueba 2025, pero no se repitió entre 2023 y 2024. |
| D17 | Agregar el puntaje del autoencoder como variable del boosting | Mejora la validación cruzada de 2024 (criterio fijado de antemano) en 4 de 5 particiones; además aprovecha 2019–2022, que no tienen etiqueta. |
| D18 | Reglas de lectura en `reglas.yaml`, fuera del código | Esquemas de columnas, sinónimos, nombres de contaminantes, regiones y tipos de fuente cambian entre años; se editan sin tocar Python. Los sinónimos permiten leer planillas con encabezados distintos. Se verificó que los 7 años producen exactamente los mismos parquet que antes del cambio. |

### Variables (36)

- **Del año (declaración):** tipo de fuente, combustible principal, rubro, región; emisión
  declarada por contaminante en escala logarítmica (CO₂, CO, NOx, SO₂, MP, MP10, MP2,5, benceno,
  metano); razones entre contaminantes y CO₂; peso de las emisiones de procesos y del combustible
  secundario; número de contaminantes; tamaño del establecimiento y peso de la fuente en él.
- **Historial (solo años anteriores):** presencia el año anterior, años previos en el registro,
  fuente nueva, corregida el año anterior, correcciones acumuladas, establecimiento corregido el
  año anterior, cambio del CO₂ declarado respecto del año anterior, desvío respecto de su mediana
  histórica y cambio de combustible.

## 4. Arquitectura BI/BA

```mermaid
flowchart LR
    A["Portal RETC (MMA)<br/>archivos anuales"] --> B["ETL<br/>src/etl.py + config.toml<br/>+ reglas.yaml"]
    B --> C[("Parquet por año<br/>manifiesto + bitácora")]
    C --> D["Tabla fuente-año<br/>src/features.py"]
    D --> E["Controles<br/>src/checks.py"]
    C --> AE["Autoencoder<br/>src/autoencoder.py<br/>rareza sin etiqueta"]
    D --> F["Modelos<br/>logística · RF · boosting · MLP"]
    AE --> F
    F --> S["Simulador<br/>src/simulador.py<br/>riesgo · SHAP · qué pasa si"]
    F --> G["Decisión<br/>mochila con capacidad"]
    S --> H["Streamlit<br/>presentación + dashboard"]
    G --> H
```

Listo: A a F, autoencoder y simulador (con un prototipo en Streamlit). En desarrollo: G y la app
final H.

## 5. Modelos y validación

```
python src/models.py     # ajuste y comparación (≈ 10 min con 2 núcleos)
python src/evaluar.py    # desempeño por segmentos
python src/confirmar_mlp.py   # repite la comparación en establecimientos nuevos, 2023 -> 2024
```

Entrenamiento: 31.340 fuentes de 2024 (9,5% corregidas). Ajuste de hiperparámetros con
validación cruzada de 5 particiones agrupada por establecimiento y búsqueda aleatoria de 12
combinaciones por modelo. Prueba: 30.813 fuentes de 2025 (9,1% corregidas), usada una sola vez.

| Modelo | AP validación cruzada 2024 | AP prueba 2025 | AUC | Precisión en las 1.000 de mayor riesgo |
|---|---|---|---|---|
| **Gradient boosting** (elegido) | 0,912 ± 0,011 | **0,895** | 0,988 | 96,7% |
| Random forest | 0,896 ± 0,007 | 0,890 | 0,986 | 97,4% |
| Red neuronal MLP | 0,881 ± 0,006 | 0,866 | 0,983 | 96,9% |
| Regresión logística | 0,808 ± 0,011 | 0,863 | 0,977 | 97,2% |
| Regla: corregida el año anterior | — | 0,528 | 0,808 | 72,0% |
| Regla: más CO₂ declarado primero | — | 0,504 | 0,922 | 55,2% |
| Dummy (azar) | 0,095 | 0,091 | 0,500 | 9,5% |

Detalle en [`reports/scoreboard.csv`](reports/scoreboard.csv) y curvas en
[`reports/pr_curvas.png`](reports/pr_curvas.png).

**Hallazgos:**

1. **Los modelos duplican a las reglas simples** (AP 0,87–0,90 contra 0,50–0,53).
2. **El resultado es alto, pero no por fuga.** Se valida en el tiempo, igual que se usaría, y sin
   el historial de etiquetas el boosting obtiene AP 0,872 (2023→2024) y 0,876 (2024→2025), así que
   es estable entre años ([`reports/chequeo_2023_2024.csv`](reports/chequeo_2023_2024.csv)). La
   explicación es que la etiqueta la generan reglas del MMA sobre los datos declarados, y el modelo
   las aprende: se apoya en las razones entre contaminantes (NOx/CO₂, CO/CO₂), coherentes con la
   regla de *outlier* de procesos, y en el historial, coherente con la de tendencias.
3. **La ventaja del MLP en establecimientos nuevos no se confirmó.** En la prueba 2025, en las
   2.669 fuentes de establecimientos que no estaban en 2024, el MLP obtuvo AP 0,870 contra 0,812
   del boosting ([`reports/segmentos.csv`](reports/segmentos.csv)). Como ese dato viene de la
   prueba, se repitió la comparación entrenando con 2023 y midiendo en los establecimientos nuevos
   de 2024: ahí el boosting gana (0,740 contra 0,698 del MLP)
   ([`reports/confirmacion_mlp.csv`](reports/confirmacion_mlp.csv)). Conclusión: se usa el
   boosting para todas las fuentes (D16). El random forest es el más débil en establecimientos
   nuevos en ambos pares de años (0,685 y 0,709).

### Autoencoder: deep learning sin etiqueta

```
python src/autoencoder.py
```

Una red neuronal (MLP 32-8-32) aprende a reconstruir la declaración de una fuente (emisiones por
contaminante, relaciones entre ellos, tipo de fuente y combustible). Lo típico se reconstruye
bien; lo raro, mal. El error de reconstrucción es un puntaje de **rareza**, y como no usa la
etiqueta puede entrenarse con los años sin validación del MMA.

| Prueba | Resultado |
|---|---|
| Ventana de entrenamiento (elegida con 2024) | 2019–2023: AP 0,439 · 2021–2023: 0,408 · 2022–2023: 0,396. Más años sin etiqueta, mejor detector. |
| Puntaje solo, prueba 2025 | AP 0,435, casi 5 veces el azar (0,091), sin haber visto nunca una etiqueta |
| Boosting + puntaje como variable | AP validación cruzada 2024: 0,9123 → 0,9166 (mejora en 4 de 5 particiones); prueba 2025: 0,8951 → 0,8992 |

**Modelo final: gradient boosting + autoencoder** (D17). Detalle en
[`reports/autoencoder.csv`](reports/autoencoder.csv).

## 6. Simulador y decisión

### Simulador "Revisa tu declaración" (prototipo)

```
python src/simulador.py          # ejemplos en consola
streamlit run app/simulador.py   # prototipo interactivo
```

Para una fuente, el simulador muestra:

- **Riesgo de corrección** según el modelo final.
- **Rareza** frente a fuentes del mismo tipo (autoencoder).
- **Qué empuja el riesgo:** valores SHAP por permutaciones, en unidades que entiende la empresa.
- **Comparación con fuentes parecidas:** mismo tipo y combustible, con sus valores típicos y
  percentiles (CO₂, NOx/CO₂, CO/CO₂, MP/CO₂, peso de procesos).
- **¿Qué pasa si…?:** la empresa cambia un valor y el simulador rehace todas las variables
  derivadas (relaciones, cambio respecto del año anterior, peso en el establecimiento, rareza)
  y recalcula el riesgo. Incluye un botón de error de unidades (×1.000 / ÷1.000).

Ejemplo: una caldera de agua caliente a diésel que declara 15 t/año de CO₂ tiene riesgo 0%. Si la
misma declaración se hubiera ingresado ×1.000 (un error típico de kg a t), el riesgo sube a 100%.

### Capa de decisión

*En desarrollo.* Selección de fuentes a revisar con horas de análisis limitadas (problema de la
mochila), comparación de políticas y valor del modelo frente a reglas simples.

## 7. Usuarios y riesgos de datos

*Borrador.*

**Usuarios potenciales**
- **Principal:** la empresa que declara, o la consultora ambiental que la asesora. Antes de
  enviar su declaración anual, ve qué fuentes tienen riesgo de ser corregidas y por qué.
- **Secundario:** el analista del MMA o la SMA, para priorizar revisiones.

**Riesgos de datos y cómo se manejan**

| Riesgo | Manejo |
|---|---|
| La etiqueta es un *proxy*: refleja reglas internas del MMA, no una solicitud formal de corrección | Se declara explícitamente; las conclusiones se formulan como "riesgo de ser corregida". |
| Los archivos cambian de versión (2023 va en la v4) | Manifiesto con versión, fecha de extracción y SHA-256. |
| Fuga de información futura | Variables solo con información previa; separación temporal; control automático. |
| El MMA puede cambiar sus reglas | Reentrenar cada año con el pipeline; monitorear la tasa de corrección. |
| Fuentes nuevas sin historial | Se evalúan por separado; el modelo se apoya en tipo, combustible y tamaño. |
| Un score de riesgo no es una acusación (los datos identifican a empresas) | El dashboard muestra riesgo y motivo, no "infractores". |
| Uso indebido: ajustar datos hasta "pasar" la validación | La herramienta se presenta para detectar errores en la declaración, no para evitar la fiscalización; el simulador muestra el motivo del riesgo, no cómo ocultarlo. |

## 8. Mantenibilidad

Para agregar un año:

1. Descargar el archivo del portal RETC y dejarlo en `data/raw/`.
2. Agregar un bloque `[[archivos]]` en `config.toml`.
3. Correr `python pipeline.py --anios <año>`: procesa solo ese año y reconstruye la tabla y los
   controles (≈ 1,5 min).

El ETL detecta el esquema por las columnas, según `reglas.yaml`. Si el MMA publica un formato
nuevo, el ETL se detiene con un error que indica las columnas que faltan, en vez de producir datos
incorrectos; basta con agregar el esquema, o los sinónimos, en `reglas.yaml`.

## 9. Cómo correrlo

```
pip install -r requirements.txt
python pipeline.py        # datos: ETL, tabla fuente-año y controles
python src/models.py      # modelos: ajuste, comparación y scores 2025 (≈ 10–15 min)
python src/evaluar.py     # desempeño por segmentos
python src/autoencoder.py # puntaje de rareza y modelo final (usa lo que dejó models.py)
streamlit run app/simulador.py
```

El orden importa: `models.py` necesita `data/processed/fuente_anio.parquet` (lo genera
`pipeline.py`) y `autoencoder.py` necesita el boosting y los scores que deja `models.py`. Con la
semilla fija (42) los resultados deberían coincidir con los de la sección 5, salvo diferencias
mínimas por versión de librerías o número de núcleos.

Los archivos crudos no están en el repositorio (D11): hay que dejarlos en `data/raw/` con los
nombres de `config.toml`.

## 10. Historial de versiones

| Versión | Fecha | Cambios |
|---|---|---|
| v0.1 | 15-10-2026 | Avance: ETL inicial 2019–2024, definición de la etiqueta, análisis descriptivo y propuesta metodológica. |
| v0.2 | 29-11-2026 | ETL reproducible configurado por `config.toml` con detección de esquema, manifiesto con SHA-256 y bitácora de limpieza; se incorpora 2025; tabla fuente-año con 36 variables sin fuga; controles automáticos; decisiones D1–D12. Corrección al avance: el 87% de corrección corresponde a la categoría genérica "Horno", no a "Horno Proceso" (0% en 2024). |
| v0.3 | 29-11-2026 | Nuevo enfoque: la empresa que declara como usuaria principal (D13), con la justificación del impacto regulatorio. Comparación de modelos (`src/models.py`): dos reglas, dummy, logística, random forest, boosting y MLP con separación temporal; elegido el boosting (D14, D15). Evaluación por segmentos (`src/evaluar.py`) y confirmación entre años (`src/confirmar_mlp.py`): la ventaja del MLP en establecimientos nuevos no se repite, así que se usa el boosting para todo (D16). |
| v0.4 | 29-11-2026 | Autoencoder (`src/autoencoder.py`) entrenado con 2019–2023 sin etiqueta: detecta correcciones solo (AP 0,435) y mejora al boosting como variable; modelo final boosting + autoencoder (D17). Simulador (`src/simulador.py`): riesgo, rareza, SHAP, comparación con fuentes parecidas y "¿qué pasa si…?", con prototipo en Streamlit (`app/simulador.py`). |
| v0.4.1 | 02-12-2026 | Reglas de lectura del ETL en `reglas.yaml` (D18), con sinónimos de columnas para planillas con encabezados distintos; se verificó que los parquet no cambian. `src/features.py` separado en pasos (agregar por fuente-año e historial) para poder procesar una declaración nueva; la tabla fuente-año sale idéntica. |

## Referencias

- Emol (26-10-2026). *SMA formula cargos "gravísimos" contra Enap por entrega de información
  falsa: arriesga multas por más de US$19 millones*.
- Ley N° 21.455 (2022), Ley Marco de Cambio Climático, artículo 41.
- Reporte Minero (23-01-2026). *SMA notifica a 60 establecimientos por incumplimientos en Reporte
  de Impuesto Verde*.
- Superintendencia del Medio Ambiente (2024). Resolución Exenta N° 2.424, programa de fiscalización
  del impuesto verde 2025. Diario Oficial, 11-01-2025.
- Ministerio del Medio Ambiente (2026). *Registro de Emisiones y Transferencias de Contaminantes
  (RETC): emisiones al aire de fuentes puntuales, 2019–2025*. Versiones según `data/manifest.csv`.
- Elmachtoub, A. N. y Grigas, P. (2022). Smart "Predict, then Optimize". *Management Science*,
  68(1), 9–26.
- James, G., Witten, D., Hastie, T., Tibshirani, R. y Taylor, J. (2023). *An Introduction to
  Statistical Learning with Applications in Python*. Springer.
- Kaufman, S., Rosset, S., Perlich, C. y Stitelman, O. (2012). Leakage in data mining:
  formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4).
- Molnar, C. (2022). *Interpretable Machine Learning* (2.ª ed.).
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine
  Learning Research*, 12, 2825–2830.
