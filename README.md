# Priorización de revisión de declaraciones de emisiones (RETC)

Gian del Valle · Vasco Ordóñez
Machine Learning y Business Intelligence (4242012) · Universidad de Concepción · 2026-II

> **Estado (v0.5, 02-12-2026):** todo el código está en un solo archivo, `trabajo_ml.py`: ETL
> (con las reglas de lectura en su sección 1), tabla fuente-año, controles, comparación de
> modelos, autoencoder, evaluación (incluida la robustez con varias semillas) y simulador. Capa
> de decisión (mochila) y app final en desarrollo (ver [Historial de versiones](#10-historial-de-versiones)).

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

El detalle (tamaño, *hash* SHA-256 y esquema detectado de cada archivo) está en
[`data/manifest.csv`](data/manifest.csv).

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

Todo el código está en `trabajo_ml.py`, separado en secciones (`# %%`, se pueden correr como
celdas en VS Code). Cada comando revisa que exista lo que deja el paso anterior y muestra cuánto
tardó.

| Paso | Comando | Sección de `trabajo_ml.py` | Qué hace | Salida |
|---|---|---|---|---|
| ETL | `datos` | 1. Reglas de lectura · 2. ETL | Encuentra los archivos de `data/raw/` (año desde los datos, duplicados por SHA-256), detecta su esquema con las reglas de la sección 1, los lleva al esquema común y registra cada limpieza | `data/processed/emisiones_<año>.parquet`, `data/manifest.csv`, `reports/etl_log.csv` |
| Variables | `datos` | 3. Tabla fuente-año | Construye la etiqueta y las variables por fuente-año, sin información futura | `data/processed/fuente_anio.parquet` |
| Controles | `datos` | 4. Controles | Verifica esquema, llaves únicas, rango de la tasa de corrección y ausencia de fuga | mensaje OK o error |
| Modelos | `modelos` | 5. Modelos | Compara reglas, dummy, logística, random forest, boosting y MLP; contrasta con los resultados esperados | `reports/scoreboard.csv`, `reports/contraste.csv`, `models/*.joblib` |
| Autoencoder | `autoencoder` | 6. Autoencoder | Puntaje de rareza sin etiqueta y modelo final | `models/modelo_final.joblib`, `reports/autoencoder.csv` |
| Evaluación | `evaluar` | 7. Evaluación | Segmentos, confirmación del MLP y robustez con 5 semillas | `reports/segmentos.csv`, `reports/confirmacion_mlp.csv`, `reports/robustez_semillas.csv` |
| Simulador | `simulador` | 8. Simulador | Ejemplos en consola | — |

### Decisiones técnicas y metodológicas

| # | Decisión | Justificación |
|---|---|---|
| D1 | Unidad de predicción: fuente-año | El 97% de las filas de una fuente corregida cambian juntas; la revisión se hace por fuente o establecimiento, no por contaminante. |
| D2 | Etiqueta: origen RUEA y emisión RETC menor que la declarada | Es lo que el MMA cambia; se usa tolerancia relativa 10⁻⁶ para no contar diferencias de redondeo. |
| D3 | Excluir filas de origen normativo de la etiqueta | Son reemplazos por mediciones (impuestos verdes, termoeléctricas), no correcciones a la declaración. |
| D4 | Esquema común con detección automática del formato | Los 7 archivos tienen 4 esquemas distintos; detectar por columnas, con las reglas de la sección 1 de `trabajo_ml.py`, permite agregar un año sin tocar el resto del código. |
| D5 | Contaminantes con nombre canónico en inglés | 2019–2021 vienen en español y desde 2022 en inglés; se mapean las 16 grafías en español (15 contaminantes). |
| D6 | Unificar categorías renombradas | Regiones con nombre distinto entre años, subtipos de grupo electrógeno que solo existen en 2022 y un error de tipeo ("Horno Rotarorio"); además, grafías que solo difieren en tildes se unen en la más frecuente. |
| D7 | Descartar de la tabla fuente-año las filas de 2022 sin código de fuente (52.386, 20% del año) | Sin código no se pueden enlazar con otros años. Se conservan en el parquet del ETL. |
| D8 | Coordenadas fuera de Chile se dejan nulas | 28 a 97 filas por año; no afectan la etiqueta. |
| D9 | Variables solo con información disponible al declarar | Declaración del año y años anteriores. Nunca la emisión validada del mismo año (la sección 4 de `trabajo_ml.py` lo verifica). |
| D10 | Separación temporal: entrenar con 2024, probar con 2025 | La variable "corregida el año anterior" necesita un año previo con etiqueta, que 2023 no tiene. 2023 se usa como historial y como chequeo sin esa variable. *Por validar con el profesor.* |
| D11 | No versionar los archivos crudos; sí el manifiesto y los parquet procesados | Los crudos pesan hasta 118 MB (GitHub acepta máximo 100 MB por archivo). El SHA-256 del manifiesto permite verificar que se usó la misma versión. |
| D12 | El archivo 2025 estaba duplicado en la carpeta; se usa uno | Ambas copias tienen el mismo SHA-256. Desde v0.5 el ETL lo detecta solo y lo registra en la bitácora (`archivo_duplicado`). |
| D13 | Usuario principal: la empresa que declara (o su consultora), no el MMA | El modelo aprende las reglas del MMA; al MMA, que ya las aplica, le aporta poco, pero a la empresa le permite anticiparse (sección 1). Todas las variables son información que la empresa ya tiene. |
| D14 | Elegir el mejor modelo por la validación cruzada de 2024, no por la prueba de 2025 | Usar la prueba para elegir sería ajustar a los datos de prueba. |
| D15 | Métrica principal: precisión promedio (AP), no exactitud | Solo ~9% de las fuentes se corrige; un modelo que nunca predice corrección acierta 91% y no sirve. |
| D16 | Un solo modelo (boosting) para todas las fuentes, en vez de MLP para establecimientos nuevos | La ventaja del MLP apareció en la prueba 2025, pero no se repitió entre 2023 y 2024. |
| D17 | Agregar el puntaje del autoencoder como variable del boosting | Mejora la validación cruzada de 2024 (criterio fijado de antemano) en 4 de 5 particiones; además aprovecha 2019–2022, que no tienen etiqueta. |
| D18 | Reglas de lectura en un bloque de diccionarios al inicio de `trabajo_ml.py` (sección 1), fuera de la lógica | Esquemas de columnas, sinónimos, nombres de contaminantes, regiones y tipos de fuente cambian entre años; se editan ahí sin tocar el resto del código. Los sinónimos permiten leer planillas con encabezados distintos. Se descartó el YAML de v0.4.1 para tener un solo archivo de código y una dependencia menos (`pyyaml`); se verificó que los diccionarios son idénticos a `reglas.yaml` y que los 7 años producen la misma tabla fuente-año, salvo redondeo de máquina (sección 9). |
| D19 | Descubrimiento automático de archivos (reemplaza `config.toml`) | El ETL revisa `data/raw/` y toma el año de cada archivo desde sus datos (la moda de la columna de año), así que el nombre del archivo no importa. Las copias se detectan por SHA-256 y se usa una. El SHA-256 y el año quedan en el manifiesto, para no volver a leer un Excel ya conocido. Si dos archivos distintos son del mismo año, se detiene antes de escribir nada. |
| D20 | Un solo archivo de código, importable | La app (etapa siguiente) importa `trabajo_ml` y reutiliza la misma limpieza, las mismas variables, el autoencoder y el simulador, sin copiar código. Importarlo no lee datos ni entrena. |
| D21 | Robustez con 5 semillas | Las decisiones D14 y D17 no dependen de la semilla. Con 5 semillas (42, 7, 13, 21, 99) y los hiperparámetros ya elegidos, el boosting supera al random forest en AP de validación cruzada en las 5 (0,909 ± 0,003 contra 0,895 ± 0,004), y boosting + autoencoder supera al boosting solo en 4 de 5 (0,911 ± 0,005) y es el mejor en la prueba 2025 en las 5 (0,900 ± 0,002). La ganancia del autoencoder en validación cruzada es chica (+0,002 en promedio), del orden de la variación entre semillas (sección 5). |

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
    A["Portal RETC (MMA)<br/>archivos anuales"] --> B["ETL<br/>trabajo_ml.py §1 reglas<br/>+ §2 ETL"]
    B --> C[("Parquet por año<br/>manifiesto + bitácora")]
    C --> D["Tabla fuente-año<br/>trabajo_ml.py §3"]
    D --> E["Controles<br/>trabajo_ml.py §4"]
    C --> AE["Autoencoder<br/>trabajo_ml.py §6<br/>rareza sin etiqueta"]
    D --> F["Modelos §5 y evaluación §7<br/>logística · RF · boosting · MLP"]
    AE --> F
    F --> S["Simulador<br/>trabajo_ml.py §8<br/>riesgo · SHAP · qué pasa si"]
    F --> G["Decisión<br/>mochila con capacidad"]
    S --> H["Streamlit<br/>presentación + dashboard"]
    G --> H
```

Listo: A a F, autoencoder y simulador. En desarrollo: G y la app final H.

## 5. Modelos y validación

```
python trabajo_ml.py modelos       # ajuste, comparación, contraste y scores 2025
python trabajo_ml.py autoencoder   # rareza y modelo final
python trabajo_ml.py evaluar       # segmentos, confirmación del MLP (2023 -> 2024) y robustez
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
[`reports/pr_curvas.png`](reports/pr_curvas.png). Al final, `modelos` compara cada resultado con
estos valores de referencia y marca con ⚠ las diferencias mayores a 0,002
([`reports/contraste.csv`](reports/contraste.csv)).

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
python trabajo_ml.py autoencoder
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

### Robustez: ¿las decisiones dependen de la semilla?

```
python trabajo_ml.py evaluar       # incluye la robustez (D21)
```

Con los hiperparámetros ya elegidos (no se repite la búsqueda), se repite la comparación con 5
semillas (42, 7, 13, 21, 99). Con cada semilla cambian el `random_state` del modelo, las
particiones de la validación cruzada 2024 (agrupada por establecimiento) y, en la variante con
autoencoder, el entrenamiento del autoencoder (misma ventana 2019–2023). La semilla 42 reproduce
exactamente el benchmark.

| Modelo | AP validación cruzada 2024 | AP prueba 2025 | Mejor en validación cruzada | Mejor en prueba |
|---|---|---|---|---|
| Random forest | 0,895 ± 0,004 | 0,889 ± 0,002 | 0 de 5 semillas | 0 de 5 |
| Gradient boosting | 0,909 ± 0,003 | 0,893 ± 0,004 | 1 de 5 | 0 de 5 |
| **Gradient boosting + autoencoder** | 0,911 ± 0,005 | 0,900 ± 0,002 | 4 de 5 | 5 de 5 |

Promedio ± desviación estándar entre las 5 semillas.

- **D14 se mantiene:** el boosting supera al random forest en validación cruzada en las 5 semillas.
- **D17 se mantiene:** boosting + autoencoder supera al boosting solo en validación cruzada en 4
  de 5 semillas (en la semilla 99 queda bajo: 0,9058 contra 0,9090) y en la prueba 2025 en las 5.
  La ganancia en validación cruzada es chica (+0,002 en promedio), del orden de la variación entre
  semillas; en la prueba es algo mayor (+0,007).

Detalle por semilla en [`reports/robustez_semillas.csv`](reports/robustez_semillas.csv).

## 6. Simulador y decisión

### Simulador "Revisa tu declaración"

```
python trabajo_ml.py simulador   # ejemplos en consola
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

El prototipo en Streamlit de v0.4.1 no se trasladó a v0.5: la app se construye en la etapa
siguiente, importando la clase `Simulador` de `trabajo_ml.py`.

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

1. Descargar el archivo del portal RETC y dejarlo en `data/raw/` (con cualquier nombre).
2. Correr `python trabajo_ml.py datos --anios <año>`: el ETL toma el año desde los datos, procesa
   solo ese archivo y reconstruye la tabla y los controles.

No hay que configurar nada: el año sale de los datos y las copias idénticas se detectan por
SHA-256 (D19). El ETL detecta el esquema por las columnas, según las reglas de la sección 1 de
`trabajo_ml.py`. Si el MMA publica un formato nuevo, el ETL se detiene con un error que indica las
columnas que faltan, en vez de producir datos incorrectos; basta con agregar el esquema, o los
sinónimos, en la sección 1.

## 9. Cómo correrlo

```
pip install -r requirements.txt
python trabajo_ml.py datos [--anios 2025 ...]   # ETL + tabla fuente-año + controles
python trabajo_ml.py modelos [--rapido]         # benchmark de los 7 modelos + contraste
python trabajo_ml.py autoencoder                # rareza + modelo final
python trabajo_ml.py evaluar                    # segmentos + confirmación MLP + robustez
python trabajo_ml.py simulador                  # ejemplos del simulador en consola
python trabajo_ml.py todo [--rapido]            # todo lo anterior, en orden
```

Tiempos medidos con `python trabajo_ml.py todo` en un portátil Intel Core i5-1035G1 (7,7 GB de
RAM), limitado a 2 núcleos como la corrida de referencia:

| Comando | Tiempo | Detalle |
|---|---|---|
| `datos` | 13 min 28 s | La primera vez lee los 7 archivos (≈ 1 min por Excel); después, los años ya conocidos se toman del manifiesto |
| `modelos` | 28 min 22 s | Random forest ≈ 17 min, boosting ≈ 3 min |
| `autoencoder` | 2 min 35 s | |
| `evaluar` | 22 min 37 s | Robustez ≈ 21 min (≈ 4 min por semilla) |
| `simulador` | 7 s | |
| `todo` | 67 min 08 s | |

El orden importa: `modelos` necesita `data/processed/fuente_anio.parquet` (lo genera `datos`),
`autoencoder` necesita el boosting y los scores que deja `modelos`, y `evaluar` y `simulador`
necesitan el modelo final que deja `autoencoder`. Si falta un paso previo, el comando se detiene y
dice cuál correr. `--rapido` usa menos combinaciones de hiperparámetros, para probar el código;
sus resultados no se comparan con los de referencia. Con la semilla fija (42) los resultados
deberían coincidir con los de la sección 5, salvo diferencias mínimas por versión de librerías o
número de núcleos.

Los archivos crudos no están en el repositorio (D11): hay que dejarlos en `data/raw/`, con
cualquier nombre (D19).

**Verificación de v0.5 contra v0.4.1.** Se corrió `python trabajo_ml.py todo` con las mismas
versiones de librerías que v0.4.1 (Python 3.13, pandas 3.0.5, numpy 2.5.3, scikit-learn 1.9.1,
pyarrow 26.0.1, scipy 1.18.1, shap 0.54.1) y limitado a 2 núcleos. La tabla
`fuente_anio.parquet` sale **idéntica salvo redondeo de máquina (diferencia máxima 1,8e-15)**: las
columnas no numéricas, las emisiones declaradas (`decl_*`), las etiquetas y los conteos son
idénticos; las columnas calculadas con `np.log1p` (`log_*` y las que dependen de ellas: razones
entre contaminantes, CO₂ del establecimiento, cambio y desvío del CO₂) difieren en el último
dígito, porque `log1p` sobre los mismos valores da otro último dígito según el procesador. No es
una diferencia del código. Criterio usado: columnas no float, `decl_*`, etiquetas y conteos
idénticos; columnas float con `np.allclose(nuevo, ref, rtol=0, atol=1e-12, equal_nan=True)`.
Los modelos, el autoencoder y la evaluación reproducen los resultados de v0.4.1: boosting, random
forest, MLP, autoencoder, reglas y dummy dan los mismos números, con los mismos hiperparámetros.
Solo la regresión logística difiere, en a lo más 0,0006 (AP en establecimientos nuevos
2023→2024: 0,6293 contra 0,6299), probablemente porque su optimizador es sensible a ese mismo
redondeo; queda bajo la tolerancia de 0,002 y `reports/contraste.csv` no marca diferencias.

## 10. Historial de versiones

| Versión | Fecha | Cambios |
|---|---|---|
| v0.1 | 15-10-2026 | Avance: ETL inicial 2019–2024, definición de la etiqueta, análisis descriptivo y propuesta metodológica. |
| v0.2 | 29-11-2026 | ETL reproducible configurado por `config.toml` con detección de esquema, manifiesto con SHA-256 y bitácora de limpieza; se incorpora 2025; tabla fuente-año con 36 variables sin fuga; controles automáticos; decisiones D1–D12. Corrección al avance: el 87% de corrección corresponde a la categoría genérica "Horno", no a "Horno Proceso" (0% en 2024). |
| v0.3 | 29-11-2026 | Nuevo enfoque: la empresa que declara como usuaria principal (D13), con la justificación del impacto regulatorio. Comparación de modelos (`src/models.py`): dos reglas, dummy, logística, random forest, boosting y MLP con separación temporal; elegido el boosting (D14, D15). Evaluación por segmentos (`src/evaluar.py`) y confirmación entre años (`src/confirmar_mlp.py`): la ventaja del MLP en establecimientos nuevos no se repite, así que se usa el boosting para todo (D16). |
| v0.4 | 29-11-2026 | Autoencoder (`src/autoencoder.py`) entrenado con 2019–2023 sin etiqueta: detecta correcciones solo (AP 0,435) y mejora al boosting como variable; modelo final boosting + autoencoder (D17). Simulador (`src/simulador.py`): riesgo, rareza, SHAP, comparación con fuentes parecidas y "¿qué pasa si…?", con prototipo en Streamlit (`app/simulador.py`). |
| v0.4.1 | 02-12-2026 | Reglas de lectura del ETL en `reglas.yaml` (D18), con sinónimos de columnas para planillas con encabezados distintos; se verificó que los parquet no cambian. `src/features.py` separado en pasos (agregar por fuente-año e historial) para poder procesar una declaración nueva; la tabla fuente-año sale idéntica. |
| v0.5 | 02-12-2026 | Todo el código en un solo archivo importable, `trabajo_ml.py`, con comandos `datos`, `modelos`, `autoencoder`, `evaluar`, `simulador` y `todo` (D20); desaparecen `config.toml`, `reglas.yaml`, `pipeline.py` y `src/`. Reglas de lectura como diccionarios en la sección 1 (D18) y sin `pyyaml`. Descubrimiento automático de archivos: año desde los datos y duplicados por SHA-256 (D19); el manifiesto agrega el esquema detectado. Una sola semilla para todo (también el fondo de SHAP del simulador). Contraste automático con los resultados esperados al final de `modelos`. Prueba de robustez con 5 semillas (D21). Se verificó contra v0.4.1: la tabla fuente-año es idéntica salvo redondeo de máquina (diferencia máxima 1,8e-15) y los modelos reproducen los resultados (contraste sin diferencias mayores a 0,002). |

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
