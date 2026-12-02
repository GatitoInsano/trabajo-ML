"""Priorización de revisión de declaraciones de emisiones (RETC, MMA).

Gian del Valle · Vasco Ordóñez
Machine Learning y Business Intelligence (4242012) · Universidad de Concepción · 2026-II

Qué hace
    Predice qué fuentes emisoras del RETC van a ser corregidas por el Ministerio del Medio
    Ambiente (MMA) al validar la declaración anual de emisiones al aire. Lee los archivos
    anuales del MMA (2019–2025, con formatos distintos), los lleva a un esquema común, arma una
    tabla fuente-año con la etiqueta de corrección y 36 variables conocidas al declarar, compara
    modelos (entrena con 2024 y prueba con 2025), agrega el puntaje de rareza de un autoencoder
    y deja un simulador para la empresa que declara.

Uso
    python trabajo_ml.py datos [--anios 2025 ...]   ETL + tabla fuente-año + controles
    python trabajo_ml.py modelos [--rapido]         benchmark de los 7 modelos + contraste
    python trabajo_ml.py autoencoder                rareza + modelo final
    python trabajo_ml.py evaluar                    segmentos + confirmación MLP + robustez
    python trabajo_ml.py simulador                  ejemplos del simulador en consola
    python trabajo_ml.py todo [--rapido]            todo lo anterior, en orden

Orden de ejecución
    datos -> modelos -> autoencoder -> evaluar (y simulador). Cada comando revisa que exista lo
    que deja el paso anterior y, si falta, dice qué correr.

Como módulo
    `import trabajo_ml` no lee datos ni entrena: solo define constantes, funciones y clases. La
    app (etapa posterior) usa extraer(), transformar(), agregar(), historial(), armonizar_con(),
    Autoencoder y Simulador.

Secciones (separadas con `# %%`, se pueden correr como celdas en VS Code)
    0. Configuración   1. Reglas de lectura   2. ETL   3. Tabla fuente-año   4. Controles
    5. Modelos   6. Autoencoder   7. Evaluación   8. Simulador   9. Ejecución
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import stat
import sys
import time
import unicodedata
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, cross_val_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# %% 0. Configuración
RAIZ = Path(__file__).resolve().parent
DIR_RAW = RAIZ / "data" / "raw"
DIR_PROC = RAIZ / "data" / "processed"
DIR_MODELOS = RAIZ / "models"
DIR_REPORTES = RAIZ / "reports"
MANIFIESTO = RAIZ / "data" / "manifest.csv"

SEMILLA = 42                      # toda la aleatoriedad del proyecto depende de esta semilla
ANIO_TRAIN, ANIO_TEST = 2024, 2025
KS = [500, 1000]                  # precisión en las k fuentes de mayor riesgo
TOL = 1e-6                        # tolerancia relativa para decidir que retc < declarado
SEMILLAS_ROBUSTEZ = [42, 7, 13, 21, 99]
# Años sin etiqueta con que se prueba entrenar el autoencoder (se elige la ventana con 2024)
VENTANAS = {"2019–2023": range(2019, 2024), "2021–2023": range(2021, 2024),
            "2022–2023": range(2022, 2024)}


# %% 1. Reglas de lectura
# Para un formato nuevo del MMA, agregar el esquema o los sinónimos aquí; no hace falta tocar
# el resto del código.
#
# Todo lo que depende del formato de los archivos está en esta sección. Los nombres se comparan
# sin tildes, sin mayúsculas y sin espacios extra (función clave()), salvo en ESQUEMAS, donde
# los nombres de columna son exactos.

# Columnas del esquema común que necesita el modelo: sin ellas no se puede calcular el riesgo.
MINIMAS = ["fuente", "tipo_fuente", "contaminante", "declarado_t"]
RECOMENDADAS = ["anio", "id_vu", "establecimiento", "razon_social", "combustible_1",
                "combustible_2", "em_comb1", "em_comb2", "em_proc", "rubro", "region"]

# Esquemas conocidos (archivos publicados por el MMA). Se prueban en este orden; un archivo es
# de un esquema si trae todas las columnas de `detectar_si`. `columnas`: original -> común.
ESQUEMAS = {
    "fp": {
        "descripcion": "RETC 2023 en adelante: emisión declarada (RUEA) y validada (MMA)",
        "detectar_si": ["emision_retc"],
        "columnas": {
            "año": "anio", "id_vu": "id_vu", "razon_social": "razon_social",
            "rut_razon_social": "rut", "nombre_establecimiento": "establecimiento",
            "rubro": "rubro", "rubro_id": "rubro_id", "ciiu4": "ciiu4", "ciiu4_id": "ciiu4_cod",
            "ciiu6": "ciiu6", "ciiu6_id": "ciiu6_cod", "region": "region",
            "provincia": "provincia", "comuna": "comuna", "codigo_unico_territorial": "cod_comuna",
            "latitud": "lat", "longitud": "lon", "codigo_fuente": "fuente",
            "source_id": "fuente_ruea_id", "tipo_fuente": "tipo_fuente",
            "combustible_primario": "combustible_1", "ccf8_primario": "ccf8_1",
            "combustible_secundario": "combustible_2", "ccf8_secundario": "ccf8_2",
            "ccf8_procesos": "ccf8_proc", "contaminante": "contaminante",
            "emision_combustible_primario": "em_comb1",
            "emision_combustible_secundario": "em_comb2", "emision_procesos": "em_proc",
            "emision_total": "declarado_t", "emision_retc": "retc_t", "origen_data": "origen",
        },
    },
    "ruea2022": {
        "descripcion": "RUEA 2022: con tipo_dato_retc, sin emisión validada",
        "detectar_si": ["tipo_dato_retc"],
        "columnas": {
            "año": "anio", "id_vu": "id_vu", "razon_social": "razon_social", "rut": "rut",
            "nombre_establecimiento": "establecimiento", "ciiu6_id": "ciiu6_cod",
            "ciiu6": "ciiu6", "ciiu4_id": "ciiu4_cod", "ciiu4": "ciiu4", "rubro": "rubro",
            "rubro_id": "rubro_id", "region": "region", "provincia": "provincia",
            "comuna": "comuna", "id_comuna": "cod_comuna", "latitud": "lat", "longitud": "lon",
            "tipo_fuente": "tipo_fuente", "codigo_fuente": "fuente", "ccf8_primario": "ccf8_1",
            "combustible_primario": "combustible_1", "ccf8_secundario": "ccf8_2",
            "combustible_secundario": "combustible_2", "ccf8_procesos": "ccf8_proc",
            "contaminante": "contaminante", "emision_primario": "em_comb1",
            "emision_secundario": "em_comb2", "emision_materia_prima": "em_proc",
            "cantidad_toneladas": "declarado_t", "sistema": "origen",
            "tipo_dato_retc": "tipo_dato_retc",
        },
    },
    "efp2020": {
        "descripcion": "RETC 2020: CSV con códigos CCF8 en mayúscula",
        "detectar_si": ["CCF8_primario"],
        "columnas": {
            "año": "anio", "razon_social": "razon_social", "rut_razon_social": "rut",
            "nombre_establecimiento": "establecimiento", "id_vu": "id_vu", "ciiu4": "ciiu4",
            "id_ciiu4": "ciiu4_cod", "ciiu6": "ciiu6", "id_ciiu6": "ciiu6_cod",
            "rubro_vu": "rubro", "id_rubro_vu": "rubro_id", "region": "region",
            "provincia": "provincia", "comuna": "comuna", "id_comuna": "cod_comuna",
            "latitud": "lat", "longitud": "lon", "cantidad_toneladas": "declarado_t",
            "fuente_emisora_general": "fuente_general", "tipo_fuente": "tipo_fuente",
            "id_fuente_emisora": "fuente", "combustible_primario": "combustible_1",
            "CCF8_primario": "ccf8_1", "contaminante": "contaminante",
            "emision_primario": "em_comb1", "combustible_secundario": "combustible_2",
            "CCF8_secundario": "ccf8_2", "emision_secundario": "em_comb2",
            "CCF8_materia_prima": "ccf8_proc", "emision_materia_prima": "em_proc",
            "sistema": "origen",
        },
    },
    "efp": {
        "descripcion": "RETC 2019 y 2021",
        "detectar_si": ["id_fuente_emisora", "contaminantes"],
        "columnas": {
            "año": "anio", "razon_social": "razon_social", "rut_razon_social": "rut",
            "nombre_establecimiento": "establecimiento", "id_vu": "id_vu", "ciiu4": "ciiu4",
            "id_ciiu4": "ciiu4_cod", "ciiu6": "ciiu6", "id_ciiu6": "ciiu6_cod",
            "rubro_vu": "rubro", "id_rubro_vu": "rubro_id", "region": "region",
            "provincia": "provincia", "comuna": "comuna", "id_comuna": "cod_comuna",
            "latitud": "lat", "longitud": "lon", "cantidad_toneladas": "declarado_t",
            "contaminantes": "contaminante", "fuente_emisora_general": "fuente_general",
            "tipo_fuente": "tipo_fuente", "id_fuente_emisora": "fuente",
            "combustible_primario": "combustible_1", "emision_primario": "em_comb1",
            "combustible_secundario": "combustible_2", "emision_secundario": "em_comb2",
            "emision_materia_prima": "em_proc", "sistema": "origen",
        },
    },
}

# Sinónimos: para archivos que no son de un esquema conocido (planilla propia de la empresa).
# Además de estos, cuenta como sinónimo cualquier nombre de los esquemas de arriba y el propio
# nombre común.
SINONIMOS_POR_COLUMNA = {
    "anio": ["año", "ano", "year", "periodo", "año declaración"],
    "id_vu": ["id ventanilla", "id establecimiento", "codigo establecimiento vu"],
    "razon_social": ["empresa", "titular", "razón social"],
    "rut": ["rut empresa", "rut titular"],
    "establecimiento": ["establecimiento", "planta", "nombre planta", "instalacion"],
    "fuente": ["codigo fuente", "código de fuente", "id fuente", "fuente", "codigo_fuente_emisora"],
    "tipo_fuente": ["tipo de fuente", "tipo fuente", "equipo", "tipo equipo"],
    "combustible_1": ["combustible", "combustible principal", "combustible 1"],
    "combustible_2": ["combustible 2", "combustible alternativo"],
    "contaminante": ["contaminante", "parametro", "compuesto", "pollutant"],
    "em_comb1": ["emision combustible", "emisión combustible primario"],
    "em_comb2": ["emision combustible 2", "emisión combustible secundario"],
    "em_proc": ["emision proceso", "emisión de procesos", "emision materia prima"],
    "declarado_t": ["emision", "emisión", "emision total", "emisión (t/año)", "toneladas",
                    "emision declarada", "cantidad (t)"],
    "retc_t": ["emision validada", "emisión validada"],
    "rubro": ["sector", "rubro vu"],
    "region": ["región"],
    "comuna": ["comuna"],
}

# Textos que se leen como nulos (en minúscula)
NULOS = {"", "-", "--", "null", "none", "nan", "s/i", "n/a"}

# Contaminantes: 2019–2021 vienen en español; desde 2022, en inglés. Se lleva todo al nombre en
# inglés. Los nombres en inglés se reconocen solos.
CONTAMINANTES_ES_EN = {
    "monóxido de carbono": "Carbon monoxide",
    "monoxido de carbono (co)": "Carbon monoxide",
    "mercurio": "Mercury",
    "dióxido de carbono (co2)": "Carbon dioxide",
    "dióxido de carbono": "Carbon dioxide",
    "co2": "Carbon dioxide",
    "co": "Carbon monoxide",
    "benceno": "Benzene",
    "nox": "Nitrogen oxides (NOx)",
    "óxidos de nitrógeno": "Nitrogen oxides (NOx)",
    "tolueno / metil benceno / toluol / fenilmetano": "Toluene",
    "tolueno": "Toluene",
    "dióxido de azufre (so2)": "Sulfur dioxide",
    "so2": "Sulfur dioxide",
    "mp2,5": "PM2.5, primary",
    "mp2.5": "PM2.5, primary",
    "mp10": "PM10, primary",
    "mp": "PM, primary",
    "material particulado": "PM, primary",
    "plomo": "Lead",
    "arsénico": "Arsenic",
    "nitrógeno amoniacal (o nh3)": "Ammonia",
    "amoniaco": "Ammonia",
    "compuestos orgánicos volátiles": "Volatile organic compounds (VOC)",
    "cov": "Volatile organic compounds (VOC)",
    "dibenzoparadioxinas policloradas y furanos (pcdd/f)": "PCDD-F",
    "metano": "Methane",
    "ch4": "Methane",
    "óxido nitroso": "Nitrous oxide",
    "n2o": "Nitrous oxide",
}
CONTAMINANTES_CANONICOS = [
    "Carbon monoxide", "Mercury", "Carbon dioxide", "Benzene", "Nitrogen oxides (NOx)",
    "Toluene", "Sulfur dioxide", "Sulfur oxides (SOx)", "PM2.5, primary", "PM10, primary",
    "Lead", "Arsenic", "Ammonia", "Volatile organic compounds (VOC)", "PM, primary", "PCDD-F",
    "Methane", "Nitrous oxide",
]

# Categorías renombradas entre años (las diferencias solo de tildes o mayúsculas se resuelven
# después, en la sección 3, con la grafía más frecuente).
REGIONES = {
    "Metropolitana": "Metropolitana de Santiago",
    "O'Higgins": "Libertador Gral. Bernardo O'Higgins",
    "Magallanes": "Magallanes y de la Antártica Chilena",
    "Aysén del Gral. Carlos Ibañez del Campo": "Aysén del Gral. Carlos Ibáñez del Campo",
}
TIPOS_FUENTE = {
    "Grupo Electrógeno IV": "Grupo Electrógeno",      # subtipos que solo aparecen en 2022
    "Grupo Electrógeno IVSP": "Grupo Electrógeno",
    "Horno Rotarorio": "Horno Rotatorio",             # error de tipeo
}

# Coordenadas válidas (Chile continental e insular)
LAT, LON = [-56, -17], [-110, -66]


# %% 2. ETL
# Extrae los archivos anuales publicados por el MMA (CSV o XLSX, con esquemas de columnas
# distintos según el año), los lleva a un esquema común y guarda un parquet por año.
# Salidas:
#   data/processed/emisiones_<año>.parquet   una fila por establecimiento × fuente × contaminante
#   data/manifest.csv                        archivo, SHA-256, esquema, versión MMA, filas
#   reports/etl_log.csv                      cada decisión de limpieza con su número de filas

# Esquema común: cada archivo se lleva a estas columnas
COLUMNAS = [
    "anio", "id_vu", "razon_social", "rut", "establecimiento", "rubro", "rubro_id",
    "ciiu4_cod", "ciiu4", "ciiu6_cod", "ciiu6", "region", "provincia", "comuna", "cod_comuna",
    "lat", "lon", "fuente", "fuente_ruea_id", "tipo_fuente", "fuente_general",
    "combustible_1", "combustible_2", "ccf8_1", "ccf8_2", "ccf8_proc", "contaminante",
    "em_comb1", "em_comb2", "em_proc", "declarado_t", "retc_t", "origen", "tipo_dato_retc",
]
NUMERICAS = ["em_comb1", "em_comb2", "em_proc", "declarado_t", "retc_t", "lat", "lon"]
ENTERAS = ["anio", "id_vu", "rubro_id", "cod_comuna"]
CODIGOS = ["ciiu4_cod", "ciiu6_cod", "ccf8_1", "ccf8_2", "ccf8_proc", "fuente", "fuente_ruea_id"]
COLUMNAS_MANIFIESTO = ["anio", "archivo", "bytes", "sha256", "esquema", "version_mma",
                       "fecha_extraccion_mma", "filas_crudas", "filas_procesadas", "procesado"]


def clave(texto) -> str:
    """Texto sin tildes, en minúscula y con espacios simples (para comparar nombres)."""
    t = unicodedata.normalize("NFKD", str(texto))
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return " ".join(t.replace("_", " ").lower().split())


CONTAMINANTES_EN = set(CONTAMINANTES_CANONICOS)
# clave del nombre -> nombre canónico en inglés (los nombres en inglés se reconocen solos)
CONTAMINANTES = {clave(k): v for k, v in CONTAMINANTES_ES_EN.items()}
CONTAMINANTES.update({clave(v): v for v in CONTAMINANTES_CANONICOS})


def _sinonimos() -> dict[str, str]:
    """clave de un encabezado -> columna común (esquemas + sinónimos + el nombre común)."""
    s: dict[str, str] = {}
    for comun, lista in SINONIMOS_POR_COLUMNA.items():
        for nombre in lista:
            s.setdefault(clave(nombre), comun)
    for esq in ESQUEMAS.values():
        for original, comun in esq["columnas"].items():
            s.setdefault(clave(original), comun)
    for c in COLUMNAS:
        s.setdefault(clave(c), c)
    return s


SINONIMOS = _sinonimos()


class ColumnasFaltantes(ValueError):
    """El archivo no trae (o no se reconocen) columnas que el modelo necesita.

    `faltan`: columnas comunes que faltan; `mapa`: mapeo parcial original -> común;
    `columnas`: encabezados del archivo. La app los usa para pedirle al usuario que las indique.
    """

    def __init__(self, faltan: list[str], mapa: dict[str, str], columnas: list[str]):
        self.faltan, self.mapa, self.columnas = faltan, mapa, columnas
        super().__init__(f"Faltan columnas: {faltan}")


class Bitacora:
    """Registro de cada decisión de limpieza, con su número de filas (ver clase BI I)."""

    def __init__(self, eco: bool = True) -> None:
        self.filas: list[dict] = []
        self.eco = eco

    def __call__(self, anio, paso, filas, detalle):
        self.filas.append({"anio": anio, "paso": paso, "filas": int(filas), "detalle": detalle})
        if self.eco:
            print(f"  [{anio}] {paso}: {int(filas):,} filas. {detalle}", flush=True)

    def tabla(self) -> pd.DataFrame:
        return pd.DataFrame(self.filas, columns=["anio", "paso", "filas", "detalle"])

    def guardar(self, ruta: Path, anios: list[int]) -> None:
        nuevo = self.tabla()
        if ruta.exists():  # conserva el registro de los años que no se reprocesaron
            viejo = pd.read_csv(ruta)
            nuevo = pd.concat([viejo[~viejo["anio"].isin(anios)], nuevo], ignore_index=True)
        nuevo.sort_values(["anio"], kind="stable").to_csv(ruta, index=False)


def sha256(ruta) -> str:
    """SHA-256 de un archivo (ruta) o de sus bytes."""
    h = hashlib.sha256()
    if isinstance(ruta, (bytes, bytearray)):
        h.update(ruta)
        return h.hexdigest()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def limpiar_texto(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    return s.mask(s.str.lower().isin(NULOS))


def a_numero(s: pd.Series) -> tuple[pd.Series, int]:
    """Convierte texto a número. Acepta coma decimal (CSV 2019–2020) y guiones como nulo."""
    t = limpiar_texto(s).str.replace(",", ".", regex=False)
    n = pd.to_numeric(t, errors="coerce")
    fallidos = int((t.notna() & n.isna()).sum())
    return n.astype("float64"), fallidos


def a_codigo(s: pd.Series) -> pd.Series:
    """Códigos leídos desde Excel pueden venir como '10100101.0'."""
    return limpiar_texto(s).str.replace(r"\.0$", "", regex=True)


def detectar_esquema(columnas: list[str]) -> str | None:
    """Esquema conocido del MMA según sus columnas (orden de ESQUEMAS), o None."""
    c = set(columnas)
    for nombre, esq in ESQUEMAS.items():
        if all(col in c for col in esq["detectar_si"]):
            return nombre
    return None


def mapear_columnas(columnas: list[str]) -> tuple[str, dict[str, str]]:
    """Devuelve (esquema, mapa original -> común). Sin esquema conocido, usa sinónimos."""
    esquema = detectar_esquema(columnas)
    if esquema:
        mapa = ESQUEMAS[esquema]["columnas"]
        faltan = [c for c in mapa if c not in columnas]
        if faltan:
            raise ValueError(f"Faltan columnas del esquema {esquema}: {faltan}")
        return esquema, dict(mapa)
    mapa: dict[str, str] = {}
    for col in columnas:
        comun = SINONIMOS.get(clave(col))
        if comun and comun not in mapa.values():
            mapa[col] = comun
    return "sinonimos", mapa


def _leer_csv(datos: bytes) -> pd.DataFrame:
    for codif in ("utf-8-sig", "cp1252"):
        try:
            texto = datos.decode(codif)
            break
        except UnicodeDecodeError:
            continue
    primera = texto.split("\n", 1)[0]
    sep = max([";", ",", "\t"], key=primera.count)
    return pd.read_csv(io.StringIO(texto), sep=sep, dtype=str, keep_default_na=False)


def extraer(fuente, nombre: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Lee el archivo como texto. Acepta una ruta o un archivo subido (bytes o similar).

    nombre: nombre del archivo, para saber si es CSV o XLSX cuando `fuente` son bytes.
    Devuelve los datos y los metadatos: SHA-256, hoja leída y, si existe la hoja 'Resumen',
    versión y fecha de extracción del MMA.
    """
    if isinstance(fuente, (str, Path)):
        ruta = Path(fuente)
        nombre = nombre or ruta.name
        datos = ruta.read_bytes()
    else:
        datos = fuente if isinstance(fuente, (bytes, bytearray)) else fuente.read()
        nombre = nombre or getattr(fuente, "name", "archivo.xlsx")
    meta = {"version_mma": "", "fecha_extraccion_mma": "", "hoja": "", "sha256": sha256(datos)}
    if Path(nombre).suffix.lower() in (".csv", ".txt"):
        return _leer_csv(datos), meta

    libro = pd.ExcelFile(io.BytesIO(datos), engine="calamine")
    hojas = libro.sheet_names
    if "Data" in hojas:
        hoja = "Data"
    else:  # la hoja con más columnas reconocibles (una planilla puede traer instrucciones)
        def reconocidas(h):
            cab = pd.read_excel(libro, sheet_name=h, nrows=0, dtype=str).columns
            return sum(clave(c) in SINONIMOS for c in cab)
        hoja = max(hojas, key=reconocidas)
    meta["hoja"] = hoja
    if "Resumen" in hojas:
        res = pd.read_excel(libro, sheet_name="Resumen", header=None, dtype=str, nrows=8,
                            keep_default_na=False)
        for _, fila in res.iterrows():
            celdas = [str(x).strip() for x in fila if str(x).strip()]
            if len(celdas) < 2:
                continue
            k = celdas[0].lower()
            if k.startswith("version"):
                meta["version_mma"] = celdas[1]
            elif k.startswith("fecha"):
                meta["fecha_extraccion_mma"] = celdas[1]
    df = pd.read_excel(libro, sheet_name=hoja, dtype=str, keep_default_na=False)
    return df, meta


def anio_de_los_datos(df: pd.DataFrame, mapa: dict[str, str]) -> int:
    """Año de un archivo: la moda de su columna de año (mapa: original -> común)."""
    if "anio" not in mapa.values():
        raise ColumnasFaltantes(["anio"], mapa, list(df.columns))
    col_anio = next(k for k, v in mapa.items() if v == "anio")
    moda = pd.to_numeric(df[col_anio], errors="coerce").mode()
    if moda.empty:
        raise ColumnasFaltantes(["anio"], mapa, list(df.columns))
    return int(moda.iloc[0])


def transformar(df: pd.DataFrame, anio: int | None = None, log: Bitacora | None = None,
                mapa: dict[str, str] | None = None) -> pd.DataFrame:
    """Lleva un archivo al esquema común.

    anio: año del archivo. Si es None, se toma de la columna de año (la moda).
    mapa: columna original -> columna común. Si es None, se detecta el esquema y, si no es
          uno conocido, se mapea por sinónimos. Si faltan columnas mínimas, levanta
          ColumnasFaltantes (la app le pide al usuario que las indique).
    """
    log = log or Bitacora(eco=False)
    if mapa is None:
        esquema, mapa = mapear_columnas(list(df.columns))
    else:
        esquema = "manual"
        mapa = {k: v for k, v in mapa.items() if k in df.columns and v}
    faltan = [c for c in MINIMAS if c not in mapa.values()]
    if faltan:
        raise ColumnasFaltantes(faltan, mapa, list(df.columns))
    if anio is None:
        anio = anio_de_los_datos(df, mapa)
    log(anio, "lectura", len(df), f"Esquema detectado: {esquema}.")
    if esquema in ("sinonimos", "manual"):
        log(anio, "columnas_reconocidas", len(df),
            "; ".join(f"{k} → {v}" for k, v in mapa.items()))

    out = df[list(mapa)].rename(columns=mapa)
    for c in COLUMNAS:
        if c not in out:
            out[c] = pd.NA

    # Texto
    for c in out.columns:
        if c not in NUMERICAS + ENTERAS + CODIGOS:
            out[c] = limpiar_texto(out[c])
    for c in CODIGOS:
        out[c] = a_codigo(out[c])
    out["tipo_fuente"] = limpiar_texto(out["tipo_fuente"].str.replace("<br>", " ", regex=False))

    # Categorías renombradas entre años
    for col, mapa_cat in (("region", REGIONES), ("tipo_fuente", TIPOS_FUENTE)):
        cambia = out[col].isin(list(mapa_cat))
        if cambia.any():
            usados = sorted(set(out.loc[cambia, col]))
            log(anio, f"renombre_{col}", cambia.sum(), f"Se unifican: {usados}.")
            out[col] = out[col].replace(mapa_cat)

    # Números (coma decimal, guiones y 'null' como nulos)
    for c in NUMERICAS:
        out[c], fallidos = a_numero(out[c])
        if fallidos:
            log(anio, f"numero_invalido_{c}", fallidos, "Texto no numérico convertido a nulo.")
    for c in ENTERAS:
        n, fallidos = a_numero(out[c])
        out[c] = n.round().astype("Int64")
        if fallidos:
            log(anio, f"entero_invalido_{c}", fallidos, "Texto no numérico convertido a nulo.")

    # Año: debe coincidir con el del archivo
    distinto = (out["anio"] != anio).sum()
    if distinto:
        log(anio, "anio_distinto", distinto, "Filas con año distinto al del archivo; se fija el año.")
    out["anio"] = anio

    # Contaminantes: nombre canónico en inglés (como en los archivos desde 2022)
    original = out["contaminante"]
    canon = original.map(clave, na_action="ignore").map(CONTAMINANTES).fillna(original)
    vacios = canon.isna()
    if vacios.any():
        log(anio, "sin_contaminante", vacios.sum(), "Filas sin contaminante: se eliminan.")
    out["contaminante"] = canon
    out = out[~vacios].copy()
    desconocidos = sorted(set(out["contaminante"].dropna()) - CONTAMINANTES_EN)
    if desconocidos:
        log(anio, "contaminante_nuevo", out["contaminante"].isin(desconocidos).sum(),
            f"Contaminantes no mapeados (se conservan): {desconocidos}")
    traducidas = (original.loc[out.index] != out["contaminante"]).sum()
    if traducidas:
        log(anio, "contaminante_traducido", traducidas, "Nombre llevado al nombre canónico en inglés.")

    # Fuente sin código: no se puede seguir entre años
    sin_fuente = out["fuente"].isna().sum()
    if sin_fuente:
        log(anio, "fuente_sin_codigo", sin_fuente,
            "Filas sin código de fuente: se conservan, pero no se pueden enlazar con otros años.")

    # Emisión declarada faltante
    sin_decl = out["declarado_t"].isna().sum()
    if sin_decl:
        log(anio, "declarado_nulo", sin_decl, "Emisión declarada vacía: se conserva como nulo.")

    # Coordenadas fuera de Chile continental e insular
    fuera = ~(out["lat"].between(*LAT) & out["lon"].between(*LON))
    fuera &= out["lat"].notna()
    if fuera.any():
        log(anio, "coordenada_fuera_rango", fuera.sum(), "Coordenadas fuera de Chile: se dejan nulas.")
        out.loc[fuera, ["lat", "lon"]] = np.nan

    out = out[COLUMNAS]
    for c in out.columns:
        if out[c].dtype == "string":
            out[c] = out[c].astype("string[pyarrow]")
    log(anio, "salida", len(out), "Filas escritas en el parquet del año.")
    return out


def _transformar_a_parquet(df: pd.DataFrame, meta: dict, anio: int, log: Bitacora) -> dict:
    """Transforma un archivo leído y lo deja como parquet en memoria (comprimido, mucho más
    chico que el DataFrame), junto con sus datos para el manifiesto."""
    limpio = transformar(df, anio, log)
    buf = io.BytesIO()
    limpio.to_parquet(buf, index=False)
    return {"parquet": buf.getvalue(), "sha256": meta["sha256"],
            "esquema": mapear_columnas(list(df.columns))[0], "version_mma": meta["version_mma"],
            "fecha_extraccion_mma": meta["fecha_extraccion_mma"], "filas_crudas": len(df),
            "filas_procesadas": len(limpio)}


def _oculto(ruta: Path) -> bool:
    atributos = getattr(ruta.stat(), "st_file_attributes", 0)  # solo existe en Windows
    return ruta.name.startswith(".") or bool(atributos & getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 0))


def descubrir_archivos(carpeta: Path | None = None, log: Bitacora | None = None,
                       leidos: dict | None = None) -> dict[int, Path]:
    """Revisa data/raw/ (u otra carpeta) y arma la lista año -> archivo, sin configuración (D19).

    1. Considera *.csv y *.xlsx; ignora LEEME.md, los temporales de Excel (~$*) y los ocultos.
    2. Dos archivos con el mismo SHA-256 son el mismo archivo: se usa el primero por nombre y
       se registra `archivo_duplicado` en la bitácora (D12: el archivo 2025 venía duplicado).
    3. El año de cada archivo es la moda de su columna de año. Si su SHA-256 ya está en
       data/manifest.csv, el año se toma de ahí sin leer el archivo. Si hay que leerlo, se
       transforma de una vez y el resultado queda en `leidos` (ruta -> parquet en memoria),
       para que etl() no vuelva a leer el archivo.
    4. Si dos archivos distintos dan el mismo año, se detiene con un error que nombra ambos,
       antes de escribir nada.
    """
    carpeta = carpeta or DIR_RAW
    log = log if log is not None else Bitacora(eco=False)
    candidatos = sorted((p for p in carpeta.iterdir()
                         if p.is_file() and p.suffix.lower() in (".csv", ".xlsx")
                         and not p.name.startswith("~$") and not _oculto(p)),
                        key=lambda p: p.name)
    unicos: dict[str, Path] = {}
    duplicados: list[tuple[Path, Path]] = []
    for p in candidatos:
        h = sha256(p)
        if h in unicos:
            duplicados.append((p, unicos[h]))
        else:
            unicos[h] = p

    conocidos: dict[str, tuple[int, int]] = {}  # sha256 -> (año, filas crudas)
    if MANIFIESTO.exists():
        man = pd.read_csv(MANIFIESTO, dtype={"sha256": str})
        conocidos = {h: (int(a), int(f)) for h, a, f
                     in zip(man["sha256"], man["anio"], man["filas_crudas"])}

    por_anio: dict[int, Path] = {}
    filas: dict[Path, int] = {}
    for h, p in unicos.items():
        df = None
        if h in conocidos:
            anio, filas[p] = conocidos[h]
        else:
            print(f"→ {p.name}: no está en el manifiesto; se lee para conocer su año.", flush=True)
            df, meta = extraer(p)
            try:
                anio = anio_de_los_datos(df, mapear_columnas(list(df.columns))[1])
            except ColumnasFaltantes:
                raise SystemExit(f"No se pudo saber el año de {p.name}: no tiene una columna de "
                                 "año reconocible (ver la sección 1 de trabajo_ml.py).") from None
            filas[p] = len(df)
        if anio in por_anio:
            raise SystemExit(f"Dos archivos distintos son del año {anio}: {por_anio[anio].name} "
                             f"y {p.name}. Deja solo uno en {carpeta}.")
        por_anio[anio] = p
        if df is not None and leidos is not None:
            leidos[p] = _transformar_a_parquet(df, meta, anio, log)
    for copia, original in duplicados:
        anio = next(a for a, q in por_anio.items() if q == original)
        log(anio, "archivo_duplicado", filas[original],
            f"{copia.name} es idéntico a {original.name} (mismo SHA-256): se usa {original.name}.")
    return dict(sorted(por_anio.items()))


def etl(anios: list[int] | None = None) -> list[int]:
    """ETL de data/raw/: un parquet por año, manifiesto y bitácora. Devuelve los años procesados.

    anios: años a procesar; por defecto, todos los encontrados. El manifiesto y la bitácora
    conservan las filas de los años que no se reprocesan.
    """
    if not DIR_RAW.exists():
        raise SystemExit(f"No existe {DIR_RAW}. Deja ahí los archivos del MMA (ver data/raw/LEEME.md).")
    DIR_PROC.mkdir(parents=True, exist_ok=True)
    DIR_REPORTES.mkdir(parents=True, exist_ok=True)
    log = Bitacora()
    leidos: dict = {}
    archivos = descubrir_archivos(log=log, leidos=leidos)
    if not archivos:
        raise SystemExit(f"No hay archivos .csv ni .xlsx en {DIR_RAW}. Descárgalos del portal "
                         "del RETC (ver data/raw/LEEME.md).")
    if anios:
        faltan = sorted(set(anios) - set(archivos))
        if faltan:
            raise SystemExit(f"No hay archivo para {faltan} en {DIR_RAW} "
                             f"(años encontrados: {list(archivos)}).")
        archivos = {a: p for a, p in archivos.items() if a in anios}

    manifiesto = []
    for anio, ruta in archivos.items():
        print(f"→ {anio}: {ruta.name}", flush=True)
        if ruta in leidos:  # ya se leyó (y transformó) para conocer su año
            info = leidos.pop(ruta)
        else:
            df, meta = extraer(ruta)
            info = _transformar_a_parquet(df, meta, anio, log)
            del df
        (DIR_PROC / f"emisiones_{anio}.parquet").write_bytes(info.pop("parquet"))
        manifiesto.append({"anio": anio, "archivo": ruta.name, "bytes": ruta.stat().st_size, **info,
                           "procesado": datetime.now().isoformat(timespec="seconds")})
    leidos.clear()  # archivos leídos de años que no se pidieron procesar

    man = pd.DataFrame(manifiesto)
    if MANIFIESTO.exists():
        viejo = pd.read_csv(MANIFIESTO)
        man = pd.concat([viejo[~viejo["anio"].isin(man["anio"])], man], ignore_index=True)
    man.reindex(columns=COLUMNAS_MANIFIESTO).sort_values("anio").to_csv(MANIFIESTO, index=False)
    procesados = list(archivos)
    log.filas = [f for f in log.filas if f["anio"] in procesados]
    log.guardar(DIR_REPORTES / "etl_log.csv", procesados)
    print(f"Listo: {len(procesados)} años procesados.")
    return procesados


# %% 3. Tabla fuente-año
# Lee los parquet anuales del ETL y construye una fila por fuente emisora y año.
#
# Etiqueta (solo años con emisión validada por el MMA, 2023 en adelante): una fila contaminante
# está corregida si su origen es RUEA y la emisión RETC validada es menor que la emisión
# declarada; una fuente-año está corregida si alguna de sus filas lo está. Las filas de origen
# normativo (DS 63/2022, DS 13/2011, DS 28/2013) son reemplazos por mediciones, no
# correcciones, y no cuentan.
#
# Variables: solo información disponible al momento de declarar (la declaración del año y los
# años anteriores). Nunca se usa la emisión validada del mismo año.

# Contaminantes que se usan como variables (nombre canónico -> sufijo corto)
CONTAM = {
    "Carbon dioxide": "co2", "Carbon monoxide": "co", "Nitrogen oxides (NOx)": "nox",
    "Sulfur dioxide": "so2", "PM, primary": "mp", "PM10, primary": "mp10",
    "PM2.5, primary": "mp25", "Benzene": "benceno", "Methane": "ch4",
}
CATEGORICAS = ["tipo_fuente", "combustible_1", "combustible_2", "rubro", "region"]

# Variables que puede usar el modelo (todas conocidas al momento de declarar).
VARIABLES_CAT = ["tipo_fuente", "combustible_1", "rubro", "region"]
VARIABLES_NUM = [
    "log_co2", "log_co", "log_nox", "log_so2", "log_mp", "log_mp10", "log_mp25", "log_benceno",
    "log_ch4", "ratio_co_co2", "ratio_nox_co2", "ratio_so2_co2", "ratio_mp_co2",
    "share_procesos", "tiene_procesos", "share_comb2", "tiene_comb2", "co2_cero",
    "n_contaminantes", "fuentes_establecimiento", "log_co2_establecimiento",
    "peso_en_establecimiento", "presente_prev", "anios_previos", "fuente_nueva",
    "corregida_prev", "cambio_log_co2", "cambio_combustible", "desvio_hist_co2",
    "n_corr_previas", "n_etiq_previas", "est_corregido_prev",
]
# Columnas que dependen de la validación del MMA del mismo año: prohibidas como variables.
POST_VALIDACION = ["y", "retc_co2", "filas_corregidas", "filas_omitidas", "validado",
                   "filas_ruea", "solo_normativa"]
# Variables que se calculan con la historia de la fuente (se rehacen en historial()).
HISTORIA = ["presente_prev", "anios_previos", "fuente_nueva", "corregida_prev", "cambio_log_co2",
            "cambio_combustible", "desvio_hist_co2", "n_corr_previas", "n_etiq_previas",
            "est_corregido_prev"]
# Historial de etiquetas: necesita un año previo validado (2023 no lo tiene).
HISTORIAL_ETIQUETAS = ["corregida_prev", "n_corr_previas", "n_etiq_previas", "est_corregido_prev"]


def clave_grafia(texto) -> str:
    """Como clave(), pero "_" no cuenta como espacio: así se unificaron las grafías de las
    categorías desde v0.2, y cambiarlo podría unir categorías distintas."""
    t = unicodedata.normalize("NFKD", str(texto))
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return " ".join(t.lower().split())


def armonizar(df: pd.DataFrame, col: str) -> tuple[pd.Series, int]:
    """Une grafías que solo difieren en tildes o mayúsculas; se queda con la más frecuente."""
    s = df[col].astype("string")
    k = s.map(clave_grafia, na_action="ignore")
    conteo = pd.DataFrame({"k": k, "s": s}).dropna().value_counts().reset_index()
    preferida = conteo.drop_duplicates("k").set_index("k")["s"]
    nueva = k.map(preferida)
    cambiadas = int((nueva.notna() & (nueva != s)).sum())
    return nueva.astype("string"), cambiadas


def armonizar_con(s: pd.Series, referencia: pd.Series) -> pd.Series:
    """Lleva cada valor a la grafía que tiene en los datos de referencia (si existe)."""
    ref = pd.Series(referencia.dropna().unique()).astype(str)
    mapa = dict(zip(ref.map(clave_grafia), ref))
    s = s.astype("string")
    return s.map(lambda v: mapa.get(clave_grafia(v), v) if pd.notna(v) else v).astype("string")


def limpiar(df: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    """Unifica grafías de categorías y descarta filas sin código de fuente."""
    for c in CATEGORICAS:
        df[c], n = armonizar(df, c)
        if n:
            log.append(f"{c}: {n:,} filas con grafía unificada (tildes/mayúsculas)")
    sin_fuente = df["fuente"].isna()
    log.append(f"filas sin código de fuente descartadas: {int(sin_fuente.sum()):,} "
               f"(años {sorted(df.loc[sin_fuente, 'anio'].unique().tolist())})")
    return df[~sin_fuente].copy()


def agregar(df: pd.DataFrame) -> pd.DataFrame:
    """Filas contaminante -> una fila por fuente-año, con etiqueta y variables del año."""
    df = df.copy()
    # ---------------- Etiqueta por fila (solo años con emisión validada) ----------------
    validado = df["retc_t"].notna().groupby(df["anio"]).transform("any")
    df["origen_ruea"] = df["origen"].fillna("").str.upper().str.startswith("RUEA")
    df["fila_corregida"] = (
        validado & df["origen_ruea"]
        & (df["retc_t"] < df["declarado_t"] * (1 - TOL))
    )
    df["fila_omitida"] = df["fila_corregida"] & (df["retc_t"] <= 0)

    # ---------------- Agregación a fuente-año ----------------
    llave = ["anio", "fuente"]
    g = df.groupby(llave, sort=False)
    primero = g[[
        "id_vu", "establecimiento", "razon_social", "rut", "rubro", "ciiu4_cod", "ciiu4",
        "ciiu6_cod", "region", "comuna", "lat", "lon", "tipo_fuente", "combustible_1",
        "combustible_2", "ccf8_proc",
    ]].first()
    agg = g.agg(
        n_contaminantes=("contaminante", "nunique"),
        n_filas=("contaminante", "size"),
        filas_ruea=("origen_ruea", "sum"),
        filas_corregidas=("fila_corregida", "sum"),
        filas_omitidas=("fila_omitida", "sum"),
        validado=("retc_t", lambda s: s.notna().any()),
        em_proc_total=("em_proc", "sum"),
        em_comb2_total=("em_comb2", "sum"),
        declarado_total=("declarado_t", "sum"),
    )
    fa = primero.join(agg).reset_index()

    # Emisión declarada por contaminante (suma si hay filas repetidas, 2019–2020)
    sub = df[df["contaminante"].isin(CONTAM)]
    piv = sub.pivot_table(index=llave, columns="contaminante", values="declarado_t",
                          aggfunc="sum").rename(columns=lambda c: f"decl_{CONTAM[c]}")
    fa = fa.merge(piv.reset_index(), on=llave, how="left")
    co2 = sub[sub["contaminante"] == "Carbon dioxide"].groupby(llave)["retc_t"].sum(min_count=1)
    fa = fa.merge(co2.rename("retc_co2").reset_index(), on=llave, how="left")

    # Etiqueta de la fuente-año
    fa["y"] = np.where(fa["validado"], (fa["filas_corregidas"] > 0).astype(float), np.nan)
    fa["solo_normativa"] = fa["validado"] & (fa["filas_ruea"] == 0)

    # ---------------- Variables del año (conocidas al declarar) ----------------
    for c in CONTAM.values():
        col = f"decl_{c}"
        if col not in fa:
            fa[col] = np.nan
        fa[f"log_{c}"] = np.log1p(fa[col].clip(lower=0))
    base = fa["decl_co2"].clip(lower=0)
    for c in ["co", "nox", "so2", "mp"]:
        fa[f"ratio_{c}_co2"] = np.log1p(fa[f"decl_{c}"].clip(lower=0)) - np.log1p(base)
    tot = fa["declarado_total"].replace(0, np.nan)
    fa["share_procesos"] = (fa["em_proc_total"] / tot).clip(0, 1)
    fa["tiene_procesos"] = (fa["em_proc_total"].fillna(0) > 0).astype(int)
    fa["share_comb2"] = (fa["em_comb2_total"] / tot).clip(0, 1)
    fa["tiene_comb2"] = fa["combustible_2"].notna().astype(int)
    fa["co2_cero"] = (fa["decl_co2"].fillna(0) <= 0).astype(int)

    est = fa.groupby(["anio", "id_vu"])
    fa["fuentes_establecimiento"] = est["fuente"].transform("size")
    fa["log_co2_establecimiento"] = np.log1p(est["decl_co2"].transform("sum").clip(lower=0))
    fa["peso_en_establecimiento"] = (fa["decl_co2"] / est["decl_co2"].transform("sum")).fillna(0)
    return fa


def historial(fa: pd.DataFrame) -> pd.DataFrame:
    """Variables que miran solo los años anteriores de la fuente y de su establecimiento."""
    fa = fa.drop(columns=[c for c in HISTORIA if c in fa])
    fa = fa.sort_values(["fuente", "anio"]).reset_index(drop=True)
    gf = fa.groupby("fuente", sort=False)
    anio_prev = gf["anio"].shift(1)
    fa["presente_prev"] = (anio_prev == fa["anio"] - 1).astype(int)
    fa["anios_previos"] = gf.cumcount()
    fa["fuente_nueva"] = (fa["anios_previos"] == 0).astype(int)
    prev = lambda col: gf[col].shift(1).where(anio_prev == fa["anio"] - 1)  # noqa: E731
    fa["corregida_prev"] = prev("y")                       # NaN si t-1 no tiene etiqueta
    fa["cambio_log_co2"] = fa["log_co2"] - prev("log_co2")
    comb_prev = prev("combustible_1").astype("object")
    comb_act = fa["combustible_1"].astype("object")
    fa["cambio_combustible"] = (comb_prev.notna() & comb_act.notna()
                                & (comb_prev != comb_act)).astype(int)
    # Desviación respecto de la mediana histórica de la propia fuente (idea de la regla de tendencias)
    med_hist = gf["log_co2"].transform(lambda s: s.expanding().median().shift(1))
    fa["desvio_hist_co2"] = fa["log_co2"] - med_hist
    # Correcciones acumuladas en años anteriores con etiqueta
    fa["n_corr_previas"] = gf["y"].transform(lambda s: s.fillna(0).cumsum().shift(1)).fillna(0)
    fa["n_etiq_previas"] = gf["y"].transform(lambda s: s.notna().cumsum().shift(1)).fillna(0)

    # Establecimiento corregido el año anterior (alguna de sus fuentes)
    e = fa.groupby(["id_vu", "anio"])["y"].max().rename("est_corregido").reset_index()
    e["anio"] = e["anio"] + 1
    fa = fa.merge(e, on=["id_vu", "anio"], how="left").rename(columns={"est_corregido": "est_corregido_prev"})
    return fa.sort_values(["anio", "fuente"]).reset_index(drop=True)


def construir_tabla() -> pd.DataFrame:
    """Une los parquet del ETL y escribe data/processed/fuente_anio.parquet."""
    partes = sorted(DIR_PROC.glob("emisiones_*.parquet"))
    if not partes:
        raise SystemExit("No hay parquet del ETL. Corre primero: python trabajo_ml.py datos")
    df = pd.concat([pd.read_parquet(p) for p in partes], ignore_index=True)
    print(f"Filas leídas: {len(df):,}")
    log: list[str] = []
    df = limpiar(df, log)
    fa = historial(agregar(df))
    for msg in log:
        print("  ", msg)
    fa.to_parquet(DIR_PROC / "fuente_anio.parquet", index=False)
    res = fa.groupby("anio").agg(fuentes=("fuente", "size"), corregidas=("y", "sum"),
                                 tasa=("y", "mean"), solo_normativa=("solo_normativa", "sum"))
    print(res.to_string())
    print(f"Escrito {DIR_PROC / 'fuente_anio.parquet'}: {fa.shape}")
    return fa


# %% 4. Controles
# Controles de calidad del pipeline. Fallan con un mensaje claro si algo no cuadra.

def controles() -> None:
    errores, avisos = [], []

    # 1. Un parquet por año del manifiesto, con el esquema común
    anios = sorted(pd.read_csv(MANIFIESTO)["anio"]) if MANIFIESTO.exists() else []
    if not anios:
        errores.append("data/manifest.csv no tiene años procesados")
    for anio in anios:
        p = DIR_PROC / f"emisiones_{anio}.parquet"
        if not p.exists():
            errores.append(f"Falta {p.name}")
            continue
        cols = pd.read_parquet(p).columns.tolist()
        if cols != COLUMNAS:
            errores.append(f"{p.name}: columnas distintas al esquema común")

    # 2. Tabla fuente-año
    fa = pd.read_parquet(DIR_PROC / "fuente_anio.parquet")
    if fa.duplicated(["anio", "fuente"]).any():
        errores.append("fuente_anio: hay (anio, fuente) repetidos")
    etiquetados = fa[fa["validado"]]
    if not etiquetados["y"].isin([0, 1]).all():
        errores.append("fuente_anio: etiqueta fuera de {0, 1} en años validados")
    for anio, tasa in etiquetados.groupby("anio")["y"].mean().items():
        if not 0.02 <= tasa <= 0.30:
            avisos.append(f"{anio}: tasa de corrección {tasa:.1%} fuera del rango esperado")

    # 3. Sin fuga: ninguna variable del modelo depende de la validación del mismo año
    fuga = set(VARIABLES_NUM + VARIABLES_CAT) & set(POST_VALIDACION)
    if fuga:
        errores.append(f"Variables con información posterior a la validación: {sorted(fuga)}")
    faltan = [c for c in VARIABLES_NUM + VARIABLES_CAT if c not in fa]
    if faltan:
        errores.append(f"Variables declaradas que no existen en la tabla: {faltan}")

    # 4. El historial solo mira hacia atrás: el primer año de cada fuente no tiene historia
    primeros = fa.sort_values("anio").groupby("fuente").head(1)
    if primeros["corregida_prev"].notna().any() or (primeros["anios_previos"] > 0).any():
        errores.append("Historial: hay fuentes con historia en su primer año")

    for m in avisos:
        print("AVISO:", m)
    if errores:
        for m in errores:
            print("ERROR:", m)
        sys.exit(1)
    print(f"Controles OK: {len(anios)} años, {len(fa):,} fuentes-año, "
          f"{len(VARIABLES_NUM) + len(VARIABLES_CAT)} variables sin fuga.")


# %% 5. Modelos
# Comparación de modelos para predecir qué fuentes serán corregidas por el MMA.
#
# Separación temporal (D10): entrenamiento y ajuste de hiperparámetros con las fuentes de 2024
# (validación cruzada de 5 particiones, agrupada por establecimiento para que sus fuentes no
# queden repartidas); prueba con las fuentes de 2025, una sola vez, al final.
#
# Modelos: dos reglas simples (líneas base), dummy, regresión logística, random forest,
# gradient boosting y una red neuronal MLP (deep learning, como en la clase de prescriptivo).
# Ajuste completo ≈ 10–15 min con 2 núcleos; --rapido usa menos combinaciones, para probar el
# código.

SLUGS = {"Dummy": "dummy", "Regresión logística": "logistica", "Random forest": "random_forest",
         "Gradient boosting": "gradient_boosting", "Red neuronal (MLP)": "mlp"}

# Resultados de referencia (v0.4.1, reports/scoreboard.csv), para el contraste del final:
# modelo -> (AP validación cruzada, AP prueba, AUC, precisión@1000)
ESPERADO = {
    "Gradient boosting": (0.9123, 0.8951, 0.9875, 0.967),
    "Random forest": (0.8963, 0.8901, 0.9861, 0.974),
    "Red neuronal (MLP)": (0.8811, 0.8660, 0.9828, 0.969),
    "Regresión logística": (0.8084, 0.8627, 0.9773, 0.972),
    "Regla: corregida el año anterior": (np.nan, 0.5281, 0.8078, 0.720),
    "Regla: más CO₂ declarado primero": (np.nan, 0.5041, 0.9224, 0.552),
    "Dummy": (0.0946, 0.0910, 0.5000, 0.095),
}
TOLERANCIA_CONTRASTE = 0.002


def leer_meta() -> dict:
    return json.loads((DIR_MODELOS / "meta.json").read_text(encoding="utf-8"))


def escribir_meta(meta: dict) -> None:
    (DIR_MODELOS / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                           encoding="utf-8")


def prep_lineal(num, cat):
    """Logística y MLP: imputar, estandarizar y one-hot (categorías raras agrupadas)."""
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("esc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="(vacío)")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                               min_frequency=20, sparse_output=False))]), cat),
    ])


def prep_arbol(num, cat):
    """Random forest: imputar y one-hot, sin estandarizar."""
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="(vacío)")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                               min_frequency=20, sparse_output=False))]), cat),
    ])


def prep_boosting(num, cat):
    """Boosting: maneja nulos y categorías de forma nativa; solo se codifican las categorías."""
    return ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                               encoded_missing_value=np.nan), cat),
    ])


def modelos(num, cat, rapido: bool):
    """Modelo -> (pipeline, espacio de hiperparámetros, combinaciones de la búsqueda)."""
    n_iter = 4 if rapido else 12
    cat_idx = list(range(len(num), len(num) + len(cat)))
    return {
        "Dummy": (Pipeline([("prep", prep_boosting(num, cat)),
                            ("clf", DummyClassifier(strategy="prior"))]), {}, 1),
        "Regresión logística": (
            Pipeline([("prep", prep_lineal(num, cat)),
                      ("clf", LogisticRegression(max_iter=2000, random_state=SEMILLA))]),
            {"clf__C": loguniform(1e-3, 10), "clf__class_weight": [None, "balanced"]}, n_iter),
        "Random forest": (
            Pipeline([("prep", prep_arbol(num, cat)),
                      ("clf", RandomForestClassifier(n_estimators=200, n_jobs=1,
                                                     random_state=SEMILLA))]),
            {"clf__max_depth": [None, 10, 20], "clf__min_samples_leaf": randint(1, 20),
             "clf__max_features": ["sqrt", 0.3], "clf__class_weight": [None, "balanced_subsample"]},
            n_iter),
        "Gradient boosting": (
            Pipeline([("prep", prep_boosting(num, cat)),
                      ("clf", HistGradientBoostingClassifier(
                          categorical_features=cat_idx, max_iter=500, early_stopping=True,
                          random_state=SEMILLA))]),
            {"clf__learning_rate": loguniform(0.02, 0.3), "clf__max_leaf_nodes": randint(15, 64),
             "clf__min_samples_leaf": randint(10, 100), "clf__l2_regularization": loguniform(1e-3, 10)},
            n_iter),
        "Red neuronal (MLP)": (
            Pipeline([("prep", prep_lineal(num, cat)),
                      ("clf", MLPClassifier(early_stopping=True, max_iter=300, batch_size=256,
                                            random_state=SEMILLA))]),
            {"clf__hidden_layer_sizes": [(32, 16), (64, 32), (128, 64), (64, 32, 16)],
             "clf__alpha": loguniform(1e-5, 1e-1), "clf__learning_rate_init": loguniform(1e-4, 1e-2)},
            n_iter),
    }


def metricas(y, p, co2, ks=KS) -> dict:
    y = np.asarray(y, dtype=int)
    # Empates (dummy, reglas) se rompen al azar para no heredar el orden del archivo
    ruido = np.random.default_rng(SEMILLA).uniform(0, 1e-9, len(p))
    orden = np.argsort(-(np.asarray(p, float) + ruido), kind="stable")
    co2_corr = np.nansum(np.where(y == 1, co2, 0))
    m = {"AP": average_precision_score(y, p), "AUC": roc_auc_score(y, p)}
    for k in ks + [int(y.sum())]:
        top = orden[:k]
        etiqueta = "npos" if k == int(y.sum()) else str(k)
        m[f"precision@{etiqueta}"] = y[top].mean()
        m[f"recall@{etiqueta}"] = y[top].sum() / y.sum()
        m[f"co2_corregido@{etiqueta}"] = np.nansum(np.where(y[top] == 1, co2[top], 0)) / co2_corr
    return m


def desempate(df: pd.DataFrame) -> np.ndarray:
    """Desempate determinístico y pequeño para las reglas (no cambia el orden principal)."""
    return np.random.default_rng(SEMILLA).uniform(0, 1e-6, len(df))


def entrenar_modelos(rapido: bool = False) -> pd.DataFrame:
    """Benchmark: reglas, dummy, logística, random forest, boosting y MLP. Devuelve el scoreboard.

    Salidas: reports/scoreboard.csv, reports/pr_curvas.png, reports/chequeo_2023_2024.csv,
    reports/contraste.csv, models/<modelo>.joblib, models/meta.json y
    data/processed/scores_2025.parquet (probabilidad de cada modelo por fuente).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    warnings.filterwarnings("ignore", category=UserWarning)
    fa = pd.read_parquet(DIR_PROC / "fuente_anio.parquet")
    tr = fa[fa["anio"] == ANIO_TRAIN].reset_index(drop=True)
    te = fa[fa["anio"] == ANIO_TEST].reset_index(drop=True)
    num, cat = list(VARIABLES_NUM), list(VARIABLES_CAT)
    X_tr, y_tr = tr[num + cat], tr["y"].astype(int)
    X_te, y_te = te[num + cat], te["y"].astype(int)
    grupos = tr["id_vu"].astype("string").fillna(tr["fuente"])
    co2_te = te["decl_co2"].to_numpy(dtype=float)
    print(f"Entrenamiento {ANIO_TRAIN}: {len(tr):,} fuentes ({y_tr.mean():.1%} corregidas) | "
          f"Prueba {ANIO_TEST}: {len(te):,} fuentes ({y_te.mean():.1%} corregidas)")

    DIR_MODELOS.mkdir(exist_ok=True)
    DIR_REPORTES.mkdir(exist_ok=True)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    historia = te["presente_prev"].to_numpy() == 1

    filas, scores, curvas = [], {}, {}

    # Reglas simples: lo que haría una persona sin modelo
    reglas = {
        "Regla: corregida el año anterior": te["corregida_prev"].fillna(0).to_numpy(float),
        "Regla: más CO₂ declarado primero": te["log_co2"].fillna(0).to_numpy(float),
    }
    for nombre, s in reglas.items():
        s = s + desempate(te)
        m = metricas(y_te, s, co2_te)
        m.update(modelo=nombre, AP_cv=np.nan, AP_cv_sd=np.nan,
                 AP_con_historia=average_precision_score(y_te[historia], s[historia]),
                 AP_fuentes_nuevas=average_precision_score(y_te[~historia], s[~historia]),
                 segundos=0.0, hiperparametros="")
        filas.append(m)
        scores[nombre] = s
        curvas[nombre] = precision_recall_curve(y_te, s)
        print(f"  {nombre}: AP prueba {m['AP']:.3f}")

    mejores = {}
    for nombre, (pipe, espacio, n_iter) in modelos(num, cat, rapido).items():
        t = time.time()
        if espacio:
            busq = RandomizedSearchCV(pipe, espacio, n_iter=n_iter, scoring="average_precision",
                                      cv=cv, n_jobs=-1, random_state=SEMILLA, refit=True)
            busq.fit(X_tr, y_tr, groups=grupos)
            est = busq.best_estimator_
            i = busq.best_index_
            ap_cv = busq.cv_results_["mean_test_score"][i]
            ap_sd = busq.cv_results_["std_test_score"][i]
            hp = {k.replace("clf__", ""): (v if not isinstance(v, float) else round(v, 5))
                  for k, v in busq.best_params_.items()}
        else:
            est = pipe.fit(X_tr, y_tr)
            ap_cv, ap_sd, hp = y_tr.mean(), 0.0, {}
        seg = time.time() - t
        p = est.predict_proba(X_te)[:, 1]
        m = metricas(y_te, p, co2_te)
        m.update(modelo=nombre, AP_cv=ap_cv, AP_cv_sd=ap_sd,
                 AP_con_historia=average_precision_score(y_te[historia], p[historia]),
                 AP_fuentes_nuevas=average_precision_score(y_te[~historia], p[~historia]),
                 segundos=round(seg, 1), hiperparametros=json.dumps(hp, ensure_ascii=False))
        filas.append(m)
        scores[nombre] = p
        curvas[nombre] = precision_recall_curve(y_te, p)
        mejores[nombre] = est
        joblib.dump(est, DIR_MODELOS / f"{SLUGS[nombre]}.joblib")
        print(f"  {nombre}: AP cv {ap_cv:.3f} ± {ap_sd:.3f} | AP prueba {m['AP']:.3f} | {seg:.0f} s",
              flush=True)

    tabla = pd.DataFrame(filas)
    cols = ["modelo", "AP_cv", "AP_cv_sd", "AP", "AUC", "precision@500", "recall@500",
            "precision@1000", "recall@1000", "co2_corregido@1000", "precision@npos",
            "AP_con_historia", "AP_fuentes_nuevas", "segundos", "hiperparametros"]
    tabla = tabla[cols].sort_values("AP", ascending=False)
    tabla.to_csv(DIR_REPORTES / "scoreboard.csv", index=False)

    # El mejor se elige por la validación cruzada (no por la prueba)
    candidatos = tabla[tabla["modelo"].isin(mejores) & (tabla["modelo"] != "Dummy")]
    mejor = candidatos.sort_values("AP_cv", ascending=False)["modelo"].iloc[0]
    joblib.dump(mejores[mejor], DIR_MODELOS / "mejor.joblib")
    escribir_meta({"mejor_modelo": mejor, "criterio": f"mayor AP en validación cruzada {ANIO_TRAIN}",
                   "anio_entrenamiento": ANIO_TRAIN, "anio_prueba": ANIO_TEST,
                   "variables_num": num, "variables_cat": cat, "semilla": SEMILLA})

    # Scores por fuente para el dashboard
    out = te[["anio", "fuente", "id_vu", "establecimiento", "razon_social", "region", "rubro",
              "tipo_fuente", "combustible_1", "decl_co2", "presente_prev", "y"]].copy()
    for nombre, s in scores.items():
        out[f"score__{nombre}"] = s
    out["score"] = scores[mejor]
    out.to_parquet(DIR_PROC / "scores_2025.parquet", index=False)

    # Curvas precisión-recall
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for nombre, (pr, rc, _) in curvas.items():
        if nombre == "Dummy":
            continue
        estilo = "--" if nombre.startswith("Regla") else "-"
        ap_ = tabla.set_index("modelo").loc[nombre, "AP"]
        ax.plot(rc, pr, estilo, lw=2 if nombre == mejor else 1.3, label=f"{nombre} (AP {ap_:.2f})")
    ax.axhline(y_te.mean(), color="grey", lw=1, ls=":", label=f"Azar ({y_te.mean():.1%})")
    ax.set_xlabel("Recall (fracción de corregidas encontradas)")
    ax.set_ylabel("Precisión")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DIR_REPORTES / "pr_curvas.png", dpi=160)
    plt.close(fig)

    # Chequeo temporal: entrenar 2023 -> probar 2024, sin historial de etiquetas (2023 no lo tiene)
    num_sh = [c for c in num if c not in HISTORIAL_ETIQUETAS]
    params = mejores["Gradient boosting"].named_steps["clf"].get_params()
    filas_ch = []
    for a_tr, a_te in [(2023, 2024), (2024, 2025)]:
        d_tr, d_te = fa[fa["anio"] == a_tr], fa[fa["anio"] == a_te]
        pipe = Pipeline([("prep", prep_boosting(num_sh, cat)),
                         ("clf", HistGradientBoostingClassifier(**{
                             **params, "categorical_features": list(range(len(num_sh), len(num_sh) + len(cat)))}))])
        pipe.fit(d_tr[num_sh + cat], d_tr["y"].astype(int))
        p = pipe.predict_proba(d_te[num_sh + cat])[:, 1]
        filas_ch.append({"entrena": a_tr, "prueba": a_te, "modelo": "Gradient boosting sin historial de etiquetas",
                         "AP": average_precision_score(d_te["y"].astype(int), p),
                         "prevalencia": d_te["y"].mean()})
    ch = pd.DataFrame(filas_ch)
    ch.to_csv(DIR_REPORTES / "chequeo_2023_2024.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n" + tabla.drop(columns=["hiperparametros"]).round(3).to_string(index=False))
    print("\nChequeo temporal:\n" + ch.round(3).to_string(index=False))
    print(f"\nMejor modelo (por validación cruzada): {mejor}")
    contrastar(tabla, rapido)
    return tabla


def contrastar(tabla: pd.DataFrame, rapido: bool) -> pd.DataFrame:
    """Compara el scoreboard con los resultados de referencia (ESPERADO) y guarda
    reports/contraste.csv. Marca con ⚠ las diferencias mayores a TOLERANCIA_CONTRASTE."""
    metricas_contraste = {"AP_cv": "AP validación cruzada", "AP": "AP prueba", "AUC": "AUC",
                          "precision@1000": "precisión@1000"}
    obtenido = tabla.set_index("modelo")
    filas = []
    for modelo, esperados in ESPERADO.items():
        for (col, nombre), esperado in zip(metricas_contraste.items(), esperados):
            valor = obtenido.loc[modelo, col]
            dif = valor - esperado
            if rapido:
                alerta = "no aplica (--rapido)"
            else:
                alerta = "⚠" if abs(dif) > TOLERANCIA_CONTRASTE else ""
            filas.append({"modelo": modelo, "metrica": nombre, "obtenido": valor,
                          "esperado": esperado, "diferencia": dif, "alerta": alerta})
    contraste = pd.DataFrame(filas)
    contraste.to_csv(DIR_REPORTES / "contraste.csv", index=False)
    if rapido:
        print("\nContraste con lo esperado: no aplica, porque se corrió con --rapido (hay menos "
              "combinaciones de hiperparámetros). Para compararlo, corre: python trabajo_ml.py modelos")
        return contraste
    n_alertas = int((contraste["alerta"] == "⚠").sum())
    print(f"\nContraste con lo esperado (v0.4.1); ⚠ = diferencia mayor a {TOLERANCIA_CONTRASTE}:")
    print(contraste.round(4).fillna("—").to_string(index=False))
    print("Todo calza con la referencia." if n_alertas == 0
          else f"{n_alertas} diferencias mayores a {TOLERANCIA_CONTRASTE}: revisar.")
    return contraste


# %% 6. Autoencoder
# Puntaje de anomalía de cada declaración, sin usar la etiqueta.
#
# Una red neuronal aprende a reconstruir la declaración de una fuente (emisiones por
# contaminante, relaciones entre ellos, tipo de fuente y combustible) pasando por un "cuello de
# botella" de pocas neuronas. Lo que es típico se reconstruye bien; lo raro, mal. El error de
# reconstrucción es el puntaje de anomalía.
#
# Como no necesita etiqueta, se entrena con años sin validación del MMA (2019 en adelante), solo
# con años anteriores a los que se evalúan. La ventana de entrenamiento se elige con 2024 (año de
# entrenamiento del clasificador); 2025 solo se usa para reportar.

# Solo la declaración del año, con contaminantes presentes en todos los años (el metano existe
# desde 2022, así que se deja fuera).
AE_NUM = ["log_co2", "log_co", "log_nox", "log_so2", "log_mp", "log_mp10", "log_mp25",
          "log_benceno", "ratio_co_co2", "ratio_nox_co2", "ratio_so2_co2", "ratio_mp_co2",
          "share_procesos", "tiene_procesos", "share_comb2", "tiene_comb2", "co2_cero",
          "n_contaminantes"]
AE_CAT = ["tipo_fuente", "combustible_1"]


class Autoencoder:
    """Preprocesa y reconstruye; el puntaje es el error cuadrático medio por fila."""

    def __init__(self, ocultas=(32, 8, 32), semilla=SEMILLA):
        self.prep = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0,
                                                    add_indicator=True)),
                              ("esc", StandardScaler())]), AE_NUM),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="(vacío)")),
                              ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                   min_frequency=50, sparse_output=False))]), AE_CAT),
        ])
        self.red = MLPRegressor(hidden_layer_sizes=ocultas, activation="relu", alpha=1e-4,
                                batch_size=512, learning_rate_init=1e-3, max_iter=60,
                                early_stopping=True, n_iter_no_change=5, random_state=semilla)
        self.referencia: dict[str, np.ndarray] = {}

    @staticmethod
    def _tabla(df: pd.DataFrame) -> pd.DataFrame:
        t = df[AE_NUM + AE_CAT].copy()
        for c in AE_CAT:  # pd.NA no funciona con SimpleImputer
            t[c] = t[c].astype(object).where(t[c].notna(), np.nan)
        return t

    def fit(self, df: pd.DataFrame):
        X = self.prep.fit_transform(self._tabla(df))
        self.red.fit(X, X)
        err = self._error(X)
        # Distribución de referencia del error por tipo de fuente (para el percentil)
        tipos = df["tipo_fuente"].fillna("(vacío)").to_numpy()
        self.referencia = {t: np.sort(err[tipos == t]) for t in np.unique(tipos)}
        self.referencia["(todas)"] = np.sort(err)
        return self

    def _error(self, X):
        return ((self.red.predict(X) - X) ** 2).mean(axis=1)

    def error(self, df: pd.DataFrame) -> np.ndarray:
        return self._error(self.prep.transform(self._tabla(df)))

    def percentil(self, df: pd.DataFrame, err: np.ndarray) -> np.ndarray:
        """Fracción de fuentes del mismo tipo (en el entrenamiento) con error menor."""
        out = np.empty(len(err))
        for i, (t, e) in enumerate(zip(df["tipo_fuente"].fillna("(vacío)"), err)):
            ref = self.referencia.get(t)
            if ref is None or len(ref) < 30:
                ref = self.referencia["(todas)"]
            out[i] = np.searchsorted(ref, e) / len(ref)
        return out


def entrenar_autoencoder() -> None:
    """Elige la ventana, calcula la rareza de todas las fuentes y decide el modelo final.

    Salidas: data/processed/anomalia.parquet (error de reconstrucción y su percentil dentro del
    mismo tipo de fuente), reports/autoencoder.csv (desempeño solo y como variable del
    boosting), models/autoencoder.joblib y models/modelo_final.joblib; actualiza
    models/meta.json y data/processed/scores_2025.parquet.
    """
    warnings.filterwarnings("ignore")
    fa = pd.read_parquet(DIR_PROC / "fuente_anio.parquet")
    filas = []

    # 1. Elegir la ventana de entrenamiento con 2024 (no con 2025)
    resultados = {}
    for nombre, anios in VENTANAS.items():
        t = time.time()
        ae = Autoencoder().fit(fa[fa["anio"].isin(anios)])
        d24 = fa[fa["anio"] == ANIO_TRAIN]
        ap24 = average_precision_score(d24["y"], ae.error(d24))
        resultados[nombre] = (ap24, ae)
        print(f"  ventana {nombre}: AP del puntaje solo en {ANIO_TRAIN} = {ap24:.3f} "
              f"({len(fa[fa['anio'].isin(anios)]):,} fuentes, {time.time() - t:.0f} s)", flush=True)
        filas.append({"prueba": "puntaje solo", "ventana": nombre, "anio_eval": ANIO_TRAIN, "AP": ap24})
    ventana = max(resultados, key=lambda k: resultados[k][0])
    ae = resultados[ventana][1]
    print(f"Ventana elegida: {ventana}")

    # 2. Puntaje para todos los años (el autoencoder no vio 2024 ni 2025)
    err = ae.error(fa)
    anom = fa[["anio", "fuente", "tipo_fuente"]].copy()
    anom["ae_error"] = err
    anom["ae_log_error"] = np.log10(err + 1e-6)
    anom["ae_percentil_tipo"] = ae.percentil(fa, err)
    anom.drop(columns="tipo_fuente").to_parquet(DIR_PROC / "anomalia.parquet", index=False)
    joblib.dump(ae, DIR_MODELOS / "autoencoder.joblib")

    d25 = fa[fa["anio"] == ANIO_TEST]
    ap25 = average_precision_score(d25["y"], anom.loc[d25.index, "ae_error"])
    filas.append({"prueba": "puntaje solo", "ventana": ventana, "anio_eval": ANIO_TEST, "AP": ap25})
    print(f"  puntaje solo, prueba {ANIO_TEST}: AP = {ap25:.3f} (azar = {d25['y'].mean():.3f})")

    # 3. ¿Mejora al boosting como variable? Criterio fijado: validación cruzada en 2024
    meta = leer_meta()
    base = joblib.load(DIR_MODELOS / "gradient_boosting.joblib").named_steps["clf"]
    num, cat = list(VARIABLES_NUM), list(VARIABLES_CAT)
    fa["ae_log_error"] = anom["ae_log_error"]
    tr, te = fa[fa["anio"] == ANIO_TRAIN], fa[fa["anio"] == ANIO_TEST]
    grupos = tr["id_vu"].astype("string").fillna(tr["fuente"])
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    variantes = {}
    for etiqueta, nums in [("boosting sin autoencoder", num), ("boosting + autoencoder", num + ["ae_log_error"])]:
        clf = clone(base).set_params(categorical_features=list(range(len(nums), len(nums) + len(cat))))
        pipe = Pipeline([("prep", prep_boosting(nums, cat)), ("clf", clf)])
        cv_ap = cross_val_score(pipe, tr[nums + cat], tr["y"].astype(int), groups=grupos, cv=cv,
                                scoring="average_precision", n_jobs=-1)
        pipe.fit(tr[nums + cat], tr["y"].astype(int))
        p = pipe.predict_proba(te[nums + cat])[:, 1]
        ap_te = average_precision_score(te["y"], p)
        variantes[etiqueta] = (cv_ap, pipe, p, nums)
        filas.append({"prueba": etiqueta, "ventana": ventana, "anio_eval": f"cv {ANIO_TRAIN}",
                      "AP": cv_ap.mean(), "AP_sd": cv_ap.std(), "AP_prueba_2025": ap_te,
                      "AP_cv_por_particion": " ".join(f"{a:.4f}" for a in cv_ap)})
        print(f"  {etiqueta}: AP cv {ANIO_TRAIN} = {cv_ap.mean():.4f} ± {cv_ap.std():.4f} | "
              f"prueba {ANIO_TEST} = {ap_te:.4f}", flush=True)
    pd.DataFrame(filas).to_csv(DIR_REPORTES / "autoencoder.csv", index=False)

    # 4. Decisión con el criterio fijado (validación cruzada 2024) y modelo final
    sin, con = variantes["boosting sin autoencoder"], variantes["boosting + autoencoder"]
    elegido = "boosting + autoencoder" if con[0].mean() > sin[0].mean() else "boosting sin autoencoder"
    cv_ap, pipe, p, nums = variantes[elegido]
    joblib.dump(pipe, DIR_MODELOS / "modelo_final.joblib")
    nombre_final = "Gradient boosting + autoencoder" if elegido == "boosting + autoencoder" else "Gradient boosting"
    meta.update({"modelo_final": nombre_final,
                 "variables_num_final": nums, "ventana_autoencoder": ventana,
                 "mejora_cv_particiones": int((con[0] > sin[0]).sum())})
    escribir_meta(meta)
    scores = pd.read_parquet(DIR_PROC / "scores_2025.parquet")
    a25 = anom[anom["anio"] == ANIO_TEST].set_index("fuente")
    scores["ae_error"] = scores["fuente"].map(a25["ae_error"])
    scores["ae_percentil_tipo"] = scores["fuente"].map(a25["ae_percentil_tipo"])
    scores["score__Gradient boosting + autoencoder"] = con[2]
    scores["score"] = p
    scores.to_parquet(DIR_PROC / "scores_2025.parquet", index=False)
    print(f"Modelo final: {meta['modelo_final']} "
          f"(mejora en {meta['mejora_cv_particiones']} de 5 particiones de la validación cruzada)")


# %% 7. Evaluación
# segmentos(): ¿qué tan bien predice el modelo para una empresa que nunca ha estado en los datos
#   de entrenamiento? AP en la prueba 2025 por segmento, con los scores de cada modelo.
# confirmar_mlp(): en la prueba 2025 el MLP superó al boosting en establecimientos que no
#   estaban en 2024. Como ese dato viene de la prueba, no sirve para elegir modelo; se repite la
#   comparación en otro par de años (entrenar 2023 -> medir 2024), sin el historial de
#   etiquetas, que 2023 no tiene, con los hiperparámetros elegidos en la sección 5 (D16).
# robustez_semillas(): ¿las decisiones D14 (boosting por sobre random forest) y D17 (agregar el
#   autoencoder) dependen de la semilla? (D21)

def segmentos() -> pd.DataFrame:
    """AP por segmento en la prueba 2025. Salida: reports/segmentos.csv."""
    fa = pd.read_parquet(DIR_PROC / "fuente_anio.parquet", columns=["anio", "id_vu"])
    s = pd.read_parquet(DIR_PROC / "scores_2025.parquet")
    vistos = set(fa.loc[fa["anio"] == ANIO_TRAIN, "id_vu"])
    segmentos_ = {
        "Todas las fuentes": pd.Series(True, index=s.index),
        "Fuente presente el año anterior": s["presente_prev"] == 1,
        "Fuente nueva": s["presente_prev"] == 0,
        f"Establecimiento visto en {ANIO_TRAIN}": s["id_vu"].isin(vistos),
        "Establecimiento nunca visto": ~s["id_vu"].isin(vistos),
    }
    filas = []
    for seg, m in segmentos_.items():
        fila = {"segmento": seg, "fuentes": int(m.sum()), "tasa_correccion": s.loc[m, "y"].mean()}
        for c in [c for c in s.columns if c.startswith("score__")]:
            fila[c.removeprefix("score__")] = average_precision_score(s.loc[m, "y"], s.loc[m, c])
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(DIR_REPORTES / "segmentos.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"Precisión promedio (AP) por segmento, prueba {ANIO_TEST}:")
    print(tabla.round(3).to_string(index=False))
    return tabla


def confirmar_mlp() -> pd.DataFrame:
    """Boosting, MLP, RF y logística en establecimientos nuevos, para 2023->2024 y 2024->2025.
    Salida: reports/confirmacion_mlp.csv."""
    warnings.filterwarnings("ignore")
    fa = pd.read_parquet(DIR_PROC / "fuente_anio.parquet")
    num = [c for c in VARIABLES_NUM if c not in HISTORIAL_ETIQUETAS]
    cat = list(VARIABLES_CAT)
    archivos = {"Gradient boosting": "gradient_boosting", "Red neuronal (MLP)": "mlp",
                "Random forest": "random_forest", "Regresión logística": "logistica"}

    def armar(archivo):
        clf = clone(joblib.load(DIR_MODELOS / f"{archivo}.joblib").named_steps["clf"])
        if archivo == "gradient_boosting":
            clf.set_params(categorical_features=list(range(len(num), len(num) + len(cat))))
            prep = prep_boosting(num, cat)
        elif archivo == "random_forest":
            prep = prep_arbol(num, cat)
        else:
            prep = prep_lineal(num, cat)
        return Pipeline([("prep", prep), ("clf", clf)])

    filas = []
    for a_tr, a_te in [(2023, 2024), (2024, 2025)]:
        tr, te = fa[fa["anio"] == a_tr], fa[fa["anio"] == a_te]
        nuevo = (~te["id_vu"].isin(set(tr["id_vu"]))).to_numpy()
        y = te["y"].astype(int).to_numpy()
        for nombre, archivo in archivos.items():
            p = armar(archivo).fit(tr[num + cat], tr["y"].astype(int)).predict_proba(te[num + cat])[:, 1]
            filas.append({"entrena": a_tr, "prueba": a_te, "modelo": nombre,
                          "AP_todas": average_precision_score(y, p),
                          "AP_establecimientos_nuevos": average_precision_score(y[nuevo], p[nuevo]),
                          "fuentes_nuevas": int(nuevo.sum()), "tasa_nuevas": y[nuevo].mean()})
            print(f"  {a_tr}->{a_te} {nombre}: AP {filas[-1]['AP_todas']:.3f} | "
                  f"establecimientos nuevos {filas[-1]['AP_establecimientos_nuevos']:.3f}", flush=True)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(DIR_REPORTES / "confirmacion_mlp.csv", index=False)
    return tabla


def robustez_semillas() -> pd.DataFrame:
    """Repite la comparación random forest / boosting / boosting + autoencoder con cada semilla
    de SEMILLAS_ROBUSTEZ. Salida: reports/robustez_semillas.csv.

    Hiperparámetros fijos (los elegidos en la sección 5, leídos de models/); con cada semilla
    cambian solo el random_state del modelo, las particiones de la validación cruzada 2024
    (agrupada por establecimiento) y, para la variante con autoencoder, el entrenamiento del
    autoencoder (misma ventana elegida). Con la semilla 42 reproduce el benchmark.
    """
    warnings.filterwarnings("ignore")
    fa = pd.read_parquet(DIR_PROC / "fuente_anio.parquet")
    ventana = leer_meta()["ventana_autoencoder"]
    num, cat = list(VARIABLES_NUM), list(VARIABLES_CAT)
    num_ae = num + ["ae_log_error"]
    rf = joblib.load(DIR_MODELOS / "random_forest.joblib")
    gb = joblib.load(DIR_MODELOS / "gradient_boosting.joblib")
    es_tr = (fa["anio"] == ANIO_TRAIN).to_numpy()
    es_te = (fa["anio"] == ANIO_TEST).to_numpy()
    y_tr, y_te = fa.loc[es_tr, "y"].astype(int), fa.loc[es_te, "y"].astype(int)
    grupos = fa.loc[es_tr, "id_vu"].astype("string").fillna(fa.loc[es_tr, "fuente"])

    filas = []
    for i, semilla in enumerate(SEMILLAS_ROBUSTEZ, 1):
        t = time.time()
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semilla)
        ae = Autoencoder(semilla=semilla).fit(fa[fa["anio"].isin(VENTANAS[ventana])])
        datos = fa.assign(ae_log_error=np.log10(ae.error(fa) + 1e-6))
        tr, te = datos[es_tr], datos[es_te]
        variantes = {
            "Random forest": (clone(rf).set_params(clf__random_state=semilla), num),
            "Gradient boosting": (clone(gb).set_params(clf__random_state=semilla), num),
            "Gradient boosting + autoencoder": (Pipeline([
                ("prep", prep_boosting(num_ae, cat)),
                ("clf", clone(gb.named_steps["clf"]).set_params(
                    categorical_features=list(range(len(num_ae), len(num_ae) + len(cat))),
                    random_state=semilla))]), num_ae),
        }
        for modelo, (pipe, nums) in variantes.items():
            cv_ap = cross_val_score(pipe, tr[nums + cat], y_tr, groups=grupos, cv=cv,
                                    scoring="average_precision", n_jobs=-1)
            pipe.fit(tr[nums + cat], y_tr)
            ap_te = average_precision_score(y_te, pipe.predict_proba(te[nums + cat])[:, 1])
            filas.append({"semilla": semilla, "modelo": modelo, "AP_cv": cv_ap.mean(),
                          "AP_cv_sd": cv_ap.std(), "AP_prueba_2025": ap_te})
        print(f"  semilla {semilla} ({i}/{len(SEMILLAS_ROBUSTEZ)}, {time.time() - t:.0f} s): "
              + " | ".join(f"{f['modelo']} {f['AP_cv']:.4f} cv / {f['AP_prueba_2025']:.4f} prueba"
                           for f in filas[-len(variantes):]), flush=True)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(DIR_REPORTES / "robustez_semillas.csv", index=False)

    # Resumen: promedio ± desviación entre semillas y en cuántas semillas gana cada modelo
    n = len(SEMILLAS_ROBUSTEZ)
    gana_cv = tabla.loc[tabla.groupby("semilla")["AP_cv"].idxmax(), "modelo"].value_counts()
    gana_te = tabla.loc[tabla.groupby("semilla")["AP_prueba_2025"].idxmax(), "modelo"].value_counts()
    print(f"\nRobustez con {n} semillas {SEMILLAS_ROBUSTEZ} (promedio ± desviación estándar):")
    for modelo, d in tabla.groupby("modelo", sort=False):
        print(f"  {modelo}: AP cv {d['AP_cv'].mean():.4f} ± {d['AP_cv'].std():.4f} | "
              f"AP prueba {d['AP_prueba_2025'].mean():.4f} ± {d['AP_prueba_2025'].std():.4f} | "
              f"gana en AP cv {gana_cv.get(modelo, 0)}/{n} | gana en prueba {gana_te.get(modelo, 0)}/{n}")
    cv_ = tabla.pivot(index="semilla", columns="modelo", values="AP_cv")
    gb_rf = int((cv_["Gradient boosting"] > cv_["Random forest"]).sum())
    ae_gb = int((cv_["Gradient boosting + autoencoder"] > cv_["Gradient boosting"]).sum())
    print(f"  Boosting supera a random forest en AP cv en {gb_rf} de {n} semillas (D14).")
    print(f"  Boosting + autoencoder supera al boosting solo en AP cv en {ae_gb} de {n} semillas (D17).")
    return tabla


# %% 8. Simulador
# Simulador para la empresa: riesgo de corrección, motivos y "¿qué pasa si…?". Para una fuente
# (o una declaración modificada):
#   riesgo()      probabilidad de que el MMA la corrija, según el modelo final
#   explicar()    qué variables empujan ese riesgo (valores SHAP, clase de diagnóstico)
#   anomalia()    qué tan rara es la declaración frente a fuentes del mismo tipo (autoencoder)
#   comparar()    sus valores frente a los típicos de fuentes parecidas (mismo tipo y combustible)
#   recalcular()  rehace todas las variables derivadas cuando la empresa cambia un valor

CONTAM_DECL = {"co2": "CO₂", "co": "CO", "nox": "NOx", "so2": "SO₂", "mp": "MP", "mp10": "MP10",
               "mp25": "MP2,5", "benceno": "Benceno", "ch4": "Metano"}
NOMBRES = {
    "log_co2": "CO₂ declarado", "log_co": "CO declarado", "log_nox": "NOx declarado",
    "log_so2": "SO₂ declarado", "log_mp": "MP declarado", "log_mp10": "MP10 declarado",
    "log_mp25": "MP2,5 declarado", "log_benceno": "Benceno declarado", "log_ch4": "Metano declarado",
    "ratio_co_co2": "Relación CO / CO₂", "ratio_nox_co2": "Relación NOx / CO₂",
    "ratio_so2_co2": "Relación SO₂ / CO₂", "ratio_mp_co2": "Relación MP / CO₂",
    "share_procesos": "Peso de las emisiones de procesos", "tiene_procesos": "Declara emisiones de procesos",
    "share_comb2": "Peso del combustible secundario", "tiene_comb2": "Usa combustible secundario",
    "co2_cero": "CO₂ declarado en cero", "n_contaminantes": "N.º de contaminantes declarados",
    "fuentes_establecimiento": "N.º de fuentes del establecimiento",
    "log_co2_establecimiento": "CO₂ total del establecimiento",
    "peso_en_establecimiento": "Peso de la fuente en el establecimiento",
    "presente_prev": "Declaró el año anterior", "anios_previos": "Años previos en el registro",
    "fuente_nueva": "Fuente nueva", "corregida_prev": "Corregida el año anterior",
    "cambio_log_co2": "Cambio de CO₂ vs. año anterior", "cambio_combustible": "Cambió de combustible",
    "desvio_hist_co2": "Desvío de CO₂ vs. su historia", "n_corr_previas": "Correcciones en años previos",
    "n_etiq_previas": "Años previos con validación", "est_corregido_prev": "Establecimiento corregido el año anterior",
    "ae_log_error": "Rareza de la declaración (autoencoder)",
    "tipo_fuente": "Tipo de fuente", "combustible_1": "Combustible principal", "rubro": "Rubro",
    "region": "Región",
}


class Simulador:
    def __init__(self, anio_ref: int = ANIO_TRAIN):
        warnings.filterwarnings("ignore")
        self.meta = leer_meta()
        self.modelo = joblib.load(DIR_MODELOS / "modelo_final.joblib")
        self.ae = joblib.load(DIR_MODELOS / "autoencoder.joblib")
        self.num = self.meta["variables_num_final"]
        self.cat = list(VARIABLES_CAT)
        fa = pd.read_parquet(DIR_PROC / "fuente_anio.parquet")
        anom = pd.read_parquet(DIR_PROC / "anomalia.parquet")
        self.datos = fa.merge(anom, on=["anio", "fuente"], how="left")
        # Referencia para comparar y para SHAP: el año con que se entrenó el modelo
        self.ref = self.datos[self.datos["anio"] == anio_ref].reset_index(drop=True)
        self._fondo = self.ref.sample(150, random_state=SEMILLA)[self.num + self.cat]

    # ------------------------------------------------------------------ datos
    def fuente(self, codigo: str, anio: int = ANIO_TEST) -> pd.Series:
        f = self.datos[(self.datos["fuente"] == codigo) & (self.datos["anio"] == anio)]
        if f.empty:
            raise KeyError(f"No existe la fuente {codigo} en {anio}")
        return f.iloc[0].copy()

    def _tipar(self, X: pd.DataFrame) -> pd.DataFrame:
        """Mismos tipos que en el entrenamiento (el codificador de categorías los exige)."""
        X = X.copy()
        for c in self.num:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(self.datos[c].dtype)
        for c in self.cat:
            X[c] = X[c].astype(self.datos[c].dtype)
        return X

    def _X(self, fila: pd.Series) -> pd.DataFrame:
        return self._tipar(pd.DataFrame([fila[self.num + self.cat]]))

    # ------------------------------------------------------------------ resultados
    def riesgo(self, fila: pd.Series) -> float:
        return float(self.modelo.predict_proba(self._X(fila))[:, 1][0])

    def anomalia(self, fila: pd.Series) -> dict:
        df = pd.DataFrame([fila])
        err = self.ae.error(df)
        return {"error": float(err[0]), "percentil_tipo": float(self.ae.percentil(df, err)[0])}

    def explicar(self, fila: pd.Series, n: int = 6) -> pd.DataFrame:
        """Valores SHAP (permutaciones): cuánto sube o baja el riesgo cada variable.

        SHAP necesita números, así que las categorías se pasan como códigos enteros y se
        traducen de vuelta antes de llamar al modelo.
        """
        import shap

        cols = self.num + self.cat
        if not hasattr(self, "_codigos"):
            self._codigos = {c: list(pd.Series(self.datos[c].dropna().unique()).astype(str)) for c in self.cat}

        def a_codigos(X):
            X = X.copy()
            for c in self.cat:
                idx = {v: i for i, v in enumerate(self._codigos[c])}
                X[c] = X[c].map(lambda v: idx.get(str(v), -1) if pd.notna(v) else -1)
            return X.astype(float)

        def f(arr):
            X = pd.DataFrame(arr, columns=cols)
            for c in self.cat:
                cats = self._codigos[c]
                X[c] = [cats[int(i)] if 0 <= int(i) < len(cats) else np.nan for i in X[c]]
            return self.modelo.predict_proba(self._tipar(X))[:, 1]

        fondo = a_codigos(self._fondo).to_numpy()
        masker = shap.maskers.Independent(fondo, max_samples=len(fondo))
        exp = shap.PermutationExplainer(f, masker, seed=SEMILLA)
        x_original = self._X(fila)
        sv = exp(a_codigos(x_original).to_numpy(), max_evals=2 * len(cols) + 1, silent=True)
        tabla = pd.DataFrame({"variable": cols, "valor": x_original.iloc[0].values, "shap": sv.values[0]})
        tabla["nombre"] = tabla["variable"].map(NOMBRES).fillna(tabla["variable"])
        tabla["valor_legible"] = [self.legible(fila, v) for v in tabla["variable"]]
        tabla["efecto"] = np.where(tabla["shap"] > 0, "sube el riesgo", "baja el riesgo")
        return tabla.reindex(tabla["shap"].abs().sort_values(ascending=False).index).head(n)

    def legible(self, fila: pd.Series, var: str) -> str:
        """Valor de una variable en unidades que entiende la empresa."""
        v = fila.get(var)
        if var.startswith("log_") and var != "log_co2_establecimiento":
            d = fila.get(f"decl_{var[4:]}")
            return "no declara" if pd.isna(d) else f"{d:,.3g} t/año"
        if var == "log_co2_establecimiento":
            return f"{np.expm1(v):,.0f} t/año"
        if var.startswith("ratio_"):
            c = var.split("_")[1]
            co2, x = fila.get("decl_co2"), fila.get(f"decl_{c}")
            return "—" if pd.isna(x) or not co2 else f"{1000 * x / co2:,.3g} kg por t de CO₂"
        if var == "ae_log_error":
            return f"más rara que el {self.anomalia(fila)['percentil_tipo']:.0%} de su tipo"
        if var in ("share_procesos", "share_comb2", "peso_en_establecimiento"):
            return "—" if pd.isna(v) else f"{v:.0%}"
        if var in ("corregida_prev", "est_corregido_prev"):
            return "sin dato" if pd.isna(v) else ("sí" if v == 1 else "no")
        if var in ("tiene_procesos", "tiene_comb2", "co2_cero", "presente_prev", "fuente_nueva",
                   "cambio_combustible"):
            return "sí" if v == 1 else "no"
        if var in ("cambio_log_co2", "desvio_hist_co2"):
            return "sin historia" if pd.isna(v) else f"×{np.exp(v):,.2g}"
        return str(v)

    def comparar(self, fila: pd.Series) -> pd.DataFrame:
        """Valores de la fuente frente a fuentes del mismo tipo y combustible (año de referencia)."""
        similares = self.ref[(self.ref["tipo_fuente"] == fila["tipo_fuente"])
                             & (self.ref["combustible_1"] == fila["combustible_1"])]
        grupo = f"{fila['tipo_fuente']} con {fila['combustible_1']}"
        if len(similares) < 30:
            similares = self.ref[self.ref["tipo_fuente"] == fila["tipo_fuente"]]
            grupo = f"{fila['tipo_fuente']} (todos los combustibles)"

        def razon(d, c):
            return d[f"decl_{c}"] / d["decl_co2"].where(d["decl_co2"] > 0)
        filas = []
        indicadores = {"CO₂ declarado (t/año)": lambda d: d["decl_co2"],
                       "NOx / CO₂ (kg por t)": lambda d: 1000 * razon(d, "nox"),
                       "CO / CO₂ (kg por t)": lambda d: 1000 * razon(d, "co"),
                       "MP / CO₂ (kg por t)": lambda d: 1000 * razon(d, "mp"),
                       "Peso de emisiones de procesos": lambda d: d["share_procesos"]}
        uno = pd.DataFrame([fila])
        for nombre, fn in indicadores.items():
            ref = pd.to_numeric(fn(similares), errors="coerce").dropna()
            v = pd.to_numeric(fn(uno), errors="coerce").iloc[0]
            filas.append({"indicador": nombre, "tu_fuente": v, "típico (mediana)": ref.median(),
                          "percentil": (ref < v).mean() if pd.notna(v) and len(ref) else np.nan,
                          "grupo": grupo, "n_grupo": len(similares)})
        return pd.DataFrame(filas)

    # ------------------------------------------------------------------ qué pasa si
    def recalcular(self, fila: pd.Series, cambios: dict) -> pd.Series:
        """Aplica cambios a la declaración y rehace las variables derivadas.

        Claves admitidas: decl_<contaminante> (t/año), share_procesos (0–1), combustible_1 y
        escala (multiplica todos los contaminantes; sirve para probar un error de unidades).
        """
        nueva = fila.copy()
        log_co2_viejo = nueva["log_co2"]
        co2_viejo = nueva["decl_co2"]
        cambios = dict(cambios)
        escala = cambios.pop("escala", None)
        if escala is not None:
            for c in CONTAM_DECL:
                if pd.notna(nueva.get(f"decl_{c}")):
                    nueva[f"decl_{c}"] = nueva[f"decl_{c}"] * escala
        for k, v in cambios.items():
            if k.startswith("decl_") or k in ("share_procesos", "combustible_1"):
                nueva[k] = v
            else:
                raise KeyError(f"No se puede simular un cambio en {k}")
        for c in CONTAM_DECL:
            d = nueva.get(f"decl_{c}")
            nueva[f"log_{c}"] = np.log1p(max(d, 0)) if pd.notna(d) else np.nan
        for c in ["co", "nox", "so2", "mp"]:
            nueva[f"ratio_{c}_co2"] = nueva[f"log_{c}"] - np.log1p(max(nueva["decl_co2"] or 0, 0))
        nueva["co2_cero"] = int((nueva["decl_co2"] or 0) <= 0)
        nueva["tiene_procesos"] = int((nueva["share_procesos"] or 0) > 0)
        # Variables que comparan con el pasado: se conserva el valor del pasado
        if pd.notna(nueva["cambio_log_co2"]):
            nueva["cambio_log_co2"] = nueva["log_co2"] - (log_co2_viejo - fila["cambio_log_co2"])
        if pd.notna(nueva["desvio_hist_co2"]):
            nueva["desvio_hist_co2"] = nueva["log_co2"] - (log_co2_viejo - fila["desvio_hist_co2"])
        if "combustible_1" in cambios:
            nueva["cambio_combustible"] = 1
        # Establecimiento: se reemplaza el CO₂ de esta fuente en el total
        total_viejo = np.expm1(fila["log_co2_establecimiento"])
        total = max(total_viejo - (co2_viejo or 0) + (nueva["decl_co2"] or 0), 0)
        nueva["log_co2_establecimiento"] = np.log1p(total)
        nueva["peso_en_establecimiento"] = (nueva["decl_co2"] or 0) / total if total > 0 else 0
        # Rareza de la nueva declaración
        if "ae_log_error" in self.num:
            nueva["ae_log_error"] = np.log10(self.anomalia(nueva)["error"] + 1e-6)
        return nueva


def ejemplos() -> None:
    """Ejemplos del simulador en consola, con dos calderas reales de 2025."""
    sim = Simulador()
    pd.set_option("display.width", 200)
    s = pd.read_parquet(DIR_PROC / "scores_2025.parquet")
    casos = {
        "corregida, riesgo alto": s[(s["y"] == 1) & s["tipo_fuente"].str.contains("Caldera", na=False)]
                                  .sort_values("score").iloc[-50]["fuente"],
        "no corregida, riesgo bajo": s[(s["y"] == 0) & s["tipo_fuente"].str.contains("Caldera", na=False)]
                                     .sort_values("score").iloc[len(s) // 20]["fuente"],
    }
    for titulo, codigo in casos.items():
        fila = sim.fuente(codigo)
        print(f"\n=== {titulo}: {codigo} · {fila['tipo_fuente']} · {fila['combustible_1']} · "
              f"corregida en {ANIO_TEST}: {'sí' if fila['y'] == 1 else 'no'}")
        print(f"Riesgo: {sim.riesgo(fila):.1%} | rareza: más rara que el "
              f"{sim.anomalia(fila)['percentil_tipo']:.0%} de su tipo")
        print(sim.explicar(fila)[["nombre", "valor_legible", "shap", "efecto"]].round(3).to_string(index=False))
        print(sim.comparar(fila).drop(columns=["grupo"]).round(3).to_string(index=False))
        for f in (0.001, 1000):
            nueva = sim.recalcular(fila, {"escala": f})
            print(f"¿Y si todo estuviera ×{f:g} (error de unidades)? Riesgo {sim.riesgo(fila):.1%} → "
                  f"{sim.riesgo(nueva):.1%}")


# %% 9. Ejecución
PASOS = {
    "datos": "ETL + tabla fuente-año + controles",
    "modelos": "benchmark de los 7 modelos + contraste",
    "autoencoder": "rareza + modelo final",
    "evaluar": "segmentos + confirmación MLP + robustez",
    "simulador": "ejemplos del simulador en consola",
}
_SALIDAS_AUTOENCODER = [DIR_MODELOS / "autoencoder.joblib", DIR_MODELOS / "modelo_final.joblib",
                        DIR_PROC / "anomalia.parquet", DIR_MODELOS / "meta.json"]
# Paso -> (paso previo, archivos que deja el paso previo y que este necesita)
REQUISITOS = {
    "modelos": ("datos", [DIR_PROC / "fuente_anio.parquet"]),
    "autoencoder": ("modelos", [DIR_MODELOS / "gradient_boosting.joblib", DIR_MODELOS / "meta.json",
                                DIR_PROC / "scores_2025.parquet"]),
    "evaluar": ("autoencoder", _SALIDAS_AUTOENCODER),
    "simulador": ("autoencoder", _SALIDAS_AUTOENCODER),
}


def revisar_requisitos(paso: str) -> None:
    """Se detiene con un mensaje claro si falta lo que deja el paso previo."""
    previo, rutas = REQUISITOS[paso]
    for ruta in rutas:
        if not ruta.exists():
            raise SystemExit(f"Falta {ruta.relative_to(RAIZ).as_posix()}. "
                             f"Corre primero: python trabajo_ml.py {previo}")
    if previo == "autoencoder" and "modelo_final" not in leer_meta():
        # 'modelos' reescribe meta.json: el modelo final quedó de una corrida anterior
        raise SystemExit("models/meta.json no tiene el modelo final (se volvió a correr 'modelos'). "
                         "Corre primero: python trabajo_ml.py autoencoder")


def duracion(segundos: float) -> str:
    m, s = divmod(round(segundos), 60)
    return f"{m} min {s:02d} s" if m else f"{s} s"


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # CO₂ y ⚠ no existen en cp1252 (Windows redirigido)
    ap = argparse.ArgumentParser(prog="python trabajo_ml.py",
                                 description="Priorización de revisión de declaraciones de emisiones (RETC).")
    sub = ap.add_subparsers(dest="comando", required=True, metavar="comando")
    p = sub.add_parser("datos", help=PASOS["datos"])
    p.add_argument("--anios", type=int, nargs="+", help="años a procesar en el ETL (por defecto, todos)")
    for comando, ayuda in (("modelos", PASOS["modelos"]), ("todo", "todo lo anterior, en orden")):
        p = sub.add_parser(comando, help=ayuda)
        p.add_argument("--rapido", action="store_true",
                       help="menos combinaciones de hiperparámetros, para probar el código")
    for comando in ("autoencoder", "evaluar", "simulador"):
        sub.add_parser(comando, help=PASOS[comando])
    args = ap.parse_args(argv)

    pasos = list(PASOS) if args.comando == "todo" else [args.comando]
    tiempos = {}
    for paso in pasos:
        if paso in REQUISITOS:
            revisar_requisitos(paso)
        print(f"\n===== {paso}: {PASOS[paso]}", flush=True)
        t = time.time()
        if paso == "datos":
            print("== 1/3 ETL")
            etl(getattr(args, "anios", None))
            print("== 2/3 Tabla fuente-año")
            construir_tabla()
            print("== 3/3 Controles")
            controles()
        elif paso == "modelos":
            entrenar_modelos(rapido=args.rapido)
        elif paso == "autoencoder":
            entrenar_autoencoder()
        elif paso == "evaluar":
            print("== 1/3 Segmentos")
            segmentos()
            print("== 2/3 Confirmación MLP")
            confirmar_mlp()
            print("== 3/3 Robustez con varias semillas")
            robustez_semillas()
        elif paso == "simulador":
            ejemplos()
        tiempos[paso] = time.time() - t
        print(f"\n⏱ {paso}: {duracion(tiempos[paso])}", flush=True)
    if len(tiempos) > 1:
        print("\nTiempos: " + " | ".join(f"{k} {duracion(v)}" for k, v in tiempos.items())
              + f" | total {duracion(sum(tiempos.values()))}")


if __name__ == "__main__":
    # Se importa a sí mismo para que los modelos guardados apunten a trabajo_ml.Autoencoder y
    # no a __main__.Autoencoder (si no, otros archivos, como la futura app, no podrían cargarlos).
    import trabajo_ml

    trabajo_ml.main()
