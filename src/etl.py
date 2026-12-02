"""ETL de emisiones al aire de fuentes puntuales (RETC, MMA).

Extrae los archivos anuales publicados por el MMA (CSV o XLSX, con esquemas de columnas
distintos según el año), los lleva a un esquema común y guarda un parquet por año.

Uso:
    python src/etl.py                # procesa todos los años de config.toml
    python src/etl.py --anios 2025   # procesa solo los años indicados

Salidas:
    data/processed/emisiones_<año>.parquet   una fila por establecimiento × fuente × contaminante
    data/manifest.csv                        archivo, versión MMA, fecha de extracción, sha256, filas
    reports/etl_log.csv                      cada decisión de limpieza con su número de filas
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import tomllib
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------------------
# Esquema común y reglas (las reglas que dependen del formato están en reglas.yaml)
# --------------------------------------------------------------------------------------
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


def clave(texto) -> str:
    """Texto sin tildes, en minúscula y con espacios simples (para comparar nombres)."""
    t = unicodedata.normalize("NFKD", str(texto))
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return " ".join(t.replace("_", " ").lower().split())


def cargar_reglas(ruta: Path | None = None) -> dict:
    with open(ruta or RAIZ / "reglas.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


REGLAS = cargar_reglas()
ESQUEMAS = {k: v["columnas"] for k, v in REGLAS["esquemas"].items()}
MINIMAS = list(REGLAS["minimas"])
RECOMENDADAS = list(REGLAS["recomendadas"])
NULOS = {str(x).lower() for x in REGLAS["nulos"]}
CONTAMINANTES_EN = set(REGLAS["contaminantes_canonicos"])
# clave del nombre -> nombre canónico en inglés (los nombres en inglés se reconocen solos)
CONTAMINANTES = {clave(k): v for k, v in REGLAS["contaminantes"].items()}
CONTAMINANTES.update({clave(v): v for v in CONTAMINANTES_EN})
REGIONES = dict(REGLAS["regiones"])
TIPOS_FUENTE = dict(REGLAS["tipos_fuente"])
LAT, LON = REGLAS["coordenadas"]["lat"], REGLAS["coordenadas"]["lon"]


def _sinonimos() -> dict[str, str]:
    """clave de un encabezado -> columna común (esquemas + sinónimos + el nombre común)."""
    s: dict[str, str] = {}
    for comun, lista in REGLAS["sinonimos"].items():
        for nombre in lista:
            s.setdefault(clave(nombre), comun)
    for mapa in ESQUEMAS.values():
        for original, comun in mapa.items():
            s.setdefault(clave(original), comun)
    for c in COLUMNAS:
        s.setdefault(clave(c), c)
    return s


SINONIMOS = _sinonimos()


class ColumnasFaltantes(ValueError):
    """El archivo no trae (o no se reconocen) columnas que el modelo necesita."""

    def __init__(self, faltan: list[str], mapa: dict[str, str], columnas: list[str]):
        self.faltan, self.mapa, self.columnas = faltan, mapa, columnas
        super().__init__(f"Faltan columnas: {faltan}")


# --------------------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------------------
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
    """Esquema conocido del MMA según sus columnas (orden de reglas.yaml), o None."""
    c = set(columnas)
    for nombre, esq in REGLAS["esquemas"].items():
        if all(col in c for col in esq["detectar_si"]):
            return nombre
    return None


def mapear_columnas(columnas: list[str]) -> tuple[str, dict[str, str]]:
    """Devuelve (esquema, mapa original -> común). Sin esquema conocido, usa sinónimos."""
    esquema = detectar_esquema(columnas)
    if esquema:
        mapa = ESQUEMAS[esquema]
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


# --------------------------------------------------------------------------------------
# Extracción
# --------------------------------------------------------------------------------------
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

    Devuelve los datos y los metadatos de la hoja 'Resumen' si existe (versión MMA).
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


# --------------------------------------------------------------------------------------
# Transformación
# --------------------------------------------------------------------------------------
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
    if anio is None and "anio" not in mapa.values():
        raise ColumnasFaltantes(["anio"], mapa, list(df.columns))
    if anio is None:
        col_anio = next(k for k, v in mapa.items() if v == "anio")
        anio = int(pd.to_numeric(df[col_anio], errors="coerce").mode().iloc[0])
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


# --------------------------------------------------------------------------------------
# Carga
# --------------------------------------------------------------------------------------
def cargar_config() -> dict:
    with open(RAIZ / "config.toml", "rb") as f:
        return tomllib.load(f)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--anios", type=int, nargs="*", help="Años a procesar (por defecto, todos).")
    args = ap.parse_args(argv)

    cfg = cargar_config()
    raw = RAIZ / cfg["rutas"]["raw"]
    proc = RAIZ / cfg["rutas"]["processed"]
    rep = RAIZ / cfg["rutas"]["reports"]
    proc.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)

    archivos = cfg["archivos"]
    if args.anios:
        archivos = [a for a in archivos if a["anio"] in args.anios]
    log = Bitacora()
    manifiesto = []
    for a in archivos:
        ruta = raw / a["archivo"]
        print(f"→ {a['anio']}: {ruta.name}", flush=True)
        if not ruta.exists():
            sys.exit(f"No existe {ruta}. Descárgalo del portal del RETC y déjalo en {raw}.")
        df, meta = extraer(ruta)
        limpio = transformar(df, a["anio"], log)
        limpio.to_parquet(proc / f"emisiones_{a['anio']}.parquet", index=False)
        manifiesto.append({
            "anio": a["anio"], "archivo": a["archivo"], "bytes": ruta.stat().st_size,
            "sha256": sha256(ruta), "version_mma": meta["version_mma"],
            "fecha_extraccion_mma": meta["fecha_extraccion_mma"], "filas_crudas": len(df),
            "filas_procesadas": len(limpio), "procesado": datetime.now().isoformat(timespec="seconds"),
        })

    ruta_man = RAIZ / "data" / "manifest.csv"
    man = pd.DataFrame(manifiesto)
    if ruta_man.exists():
        viejo = pd.read_csv(ruta_man)
        man = pd.concat([viejo[~viejo["anio"].isin(man["anio"])], man], ignore_index=True)
    man.sort_values("anio").to_csv(ruta_man, index=False)
    log.guardar(rep / "etl_log.csv", [a["anio"] for a in archivos])
    print(f"Listo: {len(archivos)} años procesados.")


if __name__ == "__main__":
    main()
