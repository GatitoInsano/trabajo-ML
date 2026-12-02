"""Tabla fuente-año: etiqueta de corrección y variables para el modelo.

Lee los parquet anuales del ETL y construye una fila por fuente emisora y año.

Etiqueta (solo años con emisión validada por el MMA, 2023 en adelante):
    una fila contaminante está corregida si su origen es RUEA y la emisión RETC
    validada es menor que la emisión declarada; una fuente-año está corregida si
    alguna de sus filas lo está. Las filas de origen normativo (DS 63/2022, DS 13/2011,
    DS 28/2013) son reemplazos por mediciones, no correcciones, y no cuentan.

Variables: solo información disponible al momento de declarar (la declaración del año
y los años anteriores). Nunca se usa la emisión validada del mismo año.

Uso:
    python src/features.py
Salida:
    data/processed/fuente_anio.parquet
"""
from __future__ import annotations

import tomllib
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
TOL = 1e-6  # tolerancia relativa para decidir que retc < declarado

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


def clave(texto: str) -> str:
    t = unicodedata.normalize("NFKD", str(texto))
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return " ".join(t.lower().split())


def armonizar(df: pd.DataFrame, col: str) -> tuple[pd.Series, int]:
    """Une grafías que solo difieren en tildes o mayúsculas; se queda con la más frecuente."""
    s = df[col].astype("string")
    k = s.map(clave, na_action="ignore")
    conteo = pd.DataFrame({"k": k, "s": s}).dropna().value_counts().reset_index()
    preferida = conteo.drop_duplicates("k").set_index("k")["s"]
    nueva = k.map(preferida)
    cambiadas = int((nueva.notna() & (nueva != s)).sum())
    return nueva.astype("string"), cambiadas


def cargar(proc: Path) -> pd.DataFrame:
    partes = sorted(proc.glob("emisiones_*.parquet"))
    if not partes:
        raise SystemExit("No hay parquet del ETL. Corre primero: python src/etl.py")
    return pd.concat([pd.read_parquet(p) for p in partes], ignore_index=True)


# Variables que se calculan con la historia de la fuente (se rehacen en historial()).
HISTORIA = ["presente_prev", "anios_previos", "fuente_nueva", "corregida_prev", "cambio_log_co2",
            "cambio_combustible", "desvio_hist_co2", "n_corr_previas", "n_etiq_previas",
            "est_corregido_prev"]


def armonizar_con(s: pd.Series, referencia: pd.Series) -> pd.Series:
    """Lleva cada valor a la grafía que tiene en los datos de referencia (si existe)."""
    ref = pd.Series(referencia.dropna().unique()).astype(str)
    mapa = dict(zip(ref.map(clave), ref))
    s = s.astype("string")
    return s.map(lambda v: mapa.get(clave(v), v) if pd.notna(v) else v).astype("string")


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
    prev = lambda col: gf[col].shift(1).where(anio_prev == fa["anio"] - 1)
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


def construir(df: pd.DataFrame) -> pd.DataFrame:
    log: list[str] = []
    df = limpiar(df, log)
    fa = historial(agregar(df))
    for msg in log:
        print("  ", msg)
    return fa


def main() -> None:
    with open(RAIZ / "config.toml", "rb") as f:
        cfg = tomllib.load(f)
    proc = RAIZ / cfg["rutas"]["processed"]
    df = cargar(proc)
    print(f"Filas leídas: {len(df):,}")
    fa = construir(df)
    fa.to_parquet(proc / "fuente_anio.parquet", index=False)
    res = fa.groupby("anio").agg(fuentes=("fuente", "size"), corregidas=("y", "sum"),
                                 tasa=("y", "mean"), solo_normativa=("solo_normativa", "sum"))
    print(res.to_string())
    print(f"Escrito {proc / 'fuente_anio.parquet'}: {fa.shape}")


if __name__ == "__main__":
    main()
