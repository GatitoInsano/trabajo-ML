"""Controles de calidad del pipeline. Fallan con un mensaje claro si algo no cuadra.

Uso:
    python src/checks.py
"""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from etl import COLUMNAS  # noqa: E402
from features import POST_VALIDACION, VARIABLES_CAT, VARIABLES_NUM  # noqa: E402


def main() -> None:
    with open(RAIZ / "config.toml", "rb") as f:
        cfg = tomllib.load(f)
    proc = RAIZ / cfg["rutas"]["processed"]
    errores, avisos = [], []

    # 1. Un parquet por año configurado, con el esquema común
    for a in cfg["archivos"]:
        p = proc / f"emisiones_{a['anio']}.parquet"
        if not p.exists():
            errores.append(f"Falta {p.name}")
            continue
        cols = pd.read_parquet(p).columns.tolist()
        if cols != COLUMNAS:
            errores.append(f"{p.name}: columnas distintas al esquema común")

    # 2. Tabla fuente-año
    fa = pd.read_parquet(proc / "fuente_anio.parquet")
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
    print(f"Controles OK: {len(cfg['archivos'])} años, {len(fa):,} fuentes-año, "
          f"{len(VARIABLES_NUM) + len(VARIABLES_CAT)} variables sin fuga.")


if __name__ == "__main__":
    main()
