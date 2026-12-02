"""Evaluación por segmentos en 2025, a partir de los scores que guarda src/models.py.

Pregunta clave para el enfoque empresa: ¿qué tan bien predice el modelo para una empresa
que nunca ha estado en los datos de entrenamiento?

Uso:
    python src/evaluar.py
Salida:
    reports/segmentos.csv
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

RAIZ = Path(__file__).resolve().parents[1]


def main() -> None:
    fa = pd.read_parquet(RAIZ / "data/processed/fuente_anio.parquet", columns=["anio", "id_vu"])
    s = pd.read_parquet(RAIZ / "data/processed/scores_2025.parquet")
    vistos = set(fa.loc[fa["anio"] == 2024, "id_vu"])
    segmentos = {
        "Todas las fuentes": pd.Series(True, index=s.index),
        "Fuente presente el año anterior": s["presente_prev"] == 1,
        "Fuente nueva": s["presente_prev"] == 0,
        "Establecimiento visto en 2024": s["id_vu"].isin(vistos),
        "Establecimiento nunca visto": ~s["id_vu"].isin(vistos),
    }
    filas = []
    for seg, m in segmentos.items():
        fila = {"segmento": seg, "fuentes": int(m.sum()), "tasa_correccion": s.loc[m, "y"].mean()}
        for c in [c for c in s.columns if c.startswith("score__")]:
            fila[c.removeprefix("score__")] = average_precision_score(s.loc[m, "y"], s.loc[m, c])
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(RAIZ / "reports/segmentos.csv", index=False)
    pd.set_option("display.width", 220)
    print("Precisión promedio (AP) por segmento, prueba 2025:")
    print(tabla.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
