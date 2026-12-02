"""Confirmación: ¿el MLP generaliza mejor que el boosting a establecimientos nuevos?

En la prueba 2025 el MLP superó al boosting en establecimientos que no estaban en 2024. Como ese
dato viene de la prueba, no sirve para elegir modelo. Aquí se repite la comparación en otro par
de años (entrenar 2023 -> medir 2024), sin las variables de historial de etiquetas, que 2023 no
tiene. Se usan los hiperparámetros elegidos por src/models.py.

Uso:
    python src/confirmar_mlp.py
Salida:
    reports/confirmacion_mlp.csv
"""
import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from features import VARIABLES_CAT, VARIABLES_NUM  # noqa: E402
from models import HISTORIAL_ETIQUETAS, prep_arbol, prep_boosting, prep_lineal  # noqa: E402

MODELOS = {"Gradient boosting": "gradient_boosting", "Red neuronal (MLP)": "mlp",
           "Random forest": "random_forest", "Regresión logística": "logistica"}


def main() -> None:
    warnings.filterwarnings("ignore")
    fa = pd.read_parquet(RAIZ / "data/processed/fuente_anio.parquet")
    num = [c for c in VARIABLES_NUM if c not in HISTORIAL_ETIQUETAS]
    cat = list(VARIABLES_CAT)

    def armar(archivo):
        clf = clone(joblib.load(RAIZ / "models" / f"{archivo}.joblib").named_steps["clf"])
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
        for nombre, archivo in MODELOS.items():
            p = armar(archivo).fit(tr[num + cat], tr["y"].astype(int)).predict_proba(te[num + cat])[:, 1]
            filas.append({"entrena": a_tr, "prueba": a_te, "modelo": nombre,
                          "AP_todas": average_precision_score(y, p),
                          "AP_establecimientos_nuevos": average_precision_score(y[nuevo], p[nuevo]),
                          "fuentes_nuevas": int(nuevo.sum()), "tasa_nuevas": y[nuevo].mean()})
            print(f"  {a_tr}->{a_te} {nombre}: AP {filas[-1]['AP_todas']:.3f} | "
                  f"establecimientos nuevos {filas[-1]['AP_establecimientos_nuevos']:.3f}", flush=True)
    pd.DataFrame(filas).to_csv(RAIZ / "reports/confirmacion_mlp.csv", index=False)


if __name__ == "__main__":
    main()
