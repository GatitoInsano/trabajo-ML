"""Autoencoder: puntaje de anomalía de cada declaración, sin usar la etiqueta.

Una red neuronal aprende a reconstruir la declaración de una fuente (emisiones por
contaminante, relaciones entre ellos, tipo de fuente y combustible) pasando por un "cuello de
botella" de pocas neuronas. Lo que es típico se reconstruye bien; lo raro, mal. El error de
reconstrucción es el puntaje de anomalía.

Como no necesita etiqueta, se entrena con años sin validación del MMA (2019 en adelante), solo
con años anteriores a los que se evalúan. La ventana de entrenamiento se elige con 2024 (año de
entrenamiento del clasificador); 2025 solo se usa para reportar.

Uso:
    python src/autoencoder.py
Salidas:
    data/processed/anomalia.parquet   anio, fuente, error de reconstrucción y su percentil
                                      dentro del mismo tipo de fuente
    reports/autoencoder.csv           desempeño solo y como variable del boosting
    models/autoencoder.joblib
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from features import VARIABLES_CAT, VARIABLES_NUM  # noqa: E402
from models import SEMILLA, prep_boosting  # noqa: E402

# Solo la declaración del año, con contaminantes presentes en todos los años (el metano
# existe desde 2022, así que se deja fuera).
AE_NUM = ["log_co2", "log_co", "log_nox", "log_so2", "log_mp", "log_mp10", "log_mp25",
          "log_benceno", "ratio_co_co2", "ratio_nox_co2", "ratio_so2_co2", "ratio_mp_co2",
          "share_procesos", "tiene_procesos", "share_comb2", "tiene_comb2", "co2_cero",
          "n_contaminantes"]
AE_CAT = ["tipo_fuente", "combustible_1"]
VENTANAS = {"2019–2023": range(2019, 2024), "2021–2023": range(2021, 2024), "2022–2023": range(2022, 2024)}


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


def main() -> None:
    warnings.filterwarnings("ignore")
    fa = pd.read_parquet(RAIZ / "data/processed/fuente_anio.parquet")
    filas = []

    # 1. Elegir la ventana de entrenamiento con 2024 (no con 2025)
    resultados = {}
    for nombre, anios in VENTANAS.items():
        t = time.time()
        ae = Autoencoder().fit(fa[fa["anio"].isin(anios)])
        d24 = fa[fa["anio"] == 2024]
        ap24 = average_precision_score(d24["y"], ae.error(d24))
        resultados[nombre] = (ap24, ae)
        print(f"  ventana {nombre}: AP del puntaje solo en 2024 = {ap24:.3f} "
              f"({len(fa[fa['anio'].isin(anios)]):,} fuentes, {time.time() - t:.0f} s)", flush=True)
        filas.append({"prueba": "puntaje solo", "ventana": nombre, "anio_eval": 2024, "AP": ap24})
    ventana = max(resultados, key=lambda k: resultados[k][0])
    ae = resultados[ventana][1]
    print(f"Ventana elegida: {ventana}")

    # 2. Puntaje para todos los años (el autoencoder no vio 2024 ni 2025)
    err = ae.error(fa)
    anom = fa[["anio", "fuente", "tipo_fuente"]].copy()
    anom["ae_error"] = err
    anom["ae_log_error"] = np.log10(err + 1e-6)
    anom["ae_percentil_tipo"] = ae.percentil(fa, err)
    anom.drop(columns="tipo_fuente").to_parquet(RAIZ / "data/processed/anomalia.parquet", index=False)
    joblib.dump(ae, RAIZ / "models/autoencoder.joblib")

    d25 = fa[fa["anio"] == 2025]
    ap25 = average_precision_score(d25["y"], anom.loc[d25.index, "ae_error"])
    filas.append({"prueba": "puntaje solo", "ventana": ventana, "anio_eval": 2025, "AP": ap25})
    print(f"  puntaje solo, prueba 2025: AP = {ap25:.3f} (azar = {d25['y'].mean():.3f})")

    # 3. ¿Mejora al boosting como variable? Criterio fijado: validación cruzada en 2024
    meta = json.loads((RAIZ / "models/meta.json").read_text())
    base = joblib.load(RAIZ / "models/gradient_boosting.joblib").named_steps["clf"]
    num, cat = list(VARIABLES_NUM), list(VARIABLES_CAT)
    fa["ae_log_error"] = anom["ae_log_error"]
    tr, te = fa[fa["anio"] == 2024], fa[fa["anio"] == 2025]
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
        filas.append({"prueba": etiqueta, "ventana": ventana, "anio_eval": "cv 2024",
                      "AP": cv_ap.mean(), "AP_sd": cv_ap.std(), "AP_prueba_2025": ap_te,
                      "AP_cv_por_particion": " ".join(f"{a:.4f}" for a in cv_ap)})
        print(f"  {etiqueta}: AP cv 2024 = {cv_ap.mean():.4f} ± {cv_ap.std():.4f} | prueba 2025 = {ap_te:.4f}",
              flush=True)
    pd.DataFrame(filas).to_csv(RAIZ / "reports/autoencoder.csv", index=False)

    # 4. Decisión con el criterio fijado (validación cruzada 2024) y modelo final
    sin, con = variantes["boosting sin autoencoder"], variantes["boosting + autoencoder"]
    elegido = "boosting + autoencoder" if con[0].mean() > sin[0].mean() else "boosting sin autoencoder"
    cv_ap, pipe, p, nums = variantes[elegido]
    joblib.dump(pipe, RAIZ / "models/modelo_final.joblib")
    nombre_final = "Gradient boosting + autoencoder" if elegido == "boosting + autoencoder" else "Gradient boosting"
    meta.update({"modelo_final": nombre_final,
                 "variables_num_final": nums, "ventana_autoencoder": ventana,
                 "mejora_cv_particiones": int((con[0] > sin[0]).sum())})
    (RAIZ / "models/meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    scores = pd.read_parquet(RAIZ / "data/processed/scores_2025.parquet")
    a25 = anom[anom["anio"] == 2025].set_index("fuente")
    scores["ae_error"] = scores["fuente"].map(a25["ae_error"])
    scores["ae_percentil_tipo"] = scores["fuente"].map(a25["ae_percentil_tipo"])
    scores["score__Gradient boosting + autoencoder"] = con[2]
    scores["score"] = p
    scores.to_parquet(RAIZ / "data/processed/scores_2025.parquet", index=False)
    print(f"Modelo final: {meta['modelo_final']} "
          f"(mejora en {meta['mejora_cv_particiones']} de 5 particiones de la validación cruzada)")


if __name__ == "__main__":
    # Se importa como módulo para que el modelo guardado apunte a autoencoder.Autoencoder
    # y no a __main__.Autoencoder (si no, otros scripts no podrían cargarlo).
    import autoencoder

    autoencoder.main()
