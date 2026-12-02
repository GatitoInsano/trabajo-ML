"""Comparación de modelos para predecir qué fuentes serán corregidas por el MMA.

Separación temporal (decisión D10):
    entrenamiento y ajuste de hiperparámetros: fuentes de 2024 (validación cruzada de 5
    particiones, agrupada por establecimiento para que sus fuentes no queden repartidas)
    prueba: fuentes de 2025, una sola vez, al final.

Modelos: dos reglas simples (líneas base), dummy, regresión logística, random forest,
gradient boosting y una red neuronal MLP (deep learning, como en la clase de prescriptivo).

Uso:
    python src/models.py            # ajuste completo (≈ 15 min con 2 núcleos)
    python src/models.py --rapido   # menos combinaciones, para probar el código
Salidas:
    reports/scoreboard.csv               métricas de validación cruzada y de prueba
    reports/pr_curvas.png                curvas precisión-recall en 2025
    reports/chequeo_2023_2024.csv        chequeo temporal sin historial de etiquetas
    models/<modelo>.joblib, models/meta.json
    data/processed/scores_2025.parquet   probabilidad de cada modelo por fuente
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import loguniform, randint  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, precision_recall_curve,  # noqa: E402
                             roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from features import VARIABLES_CAT, VARIABLES_NUM  # noqa: E402

SEMILLA = 42
ANIO_TRAIN, ANIO_TEST = 2024, 2025
HISTORIAL_ETIQUETAS = ["corregida_prev", "n_corr_previas", "n_etiq_previas", "est_corregido_prev"]
KS = [500, 1000]
SLUGS = {"Dummy": "dummy", "Regresión logística": "logistica", "Random forest": "random_forest",
         "Gradient boosting": "gradient_boosting", "Red neuronal (MLP)": "mlp"}


# --------------------------------------------------------------------------------------
# Preprocesamiento
# --------------------------------------------------------------------------------------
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


# --------------------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------------------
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


# --------------------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)

    fa = pd.read_parquet(RAIZ / "data/processed/fuente_anio.parquet")
    tr = fa[fa["anio"] == ANIO_TRAIN].reset_index(drop=True)
    te = fa[fa["anio"] == ANIO_TEST].reset_index(drop=True)
    num, cat = list(VARIABLES_NUM), list(VARIABLES_CAT)
    X_tr, y_tr = tr[num + cat], tr["y"].astype(int)
    X_te, y_te = te[num + cat], te["y"].astype(int)
    grupos = tr["id_vu"].astype("string").fillna(tr["fuente"])
    co2_te = te["decl_co2"].to_numpy(dtype=float)
    print(f"Entrenamiento {ANIO_TRAIN}: {len(tr):,} fuentes ({y_tr.mean():.1%} corregidas) | "
          f"Prueba {ANIO_TEST}: {len(te):,} fuentes ({y_te.mean():.1%} corregidas)")

    (RAIZ / "models").mkdir(exist_ok=True)
    (RAIZ / "reports").mkdir(exist_ok=True)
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
    for nombre, (pipe, espacio, n_iter) in modelos(num, cat, args.rapido).items():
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
        slug = SLUGS[nombre]
        joblib.dump(est, RAIZ / "models" / f"{slug}.joblib")
        print(f"  {nombre}: AP cv {ap_cv:.3f} ± {ap_sd:.3f} | AP prueba {m['AP']:.3f} | {seg:.0f} s")

    tabla = pd.DataFrame(filas)
    cols = ["modelo", "AP_cv", "AP_cv_sd", "AP", "AUC", "precision@500", "recall@500",
            "precision@1000", "recall@1000", "co2_corregido@1000", "precision@npos",
            "AP_con_historia", "AP_fuentes_nuevas", "segundos", "hiperparametros"]
    tabla = tabla[cols].sort_values("AP", ascending=False)
    tabla.to_csv(RAIZ / "reports/scoreboard.csv", index=False)

    # El mejor se elige por la validación cruzada (no por la prueba)
    candidatos = tabla[tabla["modelo"].isin(mejores) & (tabla["modelo"] != "Dummy")]
    mejor = candidatos.sort_values("AP_cv", ascending=False)["modelo"].iloc[0]
    joblib.dump(mejores[mejor], RAIZ / "models/mejor.joblib")
    meta = {"mejor_modelo": mejor, "criterio": "mayor AP en validación cruzada 2024",
            "anio_entrenamiento": ANIO_TRAIN, "anio_prueba": ANIO_TEST,
            "variables_num": num, "variables_cat": cat, "semilla": SEMILLA}
    (RAIZ / "models/meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    # Scores por fuente para el dashboard
    out = te[["anio", "fuente", "id_vu", "establecimiento", "razon_social", "region", "rubro",
              "tipo_fuente", "combustible_1", "decl_co2", "presente_prev", "y"]].copy()
    for nombre, s in scores.items():
        out[f"score__{nombre}"] = s
    out["score"] = scores[mejor]
    out.to_parquet(RAIZ / "data/processed/scores_2025.parquet", index=False)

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
    fig.savefig(RAIZ / "reports/pr_curvas.png", dpi=160)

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
    ch.to_csv(RAIZ / "reports/chequeo_2023_2024.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n" + tabla.drop(columns=["hiperparametros"]).round(3).to_string(index=False))
    print("\nChequeo temporal:\n" + ch.round(3).to_string(index=False))
    print(f"\nMejor modelo (por validación cruzada): {mejor}")


if __name__ == "__main__":
    main()
