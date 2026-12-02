"""Simulador para la empresa: riesgo de corrección, motivos y "¿qué pasa si…?".

Para una fuente (o una declaración modificada):
    riesgo()      probabilidad de que el MMA la corrija, según el modelo final
    explicar()    qué variables empujan ese riesgo (valores SHAP, clase de diagnóstico)
    anomalia()    qué tan rara es la declaración frente a fuentes del mismo tipo (autoencoder)
    comparar()    sus valores frente a los típicos de fuentes parecidas (mismo tipo y combustible)
    recalcular()  rehace todas las variables derivadas cuando la empresa cambia un valor

Uso como script (ejemplos con fuentes reales de 2025):
    python src/simulador.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from autoencoder import Autoencoder  # noqa: E402,F401  (necesario para cargar el modelo)
from features import VARIABLES_CAT  # noqa: E402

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
    def __init__(self, anio_ref: int = 2024):
        warnings.filterwarnings("ignore")
        self.meta = json.loads((RAIZ / "models/meta.json").read_text())
        self.modelo = joblib.load(RAIZ / "models/modelo_final.joblib")
        self.ae = joblib.load(RAIZ / "models/autoencoder.joblib")
        self.num = self.meta["variables_num_final"]
        self.cat = list(VARIABLES_CAT)
        fa = pd.read_parquet(RAIZ / "data/processed/fuente_anio.parquet")
        anom = pd.read_parquet(RAIZ / "data/processed/anomalia.parquet")
        self.datos = fa.merge(anom, on=["anio", "fuente"], how="left")
        # Referencia para comparar y para SHAP: el año con que se entrenó el modelo
        self.ref = self.datos[self.datos["anio"] == anio_ref].reset_index(drop=True)
        self._fondo = self.ref.sample(150, random_state=0)[self.num + self.cat]

    # ------------------------------------------------------------------ datos
    def fuente(self, codigo: str, anio: int = 2025) -> pd.Series:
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
        exp = shap.PermutationExplainer(f, masker, seed=0)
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


def _ejemplos() -> None:
    sim = Simulador()
    pd.set_option("display.width", 200)
    s = pd.read_parquet(RAIZ / "data/processed/scores_2025.parquet")
    casos = {
        "corregida, riesgo alto": s[(s["y"] == 1) & s["tipo_fuente"].str.contains("Caldera", na=False)]
                                  .sort_values("score").iloc[-50]["fuente"],
        "no corregida, riesgo bajo": s[(s["y"] == 0) & s["tipo_fuente"].str.contains("Caldera", na=False)]
                                     .sort_values("score").iloc[len(s) // 20]["fuente"],
    }
    for titulo, codigo in casos.items():
        fila = sim.fuente(codigo)
        print(f"\n=== {titulo}: {codigo} · {fila['tipo_fuente']} · {fila['combustible_1']} · "
              f"corregida en 2025: {'sí' if fila['y'] == 1 else 'no'}")
        print(f"Riesgo: {sim.riesgo(fila):.1%} | rareza: más rara que el "
              f"{sim.anomalia(fila)['percentil_tipo']:.0%} de su tipo")
        print(sim.explicar(fila)[["nombre", "valor_legible", "shap", "efecto"]].round(3).to_string(index=False))
        print(sim.comparar(fila).drop(columns=["grupo"]).round(3).to_string(index=False))
        for f in (0.001, 1000):
            nueva = sim.recalcular(fila, {"escala": f})
            print(f"¿Y si todo estuviera ×{f:g} (error de unidades)? Riesgo {sim.riesgo(fila):.1%} → "
                  f"{sim.riesgo(nueva):.1%}")


if __name__ == "__main__":
    _ejemplos()
