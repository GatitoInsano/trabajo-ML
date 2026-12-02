"""Prototipo: "Revisa tu declaración antes de enviarla".

    streamlit run app/simulador.py
"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from simulador import CONTAM_DECL, Simulador  # noqa: E402

st.set_page_config(page_title="Revisa tu declaración · RETC", layout="wide")


@st.cache_resource
def cargar():
    return Simulador()


@st.cache_data
def catalogo():
    s = pd.read_parquet(RAIZ / "data/processed/scores_2025.parquet")
    s["etiqueta"] = s["fuente"] + " · " + s["tipo_fuente"].fillna("") + " · " + s["combustible_1"].fillna("")
    return s


sim = cargar()
cat = catalogo()

st.title("Revisa tu declaración antes de enviarla")
st.caption("Probabilidad de que el MMA corrija la emisión declarada de una fuente, según el modelo "
           f"final ({sim.meta['modelo_final']}, entrenado con 2024). Datos de ejemplo: declaraciones 2025.")

with st.sidebar:
    st.header("Fuente")
    empresas = sorted(cat["razon_social"].dropna().unique())
    inicial = st.query_params.get("fuente", "CA-OR-25288")  # ?fuente=CODIGO abre esa fuente
    por_defecto = cat.loc[cat["fuente"] == inicial, "razon_social"]
    i = empresas.index(por_defecto.iloc[0]) if len(por_defecto) else 0
    empresa = st.selectbox("Empresa", empresas, index=i)
    fuentes = cat[cat["razon_social"] == empresa].sort_values("score", ascending=False)
    lista = list(fuentes["etiqueta"])
    ejemplo = fuentes.loc[fuentes["fuente"] == inicial, "etiqueta"]
    etiqueta = st.selectbox("Fuente", lista, index=lista.index(ejemplo.iloc[0]) if len(ejemplo) else 0)
    codigo = fuentes.loc[fuentes["etiqueta"] == etiqueta, "fuente"].iloc[0]
    mostrar_real = st.toggle("Mostrar si el MMA la corrigió en 2025", value=False)

fila = sim.fuente(codigo)
riesgo = sim.riesgo(fila)
rareza = sim.anomalia(fila)["percentil_tipo"]

c1, c2, c3 = st.columns(3)
c1.metric("Riesgo de corrección", f"{riesgo:.0%}")
c2.metric("Rareza frente a su tipo de fuente", f"{rareza:.0%}",
          help="Porcentaje de fuentes del mismo tipo con una declaración menos rara (autoencoder).")
c3.metric("CO₂ declarado", f"{fila['decl_co2']:,.0f} t/año" if pd.notna(fila["decl_co2"]) else "—")
if mostrar_real:
    st.info(f"Resultado real 2025: {'corregida por el MMA' if fila['y'] == 1 else 'no corregida'}.")

izq, der = st.columns(2)
with izq:
    st.subheader("Qué empuja el riesgo")
    exp = sim.explicar(fila, n=6).reset_index(drop=True).drop(columns=["valor"])
    exp["orden"] = exp.index
    grafico = alt.Chart(exp).mark_bar().encode(
        x=alt.X("shap:Q", title="Efecto en el riesgo (SHAP)"),
        y=alt.Y("nombre:N", sort=alt.EncodingSortField("orden"), title=None,
                axis=alt.Axis(labelLimit=260)),
        color=alt.Color("efecto:N", title=None,
                        scale=alt.Scale(domain=["sube el riesgo", "baja el riesgo"],
                                        range=["#C0392B", "#2E86AB"])),
        tooltip=["nombre", "valor_legible", alt.Tooltip("shap:Q", format="+.3f")],
    ).properties(height=230)
    st.altair_chart(grafico, width="stretch")
    st.dataframe(exp[["nombre", "valor_legible"]].rename(
        columns={"nombre": "Variable", "valor_legible": "Valor de tu fuente"}),
        hide_index=True, width="stretch")
with der:
    st.subheader("Comparación con fuentes parecidas")
    comp = sim.comparar(fila)
    st.caption(f"Grupo: {comp['grupo'].iloc[0]} (n = {comp['n_grupo'].iloc[0]}, año 2024)")
    comp["percentil"] = comp["percentil"] * 100
    st.dataframe(comp[["indicador", "tu_fuente", "típico (mediana)", "percentil"]].rename(
        columns={"indicador": "Indicador", "tu_fuente": "Tu fuente", "típico (mediana)": "Típico",
                 "percentil": "Percentil"}),
        hide_index=True, width="stretch",
        column_config={"Percentil": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
                       "Tu fuente": st.column_config.NumberColumn(format="%.3g"),
                       "Típico": st.column_config.NumberColumn(format="%.3g")})

st.subheader("¿Qué pasa si…?")
st.caption("Cambia un valor de la declaración y mira cómo cambia el riesgo. Sirve para encontrar errores "
           "(por ejemplo, de unidades), no para ajustar datos hasta pasar la validación.")
cambios = {}
cols = st.columns(5)
for col, c in zip(cols, ["co2", "nox", "co", "mp"]):
    actual = fila.get(f"decl_{c}")
    if pd.notna(actual):
        nuevo = col.number_input(f"{CONTAM_DECL[c]} (t/año)", value=float(actual), min_value=0.0,
                                 format="%.4g", key=f"in_{c}")
        if nuevo != float(actual):
            cambios[f"decl_{c}"] = nuevo
escala = cols[4].selectbox("Error de unidades", ["Ninguno", "× 1.000", "÷ 1.000"])
if escala != "Ninguno":
    cambios["escala"] = 1000 if escala == "× 1.000" else 0.001

if cambios:
    nueva = sim.recalcular(fila, cambios)
    r2 = sim.riesgo(nueva)
    st.metric("Riesgo con los cambios", f"{r2:.0%}", delta=f"{(r2 - riesgo) * 100:+.0f} puntos",
              delta_color="inverse")
else:
    st.write("Sin cambios.")
