"""Revisa tu declaración: app en Streamlit (segunda etapa del proyecto).

Gian del Valle · Vasco Ordóñez
Machine Learning y Business Intelligence (4242012) · Universidad de Concepción · 2026-II

Uso
    streamlit run app.py

La empresa (o su consultora) sube su declaración anual de emisiones antes de enviarla al MMA. La
app la limpia con el mismo ETL del proyecto, busca el historial de cada fuente en el RETC
público, calcula el riesgo de que el MMA corrija cada fuente, explica por qué y propone qué
revisar primero con horas limitadas. La sección "Proyecto" presenta el problema, los datos, los
modelos y los riesgos.

Toda la lógica está en trabajo_ml.py (sección 10); aquí solo está la interfaz.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import trabajo_ml as tm

st.set_page_config(page_title="Revisa tu declaración · RETC", layout="wide")

# %% Diseño
C = {
    "fondo": "#F4F5F2", "superficie": "#FFFFFF", "texto": "#16221E", "texto2": "#4E5D57",
    "acento": "#1B5E47", "borde": "#DCE1D9", "gris": "#A9B3AE",
    "sube": "#C4561A", "baja": "#6F9BB8",
}
NIVEL = {
    "Alto": {"texto": "#8C3A0B", "fondo": "#FCEBDD", "barra": "#C4561A"},
    "Medio": {"texto": "#6E4A00", "fondo": "#FBF1D9", "barra": "#D9A441"},
    "Bajo": {"texto": "#244B63", "fondo": "#E3EEF5", "barra": "#6F9BB8"},
}
CONTROL = {  # estado -> (símbolo, texto, color del texto, fondo, borde)
    "alerta": ("⚠", "Alerta", "#8C3A0B", "#FCEBDD", "#C4561A"),
    "info": ("ℹ", "Información", "#244B63", "#E3EEF5", "#6F9BB8"),
    "ok": ("✓", "Correcto", "#1B5E47", "#E4EFE9", "#1B5E47"),
}
ETAPAS = ["Leyendo el archivo", "Limpiando", "Buscando historial", "Calculando riesgo", "Explicando"]
LETRA_NODO, LETRA_FLECHA = 16, 14      # tamaño de letra del diagrama de arquitectura (DOT y CSS)

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
.stApp {{ font-variant-numeric: tabular-nums; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 2.6rem; }}
[data-testid="stMetricValue"] {{ font-family: 'IBM Plex Mono', monospace; font-weight: 500;
    font-variant-numeric: tabular-nums; }}
[data-testid="stMetricLabel"] p {{ color: {C['texto2']}; }}
.num {{ font-family: 'IBM Plex Mono', monospace; font-variant-numeric: tabular-nums; }}
.sub {{ color: {C['texto2']}; }}
.etiqueta {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .82rem;
    font-weight: 600; letter-spacing: .01em; }}
.tarjeta {{ background: {C['superficie']}; border: 1px solid {C['borde']}; border-radius: 10px;
    padding: 16px 18px; height: 100%; }}
.tarjeta .cifra {{ font-family: 'IBM Plex Mono', monospace; font-size: 2rem; font-weight: 500;
    line-height: 1.2; margin-top: 8px; }}
.tarjeta .detalle {{ color: {C['texto2']}; font-size: .92rem; }}
.paso {{ background: {C['superficie']}; border: 1px solid {C['borde']}; border-radius: 10px;
    padding: 14px 16px; height: 100%; }}
.paso .n {{ font-family: 'IBM Plex Mono', monospace; color: {C['acento']}; font-weight: 600; }}
.paso .t {{ font-weight: 600; margin: 2px 0 4px 0; }}
.paso .d {{ color: {C['texto2']}; font-size: .9rem; }}
.control {{ display: flex; gap: 12px; align-items: flex-start; background: {C['superficie']};
    border: 1px solid {C['borde']}; border-left-width: 4px; border-radius: 8px; padding: 10px 14px;
    margin-bottom: 8px; }}
.control .icono {{ min-width: 104px; flex-shrink: 0; white-space: nowrap; font-size: .8rem;
    font-weight: 600; border-radius: 999px; padding: 2px 8px; text-align: center; }}
.control .titulo {{ font-weight: 500; }}
.control .det {{ color: {C['texto2']}; font-size: .88rem; margin-top: 2px; }}
.cabecera {{ background: {C['superficie']}; border: 1px solid {C['borde']}; border-radius: 10px;
    padding: 14px 18px; margin-bottom: 8px; }}
.cabecera .codigo {{ font-family: 'IBM Plex Mono', monospace; font-size: 1.5rem; font-weight: 600; }}
.cabecera .meta {{ color: {C['texto2']}; }}
.motivo {{ border-left: 4px solid {C['sube']}; background: {C['superficie']}; padding: 10px 14px;
    border-radius: 6px; }}
.aviso {{ color: {C['texto2']}; font-size: .9rem; border-top: 1px solid {C['borde']};
    padding-top: 10px; }}
.pie {{ color: {C['texto2']}; font-size: .8rem; }}
/* El cargador de archivos de Streamlit no se puede traducir: se reemplazan sus textos */
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p {{ font-size: 0; }}
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after {{
    content: "Elegir archivo"; font-size: .875rem; }}
[data-testid="stFileUploaderDropzoneInstructions"] span {{ font-size: 0; }}
[data-testid="stFileUploaderDropzoneInstructions"] span::after {{
    content: "o arrástralo aquí · Excel o CSV, hasta {st.get_option('server.maxUploadSize')} MB"; font-size: .875rem; }}
.frase {{ font-size: 1.15rem; line-height: 1.5; background: {C['superficie']};
    border: 1px solid {C['borde']}; border-radius: 10px; padding: 14px 18px; }}
/* Logo en la cabecera del menú lateral: más alto que el tamaño "large" de st.logo */
[data-testid="stSidebarLogo"] {{ height: 3.6rem; max-width: 100%; margin-top: 1.4rem; }}
/* Streamlit fija todo el texto de graphviz en 0.6rem e ignora el fontsize del DOT: se devuelve
   (1 px del SVG = 1 pt del DOT, así el texto calza con las cajas que calculó graphviz) */
[data-testid="stGraphVizChart"] svg g.node text {{ font-size: {LETRA_NODO}px; }}
[data-testid="stGraphVizChart"] svg g.edge text {{ font-size: {LETRA_FLECHA}px; }}
</style>
"""


def esc(x) -> str:
    """Texto seguro para HTML (los datos vienen del archivo que sube el usuario)."""
    return html.escape("" if x is None or (not isinstance(x, str) and pd.isna(x)) else str(x))


def etiqueta_nivel(nivel: str) -> str:
    n = NIVEL.get(nivel, NIVEL["Bajo"])
    return (f'<span class="etiqueta" style="color:{n["texto"]};background:{n["fondo"]}">'
            f"{esc(nivel)}</span>")


def si_no(v) -> str:
    return "Sin dato" if v is None or pd.isna(v) else ("Sí" if float(v) == 1 else "No")


def cifras_cl(x: float, n: int = 3) -> str:
    """n cifras significativas en formato chileno: 982,05 -> '982'; 0,07342 -> '0,0734'; 12345 -> '12.300'."""
    if x == 0:
        return "0"
    r = float(f"{x:.{n}g}")
    return tm.numero_cl(r, max(0, n - 1 - int(np.floor(np.log10(abs(r))))))


def control_para_mostrar(c: dict, res) -> dict:
    """Muestra el esquema de una planilla propia con su descripción en vez del nombre interno."""
    if c["titulo"].startswith("Archivo leído") and res.esquema in tm.DESCRIPCION_ESQUEMA:
        return {**c, "titulo": f"Archivo leído: {tm.numero_cl(res.filas_leidas)} filas, "
                               f"{tm.DESCRIPCION_ESQUEMA[res.esquema]}", "detalle": ""}
    return c


def tabla_csv(df: pd.DataFrame) -> bytes:
    """CSV para Excel en español: punto y coma y coma decimal."""
    return df.to_csv(sep=";", decimal=",", index=False).encode("utf-8-sig")


# %% Datos y caché
@st.cache_resource(show_spinner="Cargando el modelo y la tabla fuente-año del RETC público…")
def cargar_simulador() -> tm.Simulador:
    """Modelo final, autoencoder y tabla fuente-año: se cargan una vez y se comparten."""
    return tm.Simulador()


@st.cache_data(max_entries=4, show_spinner=False)
def procesar(sha: str, nombre: str, mapa_json: str, anio: int | None, _datos: bytes) -> tm.Resultado:
    """procesar_declaracion() en caché, con el SHA-256 del archivo como llave. El archivo solo
    se procesa en memoria; no se escribe en disco."""
    mapa = json.loads(mapa_json) if mapa_json else None
    return tm.procesar_declaracion(_datos, nombre, mapa=mapa, anio=anio, sim=cargar_simulador())


@st.cache_data(show_spinner=False)
def leer_reporte(nombre: str) -> pd.DataFrame:
    return pd.read_csv(tm.DIR_REPORTES / nombre)


@st.cache_data(show_spinner=False)
def leer_manifiesto() -> pd.DataFrame:
    return pd.read_csv(tm.MANIFIESTO, dtype={"version_mma": str})


@st.cache_data(show_spinner=False)
def co2_corregido_ruea(anio: int) -> float:
    """Fracción del CO₂ declarado en filas de origen RUEA que el MMA corrigió ese año."""
    e = pd.read_parquet(tm.DIR_PROC / f"emisiones_{anio}.parquet",
                        columns=["contaminante", "declarado_t", "retc_t", "origen"])
    e = e[e["contaminante"] == "Carbon dioxide"]
    ruea = e["origen"].fillna("").str.upper().str.startswith("RUEA")
    corr = ruea & (e["retc_t"] < e["declarado_t"] * (1 - tm.TOL))
    return float(e.loc[corr, "declarado_t"].sum() / e.loc[ruea, "declarado_t"].sum())


def readme_entre(inicio: str, fin: str) -> str:
    """Texto del README entre dos marcas (la sección Proyecto se arma con el README)."""
    ruta = tm.RAIZ / "README.md"
    return _readme_entre(inicio, fin, ruta.stat().st_mtime) if ruta.exists() else ""


@st.cache_data(show_spinner=False)
def _readme_entre(inicio: str, fin: str, version: float) -> str:
    """En caché; `version` (fecha del archivo) hace que se relea si el README cambia."""
    texto = (tm.RAIZ / "README.md").read_text(encoding="utf-8")
    i = texto.find(inicio)
    if i < 0:
        return ""
    j = texto.find(fin, i + len(inicio))
    return texto[i + len(inicio): j if j > 0 else None].strip()


def resultado() -> tm.Resultado | None:
    return st.session_state.get("res")


def modo_demo() -> bool:
    return bool(st.session_state.get("_demo", False))


def ir_a(pagina: str) -> None:
    st.switch_page(st.session_state["_paginas"][pagina])


def requiere_resultado() -> tm.Resultado | None:
    res = resultado()
    if res is None:
        st.info("Primero sube una declaración.")
        if st.button("Subir una declaración", type="primary", icon=":material/upload_file:",
                     key="ir_subir"):
            ir_a("subir")
    return res


# %% Procesar
def procesar_y_seguir(nombre: str, datos: bytes, mapa: dict | None = None,
                      anio: int | None = None) -> None:
    """Procesa el archivo dentro de st.status y, si sale bien, va a la revisión del archivo."""
    sha = tm.sha256(datos)
    with st.status(f"Revisando «{nombre}»…", expanded=True) as estado:
        st.markdown(" → ".join(ETAPAS))
        try:
            res = procesar(sha, nombre, json.dumps(mapa, ensure_ascii=False, sort_keys=True)
                           if mapa else "", anio, datos)
        except tm.ColumnasFaltantes as e:
            estado.update(label="Faltan columnas por indicar", state="error", expanded=False)
            st.session_state["pendiente"] = {"nombre": nombre, "datos": datos, "faltan": list(e.faltan),
                                             "mapa": dict(e.mapa), "columnas": list(e.columnas)}
            return
        except Exception as e:  # noqa: BLE001  (el archivo lo sube el usuario)
            estado.update(label="No se pudo procesar el archivo", state="error")
            st.error(f"No se pudo procesar el archivo: {e}")
            return
        estado.update(label=f"Listo: {tm._n('fuente', len(res.fuentes))} revisadas", state="complete")
    st.session_state.update(res=res, pendiente=None, fuente_sel=None, que_pasa={}, explicar={})
    ir_a("revision")


# %% Páginas: Revisa tu declaración
def pagina_subir() -> None:
    st.title("Revisa tu declaración antes de enviarla")
    st.markdown(
        "Sube la declaración anual de emisiones al aire de tu empresa tal como la tienes. La app la "
        "limpia, busca el historial de cada fuente en el RETC público, estima el **riesgo de que el "
        "MMA corrija cada fuente**, explica por qué y propone qué revisar primero con las horas "
        "que tienes. No modifica tu declaración ni la envía al MMA.")

    izq, der = st.columns([3, 2], gap="large")
    with izq:
        subido = st.file_uploader("Tu declaración (Excel o CSV)", type=["xlsx", "csv"], key="archivo",
                                  help="Una fila por fuente × contaminante, como en el RUEA.")
        usar_ejemplo = st.button("Usar declaración de ejemplo", key="usar_ejemplo",
                                 icon=":material/description:")
        st.caption("El ejemplo es la declaración 2025 de una empresa real del RETC, anonimizada y con "
                   "formato de planilla de empresa.")
        if usar_ejemplo:
            ruta = tm.DIR_EJEMPLOS / "declaracion_ejemplo.xlsx"
            if not ruta.exists():
                st.error("No está el archivo de ejemplo. Créalo con: python trabajo_ml.py ejemplos")
            else:
                procesar_y_seguir(ruta.name, ruta.read_bytes())
        elif subido is not None:
            datos = subido.getvalue()
            sha = tm.sha256(datos)
            if sha != st.session_state.get("sha_subido"):
                st.session_state["sha_subido"] = sha
                procesar_y_seguir(subido.name, datos)
    with der:
        with st.container(border=True):
            st.markdown("**Qué necesita el archivo**")
            minimas = ", ".join(tm.ETIQUETAS_COLUMNAS[c].lower() for c in tm.MINIMAS)
            st.markdown(f"Columnas mínimas: {minimas}.")
            recomendadas = ", ".join(tm.ETIQUETAS_COLUMNAS.get(c, c).lower() for c in tm.RECOMENDADAS)
            st.markdown(f"Recomendadas: {recomendadas}.")
            ejemplos_nombres = {"fuente": "«Código fuente», «ID fuente», «codigo_fuente»",
                                "declarado_t": "«Emisión total (t/año)», «Toneladas», «emision_total»"}
            st.caption("Se aceptan otros nombres de columna; por ejemplo, para el código de fuente: "
                       f"{ejemplos_nombres['fuente']}; para la emisión: {ejemplos_nombres['declarado_t']}. "
                       "Si alguna no se reconoce, la app te pide indicarla.")
            b1, b2 = st.columns(2)
            plantilla = tm.DIR_EJEMPLOS / "plantilla.xlsx"
            ejemplo = tm.DIR_EJEMPLOS / "declaracion_ejemplo.xlsx"
            if plantilla.exists():
                b1.download_button("Plantilla", plantilla.read_bytes(), "plantilla.xlsx",
                                   icon=":material/download:", key="bajar_plantilla")
            if ejemplo.exists():
                b2.download_button("Ejemplo", ejemplo.read_bytes(), "declaracion_ejemplo.xlsx",
                                   icon=":material/download:", key="bajar_ejemplo")

    pasos = [("1", "Sube tu archivo", "Excel o CSV, tal como lo tienes. Se procesa en memoria."),
             ("2", "Revisamos y calculamos", "Limpieza, historial en el RETC público, riesgo y motivos."),
             ("3", "Prioriza qué revisar", "Ranking por riesgo y plan con tus horas disponibles.")]
    for col, (n, t, d) in zip(st.columns(3), pasos):
        col.markdown(f'<div class="paso"><div class="n">{n}</div><div class="t">{t}</div>'
                     f'<div class="d">{d}</div></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="aviso">El riesgo es una estimación basada en las correcciones que el MMA hizo en '
        "años anteriores. No es una acusación ni reemplaza la validación del MMA. El archivo se "
        "procesa en memoria y no se guarda.</div>", unsafe_allow_html=True)

    pendiente = st.session_state.get("pendiente")
    if pendiente:
        formulario_columnas(pendiente)


def formulario_columnas(p: dict) -> None:
    """Cuando faltan columnas mínimas o el año: el usuario indica cuáles son."""
    st.subheader("Indica las columnas que faltan")
    faltan = [tm.ETIQUETAS_COLUMNAS.get(c, c) for c in p["faltan"]]
    st.warning(f"En «{p['nombre']}» no reconocimos: {', '.join(faltan)}. Elige qué columna del "
               "archivo corresponde a cada una.")
    with st.form("mapeo_columnas"):
        eleccion, anio = {}, None
        for c in p["faltan"]:
            if c == "anio":
                anio = st.number_input("Año de la declaración", min_value=2000, max_value=2100,
                                       value=tm.ANIO_TEST, step=1, key="mapeo_anio")
            else:
                eleccion[c] = st.selectbox(tm.ETIQUETAS_COLUMNAS.get(c, c), p["columnas"], index=None,
                                           placeholder="Elige una columna del archivo", key=f"mapeo_{c}")
        enviar = st.form_submit_button("Procesar con estas columnas", type="primary")
    if p["mapa"]:
        st.caption("Ya reconocidas: " + "; ".join(f"{k} → {tm.ETIQUETAS_COLUMNAS.get(v, v)}"
                                                  for k, v in p["mapa"].items()))
    if enviar:
        if any(v is None for v in eleccion.values()):
            st.error("Elige una columna para cada una.")
            return
        mapa = {k: v for k, v in p["mapa"].items() if k not in eleccion.values()}
        mapa.update({col: comun for comun, col in eleccion.items()})
        procesar_y_seguir(p["nombre"], p["datos"], mapa=mapa, anio=int(anio) if anio else None)


def pagina_revision() -> None:
    st.title("Revisión del archivo")
    res = requiere_resultado()
    if res is None:
        return
    st.markdown(f'<span class="sub">{esc(res.nombre)} · declaración {res.anio}</span>',
                unsafe_allow_html=True)
    f = res.fuentes
    metricas = [("Filas leídas", tm.numero_cl(res.filas_leidas)), ("Fuentes", tm.numero_cl(len(f))),
                ("Establecimientos", tm.numero_cl(f["id_vu"].nunique())),
                ("Contaminantes", tm.numero_cl(res.filas["contaminante"].nunique())), ("Año", str(res.anio))]
    for col, (k, v) in zip(st.columns(5), metricas):
        col.metric(k, v, border=True)

    st.subheader("Controles del archivo")
    orden = {"alerta": 0, "info": 1, "ok": 2}
    for c in sorted(res.controles, key=lambda c: orden[c["estado"]]):
        c = control_para_mostrar(c, res)
        simbolo, texto, color, fondo, borde = CONTROL[c["estado"]]
        st.markdown(
            f'<div class="control" style="border-left-color:{borde}">'
            f'<span class="icono" style="color:{color};background:{fondo}">{simbolo} {texto}</span>'
            f'<div><div class="titulo">{esc(c["titulo"])}</div>'
            + (f'<div class="det">{esc(c["detalle"])}</div>' if c["detalle"] else "")
            + "</div></div>", unsafe_allow_html=True)

    with st.expander("Bitácora de limpieza"):
        b = res.bitacora.rename(columns={"anio": "Año", "paso": "Paso", "filas": "Filas", "detalle": "Detalle"})
        st.dataframe(b, hide_index=True, column_config={
            "Filas": st.column_config.NumberColumn(format="localized"),
            "Año": st.column_config.NumberColumn(format="%d")})
    with st.expander("Columnas reconocidas"):
        m = pd.DataFrame({"Columna del archivo": list(res.mapa_columnas),
                          "Columna común": list(res.mapa_columnas.values()),
                          "Significado": [tm.ETIQUETAS_COLUMNAS.get(v, v) for v in res.mapa_columnas.values()]})
        st.dataframe(m, hide_index=True)
        sin_uso = [c for c in res.columnas_archivo if c not in res.mapa_columnas]
        if sin_uso:
            st.caption("No se usan: " + ", ".join(sin_uso))
    tiempos = " · ".join(f"{k.lower()} {tm.numero_cl(v, 1)} s" for k, v in res.tiempos.items())
    st.caption(f"Tiempo de proceso: {tm.numero_cl(sum(res.tiempos.values()), 1)} s ({tiempos}).")
    if st.button("Ver resultados", type="primary", icon=":material/arrow_forward:", key="ver_resultados"):
        ir_a("resultados")


def pagina_resultados() -> None:
    st.title("Resultados")
    res = requiere_resultado()
    if res is None:
        return
    f = res.fuentes
    demo = modo_demo()
    co2 = f["decl_co2"].fillna(0).clip(lower=0)
    total = co2.sum()
    st.markdown('<span class="sub">Riesgo de que el MMA corrija cada fuente, según las correcciones '
                "de años anteriores.</span>", unsafe_allow_html=True)

    resumen = []
    for col, nivel in zip(st.columns(3), tm.NIVELES):
        m = f["nivel"] == nivel
        pct = co2[m].sum() / total if total > 0 else np.nan
        resumen.append({"nivel": nivel, "pct": 0 if pd.isna(pct) else pct, "fuentes": int(m.sum())})
        extra = ""
        if demo:
            corr = f.loc[m, "corregida_mma"]
            extra = (f"<br>El MMA corrigió {int((corr == 1).sum())} de {int(corr.notna().sum())} "
                     "con dato")
        col.markdown(
            f'<div class="tarjeta" style="border-top:4px solid {NIVEL[nivel]["barra"]}">'
            f"{etiqueta_nivel(nivel)}<div class='cifra'>{tm.numero_cl(m.sum())}</div>"
            f"<div class='detalle'>{'fuente' if m.sum() == 1 else 'fuentes'} · "
            f"{tm.pct_cl(pct)} del CO₂ declarado{extra}</div></div>", unsafe_allow_html=True)

    r = pd.DataFrame(resumen)
    r["etiqueta"] = [f"{n} · {tm.pct_cl(p)}" for n, p in zip(r["nivel"], r["pct"])]
    r["orden"] = range(len(r))
    r["fin"] = r["pct"].cumsum()
    r["ini"] = r["fin"] - r["pct"]
    r["medio"] = (r["ini"] + r["fin"]) / 2
    r["rotulo"] = np.where(r["pct"] >= 0.09, r["etiqueta"], "")
    x = alt.X("ini:Q", scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1], grid=False,
                            title="Porcentaje del CO₂ declarado en el archivo"))
    barra = alt.Chart(r).mark_bar(height=36).encode(
        x=x, x2="fin:Q",
        color=alt.Color("nivel:N", legend=None,
                        scale=alt.Scale(domain=tm.NIVELES, range=[NIVEL[n]["barra"] for n in tm.NIVELES])),
        tooltip=[alt.Tooltip("etiqueta:N", title="CO₂ declarado"), alt.Tooltip("fuentes:Q", title="Fuentes")])
    rotulos = alt.Chart(r).mark_text(color="#FFFFFF", fontWeight=600, fontSize=13).encode(
        x="medio:Q", text="rotulo:N")
    st.altair_chart((barra + rotulos).properties(height=90), width="stretch")

    st.subheader("Ranking de fuentes")
    c1, c2, c3 = st.columns(3)
    niveles = c1.multiselect("Nivel", tm.NIVELES, default=tm.NIVELES, key="filtro_nivel")
    tipos = c2.multiselect("Tipo de fuente", sorted(f["tipo_fuente"].dropna().unique()),
                           placeholder="Todos", key="filtro_tipo")
    ests = c3.multiselect("Establecimiento", sorted(f["establecimiento"].dropna().astype(str).unique()),
                          placeholder="Todos", key="filtro_est")
    m = f["nivel"].isin(niveles)
    if tipos:
        m &= f["tipo_fuente"].isin(tipos)
    if ests:
        m &= f["establecimiento"].astype(str).isin(ests)
    g = f[m]
    co2_g = g["decl_co2"].astype(float)
    # Lo más importante primero (riesgo, nivel y motivo), para que se vea sin desplazar la tabla
    tabla = pd.DataFrame({
        "Código": g["fuente"].astype(str), "Riesgo": 100 * g["riesgo"].astype(float),
        "Nivel": g["nivel"].astype(str)})
    if demo:
        tabla["¿El MMA la corrigió?"] = g["corregida_mma"].map(si_no)
    tabla = tabla.assign(**{
        "Motivo principal": g["motivo"].astype(str), "Tipo": g["tipo_fuente"].astype(str),
        "Combustible": g["combustible_1"].astype(str),
        "CO₂ declarado (t)": np.where(co2_g >= 10, co2_g.round(0), np.where(co2_g >= 1, co2_g.round(1), co2_g.round(3))),
        "Establecimiento": g["establecimiento"].astype(str),
        "Rareza (percentil)": 100 * g["ae_percentil_tipo"].astype(float)})
    tabla = tabla.reset_index(drop=True)
    config = {
        "Código": st.column_config.TextColumn(width=118, pinned=True),
        "Riesgo": st.column_config.ProgressColumn("Riesgo", format="%.0f%%", min_value=0, max_value=100, width=110,
                                                  color=C["sube"],
                                                  help="Probabilidad de que el MMA corrija la fuente"),
        "Nivel": st.column_config.TextColumn(width=72),
        "¿El MMA la corrigió?": st.column_config.TextColumn(width=140, help="Solo modo demo: qué hizo el MMA"),
        "Motivo principal": st.column_config.TextColumn(width=360),
        "Tipo": st.column_config.TextColumn(width=200),
        "Combustible": st.column_config.TextColumn(width=150),
        "CO₂ declarado (t)": st.column_config.NumberColumn(format="localized", width=110),
        "Establecimiento": st.column_config.TextColumn(width=130),
        "Rareza (percentil)": st.column_config.NumberColumn(
            format="%.0f", width=90, help="Más rara que este porcentaje de las fuentes de su tipo (autoencoder)"),
    }
    datos_tabla = tabla
    if len(tabla) <= 3000:   # etiquetas de color por nivel (en archivos muy grandes, solo texto)
        datos_tabla = tabla.style.map(
            lambda v: (f"color: {NIVEL[v]['texto']}; background-color: {NIVEL[v]['fondo']}; "
                       "font-weight: 600") if v in NIVEL else "", subset=["Nivel"])
    st.caption(f"{tm._n('fuente', len(tabla))}, de mayor a menor riesgo. Selecciona una fila para ver "
               "su detalle.")
    ev = st.dataframe(datos_tabla, hide_index=True, column_config=config, on_select="rerun",
                      selection_mode="single-row", key="tabla_ranking",
                      height=min(38 + 35 * len(tabla), 560))
    filas_sel = ev.selection.rows if ev is not None and hasattr(ev, "selection") else []
    if filas_sel:
        st.session_state["fuente_sel"] = tabla.iloc[filas_sel[0]]["Código"]
        ir_a("detalle")
    st.download_button("Descargar ranking (CSV)", tabla_csv(tabla), f"ranking_{res.anio}.csv",
                       mime="text/csv", icon=":material/download:", key="bajar_ranking")


def grafico_aportes(fila: pd.Series) -> alt.Chart:
    """Cascada horizontal: del promedio de las fuentes al riesgo de esta fuente, por grupo."""
    aportes = [(g, 100 * float(fila[f"aporte_{tm.CLAVE_GRUPO[g]}"])) for g in tm.GRUPOS]
    aportes.sort(key=lambda x: -abs(x[1]))
    base, final = 100 * float(fila["base"]), 100 * float(fila["riesgo"])
    filas, acum = [], base
    filas.append({"grupo": f"Promedio de las fuentes: {tm.numero_cl(base, 0)}%", "ini": 0.0, "fin": base,
                  "tipo": "Promedio", "texto": f"{tm.numero_cl(base, 1)}%"})
    for g, a in aportes:
        signo = "+" if a >= 0 else "−"
        filas.append({"grupo": g, "ini": acum, "fin": acum + a, "tipo": "Sube" if a >= 0 else "Baja",
                      "texto": f"{signo}{tm.numero_cl(abs(a), 1)} pp"})
        acum += a
    filas.append({"grupo": f"Riesgo de esta fuente: {tm.numero_cl(final, 0)}%", "ini": 0.0, "fin": final,
                  "tipo": "Riesgo", "texto": f"{tm.numero_cl(final, 1)}%"})
    d = pd.DataFrame(filas)
    d["orden"] = range(len(d))
    d["x_texto"] = d[["ini", "fin"]].max(axis=1)
    y = alt.Y("grupo:N", sort=alt.SortField("orden"), title=None, axis=alt.Axis(labelLimit=320))
    color = alt.Color("tipo:N", legend=None, scale=alt.Scale(
        domain=["Promedio", "Sube", "Baja", "Riesgo"], range=[C["gris"], C["sube"], C["baja"], C["texto"]]))
    barras = alt.Chart(d).mark_bar(height={"band": 0.7}).encode(
        y=y, x=alt.X("ini:Q", title="Riesgo de corrección (%)", scale=alt.Scale(domain=[0, 100]),
                     axis=alt.Axis(values=list(range(0, 101, 10)))),
        x2="fin:Q", color=color, tooltip=[alt.Tooltip("grupo:N", title="Grupo"),
                                          alt.Tooltip("texto:N", title="Aporte")])
    textos = alt.Chart(d).mark_text(align="left", dx=6, fontSize=12, color=C["texto"]).encode(
        y=y, x="x_texto:Q", text="texto:N")
    return (barras + textos).properties(height=36 * len(d) + 30)


def pagina_detalle() -> None:
    st.title("Detalle de fuente")
    res = requiere_resultado()
    if res is None:
        return
    sim = cargar_simulador()
    f = res.fuentes
    codigos = f["fuente"].astype(str).tolist()
    sel = st.session_state.get("fuente_sel")
    i = codigos.index(sel) if sel in codigos else 0
    etiquetas = {c: f"{c} · {t} · riesgo {tm.pct_cl(r)}"
                 for c, t, r in zip(codigos, f["tipo_fuente"].astype(str), f["riesgo"])}
    elegido = st.selectbox("Fuente", codigos, index=i, format_func=etiquetas.get)
    st.session_state["fuente_sel"] = elegido
    fila = f.iloc[codigos.index(elegido)].copy()
    if pd.isna(fila.get("base")):          # archivos grandes: motivos de esta fuente a pedido
        m = tm.motivos_agrupados(f.iloc[[codigos.index(elegido)]], sim).iloc[0]
        for k, v in m.items():
            fila[k] = v

    st.markdown(
        f'<div class="cabecera"><div class="codigo">{esc(elegido)}</div><div class="meta">'
        f"{esc(fila['tipo_fuente'])} · {esc(fila['combustible_1'])} · {esc(fila['establecimiento'])} · "
        f"{esc(tm.toneladas_cl(fila['decl_co2']))} de CO₂ declaradas</div></div>",
        unsafe_allow_html=True)
    demo = modo_demo()
    cols = st.columns(4 if demo else 3)
    with cols[0]:
        st.metric("Riesgo de corrección", tm.pct_cl(fila["riesgo"]), border=True)
        st.markdown(etiqueta_nivel(fila["nivel"]) + " <span class='sub'>nivel de riesgo</span>",
                    unsafe_allow_html=True)
    p_rareza = min(int(np.floor(100 * fila["ae_percentil_tipo"])), 99)
    cols[1].metric("Rareza", f"{p_rareza}%", border=True,
                   help="Más rara que este porcentaje de las fuentes de su tipo (autoencoder).")
    cols[1].caption(f"Más rara que el {p_rareza}% de su tipo")
    cols[2].metric("Corregida el año anterior", si_no(fila["corregida_prev"]), border=True)
    if demo:
        cols[3].metric("¿El MMA la corrigió?", si_no(fila["corregida_mma"]), border=True,
                       help="Solo para la demostración: lo que hizo el MMA al validar.")

    st.subheader("Qué empuja el riesgo")
    st.altair_chart(grafico_aportes(fila), width="stretch")
    st.caption("Aporte de cada grupo de variables en puntos porcentuales (valores de Shapley exactos "
               "por grupo). En naranjo lo que sube el riesgo; en azul lo que lo baja.")
    st.markdown(f'<div class="motivo"><b>Motivo principal:</b> {esc(fila["motivo"])}</div>',
                unsafe_allow_html=True)

    with st.expander("Detalle por variable"):
        explicados = st.session_state.setdefault("explicar", {})
        if elegido not in explicados:
            st.caption("Valores SHAP por variable (permutaciones). Tarda unos segundos.")
            if st.button("Calcular detalle por variable", key=f"explicar_{elegido}"):
                with st.spinner("Calculando…"):
                    explicados[elegido] = sim.explicar(fila, n=8)
        if elegido in explicados:
            e = explicados[elegido]
            st.dataframe(pd.DataFrame({
                "Variable": e["nombre"], "Valor": e["valor_legible"].astype(str),
                "Aporte (pp)": [f"{'+' if v >= 0 else '−'}{tm.numero_cl(abs(100 * v), 1)}" for v in e["shap"]],
                "Efecto": e["efecto"]}), hide_index=True)

    st.subheader("Comparación con fuentes parecidas")
    comp = tm.comparar_fuente(sim, fila)
    if comp is None:
        st.caption("La fuente no tiene tipo o combustible para compararla.")
    else:
        def valor(ind, v, cifras):
            """cifras=True: 3 cifras significativas, para que se vea la diferencia con lo típico."""
            if pd.isna(v):
                return "—"
            if ind.startswith("CO₂"):
                return cifras_cl(v) + " t" if cifras else tm.toneladas_cl(v)
            if ind.startswith("Peso"):
                return cifras_cl(100 * v) + "%" if cifras else tm.pct_cl(v)
            return (cifras_cl(v) if cifras else tm.numero_cl(v, 3 if abs(v) < 10 else 1)) + " kg/t"

        filas = []
        for ind, v, m, p in zip(comp["indicador"], comp["tu_fuente"], comp["típico (mediana)"], comp["percentil"]):
            igual = pd.notna(v) and pd.notna(m) and (v == m or abs(v - m) < 0.01 * abs(m))
            posicion = ("igual a lo típico" if igual else
                        "—" if pd.isna(p) else f"percentil {int(round(100 * float(p)))}")
            filas.append({"Indicador": ind, "Tu fuente": valor(ind, v, not igual),
                          "Típico (mediana)": valor(ind, m, not igual), "Posición en su grupo": posicion})
        st.dataframe(pd.DataFrame(filas), hide_index=True)
        st.caption(f"Grupo de comparación: {comp['grupo'].iloc[0]}, {tm._n('fuente', int(comp['n_grupo'].iloc[0]))} "
                   f"en {tm.ANIO_TRAIN}. «Igual a lo típico»: difiere de la mediana en menos de 1%; si no, "
                   "los valores van con 3 cifras significativas.")

    st.subheader("¿Qué pasa si…?")
    st.caption("Sirve para detectar errores de digitación o de unidades, no para ajustar la declaración "
               "hasta que el riesgo baje.")
    contaminantes = [("co2", "CO₂"), ("nox", "NOx"), ("co", "CO"), ("mp", "MP")]
    with st.form(f"que_pasa_{elegido}"):
        nuevos = {}
        for col, (k, nombre) in zip(st.columns(4), contaminantes):
            v0 = fila.get(f"decl_{k}")
            nuevos[k] = col.number_input(f"{nombre} (t/año)", min_value=0.0,
                                         value=float(v0) if pd.notna(v0) else 0.0, format="%.4f",
                                         key=f"qp_{k}_{elegido}")
        unidades = st.segmented_control("Error de unidades", ["Ninguno", "÷ 1.000", "× 1.000"],
                                        default="Ninguno", required=True, key=f"qp_unidades_{elegido}")
        calcular = st.form_submit_button("Recalcular el riesgo", type="primary")
    que_pasa = st.session_state.setdefault("que_pasa", {})
    if calcular:
        escala = {"Ninguno": None, "÷ 1.000": 1e-3, "× 1.000": 1e3}.get(unidades)
        cambios = {}
        for k, v in nuevos.items():
            v0 = fila.get(f"decl_{k}")
            antes = float(v0) if pd.notna(v0) else 0.0
            if not np.isclose(v, antes, rtol=1e-9, atol=1e-12):
                cambios[f"decl_{k}"] = v * (escala or 1)
        if escala:
            cambios["escala"] = escala
        nueva = sim.recalcular(fila, cambios)
        que_pasa[elegido] = (float(fila["riesgo"]), sim.riesgo(nueva), unidades, len(cambios) - bool(escala))
    if elegido in que_pasa:
        r0, r1, unidades, n_cambios = que_pasa[elegido]
        dif = 100 * (r1 - r0)
        signo = "+" if dif >= 0 else "−"
        texto = f"de {tm.pct_cl(r0)} a {tm.pct_cl(r1)}, {signo}{tm.numero_cl(abs(dif), 0)} puntos"
        a, b = st.columns([1, 2])
        a.metric("Riesgo recalculado", tm.pct_cl(r1), delta=f"{signo}{tm.numero_cl(abs(dif), 0)} puntos",
                 delta_color="off", border=True)
        detalle = []
        if unidades != "Ninguno":
            detalle.append(f"toda la declaración {unidades}")
        if n_cambios:
            detalle.append(f"{tm._n('valor', n_cambios, 'valores')} {'cambiado' if n_cambios == 1 else 'cambiados'}")
        b.markdown(f"Con {' y '.join(detalle) or 'los mismos valores'}, el riesgo pasa **{texto}**.")


def pagina_plan() -> None:
    st.title("Plan de revisión")
    res = requiere_resultado()
    if res is None:
        return
    cfg = st.session_state.setdefault("plan_cfg", {"opcion": "8 h", "otra": 20.0,
                                                   "horas_tipo": dict(tm.HORAS_POR_TIPO),
                                                   "otras": tm.HORAS_OTRAS})
    st.markdown('<span class="sub">Qué fuentes revisar primero con las horas que tienes, para cubrir la '
                "mayor cantidad de correcciones esperadas.</span>", unsafe_allow_html=True)
    opcion = st.segmented_control("Horas disponibles", ["4 h", "8 h", "12 h", "Otra"], default=cfg["opcion"],
                                  required=True, key="horas_opcion")
    cfg["opcion"] = opcion or "8 h"
    if cfg["opcion"] == "Otra":
        cfg["otra"] = st.number_input("Horas disponibles", min_value=0.0, max_value=100000.0,
                                      value=float(cfg["otra"]), step=1.0, key="horas_otra")
        horas = float(cfg["otra"])
    else:
        horas = float(cfg["opcion"].split()[0])

    with st.expander("Supuestos de horas por tipo de fuente"):
        st.caption("Horas que toma revisar una fuente, según el comienzo del nombre de su tipo. "
                   "Son supuestos: ajústalos a tu equipo.")
        cols = st.columns(len(cfg["horas_tipo"]) + 1)
        for col, (pref, h) in zip(cols, list(cfg["horas_tipo"].items())):
            cfg["horas_tipo"][pref] = col.number_input(pref, min_value=0.0, max_value=100.0, value=float(h),
                                                       step=0.5, key=f"h_{pref}")
        cfg["otras"] = cols[-1].number_input("Otros tipos", min_value=0.0, max_value=100.0,
                                             value=float(cfg["otras"]), step=0.5, key="h_otras")

    plan = tm.plan_revision(res.fuentes, horas, cfg["horas_tipo"], cfg["otras"])
    pm, pc, pa = (plan["politicas"][k] for k in ("modelo", "co2", "azar"))
    h_txt = tm.numero_cl(horas, 0 if float(horas).is_integer() else 1)
    st.markdown(
        f'<div class="frase">Con <b>{h_txt} horas</b>, revisar según el modelo cubre el '
        f"<b>{tm.pct_cl(pm['pct'])}</b> de las correcciones esperadas; por más CO₂, el "
        f"{tm.pct_cl(pc['pct'])}; al azar, el {tm.pct_cl(pa['pct'])}.</div>", unsafe_allow_html=True)
    st.write("")

    izq, der = st.columns([3, 2], gap="large")
    with izq:
        d = pd.DataFrame({"Política": [pm["nombre"], pc["nombre"], pa["nombre"]],
                          "pct": [100 * (p["pct"] if pd.notna(p["pct"]) else 0) for p in (pm, pc, pa)]})
        d["texto"] = [tm.pct_cl(v / 100) for v in d["pct"]]
        d["es_modelo"] = ["Modelo", "Otra", "Otra"]
        y = alt.Y("Política:N", sort=None, title=None, axis=alt.Axis(labelLimit=200, labelFontSize=12))
        barras = alt.Chart(d).mark_bar(height={"band": 0.62}).encode(
            y=y, x=alt.X("pct:Q", scale=alt.Scale(domain=[0, 100]), title="Correcciones esperadas cubiertas (%)"),
            color=alt.Color("es_modelo:N", legend=None,
                            scale=alt.Scale(domain=["Modelo", "Otra"], range=[C["acento"], C["gris"]])))
        textos = alt.Chart(d).mark_text(align="left", dx=6, fontSize=13, color=C["texto"]).encode(
            y=y, x="pct:Q", text="texto:N")
        st.altair_chart((barras + textos).properties(height=170), width="stretch")
    with der:
        st.metric("CO₂ revisado con el plan del modelo", tm.toneladas_cl(pm["co2"]), border=True,
                  help="CO₂ declarado por las fuentes del plan.")
        st.caption(f"{tm.pct_cl(pm['co2_pct'])} del CO₂ declarado. Por más CO₂: "
                   f"{tm.toneladas_cl(pc['co2'])}; al azar (esperado): {tm.toneladas_cl(pa['co2'])}. "
                   f"Correcciones esperadas en todo el archivo: {tm.numero_cl(plan['total_esperadas'], 1)} "
                   "(suma del riesgo de todas las fuentes).")

    st.subheader("Plan según el modelo")
    t = pm["tabla"]
    if t.empty:
        st.info("Con estas horas no alcanza para revisar ninguna fuente.")
    else:
        plan_tabla = pd.DataFrame({
            "Orden": range(1, len(t) + 1), "Código": t["fuente"].astype(str).to_numpy(),
            "Tipo": t["tipo_fuente"].astype(str).to_numpy(), "Riesgo": 100 * t["riesgo"].to_numpy(float),
            "Horas": t["horas"].to_numpy(float), "Horas acumuladas": t["horas_acumuladas"].to_numpy(float),
            "Motivo principal": t["motivo"].astype(str).to_numpy()})
        st.dataframe(plan_tabla, hide_index=True, column_config={
            "Orden": st.column_config.NumberColumn(width=58),
            "Código": st.column_config.TextColumn(width=118),
            "Tipo": st.column_config.TextColumn(width=165),
            "Riesgo": st.column_config.ProgressColumn("Riesgo", format="%.0f%%", min_value=0, max_value=100,
                                                      width=110, color=C["sube"]),
            "Horas": st.column_config.NumberColumn(format="localized", width=62),
            "Horas acumuladas": st.column_config.NumberColumn(format="localized", width=128),
            "Motivo principal": st.column_config.TextColumn(width=340)})
        st.download_button("Descargar plan (CSV)", tabla_csv(plan_tabla), f"plan_revision_{res.anio}.csv",
                           mime="text/csv", icon=":material/download:", key="bajar_plan")
    st.caption(f"{tm._n('fuente', pm['n'])}, {tm.numero_cl(pm['horas_usadas'], 1)} de {h_txt} horas. "
               f"Método: {pm['nota']}. Correcciones esperadas = suma del riesgo de las fuentes revisadas.")


# %% Páginas: Proyecto
def pagina_problema() -> None:
    st.title("Problema e impacto")
    sim = cargar_simulador()
    fa = sim.datos
    validados = fa[fa["validado"].astype(bool)]
    tasas = validados.groupby("anio")["y"].agg(["mean", "sum", "size"])
    omitidas = validados["filas_omitidas"].sum() / validados["filas_corregidas"].sum()
    anio_co2 = tm.ANIO_TRAIN
    pct_co2 = co2_corregido_ruea(anio_co2)
    tasa_media = tasas["mean"].mean()
    st.markdown(
        "Cada año los establecimientos declaran sus emisiones al aire por fuente (calderas, hornos, "
        "grupos electrógenos) en el sistema RUEA. El Ministerio del Medio Ambiente (MMA) valida esas "
        "cifras antes de publicarlas en el RETC y, cuando una declaración no es confiable según sus "
        f"reglas, la **corrige**: en el {tm.pct_cl(omitidas)} de las filas corregidas la emisión "
        "declarada se omite y queda en 0 t. Hoy la empresa se entera después de declarar.")
    cols = st.columns(len(tasas) + 1)
    for col, (anio, t) in zip(cols, tasas.iterrows()):
        col.metric(f"Fuentes corregidas en {anio}", tm.pct_cl(t["mean"], 1), border=True,
                   help=f"{tm.numero_cl(t['sum'])} de {tm.numero_cl(t['size'])} fuentes")
    cols[-1].metric(f"CO₂ corregido en {anio_co2}", tm.pct_cl(pct_co2), border=True,
                    help="CO₂ declarado en filas de origen RUEA que el MMA corrigió, sobre el total RUEA.")
    st.caption(f"Cerca de 1 de cada {round(1 / tasa_media)} fuentes se corrige cada año, y esas fuentes "
               f"concentran el {tm.pct_cl(pct_co2)} del CO₂ declarado por el sistema RUEA en {anio_co2}. "
               "Calculado con la tabla fuente-año y los parquet del ETL.")

    st.subheader("¿Por qué le importa a la empresa?")
    texto = readme_entre("**¿Por qué importa para la empresa?**", "**Solución propuesta:**")
    st.markdown(texto or "Ver la sección 1 del README.")
    st.subheader("La solución en tres pasos")
    pasos = [("1", "Estima el riesgo", "Probabilidad de que el MMA corrija cada fuente, solo con "
              "información que la empresa ya tiene al declarar."),
             ("2", "Explica el porqué", "Qué grupo de variables empuja el riesgo, cómo se compara con "
              "fuentes parecidas y qué pasa si se corrige un valor."),
             ("3", "Prioriza", "Qué revisar primero con horas limitadas (problema de la mochila).")]
    for col, (n, t, d) in zip(st.columns(3), pasos):
        col.markdown(f'<div class="paso"><div class="n">{n}</div><div class="t">{t}</div>'
                     f'<div class="d">{d}</div></div>', unsafe_allow_html=True)
    st.caption("Fuentes: README del proyecto (sección 1 y referencias).")


# Tres filas en serpentina para que se lea a pantalla completa: datos (→), modelos (←), herramienta (→).
DOT = """
digraph {{
  rankdir=TB; bgcolor="transparent"; newrank=true; nodesep=0.5; ranksep=0.8; pad=0.15;
  node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="#C9D0C6", penwidth=1.4,
        fontname="IBM Plex Sans", fontsize={fn}, fontcolor="#16221E", margin="0.22,0.12", width=2.9, height=0.9];
  edge [color="#4E5D57", penwidth=1.5, arrowsize=0.9, fontname="IBM Plex Sans", fontsize={fe}, fontcolor="#4E5D57"];
  {{ rank=same; retc; etl; parquet; fa; }}
  {{ rank=same; sim; mod; ae; }}
  {{ rank=same; emp; herr; app; }}
  retc [label=<<b>Portal RETC (MMA)</b><br/>archivos {a0}–{a1}>];
  etl [label=<<b>ETL (§1–§2)</b><br/>lectura y limpieza>];
  parquet [label=<<b>Parquet por año</b><br/>manifiesto + bitácora>, shape=cylinder];
  fa [label=<<b>Tabla fuente-año (§3)</b><br/>+ controles (§4)>];
  ae [label=<<b>Autoencoder (§6)</b><br/>rareza sin etiqueta>];
  mod [label=<<b>Modelos (§5, §7)</b><br/>entrenar y evaluar>];
  sim [label=<<b>Simulador (§8)</b><br/>riesgo · qué pasa si>];
  emp [label=<<b>Declaración anual</b><br/>de la empresa (xlsx/csv)>,fillcolor="#F4F5F2", style="rounded,filled,dashed"];
  herr [label=<<b>Herramienta (§10)</b><br/>historial · motivos · plan>];
  app [label=<<b>App Streamlit</b><br/>app.py>, fillcolor="#1B5E47", fontcolor="#FFFFFF", color="#1B5E47"];
  retc -> etl -> parquet -> fa;
  fa -> ae; fa -> mod;
  sim -> mod -> ae [dir=back];
  sim -> herr [weight=8];
  emp -> herr [label="mismo ETL"];
  herr -> app;
  retc -> emp [style=invis, weight=8];
  etl -> sim [style=invis, weight=8];
  parquet -> mod [style=invis, weight=8];
}}
"""


def pagina_datos() -> None:
    st.title("Datos y pipeline")
    man = leer_manifiesto()
    st.markdown("**Fuente:** MMA, RETC, *Emisiones al aire de fuentes puntuales*. Un archivo por año, "
                "con formatos y nombres de columnas distintos; el ETL detecta el esquema de cada uno.")
    t = pd.DataFrame({"Año": man["anio"].astype(str), "Archivo": man["archivo"], "Esquema": man["esquema"],
                      "Filas": man["filas_crudas"].map(tm.numero_cl),
                      "Versión MMA": man["version_mma"].fillna("—"),
                      "SHA-256": man["sha256"].str[:12] + "…"})
    st.dataframe(t, hide_index=True)

    st.subheader("Arquitectura")
    st.graphviz_chart(DOT.format(a0=int(man["anio"].min()), a1=int(man["anio"].max()), fn=LETRA_NODO,
                                 fe=LETRA_FLECHA), width="stretch")

    st.subheader("Bitácora del ETL")
    log = leer_reporte("etl_log.csv")
    resumen = log[~log["paso"].isin(["lectura", "salida"])].copy()
    st.caption("Cada decisión de limpieza con su número de filas (reports/etl_log.csv).")
    resumen["filas"] = resumen["filas"].map(tm.numero_cl)
    st.dataframe(resumen.rename(columns={"anio": "Año", "paso": "Paso", "filas": "Filas", "detalle": "Detalle"}),
                 hide_index=True, height=320)

    st.subheader("Cómo agregar un año")
    st.markdown(
        "1. Descargar el archivo del portal RETC y dejarlo en `data/raw/` (con cualquier nombre).\n"
        "2. Correr `python trabajo_ml.py datos --anios <año>`: el ETL toma el año desde los datos, "
        "procesa solo ese archivo y reconstruye la tabla fuente-año y los controles.\n\n"
        "Si el MMA publica un formato nuevo, el ETL se detiene e indica las columnas que faltan; basta "
        "con agregar el esquema o los sinónimos en la sección 1 de `trabajo_ml.py`.")


def pagina_modelos() -> None:
    st.title("Modelos y validación")
    meta = tm.leer_meta()
    st.markdown(f"Entrenamiento con {meta['anio_entrenamiento']} (validación cruzada de 5 particiones, "
                f"agrupada por establecimiento) y prueba con {meta['anio_prueba']}, usada una sola vez. "
                "Métrica principal: precisión promedio (AP), porque solo una de cada diez fuentes se corrige.")
    sb = leer_reporte("scoreboard.csv")
    tabla = pd.DataFrame({
        "Modelo": sb["modelo"],
        f"AP validación cruzada {meta['anio_entrenamiento']}": [
            "—" if pd.isna(a) else f"{tm.numero_cl(a, 3)} ± {tm.numero_cl(s, 3)}" for a, s in zip(sb["AP_cv"], sb["AP_cv_sd"])],
        f"AP prueba {meta['anio_prueba']}": sb["AP"].map(lambda v: tm.numero_cl(v, 3)),
        "AUC": sb["AUC"].map(lambda v: tm.numero_cl(v, 3)),
        f"Precisión en las {tm.numero_cl(tm.KS[-1])} de mayor riesgo": sb[f"precision@{tm.KS[-1]}"].map(
            lambda v: tm.pct_cl(v, 1))})
    st.subheader("Comparación de modelos")
    st.dataframe(tabla, hide_index=True)
    st.caption(f"Mejor por validación cruzada: {meta['mejor_modelo']}. Modelo final: {meta['modelo_final']} "
               "(reports/scoreboard.csv).")
    izq, der = st.columns([3, 2], gap="large")
    izq.image(str(tm.DIR_REPORTES / "pr_curvas.png"), caption=f"Curvas precisión-recall, prueba {meta['anio_prueba']}")
    mejor = sb.sort_values("AP", ascending=False).iloc[0]
    reglas = sb[sb["modelo"].str.startswith("Regla")]["AP"]
    modelos_ap = sb[~sb["modelo"].str.startswith("Regla") & (sb["modelo"] != "Dummy")]["AP"]
    der.markdown(
        f"- Los modelos duplican a las reglas simples: AP {tm.numero_cl(modelos_ap.min(), 2)}–"
        f"{tm.numero_cl(modelos_ap.max(), 2)} contra {tm.numero_cl(reglas.min(), 2)}–{tm.numero_cl(reglas.max(), 2)}.\n"
        f"- {mejor['modelo']}: de las {tm.numero_cl(tm.KS[-1])} fuentes con más riesgo en {meta['anio_prueba']}, "
        f"el {tm.pct_cl(mejor[f'precision@{tm.KS[-1]}'], 1)} fue corregida por el MMA.\n"
        "- El azar (dummy) acierta en la proporción de corregidas: por eso la métrica es la AP y no la exactitud.")

    st.subheader("Autoencoder: rareza sin etiqueta")
    ae = leer_reporte("autoencoder.csv")
    st.dataframe(pd.DataFrame({
        "Prueba": ae["prueba"], "Ventana de entrenamiento": ae["ventana"], "Evaluación": ae["anio_eval"].astype(str),
        "AP": ae["AP"].map(lambda v: tm.numero_cl(v, 4)),
        f"AP prueba {meta['anio_prueba']}": ae["AP_prueba_2025"].map(lambda v: tm.numero_cl(v, 4))}), hide_index=True)

    st.subheader("Robustez con varias semillas")
    rob = leer_reporte("robustez_semillas.csv")
    n = rob["semilla"].nunique()
    gana_cv = rob.loc[rob.groupby("semilla")["AP_cv"].idxmax(), "modelo"].value_counts()
    gana_te = rob.loc[rob.groupby("semilla")["AP_prueba_2025"].idxmax(), "modelo"].value_counts()
    r = rob.groupby("modelo", sort=False).agg(cv=("AP_cv", "mean"), cv_sd=("AP_cv", "std"),
                                              te=("AP_prueba_2025", "mean"), te_sd=("AP_prueba_2025", "std"))
    st.dataframe(pd.DataFrame({
        "Modelo": r.index,
        "AP validación cruzada": [f"{tm.numero_cl(a, 3)} ± {tm.numero_cl(s, 3)}" for a, s in zip(r["cv"], r["cv_sd"])],
        "AP prueba": [f"{tm.numero_cl(a, 3)} ± {tm.numero_cl(s, 3)}" for a, s in zip(r["te"], r["te_sd"])],
        "Mejor en validación cruzada": [f"{gana_cv.get(m, 0)} de {n}" for m in r.index],
        "Mejor en prueba": [f"{gana_te.get(m, 0)} de {n}" for m in r.index]}), hide_index=True)
    piv = rob.pivot(index="semilla", columns="modelo")
    con, sin = "Gradient boosting + autoencoder", "Gradient boosting"
    d_cv = (piv["AP_cv"][con] - piv["AP_cv"][sin])
    d_te = (piv["AP_prueba_2025"][con] - piv["AP_prueba_2025"][sin])
    st.markdown(
        f"Con {n} semillas ({', '.join(map(str, rob['semilla'].unique()))}), el autoencoder mejora al boosting "
        f"en validación cruzada en {int((d_cv > 0).sum())} de {n} semillas "
        f"({'+' if d_cv.mean() >= 0 else '−'}{tm.numero_cl(abs(d_cv.mean()), 3)} de AP en promedio) y en la "
        f"prueba en {int((d_te > 0).sum())} de {n} ({'+' if d_te.mean() >= 0 else '−'}"
        f"{tm.numero_cl(abs(d_te.mean()), 3)}). **La mejora es pequeña, del orden de la variación entre "
        "semillas, pero consistente.**")

    st.subheader("Segmentos")
    seg = leer_reporte("segmentos.csv")
    cols_m = [c for c in ["Gradient boosting + autoencoder", "Gradient boosting", "Red neuronal (MLP)"] if c in seg]
    t = pd.DataFrame({"Segmento": seg["segmento"], "Fuentes": seg["fuentes"].map(tm.numero_cl),
                      "Tasa de corrección": seg["tasa_correccion"].map(lambda v: tm.pct_cl(v, 1))})
    for c in cols_m:
        t[f"AP {c}"] = seg[c].map(lambda v: tm.numero_cl(v, 3))
    st.dataframe(t, hide_index=True)
    st.caption(f"Precisión promedio por segmento en la prueba {meta['anio_prueba']} (reports/segmentos.csv). "
               "Las fuentes nuevas y los establecimientos nunca vistos son más difíciles: no tienen historial.")

    st.markdown("**Confirmación del MLP en establecimientos nuevos**")
    conf = leer_reporte("confirmacion_mlp.csv")
    pares = list(dict.fromkeys(zip(conf["entrena"], conf["prueba"])))
    ap = conf.pivot(index="modelo", columns=["entrena", "prueba"], values="AP_establecimientos_nuevos")
    ap = ap.loc[list(dict.fromkeys(conf["modelo"])), pares]
    ap.columns = [f"AP entrena {a} → prueba {b}" for a, b in pares]
    st.dataframe(ap.reset_index().rename(columns={"modelo": "Modelo"}).style
                 .format(lambda v: tm.numero_cl(v, 3), subset=list(ap.columns))
                 .highlight_max(subset=list(ap.columns), props=f"background-color:{CONTROL['ok'][3]};color:{C['acento']}"),
                 hide_index=True)
    n_nuevas = conf.drop_duplicates(["entrena", "prueba"])
    st.caption("Precisión promedio en fuentes de establecimientos que no estaban en el año de entrenamiento ("
               + "; ".join(f"{tm.numero_cl(r.fuentes_nuevas)} fuentes en {r.prueba}, {tm.pct_cl(r.tasa_nuevas, 1)} "
                           "corregidas" for r in n_nuevas.itertuples())
               + "). Modelos reentrenados con un año y probados con el siguiente, sin las variables de "
               "correcciones anteriores; por eso las AP no coinciden con la tabla de segmentos "
               "(reports/confirmacion_mlp.csv). En verde, el mejor de cada columna.")
    mejor = ap.idxmax()
    if mejor.iloc[-1] == "Red neuronal (MLP)" and (mejor.iloc[:-1] != "Red neuronal (MLP)").all():
        st.markdown("La ventaja del MLP en establecimientos nuevos aparece en la prueba 2025, pero no se repite "
                    "entre 2023 y 2024; por eso se usa un solo modelo (D16).")


def pagina_riesgos() -> None:
    st.title("Usuarios y riesgos")
    st.subheader("Usuarios")
    st.markdown(readme_entre("**Usuarios potenciales**", "**Riesgos de datos y cómo se manejan**")
                or "Ver la sección 7 del README.")
    st.subheader("Riesgos de datos y cómo se manejan")
    st.markdown(readme_entre("**Riesgos de datos y cómo se manejan**", "\n## ")
                or "Ver la sección 7 del README.")


# %% Navegación y barra lateral
def barra_lateral(paginas: dict) -> None:
    with st.sidebar:
        st.markdown("### Revisa tu declaración")
        st.caption("Riesgo de corrección del MMA · RETC")
        st.markdown("**Revisa tu declaración**")
        for k in ("subir", "revision", "resultados", "detalle", "plan"):
            st.page_link(paginas[k])
        st.markdown("**Proyecto**")
        for k in ("problema", "datos", "modelos", "riesgos"):
            st.page_link(paginas[k])
        st.divider()
        res = resultado()
        if res is not None:
            st.markdown(f"**Archivo:** {esc(res.nombre)}  \n**Año:** {res.anio} · "
                        f"**Fuentes:** {tm.numero_cl(len(res.fuentes))}")
            if st.button("Empezar de nuevo", icon=":material/restart_alt:", key="empezar_de_nuevo"):
                for k in ("res", "pendiente", "fuente_sel", "sha_subido", "que_pasa", "explicar", "plan_cfg"):
                    st.session_state.pop(k, None)
                ir_a("subir")
        # El valor se guarda aparte: Streamlit reinicia los widgets al cambiar de página
        st.toggle("Modo demo: mostrar qué hizo el MMA", value=st.session_state.get("_demo", False),
                  key="demo", on_change=lambda: st.session_state.update(_demo=st.session_state["demo"]),
                  help="Agrega lo que hizo el MMA al validar (solo para la presentación).")
        st.divider()
        st.markdown('<div class="pie">Proyecto ML y BI · UdeC 2026 · Gian del Valle y Vasco Ordóñez</div>',
                    unsafe_allow_html=True)


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.logo(str(Path(__file__).parent / "assets" / "logo_greenclaim.png"), size="large")
    paginas = {
        "subir": st.Page(pagina_subir, title="Subir declaración", icon=":material/upload_file:",
                         url_path="subir", default=True),
        "revision": st.Page(pagina_revision, title="Revisión del archivo", icon=":material/fact_check:",
                            url_path="revision"),
        "resultados": st.Page(pagina_resultados, title="Resultados", icon=":material/leaderboard:",
                              url_path="resultados"),
        "detalle": st.Page(pagina_detalle, title="Detalle de fuente", icon=":material/search:",
                           url_path="detalle"),
        "plan": st.Page(pagina_plan, title="Plan de revisión", icon=":material/checklist:", url_path="plan"),
        "problema": st.Page(pagina_problema, title="Problema e impacto", icon=":material/flag:",
                            url_path="problema"),
        "datos": st.Page(pagina_datos, title="Datos y pipeline", icon=":material/account_tree:",
                         url_path="datos"),
        "modelos": st.Page(pagina_modelos, title="Modelos y validación", icon=":material/insights:",
                           url_path="modelos"),
        "riesgos": st.Page(pagina_riesgos, title="Usuarios y riesgos", icon=":material/shield:",
                           url_path="riesgos"),
    }
    st.session_state["_paginas"] = paginas
    nav = st.navigation({"Revisa tu declaración": [paginas[k] for k in ("subir", "revision", "resultados",
                                                                         "detalle", "plan")],
                         "Proyecto": [paginas[k] for k in ("problema", "datos", "modelos", "riesgos")]},
                        position="hidden")
    # Atajos para la presentación: ?ejemplo=1 carga el ejemplo; ?fuente=<código> y ?demo=1
    if st.query_params.get("ejemplo") == "1" and resultado() is None:
        ruta = tm.DIR_EJEMPLOS / "declaracion_ejemplo.xlsx"
        if ruta.exists():
            datos = ruta.read_bytes()
            with st.spinner("Cargando la declaración de ejemplo…"):
                st.session_state["res"] = procesar(tm.sha256(datos), ruta.name, "", None, datos)
    if "fuente" in st.query_params and "fuente_sel" not in st.session_state:
        st.session_state["fuente_sel"] = st.query_params["fuente"]
    if st.query_params.get("demo") == "1" and "_demo" not in st.session_state:
        st.session_state["_demo"] = True
    barra_lateral(paginas)
    destino = st.session_state.pop("_ir_a", None)     # para cambiar de página desde las pruebas
    if destino in paginas:
        st.switch_page(paginas[destino])
    nav.run()


main()
