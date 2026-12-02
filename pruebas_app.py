"""Pruebas de la app "Revisa tu declaración" (sección 10 de trabajo_ml.py y app.py).

Uso
    python pruebas_app.py              pruebas 1 a 6 (≈ 1–2 min)
    python pruebas_app.py --completo   además, la prueba de punta a punta con el año completo del MMA
                                       (data/raw/ckan_fp_2025_da.xlsx: ≈ 2,5 min y ≈ 1,6 GB de RAM)

1. De punta a punta: el riesgo del ejemplo es igual a `score` de scores_2025.parquet (1e-6).
2. Motivos: base + Σ aportes = riesgo (1e-9) y los grupos cubren exactamente las variables.
3. Mapeo manual: sin columna de código de fuente reconocible se levanta ColumnasFaltantes; con
   `mapa` se procesa y da el mismo riesgo. Lo mismo sin columna de año.
4. Plan: con horas para todo, las tres políticas cubren el 100%; con 0 horas, ninguna fuente; el
   plan del modelo nunca cubre menos que "más CO₂ primero" y es óptimo (se compara con
   programación dinámica en casos al azar).
5. App sin navegador (streamlit.testing.v1.AppTest): ejemplo, todas las páginas, "¿qué pasa si…?"
   con ÷ 1.000, plan con 4, 8 y 12 horas, modo demo y formulario de columnas faltantes.
6. App real: streamlit run app.py responde "ok" en /_stcore/health.
"""
from __future__ import annotations

import argparse
import io
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import trabajo_ml as tm  # noqa: E402

EJEMPLO = tm.DIR_EJEMPLOS / "declaracion_ejemplo.xlsx"
_cache: dict = {}


def memoria_mb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return float("nan")


def simulador() -> tm.Simulador:
    if "sim" not in _cache:
        _cache["sim"] = tm.Simulador()
    return _cache["sim"]


def resultado_ejemplo() -> tm.Resultado:
    if "res" not in _cache:
        if not EJEMPLO.exists():
            tm.crear_ejemplos(verificar=False)
        _cache["res"] = tm.procesar_declaracion(EJEMPLO.read_bytes(), EJEMPLO.name, sim=simulador())
    return _cache["res"]


# ---------------------------------------------------------------- 1. de punta a punta
def prueba_punta_a_punta() -> str:
    t = time.perf_counter()
    res = resultado_ejemplo()
    seg = time.perf_counter() - t
    comp = tm.verificar_contra_scores(res)
    assert comp["score"].notna().all(), "Hay fuentes del ejemplo sin score"
    dif = comp["diferencia"].abs().max()
    assert dif <= 1e-6, f"El riesgo no calza con scores_2025: diferencia máxima {dif:.2e}"
    assert seg < 15, f"Procesar el ejemplo tardó {seg:.1f} s (meta: < 15 s)"
    return f"{len(comp)} fuentes, diferencia máxima {dif:.1e}; procesado en {seg:.1f} s"


def prueba_punta_a_punta_completo() -> str:
    ruta = tm.DIR_RAW / "ckan_fp_2025_da.xlsx"
    if not ruta.exists():
        return "OMITIDA: no está data/raw/ckan_fp_2025_da.xlsx"
    t = time.perf_counter()
    res = tm.procesar_declaracion(ruta.read_bytes(), ruta.name, sim=simulador())
    seg = time.perf_counter() - t
    comp = tm.verificar_contra_scores(res)
    assert comp["score"].notna().all(), "Hay fuentes sin score"
    dif = comp["diferencia"].abs().max()
    assert dif <= 1e-6, f"diferencia máxima {dif:.2e} ({int((comp['diferencia'].abs() > 1e-6).sum())} fuentes)"
    try:
        import psutil
        pico = f"; pico de memoria del proceso {psutil.Process().memory_info().peak_wset / 2**20:,.0f} MB"
    except (ImportError, AttributeError):
        pico = ""
    etapas = ", ".join(f"{k.lower()} {v:.0f} s" for k, v in res.tiempos.items())
    return f"{len(comp):,} fuentes, diferencia máxima {dif:.1e}; {seg:.0f} s ({etapas}){pico}"


# ---------------------------------------------------------------- 2. motivos
def prueba_motivos() -> str:
    sim, res = simulador(), resultado_ejemplo()
    tm._verificar_grupos(sim.num + sim.cat)
    f = res.fuentes
    aportes = f[[f"aporte_{tm.CLAVE_GRUPO[g]}" for g in tm.GRUPOS]].sum(axis=1)
    dif = (f["base"] + aportes - f["riesgo"]).abs().max()
    assert dif <= 1e-9, f"base + Σ aportes ≠ riesgo (diferencia {dif:.2e})"
    assert (f["motivo"] != "—").all(), "Hay fuentes sin motivo en el ejemplo"
    bajas = f["riesgo"] < tm.UMBRAL_MEDIO
    assert (f.loc[bajas, "motivo"] == tm.SIN_SENALES).all()
    return (f"{len(f)} fuentes, |base + Σ aportes − riesgo| ≤ {dif:.1e}; "
            f"{len(tm.GRUPOS)} grupos cubren las {len(sim.num + sim.cat)} variables")


# ---------------------------------------------------------------- 3. mapeo manual
def _csv_sin(columna: str, nuevo_nombre: str | None) -> bytes:
    df = pd.read_excel(EJEMPLO, dtype=str, keep_default_na=False)
    df = df.rename(columns={columna: nuevo_nombre}) if nuevo_nombre else df.drop(columns=[columna])
    return df.to_csv(sep=";", index=False).encode("utf-8")


def prueba_mapeo_manual() -> str:
    sim, ref = simulador(), resultado_ejemplo()
    riesgo_ref = ref.fuentes.set_index("fuente")["riesgo"]
    datos = _csv_sin("Código fuente", "Identificador del equipo")
    try:
        tm.procesar_declaracion(datos, "sin_codigo.csv", sim=sim)
        raise AssertionError("No levantó ColumnasFaltantes")
    except tm.ColumnasFaltantes as e:
        assert e.faltan == ["fuente"], f"faltan = {e.faltan}"
        assert "Identificador del equipo" in e.columnas
        mapa = {**e.mapa, "Identificador del equipo": "fuente"}
    res = tm.procesar_declaracion(datos, "sin_codigo.csv", mapa=mapa, sim=sim)
    dif = (res.fuentes.set_index("fuente")["riesgo"] - riesgo_ref).abs().max()
    assert len(res.fuentes) == len(ref.fuentes) and dif <= 1e-12, f"diferencia {dif}"

    datos = _csv_sin("Año", None)
    try:
        tm.procesar_declaracion(datos, "sin_anio.csv", sim=sim)
        raise AssertionError("No levantó ColumnasFaltantes sin año")
    except tm.ColumnasFaltantes as e:
        assert e.faltan == ["anio"], f"faltan = {e.faltan}"
    res = tm.procesar_declaracion(datos, "sin_anio.csv", anio=tm.ANIO_TEST, sim=sim)
    dif2 = (res.fuentes.set_index("fuente")["riesgo"] - riesgo_ref).abs().max()
    assert dif2 <= 1e-12, f"diferencia sin año {dif2}"
    return ("sin código de fuente: ColumnasFaltantes(['fuente']) y, con mapa, mismo riesgo; "
            "sin año: ColumnasFaltantes(['anio']) y, con anio=2025, mismo riesgo")


# ---------------------------------------------------------------- 4. plan
def _optimo_dp(p, h, H, paso=0.5) -> float:
    """Mochila exacta por programación dinámica (horas múltiplos de `paso`)."""
    w = np.round(np.asarray(h) / paso).astype(int)
    cap = int(np.floor(H / paso + 1e-9))
    mejor = np.zeros(cap + 1)
    for pi, wi in zip(p, w):
        if wi <= cap:
            mejor[wi:] = np.maximum(mejor[wi:], mejor[:cap + 1 - wi] + pi)
    return float(mejor.max())


def prueba_plan() -> str:
    f = resultado_ejemplo().fuentes
    total = f["horas"].sum()
    todo = tm.plan_revision(f, total)
    for k, pol in todo["politicas"].items():
        assert abs(pol["pct"] - 1) < 1e-12, f"{k}: con horas para todo cubre {pol['pct']:.3f}"
    cero = tm.plan_revision(f, 0)
    assert cero["politicas"]["modelo"]["n"] == 0 and cero["politicas"]["co2"]["n"] == 0
    assert cero["politicas"]["azar"]["esperadas"] == 0
    for H in np.arange(0, total + 1, 0.5):
        pl = tm.plan_revision(f, H)
        m, c = pl["politicas"]["modelo"], pl["politicas"]["co2"]
        assert m["esperadas"] >= c["esperadas"] - 1e-12, f"H={H}: modelo {m['esperadas']} < CO₂ {c['esperadas']}"
        assert m["horas_usadas"] <= H + 1e-9
        assert abs(m["esperadas"] - _optimo_dp(f["riesgo"], f["horas"], H)) < 1e-9, f"H={H}: no es óptimo"
    rng = np.random.default_rng(tm.SEMILLA)
    for i in range(40):                      # casos al azar: óptimo frente a programación dinámica
        n = int(rng.integers(5, 60))
        d = pd.DataFrame({"riesgo": rng.beta(0.4, 2, n), "tipo_fuente": "x",
                          "decl_co2": rng.lognormal(3, 2, n),
                          "horas": rng.choice([0.5, 1.0, 2.0, 1.5], n)})
        H = float(rng.choice(np.arange(0, d["horas"].sum(), 0.5)))
        pl = tm.plan_revision(d, H)
        opt = _optimo_dp(d["riesgo"], d["horas"], H)
        assert abs(pl["politicas"]["modelo"]["esperadas"] - opt) < 1e-9, f"caso {i}: no es óptimo"
        assert pl["politicas"]["modelo"]["esperadas"] >= pl["politicas"]["co2"]["esperadas"] - 1e-12
    return (f"100% con {total:g} h; 0 fuentes con 0 h; modelo ≥ más CO₂ y óptimo (programación "
            f"dinámica) para {len(np.arange(0, total + 1, 0.5))} valores de H y 40 casos al azar")


# ---------------------------------------------------------------- 5. app sin navegador
def prueba_app() -> str:
    from streamlit.testing.v1 import AppTest

    def sin_errores(at, donde):
        if len(at.exception):
            raise AssertionError(f"{donde}: {at.exception[0].message}")
        if len(at.error):
            raise AssertionError(f"{donde}: {at.error[0].value}")

    def ir(at, pagina, titulo):
        at.session_state["_ir_a"] = pagina
        at.run()
        sin_errores(at, pagina)
        assert [t.value for t in at.title] == [titulo], f"{pagina}: títulos {[t.value for t in at.title]}"

    at = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=300)
    at.run()
    sin_errores(at, "inicio")
    at.button(key="usar_ejemplo").click().run()
    sin_errores(at, "usar ejemplo")
    assert at.title[0].value == "Revisión del archivo", "No llegó a la revisión del archivo"
    paginas = {"resultados": "Resultados", "detalle": "Detalle de fuente", "plan": "Plan de revisión",
               "problema": "Problema e impacto", "datos": "Datos y pipeline",
               "modelos": "Modelos y validación", "riesgos": "Usuarios y riesgos",
               "subir": "Revisa tu declaración antes de enviarla", "revision": "Revisión del archivo"}
    for p, titulo in paginas.items():
        ir(at, p, titulo)
    at.button(key="ver_resultados").click().run()
    sin_errores(at, "ver resultados")
    assert at.title[0].value == "Resultados"

    # Modo demo: se mantiene al cambiar de página y agrega la columna del MMA
    at.toggle(key="demo").set_value(True).run()
    ir(at, "resultados", "Resultados")
    assert "¿El MMA la corrigió?" in at.dataframe[0].value.columns, "Modo demo sin columna del MMA"

    # ¿Qué pasa si…? con ÷ 1.000 en la fuente de mayor riesgo
    ir(at, "detalle", "Detalle de fuente")
    clave = next(w.key for w in at.segmented_control if w.key and w.key.startswith("qp_unidades_"))
    at.segmented_control(key=clave).set_value("÷ 1.000")
    next(b for b in at.button if b.label == "Recalcular el riesgo").click().run()
    sin_errores(at, "qué pasa si")
    m = [x for x in at.metric if x.label == "Riesgo recalculado"]
    assert m, "No apareció el riesgo recalculado"
    qp = m[0].value, m[0].delta
    clave = next(b.key for b in at.button if b.key and b.key.startswith("explicar_"))
    at.button(key=clave).click().run()
    sin_errores(at, "detalle por variable")

    # Plan con 4, 8 y 12 horas
    ir(at, "plan", "Plan de revisión")
    frases = {}
    for op in ("4 h", "8 h", "12 h"):
        at.segmented_control(key="horas_opcion").set_value(op).run()
        sin_errores(at, f"plan {op}")
        frases[op] = next(x.value for x in at.markdown if "revisar según el modelo cubre" in x.value)
        assert f"Con <b>{op.split()[0]} horas</b>" in frases[op], frases[op]
    pct8 = frases["8 h"].split("cubre el <b>")[1].split("</b>")[0]

    # Formulario de columnas faltantes (como si se hubiera subido un CSV sin código de fuente)
    datos = _csv_sin("Código fuente", "Identificador del equipo")
    columnas = list(pd.read_csv(io.BytesIO(datos), sep=";", nrows=0).columns)
    mapa = {k: v for k, v in tm.mapear_columnas(columnas)[1].items()}
    at.session_state["pendiente"] = {"nombre": "sin_codigo.csv", "datos": datos, "faltan": ["fuente"],
                                     "mapa": mapa, "columnas": columnas}
    ir(at, "subir", "Revisa tu declaración antes de enviarla")
    at.selectbox(key="mapeo_fuente").set_value("Identificador del equipo")
    next(b for b in at.button if b.label == "Procesar con estas columnas").click().run()
    sin_errores(at, "formulario de columnas")
    assert at.title[0].value == "Revisión del archivo", "El formulario no procesó el archivo"
    mem = memoria_mb()
    return (f"{len(paginas)} páginas sin excepciones; ÷ 1.000 en la fuente de mayor riesgo → {qp[0]} "
            f"({qp[1]}); plan con 8 h cubre {pct8}; modo demo y formulario de columnas OK; "
            f"memoria del proceso de prueba {mem:,.0f} MB")


# ---------------------------------------------------------------- 6. app real
def prueba_app_real(puerto: int = 8599) -> str:
    exe = Path(sys.executable).with_name("streamlit.exe")
    cmd = [str(exe)] if exe.exists() else [sys.executable, "-m", "streamlit"]
    proc = subprocess.Popen(cmd + ["run", str(RAIZ / "app.py"), "--server.headless", "true",
                                   "--server.port", str(puerto)], cwd=RAIZ,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t = time.time()
        respuesta = ""
        while time.time() - t < 90:
            try:
                with urllib.request.urlopen(f"http://localhost:{puerto}/_stcore/health", timeout=3) as r:
                    respuesta = r.read().decode()
                    break
            except OSError:
                time.sleep(1)
        assert respuesta == "ok", f"/_stcore/health respondió {respuesta!r}"
        seg = time.time() - t
        try:   # streamlit.exe es un lanzador: se suma la memoria de sus procesos hijos
            import psutil
            padre = psutil.Process(proc.pid)
            rss = sum(p.memory_info().rss for p in [padre] + padre.children(recursive=True))
            mem = f"; memoria del servidor recién abierto {rss / 2**20:,.0f} MB"
        except Exception:  # noqa: BLE001
            mem = ""
        return f'/_stcore/health = "ok" en {seg:.0f} s{mem}'
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def main() -> None:
    import logging
    sys.stdout.reconfigure(encoding="utf-8")
    # Aviso inofensivo de Streamlit al usar su caché fuera de una sesión (pruebas 1–4)
    logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.ERROR)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--completo", action="store_true", help="también la prueba con el año completo del MMA")
    args = ap.parse_args()
    pruebas = [("1. De punta a punta (ejemplo)", prueba_punta_a_punta)]
    if args.completo:
        pruebas.append(("1b. De punta a punta (año completo del MMA)", prueba_punta_a_punta_completo))
    pruebas += [("2. Motivos", prueba_motivos), ("3. Mapeo manual", prueba_mapeo_manual),
                ("4. Plan", prueba_plan), ("5. App sin navegador", prueba_app), ("6. App real", prueba_app_real)]
    fallas = 0
    for nombre, fn in pruebas:
        t = time.time()
        try:
            detalle = fn()
            print(f"✓ {nombre} ({time.time() - t:.0f} s): {detalle}", flush=True)
        except Exception as e:  # noqa: BLE001
            fallas += 1
            print(f"✗ {nombre} ({time.time() - t:.0f} s): {e}", flush=True)
            traceback.print_exc()
    print(f"\n{len(pruebas) - fallas} de {len(pruebas)} pruebas pasaron.")
    sys.exit(1 if fallas else 0)


if __name__ == "__main__":
    main()
