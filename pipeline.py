"""Corre el pipeline completo: ETL -> tabla fuente-año -> controles.

Uso:
    python pipeline.py                # reprocesa todos los años de config.toml
    python pipeline.py --anios 2026   # año nuevo: solo ETL de ese año, luego todo lo demás
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import checks  # noqa: E402
import etl  # noqa: E402
import features  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pipeline RETC: ETL, variables y controles.")
    ap.add_argument("--anios", type=int, nargs="*", help="Años a reprocesar en el ETL.")
    args = ap.parse_args()
    t = time.time()
    print("== 1/3 ETL")
    etl.main(["--anios", *map(str, args.anios)] if args.anios else [])
    print("== 2/3 Tabla fuente-año")
    features.main()
    print("== 3/3 Controles")
    checks.main()
    print(f"Pipeline completo en {time.time() - t:.0f} s.")
