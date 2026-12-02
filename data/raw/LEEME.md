# Archivos crudos (no versionados)

Descarga los archivos de "Emisiones al aire de fuentes puntuales" del portal RETC del MMA y déjalos
aquí, en CSV o XLSX, con cualquier nombre: `python trabajo_ml.py datos` toma el año de cada archivo
desde sus datos y usa una sola vez las copias idénticas (mismo SHA-256). Para comprobar que son la
misma versión usada en el proyecto, compara su SHA-256 con `data/manifest.csv`.

No hacen falta para entrenar los modelos: `data/processed/fuente_anio.parquet` ya viene incluido.
