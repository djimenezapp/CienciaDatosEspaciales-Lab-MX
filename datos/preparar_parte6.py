"""Datos de la Parte VI.  Uso: python datos/preparar_parte6.py RUTA_Clustering_COVID26 RUTA_timeseries2026-Lab-MX RUTA_MetroResilience-Lab-MX
Casos y defunciones por municipio y mes, y series de Oaxaca: datos abiertos de la DGE. Afluencia: datos abiertos del STC Metro."""
import sys, pathlib, shutil
import pandas as pd
aqui = pathlib.Path(__file__).parent; c, t, m = map(pathlib.Path, sys.argv[1:4])
d = pd.read_csv(c/'resultados/nacional_2020_2022/r5.csv.gz', dtype={'cvegeo': str}); d = d[(d.confirmados > 0) | (d.registros > 0)]
d[['cvegeo','mes','registros','confirmados','defunciones']].to_csv(aqui/'casos_mes.csv.gz', index=False)
pd.read_csv(t/'datos/semanal_estado_y_regiones.csv').to_csv(aqui/'oaxaca_semanal.csv', index=False)
shutil.copy(m/'data/ridership_2022-01_2026-09.csv.gz', aqui/'metro_afluencia.csv.gz')
r = pd.read_csv(t/'datos/semanal_municipios.csv', dtype={'cvegeo': str})[['cvegeo','region']].drop_duplicates(); r.to_csv(aqui/'oaxaca_regiones.csv', index=False); print(len(d), len(r))
