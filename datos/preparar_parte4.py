"""Prepara los datos de la Parte IV a partir de fuentes abiertas ya descargadas.
Uso: python datos/preparar_parte4.py airports.csv earthquakes-23k.csv hospitals.csv RUTA_MetroResilience-Lab-MX
Fuentes:
  OurAirports (dominio público): github.com/davidmegginson/ourairports-data
  Sismos M >= 5.5, 1965-2016, catálogo del USGS: github.com/plotly/datasets (earthquakes-23k.csv)
  CLUES, Secretaría de Salud (DGIS), corte de 2018: github.com/JoannePeel/Mexico_hospital_map (hospitals.csv)
  Red del Metro: github.com/djimenezapp/MetroResilience-Lab-MX (coordenadas aproximadas)"""
import sys, json, pathlib
import pandas as pd, geopandas as gpd
aqui = pathlib.Path(__file__).parent; aire, sis, clues, metro = map(pathlib.Path, sys.argv[1:5])
mun = gpd.read_file(aqui/'municipios_mx.gpkg')
a = pd.read_csv(aire); a = a[(a.iso_country == 'MX') & a.type.isin(['small_airport','medium_airport','large_airport']) & a.elevation_ft.notna()]
a = pd.DataFrame({'nombre': a.name, 'lat': a.latitude_deg.round(5), 'lon': a.longitude_deg.round(5), 'altitud': (a.elevation_ft*0.3048).round(1)})
g = gpd.GeoDataFrame(a, geometry=gpd.points_from_xy(a.lon, a.lat), crs=4326).to_crs(6372); d = gpd.sjoin(g, mun[['geometry']], predicate='within')
a.loc[d.index.unique()].to_csv(aqui/'altitudes.csv', index=False)
e = pd.read_csv(sis); e['fecha'] = pd.to_datetime(e.Date, errors='coerce', utc=True, format='mixed').dt.date
e = e[e.Latitude.between(13,33) & e.Longitude.between(-119,-90)].rename(columns={'Latitude':'lat','Longitude':'lon','Magnitude':'magnitud'})[['fecha','lat','lon','magnitud']].dropna()
e.to_csv(aqui/'sismos.csv', index=False)
h = pd.read_csv(clues, dtype=str, encoding='latin1', low_memory=False)
h['camas'] = pd.to_numeric(h['CAMAS EN AREA DE HOS'], errors='coerce').fillna(0).astype(int); h['lon'] = pd.to_numeric(h.LONGITUD, errors='coerce'); h['lat'] = pd.to_numeric(h.LATITUD, errors='coerce')
h = h[(h['ESTATUS DE OPERACION'] == 'EN OPERACION') & (h['NOMBRE TIPO ESTABLECIMIENTO'] == 'DE HOSPITALIZACIÓN') & (h.camas > 0) & (h['CLAVE DE LA INSTITUCION'] != 'SMP')]
h['cvegeo'] = h['CLAVE DE LA ENTIDAD'].str.zfill(2) + h['CLAVE DEL MUNICIPIO'].str.zfill(3)
h = h.rename(columns={'CLUES':'clues','NOMBRE DE LA UNIDAD':'nombre','CLAVE DE LA INSTITUCION':'institucion','NIVEL ATENCION':'nivel'})[['clues','nombre','institucion','nivel','cvegeo','camas','lat','lon']]
h.to_csv(aqui/'hospitales.csv', index=False)
v = json.loads((metro/'visor/espacial.json').read_text())
pd.DataFrame({'estacion': v['n'], 'lat': v['y'], 'lon': v['x'], 'afluencia': v['dem'], 'lineas': ['-'.join(x) for x in v['li']]}).to_csv(aqui/'metro_estaciones.csv', index=False)
pd.DataFrame(v['ed'], columns=['a','b']).to_csv(aqui/'metro_tramos.csv', index=False)
print(len(d), len(e), len(h), h.camas.sum(), len(v['n']), len(v['ed']))
