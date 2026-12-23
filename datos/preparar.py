"""Arma datos/municipios_mx.gpkg a partir del repositorio Clustering_COVID26.
Uso: python datos/preparar.py RUTA_AL_REPOSITORIO"""
import sys, json, pathlib
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import Polygon
from shapely import make_valid
rep = pathlib.Path(sys.argv[1]); aqui = pathlib.Path(__file__).parent
def js(f, nombre):
    s = (rep/'data'/f).read_text(); s = s[s.index('=', s.index('const '+nombre))+1:].strip().rstrip(';'); return json.loads(s)
def leer(partes):
    pol = []
    for p in partes:
        anillos = p if isinstance(p[0], list) else [p]
        an = [np.cumsum(np.array(a, float).reshape(-1, 2), axis=0)/1000 for a in anillos]
        an = [a for a in an if len(a) >= 3]
        if an: pol.append(make_valid(Polygon(an[0], an[1:])))
    g = pol[0]
    for q in pol[1:]: g = g.union(q)
    return g
G, M = js('geometria.js', 'GEO'), js('municipios.js', 'MUN')
g = gpd.GeoDataFrame({'cvegeo': M['cve'], 'municipio': M['nom'], 'entidad': [M['ents'][e] for e in M['ent']], 'poblacion': M['pob']},
                     geometry=[leer(m) for m in G['mun']], crs='EPSG:4326')
r = pd.read_csv(rep/'resultados/nacional_2020_2022/r1.csv', dtype={'cvegeo': str})[['cvegeo','total_casos','total_defunciones','edad_media','p_diabetes','p_hipertension','p_obesidad']]
r.columns = ['cvegeo','casos','defunciones','edad_media','diabetes','hipertension','obesidad']
c = pd.read_csv(rep/'datos_externos/marginacion_2020.csv', dtype={'cvegeo': str})[['cvegeo','marginacion','grado','analf','sin_basica','loc5000','ingreso']]
c = c.rename(columns={'marginacion':'im_2020','analf':'analfabetismo','loc5000':'rural','ingreso':'ingreso_bajo'})
t = pd.read_csv(rep/'resultados/nacional_2020_2022/articulo/m5_pruebas_municipio.csv', dtype={'cvegeo': str})[['cvegeo','evaluadas_100k']]
e = pd.read_csv(rep/'resultados/nacional_2020_2022/r4.csv.gz', dtype={'cvegeo': str})[['cvegeo','anio','grupo_edad','registros','confirmados','negativos','defunciones']]
e.to_csv(aqui/'casos_edad.csv.gz', index=False)
neg = e.groupby('cvegeo', as_index=False).negativos.sum()
g = g.merge(neg, on='cvegeo', how='left')
g['negativos'] = g.negativos.fillna(0).astype(int)
g = g.merge(r, on='cvegeo', how='left').merge(t, on='cvegeo', how='left').merge(c, on='cvegeo', how='left')
g = g.to_crs('EPSG:6372')
g['geometry'] = g.geometry.make_valid().buffer(0)
g['casos'] = g.casos.fillna(0).astype(int); g['defunciones'] = g.defunciones.fillna(0).astype(int)
g.to_file(aqui/'municipios_mx.gpkg', driver='GPKG', layer='municipios')
print(g.shape, g.crs)
