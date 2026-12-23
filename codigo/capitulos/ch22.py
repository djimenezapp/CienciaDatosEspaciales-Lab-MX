# %% [md] Del modelo al sistema: la arquitectura de SIGES
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Revisar los datos antes de calcular
# %% contrato
import geopandas as gpd
import pandas as pd
mun = gpd.read_file(DATOS / "municipios_mx.gpkg"); h = pd.read_csv(DATOS / "hospitales.csv", dtype={"cvegeo": str}); d = pd.read_csv(DATOS / "casos_mes.csv.gz", dtype={"cvegeo": str})
reglas = {"clave de 5 dígitos y única": mun.cvegeo.str.fullmatch(r"\d{5}").all() and mun.cvegeo.is_unique,
          "sistema de referencia EPSG:6372": mun.crs.to_epsg() == 6372, "geometrías válidas": mun.is_valid.all(),
          "defunciones <= casos": (mun.defunciones <= mun.casos).all(), "población completa": mun.poblacion.notna().all(),
          "claves de los casos en el mapa": d.cvegeo.isin(mun.cvegeo).all(), "coordenadas de hospitales en México": h.lon.between(-118.5, -86.5).all() and h.lat.between(14.5, 32.8).all()}
for r, ok in reglas.items(): print(f"{'cumple ' if ok else 'REVISAR'}  {r}")
print("Claves sin mapa:", sorted(set(d.cvegeo) - set(mun.cvegeo))[:6], f"({d[~d.cvegeo.isin(mun.cvegeo)].confirmados.sum()} casos)")
# %% [md] ## 2. Índices espaciales
# %% indice
import time
from shapely import STRtree
g = gpd.GeoDataFrame(h, geometry=gpd.points_from_xy(h.lon, h.lat), crs=4326).to_crs(6372); g = g[~g.geometry.is_empty & g.lon.notna()]; geo, pts = mun.geometry.values, g.geometry.values[:200]
t = time.perf_counter(); a = [int(m.contains(p)) for p in pts for m in geo]; t1 = time.perf_counter() - t
t = time.perf_counter(); arbol = STRtree(geo); b = arbol.query(pts, predicate="within"); t2 = time.perf_counter() - t
print(f"200 hospitales contra {len(geo)} municipios: {sum(a)} y {b.shape[1]} coincidencias"); print(f"Sin índice {len(a):,} comparaciones; el índice es {'más de 100' if t1 / t2 > 100 else round(t1 / t2)} veces más rápido")
# %% sql
import sqlite3                                                       # un GeoPackage es una base SQLite
con = sqlite3.connect(DATOS / "municipios_mx.gpkg")
print(pd.read_sql("""SELECT entidad, COUNT(*) AS municipios, SUM(defunciones) AS defunciones, ROUND(1e5 * SUM(defunciones) / SUM(poblacion), 1) AS por_100mil
                     FROM municipios WHERE poblacion IS NOT NULL GROUP BY entidad ORDER BY por_100mil DESC LIMIT 4""", con).to_string(index=False))
# %% [md] ## 3. Preparar capas para la web
# %% web
import gzip, json, os, tempfile
def peso(gdf, dec):
    f = tempfile.mktemp(".json"); gdf.to_crs(4326).to_file(f, driver="GeoJSON", COORDINATE_PRECISION=dec); s = open(f, "rb").read(); os.remove(f); return len(s) / 1e6, len(gzip.compress(s)) / 1e6
base = mun[["cvegeo", "geometry"]]; print("Capa                              MB    MB comprimida   área que cambia de municipio")
import topojson
tp = topojson.Topology(base, prequantize=False, toposimplify=False)
for n, tol in [("sin simplificar", 0), ("fronteras compartidas, 1 km", 1000), ("fronteras compartidas, 3 km", 3000)]:
    x = base if tol == 0 else tp.toposimplify(tol).to_gdf().set_crs(6372, allow_override=True); x = x.assign(geometry=x.geometry.make_valid()); A, B = peso(x, 3)
    cam = 1 - base.set_index("cvegeo").geometry.intersection(x.set_index("cvegeo").geometry, align=True).area.sum() / base.area.sum(); print(f"{n:30s} {A:6.2f} {B:12.2f} {abs(cam):20.1%}")
# %% [md] ## 4. Saber de dónde salió cada resultado
# %% manifiesto
import hashlib, platform
def huella(f): return hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
man = {"resultado": "tasas_entidad.json", "version": "1.0", "insumos": {f: huella(DATOS / f) for f in ["municipios_mx.gpkg", "casos_mes.csv.gz"]}, "parametros": {"periodo": "2020-2022", "denominador": "Censo 2020"}, "bibliotecas": {"geopandas": gpd.__version__, "pandas": pd.__version__}}
print(json.dumps(man, ensure_ascii=False, indent=1))
# %% incremental
def etapa(nombre, entradas, cache={}):                                # solo recalcula si cambió algún insumo
    k = tuple(huella(DATOS / f) for f in entradas); est = "reutiliza" if cache.get(nombre) == k else "calcula"; cache[nombre] = k; return est
for corrida in (1, 2): print(f"Corrida {corrida}:", {n: etapa(n, f) for n, f in [("tasas", ["municipios_mx.gpkg"]), ("curvas", ["casos_mes.csv.gz"])]})
