# %% [md] Datos espaciales y la base municipal de México
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Leer la base
# %% leer
import geopandas as gpd
import numpy as np
import pandas as pd

mun = gpd.read_file(DATOS / "municipios_mx.gpkg")
print(mun.shape, "|", mun.crs.to_string(), "|", mun.crs.axis_info[0].unit_name)
print(mun[["cvegeo", "municipio", "entidad", "poblacion", "casos", "defunciones"]].head(4).to_string(index=False))
print("Sin población en la base:", mun.poblacion.isna().sum())
# %% [md] ## 2. Sistemas de referencia
# %% crs
merida = mun[mun.cvegeo == "31050"]; tijuana = mun[mun.cvegeo == "02004"]
def km(crs):
    a, b = merida.to_crs(crs).centroid.iloc[0], tijuana.to_crs(crs).centroid.iloc[0]
    return a.distance(b) / 1000
def haversine(lat1, lon1, lat2, lon2, R=6371.0):
    p1, p2 = np.radians([lat1, lat2]); dl = np.radians(lon2 - lon1)
    h = np.sin((p2 - p1) / 2)**2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2)**2
    return 2 * R * np.arcsin(np.sqrt(h))
a, b = (gpd.GeoSeries(m.centroid, crs=mun.crs).to_crs(4326).iloc[0] for m in (merida, tijuana))
print(f"Haversine                     {haversine(a.y, a.x, b.y, b.x):7.0f} km")
print(f"EPSG:6372 (cónica de Lambert) {km(6372):7.0f} km")
print(f"EPSG:32614 (UTM zona 14)      {km(32614):7.0f} km")
print(f"EPSG:3857 (Web Mercator)      {km(3857):7.0f} km")
# %% area
def area_total(crs): return mun.to_crs(crs).area.sum() / 1e6
for nombre, crs in [("EPSG:6372", 6372), ("Cilíndrica equivalente (6933)", 6933), ("Web Mercator (3857)", 3857)]:
    print(f"{nombre:30s} {area_total(crs):12,.0f} km²")
# %% [md] ## 3. Unión espacial y agregación
# %% union
ciudades = pd.DataFrame({"lugar": ["ESCOM-IPN", "Cinvestav Zacatenco", "Zócalo de Oaxaca", "Macroplaza"],
                         "lat": [19.5046, 19.5101, 17.0608, 25.6692], "lon": [-99.1467, -99.1297, -96.7253, -100.3099]})
pts = gpd.GeoDataFrame(ciudades, geometry=gpd.points_from_xy(ciudades.lon, ciudades.lat), crs=4326).to_crs(mun.crs)
print(gpd.sjoin(pts, mun[["cvegeo", "municipio", "entidad", "geometry"]], predicate="within")
      [["lugar", "cvegeo", "municipio", "entidad"]].to_string(index=False))
# %% tasas
mun = mun.dropna(subset=["poblacion"]).copy()
mun["mortalidad"] = 1e5 * mun.defunciones / mun.poblacion
top_n = mun.nlargest(3, "defunciones"); top_t = mun.nlargest(3, "mortalidad")
cols = ["municipio", "entidad", "poblacion", "defunciones", "mortalidad"]
print("Por conteo\n", top_n[cols].round(1).to_string(index=False, header=False))
print("Por tasa\n", top_t[cols].round(1).to_string(index=False, header=False))
print(f"Nacional: {1e5 * mun.defunciones.sum() / mun.poblacion.sum():.1f} por cada 100 mil")
# %% [md] ## 4. El problema de la unidad de área modificable
# %% maup
mun["im"] = -mun.im_2020                       # signo cambiado: mayor valor, mayor marginación
ent = mun.dissolve("entidad", aggfunc={"poblacion": "sum", "defunciones": "sum"})
ent["mortalidad"] = 1e5 * ent.defunciones / ent.poblacion
ent["im"] = (mun.im * mun.poblacion).groupby(mun.entidad).sum() / ent.poblacion
r_m, r_e = mun[["im", "mortalidad"]].corr().iloc[0, 1], ent[["im", "mortalidad"]].corr().iloc[0, 1]
print(f"Municipios (n = {len(mun)}): r = {r_m:.3f}")
print(f"Entidades  (n = {len(ent)}):   r = {r_e:.3f}")
# zonas artificiales: rejillas cuadradas de distinto tamaño
c = mun.centroid
for lado in [50, 100, 200, 400]:
    z = (c.x // (lado * 1000)).astype(int).astype(str) + "_" + (c.y // (lado * 1000)).astype(int).astype(str)
    g = mun.assign(z=z, imp=mun.im * mun.poblacion).groupby("z")[["poblacion", "defunciones", "imp"]].sum()
    r = np.corrcoef(g.imp / g.poblacion, g.defunciones / g.poblacion)[0, 1]
    print(f"Rejilla de {lado:3d} km (n = {len(g):4d}): r = {r:.3f}")
