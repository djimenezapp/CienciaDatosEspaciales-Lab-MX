# %% [md] Voronoi, redes y accesibilidad a servicios de salud
# %% [nb]
import pathlib
DATOS = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "datos").is_dir()) / "datos"
# %% [md] ## 1. Captación flotante en dos pasos, a mano
# %% mano
import numpy as np
d = np.array([[5, 40], [20, 25], [50, 10.]])                 # km de tres municipios a dos hospitales
camas = np.array([60, 30]); pob = np.array([40, 20, 10.])    # miles de habitantes
A = d <= 30; R = camas / (A.T @ pob)                         # paso 1: camas por mil habitantes en su radio
print("Paso 1:", R.round(3)); print("Paso 2:", (A @ R).round(3))
# %% [md] ## 2. Hospitales públicos
# %% datos
import geopandas as gpd
import pandas as pd
mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
h = pd.read_csv(DATOS / "hospitales.csv", dtype={"cvegeo": str})
print("Longitud más repetida:", h.lon.value_counts().head(1).to_dict())
g = gpd.GeoDataFrame(h, geometry=gpd.points_from_xy(h.lon, h.lat), crs=4326).to_crs(6372)
pol = gpd.read_file(DATOS / "municipios_mx.gpkg").set_index("cvegeo").geometry
decl = gpd.GeoSeries([pol.get(c) for c in g.cvegeo], index=g.index, crs=6372)
mal = ~(g.geometry.distance(decl) <= 10_000)                 # a más de 10 km del municipio declarado, o sin dato
g.loc[mal, "geometry"] = decl[mal].representative_point(); g = g[g.geometry.notna() & ~g.geometry.is_empty]
print(f"{len(g)} hospitales públicos con {g.camas.sum():,} camas; {mal.sum()} con coordenadas corregidas")
# %% [md] ## 3. Distancia al hospital más cercano
# %% distancia
from scipy.spatial import cKDTree
H = np.column_stack([g.geometry.x, g.geometry.y]) / 1000; P = mun.poblacion.values
p = mun.representative_point(); M0 = np.column_stack([p.x, p.y]) / 1000; d0 = cKDTree(H).query(M0)[0]   # punto interior
lejos = mun.assign(d=d0).query("d > 30").nlargest(4, "poblacion"); print("Más de 30 km según el punto interior:", ", ".join(f"{a} ({b:.0f} km)" for a, b in zip(lejos.municipio, lejos.d)))
mayor = g.assign(x=H[:, 0], y=H[:, 1]).sort_values("camas").drop_duplicates("cvegeo", keep="last").set_index("cvegeo")
M = np.where(mun.cvegeo.isin(mayor.index).values[:, None], mun[["cvegeo"]].join(mayor[["x", "y"]], on="cvegeo")[["x", "y"]].values, M0)   # su hospital mayor
mun["dist"] = cKDTree(H).query(M)[0]
for nombre, dd in [("Punto interior", d0), ("Hospital mayor", mun.dist.values)]:
    print(f"{nombre}: media ponderada {np.average(dd, weights=P):.1f} km; a más de 10, 30 y 60 km:", ", ".join(f"{P[dd > r].sum() / 1e6:.2f}" for r in (10, 30, 60)), "millones")
q = pd.qcut(-mun.im_2020, 5, labels=["1 (menor)", "2", "3", "4", "5 (mayor)"])
# %% [md] ## 4. Accesibilidad con decaimiento (E2SFCA)
# %% e2sfca
D = np.linalg.norm(M[:, None] - H[None], axis=2)
def e2sfca(D, camas, P, r0=60):
    W = np.where(D <= r0, (np.exp(-0.5 * (D / r0)**2) - np.exp(-0.5)) / (1 - np.exp(-0.5)), 0)   # gaussiana: 1 en 0, 0 en r0
    dem = W.T @ P; R = np.divide(camas, dem, out=np.zeros(len(dem)), where=dem > 0); return W @ R * 1e5
mun["acc"] = e2sfca(D, g.camas.values, P); mun["dens_c"] = 1e5 * mun.cvegeo.map(g.groupby("cvegeo").camas.sum()).fillna(0) / P
print(f"Camas públicas por 100 mil en el país: {1e5 * g.camas.sum() / P.sum():.1f}; media ponderada de la accesibilidad: {np.average(mun.acc, weights=P):.1f}")
print(f"Municipios sin camas propias: {(mun.dens_c == 0).mean():.0%}; con accesibilidad cero: {(mun.acc == 0).mean():.0%}")
t = mun.groupby(q, observed=True).apply(lambda s: pd.Series({"sin_camas_pct": 100 * (s.dens_c == 0).mean(), "dist_km": np.average(s.dist, weights=s.poblacion), "acces": np.average(s.acc, weights=s.poblacion)}), include_groups=False)
print("Por quintil de marginación\n" + t.round(1).to_string())
for r0 in [30, 60, 100]: print(f"radio {r0:3d} km: correlación de rangos con la de 60 km {pd.Series(e2sfca(D, g.camas.values, P, r0)).corr(mun.acc, method='spearman'):.2f}; población con acceso cero {P[e2sfca(D, g.camas.values, P, r0) == 0].sum() / 1e6:.2f} millones")
# %% [md] ## 5. ¿Dónde agregar hospitales?
# %% localizacion
R = 30; cubre = np.linalg.norm(M[:, None] - M[None], axis=2) <= R; falta = mun.dist.values > R; ini = P[falta].sum()
print(f"Población a más de {R} km: {ini / 1e6:.2f} millones")
for k in range(1, 11):
    gana = cubre @ (P * falta); i = gana.argmax(); falta = falta & ~cubre[i]
    print(f"{k:2d}. {mun.municipio[i]}, {mun.entidad[i]}: +{gana[i] / 1e3:.0f} mil; quedan {P[falta].sum() / 1e6:.2f} millones")
# %% [md] ## 6. Redes: el Metro
# %% metro
import networkx as nx
e = pd.read_csv(DATOS / "metro_estaciones.csv"); tr = pd.read_csv(DATOS / "metro_tramos.csv")
s = gpd.GeoSeries(gpd.points_from_xy(e.lon, e.lat), crs=4326).to_crs(6372); S = np.column_stack([s.x, s.y]) / 1000
G = nx.Graph(); G.add_nodes_from(range(len(e))); G.add_weighted_edges_from([(a, b, np.linalg.norm(S[a] - S[b])) for a, b in tr.values])
red = pd.DataFrame(dict(nx.all_pairs_dijkstra_path_length(G))).sort_index().sort_index(axis=1).values; rec = np.linalg.norm(S[:, None] - S[None], axis=2)
i, j = np.triu_indices(len(e), 1); f = red[i, j] / rec[i, j]
print(f"{len(e)} estaciones, {G.number_of_edges()} tramos, {G.size('weight'):.0f} km; conexa: {nx.is_connected(G)}")
print(f"Distancia por la red / línea recta: mediana {np.median(f):.2f}, percentil 95 {np.percentile(f, 95):.2f}")
k = np.argmax(np.where(rec[i, j] < 3, f, 0)); print(f"Caso extremo a menos de 3 km: {e.estacion[i[k]]} y {e.estacion[j[k]]}: {rec[i[k], j[k]]:.1f} km en línea recta, {red[i[k], j[k]]:.1f} por la red")
b = pd.Series(nx.betweenness_centrality(G, weight="weight")); top = b.nlargest(5).index
print("Mayor intermediación:", ", ".join(f"{e.estacion[x]} ({b[x]:.2f})" for x in top)); print(f"Correlación de rangos entre intermediación y afluencia: {b.corr(e.afluencia, method='spearman'):.2f}")
# %% voronoi
from shapely import voronoi_polygons, MultiPoint
from shapely.geometry import Point
cd = mun[mun.entidad == "Ciudad de México"]; borde = cd.union_all()
V = gpd.GeoDataFrame(geometry=list(voronoi_polygons(MultiPoint(list(s)), extend_to=borde).geoms), crs=6372).clip(borde)
V["km2"] = V.area / 1e6; print(f"Áreas de influencia dentro de la CDMX: mediana {V.km2.median():.1f} km², máxima {V.km2.max():.0f} km²")
cob = s.buffer(1000).union_all().intersection(borde).area / borde.area; print(f"Territorio de la CDMX a menos de 1 km de una estación: {cob:.0%}")
# %% [fig]
mun[["cvegeo", "dist", "acc"]].to_csv(DATOS.parent / "codigo" / "ejecutados" / "ch14.csv", index=False); V.to_file(DATOS.parent / "codigo" / "ejecutados" / "voronoi.gpkg"); pd.DataFrame(H).to_csv(DATOS.parent / "codigo" / "ejecutados" / "ch14_h.csv", index=False)
