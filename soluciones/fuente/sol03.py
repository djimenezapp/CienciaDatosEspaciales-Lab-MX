# %% [md] Vecindad: la matriz de pesos espaciales
# %% e0
import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import Queen, DistanceBand
from scipy.spatial import cKDTree
mun = gpd.read_file(DATOS / "municipios_mx.gpkg").dropna(subset=["poblacion"]).reset_index(drop=True)
puntos = mun.set_geometry(mun.representative_point()); XY = np.column_stack([puntos.geometry.x, puntos.geometry.y])
q = Queen.from_dataframe(mun, use_index=False, silence_warnings=True)
# %% [md] ## 1. La menor distancia sin municipios aislados
# %% e1
d1 = cKDTree(XY).query(XY, k=2)[0][:, 1]                 # distancia de cada municipio a su vecino más cercano
i = d1.argmax(); u = d1.max() * 1.000001
w = DistanceBand.from_dataframe(puntos, u, silence_warnings=True)
print(f"Umbral: {u / 1000:.1f} km, por {mun.municipio[i]} ({mun.entidad[i]})")
print(f"Islas {len(w.islands)}, vecinos en promedio {w.mean_neighbors:.0f}, máximo {w.max_neighbors}, mínimo {w.min_neighbors}, componentes {w.n_components}")
# %% [md] **Respuesta.** Hacen falta 226.5 km, por Mulegé, que tiene lejos a su vecino más cercano. Con ese umbral cada municipio tiene en promedio 465 vecinos y alguno llega a 1 046. Una sola unidad aislada obliga a una vecindad inútil para las demás. Es mejor usar los *k* más cercanos o contigüidad.
# %% [md] ## 2. El municipio con más vecinos
# %% e2
k = pd.Series(q.cardinalities).sort_index(); top = k.nlargest(4)
for j, v in top.items(): print(f"{mun.municipio[j]}, {mun.entidad[j]}: {v} vecinos, {mun.area[j] / 1e6:,.0f} km²")
print(f"Correlación de rangos entre superficie y número de vecinos: {k.corr(mun.area, method='spearman'):.2f}")
# %% [md] **Respuesta.** Empatan tres municipios de Oaxaca con 22 vecinos. La superficie explica poco (0.29): lo que cuenta es estar rodeado de municipios pequeños.
# %% [md] ## 3. Distancia inversa en una entidad
# %% e3
ENTIDAD = "Oaxaca"                                       # cámbiela por la suya
e = mun[mun.entidad == ENTIDAD].reset_index(drop=True); y = np.log(1e5 * (e.defunciones + 0.5) / e.poblacion).values
p = e.representative_point(); P = np.column_stack([p.x, p.y]) / 1000; D = np.linalg.norm(P[:, None] - P[None], axis=2)
wq = Queen.from_dataframe(e, use_index=False, silence_warnings=True); wq.transform = "r"
rez_q = wq.sparse @ y
def rezago(D, pot):
    W = np.zeros_like(D); f = D > 0; W[f] = D[f]**-pot; W /= W.sum(1, keepdims=True); return W, W @ y
print(f"{ENTIDAD}: {len(e)} municipios; desviación estándar de y {y.std():.2f}, del rezago por contigüidad {rez_q.std():.2f}")
z = y - y.mean(); I = lambda W: len(y) / W.sum() * (z @ W @ z) / (z @ z)
print(f"Contigüidad: I = {I(wq.sparse.toarray()):.3f}")
for pot in (1, 2, 3):
    W, r = rezago(D, pot); print(f"1/d^{pot}: d. e. del rezago {r.std():.2f}; correlación con el de contigüidad {np.corrcoef(r, rez_q)[0, 1]:.2f}; I = {I(W):.3f}")
# %% [md] **Respuesta.** Con 1/d, el rezago casi no varía (0.12 contra 0.59 de la contigüidad), porque los cientos de municipios lejanos pesan en conjunto más que los cercanos: cada promedio se parece a la media del estado. Al subir la potencia, el peso se concentra cerca y el resultado se aproxima al de contigüidad. Con distancia inversa conviene poner también un límite.
